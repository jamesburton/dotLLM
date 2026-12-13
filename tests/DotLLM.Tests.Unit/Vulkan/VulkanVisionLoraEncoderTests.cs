using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;
using DotLLM.Core.Vision;
using DotLLM.Models.Vision;
using DotLLM.Tests.Unit.Vision;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Native vision-tower / projector LoRA on the two Vulkan ViT encoders (issue #2170): <c>VulkanQwenVlVisionEncoder</c> and <c>VulkanInkling2VisionEncoder</c>. Each adapted site is split from the
/// fused GEMM (bias-only GEMM, then <c>vit_lora_apply</c> adds the delta and finishes the epilogue); the F16-factor / BF16-tmp path runs at any rank.
/// <para>Oracles (same synthetic mmproj, weights stored the way the encoder reads them: Qwen3-VL F16 matrices, Inkling 2 Q8_0): (1) the SAME Vulkan encoder on a tower with the adapter merged into its weights
/// and no adapter (the weights are re-rounded to F16 / re-quantised to Q8_0, which is the oracle's own noise floor); (2) the CPU encoder with the adapter on the unmerged file.</para>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanVisionLoraEncoderTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private VulkanDevice? _dev;
    private readonly Dictionary<SyntheticVisionTower.Kind, (SyntheticVisionTower Tower, string Path)> _towers = new();
    private readonly List<string> _files = [];
    private readonly List<IDisposable> _disposables = [];

    public VulkanVisionLoraEncoderTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        foreach (var d in _disposables) d.Dispose();
        _dev?.Dispose();
        foreach (var f in _files) File.Delete(f);
        foreach (var (_, p) in _towers.Values) File.Delete(p);
    }

    public static IEnumerable<object[]> Kinds() => [[SyntheticVisionTower.Kind.Qwen], [SyntheticVisionTower.Kind.Inkling]];

    private static SyntheticVisionTower.MatFormat Fmt(SyntheticVisionTower.Kind k) => k == SyntheticVisionTower.Kind.Qwen ? SyntheticVisionTower.MatFormat.F16 : SyntheticVisionTower.MatFormat.Q8_0;

    private VulkanDevice Dev()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        return _dev ??= VulkanDevice.Create();
    }

    internal static string SpvDir()
    {
        foreach (var cand in new[] { Path.Combine(AppContext.BaseDirectory, "spv"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv") })
        {
            string full = Path.GetFullPath(cand);
            if (Directory.Exists(full) && Directory.GetFiles(full, "vit_lora_*.spv").Length > 0) return full;
        }
        return Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
    }

    private SyntheticVisionTower Tower(SyntheticVisionTower.Kind k)
    {
        if (!_towers.TryGetValue(k, out var t))
        {
            // Inkling 2 Vulkan reads ff = 4096 only; its matrices are Q8_0. Qwen3-VL: ff 64, F16 matrices (any K), so the merged oracle only re-rounds to F16.
            var tower = k == SyntheticVisionTower.Kind.Qwen ? SyntheticVisionTower.Qwen(21, mid: 4608) : SyntheticVisionTower.Inkling(22, ff: 4096, mid: 4096);
            _towers[k] = t = (tower, tower.Write(Fmt(k)));
        }
        return t.Tower;
    }

    private string BasePath(SyntheticVisionTower.Kind k) { Tower(k); return _towers[k].Path; }

    private static DecodedImage Img(SyntheticVisionTower.Kind k) => k == SyntheticVisionTower.Kind.Qwen ? SyntheticVisionTower.Image(64, 64) : SyntheticVisionTower.Image(80, 80);

    private IImageEncoder LoadVk(SyntheticVisionTower.Kind k, string path)
    {
        var dev = Dev();
        IImageEncoder e = k == SyntheticVisionTower.Kind.Qwen
            ? VulkanQwenVlVisionEncoder.Load(dev, path, SpvDir(), ImageOverLimit.Refuse, VisionEmbedPrecision.F32)
            : VulkanInkling2VisionEncoder.Load(dev, path, SpvDir(), ImageOverLimit.Refuse, VisionEmbedPrecision.F32);
        _disposables.Add(e);
        return e;
    }

    private IImageEncoder LoadCpu(SyntheticVisionTower.Kind k, string path)
    {
        IImageEncoder e = k == SyntheticVisionTower.Kind.Qwen
            ? QwenVlVisionEncoder.Load(path, ThreadingConfig.SingleThreaded, ImageOverLimit.Refuse, VisionEmbedPrecision.F32)
            : Inkling2VisionEncoder.Load(path, ThreadingConfig.SingleThreaded, ImageOverLimit.Refuse, VisionEmbedPrecision.F32);
        _disposables.Add(e);
        return e;
    }

    private static float[] Rows(ImageEmbeddings e) { using (e) return e.Rows.ToArray().Select(h => (float)h).ToArray(); }

    private static double RelRms(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double d = 0, n = 0;
        for (int i = 0; i < a.Length; i++) { double x = a[i] - b[i]; d += x * x; n += (double)b[i] * b[i]; }
        return Math.Sqrt(d / Math.Max(n, 1e-30));
    }

    private static void SetMutant(IImageEncoder e, VisionLoraMutant m)
    {
        if (e is VulkanQwenVlVisionEncoder q) q.LoraMutant = m; else ((VulkanInkling2VisionEncoder)e).LoraMutant = m;
    }

    private static void SetTap(IImageEncoder e, Action<string> tap)
    {
        if (e is VulkanQwenVlVisionEncoder q) q.LoraTap = tap; else ((VulkanInkling2VisionEncoder)e).LoraTap = tap;
    }

    /// <summary>(error vs the merged-weights Vulkan tower, error vs the CPU encoder with the adapter, adapter effect on the embeddings, the CPU-vs-Vulkan noise floor with no adapter).</summary>
    private (double Merged, double Cpu, double Shift, double CpuFloor) Measure(SyntheticVisionTower.Kind k, LoraAdapter adapter, VisionLoraMutant mutant = VisionLoraMutant.None)
    {
        var img = Img(k);
        float[] baseVk = Rows(LoadVk(k, BasePath(k)).Encode(img));
        var enc = LoadVk(k, BasePath(k));
        SetMutant(enc, mutant);
        float[] adapted = Rows(enc.Encode(img, adapter));
        string mergedPath = Tower(k).MergedWith(adapter).Write(Fmt(k)); _files.Add(mergedPath);
        float[] merged = Rows(LoadVk(k, mergedPath).Encode(img));
        var cpu = LoadCpu(k, BasePath(k));
        float[] cpuAdapted = Rows(cpu.Encode(img, adapter));
        float[] cpuBase = Rows(cpu.Encode(img));
        return (RelRms(adapted, merged), RelRms(adapted, cpuAdapted), RelRms(adapted, baseVk), RelRms(baseVk, cpuBase));
    }

    // Bounds from the measured errors on this machine (printed by every test): the merged oracle's own re-quantisation floor dominates for Inkling 2 (Q8_0), F16 rounding for Qwen3-VL.
    private const double SignalFloor = 2e-2;

    [SkippableTheory, MemberData(nameof(Kinds))]
    public void AllSites_MatchTheMergedTower_AndTheCpuEncoder(SyntheticVisionTower.Kind k)
    {
        using var ad = Tower(k).Adapter(1, rank: 4, strength: 0.4f);
        var (merged, cpu, shift, floor) = Measure(k, ad);
        _output.WriteLine($"{k}: effect {shift:E3}, vs merged Vulkan {merged:E3}, vs CPU+adapter {cpu:E3} (CPU-vs-Vulkan floor with no adapter {floor:E3})");
        Assert.True(shift > SignalFloor, $"degenerate fixture: effect {shift}");
        Assert.True(merged < MergedTol(k), $"vs merged {merged}");
        Assert.True(cpu < CpuTol(k, floor), $"vs CPU {cpu} (floor {floor})");
    }

    private static double MergedTol(SyntheticVisionTower.Kind k) => k == SyntheticVisionTower.Kind.Qwen ? 2e-2 : 6e-2;
    private static double CpuTol(SyntheticVisionTower.Kind k, double floor) => Math.Max(floor * 3, 2e-2);

    [SkippableTheory, MemberData(nameof(Kinds))]
    public void EverySiteAlone_MatchesTheMergedTower(SyntheticVisionTower.Kind k)
    {
        foreach (var (index, site, _, _) in Tower(k).Sites())
        {
            using var ad = Tower(k).Adapter(100 + index, rank: 3, strength: 1.5f, s => s.Index == index && s.Site == site);
            var (merged, cpu, shift, floor) = Measure(k, ad);
            _output.WriteLine($"{k} {VisionLoraSites.TensorName(index, site)}: effect {shift:E3}, vs merged {merged:E3}, vs CPU {cpu:E3}");
            Assert.True(shift > 3e-3, $"{site}@{index}: effect {shift}: the site is not wired");
            Assert.True(merged < MergedTol(k) + shift * 2e-2, $"{VisionLoraSites.TensorName(index, site)}: vs merged {merged} (effect {shift})");
            Assert.True(cpu < CpuTol(k, floor) + shift * 2e-2, $"{VisionLoraSites.TensorName(index, site)}: vs CPU {cpu} (effect {shift})");
        }
    }

    [SkippableTheory]
    [InlineData(SyntheticVisionTower.Kind.Qwen, 1)]
    [InlineData(SyntheticVisionTower.Kind.Qwen, 37)]
    [InlineData(SyntheticVisionTower.Kind.Qwen, 300)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, 1)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, 300)]
    public void AnyRank_NoCap_MatchesTheMergedTower(SyntheticVisionTower.Kind k, int rank)
    {
        using var ad = Tower(k).Adapter(7, rank, strength: 0.4f / MathF.Sqrt(rank));
        var (merged, cpu, shift, floor) = Measure(k, ad);
        _output.WriteLine($"{k} rank {rank}: effect {shift:E3}, vs merged {merged:E3}, vs CPU {cpu:E3}");
        Assert.True(shift > SignalFloor);
        Assert.True(merged < MergedTol(k));
        Assert.True(cpu < CpuTol(k, floor));
    }

    [SkippableTheory, MemberData(nameof(Kinds))]
    public void ZeroScale_IsBaseUpToTheSplitRounding_AndATextOnlyAdapterIsBitIdentical_AndStamped(SyntheticVisionTower.Kind k)
    {
        var img = Img(k);
        var enc = LoadVk(k, BasePath(k));
        float[] baseRows = Rows(enc.Encode(img));
        using var zero = Tower(k).Adapter(4, rank: 4, strength: 0.4f, alpha: 0f);
        using var z = enc.Encode(img, zero);
        // A site at scale 0 keeps the fused base kernel (it is never split, #2172), so zero alpha is the base output bit for bit (the split stores the pre-activation once more in F16).
        Assert.Equal(baseRows, z.Rows.ToArray().Select(h => (float)h).ToArray());
        Assert.NotNull(z.VisionAdapterIdentity);

        using var textOnly = new LoraAdapter("text-only", 2, 2, ["o_proj"]);
        using var t = enc.Encode(img, textOnly);
        Assert.Equal(baseRows, t.Rows.ToArray().Select(h => (float)h).ToArray());
        Assert.Null(t.VisionAdapterIdentity);
    }

    // Ranks differ per site: patch embedding 2, attention-out 5, FFN up 1 (own scale 1.5), the rest the adapter maximum 7 (#2172).
    private static (int Rank, float? Scale) Mixed((int Index, string Site) s) => s.Site switch
    {
        VisionLoraSites.PatchEmbd or VisionLoraSites.PatchEmbd1 => (2, null),
        VisionLoraSites.AttnOut => (5, null),
        VisionLoraSites.FfnUp => (1, 1.5f),
        _ => (7, null),
    };

    [SkippableTheory, MemberData(nameof(Kinds))]
    public void PerSiteRankAndScale_MatchTheMergedTower_AndTheCpuEncoder(SyntheticVisionTower.Kind k)
    {
        using var ad = Tower(k).AdapterPerSite(1, 0.3f, Mixed, alpha: 7f);
        var (merged, cpu, shift, floor) = Measure(k, ad);
        _output.WriteLine($"{k} per-site ranks: effect {shift:E3}, vs merged {merged:E3}, vs CPU {cpu:E3}");
        Assert.True(shift > SignalFloor, $"degenerate fixture: effect {shift}");
        Assert.True(merged < MergedTol(k), $"per-site rank / scale not honoured: vs merged {merged}");
        Assert.True(cpu < CpuTol(k, floor), $"vs CPU {cpu} (floor {floor})");
    }

    [SkippableTheory, MemberData(nameof(Kinds))]
    public void SiteAtScaleZero_IsNeverSplitFromTheFusedKernel_AndEveryZeroSiteAdapterIsBitIdentical(SyntheticVisionTower.Kind k)
    {
        var img = Img(k);
        var enc = LoadVk(k, BasePath(k));
        float[] baseRows = Rows(enc.Encode(img));
        // adapter-wide alpha / rank is non-zero, every SITE scale is zero except the projector's: only a per-site read sees it
        using var oneLive = Tower(k).AdapterPerSite(2, 0.3f, s => (4, s.Site == VisionLoraSites.Mm2 ? null : 0f), alpha: 4f);
        var hit = new List<string>();
        SetTap(enc, hit.Add);
        float[] rows = Rows(enc.Encode(img, oneLive));
        SetTap(enc, _ => { });
        Assert.Equal(["mm.2"], hit);
        Assert.True(RelRms(rows, baseRows) > 1e-3, "the live projector site must move the output");
        using var allZero = Tower(k).AdapterPerSite(3, 0.3f, _ => (3, 0f), alpha: 3f);
        Assert.Equal(baseRows, Rows(enc.Encode(img, allZero)));
        using var ad = Tower(k).Adapter(4, rank: 3, strength: 0.4f);
        Assert.Equal(baseRows, Rows(enc.Encode(img, new ScaledLoraAdapter(ad, 0f))));
    }

    [SkippableTheory, MemberData(nameof(Kinds))]
    public void SitesApplied_AreExactlyTheAdaptersSites(SyntheticVisionTower.Kind k)
    {
        using var ad = Tower(k).Adapter(41, 2, 0.3f, s => s.Index == 1 || s.Site is VisionLoraSites.PatchEmbd or VisionLoraSites.Mm2);
        var hit = new List<string>();
        var enc = LoadVk(k, BasePath(k));
        SetTap(enc, hit.Add);
        Rows(enc.Encode(Img(k), ad));
        var expected = ad.EnumerateVisionWeights().Select(e => VisionLoraSites.TensorName(e.Index, e.Site)).OrderBy(s => s).ToArray();
        Assert.Equal(expected, hit.OrderBy(s => s).ToArray());
    }

    [SkippableTheory]
    [InlineData(SyntheticVisionTower.Kind.Qwen, VisionLoraMutant.SkipTowerBlocks)]
    [InlineData(SyntheticVisionTower.Kind.Qwen, VisionLoraMutant.SkipProjector)]
    [InlineData(SyntheticVisionTower.Kind.Qwen, VisionLoraMutant.SkipPatchEmbedding)]
    [InlineData(SyntheticVisionTower.Kind.Qwen, VisionLoraMutant.WrongLayer)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, VisionLoraMutant.SkipTowerBlocks)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, VisionLoraMutant.SkipProjector)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, VisionLoraMutant.SkipPatchEmbedding)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, VisionLoraMutant.WrongLayer)]
    public void Mutants_AreDetected_ByTheMergedComparison(SyntheticVisionTower.Kind k, VisionLoraMutant mutant)
    {
        using var ad = Tower(k).Adapter(51, rank: 4, strength: 0.4f);
        var (okMerged, okCpu, _, _) = Measure(k, ad);
        Assert.True(okMerged < MergedTol(k), $"control arm failed: {okMerged}");
        var (merged, cpu, shift, _) = Measure(k, ad, mutant);
        _output.WriteLine($"{k} {mutant}: vs merged {merged:E3} (correct {okMerged:E3}), vs CPU {cpu:E3} (correct {okCpu:E3}), effect {shift:E3}");
        Assert.True(merged > 5 * MergedTol(k), $"{mutant} survived the merged comparison: {merged} vs correct {okMerged}");
    }

    /// <summary>The stage-1 scratch arm: F32 tmp (<c>DOTLLM_LORA_TMP=f32</c>) against the BF16 default, same adapter; both match the merged tower, and the difference is reported (the cost of narrowing tmp).</summary>
    [SkippableTheory, MemberData(nameof(Kinds))]
    public void TmpArms_Bf16Default_AndF32Control_BothMatch(SyntheticVisionTower.Kind k)
    {
        using var ad = Tower(k).Adapter(61, rank: 8, strength: 0.4f);
        var img = Img(k);
        float[] bf16 = Rows(LoadVk(k, BasePath(k)).Encode(img, ad));
        string? prev = Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP");
        float[] f32;
        try
        {
            Environment.SetEnvironmentVariable("DOTLLM_LORA_TMP", "f32");
            f32 = Rows(LoadVk(k, BasePath(k)).Encode(img, ad));
        }
        finally { Environment.SetEnvironmentVariable("DOTLLM_LORA_TMP", prev); }
        double diff = RelRms(bf16, f32);
        _output.WriteLine($"{k}: BF16 tmp vs F32 tmp relRMS {diff:E3}");
        Assert.True(diff < 2e-2, $"BF16 tmp moved the embeddings by {diff} against the F32 tmp");
        Assert.True(diff > 0, "the two tmp arms are identical: the F32 arm did not run");
        Assert.Throws<ArgumentException>(() => VulkanVisionLora.ParseTmp("fp8"));
    }

    [SkippableFact]
    public void QwenVulkanTower_RefusesForeignSites_BlocksOutOfRange_AndWrongShapes_NamingThem()
    {
        var k = SyntheticVisionTower.Kind.Qwen;
        var enc = (VulkanQwenVlVisionEncoder)LoadVk(k, BasePath(k));
        var img = Img(k);
        using var wrongSite = SyntheticVisionTower.Inkling(9, ff: 4096, mid: 4096).Adapter(61, 2, 0.1f, s => s.Site == VisionLoraSites.AttnQ && s.Index == 0);
        Assert.Contains("v.blk.0.attn_q", Assert.Throws<LoraNotSupportedException>(() => enc.Encode(img, wrongSite)).Message, StringComparison.Ordinal);
        using var far = new LoraAdapter("far", 1, 1, ["attn_out"]);
        far.AddVisionWeights(5, VisionLoraSites.AttnOut, new LoraLayerWeights(LoraAdapter.AllocAligned(1152), LoraAdapter.AllocAligned(1152), 1152, 1152));
        Assert.Contains("v.blk.5.attn_out", Assert.Throws<LoraNotSupportedException>(() => enc.Encode(img, far)).Message, StringComparison.Ordinal);
    }

    [SkippableTheory, MemberData(nameof(Kinds))]
    public void AdapterSwap_ReusesNoStaleFactors(SyntheticVisionTower.Kind k)
    {
        // two adapters through the SAME encoder, back to back, then the first again: each result must equal that adapter's own result on a fresh encoder
        var img = Img(k);
        using var a = Tower(k).Adapter(71, 3, 0.4f);
        using var b = Tower(k).Adapter(72, 5, 0.4f);
        var shared = LoadVk(k, BasePath(k));
        float[] a1 = Rows(shared.Encode(img, a)), b1 = Rows(shared.Encode(img, b)), a2 = Rows(shared.Encode(img, a));
        float[] aFresh = Rows(LoadVk(k, BasePath(k)).Encode(img, a)), bFresh = Rows(LoadVk(k, BasePath(k)).Encode(img, b));
        Assert.Equal(aFresh, a1); Assert.Equal(bFresh, b1); Assert.Equal(aFresh, a2);
        Assert.True(RelRms(a1, b1) > SignalFloor, "the two adapters must differ for the swap check to mean anything");
    }

    /// <summary>
    /// #2187 review: an upload that throws part-way must not leave the adapter marked resident. The retry with the SAME instance must either throw or run with every site applied
    /// (here: the fault is cleared, so it must be bit-identical to a fresh encoder and tap exactly the same sites), never silently with the sites uploaded before the failure.
    /// </summary>
    [SkippableTheory, MemberData(nameof(Kinds))]
    public void FailedUpload_PartWay_IsNeverLeftResident_AndTheRetryAppliesEverySite(SyntheticVisionTower.Kind k)
    {
        var img = Img(k);
        using var ad = Tower(k).Adapter(1, rank: 4, strength: 0.4f);
        var freshTaps = new List<string>();
        var fresh = LoadVk(k, BasePath(k)); SetTap(fresh, freshTaps.Add);
        float[] expected = Rows(fresh.Encode(img, ad));
        Assert.True(freshTaps.Count > 3, "fixture must adapt more than 3 sites for a part-way failure to exist");

        var enc = LoadVk(k, BasePath(k));
        int failAt = 3; bool armed = true;
        Action<int> fault = n => { if (armed && n == failAt) throw new IOException("simulated upload failure"); };
        if (enc is VulkanQwenVlVisionEncoder q) q.LoraUploadFault = fault; else ((VulkanInkling2VisionEncoder)enc).LoraUploadFault = fault;
        Assert.Throws<IOException>(() => enc.Encode(img, ad));
        armed = false;
        var taps = new List<string>(); SetTap(enc, taps.Add);
        float[] retry = Rows(enc.Encode(img, ad));
        _output.WriteLine($"{k}: fresh taps {freshTaps.Count}, retry taps {taps.Count}, retry-vs-fresh {RelRms(retry, expected):E3}");
        Assert.Equal(freshTaps.Count, taps.Count);
        Assert.Equal(expected, retry);
    }
}
