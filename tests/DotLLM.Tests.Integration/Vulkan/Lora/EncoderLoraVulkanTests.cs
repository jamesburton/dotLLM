using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vulkan.Lora;

/// <summary>
/// Runtime LoRA on the Vulkan embedding encoders (#2163): <see cref="VulkanBertEncoderModel"/> (BERT, nomic-bert) and <see cref="VulkanGemmaEmbeddingModel"/> (EmbeddingGemma), F16 activations,
/// F16 factors, fused F16-activation delta kernels (<c>lora_delta_*_a16</c>, BF16 stage-1 tmp by default). Three oracles on the SAME F16-weight fixture bytes: the CPU model with the adapter
/// (<c>BertEncoderModel</c> / <c>TransformerModel</c>), the Vulkan model with <c>(alpha / rank) A B</c> merged into its weights, and the un-adapted model (the delta must be visible). Rank 5 and 40
/// (the old Vulkan cap was 32); a zero-scale adapter is bit-identical to the base; every hook class has a mutant that the same comparison must detect.
/// </summary>
[Trait("Category", "GPU")]
[Collection(GpuCollection.Name)]
public sealed class EncoderLoraVulkanTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-enc-lora-vk-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _owned = [];
    private int _n;

    public EncoderLoraVulkanTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        foreach (var d in Enumerable.Reverse(_owned)) d.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch { /* best effort */ }
    }

    public static IEnumerable<object[]> Flavours() =>
    [
        [nameof(SyntheticEncoderGguf.Bert)],
        [nameof(SyntheticEncoderGguf.NomicBert)],
        [nameof(SyntheticEncoderGguf.GemmaEmbedding)],
    ];

    private static SyntheticEncoderGguf.Dims DimsOf(string name) => name switch
    {
        nameof(SyntheticEncoderGguf.Bert) => SyntheticEncoderGguf.Bert,
        nameof(SyntheticEncoderGguf.NomicBert) => SyntheticEncoderGguf.NomicBert,
        _ => SyntheticEncoderGguf.GemmaEmbedding,
    };

    private static readonly int[][] Docs =
    [
        [3, 7, 11, 5, 9, 14, 2],
        [20, 4, 33, 17],
        [8, 8, 29, 41, 6, 12, 19, 25, 30, 2, 5],
        [44, 1],
    ];

    /// <summary>A CPU model and a Vulkan model over the same F16-weight bytes (optionally with a merged-weights transform).</summary>
    private sealed record Pair(IEmbeddingModel Cpu, IEmbeddingModel Vk, EncoderLoraVk Lora);

    private Pair Load(SyntheticEncoderGguf.Dims d, Func<string, float[], float[]>? transform = null)
    {
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device.");
        string path = Path.Combine(_dir, $"enc{_n++}.gguf");
        SyntheticEncoderGguf.Write(path, d, transform: transform, weightType: QuantizationType.F16);
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var cpu = (IEmbeddingModel)ModelLoader.CreateCpuModelFromGguf(gguf, config, new ThreadingConfig(2, 2));
        _owned.Add((IDisposable)cpu);
        string spv = VulkanModelLoader.ResolveSpvDir();
        IEmbeddingModel vk;
        EncoderLoraVk lora;
        if (d.Arch == "gemma-embedding")
        {
            var g = VulkanGemmaEmbeddingModel.LoadFromGguf(gguf, config, spv);
            g.RawHiddenForTests = true;
            vk = g; lora = g.Lora;
        }
        else
        {
            var b = VulkanBertEncoderModel.LoadFromGguf(gguf, config, spv);
            vk = b; lora = b.Lora;
        }
        _owned.Add((IDisposable)vk);
        return new Pair(cpu, vk, lora);
    }

    private static unsafe float[] Hidden(IEmbeddingModel m, int hiddenSize, int[] tokens, ILoraAdapter? adapter)
    {
        var pos = Enumerable.Range(0, tokens.Length).ToArray();
        using var t = m.ForwardHidden(tokens, pos, 0, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, tokens.Length * hiddenSize).ToArray();
    }

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
        return Math.Sqrt(num / den);
    }

    private const int H = SyntheticEncoderGguf.Hidden;

    /// <summary>Largest relL2 over the documents of <paramref name="got"/> against <paramref name="want"/>.</summary>
    private static double Worst(Func<int[], float[]> got, Func<int[], float[]> want) => Docs.Max(doc => RelL2(got(doc), want(doc)));

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void VulkanAdapter_MatchesCpuAdapter_AndTheMergedWeightsModel_AtRank5And40(string flavour)
    {
        var d = DimsOf(flavour);
        var plain = Load(d);
        foreach (int rank in new[] { 5, 40 })
        {
            using var adapter = SyntheticEncoderGguf.BuildAdapter(d, rank, alpha: 1.5f * rank + 1, seed: 7u + (uint)rank);
            var merged = Load(d, SyntheticEncoderGguf.MergeTransform(adapter, d));
            long before = plain.Lora.SiteDispatches;

            double floor = Worst(t => Hidden(plain.Vk, H, t, null), t => Hidden(plain.Cpu, H, t, null));                          // F16-activation floor, no adapter
            double moved = Worst(t => Hidden(plain.Vk, H, t, null), t => Hidden(merged.Vk, H, t, null));                          // how far the adapter moves the Vulkan output
            double vsCpu = Worst(t => Hidden(plain.Vk, H, t, adapter), t => Hidden(plain.Cpu, H, t, adapter));
            double vsMerged = Worst(t => Hidden(plain.Vk, H, t, adapter), t => Hidden(merged.Vk, H, t, null));
            _out.WriteLine($"{flavour} rank {rank}: base vk-vs-cpu floor {floor:E2}; adapter moves the output by {moved:E2}; adapted vk vs cpu-adapted {vsCpu:E2}; adapted vk vs merged-vk {vsMerged:E2}; sites dispatched {plain.Lora.SiteDispatches - before}");
            Assert.True(moved > 0.05, $"the adapter must visibly move the output (relL2 {moved:E2})");
            Assert.True(plain.Lora.SiteDispatches > before, "no delta dispatch was recorded: the hooks did not run");
            Assert.True(vsCpu < Math.Max(4 * floor, 0.02), $"adapted Vulkan vs adapted CPU relL2 {vsCpu:E2} (no-adapter floor {floor:E2})");
            Assert.True(vsMerged < 0.02, $"adapted Vulkan vs merged-weights Vulkan relL2 {vsMerged:E2}");
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void VulkanMixedRankAdapter_MatchesThePerSiteMergedWeights_AndNotTheUniformMerge(string flavour)
    {
        var d = DimsOf(flavour);
        var plain = Load(d);
        using var adapter = SyntheticEncoderGguf.BuildAdapter(d, 9, alpha: 10f, seed: 33u,
            siteRankOf: (layer, proj) => proj switch { "q_proj" => 2, "down_proj" when layer == 1 => 9, _ => 5 });
        var merged = Load(d, SyntheticEncoderGguf.MergeTransform(adapter, d));
        var wrong = Load(d, SyntheticEncoderGguf.MergeTransform(adapter, d, perSite: false));
        double vsMerged = Worst(t => Hidden(plain.Vk, H, t, adapter), t => Hidden(merged.Vk, H, t, null));
        double vsWrong = Worst(t => Hidden(plain.Vk, H, t, adapter), t => Hidden(wrong.Vk, H, t, null));
        _out.WriteLine($"{flavour} mixed rank: adapted vk vs per-site merged {vsMerged:E2}; vs uniform merge {vsWrong:E2}");
        Assert.True(vsMerged < 0.02, $"adapted Vulkan vs per-site merged-weights Vulkan relL2 {vsMerged:E2}");
        Assert.True(vsWrong > 2 * vsMerged && vsWrong > 0.02, $"the uniform merge ({vsWrong:E2}) is not distinguishable from the per-site one ({vsMerged:E2})");
    }

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void NullAndZeroScaleAdapters_AreBitIdenticalToTheBase_OnVulkan(string flavour)
    {
        var d = DimsOf(flavour);
        var p = Load(d);
        using var adapter = SyntheticEncoderGguf.BuildAdapter(d, 5, 8f, seed: 3);
        using var zeroAlpha = SyntheticEncoderGguf.BuildAdapter(d, 5, 0f, seed: 3);
        foreach (var doc in Docs)
        {
            var baseline = Hidden(p.Vk, H, doc, null);
            Assert.Equal(baseline, Hidden(p.Vk, H, doc, new ScaledLoraAdapter(adapter, 0f)));
            Assert.Equal(baseline, Hidden(p.Vk, H, doc, zeroAlpha));
            Assert.NotEqual(baseline, Hidden(p.Vk, H, doc, adapter));
            Assert.Equal(baseline, Hidden(p.Vk, H, doc, null));   // not sticky
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void EachHookClass_HasAMutantTheSameComparisonDetects(string flavour)
    {
        var d = DimsOf(flavour);
        var p = Load(d);
        using var adapter = SyntheticEncoderGguf.BuildAdapter(d, 5, 9f, seed: 21);
        var merged = Load(d, SyntheticEncoderGguf.MergeTransform(adapter, d));
        Func<int[], float[]> want = t => Hidden(merged.Vk, H, t, null);
        double good = Worst(t => Hidden(p.Vk, H, t, adapter), want);
        Assert.True(good < 0.02, $"unmutated relL2 {good:E2}");
        foreach (var mut in new[] { EncoderLoraVk.Mutant.SkipQkv, EncoderLoraVk.Mutant.SkipOutProj, EncoderLoraVk.Mutant.SkipFfn, EncoderLoraVk.Mutant.WrongLayer, EncoderLoraVk.Mutant.SwapQk })
        {
            p.Lora.Mut = mut;
            try
            {
                if (mut == EncoderLoraVk.Mutant.SwapQk && flavour == nameof(SyntheticEncoderGguf.GemmaEmbedding))
                {
                    // GQA: q_proj is [h, nh*hd] and k_proj [h, nkv*hd], so swapping them is a shape the Vulkan hook refuses by name (the guard is correct): assert that exact refusal, not a number.
                    var ex = Assert.Throws<InvalidOperationException>(() => Hidden(p.Vk, H, Docs[0], adapter));
                    Assert.Contains("'k_proj'", ex.Message, StringComparison.Ordinal);
                    Assert.Contains("the base projection is", ex.Message, StringComparison.Ordinal);
                    _out.WriteLine($"{flavour} mutant {mut}: refused by the shape guard ({ex.Message})");
                    continue;
                }
                double bad = Worst(t => Hidden(p.Vk, H, t, adapter), want);
                _out.WriteLine($"{flavour} mutant {mut}: relL2 {bad:E2} (unmutated {good:E2})");
                Assert.True(bad > 0.02 && bad > 5 * good, $"mutant {mut} was NOT detected: relL2 {bad:E2} vs unmutated {good:E2}");
            }
            finally { p.Lora.Mut = EncoderLoraVk.Mutant.None; }
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void TmpStorage_F32AndBf16_BothMatch_AndAdapterSwitchesDoNotLeak(string flavour)
    {
        var d = DimsOf(flavour);
        var p = Load(d);
        using var a1 = SyntheticEncoderGguf.BuildAdapter(d, 5, 9f, seed: 31, name: "one");
        using var a2 = SyntheticEncoderGguf.BuildAdapter(d, 12, 20f, seed: 32, name: "two");
        var m1 = Load(d, SyntheticEncoderGguf.MergeTransform(a1, d));
        var m2 = Load(d, SyntheticEncoderGguf.MergeTransform(a2, d));
        foreach (bool bf16 in new[] { true, false })
        {
            p.Lora.TmpBf16Override = bf16;
            // one, two, one, base, two: each forward must equal its own merged oracle, whatever ran before (descriptor caches and factor buffers are per adapter)
            foreach (var (adapter, oracle) in new (ILoraAdapter?, Pair?)[] { (a1, m1), (a2, m2), (a1, m1), (null, null), (a2, m2) })
            {
                double err = Worst(t => Hidden(p.Vk, H, t, adapter), t => oracle is null ? Hidden(p.Cpu, H, t, null) : Hidden(oracle.Vk, H, t, null));
                _out.WriteLine($"{flavour} tmp {(bf16 ? "bf16" : "f32")} adapter {(adapter?.Name ?? "none")}: relL2 {err:E2}");
                Assert.True(err < 0.02, $"tmp bf16={bf16} adapter {adapter?.Name}: relL2 {err:E2}");
            }
        }
        p.Lora.TmpBf16Override = null;
    }

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void PooledBatch_UnderAnAdapter_MatchesTheCpuPooledEmbedding(string flavour)
    {
        var d = DimsOf(flavour);
        var p = Load(d);
        using var adapter = SyntheticEncoderGguf.BuildAdapter(d, 6, 10f, seed: 41);
        var pooling = PoolingType.Mean;
        var vk = new float[Docs.Length][];
        var cpu = new float[Docs.Length][];
        p.Vk.ForwardHiddenForPooling(Docs, pooling, (i, rows) => vk[i] = Pool(rows, pooling), 0, adapter);
        p.Cpu.ForwardHiddenForPooling(Docs, pooling, (i, rows) => cpu[i] = Pool(rows, pooling), 0, adapter);
        var baseVk = new float[Docs.Length][];
        p.Vk.ForwardHiddenForPooling(Docs, pooling, (i, rows) => baseVk[i] = Pool(rows, pooling), 0);
        for (int i = 0; i < Docs.Length; i++)
        {
            double cos = Cosine(vk[i], cpu[i]), cosBase = Cosine(vk[i], baseVk[i]);
            _out.WriteLine($"{flavour} doc {i}: adapted pooled cosine to cpu-adapted {cos:F6}; to the un-adapted embedding {cosBase:F6}");
            Assert.True(cos > 0.999, $"doc {i}: cosine {cos:F6}");
            Assert.True(cosBase < 0.999, $"doc {i}: the adapter did not change the pooled embedding (cosine {cosBase:F6})");
        }
    }

    /// <summary>
    /// Regression (found by #2202's pooled-batch test, but independent of LoRA): the packed forward slices Q/K/V per document at <c>start * rowBytes</c> and Vulkan descriptor offsets must be
    /// multiples of 256, so a hidden size whose F16 row is not a multiple of 256 bytes (the 64-wide fixtures: 128 B rows; a 312-wide BERT: 624 B) threw "Descriptor offsets must be multiples of 256"
    /// for any pooled batch of two or more documents, with NO adapter. Such models now run one document per forward. Compares the Vulkan pooled embedding with the CPU one, no adapter.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void PooledBatch_WithoutAnAdapter_OnAnUnalignedRowWidth_MatchesCpu(string flavour)
    {
        var d = DimsOf(flavour);
        Assert.False(VulkanBertEncoderModel.PackSlicesAligned(H), "the fixture must have an unaligned F16 row (hidden * 2 bytes not a multiple of 256) for this regression to bite");
        var p = Load(d);
        var pooling = PoolingType.Mean;
        var vk = new float[Docs.Length][];
        var cpu = new float[Docs.Length][];
        p.Vk.ForwardHiddenForPooling(Docs, pooling, (i, rows) => vk[i] = Pool(rows, pooling), 0);
        p.Cpu.ForwardHiddenForPooling(Docs, pooling, (i, rows) => cpu[i] = Pool(rows, pooling), 0);
        for (int i = 0; i < Docs.Length; i++)
        {
            double cos = Cosine(vk[i], cpu[i]);
            _out.WriteLine($"{flavour} doc {i}: pooled cosine to cpu {cos:F6}");
            Assert.True(cos > 0.999, $"doc {i}: cosine {cos:F6}");
        }
    }

    [Theory]
    [InlineData(64, false)]
    [InlineData(128, true)]
    [InlineData(312, false)]
    [InlineData(384, true)]
    [InlineData(768, true)]
    public void PackSlicesAligned_RequiresF16RowsToBeAMultipleOf256Bytes(int hidden, bool aligned)
        => Assert.Equal(aligned, VulkanBertEncoderModel.PackSlicesAligned(hidden));

    private static float[] Pool(ReadOnlySpan<float> rows, PoolingType pooling)
    {
        var v = new float[H];
        int n = rows.Length / H;
        if (n == 1) { rows.CopyTo(v); return v; }
        for (int t = 0; t < n; t++) for (int i = 0; i < H; i++) v[i] += rows[t * H + i] / n;
        return v;
    }

    private static double Cosine(float[] a, float[] b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
        return dot / Math.Sqrt(na * nb);
    }

    [SkippableFact]
    public void Admission_RefusesUnhookedSites_ByName_OnBothVulkanEncoders()
    {
        foreach (var d in new[] { SyntheticEncoderGguf.Bert, SyntheticEncoderGguf.GemmaEmbedding })
        {
            var p = Load(d);
            var model = (IModel)p.Vk;
            Assert.True(model.SupportsRuntimeLora);
            using var bad = new LoraAdapter("bad", 1, 1f, ["x"]);
            bad.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(d.QDim), LoraAdapter.AllocAligned(H), H, d.QDim));
            bad.AddLayerWeights(1, "mlp.shared_expert.up_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(H), LoraAdapter.AllocAligned(H), H, H));
            var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, bad));
            Assert.Contains("layer 1 'mlp.shared_expert.up_proj'", ex.Message);
            Assert.DoesNotContain("layer 0 'q_proj'", ex.Message);
        }
    }
}
