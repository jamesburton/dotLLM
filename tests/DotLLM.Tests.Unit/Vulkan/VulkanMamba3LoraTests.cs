using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using F = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Mamba-3 host (#2164): the Vulkan mirror of <c>Mamba3LoraTests</c> on the same two-layer SISO and MIMO fixtures (<see cref="Mamba3LoraFixture"/>). Oracles: the adapter
/// MERGED into the F32 weights of an identical Vulkan model (same kernels, only the delta differs) and the CPU model running the adapter. F32 factors are the tight control; the default F16 factors
/// carry the scale-folded rounding of <c>B</c>, bounded as a fixed floor plus a fraction of the adapter's effect. Mutants (skip in_proj, skip out_proj, wrong layer, applied twice) must each fail.
/// Adapters use the GPU amplitudes (<see cref="Mamba3LoraFixture.GpuInAmp"/>, <see cref="Mamba3LoraFixture.GpuOutAmp"/>) so every single site moves the logits by more than
/// <see cref="Mamba3LoraFixture.GpuMinSiteEffect"/>; each site is checked alone against the merged oracle, the precondition first.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanMamba3LoraTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly List<string> _files = [];
    public VulkanMamba3LoraTests(ITestOutputHelper output) => _out = output;
    public void Dispose() { foreach (string f in _files) try { File.Delete(f); } catch (IOException) { } }

    private const float EffectMin = 1e-3f;
    public static IEnumerable<object[]> Shapes() => [[false], [true]];

    private string Fixture(F.Shape s)
    {
        string p = Path.Combine(Path.GetTempPath(), $"dotllm-vkm3lora-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        _files.Add(p);
        F.WriteFixture(s, p);
        return p;
    }

    private static float[] Copy(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1])).ToArray();

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    /// <summary>Last-token logits of the prompt on a fresh Vulkan model (optionally over merged weights); <paramref name="configure"/> runs before the forward (mutants, formats).</summary>
    private static float[] Gpu(F.Shape s, string path, string spv, ILoraAdapter? adapter, ILoraAdapter? merge = null, Action<VulkanMamba3TransformerModel>? configure = null)
    {
        using var device = VulkanDevice.Create();
        using var sf = SafetensorsFile.Open(path);
        using var weights = F.LoadWeights(s, sf, merge);
        using var m = VulkanMamba3TransformerModel.BuildOnDevice(device, F.Config(s), weights, spv);
        configure?.Invoke(m);
        using ITensor r = m.Forward(F.Prompt, Enumerable.Range(0, F.Prompt.Length).ToArray(), -1, null, adapter);
        return Copy(r);
    }

    /// <summary>The CPU oracle; <paramref name="bf16Tmp"/> rounds the stage-1 tmp to BF16 exactly as the GPU kernels' BF16 mode (the CPU prediction of that mode).</summary>
    private static float[] Cpu(F.Shape s, string path, ILoraAdapter? adapter, bool bf16Tmp = false)
    {
        using var sf = SafetensorsFile.Open(path);
        using var m = Mamba3TransformerModel.FromLoadedWeights(F.Config(s), F.LoadWeights(s, sf), sf);
        m.LoraEmulateBf16Tmp = bf16Tmp;
        using ITensor r = ((IModel)m).Forward(F.Prompt, Enumerable.Range(0, F.Prompt.Length).ToArray(), -1, null, adapter);
        var all = Copy(r);
        return all[^F.Vocab..];
    }

    private static IEnumerable<(int, string)> Sites(string group) => F.AllSites().Where(x => group == "*" || x.Item2 == group);

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void F32Factors_MatchTheMergedWeights_EverySiteAlone_AndEveryGroup(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, spv, null);
        var cases = F.AllSites().Select(x => ($"L{x.Item1} {x.Item2}", (IEnumerable<(int, string)>)new[] { x }))
            .Concat(new[] { "in_proj", "out_proj", "*" }.Select(g => ($"group {g}", Sites(g))));
        var failures = new List<string>();
        foreach (var (name, sites) in cases)
        {
            using var ad = F.Adapter(s, "f32", sites, gpuAmp: true);
            float[] o = Gpu(s, path, spv, null, merge: ad);
            float[] a = Gpu(s, path, spv, ad, configure: m => m.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32);
            float oracleEffect = MaxDiff(o, baseLogits), effect = MaxDiff(a, baseLogits), err = MaxDiff(a, o);
            float bound = 2e-4f + 1e-3f * oracleEffect;
            _out.WriteLine($"mimo={mimo} {name} F32 factors: merged-oracle effect {oracleEffect:G4}, runtime effect {effect:G4}, runtime-vs-merged {err:G3} (bound {bound:G3})");
            // Precondition first: the same-backend merged oracle must see this site; a zero runtime effect is then a dropped site, never a surviving mutant.
            if (oracleEffect <= F.GpuMinSiteEffect) failures.Add($"{name}: PRECONDITION the merged oracle moves the logits by only {oracleEffect} (<= {F.GpuMinSiteEffect})");
            else if (effect <= F.GpuMinSiteEffect * 0.5f) failures.Add($"{name}: the runtime adapter does not apply this site (effect {effect}, merged oracle {oracleEffect})");
            else if (err >= bound) failures.Add($"{name}: runtime LoRA differs from the merged oracle by {err} (bound {bound})");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void F16Factors_Default_MatchTheMergedWeights_AndTheCpuModel(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, spv, null);
        using var ad = F.Adapter(s, "f16", F.AllSites(), gpuAmp: true, narrowToF16: true);
        float[] a = Gpu(s, path, spv, ad);
        float[] o = Gpu(s, path, spv, null, merge: ad), c = Cpu(s, path, ad);
        float effect = MaxDiff(a, baseLogits), errMerged = MaxDiff(a, o), errCpu = MaxDiff(a, c);
        // Bounds: with the GPU recipe's scale 0.25 (a power of two) folding the scale into F16 B is exact on the F16-narrowed factors (measured 0 on the CPU,
        // Mamba3LoraDeltaReferenceTests.GpuSuiteAdapters_MeetEveryGpuPrecondition_WithMargin), so the bounds only cover accumulation order and the shader's F32 math.
        _out.WriteLine($"mimo={mimo} F16 factors: effect {effect:G4}, vs merged {errMerged:G3} (bound {2e-3f + 0.01f * effect:G3}), vs CPU adapter {errCpu:G3} (bound {5e-3f + 0.02f * effect:G3})");
        Assert.True(effect > F.GpuMinSiteEffect, $"the adapter must move the logits (effect {effect})");
        Assert.True(errMerged < 2e-3f + 0.01f * effect, $"vs merged {errMerged}");
        Assert.True(errCpu < 5e-3f + 0.02f * effect, $"vs CPU {errCpu}");
    }

    public static IEnumerable<object[]> Mutants() =>
        new[] { false, true }.SelectMany(m => new[] { "SkipIn", "SkipOut", "WrongLayer", "ApplyTwice" }.Select(x => new object[] { m, x }));

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_ChangesTheLogits_SoTheParityTestsCanFail(bool mimo, string mutant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        using var ad = F.Adapter(s, "m", F.AllSites(), gpuAmp: true);
        float[] baseLogits = Gpu(s, path, spv, null);
        float[] good = Gpu(s, path, spv, ad, configure: m => m.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32);
        float[] bad = Gpu(s, path, spv, ad, configure: m => { m.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32; m.LoraMut = Enum.Parse<VulkanMamba3TransformerModel.LoraMutantVk>(mutant); });
        float effect = MaxDiff(good, baseLogits), moved = MaxDiff(good, bad);
        string? group = mutant switch { "SkipIn" => "in_proj", "SkipOut" => "out_proj", _ => null };
        if (group is not null)
        {
            // Precondition: the skipped site group, merged into the weights alone (same backend, no LoRA code), must move the logits; then a mutant that moves nothing
            // means the runtime never applied that site (the first run's SkipIn "moved 0": in_proj was never uploaded).
            using var only = F.Adapter(s, "only", Sites(group), gpuAmp: true);
            float siteEffect = MaxDiff(Gpu(s, path, spv, null, merge: only), baseLogits);
            _out.WriteLine($"mimo={mimo} {mutant}: the {group} sites alone (merged oracle) move the logits by {siteEffect:G4}");
            Assert.True(siteEffect > F.GpuMinSiteEffect, $"PRECONDITION: the {group} sites alone move the logits by only {siteEffect}");
            Assert.True(effect > 0.5f * F.GpuMinSiteEffect, $"the runtime adapter does not move the logits (effect {effect})");
        }
        _out.WriteLine($"mimo={mimo} {mutant}: effect {effect:G4}, mutant moves the logits by {moved:G4}");
        Assert.True(moved > 2e-4f + 1e-3f * effect, $"{mutant} survived (moved {moved}, effect {effect})");
    }

    // ───────────────────────── per-site rank and scale (#2172, #2207) ─────────────────────────

    // layer 0 in_proj: rank 2; layer 0 out_proj: rank 3 with its own scale 1.5; layer 1: the adapter maximum, rank 5. Adapter-wide alpha / rank = 0.8.
    private static (int Rank, float? Scale) MixedSite((int Layer, string Proj) x)
        => x.Layer == 0 ? (x.Proj == "in_proj" ? (2, (float?)null) : (3, 1.5f)) : (F.Rank, null);

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void PerSiteRankAndScale_MatchTheCpuModel_AndTheMergedWeights(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, spv, null);
        using var ad = F.AdapterPerSite(s, "mixed", MixedSite, alpha: 4f, amp: 2f, narrowToF16: true);
        float[] a = Gpu(s, path, spv, ad);
        float[] o = Gpu(s, path, spv, null, merge: ad), c = Cpu(s, path, ad);
        float effect = MaxDiff(a, baseLogits), errMerged = MaxDiff(a, o), errCpu = MaxDiff(a, c);
        _out.WriteLine($"mimo={mimo} per-site: effect {effect:G4}, vs merged {errMerged:G3}, vs CPU adapter {errCpu:G3}");
        Assert.True(effect > F.GpuMinSiteEffect, $"degenerate fixture: effect {effect}");
        Assert.True(errMerged < 2e-3f + 0.01f * effect, $"per-site rank / scale not honoured: vs merged {errMerged}");
        Assert.True(errCpu < 5e-3f + 0.02f * effect, $"vs CPU {errCpu}");
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void ZeroScaleSite_WithPoisonedFactors_KeepsTheBaseProjection(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, spv, null);
        // every site's own scale is 0 under a non-zero adapter-wide scale, factors NaN: a delta recorded for any of them shows as NaN logits
        using var poisoned = F.AdapterPerSite(s, "poison", _ => (3, 0f), alpha: 3f, poisonZeroScale: true, narrowToF16: true);
        float[] z = Gpu(s, path, spv, poisoned);
        for (int i = 0; i < z.Length; i++) Assert.True(baseLogits[i] == z[i], $"zero-scale site changed logit {i}: {baseLogits[i]} vs {z[i]}");
        // The live site is drawn at amp 12: at amp 2 it moved the logits by only 0.0061 (MIMO) / 0.0419 (SISO), under the 0.05 precondition, on the CPU oracle as well (#2182): a too-weak fixture.
        using var one = F.AdapterPerSite(s, "one", x => (3, x is (1, "out_proj") ? null : 0f), alpha: 3f, amp: 12f, poisonZeroScale: true, narrowToF16: true);
        float[] o = Gpu(s, path, spv, one), c = Cpu(s, path, one);
        float oracleEffect = MaxDiff(c, Cpu(s, path, null)), effect = MaxDiff(o, baseLogits), err = MaxDiff(o, c);
        _out.WriteLine($"mimo={mimo} one live site: CPU oracle effect {oracleEffect:G4}, Vulkan effect {effect:G4}, Vulkan-vs-CPU {err:G3}, NaN {o.Count(float.IsNaN)}");
        Assert.True(oracleEffect > F.GpuMinSiteEffect * 3, $"PRECONDITION: the live site moves the CPU logits by only {oracleEffect}");
        Assert.True(effect > F.GpuMinSiteEffect, $"the live site must move the logits (effect {effect}, CPU oracle {oracleEffect})");
        Assert.True(err < 5e-3f + 0.02f * oracleEffect, $"the live site must match the CPU model (differs by {err})");
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void ZeroScale_IsBitIdentical_AndTheBaseIsUntouched(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        using var device = VulkanDevice.Create();
        using var sf = SafetensorsFile.Open(path);
        using var weights = F.LoadWeights(s, sf);
        using var m = VulkanMamba3TransformerModel.BuildOnDevice(device, F.Config(s), weights, spv);
        int[] pos = Enumerable.Range(0, F.Prompt.Length).ToArray();
        float[] Run(ILoraAdapter? a) { using var r = ((IModel)m).Forward(F.Prompt, pos, -1, null, a); return Copy(r); }
        float[] b = Run(null);
        using var zero = F.Adapter(s, "z", F.AllSites(), gpuAmp: true, alpha: 0f);
        float[] z = Run(zero);
        for (int i = 0; i < b.Length; i++) Assert.True(b[i] == z[i], $"zero-scale adapter changed logit {i}: {b[i]} vs {z[i]}");
        using var live = F.Adapter(s, "l", F.AllSites(), gpuAmp: true);
        Assert.True(MaxDiff(Run(live), b) > EffectMin);
        float[] again = Run(null);
        for (int i = 0; i < b.Length; i++) Assert.True(b[i] == again[i]);
    }

    /// <summary>
    /// #2140 removed the rank cap: ranks 33 and 64 (above the old fused-kernel limit of 32) run on Vulkan and match the merged-weights oracle with F32 factors (so a kernel that
    /// silently truncated the rank loop at 32 would miss part of the delta and fail).
    /// </summary>
    [SkippableTheory]
    [InlineData(false, 33)]
    [InlineData(true, 64)]
    public void AnyRank_MatchesTheMergedWeights(bool mimo, int rank)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, spv, null);
        using var ad = F.Adapter(s, $"r{rank}", F.AllSites(), rank: rank, gpuAmp: true);
        float[] o = Gpu(s, path, spv, null, merge: ad);
        float[] a = Gpu(s, path, spv, ad, configure: m => m.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32);
        float effect = MaxDiff(o, baseLogits), err = MaxDiff(a, o), bound = 2e-4f + 1e-3f * effect;
        _out.WriteLine($"mimo={mimo} rank {rank}: merged-oracle effect {effect:G4}, runtime-vs-merged {err:G3} (bound {bound:G3})");
        Assert.True(effect > F.GpuMinSiteEffect, $"PRECONDITION: the rank-{rank} adapter moves the logits by only {effect}");
        Assert.True(err < bound, $"rank {rank}: runtime LoRA differs from the merged oracle by {err}");
    }

    /// <summary>
    /// #2164 review (LOW): above the old rank cap, the PRODUCT defaults (F16 factors with the scale folded into B, BF16 stage-1 tmp when the device has 16-bit storage) against the
    /// CPU model running the same F16-narrowed factors with the same BF16 tmp rounding (<c>LoraEmulateBf16Tmp</c>); the F32-factor arm above checks the merged oracle.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, 33)]
    [InlineData(true, 64)]
    public void AnyRank_DefaultF16FactorsAndBf16Tmp_MatchTheCpuPrediction(bool mimo, int rank)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        bool bf16Tmp;
        using (var probe = VulkanDevice.Create()) bf16Tmp = probe.NumericFeatures.StorageBuffer16BitAccess;
        var s = F.S(mimo); string path = Fixture(s);
        using var ad = F.Adapter(s, $"r{rank}", F.AllSites(), rank: rank, gpuAmp: true, narrowToF16: true);
        float[] a = Gpu(s, path, spv, ad, configure: m => { m.FactorFormatOverride = null; m.LoraTmpBf16Override = null; });   // the defaults
        float[] cpu = Cpu(s, path, ad, bf16Tmp), cpuF32 = Cpu(s, path, ad), cpuBase = Cpu(s, path, null);
        float effect = MaxDiff(cpuF32, cpuBase), pred = MaxDiff(cpu, cpuF32), err = MaxDiff(a, cpu), bound = 5e-3f + 0.02f * effect;
        _out.WriteLine($"mimo={mimo} rank {rank} defaults (F16 factors, {(bf16Tmp ? "BF16" : "F32 (no 16-bit storage)")} tmp): effect {effect:G4}, CPU BF16 prediction {pred:G3}, Vulkan-vs-CPU {err:G3} (bound {bound:G3})");
        Assert.True(effect > F.GpuMinSiteEffect, $"PRECONDITION: the rank-{rank} adapter moves the logits by only {effect}");
        Assert.True(err < bound, $"rank {rank}: Vulkan defaults differ from the CPU prediction by {err}");
    }

    /// <summary>
    /// #2164 review (HIGH): a batch is admitted whole before any request runs. Request 0 is valid (adapter A on a fresh state s0); request 1 has an unhooked site (<c>norm</c>)
    /// or a state already bound to another adapter. The batch must throw, and s0 must be untouched: unbound, and a later A forward on it equals A on a fresh state.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, "unhooked-site")]
    [InlineData(true, "foreign-bound-state")]
    public void ForwardBatch_RefusedRequest_RunsNoRequest_AndLeavesEveryStateUntouched(bool mimo, string refusal)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        using var device = VulkanDevice.Create();
        using var sf = SafetensorsFile.Open(path);
        using var weights = F.LoadWeights(s, sf);
        using var m = VulkanMamba3TransformerModel.BuildOnDevice(device, F.Config(s), weights, spv);
        using var a = F.Adapter(s, "A", F.AllSites(), gpuAmp: true);
        using var b = F.Adapter(s, "B", F.AllSites(), gpuAmp: true, seed: 99);
        int[] pos = Enumerable.Range(0, F.Prompt.Length).ToArray();
        using var s0 = m.CreateMambaState(); using var s1 = m.CreateMambaState(); using var fresh = m.CreateMambaState();
        ILoraAdapter second = a;
        LoraAdapter? bad = null;
        if (refusal == "unhooked-site")
        {
            bad = new LoraAdapter("bad", F.Rank, F.Alpha, ["x"]);
            bad.AddLayerWeights(0, "norm", new LoraLayerWeights(LoraAdapter.AllocAligned((long)s.Hidden * F.Rank), LoraAdapter.AllocAligned((long)F.Rank * s.Hidden), s.Hidden, s.Hidden));
            second = bad;
        }
        else using (m.ForwardWithAdapter([F.Prompt[0]], [0], -1, null, s1, b)) { }   // s1 now belongs to B
        try
        {
            var ex = Record.Exception(() => ((IModel)m).ForwardBatch(
            [
                new SequenceForwardRequest { TokenIds = F.Prompt, Positions = pos, KvCache = null!, Adapter = a, MambaState = s0 },
                new SequenceForwardRequest { TokenIds = F.Prompt, Positions = pos, KvCache = null!, Adapter = second, MambaState = s1 },
            ], -1));
            _out.WriteLine($"mimo={mimo} {refusal}: {ex?.GetType().Name}: {ex?.Message}");
            Assert.True(ex is LoraNotSupportedException or InvalidOperationException, $"expected a refusal, got {ex?.GetType().Name ?? "none"}");
            Assert.False(((VulkanMamba3State)s0).AdapterBinding.IsBound, "request 0 ran before the batch was refused");
            float[] onS0, onFresh;
            using (var r = m.ForwardWithAdapter(F.Prompt, pos, -1, null, s0, a)) onS0 = Copy(r);
            using (var r = m.ForwardWithAdapter(F.Prompt, pos, -1, null, fresh, a)) onFresh = Copy(r);
            Assert.True(onS0.AsSpan().SequenceEqual(onFresh), "request 0 advanced its state before the batch was refused");
        }
        finally { bad?.Dispose(); }
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Admission_RefusesWhatCannotBeAppliedWhole_AndAcceptsAnyRank(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        using var device = VulkanDevice.Create();
        using var sf = SafetensorsFile.Open(path);
        using var weights = F.LoadWeights(s, sf);
        using var m = VulkanMamba3TransformerModel.BuildOnDevice(device, F.Config(s), weights, spv);
        using var ok = F.Adapter(s, "ok", F.AllSites(), gpuAmp: true);
        m.RequireAdapterAcceptable(ok);
        using var r33 = F.Adapter(s, "r33", F.AllSites(), rank: 33);
        m.RequireAdapterAcceptable(r33);   // #2140: no rank cap (was refused above 32); the forward is checked by AnyRank_MatchesTheMergedWeights
        var bad = new LoraAdapter("bad", F.Rank, F.Alpha, ["x"]);
        bad.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned((long)s.Hidden * F.Rank), LoraAdapter.AllocAligned((long)F.Rank * s.Hidden), s.Hidden, s.Hidden));
        using (bad) Assert.Contains("q_proj", Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(bad)).Message);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void RecurrentState_IsBoundToTheAdapter_AndForwardBatchCarriesIt(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        using var device = VulkanDevice.Create();
        using var sf = SafetensorsFile.Open(path);
        using var weights = F.LoadWeights(s, sf);
        using var m = VulkanMamba3TransformerModel.BuildOnDevice(device, F.Config(s), weights, spv);
        using var ad = F.Adapter(s, "bound", F.AllSites(), gpuAmp: true);
        using var other = F.Adapter(s, "other", F.AllSites(), gpuAmp: true, seed: 99);
        int[] pre = F.Prompt[..4];
        using var st = m.CreateMambaState();
        using (m.ForwardWithAdapter(pre, [0, 1, 2, 3], -1, null, st, ad)) { }
        Assert.Throws<InvalidOperationException>(() => m.ForwardWithAdapter([F.Prompt[4]], [4], -1, null, st, null));
        Assert.Throws<InvalidOperationException>(() => m.ForwardWithAdapter([F.Prompt[4]], [4], -1, null, st, other));
        using (m.ForwardWithAdapter([F.Prompt[4]], [4], -1, null, st, ad)) { }

        // The model-owned state obeys the same rule; a position-0 forward starts a new sequence and may switch.
        using (m.ForwardWithAdapter(pre, [0, 1, 2, 3], -1, null, null, ad)) { }
        Assert.Throws<InvalidOperationException>(() => m.ForwardWithAdapter([F.Prompt[4]], [4], -1, null, null, null));
        using (m.ForwardWithAdapter(pre, [0, 1, 2, 3], -1, null, null, null)) { }

        // ForwardBatch applies each request's own adapter to its own state.
        int[] pos = Enumerable.Range(0, F.Prompt.Length).ToArray();
        using var s1 = m.CreateMambaState(); using var s2 = m.CreateMambaState();
        var outs = ((IModel)m).ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = F.Prompt, Positions = pos, KvCache = null!, Adapter = ad, MambaState = s1 },
            new SequenceForwardRequest { TokenIds = F.Prompt, Positions = pos, KvCache = null!, Adapter = null, MambaState = s2 },
        ], -1);
        try
        {
            float[] viaBatchAdapter = Copy(outs[0]), viaBatchBase = Copy(outs[1]);
            float[] direct = Gpu(s, path, spv, ad), baseDirect = Gpu(s, path, spv, null);
            Assert.True(MaxDiff(viaBatchAdapter, direct) < 1e-4f, "ForwardBatch dropped or mis-applied request 0's adapter");
            Assert.True(MaxDiff(viaBatchBase, baseDirect) < 1e-4f, "ForwardBatch leaked request 0's adapter into request 1");
            Assert.True(MaxDiff(viaBatchAdapter, viaBatchBase) > EffectMin);
        }
        finally { foreach (var t in outs) t.Dispose(); }
    }
}
