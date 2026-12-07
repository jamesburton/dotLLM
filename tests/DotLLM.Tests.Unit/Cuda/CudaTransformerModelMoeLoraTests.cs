using System.Runtime.InteropServices;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.DenseMoeLoraFixture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Routed-expert, router (<c>mlp.gate</c>), shared-expert and shared-gate-vector LoRA on the CUDA dense host (<see cref="CudaTransformerModel"/>, #2143): the CUDA mirror of the CPU
/// <c>TransformerModelMoeRoutingLoraTests</c>. Two oracles per case: (1) the adapter MERGED into the F32 tensors of an identical CUDA model, with the selected experts of every MoE layer
/// asserted identical (<see cref="CudaMoeFfn.RoutingTap"/>) BEFORE the logits are compared, and (2) the CPU model with the same (F16-narrowed) adapter. A separate test shows the router adapter
/// flips selections; the hook mutants (skipped router, router after top-k, gate after sigmoid, wrong layer, wrong expert, skipped site, dropped scale) must each fail the merged oracle.
/// <b>Not run on the dev host (no NVIDIA GPU, and the RTX 3060 box is shared): the CUDA test list in the PR is for the box owner to route.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaTransformerModelMoeLoraTests : IDisposable
{
    private const float AbsTol = 3e-3f, RelTol = 5e-3f, EffectFrac = 0.004f, MutantFrac = 0.05f, EffectMin = 2e-3f;
    /// <summary>Fixture seed and router scale chosen (by a CPU scan of seeds 1-200 x router scales 2/3/4/6 over every scenario, base / adapter / merged; seed 35 at scale 4 has a smallest gap of 0.138, 2.8x the margin and >100x the drift; <c>DenseMoeCudaFixtureMarginTests</c> re-asserts it) so that in EVERY scenario below, with and without the adapter, the gap between the last selected and the first unselected router logit is at least <see cref="MinRouterGap"/>, well above the CPU-vs-CUDA base drift (9e-4 to 1.3e-3 measured on the RTX 3060): a top-k near-tie can then not be resolved differently by the two hosts.</summary>
    internal const int CudaSeed = 35;
    internal const float RouterScale = 4f;
    internal const float MinRouterGap = 0.05f;
    internal static Fx Mk(bool shared = true) => Fx.Build(CudaSeed, shared, true, RouterScale);

    private const float RouterAmp = 0.5f * RouterScale, GateAmp = 0.5f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6, 9], Pos = [0, 1, 2, 3, 4, 5];
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-densemoe-lora-{Guid.NewGuid():N}");

    public CudaTransformerModelMoeLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }

    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    private static bool Cuda() => OperatingSystem.IsWindows()
        ? NativeLibrary.TryLoad("nvcuda.dll", out nint h) && Free(h) && DeviceOk()
        : NativeLibrary.TryLoad("libcuda.so.1", out nint h2) && Free(h2) && DeviceOk();
    private static bool Free(nint h) { NativeLibrary.Free(h); return true; }
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool DeviceOk() => CudaDevice.IsAvailable();

    private static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    /// <summary>The LAST row of a logits tensor (the row the sampler reads). The CPU host returns one row per input token ([tokens, vocab]), the CUDA host returns only the last ([1, vocab]); the shape is asserted, not assumed.</summary>
    private static float[] LastRow(ITensor t, int expectedRows)
    {
        Assert.Equal(Fx.Vocab, t.Shape[1]);
        Assert.Equal(expectedRows, t.Shape[0]);
        return new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * Fx.Vocab, Fx.Vocab).ToArray();
    }

    private static float MaxDiff(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    private sealed class CpuTap : DotLLM.Cpu.MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    /// <summary>The CPU run records its selected experts through <see cref="DotLLM.Cpu.MoeRoutingProbe"/> (process-global: run the class by itself, as the exact-filter rerun does).</summary>
    private (float[] Logits, List<int[]> Sel) Cpu(Fx fx, ILoraAdapter? adapter, bool decode)
    {
        string path = Path.Combine(_scratch, $"cpu-{Guid.NewGuid():N}.safetensors");
        fx.WriteTo(path);
        var tap = new CpuTap();
        var gap = new DenseMoeMargin.GapSink();
        DotLLM.Cpu.MoeRoutingProbe.Sink = tap;
        DotLLM.Cpu.MoeRoutingProbe.LogitsSink = gap;
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, fx.Config);
            using var kv = new SimpleKvCache(Fx.NumLayers, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
            using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
            float[] r = LastRow(p, Tok.Length);   // the CPU host returns every prompt row
            if (decode) { using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter); r = r.Concat(LastRow(d, 1)).ToArray(); }
            Assert.True(gap.MinGap >= MinRouterGap, $"fixture near-tie: the smallest router top-k gap on the CPU run is {gap.MinGap:E2} < {MinRouterGap}; the CPU-vs-CUDA selection comparison would be at the mercy of the base drift. Choose another CudaSeed / RouterScale (DenseMoeCudaFixtureMarginTests scans them).");
            return (r, tap.Calls);
        }
        finally { DotLLM.Cpu.MoeRoutingProbe.Sink = null; DotLLM.Cpu.MoeRoutingProbe.LogitsSink = null; }
    }

    private (float[] Logits, List<int[]> Sel) Gpu(Fx fx, string ptx, ILoraAdapter? adapter, bool decode, CudaMoeLoraHook.Mutant mutant = CudaMoeLoraHook.Mutant.None, Action<CudaTransformerModel>? inspect = null)
    {
        string path = Path.Combine(_scratch, $"gpu-{Guid.NewGuid():N}.safetensors");
        fx.WriteTo(path);
        var calls = new List<int[]>();
        CudaMoeFfn.RoutingTap = ids => calls.Add(ids);
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = CudaTransformerModel.LoadFromSafetensors(sf, fx.Config, deviceId: 0, ptxDir: ptx);
            m.UseGraphCapture = false;   // the routing tap synchronises the stream
            m.LoraMutation = mutant;
            using var kv = m.CreateKvCache(Fx.MaxSeqLen);
            using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
            float[] r = LastRow(p, 1);   // the CUDA host returns the last row only
            if (decode) { using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter); r = r.Concat(LastRow(d, 1)).ToArray(); }
            inspect?.Invoke(m);
            return (r, calls);
        }
        finally { CudaMoeFfn.RoutingTap = null; }
    }

    private static int SelectionDiffs(List<int[]> a, List<int[]> b)
    {
        Assert.Equal(a.Count, b.Count);
        int diffs = 0;
        for (int c = 0; c < a.Count; c++)
        {
            Assert.Equal(a[c].Length, b[c].Length);
            for (int t = 0; t < a[c].Length; t += Fx.TopK)
                if (!a[c].AsSpan(t, Fx.TopK).ToArray().Order().SequenceEqual(b[c].AsSpan(t, Fx.TopK).ToArray().Order())) diffs++;
        }
        return diffs;
    }

    private void AssertClose(float[] want, float[] got, string what, float effect)
    {
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(float.IsFinite(got[i]), $"{what}: non-finite CUDA logit at {i}");
            float bar = AbsTol + RelTol * MathF.Abs(want[i]) + EffectFrac * effect;
            Assert.True(MathF.Abs(want[i] - got[i]) <= bar, $"{what}: col {i} want={want[i]:F6} cuda={got[i]:F6} |diff|={MathF.Abs(want[i] - got[i]):E3} > {bar:E3}");
        }
    }

    /// <summary>
    /// CUDA-vs-CPU check of the ADAPTER's effect. The CUDA dense host runs F16 activations / attention and F32 MoE staging while the CPU host is F32, so even with no adapter the two differ by a base
    /// drift (~2e-3 per logit on this fixture). Differencing against each backend's own base removes the part of the drift that is the same with and without the adapter, but NOT all of it: the mismatch
    /// tracks the base drift at roughly 0.3-1x (reviewer measurement), because the adapter changes the activations the drift acts on. So the bound is DERIVED from the run's own measured base drift:
    /// <c>floor + 1.5 * baseDrift + 2% of the effect</c> (1.5 = the observed upper ratio 1 with margin), not a picked fraction of the effect.
    /// The selected experts are compared FIRST: a near-tie top-k flip between the two hosts (they differ by the drift) moves a whole expert's contribution and is not a LoRA error; it is reported as such
    /// instead of surfacing as a misleading tolerance miss. The same-backend merged-weights comparison (identical drift in both arms) is the strict oracle: a slot / ordering error cannot hide there.
    /// </summary>
    private void AssertEffectClose(float[] cpuBase, float[] cpuHook, float[] cudaBase, float[] cudaHook, string what, float effect,
        List<int[]>? cpuSel = null, List<int[]>? cudaSel = null)
    {
        if (cpuSel is not null && cudaSel is not null)
            Assert.True(SelectionDiffs(cpuSel, cudaSel) == 0, $"{what}: the CPU and CUDA hosts selected different experts (near-tie top-k flip under the base drift, not a LoRA error): pick a fixture seed without near-ties");
        Assert.Equal(cpuBase.Length, cudaBase.Length);
        float baseDrift = MaxDiff(cpuBase, cudaBase);
        float worst = 0;
        for (int i = 0; i < cpuBase.Length; i++)
        {
            float cpuEffect = cpuHook[i] - cpuBase[i], cudaEffect = cudaHook[i] - cudaBase[i];
            worst = MathF.Max(worst, MathF.Abs(cpuEffect - cudaEffect));
        }
        _out.WriteLine($"{what}: base CPU-vs-CUDA drift {baseDrift:E3}, effect {effect:E3}, worst effect mismatch {worst:E3}");
        float bound = 3e-3f + 1.5f * baseDrift + 0.02f * effect;
        Assert.True(worst <= bound, $"{what}: the adapter's effect differs between CPU and CUDA by {worst:E3} > {bound:E3} (3e-3 + 1.5 x base drift {baseDrift:E3} + 2% of the effect {effect:E3})");
    }

    private static Fx Merged(Fx fx, ILoraAdapter ad) { fx.Merge(ad); return fx; }

    // The adapters of the CPU-comparing / merged-oracle scenarios, built in ONE place so DenseMoeCudaFixtureMarginTests (CPU only) checks the very adapters these tests run.
    internal static LoraAdapter SingleAdapter(int layer, string site)
        => Fx.BuildAdapter($"r-{layer}-{site}", [(layer, site)], rank: 3, alpha: 6f, amplitude: AmpOf(site), narrowToF16: true);

    internal static LoraAdapter SparseAdapter() => Fx.BuildAdapter("experts",
        [(2, "mlp.experts.4.gate_proj"), (2, "mlp.experts.1.up_proj"), (2, "mlp.experts.5.down_proj"),
         (0, "mlp.experts.3.down_proj"), (0, "mlp.experts.0.gate_proj"),
         (3, "mlp.experts.2.up_proj"), (3, "mlp.experts.4.up_proj"), (3, "mlp.experts.1.down_proj")],
        rank: 3, alpha: 6f, amplitude: 0.4f, narrowToF16: true);

    internal static LoraAdapter MoeOnlyAdapter() => Fx.BuildAdapter("all", Fx.AllSites(filter: p => p is not ("q_proj" or "k_proj" or "v_proj" or "o_proj")), rank: 2, alpha: 4f, amplitude: 0.12f, narrowToF16: true);

    internal static LoraAdapter BothAdapter() => Fx.BuildAdapter("both", Fx.AllSites(), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);

    /// <summary>Every (adapter, decode) scenario whose selections are compared across hosts or against a merged model.</summary>
    internal static IEnumerable<(string Name, Func<LoraAdapter> Make, bool Decode)> Scenarios()
    {
        foreach (var c in Cases()) { int l = (int)c[0]; string s = (string)c[1]; yield return ($"single l{l} {s}", () => SingleAdapter(l, s), false); }
        yield return ("sparse", SparseAdapter, false);
        yield return ("all prefill", MoeOnlyAdapter, false);
        yield return ("all decode", MoeOnlyAdapter, true);
        yield return ("both decode", BothAdapter, true);
    }

    public static IEnumerable<object[]> Cases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            yield return [l, Fx.RouterSite];
            yield return [l, Fx.SharedGateVectorSite];
            yield return [l, "mlp.shared_expert.gate_proj"];
            yield return [l, "mlp.shared_expert.up_proj"];
            yield return [l, "mlp.shared_expert.down_proj"];
        }
    }

    internal static float AmpOf(string site) => site == Fx.RouterSite ? RouterAmp : site == Fx.SharedGateVectorSite ? GateAmp : 0.3f;

    /// <summary>One routing / shared site on one layer, alone: the hook matches the merged-weights CUDA model with identical selections AND the CPU oracle; the hook ran at the site.</summary>
    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void SingleSite_MatchesMergedWeightsAndCpu(int layer, string site)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = SingleAdapter(layer, site);
        var baseRun = Gpu(Mk(), ptx!, null, false);
        var merged = Gpu(Merged(Mk(), adapter), ptx!, null, false);
        long applied = 0;
        var hooked = Gpu(Mk(), ptx!, adapter, false, inspect: m => applied = m.StagedMoeLoraHook!.AppliedSites);
        float effect = MaxDiff(baseRun.Logits, merged.Logits);
        _out.WriteLine($"layer {layer} '{site}': effect {effect:E3}, applied {applied}");
        Assert.True(effect > EffectMin, $"the adapter barely moves the merged logits ({effect:E3}); parity would be vacuous");
        Assert.True(applied >= 1, "the CUDA hook never reached the site");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        AssertClose(merged.Logits, hooked.Logits, $"layer {layer} '{site}' vs merged", effect);
        var cpuB = Cpu(Mk(), null, false); var cpuH = Cpu(Mk(), adapter, false);
        AssertEffectClose(cpuB.Logits, cpuH.Logits, baseRun.Logits, hooked.Logits, $"layer {layer} '{site}' vs CPU", effect, cpuH.Sel, hooked.Sel);
    }

    /// <summary>#2228: <c>DOTLLM_LORA_TMP=q8_0</c> is Qwen4-Exp only; the MoE path of the generic CUDA host ignores it (BF16, one-time warning) instead of silently running q8_0.</summary>
    [SkippableFact]
    public void Env_Q8_0_IsIgnored_OnTheGenericMoeHost()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = MoeOnlyAdapter();
        var defaultRun = Gpu(Mk(), ptx!, adapter, false);
        CudaMoeLoraHook.TmpStorage storage = default; bool allow = true; long applied = 0;
        (float[] Logits, List<int[]> Sel) q8Run;
        using (new LoraTmpEnvScope("q8_0"))
            q8Run = Gpu(Mk(), ptx!, adapter, false, inspect: m => { storage = m.StagedMoeLoraHook!.StorageEffective; allow = m.StagedMoeLoraHook.AllowQ8Tmp; applied = m.StagedMoeLoraHook.AppliedSites; });
        Assert.False(allow);
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Bf16, storage);
        Assert.True(applied > 0);
        Assert.Equal(defaultRun.Logits, q8Run.Logits);
    }

    /// <summary>Sparse, out-of-order routed-expert subsets (slot != index) on several layers.</summary>
    [SkippableFact]
    public void SparseOutOfOrderExpertSubsets_MatchMergedWeightsAndCpu()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = SparseAdapter();
        var b = Gpu(Mk(), ptx!, null, false); var merged = Gpu(Merged(Mk(), adapter), ptx!, null, false); var hooked = Gpu(Mk(), ptx!, adapter, false);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, "expert adapter barely visible");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        AssertClose(merged.Logits, hooked.Logits, "sparse experts vs merged", effect);
        var cpuB = Cpu(Mk(), null, false); var cpuH = Cpu(Mk(), adapter, false);
        AssertEffectClose(cpuB.Logits, cpuH.Logits, b.Logits, hooked.Logits, "sparse experts vs CPU", effect, cpuH.Sel, hooked.Sel);
    }

    /// <summary>Precondition that makes the router tests discriminating: the router adapter really changes which experts are selected.</summary>
    [SkippableFact]
    public void RouterAdapter_ChangesTheSelectedExperts()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = Fx.BuildAdapter("routers", Fx.RouterSites(), rank: 3, alpha: 6f, amplitude: RouterAmp, narrowToF16: true);
        int flips = SelectionDiffs(Gpu(Mk(), ptx!, null, false).Sel, Gpu(Mk(), ptx!, adapter, false).Sel);
        Assert.True(flips >= 3, $"only {flips} selections flipped: the router tests could not tell 'applied before top-k' from 'applied after'");
    }

    /// <summary>Every site (experts, router, shared expert and gate) in one adapter: prefill, and prefill + a KV decode step.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllSites_MatchMergedWeightsAndCpu(bool decode)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = MoeOnlyAdapter();
        var b = Gpu(Mk(), ptx!, null, decode); var merged = Gpu(Merged(Mk(), adapter), ptx!, null, decode); var hooked = Gpu(Mk(), ptx!, adapter, decode);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        AssertClose(merged.Logits, hooked.Logits, "all sites vs merged", effect);
        var cpuB = Cpu(Mk(), null, decode); var cpuH = Cpu(Mk(), adapter, decode);
        AssertEffectClose(cpuB.Logits, cpuH.Logits, b.Logits, hooked.Logits, "all sites vs CPU", effect, cpuH.Sel, hooked.Sel);
    }

    /// <summary>Attention and MoE sites together (the F16 cuBLAS attention hook and the MoE hook in one forward).</summary>
    [SkippableFact]
    public void AttentionAndMoeSitesTogether_MatchMergedWeights()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = BothAdapter();
        var b = Gpu(Mk(), ptx!, null, true); var merged = Gpu(Merged(Mk(), adapter), ptx!, null, true); var hooked = Gpu(Mk(), ptx!, adapter, true);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        AssertClose(merged.Logits, hooked.Logits, "attention + MoE vs merged", effect);
    }

    /// <summary>A zero-scale adapter leaves the logits bit-identical to the base (the decomposed gate path is not taken at scale 0).</summary>
    [SkippableFact]
    public void ZeroScaleAdapter_IsBitIdenticalToTheBase()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var zero = Fx.BuildAdapter("zero", Fx.AllSites(filter: p => p is not ("q_proj" or "k_proj" or "v_proj" or "o_proj")), rank: 2, alpha: 0f);
        Assert.Equal(Gpu(Mk(), ptx!, null, false).Logits.Select(BitConverter.SingleToInt32Bits), Gpu(Mk(), ptx!, zero, false).Logits.Select(BitConverter.SingleToInt32Bits));
    }

    public static IEnumerable<object[]> Mutants()
    {
        yield return [CudaMoeLoraHook.Mutant.SkipRouting, Fx.RouterSite];
        yield return [CudaMoeLoraHook.Mutant.RouterAfterTopk, Fx.RouterSite];
        yield return [CudaMoeLoraHook.Mutant.WrongLayer, Fx.RouterSite];
        yield return [CudaMoeLoraHook.Mutant.SkipRouting, Fx.SharedGateVectorSite];
        yield return [CudaMoeLoraHook.Mutant.GateAfterSigmoid, Fx.SharedGateVectorSite];
        yield return [CudaMoeLoraHook.Mutant.WrongLayer, Fx.SharedGateVectorSite];
        yield return [CudaMoeLoraHook.Mutant.WrongLayer, "mlp.shared_expert.down_proj"];
        yield return [CudaMoeLoraHook.Mutant.WrongExpert, "mlp.experts.2.down_proj"];
        yield return [CudaMoeLoraHook.Mutant.WrongExpert, "mlp.experts.5.gate_proj"];
        yield return [CudaMoeLoraHook.Mutant.SkipAll, "mlp.experts.2.up_proj"];
        yield return [CudaMoeLoraHook.Mutant.DropScale, "mlp.experts.3.up_proj"];
    }

    /// <summary>Every hook mutant must visibly break the merged-weights oracle (a surviving mutant would mean the suite cannot tell a right site from a wrong one).</summary>
    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutants_AreCaughtByTheMergedOracle(CudaMoeLoraHook.Mutant mutant, string site)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        const int layer = 1;
        using var adapter = Fx.BuildAdapter($"m-{site}", [(layer, site)], rank: 3, alpha: 6f, amplitude: AmpOf(site) < 0.4f ? 0.4f : AmpOf(site), narrowToF16: true);
        var baseRun = Gpu(Mk(), ptx!, null, false);
        var merged = Gpu(Merged(Mk(), adapter), ptx!, null, false);
        var mutated = Gpu(Mk(), ptx!, adapter, false, mutant);
        float effect = MaxDiff(baseRun.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"fixture: the mutant site '{site}' (layer {layer}) has no effect (merged-vs-base max logit change {effect:E2} <= {EffectMin:E0}); the site is not routed to enough in this prompt, so the mutant could not be told apart. DenseMoeCudaFixtureMarginTests asserts this on the CPU.");
        float dev = MaxDiff(merged.Logits, mutated.Logits);
        _out.WriteLine($"{mutant} on '{site}': effect {effect:E3}, deviation from the merged oracle {dev:E3}, selection diffs {SelectionDiffs(merged.Sel, mutated.Sel)}");
        Assert.True(dev > MutantFrac * effect || SelectionDiffs(merged.Sel, mutated.Sel) > 0, $"mutant {mutant} on '{site}' survived: deviation {dev:E3} vs effect {effect:E3}");
    }

    /// <summary>A wrong-width router factor is refused before any device work; so is a shared site on a model without a shared expert.</summary>
    [SkippableFact]
    public void Admission_RefusesWrongShapesAndMissingParts()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string path = Path.Combine(_scratch, "adm.safetensors");
        var fx = Mk(shared: false);
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, fx.Config, deviceId: 0, ptxDir: ptx);
        using var ok = Fx.BuildAdapter("ok", Fx.AllSites(shared: false), 2, 4f);
        LoraAdmission.EnsureSupported(m, ok);
        m.RequireAdapterAcceptable(ok);
        foreach (string site in new[] { Fx.SharedGateVectorSite, "mlp.shared_expert.up_proj" })
        {
            using var bad = new LoraAdapter("bad", 2, 4f, ["fixture"]);
            var (i, o) = Fx.DimsOf(site);
            bad.AddLayerWeights(1, site, new LoraLayerWeights(LoraAdapter.AllocAligned((long)o * 2), LoraAdapter.AllocAligned(2L * i), i, o));
            var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(bad));
            Assert.Contains(site, ex.Message);
        }
        using var wrong = new LoraAdapter("wrong", 2, 4f, ["fixture"]);
        wrong.AddLayerWeights(1, Fx.RouterSite, new LoraLayerWeights(LoraAdapter.AllocAligned((long)(Fx.NumExperts + 1) * 2), LoraAdapter.AllocAligned(2L * Fx.Hidden), Fx.Hidden, Fx.NumExperts + 1));
        Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(wrong));
    }
}
