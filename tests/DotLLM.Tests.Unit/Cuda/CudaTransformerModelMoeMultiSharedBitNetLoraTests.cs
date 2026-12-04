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
using BN = DotLLM.Tests.Unit.Models.Architectures.BitNetMoeLoraTests;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// CUDA mirror of the CPU <c>TransformerModelMoeMultiSharedLoraTests</c> and <c>BitNetMoeLoraTests</c> (#2143): LoRA on a MoE layer with SEVERAL shared experts through the fused HF sites
/// <c>mlp.shared_experts.{gate,up,down}_proj</c> (width n*sI, expert k = slice k), and on BitNet I2_S MoE layers (router before bias + top-k, routed experts after the ternary GEMM, before
/// relu²·GLU / Sub-LN / the router weight).
/// <para>
/// Oracles. Multi-shared: the adapter MERGED into the per-expert F32 tensors of an identical CUDA model (selected experts asserted identical through <see cref="CudaMoeFfn.RoutingTap"/> first) and the
/// CPU model with the same F16-narrowed adapter. BitNet (ternary experts cannot be merged: the loader re-quantises them): the CPU hook, itself validated against an independent double-precision
/// reference by <c>BitNetMoeLoraTests</c>, plus the router merged into the F32 router tensor of a second file.
/// Hook mutants (wrong slice, wrong expert, wrong layer, skipped, dropped scale, router after top-k) must each fail.
/// <b>Not run on the dev host (no NVIDIA GPU, and the RTX 3060 box is shared): the class list in the PR is for the box owner.</b>
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaTransformerModelMoeMultiSharedBitNetLoraTests : IDisposable
{
    private const float AbsTol = 3e-3f, RelTol = 5e-3f, EffectFrac = 0.004f, MutantFrac = 0.05f, EffectMin = 2e-3f;
    private const int NShared = 3;
    private static readonly int[] Tok = [3, 1, 4, 2, 6, 9], Pos = [0, 1, 2, 3, 4, 5];
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-multishared-bitnet-lora-{Guid.NewGuid():N}");

    public CudaTransformerModelMoeMultiSharedBitNetLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }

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

    /// <summary>The LAST row of a logits tensor. The CPU host returns one row per input token, the CUDA host only the last; the shape is asserted, not assumed.</summary>
    private static float[] LastRow(ITensor t, int expectedRows, int vocab)
    {
        Assert.Equal(vocab, t.Shape[1]);
        Assert.Equal(expectedRows, t.Shape[0]);
        return new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab).ToArray();
    }

    private static float MaxDiff(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    private static int SelectionDiffs(List<int[]> a, List<int[]> b, int topK)
    {
        Assert.Equal(a.Count, b.Count);
        int diffs = 0;
        for (int c = 0; c < a.Count; c++)
        {
            Assert.Equal(a[c].Length, b[c].Length);
            for (int t = 0; t < a[c].Length; t += topK)
                if (!a[c].AsSpan(t, topK).ToArray().Order().SequenceEqual(b[c].AsSpan(t, topK).ToArray().Order())) diffs++;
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

    /// <summary>Compares the adapter's EFFECT (hook - base) on CUDA with the same effect on the CPU, so the base CPU-vs-CUDA F32/F16 drift cancels instead of loosening a bound.</summary>
    private void AssertEffectClose(float[] cpuBase, float[] cpuHook, float[] cudaBase, float[] cudaHook, string what, float effect, float driftFactor = 0f)
    {
        Assert.Equal(cpuBase.Length, cudaBase.Length);
        float worst = 0;
        for (int i = 0; i < cpuBase.Length; i++)
            worst = MathF.Max(worst, MathF.Abs((cpuHook[i] - cpuBase[i]) - (cudaHook[i] - cudaBase[i])));
        _out.WriteLine($"{what}: base CPU-vs-CUDA drift {MaxDiff(cpuBase, cudaBase):E3}, effect {effect:E3}, worst effect mismatch {worst:E3}");
        // BitNet: the CPU runs the W2A8 tier (int8-quantised activations feed the ternary GEMMs) while CUDA runs F32 activations, so the base forwards differ by ~5e-2 (measured on the 3060) and the same
        // activation quantisation re-digitises the adapter's delta on the CPU side: the effect mismatch scales with the measured base drift, hence the bound AbsTol + driftFactor x drift + 5% effect (as in the dense MoE suite).
        float bound = AbsTol + driftFactor * MaxDiff(cpuBase, cudaBase) + 0.05f * effect;
        Assert.True(worst <= bound, $"{what}: the adapter's effect differs between CPU and CUDA by {worst:E3} (bound {bound:E3} = {AbsTol:E3} + {driftFactor} x base drift + 5% of the effect {effect:E3})");
    }

    // ───────────────────────────── several shared experts (fused sites) ─────────────────────────────

    private (float[] Logits, List<int[]> Sel) CpuDense(Fx fx, ILoraAdapter? adapter, bool decode)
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
            float[] r = LastRow(p, Tok.Length, Fx.Vocab);   // CPU: every prompt row
            if (decode) { using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter); r = r.Concat(LastRow(d, 1, Fx.Vocab)).ToArray(); }
            AssertGap(gap);
            return (r, tap.Calls);
        }
        finally { DotLLM.Cpu.MoeRoutingProbe.Sink = null; DotLLM.Cpu.MoeRoutingProbe.LogitsSink = null; }
    }

    private (float[] Logits, List<int[]> Sel) GpuDense(Fx fx, string ptx, ILoraAdapter? adapter, bool decode, CudaMoeLoraHook.Mutant mutant = CudaMoeLoraHook.Mutant.None, Action<CudaTransformerModel>? inspect = null)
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
            float[] r = LastRow(p, 1, Fx.Vocab);   // CUDA: last row only
            if (decode) { using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter); r = r.Concat(LastRow(d, 1, Fx.Vocab)).ToArray(); }
            inspect?.Invoke(m);
            return (r, calls);
        }
        finally { CudaMoeFfn.RoutingTap = null; }
    }

    private static LoraAdapter Fused(string name, IEnumerable<(int Layer, string Proj)> sites, float amp = 0.3f, int rank = 3, float alpha = 6f)
        => Fx.BuildAdapter(name, sites, rank, alpha, amplitude: amp, narrowToF16: true, sharedExperts: NShared);

    private static Fx Build() => Fx.Build(MultiSharedBitNetFixtureMarginTests.DenseSeed, true, true, MultiSharedBitNetFixtureMarginTests.DenseScale, NShared);
    private static Fx BuildOne() => Fx.Build(MultiSharedBitNetFixtureMarginTests.DenseSeed, true, true, MultiSharedBitNetFixtureMarginTests.DenseScale, 1);
    private static string BnPath(string dir, Func<float[], float[]>? t = null) => BN.BuildModelFile(dir, t, MultiSharedBitNetFixtureMarginTests.BitNetSeed, MultiSharedBitNetFixtureMarginTests.BitNetScale);

    private const float MinRouterGap = MultiSharedBitNetFixtureMarginTests.MinGap;

    private sealed class CpuTap : DotLLM.Cpu.MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    private static void AssertGap(DenseMoeMargin.GapSink gap) => Assert.True(gap.MinGap >= MinRouterGap, $"fixture near-tie: the smallest router top-k gap on the CPU run is {gap.MinGap:E2} < {MinRouterGap}; the CPU-vs-CUDA selection comparison would be at the mercy of the base drift. Re-scan with MultiSharedBitNetFixtureMarginTests.Scan and update its seeds / scales.");

    public static IEnumerable<object[]> FusedCases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            yield return [l, Fx.FusedGate];
            yield return [l, Fx.FusedUp];
            yield return [l, Fx.FusedDown];
        }
    }

    private static IEnumerable<(int Layer, string Proj)> AllFused()
    {
        for (int l = 0; l < Fx.NumLayers; l++) { yield return (l, Fx.FusedGate); yield return (l, Fx.FusedUp); yield return (l, Fx.FusedDown); }
    }

    /// <summary>One fused site on one layer: hook == per-expert merged weights (identical selections) == CPU hook; the hook reached the site.</summary>
    [SkippableTheory]
    [MemberData(nameof(FusedCases))]
    public void FusedSite_MatchesMergedWeightsAndCpu(int layer, string site)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = Fused($"f-{layer}-{site}", [(layer, site)]);
        var baseRun = GpuDense(Build(), ptx!, null, false);
        var mergedFx = Build(); mergedFx.Merge(adapter);
        var merged = GpuDense(mergedFx, ptx!, null, false);
        long applied = 0;
        var hooked = GpuDense(Build(), ptx!, adapter, false, inspect: m => applied = m.StagedMoeLoraHook!.AppliedSites);
        float effect = MaxDiff(baseRun.Logits, merged.Logits);
        _out.WriteLine($"layer {layer} '{site}': effect {effect:E3}, applied {applied}");
        Assert.True(effect > EffectMin, $"the adapter barely moves the merged logits ({effect:E3}); parity would be vacuous");
        Assert.True(applied >= 1, "the CUDA hook never reached the site");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel, Fx.TopK));
        AssertClose(merged.Logits, hooked.Logits, $"layer {layer} '{site}' vs merged", effect);
        var cpuBase = CpuDense(Build(), null, false); var cpuHook = CpuDense(Build(), adapter, false);
        Assert.Equal(0, SelectionDiffs(cpuHook.Sel, hooked.Sel, Fx.TopK));
        AssertEffectClose(cpuBase.Logits, cpuHook.Logits, baseRun.Logits, hooked.Logits, $"layer {layer} '{site}' vs CPU", effect);
    }

    /// <summary>All fused sites + router + sparse out-of-order experts in one adapter, prefill and prefill + KV decode.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void FusedSharedRouterAndExperts_Together_MatchMergedWeightsAndCpu(bool decode)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        var sites = new List<(int, string)>(AllFused())
        {
            (1, Fx.RouterSite), (3, Fx.RouterSite),
            (2, "mlp.experts.4.gate_proj"), (2, "mlp.experts.1.up_proj"), (0, "mlp.experts.3.down_proj"), (3, "mlp.experts.2.up_proj"),
        };
        using var adapter = Fused("mix", sites, amp: 0.25f);
        var b = GpuDense(Build(), ptx!, null, decode);
        var mergedFx = Build(); mergedFx.Merge(adapter);
        var merged = GpuDense(mergedFx, ptx!, null, decode); var hooked = GpuDense(Build(), ptx!, adapter, decode);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"fused mix (decode={decode}): effect {effect:E3} <= {EffectMin:E1}; the adapter does not move the merged logits");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel, Fx.TopK));
        AssertClose(merged.Logits, hooked.Logits, "fused mix vs merged", effect);
        var cpuBase = CpuDense(Build(), null, decode); var cpuHook = CpuDense(Build(), adapter, decode);
        Assert.Equal(0, SelectionDiffs(cpuHook.Sel, hooked.Sel, Fx.TopK));
        AssertEffectClose(cpuBase.Logits, cpuHook.Logits, b.Logits, hooked.Logits, "fused mix vs CPU", effect);
    }

    /// <summary>The HF DeepSeek spelling on a layer the loader already fused into ONE shared expert (n = 1): the plural site is that expert's own projection.</summary>
    [SkippableFact]
    public void PluralName_OnAnAlreadyFusedSingleSharedExpert_MatchesMergedWeights()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = Fx.BuildAdapter("plural-on-one", AllFused(), 3, 6f, amplitude: 0.2f, narrowToF16: true, sharedExperts: 1);
        var b = GpuDense(BuildOne(), ptx!, null, false);
        var mergedFx = BuildOne(); mergedFx.Merge(adapter);
        var merged = GpuDense(mergedFx, ptx!, null, false); var hooked = GpuDense(BuildOne(), ptx!, adapter, false);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"plural-on-one: effect {effect:E3} <= {EffectMin:E1}");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel, Fx.TopK));
        AssertClose(merged.Logits, hooked.Logits, "plural-on-one vs merged", effect);
    }

    public static IEnumerable<object[]> FusedMutants()
    {
        yield return [CudaMoeLoraHook.Mutant.WrongSharedSlice, Fx.FusedGate];
        yield return [CudaMoeLoraHook.Mutant.WrongSharedSlice, Fx.FusedUp];
        yield return [CudaMoeLoraHook.Mutant.WrongSharedSlice, Fx.FusedDown];   // the DOWN input-column block of the wrong shared expert
        yield return [CudaMoeLoraHook.Mutant.WrongLayer, Fx.FusedGate];
        yield return [CudaMoeLoraHook.Mutant.WrongLayer, Fx.FusedDown];
        yield return [CudaMoeLoraHook.Mutant.SkipAll, Fx.FusedDown];
        yield return [CudaMoeLoraHook.Mutant.SkipNonExpert, Fx.FusedUp];
        yield return [CudaMoeLoraHook.Mutant.DropScale, Fx.FusedDown];
    }

    /// <summary>Every hook mutant on a fused site visibly breaks the merged oracle (the down-site slice order is covered by the SkipAll / WrongLayer / DropScale arms and the CPU wrong-slice mutants).</summary>
    [SkippableTheory]
    [MemberData(nameof(FusedMutants))]
    public void FusedMutants_AreCaughtByTheMergedOracle(CudaMoeLoraHook.Mutant mutant, string site)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        const int layer = 1;
        using var adapter = Fused($"m-{site}", [(layer, site)], amp: 0.4f);
        var baseRun = GpuDense(Build(), ptx!, null, false);
        var mergedFx = Build(); mergedFx.Merge(adapter);
        var merged = GpuDense(mergedFx, ptx!, null, false);
        var mutated = GpuDense(Build(), ptx!, adapter, false, mutant);
        float effect = MaxDiff(baseRun.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"mutant {mutant} on {site}: effect {effect:E3} <= {EffectMin:E1}; the precondition (a live site) failed");
        float dev = MaxDiff(merged.Logits, mutated.Logits);
        _out.WriteLine($"{mutant} on '{site}': effect {effect:E3}, deviation from the merged oracle {dev:E3}");
        Assert.True(dev > MutantFrac * effect, $"mutant {mutant} on '{site}' survived: deviation {dev:E3} vs effect {effect:E3}");
    }

    /// <summary>Admission on the CUDA model: fused sites accepted on the several-shared layers; singular names, wrong widths and a model without shared experts are refused by name.</summary>
    [SkippableFact]
    public void Admission_AcceptsFusedSites_AndRefusesTheRest()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        var fx = Build();
        string path = Path.Combine(_scratch, "adm.safetensors"); fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, fx.Config, deviceId: 0, ptxDir: ptx);
        using var ok = Fused("ok", AllFused());
        m.RequireAdapterAcceptable(ok);
        using var singular = Fx.BuildAdapter("singular", [(1, "mlp.shared_expert.up_proj")], 2, 4f);
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(singular));
        Assert.Contains("mlp.shared_expert.up_proj", ex.Message);
        using var wrong = Fx.BuildAdapter("wrong", [(1, Fx.FusedGate)], 2, 4f, sharedExperts: 2);
        Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(wrong));
        using var narrow = Fx.BuildAdapter("narrow", [(1, Fx.FusedDown)], 2, 4f, sharedExperts: 1);   // width sI on a 3 x sI layer
        Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(narrow));
        using var both = Fx.BuildAdapter("both", [(1, "mlp.shared_expert.up_proj"), (1, Fx.FusedUp)], 2, 4f, sharedExperts: 1);   // both spellings of one projection (also refused by the singular rule on a 3-expert layer)
        Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(both));
    }

    // ───────────────────────────── BitNet I2_S MoE ─────────────────────────────

    private (float[] Logits, List<int[]> Sel) CpuBitNet(string path, ILoraAdapter? adapter)
    {
        var tap = new CpuTap();
        var gap = new DenseMoeMargin.GapSink();
        DotLLM.Cpu.MoeRoutingProbe.Sink = tap;
        DotLLM.Cpu.MoeRoutingProbe.LogitsSink = gap;
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, BN.ModelConfig());
            using ITensor p = m.Forward(BN.Tok, BN.Pos, -1, null, adapter);
            AssertGap(gap);
            return (LastRow(p, BN.Tok.Length, BN.MVocab), tap.Calls);   // CPU: every prompt row
        }
        finally { DotLLM.Cpu.MoeRoutingProbe.Sink = null; DotLLM.Cpu.MoeRoutingProbe.LogitsSink = null; }
    }

    private (float[] Logits, List<int[]> Sel) GpuBitNet(string path, string ptx, ILoraAdapter? adapter, CudaMoeLoraHook.Mutant mutant = CudaMoeLoraHook.Mutant.None, Action<CudaTransformerModel>? inspect = null)
    {
        var calls = new List<int[]>();
        CudaMoeFfn.RoutingTap = ids => calls.Add(ids);
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = CudaTransformerModel.LoadFromSafetensors(sf, BN.ModelConfig(), deviceId: 0, ptxDir: ptx);
            m.UseGraphCapture = false;
            m.LoraMutation = mutant;
            using ITensor p = m.Forward(BN.Tok, BN.Pos, deviceId: 0, kvCache: null, adapter);
            var r = LastRow(p, 1, BN.MVocab);
            inspect?.Invoke(m);
            return (r, calls);
        }
        finally { CudaMoeFfn.RoutingTap = null; }
    }

    /// <summary>Router + experts on the BitNet MoE layer: the CUDA hook equals the CPU hook (validated against the independent reference by BitNetMoeLoraTests); the hook reached the layer.</summary>
    [SkippableTheory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void BitNet_Hook_MatchesTheCpuHook_WithTheSameSelections(bool router, bool experts)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string path = BnPath(_scratch);
        using var adapter = MultiSharedBitNetFixtureMarginTests.BitNetAdapter("bn", router, experts);
        var baseCpu = CpuBitNet(path, null);
        var cpu = CpuBitNet(path, adapter);
        long applied = 0;
        var gpu = GpuBitNet(path, ptx!, adapter, inspect: m => applied = m.StagedMoeLoraHook!.AppliedSites);
        float effect = MaxDiff(baseCpu.Logits, cpu.Logits);
        _out.WriteLine($"router={router} experts={experts}: CPU effect {effect:E3}, applied {applied}");
        Assert.True(effect > 1e-3f, $"BitNet hook router={router} experts={experts}: CPU effect {effect:E3} <= 1e-3; parity would be vacuous");
        Assert.True(applied >= 1, "the CUDA hook never reached the BitNet MoE layer");
        Assert.Equal(0, SelectionDiffs(cpu.Sel, gpu.Sel, BN.MTopK));   // identical selections, asserted before the logits
        var gpuBase = GpuBitNet(path, ptx!, null);
        AssertEffectClose(baseCpu.Logits, cpu.Logits, gpuBase.Logits, gpu.Logits, $"BitNet router={router} experts={experts}", effect, driftFactor: 1.5f);
        Assert.True(MaxDiff(gpuBase.Logits, gpu.Logits) > 0.25f * effect, "the CUDA adapter forward barely differs from the CUDA base forward");
    }

    /// <summary>The router adapter on the BitNet layer equals the router MERGED into the F32 router tensor of a second file, selections identical, and it really flips a selection.</summary>
    [SkippableFact]
    public void BitNet_RouterAdapter_MatchesMergedRouter_AndFlipsSelections()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string basePath = BnPath(_scratch);
        using var adapter = BN.MakeAdapter("router", MultiSharedBitNetFixtureMarginTests.BitNetSites(true, false), amp: 0.4f, routerAmp: MultiSharedBitNetFixtureMarginTests.BitNetRouterAmp, narrowToF16: true);
        string mergedPath = BnPath(_scratch, gate => MergeRouter(gate, adapter));
        var b = GpuBitNet(basePath, ptx!, null);
        var merged = GpuBitNet(mergedPath, ptx!, null);
        var hooked = GpuBitNet(basePath, ptx!, adapter);
        Assert.True(SelectionDiffs(b.Sel, hooked.Sel, BN.MTopK) >= 1, "the router adapter flips no selection: the placement is untested");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel, BN.MTopK));
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > 1e-3f, $"BitNet router vs merged: effect {effect:E3} <= 1e-3");
        AssertClose(merged.Logits, hooked.Logits, "BitNet router vs merged", effect);
    }

    private static float[] MergeRouter(float[] gate, ILoraAdapter ad)
    {
        var r = (float[])gate.Clone();
        var w = ad.GetLayerWeights(1, "mlp.gate")!.Value;
        float scale = ad.Alpha / ad.Rank;
        float* A = (float*)w.AHandle, B = (float*)w.BHandle;
        for (int e = 0; e < w.OutputDim; e++)
            for (int i = 0; i < w.InputDim; i++)
            {
                double d = 0; for (int k = 0; k < ad.Rank; k++) d += (double)A[e * ad.Rank + k] * B[k * w.InputDim + i];
                r[e * w.InputDim + i] += (float)(scale * d);
            }
        return r;
    }

    public static IEnumerable<object[]> BitNetMutants()
    {
        yield return [CudaMoeLoraHook.Mutant.WrongExpert, "experts"];
        yield return [CudaMoeLoraHook.Mutant.SkipAll, "experts"];
        yield return [CudaMoeLoraHook.Mutant.DropScale, "experts"];
        yield return [CudaMoeLoraHook.Mutant.DeltaAfterActivation, "experts"];   // gate / up delta after relu²·GLU instead of on the projection outputs
        yield return [CudaMoeLoraHook.Mutant.RouterAfterTopk, "router"];
        yield return [CudaMoeLoraHook.Mutant.SkipRouting, "router"];
        yield return [CudaMoeLoraHook.Mutant.WrongLayer, "router"];
    }

    /// <summary>Each CUDA hook mutant on the BitNet layer leaves the CPU oracle by more than a fraction of the adapter's effect.</summary>
    [SkippableTheory]
    [MemberData(nameof(BitNetMutants))]
    public void BitNetMutants_AreCaughtByTheCpuOracle(CudaMoeLoraHook.Mutant mutant, string what)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string path = BnPath(_scratch);
        using var adapter = MultiSharedBitNetFixtureMarginTests.BitNetAdapter("bn-mut", what == "router", what == "experts");
        var baseCpu = CpuBitNet(path, null);
        var cpu = CpuBitNet(path, adapter);
        var mutated = GpuBitNet(path, ptx!, adapter, mutant);
        float effect = MaxDiff(baseCpu.Logits, cpu.Logits);
        Assert.True(effect > 1e-3f, $"BitNet mutant {mutant} on {what}: CPU effect {effect:E3} <= 1e-3; the precondition (a live site) failed");
        var gpuBase = GpuBitNet(path, ptx!, null);
        float dev = 0; for (int i = 0; i < cpu.Logits.Length; i++) dev = MathF.Max(dev, MathF.Abs((cpu.Logits[i] - baseCpu.Logits[i]) - (mutated.Logits[i] - gpuBase.Logits[i])));   // effect mismatch: base CPU-vs-CUDA drift cancels
        _out.WriteLine($"{mutant} on {what}: CPU effect {effect:E3}, deviation from the CPU hook {dev:E3}");
        Assert.True(dev > MutantFrac * effect, $"mutant {mutant} on {what} survived: deviation {dev:E3} vs effect {effect:E3}");
    }

    /// <summary>Admission on the CUDA model: the BitNet MoE layer accepts the router and expert sites (the old by-name refusal is gone); a shared-expert site is refused (the layer has none).</summary>
    [SkippableFact]
    public void BitNet_Admission_AcceptsRouterAndExperts_RefusesSharedSites()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string path = BnPath(_scratch);
        using var sf = SafetensorsFile.Open(path);
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, BN.ModelConfig(), deviceId: 0, ptxDir: ptx);
        using var ok = BN.MakeAdapter("ok", BN.ModelSites(true, true), amp: 0.3f, narrowToF16: true);
        m.RequireAdapterAcceptable(ok);
        using var shared = BN.MakeAdapter("shared", [(1, "mlp.shared_expert.up_proj", BN.MHidden, 20)], amp: 0.3f);
        Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(shared));
    }
}
