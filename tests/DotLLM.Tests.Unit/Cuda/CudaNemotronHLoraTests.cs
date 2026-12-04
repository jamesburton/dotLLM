using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.NemotronHLoraGpuFixture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA Nemotron-H / Nemotron-H MoE model (#2143), the CUDA twin of <c>VulkanNemotronHLoraTests</c> on the same fixture (<see cref="Fx"/>, validated
/// on the CPU by <c>NemotronHLoraGpuFixtureTests</c>).
/// <list type="bullet">
/// <item><b>Precondition</b>: one finite, order-one logit row per token, within a stated bound of the CPU, with the CPU's expert selections ("FIXTURE BROKEN" otherwise).</item>
/// <item><b>Non-expert sites</b>: same-backend merged oracle per site (device F16 deltas vs the adapter merged into an identical CUDA model's F32 weights), stage-1 tmp pinned to F32.</item>
/// <item><b>Expert sites</b>: an adapted expert layer runs its experts on the host (the CPU model's expert computation). Oracle: the grid-merged CUDA model run with a
/// ZERO-scale adapter on the same expert, which takes the same host path, so both sides compute the experts on the host; the CPU Q8_0 GEMM quantizes the activations,
/// which the merged bank sees on <c>W + dW</c> and the hook only on <c>W</c>, so this proves the delta applied (a skipped delta gives err == effect), and the effect is
/// then compared with the CPU model's (same host expert code).</item>
/// <item><b>Offloaded experts</b> (#1070, including <c>--cpu-moe</c> layers) take the same host path: adapted output equals the resident model's, and the base forward after
/// it is unchanged (no expert-cache slot left unfilled).</item>
/// </list>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaNemotronHLoraTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    private string? _ptx;
    private Action<int, int[]>? _savedTrace;
    private Dictionary<int, int[]>? _trace;

    public CudaNemotronHLoraTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        if (_trace is not null) CudaNemotronHTransformerModel.MoeRoutingTraceHook = _savedTrace;
        for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose();
    }

    private static bool IsCudaDriverPresent()
    {
        string lib = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return CudaAvailableProbe();
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool CudaAvailableProbe() => CudaDevice.IsAvailable();

    private static string? FindPtxDir()
    {
        foreach (var dir in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    private Fx NewFx() { var fx = new Fx(); _owned.Add(fx); return fx; }

    private CudaNemotronHTransformerModel Cuda(Fx fx, MoeOffloadOptions? offload = null)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        _ptx ??= FindPtxDir();
        Skip.If(_ptx == null, "PTX files not found");
        var m = CudaNemotronHTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutNorm, fx.Output, QuantizationType.F32, Fx.Vocab, Fx.Hidden, fx.Embed, QuantizationType.F32,
            deviceId: 0, _ptx, offload ?? new MoeOffloadOptions { Mode = MoeOffloadMode.Off });
        _owned.Add(m);
        m.LoraTmpBf16Override = false;
        return m;
    }

    private NemotronHTransformerModel Cpu(Fx fx) { var cpu = fx.BuildCpu(); _owned.Add(cpu); return cpu; }

    /// <summary>Runs <paramref name="m"/> and returns its logits and the experts each MoE layer selected (the host routing trace).</summary>
    private (float[] Logits, int[][] Routing) RunCuda(CudaNemotronHTransformerModel m, ILoraAdapter? ad)
    {
        if (_trace is null) { _savedTrace = CudaNemotronHTransformerModel.MoeRoutingTraceHook; _trace = new(); }
        _trace.Clear();
        CudaNemotronHTransformerModel.MoeRoutingTraceHook = (layer, sel) => _trace[layer] = sel;
        float[] l;
        try { l = Fx.Run(m, ad); }
        finally { CudaNemotronHTransformerModel.MoeRoutingTraceHook = _savedTrace; }
        return (l, Fx.MoeLayers.Select(x => _trace.TryGetValue(x, out var s) ? s : []).ToArray());
    }

    private static void AssertSameRouting(int[][] a, int[][] b, string what)
    {
        for (int i = 0; i < Fx.MoeLayers.Length; i++)
            Assert.True(a[i].SequenceEqual(b[i]), $"{what}: MoE layer {Fx.MoeLayers[i]} selected [{string.Join(" ", a[i])}] vs [{string.Join(" ", b[i])}]");
    }

    /// <summary>
    /// CUDA-vs-CPU base bound. The CPU has two references that differ by 0.10 on these logits (int8 vs F32 expert activations, NemotronHLoraGpuFixtureTests.ActivationTwins_*);
    /// the device expert kernels track one of them depending on their activation precision, so the base precondition takes the closer twin.
    /// </summary>
    private const float BaseVsCpu = 0.05f;

    [SkippableFact]
    public void Base_IsSane_MatchesTheCpu_AndRoutesLikeIt()
    {
        var fx = NewFx();
        var cuda = Cuda(fx);
        var cpu = Cpu(fx);
        var twin = new Fx(f32Banks: true); _owned.Add(twin);
        var cpuF32 = Cpu(twin);
        var (b, r) = RunCuda(cuda, null);
        Fx.AssertBaseSane(b, "CUDA");
        var cr = Fx.CpuRouting(cpu, null);
        float vsQ8 = Fx.MaxDiff(b, Fx.Run(cpu, null), "base CUDA vs CPU Q8_0"), vsF32 = Fx.MaxDiff(b, Fx.Run(cpuF32, null), "base CUDA vs CPU F32 twin");
        float floor = Math.Min(vsQ8, vsF32);
        _output.WriteLine($"base max |logit| {b.Max(Math.Abs):G4}, CUDA-vs-CPU Q8_0 {vsQ8:G3}, vs F32-bank twin {vsF32:G3}, CPU router gap {cr.MinGap:G3}");
        AssertSameRouting(r, Fx.MoeLayers.Select(l => cr.Selected[l]).ToArray(), "FIXTURE BROKEN: base CUDA vs CPU routing");
        Assert.True(floor < BaseVsCpu, $"FIXTURE BROKEN, not a LoRA result: base CUDA-vs-CPU {floor} (bound {BaseVsCpu})");
    }

    public static IEnumerable<object[]> NonExpertSites() => Fx.NonExpertSites().Select(s => new object[] { s.Layer, s.Proj });

    [SkippableTheory]
    [MemberData(nameof(NonExpertSites))]
    public void NonExpertSite_MatchesTheSameBackendMergedOracle(int layer, string proj)
    {
        var cuda = Cuda(NewFx());
        using var ad = Fx.RandomAdapter("s", [(layer, proj)]);
        var mfx = NewFx();
        mfx.MergeInto(ad);
        var mcuda = Cuda(mfx);
        var b = RunCuda(cuda, null);
        Fx.AssertBaseSane(b.Logits, "CUDA");
        var a = RunCuda(cuda, ad);
        var m = RunCuda(mcuda, null);
        float effect = Fx.MaxDiff(a.Logits, b.Logits, "effect"), err = Fx.MaxDiff(a.Logits, m.Logits, "merged");
        _output.WriteLine($"layer {layer} {proj}: effect {effect:G4}, CUDA hook vs same-backend merged {err:G3}");
        Assert.True(effect > Fx.MinEffect, $"layer {layer} {proj}: the site's own effect {effect} is below {Fx.MinEffect}");
        AssertSameRouting(a.Routing, m.Routing, $"layer {layer} {proj}: hook vs merged");
        float tol = 2e-3f + 2e-3f * effect;
        Assert.True(err < tol, $"layer {layer} {proj}: CUDA runtime LoRA differs from the same-backend merged oracle by {err} (tolerance {tol}, effect {effect})");
    }

    public static IEnumerable<object[]> ExpertSites() => Fx.ExpertSites().Select(s => new object[] { s.Layer, s.Proj });

    [SkippableTheory]
    [MemberData(nameof(ExpertSites))]
    public void ExpertSite_AppliesOnTheHostPath_AndItsEffectMatchesTheCpu(int layer, string proj)
    {
        var fx = NewFx();
        var cuda = Cuda(fx);
        var cpu = Cpu(fx);
        using var ad = Fx.GridAdapter("g", [(layer, proj)], scaleExp: layer == 7 ? 1 : 0);
        using var zero = Fx.GridAdapter("z0", [(layer, proj)]);
        using var zeroScale = new LoraAdapter("z", Fx.Rank, 0f, ["x"]);
        foreach (var (l, p, _, w) in zero.EnumerateWeights()!) zeroScale.AddLayerWeights(l, p, new LoraLayerWeights(Copy(w.AHandle, (long)w.OutputDim * Fx.Rank), Copy(w.BHandle, (long)Fx.Rank * w.InputDim), w.InputDim, w.OutputDim));
        // Both MoE layers on the host path in EVERY run: a zero-factor entry on the other MoE layer (delta exactly 0) makes NemLoraTargetsExperts true there too.
        // Otherwise the other layer runs the device expert kernels (F32 activations) while the CPU Q8_0 reference quantizes them to int8, which alone is ~0.10 on
        // these logits (NemotronHLoraGpuFixtureTests.ActivationTwins_*): the first runner saw exactly that as a 0.100 "base floor" on every layer-7 case.
        int other = layer == Fx.MoeLayers[0] ? Fx.MoeLayers[1] : Fx.MoeLayers[0];
        PadHostPath(ad, other);
        PadHostPath(zeroScale, other);
        var mfx = NewFx();
        mfx.MergeInto(ad);
        var mcuda = Cuda(mfx);
        // Base = the same model with the zero-scale adapter: the layer's experts take the host path on BOTH sides, so the effect is the delta alone, not the
        // host-vs-device arithmetic of the whole layer.
        long hostBefore = cuda.LoraHostExpertLayers;
        var b = RunCuda(cuda, zeroScale);
        var a = RunCuda(cuda, ad);
        Assert.True(cuda.LoraHostExpertLayers >= hostBefore + 4, "both MoE layers must take the host path in the base and adapted runs");
        var m = RunCuda(mcuda, zeroScale);   // merged weights, same host path
        float effect = Fx.MaxDiff(a.Logits, b.Logits, "effect"), err = Fx.MaxDiff(a.Logits, m.Logits, "merged");
        float[] cb = Fx.Run(cpu, null), ca = Fx.Run(cpu, ad);
        var cr = Fx.CpuRouting(cpu, ad);
        float cross = Fx.MaxDiff(Fx.Sub(a.Logits, b.Logits), Fx.Sub(ca, cb), "effect CUDA vs CPU"), floor = Fx.MaxDiff(b.Logits, cb, "base (host path) vs CPU");
        _output.WriteLine($"layer {layer} {proj}: effect {effect:G4}, hook vs grid-merged (host path) {err:G3}, effect CUDA vs CPU {cross:G3}, base floor {floor:G3}, CPU gap {cr.MinGap:G3}");
        Assert.True(effect > Fx.MinEffect, $"layer {layer} {proj}: the expert's own effect {effect} is below {Fx.MinEffect}");
        AssertSameRouting(a.Routing, m.Routing, $"layer {layer} {proj}: hook vs merged");
        AssertSameRouting(a.Routing, Fx.MoeLayers.Select(l => cr.Selected[l]).ToArray(), $"layer {layer} {proj}: CUDA vs CPU");
        Assert.True(err < 0.01f + 0.6f * effect, $"layer {layer} {proj}: CUDA expert LoRA vs grid-merged {err} (effect {effect}): the delta did not apply");
        Assert.True(floor < BaseVsCpu, $"FIXTURE BROKEN: base CUDA-vs-CPU {floor}");
        float tol = 3f * floor + 0.02f + 0.05f * effect;   // the host expert code IS the CPU's (int8 activations on both sides); only the device parts around it differ
        Assert.True(cross < tol, $"layer {layer} {proj}: CUDA expert LoRA effect differs from the CPU's by {cross} (tolerance {tol})");
    }

    /// <summary>Adds an all-zero expert entry (exactly zero delta) on MoE layer <paramref name="layer"/>, so that layer's experts run on the host path (the CPU Q8_0 code).</summary>
    private static void PadHostPath(LoraAdapter ad, int layer)
    {
        string site = "mlp.experts.0.up_proj";
        var (i, o) = Fx.Dims(layer, site);
        nint a = LoraAdapter.AllocAligned((long)o * Fx.Rank), b = LoraAdapter.AllocAligned((long)Fx.Rank * i);
        new Span<float>((void*)a, o * Fx.Rank).Clear();
        new Span<float>((void*)b, Fx.Rank * i).Clear();
        ad.AddLayerWeights(layer, site, new LoraLayerWeights(a, b, i, o));
    }

    private static nint Copy(nint src, long floats)
    {
        nint p = LoraAdapter.AllocAligned(floats);
        Buffer.MemoryCopy((void*)src, (void*)p, floats * sizeof(float), floats * sizeof(float));
        return p;
    }

    public static IEnumerable<object[]> OffloadModes() => [["offload"], ["cpu-moe"]];

    /// <summary>Offloaded (#1070) and static CPU (<c>--cpu-moe</c>) expert layers take the host LoRA path: no refusal, the resident model's output, and no cache damage.</summary>
    [SkippableTheory]
    [MemberData(nameof(OffloadModes))]
    public void OffloadedExperts_AcceptExpertTargets_AndMatchTheResidentModel(string mode)
    {
        var fx = NewFx();
        var resident = Cuda(fx);
        var options = mode == "offload"
            ? new MoeOffloadOptions { Mode = MoeOffloadMode.On, Cold = MoeColdMode.Copy, CacheMib = 1 }
            : new MoeOffloadOptions { Mode = MoeOffloadMode.On, Cold = MoeColdMode.Copy, CpuMoeLayers = MoeOffloadOptions.AllLayers, CpuThreads = 2 };
        var off = Cuda(fx, options);
        Assert.NotNull(off.MoeOffload);
        using var ad = Fx.GridAdapter("o", Fx.ExpertSites());   // every expert of both MoE layers: both take the host path
        off.RequireAdapterAcceptable(ad);                        // was refused by name before #2143's offload hook
        float[] offBase0 = Fx.Run(off, null);
        float[] resA = Fx.Run(resident, ad), offA = Fx.Run(off, ad);
        float[] offBase1 = Fx.Run(off, null);
        float effect = Fx.MaxDiff(resA, Fx.Run(resident, null), "effect"), err = Fx.MaxDiff(offA, resA, "offloaded vs resident"), drift = Fx.MaxDiff(offBase0, offBase1, "base before/after");
        _output.WriteLine($"{mode}: effect {effect:G4}, adapted offloaded vs resident {err:G3}, offloaded base before vs after the adapted forward {drift:G3}");
        Assert.True(effect > Fx.MinEffect);
        Assert.True(err < 1e-5f, $"{mode}: adapted offloaded output differs from the resident model's by {err}");
        Assert.True(drift == 0f, $"{mode}: the base forward changed after an adapted one ({drift}): the offload state was disturbed");
    }

    public static IEnumerable<object[]> Mutants() => [["SkipNonExpert"], ["SkipAll"], ["WrongLayer"], ["DropScale"]];

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_MovesTheOutput_SoTheOracleTestsCanFail(string mutantName)
    {
        var cuda = Cuda(NewFx());
        using var ad = Fx.RandomAdapter("m", Fx.AllSites());
        float[] good = Fx.Run(cuda, ad);
        cuda.LoraMutation = Enum.Parse<CudaMoeLoraHook.Mutant>(mutantName);
        float[] bad;
        try { bad = Fx.Run(cuda, ad); }
        finally { cuda.LoraMutation = CudaMoeLoraHook.Mutant.None; }
        float moved = Fx.MaxDiff(good, bad, "mutant");
        _output.WriteLine($"{mutantName}: moves the logits by {moved:G4}");
        Assert.True(moved > 0.05f, $"{mutantName} survived (moved {moved})");
    }

    [SkippableFact]
    public void NullAdapter_AndZeroScale_AreBitIdentical_AndDispatchesRan()
    {
        var cuda = Cuda(NewFx());
        float[] b = Fx.Run(cuda, null);
        using var zero = Fx.RandomAdapter("z", Fx.AllSites(), alpha: 0f);
        float[] z = Fx.Run(cuda, zero);
        float zd = Fx.MaxDiff(b, z, "zero");
        using var live = Fx.RandomAdapter("l", Fx.AllSites());
        float effect = Fx.MaxDiff(Fx.Run(cuda, live), b, "live");
        _output.WriteLine($"zero-scale vs base {zd:G3} (the zero-scale adapter routes the experts through the host path), all-sites effect {effect:G4}");
        // A zero-scale adapter that targets experts still takes the host expert path, whose int8 activation rounding differs from the device kernels.
        Assert.True(zd < 0.05f, $"zero-scale adapter moved the logits by {zd}");
        Assert.True(effect > Fx.MinEffect);
        Assert.True(cuda.StagedLoraHook!.AppliedSites > 0 && cuda.LoraHostExpertLayers > 0, "the device delta hooks and the host expert path must both have run");
        using var zeroDense = Fx.RandomAdapter("zd", Fx.NonExpertSites(), alpha: 0f);
        float[] zz = Fx.Run(cuda, zeroDense);
        for (int i = 0; i < b.Length; i++) Assert.True(b[i] == zz[i], $"zero-scale non-expert adapter changed logit {i}");
        float[] again = Fx.Run(cuda, null);
        for (int i = 0; i < b.Length; i++) Assert.True(b[i] == again[i], $"the base forward after an adapted one differs at {i}");
    }

    [SkippableFact]
    public void ForwardBatch_And_TheMtpOverload_CarryTheAdapter_AndAdmissionRefusesWhole()
    {
        var cuda = Cuda(NewFx());
        using var ad = Fx.RandomAdapter("fb", Fx.AllSites());
        Assert.True(((IModel)cuda).SupportsRuntimeLora);
        float[] direct = Fx.Run(cuda, ad), baseLogits = Fx.Run(cuda, null);
        int v = Fx.Vocab;
        cuda.ResetSequenceState();
        var req = new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = Enumerable.Range(0, Fx.Prompt.Length).ToArray(), KvCache = null!, Adapter = ad, LastTokenLogitsOnly = true };
        var outs = ((IModel)cuda).ForwardBatch([req], -1);
        try
        {
            float[] last = new ReadOnlySpan<float>((float*)outs[0].DataPointer + (long)(outs[0].Shape[0] - 1) * v, v).ToArray();
            float e = Fx.MaxDiff(last, direct[^v..], "batch");
            _output.WriteLine($"ForwardBatch vs Forward {e:G3}");
            Assert.True(e < 1e-4f, $"ForwardBatch did not apply the adapter like Forward ({e})");
            Assert.True(Fx.MaxDiff(last, baseLogits[^v..], "eff") > Fx.MinEffect);
        }
        finally { foreach (var t in outs) t.Dispose(); }
        using var bad = new LoraAdapter("bad", Fx.Rank, Fx.Alpha, ["x"]);
        bad.AddLayerWeights(0, "norm", new LoraLayerWeights(LoraAdapter.AllocAligned(Fx.Hidden * Fx.Rank), LoraAdapter.AllocAligned(Fx.Rank * Fx.Hidden), Fx.Hidden, Fx.Hidden));
        Assert.Contains("norm", Assert.Throws<LoraNotSupportedException>(() => ((IModel)cuda).RequireAdapterAcceptable(bad)).Message);
    }
}
