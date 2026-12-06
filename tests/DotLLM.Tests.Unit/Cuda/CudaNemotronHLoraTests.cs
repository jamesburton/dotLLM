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

    /// <summary>#2228: <c>DOTLLM_LORA_TMP=q8_0</c> is Qwen4-Exp only; on Nemotron-H it is ignored (BF16, one-time warning): no throw, no q8_0, same logits as the default.</summary>
    [SkippableFact]
    public void Env_Q8_0_IsIgnored_OnNemotronH()
    {
        var cuda = Cuda(NewFx());
        cuda.LoraTmpBf16Override = null;   // follow the environment (Cuda() pins F32 for the merged oracles)
        var (layer, proj) = Fx.ExpertSites().First();
        using var ad = Fx.GridAdapter("g", [(layer, proj)], scaleExp: layer == 7 ? 1 : 0);
        using var ad2 = Fx.GridAdapter("g", [(layer, proj)], scaleExp: layer == 7 ? 1 : 0);   // equal factors, a new object: a new hook, which reads the environment
        float[] defaultRun = RunCuda(cuda, ad).Logits;
        float[] q8Run;
        using (new LoraTmpEnvScope("q8_0")) q8Run = RunCuda(cuda, ad2).Logits;
        var hook = cuda.StagedLoraHook!;
        Assert.False(hook.AllowQ8Tmp);
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Bf16, hook.StorageEffective);
        Assert.True(hook.AppliedSites > 0);
        Assert.Equal(1, CudaMoeLoraHook.Q8IgnoredWarnings);
        Assert.Equal(defaultRun, q8Run);
    }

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

    /// <summary>
    /// A resident expert site runs the UNFUSED device path (the base's expert kernels, F32 activations, deltas before relu-squared), so hook and grid-merged model
    /// share the arithmetic: tight. The CPU effect cross-check uses the F32-bank twin (F32 expert activations, as the device kernels).
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(ExpertSites))]
    public void ExpertSite_MatchesTheGridMergedOracle_OnTheDevicePath(int layer, string proj)
    {
        var cuda = Cuda(NewFx());
        var twin = new Fx(f32Banks: true); _owned.Add(twin);
        var cpu = Cpu(twin);
        using var ad = Fx.GridAdapter("g", [(layer, proj)], scaleExp: layer == 7 ? 1 : 0);
        var mfx = NewFx();
        mfx.MergeInto(ad);
        var mcuda = Cuda(mfx);
        var b = RunCuda(cuda, null);
        long dev0 = cuda.LoraDeviceExpertLayers, host0 = cuda.LoraHostExpertLayers;
        var a = RunCuda(cuda, ad);
        Assert.True(cuda.LoraDeviceExpertLayers > dev0 && cuda.LoraHostExpertLayers == host0, "a resident adapted expert layer must take the device path, never the host path");
        var m = RunCuda(mcuda, null);
        float effect = Fx.MaxDiff(a.Logits, b.Logits, "effect"), err = Fx.MaxDiff(a.Logits, m.Logits, "merged");
        float[] cb = Fx.Run(cpu, null), ca = Fx.Run(cpu, ad);
        var cr = Fx.CpuRouting(cpu, ad);
        float cross = Fx.MaxDiff(Fx.Sub(a.Logits, b.Logits), Fx.Sub(ca, cb), "effect CUDA vs CPU"), floor = Fx.MaxDiff(b.Logits, cb, "base vs CPU F32 twin");
        _output.WriteLine($"layer {layer} {proj}: effect {effect:G4}, hook vs grid-merged (device path) {err:G3}, effect CUDA vs CPU F32 twin {cross:G3}, base floor {floor:G3}, CPU gap {cr.MinGap:G3}");
        Assert.True(effect > Fx.MinEffect, $"layer {layer} {proj}: the expert's own effect {effect} is below {Fx.MinEffect}");
        AssertSameRouting(a.Routing, m.Routing, $"layer {layer} {proj}: hook vs merged");
        AssertSameRouting(a.Routing, Fx.MoeLayers.Select(l => cr.Selected[l]).ToArray(), $"layer {layer} {proj}: CUDA vs CPU");
        float tol = 2e-3f + 2e-3f * effect;   // grid factors are exact in F16; F32 activations on both sides
        Assert.True(err < tol, $"layer {layer} {proj}: CUDA expert LoRA vs grid-merged {err} (tolerance {tol}, effect {effect})");
        Assert.True(floor < BaseVsCpu, $"FIXTURE BROKEN: base CUDA-vs-CPU F32 twin {floor}");
        float ctol = 3f * floor + 0.02f + 0.03f * effect;
        Assert.True(cross < ctol, $"layer {layer} {proj}: CUDA expert LoRA effect differs from the CPU's by {cross} (tolerance {ctol})");
    }

    /// <summary>
    /// Attaching an adapter must not change the base arithmetic: an adapter whose expert factors are all ZERO but whose scale is not (so the unfused device path
    /// runs, unlike the zero-scale shortcut) reproduces the base logits.
    /// </summary>
    [SkippableFact]
    public void ZeroFactorExpertAdapter_RunsTheDevicePath_AndKeepsTheBase()
    {
        var cuda = Cuda(NewFx());
        float[] b = Fx.Run(cuda, null);
        using var ad = new LoraAdapter("zf", Fx.Rank, Fx.Alpha, ["x"]);
        foreach (var (l, p) in Fx.ExpertSites())
        {
            var (i, o) = Fx.Dims(l, p);
            nint a = LoraAdapter.AllocAligned((long)o * Fx.Rank), bb = LoraAdapter.AllocAligned((long)Fx.Rank * i);
            new Span<float>((void*)a, o * Fx.Rank).Clear();
            new Span<float>((void*)bb, Fx.Rank * i).Clear();
            ad.AddLayerWeights(l, p, new LoraLayerWeights(a, bb, i, o));
        }
        long dev0 = cuda.LoraDeviceExpertLayers;
        float[] z = Fx.Run(cuda, ad);
        float d = Fx.MaxDiff(b, z, "zero-factor");
        _output.WriteLine($"zero-factor expert adapter (device path ran {cuda.LoraDeviceExpertLayers - dev0} layer calls): |base - adapted| {d:G3}");
        Assert.True(cuda.LoraDeviceExpertLayers > dev0, "the unfused device expert path did not run");
        Assert.True(d < 1e-5f, $"attaching a zero-delta expert adapter moved the base logits by {d}: the adapted route changes the base arithmetic");
    }

    private static nint Copy(nint src, long floats)
    {
        nint p = LoraAdapter.AllocAligned(floats);
        Buffer.MemoryCopy((void*)src, (void*)p, floats * sizeof(float), floats * sizeof(float));
        return p;
    }

    public static IEnumerable<object[]> OffloadModes() => [["offload"], ["cpu-moe"]];

    /// <summary>
    /// Offloaded (#1070) and static CPU (<c>--cpu-moe</c>) expert layers accept expert targets and run them on the host path (the CPU model's expert code): the adapted
    /// output matches the CPU model running the same adapter, and the base forward is unchanged after it (no cache damage).
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(OffloadModes))]
    public void OffloadedExperts_AcceptExpertTargets_AndMatchTheCpuHostCode(string mode)
    {
        var fx = NewFx();
        var cpu = Cpu(fx);
        var options = mode == "offload"
            ? new MoeOffloadOptions { Mode = MoeOffloadMode.On, Cold = MoeColdMode.Copy, CacheMib = 1 }
            : new MoeOffloadOptions { Mode = MoeOffloadMode.On, Cold = MoeColdMode.Copy, CpuMoeLayers = MoeOffloadOptions.AllLayers, CpuThreads = 2 };
        var off = Cuda(fx, options);
        Assert.NotNull(off.MoeOffload);
        using var ad = Fx.GridAdapter("o", Fx.ExpertSites());   // every expert of both MoE layers
        off.RequireAdapterAcceptable(ad);                        // was refused by name before #2143's offload hook
        float[] offBase0 = Fx.Run(off, null);
        long host0 = off.LoraHostExpertLayers;
        float[] offA = Fx.Run(off, ad);
        Assert.True(off.LoraHostExpertLayers > host0, "offloaded adapted layers must take the host path");
        float[] offBase1 = Fx.Run(off, null);
        float[] cpuA = Fx.Run(cpu, ad), cpuB = Fx.Run(cpu, null);
        float effect = Fx.MaxDiff(cpuA, cpuB, "cpu effect"), err = Fx.MaxDiff(offA, cpuA, "offloaded vs CPU"), drift = Fx.MaxDiff(offBase0, offBase1, "base before/after"),
            baseShift = Fx.MaxDiff(offBase0, cpuB, "offloaded base vs CPU base");
        _output.WriteLine($"{mode}: CPU effect {effect:G4}, adapted offloaded vs CPU (both int8 host experts) {err:G3}, offloaded base vs CPU base {baseShift:G3}, base before vs after {drift:G3}");
        Assert.True(effect > Fx.MinEffect);
        Assert.True(err < 0.05f, $"{mode}: adapted offloaded output differs from the CPU model's by {err}");
        Assert.True(drift == 0f, $"{mode}: the base forward changed after an adapted one ({drift}): the offload state was disturbed");

        // #2227: attaching a ZERO-FACTOR expert adapter moves an offloaded layer to the host path. On --cpu-moe the base already computes there (no shift); on
        // copy-mode offload the base runs the device kernels (F32 activations), so the shift is the int8-vs-F32 arithmetic gap, pinned here until #2227 is fixed.
        using var zf = new LoraAdapter("zf", Fx.Rank, Fx.Alpha, ["x"]);
        foreach (var (l, p) in Fx.ExpertSites())
        {
            var (i, o) = Fx.Dims(l, p);
            nint za = LoraAdapter.AllocAligned((long)o * Fx.Rank), zb = LoraAdapter.AllocAligned((long)Fx.Rank * i);
            new Span<float>((void*)za, o * Fx.Rank).Clear();
            new Span<float>((void*)zb, Fx.Rank * i).Clear();
            zf.AddLayerWeights(l, p, new LoraLayerWeights(za, zb, i, o));
        }
        float shift = Fx.MaxDiff(Fx.Run(off, zf), offBase1, "zero-factor shift");
        _output.WriteLine($"{mode}: a zero-factor expert adapter moves the offloaded base by {shift:G3} (#2227)");
        if (mode == "cpu-moe") Assert.True(shift < 1e-5f, $"cpu-moe: attaching a zero-delta adapter moved the base by {shift}; the base already runs the host path");
        else Assert.True(shift > 1e-3f && shift < 0.25f, $"offload: the #2227 shift is {shift}; expected the int8-vs-F32 gap (~0.1). If it vanished, #2227 is fixed: tighten this to < 1e-5.");
    }


    // ───────────────────────────── recurrent state / KV ownership (#2143 review HIGH 1) ─────────────────────────────

    public static IEnumerable<object[]> OwnershipScenarios() => new[] { "kv", "kv-mutant", "state", "state-mutant", "model-owned", "model-owned-mutant", "batch" }.Select(s => new object[] { s });

    /// <summary>
    /// A continuation under another adapter (or the base model) is refused before any recording: each guard alone (the other holder fresh or absent), and with that guard
    /// removed (mutant) the same scenario runs, proving the guard is what refuses. A refused batch runs no request.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(OwnershipScenarios))]
    public void Ownership_ForeignContinuationIsRefused_EachGuardAlone(string scenario)
    {
        var vk = Cuda(NewFx());
        using var a = Fx.RandomAdapter("A", Fx.NonExpertSites(), seed: 11);
        using var b = Fx.RandomAdapter("B", Fx.NonExpertSites(), seed: 12);
        int[] pos = Enumerable.Range(0, Fx.Prompt.Length).ToArray(), next = [4], nextPos = [Fx.Prompt.Length];
        void Run(int[] t, int[] p, DotLLM.Core.Attention.IKvCache? kv, ISsmState? s, ILoraAdapter? ad)
        {
            var outs = ((IModel)vk).ForwardBatch([new SequenceForwardRequest { TokenIds = t, Positions = p, KvCache = kv!, SsmState = s, Adapter = ad }], -1);
            foreach (var o in outs) o.Dispose();
        }
        bool mutant = scenario.EndsWith("-mutant", StringComparison.Ordinal);
        Exception? ex;
        switch (scenario)
        {
            case "kv" or "kv-mutant":
                {
                    using var kv = vk.CreateKvCache(32);
                    using var s1 = (ISsmState)vk.CreateSequenceState()!;
                    using var s2 = (ISsmState)vk.CreateSequenceState()!;
                    Run(Fx.Prompt, pos, kv, s1, a);
                    vk.LoraOwnerMutant = mutant ? NemotronHLora.OwnerMutant.SkipKv : NemotronHLora.OwnerMutant.None;
                    ex = Record.Exception(() => Run(next, nextPos, kv, s2, b));
                    break;
                }
            case "state" or "state-mutant":
                {
                    using var s = (ISsmState)vk.CreateSequenceState()!;
                    Run(Fx.Prompt, pos, null, s, a);
                    vk.LoraOwnerMutant = mutant ? NemotronHLora.OwnerMutant.SkipState : NemotronHLora.OwnerMutant.None;
                    ex = Record.Exception(() => Run(next, nextPos, null, s, b));
                    break;
                }
            case "model-owned" or "model-owned-mutant":
                {
                    using (var t = vk.Forward(Fx.Prompt, pos, -1, null, a)) { }
                    vk.LoraOwnerMutant = mutant ? NemotronHLora.OwnerMutant.SkipState : NemotronHLora.OwnerMutant.None;
                    ex = Record.Exception(() => { using var t = vk.Forward(next, nextPos, -1, null, (ILoraAdapter?)null); });
                    break;
                }
            default:
                {
                    using var s0 = (ISsmState)vk.CreateSequenceState()!;
                    using var s1 = (ISsmState)vk.CreateSequenceState()!;
                    Run(Fx.Prompt, pos, null, s1, a);
                    ex = Record.Exception(() => ((IModel)vk).ForwardBatch(
                    [
                        new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, SsmState = s0, Adapter = b },
                        new SequenceForwardRequest { TokenIds = next, Positions = nextPos, KvCache = null!, SsmState = s1, Adapter = b },
                    ], -1));
                    Assert.False(LoraOwnership.Get(s0).Bound, "request 0 ran although the batch was refused");
                    break;
                }
        }
        vk.LoraOwnerMutant = NemotronHLora.OwnerMutant.None;
        _output.WriteLine($"{scenario}: {(ex is null ? "ran" : ex.GetType().Name + ": " + ex.Message)}");
        if (mutant) Assert.Null(ex);
        else Assert.IsType<LoraStateConflictException>(ex);
    }
    public static IEnumerable<object[]> DeviceExpertMutants() => [["UpDeltaAfterRelu"], ["SkipInverseGather"]];

    /// <summary>The device expert path's own mutants (#2143 review): an up delta after relu-squared, and slot order lost without the inverse gather, must each move the output.</summary>
    [SkippableTheory]
    [MemberData(nameof(DeviceExpertMutants))]
    public void DeviceExpertMutant_MovesTheOutput(string mutant)
    {
        var cuda = Cuda(NewFx());
        using var ad = Fx.GridAdapter("e", Fx.ExpertSites());
        float[] good = Fx.Run(cuda, ad);
        cuda.LoraDeviceExpertMutant = Enum.Parse<CudaNemotronHTransformerModel.DeviceExpertMutant>(mutant);
        float[] bad;
        try { bad = Fx.Run(cuda, ad); }
        finally { cuda.LoraDeviceExpertMutant = CudaNemotronHTransformerModel.DeviceExpertMutant.None; }
        float moved = Fx.MaxDiff(good, bad, "mutant");
        _output.WriteLine($"{mutant}: moves the logits by {moved:G4}");
        Assert.True(moved > 0.05f, $"{mutant} survived (moved {moved})");
    }

    /// <summary>
    /// #2143 review HIGH 2: a batch of two distinct adapters is admitted for its request-order staging PEAK (the second adapter is staged while the first is still resident),
    /// not the largest single upload. With free memory between the largest upload and that peak the batch is refused before any request runs (no state bound, KV untouched);
    /// with room it runs and each output equals its own per-request forward.
    /// </summary>
    [SkippableFact]
    public void MultiAdapterBatch_IsAdmittedForItsStagingPeak_AndARefusalRunsNoRequest()
    {
        var cuda = Cuda(NewFx());
        using var a = Fx.RandomAdapter("A", Fx.AllSites(), seed: 11);
        using var b = Fx.RandomAdapter("B", Fx.AllSites(), seed: 12);
        long x = Math.Max(CudaLoraWeightsF16.PlannedBytes(a), CudaLoraWeightsF16.PlannedBytes(b));
        int[] pos = Enumerable.Range(0, Fx.Prompt.Length).ToArray();
        using var s0 = (ISsmState)cuda.CreateSequenceState()!;
        using var s1 = (ISsmState)cuda.CreateSequenceState()!;
        using var kv1 = cuda.CreateKvCache(32);
        SequenceForwardRequest[] Batch() =>
        [
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, SsmState = s0, Adapter = a },
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = kv1, SsmState = s1, Adapter = b },
        ];
        var before = CudaAdmission.FreeBytesOverride;
        CudaAdmission.FreeBytesOverride = () => CudaAdmission.ReserveBytes + x + x / 2;   // more than either upload, less than both at once
        Exception? ex;
        try { ex = Record.Exception(() => ((IModel)cuda).ForwardBatch(Batch(), -1)); }
        finally { CudaAdmission.FreeBytesOverride = before; }
        _output.WriteLine($"upload {x} B each, free {x + x / 2} B above the reserve: {(ex is null ? "ran" : ex.GetType().Name + ": " + ex.Message)}");
        Assert.NotNull(ex);
        Assert.False(LoraOwnership.Get(s0).Bound, "request 0 ran although the batch was refused");
        Assert.False(LoraOwnership.Get(s1).Bound);
        Assert.Equal(0, kv1.CurrentLength);

        var outs = ((IModel)cuda).ForwardBatch(Batch(), -1);
        try
        {
            using var r0 = (ISsmState)cuda.CreateSequenceState()!;
            using var r1 = (ISsmState)cuda.CreateSequenceState()!;
            using var kv2 = cuda.CreateKvCache(32);
            var refs = ((IModel)cuda).ForwardBatch([new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, SsmState = r0, Adapter = a }], -1)
                .Concat(((IModel)cuda).ForwardBatch([new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = kv2, SsmState = r1, Adapter = b }], -1)).ToArray();
            try
            {
                for (int i = 0; i < 2; i++)
                {
                    float[] got = Flat(outs[i]), want = Flat(refs[i]);
                    float d = Fx.MaxDiff(got, want, $"request {i}");
                    _output.WriteLine($"request {i}: batch vs own forward {d:G3}");
                    Assert.True(d < 1e-5f, $"request {i} of the batch differs from its own forward by {d}");
                }
                Assert.True(Fx.MaxDiff(Flat(outs[0]), Flat(outs[1]), "a vs b") > Fx.MinEffect, "the two requests must run their own adapters");
            }
            finally { foreach (var t in refs) t.Dispose(); }
        }
        finally { foreach (var t in outs) t.Dispose(); }
    }

    private static float[] Flat(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, checked((int)t.ElementCount)).ToArray();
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
        long dev0 = cuda.LoraDeviceExpertLayers, host0 = cuda.LoraHostExpertLayers;
        float[] z = Fx.Run(cuda, zero);
        for (int i = 0; i < b.Length; i++) Assert.True(b[i] == z[i], $"zero-scale adapter changed logit {i}: {b[i]} vs {z[i]}");
        Assert.True(cuda.LoraDeviceExpertLayers == dev0 && cuda.LoraHostExpertLayers == host0, "a zero-scale adapter must run the base forward (no adapted expert route)");
        using var live = Fx.RandomAdapter("l", Fx.AllSites());
        float effect = Fx.MaxDiff(Fx.Run(cuda, live), b, "live");
        _output.WriteLine($"zero-scale: bit-identical; all-sites effect {effect:G4}");
        Assert.True(effect > Fx.MinEffect);
        Assert.True(cuda.StagedLoraHook!.AppliedSites > 0 && cuda.LoraDeviceExpertLayers > dev0, "the device delta hooks and the device expert path must both have run");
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
