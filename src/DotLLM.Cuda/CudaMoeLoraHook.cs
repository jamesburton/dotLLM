using DotLLM.Core.Lora;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// Per-expert runtime LoRA for the CUDA routed-MoE path (#2108), the CUDA mirror of the CPU <c>MoeSwiGluMlp.ApplyLoraDelta</c>: for the expert being run, the
/// delta <c>y += scale * A (B x)</c> (scale <c>alpha / rank</c>) is added to that expert's gate / up GEMM output before SwiGLU and to its down GEMM output (before the
/// router weight scales the row). Factors are resident as F16 (<see cref="CudaLoraWeightsF16"/>) and read directly by the fused low-rank kernel
/// (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, #2110): widened in registers, F32 accumulate, two stream-ordered launches through a small stage-1 <c>tmp[rows, rank]</c>
/// that is BF16 by default (2026-12-03, docs/PRECISION.md E22; <c>DOTLLM_LORA_TMP=f32</c> opts out, any other value is an error), the same mode and parser as the
/// Qwen3.5 hybrid. No F32 widen scratch, no allocation after the tmp is sized, no host sync.
/// The packed expert weights are never touched or expanded. The tmp buffer is re-sized only on growth. An adapter forward never captures or replays a decode CUDA graph (the dense host bypasses every graph while an adapter is active), so no capture is keyed on the adapter; the CPU leg of a `--cpu-moe` layer receives the adapter per call and a replayed graph always computes with none.
/// <b>Build-verified only on the dev host (no NVIDIA GPU); the CUDA tests listed in the PR must run on the RTX 3060.</b>
/// </summary>
public sealed unsafe class CudaMoeLoraHook : IDisposable
{
    /// <summary>Test seam (mutants), default none.</summary>
    public enum Mutant
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Adds expert <c>(e + 1) % E</c>'s delta instead of expert <c>e</c>'s.</summary>
        WrongExpert,
        /// <summary>Drops the <c>alpha / rank</c> scale (applies it as 1).</summary>
        DropScale,
        /// <summary>Applies nothing.</summary>
        SkipAll,
        /// <summary>Swaps the site's input and output dims (invisible when hidden == expert intermediate).</summary>
        SwapDims,
        /// <summary>Skips every non-expert site (GDN, attention, shared expert) and applies the routed experts only: the pre-#2121 behaviour (#2121).</summary>
        SkipNonExpert,
        /// <summary>Drops the router site's delta (<c>mlp.gate</c>) only (#2210).</summary>
        SkipRouter,
        /// <summary>Drops the router and shared-gate-vector sites only (the pre-#2131 behaviour for them).</summary>
        SkipRouting,
        /// <summary>Applies the router delta AFTER the top-k selection (to the logits nothing reads any more), so the selection and the routing weights are the base model's (#2143).</summary>
        RouterAfterTopk,
        /// <summary>Applies the shared-expert gate delta AFTER the sigmoid (added to the scale instead of the logit) (#2143).</summary>
        GateAfterSigmoid,
        /// <summary>Applies a non-expert site's delta of the OTHER layer of the pair (<c>layer ^ 1</c>; test fixtures pair 0/1 and 2/3, so the kind matches) (#2121).</summary>
        WrongLayer,
        /// <summary>Several shared experts: expert <c>k</c> takes slice <c>(k + 1) % n</c> of the fused gate / up site's output rows, or of the fused down site's input-column blocks, instead of its own (#2143).</summary>
        WrongSharedSlice,
        /// <summary>BitNet I2_S layers: adds the gate / up delta to the relu²·GLU OUTPUT (after the activation, before the Sub-LN) instead of to the projection outputs (#2143).</summary>
        DeltaAfterActivation,
        /// <summary>Drops the shared expert's <c>mlp.shared_expert.{gate,up,down}_proj</c> deltas only (#2252).</summary>
        SkipShared,
        /// <summary>Drops the shared-expert gate vector's delta (<c>mlp.shared_expert_gate</c>) only (#2252).</summary>
        SkipSharedGateVector,
        /// <summary>Drops every gated-residual mixer <c>input_mix_weight_down</c> delta (#2252).</summary>
        SkipHcDown,
        /// <summary>Drops every gated-residual mixer <c>input_mix_weight_up</c> delta (#2252).</summary>
        SkipHcUp,
        /// <summary>Drops every gated-residual <c>block_inject_weight</c> delta (#2252).</summary>
        SkipHcInject,
        /// <summary>Drops the model-level head mixer's deltas only (#2252).</summary>
        SkipHeadMixer,
        /// <summary>Drops the per-layer token-mixer-side gated-residual mixer (<c>attn_hyper_connection.*</c>) only (#2252).</summary>
        SkipAttnHc,
        /// <summary>Drops the per-layer MoE-side gated-residual mixer (<c>mlp_hyper_connection.*</c>) only (#2252).</summary>
        SkipMlpHc,
        /// <summary>An Edge0 layer applies no routed-expert delta (#2260).</summary>
        Edge0SkipExperts,
        /// <summary>An Edge0 layer applies the gate factors to up and the up factors to gate (#2260).</summary>
        Edge0SwapGateUp,
        /// <summary>An Edge0 layer's host router and expert deltas take the other layer of the pair's factors (<c>layer ^ 1</c>, #2260).</summary>
        Edge0WrongLayer,
    }

    // Stage-1 tmp storage (#2110): BF16 by default, DOTLLM_LORA_TMP=f32 opts out; parsed with the Qwen3.5 hybrid's strict parser (an unknown value throws instead of silently defaulting).

    private readonly CudaLoraWeightsF16 _weights;
    private nint _tmp;                 // [rows, rank], BF16 (default) or F32
    private long _tmpBytes;
    private bool _disposed;

    /// <summary>The adapter this hook was staged from.</summary>
    public ILoraAdapter Source => _weights.Source;

    /// <summary>The staged F16 factors (every site of the adapter, the model-level embedding / LM-head entries included, #2332).</summary>
    internal CudaLoraWeightsF16 Weights => _weights;

    /// <summary>Layer whose experts the next <see cref="Apply"/> calls address (set by the model before each MoE layer).</summary>
    public int Layer { get; set; }

    /// <summary>Mutation for the test suite; <see cref="Mutant.None"/> in production.</summary>
    public Mutant Mutation { get; set; }

    /// <summary>Overrides the stage-1 tmp storage (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c> (BF16 unless it is <c>f32</c>).</summary>
    public bool? TmpBf16Override { get; set; }

    /// <summary>Stage-1 tmp storage of the fused delta (#2228).</summary>
    public enum TmpStorage
    {
        /// <summary>F32, 4 bytes per element.</summary>
        F32,
        /// <summary>BF16, 2 bytes per element (the Qwen4-Exp host's default).</summary>
        Bf16,
        /// <summary>q8_0: int8 plus an F16 scale per 32 ranks.</summary>
        Q8_0,
    }

    /// <summary>Test seam (#2228): stage-1 tmp storage; wins over <see cref="TmpBf16Override"/> and <c>DOTLLM_LORA_TMP</c> (which also accepts <c>q8_0</c> here).</summary>
    public TmpStorage? TmpStorageOverride { get; set; }

    /// <summary>Test seam: kernel mutant of the q8_0 stage 1 (0 = none, 1 = scale stored as 1, 2 = truncate instead of round).</summary>
    internal int Q8Mutant { get; set; }

    private TmpStorage? _envStorage;   // null = not resolved (BF16, the default)
    private readonly bool _allowQ8Tmp;

    /// <summary>
    /// Whether this hook's host may run the q8_0 stage-1 tmp (#2228): only the Qwen4-Exp host (<c>allowQ8Tmp</c> at construction). On every other host a
    /// <c>DOTLLM_LORA_TMP=q8_0</c> is ignored (BF16, the default) with a one-time warning, so the env means the same thing at load on every host and never throws mid-forward.
    /// </summary>
    public bool AllowQ8Tmp => _allowQ8Tmp;

    /// <summary>Stage-1 tmp storage this hook runs with right now: <see cref="TmpStorageOverride"/>, else <see cref="TmpBf16Override"/>, else the environment as read at construction (never re-read per site: reading it allocates).</summary>
    public TmpStorage StorageEffective => Storage;

    private TmpStorage Storage
    {
        get
        {
            if (TmpStorageOverride is { } o) return o;
            if (TmpBf16Override is { } b) return b ? TmpStorage.Bf16 : TmpStorage.F32;
            return _envStorage ?? TmpStorage.Bf16;
        }
    }

    private static int s_q8IgnoredWarned;

    /// <summary>Number of times the "q8_0 ignored on this host" warning was written (once per process); for tests.</summary>
    internal static int Q8IgnoredWarnings => Volatile.Read(ref s_q8IgnoredWarned);

    /// <summary>
    /// Parses <c>DOTLLM_LORA_TMP</c>: unset / blank / <c>bf16</c> is BF16, <c>f32</c> is F32, <c>q8_0</c> is q8_0 when <paramref name="allowQ8"/> and otherwise ignored (BF16) with a
    /// one-time warning; anything else throws <see cref="ArgumentException"/> (a typo is never a silent default). Called at load / staging, never per site.
    /// </summary>
    internal static TmpStorage ParseTmpEnv(string? v, bool allowQ8)
    {
        if (string.IsNullOrWhiteSpace(v) || v.Equals("bf16", StringComparison.OrdinalIgnoreCase)) return TmpStorage.Bf16;
        if (v.Equals("f32", StringComparison.OrdinalIgnoreCase)) return TmpStorage.F32;
        if (v.Equals("q8_0", StringComparison.OrdinalIgnoreCase))
        {
            if (allowQ8) return TmpStorage.Q8_0;
            if (Interlocked.Exchange(ref s_q8IgnoredWarned, 1) == 0)
                Console.Error.WriteLine("[dotllm] warning: DOTLLM_LORA_TMP=q8_0 is only supported by the Qwen4-Exp CUDA host; ignored here (BF16 stage-1 tmp).");
            return TmpStorage.Bf16;
        }
        throw new ArgumentException($"DOTLLM_LORA_TMP='{v}' is not one of f32, bf16 (q8_0 is also accepted by the Qwen4-Exp CUDA host).");
    }

    private long TmpBytes(int rows) => TmpBytesFor(rows, _weights.Rank, Storage);

    private void LaunchDelta(CudaKernels kernels, nint x, nint b, nint a, nint y, int rows, int inDim, int outDim, int rank, float scale, nint stream)
    {
        var st = Storage;
        if (st == TmpStorage.Q8_0)
        {
            if (!kernels.HasLoraDeltaQ8) throw new NotSupportedException("LoRA q8_0 stage-1 tmp: lora_delta_f16_q8.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
            kernels.LaunchLoraDeltaQ8(x, b, a, _tmp, y, rows, inDim, outDim, rank, scale, stream, Q8Mutant);
        }
        else kernels.LaunchLoraDeltaF16(x, b, a, _tmp, y, rows, inDim, outDim, rank, scale, stream, rank, st == TmpStorage.Bf16);
    }

    /// <summary>Number of <see cref="Apply"/> calls that found a site and ran the delta (lets a test prove the hook was reached).</summary>
    public long AppliedSites { get; private set; }

    /// <summary>Resident device bytes of the staged F16 factors.</summary>
    public long DeviceBytes => _weights.DeviceBytes + _blockBytes;

    /// <summary>Stages <paramref name="adapter"/> on the device as F16 factors.</summary>
    /// <param name="adapter">The adapter (every site must already be validated as a routed-expert site).</param>
    /// <param name="numExperts">Routed experts per layer.</param>
    /// <param name="include">Optional site-name filter (the dense host stages only the <c>mlp.*</c> sites here: attention and dense-FFN factors are staged by its own path).</param>
    /// <param name="allowQ8Tmp">True only on the Qwen4-Exp host: <c>DOTLLM_LORA_TMP=q8_0</c> selects the q8_0 stage-1 tmp there and is ignored (warned once) elsewhere.</param>
    public CudaMoeLoraHook(ILoraAdapter adapter, int numExperts, Func<string, bool>? include = null, bool allowQ8Tmp = false)
    {
        _allowQ8Tmp = allowQ8Tmp;
        _envStorage = ParseTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"), allowQ8Tmp);   // once, at staging: an invalid value fails here, not mid-forward
        _weights = CudaLoraWeightsF16.Stage(adapter, include);
        NumExperts = numExperts;
    }

    /// <summary>Routed experts of the layer being run (the model sets it per layer; layers may differ). Only the wrong-expert mutant reads it.</summary>
    public int NumExperts { get; set; }

    /// <summary>
    /// Adds the adapter's delta for expert <paramref name="expert"/>'s <paramref name="proj"/> (<c>gate_proj</c>, <c>up_proj</c> or <c>down_proj</c>) of
    /// <see cref="Layer"/> to <paramref name="y"/>, from the F32 input rows <paramref name="x"/> (<paramref name="rows"/> x in). No-op when the adapter does
    /// not target that site, and when the scale is 0 (so <paramref name="y"/> stays bit-identical).
    /// </summary>
    /// <param name="kernels">Kernel launcher (the fused LoRA delta).</param>
    /// <param name="stream">Stream the base projection ran on; the delta is stream-ordered after it.</param>
    /// <param name="expert">Expert index within the layer.</param>
    /// <param name="proj">Projection kind.</param>
    /// <param name="x">Device F32 input rows.</param>
    /// <param name="y">Device F32 output rows to accumulate into.</param>
    /// <param name="rows">Row count (tokens routed to this expert).</param>
    public void Apply(CudaKernels kernels, nint stream, int expert, string proj, nint x, nint y, int rows)
    {
        if (Mutation == Mutant.SkipAll || rows <= 0) return;
        int e = Mutation == Mutant.WrongExpert ? (expert + 1) % Math.Max(NumExperts, 1) : expert;
        if (!_weights.TryGet(Layer, $"mlp.experts.{e}.{proj}", out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        if (scale == 0f) return;   // y + 0 would turn -0 into +0: leave y untouched
        if (Mutation == Mutant.DropScale) scale = 1f;
        EnsureTmp(TmpBytes(rows));

        if (Mutation == Mutant.SwapDims)
        {
            // The kernel reads the factors itself, so a swapped dim would read past the staged F16 buffers: run the mutant on zero-padded copies (test-only path).
            long bBytes = (long)rank * inDim * sizeof(ushort), aBytes = (long)outDim * rank * sizeof(ushort);
            const long Pad = 1 << 16;
            CudaDriverApi.cuMemAlloc_v2(out nint bPad, (nuint)(bBytes + Pad)).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out nint aPad, (nuint)(aBytes + Pad)).ThrowOnError();
            try
            {
                CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();   // the base projection finished before the (test-only) padded copies are made
                CudaDriverApi.cuMemsetD8_v2(bPad, 0, (nuint)(bBytes + Pad)).ThrowOnError();
                CudaDriverApi.cuMemsetD8_v2(aPad, 0, (nuint)(aBytes + Pad)).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoDAsync_v2(bPad, b, (nuint)bBytes, stream).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoDAsync_v2(aPad, a, (nuint)aBytes, stream).ThrowOnError();
                LaunchDelta(kernels, x, bPad, aPad, y, rows, outDim, inDim, rank, scale, stream);
                CudaDriverApi.cuStreamSynchronize(stream).ThrowOnError();
            }
            finally { CudaDriverApi.cuMemFree_v2(bPad); CudaDriverApi.cuMemFree_v2(aPad); }
        }
        else
        {
            LaunchDelta(kernels, x, b, a, y, rows, inDim, outDim, rank, scale, stream);   // y += scale * A (B x), F32 accumulate
        }
        AppliedSites++;
    }

    /// <summary>
    /// Adds the adapter's delta for a NON-expert site (<paramref name="proj"/>: a GDN projection, <c>q/k/v/o_proj</c> or <c>mlp.shared_expert.*_proj</c>) of <see cref="Layer"/> to
    /// <paramref name="y"/>, from the F32 input rows <paramref name="x"/> (<paramref name="rows"/> x in), after the base projection (#2121). No-op when the adapter does not target the
    /// site, and when the scale is 0 (so <paramref name="y"/> stays bit-identical).
    /// </summary>
    /// <param name="kernels">Kernel launcher (the fused LoRA delta).</param>
    /// <param name="stream">Stream the base projection ran on; the delta is stream-ordered after it.</param>
    /// <param name="proj">Site name.</param>
    /// <param name="x">Device F32 input rows.</param>
    /// <param name="y">Device F32 output rows to accumulate into.</param>
    /// <param name="rows">Row count.</param>
    public void ApplySite(CudaKernels kernels, nint stream, string proj, nint x, nint y, int rows)
    {
        if (Mutation is Mutant.SkipAll or Mutant.SkipNonExpert || (Mutation == Mutant.SkipRouter && proj == "mlp.gate") || rows <= 0) return;
        if (Mutation == Mutant.SkipRouting && proj is "mlp.gate" or "mlp.shared_expert_gate") return;
        if (SiteMutantSkips(proj)) return;
        int layer = Mutation == Mutant.WrongLayer ? Layer ^ 1 : Layer;
        if (!_weights.TryGet(layer, proj, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        if (scale == 0f) return;   // y + 0 would turn -0 into +0: leave y untouched
        if (Mutation == Mutant.DropScale) scale = 1f;
        EnsureTmp(TmpBytes(rows));
        LaunchDelta(kernels, x, b, a, y, rows, inDim, outDim, rank, scale, stream);   // y += scale * A (B x), F32 accumulate
        AppliedSites++;
    }

    /// <summary>The #2252 site-drop mutants: true when the active mutant removes <paramref name="proj"/>'s delta.</summary>
    private bool SiteMutantSkips(string proj) => Mutation switch
    {
        Mutant.SkipShared => proj is "mlp.shared_expert.gate_proj" or "mlp.shared_expert.up_proj" or "mlp.shared_expert.down_proj",
        Mutant.SkipSharedGateVector => proj == "mlp.shared_expert_gate",
        Mutant.SkipHcDown => proj.EndsWith(".input_mix_weight_down", StringComparison.Ordinal),
        Mutant.SkipHcUp => proj.EndsWith(".input_mix_weight_up", StringComparison.Ordinal),
        Mutant.SkipHcInject => proj.EndsWith(".block_inject_weight", StringComparison.Ordinal),
        Mutant.SkipHeadMixer => proj.StartsWith("hyper_connection_mixer.", StringComparison.Ordinal),
        Mutant.SkipAttnHc => proj.StartsWith("attn_hyper_connection.", StringComparison.Ordinal),
        Mutant.SkipMlpHc => proj.StartsWith("mlp_hyper_connection.", StringComparison.Ordinal),
        _ => false,
    };

    /// <summary>
    /// The delta of a gated-residual (hyper-connection) mixer site (#2252) over F16 scratch, in place: <c>y = rn_f16(y + scale * A (B x))</c> for <paramref name="proj"/> of <see cref="Layer"/>
    /// (the head mixer lives at layer -1). The compact arm of the qwen4exp host keeps the mixer's activations in F16, so the delta runs through the F16-activation kernels
    /// (<see cref="CudaKernels.LaunchLoraDeltaF16Act"/>, as the MLA hook) and nothing is widened to F32. No-op when the adapter does not target the site or the scale is 0.
    /// </summary>
    /// <param name="kernels">Kernel launcher.</param>
    /// <param name="stream">Stream the base projection ran on.</param>
    /// <param name="proj">Site name.</param>
    /// <param name="xF16">Device F16 input rows <c>[rows, inDim]</c>.</param>
    /// <param name="yF16">Device F16 output rows <c>[rows, outDim]</c>, updated in place.</param>
    /// <param name="rows">Row count.</param>
    public void ApplySiteF16(CudaKernels kernels, nint stream, string proj, nint xF16, nint yF16, int rows)
    {
        if (Mutation is Mutant.SkipAll or Mutant.SkipNonExpert || rows <= 0 || SiteMutantSkips(proj)) return;
        int layer = Mutation == Mutant.WrongLayer ? Layer ^ 1 : Layer;
        if (!_weights.TryGet(layer, proj, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        if (scale == 0f) return;   // y + 0 would turn -0 into +0: leave y untouched
        if (!kernels.HasLoraDeltaF16Act)
            throw new NotSupportedException("CUDA qwen4exp LoRA: lora_delta_f16act.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (Mutation == Mutant.DropScale) scale = 1f;
        // The F16-activation kernels have F32 and BF16 stage-1 tmp only (no q8_0 variant): a q8_0 hook runs these few small mixer sites with BF16 tmp (wider than q8_0, so never less accurate).
        bool bf16 = Storage != TmpStorage.F32;
        EnsureTmp((long)rows * rank * (bf16 ? sizeof(ushort) : sizeof(float)));
        var mode = bf16 ? CudaKernels.LoraTmpMode.Bf16 : CudaKernels.LoraTmpMode.F32;
        kernels.LaunchLoraDeltaF16Act(xF16, b, a, _tmp, yF16, rows, inDim, outDim, rank, scale, stream, mode);
        AppliedSites++;
    }

    /// <summary>
    /// The delta of a FUSED site restricted to output rows [<paramref name="sliceIndex"/> * <paramref name="sliceWidth"/>, +<paramref name="sliceWidth"/>) (#2143, several shared experts): the A factor
    /// is <c>[outDim, rank]</c> row-major, so a slice of output rows is a contiguous block starting <c>sliceIndex * sliceWidth * rank</c> F16 elements in. <paramref name="y"/> is the slice's own
    /// <c>[rows, sliceWidth]</c> buffer. No-op when the adapter does not target the site or the scale is 0.
    /// </summary>
    public void ApplySiteOutputSlice(CudaKernels kernels, nint stream, string proj, nint x, nint y, int rows, int sliceIndex, int sliceCount, int sliceWidth)
    {
        if (Mutation is Mutant.SkipAll or Mutant.SkipNonExpert || rows <= 0) return;
        int layer = Mutation == Mutant.WrongLayer ? Layer ^ 1 : Layer;
        if (!_weights.TryGet(layer, proj, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        if (outDim != sliceCount * sliceWidth)
            throw new InvalidOperationException($"LoRA site '{proj}' has output width {outDim}, but the layer has {sliceCount} shared experts of width {sliceWidth}.");
        if (scale == 0f) return;
        if (Mutation == Mutant.DropScale) scale = 1f;
        int k = Mutation == Mutant.WrongSharedSlice ? (sliceIndex + 1) % sliceCount : sliceIndex;
        EnsureTmp(TmpBytes(rows));
        nint aSlice = a + (nint)((long)k * sliceWidth * rank * sizeof(ushort));
        LaunchDelta(kernels, x, b, aSlice, y, rows, inDim, sliceWidth, rank, scale, stream);
        AppliedSites++;
    }

    private readonly Dictionary<(int Layer, string Proj, int Count), nint> _inputBlocks = [];   // per fused site: n contiguous [rank, sliceWidth] F16 blocks of the B factor (#2143)
    private long _blockBytes;

    /// <summary>
    /// The delta of a FUSED site restricted to INPUT columns of expert <paramref name="sliceIndex"/> (#2143, the down factor of several shared experts): <c>y += scale * A (B[:, slice] x)</c> with
    /// <paramref name="x"/> the expert's own <c>[rows, sliceWidth]</c> activations and <paramref name="y"/> its own down output. B is <c>[rank, n*sliceWidth]</c> row-major, so a column block is not contiguous:
    /// on first use the site's B is split into n contiguous <c>[rank, sliceWidth]</c> F16 blocks (one 2D device copy per block, adapter-sized, counted in <see cref="DeviceBytes"/>), after which each expert's
    /// delta is a plain launch. No activation concatenation, no per-forward allocation after the first use.
    /// </summary>
    public void ApplySiteInputSlice(CudaKernels kernels, nint stream, string proj, nint x, nint y, int rows, int sliceIndex, int sliceCount, int sliceWidth)
    {
        if (Mutation is Mutant.SkipAll or Mutant.SkipNonExpert || rows <= 0) return;
        int layer = Mutation == Mutant.WrongLayer ? Layer ^ 1 : Layer;
        if (!_weights.TryGet(layer, proj, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        if (inDim != sliceCount * sliceWidth)
            throw new InvalidOperationException($"LoRA site '{proj}' has input width {inDim}, but the layer has {sliceCount} shared experts of width {sliceWidth}.");
        if (scale == 0f) return;
        if (Mutation == Mutant.DropScale) scale = 1f;
        if (!_inputBlocks.TryGetValue((layer, proj, sliceCount), out nint blocks))
        {
            long bytes = (long)sliceCount * rank * sliceWidth * sizeof(ushort);
            CudaDriverApi.cuMemAlloc_v2(out blocks, (nuint)bytes).ThrowOnError();
            for (int k = 0; k < sliceCount; k++)
            {
                var copy = new CudaDriverApi.CudaMemcpy2D
                {
                    SrcMemoryType = CudaDriverApi.CU_MEMORYTYPE_DEVICE, SrcDevice = b + (nint)((long)k * sliceWidth * sizeof(ushort)), SrcPitch = (nuint)((long)inDim * sizeof(ushort)),
                    DstMemoryType = CudaDriverApi.CU_MEMORYTYPE_DEVICE, DstDevice = blocks + (nint)((long)k * rank * sliceWidth * sizeof(ushort)), DstPitch = (nuint)((long)sliceWidth * sizeof(ushort)),
                    WidthInBytes = (nuint)((long)sliceWidth * sizeof(ushort)), Height = (nuint)rank,
                };
                if (CudaDriverApi.cuMemcpy2DAsync_v2(ref copy, stream) != 0)
                    for (int r = 0; r < rank; r++)
                        CudaDriverApi.cuMemcpyDtoDAsync_v2(blocks + (nint)(((long)k * rank + r) * sliceWidth * sizeof(ushort)), b + (nint)(((long)r * inDim + (long)k * sliceWidth) * sizeof(ushort)), (nuint)((long)sliceWidth * sizeof(ushort)), stream).ThrowOnError();
            }
            _inputBlocks[(layer, proj, sliceCount)] = blocks;
            _blockBytes += bytes;
        }
        int e = Mutation == Mutant.WrongSharedSlice ? (sliceIndex + 1) % sliceCount : sliceIndex;
        EnsureTmp(TmpBytes(rows));
        nint block = blocks + (nint)((long)e * rank * sliceWidth * sizeof(ushort));
        LaunchDelta(kernels, x, block, a, y, rows, sliceWidth, outDim, rank, scale, stream);
        AppliedSites++;
    }

    /// <summary>True when the adapter targets <paramref name="proj"/> of <see cref="Layer"/> with a non-zero scale (so <see cref="ApplySite"/> would change <c>y</c>): a host that must restructure its compute for the delta (the shared-expert gate logit) asks first and keeps its fused path otherwise.</summary>
    public bool Targets(string proj)
    {
        if (Mutation is Mutant.SkipAll or Mutant.SkipNonExpert || (Mutation == Mutant.SkipRouting && proj is "mlp.gate" or "mlp.shared_expert_gate") || SiteMutantSkips(proj)) return false;
        int layer = Mutation == Mutant.WrongLayer ? Layer ^ 1 : Layer;
        return _weights.TryGet(layer, proj, out _, out _, out _, out _, out _, out float siteScale) && siteScale != 0f;
    }

    /// <summary>Stage-1 tmp format this hook runs with right now (true = BF16): <see cref="TmpBf16Override"/>, else the environment.</summary>
    public bool TmpBf16Effective => Storage == TmpStorage.Bf16;

    /// <summary>Bytes of the stage-1 tmp currently allocated (0 before the first reservation).</summary>
    public long TmpCapacityBytes => _tmpBytes;

    /// <summary>Stage-1 tmp bytes for <paramref name="rows"/> rows of rank <paramref name="rank"/>.</summary>
    public static long TmpBytesFor(int rows, int rank, bool bf16) => TmpBytesFor(rows, rank, bf16 ? TmpStorage.Bf16 : TmpStorage.F32);

    /// <summary>Stage-1 tmp bytes for <paramref name="rows"/> rows of rank <paramref name="rank"/> in <paramref name="storage"/>: F32 4 B, BF16 2 B per element; q8_0 one int8 per rank plus one F16 scale per 32 ranks (16-byte aligned scale block, <see cref="CudaKernels.LoraQ8TmpBytes"/>).</summary>
    public static long TmpBytesFor(int rows, int rank, TmpStorage storage) => storage switch
    {
        TmpStorage.Q8_0 => CudaKernels.LoraQ8TmpBytes(rows, rank),
        TmpStorage.Bf16 => (long)rows * rank * sizeof(ushort),
        _ => (long)rows * rank * sizeof(float),
    };

    /// <summary>
    /// Sizes (and admits) the stage-1 tmp for a forward of <paramref name="rows"/> rows BEFORE any compute of that forward is enqueued (#2143 review), so a long prefill after a
    /// short one is admitted or refused up front and <see cref="ApplySite"/> never grows it mid-forward. A refusal leaves the previous tmp in place.
    /// </summary>
    /// <param name="rows">The forward's token count (no site of it runs more rows).</param>
    public void ReserveTmp(int rows)
    {
        if (rows > 0) EnsureTmp(TmpBytes(rows));
    }

    /// <summary>Frees the stage-1 tmp (#2292); the next <see cref="ReserveTmp"/> allocates again. The stream must be idle.</summary>
    internal void ReleaseTmp()
    {
        if (_tmp != 0) CudaDriverApi.cuMemFree_v2(_tmp);
        _tmp = 0;
        _tmpBytes = 0;
    }

    private void EnsureTmp(long bytes)
    {
        if (_tmp != 0 && _tmpBytes >= bytes) return;
        // #2143: admitted, and allocated before the old tmp is released, so a refusal or a failed allocation leaves the previous (valid) tmp in place, never a freed pointer.
        CudaAdmission.EnsureFits($"LoRA stage-1 scratch ({bytes} bytes)", bytes, remedies: "Use a lower-rank adapter, a shorter prompt, or free GPU memory");
        CudaDriverApi.cuMemAlloc_v2(out nint grown, (nuint)bytes).ThrowOnError();
        if (_tmp != 0) CudaDriverApi.cuMemFree_v2(_tmp);
        _tmp = grown;
        _tmpBytes = bytes;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _weights.Dispose();
        foreach (var blocks in _inputBlocks.Values) CudaDriverApi.cuMemFree_v2(blocks);
        _inputBlocks.Clear();
        if (_tmp != 0) { CudaDriverApi.cuMemFree_v2(_tmp); _tmp = 0; }
    }
}
