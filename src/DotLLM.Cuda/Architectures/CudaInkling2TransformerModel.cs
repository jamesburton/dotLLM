using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Cuda.Architectures;

/// <summary>Switches of the CUDA Inkling 2 forward (#2165). The defaults are the shipped configuration (the Vulkan model's: F16 activations, F16 KV, BF16 conv state and loop controllers).</summary>
/// <param name="MaxChunk">Tokens per prefill chunk (activation scratch is sized for it). At most 4096.</param>
/// <param name="ConvStateF16">Store the carried short-conv state as F16 instead of BF16 (the Vulkan #2084 trial arm; the user's 2026-11-26 ruling keeps BF16 the default).</param>
/// <param name="RoundConvHistory">Round the in-batch conv history through the state format (#2039: an N-row forward equals N single-row forwards). False is a test mutant.</param>
public sealed record CudaInkling2Options(int MaxChunk = 128, bool ConvStateF16 = false, bool RoundConvHistory = true)
{
    /// <summary>
    /// Options from the environment. <c>DOTLLM_INKLING2_CUDA_CHUNK</c> (prefill chunk), <c>DOTLLM_INKLING2_CONV_STATE</c> (<c>bf16|f16</c>). The arms that exist only on other backends are refused by name rather
    /// than ignored: <c>DOTLLM_INKLING2_KV=q8_0</c> and <c>DOTLLM_INKLING2_ACT=bf16|f32</c> (Vulkan arms), <c>DOTLLM_INKLING2_CONV_STATE=f32</c> and
    /// <c>DOTLLM_INKLING2_LOOP_CONTROLLER</c> other than <c>bf16</c> (CPU A/B arms). A bad value throws.
    /// </summary>
    public static CudaInkling2Options FromEnvironment() => FromValues(
        Environment.GetEnvironmentVariable("DOTLLM_INKLING2_CUDA_CHUNK"), Environment.GetEnvironmentVariable("DOTLLM_INKLING2_KV"), Environment.GetEnvironmentVariable("DOTLLM_INKLING2_ACT"),
        Environment.GetEnvironmentVariable("DOTLLM_INKLING2_LOOP_CONTROLLER"), Environment.GetEnvironmentVariable("DOTLLM_INKLING2_CONV_STATE"));

    /// <summary>The parser behind <see cref="FromEnvironment"/> (the raw values of the five variables; null / empty = unset), so the refusals are testable without touching the process environment.</summary>
    internal static CudaInkling2Options FromValues(string? chunk, string? kv, string? act, string? loopController, string? convState)
    {
        var o = new CudaInkling2Options();
        if (!string.IsNullOrEmpty(chunk)) o = o with { MaxChunk = int.Parse(chunk, System.Globalization.CultureInfo.InvariantCulture) };
        if (!string.IsNullOrEmpty(kv) && !kv.Equals("f16", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException($"DOTLLM_INKLING2_KV='{kv}': the CUDA Inkling 2 model stores K/V as F16 only (the q8_0 KV arm is Vulkan-only; see issue #2179).");
        if (!string.IsNullOrEmpty(act) && !act.Equals("f16", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException($"DOTLLM_INKLING2_ACT='{act}': the CUDA Inkling 2 model stores activations as F16 only (CLAUDE.md precision rule 1; the bf16 / f32 arms are Vulkan and measurement arms).");
        if (!string.IsNullOrEmpty(loopController) && !loopController.Equals("bf16", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException($"DOTLLM_INKLING2_LOOP_CONTROLLER='{loopController}': the CUDA Inkling 2 model stores the loop controllers as BF16 (user ruling 2026-11-26; docs/INKLING2.md section 8); the F32 / Q8_0 / F16 arms are CPU A/B overrides.");
        if (!string.IsNullOrEmpty(convState))
            o = o with
            {
                ConvStateF16 = convState.ToLowerInvariant() switch
                {
                    "f16" => true,
                    "bf16" => false,
                    "f32" => throw new NotSupportedException("DOTLLM_INKLING2_CONV_STATE=f32: the CUDA Inkling 2 model has no F32 conv state (CPU A/B arm); use bf16 or f16."),
                    _ => throw new ArgumentException($"DOTLLM_INKLING2_CONV_STATE='{convState}': expected bf16 or f16 for the CUDA model."),
                },
            };
        return o;
    }
}

/// <summary>Deliberately wrong implementations used to prove the CUDA tests can fail (CLAUDE.md "Prove the Test Can Fail"); the CUDA mirror of the CPU <c>Inkling2Mutant</c>. Test-only.</summary>
internal enum CudaInkling2Mutant
{
    /// <summary>The real behaviour.</summary>
    None,
    /// <summary>The decode graph keeps replaying with the position of its first token (the device position word is not refreshed).</summary>
    GraphStalePos,
    /// <summary>The batched controller ctrl-in launch (#2542) reads controller 0's operands for every controller.</summary>
    CtrlInBatchReadsFirst,
    /// <summary>The batched controller GEMV launches (#2542) read matrix 0's weights and input for every matrix.</summary>
    CtrlGemmBatchReadsFirst,
    /// <summary>The batched controller ctrl-out launch (#2542) reads controller 0's operands for every controller.</summary>
    CtrlOutBatchReadsFirst,
    /// <summary>The failed-forward dirty flag is ignored: the pre-#2543 host, which resets at position 0 only when the length is non-zero.</summary>
    NoDirtyReset,
    /// <summary>Two passes of the looped core instead of three.</summary>
    DropLastPass,
    /// <summary>The per-head attention sink logit is zeroed.</summary>
    NoSink,
    /// <summary>The relative-position projection is zeroed (no relative bias).</summary>
    NoRelativeBias,
    /// <summary>The global layers' log-scaling factor is 1.</summary>
    NoLogScale,
    /// <summary>The per-expert NVFP4 / bank scale is not applied.</summary>
    NoExpertScale,
    /// <summary>The loop controllers are skipped (no messages on the later passes).</summary>
    NoControl,
    /// <summary>The in-batch conv history is read unrounded (the pre-#2039 behaviour).</summary>
    NoHistoryRounding,
    /// <summary>The local layers' K/V ring is two positions smaller than window + chunk (a chunk overwrites keys its earliest token still reads).</summary>
    RingTooSmall,
    /// <summary>DoRA (#2516): no layer-site g is applied anywhere (the adapter runs as plain LoRA).</summary>
    DoraDropG,
    /// <summary>DoRA (#2516): every g table is read one row late.</summary>
    DoraShiftedG,
    /// <summary>LoRA: the site named by <see cref="CudaInkling2TransformerModel.LoraMutantSite"/> is skipped.</summary>
    LoraSkipSite,
    /// <summary>LoRA: the adapter is looked up by the cache SLOT instead of the physical layer.</summary>
    LoraSlotKeyed,
    /// <summary>LoRA: the adapter of another layer of the same kind (<c>(layer + 2) % layers</c>) is applied.</summary>
    LoraWrongLayer,
    /// <summary>LoRA: the adapter applies on the first pass only.</summary>
    LoraPass0Only,
    /// <summary>LoRA: the expert gate / up delta is added BEFORE the per-expert scale.</summary>
    LoraBeforeExpertScale,
    /// <summary>LoRA: the expert gate and up deltas swap halves.</summary>
    LoraSwapGateUp,
    /// <summary>LoRA: the expert down delta is added after the routing weight (so it is not routing-weighted).</summary>
    LoraDownAfterRouteWeight,
    /// <summary>LoRA: the <c>alpha / rank</c> scale is dropped (applied as 1).</summary>
    LoraDropScale,
    /// <summary>LoRA: every site uses the adapter-wide <c>alpha / rank</c> scale instead of its own per-site scale (#2207).</summary>
    LoraGlobalScale,
    /// <summary>LoRA: the sequence state is not bound to the adapter that advanced it (a cross-adapter continuation is no longer refused).</summary>
    LoraNoOwnershipGuard,
}

/// <summary>
/// CUDA forward of Thinking Machines Inkling 2 (<c>inkling2_loop</c>, Inkling-2-Mini; issue #2165, epic #2025), with runtime LoRA on every site of <see cref="Inkling2Lora"/> (#2143).
/// CPU reference: <see cref="Inkling2TransformerModel"/>; the kernels are a close port of the Vulkan shaders (<c>native/kernels/inkling2.cu</c>, <c>native/vulkan/shaders/inkling2_*.glsl</c>); the layer-by-layer
/// semantics and the oracle are in <c>docs/INKLING2.md</c>.
/// </summary>
/// <remarks>
/// <para><b>Precision (CLAUDE.md rules 1 and 2).</b> Every stored activation is F16 and every kernel accumulates and reduces in F32 registers / shared memory, rounding once on store. KV history is F16, the short-conv
/// state is BF16 (F16 opt-in), the loop-controller matrices are BF16 (converted once at load from the GGUF's F32: <c>loop_msg_query</c> + 12 layers x 4 x (down 4608x64, gain 64x2304, forget 64x2304) = 56.8 MB;
/// the user's 2026-11-26 ruling, evidence in docs/INKLING2.md section 8: F32 3.91e-3 / Q8_0 3.94e-3 / F16 4.21e-3 / BF16 4.10e-3 mean KL, indistinguishable). Quantized weights run quantized: NVFP4 expert banks (with their
/// per-expert F32 scale) and Q8_0 matrices are decoded in registers by the kernels; nothing is expanded to a wider stored copy. The only F32 on the device are the GGUF's own F32 weight vectors (norm gains, depth
/// queries, clips, conv taps, router, expert scales, ~33 MB, uploaded verbatim) and the returned logits.</para>
/// <para><b>KV.</b> Position-major <c>[position][kv head][128]</c>. Local (sliding-window) slots are a ring of <c>window + MaxChunk</c> positions (a chunk writes all its K/V before attending, so a ring of exactly
/// <c>window</c> positions would let a later token overwrite a key an earlier one still reads); global slots are linear and grow by doubling. Each of the 48 cache slots (24 physical layers + 2 extra passes of the
/// 12-layer core) has its own K/V and four conv states. The model owns its sequence state like the CPU model: positions must continue it, and a call at position 0 restarts it.</para>
/// <para><b>Admission.</b> The whole load (weights, scratch, KV, conv state) is admitted against free VRAM before the first upload; a model that does not fit is refused by name with the per-component bytes, never
/// spilled. The 17.6 GB Inkling-2-Mini NVFP4 file does not fit a 12 GB card: expert offload is issue #2178.</para>
/// <para><b>Not on CUDA yet (refused by name, never run as something else).</b> Image input (#2176) and the MTP/DSpark drafter (#2177).</para>
/// <para><b>Load route.</b> mmap'd GGUF -> <c>cuMemcpyHtoD</c> per tensor (the existing CUDA loader route; the DirectStorage-to-CUDA route of CLAUDE.md rule 3 does not exist in this tree: a driver-staged host bounce, the
/// bytes are the weight bytes). The loop controllers go through one transient native narrowing buffer (BF16, 56.8 MB total, bounded).</para>
/// <para><b>Build-verified only on the dev host (no NVIDIA GPU): the CUDA tests listed in the PR must run on the RTX 3060.</b></para>
/// </remarks>
public sealed unsafe partial class CudaInkling2TransformerModel : IModel, IImageInputModel, DotLLM.Models.Architectures.DSpark.IInkling2DrafterRefusal
{
    /// <summary>Refusal of an image request (until issue #2176 lands).</summary>
    public const string ImageRefusal = "The CUDA Inkling 2 model does not run the vision tower yet (image prefill on CUDA: https://github.com/jamesburton/dotLLM/issues/2176); an image request is refused rather than answered as text only. Use the CPU or Vulkan backend for image input.";

    /// <summary>Refusal of the MTP/DSpark drafter (until issue #2177 lands).</summary>
    public const string DrafterRefusal = "The CUDA Inkling 2 model does not host the MTP/DSpark drafter yet (https://github.com/jamesburton/dotLLM/issues/2177); the drafter is not attached and the target decodes without speculation. Use the CPU or Vulkan backend for DSpark.";

    /// <inheritdoc/>
    string DotLLM.Models.Architectures.DSpark.IInkling2DrafterRefusal.DrafterRefusalMessage => DrafterRefusal;

    private sealed class Mat
    {
        public required nint Ptr;
        public required QuantizationType Qt;
        public required int In, Out;
        public N2Nf? Nf;        // Neutrino-2 nf projection (#2510): Ptr is the code payload
        public bool Q8G64;      // Neutrino-2 q8_g64 blob (codes, then f16 scales)
        public I2Wt Wt => Qt switch { QuantizationType.Q8_0 => I2Wt.Q8_0, QuantizationType.BF16 => I2Wt.Bf16, QuantizationType.NVFP4 => I2Wt.Nvfp4, _ => throw new NotSupportedException($"CUDA Inkling 2 has no kernel for {Qt}.") };
    }

    private sealed class LoopW
    {
        public required nint MsgQuery;               // BF16 [4][H]
        public required Mat[] Down, Gain, Forget;
    }

    private sealed class Layer
    {
        public required bool Local;
        public required int Extent;
        public required Mat Wq, Wk, Wv, Wo, Gate, Rel, Sink;
        public Mat? KConvProj, VConvProj;
        public required nint QClip, RelClip, RelBias, KConv, VConv, PostConv, FfnPostConv, FfnResQuery, FfnNorm, ExpBias, Router;
        public nint AttnNorm, QInpNorm, KInpNorm, VInpNorm, AttnResQuery;
        public required nint GateUp, Down;
        public required QuantizationType GateUpQt, DownQt;
        public nint GateUpScale, DownScale;
        public LoopW? Loop;
        public bool RouterQ8;           // Neutrino-2: Router is a q8_g64 blob
        public N2Experts? N2Exp;        // Neutrino-2: trellis expert banks
        public N2Rot? RotAttn, RotO;    // Neutrino-2: r51 spaces of the attention inputs and of o_proj
    }

    private sealed class Slot
    {
        public required nint KConv, VConv, AttnConv, FfnConv;
        public required bool Local;
        public nint K, V;
        public int Capacity;   // positions
    }

    private readonly CudaContext _context;
    private readonly CudaStream _stream;
    private readonly CudaInkling2Kernels _k;
    private readonly GgufFile? _gguf;   // null for a Neutrino-2 model built from its containers (#2510)
    private readonly Inkling2Config _c;
    private readonly CudaInkling2Options _opt;
    private readonly Layer[] _layers;
    private readonly Slot[] _slots;
    private readonly Mat _embed, _output;
    private readonly nint _tokEmbNorm, _outputNorm, _outputResQuery;
    private readonly int _H, _vocab, _nh, _nkv, _hd, _nPhys, _chunk, _ff, _topk, _experts, _qW, _kvW, _relLen, _ringCap, _maxBlocks;
    private readonly float _eps;
    private readonly List<nint> _allocs = [];
    private readonly long _weightBytes;
    private long _scratchBytes, _slotBytes, _convBytes, _controllerBytes;
    private bool _disposed;
    private int _length;
    // Set before the first chunk of a forward is enqueued, cleared when the forward completes (#2543). i2_conv advances the conv windows in place and
    // K/V rows are appended per chunk, while _length only moves on success: after a failed forward (logits admission, the non-finite refusal, a device
    // error) the device state is ahead of _length and must not be continued or silently reused.
    private bool _dirty;
    private readonly GpuSpillMonitor _spillMonitor = new(() => "CudaInkling2TransformerModel");

    // activation scratch (sized for _chunk tokens), all F16
    private nint _x0, _x1, _pre, _bank0, _bank1, _blk, _mixed, _mixed2, _msg, _n0, _n1, _n2, _gateIn, _g64, _gainPre, _forgetPre;
    private nint _q, _kRaw, _vRaw, _kc, _vc, _rel, _sink, _gateB, _kDyn, _vDyn, _attn, _attnOut, _ffnInp, _mn, _moe, _h, _selW;
    private nint _sel, _ids, _logits, _ctl;
    private long _logitsBytes;

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _scratchBytes + _slotBytes + _convBytes + _logitsBytes;

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <summary>Tokens consumed by the current sequence.</summary>
    public int Length => _length;

    /// <summary>The options this model was built with.</summary>
    public CudaInkling2Options Options => _opt;

    /// <summary>Test seam: the deliberate defect to apply (default none).</summary>
    internal CudaInkling2Mutant Mutant { get; set; }

    /// <summary>Device bytes of the resident weights (as uploaded).</summary>
    public long WeightBytes => _weightBytes;

    /// <summary>Bytes of the loop-controller matrices as stored on the device (BF16; the GGUF's F32 original is 113.7 MB on Inkling-2-Mini).</summary>
    public long LoopControllerBytes => _controllerBytes;

    /// <summary>Bytes of the four short-conv states of all slots (constant in the sequence length).</summary>
    public long ConvStateBytes => _convBytes;

    /// <summary>Allocated K/V bytes right now (local slots: the flat ring; global slots: the current capacity).</summary>
    public long KvBytes => _slots.Sum(s => s.K == 0 ? 0L : 2L * s.Capacity * _nkv * _hd * sizeof(ushort));

    /// <summary>Number of global (linear-KV) cache slots.</summary>
    public int GlobalSlots => _slots.Count(s => !s.Local);

    /// <summary>Number of local (ring-KV) cache slots.</summary>
    public int LocalSlots => _slots.Count(s => s.Local);

    /// <summary>Positions a local slot keeps (window + chunk slack).</summary>
    public int RingPositions => _ringCap;

    /// <summary>The conv-state storage format in use.</summary>
    internal bool ConvStateF16 => _opt.ConvStateF16;

    private CudaInkling2TransformerModel(ModelConfig config, CudaContext context, CudaStream stream, CudaInkling2Kernels kernels, GgufFile? gguf, CudaInkling2Options opt,
                                         Layer[] layers, Mat embed, Mat output, nint tokEmbNorm, nint outputNorm, nint outputResQuery, List<nint> allocs, long weightBytes, long controllerBytes)
    {
        Config = config; _context = context; _stream = stream; _k = kernels; _gguf = gguf; _opt = opt;
        _layers = layers; _embed = embed; _output = output; _tokEmbNorm = tokEmbNorm; _outputNorm = outputNorm; _outputResQuery = outputResQuery;
        _allocs = allocs; _weightBytes = weightBytes; _controllerBytes = controllerBytes;
        _c = config.Inkling2!;
        _H = config.HiddenSize; _vocab = config.VocabSize; _nh = config.NumAttentionHeads; _nkv = config.NumKvHeads; _hd = config.HeadDim;
        _nPhys = config.NumLayers; _eps = config.NormEpsilon; _chunk = Math.Max(1, opt.MaxChunk);
        _ff = _c.ExpertFfLength; _topk = _c.ExpertUsedCount; _experts = _c.ExpertCount; _qW = _nh * _hd; _kvW = _nkv * _hd; _relLen = _c.RelativeLength;
        _ringCap = _c.SlidingWindow + _chunk;
        _maxBlocks = CountBlockSlots();
        _slots = new Slot[_c.CacheSlots(_nPhys)];
    }

    // ───────────────────────────── memory plan ─────────────────────────────

    /// <summary>Device bytes of each component of an Inkling 2 load, from the tensor table and the options: the input of the single admission check and the PR's "VRAM per component" table.</summary>
    /// <param name="tensors">The GGUF tensor table.</param>
    /// <param name="config">The model configuration.</param>
    /// <param name="opt">Options (prefill chunk, conv state).</param>
    /// <param name="initialContext">Positions the global K/V slots start with (the model grows them by doubling).</param>
    public static IReadOnlyList<(string Component, long Bytes)> PlanComponents(IReadOnlyDictionary<string, GgufTensorDescriptor> tensors, ModelConfig config, CudaInkling2Options opt, int initialContext = 1024)
    {
        var c = config.Inkling2 ?? throw new ArgumentException("inkling2 config missing", nameof(config));
        long embedHead = 0, attn = 0, experts = 0, f32 = 0, ctrl = 0;
        foreach (var (name, d) in tensors)
        {
            long elems = 1;
            for (int i = 0; i < d.Shape.Rank; i++) elems *= d.Shape[i];
            long rows = elems / Math.Max(1L, d.Shape[0]);
            long bytes = Dequantize.RowByteSize((int)d.Shape[0], d.QuantizationType) * rows;
            if (name is Inkling2Tensors.TokenEmbd or Inkling2Tensors.Output) embedHead += bytes;
            else if (name.Contains("_exps.weight", StringComparison.Ordinal)) experts += bytes;
            else if (name.Contains(".loop_", StringComparison.Ordinal)) ctrl += elems * sizeof(ushort);   // F32 in the GGUF, BF16 on the device
            else if (d.QuantizationType == QuantizationType.F32) f32 += bytes;
            else attn += bytes;
        }
        int slots = c.CacheSlots(config.NumLayers), core = c.CoreLayers;
        int local = 0, global = 0;
        for (int s = 0; s < slots; s++)
        {
            int ip = s < config.NumLayers ? s : c.LoopStart + (s - config.NumLayers) % core;
            if (c.IsLocalLayer[ip]) local++; else global++;
        }
        int kvW = config.NumKvHeads * config.HeadDim;
        long ring = 2L * (c.SlidingWindow + Math.Max(1, opt.MaxChunk)) * kvW * sizeof(ushort) * local;
        long glob = 2L * Math.Min(config.MaxSequenceLength, initialContext) * kvW * sizeof(ushort) * global;
        long conv = (long)slots * (2L * kvW + 2L * config.HiddenSize) * (c.ConvKernel - 1) * sizeof(ushort);
        return
        [
            ("embedding + LM head (Q8_0)", embedHead), ("attention / gate / sink / relative / conv projections", attn), ("routed-expert banks", experts),
            ("F32 weight vectors (norms, queries, clips, conv taps, router, expert scales)", f32), ("loop controllers (BF16)", ctrl),
            ($"activation scratch (F16, chunk {opt.MaxChunk})", ScratchElements(config, opt.MaxChunk) * sizeof(ushort) + (long)opt.MaxChunk * c.ExpertUsedCount * sizeof(int) + (long)opt.MaxChunk * sizeof(int)),
            ($"local KV rings ({local} slots x {c.SlidingWindow + opt.MaxChunk} positions)", ring), ($"global KV ({global} slots x {Math.Min(config.MaxSequenceLength, initialContext)} positions, grows)", glob),
            ("short-conv state", conv), ("logits (1 row, F32)", (long)config.VocabSize * sizeof(float)),
        ];
    }

    private static long ScratchElements(ModelConfig config, int chunk)
    {
        var c = config.Inkling2!;
        long T = chunk, H = config.HiddenSize, qW = (long)config.NumAttentionHeads * config.HeadDim, kvW = (long)config.NumKvHeads * config.HeadDim, nh = config.NumAttentionHeads;
        int maxBlocks = CountBlockSlots(c, config.NumLayers);
        long e = 5 * T * H + (long)maxBlocks * T * H + 3 * T * H + T * H + 4 * T * H + 3 * T * H + 2 * T * H + T * c.LoopGateRank + 2 * T * H;
        e += T * qW + 4 * T * kvW + T * nh * c.RelativeLength + T * nh + T * qW + 2 * T * c.ConvKernel * config.NumKvHeads + T * qW + 4 * T * H + T * c.ExpertUsedCount * c.ExpertFfLength + T * c.ExpertUsedCount;
        return e;
    }

    private static int CountBlockSlots(Inkling2Config c, int nPhys)
    {
        int bs = c.AttnResBlockSize, start = c.LoopStart, end = c.LoopEnd, passes = c.LoopPasses;
        int pre = 0, core = 0, post = 0;
        int coreStart = passes > 1 ? start : nPhys;
        for (int il = 0; il < coreStart; il++) if (il % bs == 0) pre++;
        if (passes > 1)
        {
            for (int ip = start; ip < end; ip++) if (ip % bs == 0) core++;
            for (int il = end; il < nPhys; il++) if (il % bs == 0) post++;
        }
        return pre + passes * core + post;
    }

    private int CountBlockSlots() => CountBlockSlots(_c, _nPhys);

    // ───────────────────────────── loading ─────────────────────────────

    /// <summary>Loads an Inkling 2 model from an opened GGUF onto CUDA device <paramref name="deviceId"/> with the options of <see cref="CudaInkling2Options.FromEnvironment"/>. The file must outlive the model.</summary>
    public static CudaInkling2TransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config, int deviceId = 0, string? ptxDir = null)
        => LoadFromGguf(gguf, config, deviceId, ptxDir, CudaInkling2Options.FromEnvironment());

    /// <summary>Loads an Inkling 2 model with explicit options.</summary>
    public static CudaInkling2TransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config, int deviceId, string? ptxDir, CudaInkling2Options opt)
    {
        ArgumentNullException.ThrowIfNull(gguf); ArgumentNullException.ThrowIfNull(config); ArgumentNullException.ThrowIfNull(opt);
        if (config.Architecture != Architecture.Inkling2 || config.Inkling2 is not { } c)
            throw new ArgumentException("CudaInkling2TransformerModel requires an Architecture.Inkling2 configuration.", nameof(config));
        if (config.HeadDim != 128 || config.NumAttentionHeads != 3 * config.NumKvHeads || c.RelativeLength != 16 || c.ConvKernel != 4 || config.HiddenSize > 4096
            || config.HiddenSize % 32 != 0 || c.ExpertUsedCount > 16 || c.ExpertCount > 1024)
            throw new NotSupportedException($"The CUDA Inkling 2 kernels are written for head_dim 128, 3 query heads per kv head, relative length 16, 4 conv taps, hidden <= 4096 (multiple of 32), at most 1024 experts and top-k <= 16; " +
                                            $"got head_dim {config.HeadDim}, {config.NumAttentionHeads} q / {config.NumKvHeads} kv heads, relative length {c.RelativeLength}, {c.ConvKernel} taps, hidden {config.HiddenSize}, {c.ExpertCount} experts, top-{c.ExpertUsedCount}.");
        if (opt.MaxChunk < 1 || opt.MaxChunk > 4096) throw new ArgumentOutOfRangeException(nameof(opt), "MaxChunk must be in [1, 4096].");
        if (CountBlockSlots(c, config.NumLayers) < 0) throw new InvalidOperationException();

        var tensors = gguf.TensorsByName;
        var problems = Inkling2Tensors.FindProblems(tensors, config, out var consumedScales);
        if (problems.Count > 0)
            throw new InvalidDataException("inkling2 tensor table does not match the model contract: " + string.Join("; ", problems.Take(8)) + (problems.Count > 8 ? $"; (+{problems.Count - 8} more)" : ""));
        Nvfp4Support.RejectUnappliedScales(tensors, consumedScales, "The inkling2 CUDA loader");
        foreach (var (name, d) in tensors)
            if (name.EndsWith("_exps.weight", StringComparison.Ordinal) && d.QuantizationType is not (QuantizationType.NVFP4 or QuantizationType.Q8_0))
                throw new NotSupportedException($"inkling2 tensor {name} is {d.QuantizationType}: the CUDA kernels read NVFP4 and Q8_0 expert banks in place and refuse to widen anything else (CLAUDE.md precision rule 2).");

        ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(ptxDir);
        if (!File.Exists(Path.Combine(ptxDir, "inkling2.ptx"))) throw new FileNotFoundException("CUDA Inkling 2 requires native/ptx/inkling2.ptx.", Path.Combine(ptxDir, "inkling2.ptx"));

        CudaContext? context = null; CudaStream? stream = null; CudaInkling2Kernels? kernels = null;
        var allocs = new List<nint>();
        CudaInkling2TransformerModel? model = null;
        try
        {
            context = CudaContext.Create(deviceId); stream = CudaStream.Create();

            // ONE admission check on the whole load, before the first upload: components named, never spilled (WDDM would silently back an over-large allocation with shared system memory).
            var plan = PlanComponents(tensors, config, opt);
            long total = plan.Sum(p => p.Bytes);
            CudaAdmission.EnsureFits($"Inkling 2 model ({total / 1048576.0:F0} MiB: " + string.Join(", ", plan.Select(p => $"{p.Component} {p.Bytes / 1048576.0:F0} MiB")) + ")", total,
                remedies: "The routed-expert banks dominate: expert offload for a 12 GB card is https://github.com/jamesburton/dotLLM/issues/2178. Use the CPU or Vulkan backend meanwhile, or a smaller prefill chunk (DOTLLM_INKLING2_CUDA_CHUNK).");

            kernels = new CudaInkling2Kernels(ptxDir);
            long bytes = 0, controllerBytes = 0;

            nint Upload(nint src, long n)
            {
                CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)Math.Max(16, n)).ThrowOnError();
                allocs.Add(dev);
                if (n > 0) CudaDriverApi.cuMemcpyHtoD_v2(dev, src, (nuint)n).ThrowOnError();
                bytes += n;
                return dev;
            }
            Mat Weight(string name)
            {
                var d = tensors[name];
                var qt = d.QuantizationType;
                int inDim = (int)d.Shape[0];
                bool ok = qt switch { QuantizationType.Q8_0 => inDim % 32 == 0, QuantizationType.NVFP4 => inDim % 64 == 0, _ => false };
                if (!ok)
                    throw new NotSupportedException($"inkling2 tensor {name} is {qt} with K = {inDim}: the CUDA forward reads Q8_0 / NVFP4 weights in place and refuses to widen anything else (CLAUDE.md precision rule 2).");
                long rows = 1; for (int i = 1; i < d.Shape.Rank; i++) rows *= d.Shape[i];
                long n = Dequantize.RowByteSize(inDim, qt) * rows;
                nint dev = Upload(gguf.TensorDataPointer(d), n);
                return new Mat { Ptr = dev, Qt = qt, In = inDim, Out = (int)(d.Shape.Rank > 1 ? d.Shape[1] : 1) };
            }
            // An F32 tensor (norm gain, query, clip, conv taps, router, expert scale): uploaded verbatim from the mapped file, never narrowed or widened.
            nint F32(string name)
            {
                var d = tensors[name];
                if (d.QuantizationType != QuantizationType.F32) throw new InvalidDataException($"inkling2 tensor {name} is {d.QuantizationType}; the contract keeps it F32.");
                long n = 1; for (int i = 0; i < d.Shape.Rank; i++) n *= d.Shape[i];
                return Upload(gguf.TensorDataPointer(d), n * sizeof(float));
            }
            // A loop-controller matrix: F32 in the GGUF, BF16 on the device (user ruling 2026-11-26), narrowed once through a transient native buffer.
            Mat Controller(string name)
            {
                var d = tensors[name];
                if (d.QuantizationType != QuantizationType.F32) throw new InvalidDataException($"inkling2 tensor {name} is {d.QuantizationType}; the contract keeps it F32.");
                int inDim = (int)d.Shape[0], outDim = d.Shape.Rank > 1 ? (int)d.Shape[1] : 1;
                long count = (long)inDim * outDim;
                var src = new ReadOnlySpan<float>((void*)gguf.TensorDataPointer(d), checked((int)count));
                long nb = count * 2;
                nint tmp = (nint)NativeMemory.AlignedAlloc((nuint)nb, 64);
                try
                {
                    var u = new Span<ushort>((void*)tmp, checked((int)count));
                    for (int i = 0; i < src.Length; i++) u[i] = Inkling2ConvState.ToBf16(src[i]);
                    nint dev = Upload(tmp, nb);
                    controllerBytes += nb;
                    return new Mat { Ptr = dev, Qt = QuantizationType.BF16, In = inDim, Out = outDim };
                }
                finally { NativeMemory.AlignedFree((void*)tmp); }
            }

            var embed = Weight(Inkling2Tensors.TokenEmbd);
            if (embed.Qt != QuantizationType.Q8_0) throw new NotSupportedException($"inkling2 token_embd is {embed.Qt}; the CUDA embedding gather reads Q8_0.");
            if (tensors[Inkling2Tensors.Output].QuantizationType != QuantizationType.Q8_0) throw new NotSupportedException($"inkling2 output.weight is {tensors[Inkling2Tensors.Output].QuantizationType}; the CUDA LM head reads Q8_0.");
            var output = Weight(Inkling2Tensors.Output);
            output.Out = config.VocabSize;   // only the unpadded rows are computed

            var layers = new Layer[config.NumLayers];
            for (int il = 0; il < config.NumLayers; il++)
            {
                string B(string s) => Inkling2Tensors.Block(il, s);
                bool local = c.IsLocalLayer[il];
                var gu = Weight(B("ffn_gate_up_exps.weight")); var dn = Weight(B("ffn_down_exps.weight"));
                var layer = new Layer
                {
                    Local = local, Extent = local ? c.SlidingWindow : c.RelativeExtent,
                    Wq = Weight(B("attn_q.weight")), Wk = Weight(B("attn_k.weight")), Wv = Weight(B("attn_v.weight")), Wo = Weight(B("attn_output.weight")),
                    Gate = Weight(B("attn_gate.weight")), Rel = Weight(B("attn_rel.weight")), Sink = Weight(B("attn_sink_proj.weight")),
                    QClip = F32(B("attn_q_clip.weight")), RelClip = F32(B("attn_rel_clip.weight")), RelBias = F32(B("attn_rel_bias.weight")),
                    KConv = F32(B("attn_k_conv.weight")), VConv = F32(B("attn_v_conv.weight")), PostConv = F32(B("attn_post_conv.weight")),
                    FfnPostConv = F32(B("ffn_post_conv.weight")), FfnResQuery = F32(B("ffn_res_query.weight")), FfnNorm = F32(B("ffn_norm.weight")),
                    ExpBias = F32(B("exp_probs_b.bias")), Router = F32(B("ffn_gate_inp.weight")),
                    GateUp = gu.Ptr, GateUpQt = gu.Qt, Down = dn.Ptr, DownQt = dn.Qt,
                };
                if (tensors.ContainsKey(B("ffn_gate_up_exps.scale"))) layer.GateUpScale = F32(B("ffn_gate_up_exps.scale"));
                if (tensors.ContainsKey(B("ffn_down_exps.scale"))) layer.DownScale = F32(B("ffn_down_exps.scale"));
                if (local) layer.AttnNorm = F32(B("attn_norm.weight"));
                else
                {
                    layer.QInpNorm = F32(B("attn_q_inp_norm.weight")); layer.KInpNorm = F32(B("attn_k_inp_norm.weight")); layer.VInpNorm = F32(B("attn_v_inp_norm.weight"));
                    layer.KConvProj = Weight(B("attn_k_conv_proj.weight")); layer.VConvProj = Weight(B("attn_v_conv_proj.weight"));
                }
                if (il > 0) layer.AttnResQuery = F32(B("attn_res_query.weight"));
                if (c.LoopPasses > 1 && il >= c.LoopStart && il < c.LoopEnd)
                {
                    var down = new Mat[4]; var gain = new Mat[4]; var forget = new Mat[4];
                    for (int k = 0; k < 4; k++)
                    {
                        string kind = Inkling2Tensors.CtrlKinds[k];
                        down[k] = Controller(B($"loop_{kind}_ctrl_down.weight"));
                        gain[k] = Controller(B($"loop_{kind}_ctrl_gain.weight"));
                        forget[k] = Controller(B($"loop_{kind}_ctrl_forget.weight"));
                    }
                    layer.Loop = new LoopW { MsgQuery = Controller(B("loop_msg_query.weight")).Ptr, Down = down, Gain = gain, Forget = forget };
                }
                layers[il] = layer;
            }
            nint tokNorm = F32(Inkling2Tensors.TokenEmbdNorm), outNorm = F32(Inkling2Tensors.OutputNorm), outRes = F32(Inkling2Tensors.OutputResQuery);

            model = new CudaInkling2TransformerModel(config, context, stream, kernels, gguf, opt, layers, embed, output, tokNorm, outNorm, outRes, allocs, bytes, controllerBytes);
            model._ptxDir = ptxDir;
            model.AllocateScratch();
            model.AllocateSlots();
            stream.Synchronize();
            return model;
        }
        catch
        {
            if (model is not null) model.Dispose();
            else
            {
                foreach (nint p in allocs) CudaDriverApi.cuMemFree_v2(p);
                kernels?.Dispose(); stream?.Dispose(); context?.Dispose();
            }
            throw;
        }
    }

    private nint Alloc(long bytes)
    {
        CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)Math.Max(16, bytes)).ThrowOnError();
        _allocs.Add(p);
        return p;
    }

    private nint Act(long elements) { nint p = Alloc(elements * sizeof(ushort)); _scratchBytes += Math.Max(16, elements * sizeof(ushort)); return p; }

    private void AllocateScratch()
    {
        int T = _chunk, H = _H;
        _x0 = Act((long)T * H); _x1 = Act((long)T * H); _pre = Act((long)T * H); _bank0 = Act((long)T * H); _bank1 = Act((long)T * H);
        _blk = Act((long)_maxBlocks * T * H); _mixed = Act(3L * T * H); _mixed2 = Act((long)T * H); _msg = Act(4L * T * H);
        _n0 = Act((long)T * H); _n1 = Act((long)T * H); _n2 = Act((long)T * H);
        _gateIn = Act(2L * T * H); _g64 = Act((long)T * _c.LoopGateRank); _gainPre = Act((long)T * H); _forgetPre = Act((long)T * H);
        _q = Act((long)T * _qW); _kRaw = Act((long)T * _kvW); _vRaw = Act((long)T * _kvW); _kc = Act((long)T * _kvW); _vc = Act((long)T * _kvW);
        _rel = Act((long)T * _nh * _relLen); _sink = Act((long)T * _nh); _gateB = Act((long)T * _qW);
        _kDyn = Act((long)T * _c.ConvKernel * _nkv); _vDyn = Act((long)T * _c.ConvKernel * _nkv);
        _attn = Act((long)T * _qW); _attnOut = Act((long)T * H); _ffnInp = Act((long)T * H); _mn = Act((long)T * H); _moe = Act((long)T * H);
        _h = Act((long)T * _topk * _ff); _selW = Act((long)T * _topk);
        _sel = Alloc((long)T * _topk * sizeof(int)); _scratchBytes += (long)T * _topk * sizeof(int);
        _ids = Alloc((long)T * sizeof(int)); _scratchBytes += (long)T * sizeof(int);
        _posDev = Alloc(16);
        _ctl = Act(4L * (4L * _H + _c.LoopGateRank));
    }

    private void AllocateSlots()
    {
        int core = _c.CoreLayers;
        long kvRowBytes = (long)_nkv * _hd * sizeof(ushort);
        for (int s = 0; s < _slots.Length; s++)
        {
            int ip = s < _nPhys ? s : _c.LoopStart + (s - _nPhys) % core;   // physical layer that owns the slot
            bool local = _c.IsLocalLayer[ip];
            nint St(int channels)
            {
                long b = (long)channels * (_c.ConvKernel - 1) * sizeof(ushort);
                nint p = Alloc(b);
                _convBytes += Math.Max(16, b);
                return p;
            }
            var slot = new Slot { Local = local, KConv = St(_kvW), VConv = St(_kvW), AttnConv = St(_H), FfnConv = St(_H) };
            Reserve(slot, local ? _ringCap : (int)Math.Min(Config.MaxSequenceLength, 1024), kvRowBytes);
            _slots[s] = slot;
        }
        ResetSequenceState();
    }

    /// <summary>Gives <paramref name="slot"/> a K/V capacity of <paramref name="positions"/>, preserving the history already stored (device copy, no host round trip).</summary>
    private void Reserve(Slot slot, int positions, long kvRowBytes)
    {
        if (positions <= slot.Capacity) return;
        long bytes = positions * kvRowBytes;
        long released = slot.K != 0 ? 2L * slot.Capacity * kvRowBytes : 0;
        CudaAdmission.EnsureFits($"Inkling 2 K/V cache ({positions} positions of one slot)", 2 * bytes, releasedBytes: 0,
            remedies: "Use a shorter context or the CPU / Vulkan backend.");
        nint k = Alloc(bytes), v = Alloc(bytes);
        _slotBytes += 2 * bytes;
        if (slot.K != 0)
        {
            long used = (long)slot.Capacity * kvRowBytes;
            CudaDriverApi.cuMemcpyDtoDAsync_v2(k, slot.K, (nuint)used, _stream.Handle).ThrowOnError();
            CudaDriverApi.cuMemcpyDtoDAsync_v2(v, slot.V, (nuint)used, _stream.Handle).ThrowOnError();
            _stream.Synchronize();   // the copies must finish before the old buffers are freed
            CudaDriverApi.cuMemFree_v2(slot.K).ThrowOnError(); CudaDriverApi.cuMemFree_v2(slot.V).ThrowOnError();
            _allocs.Remove(slot.K); _allocs.Remove(slot.V);
            _slotBytes -= released;
        }
        slot.K = k; slot.V = v; slot.Capacity = positions;
    }

    /// <summary>Test seam (#2542): moves every global slot's K/V to fresh device buffers (the address change a capacity doubling causes), so a captured decode graph must notice it.</summary>
    internal void MoveKvForTest()
    {
        _context.MakeCurrent();
        _stream.Synchronize();
        long kvRowBytes = (long)_nkv * _hd * sizeof(ushort);
        foreach (var sl in _slots)
        {
            if (sl.Local) continue;
            long bytes = (long)sl.Capacity * kvRowBytes;
            nint k = Alloc(bytes), v = Alloc(bytes);
            CudaDriverApi.cuMemcpyDtoD_v2(k, sl.K, (nuint)bytes).ThrowOnError(); CudaDriverApi.cuMemcpyDtoD_v2(v, sl.V, (nuint)bytes).ThrowOnError();
            CudaDriverApi.cuMemFree_v2(sl.K).ThrowOnError(); CudaDriverApi.cuMemFree_v2(sl.V).ThrowOnError();
            _allocs.Remove(sl.K); _allocs.Remove(sl.V);
            sl.K = k; sl.V = v;
        }
    }

    /// <summary>Test seam (#2542): moves the logits buffer to a fresh device address (allocate, copy, free: the new address always differs from the old one), the address change a re-allocation may or may not cause, so a captured decode graph (which bakes the address) must notice it.</summary>
    internal void MoveLogitsForTest()
    {
        _context.MakeCurrent();
        _stream.Synchronize();
        if (_logits == 0) return;
        nint fresh = Alloc(_logitsBytes);
        CudaDriverApi.cuMemcpyDtoD_v2(fresh, _logits, (nuint)_logitsBytes).ThrowOnError();
        CudaDriverApi.cuMemFree_v2(_logits).ThrowOnError();
        _allocs.Remove(_logits);
        _logits = fresh;
    }

    private readonly object _stateOwner = new();   // identity of the model-owned sequence state (conv windows + K/V) for LoraOwnership (#2143)

    /// <inheritdoc/>
    public void ResetSequenceState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _context.MakeCurrent();
        _stream.Synchronize();
        foreach (var s in _slots)
        {
            long cb = (long)_kvW * (_c.ConvKernel - 1) * sizeof(ushort), hb = (long)_H * (_c.ConvKernel - 1) * sizeof(ushort);
            CudaDriverApi.cuMemsetD8_v2(s.KConv, 0, (nuint)cb).ThrowOnError(); CudaDriverApi.cuMemsetD8_v2(s.VConv, 0, (nuint)cb).ThrowOnError();
            CudaDriverApi.cuMemsetD8_v2(s.AttnConv, 0, (nuint)hb).ThrowOnError(); CudaDriverApi.cuMemsetD8_v2(s.FfnConv, 0, (nuint)hb).ThrowOnError();
        }
        _length = 0;
        _dirty = false;
        LoraOwnership.Clear(_stateOwner);   // a zero state belongs to nobody (the next forward binds it)
    }

    // ───────────────────────────── forward ─────────────────────────────

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, adapter: null);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, adapter: null);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardCore(tokenIds, positions, deviceId, lastTokenLogitsOnly, adapter: null);

    /// <inheritdoc/>
    /// <remarks>The model owns one sequence state: one request runs (carrying its adapter and <c>LastTokenLogitsOnly</c>); two or more cannot interleave on it and are refused by name.</remarks>
    public IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return [];
        if (requests.Count > 1)
            throw new NotSupportedException($"The CUDA Inkling 2 model owns a single sequence state; a batch of {requests.Count} sequences cannot be interleaved on it (one request per forward).");
        var r = requests[0];
        return [ForwardCore(r.TokenIds.Span, r.Positions.Span, deviceId, r.LastTokenLogitsOnly, r.Adapter)];
    }

    /// <inheritdoc/>
    public void EnsureImagesSupported() => throw new NotSupportedException(ImageRefusal);

    /// <inheritdoc/>
    public ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images, IKvCache? kvCache, bool lastTokenLogitsOnly)
        => throw new NotSupportedException(ImageRefusal);

    /// <inheritdoc/>
    public ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images, IKvCache? kvCache, bool lastTokenLogitsOnly,
                                     DotLLM.Core.Lora.ILoraAdapter? adapter)
        => throw new NotSupportedException(ImageRefusal);

    private ITensor ForwardCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, bool lastOnly, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int T = tokenIds.Length;
        if (T == 0 || T != positions.Length) throw new ArgumentException("tokenIds and positions must have equal, non-zero length.");
        if (adapter is not null) RequireAdapterAcceptable(adapter);   // whole-adapter admission before any device work or state change
        // A restart first: a call at position 0 restarts the sequence.
        // _dirty: a forward that failed part-way left advanced conv state behind even when _length is still 0 (#2543).
        if (positions[0] == 0 && (_length != 0 || (_dirty && Mutant != CudaInkling2Mutant.NoDirtyReset))) ResetSequenceState();
        if (_dirty && Mutant != CudaInkling2Mutant.NoDirtyReset)
            throw new InvalidOperationException("inkling2: the previous forward failed after it had advanced the sequence state, so the state cannot be continued. " +
                "Restart at position 0 or call ResetSequenceState().");
        for (int i = 0; i < T; i++)
            if (positions[i] != _length + i)
                throw new ArgumentException($"inkling2 keeps its own sequence state: positions[{i}] = {positions[i]} but the state is at {_length + i}.");
        if (_length + T > Config.MaxSequenceLength)
            throw new ArgumentOutOfRangeException(nameof(positions), $"Sequence would exceed the context length {Config.MaxSequenceLength}.");
        for (int i = 0; i < T; i++)
            if ((uint)tokenIds[i] >= (uint)_vocab)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token ID {tokenIds[i]} at position {i} is out of range [0, {_vocab}).");
        _context.MakeCurrent();
        long kvRowBytes = (long)_nkv * _hd * sizeof(ushort);
        foreach (var s in _slots)
            if (!s.Local && _length + T > s.Capacity) Reserve(s, (int)Math.Min(Config.MaxSequenceLength, Math.Max(_length + T, (long)s.Capacity * 2)), kvRowBytes);

        int rows = lastOnly ? 1 : T;
        var result = UnmanagedTensor.Allocate(new TensorShape(rows, _vocab), DType.Float32, deviceId);
        var dst = new Span<float>((void*)result.DataPointer, rows * _vocab);
        try
        {
            BeginLora(adapter);
            // The conv windows and K/V are conditioned on the adapter that advanced them: continuing under another adapter (or the base model) would blend two models, so it is refused before anything is enqueued.
            // A zero-scale or empty adapter runs the base kernels and so counts as the base model.
            if (Mutant != CudaInkling2Mutant.LoraNoOwnershipGuard)
                LoraOwnership.Bind(_stateOwner, _lora is null ? null : adapter, continuing: positions[0] > 0, hasHistory: _length > 0, "Inkling 2 sequence state");
            _dirty = true;   // from here the device state runs ahead of _length until the forward completes
            for (int c0 = 0; c0 < T; c0 += _chunk)
            {
                int Tc = Math.Min(_chunk, T - c0);
                bool lastChunk = c0 + Tc == T;
                int wantRows = lastOnly ? (lastChunk ? 1 : 0) : Tc;
                RunChunk(tokenIds.Slice(c0, Tc), _length + c0, wantRows, lastOnly, dst.Slice(lastOnly ? 0 : c0 * _vocab, wantRows * _vocab));
            }
        }
        catch { result.Dispose(); throw; }
        finally { EndLora(); }
        _length += T;
        _dirty = false;
        return result;
    }

    // ───────────────────────────── recording helpers ─────────────────────────────

    private nint H2(nint p, long elements) => p + (nint)(elements * sizeof(ushort));

    private void Gemm(Mat w, nint x, nint y, int T, bool outF32 = false)
    {
        if (w.Q8G64) _n2k!.Gemm(true, w.Ptr, x, y, w.Out, w.In, T, _stream.Handle);
        else _k.Gemm(w.Wt, w.Ptr, x, y, w.Out, w.In, T, outF32, _stream.Handle);
    }

    private void Rms(nint x, nint gamma, nint y, int T, float eps) => _k.RmsNorm(x, gamma, y, _H, eps, T, _stream.Handle);

    private void Mix(List<int> stack, nint cur, nint query, bool queryBf16, int nq, int T, nint dst)
        => _k.Mix(_blk, cur, query, dst, _H, T, nq, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(stack), (long)_chunk * _H, 1e-6f, queryBf16, _stream.Handle);

    /// <summary>The loop controller <paramref name="ctrl"/> on <paramref name="cur"/>, followed by the gain-ed RMS norm: <paramref name="dst"/> = norm((cur - tanh(forget) cur) + tanh(gain) msg).</summary>
    private void Control(nint cur, LoopW loop, int ctrl, nint gamma, nint dst, int T, int slotIx, int ip)
    {
        nint msg = H2(_msg, (long)ctrl * T * _H);
        _k.CtrlIn(cur, msg, _gateIn, _H, 1e-6f, T, _stream.Handle);
        Gemm(loop.Down[ctrl], _gateIn, _g64, T);
        LoraDense(slotIx, ip, Inkling2Lora.ControllerSite(ctrl, 0), _gateIn, _g64, T, 2 * _H, loop.Down[ctrl].Out);
        Gemm(loop.Gain[ctrl], _g64, _gainPre, T);
        Gemm(loop.Forget[ctrl], _g64, _forgetPre, T);
        LoraDense(slotIx, ip, Inkling2Lora.ControllerSite(ctrl, 1), _g64, _gainPre, T, loop.Gain[ctrl].In, _H);
        LoraDense(slotIx, ip, Inkling2Lora.ControllerSite(ctrl, 2), _g64, _forgetPre, T, loop.Forget[ctrl].In, _H);
        _k.CtrlOut(cur, msg, _gainPre, _forgetPre, gamma, dst, _H, _eps, T, _stream.Handle);
    }

    /// <summary>Launch fusion of the single-row decode step (#2542): independent launches of one kernel are batched over the grid's z axis (bit-identical to separate launches). <c>DOTLLM_N2_CUDA_FUSE=0</c> turns it off at load.</summary>
    internal bool FuseDecode { get; set; }

    /// <summary>Whether the loaded kernels and device can run the single-row trellis kernels.</summary>
    internal bool SingleRowTrellisAvailable => _n2k?.SingleRowAvailable ?? false;

    /// <summary>The number of single-row trellis launches issued so far (test observation; graph replays are not counted).</summary>
    internal long SingleRowTrellisLaunches => _n2k?.SingleRowLaunches ?? 0;

    /// <summary>The single-row (T = 1) trellis gate / up and down kernels of the Neutrino-2 host (#2542; bit-identical to the general kernels). <c>DOTLLM_N2_CUDA_TRELLIS_R1=0</c> turns it off at load. False for a host without them.</summary>
    internal bool SingleRowTrellis { get => _n2k?.SingleRowTrellis ?? false; set { if (_n2k is not null) _n2k.SingleRowTrellis = value; } }

    private bool CanBatchControl(int T) => FuseDecode && T == 1 && _nu2 is not null && _lora is null;

    /// <summary>
    /// The single-row loop controllers <paramref name="first"/> .. <paramref name="first"/> + n - 1 as four launches (ctrl-in, down GEMV, gain + forget GEMV, ctrl-out) instead of 5 each: the same block bodies
    /// as <see cref="Control"/>, so the outputs are bit-identical. Every controller has its own scratch row (the unfused path reuses one).
    /// </summary>
    private void ControlBatched(ReadOnlySpan<nint> cur, LoopW loop, int first, int n, ReadOnlySpan<nint> gamma, ReadOnlySpan<nint> dst)
    {
        int H = _H, R = _c.LoopGateRank;
        long stride = 4L * H + R;
        Span<nint> msg = stackalloc nint[n], gin = stackalloc nint[n], g64 = stackalloc nint[n], gain = stackalloc nint[n], forget = stackalloc nint[n];
        Span<nint> dw = stackalloc nint[n], dx = stackalloc nint[n], dy = stackalloc nint[n];
        Span<nint> gw = stackalloc nint[2 * n], gx = stackalloc nint[2 * n], gy = stackalloc nint[2 * n];
        for (int i = 0; i < n; i++)
        {
            int c = first + i;
            msg[i] = H2(_msg, (long)c * H);
            nint b = H2(_ctl, i * stride);
            gin[i] = b; g64[i] = H2(b, 2L * H); gain[i] = H2(b, 2L * H + R); forget[i] = H2(b, 3L * H + R);
            dw[i] = loop.Down[c].Ptr; dx[i] = gin[i]; dy[i] = g64[i];
            gw[i] = loop.Gain[c].Ptr; gx[i] = g64[i]; gy[i] = gain[i];
            gw[n + i] = loop.Forget[c].Ptr; gx[n + i] = g64[i]; gy[n + i] = forget[i];
        }
        _k.CtrlInBatched(cur, msg, gin, H, 1e-6f, _stream.Handle, Mutant == CudaInkling2Mutant.CtrlInBatchReadsFirst);
        _n2k!.GemmQ8Batched(dw, dx, dy, loop.Down[first].Out, loop.Down[first].In, _stream.Handle, Mutant == CudaInkling2Mutant.CtrlGemmBatchReadsFirst);
        _n2k.GemmQ8Batched(gw, gx, gy, loop.Gain[first].Out, loop.Gain[first].In, _stream.Handle, Mutant == CudaInkling2Mutant.CtrlGemmBatchReadsFirst);
        _k.CtrlOutBatched(cur, msg, gain, forget, gamma, dst, H, _eps, _stream.Handle, Mutant == CudaInkling2Mutant.CtrlOutBatchReadsFirst);
    }

    private nint PickOther(nint cur) => cur == _x0 ? _x1 : _x0;

    /// <summary>Diagnostic seam (stage-by-stage comparison against the CPU's <c>Trace</c>): receives (stage name, F32 rows, rows, cols) after the embedding, every layer visit and the final norm. Null in production.</summary>
    internal Action<string, float[], int, int>? Trace { get; set; }

    /// <summary>Diagnostic seam: receives (slot, selected experts [T * topk], empty scores) after each routing step. Null in production.</summary>
    internal Action<int, int[], float[]>? RouteTrace { get; set; }

    /// <summary>Diagnostic seam (#2181): given (slot, first position of the chunk, rows), returns the experts [rows * topk] and routing weights [rows * topk] to use INSTEAD of the router kernel's, or null to keep the kernel's. Replays the CPU's exact selections so a divergence can be attributed to a top-k near-tie flip rather than a kernel fault. Null in production.</summary>
    internal Func<int, int, int, (int[] Sel, float[] Weights)?>? ForcedRoute { get; set; }

    /// <summary>Diagnostic seam: downloads the first <paramref name="rows"/> rows of an F16 activation buffer and hands them to <see cref="Trace"/> (a stage-by-stage comparison against the CPU's trace). Zero cost when unset.</summary>
    private void TraceAct(string name, nint dev, int rows)
    {
        if (Trace is not { } trace) return;
        _stream.Synchronize();
        int n = rows * _H;
        var half = new Half[n];
        fixed (Half* ph = half) CudaDriverApi.cuMemcpyDtoH_v2((nint)ph, dev, (nuint)((long)n * sizeof(ushort))).ThrowOnError();
        var f = new float[n];
        for (int i = 0; i < n; i++) f[i] = (float)half[i];
        trace(name, f, rows, _H);
    }

    private void RunChunk(ReadOnlySpan<int> ids, int basePos, int logitRows, bool lastOnly, Span<float> logitsDst)
    {
        int Tc = ids.Length;
        ProfBegin();
        if (logitRows > 0) EnsureLogits(logitRows);   // before anything is enqueued (or captured): the decode graph bakes the logits address
        fixed (int* ip = ids) CudaDriverApi.cuMemcpyHtoD_v2(_ids, (nint)ip, (nuint)((long)Tc * sizeof(int))).ThrowOnError();
        long profEnq = 0;
        if (Tc == 1 && GraphEligible())
        {
            bool fresh = !_graph!.IsCaptured || _graphSig != GraphSignature(logitRows, lastOnly);
            // #2542: the single-row decode step is one recorded graph; the only per-token scalar the kernels take by value (the position) is read from a device word.
            if (fresh || Mutant != CudaInkling2Mutant.GraphStalePos) { int pos = basePos; CudaDriverApi.cuMemcpyHtoD_v2(_posDev, (nint)(&pos), sizeof(int)).ThrowOnError(); }
            if (!fresh) { _graph.Launch(_stream.Handle); GraphReplays++; }
            else if (!CaptureDecodeGraph(ids, basePos, logitRows, lastOnly)) RecordBody(ids, basePos, logitRows, lastOnly, 0);
            profEnq = _profSplit ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        }
        else
        {
            RecordBody(ids, basePos, logitRows, lastOnly, 0);
            profEnq = _profSplit ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        }
        _stream.Synchronize();
        if (_profSplit) ProfSplit(profEnq, System.Diagnostics.Stopwatch.GetTimestamp());
        if (logitRows > 0)
        {
            fixed (float* d = logitsDst) CudaDriverApi.cuMemcpyDtoH_v2((nint)d, _logits, (nuint)((long)logitRows * _vocab * sizeof(float))).ThrowOnError();
            CheckLogitsFinite(logitsDst);
            Prof("download + finite check");
        }
    }

    private void EnsureLogits(int logitRows)
    {
        long need = (long)logitRows * _vocab * sizeof(float);
        if (_logits != 0 && _logitsBytes >= need) return;
        CudaAdmission.EnsureFits($"Inkling 2 logits ({logitRows} rows x {_vocab} F32)", need, releasedBytes: _logitsBytes,
            remedies: "Request only the last row's logits, or a smaller prefill chunk.");
        if (_logits != 0) { _stream.Synchronize(); CudaDriverApi.cuMemFree_v2(_logits); _allocs.Remove(_logits); }
        _logits = Alloc(need); _logitsBytes = need;
    }

    // ───────────────────────────── single-row decode graph (#2542) ─────────────────────────────

    private CudaDecodeGraph? _graph;
    private long _graphSig;
    private nint _posDev;
    private bool _graphBroken;

    /// <summary>Decode graph switch: the single-row decode step is recorded once and replayed per token (bit-identical to the eager launches). Default on for the Neutrino-2 host (<c>DOTLLM_N2_CUDA_GRAPH=0</c> turns it off), off for the GGUF host.</summary>
    internal bool UseDecodeGraph { get; set; }

    /// <summary>Test / diagnostic counters: graphs captured and replayed since load.</summary>
    internal int GraphCaptures { get; private set; }
    internal int GraphReplays { get; private set; }

    private bool GraphEligible()
    {
        if (!UseDecodeGraph || _graphBroken || _prof is not null || Trace is not null || RouteTrace is not null || ForcedRoute is not null || _lora is not null) return false;
        _graph ??= new CudaDecodeGraph();
        return true;
    }

    /// <summary>Everything a captured graph bakes in that can change between tokens: every K/V cache address (a global slot grows by reallocation), the logits address, the fusion switch, the mutants, and the step's head shape
    /// (<paramref name="logitRows"/> and <paramref name="lastOnly"/>: <see cref="RecordBody"/> records no head / soft-cap / logits write at all when <c>logitRows == 0</c>, so a head-less graph must never be replayed for a step that wants logits).</summary>
    private long GraphSignature(int logitRows, bool lastOnly)
    {
        ulong h = 14695981039346656037UL;
        void Mix(long v) { for (int i = 0; i < 8; i++) { h ^= (byte)(v >> (8 * i)); h *= 1099511628211UL; } }
        foreach (var sl in _slots) { Mix(sl.K); Mix(sl.V); }
        Mix(_logits); Mix(logitRows); Mix(lastOnly ? 1 : 0); Mix(FuseDecode ? 1 : 0); Mix(SingleRowTrellis ? 1 : 0); Mix((int)Mutant); Mix(_n2k is null ? 0 : (long)Neutrino2Mutant);
        return (long)h;
    }

    private bool CaptureDecodeGraph(ReadOnlySpan<int> ids, int basePos, int logitRows, bool lastOnly)
    {
        _graph!.Dispose();
        _graph.Begin(_stream.Handle);
        try { RecordBody(ids, basePos, logitRows, lastOnly, _posDev); }
        catch { _graph.Abort(_stream.Handle); throw; }
        if (!_graph.TryEnd(_stream.Handle)) { _graphBroken = true; return false; }
        _graphSig = GraphSignature(logitRows, lastOnly);
        GraphCaptures++;
        _graph.Launch(_stream.Handle);
        return true;
    }

    /// <summary>Enqueues one chunk's kernels (embedding to soft-cap). <paramref name="posDev"/> non-zero: the layers read their start position from that device word (graph capture).</summary>
    private void RecordBody(ReadOnlySpan<int> ids, int basePos, int logitRows, bool lastOnly, nint posDev)
    {
        int Tc = ids.Length, H = _H;
        _posDevUse = posDev;
        if (ModelSiteLive(LoraAdapter.EmbedTokensSite)) RecordEmbeddingWithLora(Tc, H);   // #2165: the delta joins the raw row before token_embd_norm
        else if (_nu2 is not null) RecordN2Embed(Tc, norm: true);
        else _k.Embed(_embed.Ptr, _ids, _tokEmbNorm, _x0, H, _vocab, _eps, Tc, _stream.Handle);

        Prof("embed");
        TraceAct("embed", _x0, Tc);
        var stack = new List<int>();
        int nextSlot = 0;
        int start = _c.LoopStart, end = _c.LoopEnd, passes = _c.LoopPasses;
        int coreStart = passes > 1 ? start : _nPhys;
        nint cur = _x0;

        for (int il = 0; il < coreStart; il++)
        {
            // The last prelude layer's output is the start state of every pass: keep it in its own buffer.
            nint outBuf = passes > 1 && il == coreStart - 1 ? _pre : PickOther(cur);
            RecordLayer(il, il, cur, outBuf, null, Tc, basePos, stack, ref nextSlot);
            cur = outBuf;
            TraceAct($"pre.l{il}", cur, Tc);
        }

        if (passes > 1)
        {
            nint prelude = cur;
            int preludeBlocks = stack.Count;
            int core = end - start;
            var bank = new List<int>();
            nint bankOut = 0;
            int passCount = Mutant == CudaInkling2Mutant.DropLastPass ? Math.Max(1, passes - 1) : passes;
            for (int pass = 0; pass < passCount; pass++)
            {
                if (pass > 0)
                {
                    bank.Clear();
                    for (int i = preludeBlocks + 1; i < stack.Count; i++) bank.Add(stack[i]);
                    stack.RemoveRange(preludeBlocks, stack.Count - preludeBlocks);
                    bankOut = cur;
                    cur = prelude;
                }
                for (int ip = start; ip < end; ip++)
                {
                    int slot = pass == 0 ? ip : _nPhys + (pass - 1) * core + (ip - start);
                    LoopW? loop = null;
                    if (pass > 0 && Mutant != CudaInkling2Mutant.NoControl)
                    {
                        loop = _layers[ip].Loop!;
                        _k.Mix(_blk, bankOut, loop.MsgQuery, _msg, H, Tc, 4, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(bank), (long)_chunk * H, 1e-6f, true, _stream.Handle);
                    }
                    // The output of the last core layer of a pass (except the final pass) is the next pass's bank state: its own buffer (bank0 / bank1 alternate).
                    nint outBuf = ip == end - 1 && pass < passCount - 1 ? (pass == 0 ? _bank0 : _bank1) : PickOther(cur);
                    if (outBuf == cur) outBuf = PickOther(cur);
                    RecordLayer(slot, ip, cur, outBuf, loop, Tc, basePos, stack, ref nextSlot);
                    cur = outBuf;
                    TraceAct($"pass{pass}.l{ip}", cur, Tc);
                }
            }
            for (int il = end; il < _nPhys; il++)
            {
                nint outBuf = PickOther(cur);
                RecordLayer(il, il, cur, outBuf, null, Tc, basePos, stack, ref nextSlot);
                cur = outBuf;
                TraceAct($"post.l{il}", cur, Tc);
            }
        }

        // Output: depth mix with output_res_query, gain-ed RMS norm, LM head (unpadded rows only), final logit softcap.
        Mix(stack, cur, _outputResQuery, false, 1, Tc, _mixed2);
        Rms(_mixed2, _outputNorm, _n0, Tc, _eps);
        Prof("output mix + norm");
        TraceAct("result_norm", _n0, Tc);

        if (logitRows > 0)
        {
            nint x = H2(_n0, lastOnly ? (long)(Tc - 1) * H : 0);
            if (_nu2 is not null) RecordN2Head(x, logitRows);
            else _k.Gemm(_output.Wt, _output.Ptr, x, _logits, _vocab, H, logitRows, true, _stream.Handle);
            ApplyModelHead(x, logitRows);   // #2165: LM-head LoRA on the raw logits, before the soft-cap
            float cap = _c.FinalLogitSoftcap;
            if (cap != 0f) _k.Softcap(_logits, (long)logitRows * _vocab, cap, _stream.Handle);
            Prof("softcap");
        }
        _posDevUse = 0;
    }

    private nint _posDevUse;

    /// <summary>
    /// Runtime guard of the F16 activation default (#2075): the downloaded logits must be finite. An F16 store that overflowed (|x| &gt; 65,504 becomes infinity; the largest activation measured is 453) turns the hidden
    /// state into NaN within the chunk, and the K/V, conv state and attention carry it to every later chunk: the model owns recurrent state that a failed chunk has already advanced, so it fails loudly.
    /// </summary>
    private void CheckLogitsFinite(Span<float> logits)
    {
        BeforeFiniteCheck?.Invoke(logits);
        if (!float.IsFinite(System.Numerics.Tensors.TensorPrimitives.SumOfMagnitudes((ReadOnlySpan<float>)logits)))
            throw new InvalidOperationException("inkling2 CUDA: non-finite logits with F16 activation storage (an F16 store overflowed past 65,504, or NaN). The sequence state is no longer valid; use the CPU or Vulkan backend (DOTLLM_INKLING2_ACT=bf16 on Vulkan) and report the prompt.");
    }

    /// <summary>Test seam: runs on the downloaded logits of a chunk just before the finite check (poisons them to prove the guard fires).</summary>
    internal Action<Span<float>>? BeforeFiniteCheck { get; set; }

    /// <summary>
    /// One layer visit (llama.cpp <c>graph::build_layer</c>; CPU: <c>ForwardLayer</c>; Vulkan: <c>RecordLayer</c>): <paramref name="cur"/> in, <paramref name="outBuf"/> out. The block stack and
    /// <paramref name="nextSlot"/> follow the CPU's: a layer that starts an attention-residual block pushes the RMS-normalised copy of its input.
    /// </summary>
    private void RecordLayer(int slotIx, int ip, nint cur, nint outBuf, LoopW? loop, int T, int pos0, List<int> stack, ref int nextSlot)
    {
        var lw = _layers[ip];
        var ss = _slots[slotIx];
        int H = _H;
        bool hasMsg = loop is not null;
        long plane = (long)T * H;
        nint s = _stream.Handle;

        // Attention inputs: layer 0 reads the embedding; later layers mix the earlier blocks with cur (one query for local layers, Q / K / V for global ones).
        nint in0 = cur, in1 = cur, in2 = cur;
        if (ip > 0)
        {
            int nq = lw.Local ? 1 : 3;
            Mix(stack, cur, lw.AttnResQuery, false, nq, T, _mixed);
            in0 = _mixed; in1 = lw.Local ? _mixed : H2(_mixed, plane); in2 = lw.Local ? _mixed : H2(_mixed, 2 * plane);
        }
        nint n0, n1, n2;
        if (!hasMsg)
        {
            if (lw.Local) { Rms(in0, lw.AttnNorm, _n0, T, _eps); n0 = n1 = n2 = _n0; }
            else
            {
                Rms(in0, lw.QInpNorm, _n0, T, _eps); Rms(in1, lw.KInpNorm, _n1, T, _eps); Rms(in2, lw.VInpNorm, _n2, T, _eps);
                n0 = _n0; n1 = _n1; n2 = _n2;
            }
        }
        else
        {
            if (CanBatchControl(T))
                ControlBatched(stackalloc nint[] { in0, in1, in2 }, loop!, 0, 3, stackalloc nint[] { lw.Local ? lw.AttnNorm : lw.QInpNorm, lw.Local ? lw.AttnNorm : lw.KInpNorm, lw.Local ? lw.AttnNorm : lw.VInpNorm }, stackalloc nint[] { _n0, _n1, _n2 });
            else
            {
                Control(in0, loop!, 0, lw.Local ? lw.AttnNorm : lw.QInpNorm, _n0, T, slotIx, ip);
                Control(in1, loop!, 1, lw.Local ? lw.AttnNorm : lw.KInpNorm, _n1, T, slotIx, ip);
                Control(in2, loop!, 2, lw.Local ? lw.AttnNorm : lw.VInpNorm, _n2, T, slotIx, ip);
            }
            n0 = _n0; n1 = _n1; n2 = _n2;
        }

        Prof("mix + control + norm");
        // ── self-attention ──
        if (lw.RotAttn is { } ra)
        {
            // Neutrino-2 (#2510): every nf projection reads the r51-rotated input; the EoRA B step and the bf16 side projections read the unrotated one.
            nint r0 = _r0, r1 = _r0, r2 = _r0;
            N2Rotate(ra, n0, _r0, T);
            if (n1 != n0) { N2Rotate(ra, n1, _r1, T); r1 = _r1; }
            if (n2 != n0) { N2Rotate(ra, n2, _r2, T); r2 = _r2; }
            Prof("r51");
            N2NfGemm(lw.Wq, n0, r0, _q, T); N2NfGemm(lw.Wk, n1, r1, _kRaw, T); N2NfGemm(lw.Wv, n2, r2, _vRaw, T);
            N2NfGemm(lw.Rel, n0, r0, _rel, T); Gemm(lw.Sink, n0, _sink, T); N2NfGemm(lw.Gate, n0, r0, _gateB, T);
            Prof("nf projections");
        }
        else
        {
            Gemm(lw.Wq, n0, _q, T); Gemm(lw.Wk, n1, _kRaw, T); Gemm(lw.Wv, n2, _vRaw, T);
            Gemm(lw.Rel, n0, _rel, T); Gemm(lw.Sink, n0, _sink, T); Gemm(lw.Gate, n0, _gateB, T);
        }
        if (!lw.Local) { Gemm(lw.KConvProj!, n1, _kDyn, T); Gemm(lw.VConvProj!, n2, _vDyn, T); }
        if (_lora is not null)
        {
            LoraDense(slotIx, ip, "q_proj", n0, _q, T, H, _qW);
            LoraDense(slotIx, ip, "k_proj", n1, _kRaw, T, H, _kvW);
            LoraDense(slotIx, ip, "v_proj", n2, _vRaw, T, H, _kvW);
            LoraDense(slotIx, ip, "rel_proj", n0, _rel, T, H, _relLen * _nh);
            LoraDense(slotIx, ip, "attn_sink_proj", n0, _sink, T, H, _nh);
            LoraDense(slotIx, ip, "gate_attn", n0, _gateB, T, H, _qW);
            if (!lw.Local)
            {
                LoraDense(slotIx, ip, "k_conv_proj", n1, _kDyn, T, H, _c.ConvKernel * _nkv);
                LoraDense(slotIx, ip, "v_conv_proj", n2, _vDyn, T, H, _c.ConvKernel * _nkv);
            }
        }
        if (Mutant == CudaInkling2Mutant.NoSink) _k.Zero(_sink, Math.Max(4, (long)T * _nh * sizeof(ushort) + 3 & ~3L), s);
        if (Mutant == CudaInkling2Mutant.NoRelativeBias) _k.Zero(_rel, ((long)T * _nh * _relLen * sizeof(ushort) + 3) & ~3L, s);
        bool stF16 = _opt.ConvStateF16;
        bool round = _opt.RoundConvHistory && Mutant != CudaInkling2Mutant.NoHistoryRounding;
        _k.Conv(_kRaw, lw.KConv, lw.Local ? 0 : _kDyn, ss.KConv, 0, _kc, _kvW, T, _nkv, stF16, round, s);
        _k.Conv(_vRaw, lw.VConv, lw.Local ? 0 : _vDyn, ss.VConv, 0, _vc, _kvW, T, _nkv, stF16, round, s);

        int ringCap = lw.Local ? (Mutant == CudaInkling2Mutant.RingTooSmall ? _ringCap - 2 : _ringCap) : 0;   // RingTooSmall: window + chunk - 2 positions, so a chunk's last write overwrites a key its first token still reads
        float alpha = Mutant == CudaInkling2Mutant.NoLogScale ? 0f : _c.LogScaleAlpha;
        _k.QkPrep(_q, _rel, _kc, _vc, lw.QClip, lw.RelClip, ss.K, ss.V, T, pos0, ringCap, !lw.Local, _c.QkClip, _c.RelativeClip, _eps, _c.LogScaleFloor, alpha, _nh, _nkv, _relLen, s, _posDevUse);
        _k.Attention(_q, _rel, _sink, _gateB, ss.K, ss.V, lw.RelBias, _attn, T, pos0, _nh, _nkv, lw.Local, _c.SlidingWindow, ringCap, lw.Extent, s, _posDevUse);
        Prof("conv + qk prep + attention");
        if (lw.RotO is { } ro) { N2Rotate(ro, _attn, _attnRot, T); Prof("r51"); N2NfGemm(lw.Wo, _attn, _attnRot, _attnOut, T); Prof("nf projections"); }
        else Gemm(lw.Wo, _attn, _attnOut, T);
        LoraDense(slotIx, ip, "o_proj", _attn, _attnOut, T, _qW, H);

        // The first layer of each block starts a new residual stream (its input joins the mixed blocks); the others add the residual (fused into the conv).
        if (ip % _c.AttnResBlockSize == 0)
        {
            _k.Conv(_attnOut, lw.PostConv, 0, ss.AttnConv, 0, _ffnInp, H, T, 1, stF16, round, s);
            int slotId = nextSlot++;
            Rms(cur, 0, H2(_blk, (long)slotId * _chunk * H), T, 1e-6f);
            stack.Add(slotId);
        }
        else
        {
            _k.Conv(_attnOut, lw.PostConv, 0, ss.AttnConv, cur, _ffnInp, H, T, 1, stF16, round, s);
        }

        // ── MoE ──
        Mix(stack, _ffnInp, lw.FfnResQuery, false, 1, T, _mixed2);
        if (hasMsg && CanBatchControl(T)) ControlBatched(stackalloc nint[] { _mixed2 }, loop!, 3, 1, stackalloc nint[] { lw.FfnNorm }, stackalloc nint[] { _mn });
        else if (hasMsg) Control(_mixed2, loop!, 3, lw.FfnNorm, _mn, T, slotIx, ip);
        else Rms(_mixed2, lw.FfnNorm, _mn, T, _eps);

        Prof("mix + control + norm");
        RecordMoe(slotIx, ip, lw, T, pos0);
        _k.Conv(_moe, lw.FfnPostConv, 0, ss.FfnConv, _ffnInp, outBuf, H, T, 1, stF16, round, s);
        Prof("post conv");
    }

    private void RecordMoe(int slotIx, int ip, Layer lw, int T, int pos0)
    {
        nint s = _stream.Handle;
        int H = _H, P = T * _topk;
        nint rDelta = 0;
        if (_lora is not null && LoraHasDense(slotIx, ip, Inkling2Lora.Router))
        {
            // The router-logit delta [T, E] is accumulated into a zeroed buffer and joins the logits BEFORE the sigmoid, the selection bias and the top-k.
            rDelta = LoraRouterScratch();
            _k.Zero(rDelta, ((long)T * _experts * sizeof(ushort) + 3) & ~3L, s);
            LoraDense(slotIx, ip, Inkling2Lora.Router, _mn, rDelta, T, H, _experts);
        }
        nint rg = _lora is not null ? DoraDenseG(slotIx, ip, Inkling2Lora.Router) : 0;
        if (rg != 0) DoraRouterScalings++;
        if (lw.RouterQ8) _n2k!.Route(lw.Router, _mn, lw.ExpBias, rDelta, _sel, _selW, H, _experts, _topk, _c.ExpertWeightsScale, T, s, rg, DoraShift);
        else _k.Route(lw.Router, _mn, lw.ExpBias, rDelta, _sel, _selW, H, _experts, _topk, _c.ExpertWeightsScale, T, s, rg, DoraShift);
        if (ForcedRoute is { } forced && forced(slotIx, pos0, T) is { } fr)
        {
            _stream.Synchronize();
            var hw = new Half[T * _topk];
            for (int i = 0; i < hw.Length; i++) hw[i] = (Half)fr.Weights[i];
            fixed (int* pSel = fr.Sel) CudaDriverApi.cuMemcpyHtoD_v2(_sel, (nint)pSel, (nuint)((long)T * _topk * sizeof(int))).ThrowOnError();
            fixed (Half* pW = hw) CudaDriverApi.cuMemcpyHtoD_v2(_selW, (nint)pW, (nuint)((long)T * _topk * sizeof(ushort))).ThrowOnError();
        }
        if (RouteTrace is { } routeTrace)   // diagnostic seam: the selected experts of this chunk (scores are not kept on the device)
        {
            _stream.Synchronize();
            var sel = new int[T * _topk];
            fixed (int* pSel = sel) CudaDriverApi.cuMemcpyDtoH_v2((nint)pSel, _sel, (nuint)((long)sel.Length * sizeof(int))).ThrowOnError();
            routeTrace(slotIx, sel, []);
        }

        Prof("route");
        if (lw.N2Exp is not null) { RecordN2Moe(slotIx, ip, lw, T); return; }
        nint guScale = Mutant == CudaInkling2Mutant.NoExpertScale ? 0 : lw.GateUpScale;
        nint dnScale = Mutant == CudaInkling2Mutant.NoExpertScale ? 0 : lw.DownScale;
        I2Wt gt = lw.GateUpQt == QuantizationType.NVFP4 ? I2Wt.Nvfp4 : I2Wt.Q8_0, dt = lw.DownQt == QuantizationType.NVFP4 ? I2Wt.Nvfp4 : I2Wt.Q8_0;
        nint guDelta = 0, dDelta = 0;
        int guMut = 0, dnMut = 0;
        if (_lora is not null)
        {
            bool lg = LoraExpertGroup(slotIx, ip, "gate_proj", out nint gA, out nint gB, out int gR, out float gS), lu = LoraExpertGroup(slotIx, ip, "up_proj", out nint uA, out nint uB, out int uR, out float uS);
            if (lg || lu)
            {
                // The per-(token, slot) gate / up deltas [P, 2 * ff] (gate columns first): an unadapted half is written as zero.
                guDelta = LoraGuScratch();
                bool swap = Mutant == CudaInkling2Mutant.LoraSwapGateUp;
                LoraExpert(lg ? gB : _nullTab, lg ? gA : _nullTab, lg ? gR : 1, lg ? gS : 0f, _mn, guDelta, P, H, _ff, _topk, 2 * _ff, swap ? _ff : 0);
                LoraExpert(lu ? uB : _nullTab, lu ? uA : _nullTab, lu ? uR : 1, lu ? uS : 0f, _mn, guDelta, P, H, _ff, _topk, 2 * _ff, swap ? 0 : _ff);
                if (Mutant == CudaInkling2Mutant.LoraBeforeExpertScale) guMut = 1;
            }
        }
        nint guG = _lora is not null ? DoraExpertG(DoraExpertTab(slotIx, ip, "gate_proj"), DoraExpertTab(slotIx, ip, "up_proj"), P, _ff, down: false) : 0;
        _k.MoeGateUp(gt, lw.GateUp, _mn, _sel, guScale, guDelta, _h, _ff, H, _topk, _c.SituBeta, _c.SituLinearBeta, guMut, P, s, guG);
        if (_lora is not null && LoraExpertGroup(slotIx, ip, "down_proj", out nint dA, out nint dB, out int dR, out float dS))
        {
            dDelta = LoraDownScratch();
            LoraExpert(dB, dA, dR, dS, _h, dDelta, P, _ff, H, 1, H, 0);
            if (Mutant == CudaInkling2Mutant.LoraDownAfterRouteWeight) dnMut = 1;
        }
        nint dnG = _lora is not null ? DoraExpertG(0, DoraExpertTab(slotIx, ip, "down_proj"), P, H, down: true) : 0;
        _k.MoeDown(dt, lw.Down, _h, _sel, _selW, dnScale, dDelta, _moe, H, _ff, _topk, dnMut, T, s, dnG);
    }

    // ───────────────────────────── lifetime ─────────────────────────────

    /// <summary>Engine-facing KV-cache handle. The model owns its sequence state (KV + conv state), like the CPU model, so the handle only reports the sequence length.</summary>
    /// <param name="maxLength">Requested capacity (informational).</param>
    public IKvCache CreateKvCacheHandle(int maxLength) => new Inkling2KvHandle(this, Math.Min(maxLength, Config.MaxSequenceLength));

    private sealed class Inkling2KvHandle(CudaInkling2TransformerModel model, int max) : IKvCache
    {
        public int CurrentLength => model._length;
        public int MaxLength => max;
        public void Update(ITensor keys, ITensor values, ReadOnlySpan<int> positions, int layerIndex) => throw new NotSupportedException("inkling2 owns its K/V state.");
        public ITensor GetKeys(int layerIndex) => throw new NotSupportedException("inkling2 owns its K/V state.");
        public ITensor GetValues(int layerIndex) => throw new NotSupportedException("inkling2 owns its K/V state.");
        public void Update(TensorRef keys, TensorRef values, ReadOnlySpan<int> positions, int layerIndex) => throw new NotSupportedException("inkling2 owns its K/V state.");
        public TensorRef GetKeysRef(int layerIndex) => throw new NotSupportedException("inkling2 owns its K/V state.");
        public TensorRef GetValuesRef(int layerIndex) => throw new NotSupportedException("inkling2 owns its K/V state.");
        public void Rollback(int length)
        {
            if (length == model._length) return;
            throw new NotSupportedException("inkling2 on CUDA cannot roll its recurrent conv state back (speculative verify needs the DSpark host: https://github.com/jamesburton/dotLLM/issues/2177).");
        }
        public bool CanRollbackAfterAppend(int minPos, int maxPos) => false;
        public bool SupportsAbortRollback => false;
        public void Dispose() { }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _spillMonitor.Dispose();
        if (_disposed) return;
        _disposed = true;
        // Cleanup must still release the context after an asynchronous kernel error.
        CudaDriverApi.cuCtxSetCurrent(_context.Handle);
        CudaDriverApi.cuStreamSynchronize(_stream.Handle);
        DisposeLora();
        DisposeModelSites();
        DisposeN2();
        foreach (nint p in _allocs) CudaDriverApi.cuMemFree_v2(p);
        _allocs.Clear();
        _graph?.Dispose();
        _k.Dispose(); _stream.Dispose(); _context.Dispose();
    }
}
