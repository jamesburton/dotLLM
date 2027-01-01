using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.Neutrino2;
using DotLLM.Vulkan.Kernels;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Vulkan;

/// <summary>Receives <c>(name, data, rows, cols)</c> activations from <see cref="VulkanInkling2TransformerModel"/>'s trace hook (tests / bisection).</summary>
internal delegate void Inkling2VkTraceSink(string name, float[] data, int rows, int cols);

/// <summary>Storage format of the Inkling 2 K/V cache on the GPU (user ruling 2026-11-26: F16 default, q8_0 evaluated).</summary>
public enum Inkling2KvFormat
{
    /// <summary>IEEE half (2 bytes per element). The default.</summary>
    F16,

    /// <summary>ggml q8_0 blocks (fp16 scale + 32 int8 = 34 bytes per 32 elements).</summary>
    Q8_0,
}

/// <summary>
/// Storage format of the Inkling 2 Vulkan activations (stored scratch buffers; accumulation is F32 in every arm). F16 is the default since #2075 (user ruling 2026-11-28 after the
/// activation-precision study, docs/INKLING2.md 12c); BF16 stays selectable with <c>DOTLLM_INKLING2_ACT=bf16</c>.
/// </summary>
public enum Inkling2ActFormat
{
    /// <summary>bfloat16 (the default of #2034 / #2062, user ruling 2026-11-26): selectable, full F32 exponent range.</summary>
    Bf16,

    /// <summary>IEEE half (the default since #2075): 10-bit mantissa; overflows to infinity above 65,504 (the largest measured activation is 453). A non-finite logit throws, see the model remarks.</summary>
    F16,

    /// <summary>F32: measurement arm / control (CLAUDE.md precision rule 1 sign-off needed to ship).</summary>
    F32,
}

/// <summary>Switches of the Inkling 2 Vulkan forward. The defaults are the shipped configuration.</summary>
/// <param name="ActivationF32">
/// Build the F32-activation-STORAGE reference arm (the <c>_f32act</c> shaders): a control that is compared against the CPU reference without llama.cpp's noise,
/// never the default (CLAUDE.md precision rule 1).
/// </param>
/// <param name="Kv">K/V cache format.</param>
/// <param name="MaxChunk">Tokens per submission (prefill chunk). Local layers keep a ring of <c>window + MaxChunk</c> positions (see remarks of the model).</param>
/// <param name="ActivationF16">Store activations as F16 (the <c>_f16act</c> shaders; the default since #2075, <c>false</c> = BF16). Ignored when <paramref name="ActivationF32"/> is set.</param>
/// <param name="F32ImageChunks">
/// Opt-in: a prefill chunk that carries image rows runs with F32 activation scratch (a second scratch set, allocated on the first such chunk) while text chunks and decode keep the base format.
/// Nothing activation-typed is carried between chunks (the conv state has one format per model, BF16 by default or F16 with <paramref name="ConvStateF16"/>, and the KV is F16), so the switch is per chunk.
/// </param>
/// <param name="ConvStateF16">
/// Store the carried short-conv state (and the verify-row snapshots) as F16 instead of BF16 (#2084). <c>null</c> = the default for the activation format (<see cref="UsesF16ConvState"/>). One format per model: the state
/// outlives every chunk, so it cannot follow the per-chunk activation switch of <paramref name="F32ImageChunks"/>. Bytes are unchanged (2 per value). With F16 activations the in-batch rounding becomes the identity.
/// </param>
/// <param name="SimRound">
/// STUDY ONLY (#2122): <c>class+class:f16|bf16</c>. Requires the F32 activation arm; after each store of the named classes an in-place kernel rounds the F32 buffer to that format, so exactly those stores behave as F16 / BF16
/// storage while every other store stays F32. Classes: embed, resid (layer outputs and the post-attention residual), blk (block copies), mix, norm (attention-input and output norms), moein (MoE input norm + SITU hidden),
/// moeout, qrg (q, relative, sink, gate), convin (K/V conv inputs and dyn taps), kvc (K/V conv outputs), attn (attention output), attnout (Wo output), ctrl (loop controller), all. Not for shipping.
/// </param>
public sealed record Inkling2VulkanOptions(bool ActivationF32 = false, Inkling2KvFormat Kv = Inkling2KvFormat.F16, int MaxChunk = 128, bool ActivationF16 = true, bool F32ImageChunks = false, bool? ConvStateF16 = null, string? SimRound = null)
{
    /// <summary>True when the conv state is F16: the explicit <see cref="ConvStateF16"/>, else <see cref="DefaultConvStateF16WithF16Act"/>.</summary>
    public bool UsesF16ConvState => ConvStateF16 ?? (BaseAct == Inkling2ActFormat.F16 && DefaultConvStateF16WithF16Act);

    /// <summary>The default for F16 activations (#2084): see docs/INKLING2.md 16 for the measurement that sets it.</summary>
    internal const bool DefaultConvStateF16WithF16Act = false;

    /// <summary>The base activation storage format of this configuration.</summary>
    public Inkling2ActFormat BaseAct => ActivationF32 ? Inkling2ActFormat.F32 : ActivationF16 ? Inkling2ActFormat.F16 : Inkling2ActFormat.Bf16;

    /// <summary>Options from <c>DOTLLM_INKLING2_KV</c> (<c>f16|q8_0</c>); unset keeps the defaults, a bad value throws.</summary>
    public static Inkling2VulkanOptions FromEnvironment()
    {
        var o = new Inkling2VulkanOptions();
        string? kv = Environment.GetEnvironmentVariable("DOTLLM_INKLING2_KV");
        if (!string.IsNullOrEmpty(kv))
            o = o with
            {
                Kv = kv.ToLowerInvariant() switch
                {
                    "f16" => Inkling2KvFormat.F16,
                    "q8_0" or "q8" => Inkling2KvFormat.Q8_0,
                    _ => throw new ArgumentException($"DOTLLM_INKLING2_KV='{kv}': expected f16 or q8_0."),
                },
            };
        string? ch = Environment.GetEnvironmentVariable("DOTLLM_INKLING2_VK_CHUNK");
        if (!string.IsNullOrEmpty(ch)) o = o with { MaxChunk = int.Parse(ch) };
        // DOTLLM_INKLING2_ACT=f16|bf16|f32: activation storage format of the Vulkan text model and its DSpark drafter (default f16 since #2075; bf16 = the previous default; f32 = measurement arm, not for the drafter).
        string? act = Environment.GetEnvironmentVariable("DOTLLM_INKLING2_ACT");
        if (!string.IsNullOrEmpty(act))
            o = act.ToLowerInvariant() switch
            {
                "f16" => o with { ActivationF16 = true },
                "bf16" => o with { ActivationF16 = false },
                "f32" => o with { ActivationF32 = true },
                _ => throw new ArgumentException($"DOTLLM_INKLING2_ACT='{act}': expected f16, bf16 or f32."),
            };
        // DOTLLM_INKLING2_CONV_STATE=f16|bf16: storage of the carried short-conv state (#2084). Unset = the default for the activation format. (The CPU reference also accepts f32; on Vulkan f32 is ignored with a warning, the model has no F32 state.)
        string? cs = Environment.GetEnvironmentVariable("DOTLLM_INKLING2_CONV_STATE");
        if (cs is not null && cs.Equals("f32", StringComparison.OrdinalIgnoreCase))
            Console.Error.WriteLine("[dotLLM.Vulkan] DOTLLM_INKLING2_CONV_STATE=f32 is a CPU A/B setting; the Vulkan Inkling 2 model has no F32 conv state, keeping the default (issue #2084).");
        else if (!string.IsNullOrEmpty(cs))
            o = o with
            {
                ConvStateF16 = cs.ToLowerInvariant() switch
                {
                    "f16" => true,
                    "bf16" => false,
                    _ => throw new ArgumentException($"DOTLLM_INKLING2_CONV_STATE='{cs}': expected f16 or bf16 for the Vulkan model."),
                },
            };
        // DOTLLM_INKLING2_ACT_F32_IMAGE_CHUNKS=1: prefill chunks that carry image rows run on an F32 scratch set (+49.6 MB at chunk 128, allocated on the first such chunk); text chunks and decode keep the base format.
        if (Environment.GetEnvironmentVariable("DOTLLM_INKLING2_ACT_F32_IMAGE_CHUNKS") == "1") o = o with { F32ImageChunks = true };
        return o;
    }
}

/// <summary>
/// Vulkan forward of Thinking Machines Inkling 2 (<c>inkling2_loop</c>, Inkling-2-Mini; issue #2034, epic #2025). CPU reference:
/// <see cref="Inkling2TransformerModel"/>; layer-by-layer semantics and the oracle in <c>docs/INKLING2.md</c>.
/// </summary>
/// <remarks>
/// <para><b>Precision (user rulings 2026-11-26 and 2026-11-28).</b> Stored activations are F16 since #2075 (BF16 was the first ruling; <c>DOTLLM_INKLING2_ACT=bf16</c> restores it; the largest activation measured
/// is 453 against F16's 65,504, docs/INKLING2.md 12c, and a non-finite logit throws, see <see cref="Inkling2ActFormat"/>) and every kernel accumulates and reduces in F32 registers / shared memory,
/// rounding once on store. KV is F16 (q8_0 evaluated, <see cref="Inkling2KvFormat"/>); the short-conv state is BF16 (F16 opt-in, <see cref="Inkling2VulkanOptions.ConvStateF16"/>); the loop-controller matrices are BF16
/// (converted once at load from the GGUF's F32: 57 MB). Quantized weights run quantized: NVFP4 expert banks (with their per-expert F32 scale) and Q8_0 matrices
/// are read in place by the kernels (decoded in registers); the router, norm gains, queries, clips and conv taps are the GGUF's own F32 vectors, uploaded
/// verbatim. Nothing is widened. The only F32 stored on the device are those weight vectors and the logits.</para>
/// <para><b>Ring KV.</b> Local (sliding-window) layers keep <c>window + MaxChunk</c> positions per cache slot (1024 + 128 = 1152), flat in the sequence length.
/// The 1024-position window needs <c>window + T - 1</c> slots for a prefill chunk of T tokens: a chunk writes all its K/V before attending, so a ring of exactly
/// <c>window</c> positions would let a later token of the chunk overwrite a key an earlier token still reads. Global layers are linear and grow by doubling.
/// Each of the 48 cache slots (24 physical layers + 2 extra passes of the 12-layer core) has its own K/V and four conv states.</para>
/// <para>The model owns its sequence state like the CPU model: positions must continue it, and a call at position 0 restarts it. One command buffer per chunk
/// of <see cref="Inkling2VulkanOptions.MaxChunk"/> tokens.</para>
/// </remarks>
public sealed unsafe partial class VulkanInkling2TransformerModel : IModel, IImageInputModel, IImageEncoderProvider, DotLLM.Models.Architectures.DSpark.IInkling2DSparkHost
{
    private sealed class Mat
    {
        public required VulkanDevice.Buffer Buf;
        public required QuantizationType Qt;
        public required int In, Out;
        /// <summary>Kernel-name stem of a weight format that has no <see cref="QuantizationType"/> (<c>q8g64</c>: the Neutrino-2 server side tensors, #2509); null = derived from <see cref="Qt"/>.</summary>
        public string? Fmt;
        /// <summary>Neutrino-2 nf projection (#2509): <see cref="Buf"/> is its payload and the GEMV is <c>n2_nf_gemv</c> on the r51-rotated input.</summary>
        public N2Nf? Nf;
    }

    private sealed class LoopW
    {
        public required VulkanDevice.Buffer MsgQuery;           // BF16 [4][H]
        public required Mat[] Down, Gain, Forget;
    }

    private sealed class Layer
    {
        public required bool Local;
        public required int Extent;
        public required Mat Wq, Wk, Wv, Wo, Gate, Rel, Sink;
        public Mat? KConvProj, VConvProj;
        public required VulkanDevice.Buffer QClip, RelClip, RelBias, KConv, VConv, PostConv, FfnPostConv, FfnResQuery, FfnNorm, ExpBias, Router;
        public VulkanDevice.Buffer? AttnNorm, QInpNorm, KInpNorm, VInpNorm, AttnResQuery;
        public VulkanDevice.Buffer GateUp = null!, Down = null!;   // unset for a Neutrino-2 expert layer (N2Exp)
        public required QuantizationType GateUpQt, DownQt;
        public VulkanDevice.Buffer? GateUpScale, DownScale;
        /// <summary>Neutrino-2 routed experts (#2509); null = the GGUF's NVFP4 / Q8_0 banks in <see cref="GateUp"/> / <see cref="Down"/>.</summary>
        public N2Experts? N2Exp;
        /// <summary>r51 spaces of this layer's Neutrino-2 nf projections: <c>attn_in</c> (q k v og rel) and <c>o_in</c> (o).</summary>
        public N2Rot? RotAttn, RotO;
        /// <summary>The router is a server q8_g64 blob (<see cref="Router"/>) rather than F32 (#2509).</summary>
        public bool RouterQ8;
        public LoopW? Loop;
    }

    private sealed class Slot
    {
        public required VulkanDevice.Buffer KConv, VConv, AttnConv, FfnConv;
        public required bool Local;
        public VulkanDevice.Buffer? K, V;
        public int Capacity;   // positions
    }

    private readonly VulkanDevice _device;
    private readonly string _spvDir;
    private readonly string? _spvOverride;
    private readonly GgufFile? _gguf;   // null for Neutrino-2 built from its containers (#2511)
    private IDisposable? _ownedContainers;
    private readonly Inkling2Config _c;
    private readonly Inkling2VulkanOptions _opt;
    private readonly Layer[] _layers;
    private readonly Slot[] _slots;
    private readonly Mat _embedMat, _output;
    private readonly VulkanDevice.Buffer _tokEmbNorm, _outputNorm, _outputResQuery;
    private readonly int _H, _vocab, _nh, _nkv, _hd, _nPhys, _chunk, _ff, _topk, _experts, _qW, _kvW, _relLen, _ringCap, _maxBlocks;
    private readonly float _eps;
    private readonly Dictionary<string, OlalaKernel> _kernels = new();
    private readonly N2Model? _n2m;   // Neutrino-2 shared tables and vocabulary (#2509); null for the plain GGUF model

    /// <summary>Test seam: the keys of every kernel built so far (proves which shader variants ran).</summary>
    internal IReadOnlyCollection<string> KernelKeysForTests => _kernels.Keys;
    private readonly VulkanDevice.Buffer _dummy;
    private readonly List<VulkanDevice.Buffer> _owned = new();
    private readonly VulkanDevice.SubmitContext _submit;
    private int _length;
    private long _deviceBytes, _weightBytes, _controllerBytes, _convBytes;

    // activation scratch (sized for _chunk tokens)
    private VulkanDevice.Buffer _x0 = null!, _x1 = null!, _pre = null!, _bank0 = null!, _bank1 = null!, _blk = null!, _mixed = null!, _mixed2 = null!, _msg = null!;
    private VulkanDevice.Buffer _n0 = null!, _n1 = null!, _n2 = null!, _gateIn = null!, _g64 = null!, _gainPre = null!, _forgetPre = null!;
    private VulkanDevice.Buffer _q = null!, _kRaw = null!, _vRaw = null!, _kc = null!, _vc = null!, _rel = null!, _sink = null!, _gateB = null!, _kDyn = null!, _vDyn = null!;
    private VulkanDevice.Buffer _attn = null!, _attnOut = null!, _ffnInp = null!, _mn = null!, _moe = null!, _h = null!, _sel = null!, _selW = null!, _ids = null!;
    private VulkanDevice.Buffer? _logits;
    private long _logitsBytes;
    // Neutrino-2 scratch (#2509): r51-rotated activation copies (attention inputs, o_proj input, MoE input and SITU output, LM-head input) and the EoRA B x stage.
    private VulkanDevice.Buffer _r0 = null!, _r1 = null!, _r2 = null!, _attnRot = null!, _mnRot = null!, _hRot = null!, _bx = null!, _hdRot = null!;
    // activation format of the scratch currently in use; sets of the other formats are kept once built (F32ImageChunks switches per chunk)
    private Inkling2ActFormat _act;
    private readonly Dictionary<Inkling2ActFormat, VulkanDevice.Buffer[]> _scratchSets = new();
    private readonly Dictionary<Inkling2ActFormat, long> _scratchSetBytes = new();
    // image-embedding injection (#2062), allocated on the first image prefill: F16 rows of the chunk's image positions (compact) and the per-token row selector.
    private VulkanDevice.Buffer? _imgRows, _imgSel;
    private ushort[]? _imgRowsHost;
    private uint[]? _imgSelHost;

    private readonly HashSet<nint> _pendingW = new(), _pendingR = new();
    private nint _cmd;

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _deviceBytes;

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <summary>Tokens consumed by the current sequence.</summary>
    public int Length => _length;

    /// <summary>The options this model was built with.</summary>
    public Inkling2VulkanOptions Options => _opt;

    /// <summary>Test/diagnostic hook: receives named intermediates (null = off). Setting it splits the forward into several submissions.</summary>
    internal Inkling2VkTraceSink? Trace { get; set; }

    /// <summary>Test/diagnostic hook (#2143): receives each MoE slot's expert selection <c>[T, top-k]</c> after the route kernel (null = off, zero cost; flushes when set).</summary>
    internal Action<int, int[]>? RouteTrace { get; set; }

    /// <summary>
    /// Test seam: after the router of each MoE visit, <c>(slot, T)</c> may return expert ids <c>[T * topk]</c> and routing weights <c>[T * topk]</c> that REPLACE the kernel's selection
    /// (the CPU host's <c>ForcedRoute</c> twin). Used to pin the CPU run's routing into a Vulkan run and separate routing flips from kernel error. F32 activations only.
    /// </summary>
    internal Func<int, int, (int[] Sel, float[] Weights)?>? ForcedRoute { get; set; }

    /// <summary>How the weights reached the device (DirectStorage / zero-copy import / staged host bounce), for the PR's direct-transfer evidence.</summary>
    public string WeightLoadReport { get; private set; } = "";

    /// <summary>Bytes of the loop-controller matrices as stored on the device (BF16; the GGUF's F32 original is 113.7 MB).</summary>
    public long LoopControllerBytes => _controllerBytes;

    /// <summary>Bytes of the four short-conv states of all slots (BF16, or F16 with the opt-in; constant in the sequence length).</summary>
    public long ConvStateBytes => _convBytes;

    /// <summary>Allocated K/V bytes right now (local slots: the flat ring; global slots: the current capacity).</summary>
    public long KvBytes => _slots.Sum(s => (s.K?.Size ?? 0) + (s.V?.Size ?? 0));

    /// <summary>K/V bytes per cached position of one slot (K and V together): the marginal cost of a token on a GLOBAL slot.</summary>
    public long KvBytesPerPosition => 2L * KvRowBytes * _nkv;

    private long KvRowBytes => _opt.Kv == Inkling2KvFormat.F16 ? _hd * 2L : (_hd / 32) * 34L;

    /// <summary>Number of global (linear-KV) cache slots.</summary>
    public int GlobalSlots => _slots.Count(s => !s.Local);

    /// <summary>Number of local (ring-KV) cache slots.</summary>
    public int LocalSlots => _slots.Count(s => s.Local);

    /// <summary>Positions a local slot keeps (window + chunk slack).</summary>
    public int RingPositions => _ringCap;

    private VulkanInkling2TransformerModel(VulkanDevice device, string spvDir, GgufFile? gguf, ModelConfig config, Inkling2VulkanOptions opt, Layer[] layers,
                                           Mat embed, Mat output, VulkanDevice.Buffer tokEmbNorm, VulkanDevice.Buffer outputNorm, VulkanDevice.Buffer outputResQuery,
                                           long weightBytes, long controllerBytes, N2Model? n2 = null)
    {
        _n2m = n2;
        _device = device; _spvDir = spvDir; _gguf = gguf; Config = config; _opt = opt; InitSim(); _layers = layers; _embedMat = embed; _output = output;
        _tokEmbNorm = tokEmbNorm; _outputNorm = outputNorm; _outputResQuery = outputResQuery;
        _spvOverride = Environment.GetEnvironmentVariable("DOTLLM_INKLING2_SPV_OVERRIDE");
        _c = config.Inkling2!;
        _H = config.HiddenSize; _vocab = config.VocabSize; _nh = config.NumAttentionHeads; _nkv = config.NumKvHeads; _hd = config.HeadDim;
        _nPhys = config.NumLayers; _eps = config.NormEpsilon; _chunk = Math.Max(1, opt.MaxChunk); _act = opt.BaseAct;
        _ff = _c.ExpertFfLength; _topk = _c.ExpertUsedCount; _experts = _c.ExpertCount; _qW = _nh * _hd; _kvW = _nkv * _hd; _relLen = _c.RelativeLength;
        _ringCap = _c.SlidingWindow + _chunk;
        _weightBytes = weightBytes; _controllerBytes = controllerBytes; _deviceBytes = weightBytes;
        _maxBlocks = CountBlockSlots();
        _dummy = Own(device.AllocateDeviceLocal(256));
        _submit = device.CreateSubmitContext();
        _split = VulkanInkling2SubmitSplit.FromEnvironment(device.PhysicalDeviceTypeValue == Interop.VkPhysicalDeviceType.DiscreteGpu);
        _slots = new Slot[_c.CacheSlots(_nPhys)];
        AllocateScratch();
        AllocateSlots();
    }

    private VulkanDevice.Buffer Own(VulkanDevice.Buffer b) { _owned.Add(b); return b; }

    private VulkanDevice.Buffer Scratch(long elements)
    {
        var b = Own(_device.AllocateDeviceLocal(Math.Max(16, elements * ActBytes)));
        _deviceBytes += b.Size;
        return b;
    }

    private int ActBytes => _act == Inkling2ActFormat.F32 ? 4 : 2;

    /// <summary>Kernel-name suffix of the current activation format (empty = BF16).</summary>
    private string ActSuffix => _act switch { Inkling2ActFormat.F32 => "_f32act", Inkling2ActFormat.F16 => "_f16act", _ => "" };

    /// <summary>Device bytes of the activation scratch of one format (0 until that set is built).</summary>
    public long ActivationScratchBytes(Inkling2ActFormat f) => _scratchSetBytes.TryGetValue(f, out long b) ? b : 0;

    /// <summary>The activation format of the scratch of the last chunk.</summary>
    public Inkling2ActFormat CurrentActivationFormat => _act;

    private ref VulkanDevice.Buffer ScratchField(int i)
    {
        switch (i)
        {
            case 0: return ref _x0; case 1: return ref _x1; case 2: return ref _pre; case 3: return ref _bank0; case 4: return ref _bank1; case 5: return ref _blk;
            case 6: return ref _mixed; case 7: return ref _mixed2; case 8: return ref _msg; case 9: return ref _n0; case 10: return ref _n1; case 11: return ref _n2;
            case 12: return ref _gateIn; case 13: return ref _g64; case 14: return ref _gainPre; case 15: return ref _forgetPre; case 16: return ref _q; case 17: return ref _kRaw;
            case 18: return ref _vRaw; case 19: return ref _kc; case 20: return ref _vc; case 21: return ref _rel; case 22: return ref _sink; case 23: return ref _gateB;
            case 24: return ref _kDyn; case 25: return ref _vDyn; case 26: return ref _attn; case 27: return ref _attnOut; case 28: return ref _ffnInp; case 29: return ref _mn;
            case 30: return ref _moe; case 31: return ref _h; case 32: return ref _selW;
            case 33: return ref _r0; case 34: return ref _r1; case 35: return ref _r2; case 36: return ref _attnRot; case 37: return ref _mnRot; case 38: return ref _hRot; case 39: return ref _bx; case 40: return ref _hdRot;   // _sel (int ids) and _ids (token ids) are not activation-typed: shared by every set
            default: throw new ArgumentOutOfRangeException(nameof(i));
        }
    }
    private const int ScratchFieldCount = 41;

    /// <summary>Makes <paramref name="f"/> the activation format of the following chunk: swaps in that format's scratch set (building it on first use) and kernel family.</summary>
    private void UseActivationFormat(Inkling2ActFormat f)
    {
        if (f == _act) return;
        var cur = new VulkanDevice.Buffer[ScratchFieldCount];
        for (int i = 0; i < ScratchFieldCount; i++) cur[i] = ScratchField(i);
        _scratchSets[_act] = cur;
        _act = f;
        if (_scratchSets.TryGetValue(f, out var set)) { for (int i = 0; i < ScratchFieldCount; i++) ScratchField(i) = set[i]; }
        else AllocateScratch();
    }

    private int CountBlockSlots()
    {
        int bs = _c.AttnResBlockSize, start = _c.LoopStart, end = _c.LoopEnd, passes = _c.LoopPasses;
        int pre = 0, core = 0, post = 0;
        int coreStart = passes > 1 ? start : _nPhys;
        for (int il = 0; il < coreStart; il++) if (il % bs == 0) pre++;
        if (passes > 1)
        {
            for (int ip = start; ip < end; ip++) if (ip % bs == 0) core++;
            for (int il = end; il < _nPhys; il++) if (il % bs == 0) post++;
        }
        return pre + passes * core + post;
    }

    private void AllocateScratch()
    {
        long before = _deviceBytes;
        AllocateScratchBuffers();
        _scratchSetBytes[_act] = _deviceBytes - before;
    }

    private void AllocateScratchBuffers()
    {
        int T = _chunk, H = _H;
        _x0 = Scratch((long)T * H); _x1 = Scratch((long)T * H); _pre = Scratch((long)T * H); _bank0 = Scratch((long)T * H); _bank1 = Scratch((long)T * H);
        _blk = Scratch((long)_maxBlocks * T * H); _mixed = Scratch(3L * T * H); _mixed2 = Scratch((long)T * H); _msg = Scratch(4L * T * H);
        _n0 = Scratch((long)T * H); _n1 = Scratch((long)T * H); _n2 = Scratch((long)T * H);
        _gateIn = Scratch(2L * T * H); _g64 = Scratch((long)T * _c.LoopGateRank); _gainPre = Scratch((long)T * H); _forgetPre = Scratch((long)T * H);
        _q = Scratch((long)T * _qW); _kRaw = Scratch((long)T * _kvW); _vRaw = Scratch((long)T * _kvW); _kc = Scratch((long)T * _kvW); _vc = Scratch((long)T * _kvW);
        _rel = Scratch((long)T * _nh * _relLen); _sink = Scratch((long)T * _nh); _gateB = Scratch((long)T * _qW);
        _kDyn = Scratch((long)T * _c.ConvKernel * _nkv); _vDyn = Scratch((long)T * _c.ConvKernel * _nkv);
        _attn = Scratch((long)T * _qW); _attnOut = Scratch((long)T * H); _ffnInp = Scratch((long)T * H); _mn = Scratch((long)T * H); _moe = Scratch((long)T * H);
        _h = Scratch((long)T * _topk * _ff);
        if (_sel is null) { _sel = Own(_device.AllocateDeviceLocal(Math.Max(16, (long)T * _topk * 4))); _deviceBytes += _sel.Size; }
        _selW = Scratch((long)T * _topk);
        if (_n2m is not null)
        {
            _r0 = Scratch((long)T * H); _r1 = Scratch((long)T * H); _r2 = Scratch((long)T * H); _attnRot = Scratch((long)T * _qW); _mnRot = Scratch((long)T * H);
            _hRot = Scratch((long)T * _topk * _ff); _bx = Scratch((long)T * 32); _hdRot = Scratch((long)T * H);
        }
        _ids ??= Own(_device.Allocate(Math.Max(16, (long)T * 4)));
    }

    private void AllocateSlots()
    {
        int core = _c.CoreLayers;
        for (int s = 0; s < _slots.Length; s++)
        {
            int ip = s < _nPhys ? s : _c.LoopStart + (s - _nPhys) % core;   // physical layer that owns the slot
            bool local = _c.IsLocalLayer[ip];
            VulkanDevice.Buffer St(int channels)
            {
                var b = Own(_device.AllocateDeviceLocal((long)channels * (_c.ConvKernel - 1) * 2));
                _deviceBytes += b.Size; _convBytes += b.Size;
                return b;
            }
            var slot = new Slot { Local = local, KConv = St(_kvW), VConv = St(_kvW), AttnConv = St(_H), FfnConv = St(_H) };
            if (local) { Reserve(slot, _ringCap); }
            else Reserve(slot, Math.Min(Config.MaxSequenceLength, 1024));
            _slots[s] = slot;
        }
        ResetSequenceState();
    }

    /// <summary>Gives <paramref name="slot"/> a K/V capacity of <paramref name="positions"/>, preserving the history already stored (device copy, no host round trip).</summary>
    private void Reserve(Slot slot, int positions)
    {
        if (positions <= slot.Capacity) return;
        long bytes = (long)positions * _nkv * KvRowBytes;
        var k = _device.AllocateDeviceLocal(bytes); var v = _device.AllocateDeviceLocal(bytes);
        _deviceBytes += k.Size + v.Size;
        if (slot.K is { } ok)
        {
            long used = (long)slot.Capacity * _nkv * KvRowBytes;
            _device.CopyBufferRangeSynchronous(ok, k, 0, 0, (ulong)used);
            _device.CopyBufferRangeSynchronous(slot.V!, v, 0, 0, (ulong)used);
            _deviceBytes -= ok.Size + slot.V!.Size;
            ok.Dispose(); slot.V!.Dispose();
        }
        slot.K = k; slot.V = v; slot.Capacity = positions;
    }

    /// <inheritdoc/>
    private readonly object _stateOwner = new();   // identity of the model-owned sequence state (conv windows + K/V) for LoraOwnership (#2143)

    /// <summary>Test mutant: the sequence state is not bound to its adapter (a cross-adapter continuation is no longer refused).</summary>
    internal bool LoraNoOwnershipGuard { get; set; }

    /// <inheritdoc/>
    public void ResetSequenceState()
    {
        _simCall = 0;   // the study noise stream restarts with every sequence (#2122)
        foreach (var s in _slots)
        {
            _device.FillBufferSynchronous(s.KConv, 0); _device.FillBufferSynchronous(s.VConv, 0);
            _device.FillBufferSynchronous(s.AttnConv, 0); _device.FillBufferSynchronous(s.FfnConv, 0);
        }
        _length = 0;
        _rollbackPending = false; _recRows = 0;
        DotLLM.Core.Lora.LoraOwnership.Clear(_stateOwner);   // a zero state belongs to nobody (the next forward binds it)
    }

    // ───────────────────────────── loading ─────────────────────────────

    /// <summary>Builds the Vulkan model from an opened GGUF (which must outlive the model; weights are imported in place where the policy allows).</summary>
    public static VulkanInkling2TransformerModel BuildFromGguf(VulkanDevice device, GgufFile gguf, ModelConfig config, string spvDir)
        => BuildFromGguf(device, gguf, config, spvDir, Inkling2VulkanOptions.FromEnvironment());

    /// <summary>Builds the Vulkan model with explicit options.</summary>
    public static VulkanInkling2TransformerModel BuildFromGguf(VulkanDevice device, GgufFile gguf, ModelConfig config, string spvDir, Inkling2VulkanOptions opt)
        => BuildCore(device, gguf, config, spvDir, opt, null);

    /// <summary>
    /// The shared builder. <paramref name="n2"/> non-null (#2509): the weight groups it selects are taken from the Neutrino-2 containers (read in place, never uploaded
    /// twice: the GGUF tensors of a selected group are not touched); the rest come from the GGUF host.
    /// </summary>
    private static VulkanInkling2TransformerModel BuildCore(VulkanDevice device, GgufFile? gguf, ModelConfig config, string spvDir, Inkling2VulkanOptions opt, N2Source? n2)
    {
        // Every device buffer made on the way (uploads, imports) is recorded here: when the build throws, the model that would own them never exists, so they are released here.
        var made = new List<VulkanDevice.Buffer>();
        try { return BuildCoreInner(device, gguf, config, spvDir, opt, n2, made); }
        catch
        {
            foreach (var b in made) { try { b.Dispose(); } catch (Exception) { /* releasing on the failure path: keep the original exception */ } }
            throw;
        }
    }

    private static VulkanInkling2TransformerModel BuildCoreInner(VulkanDevice device, GgufFile? gguf, ModelConfig config, string spvDir, Inkling2VulkanOptions opt, N2Source? n2, List<VulkanDevice.Buffer> made)
    {
        ArgumentNullException.ThrowIfNull(device); ArgumentNullException.ThrowIfNull(config); ArgumentNullException.ThrowIfNull(opt);
        if (gguf is null && n2?.Groups != Neutrino2Groups.All)
            throw new ArgumentNullException(nameof(gguf), "A GGUF skeleton is required unless every weight group comes from the Neutrino-2 containers.");
        if (config.Architecture != Architecture.Inkling2 || config.Inkling2 is not { } c)
            throw new ArgumentException("VulkanInkling2TransformerModel requires an Architecture.Inkling2 configuration.", nameof(config));
        if (!device.HasSubgroupArithmetic)
            throw new NotSupportedException("The Inkling 2 Vulkan kernels need subgroup arithmetic (VK_KHR_shader_subgroup_arithmetic); this device does not report it.");
        // inkling2_attn reduces each key's score over 16 lanes with subgroupShuffleXor (offsets 8..1), and wgSum keeps at most 32 subgroup partials:
        // both need a subgroup of at least 16 lanes. 0 = the probe did not run (not a known-bad width).
        if (device.SubgroupSize != 0 && device.SubgroupSize < 16)
            throw new NotSupportedException($"The Inkling 2 Vulkan kernels need a subgroup of at least 16 lanes; this device reports {device.SubgroupSize}.");
        if (!device.NumericFeatures.StorageBuffer16BitAccess)
            throw new NotSupportedException("The Inkling 2 Vulkan kernels store BF16 activations through 16-bit storage buffer access; this device does not report storageBuffer16BitAccess.");
        if (config.HeadDim != 128 || config.NumAttentionHeads != 3 * config.NumKvHeads || c.RelativeLength != 16 || c.ConvKernel != 4 || config.HiddenSize > 4096
            || config.HiddenSize % 8 != 0 || c.ExpertUsedCount > 16 || c.ExpertCount > 1024)
            throw new NotSupportedException($"The Inkling 2 Vulkan kernels are written for head_dim 128, 3 query heads per kv head, relative length 16, 4 conv taps and hidden <= 4096; got head_dim {config.HeadDim}, " +
                                            $"{config.NumAttentionHeads} q / {config.NumKvHeads} kv heads, relative length {c.RelativeLength}, {c.ConvKernel} taps, hidden {config.HiddenSize}.");
        if (opt.MaxChunk < 1) throw new ArgumentOutOfRangeException(nameof(opt), "MaxChunk must be >= 1.");

        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors = gguf?.TensorsByName ?? new Dictionary<string, GgufTensorDescriptor>();
        if (gguf is not null)
        {
            var problems = Inkling2Tensors.FindProblems(tensors, config, out var consumedScales);
            if (problems.Count > 0)
                throw new InvalidDataException("inkling2 tensor table does not match the model contract: " + string.Join("; ", problems.Take(8)) + (problems.Count > 8 ? $"; (+{problems.Count - 8} more)" : ""));
            Nvfp4Support.RejectUnappliedScales(tensors, consumedScales, "The inkling2 Vulkan loader");
        }

        long bytes = 0, controllerBytes = 0;
        VulkanWeightImportPolicy.Reset();
        using var staging = VulkanStagingBuffer.Create(device, 64L * 1024 * 1024);

        Mat Weight(string name)
        {
            var d = tensors[name];
            var qt = d.QuantizationType;
            int inDim = (int)d.Shape[0];
            bool ok = qt switch { QuantizationType.Q8_0 => inDim % 32 == 0, QuantizationType.NVFP4 => inDim % 64 == 0, _ => false };
            if (!ok)
                throw new NotSupportedException($"inkling2 tensor {name} is {qt} with K = {inDim}: the Vulkan forward reads Q8_0 / NVFP4 weights in place and refuses to widen anything else (CLAUDE.md precision rule 2).");
            long outDim = d.Shape.Rank > 1 ? d.Shape[1] : 1;
            if (d.Shape.Rank > 2) outDim *= d.Shape[2];   // expert banks: the rows of all experts back to back
            var buf = VulkanQwen3MoeHybridWeights.UploadRawQuantMatrix(device, staging, gguf!.TensorDataPointer(d), qt, (int)outDim, inDim, out long up);
            bytes += up; made.Add(buf);
            return new Mat { Buf = buf, Qt = qt, In = inDim, Out = (int)(d.Shape.Rank > 1 ? d.Shape[1] : 1) };
        }
        // An F32 tensor (norm gain, query, clip, conv taps, router, expert scale): uploaded verbatim from the mapped file, never narrowed or widened.
        VulkanDevice.Buffer F32(string name)
        {
            var d = tensors[name];
            if (d.QuantizationType != QuantizationType.F32) throw new InvalidDataException($"inkling2 tensor {name} is {d.QuantizationType}; the contract keeps it F32.");
            long n = 1; for (int i = 0; i < d.Shape.Rank; i++) n *= d.Shape[i];
            var buf = VulkanQwen3MoeHybridWeights.UploadRawQuantMatrix(device, staging, gguf!.TensorDataPointer(d), QuantizationType.F32, 1, checked((int)n), out long up);
            bytes += up; made.Add(buf);
            return buf;
        }
        // A loop-controller matrix: F32 in the GGUF, BF16 on the device (user ruling 2026-11-26), converted once through a transient native buffer.
        Mat Controller(string name)
        {
            var d = tensors[name];
            if (d.QuantizationType != QuantizationType.F32) throw new InvalidDataException($"inkling2 tensor {name} is {d.QuantizationType}; the contract keeps it F32.");
            int inDim = (int)d.Shape[0], outDim = d.Shape.Rank > 1 ? (int)d.Shape[1] : 1;
            long count = (long)inDim * outDim;
            var src = new ReadOnlySpan<float>((void*)gguf!.TensorDataPointer(d), checked((int)count));
            long nb = count * 2;
            nint tmp = (nint)NativeMemory.AlignedAlloc((nuint)nb, 64);
            try
            {
                var u = new Span<ushort>((void*)tmp, checked((int)count));
                for (int i = 0; i < src.Length; i++) u[i] = Inkling2ConvState.ToBf16(src[i]);
                var buf = device.AllocateDeviceLocal(nb); made.Add(buf);
                staging.UploadBytes(tmp, nb, buf);
                bytes += nb; controllerBytes += nb;
                return new Mat { Buf = buf, Qt = QuantizationType.BF16, In = inDim, Out = outDim };
            }
            finally { NativeMemory.AlignedFree((void*)tmp); }
        }

        N2Model? n2m = null;
        N2Builder? nb = null;
        if (n2 is not null)
        {
            nb = new N2Builder(device, staging, n2, config, c, made);
            n2m = nb.Model;
        }
        bool nVocab = nb is not null && n2!.Groups.HasFlag(Neutrino2Groups.Vocab);
        bool nSide = nb is not null && n2!.Groups.HasFlag(Neutrino2Groups.Side);
        bool nAttn = nb is not null && n2!.Groups.HasFlag(Neutrino2Groups.Attention);
        bool nExp = nb is not null && n2!.Groups.HasFlag(Neutrino2Groups.Experts);
        Mat embed, output;
        if (nVocab)
        {
            nb!.BuildVocab(config.VocabSize);
            embed = new Mat { Buf = n2m!.EmbReg!, Qt = QuantizationType.F32, In = config.HiddenSize, Out = config.VocabSize };
            output = new Mat { Buf = n2m.HeadReg!, Qt = QuantizationType.F32, In = config.HiddenSize, Out = config.VocabSize };
        }
        else
        {
            embed = Weight(Inkling2Tensors.TokenEmbd);
            if (embed.Qt != QuantizationType.Q8_0) throw new NotSupportedException($"inkling2 token_embd is {embed.Qt}; the Vulkan embedding gather reads Q8_0.");
            var outputD = tensors[Inkling2Tensors.Output];
            if (outputD.QuantizationType != QuantizationType.Q8_0) throw new NotSupportedException($"inkling2 output.weight is {outputD.QuantizationType}; the Vulkan LM head reads Q8_0.");
            output = Weight(Inkling2Tensors.Output);
            output.Out = config.VocabSize;   // only the unpadded rows are computed
        }

        var layers = new Layer[config.NumLayers];
        for (int il = 0; il < config.NumLayers; il++)
        {
            string B(string s) => Inkling2Tensors.Block(il, s);
            bool local = c.IsLocalLayer[il];
            string S = $"side.layers.{il}.";
            Mat? gu = nExp ? null : Weight(B("ffn_gate_up_exps.weight")), dn = nExp ? null : Weight(B("ffn_down_exps.weight"));
            var layer = new Layer
            {
                Local = local, Extent = local ? c.SlidingWindow : c.RelativeExtent,
                Wq = nAttn ? nb!.Nf(il, "q_proj", "q", config.NumAttentionHeads * config.HeadDim, config.HiddenSize, "attn_in") : Weight(B("attn_q.weight")),
                Wk = nAttn ? nb!.Nf(il, "k_proj", "k", config.NumKvHeads * config.HeadDim, config.HiddenSize, "attn_in") : Weight(B("attn_k.weight")),
                Wv = nAttn ? nb!.Nf(il, "v_proj", "v", config.NumKvHeads * config.HeadDim, config.HiddenSize, "attn_in") : Weight(B("attn_v.weight")),
                Wo = nAttn ? nb!.Nf(il, "o_proj", "o", config.HiddenSize, config.NumAttentionHeads * config.HeadDim, "o_in") : Weight(B("attn_output.weight")),
                Gate = nAttn ? nb!.Nf(il, "o_proj.gate_proj", "og", config.NumAttentionHeads * config.HeadDim, config.HiddenSize, "attn_in") : Weight(B("attn_gate.weight")),
                Rel = nAttn ? nb!.Nf(il, "relative_position_bias", "rel", c.RelativeLength * config.NumAttentionHeads, config.HiddenSize, "attn_in") : Weight(B("attn_rel.weight")),
                Sink = nSide ? nb!.SideBf16(S + "self_attn.sink_proj.weight", config.HiddenSize, config.NumAttentionHeads) : Weight(B("attn_sink_proj.weight")),
                QClip = nSide ? nb!.MacF32(S + "self_attn.q_proj.norm.scale") : F32(B("attn_q_clip.weight")),
                RelClip = nSide ? nb!.MacF32(S + "self_attn.relative_position_bias.norm.scale") : F32(B("attn_rel_clip.weight")),
                RelBias = nSide ? nb!.Owned(Neutrino2SideLayout.RelBiasToGguf(nb.MacF32Span(S + "self_attn.relative_position_bias.proj"), c.RelativeLength)) : F32(B("attn_rel_bias.weight")),
                KConv = nSide ? (local ? nb!.MacF32(S + "self_attn.k_proj.sconv.conv1d.weight") : nb!.Owned(Neutrino2SideLayout.StaticConvToGguf(nb.MacF32Span(S + "self_attn.k_proj.sconv.static_weight"), c.ConvKernel))) : F32(B("attn_k_conv.weight")),
                VConv = nSide ? (local ? nb!.MacF32(S + "self_attn.v_proj.sconv.conv1d.weight") : nb!.Owned(Neutrino2SideLayout.StaticConvToGguf(nb.MacF32Span(S + "self_attn.v_proj.sconv.static_weight"), c.ConvKernel))) : F32(B("attn_v_conv.weight")),
                PostConv = nSide ? nb!.MacF32(S + "post_attention_convolution.conv1d.weight") : F32(B("attn_post_conv.weight")),
                FfnPostConv = nSide ? nb!.MacF32(S + "post_mlp_convolution.conv1d.weight") : F32(B("ffn_post_conv.weight")),
                FfnResQuery = nSide ? nb!.MacF32(S + "mlp_input.query") : F32(B("ffn_res_query.weight")),
                FfnNorm = nSide ? nb!.MacF32(S + "post_attention_layernorm.weight") : F32(B("ffn_norm.weight")),
                ExpBias = nSide ? nb!.MacF32("router_bias", (long)il * c.ExpertCount, c.ExpertCount) : F32(B("exp_probs_b.bias")),
                Router = nSide ? nb!.SideQ8Blob(S + "mlp.gate.weight") : F32(B("ffn_gate_inp.weight")),
                RouterQ8 = nSide,
                GateUp = gu?.Buf!, GateUpQt = gu?.Qt ?? QuantizationType.Q8_0, Down = dn?.Buf!, DownQt = dn?.Qt ?? QuantizationType.Q8_0,
            };
            if (nExp) layer.N2Exp = nb!.Experts(il);
            if (nAttn) { layer.RotAttn = nb!.Rot($"L{il:00}", "attn_in"); layer.RotO = nb.Rot($"L{il:00}", "o_in"); }
            if (!nExp)
            {
                if (tensors.ContainsKey(B("ffn_gate_up_exps.scale"))) layer.GateUpScale = F32(B("ffn_gate_up_exps.scale"));
                if (tensors.ContainsKey(B("ffn_down_exps.scale"))) layer.DownScale = F32(B("ffn_down_exps.scale"));
            }
            if (local) layer.AttnNorm = nSide ? nb!.MacF32(S + "input_layernorm.weight") : F32(B("attn_norm.weight"));
            else
            {
                layer.QInpNorm = nSide ? nb!.MacF32(S + "q_input_layernorm.weight") : F32(B("attn_q_inp_norm.weight"));
                layer.KInpNorm = nSide ? nb!.MacF32(S + "k_input_layernorm.weight") : F32(B("attn_k_inp_norm.weight"));
                layer.VInpNorm = nSide ? nb!.MacF32(S + "v_input_layernorm.weight") : F32(B("attn_v_inp_norm.weight"));
                layer.KConvProj = nSide ? nb!.SideBf16(S + "self_attn.k_proj.sconv.weight_proj.weight", config.HiddenSize, c.ConvKernel * config.NumKvHeads) : Weight(B("attn_k_conv_proj.weight"));
                layer.VConvProj = nSide ? nb!.SideBf16(S + "self_attn.v_proj.sconv.weight_proj.weight", config.HiddenSize, c.ConvKernel * config.NumKvHeads) : Weight(B("attn_v_conv_proj.weight"));
            }
            if (il > 0) layer.AttnResQuery = nSide ? nb!.MacF32(S + "attention_input.query") : F32(B("attn_res_query.weight"));
            if (c.LoopPasses > 1 && il >= c.LoopStart && il < c.LoopEnd)
            {
                var down = new Mat[4]; var gain = new Mat[4]; var forget = new Mat[4];
                string[] hf = ["q", "k", "v", "mlp"];
                for (int k = 0; k < 4; k++)
                {
                    string kind = Inkling2Tensors.CtrlKinds[k];
                    if (nSide)
                    {
                        string g = $"{S}{hf[k]}_message_gate.";
                        down[k] = nb!.SideQ8Mat(g + "down_proj.weight", 2 * config.HiddenSize, c.LoopGateRank);
                        gain[k] = nb.SideQ8Mat(g + "message_gate_proj.weight", c.LoopGateRank, config.HiddenSize);
                        forget[k] = nb.SideQ8Mat(g + "forget_gate_proj.weight", c.LoopGateRank, config.HiddenSize);
                    }
                    else
                    {
                        down[k] = Controller(B($"loop_{kind}_ctrl_down.weight"));
                        gain[k] = Controller(B($"loop_{kind}_ctrl_gain.weight"));
                        forget[k] = Controller(B($"loop_{kind}_ctrl_forget.weight"));
                    }
                }
                VulkanDevice.Buffer msgQuery;
                if (nSide)
                {
                    msgQuery = nb!.MsgQuery((il - c.LoopStart), config.HiddenSize);
                    controllerBytes += msgQuery.Size;
                }
                else msgQuery = Controller(B("loop_msg_query.weight")).Buf;
                layer.Loop = new LoopW { MsgQuery = msgQuery, Down = down, Gain = gain, Forget = forget };
            }
            layers[il] = layer;
        }

        var tokNorm = nSide ? nb!.MacF32("side.embed_tokens.embed_norm.weight") : F32(Inkling2Tensors.TokenEmbdNorm);
        var outNorm = nSide ? nb!.MacF32("side.norm.weight") : F32(Inkling2Tensors.OutputNorm);
        var outRes = nSide ? nb!.MacF32("side.final_input.query") : F32(Inkling2Tensors.OutputResQuery);
        bytes += nb?.Bytes ?? 0;
        var model = new VulkanInkling2TransformerModel(device, spvDir, gguf, config, opt, layers, embed, output, tokNorm, outNorm, outRes, bytes, controllerBytes, n2m);
        model.WeightLoadReport = $"direct(DirectStorage) {VulkanWeightImportPolicy.DirectTensorCount} tensors / {VulkanWeightImportPolicy.DirectBytes / 1e6:F1} MB; imported(zero-copy) {VulkanWeightImportPolicy.ImportedTensorCount} / {VulkanWeightImportPolicy.ImportedBytes / 1e6:F1} MB; " +
                                 $"staged(host bounce) {VulkanWeightImportPolicy.StagedTensorCount} / {VulkanWeightImportPolicy.StagedBytes / 1e6:F1} MB; controller BF16 narrowing copies {controllerBytes / 1e6:F1} MB (always staged); last fallback: '{VulkanWeightImportPolicy.LastFallbackReason}'";
        return model;
    }

    // ───────────────────────────── kernels & recording ─────────────────────────────

    private OlalaKernel Kernel(string key, string name, int buffers, int pushWords, bool hasF32Twin = true, params uint[] spec)
    {
        string full = name + (hasF32Twin ? ActSuffix : "");
        string k = key + "|" + full;
        if (!_kernels.TryGetValue(k, out var kern))
        {
            string dir = _spvDir;
            // Test-only: a directory holding mutated copies of individual shaders (the tracked .spv are never touched).
            if (!string.IsNullOrEmpty(_spvOverride) && File.Exists(Path.Combine(_spvOverride, full + ".spv"))) dir = _spvOverride;
            _kernels[k] = kern = new OlalaKernel(_device, dir, full, buffers, pushWords, spec);
        }
        return kern;
    }

    /// <summary>Records one dispatch, inserting a compute barrier first when it conflicts with a still-pending write (RAW / WAW / WAR).</summary>
    private void Run(OlalaKernel k, uint writeMask, ReadOnlySpan<uint> push, uint gx, uint gy, uint gz, params VulkanDevice.Buffer[] bufs)
    {
        bool conflict = false;
        for (int i = 0; i < bufs.Length && !conflict; i++)
        {
            nint h = bufs[i].Handle;
            if (ReferenceEquals(bufs[i], _dummy)) continue;
            bool write = ((writeMask >> i) & 1u) != 0;
            if (_pendingW.Contains(h) || (write && _pendingR.Contains(h))) conflict = true;
        }
        if (conflict)
        {
            KernelSupport.ComputeToComputeBarrier(_cmd);
            _pendingW.Clear(); _pendingR.Clear();
        }
        for (int i = 0; i < bufs.Length; i++)
        {
            if (ReferenceEquals(bufs[i], _dummy)) continue;
            if (((writeMask >> i) & 1u) != 0) _pendingW.Add(bufs[i].Handle); else _pendingR.Add(bufs[i].Handle);
        }
        k.Record(_cmd, bufs, push, gx, gy, gz);
    }

    private static uint F(float f) => BitConverter.SingleToUInt32Bits(f);

    private static readonly string[] SimClasses = ["embed", "resid", "blk", "mix", "norm", "moein", "moeout", "qrg", "convin", "kvc", "attn", "attnout", "ctrl"];
    private Dictionary<string, uint>? _sim;
    private float _simEps; private uint _simSeed; private int _simCall;
    private void InitSim()
    {
        string? spec = _opt.SimRound;
        if (string.IsNullOrEmpty(spec)) return;
        if (_opt.BaseAct != Inkling2ActFormat.F32) throw new InvalidOperationException("SimRound needs the F32 activation arm.");
        _sim = ParseSimSpec(spec, out _simEps, out _simSeed);
    }

    /// <summary>Parses <c>class+class:format</c> (formats f16, bf16, m10, n&lt;k&gt;s&lt;seed&gt; = relative noise of +-2^-k) into class -> format code (1 f16, 2 bf16, 3 m10, 4 noise); throws on a missing ':' or an unknown class / format.</summary>
    internal static Dictionary<string, uint> ParseSimSpec(string spec, out float eps, out uint seed)
    {
        eps = 0f; seed = 0;
        var parts = spec.Split(':');
        if (parts.Length != 2) throw new ArgumentException($"SimRound '{spec}': expected class+class:format (for example resid+norm:f16).");
        string f = parts[1].ToLowerInvariant();
        uint fmt = f switch { "f16" => 1u, "bf16" => 2u, "m10" => 3u, _ when f.StartsWith('n') => 4u, _ => throw new ArgumentException($"SimRound format '{parts[1]}': expected f16, bf16, m10 or n<k>s<seed>.") };
        if (fmt == 4u)
        {
            var ns = f[1..].Split('s');
            if (ns.Length != 2 || !int.TryParse(ns[0], out int k) || !uint.TryParse(ns[1], out seed)) throw new ArgumentException($"SimRound format '{parts[1]}': expected n<k>s<seed>.");
            eps = MathF.Pow(2f, -k);
        }
        var map = new Dictionary<string, uint>();
        foreach (string c in parts[0].Split('+'))
        {
            string cl = c.ToLowerInvariant();
            if (cl != "all" && Array.IndexOf(SimClasses, cl) < 0) throw new ArgumentException($"SimRound class '{c}': expected one of all, {string.Join(", ", SimClasses)}.");
            map[cl] = fmt;
        }
        return map;
    }

    /// <summary>STUDY (#2122): rounds exactly the <paramref name="count"/> F32 elements just written (from <paramref name="off"/>) in place, so no element is processed twice (noise would compound) when class <paramref name="cls"/> is simulated.</summary>
    private void Sim(string cls, VulkanDevice.Buffer buf, long count, long off = 0)
    {
        if (_sim is null) return;
        if (!_sim.TryGetValue(cls, out uint fmt) && !_sim.TryGetValue("all", out fmt)) return;
        var k = Kernel("simround|" + fmt, "inkling2_simround", 1, 4, false, fmt);
        Run(k, 1u << 0, [(uint)count, (uint)off, _simSeed + (uint)(_simCall++ * 7919), F(_simEps)], (uint)((count + 255) / 256), 1, 1, buf);
    }

    private static string Wt(Mat m) => m.Fmt ?? Wt(m.Qt);

    private static string Wt(QuantizationType qt) => qt switch
    {
        QuantizationType.Q8_0 => "q8_0", QuantizationType.BF16 => "bf16", QuantizationType.F16 => "f16",
        _ => throw new NotSupportedException($"inkling2 Vulkan has no dense GEMV for {qt}."),
    };

    internal const int PrefillQ8Cols = 16, PrefillQ8Rows = 2;

    /// <summary><c>y[T, M] = W[M, K] x[T, K]</c> through the Olala GEMV (Q8_0 or BF16 weights read in place, BF16 activations, F32 accumulation); <paramref name="f32Out"/> stores F32 logits.</summary>
    private void Gemv(Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int T, long xOff = 0, bool f32Out = false, bool f16Out = false)
    {
        if (f16Out && (f32Out || w.Qt != QuantizationType.Q8_0 || _act == Inkling2ActFormat.F32)) throw new NotSupportedException("The F16-output GEMV exists for Q8_0 weights and BF16 / F16 activations only (the DSpark drafter's logits arm).");
        string kn = "olala_gemv_" + Wt(w) + (f16Out ? "_f16out" : "");
        string f16k = f16Out ? "h" : "";
        bool q8Tile = T > 1 && w.Qt == QuantizationType.Q8_0;
        int nc = T == 1 ? 1 : q8Tile ? PrefillQ8Cols : 8;
        if ((xOff & 7) != 0 || (w.In & 7) != 0) throw new InvalidOperationException($"inkling2 gemv needs xOff and K to be multiples of 8 (xOff {xOff}, K {w.In}).");
        int rows = q8Tile ? PrefillQ8Rows : 1;
        var k = rows > 1
            ? Kernel($"gemv|{nc}|{(f32Out ? 1 : 0)}|{Wt(w)}{f16k}|r{rows}", kn, 5, 4, true, (uint)nc, 0u, f32Out ? 1u : 0u, (uint)rows)
            : Kernel($"gemv|{nc}|{(f32Out ? 1 : 0)}|{Wt(w)}{f16k}", kn, 5, 4, true, (uint)nc, 0u, f32Out ? 1u : 0u);
        uint M = (uint)w.Out;
        uint groups = (M + (uint)rows - 1) / (uint)rows;
        uint gx = Math.Min(groups, 32768u), gy = (groups + 32767u) / 32768u, gz = (uint)((T + nc - 1) / nc);
        var yAct = f32Out ? _dummy : y;
        var yf = f32Out ? y : _dummy;
        Run(k, (1u << 2) | (1u << 4), [M, (uint)w.In, (uint)T, (uint)xOff], gx, gy, gz, w.Buf, x, yAct, _dummy, yf);
    }

    private void Rms(VulkanDevice.Buffer x, long inOff, VulkanDevice.Buffer? gamma, VulkanDevice.Buffer y, long outOff, int T, float eps)
    {
        var k = Kernel("rms", "inkling2_rmsnorm", 3, 5);
        Run(k, 1u << 2, [(uint)_H, (uint)inOff, (uint)outOff, gamma is null ? 0u : 1u, F(eps)], (uint)T, 1, 1, x, gamma ?? _dummy, y);
    }

    /// <summary>Depth mix of <paramref name="cur"/> (row 0 at <paramref name="curOff"/>) against the stored block stack: output <c>[nq][T][H]</c> in <paramref name="dst"/>.</summary>
    private void Mix(IReadOnlyList<int> stack, VulkanDevice.Buffer cur, long curOff, VulkanDevice.Buffer query, bool queryBf16, int nq, int T, VulkanDevice.Buffer dst)
    {
        if (stack.Count + 1 > 6) throw new NotSupportedException($"inkling2 Vulkan depth mix supports up to 5 stored blocks, got {stack.Count}.");
        var k = Kernel("mix|" + (queryBf16 ? 1 : 0), "inkling2_mix", 4, 13, true, queryBf16 ? 1u : 0u);
        var pc = new uint[13];
        pc[0] = (uint)_H; pc[1] = (uint)T; pc[2] = (uint)nq; pc[3] = (uint)stack.Count; pc[4] = (uint)((long)_chunk * _H); pc[5] = (uint)curOff; pc[6] = F(1e-6f);
        for (int i = 0; i < stack.Count; i++) pc[7 + i] = (uint)stack[i];
        Run(k, 1u << 3, pc, (uint)T, 1, 1, _blk, cur, query, dst);
        Sim(ReferenceEquals(dst, _msg) ? "ctrl" : "mix", dst, (long)(ReferenceEquals(dst, _msg) ? 4 : nq) * T * _H);
    }

    /// <summary>The loop controller <paramref name="ctrl"/> on <paramref name="cur"/>, followed by the gain-ed RMS norm: <paramref name="dst"/> = norm((cur - tanh(forget) cur) + tanh(gain) msg).</summary>
    private void Control(VulkanDevice.Buffer cur, long curOff, LoopW loop, int ctrl, VulkanDevice.Buffer gamma, VulkanDevice.Buffer dst, int T, int slotIx, int ip)
    {
        long msgOff = (long)ctrl * T * _H;
        var kin = Kernel("ctrlin", "inkling2_ctrl_in", 3, 4);
        Run(kin, 1u << 2, [(uint)_H, (uint)curOff, (uint)msgOff, F(1e-6f)], (uint)T, 1, 1, cur, _msg, _gateIn);
        Gemv(loop.Down[ctrl], _gateIn, _g64, T);
        LoraDense(slotIx, ip, Inkling2Lora.ControllerSite(ctrl, 0), _gateIn, _g64, T, 2 * _H, loop.Down[ctrl].Out);
        Gemv(loop.Gain[ctrl], _g64, _gainPre, T);
        Gemv(loop.Forget[ctrl], _g64, _forgetPre, T);
        LoraDense(slotIx, ip, Inkling2Lora.ControllerSite(ctrl, 1), _g64, _gainPre, T, loop.Gain[ctrl].In, _H);
        LoraDense(slotIx, ip, Inkling2Lora.ControllerSite(ctrl, 2), _g64, _forgetPre, T, loop.Forget[ctrl].In, _H);
        Sim("ctrl", _gateIn, (long)T * 2 * _H); Sim("ctrl", _g64, (long)T * loop.Down[ctrl].Out); Sim("ctrl", _gainPre, (long)T * loop.Gain[ctrl].Out); Sim("ctrl", _forgetPre, (long)T * loop.Forget[ctrl].Out);
        var kout = Kernel("ctrlout", "inkling2_ctrl_out", 6, 4);
        Run(kout, 1u << 5, [(uint)_H, (uint)curOff, (uint)msgOff, F(_eps)], (uint)T, 1, 1, cur, _msg, _gainPre, _forgetPre, gamma, dst);
    }

    // snapOff >= 0: also record the verify window (old state + the T inputs, in the conv-state format) at that element offset of the snapshot buffer (row snapshots, #2046). The snapshot
    // buffer is bound as a read (not tracked as a write): every conv writes its own disjoint region and nothing reads it inside the forward.
    private void Conv(VulkanDevice.Buffer x, VulkanDevice.Buffer w, VulkanDevice.Buffer? dyn, VulkanDevice.Buffer state, VulkanDevice.Buffer? add, VulkanDevice.Buffer y, int channels, int T, long snapOff = -1)
    {
        bool snap = snapOff >= 0;
        var k = Kernel($"conv|{(dyn is null ? 0 : 1)}|{(add is null ? 0 : 1)}|{(snap ? 1 : 0)}|{(_opt.UsesF16ConvState ? 1 : 0)}", "inkling2_conv", 7, 6, true, dyn is null ? 0u : 1u, add is null ? 0u : 1u, snap ? 1u : 0u, _opt.UsesF16ConvState ? 1u : 0u);
        Run(k, (1u << 3) | (1u << 5), [(uint)channels, (uint)T, (uint)_nkv, 0u, 0u, snap ? (uint)snapOff : 0u], (uint)((channels + 63) / 64), 1, 1,
            x, w, dyn ?? _dummy, state, add ?? _dummy, y, snap ? _snapBuf! : _dummy);
    }

    // ───────────────────────────── trace / flush ─────────────────────────────

    private void Flush()
    {
        _submit.SubmitAndWait();
        _pendingW.Clear(); _pendingR.Clear();
        _submit.Begin();
        _cmd = _submit.CommandBuffer;
        _visitsInSubmit = 0;   // an untimed (trace) flush: the visits it held are not fed to the split policy
        _submitsInChunk++;
    }

    // ───────────────────────────── submission split (#2541) ─────────────────────────────

    private VulkanInkling2SubmitSplit _split;
    private int _visitsInSubmit, _visitQuota, _submitsInChunk;

    /// <summary>The submission-split policy (#2541). Settable so a test can compare split against unsplit on one model instance.</summary>
    internal VulkanInkling2SubmitSplit SubmitSplit { get => _split; set => _split = value; }

    /// <summary>Test seam (#2541): LM-head rows per submission, overriding the policy (0 = the policy decides).</summary>
    internal int HeadRowsPerSubmissionForTest { get; set; }

    /// <summary>Submissions the last chunk took (diagnostics and tests, #2541).</summary>
    internal int LastChunkSubmissions { get; private set; }

    /// <summary>Submits the open command buffer, feeds its wall time to the split policy and, unless <paramref name="reopen"/> is false, opens the next one.</summary>
    private void SubmitTimed(int rows, double headGflops, bool reopen)
    {
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        _submit.SubmitAndWait();
        _split.Observe(_visitsInSubmit, rows, headGflops, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
        _pendingW.Clear(); _pendingR.Clear();
        _visitsInSubmit = 0;
        _submitsInChunk++;
        if (!reopen) return;
        _submit.Begin();
        _cmd = _submit.CommandBuffer;
    }

    /// <summary>After each recorded layer visit: submits when the open command buffer holds the policy's quota of visits. Only the submission boundary moves; the dispatch sequence is unchanged.</summary>
    private void AfterLayerVisit(int rows)
    {
        if (++_visitsInSubmit < _visitQuota) return;
        SubmitTimed(rows, 0, reopen: true);
        _visitQuota = _split.VisitsPerSubmission(rows);   // re-read: the rate was just refitted
    }

    private float[] DownloadAct(VulkanDevice.Buffer b, long count, long elemOffset = 0)
    {
        var res = new float[count];
        long total = elemOffset + count;
        if (ActBytes == 4)
        {
            var all = new float[total];
            _device.Download(b, all);
            Array.Copy(all, elemOffset, res, 0, count);
            return res;
        }
        var raw = new float[(total + 1) / 2];
        _device.Download(b, raw);
        var u = MemoryMarshal.Cast<float, ushort>(raw.AsSpan());
        if (_act == Inkling2ActFormat.F16)
            for (long i = 0; i < count; i++) res[i] = (float)BitConverter.UInt16BitsToHalf(u[(int)(elemOffset + i)]);
        else
            for (long i = 0; i < count; i++) res[i] = BitConverter.UInt32BitsToSingle((uint)u[(int)(elemOffset + i)] << 16);
        return res;
    }

    private void TraceBuf(string name, VulkanDevice.Buffer b, int rows, int cols, long elemOffset = 0)
    {
        if (Trace is null) return;
        Flush();
        Trace(name, DownloadAct(b, (long)rows * cols, elemOffset), rows, cols);
    }

    // ───────────────────────────── forward ─────────────────────────────

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardCore(tokenIds, positions, deviceId, lastTokenLogitsOnly);

    /// <summary>Builds the Vulkan ViT encoder (#2062 part B) on this model's device; <c>DOTLLM_VISION_DEVICE=cpu</c> is handled by the callers.</summary>
    public IImageEncoder CreateImageEncoder(string mmprojPath, ImageOverLimit overLimit)
        => VulkanInkling2VisionEncoder.Load(_device, mmprojPath, _spvDir, overLimit);

    /// <summary>
    /// Forward with image embeddings (issue #2062): the F16 rows of every <see cref="ImageSpan"/> replace the token embeddings at the positions they cover and
    /// bypass <c>token_embd_norm</c> (the <c>inkling2_embed_rows</c> kernel rounds them once to the BF16 activation type, after the token-embedding kernel has run);
    /// the token ids there are ignored. Spans are in absolute sequence positions, so a chunked prefill passes the same list for every chunk. The model owns its sequence
    /// state, so <paramref name="kvCache"/> is only the engine's handle and is not read. There is no LoRA or MTP/DSpark state: the callers refuse an adapter with images
    /// and the engine does not draft for an image request.
    /// </summary>
    public ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images, IKvCache? kvCache, bool lastTokenLogitsOnly)
    {
        ArgumentNullException.ThrowIfNull(images);
        for (int i = 0; i < images.Count; i++)
            if (images[i].Embeddings.Dimension != _H)
                throw new ArgumentException($"image embeddings are {images[i].Embeddings.Dimension}-wide, the model hidden size is {_H}.", nameof(images));
        return ForwardCore(tokenIds, positions, deviceId, lastTokenLogitsOnly, images);
    }

    private ITensor ForwardCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, bool lastOnly, IReadOnlyList<ImageSpan>? images = null,
                              VulkanInkling2DSparkState? ds = null, bool recordRows = false, DotLLM.Core.Lora.ILoraAdapter? adapter = null)
    {
        int T = tokenIds.Length;
        if (T == 0 || T != positions.Length) throw new ArgumentException("tokenIds and positions must have equal, non-zero length.");
        if (adapter is not null) RequireAdapterAcceptable(adapter);   // whole-adapter admission before any state change
        // A restart first: it clears a restore left pending by an aborted round, so one failed request cannot wedge every later one.
        if (positions[0] == 0 && (_length != 0 || _rollbackPending)) { ResetSequenceState(); ds?.Rollback(0); }
        if (_rollbackPending)
            throw new InvalidOperationException("inkling2: the KV cache was rolled back into a recorded verify but RestoreRecurrentStateToRow was not called; the conv state is ahead of the committed text.");
        _recRows = 0;   // a recorded verify is valid only until the next forward
        for (int i = 0; i < T; i++)
            if (positions[i] != _length + i)
                throw new ArgumentException($"inkling2 keeps its own sequence state: positions[{i}] = {positions[i]} but the state is at {_length + i}.");
        if (!LoraNoOwnershipGuard) DotLLM.Core.Lora.LoraOwnership.Bind(_stateOwner, DotLLM.Core.Lora.LoraOwnership.LiveOrNull(adapter), continuing: positions[0] > 0, hasHistory: _length > 0, "Inkling 2 sequence state");
        _seqAdapted = (positions[0] != 0 && _seqAdapted) || adapter is not null;   // see ForwardWithRecurrentSnapshots (#2143)
        if (_length + T > Config.MaxSequenceLength)
            throw new ArgumentOutOfRangeException(nameof(positions), $"Sequence would exceed the context length {Config.MaxSequenceLength}.");
        for (int i = 0; i < T; i++)
            if ((uint)tokenIds[i] >= (uint)_vocab)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token ID {tokenIds[i]} at position {i} is out of range [0, {_vocab}).");
        foreach (var s in _slots)
            if (!s.Local && _length + T > s.Capacity) Reserve(s, (int)Math.Min(Config.MaxSequenceLength, Math.Max(_length + T, (long)s.Capacity * 2)));

        int rows = lastOnly ? 1 : T;
        var result = UnmanagedTensor.Allocate(new TensorShape(rows, _vocab), DType.Float32, deviceId);
        var dst = new Span<float>((void*)result.DataPointer, rows * _vocab);
        _tapState = ds is { Unusable: false } ? ds : null;
        if (_tapState is not null && !_tapState.PrepareFor(_length, T)) _tapState = null;
        if (recordRows) PrepareSnapshots(T);
        _recordSnap = recordRows;
        try
        {
            if (adapter is not null) BeginLora(adapter);
            for (int c0 = 0; c0 < T; c0 += _chunk)
            {
                int Tc = Math.Min(_chunk, T - c0);
                bool lastChunk = c0 + Tc == T;
                int wantRows = lastOnly ? (lastChunk ? 1 : 0) : Tc;
                RunChunk(tokenIds.Slice(c0, Tc), _length + c0, wantRows, lastOnly, dst.Slice(lastOnly ? 0 : c0 * _vocab, wantRows * _vocab), images);
            }
        }
        catch { result.Dispose(); throw; }
        finally { _tapState = null; _recordSnap = false; _lora = null; _msCur = null; }
        if (recordRows) { _recPos0 = _length; _recRows = T; _recR = T; }
        _length += T;
        return result;
    }

    /// <summary>
    /// Gathers the F16 rows of the image positions inside <c>[basePos, basePos + Tc)</c> into a compact host staging buffer and uploads it with the per-token
    /// selector (0xFFFFFFFF = token row). Returns false when no position of the chunk is an image position (the chunk then runs the unchanged text path).
    /// </summary>
    private bool StageImageRows(IReadOnlyList<ImageSpan> images, int basePos, int Tc)
    {
        int H = _H;
        _imgSelHost ??= new uint[_chunk];
        _imgRowsHost ??= new ushort[(long)_chunk * H];   // reused host staging (the encoder's F16 payload is copied, never widened)
        int n = 0;
        for (int t = 0; t < Tc; t++)
        {
            _imgSelHost[t] = 0xFFFFFFFFu;
            int pos = basePos + t;
            for (int i = 0; i < images.Count; i++)
            {
                var sp = images[i];
                if (pos < sp.Start || pos >= sp.End) continue;
                MemoryMarshal.Cast<Half, ushort>(sp.Embeddings.Rows.Slice((pos - sp.Start) * H, H)).CopyTo(_imgRowsHost.AsSpan(n * H, H));
                _imgSelHost[t] = (uint)n++;
                break;
            }
        }
        if (n == 0) return false;
        if (_imgRows is null)
        {
            _imgRows = Own(_device.Allocate((long)_chunk * H * 2));
            _imgSel = Own(_device.Allocate(Math.Max(16, (long)_chunk * 4)));
            _deviceBytes += _imgRows.Size + _imgSel.Size;
        }
        _device.Upload(MemoryMarshal.AsBytes(_imgRowsHost.AsSpan(0, n * H)), _imgRows);
        _device.Upload(MemoryMarshal.AsBytes(_imgSelHost.AsSpan(0, Tc)), _imgSel!);
        return true;
    }

    /// <summary>
    /// Test seam for a REAL F16 overflow (#2075): multiplies the token-embedding gain (<c>token_embd_norm.weight</c>, F32) by <paramref name="scale"/>, so every embedding row, hence the residual stream, is scaled
    /// and an F16 store overflows to infinity inside the forward (no logits are poisoned by hand). Irreversible for this model instance.
    /// </summary>
    internal void ScaleEmbeddingGainForTest(float scale)
    {
        var d = _gguf!.TensorsByName[Inkling2Tensors.TokenEmbdNorm];
        var g = new float[_H];
        new ReadOnlySpan<float>((void*)_gguf.TensorDataPointer(d), _H).CopyTo(g);
        for (int i = 0; i < g.Length; i++) g[i] *= scale;
        _device.Upload(g, _tokEmbNorm);
    }

    /// <summary>Test seam: runs on the downloaded logits of an F16 chunk just before the finite check (poisons them to prove the guard fires).</summary>
    internal Action<Span<float>>? BeforeFiniteCheck { get; set; }

    /// <summary>
    /// Runtime guard of the F16 activation default (#2075): the downloaded logits must be finite. An F16 store that overflowed (|x| &gt; 65,504 becomes infinity; the largest activation measured is 453) turns the
    /// hidden state into NaN within the chunk, and the K/V, conv state and attention carry it to every later chunk, so the logits of the last chunk of a prefill and of every decode step expose it. The model
    /// owns recurrent state that a failed chunk has already advanced, so it cannot re-run the chunk in BF16: it fails loudly instead. Cost: one vectorised pass over the logits that were just downloaded
    /// (200,058 floats per row; measured in <c>Inkling2F16GateTests</c>).
    /// </summary>
    private void CheckLogitsFinite(Span<float> logits)
    {
        BeforeFiniteCheck?.Invoke(logits);
        if (!float.IsFinite(System.Numerics.Tensors.TensorPrimitives.SumOfMagnitudes((ReadOnlySpan<float>)logits)))
            throw new InvalidOperationException("inkling2 Vulkan: non-finite logits with F16 activation storage (an F16 store overflowed past 65,504, or NaN). The sequence state is no longer valid; " +
                                                "rerun with DOTLLM_INKLING2_ACT=bf16 (full F32 exponent range) and report the prompt.");
    }

    private VulkanDevice.Buffer PickOther(VulkanDevice.Buffer cur) => ReferenceEquals(cur, _x0) ? _x1 : _x0;

    private void RunChunk(ReadOnlySpan<int> ids, int basePos, int logitRows, bool lastOnly, Span<float> logitsDst, IReadOnlyList<ImageSpan>? images = null)
    {
        int Tc = ids.Length, H = _H;
        _device.Upload(MemoryMarshal.AsBytes(ids), _ids);
        bool hasImageRows = images is { Count: > 0 } && StageImageRows(images, basePos, Tc);
        UseActivationFormat(_opt.F32ImageChunks && hasImageRows ? Inkling2ActFormat.F32 : _opt.BaseAct);
        // A drafter that is capturing taps must see its own format: refuse before the command buffer is opened, so the throw leaves nothing recorded (#2075 format guard).
        if (_tapState is not null && _dsd is { } drafter) RequireDrafterFormat(drafter, "target chunk");
        _submit.Begin();
        _cmd = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(_cmd);
        _pendingW.Clear(); _pendingR.Clear();
        _visitsInSubmit = 0; _submitsInChunk = 0;
        _visitQuota = _split.VisitsPerSubmission(Tc);

        if (!RecordEmbeddingWithLora(ids))   // #2333: the embed_tokens site joins the table rows inside the gather, before token_embd_norm
        {
            if (_n2m is { HasVocab: true }) RecordN2Embed(Tc, null, null, null, null, 0, 0, 0, 0, 0);
            else
            {
            var embK = Kernel("emb", "inkling2_embed", 4, 3);
            Run(embK, 1u << 3, [(uint)H, (uint)_vocab, F(_eps)], (uint)Tc, 1, 1, _embedMat.Buf, _ids, _tokEmbNorm, _x0);
            }
        }
        if (hasImageRows)
        {
            var rowsK = Kernel("embrows", "inkling2_embed_rows", 3, 1);
            Run(rowsK, 1u << 2, [(uint)H], (uint)Tc, 1, 1, _imgRows!, _imgSel!, _x0);
        }
        Sim("embed", _x0, (long)Tc * H);
        TraceBuf("embed", _x0, Tc, H);

        var stack = new List<int>();
        int nextSlot = 0;
        int start = _c.LoopStart, end = _c.LoopEnd, passes = _c.LoopPasses;
        int coreStart = passes > 1 ? start : _nPhys;
        var cur = _x0;
        int visit = 0;

        for (int il = 0; il < coreStart; il++)
        {
            TapVisit(TargetMutant == DSparkTargetMutant.TapEarlyPrelude ? visit + 1 : TargetMutant == DSparkTargetMutant.TapLate ? visit - 1 : visit, cur, Tc); visit++;
            // The last prelude layer's output is the start state of every pass: keep it in its own buffer.
            var outBuf = passes > 1 && il == coreStart - 1 ? _pre : PickOther(cur);
            RecordLayer(il, il, cur, outBuf, null, Tc, basePos, stack, ref nextSlot);
            cur = outBuf;
            AfterLayerVisit(Tc);
            TraceBuf($"pre.l{il}", cur, Tc, H);
        }

        if (passes > 1)
        {
            var prelude = cur;
            int preludeBlocks = stack.Count;
            int core = end - start;
            var bank = new List<int>();
            VulkanDevice.Buffer? bankOut = null;
            for (int pass = 0; pass < passes; pass++)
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
                    if (pass > 0)
                    {
                        loop = _layers[ip].Loop!;
                        Mix(bank, bankOut!, 0, loop.MsgQuery, queryBf16: true, 4, Tc, _msg);
                    }
                    TapVisit(TargetMutant == DSparkTargetMutant.TapBySlot ? slot : TargetMutant == DSparkTargetMutant.TapLate ? visit - 1 : visit, cur, Tc); visit++;
                    // The output of the last core layer of a pass (except the final pass) is the next pass's bank state: its own buffer.
                    VulkanDevice.Buffer outBuf = ip == end - 1 && pass < passes - 1 ? (pass == 0 ? _bank0 : _bank1) : PickOther(cur);
                    if (ReferenceEquals(outBuf, cur)) outBuf = PickOther(cur);
                    RecordLayer(slot, ip, cur, outBuf, pass > 0 ? loop : null, Tc, basePos, stack, ref nextSlot);
                    cur = outBuf;
                    AfterLayerVisit(Tc);
                    TraceBuf($"pass{pass}.l{ip}", cur, Tc, H);
                }
            }
            // bankOut for pass p+1 is the buffer pass p ended in; bank0 / bank1 alternate so the previous pass's bank survives its successor's layers.
            for (int il = end; il < _nPhys; il++)
            {
                TapVisit(TargetMutant == DSparkTargetMutant.TapLate ? visit - 1 : visit, cur, Tc); visit++;
                var outBuf = PickOther(cur);
                RecordLayer(il, il, cur, outBuf, null, Tc, basePos, stack, ref nextSlot);
                cur = outBuf;
                AfterLayerVisit(Tc);
                TraceBuf($"post.l{il}", cur, Tc, H);
            }
        }

        // Output: depth mix with output_res_query, gain-ed RMS norm, LM head (unpadded rows only), final logit softcap.
        Mix(stack, cur, 0, _outputResQuery, queryBf16: false, 1, Tc, _mixed2);
        Rms(_mixed2, 0, _outputNorm, _n0, 0, Tc, _eps);
        Sim("norm", _n0, (long)Tc * H);
        TraceBuf("result_norm", _n0, Tc, H);
        if (_tapState is { } tapSt)
        {
            TapVisit(visit, TargetMutant == DSparkTargetMutant.TapPreNorm ? cur : _n0, Tc);   // the last visit id: the final normed output of every row
            RecordInject(tapSt, Tc, basePos);
        }

        if (logitRows <= 0)
        {
            SubmitTimed(Tc, 0, reopen: false);
            LastChunkSubmissions = _submitsInChunk;
            return;
        }

        long need = (long)logitRows * _vocab * 4;
        if (_logits is null || _logitsBytes < need)
        {
            _logits?.Dispose();
            _logits = _device.AllocateHostReadback(need); _logitsBytes = need;   // #2523: host-read every token, so HOST_CACHED (the plain type is write-combined)
        }
        var logits = _logits;
        long xOff = lastOnly ? (long)(Tc - 1) * H : 0;

        // #2541: the all-row head is one dispatch per call, so a layer split cannot bound it. When it does not fit the budget it runs in row groups, one submission each; every group is the
        // same dispatch over its own rows (offset xOff, logits written from row 0 and downloaded to the group's slice), so the logits are the unsplit ones.
        double headPerRow = VulkanInkling2SubmitSplit.HeadGflopsPerRow(_vocab, H);
        if (_split.SubmitBeforeHead(_visitsInSubmit, Tc, logitRows, headPerRow)) SubmitTimed(Tc, 0, reopen: true);
        int group = HeadRowsPerSubmissionForTest > 0 ? HeadRowsPerSubmissionForTest : _split.HeadRowsPerSubmission(logitRows, headPerRow);
        for (int r0 = 0; r0 < logitRows;)
        {
            int n = VulkanInkling2SubmitSplit.HeadGroupRows(logitRows, r0, group);
            long xo = xOff + ((long)r0 * H);
            if (_n2m is { HasVocab: true }) RecordN2Head(logits, n, xo);
            else Gemv(_output, _n0, logits, n, xo, f32Out: true);
            RecordHeadLora(_n0, logits, n, xo);   // #2333: the lm_head site, onto the raw logits before the soft-cap
            float cap = _c.FinalLogitSoftcap;
            if (cap != 0f)
            {
                var sc = Kernel("softcap", "inkling2_softcap", 1, 2, false);
                uint cnt = (uint)(n * _vocab);
                Run(sc, 1u << 0, [cnt, F(cap)], (cnt + 255u) / 256u, 1, 1, logits);
            }
            bool more = r0 + n < logitRows;
            SubmitTimed(Tc, n * headPerRow, reopen: more);
            _device.Download(logits, logitsDst.Slice(r0 * _vocab, n * _vocab));
            r0 += n;
        }
        LastChunkSubmissions = _submitsInChunk;
        if (_act == Inkling2ActFormat.F16) CheckLogitsFinite(logitsDst);
        _pendingW.Clear(); _pendingR.Clear();
    }

    /// <summary>Test / A-B hook (#2523): frees the logits readback buffer so the next forward allocates it again (under the current <see cref="VulkanDevice.TestForceUncachedReadback"/>).</summary>
    internal void DropLogitsBufferForTest() { _logits?.Dispose(); _logits = null; _logitsBytes = 0; }

    /// <summary>
    /// One layer visit (llama.cpp <c>graph::build_layer</c>; CPU: <c>ForwardLayer</c>): <paramref name="cur"/> in, <paramref name="outBuf"/> out. The block stack and
    /// <paramref name="nextSlot"/> follow the CPU's: a layer that starts an attention-residual block pushes the RMS-normalised copy of its input.
    /// </summary>
    private void RecordLayer(int slotIx, int ip, VulkanDevice.Buffer cur, VulkanDevice.Buffer outBuf, LoopW? loop, int T, int pos0, List<int> stack, ref int nextSlot)
    {
        var lw = _layers[ip];
        var ss = _slots[slotIx];
        int H = _H;
        bool hasMsg = loop is not null;
        long plane = (long)T * H;

        // Attention inputs: layer 0 reads the embedding; later layers mix the earlier blocks with cur (one query for local layers, Q / K / V for global ones).
        VulkanDevice.Buffer in0 = cur, in1 = cur, in2 = cur;
        long off0 = 0, off1 = 0, off2 = 0;
        if (ip > 0)
        {
            int nq = lw.Local ? 1 : 3;
            Mix(stack, cur, 0, lw.AttnResQuery!, queryBf16: false, nq, T, _mixed);
            in0 = in1 = in2 = _mixed;
            off0 = 0; off1 = lw.Local ? 0 : plane; off2 = lw.Local ? 0 : 2 * plane;
        }
        VulkanDevice.Buffer n0, n1, n2;
        if (!hasMsg)
        {
            if (lw.Local) { Rms(in0, off0, lw.AttnNorm, _n0, 0, T, _eps); n0 = n1 = n2 = _n0; }
            else
            {
                Rms(in0, off0, lw.QInpNorm, _n0, 0, T, _eps); Rms(in1, off1, lw.KInpNorm, _n1, 0, T, _eps); Rms(in2, off2, lw.VInpNorm, _n2, 0, T, _eps);
                n0 = _n0; n1 = _n1; n2 = _n2;
            }
        }
        else
        {
            Control(in0, off0, loop!, 0, lw.Local ? lw.AttnNorm! : lw.QInpNorm!, _n0, T, slotIx, ip);
            Control(in1, off1, loop!, 1, lw.Local ? lw.AttnNorm! : lw.KInpNorm!, _n1, T, slotIx, ip);
            Control(in2, off2, loop!, 2, lw.Local ? lw.AttnNorm! : lw.VInpNorm!, _n2, T, slotIx, ip);
            n0 = _n0; n1 = _n1; n2 = _n2;
        }

        Sim("norm", _n0, plane); Sim("norm", _n1, plane); Sim("norm", _n2, plane);
        // ── self-attention ──
        VulkanDevice.Buffer r0 = n0, r1 = n1, r2 = n2;   // r51-rotated copies of the attention inputs (Neutrino-2 nf projections)
        if (lw.RotAttn is { } rotA)
        {
            N2Rotate(rotA, n0, 0, _r0, 0, T); r0 = _r0;
            if (ReferenceEquals(n1, n0)) r1 = r0; else { N2Rotate(rotA, n1, 0, _r1, 0, T); r1 = _r1; }
            if (ReferenceEquals(n2, n0)) r2 = r0; else { N2Rotate(rotA, n2, 0, _r2, 0, T); r2 = _r2; }
        }
        void G(Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer xr, VulkanDevice.Buffer y) { if (w.Nf is not null) N2NfGemv(w, x, xr, y, T, 0); else Gemv(w, x, y, T); }
        G(lw.Wq, n0, r0, _q); G(lw.Wk, n1, r1, _kRaw); G(lw.Wv, n2, r2, _vRaw);
        G(lw.Rel, n0, r0, _rel); Gemv(lw.Sink, n0, _sink, T); G(lw.Gate, n0, r0, _gateB);
        if (!lw.Local) { Gemv(lw.KConvProj!, n1, _kDyn, T); Gemv(lw.VConvProj!, n2, _vDyn, T); }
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
        Sim("qrg", _q, (long)T * _qW); Sim("qrg", _rel, (long)T * _nh * _relLen); Sim("qrg", _sink, (long)T * _nh); Sim("qrg", _gateB, (long)T * _qW); Sim("convin", _kRaw, (long)T * _kvW); Sim("convin", _vRaw, (long)T * _kvW);
        if (!lw.Local) { Sim("convin", _kDyn, (long)T * _c.ConvKernel * _nkv); Sim("convin", _vDyn, (long)T * _c.ConvKernel * _nkv); }
        Conv(_kRaw, lw.KConv, lw.Local ? null : _kDyn, ss.KConv, null, _kc, _kvW, T, SnapOffset(slotIx, 0));
        Conv(_vRaw, lw.VConv, lw.Local ? null : _vDyn, ss.VConv, null, _vc, _kvW, T, SnapOffset(slotIx, 1));

        Sim("kvc", _kc, (long)T * _kvW); Sim("kvc", _vc, (long)T * _kvW);
        bool kvq8 = _opt.Kv == Inkling2KvFormat.Q8_0;
        uint ringCap = lw.Local ? (uint)_ringCap : 0u;
        var prep = Kernel($"qkprep|{(kvq8 ? 1 : 0)}", "inkling2_qkprep", 8, 12, true, kvq8 ? 1u : 0u);
        Run(prep, (1u << 0) | (1u << 1) | (1u << 6) | (1u << 7),
            [(uint)T, (uint)pos0, ringCap, lw.Local ? 0u : 1u, F(_c.QkClip), F(_c.RelativeClip), F(_eps), F(_c.LogScaleFloor), F(_c.LogScaleAlpha), (uint)_nh, (uint)_nkv, (uint)_relLen],
            (uint)(_nh + 2 * _nkv + _nh), (uint)T, 1, _q, _rel, _kc, _vc, lw.QClip, lw.RelClip, ss.K!, ss.V!);

        Sim("qrg", _q, (long)T * _qW); Sim("qrg", _rel, (long)T * _nh * _relLen);
        var attn = Kernel($"attn|{(kvq8 ? 1 : 0)}", "inkling2_attn", 8, 8, true, kvq8 ? 1u : 0u);
        Run(attn, 1u << 7, [(uint)T, (uint)pos0, (uint)_nh, (uint)_nkv, lw.Local ? 1u : 0u, (uint)_c.SlidingWindow, ringCap, (uint)lw.Extent],
            (uint)_nkv, (uint)T, 1, _q, _rel, _sink, _gateB, ss.K!, ss.V!, lw.RelBias, _attn);
        Sim("attn", _attn, (long)T * _qW);
        if (lw.Wo.Nf is not null) { N2Rotate(lw.RotO!, _attn, 0, _attnRot, 0, T); N2NfGemv(lw.Wo, _attn, _attnRot, _attnOut, T, 0); }
        else Gemv(lw.Wo, _attn, _attnOut, T);
        LoraDense(slotIx, ip, "o_proj", _attn, _attnOut, T, _qW, H);
        Sim("attnout", _attnOut, plane);

        // The first layer of each block starts a new residual stream (its input joins the mixed blocks); the others add the residual (fused into the conv).
        if (ip % _c.AttnResBlockSize == 0)
        {
            Conv(_attnOut, lw.PostConv, null, ss.AttnConv, null, _ffnInp, H, T, SnapOffset(slotIx, 2));
            int slotId = nextSlot++;
            Rms(cur, 0, null, _blk, (long)slotId * _chunk * H, T, 1e-6f);
            Sim("blk", _blk, plane, (long)slotId * _chunk * H);
            stack.Add(slotId);
        }
        else
        {
            Conv(_attnOut, lw.PostConv, null, ss.AttnConv, cur, _ffnInp, H, T, SnapOffset(slotIx, 2));
        }

        Sim("resid", _ffnInp, plane);
        // ── MoE ──
        Mix(stack, _ffnInp, 0, lw.FfnResQuery, queryBf16: false, 1, T, _mixed2);
        if (hasMsg) Control(_mixed2, 0, loop!, 3, lw.FfnNorm, _mn, T, slotIx, ip);
        else Rms(_mixed2, 0, lw.FfnNorm, _mn, 0, T, _eps);

        Sim("moein", _mn, plane);
        bool loraRouter = _lora is not null && LoraDenseSite(slotIx, ip, Inkling2Lora.Router, out _, out _);
        if (loraRouter)
        {
            var (rDelta, _, _) = LoraDeltaScratch();
            LoraDense(slotIx, ip, Inkling2Lora.Router, _mn, rDelta, T, H, _experts, mode: 1);   // overwrite: the router-logit delta [T, E]
            var routeL = lw.RouterQ8 ? Kernel("routeloraq8", "inkling2_route_lora_q8g64", 7, 6) : Kernel("routelora", "inkling2_route_lora", 7, 6);
            var (rgMode, rgOff, rgBuf) = DoraRouterG(slotIx, ip);
            Run(routeL, (1u << 3) | (1u << 4), [(uint)H, (uint)_experts, (uint)_topk, F(_c.ExpertWeightsScale), rgMode, rgOff], (uint)T, 1, 1, lw.Router, _mn, lw.ExpBias, _sel, _selW, rDelta, rgBuf);
        }
        else
        {
            var route = lw.RouterQ8 ? Kernel("routeq8", "inkling2_route_q8g64", 5, 4) : Kernel("route", "olala_moe_route", 5, 4);
            Run(route, (1u << 3) | (1u << 4), [(uint)H, (uint)_experts, (uint)_topk, F(_c.ExpertWeightsScale)], (uint)T, 1, 1, lw.Router, _mn, lw.ExpBias, _sel, _selW);
        }
        if (ForcedRoute is { } forceRoute && forceRoute(slotIx, T) is { } forced)
        {
            if (_act != Inkling2ActFormat.F32) throw new NotSupportedException("ForcedRoute is a test seam for the F32-activation arm.");
            if (forced.Sel.Length != T * _topk || forced.Weights.Length != T * _topk) throw new ArgumentException("ForcedRoute: Sel and Weights must hold T * topk entries.");
            Flush();
            _device.Upload(MemoryMarshal.AsBytes(forced.Sel.AsSpan()), _sel);
            _device.Upload(forced.Weights, _selW);
            KernelSupport.HostToComputeBarrier(_cmd);
        }
        if (RouteTrace is { } routeTrace)
        {
            Flush();
            var raw = new float[T * _topk];
            _device.Download(_sel, raw);
            routeTrace(slotIx, MemoryMarshal.Cast<float, int>(raw.AsSpan()).ToArray());
        }

        if (lw.N2Exp is not null) RecordN2Moe(slotIx, ip, lw, T);
        else
        {
            string gt = lw.GateUpQt == QuantizationType.NVFP4 ? "nvfp4" : "q8_0", dt = lw.DownQt == QuantizationType.NVFP4 ? "nvfp4" : "q8_0";
            int P = T * _topk;
            bool lg = LoraExpertGroup(slotIx, ip, "gate_proj", out var gSlab, out int gTab), lu = LoraExpertGroup(slotIx, ip, "up_proj", out var uSlab, out int uTab);
            if (lg || lu)
            {
                // The per-(token, slot) gate / up deltas of the routed experts, [P, 2 * ff] (gate columns first): an unadapted half is zero-filled.
                var (_, guDelta, _) = LoraDeltaScratch();
                bool swap = LoraMut == LoraMutantVk.SwapGateUp;
                LoraExpert(lg ? gSlab : null, gTab, _mn, guDelta, P, H, _ff, _topk, 2 * _ff, swap ? _ff : 0);
                LoraExpert(lu ? uSlab : null, uTab, _mn, guDelta, P, H, _ff, _topk, 2 * _ff, swap ? 0 : _ff);
                uint guMut = LoraMut == LoraMutantVk.DeltaBeforeExpertScale ? 1u : 0u;   // test-only shader placement mutant (spec constant 1; 0 = the real kernel)
                var guG = DoraExpertG(lg ? gSlab : null, gTab, lu ? uSlab : null, uTab, P, _ff);
                var upL = Kernel($"moeuplora|{gt}|{(lw.GateUpScale is null ? 0 : 1)}|m{guMut}|d{(guG is null ? 0 : 1)}", "inkling2_moe_gate_up_lora_" + gt, 7, 5, true, lw.GateUpScale is null ? 0u : 1u, guMut, guG is null ? 0u : 1u);
                Run(upL, 1u << 2, [(uint)_ff, (uint)H, (uint)_topk, F(_c.SituBeta), F(_c.SituLinearBeta)], (uint)_ff, (uint)P, 1, lw.GateUp, _mn, _h, _sel, lw.GateUpScale ?? _dummy, guDelta, guG ?? _dummy);
            }
            else
            {
                var up = Kernel($"moeup|{gt}|{(lw.GateUpScale is null ? 0 : 1)}", "inkling2_moe_gate_up_" + gt, 5, 5, true, lw.GateUpScale is null ? 0u : 1u);
                Run(up, 1u << 2, [(uint)_ff, (uint)H, (uint)_topk, F(_c.SituBeta), F(_c.SituLinearBeta)], (uint)_ff, (uint)P, 1, lw.GateUp, _mn, _h, _sel, lw.GateUpScale ?? _dummy);
            }
            Sim("moein", _h, (long)T * _topk * _ff);
            if (LoraExpertGroup(slotIx, ip, "down_proj", out var dSlab, out int dTab))
            {
                var (_, _, dDelta) = LoraDeltaScratch();
                LoraExpert(dSlab, dTab, _h, dDelta, P, _ff, H, 1, H, 0);   // x = the SITU output of every (token, slot) row
                uint dnMut = LoraMut switch { LoraMutantVk.DeltaBeforeExpertScale => 1u, LoraMutantVk.DownDeltaAfterRoutingWeight => 2u, _ => 0u };
                var dnG = DoraExpertG(null, 0, dSlab, dTab, P, H, down: true);
                var downL = Kernel($"moedownlora|{dt}|{(lw.DownScale is null ? 0 : 1)}|m{dnMut}|d{(dnG is null ? 0 : 1)}", "inkling2_moe_down_lora_" + dt, 8, 3, true, lw.DownScale is null ? 0u : 1u, dnMut, dnG is null ? 0u : 1u);
                Run(downL, 1u << 2, [(uint)H, (uint)_ff, (uint)_topk], (uint)H, (uint)T, 1, lw.Down, _h, _moe, _sel, _selW, lw.DownScale ?? _dummy, dDelta, dnG ?? _dummy);
            }
            else
            {
                var down = Kernel($"moedown|{dt}|{(lw.DownScale is null ? 0 : 1)}", "inkling2_moe_down_" + dt, 6, 3, true, lw.DownScale is null ? 0u : 1u);
                Run(down, 1u << 2, [(uint)H, (uint)_ff, (uint)_topk], (uint)H, (uint)T, 1, lw.Down, _h, _moe, _sel, _selW, lw.DownScale ?? _dummy);
            }

        }

        Sim("moeout", _moe, plane);
        Conv(_moe, lw.FfnPostConv, null, ss.FfnConv, _ffnInp, outBuf, H, T, SnapOffset(slotIx, 3));
        Sim("resid", outBuf, plane);
    }

    // ───────────────────────────── lifetime ─────────────────────────────

    /// <summary>Engine-facing KV-cache handle. The model owns its sequence state (KV + conv state), like the CPU model, so the handle only reports the sequence length.</summary>
    /// <param name="maxLength">Requested capacity (informational).</param>
    public IKvCache CreateKvCacheHandle(int maxLength) => new Inkling2KvHandle(this, Math.Min(maxLength, Config.MaxSequenceLength));

    private sealed class Inkling2KvHandle(VulkanInkling2TransformerModel model, int max) : IKvCache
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
            // A speculative verify rolls the KV back to the committed end BEFORE it restores the recurrent state (MtpSpeculativeDecoder): allowed only inside the rows of
            // the last ForwardWithRecurrentSnapshots, and the next forward then refuses until RestoreRecurrentStateToRow has put the conv windows back.
            if (model._recRows > 0 && length > model._recPos0 && length < model._length && length <= model._recPos0 + model._recRows) { model._rollbackPending = true; return; }
            throw new NotSupportedException("inkling2 cannot roll its recurrent conv state back (no recorded verify covers that position).");
        }
        public bool CanRollbackAfterAppend(int minPos, int maxPos) => false;
        public bool SupportsAbortRollback => false;
        public void Dispose() { }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var k in _kernels.Values) k.Dispose();
        _kernels.Clear();
        _loraCached?.Dispose(); _doraHost?.Dispose(); _loraTmp?.Dispose(); _msCache?.Dispose(); _msDora?.Dispose(); _msTmp?.Dispose(); _msTokens?.Dispose();
        DisposeDSpark();
        _submit.Dispose();
        _logits?.Dispose();
        foreach (var b in _owned) b.Dispose();
        _owned.Clear();
        foreach (var s in _slots) { s.K?.Dispose(); s.V?.Dispose(); }
        foreach (var l in _layers) DisposeLayer(l);
        _embedMat.Buf.Dispose(); _output.Buf.Dispose(); DisposeN2();
        _ownedContainers?.Dispose(); _ownedContainers = null;
        _tokEmbNorm.Dispose(); _outputNorm.Dispose(); _outputResQuery.Dispose();
        GC.SuppressFinalize(this);
    }

    private static void DisposeLayer(Layer l)
    {
        foreach (var m in new[] { l.Wq, l.Wk, l.Wv, l.Wo, l.Gate, l.Rel, l.Sink, l.KConvProj, l.VConvProj }) m?.Buf.Dispose();
        foreach (var b in new[] { l.QClip, l.RelClip, l.RelBias, l.KConv, l.VConv, l.PostConv, l.FfnPostConv, l.FfnResQuery, l.FfnNorm, l.ExpBias, l.Router, l.AttnNorm, l.QInpNorm,
                                  l.KInpNorm, l.VInpNorm, l.AttnResQuery, l.GateUp, l.Down, l.GateUpScale, l.DownScale })
            b?.Dispose();
        if (l.Loop is { } lp)
        {
            lp.MsgQuery.Dispose();
            foreach (var m in lp.Down.Concat(lp.Gain).Concat(lp.Forget)) m.Buf.Dispose();
        }
    }
}
