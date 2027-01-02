using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan.Kernels;
using S = DotLLM.Core.Lora.NemoChonkLoraSites;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Vulkan;

/// <summary>Receives <c>(name, data, rows, cols)</c> activations from <see cref="VulkanNemoChonkTransformerModel"/>'s trace hook (tests / bisection).</summary>
internal delegate void NemoChonkVkTraceSink(string name, float[] data, int rows, int cols);

/// <summary>Activation storage of the nemochonk Vulkan forward (every kernel accumulates in F32 registers and rounds once on store).</summary>
public enum NemoChonkVkActivation
{
    /// <summary>IEEE F16 storage (the shipped default; see docs/PRECISION.md for the measured headroom).</summary>
    F16,
    /// <summary>BF16 storage (measurement arm).</summary>
    BF16,
    /// <summary>F32 storage: the REFERENCE control arm for tests and measurements only (precision rule 1 forbids it as a default).</summary>
    F32,
}

/// <summary>Test / measurement switches of the nemochonk Vulkan forward. The defaults are the shipped configuration.</summary>
/// <param name="Activation">Activation storage arm.</param>
/// <param name="MaxChunk">Tokens per submission (prefill chunk); bounds the activation scratch.</param>
/// <param name="AllowF32Weights">
/// TEST-ONLY: accept F32 dense matrices (projections, output head), read in place by the F32 GEMV. The Vulkan-vs-CPU-host parity file stores them F32
/// because the CPU host's Q8_0 GEMM rounds its activations to Q8_0, which would swamp an op-level comparison. Never set by the loader.
/// </param>
internal sealed record NemoChonkVulkanOptions(NemoChonkVkActivation Activation = NemoChonkVkActivation.F16, int MaxChunk = 512, bool AllowF32Weights = false);

/// <summary>How the nemochonk Vulkan split router stores its [T, E] logits between the scan and the selection dispatch (#2517).</summary>
internal enum NemoChonkSplitLogits
{
    /// <summary>
    /// F32 (4 B per expert per row), scanned by <c>nemochonk_route_logits</c> in the one-dispatch router's accumulation order: bit-identical to it. A stored F32 partial,
    /// the precision rule 1 exception James signed off on #2517 (2026-12-31) for this one store.
    /// </summary>
    F32,
    /// <summary>F32 from the ordinary F32-weight GEMV (another summation order, so not bit-identical). Measurement and the substitution control of the identity tests.</summary>
    F32Gemv,
    /// <summary>The activation type (F16 on the production arm, 2 B per expert per row) from the ordinary GEMV. Measurement: it moves the model's KL (#2529).</summary>
    Activation,
}

/// <summary>Deliberately wrong behaviour of the nemochonk Vulkan forward for the #2493 discriminating tests. Never set in production.</summary>
internal enum NemoChonkVkMutant
{
    /// <summary>Correct behaviour.</summary>
    None,
    /// <summary>SSM K/V/beta read head-major instead of step-major (scan).</summary>
    GdpHeadMajorUpdates,
    /// <summary>Decay before every Householder update (scan).</summary>
    GdpDecayEveryUpdate,
    /// <summary>Output read after the first update (scan).</summary>
    GdpReadAfterFirstUpdate,
    /// <summary>Output scaled by 1/sqrt(value dim) (scan).</summary>
    GdpScaleByValueDim,
    /// <summary>The indexer keeps half its keys (select kernel).</summary>
    IndexerTopKHalved,
    /// <summary>relu^2 without the soft clamp, in the dense / shared GEMV epilogue and in the routed up projection.</summary>
    NoReluClamp,
    /// <summary>The hyper-connection mix applied transposed.</summary>
    HcMixTransposed,
    /// <summary>The MoE routing read taken after the mixer writes.</summary>
    MoeReadAfterMixer,
    /// <summary>No <c>ffn_routed_norm</c> on the weighted expert sum.</summary>
    NoRoutedNorm,
    /// <summary>The indexer LayerNorms without their bias.</summary>
    IndexerNormNoBias,
    /// <summary>Dense attention everywhere (no indexer selection).</summary>
    IndexerOff,
    /// <summary>MXFP4 low/high nibble element mapping swapped (routed experts).</summary>
    Mxfp4NibbleSwap,
    /// <summary>MXFP4 E8M0 scale one exponent too high (routed experts).</summary>
    Mxfp4ScaleOffByOne,
    /// <summary>One-lane-per-block routed-expert kernels (#2517): the last block of every row dropped.</summary>
    Mxfp4DecDropLastBlock,
    /// <summary>One-lane-per-block routed down kernel (#2517): the routing weights replaced by 1.</summary>
    Mxfp4DecIgnoreSlotWeight,
    /// <summary>One-lane-per-block routed-expert kernels (#2517): every block read as if 4-byte aligned (no funnel shift).</summary>
    Mxfp4DecNoFunnel,
    /// <summary>One-lane-per-block routed down kernel (#2517), host side: the expert-id and routing-weight buffers bound in swapped order.</summary>
    Mxfp4DecSwapSelBindings,
    /// <summary><c>ffn_latent_down</c> fed from the post-mixer FFN read instead of the pre-mixer MoE read.</summary>
    LatentDownFromFfnRead,
    /// <summary>Router-before-mixer order (#2517): the router and latent down recorded before this layer's MoE read, so they see the previous MoE layer's read.</summary>
    RouteBeforeMoeRead,
    /// <summary>Split router (#2517): the selection kernel reads each expert's neighbour's logit (e ^ 1).</summary>
    SplitRouterNeighbourLogit,
    /// <summary>Split router, F32 scan kernel (#2517): the fourth element of every vec4 step of the row scan dropped.</summary>
    SplitRouterScanDropTerm,
    /// <summary>Split router, F32 scan kernel (#2517): each expert quad's four logits stored in reversed order.</summary>
    SplitRouterScanQuadReversed,
    /// <summary>Split router, F32 scan kernel (#2517): the four FMAs of a step in w, z, y, x order. Same terms, another rounding: only the bit-identity tests see it.</summary>
    SplitRouterScanFmaReversed,
    /// <summary>The expert selection ignores <c>exp_probs_b</c> (a zero bias is bound).</summary>
    ExpertBiasIgnored,
    /// <summary>The MQA scores scaled by 1/hd instead of 1/sqrt(hd).</summary>
    MqaScaleByHeadDim,
    /// <summary>The hyper-connection read weights applied in reverse stream order.</summary>
    HcReadWeightsReversed,
    /// <summary>The <c>ssm.decay_min</c> clamp of the log-decay not applied.</summary>
    DecayClampOff,
    /// <summary>Q8_0 expert banks: the two int8 quads of each lane swapped (Q8_0 expert files only).</summary>
    Q8ExpertQuadSwap,
    /// <summary>Grouped expert prefill (#2501): the last tile of the work list is not computed (a tile-list off-by-one).</summary>
    GroupedDropLastTile,
    /// <summary>Grouped expert prefill (#2501): the combine ignores the routing weights.</summary>
    GroupedCombineUnweighted,
    /// <summary>Grouped expert prefill (#2501): the combine reads slot (s + 1) mod top-k's expert row for slot s (a permutation off-by-one).</summary>
    GroupedCombineSlotShift,
    /// <summary>K-quant / IQ-codebook kernels (#2525): the last 8-element chunk of every weight row dropped.</summary>
    KqDropLastChunk,
    /// <summary>K-quant / IQ-codebook kernels (#2525): the two quads of every 8-element chunk swapped (a wrong element order inside the block).</summary>
    KqSwapQuads,
    /// <summary>Dense prefill GEMM (#2505): the clamped relu^2 epilogue is not applied after the GEMM.</summary>
    DenseGemmSkipEpilogue,
    /// <summary>Dense prefill GEMM (#2505): the residual add (shared down + routed term) is not applied after the GEMM.</summary>
    DenseGemmSkipResidual,
    /// <summary>Dense prefill GEMM (#2505): the GEMM covers T - 1 token rows (the last row keeps stale data).</summary>
    DenseGemmDropLastRow,
    /// <summary>Grouped expert prefill (#2501): the combine weights slot s's row with slot (s + 1) mod top-k's routing weight (an off-by-one on the weight index).</summary>
    GroupedCombineWeightShift,
    /// <summary>Grouped expert prefill (#2501): the grouped GEMM drops each tile's local-row offset (an expert's rows 16+ are never computed).</summary>
    GroupedLocalRowBaseDropped,
    /// <summary>Batched decode (#2571): row i's conv carry and SSM state are those of row (i + 1) mod B.</summary>
    BatchStateRowShift,
    /// <summary>Batched decode (#2571): row i's K / V / indexer-key caches are those of row (i + 1) mod B.</summary>
    BatchKvRowShift,
    /// <summary>Batched decode (#2571): row i runs at the position of row (i + 1) mod B.</summary>
    BatchPositionRowShift,
    /// <summary>Pool reuse without re-zeroing the recurrent state (#2571): the next sequence inherits the previous one's conv / SSM state.</summary>
    SeqPoolSkipRezero,
    /// <summary>Auto batched-decode decision (#2571): every dense projection is treated as bit-identical batched vs single-row (the K-quant gate is skipped).</summary>
    SeqAutoTreatAllIdentical,
}

/// <summary>
/// Vulkan forward of Mistral 5 Nano (<c>nemochonk</c>, issue #2493, epic #2464). CPU reference and semantics: <c>NemoChonkTransformerModel</c>
/// (llama.cpp <c>src/models/nemochonk.cpp</c>). Three hyper-connection streams; gated-delta-product SSM layers and multi-query attention layers with a
/// lightning indexer; latent MoE (MXFP4 experts), dense or no FFN.
/// </summary>
/// <remarks>
/// <para><b>Precision.</b> Stored activations are F16 by default (<see cref="NemoChonkVkActivation"/>); every kernel accumulates and reduces in F32
/// registers / shared memory and rounds once on store. K, V and indexer keys are F16 caches (as on the CPU host). The SSM conv carry and recurrent state
/// are F32 under the existing GDN/SSM policy (#1144). Logits are F32 (the host tensor). Weights are read in place: Q8_0 projections, MXFP4 expert banks and
/// the model-declared F32 router / <c>indexer.proj</c> are read by the shaders as stored, never widened.</para>
/// <para>The model owns its sequence state like the CPU model: positions must continue it, and a call at position 0 restarts it. MTP (nextn), vision and
/// runtime LoRA are later phases of epic #2464: an adapter is refused (the <see cref="IModel"/> default), never ignored.</para>
/// </remarks>
public sealed unsafe partial class VulkanNemoChonkTransformerModel : IModel, DotLLM.Core.Models.IContextLimitable
{
    private sealed class Mat
    {
        public required VulkanDevice.Buffer Buf;
        public required QuantizationType Qt;
        public required int In, Out;
    }

    private sealed class Layer
    {
        public required int Index;
        public required bool IsSsm;
        public required float[] AttnRead, AttnWrite, AttnMix;
        public required VulkanDevice.Buffer AttnNorm;
        public required Mat Q, K, V, Out;
        // SSM
        public Mat? Gate, Alpha, Beta;
        public VulkanDevice.Buffer? Conv1d, SsmA, DtBias, SsmNorm, ConvState, SsmState;
        // attention
        public Mat? IdxQ, IdxK, IdxProj;
        public VulkanDevice.Buffer? IdxQNormW, IdxQNormB, IdxKNormW, IdxKNormB;
        public VulkanDevice.Buffer? KCache, VCache, IKCache;
        // FFN
        public bool HasFfn, IsMoe;
        public float[]? FfnRead, FfnWrite, FfnMix, MoeRead;
        public VulkanDevice.Buffer? FfnNorm, PreExpNorm, ExpBias, RoutedNorm, RouterW;
        public Mat? Router;   // RouterW with its shape (the split router's GEMV, #2517)
        public Mat? Up, Down, LatentDown, LatentUp, SharedUp, SharedDown, UpExps, DownExps;
    }

    private readonly VulkanDevice _device;
    private readonly string _spvDir;
    private readonly GgufFile _gguf;
    private readonly NemoChonkConfig _n;
    private readonly NemoChonkVulkanOptions _opt;
    private readonly Layer[] _layers;
    private readonly Mat _embed, _output;
    private readonly VulkanDevice.Buffer _outputNorm;
    private readonly float[] _headRead;
    private readonly int _hidden, _vocab, _nh, _hd, _hs, _d, _vv, _r, _C, _ih, _id, _topK, _lat, _E, _K, _chunk;
    private readonly float _eps, _lnEps;
    private readonly int _actBytes;
    private readonly string _arm;
    private readonly Dictionary<string, OlalaKernel> _kernels = new();
    private readonly VulkanDevice.Buffer _dummy;
    private readonly List<VulkanDevice.Buffer> _owned = new();
    private readonly VulkanDevice.SubmitContext _submit;
    // Sequence state (#2571). The layers' ConvState / SsmState / KCache / VCache / IKCache fields are the ACTIVE binding of one (KV set, recurrent set) pair:
    // the model-owned pair (_ownKv / _ownRec: forwards without a handle, as before) or a caller's per-sequence pair (KV handle + sequence state), swapped in
    // under _fwdLock by Bind at the start of every forward. _length / _kvCapacity are the active KV set's.
    private readonly KvSet _ownKv = new();
    private readonly RecSet _ownRec = new();
    private KvSet _curKv = null!;
    private RecSet _curRec = null!;
    private readonly object _fwdLock = new();
    private bool _disposed;
    private int _kvCapacity { get => _curKv.Capacity; set => _curKv.Capacity = value; }
    private int _length { get => _curKv.Length; set => _curKv.Length = value; }
    private long _deviceBytes, _weightBytes;

    // activation scratch (sized for _chunk tokens)
    private VulkanDevice.Buffer _st = null!, _cur = null!, _moeIn = null!, _mix = null!;
    private VulkanDevice.Buffer _sq = null!, _sk = null!, _sv = null!, _conv = null!, _beta = null!, _alpha = null!, _so = null!, _sgate = null!, _son = null!;
    private VulkanDevice.Buffer _aq = null!, _ak = null!, _av = null!, _aik = null!, _xn = null!, _iq = null!, _iw = null!, _att = null!, _sel = null!, _cnt = null!;
    private VulkanDevice.Buffer _h = null!, _x0 = null!, _eh = null!, _rlat = null!, _rlatN = null!, _routed = null!, _sh = null!, _esel = null!, _eselW = null!, _rlog = null!, _ids = null!;
    private VulkanDevice.Buffer? _logits;
    private long _logitsBytes;

    private readonly HashSet<nint> _pendingW = new(), _pendingR = new();
    private nint _cmd;

    /// <inheritdoc/>
    public ModelConfig Config { get; private set; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _deviceBytes - _weightBytes;

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <summary>Tokens consumed by the current sequence.</summary>
    public int Length => _ownKv.Length;

    /// <summary>Bytes of weights handed to the device (imported in place or uploaded).</summary>
    public long WeightBytes => _weightBytes;

    /// <summary>Test/diagnostic hook: receives named intermediates (null = off). Setting it splits each block into several submissions.</summary>
    internal NemoChonkVkTraceSink? Trace { get; set; }

    /// <summary>Test seam (#2493): deliberately wrong behaviour for the discriminating tests. Never set in production.</summary>
    internal NemoChonkVkMutant Mutant { get; set; }

    /// <summary>Activation storage element size in bytes.</summary>
    internal int ActivationElementBytes => _actBytes;

    /// <summary>Bytes of the K / V / indexer-key caches currently allocated (F16).</summary>
    internal long KvCacheBytes => _ownKv.Bytes;

    /// <summary>Bytes of the F32 recurrent state (conv carry + SSM state) of all SSM layers.</summary>
    internal long RecurrentStateBytes => _ownRec.Bytes;

    private VulkanNemoChonkTransformerModel(VulkanDevice device, string spvDir, GgufFile gguf, ModelConfig config, NemoChonkVulkanOptions opt,
                                            Layer[] layers, Mat embed, Mat output, VulkanDevice.Buffer outputNorm, float[] headRead, long weightBytes)
    {
        _device = device; _spvDir = spvDir; _gguf = gguf; Config = config; _nativeCtx = config.MaxSequenceLength; _opt = opt; _layers = layers; _embed = embed; _output = output;
        _outputNorm = outputNorm; _headRead = headRead;
        _n = config.NemoChonk!;
        _hidden = config.HiddenSize; _vocab = config.VocabSize; _nh = config.NumAttentionHeads; _hd = config.HeadDim;
        _hs = _n.SsmHeads; _d = _n.SsmStateSize; _vv = _n.SsmValueHeadDim; _r = NemoChonkConfig.HouseholderCount; _C = _n.SsmConvChannels;
        _ih = _n.IndexerHeads; _id = _n.IndexerHeadDim; _topK = _n.IndexerTopK; _lat = _n.MoeLatentSize; _E = _n.ExpertCount; _K = _n.ExpertUsedCount;
        _eps = config.NormEpsilon; _lnEps = _n.LayerNormEpsilon;
        (_actBytes, _arm) = opt.Activation switch
        {
            NemoChonkVkActivation.F16 => (2, "f16"),
            NemoChonkVkActivation.BF16 => (2, "bf16"),
            _ => (4, "f32"),
        };
        _chunk = Math.Max(1, opt.MaxChunk);
        _weightBytes = weightBytes;
        _deviceBytes = weightBytes;
        _dummy = Own(device.AllocateDeviceLocal(256));
        _submit = device.CreateSubmitContext();
        AllocateScratch();
    }

    private VulkanDevice.Buffer Own(VulkanDevice.Buffer b) { _owned.Add(b); return b; }

    private VulkanDevice.Buffer Scratch(long elements, int elementBytes = 0)
    {
        var b = Own(_device.AllocateDeviceLocal(Math.Max(16, elements * (elementBytes == 0 ? _actBytes : elementBytes))));
        _deviceBytes += b.Size;
        return b;
    }

    private void AllocateScratch()
    {
        long T = _chunk;
        int H = _hidden, inner = _hs * _vv;
        int ffMax = _layers.Where(l => l.Up is not null).Select(l => l.Up!.Out).DefaultIfEmpty(1).Max();
        int ffeMax = _layers.Where(l => l.IsMoe).Select(l => l.SharedUp!.Out).DefaultIfEmpty(1).Max();
        _st = Scratch(3 * T * H); _cur = Scratch(T * H); _moeIn = Scratch(T * H); _mix = Scratch(T * H);
        _sq = Scratch(T * _hs * _d); _sk = Scratch(T * _r * _hs * _d); _sv = Scratch(T * _r * _hs * _vv); _conv = Scratch(T * _C);
        _beta = Scratch(T * _r * _hs); _alpha = Scratch(T * _hs); _so = Scratch(T * inner); _sgate = Scratch(T * inner); _son = Scratch(T * inner);
        _aq = Scratch(T * _nh * _hd); _ak = Scratch(T * _hd); _av = Scratch(T * _hd); _aik = Scratch(T * _id); _xn = Scratch(T * H);
        _iq = Scratch(T * _ih * _id); _iw = Scratch(T * _ih); _att = Scratch(T * _nh * _hd);
        _sel = Scratch(T * _topK, 4); _cnt = Scratch(T, 4);
        _zeroBias = Scratch(Math.Max(1, _E), 4); _device.FillBufferSynchronous(_zeroBias, 0);
        _h = Scratch(T * ffMax); _x0 = Scratch(T * _lat); _eh = Scratch(T * _K * ffeMax); _rlat = Scratch(T * _lat); _rlatN = Scratch(T * _lat);
        _routed = Scratch(T * H); _sh = Scratch(T * ffeMax); _esel = Scratch(T * _K, 4); _eselW = Scratch(T * _K);
        // Split router (#2517): the router logits between its two dispatches, ONE [T, E] scratch shared by every layer. F32 (4 B per expert per row): the signed-off
        // precision rule 1 exception (James, #2517, 2026-12-31); the F16 measurement arm uses the first half.
        _rlog = Scratch(T * Math.Max(1, _E), 4);
        _ids = Own(_device.Allocate(Math.Max(16, T * 4)));
    }

    // ───────────────────────────── loading ─────────────────────────────

    /// <summary>
    /// Whole-file pre-scan (before any weight is uploaded): every trunk tensor whose quantization type the Vulkan forward cannot read in place IN ITS ROLE
    /// (<see cref="RoleReads"/>), grouped by role and type with the first tensor name and a count. The per-tensor checks in <c>BuildFromGguf</c> still fire for
    /// the finer shape / placement rules (#2525). Null when every tensor is readable.
    /// </summary>
    internal static string? UnsupportedWeightSummary(IEnumerable<(string Name, QuantizationType Type)> weights, int trunkLayers, bool allowF32Weights)
    {
        var bad = new List<(string Name, QuantizationType Type, WeightRole Role)>();
        foreach (var (name, qt) in weights)
        {
            bool trunk = name == "token_embd.weight" || name == "output.weight"
                         || (name.StartsWith("blk.", StringComparison.Ordinal) && int.TryParse(name.AsSpan(4, Math.Max(0, name.IndexOf('.', 4) - 4)), out int bi) && bi < trunkLayers);
            if (!trunk) continue;
            var role = RoleOf(name);
            // Outside the three matrix roles the old type-level rule stands (F32 by contract; a Q8_0 / MXFP4 tensor there is named by the per-tensor check).
            bool ok = role == WeightRole.Other ? qt is QuantizationType.F32 or QuantizationType.Q8_0 or QuantizationType.MXFP4 : RoleReads(role, qt);
            if (!ok) bad.Add((name, qt, role));
        }
        if (bad.Count == 0) return null;
        static string RoleName(WeightRole r) => r switch { WeightRole.Dense => "dense", WeightRole.Embedding => "embedding", WeightRole.Expert => "routed-expert", _ => "other" };
        return "nemochonk Vulkan forward reads weights in place and refuses to widen anything it has no in-place kernel for (CLAUDE.md precision rule 2); this file has "
               + string.Join("; ", bad.GroupBy(b => (b.Role, b.Type)).OrderByDescending(g => g.Count()).Select(g => $"{g.Count()} {RoleName(g.Key.Role)} tensor(s) of type {g.Key.Type} (first: {g.First().Name})"))
               + $". In-place kernels: dense {string.Join(" / ", DenseTypes)}; embedding {string.Join(" / ", EmbeddingTypes)}; routed experts {string.Join(" / ", ExpertTypes)}. Otherwise run on the CPU.";
    }

    /// <summary>Builds the Vulkan model from an opened GGUF (which must outlive the model; weights are imported in place where the policy allows).</summary>
    public static VulkanNemoChonkTransformerModel BuildFromGguf(VulkanDevice device, GgufFile gguf, ModelConfig config, string spvDir)
        => BuildFromGguf(device, gguf, config, spvDir, new NemoChonkVulkanOptions());

    internal static VulkanNemoChonkTransformerModel BuildFromGguf(VulkanDevice device, GgufFile gguf, ModelConfig config, string spvDir, NemoChonkVulkanOptions opt)
    {
        ArgumentNullException.ThrowIfNull(device); ArgumentNullException.ThrowIfNull(gguf); ArgumentNullException.ThrowIfNull(config);
        if (config.Architecture != Architecture.NemoChonk || config.NemoChonk is not { } n)
            throw new ArgumentException("VulkanNemoChonkTransformerModel requires an Architecture.NemoChonk configuration.", nameof(config));
        if (!device.HasSubgroupArithmetic || !device.HasClusteredSubgroupOps)
            throw new NotSupportedException("The nemochonk Vulkan kernels need subgroup arithmetic and clustered subgroup operations; this device does not report them.");
        if (!device.NumericFeatures.StorageBuffer16BitAccess)
            throw new NotSupportedException("The nemochonk Vulkan kernels store F16 / BF16 activations and F16 caches through 16-bit storage buffer access; this device does not report storageBuffer16BitAccess.");
        var tensors = gguf.TensorsByName;
        // Shared consumed-tensor contract (#2476): names, shapes and kinds are checked against the configuration BEFORE any upload, and before the kernel-limit refusals below so a malformed file is reported as malformed (InvalidDataException) whatever its dimensions. The kernels are dispatched
        // with configuration dimensions, so a mis-shaped tensor would otherwise read or write past buffer ends on the device.
        DotLLM.Models.Architectures.NemoChonkTensorContract.Enforce(tensors.Values, config);
        int H = config.HiddenSize, hd = config.HeadDim, nh = config.NumAttentionHeads;
        // Kernel limits, refused up front with the actual numbers.
        var limits = new List<string>();
        if (H > 4096 || H % 32 != 0) limits.Add($"hidden {H} (needs <= 4096, a multiple of 32)");
        if (n.SsmStateSize > 128 || n.SsmValueHeadDim > 64 || n.SsmStateSize % 4 != 0) limits.Add($"SSM key/value width {n.SsmStateSize}/{n.SsmValueHeadDim} (needs key <= 128, a multiple of 4; value <= 64)");
        if (n.SsmConvKernel > 8) limits.Add($"conv kernel {n.SsmConvKernel} (> 8)");
        if (hd % 2 != 0 || nh * hd > 1 << 20 || hd > 512) limits.Add($"head dim {hd} (needs even, <= 512)");
        if (n.IndexerHeadDim % 2 != 0 || n.IndexerHeadDim > 256 || n.IndexerHeads > 16 || n.IndexerHeads * n.IndexerHeadDim > 1024)
            limits.Add($"indexer {n.IndexerHeads} x {n.IndexerHeadDim} (needs an even width <= 256, <= 16 heads, <= 1024 values)");
        if (n.IndexerTopK > 2048) limits.Add($"indexer top_k {n.IndexerTopK} (attention keeps at most 2048 scores in shared memory)");
        if (n.ExpertCount > 1024 || n.ExpertUsedCount > 16) limits.Add($"{n.ExpertCount} experts / top-{n.ExpertUsedCount} (router: <= 1024 / <= 16)");
        if (n.MoeLatentSize > 4096) limits.Add($"latent {n.MoeLatentSize} (> 4096)");
        if (n.RouterBiasOnLogits) limits.Add("router_bias_space = logit (only score-space bias is implemented)");
        if (!n.ExpertWeightsNorm) limits.Add("unnormalised routing weights");
        if (limits.Count > 0)
            throw new NotSupportedException("nemochonk Vulkan kernels do not cover this model: " + string.Join("; ", limits) + ".");

        Nvfp4Support.RejectUnappliedScales(tensors, consumedScales: null, "The nemochonk Vulkan loader");
        if (UnsupportedWeightSummary(tensors.Select(kv => (kv.Key, kv.Value.QuantizationType)), n.TotalLayers, opt.AllowF32Weights) is { } unsupported)
            throw new NotSupportedException(unsupported);
        long bytes = 0;
        VulkanWeightImportPolicy.Reset();
        using var staging = VulkanStagingBuffer.Create(device, 64L * 1024 * 1024);

        GgufTensorDescriptor T(string name) => tensors.TryGetValue(name, out var d) ? d : throw new InvalidDataException($"nemochonk tensor {name} is missing.");
        Mat Weight(string name, params QuantizationType[] allowed)
        {
            var d = T(name);
            var qt = d.QuantizationType;
            int inDim = (int)d.Shape[0];
            if (Array.IndexOf(allowed, qt) < 0 || inDim % InputMultiple(qt) != 0)
                throw new NotSupportedException($"nemochonk tensor {name} is {qt} with K = {inDim}: the Vulkan forward reads {string.Join(" / ", allowed)} in place here " +
                                                $"(K a multiple of {(Array.IndexOf(allowed, qt) < 0 ? 8 : InputMultiple(qt))}) and refuses to widen anything else (CLAUDE.md precision rule 2).");
            long rows = d.Shape.Rank > 1 ? d.Shape[1] : 1;
            if (d.Shape.Rank > 2) rows *= d.Shape[2];   // expert banks: rows of all experts back to back
            var buf = VulkanQwen3MoeHybridWeights.UploadRawQuantMatrix(device, staging, gguf.TensorDataPointer(d), qt, checked((int)rows), inDim, out long up);
            bytes += up;
            return new Mat { Buf = buf, Qt = qt, In = inDim, Out = (int)(d.Shape.Rank > 1 ? d.Shape[1] : 1) };
        }
        // "Q8" is the role's historical name: a dense projection, any type of DenseTypes (#2525); F32 only where a test allows it.
        QuantizationType[] denseAllowed = opt.AllowF32Weights ? [.. DenseTypes, QuantizationType.F32] : DenseTypes;
        Mat Q8(string name) => Weight(name, denseAllowed);
        float[] F32(string name)
        {
            var d = T(name);
            if (d.QuantizationType != QuantizationType.F32) throw new InvalidDataException($"nemochonk tensor {name} is {d.QuantizationType}; the contract keeps it F32.");
            long cnt = 1; for (int i = 0; i < d.Shape.Rank; i++) cnt *= d.Shape[i];
            return new ReadOnlySpan<float>((void*)gguf.TensorDataPointer(d), (int)cnt).ToArray();
        }
        VulkanDevice.Buffer Floats(string name) { var a = F32(name); bytes += (long)a.Length * 4; return VulkanQwen3MoeHybridWeights.UploadFloatArray(device, staging, a); }

        var embed = Weight("token_embd.weight", EmbeddingTypes);
        var output = Q8("output.weight");
        var outputNorm = Floats("output_norm.weight");
        var headRead = F32("hc_head_read.weight");

        var layers = new Layer[n.TrunkLayers];
        for (int il = 0; il < n.TrunkLayers; il++)
        {
            string B(string s) => $"blk.{il}.{s}";
            bool ssm = n.IsSsm(il);
            var l = new Layer
            {
                Index = il, IsSsm = ssm,
                AttnRead = F32(B("hc_attn_read.weight")), AttnWrite = F32(B("hc_attn_write.weight")), AttnMix = F32(B("hc_attn_mix.weight")),
                AttnNorm = Floats(B("attn_norm.weight")),
                Q = Q8(B("attn_q.weight")), K = Q8(B("attn_k.weight")), V = Q8(B("attn_v.weight")), Out = Q8(B("attn_output.weight")),
            };
            if (ssm)
            {
                l.Gate = Q8(B("attn_gate.weight")); l.Alpha = Q8(B("ssm_alpha.weight")); l.Beta = Q8(B("ssm_beta.weight"));
                l.Conv1d = Floats(B("ssm_conv1d.weight")); l.SsmA = Floats(B("ssm_a.weight")); l.DtBias = Floats(B("ssm_dt.bias")); l.SsmNorm = Floats(B("ssm_norm.weight"));
            }
            else
            {
                l.IdxQ = Q8(B("indexer.attn_q_b.weight")); l.IdxK = Q8(B("indexer.attn_k.weight"));
                l.IdxProj = Weight(B("indexer.proj.weight"), [.. DenseTypes, QuantizationType.F32]);   // model-declared F32, read in place
                l.IdxQNormW = Floats(B("indexer.q_norm.weight")); l.IdxQNormB = Floats(B("indexer.q_norm.bias"));
                l.IdxKNormW = Floats(B("indexer.k_norm.weight")); l.IdxKNormB = Floats(B("indexer.k_norm.bias"));
            }
            int ff = n.FfnLength[il], ffe = n.ExpertFfLength[il];
            l.HasFfn = ff > 0 || ffe > 0; l.IsMoe = ffe > 0;
            if (l.HasFfn)
            {
                l.FfnNorm = Floats(B("ffn_norm.weight"));
                l.FfnRead = F32(B("hc_ffn_read.weight")); l.FfnWrite = F32(B("hc_ffn_write.weight")); l.FfnMix = F32(B("hc_ffn_mix.weight"));
            }
            if (ff > 0) { l.Up = Q8(B("ffn_up.weight")); l.Down = Q8(B("ffn_down.weight")); }
            else if (ffe > 0)
            {
                l.MoeRead = F32(B("hc_moe_read.weight")); l.PreExpNorm = Floats(B("ffn_pre_exp_norm.weight"));
                var router = T(B("ffn_gate_inp.weight"));
                if (router.QuantizationType != QuantizationType.F32 || H % 4 != 0)
                    throw new NotSupportedException($"nemochonk router {B("ffn_gate_inp.weight")} is {router.QuantizationType}; the Vulkan router reads the F32 router in place (as vec4).");
                l.Router = Weight(B("ffn_gate_inp.weight"), QuantizationType.F32);
                l.RouterW = l.Router.Buf;
                l.ExpBias = Floats(B("exp_probs_b.bias"));
                l.LatentDown = Q8(B("ffn_latent_down.weight")); l.LatentUp = Q8(B("ffn_latent_up.weight")); l.RoutedNorm = Floats(B("ffn_routed_norm.weight"));
                l.SharedUp = Q8(B("ffn_up_shexp.weight")); l.SharedDown = Q8(B("ffn_down_shexp.weight"));
                l.UpExps = Weight(B("ffn_up_exps.weight"), ExpertTypes);
                l.DownExps = Weight(B("ffn_down_exps.weight"), ExpertTypes);
                RequireBankAddressable(B("ffn_up_exps.weight"), l.UpExps, n.ExpertCount);
                RequireBankAddressable(B("ffn_down_exps.weight"), l.DownExps, n.ExpertCount);
            }
            layers[il] = l;
        }
        // The nextn (MTP) block stays unloaded: phase 3 of epic #2464.

        var model = new VulkanNemoChonkTransformerModel(device, spvDir, gguf, config, opt, layers, embed, output, outputNorm, headRead, bytes);
        model.AllocateState();
        return model;
    }

    private void AllocateState()
    {
        _ownKv.Init(_layers.Length); _ownRec.Init(_layers.Length);
        foreach (var l in _layers)
        {
            if (!l.IsSsm) continue;
            _ownRec.Conv[l.Index] = Own(_device.AllocateDeviceLocal(ConvStateBytes));
            _ownRec.Ssm[l.Index] = Own(_device.AllocateDeviceLocal(SsmStateBytes));
            _deviceBytes += ConvStateBytes + SsmStateBytes;
        }
        Bind(_ownKv, _ownRec);
        ResetSequenceState();
        EnsureKvCapacity(Math.Min(Config.MaxSequenceLength, 1024));
    }

    /// <inheritdoc/>
    public void ResetSequenceState()
    {
        lock (_fwdLock)
        {
            Bind(_ownKv, _ownRec);
            ResetActiveRecurrent();
            _ownKv.Length = 0;
        }
    }

    /// <summary>Zeroes the ACTIVE recurrent set and clears its adapter binding and consumed-token count (the caller holds <see cref="_fwdLock"/>).</summary>
    private void ResetActiveRecurrent()
    {
        foreach (var l in _layers)
        {
            if (l.ConvState is { } c) _device.FillBufferSynchronous(c, 0);
            if (l.SsmState is { } s) _device.FillBufferSynchronous(s, 0);
        }
        _curRec.Consumed = 0;
        _curRec.Binding.Reset();
    }

    private void EnsureKvCapacity(int needed)
    {
        var kv = _curKv;
        if (GrowKv(kv, needed))
            foreach (var l in _layers) { l.KCache = kv.K[l.Index]; l.VCache = kv.V[l.Index]; l.IKCache = kv.IK[l.Index]; }
        EnsureIndexerKeys(kv.Capacity);
    }

    /// <summary>Grows <paramref name="kv"/> to hold <paramref name="needed"/> tokens (true when it grew). Touches no layer field: the caller refreshes the binding (or reads the set's arrays directly).</summary>
    private bool GrowKv(KvSet kv, int needed)
    {
        long t0 = s_seqTiming && kv.Capacity == 0 ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        try { return GrowKv2(kv, needed); }
        finally { if (t0 != 0) SeqTiming("first GrowKv", t0); }
    }

    private bool GrowKv2(KvSet kv, int needed)
    {
        bool own = ReferenceEquals(kv, _ownKv);
        if (needed > kv.Capacity)
        {
            // A stream never grows past the served context (--ctx-size, Config.MaxSequenceLength) nor past its own handle's max length, so the slot count, which assumes the served
            // context per stream, holds; the doubling stops at that bound instead of overshooting a non-power-of-two window.
            int max = kv.MaxLen > 0 ? Math.Min(Config.MaxSequenceLength, kv.MaxLen) : Config.MaxSequenceLength;
            int cap = Math.Min(max, Math.Max(needed, kv.Capacity == 0 ? Math.Min(max, 1024) : kv.Capacity * 2));
            if (cap < needed) throw new ArgumentOutOfRangeException(nameof(needed), $"Sequence would exceed its context length {max}.");
            // The K and indexer-key caches are read as uvec4 (16-byte) vectors by the MQA / indexer kernels, and their scalar fallbacks (head dim % 8 != 0) index into
            // the last vector: round the allocation up to 16 bytes so no read ends mid-vector (out-of-range reads of a partial vector are undefined / zero under robustness).
            static long R16(long b) => (b + 15) & ~15L;
            long perLayer = R16((long)cap * _hd * 2) * 2 + R16((long)cap * _id * 2);
            int attn = _layers.Count(l => !l.IsSsm);
            // Never spill (#2571): a per-sequence growth is admitted against the free device bytes (peak = the new buffers beside the old ones).
            if (!own && !AdmitBytes(perLayer * attn + kv.Bytes))
                throw new InvalidOperationException($"nemochonk: the device has no room to grow a sequence's K/V/indexer caches to {cap} tokens ({perLayer * attn / 1048576} MiB); it does not spill.");
            foreach (var l in _layers)
            {
                if (l.IsSsm) continue;
                int i = l.Index;
                long usedK = (long)kv.Capacity * _hd * 2, usedI = (long)kv.Capacity * _id * 2;
                kv.K[i] = Grow(kv.K[i], R16((long)cap * _hd * 2), usedK, own);
                kv.V[i] = Grow(kv.V[i], R16((long)cap * _hd * 2), usedK, own);
                kv.IK[i] = Grow(kv.IK[i], R16((long)cap * _id * 2), usedI, own);
            }
            kv.Capacity = cap;
            InvalidateDescriptorCaches();
            return true;
        }
        return false;
    }

    /// <summary>Split-indexer key scratch (#2517 depth): 2 B per context position and row, for the small-row chunks only, shared by every layer and sequence (sized for the largest active capacity). Nothing to preserve: every selection rewrites it.</summary>
    private void EnsureIndexerKeys(int cap)
    {
        if (!_layers.Any(l => !l.IsSsm) || cap <= 0) return;
        long need = Math.Max(16, (long)Math.Min(_chunk, IndexerSplitMaxRows) * ((cap + 1) / 2) * 4);
        if (_ikeys is null || _ikeys.Size < need)
        {
            if (_ikeys is not null) { _deviceBytes -= _ikeys.Size; _owned.Remove(_ikeys); _ikeys.Dispose(); }
            _ikeys = Own(_device.AllocateDeviceLocal(need));
            _deviceBytes += _ikeys.Size;
            InvalidateDescriptorCaches();
        }
        _ikStride = (cap + 1) / 2;
    }

    private void InvalidateDescriptorCaches() { foreach (var k in _kernels.Values) k.InvalidateDescriptorCache(); }

    private VulkanDevice.Buffer Grow(VulkanDevice.Buffer? old, long bytes, long used, bool own)
    {
        var b = _device.AllocateDeviceLocal(bytes);
        if (own) _deviceBytes += b.Size;
        if (old is not null)
        {
            if (used > 0) _device.CopyBufferRangeSynchronous(old, b, 0, 0, (ulong)used);   // history preserved on the device, no host round trip
            if (own) { _deviceBytes -= old.Size; _owned.Remove(old); }
            old.Dispose();
        }
        return own ? Own(b) : b;
    }

    // ───────────────────────────── kernels & recording ─────────────────────────────

    private OlalaKernel Kernel(string stem, int buffers, int pushWords, params uint[] spec)
    {
        string name = $"{stem}_{_arm}";
        string key = name + "|" + string.Join(",", spec);
        if (!_kernels.TryGetValue(key, out var k))
            _kernels[key] = k = new OlalaKernel(_device, _spvDir, name, buffers, pushWords, spec);
        return k;
    }

    /// <summary>Records one dispatch, inserting a compute barrier first when it conflicts with a still-pending write (RAW / WAW / WAR).</summary>
    private void Run(OlalaKernel k, uint writeMask, ReadOnlySpan<uint> push, uint gx, uint gy, uint gz, params VulkanDevice.Buffer[] bufs)
    {
        Track(bufs, writeMask);
        k.Record(_cmd, bufs, push, gx, gy, gz);
    }

    /// <summary>The hazard tracker of <see cref="Run"/>: a compute barrier first when <paramref name="bufs"/> conflict with a pending write (RAW / WAW / WAR), then records their access.</summary>
    private void Track(ReadOnlySpan<VulkanDevice.Buffer> bufs, uint writeMask)
    {
        bool conflict = false;
        for (int i = 0; i < bufs.Length && !conflict; i++)
        {
            if (ReferenceEquals(bufs[i], _dummy)) continue;
            nint h = bufs[i].Handle;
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
    }

    /// <summary>Records <paramref name="bufs"/>' accesses for the hazard tracker without a conflict check (a batched row that follows row 0 of the same kernel with no barrier between them).</summary>
    private void TrackNoBarrier(ReadOnlySpan<VulkanDevice.Buffer> bufs, uint writeMask)
    {
        for (int i = 0; i < bufs.Length; i++)
        {
            if (ReferenceEquals(bufs[i], _dummy)) continue;
            if (((writeMask >> i) & 1u) != 0) _pendingW.Add(bufs[i].Handle); else _pendingR.Add(bufs[i].Handle);
        }
    }

    private static uint F(float f) => BitConverter.SingleToUInt32Bits(f);

    /// <summary>
    /// The MoE kernels address an expert bank with 32-bit byte / half-word indices (<c>row * rowBytes</c> in a uint), so a bank must stay under 4 GiB
    /// (#2495 review; the real banks are 855 MB). Refuse a larger one by name rather than read the wrong rows.
    /// </summary>
    private static void RequireBankAddressable(string name, Mat bank, int experts)
    {
        long bytes = DotLLM.Cpu.Kernels.Dequantize.RowByteSize(bank.In, bank.Qt) * bank.Out * (long)experts;
        if (bytes >= 1L << 32)
            throw new NotSupportedException($"nemochonk expert bank {name} is {bytes} bytes; the Vulkan MoE kernels address a bank with 32-bit indices and need it under 4 GiB.");
    }

    /// <summary>Q8_0 prefill GEMV tile (columns per workgroup x rows per workgroup), as the Olala host measured it (#2006).</summary>
    private const int PrefillQ8Cols = 16, PrefillQ8Rows = 2;

    /// <summary><c>y[T, M] = epilogue(W[M, K] x[T, K])</c>; epi 0 none, 1 relu^2, 2 add <paramref name="aux"/>, 3 clamped relu^2; <paramref name="f32Out"/> stores F32 (logits).</summary>
    private void Gemv(Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int T, int epi = 0, VulkanDevice.Buffer? aux = null, bool f32Out = false, long xOff = 0)
    {
        if (epi == 3 && Mutant == NemoChonkVkMutant.NoReluClamp) epi = 1;
        if (TryDenseGemm(w, x, y, T, epi, aux, f32Out, xOff)) return;
        bool q8 = w.Qt == QuantizationType.Q8_0;
        bool q8Tile = T > 1 && q8;
        int nc = T == 1 ? 1 : q8Tile ? PrefillQ8Cols : 8;
        if ((xOff & 7) != 0 || (w.In & 7) != 0) throw new InvalidOperationException($"nemochonk gemv needs xOff and K to be multiples of 8 (xOff {xOff}, K {w.In}).");
        int rows = q8Tile ? PrefillQ8Rows : 1;
        string stem = w.Qt switch
        {
            QuantizationType.Q8_0 => "nemochonk_gemv_q8_0",
            QuantizationType.F32 => "nemochonk_gemv_f32w",
            QuantizationType.BF16 => "nemochonk_gemv_bf16w",
            QuantizationType.Q6_K or QuantizationType.Q5_K or QuantizationType.Q4_K or QuantizationType.IQ4_XS => "nemochonk_gemv_" + WtName(w.Qt),   // #2525, read in place
            _ => throw new NotSupportedException($"nemochonk Vulkan gemv has no kernel for {w.Qt}."),
        };
        if (w.In % InputMultiple(w.Qt) != 0) throw new InvalidOperationException($"nemochonk gemv: {w.Qt} needs K to be a multiple of {InputMultiple(w.Qt)} (K {w.In}).");
        var k = q8 ? Kernel(stem, 5, 4, (uint)nc, (uint)epi, f32Out ? 1u : 0u, (uint)rows)
            : IsKq(w.Qt) ? Kernel(stem, 5, 4, (uint)nc, (uint)epi, f32Out ? 1u : 0u, 0, 0, 0, 0, WeightMutant(w))
            : Kernel(stem, 5, 4, (uint)nc, (uint)epi, f32Out ? 1u : 0u);
        uint M = (uint)w.Out;
        uint groups = (M + (uint)rows - 1) / (uint)rows;
        uint gx = Math.Min(groups, 32768u), gy = (groups + 32767u) / 32768u, gz = (uint)((T + nc - 1) / nc);
        var yAct = f32Out ? _dummy : y;
        var yf = f32Out ? y : _dummy;
        Run(k, (1u << 2) | (1u << 4), [M, (uint)w.In, (uint)T, (uint)xOff], gx, gy, gz, w.Buf, x, yAct, aux ?? _dummy, yf);
    }

    private void HcRead(float[] w, VulkanDevice.Buffer norm, VulkanDevice.Buffer dst, int T)
    {
        var k = Kernel("nemochonk_hc_read", 3, 6);
        bool rev = Mutant == NemoChonkVkMutant.HcReadWeightsReversed;
        Run(k, 1u << 2, [(uint)_hidden, (uint)T, F(_eps), F(w[rev ? 2 : 0]), F(w[1]), F(w[rev ? 0 : 2])], (uint)T, 1, 1, _st, norm, dst);
    }

    private void HcWrite(float[] mix, float[] w, VulkanDevice.Buffer upd, int T)
    {
        bool tr = Mutant == NemoChonkVkMutant.HcMixTransposed;
        float M(int i, int kk) => tr ? mix[kk * 3 + i] : mix[i * 3 + kk];
        uint n = (uint)(T * _hidden);
        uint groups = (n + 255) / 256;
        var k = Kernel("nemochonk_hc_write", 2, 13);
        Run(k, 1u << 0, [n, F(M(0, 0)), F(M(0, 1)), F(M(0, 2)), F(M(1, 0)), F(M(1, 1)), F(M(1, 2)), F(M(2, 0)), F(M(2, 1)), F(M(2, 2)), F(w[0]), F(w[1]), F(w[2])],
            Math.Min(groups, 65535u), (groups + 65534u) / 65535u, 1, _st, upd);
    }

    /// <summary>Layers recorded before the decode forward's first fence-free submit (#2517); 0 disables. <c>DOTLLM_NEMOCHONK_VK_DECODE_SPLIT_LAYERS</c>, default 1.</summary>
    // DOTLLM_NEMOCHONK_VK_DECODE_SPLIT_LAYERS: layers the nemochonk Vulkan host records before the decode forward's first fence-free submit, so the GPU starts while the host records the rest (default 1; 0 disables it).
    internal static int DecodeSplitLayers { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_DECODE_SPLIT_LAYERS"), out int dsl) && dsl >= 0 ? dsl : 1;

    /// <summary>Chunks of at most this many rows take the mid-forward submit (decode and small speculative/verify chunks; prefill records far less than it computes).</summary>
    private const int DecodeSplitMaxRows = 8;

    /// <summary>The one-lane-per-block MXFP4 routed-expert GEMVs of the F16 arm (#2517); <c>DOTLLM_NEMOCHONK_VK_MX_DEC=0</c> restores the olala bodies (A/B and mutant controls).</summary>
    // DOTLLM_NEMOCHONK_VK_MX_DEC: 0 sends the nemochonk Vulkan routed-expert MXFP4 GEMVs (F16 arm) back through the olala one-workgroup-per-row bodies instead of the one-lane-per-block decode kernels (default on).
    private static readonly bool s_mxDecode = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_MX_DEC") != "0";

    /// <summary>
    /// Records each MoE layer's router and latent down before the mixer instead of after the FFN read (#2517), so the one-workgroup router overlaps the mixer's GEMVs.
    /// <c>DOTLLM_NEMOCHONK_VK_ROUTE_EARLY=0</c> restores the old order (A/B and the bit-identity control). Off under an adapter, a trace, and the two ordering mutants.
    /// </summary>
    // DOTLLM_NEMOCHONK_VK_ROUTE_EARLY: 0 records the nemochonk Vulkan MoE router and latent down after the FFN read instead of before the mixer (default on: before the mixer, so the router overlaps the mixer's GEMVs; bit-identical).
    private static readonly bool s_routeEarly = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_ROUTE_EARLY") != "0";

    /// <summary>Per-instance switch of the router-before-mixer order (default from <c>DOTLLM_NEMOCHONK_VK_ROUTE_EARLY</c>); a test seam for the on/off identity.</summary>
    internal bool RouteBeforeMixer { get; set; } = s_routeEarly;

    /// <summary>Test hook (#2517): MoE layers whose router and latent down were recorded before the mixer since construction.</summary>
    internal long EarlyRouteLayers { get; private set; }

    /// <summary>
    /// Split router (#2517), default on for decode and chunks of up to 8 rows; <c>DOTLLM_NEMOCHONK_VK_ROUTE_SPLIT=0</c> restores the one-dispatch router, <c>=all</c> splits
    /// every chunk (measurement: the KL oracle scores prefill rows). The router row scan runs in many workgroups, its [T, E] logits are stored between two dispatches
    /// (see <see cref="SplitRouterLogits"/>), then a selection dispatch picks the experts. With the default F32 logits the output is bit-identical to the one-dispatch router.
    /// </summary>
    private static readonly int s_routeSplitRows = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_ROUTE_SPLIT") switch { "1" => 8, "all" => int.MaxValue, "0" => 0, _ => SplitRouterDefaultRows };

    /// <summary>Rows per chunk that take the split router when <c>DOTLLM_NEMOCHONK_VK_ROUTE_SPLIT</c> is unset (0 = off). On since the F32-logit form measured bit-identical and faster (#2517).</summary>
    internal const int SplitRouterDefaultRows = 8;

    /// <summary>Chunks of at most this many rows take the split router; 0 is off (default from <c>DOTLLM_NEMOCHONK_VK_ROUTE_SPLIT</c>).</summary>
    internal int SplitRouterRows { get; set; } = s_routeSplitRows;

    /// <summary>
    /// Storage of the split router's logits between its two dispatches (#2517). <c>DOTLLM_NEMOCHONK_VK_ROUTE_LOGITS=f32</c> (default): F32, 4 B per expert per row, scanned
    /// in the one-dispatch router's accumulation order, so the output is bit-identical to it (the signed-off precision rule 1 exception of #2517; wave64 devices only,
    /// others keep the one-dispatch router). <c>f32gemv</c>: F32 from the ordinary GEMV, another summation order (measurement). <c>f16</c>: the activation type, 2 B per
    /// expert per row; it moves the KL (measurement).
    /// </summary>
    private static readonly NemoChonkSplitLogits s_routeLogits = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_ROUTE_LOGITS")?.ToLowerInvariant() switch
    {
        "f16" => NemoChonkSplitLogits.Activation, "f32gemv" => NemoChonkSplitLogits.F32Gemv, _ => NemoChonkSplitLogits.F32,
    };

    /// <summary>Storage of the split router's inter-dispatch logits (default from <c>DOTLLM_NEMOCHONK_VK_ROUTE_LOGITS</c>: F32, order-matched).</summary>
    internal NemoChonkSplitLogits SplitRouterLogits { get; set; } = s_routeLogits;

    /// <summary>True when a chunk of <paramref name="T"/> rows takes the split router with the current switches on this device.</summary>
    internal bool SplitRouterTaken(int T) => T <= SplitRouterRows && SplitRouterLogits switch
    {
        // The order-matched scan relies on one 64-lane subgroup per workgroup; it is validated on wave64 only, so any other device keeps the one-dispatch router.
        NemoChonkSplitLogits.F32 => _device.SubgroupSize == 64 && _hidden % 4 == 0,
        NemoChonkSplitLogits.F32Gemv => true,
        _ => _E % 2 == 0,
    };

    /// <summary>Test hook (#2517): routers recorded as GEMV + selection since construction.</summary>
    internal long SplitRouterDispatches { get; private set; }

    /// <summary>Per-instance switch of the one-lane-per-block routed-expert GEMVs (default from <c>DOTLLM_NEMOCHONK_VK_MX_DEC</c>); a test seam for the A/B against the olala bodies.</summary>
    internal bool MxDecodeKernels { get; set; } = s_mxDecode;

    /// <summary>Test hook (#2517): routed-expert projections (up and down each count one) recorded through the one-lane-per-block kernels since construction.</summary>
    internal long MxDecDispatches { get; private set; }
    private const int MxUpRowsPerGroup = 8, MxDownRowsPerGroup = 1;

    /// <summary>
    /// Opt-in decode stage profile (#2517, <c>DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1</c>, single-token chunks only): GPU timestamps between stages inside the one
    /// decode command buffer (no extra submit or fence), reported at process exit. Off = one bool test per mark.
    /// </summary>
    // DOTLLM_NEMOCHONK_VK_STAGE_PROFILE: 1 prints a per-stage GPU-timestamp table of the nemochonk Vulkan decode forward (single-token chunks) to stderr at process exit; diagnostic, off by default.
    private static readonly bool s_stageProfile = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_STAGE_PROFILE") == "1";
    // DOTLLM_NEMOCHONK_VK_STAGE_DETAIL: 1 labels the hyper-connection read stamps of the nemochonk Vulkan stage profile per layer (hc_read.A<layer> / .F<layer>, s = SSM, a = attention layer), to tell a stage's own cost from time charged to the stamp after it; diagnostic, off by default.
    private static readonly bool s_stageDetail = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_STAGE_DETAIL") == "1";
    private VulkanStageTimestamps? _ts;
    private bool _spOn, _spHooked;
    // Host-side wall clock of the profiled decode forwards (#2517 round 2): record, final submit+wait, logits download+check, whole forward, gap between forwards.
    private long _hRec, _hWait, _hDl, _hFwd, _hGap, _hFwdEnd, _hN, _hSplitRec, _hDlOnly, _hColl;

    private void Sp(string label)
    {
        if (_spOn) _ts!.Mark(_cmd, label);
    }

    /// <summary>Bench seam: the per-stage totals (label, ms, count) accumulated since the last call, then cleared. Empty unless <c>DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1</c>.</summary>
    internal IReadOnlyList<(string Label, double Ms, int Count)> TakeStageProfile()
    {
        if (_ts is null) return [];
        var r = _ts.Totals.Select(kv => (kv.Key, kv.Value.Ms, kv.Value.Count)).ToList();
        _ts.ClearTotals();
        return r;
    }

    /// <summary>
    /// Bench seam (#2575): when set, every batched decode MoE layer downloads its expert selection (one submit + wait per layer: NEVER on in serving) and counts how many distinct
    /// experts the rows of the batch picked, the weight-sharing headroom of an expert-grouped kernel. Read <see cref="SelectionPairs"/> / <see cref="SelectionDistinct"/>.
    /// </summary>
    internal bool CountSelectionOverlap { get; set; }
    internal long SelectionPairs, SelectionDistinct;

    private void ReportStageProfile()    {
        if (_ts is null || _ts.Totals.Count == 0) return;
        var t = _ts.Totals;
        int tokens = t.TryGetValue("embed", out var e) ? e.Count : 1;
        double total = t.Sum(kv => kv.Value.Ms);
        Console.Error.WriteLine($"[nemochonk-vk stage profile] GPU timestamps, decode tokens={tokens}");
        foreach (var kv in t.OrderByDescending(kv => kv.Value.Ms))
            Console.Error.WriteLine($"  {kv.Key,-18} {kv.Value.Ms / tokens,8:F3} ms/tok  n/tok {(double)kv.Value.Count / tokens,6:F1}  {100 * kv.Value.Ms / total,5:F1} %");
        Console.Error.WriteLine($"  TOTAL {total / tokens:F2} ms/tok");
        if (_hN > 0)
        {
            double f = 1000.0 / System.Diagnostics.Stopwatch.Frequency / _hN;
            Console.Error.WriteLine($"  host ms/tok (n={_hN}): record-to-split {_hSplitRec * f:F3}  record total {_hRec * f:F3}  submit+wait {_hWait * f:F3}  download+check {_hDl * f:F3} (collect {_hColl * f:F3}, download {_hDlOnly * f:F3})  forward {_hFwd * f:F3}  between forwards {_hGap * f:F3}");
        }
    }

    private void Flush()
    {
        _submit.SubmitAndWait();
        _pendingW.Clear(); _pendingR.Clear();
        _submit.Begin();
        _cmd = _submit.CommandBuffer;
    }

    private float[] DownloadAct(VulkanDevice.Buffer b, long count)
    {
        var res = new float[count];
        if (_actBytes == 4) { _device.Download(b, res); return res; }
        var raw = new float[(count + 1) / 2];
        _device.Download(b, raw);
        var u = MemoryMarshal.Cast<float, ushort>(raw.AsSpan());
        bool f16 = _opt.Activation == NemoChonkVkActivation.F16;
        for (long i = 0; i < count; i++) res[i] = f16 ? (float)BitConverter.UInt16BitsToHalf(u[(int)i]) : BitConverter.UInt32BitsToSingle((uint)u[(int)i] << 16);
        return res;
    }

    private void TraceBuf(string name, VulkanDevice.Buffer b, int rows, int cols, long offset = 0)
    {
        if (Trace is null) return;
        Flush();
        var all = DownloadAct(b, offset + (long)rows * cols);
        Trace(name, offset == 0 ? all : all.AsSpan((int)offset).ToArray(), rows, cols);
    }

    /// <summary>Traces a uint buffer (expert ids) as float values.</summary>
    private void TraceIds(string name, VulkanDevice.Buffer b, int rows, int cols)
    {
        if (Trace is null) return;
        Flush();
        var raw = new float[(long)rows * cols];
        _device.Download(b, raw);
        var ids = new float[raw.Length];
        for (int i = 0; i < raw.Length; i++) ids[i] = BitConverter.SingleToUInt32Bits(raw[i]);
        Trace(name, ids, rows, cols);
    }

    // ───────────────────────────── forward ─────────────────────────────

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, kvCache: kvCache);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardCore(tokenIds, positions, deviceId, lastTokenLogitsOnly, kvCache: kvCache);

    private ITensor ForwardCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, bool lastOnly, DotLLM.Core.Lora.ILoraAdapter? adapter = null,
                                IKvCache? kvCache = null, ISsmState? ssmState = null)
    {
        // One forward at a time: the scratch, the command buffer and the layers' active binding are shared (the server can reach the model from the
        // scheduler thread and a single-request path at once).
        lock (_fwdLock) return ForwardLocked(tokenIds, positions, deviceId, lastOnly, adapter, kvCache, ssmState);
    }

    /// <summary>Resolves the (KV set, recurrent set) a forward runs on: the caller's per-sequence handle / state when given, else the model-owned ones.</summary>
    private (KvSet Kv, RecSet Rec, bool Threaded) Resolve(IKvCache? kvCache, ISsmState? ssmState)
    {
        KvSet kv = _ownKv; RecSet rec = _ownRec;
        if (kvCache is NemoChonkVkKvCache h)
        {
            if (!ReferenceEquals(h.Owner, this)) throw new ArgumentException("This KV handle belongs to another model instance.", nameof(kvCache));
            if (h.Disposed) throw new ObjectDisposedException(nameof(NemoChonkVkKvCache));
            kv = h.Set;
        }
        if (ssmState is not null)
        {
            if (ssmState is not NemoChonkVkSequenceState st) throw new ArgumentException($"VulkanNemoChonkTransformerModel requires a {nameof(NemoChonkVkSequenceState)}; got {ssmState.GetType().Name}.", nameof(ssmState));
            if (!ReferenceEquals(st.Owner, this)) throw new ArgumentException("This sequence state belongs to another model instance.", nameof(ssmState));
            if (st.Disposed) throw new ObjectDisposedException(nameof(NemoChonkVkSequenceState));
            rec = st.Set;
        }
        return (kv, rec, ssmState is not null);
    }

    private ITensor ForwardLocked(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, bool lastOnly, DotLLM.Core.Lora.ILoraAdapter? adapter,
                                  IKvCache? kvCache, ISsmState? ssmState)
    {
        int T = tokenIds.Length;
        long hF0 = s_stageProfile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        if (T == 0 || T != positions.Length) throw new ArgumentException("tokenIds and positions must have equal, non-zero length.");
        if (_disposed) throw new ObjectDisposedException(nameof(VulkanNemoChonkTransformerModel));
        var (kvSet, recSet, threaded) = Resolve(kvCache, ssmState);
        Bind(kvSet, recSet);
        if (adapter is not null) RequireAdapterAcceptable(adapter);   // the adapter is admitted whole before any state change (#2496)
        // Position 0 starts a new sequence on the MODEL-OWNED recurrent state; a bound state at length 0 is one a failed forward left behind, so it is reset too.
        // A caller-threaded state is the caller's to reset (the scheduler does), so it is never reset here.
        if (positions[0] == 0 && !threaded && (_length != 0 || _curRec.Consumed != 0 || _curRec.Binding.IsBound)) { ResetActiveRecurrent(); _length = 0; }
        for (int i = 0; i < T; i++)
            if (positions[i] != _length + i)
                throw new ArgumentException($"nemochonk keeps its own sequence state: positions[{i}] = {positions[i]} but the state is at {_length + i}.");
        if (!threaded && _curRec.Consumed != _length)
            throw new InvalidOperationException($"nemochonk: the model-owned recurrent state has consumed {_curRec.Consumed} tokens but this KV handle holds {_length}; a handle without its own sequence state needs the model-owned state to be at its position (another sequence advanced it). Use CreateSequenceState().");
        if ((long)_length + T > Config.MaxSequenceLength)
            throw new ArgumentOutOfRangeException(nameof(positions), $"Sequence would exceed the context length {Config.MaxSequenceLength}.");
        for (int i = 0; i < T; i++)
            if ((uint)tokenIds[i] >= (uint)_vocab)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token ID {tokenIds[i]} at position {i} is out of range [0, {_vocab}).");
        if (Mutant == NemoChonkVkMutant.IndexerOff && _length + T > 2048)
            throw new NotSupportedException("The IndexerOff test mutant attends densely and is limited to 2048 positions (shared-memory scores).");
        // The recurrent state and the K/V history are pinned to the adapter (or the base model) that advanced them: a different one cannot continue them.
        _curRec.Binding.Bind(adapter, "The nemochonk Vulkan sequence state");
        BeginLora(adapter);
        EnsureKvCapacity(_length + T);
        GroupedChunksLastForward = 0;
        DenseGemmCallsLastForward = 0;
        DenseGemmCallsByTypeLastForward.Clear();
        DenseGemmOutAlignFallbacksLastForward = 0;

        int rows = lastOnly ? 1 : T;
        var result = UnmanagedTensor.Allocate(new TensorShape(rows, _vocab), DType.Float32, deviceId);
        var dst = new Span<float>((void*)result.DataPointer, rows * _vocab);
        int done = 0;
        try
        {
            for (int c0 = 0; c0 < T; c0 += _chunk)
            {
                int Tc = Math.Min(_chunk, T - c0);
                bool lastChunk = c0 + Tc == T;
                int wantRows = lastOnly ? (lastChunk ? 1 : 0) : Tc;
                RunChunk(tokenIds.Slice(c0, Tc), _length + c0, wantRows, lastOnly, dst.Slice(lastOnly ? 0 : c0 * _vocab, wantRows * _vocab));
                done += Tc;
            }
        }
        catch
        {
            result.Dispose();
            _length += done;   // the state advanced through every completed chunk
            _curRec.Consumed += done;
            throw;
        }
        finally { _loraOn = false; }
        _length += T;
        _curRec.Consumed += T;
        if (s_stageProfile && T == 1)
        {
            long hF1 = System.Diagnostics.Stopwatch.GetTimestamp();
            if (_hFwdEnd != 0) { _hGap += hF0 - _hFwdEnd; _hFwd += hF1 - hF0; _hN++; }
            _hFwdEnd = hF1;
        }
        return result;
    }

    private void RunChunk(ReadOnlySpan<int> ids, int basePos, int logitRows, bool lastOnly, Span<float> logitsDst)
    {
        int Tc = ids.Length;
        long hR0 = s_stageProfile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        _device.Upload(MemoryMarshal.AsBytes(ids), _ids);
        _submit.Begin();
        _cmd = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(_cmd);
        _pendingW.Clear(); _pendingR.Clear();
        _spOn = s_stageProfile && (Tc == 1 || _rows is not null) && Trace is null;   // a batched decode forward is profiled per FORWARD (its rows share every stamp)
        if (_spOn)
        {
            _ts ??= new VulkanStageTimestamps(_device);
            if (!_spHooked) { _spHooked = true; AppDomain.CurrentDomain.ProcessExit += (_, _) => ReportStageProfile(); }
            _ts.Begin(_cmd);
            _spOn = _ts.Available;
        }

        if (!RecordEmbeddingWithLora(ids))
        {
            var emb = Kernel(_embed.Qt == QuantizationType.Q8_0 ? "nemochonk_embed" : "nemochonk_embed_" + WtName(_embed.Qt), 3, 2);
            Run(emb, 1u << 2, [(uint)_hidden, (uint)Tc], (uint)Tc, 1, 1, _embed.Buf, _ids, _st);
        }
        TraceBuf("embd", _st, Tc, _hidden); Sp("embed");

        bool lateRoute = Mutant == NemoChonkVkMutant.MoeReadAfterMixer;
        foreach (var l in _layers)
        {
            HcRead(l.AttnRead, l.AttnNorm, _cur, Tc);
            TraceBuf($"attn_norm-{l.Index}", _cur, Tc, _hidden);
            // #2517: the router and the latent down read only the pre-mixer MoE read (_moeIn) and write buffers nothing in the mixer touches (_esel, _eselW, _x0), so they are
            // recorded HERE, before the mixer: no barrier separates them from the mixer's first GEMVs, and the one-workgroup router (~70 GB/s, latency-bound) runs beside
            // them instead of alone after the FFN read. Same kernels, same inputs, same outputs: bit-identical to recording them in RecordMoe.
            bool earlyRoute = RouteBeforeMixer && l.IsMoe && l.HasFfn && !lateRoute && !_loraOn && Mutant != NemoChonkVkMutant.LatentDownFromFfnRead && Trace is null;
            bool routeBeforeRead = earlyRoute && Mutant == NemoChonkVkMutant.RouteBeforeMoeRead;   // TEST-ONLY mutant: the router reads _moeIn before this layer's read wrote it
            if (routeBeforeRead) RecordRouteAndLatentDown(l, Tc);
            if (l.IsMoe && !lateRoute) HcRead(l.MoeRead!, l.PreExpNorm!, _moeIn, Tc);
            Sp(s_stageDetail ? $"hc_read.A{l.Index:D2}{(l.IsSsm ? "s" : "a")}" : "hc_read");
            if (earlyRoute && !routeBeforeRead) RecordRouteAndLatentDown(l, Tc);
            if (earlyRoute) EarlyRouteLayers++;
            if (l.IsSsm) RecordSsm(l, Tc); else RecordAttention(l, Tc, basePos);
            TraceBuf($"mixer_out-{l.Index}", _mix, Tc, _hidden);
            HcWrite(l.AttnMix, l.AttnWrite, _mix, Tc); Sp("hc_write");
            if (l.HasFfn)
            {
                if (l.IsMoe && lateRoute) HcRead(l.MoeRead!, l.PreExpNorm!, _moeIn, Tc);
                HcRead(l.FfnRead!, l.FfnNorm!, _cur, Tc); Sp(s_stageDetail ? $"hc_read.F{l.Index:D2}{(l.IsSsm ? "s" : "a")}" : "hc_read");
                if (l.IsMoe) RecordMoe(l, Tc, routed: earlyRoute); else RecordDense(l, Tc);
                TraceBuf($"ffn_out-{l.Index}", _mix, Tc, _hidden);
                HcWrite(l.FfnMix!, l.FfnWrite!, _mix, Tc); Sp("hc_write");
            }
            if (Trace is not null)
            {
                TraceBuf($"l_out-{l.Index}", _st, Tc, _hidden);
                TraceBuf($"l_out_s1-{l.Index}", _st, Tc, _hidden, (long)Tc * _hidden);
                TraceBuf($"l_out_s2-{l.Index}", _st, Tc, _hidden, 2L * Tc * _hidden);
            }
            // #2517: submit the first layers WITHOUT waiting, so the GPU runs while the host records the other ~40 layers of a short (decode) forward (~4-5 ms of
            // host recording that was fully exposed in front of the GPU work). The hazard sets are kept: the barrier the next conflicting dispatch records orders it
            // after everything already submitted (same queue), so results are bit-identical.
            if (Tc <= DecodeSplitMaxRows && DecodeSplitLayers > 0 && l.Index + 1 == DecodeSplitLayers && Trace is null)
            {
                if (_spOn && _hFwdEnd != 0) _hSplitRec += System.Diagnostics.Stopwatch.GetTimestamp() - hR0;
                _submit.SplitSubmitPipelined(3);
                _cmd = _submit.CommandBuffer;
            }
        }

        VulkanDevice.Buffer? logits = null;
        bool segHead = _rows is not null && _rowsPrefill;
        if (segHead)
        {
            // Batched prefill segments (#2575): each segment's last row through the single-row LM head, exactly the GEMV its solo prefill runs (T = 1 at its own row offset).
            var sr = _rows!;
            if (_segLogits is null || _segLogits.Length < sr.Length)
            {
                if (_segLogits is not null) foreach (var b in _segLogits) b.Dispose();
                _segLogits = new VulkanDevice.Buffer[Math.Max(sr.Length, BatchRowLimit)];
                for (int j = 0; j < _segLogits.Length; j++) _segLogits[j] = _device.AllocateHostReadback((long)_vocab * 4);
            }
            HcRead(_headRead, _outputNorm, _cur, Tc);
            Sp("head_norm");
            for (int j = 0; j < sr.Length; j++) Gemv(_output, _cur, _segLogits[j], 1, f32Out: true, xOff: (long)(sr[j].Off + sr[j].Len - 1) * _hidden);
            Sp("lm_head");
        }
        else if (logitRows > 0)
        {
            long need = (long)logitRows * _vocab * 4;
            if (_logits is null || _logitsBytes < need)
            {
                _logits?.Dispose();
                // #2517: HOST_CACHED readback memory. The plain host-visible type is write-combined on this driver, and reading the 131k-float logits row
                // back from it cost ~5.8 ms per decoded token (#143 measured the same trap on a 49k vocab).
                _logits = _device.AllocateHostReadback(need); _logitsBytes = need;
            }
            logits = _logits;
            HcRead(_headRead, _outputNorm, _cur, Tc);
            TraceBuf("result_norm", _cur, Tc, _hidden);
            long xOff = lastOnly ? (long)(Tc - 1) * _hidden : 0;
            Sp("head_norm");
            Gemv(_output, _cur, logits, logitRows, f32Out: true, xOff: xOff);
            RecordHeadLora(logits, logitRows, xOff); Sp("lm_head");
        }
        long hR1 = _spOn ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        _submit.SubmitAndWait();
        long hR2 = _spOn ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        bool hOn = _spOn && _hFwdEnd != 0;
        if (_spOn) { _ts!.Collect(); _spOn = false; }
        long hR2b = hOn ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        if (segHead)
        {
            for (int j = 0; j < _rows!.Length; j++) _device.Download(_segLogits![j], new Span<float>((void*)_segDst![j], _vocab));
        }
        else if (logits is not null)
        {
            _device.Download(logits, logitsDst);
            if (hOn) _hDlOnly += System.Diagnostics.Stopwatch.GetTimestamp() - hR2b;
            if (InjectNonFiniteLogit) logitsDst[^1] = float.PositiveInfinity;
            if (_rows is not null)
            {
                // A batched decode forward checks each row on its own (ForwardDecodeRows): one sequence's overflow fails that sequence only.
                if (InjectNonFiniteRow is int ir && ir >= 0 && ir < Tc) { logitsDst[ir * _vocab] = float.PositiveInfinity; InjectNonFiniteRow = null; }   // one-shot
            }
            else RequireFiniteLogits(logitsDst, basePos);
        }
        if (hOn) { long hR3 = System.Diagnostics.Stopwatch.GetTimestamp(); _hRec += hR1 - hR0; _hWait += hR2 - hR1; _hDl += hR3 - hR2; _hColl += hR2b - hR2; }
        _pendingW.Clear(); _pendingR.Clear();
    }

    private VulkanDevice.Buffer _zeroBias = null!;   // ExpertBiasIgnored mutant: an all-zero exp_probs_b (allocated with the scratch, 4 B per expert)
    private VulkanDevice.Buffer ZeroBias() => _zeroBias;

    /// <summary>Test seam (#2495 review): writes +inf into the last downloaded logit, so the overflow guard can be shown to fire. Never set in production.</summary>
    internal bool InjectNonFiniteLogit { get; set; }

    /// <summary>Test seam (#2571): writes +inf into this row's first logit of the NEXT batched decode forward that has that row (one-shot; null = none), to show one row's overflow fails only that row.</summary>
    internal int? InjectNonFiniteRow { get; set; }

    /// <summary>
    /// Overflow guard (#2495 review): the activations are stored F16 by default and the FFN output measured only ~4x below the F16 ceiling (PRECISION.md E25),
    /// so an input that overflows it must fail loudly rather than sample from inf / NaN logits. Detects, never clamps. A sum over the rows is finite exactly
    /// when every logit is (logits are O(10), far from F32 overflow), so the common case costs one vectorized pass.
    /// </summary>
    private void RequireFiniteLogits(ReadOnlySpan<float> logits, int basePos)
    {
        if (NonFiniteLogitError(logits, basePos) is { } ex) throw ex;
    }

    private InvalidOperationException? NonFiniteLogitError(ReadOnlySpan<float> logits, int basePos)
    {
        if (float.IsFinite(System.Numerics.Tensors.TensorPrimitives.Sum(logits))) return null;
        int bad = 0;
        while (bad < logits.Length && float.IsFinite(logits[bad])) bad++;
        string arm = _opt.Activation switch { NemoChonkVkActivation.F16 => "F16", NemoChonkVkActivation.BF16 => "BF16", _ => "F32" };
        return new InvalidOperationException(
            $"nemochonk Vulkan forward produced a non-finite logit (row {bad / _vocab} of the chunk at position {basePos}, value {(bad < logits.Length ? logits[bad] : float.NaN)}). "
            + (arm == "F16"
                ? "This is an F16 activation overflow: an intermediate exceeded the F16 range (65504); the FFN output has only ~4x headroom on this model (docs/PRECISION.md E25). "
                  + "Re-run with BF16 activations (NemoChonkVulkanOptions.Activation) to confirm, and report the input."
                : $"Activations are {arm}, so this is not an F16 overflow: report the input."));
    }

    private uint MutCode() => Mutant switch
    {
        NemoChonkVkMutant.GdpHeadMajorUpdates => 1u,
        NemoChonkVkMutant.GdpDecayEveryUpdate => 2u,
        NemoChonkVkMutant.GdpReadAfterFirstUpdate => 3u,
        NemoChonkVkMutant.GdpScaleByValueDim => 4u,
        _ => 0u,
    };

    /// <summary>One sequence of a batched decode chunk: row i of every activation buffer belongs to it.</summary>
    /// <summary>One sequence of a batched forward: activation rows [Off, Off + Len) belong to it (decode: Off = its index, Len = 1; batched prefill, #2575: a whole prompt segment); Pos is its first position.</summary>
    private readonly record struct BatchRow(KvSet Kv, RecSet Rec, int Pos, int Off, int Len);
    private BatchRow[]? _rows;

    /// <summary>True while <see cref="_rows"/> are prompt SEGMENTS of several sequences packed into one chunk (#2575), not one decode token each: the dense GEMM and grouped expert GEMM stay on, exactly as for a solo prefill.</summary>
    private bool _rowsPrefill;
    private VulkanDevice.Buffer[]? _segLogits;   // one host-readback logits row per packed segment (each is the single-row LM head a solo prefill runs)
    private nint[]? _segDst;                     // where each segment's logits row is copied to after the submit

    // Test mutants of the batched path (#2571): the row -> state / K-V / position mapping deliberately shifted by one.
    private int StateRow(int i, int n) => Mutant == NemoChonkVkMutant.BatchStateRowShift ? (i + 1) % n : i;
    private int KvRow(int i, int n) => Mutant == NemoChonkVkMutant.BatchKvRowShift ? (i + 1) % n : i;
    private int PosRow(int i, int n) => Mutant == NemoChonkVkMutant.BatchPositionRowShift ? (i + 1) % n : i;

    /// <summary>
    /// Records <paramref name="rows"/> dispatches of one kernel, one per batched sequence, each with its own push words and buffers. The rows write disjoint slices of
    /// the shared activation buffers and touch their own state buffers, so the hazard tracker sees only the first (a barrier before it when something earlier conflicts);
    /// the others follow it without a barrier between them.
    /// </summary>
    private void RunRows(OlalaKernel k, uint writeMask, int rows, Func<int, uint[]> push, uint gx, uint gy, uint gz, Func<int, VulkanDevice.Buffer[]> bufs,
                         Func<int, uint>? gxOf = null, Func<int, uint>? gyOf = null)
    {
        for (int i = 0; i < rows; i++)
        {
            var b = bufs(i); var p = push(i);
            uint x = gxOf?.Invoke(i) ?? gx, y = gyOf?.Invoke(i) ?? gy;
            if (i == 0) Run(k, writeMask, p, x, y, gz, b);
            else { TrackNoBarrier(b, writeMask); k.Record(_cmd, b, p, x, y, gz); }
        }
    }

    private void RecordSsm(Layer l, int T)
    {
        Gemv(l.Q, _cur, _sq, T); LoraDense(l, S.AttnQ, l.Q, _cur, _sq, T);
        Gemv(l.K, _cur, _sk, T); LoraDense(l, S.AttnK, l.K, _cur, _sk, T);
        Gemv(l.V, _cur, _sv, T); LoraDense(l, S.AttnV, l.V, _cur, _sv, T);   // k / v / q deltas join before the causal conv
        Sp("ssm_qkv");
        var conv = Kernel("nemochonk_conv", 6, 7);
        if (_rows is { } br)
            RunRows(conv, (1u << 4) | (1u << 5), br.Length, i => [(uint)br[i].Len, (uint)_C, (uint)l.Q.Out, (uint)l.K.Out, (uint)l.V.Out, (uint)_n.SsmConvKernel, (uint)br[i].Off],
                (uint)((_C + 255) / 256), 1, 1, i => [_sq, _sk, _sv, l.Conv1d!, br[StateRow(i, br.Length)].Rec.Conv[l.Index]!, _conv]);
        else
        Run(conv, (1u << 4) | (1u << 5), [(uint)T, (uint)_C, (uint)l.Q.Out, (uint)l.K.Out, (uint)l.V.Out, (uint)_n.SsmConvKernel, 0u],
            (uint)((_C + 255) / 256), 1, 1, _sq, _sk, _sv, l.Conv1d!, l.ConvState!, _conv);
        Sp("ssm_conv");
        Gemv(l.Beta!, _cur, _beta, T); LoraDense(l, S.SsmBeta, l.Beta!, _cur, _beta, T);        // before the scan's sigmoid
        Gemv(l.Alpha!, _cur, _alpha, T); LoraDense(l, S.SsmAlpha, l.Alpha!, _cur, _alpha, T);  // before the scan's softplus
        TraceBuf($"ssm_beta-{l.Index}", _beta, T, l.Beta!.Out);
        TraceBuf($"ssm_alpha-{l.Index}", _alpha, T, l.Alpha!.Out); Sp("ssm_ab");
        var scan = Kernel("nemochonk_gdp_scan", 7, 8, (uint)_d, (uint)_vv);
        bool clampOn = _n.SsmDecayMin is not null && Mutant != NemoChonkVkMutant.DecayClampOff;
        if (_rows is { } br2)
            RunRows(scan, (1u << 5) | (1u << 6), br2.Length, i => [(uint)br2[i].Len, (uint)_hs, (uint)_r, (uint)_C, MutCode(), clampOn ? 1u : 0u, F(_n.SsmDecayMin ?? 0f), (uint)br2[i].Off],
                (uint)_hs, 1, 1, i => [_conv, _beta, _alpha, l.SsmA!, l.DtBias!, br2[StateRow(i, br2.Length)].Rec.Ssm[l.Index]!, _so]);
        else
        Run(scan, (1u << 5) | (1u << 6), [(uint)T, (uint)_hs, (uint)_r, (uint)_C, MutCode(), clampOn ? 1u : 0u, F(_n.SsmDecayMin ?? 0f), 0u],
            (uint)_hs, 1, 1, _conv, _beta, _alpha, l.SsmA!, l.DtBias!, l.SsmState!, _so);
        TraceBuf($"gdp_out-{l.Index}", _so, T, _hs * _vv); Sp("ssm_scan");
        Gemv(l.Gate!, _cur, _sgate, T); LoraDense(l, S.AttnGate, l.Gate!, _cur, _sgate, T); Sp("ssm_gate");   // before ssm_out's SiLU
        var post = Kernel("nemochonk_ssm_out", 4, 3);
        Run(post, 1u << 3, [(uint)_hs, (uint)_vv, F(_eps)], (uint)_hs, (uint)T, 1, _so, _sgate, l.SsmNorm!, _son); Sp("ssm_post");
        Gemv(l.Out, _son, _mix, T); LoraDense(l, S.AttnOutput, l.Out, _son, _mix, T); Sp("ssm_out");
    }

    /// <summary>Most rows of a chunk that still use the LDS score-cache indexer kernel (#2519); longer chunks (prefill) use the recompute kernel.</summary>
    internal const int IndexerCachedMaxRows = 8;

    // DOTLLM_NEMOCHONK_VK_INDEXER_LEGACY=1: always use the 5-pass recompute indexer kernel (A/B and bisecting, #2519); off by default.
    private static readonly bool s_indexerLegacy = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_INDEXER_LEGACY") == "1";

    /// <summary>LDS the cached indexer kernel declares (5,452 B scratch + 10,688 x 2 B cache + 2,560 B bitmaps + 3,264 B boundary list); keep in step with nemochonk_indexer_select.glsl.</summary>
    internal const uint IndexerCachedLdsBytes = 32652;

    /// <summary>Indexer kernel for a chunk of <paramref name="rows"/> rows: the LDS cache kernel only for small chunks, when not forced legacy, and when the device offers <see cref="IndexerCachedLdsBytes"/> of shared memory.</summary>
    internal static string IndexerKernelName(int rows, bool forceLegacy, uint maxComputeSharedMemory) =>
        rows <= IndexerCachedMaxRows && !forceLegacy && maxComputeSharedMemory >= IndexerCachedLdsBytes ? "nemochonk_indexer_select" : "nemochonk_indexer_select_leg";

    /// <summary>Most rows of a chunk that take the split indexer (#2517 depth); its key scratch is this many rows of 2 B per context position.</summary>
    internal const int IndexerSplitMaxRows = 8;
    private const int IndexerKeyWordsPerGroup = 128;   // nemochonk_indexer_keys.glsl WPG

    // DOTLLM_NEMOCHONK_VK_INDEXER_SPLIT: 0 restores the one-workgroup indexer kernel of the nemochonk Vulkan decode forward (LDS score cache, #2519); default 1 = scores stored as 16-bit keys by many workgroups, then a one-workgroup selection (same selected keys, flat with depth).
    private static readonly bool s_indexerSplit = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_INDEXER_SPLIT") != "0";

    /// <summary>Per-instance switch of the split indexer (default from <c>DOTLLM_NEMOCHONK_VK_INDEXER_SPLIT</c>); a test seam for the A/B against the one-workgroup kernel.</summary>
    internal bool SplitIndexer { get; set; } = s_indexerSplit;

    /// <summary>True when a chunk of <paramref name="T"/> rows takes the split indexer with the current switches.</summary>
    internal bool SplitIndexerTaken(int T) => SplitIndexer && !s_indexerLegacy && T <= IndexerSplitMaxRows && _ikeys is not null;

    /// <summary>Test hook (#2517): indexer selections recorded as keys + pick since construction.</summary>
    internal long SplitIndexerDispatches { get; private set; }

    /// <summary>Bytes of the split indexer's 16-bit key scratch (2 B per context position and row, shared by every attention layer); 0 before the first attention capacity.</summary>
    internal long SplitIndexerKeyBytes => _ikeys?.Size ?? 0;

    private VulkanDevice.Buffer? _ikeys;   // [min(chunk, IndexerSplitMaxRows)][_ikStride] words: two 16-bit order keys per word
    private int _ikStride;

    /// <summary>Most rows of a chunk that take the four-wave attention kernel (#2517 depth): decode / small-row chunks; prefill keeps one wave per (head, row).</summary>
    internal const int MqaMultiWaveMaxRows = 8;

    /// <summary>LDS the four-wave attention kernel declares (query 2,048 B + F32 scores 8,192 B + staged key list 8,192 B + 256 B of reduction scratch); keep in step with nemochonk_mqa_mw.glsl.</summary>
    internal const uint MqaMultiWaveLdsBytes = 18688;

    // DOTLLM_NEMOCHONK_VK_MQA_WAVES: 0 restores the one-wave-per-head attention kernel of the nemochonk Vulkan decode forward; default 1 = four waves per head (staged key list, one P.V pass) for chunks of up to 8 rows on 64-lane-subgroup devices. Same result bit for bit.
    private static readonly bool s_mqaWaves = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_MQA_WAVES") != "0";

    /// <summary>Per-instance switch of the four-wave attention kernel (default from <c>DOTLLM_NEMOCHONK_VK_MQA_WAVES</c>); a test seam for the bit-identity A/B.</summary>
    internal bool MqaMultiWave { get; set; } = s_mqaWaves;

    /// <summary>
    /// Whether a chunk of <paramref name="rows"/> rows takes the four-wave attention kernel: small chunks only, head dim up to 512, a device whose subgroups are 64 lanes
    /// (the kernel reproduces the one-wave kernel's softmax reduction from one subgroup) and that offers its <see cref="MqaMultiWaveLdsBytes"/> of shared memory.
    /// </summary>
    internal static bool MqaMultiWaveFor(int rows, bool enabled, int headDim, uint subgroupSize, uint maxComputeSharedMemory) =>
        enabled && rows <= MqaMultiWaveMaxRows && headDim <= 512 && subgroupSize == 64 && maxComputeSharedMemory >= MqaMultiWaveLdsBytes;

    /// <summary>Test hook (#2517): attention dispatches recorded through the four-wave kernel since construction.</summary>
    internal long MqaMultiWaveDispatches { get; private set; }

    private void RecordAttention(Layer l, int T, int basePos)
    {
        Gemv(l.Q, _cur, _aq, T); LoraDense(l, S.AttnQ, l.Q, _cur, _aq, T);
        Gemv(l.K, _cur, _ak, T); LoraDense(l, S.AttnK, l.K, _cur, _ak, T);
        Gemv(l.V, _cur, _av, T); LoraDense(l, S.AttnV, l.V, _cur, _av, T);
        Gemv(l.IdxK!, _cur, _aik, T); LoraDense(l, S.IndexerK, l.IdxK!, _cur, _aik, T);   // before kv_store's indexer-key LayerNorm
        Sp("attn_qkv");
        uint noBias = Mutant == NemoChonkVkMutant.IndexerNormNoBias ? 1u : 0u;
        var kv = Kernel("nemochonk_kv_store", 8, 7);
        var br = _rows;
        // Batched decode rows (#2571): row i of the chunk is sequence i's one token at ITS position; the kernels take the row's position as basePos - rowOff (mod 2^32)
        // so that basePos + row is the position, and the row's own K / V / indexer-key buffers.
        uint Pos(int i) => (uint)(br![PosRow(i, br.Length)].Pos - br[i].Off);
        KvSet Kvs(int i) => br![KvRow(i, br.Length)].Kv;
        if (br is not null)
            RunRows(kv, (1u << 5) | (1u << 6) | (1u << 7), br.Length, i => [(uint)br[i].Len, Pos(i), (uint)_hd, (uint)_id, F(_lnEps), noBias, (uint)br[i].Off], 1, 1, 1,
                i => [_ak, _av, _aik, l.IdxKNormW!, l.IdxKNormB!, Kvs(i).K[l.Index]!, Kvs(i).V[l.Index]!, Kvs(i).IK[l.Index]!], gxOf: i => (uint)br[i].Len);
        else
        Run(kv, (1u << 5) | (1u << 6) | (1u << 7), [(uint)T, (uint)basePos, (uint)_hd, (uint)_id, F(_lnEps), noBias, 0u], (uint)T, 1, 1,
            _ak, _av, _aik, l.IdxKNormW!, l.IdxKNormB!, l.KCache!, l.VCache!, l.IKCache!);
        Sp("attn_kvstore");
        bool anySparse = (br is not null ? br.Any(r => r.Pos + r.Len > _topK) : basePos + T > _topK) && Mutant != NemoChonkVkMutant.IndexerOff;
        if (anySparse)
        {
            var ln = Kernel("nemochonk_layernorm", 4, 3);
            Run(ln, 1u << 3, [(uint)_hidden, F(_lnEps), noBias], (uint)T, 1, 1, _cur, l.IdxQNormW!, l.IdxQNormB!, _xn);
            Gemv(l.IdxQ!, _xn, _iq, T); LoraDense(l, S.IndexerQ, l.IdxQ!, _xn, _iq, T);             // on the LayerNormed input
            Gemv(l.IdxProj!, _cur, _iw, T); LoraDense(l, S.IndexerProj, l.IdxProj!, _cur, _iw, T);  // before the 1/sqrt scale
            // #2519: decode / small-row chunks use the LDS score-cache kernel (32 KB of LDS per workgroup, fine at one or a few rows); long prefill chunks keep the
            // 5-pass recompute kernel, whose 5 KB of LDS leaves the occupancy that many concurrent rows need.
            uint idxMut = Mutant == NemoChonkVkMutant.IndexerTopKHalved ? 1u : 0u;
            if (SplitIndexerTaken(T) && !_rowsPrefill)
            {
                // #2517 depth: the scores as 16-bit keys from many workgroups (256 keys each), then a one-workgroup selection that re-scores only the boundary bin in
                // exact F32. The one-workgroup kernel scores every visible key from 256 lanes: linear in the context and ~35x under the device's bandwidth at 16K.
                float iscale = 1f / MathF.Sqrt((float)_ih * _id);
                if (br is not null)
                {
                    uint[] IPush(int i) => [1u, Pos(i), (uint)_ih, (uint)_id, (uint)_topK, F(iscale), idxMut, (uint)_ikStride, (uint)i];
                    uint maxBlocks = (uint)br.Max(r => ((r.Pos + 1 + 1) / 2 + IndexerKeyWordsPerGroup - 1) / IndexerKeyWordsPerGroup);
                    RunRows(Kernel("nemochonk_indexer_keys", 4, 9), 1u << 3, br.Length, IPush, maxBlocks, 1, 1, i => [_iq, _iw, Kvs(i).IK[l.Index]!, _ikeys!]);
                    RunRows(Kernel("nemochonk_indexer_pick", 6, 9), (1u << 4) | (1u << 5), br.Length, IPush, 1, 1, 1, i => [_iq, _iw, Kvs(i).IK[l.Index]!, _ikeys!, _sel, _cnt]);
                }
                else
                {
                uint[] ipush = [(uint)T, (uint)basePos, (uint)_ih, (uint)_id, (uint)_topK, F(iscale), idxMut, (uint)_ikStride, 0u];
                uint blocks = (uint)(((basePos + T + 1) / 2 + IndexerKeyWordsPerGroup - 1) / IndexerKeyWordsPerGroup);
                Run(Kernel("nemochonk_indexer_keys", 4, 9), 1u << 3, ipush, blocks, (uint)T, 1, _iq, _iw, l.IKCache!, _ikeys!);
                Run(Kernel("nemochonk_indexer_pick", 6, 9), (1u << 4) | (1u << 5), ipush, (uint)T, 1, 1, _iq, _iw, l.IKCache!, _ikeys!, _sel, _cnt);
                }
                SplitIndexerDispatches++;
            }
            else
            {
            if (br is not null && !_rowsPrefill) throw new InvalidOperationException("nemochonk batched decode rows need the split indexer.");
            if (br is not null)
            {
                // Batched prefill segments (#2575): each segment runs the kernel its solo prefill would (every segment is longer than the cached-indexer row limit), on its own K-index cache.
                float isc = 1f / MathF.Sqrt((float)_ih * _id);
                var selSeg = Kernel(IndexerKernelName(br.Min(r => r.Len), s_indexerLegacy, _device.MaxComputeSharedMemorySize), 5, 8);
                RunRows(selSeg, (1u << 3) | (1u << 4), br.Length, i => [(uint)br[i].Len, Pos(i), (uint)_ih, (uint)_id, (uint)_topK, F(isc), idxMut, (uint)br[i].Off], 1, 1, 1,
                    i => [_iq, _iw, Kvs(i).IK[l.Index]!, _sel, _cnt], gxOf: i => (uint)br[i].Len);
            }
            else
            {
            var sel = Kernel(IndexerKernelName(T, s_indexerLegacy, _device.MaxComputeSharedMemorySize), 5, 8);
            Run(sel, (1u << 3) | (1u << 4),
                [(uint)T, (uint)basePos, (uint)_ih, (uint)_id, (uint)_topK, F(1f / MathF.Sqrt((float)_ih * _id)), idxMut, 0u],
                (uint)T, 1, 1, _iq, _iw, l.IKCache!, _sel, _cnt);
            }
            }
            Sp("attn_indexer");
        }
        float ascale = Mutant == NemoChonkVkMutant.MqaScaleByHeadDim ? 1f / _hd : 1f / MathF.Sqrt(_hd);
        uint[] apush = [(uint)T, (uint)basePos, (uint)_nh, (uint)_hd, F(ascale), (uint)_topK, anySparse ? 1u : 0u, 0u];
        bool mw = MqaMultiWaveFor(T, MqaMultiWave, _hd, _device.SubgroupSize, _device.MaxComputeSharedMemorySize);
        if (br is not null)
        {
            RunRows(Kernel(mw ? "nemochonk_mqa_mw" : "nemochonk_mqa", 6, 8), 1u << 5, br.Length, i => [(uint)br[i].Len, Pos(i), (uint)_nh, (uint)_hd, F(ascale), (uint)_topK, anySparse ? 1u : 0u, (uint)br[i].Off],
                (uint)_nh, 1, 1, i => [_aq, Kvs(i).K[l.Index]!, Kvs(i).V[l.Index]!, _sel, _cnt, _att], gyOf: i => (uint)br[i].Len);
            if (mw) MqaMultiWaveDispatches++;
        }
        else if (mw)
        {
            // #2517 depth: four waves per (head, row) instead of one, the indexer list staged in shared memory and P.V in one pass over the keys. Bit-identical.
            Run(Kernel("nemochonk_mqa_mw", 6, 8), 1u << 5, apush, (uint)_nh, (uint)T, 1, _aq, l.KCache!, l.VCache!, _sel, _cnt, _att);
            MqaMultiWaveDispatches++;
        }
        else Run(Kernel("nemochonk_mqa", 6, 8), 1u << 5, apush, (uint)_nh, (uint)T, 1, _aq, l.KCache!, l.VCache!, _sel, _cnt, _att);
        TraceBuf($"attn_out-{l.Index}", _att, T, _nh * _hd); Sp("attn_mqa");
        Gemv(l.Out, _att, _mix, T); LoraDense(l, S.AttnOutput, l.Out, _att, _mix, T); Sp("attn_out");
    }

    private void RecordDense(Layer l, int T)
    {
        GemvReluSite(l, S.FfnUp, l.Up!, _cur, _h, T); Sp("dense_up");
        Gemv(l.Down!, _h, _mix, T); LoraDense(l, S.FfnDown, l.Down!, _h, _mix, T); Sp("dense_down");
    }

    /// <summary>The expert selection (<c>_esel</c>, <c>_eselW</c>) and the latent down projection (<c>_x0</c>) of one MoE layer, both from the pre-mixer MoE read.</summary>
    private void RecordRouteAndLatentDown(Layer l, int T)
    {
        var expBias = Mutant == NemoChonkVkMutant.ExpertBiasIgnored ? ZeroBias() : l.ExpBias!;
        if (!RecordRouterWithLora(l, expBias, T))
        {
            if (SplitRouterTaken(T))
            {
                // #2517: the row scan in many workgroups into stored [T, E] logits, then a one-workgroup-per-token selection. The one-dispatch router scans 6.3 MB
                // from ONE workgroup (~70 GB/s).
                var mode = SplitRouterLogits;
                if (mode == NemoChonkSplitLogits.F32)
                {
                    // F32 logits in the one-dispatch router's own accumulation order (one subgroup per expert quad): bit-identical selection and weights.
                    uint lgMut = Mutant switch { NemoChonkVkMutant.SplitRouterScanDropTerm => 1u, NemoChonkVkMutant.SplitRouterScanQuadReversed => 2u, NemoChonkVkMutant.SplitRouterScanFmaReversed => 3u, _ => 0u };
                    var scan = Kernel("nemochonk_route_logits", 3, 2, lgMut);
                    Run(scan, 1u << 2, [(uint)_hidden, (uint)_E], (uint)((_E + 3) / 4), (uint)T, 1, l.RouterW!, _moeIn, _rlog);
                }
                else Gemv(l.Router!, _moeIn, _rlog, T, f32Out: mode == NemoChonkSplitLogits.F32Gemv);   // one workgroup per expert row, like every other projection
                SplitRouterDispatches++;
                var sel = Kernel(mode == NemoChonkSplitLogits.Activation ? "nemochonk_moe_route_sel" : "nemochonk_moe_route_sel32", 5, 4,
                    0u, 0u, Mutant == NemoChonkVkMutant.SplitRouterNeighbourLogit ? 1u : 0u);
                Run(sel, (1u << 3) | (1u << 4), [(uint)_hidden, (uint)_E, (uint)_K, F(_n.ExpertWeightsScale)], (uint)T, 1, 1,
                    _rlog, _dummy, expBias, _esel, _eselW);
            }
            else
            {
                var route = Kernel("nemochonk_moe_route", 5, 4);
                Run(route, (1u << 3) | (1u << 4), [(uint)_hidden, (uint)_E, (uint)_K, F(_n.ExpertWeightsScale)], (uint)T, 1, 1,
                    l.RouterW!, _moeIn, expBias, _esel, _eselW);
            }
        }
        Sp("moe_route");
        var ldIn = Mutant == NemoChonkVkMutant.LatentDownFromFfnRead ? _cur : _moeIn;
        Gemv(l.LatentDown!, ldIn, _x0, T); LoraDense(l, S.LatentDown, l.LatentDown!, ldIn, _x0, T); Sp("moe_latdown");
    }

    /// <summary>One MoE FFN; <paramref name="routed"/> is true when <see cref="RecordRouteAndLatentDown"/> already ran for this layer (before the mixer, #2517).</summary>
    private void RecordMoe(Layer l, int T, bool routed = false)
    {
        if (!routed) RecordRouteAndLatentDown(l, T);
        uint[] spec = [0, 0, 0, 0, 0, 0, 0, WeightMutant(l.UpExps!)];   // spec constant 7: MX_MUT in the MXFP4 kernels, Q8_MUT in the Q8_0 ones, KQ_MUT in the #2525 ones
        string wt = WtName(l.UpExps!.Qt);
        int ffe = l.SharedUp!.Out;
        if (GroupedEligible(l, T, ffe))
            RecordGroupedExperts(l, T, ffe);
        else
            RecordPerRowExperts(l, wt, spec, ffe, T);
        TraceBuf($"moe_routed_lat-{l.Index}", _rlat, T, _lat);   // Vulkan-only site: the routing-weighted expert sum, before the routed norm (#2501)
        if (CountSelectionOverlap && _rows is not null)
        {
            Flush();
            var raw = new float[(long)T * _K];
            _device.Download(_esel, raw);
            var set = new HashSet<uint>();
            for (int i = 0; i < raw.Length; i++) set.Add(BitConverter.SingleToUInt32Bits(raw[i]));
            SelectionPairs += raw.Length; SelectionDistinct += set.Count;
        }
        TraceIds($"moe_esel-{l.Index}", _esel, T, _K);
        TraceBuf($"moe_eselw-{l.Index}", _eselW, T, _K);           // their routing weights              // the routed expert ids [T, top-k] as float values (test evidence of the routing)
        var latIn = _rlat;
        if (Mutant != NemoChonkVkMutant.NoRoutedNorm)
        {
            var rn = Kernel("nemochonk_rmsnorm", 3, 2);
            Run(rn, 1u << 2, [(uint)_lat, F(_eps)], (uint)T, 1, 1, _rlat, l.RoutedNorm!, _rlatN);
            latIn = _rlatN;
        }
        Sp("moe_rnorm");
        Gemv(l.LatentUp!, latIn, _routed, T); LoraDense(l, S.LatentUp, l.LatentUp!, latIn, _routed, T); Sp("moe_latup");   // after the routed RMSNorm
        GemvReluSite(l, S.SharedUp, l.SharedUp, _cur, _sh, T); Sp("shared_up");
        RecordSharedDown(l, T); Sp("shared_down");
    }

    /// <summary>The routed experts as one GEMV per (token, slot) row (decode, the BF16 / F32 arms, Q8_0 banks, expert-site LoRA).</summary>
    private void RecordPerRowExperts(Layer l, string wt, uint[] spec, int ffe, int T)
    {
        bool mxDec = MxDecodeKernels && _opt.Activation == NemoChonkVkActivation.F16 && wt == "mxfp4" && l.DownExps!.Qt == QuantizationType.MXFP4
            && _K <= 16 && _lat % 32 == 0 && ffe % 32 == 0 && ffe % MxUpRowsPerGroup == 0 && _lat % MxDownRowsPerGroup == 0 && (_lat >> 5) * MxUpRowsPerGroup <= 1024;
        if (!RecordExpertUpWithLora(l, wt, spec, ffe, T))
        {
            if (mxDec)
            {
                // #2517: one lane per MXFP4 block (nemochonk_moe_mx_dec.glsl), F16 arm.
                uint[] ms = [(uint)MxUpRowsPerGroup, 0, 0, 0, 0, 0, 0, spec[7]];
                MxDecDispatches++;
                var upd = Kernel("nemochonk_moe_up_mxfp4_dec", 4, 4, ms);
                Run(upd, 1u << 2, [(uint)ffe, (uint)_lat, (uint)_K, Mutant == NemoChonkVkMutant.NoReluClamp ? 1u : 0u], (uint)(ffe / MxUpRowsPerGroup), (uint)(T * _K), 1,
                    l.UpExps!.Buf, _x0, _eh, _esel);
            }
            else
            {
            var up = ExpertKernel("nemochonk_moe_up_", l.UpExps!, 4, 4);
            Run(up, 1u << 2, [(uint)ffe, (uint)_lat, (uint)_K, Mutant == NemoChonkVkMutant.NoReluClamp ? 1u : 0u], (uint)ffe, (uint)(T * _K), 1,
                WithGrid(l.UpExps!, l.UpExps!.Buf, _x0, _eh, _esel));
            }
        }
        Sp("moe_exp_up");
        string dwt = WtName(l.DownExps!.Qt);
        if (!RecordExpertDownWithLora(l, dwt, spec, ffe, T))
        {
            if (mxDec)
            {
                uint[] ms = [(uint)MxDownRowsPerGroup, 0, 0, 0, 0, 0, 0, spec[7]];
                MxDecDispatches++;
                var dd = Kernel("nemochonk_moe_down_mxfp4_dec", 5, 4, ms);
                {
                    bool swap = Mutant == NemoChonkVkMutant.Mxfp4DecSwapSelBindings;   // host mutant: the two [T, K] selection buffers in the wrong binding order
                    Run(dd, 1u << 2, [(uint)_lat, (uint)ffe, (uint)_K, 0u], (uint)(_lat / MxDownRowsPerGroup), (uint)T, 1, l.DownExps.Buf, _eh, _rlat, swap ? _eselW : _esel, swap ? _esel : _eselW);
                }
            }
            else
            {
            var down = ExpertKernel("nemochonk_moe_down_", l.DownExps, 5, 3);
            Run(down, 1u << 2, [(uint)_lat, (uint)ffe, (uint)_K], (uint)_lat, (uint)T, 1, WithGrid(l.DownExps, l.DownExps.Buf, _eh, _rlat, _esel, _eselW));
            }
        }
        Sp("moe_exp_down");
    }

    // ───────────────────────────── lifetime ─────────────────────────────

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_fwdLock)
        {
            _disposed = true;
            DisposePools();
        }
        foreach (var k in _kernels.Values) k.Dispose();
        _kernels.Clear();
        _submit.Dispose();
        _ts?.Dispose();
        _logits?.Dispose();
        DisposeLora();
        DisposeGrouped();
        DisposeCodebooks();
        foreach (var g in _dGemm.Values) g?.Dispose();
        foreach (var b in _owned) b.Dispose();
        _owned.Clear();
        var mats = new List<Mat?> { _embed, _output };
        var bufs = new List<VulkanDevice.Buffer?> { _outputNorm };
        foreach (var l in _layers)
        {
            mats.AddRange([l.Q, l.K, l.V, l.Out, l.Gate, l.Alpha, l.Beta, l.IdxQ, l.IdxK, l.IdxProj, l.Up, l.Down, l.LatentDown, l.LatentUp, l.SharedUp, l.SharedDown, l.UpExps, l.DownExps]);
            bufs.AddRange([l.AttnNorm, l.Conv1d, l.SsmA, l.DtBias, l.SsmNorm, l.IdxQNormW, l.IdxQNormB, l.IdxKNormW, l.IdxKNormB, l.FfnNorm, l.PreExpNorm, l.ExpBias, l.RoutedNorm, l.RouterW]);
        }
        foreach (var m in mats) m?.Buf.Dispose();
        foreach (var b in bufs) b?.Dispose();
        GC.SuppressFinalize(this);
    }
}
