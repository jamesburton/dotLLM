using System.Buffers.Binary;
using DotLLM.Core.Attention;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Qwen4-Exp QSA (query-sparse attention) device kernels (issue #819): indexer-key pooling, block scoring, exact top-k block
/// selection and the gather attention over the selected blocks. Semantics are the CPU oracle's
/// (<see cref="DotLLM.Cpu.Kernels.Qwen4ExpQsa"/>): block <c>b</c> pools raw keys <c>R*b..R*b+R-1</c> (mean, RMSNorm, RoPE at <c>R*b</c>);
/// a query at position <c>p</c> scores its <c>floor((p+1)/R)</c> complete blocks with <c>sum_h relu(q_h . k_b) / sqrt(D)</c>, keeps the top
/// <c>budget</c> blocks (ties to the lower index) and attends their tokens plus the tail of the incomplete block. Queries with at most
/// <c>budget</c> complete blocks attend densely and skip scoring.
/// </summary>
public sealed class Qwen4ExpQsaKernels : IDisposable, IVulkanKvF16Writer, IVulkanBlockKvQ8Writer
{
    private const int PoolPcBytes = 10 * 4;
    private const int RingWritePcBytes = 5 * 4;
    private const int ScorePcBytes = 9 * 4;
    private const int SelectPcBytes = 6 * 4;
    private const int AttnPcBytes = 11 * 4;
    private const int MergePcBytes = 4 * 4;
    private const int DensePcBytes = 6 * 4;
    private const int Q8ConvertPcBytes = 2 * 4;

    /// <summary>Key tokens per scoring workgroup tile (matches the shader).</summary>
    public const int ScoreTileBlocks = 128;

    private sealed class Stage : IDisposable
    {
        public readonly VulkanModule Module;
        public readonly ComputePipeline Pipeline;
        public readonly nint Pool;
        public readonly DescriptorSetCache Cache;
        private readonly VulkanDevice _device;

        public Stage(VulkanDevice device, string spvDir, string name, int buffers, int pcBytes)
        {
            _device = device;
            string path = Path.Combine(spvDir, name + ".spv");
            if (!File.Exists(path))
                throw new FileNotFoundException($"Vulkan SPIR-V not found: {path}. Run native/vulkan/build.sh after installing the Vulkan SDK.");
            Module = VulkanModule.LoadFromFile(device, path);
            try
            {
                Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[buffers];
                for (int i = 0; i < buffers; i++) bindings[i] = new VkDescriptorBinding((uint)i);
                Pipeline = Module.CreateComputePipeline("main", bindings, (uint)pcBytes);
            }
            catch { Module.Dispose(); throw; }
            Pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: (uint)buffers);
            Cache = new DescriptorSetCache(device, Pool, Pipeline, buffersPerSet: buffers);
        }

        public unsafe void Dispatch(nint cmd, ReadOnlySpan<nint> buffers, ReadOnlySpan<byte> pc, uint gx, uint gy)
        {
            nint set = Cache.GetOrCreate(buffers);
            VulkanApi.vkCmdBindPipeline(cmd, VkPipelineBindPoint.Compute, Pipeline.Pipeline);
            VulkanApi.vkCmdBindDescriptorSets(cmd, VkPipelineBindPoint.Compute, Pipeline.Layout, 0, 1, set, 0, 0);
            fixed (byte* p = pc)
                VulkanApi.vkCmdPushConstants(cmd, Pipeline.Layout, VkShaderStageFlags.Compute, 0, (uint)pc.Length, (nint)p);
            VulkanApi.vkCmdDispatch(cmd, gx, gy, 1);
        }

        public void Dispose()
        {
            if (Pool != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, Pool, 0);
            Pipeline.Dispose();
            Module.Dispose();
        }
    }

    private const int ConvertPcBytes = 2 * 4;

    /// <summary>
    /// The TurboQuant twin of the gather (#2299, <c>qsa_attention_kvtq</c>): the F32 body with <c>kv_load.glsl</c>'s <c>KV_TQ</c> loader. Its pipeline is
    /// specialised for one <see cref="TurboQuantLayout"/> (bits, code stride, norm format, head-dim log2) and binds the norms and centroids at 12-14, so it
    /// is created per layout by <see cref="EnableTurboQuant"/> instead of at load.
    /// </summary>
    private sealed class TqStage : IDisposable
    {
        public readonly TurboQuantLayout Layout;
        private readonly VulkanModule _module;
        private readonly ComputePipeline _pipeline;
        private readonly nint _pool;
        private readonly DescriptorSetCache _cache;
        private readonly VulkanDevice _device;

        public TqStage(VulkanDevice device, string spvDir, TurboQuantLayout layout, string shader = "qsa_attention_kvtq", ReadOnlySpan<uint> spec = default,
            int bodyBuffers = 6, int pcBytes = AttnPcBytes)
        {
            _device = device; Layout = layout;
            TqKvTwin.Require(VulkanKvStorage.Tq, layout);
            string path = Path.Combine(spvDir, shader + ".spv");
            if (!File.Exists(path)) throw new FileNotFoundException($"Vulkan SPIR-V not found: {path}. Run native/vulkan/build.sh after installing the Vulkan SDK.");
            _module = VulkanModule.LoadFromFile(device, path);
            try
            {
                _pipeline = TqKvTwin.CreatePipeline(_module, bodyBuffers, (uint)pcBytes, layout, 0, spec);
                _pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: (uint)(bodyBuffers + TqKvTwin.ExtraBuffers));
                _cache = TqKvTwin.CreateCache(device, _pool, _pipeline, bodyBuffers, layout);
            }
            catch { _module.Dispose(); throw; }
        }

        public unsafe void Dispatch(nint cmd, ReadOnlySpan<nint> buffers, TqKvOperands operands, ReadOnlySpan<byte> pc, uint gx, uint gy)
        {
            nint set = TqKvTwin.GetSet(_cache, buffers, Layout, operands);
            VulkanApi.vkCmdBindPipeline(cmd, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
            VulkanApi.vkCmdBindDescriptorSets(cmd, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);
            fixed (byte* p = pc)
                VulkanApi.vkCmdPushConstants(cmd, _pipeline.Layout, VkShaderStageFlags.Compute, 0, (uint)pc.Length, (nint)p);
            VulkanApi.vkCmdDispatch(cmd, gx, gy, 1);
        }

        public nint PipelineHandle => _pipeline.Pipeline;
        public void ResetCache() => _cache.Reset();

        public void Dispose()
        {
            if (_pool != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _pool, 0);
            _pipeline.Dispose();
            _module.Dispose();
        }
    }

    private TqStage? _tqAttn;
    private TqStage? _tqGqa;
    private TqStage? _tqDense;
    private TqStage? _tqCm;

    /// <summary>
    /// #2299 V3: sparse prefill sub-chunks (16 or more rows) over a TurboQuant cache take the cooperative-matrix gather with in-tile code decode
    /// (<c>qsa_attention_cm_kvtq</c>) instead of the per-head scalar twin. <c>DOTLLM_VK_QSA_CM_TQ=0</c> restores the scalar twin (A/B and fallback).
    /// </summary>
    public static bool CoopmatGatherTq { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_QSA_CM_TQ") != "0";

    /// <summary>Test hook: dispatches of the TurboQuant cooperative-matrix gather (a subset of <see cref="TqAttentionDispatches"/>).</summary>
    public long TqCoopmatDispatches { get; private set; }
    /// <summary>
    /// #2299 V3: decode / verify rows over a TurboQuant cache read every listed K / V row once per KV head (<c>qsa_attention_gqa_kvtq</c>, codes decoded in registers
    /// through a shared-memory centroid table) instead of once per query head. <c>DOTLLM_VK_QSA_GQA_TQ=0</c> restores the per-head scalar twin (A/B and fallback).
    /// </summary>
    public static bool GqaGatherTq { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_QSA_GQA_TQ") != "0";

    /// <summary>True when the grouped TurboQuant gather exists for the layout this set was enabled for (4 or 8 bits, head dim 256).</summary>
    public bool TqGqaSupported => _tqGqa is not null;
    private VulkanDevice? _device;

    /// <summary>True when the TurboQuant gather twin exists (<see cref="EnableTurboQuant"/> ran).</summary>
    public bool TurboQuantSupported => _tqAttn is not null;

    /// <summary>The layout the TurboQuant twin is specialised for (null before <see cref="EnableTurboQuant"/>).</summary>
    public TurboQuantLayout? TurboQuantLayout => _tqAttn?.Layout;

    /// <summary>Test hook: dispatches of the TurboQuant gather twin.</summary>
    public long TqAttentionDispatches { get; private set; }

    /// <summary>Test hook: dispatches of the grouped TurboQuant gather (a subset of <see cref="TqAttentionDispatches"/>).</summary>
    public long TqGqaDispatches { get; private set; }

    /// <summary>Diagnostics only: the raw pipeline of the TurboQuant gather twin (for <c>VulkanDevice.GetShaderStatisticsAmd</c>); 0 when absent.</summary>
    internal nint TqPipelineHandle => _tqAttn?.PipelineHandle ?? 0;

    /// <summary>
    /// Builds the TurboQuant gather twin for <paramref name="layout"/> (#2299), replacing one built for another layout. Must not run while a forward is
    /// recording. Throws when <c>qsa_attention_kvtq.spv</c> is missing; the caller then refuses the request.
    /// </summary>
    public void EnableTurboQuant(string spvDir, TurboQuantLayout layout)
    {
        var device = _device ?? throw new InvalidOperationException("The kernel set was not created by Create.");
        if (_tqAttn is { } have && have.Layout == layout) return;
        var made = new TqStage(device, spvDir, layout);
        _tqAttn?.Dispose();
        _tqAttn = made;
        _tqGqa?.Dispose();
        _tqGqa = null;
        _tqDense?.Dispose();
        _tqDense = null;
        _tqCm?.Dispose();
        _tqCm = null;
        if (layout.HeadDim == 256 && VulkanFlashAttentionCoopmatKernel.SupportsDevice(device) && File.Exists(Path.Combine(spvDir, "qsa_attention_cm_kvtq.spv")))
            _tqCm = new TqStage(device, spvDir, layout, "qsa_attention_cm_kvtq");
        if (layout.HeadDim == 256 && layout.MseBits is 4 or 8 && device.SubgroupSize == 64 && VulkanFlashAttentionCoopmatKernel.SupportsDevice(device)
            && File.Exists(Path.Combine(spvDir, "qsa_dense_flash_kvtq_nosplit.spv")))
            _tqDense = new TqStage(device, spvDir, layout, "qsa_dense_flash_kvtq_nosplit", default, 4, DensePcBytes);
        if (layout.HeadDim == 256 && layout.MseBits is 4 or 8 && device.SubgroupSize == 64 && File.Exists(Path.Combine(spvDir, "qsa_attention_gqa_kvtq.spv")))
            _tqGqa = new TqStage(device, spvDir, layout, "qsa_attention_gqa_kvtq", [8u]);
    }

    private readonly Stage _pool, _ringWrite, _score, _select, _attn, _merge;
    private readonly Stage? _attn16, _convert, _attnCm;
    // #2239 P1 / #2254: optional stages, keyed by SPIR-V name (absent blob = feature off).
    private readonly Dictionary<string, Stage> _opt;
    private bool _disposed;

    private Qwen4ExpQsaKernels(Stage pool, Stage ringWrite, Stage score, Stage select, Stage attn, Stage merge, Stage? attn16, Stage? convert, Stage? attnCm,
        Dictionary<string, Stage> opt)
    { _pool = pool; _ringWrite = ringWrite; _score = score; _select = select; _attn = attn; _merge = merge; _attn16 = attn16; _convert = convert; _attnCm = attnCm; _opt = opt; }

    private Stage? Opt(string name) => _opt.TryGetValue(name, out var st) ? st : null;

    /// <summary>Diagnostics only: the raw pipeline of an optional stage (e.g. for <c>VulkanDevice.GetShaderStatisticsAmd</c>); 0 when absent.</summary>
    internal nint OptionalPipelineHandle(string name) => Opt(name)?.Pipeline.Pipeline ?? 0;

    /// <summary>
    /// Dense causal flash attention below the QSA budget for narrow (F16 / Q8_0) caches (#2239 P1, <c>qsa_dense_flash_*</c>): 64 query rows per workgroup,
    /// K/V tiles staged once per workgroup, output written normalised (no split partials or merge pass). On by default; <c>DOTLLM_VK_QWEN4EXP_DENSE_FLASH=0</c>
    /// at startup (or setting this to 0) restores the gather kernel for every dense query (A/B and fallback). Other values pick a kernel variant
    /// (<see cref="DenseFlashShader"/>; 2 = the hi/lo Q split, the KL probe arm).
    /// </summary>
    public static int DenseFlash { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_QWEN4EXP_DENSE_FLASH"), out int df) ? df : 1;

    /// <summary>Smallest query count that takes the dense flash kernel (decode and verify rows keep the gather kernel, which splits the KV range).</summary>
    public const int DenseFlashMinQueries = 16;

    /// <summary>Test hook: dispatches of the dense flash kernel.</summary>
    public long DenseFlashDispatches { get; private set; }

    /// <summary>Test hook: dispatches of the TurboQuant dense flash kernel (a subset of <see cref="DenseFlashDispatches"/>).</summary>
    public long TqDenseFlashDispatches { get; private set; }

    /// <summary>True when the dense flash kernel exists for <paramref name="storage"/> (and <paramref name="variant"/>) on this device (subgroup size 64, cooperative matrices).</summary>
    public bool DenseFlashSupported(VulkanKvStorage storage, int variant = 1)
        => storage == VulkanKvStorage.Tq ? DenseFlashTq && _tqDense is not null
            : storage is VulkanKvStorage.F16 or VulkanKvStorage.Q8_0 && Opt(DenseFlashShader(storage, variant)) is not null;

    /// <summary>
    /// #2299 V3: dense prefill chunks over a TurboQuant cache take the flash kernel with in-tile code decode (<c>qsa_dense_flash_kvtq_nosplit</c>) instead of the per-head
    /// scalar twin. <c>DOTLLM_VK_QWEN4EXP_DENSE_FLASH_TQ=0</c> restores the scalar twin (A/B and fallback).
    /// </summary>
    public static bool DenseFlashTq { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_QWEN4EXP_DENSE_FLASH_TQ") != "0";

    internal static readonly string[] DenseFlashShaders =
    [
        "qsa_dense_flash_f16kv", "qsa_dense_flash_f16kv_bc32", "qsa_dense_flash_f16kv_nosplit", "qsa_dense_flash_f16kv_nosplit_bc32",
        "qsa_dense_flash_q8kv", "qsa_dense_flash_q8kv_nosplit", "qsa_dense_flash_q8kv_nosplit_bc32",
    ];

    /// <summary>
    /// The SPIR-V of dense flash <paramref name="variant"/>: 1 = the default (plain f16 QK^T, 16-key tiles: llama.cpp's UMA hd256 shape, 242 VGPRs, no
    /// spill), 2 = the hd256 hi/lo Q split (KL-equivalent on this model but 256 VGPRs + scratch spill, ~3x slower), 3 = split with 32-key tiles, 4 = plain with
    /// 32-key tiles (the tiling control: 1.4x slower). Q8_0 has 1, 2 and 4.
    /// </summary>
    internal static string DenseFlashShader(VulkanKvStorage storage, int variant)
    {
        string kv = storage == VulkanKvStorage.Q8_0 ? "q8kv" : "f16kv";
        return variant switch
        {
            2 => $"qsa_dense_flash_{kv}",
            3 => $"qsa_dense_flash_{kv}_bc32",
            4 => $"qsa_dense_flash_{kv}_nosplit_bc32",
            _ => $"qsa_dense_flash_{kv}_nosplit",
        };
    }

    private int _ixRowsPerWg = 1;

    /// <summary>
    /// #2239 decode depth: at one row the BF16 indexer k / q projections run as one dispatch of <c>qsa_bf16_gemv2_f32</c> (subgroup per row,
    /// 16-byte loads) instead of two generic BF16 GEMVs. <c>DOTLLM_VK_QSA_IXGEMV2=0</c> restores the generic path.
    /// </summary>
    public static bool IndexerGemv2 { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_QSA_IXGEMV2") != "0";

    /// <summary>Dispatches of the fused indexer projection (test hook).</summary>
    public long IndexerGemv2Dispatches { get; private set; }

    /// <summary>True when <see cref="RecordIndexerProjections"/> serves BF16 weights of this width.</summary>
    public bool IndexerGemv2Supported(int inputDim) => IndexerGemv2 && (inputDim & 7) == 0 && Opt("qsa_bf16_gemv2_f32") is not null;

    /// <summary>
    /// One-row BF16 projections <c>yk = Wk x</c> (<paramref name="mk"/> rows) and, when <paramref name="wq"/> is given, <c>yq = Wq x</c>
    /// (<paramref name="mq"/> rows), both over row 0 of <paramref name="x"/>, in one dispatch.
    /// </summary>
    public void RecordIndexerProjections(nint cmd, VulkanDevice.Buffer wk, VulkanDevice.Buffer x, VulkanDevice.Buffer yk, int mk,
        VulkanDevice.Buffer? wq, VulkanDevice.Buffer? yq, int mq, int inputDim)
    {
        var st = Opt("qsa_bf16_gemv2_f32") ?? throw new InvalidOperationException("qsa_bf16_gemv2_f32.spv is not available.");
        if ((inputDim & 7) != 0) throw new ArgumentOutOfRangeException(nameof(inputDim), "the fused indexer GEMV needs K % 8 == 0.");
        int mb = wq is null ? 0 : mq;
        Span<byte> pc = stackalloc byte[12];
        U(pc, 0, (uint)mk); U(pc, 1, (uint)mb); U(pc, 2, (uint)inputDim);
        IndexerGemv2Dispatches++;
        st.Dispatch(cmd, [wk.Handle, (wq ?? wk).Handle, x.Handle, yk.Handle, (yq ?? yk).Handle], pc,
            (uint)((mk + mb + _ixRowsPerWg - 1) / _ixRowsPerWg), 1);
    }

    /// <summary>
    /// #2239 decode depth: block scoring with 32-block tiles and the pooled key loaded once per lane for all heads (<c>qsa_score_f32_v2</c>).
    /// <c>DOTLLM_VK_QSA_SCORE_V2=0</c> restores v1.
    /// </summary>
    public static bool ScoreV2 { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_QSA_SCORE_V2") != "0";

    /// <summary>Blocks per workgroup of <c>qsa_score_f32_v2</c> (must match its TILE_BLOCKS).</summary>
    public const int ScoreV2TileBlocks = 32;

    /// <summary>
    /// #2239 decode depth: the top-k select with its bin search and output prefix as workgroup prefix sums (<c>qsa_select_f32_v2</c>) instead of
    /// thread-0 loops. Same algorithm and integer sums, so the selected set is bit-identical. <c>DOTLLM_VK_QSA_SELECT_V2=0</c> restores v1.
    /// </summary>
    public static bool SelectV2 { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_QSA_SELECT_V2") != "0";

    /// <summary>
    /// #2239 decode depth: decode / verify rows (fewer than <see cref="CoopmatMinQueries"/>) over an F16 cache read every listed K / V row once per
    /// KV head (<c>qsa_attention_gqa_f16kv</c>) instead of once per query head. <c>DOTLLM_VK_QSA_GQA=0</c> restores the per-head gather.
    /// </summary>
    public static bool GqaGather { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_QSA_GQA") != "0";

    /// <summary>Largest KV split count of the grouped gather (sizes the partial scratch).</summary>
    public const int GqaMaxSplits = 64;

    /// <summary>Workgroups the grouped gather aims for per sub-chunk (splits = target / (queries x KV heads), clamped to 1..<see cref="GqaMaxSplits"/>).</summary>
    public static int GqaTargetWorkgroups { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_QSA_GQA_TARGET_WG"), out int gw) && gw > 0 ? gw : 128;

    /// <summary>Dispatches of the grouped gather (test hook).</summary>
    public long GqaAttentionDispatches { get; private set; }

    /// <summary>True when <see cref="RecordAttention"/> takes the grouped gather for this shape.</summary>
    public bool UsesGqaGather(VulkanKvStorage kvStorage, int qCount, int numHeads, int numKvHeads, int headDim)
        => GqaGather && (kvStorage == VulkanKvStorage.F16 && Opt("qsa_attention_gqa_f16kv") is not null
                         || kvStorage == VulkanKvStorage.Tq && GqaGatherTq && _tqGqa is not null) && headDim == 256
           && numKvHeads > 0 && numHeads % numKvHeads == 0 && numHeads / numKvHeads <= 8
           && qCount < CoopmatMinQueries;   // decode / verify rows only (tested to 15); larger sub-chunks keep the coopmat or per-head gather

    /// <summary>Fewest keys a split of the grouped gather gets (one 64-key tile): more splits only add merge work.</summary>
    public static int GqaMinKeysPerSplit { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_QSA_GQA_MIN_KEYS"), out int mk) && mk > 0 ? mk : 64;

    /// <summary>
    /// KV splits of the grouped gather for a sub-chunk of <paramref name="qCount"/> queries whose longest key list is <paramref name="maxKeys"/>:
    /// target / (queries x KV heads) workgroups, at least <see cref="GqaMinKeysPerSplit"/> keys per split, clamped to 1..<see cref="GqaMaxSplits"/>.
    /// </summary>
    public static int GqaSplitsFor(int qCount, int numKvHeads, int maxKeys = int.MaxValue)
    {
        int byWg = (GqaTargetWorkgroups + qCount * numKvHeads - 1) / (qCount * numKvHeads);
        int byKeys = (int)Math.Min(int.MaxValue, ((long)maxKeys + GqaMinKeysPerSplit - 1) / GqaMinKeysPerSplit);
        return Math.Clamp(Math.Min(byWg, byKeys), 1, GqaMaxSplits);
    }

    /// <summary>True when the Q8_0 K/V gather kernels and the Q8_0 convert kernel were all found (#2254).</summary>
    public bool Q8Supported => Opt("qsa_attention_q8kv") is not null && Opt("convert_f32_to_q8_0_kv_range") is not null;

    /// <summary>Test hook: dispatches of the Q8_0 convert kernel.</summary>
    public long Q8ConvertDispatches { get; private set; }

    /// <summary>
    /// Cooperative-matrix gather attention (#1356, <c>qsa_attention_cm_f16kv</c>): one 16-row matrix tile per GQA group, F16 K/V, head_dim 256.
    /// <c>DOTLLM_VK_QSA_CM=0</c> at startup (or setting this) restores the scalar gather kernel for A/B.
    /// </summary>
    public static bool CoopmatGather { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_QSA_CM") != "0";

    /// <summary>Smallest query count of a sub-chunk that takes the cooperative-matrix gather (decode and short verify rows keep the scalar kernel).</summary>
    public const int CoopmatMinQueries = 16;

    /// <summary>Test hook: dispatches of the cooperative-matrix gather attention kernel.</summary>
    public long CoopmatAttentionDispatches { get; private set; }

    /// <summary>True when the cooperative-matrix gather pipeline was created.</summary>
    public bool CoopmatSupported => _attnCm is not null;

    /// <summary>True when the F16 K/V gather kernel and the F32-to-F16 convert kernel were both found (issue #437).</summary>
    public bool F16Supported => _attn16 is not null && _convert is not null;

    /// <summary>Test hook: dispatches of the F16-KV gather attention kernel.</summary>
    public long F16AttentionDispatches { get; private set; }

    /// <summary>Test hook: dispatches of the F32-to-F16 convert kernel.</summary>
    public long ConvertDispatches { get; private set; }

    /// <summary>Loads the five <c>qsa_*_f32.spv</c> blobs from <paramref name="spvDir"/>.</summary>
    public static Qwen4ExpQsaKernels Create(VulkanDevice device, string spvDir)
    {
        var made = new List<Stage>();
        int ixRowsPerWg = 1;
        try
        {
            Stage Make(string n, int b, int pc) { var s = new Stage(device, spvDir, n, b, pc); made.Add(s); return s; }
            var pool = Make("qsa_pool_ring", 4, PoolPcBytes); var ringWrite = Make("qsa_ring_write", 2, RingWritePcBytes); var score = Make("qsa_score_f32", 3, ScorePcBytes);
            var select = Make("qsa_select_f32", 2, SelectPcBytes); var attn = Make("qsa_attention_f32", 6, AttnPcBytes);
            var merge = Make("qsa_merge_f32", 3, MergePcBytes);
            // The F16 twins are optional: a missing blob only disables the F16 KV option.
            Stage? attn16 = null, convert = null, attnCm = null;
            if (File.Exists(Path.Combine(spvDir, "qsa_attention_f16kv.spv"))
                && File.Exists(Path.Combine(spvDir, "convert_f32_to_f16_range.spv")))
            {
                attn16 = Make("qsa_attention_f16kv", 6, AttnPcBytes);
                convert = Make("convert_f32_to_f16_range", 2, ConvertPcBytes);
                if (VulkanFlashAttentionCoopmatKernel.SupportsDevice(device) && File.Exists(Path.Combine(spvDir, "qsa_attention_cm_f16kv.spv")))
                    attnCm = Make("qsa_attention_cm_f16kv", 6, AttnPcBytes);
            }
            var opt = new Dictionary<string, Stage>();
            void MakeOpt(string n, int b, int pc) { if (File.Exists(Path.Combine(spvDir, n + ".spv"))) opt[n] = Make(n, b, pc); }
            MakeOpt("qsa_attention_q8kv", 6, AttnPcBytes);
            MakeOpt("qsa_select_f32_v2", 2, SelectPcBytes);
            MakeOpt("qsa_score_f32_v2", 3, ScorePcBytes);
            MakeOpt("qsa_bf16_gemv2_f32", 5, 3 * 4);
            ixRowsPerWg = Math.Max(1, 256 / Math.Max(1, (int)device.SubgroupSize));
            // The grouped gather bakes 32 lanes per key into a 64-lane subgroup (two key slots per wave).
            if (device.SubgroupSize == 64) MakeOpt("qsa_attention_gqa_f16kv", 6, AttnPcBytes);
            MakeOpt("convert_f32_to_q8_0_kv_range", 2, Q8ConvertPcBytes);
            if (VulkanFlashAttentionCoopmatKernel.SupportsDevice(device))
            {
                MakeOpt("qsa_attention_cm_q8kv", 6, AttnPcBytes);
                // The dense flash kernels bake a 64-lane subgroup into their row / lane mapping.
                if (device.SubgroupSize == 64)
                    foreach (var n in DenseFlashShaders)
                        MakeOpt(n, 4, DensePcBytes);
            }
            return new Qwen4ExpQsaKernels(pool, ringWrite, score, select, attn, merge, attn16, convert, attnCm, opt) { _ixRowsPerWg = ixRowsPerWg, _device = device };
        }
        catch { foreach (var s in made) s.Dispose(); throw; }
    }

    /// <summary>Drops every cached descriptor set (call after re-creating scratch buffers).</summary>
    public void InvalidateDescriptorCache()
    {
        _pool.Cache.Reset(); _ringWrite.Cache.Reset(); _score.Cache.Reset(); _select.Cache.Reset(); _attn.Cache.Reset(); _merge.Cache.Reset();
        _attn16?.Cache.Reset(); _convert?.Cache.Reset(); _attnCm?.Cache.Reset();
        _tqAttn?.ResetCache();
        _tqGqa?.ResetCache();
        _tqDense?.ResetCache();
        _tqCm?.ResetCache();
        foreach (var st in _opt.Values) st.Cache.Reset();
    }

    private static void U(Span<byte> pc, int i, uint v) => BinaryPrimitives.WriteUInt32LittleEndian(pc[(i * 4)..], v);
    private static void F(Span<byte> pc, int i, float v) => BinaryPrimitives.WriteSingleLittleEndian(pc[(i * 4)..], v);

    /// <summary>Rows of the per-sequence raw-key ring (#2306): positions <c>p</c> live in slot <c>p % RingRows</c>. Only the incomplete block's rows are read back.</summary>
    public const int RingRows = 64;

    /// <summary>
    /// Pools blocks <c>firstBlock .. firstBlock+numBlocks-1</c> into <paramref name="pooled"/> <c>[blocks, dim]</c> (F16): mean of the block's raw keys, RMSNorm with
    /// <paramref name="gamma"/>, NeoX RoPE (leading <paramref name="ropeDim"/> dims) at the block's first position. A raw row at position <c>p</c> is read from
    /// <paramref name="chunk"/> (<c>[rows, dim]</c>, row 0 at <paramref name="chunkFirst"/>) when <c>p &gt;= chunkFirst</c>, else from <paramref name="ring"/> at float
    /// offset <paramref name="ringBase"/> (slot <c>p % RingRows</c>).
    /// </summary>
    public void RecordPool(nint cmd, VulkanDevice.Buffer ring, long ringBase, VulkanDevice.Buffer chunk, int chunkFirst, VulkanDevice.Buffer gamma, VulkanDevice.Buffer pooled,
        int firstBlock, int numBlocks, int dim, int ropeDim, int blockSize, float eps, float theta)
    {
        if (numBlocks <= 0) return;
        if (dim > 512) throw new ArgumentOutOfRangeException(nameof(dim), "indexer key width above 512 is not supported.");
        if ((dim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(dim), "F16 pooled keys need an even indexer width.");
        Span<byte> pc = stackalloc byte[PoolPcBytes];
        U(pc, 0, (uint)firstBlock); U(pc, 1, (uint)numBlocks); U(pc, 2, (uint)dim); U(pc, 3, (uint)ropeDim);
        U(pc, 4, (uint)blockSize); F(pc, 5, eps); F(pc, 6, theta); U(pc, 7, (uint)chunkFirst); U(pc, 8, (uint)ringBase); U(pc, 9, RingRows);
        _pool.Dispatch(cmd, [ring.Handle, chunk.Handle, gamma.Handle, pooled.Handle], pc, (uint)numBlocks, 1);
    }

    /// <summary>Writes the last <c>min(rows, RingRows)</c> raw keys of <paramref name="chunk"/> (<c>[rows, dim]</c>, row 0 at <paramref name="chunkFirst"/>) into the ring slots <c>p % RingRows</c>.</summary>
    public void RecordRingWrite(nint cmd, VulkanDevice.Buffer chunk, VulkanDevice.Buffer ring, long ringBase, int chunkFirst, int rows, int dim)
    {
        if (rows <= 0) return;
        Span<byte> pc = stackalloc byte[RingWritePcBytes];
        U(pc, 0, (uint)chunkFirst); U(pc, 1, (uint)rows); U(pc, 2, (uint)dim); U(pc, 3, (uint)ringBase); U(pc, 4, RingRows);
        long n = (long)Math.Min(rows, RingRows) * dim;
        _ringWrite.Dispatch(cmd, [chunk.Handle, ring.Handle], pc, (uint)((n + 127) / 128), 1);
    }

    /// <summary>Scores the complete blocks of queries <c>qBase .. qBase+qCount-1</c> whose block count exceeds the budget (others untouched).</summary>
    /// <remarks><c>maxBlocks</c> is an upper bound of the complete blocks visible to any query in the range (it sizes the grid).</remarks>
    public void RecordScore(nint cmd, VulkanDevice.Buffer iq, VulkanDevice.Buffer pooled, VulkanDevice.Buffer scores,
        int qBase, int qCount, int firstPos, int heads, int dim, int blockSize, int budgetBlocks, int nbCap, int maxBlocks)
    {
        if (heads * dim > 1024) throw new ArgumentOutOfRangeException(nameof(dim), "indexer heads*dim above 1024 is not supported.");
        Span<byte> pc = stackalloc byte[ScorePcBytes];
        U(pc, 0, (uint)qBase); U(pc, 1, (uint)qCount); U(pc, 2, (uint)firstPos); U(pc, 3, (uint)heads); U(pc, 4, (uint)dim);
        U(pc, 5, (uint)blockSize); U(pc, 6, (uint)budgetBlocks); U(pc, 7, (uint)nbCap); F(pc, 8, 1.0f / MathF.Sqrt(dim));
        if (ScoreV2 && dim <= 256 && Opt("qsa_score_f32_v2") is { } v2)
            v2.Dispatch(cmd, [iq.Handle, pooled.Handle, scores.Handle], pc, (uint)((maxBlocks + ScoreV2TileBlocks - 1) / ScoreV2TileBlocks), (uint)qCount);
        else
            _score.Dispatch(cmd, [iq.Handle, pooled.Handle, scores.Handle], pc, (uint)((maxBlocks + ScoreTileBlocks - 1) / ScoreTileBlocks), (uint)qCount);
    }

    /// <summary>Selects the top <paramref name="budgetBlocks"/> blocks per scored query into <paramref name="sel"/> <c>[qCount, budgetBlocks]</c> (ascending ids).</summary>
    public void RecordSelect(nint cmd, VulkanDevice.Buffer scores, VulkanDevice.Buffer sel,
        int qBase, int qCount, int firstPos, int blockSize, int budgetBlocks, int nbCap)
    {
        Span<byte> pc = stackalloc byte[SelectPcBytes];
        U(pc, 0, (uint)qBase); U(pc, 1, (uint)qCount); U(pc, 2, (uint)firstPos); U(pc, 3, (uint)blockSize);
        U(pc, 4, (uint)budgetBlocks); U(pc, 5, (uint)nbCap);
        (SelectV2 && Opt("qsa_select_f32_v2") is { } v2 ? v2 : _select).Dispatch(cmd, [scores.Handle, sel.Handle], pc, (uint)qCount, 1);
    }

    /// <summary>
    /// Attention of queries <c>qBase .. qBase+qCount-1</c> (rows of <paramref name="q"/> / <paramref name="output"/>) over their selected blocks plus tail,
    /// in <paramref name="numSplits"/> KV splits merged into <paramref name="output"/>. <paramref name="partOut"/> needs
    /// <c>qCount*numHeads*numSplits*headDim</c> floats, <paramref name="partMs"/> twice <c>qCount*numHeads*numSplits</c>.
    /// </summary>
    public void RecordAttention(nint cmd, VulkanDevice.Buffer q, VulkanDevice.Buffer k, VulkanDevice.Buffer v, VulkanDevice.Buffer sel,
        VulkanDevice.Buffer partOut, VulkanDevice.Buffer partMs, VulkanDevice.Buffer output,
        int qBase, int qCount, int firstPos, int numHeads, int numKvHeads, int headDim, int blockSize, int budgetBlocks, int numSplits,
        VulkanKvStorage kvStorage = VulkanKvStorage.F32, Action<string>? stage = null, TqKvOperands? tq = null)
    {
        if (headDim > 512) throw new ArgumentOutOfRangeException(nameof(headDim));
        bool kvF16 = kvStorage == VulkanKvStorage.F16, kvQ8 = kvStorage == VulkanKvStorage.Q8_0, kvTq = kvStorage == VulkanKvStorage.Tq;
        if (kvStorage is not (VulkanKvStorage.F32 or VulkanKvStorage.F16 or VulkanKvStorage.Q8_0 or VulkanKvStorage.Tq)) throw new NotSupportedException($"QSA attention over a {kvStorage} cache");
        if (kvTq)
        {
            // TurboQuant is read ONLY by its own twin: it must never fall through to the F32 / F16 / Q8_0 bodies below, which would misread the code words.
            if (_tqAttn is null) throw new InvalidOperationException("The TurboQuant QSA gather twin is not built (EnableTurboQuant).");
            if (tq is not { } ops) throw new ArgumentException("A TurboQuant gather needs the norm and centroid buffers.", nameof(tq));
            if (headDim != _tqAttn.Layout.HeadDim) throw new ArgumentException($"The TurboQuant twin is specialised for head dim {_tqAttn.Layout.HeadDim}; got {headDim}.", nameof(headDim));
            TqKvTwin.CheckKv(VulkanKvStorage.Tq, _tqAttn.Layout, ops, k, v, firstPos + qBase + qCount, numKvHeads, headDim);
            Span<byte> tpc = stackalloc byte[AttnPcBytes];
            U(tpc, 0, (uint)qBase); U(tpc, 1, (uint)qCount); U(tpc, 2, (uint)firstPos); U(tpc, 3, (uint)numHeads); U(tpc, 4, (uint)numKvHeads);
            U(tpc, 5, (uint)headDim); U(tpc, 6, (uint)blockSize); U(tpc, 7, (uint)budgetBlocks); U(tpc, 8, (uint)numSplits);
            U(tpc, 9, (uint)budgetBlocks); F(tpc, 10, 1.0f / MathF.Sqrt(headDim));
            TqAttentionDispatches++;
            if (UsesGqaGather(kvStorage, qCount, numHeads, numKvHeads, headDim))
            {
                if (numSplits > GqaMaxSplits) throw new ArgumentOutOfRangeException(nameof(numSplits));
                TqGqaDispatches++;
                _tqGqa!.Dispatch(cmd, [q.Handle, k.Handle, v.Handle, sel.Handle, partOut.Handle, partMs.Handle], ops, tpc, (uint)(numKvHeads * numSplits), (uint)qCount);
            }
            else if (_tqCm is not null && CoopmatGather && CoopmatGatherTq && headDim == 256 && qCount >= CoopmatMinQueries
                && numKvHeads > 0 && numHeads % numKvHeads == 0 && numHeads / numKvHeads <= 16)
            {
                TqCoopmatDispatches++;
                _tqCm.Dispatch(cmd, [q.Handle, k.Handle, v.Handle, sel.Handle, partOut.Handle, partMs.Handle], ops, tpc, (uint)(numKvHeads * numSplits), (uint)qCount);
            }
            else
                _tqAttn.Dispatch(cmd, [q.Handle, k.Handle, v.Handle, sel.Handle, partOut.Handle, partMs.Handle], ops, tpc, (uint)(numHeads * numSplits), (uint)qCount);
            KernelSupport.ComputeToComputeBarrier(cmd);
            stage?.Invoke("ar_gather_partial");
            Span<byte> tmc = stackalloc byte[MergePcBytes];
            U(tmc, 0, (uint)qBase); U(tmc, 1, (uint)numHeads); U(tmc, 2, (uint)headDim); U(tmc, 3, (uint)numSplits);
            _merge.Dispatch(cmd, [partOut.Handle, partMs.Handle, output.Handle], tmc, (uint)numHeads, (uint)qCount);
            return;
        }
        if (kvF16 && _attn16 is null) throw new InvalidOperationException("The F16 KV attention kernel is not available.");
        if (kvQ8 && !Q8Supported) throw new InvalidOperationException("The Q8_0 KV attention kernel is not available.");
        if (kvF16 && (headDim & 1) != 0) throw new ArgumentOutOfRangeException(nameof(headDim), "F16 KV needs an even head width.");
        Span<byte> pc = stackalloc byte[AttnPcBytes];
        U(pc, 0, (uint)qBase); U(pc, 1, (uint)qCount); U(pc, 2, (uint)firstPos); U(pc, 3, (uint)numHeads); U(pc, 4, (uint)numKvHeads);
        U(pc, 5, (uint)headDim); U(pc, 6, (uint)blockSize); U(pc, 7, (uint)budgetBlocks); U(pc, 8, (uint)numSplits);
        U(pc, 9, (uint)budgetBlocks); F(pc, 10, 1.0f / MathF.Sqrt(headDim));
        if (kvF16) F16AttentionDispatches++;
        Stage? cm = kvF16 ? _attnCm : kvQ8 ? Opt("qsa_attention_cm_q8kv") : null;
        if (UsesGqaGather(kvStorage, qCount, numHeads, numKvHeads, headDim))
        {
            if (numSplits > GqaMaxSplits) throw new ArgumentOutOfRangeException(nameof(numSplits));
            GqaAttentionDispatches++;
            Opt("qsa_attention_gqa_f16kv")!.Dispatch(cmd, [q.Handle, k.Handle, v.Handle, sel.Handle, partOut.Handle, partMs.Handle], pc, (uint)(numKvHeads * numSplits), (uint)qCount);
        }
        else if (cm is not null && CoopmatGather && headDim == 256 && qCount >= CoopmatMinQueries
            && numKvHeads > 0 && numHeads % numKvHeads == 0 && numHeads / numKvHeads <= 16)
        {
            CoopmatAttentionDispatches++;
            cm.Dispatch(cmd, [q.Handle, k.Handle, v.Handle, sel.Handle, partOut.Handle, partMs.Handle], pc, (uint)(numKvHeads * numSplits), (uint)qCount);
        }
        else
            (kvF16 ? _attn16! : kvQ8 ? Opt("qsa_attention_q8kv")! : _attn).Dispatch(cmd, [q.Handle, k.Handle, v.Handle, sel.Handle, partOut.Handle, partMs.Handle], pc, (uint)(numHeads * numSplits), (uint)qCount);
        KernelSupport.ComputeToComputeBarrier(cmd);
        stage?.Invoke("ar_gather_partial");
        Span<byte> mc = stackalloc byte[MergePcBytes];
        U(mc, 0, (uint)qBase); U(mc, 1, (uint)numHeads); U(mc, 2, (uint)headDim); U(mc, 3, (uint)numSplits);
        _merge.Dispatch(cmd, [partOut.Handle, partMs.Handle, output.Handle], mc, (uint)numHeads, (uint)qCount);
    }

    /// <summary>
    /// Dense causal attention of rows <c>qBase .. qBase+qCount-1</c> (positions <c>firstPos ..</c>) over cache keys <c>0 .. firstPos+row</c>, written normalised into
    /// <paramref name="output"/> (#2239 P1). Every query must be below the QSA budget (dense); head_dim 256; <paramref name="storage"/> F16 or Q8_0.
    /// </summary>
    public void RecordDenseFlash(nint cmd, VulkanDevice.Buffer q, VulkanDevice.Buffer k, VulkanDevice.Buffer v, VulkanDevice.Buffer output,
        int qBase, int qCount, int firstPos, int numHeads, int numKvHeads, int headDim, VulkanKvStorage storage, int variant = 1, TqKvOperands? tq = null)
    {
        if (headDim != 256) throw new ArgumentOutOfRangeException(nameof(headDim), "the dense flash kernel is head_dim 256 only.");
        if (numKvHeads <= 0 || numHeads % numKvHeads != 0) throw new ArgumentException("numHeads must be a multiple of numKvHeads.");
        if (storage == VulkanKvStorage.Tq)
        {
            if (_tqDense is null) throw new InvalidOperationException("The TurboQuant dense flash kernel is not built (EnableTurboQuant / hardware).");
            if (tq is not { } ops) throw new ArgumentException("A TurboQuant dense flash needs the norm and centroid buffers.", nameof(tq));
            if (qCount <= 0) return;
            TqKvTwin.CheckKv(VulkanKvStorage.Tq, _tqDense.Layout, ops, k, v, firstPos + qBase + qCount, numKvHeads, headDim);
            Span<byte> tdp = stackalloc byte[DensePcBytes];
            U(tdp, 0, (uint)qBase); U(tdp, 1, (uint)qCount); U(tdp, 2, (uint)firstPos); U(tdp, 3, (uint)numHeads); U(tdp, 4, (uint)numKvHeads);
            F(tdp, 5, 1.0f / MathF.Sqrt(headDim));
            DenseFlashDispatches++;
            TqDenseFlashDispatches++;
            _tqDense.Dispatch(cmd, [q.Handle, k.Handle, v.Handle, output.Handle], ops, tdp, (uint)numHeads, (uint)((qCount + 63) / 64));
            return;
        }
        string name = DenseFlashShader(storage, variant);
        var st = Opt(name) ?? throw new InvalidOperationException($"{name}.spv is not available on this device.");
        if (qCount <= 0) return;
        Span<byte> pc = stackalloc byte[DensePcBytes];
        U(pc, 0, (uint)qBase); U(pc, 1, (uint)qCount); U(pc, 2, (uint)firstPos); U(pc, 3, (uint)numHeads); U(pc, 4, (uint)numKvHeads);
        F(pc, 5, 1.0f / MathF.Sqrt(headDim));
        DenseFlashDispatches++;
        st.Dispatch(cmd, [q.Handle, k.Handle, v.Handle, output.Handle], pc, (uint)numHeads, (uint)((qCount + 63) / 64));
    }

    /// <summary>Quantises <paramref name="blocks"/> 32-element F32 blocks from the start of <paramref name="src"/> into Q8_0 blocks <paramref name="dstBlockOffset"/>.. of <paramref name="dst"/> (#2254).</summary>
    public void RecordF32ToQ8_0(nint cmd, VulkanDevice.Buffer src, VulkanDevice.Buffer dst, long dstBlockOffset, long blocks)
    {
        var st = Opt("convert_f32_to_q8_0_kv_range") ?? throw new InvalidOperationException("The F32-to-Q8_0 KV convert kernel is not available.");
        if (blocks <= 0) return;
        if (dstBlockOffset + blocks > uint.MaxValue) throw new ArgumentOutOfRangeException(nameof(blocks));
        Span<byte> pc = stackalloc byte[Q8ConvertPcBytes];
        U(pc, 0, (uint)dstBlockOffset); U(pc, 1, (uint)blocks);
        Q8ConvertDispatches++;
        st.Dispatch(cmd, [src.Handle, dst.Handle], pc, (uint)((blocks + 63) / 64), 1);
    }

    /// <summary>
    /// Converts <paramref name="count"/> F32 elements from the start of <paramref name="src"/> into F16 at element offset <paramref name="dstElemOffset"/>
    /// of <paramref name="dst"/> (uint-backed halves). Both must be even. Values saturate at the F16 range.
    /// </summary>
    public void RecordF32ToF16(nint cmd, VulkanDevice.Buffer src, VulkanDevice.Buffer dst, long dstElemOffset, long count)
    {
        if (_convert is null) throw new InvalidOperationException("The F32-to-F16 convert kernel is not available.");
        if (count <= 0) return;
        if ((dstElemOffset & 1) != 0 || (count & 1) != 0) throw new ArgumentException("F16 convert offsets and counts must be even.");
        long words = count / 2;
        if (dstElemOffset / 2 + words > uint.MaxValue || words > 0x7FFFFFFFL * 1) throw new ArgumentOutOfRangeException(nameof(count));
        Span<byte> pc = stackalloc byte[ConvertPcBytes];
        U(pc, 0, (uint)(dstElemOffset / 2)); U(pc, 1, (uint)words);
        ConvertDispatches++;
        _convert.Dispatch(cmd, [src.Handle, dst.Handle], pc, (uint)((words + 255) / 256), 1);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _pool.Dispose(); _ringWrite.Dispose(); _score.Dispose(); _select.Dispose(); _attn.Dispose(); _merge.Dispose();
        _tqAttn?.Dispose();
        _tqGqa?.Dispose();
        _tqDense?.Dispose();
        _tqCm?.Dispose();
        _attn16?.Dispose(); _convert?.Dispose(); _attnCm?.Dispose();
        foreach (var st in _opt.Values) st.Dispose();
    }
}
