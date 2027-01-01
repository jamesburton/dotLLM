using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using Architecture = DotLLM.Core.Configuration.Architecture;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// End-to-end Vulkan forward pass for the NVIDIA NemotronH hybrid model. Each layer is
/// gated on <see cref="HybridLayerLayout.LayerKind"/> and dispatches one of three sub-layer
/// bodies (Mamba2 SSM / GQA Attention / squared-ReLU FFN) between a pre-norm RMSNorm and a
/// residual add.
/// </summary>
/// <remarks>
/// <para>
/// Projection weights honour their source quant type at upload: Q8_0 sources are kept on
/// device as raw Q8_0 blocks when the contraction dim is a multiple of 32 and dispatched
/// through <see cref="MatMulQ8_0Kernel"/> (decode) or <see cref="MatMulQ8_0GemmKernel"/> /
/// <see cref="MatMulQ8_0GemmCoopmatKernel"/> (prefill) — same routing as
/// <see cref="VulkanTransformerModel"/>. Every other dtype (F32, F16, K-quants) is
/// dequantised to F32 at upload and dispatched through <see cref="MatMulF32Kernel"/>. The 6
/// SSM kernels (silu_inplace, conv1d_causal, mamba2_selective_scan, ssm_d_skip,
/// group_rmsnorm, relu_squared_inplace) all have parity tests in
/// <c>tests/DotLLM.Tests.Unit/Vulkan/</c>; this model only orchestrates them.
/// </para>
/// <para>
/// This class is intentionally separate from <see cref="VulkanTransformerModel"/> — they
/// share kernels but not orchestration. The MoE/MLA-bearing standard model has its own
/// scratch shapes; the SSM-bearing hybrid path has its own (Zxbcdt, ConvInput, …).
/// </para>
/// </remarks>
public sealed partial class VulkanNemotronHTransformerModel : IModel
{
    private readonly VulkanDevice _device;
    private readonly VulkanNemotronHWeights _weights;
    private readonly VulkanNemotronHForwardState _state;
    private readonly VulkanSsmStateCache _ssmCache;

    // Caller-supplied per-sequence SSM state for the in-flight forward, set by the
    // Forward(...,ISsmState?) overload / ForwardBatch and consumed by RecordSsmLayer
    // (instance-scoped, single-threaded per generation). Null ⇒ use _ssmCache.
    private VulkanSsmStateCache? _activeSsm;

    // Hybrid layout (per-layer kind), SSM config + ordinal map.
    private readonly HybridLayerLayout _layout;
    private readonly MambaSsmConfig _ssm;
    private readonly int[] _ssmLayerOrdinal;
    private readonly int[] _kvSlotForLayer;
    private readonly int _attentionLayerCount;

    // Kernels.
    private readonly MatMulF32Kernel _matmul;
    private readonly MatMulQ8_0Kernel _matmulQ8;
    private readonly MatMulQ8_0GemmKernel _matmulQ8Gemm;
    // Coopmat-accelerated Q8_0 prefill kernel — created opportunistically; null on devices
    // without VK_KHR_cooperative_matrix support, in which case the scalar Q8_0 GEMM is used.
    private readonly MatMulQ8_0GemmCoopmatKernel? _matmulQ8GemmCoopmat;
    // Q2_K + Q3_K matmul kernels — completes the K-quant family on Vulkan.
    private readonly MatMulQ2KGemvF32Kernel _matmulQ2K;
    private readonly MatMulQ2KGemmF32Kernel _matmulQ2KGemm;
    private readonly MatMulQ3KGemvF32Kernel _matmulQ3K;
    private readonly MatMulQ3KGemmF32Kernel _matmulQ3KGemm;
    // Q4_K_M matmul kernels — Phase 1 of K-quant work. Always created; the dispatcher
    // in RecordMatmul branches on the device-side QuantizationType per call.
    private readonly MatMulQ4KGemvF32Kernel _matmulQ4K;
    private readonly MatMulQ4KGemmF32Kernel _matmulQ4KGemm;
    private readonly MatMulQ4KGemmCoopmatKernel? _matmulQ4KGemmCoopmat;
    private readonly MatMulQ5_0GemvF32Kernel _matmulQ5_0;
    private readonly MatMulQ5_0GemmF32Kernel _matmulQ5_0Gemm;
    private readonly MatMulQ5_0GemmCoopmatKernel? _matmulQ5_0GemmCoopmat;
    // Q5_K_M matmul kernels — Phase 1 sibling of Q4_K. Always created.
    private readonly MatMulQ5KGemvF32Kernel _matmulQ5K;
    private readonly MatMulQ5KGemmF32Kernel _matmulQ5KGemm;
    // Q6_K_M matmul kernels — Phase 1 sibling of Q4_K / Q5_K, completing the
    // K-quant matmul kernel coverage. Always created.
    private readonly MatMulQ6KGemvF32Kernel _matmulQ6K;
    private readonly MatMulQ6KGemmF32Kernel _matmulQ6KGemm;
    private readonly MatMulQ6KGemmCoopmatKernel? _matmulQ6KGemmCoopmat;
    // IQ4_NL / IQ4_XS matmul kernels — IQ-family follow-up to the K-quant
    // Phase 1 work. Always created; dispatcher routes per device-side
    // QuantizationType.
    // NVFP4 GEMV + GEMM (#1038); applies the per-tensor X.scale. Set by BuildFromPrebuiltWeights.
    private MatMulNvfp4F32Kernel? _matmulNvfp4;
    // Prefill (n >= MinTokens) for NVFP4 and the IQ1/IQ2/IQ3 family (#1060): dequantise once to F16, then the F16 coopmat GEMM.
    // Null without a coopmat F16 GEMM; the scalar GEMMs above then stay in use.
    private IqF16PrefillMatmul? _iqF16Prefill;
    // Native NVFP4 coopmat GEMM (#1064): decodes NVFP4 into shared memory inside the GEMM; null off wave64/coopmat devices, where
    // NVFP4 prefill falls back to _iqF16Prefill and then the packed scalar GEMM.
    private MatMulNvfp4GemmCoopmatKernel? _matmulNvfp4Coopmat;
    // Coopmat flash prefill (#1226): Lightning's six attention layers took 27 ms of a 512-token prefill on the F32 flash kernel.
    private VulkanFlashAttentionCoopmatKernel? _flashAttentionCoopmat;
    // Native IQ2_XXS coopmat GEMM (#1069) for dense IQ2_XXS prefill (Bolt's shared expert); null off wave64/coopmat devices.
    private MatMulIq2XxsGemmCoopmatKernel? _matmulIq2XxsCoopmat;
    // Native IQ1_S / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S coopmat GEMMs (#1677): the rest of the IQ family off the F16 scratch (VX4).
    private MatMulIqGemmCoopmatKernel? _matmulIq1SCoopmat, _matmulIq2XsCoopmat, _matmulIq2SCoopmat, _matmulIq3XxsCoopmat, _matmulIq3SCoopmat;

    /// <summary>Bytes of the shared F16 prefill scratch allocated so far (#1060, #1064); 0 when nothing has used it.</summary>
    internal long F16PrefillScratchBytes => _iqF16Prefill?.ScratchBytes ?? 0;

    /// <summary>The native dense IQ coopmat GEMM for <paramref name="qt"/> (#1677), or null when that format has none on this device.</summary>
    private MatMulIqGemmCoopmatKernel? NativeIqCoopmat(QuantizationType qt) => qt switch
    {
        QuantizationType.IQ1_S => _matmulIq1SCoopmat,
        QuantizationType.IQ2_XS => _matmulIq2XsCoopmat,
        QuantizationType.IQ2_S => _matmulIq2SCoopmat,
        QuantizationType.IQ3_XXS => _matmulIq3XxsCoopmat,
        QuantizationType.IQ3_S => _matmulIq3SCoopmat,
        _ => null,
    };

    /// <summary>Whether a native coopmat prefill GEMM on this device serves <paramref name="qt"/> (#1064, #1069, #1677).</summary>
    /// <param name="qt">Device storage type of a projection.</param>
    /// <returns>True when prefill matmuls of that type bypass the F16 scratch.</returns>
    private bool HasNativeCoopmatGemm(QuantizationType qt) => qt switch
    {
        QuantizationType.NVFP4 => _matmulNvfp4Coopmat is not null,
        QuantizationType.IQ2_XXS => _matmulIq2XxsCoopmat is not null,
        _ => NativeIqCoopmat(qt) is not null,
    };

    /// <summary>Bytes the F16 prefill scratch is sized to (allocated on its first use); 0 without the helper.</summary>
    internal long F16PrefillScratchCapacityBytes => (_iqF16Prefill?.CapacityElements ?? 0) * sizeof(ushort);
    private readonly MatMulIq4NlGemvF32Kernel _matmulIq4Nl;
    private readonly MatMulIq4NlGemmF32Kernel _matmulIq4NlGemm;
    private readonly MatMulIq4XsGemvF32Kernel _matmulIq4Xs;
    private readonly MatMulIq4XsGemmF32Kernel _matmulIq4XsGemm;
    // IQ2 family matmul kernels — IQ-family follow-up. All six share one
    // Iq2Codebooks instance (3 grids + ksigns).
    private readonly Iq2Codebooks _iq2Codebooks;
    private readonly MatMulIq2XxsGemvF32Kernel _matmulIq2Xxs;
    private readonly MatMulIq2XxsGemmF32Kernel _matmulIq2XxsGemm;
    private readonly MatMulIq2XsGemvF32Kernel _matmulIq2Xs;
    private readonly MatMulIq2XsGemmF32Kernel _matmulIq2XsGemm;
    private readonly MatMulIq2SGemvF32Kernel _matmulIq2S;
    private readonly MatMulIq2SGemmF32Kernel _matmulIq2SGemm;
    // IQ3 family (XXS / S) matmul kernels — IQ-family follow-up. Shares the
    // same SSBO codebook pattern as IQ2: Iq3Codebooks owns the IQ3_XXS grid
    // (256 × 4 bytes) + IQ3_S grid (512 × 4 bytes), shared across all 4 kernels.
    private readonly Iq3Codebooks _iq3Codebooks;
    private readonly MatMulIq3XxsGemvF32Kernel _matmulIq3Xxs;
    private readonly MatMulIq3XxsGemmF32Kernel _matmulIq3XxsGemm;
    private readonly MatMulIq3SGemvF32Kernel _matmulIq3S;
    private readonly MatMulIq3SGemmF32Kernel _matmulIq3SGemm;
    private readonly MatMulIq1SGemvF32Kernel _matmulIq1S;
    private readonly MatMulIq1SGemmF32Kernel _matmulIq1SGemm;
    // F16 / BF16 native matmul kernels — Phase 8. Always created. F16 GEMM coopmat
    // path is opportunistic; BF16 has no coopmat path on this hardware.
    private readonly MatMulF16GemvF32Kernel _matmulF16;
    private readonly MatMulF16GemmF32Kernel _matmulF16Gemm;
    private readonly MatMulF16GemmCoopmatKernel? _matmulF16GemmCoopmat;
    private readonly MatMulBf16GemvF32Kernel _matmulBf16;
    private readonly MatMulBf16GemmF32Kernel _matmulBf16Gemm;
    private readonly RmsNormF32Kernel _rmsnorm;
    private readonly AttentionF32Kernel _attention;
    /// <summary>
    /// Flash-Attention F32 kernel for the GQA prefill path (seqQ &gt; 1). Null
    /// when the SPV is missing, when the env-var opt-out is set, or when the
    /// model's head_dim exceeds the shader's MAX_HEAD_DIM — every gate falls
    /// back to <see cref="_attention"/>.
    /// </summary>
    private readonly VulkanFlashAttentionF32Kernel? _flashAttention;
    /// <summary>
    /// Split-KV (Flash-Decoding) kernel for the decode path (seqLen == 1).
    /// Null when the SPVs are missing or the env-var opt-out is set; used only
    /// for shapes that actually split. With the shipping defaults that is every
    /// seqKv &gt;= 17 on a model with &lt;= 128 heads (issue #331 — NOT "past 256"),
    /// so only seqKv &lt;= 16 falls back to <see cref="_attention"/>. See
    /// <see cref="VulkanTransformerModel.DisableSplitDecodeEnvVar"/> for the
    /// threshold derivation and the ON-by-default evidence.
    /// <para>
    /// <b>Known coverage gap (issue #331):</b> that evidence was gathered on
    /// Llama-3.2-3B only (<c>VulkanSplitDecodeParityTests</c>). Nemotron-H has
    /// <i>no</i> real-GGUF end-to-end split-KV validation — no Nemotron-H GGUF is
    /// staged on the development box. (Qwen3MoeHybrid has the test written —
    /// <c>VulkanSplitDecodeMoeParityTests</c> — but it is blocked by issue #356.)
    /// Both ship on the same default as Llama, resting on the shared kernel's
    /// CPU-oracle parity plus synthetic-weight forward tests. Stage a Nemotron-H
    /// GGUF and follow <c>VulkanSplitDecodeMoeParityTests</c>'s pattern to close
    /// this one.
    /// </para>
    /// </summary>
    private readonly VulkanSplitKvAttentionKernel? _splitKvAttention;
    private readonly SwiGluF32Kernel _swiglu;
    private readonly AddKernel _add;
    private readonly BiasAddF32Kernel _biasAdd;
    private readonly Conv1dCausalF32Kernel _conv1dCausal;
    private readonly SiluInplaceF32Kernel _siluInplace;
    private readonly Mamba2SelectiveScanF32Kernel _mamba2Scan;
    private readonly Mamba2SelectiveScanRegsF32Kernel? _mamba2ScanRegs;
    private readonly SsmDSkipF32Kernel _ssmDSkip;
    private readonly GroupRmsNormF32Kernel _groupRmsNorm;
    private readonly ReluSquaredInplaceF32Kernel _reluSquared;
    private readonly SsmSplitXbcF32Kernel _ssmSplitXbc;

    private readonly VulkanDevice.SubmitContext _submit;
    private readonly bool _ownsDevice;


    // Phase 5f mirror — ForwardBatch lm_head-only fusion scratch. Lazy-allocated on
    // first batched call (zero VRAM cost when only Forward is used). Holds a stacked
    // [N_simple, hidden] post-final-RMSNorm buffer and a [N_simple, vocab] batched
    // lm_head output. NemotronH's hybrid SSM/GQA layer loop forces per-seq dispatch
    // (Mamba2 state is per-token recurrent — cross-seq batching would require an
    // architecture-specific batched-scan kernel); only the terminal lm_head can
    // sensibly share a dispatch across sequences. See VulkanNemotronHForwardBatchScratch
    // and ForwardBatch for the data flow.
    private VulkanNemotronHForwardBatchScratch? _batchScratch;

    /// <summary>
    /// The CPU model that produced <see cref="NemotronHLayerWeights"/> from a GGUF, when this
    /// instance came from <see cref="BuildFromGguf"/>. Disposed with this model so its
    /// dequantised norm arrays are released; the <c>GgufFile</c> itself stays caller-owned.
    /// Null on the <see cref="BuildFromPrebuiltWeights"/> (synthetic-fixture) path. Assigned
    /// once immediately after construction — see <see cref="BuildFromGguf"/>.
    /// </summary>
    private NemotronHTransformerModel? _cpuModel;

    /// <summary>Gather for a packed token-embedding table (#1174); null when the table was widened to F32.</summary>
    private EmbedGatherF32Kernel? _embedGather;

    /// <summary>The token embedding's device format: its packed source type, or F32 when widened (#1174; test hook).</summary>
    internal QuantizationType TokenEmbeddingDeviceQuantType => _embedGather?.Format ?? QuantizationType.F32;

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _state.AllocatedBytes + _weights.AllocatedBytes + _ssmCache.AllocatedBytes;

    /// <summary>Number of attention layers (KV slots).</summary>
    public int AttentionLayerCount => _attentionLayerCount;

    /// <summary>Creates a sparse <see cref="VulkanNemotronHKvCache"/> sized for this model.</summary>
    public VulkanNemotronHKvCache CreateKvCache(int maxSeqLen)
        => new(_device, _kvSlotForLayer, _attentionLayerCount,
               Config.NumKvHeads, Config.HeadDim, maxSeqLen);

    private VulkanNemotronHTransformerModel(
        VulkanDevice device, bool ownsDevice,
        ModelConfig config,
        VulkanNemotronHWeights weights,
        VulkanNemotronHForwardState state,
        VulkanSsmStateCache ssmCache,
        int[] ssmLayerOrdinal,
        int[] kvSlotForLayer, int attentionLayerCount,
        MatMulF32Kernel matmul, MatMulQ8_0Kernel matmulQ8, MatMulQ8_0GemmKernel matmulQ8Gemm,
        MatMulQ8_0GemmCoopmatKernel? matmulQ8GemmCoopmat,
        MatMulQ2KGemvF32Kernel matmulQ2K, MatMulQ2KGemmF32Kernel matmulQ2KGemm,
        MatMulQ3KGemvF32Kernel matmulQ3K, MatMulQ3KGemmF32Kernel matmulQ3KGemm,
        MatMulQ4KGemvF32Kernel matmulQ4K, MatMulQ4KGemmF32Kernel matmulQ4KGemm,
        MatMulQ4KGemmCoopmatKernel? matmulQ4KGemmCoopmat,
        MatMulQ5_0GemvF32Kernel matmulQ5_0, MatMulQ5_0GemmF32Kernel matmulQ5_0Gemm,
        MatMulQ5_0GemmCoopmatKernel? matmulQ5_0GemmCoopmat,
        MatMulQ5KGemvF32Kernel matmulQ5K, MatMulQ5KGemmF32Kernel matmulQ5KGemm,
        MatMulQ6KGemvF32Kernel matmulQ6K, MatMulQ6KGemmF32Kernel matmulQ6KGemm, MatMulQ6KGemmCoopmatKernel? matmulQ6KGemmCoopmat,
        MatMulIq4NlGemvF32Kernel matmulIq4Nl, MatMulIq4NlGemmF32Kernel matmulIq4NlGemm,
        MatMulIq4XsGemvF32Kernel matmulIq4Xs, MatMulIq4XsGemmF32Kernel matmulIq4XsGemm,
        Iq2Codebooks iq2Codebooks,
        MatMulIq2XxsGemvF32Kernel matmulIq2Xxs, MatMulIq2XxsGemmF32Kernel matmulIq2XxsGemm,
        MatMulIq2XsGemvF32Kernel matmulIq2Xs, MatMulIq2XsGemmF32Kernel matmulIq2XsGemm,
        MatMulIq2SGemvF32Kernel matmulIq2S, MatMulIq2SGemmF32Kernel matmulIq2SGemm,
        Iq3Codebooks iq3Codebooks,
        MatMulIq3XxsGemvF32Kernel matmulIq3Xxs, MatMulIq3XxsGemmF32Kernel matmulIq3XxsGemm,
        MatMulIq3SGemvF32Kernel matmulIq3S, MatMulIq3SGemmF32Kernel matmulIq3SGemm,
        MatMulIq1SGemvF32Kernel matmulIq1S, MatMulIq1SGemmF32Kernel matmulIq1SGemm,
        MatMulF16GemvF32Kernel matmulF16, MatMulF16GemmF32Kernel matmulF16Gemm,
        MatMulF16GemmCoopmatKernel? matmulF16GemmCoopmat,
        MatMulBf16GemvF32Kernel matmulBf16, MatMulBf16GemmF32Kernel matmulBf16Gemm,
        RmsNormF32Kernel rmsnorm,
        AttentionF32Kernel attention, VulkanFlashAttentionF32Kernel? flashAttention,
        VulkanSplitKvAttentionKernel? splitKvAttention,
        SwiGluF32Kernel swiglu, AddKernel add, BiasAddF32Kernel biasAdd,
        Conv1dCausalF32Kernel conv1dCausal, SiluInplaceF32Kernel siluInplace,
        Mamba2SelectiveScanF32Kernel mamba2Scan, Mamba2SelectiveScanRegsF32Kernel? mamba2ScanRegs, SsmDSkipF32Kernel ssmDSkip,
        GroupRmsNormF32Kernel groupRmsNorm, ReluSquaredInplaceF32Kernel reluSquared,
        SsmSplitXbcF32Kernel ssmSplitXbc,
        VulkanDevice.SubmitContext submit)
    {
        _device = device;
        _ownsDevice = ownsDevice;
        Config = config;
        _weights = weights;
        _state = state;
        _ssmCache = ssmCache;
        _layout = config.HybridLayout!;
        _ssm = config.SsmConfig!.Value;
        _ssmLayerOrdinal = ssmLayerOrdinal;
        _kvSlotForLayer = kvSlotForLayer;
        _attentionLayerCount = attentionLayerCount;

        _matmul = matmul;
        _matmulQ8 = matmulQ8;
        _matmulQ8Gemm = matmulQ8Gemm;
        _matmulQ8GemmCoopmat = matmulQ8GemmCoopmat;
        _matmulQ2K = matmulQ2K;
        _matmulQ2KGemm = matmulQ2KGemm;
        _matmulQ3K = matmulQ3K;
        _matmulQ3KGemm = matmulQ3KGemm;
        _matmulQ4K = matmulQ4K;
        _matmulQ4KGemm = matmulQ4KGemm;
        _matmulQ4KGemmCoopmat = matmulQ4KGemmCoopmat;
        _matmulQ5_0 = matmulQ5_0;
        _matmulQ5_0Gemm = matmulQ5_0Gemm;
        _matmulQ5_0GemmCoopmat = matmulQ5_0GemmCoopmat;
        _matmulQ5K = matmulQ5K;
        _matmulQ5KGemm = matmulQ5KGemm;
        _matmulQ6K = matmulQ6K;
        _matmulQ6KGemm = matmulQ6KGemm;
        _matmulQ6KGemmCoopmat = matmulQ6KGemmCoopmat;
        _matmulIq4Nl = matmulIq4Nl;
        _matmulIq4NlGemm = matmulIq4NlGemm;
        _matmulIq4Xs = matmulIq4Xs;
        _matmulIq4XsGemm = matmulIq4XsGemm;
        _iq2Codebooks = iq2Codebooks;
        _matmulIq2Xxs = matmulIq2Xxs;
        _matmulIq2XxsGemm = matmulIq2XxsGemm;
        _matmulIq2Xs = matmulIq2Xs;
        _matmulIq2XsGemm = matmulIq2XsGemm;
        _matmulIq2S = matmulIq2S;
        _matmulIq2SGemm = matmulIq2SGemm;
        _iq3Codebooks = iq3Codebooks;
        _matmulIq3Xxs = matmulIq3Xxs;
        _matmulIq3XxsGemm = matmulIq3XxsGemm;
        _matmulIq3S = matmulIq3S;
        _matmulIq3SGemm = matmulIq3SGemm;
        _matmulIq1S = matmulIq1S;
        _matmulIq1SGemm = matmulIq1SGemm;
        _matmulF16 = matmulF16;
        _matmulF16Gemm = matmulF16Gemm;
        _matmulF16GemmCoopmat = matmulF16GemmCoopmat;
        _matmulBf16 = matmulBf16;
        _matmulBf16Gemm = matmulBf16Gemm;
        _rmsnorm = rmsnorm;
        _attention = attention;
        _flashAttention = flashAttention;
        _splitKvAttention = splitKvAttention;
        _swiglu = swiglu;
        _add = add;
        _biasAdd = biasAdd;
        _conv1dCausal = conv1dCausal;
        _siluInplace = siluInplace;
        _mamba2Scan = mamba2Scan;
        _mamba2ScanRegs = mamba2ScanRegs;
        _ssmDSkip = ssmDSkip;
        _groupRmsNorm = groupRmsNorm;
        _reluSquared = reluSquared;
        _ssmSplitXbc = ssmSplitXbc;

        _submit = submit;
    }

    /// <summary>
    /// Builds a Vulkan NemotronH model directly from an opened GGUF file — the entry point
    /// <see cref="VulkanModelLoader.CreateFromGguf"/> dispatches <see cref="Architecture.NemotronH"/> to.
    /// </summary>
    /// <remarks>
    /// Mirrors <see cref="VulkanQwen3MoeHybridTransformerModel.BuildFromGguf"/>: the CPU loader
    /// (<c>NemotronHTransformerModel.LoadFromGguf</c>) does all GGUF tensor-name mapping and
    /// per-layer validation, producing <see cref="NemotronHLayerWeights"/> that point into the
    /// GGUF mmap; those are then uploaded to the device by
    /// <see cref="VulkanNemotronHWeights.Upload"/>. Duplicating the tensor-name mapping here would
    /// be a second place for the Nemotron-H naming conventions (<c>blk.N.ssm_*</c>, the
    /// <c>attn_norm</c>-on-every-layer quirk, the non-gated FFN rejection) to drift.
    /// <para>
    /// Unlike the Qwen3-MoE hybrid, every Nemotron-H weight is uploaded to the device, so the CPU
    /// model is retained only so its dequantised F32 norm arrays are disposed deterministically.
    /// </para>
    /// </remarks>
    /// <param name="device">An initialized Vulkan device. Not owned; the caller disposes it.</param>
    /// <param name="gguf">An opened GGUF file. Must outlive the returned model.</param>
    /// <param name="config">Model configuration extracted from <paramref name="gguf"/>.</param>
    /// <param name="spvDir">Directory containing compiled SPIR-V blobs.</param>
    public static VulkanNemotronHTransformerModel BuildFromGguf(
        VulkanDevice device, GgufFile gguf, ModelConfig config, string spvDir)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(spvDir);

        if (config.Architecture is not (Architecture.NemotronH or Architecture.NemotronHMoe))
            throw new ArgumentException(
                $"VulkanNemotronHTransformerModel requires Architecture.NemotronH/NemotronHMoe, got {config.Architecture}.",
                nameof(config));

        var cpuModel = NemotronHTransformerModel.LoadFromGguf(gguf, config);
        try
        {
            var cpuLayers = ExtractCpuLayers(cpuModel);
            var outputNormWeight = ExtractOutputNormWeight(cpuModel);
            var (tokenEmbedPtr, tokenEmbedQt) = ExtractTokenEmbed(cpuModel);
            var (outputPtr, outputQt, outputM, outputK) = ExtractOutput(cpuModel);

            var model = BuildFromPrebuiltWeights(
                device, config, cpuLayers, outputNormWeight,
                outputPtr, outputQt, outputM, outputK,
                tokenEmbedPtr, tokenEmbedQt, spvDir);
            model._cpuModel = cpuModel;
            return model;
        }
        catch
        {
            cpuModel.Dispose();
            throw;
        }
    }

    // ── CPU-model accessors (we share the CPU GGUF loader; reach into its weights) ─
    // The CPU model holds these privately. Surfacing them via reflection mirrors
    // VulkanQwen3MoeHybridTransformerModel; the alternative is widening the public
    // DotLLM.Models API for a single internal consumer.

    private static NemotronHLayerWeights[] ExtractCpuLayers(NemotronHTransformerModel m)
        => (NemotronHLayerWeights[])Field("_layers").GetValue(m)!;

    private static float[] ExtractOutputNormWeight(NemotronHTransformerModel m)
        => (float[])Field("_outputNormWeight").GetValue(m)!;

    private static (nint ptr, QuantizationType qt) ExtractTokenEmbed(NemotronHTransformerModel m)
        => ((nint)Field("_tokenEmbedWeight").GetValue(m)!,
            (QuantizationType)Field("_tokenEmbedQuantType").GetValue(m)!);

    private static (nint ptr, QuantizationType qt, int outputDim, int inputDim) ExtractOutput(
        NemotronHTransformerModel m)
        => ((nint)Field("_outputWeight").GetValue(m)!,
            (QuantizationType)Field("_outputQuantType").GetValue(m)!,
            (int)Field("_outputOutputDim").GetValue(m)!,
            (int)Field("_outputInputDim").GetValue(m)!);

    private static System.Reflection.FieldInfo Field(string name)
        => typeof(NemotronHTransformerModel).GetField(
               name,
               System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
           ?? throw new InvalidOperationException($"NemotronHTransformerModel.{name} field missing.");

    /// <summary>
    /// Builds a Vulkan NemotronH model from caller-owned, pre-built <see cref="NemotronHLayerWeights"/> —
    /// used by the synthetic-fixture parity test. The caller retains ownership of every
    /// unmanaged pointer (token embed, output, plus every projection inside <paramref name="cpuLayers"/>).
    /// </summary>
    internal static VulkanNemotronHTransformerModel BuildFromPrebuiltWeights(
        VulkanDevice device,
        ModelConfig config,
        NemotronHLayerWeights[] cpuLayers,
        float[] outputNormWeight,
        nint outputWeight, QuantizationType outputQt, int outputM, int outputK,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQt,
        string spvDir)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(cpuLayers);
        ArgumentNullException.ThrowIfNull(spvDir);

        if (config.Architecture is not (Architecture.NemotronH or Architecture.NemotronHMoe))
            throw new ArgumentException(
                $"VulkanNemotronHTransformerModel requires Architecture.NemotronH/NemotronHMoe, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("NemotronH config must have HybridLayout populated.", nameof(config));
        if (config.SsmConfig is null)
            throw new ArgumentException("NemotronH config must have SsmConfig populated.", nameof(config));

        var layout = config.HybridLayout!;
        var ssm = config.SsmConfig!.Value;

        // Build per-layer ordinals for the SSM cache and the sparse KV map.
        var ssmLayerOrdinal = new int[config.NumLayers];
        var kvSlotForLayer = new int[config.NumLayers];
        int ssmOrdinal = 0;
        int attentionLayerCount = 0;
        int maxIntermediate = 0;
        // Routed-MoE scratch is sized from the per-layer MAXIMA (#1045): Nemotron 3.5 Bolt varies experts / top-k / width per layer
        // and runs its experts in a LatentMoE bottleneck. Each layer dispatches with its own geometry.
        NemotronHMoeScratchSpec? moeSpec = null;
        for (int i = 0; i < config.NumLayers; i++)
        {
            ssmLayerOrdinal[i] = layout.LayerKind[i] == HybridLayerKind.Ssm ? ssmOrdinal++ : -1;
            kvSlotForLayer[i] = layout.LayerKind[i] == HybridLayerKind.Attention
                ? attentionLayerCount++
                : -1;

            if (layout.LayerKind[i] == HybridLayerKind.Ffn)
            {
                if (cpuLayers[i].Moe is { } moeLayer)
                {
                    // The shared expert's intermediate rides FfnIntermediate; routed rows have their own scratch.
                    if (moeLayer.SharedIntermediateSize > maxIntermediate) maxIntermediate = moeLayer.SharedIntermediateSize;
                    moeSpec = WidenMoeSpec(moeSpec, moeLayer, config.HiddenSize);
                }
                else
                {
                    var ffn = cpuLayers[i].Ffn!;
                    if (ffn.UpOutputDim > maxIntermediate) maxIntermediate = ffn.UpOutputDim;
                }
            }
        }
        if (maxIntermediate == 0) maxIntermediate = config.HiddenSize;

        // Any RoPEConfig is ignored — nemotron_h applies no position encoding on
        // attention (issue #372); mirrors the CPU model.

        // Upload weights and allocate scratch. The embedding stays packed when its type has a gather shader (#1174).
        var weights = VulkanNemotronHWeights.Upload(device, config, cpuLayers, outputNormWeight,
            tokenEmbedWeight, tokenEmbedQt, outputWeight, outputQt, outputM, outputK,
            keepEmbedPacked: EmbedGatherF32Kernel.IsSupported(tokenEmbedQt, config.HiddenSize, spvDir));
        weights.SiteEmbedTable = new ModelSiteTable(tokenEmbedWeight, tokenEmbedQt, config.VocabSize, config.HiddenSize); weights.SiteHeadTable = new ModelSiteTable(outputWeight, outputQt, config.VocabSize, config.HiddenSize);   // #2333: DoRA g reads these

        var state = new VulkanNemotronHForwardState(device,
            hiddenSize: config.HiddenSize,
            maxIntermediateSize: maxIntermediate,
            vocabSize: config.VocabSize,
            qElems: config.NumAttentionHeads * config.HeadDim,
            kvElems: config.NumKvHeads * config.HeadDim,
            ssm: ssm,
            initialSeqLen: 1,
            moe: moeSpec);

        var ssmCache = new VulkanSsmStateCache(device, ssm, ssmOrdinal);

        // Create kernels.
        var matmul = MatMulF32Kernel.Create(device, spvDir);
        // Q8_0 matmul kernels are always created — projections that aren't kept on device as
        // Q8_0 (i.e. uploaded as F32) simply never dispatch through them, but the dispatch
        // router needs them bound on every device because mixed-quant configs (some Q8_0
        // SSM in_proj, F16 attention Q, …) are common in real GGUFs.
        var matmulQ8 = MatMulQ8_0Kernel.Create(device, spvDir);
        var matmulQ8Gemm = MatMulQ8_0GemmKernel.Create(device, spvDir);
        // Optional coopmat prefill GEMM — null on devices without KHR_cooperative_matrix.
        MatMulQ8_0GemmCoopmatKernel? matmulQ8GemmCoopmat = null;
        if (device.HasCooperativeMatrix)
        {
            try { matmulQ8GemmCoopmat = MatMulQ8_0GemmCoopmatKernel.Create(device, spvDir); }
            catch (InvalidOperationException) { /* Kernel threw: no usable tile shape. Stay on scalar. */ }
        }
        // Q2_K + Q3_K GEMV + GEMM — completes the K-quant family on Vulkan.
        var matmulQ2K = MatMulQ2KGemvF32Kernel.Create(device, spvDir);
        var matmulQ2KGemm = MatMulQ2KGemmF32Kernel.Create(device, spvDir);
        var matmulQ3K = MatMulQ3KGemvF32Kernel.Create(device, spvDir);
        var matmulQ3KGemm = MatMulQ3KGemmF32Kernel.Create(device, spvDir);
        // Q4_K_M GEMV + GEMM — Phase 1 of K-quant work. Always created.
        var matmulQ4K = MatMulQ4KGemvF32Kernel.Create(device, spvDir);
        var matmulQ4KGemm = MatMulQ4KGemmF32Kernel.Create(device, spvDir);
        var matmulQ4KGemmCoopmat = MatMulQ4KGemmCoopmatKernel.IsSupportedOn(device, spvDir)
            ? MatMulQ4KGemmCoopmatKernel.Create(device, spvDir) : null;
        var matmulQ5_0 = MatMulQ5_0GemvF32Kernel.Create(device, spvDir);
        var matmulQ5_0Gemm = MatMulQ5_0GemmF32Kernel.Create(device, spvDir);
        var matmulQ5_0GemmCoopmat = MatMulQ5_0GemmCoopmatKernel.IsSupportedOn(device, spvDir)
            ? MatMulQ5_0GemmCoopmatKernel.Create(device, spvDir) : null;
        // Q5_K_M GEMV + GEMM — Phase 1 sibling of Q4_K. Always created.
        var matmulQ5K = MatMulQ5KGemvF32Kernel.Create(device, spvDir);
        var matmulQ5KGemm = MatMulQ5KGemmF32Kernel.Create(device, spvDir);
        // Q6_K_M GEMV + GEMM — Phase 1 sibling of Q4_K / Q5_K. Always created.
        var matmulQ6K = MatMulQ6KGemvF32Kernel.Create(device, spvDir);
        var matmulQ6KGemm = MatMulQ6KGemmF32Kernel.Create(device, spvDir);
        var matmulQ6KGemmCoopmat = MatMulQ6KGemmCoopmatKernel.IsSupportedOn(device, spvDir)
            ? MatMulQ6KGemmCoopmatKernel.Create(device, spvDir) : null;
        // IQ4_NL / IQ4_XS GEMV + GEMM — IQ-family follow-up. Always created.
        var matmulIq4Nl = MatMulIq4NlGemvF32Kernel.Create(device, spvDir);
        var matmulIq4NlGemm = MatMulIq4NlGemmF32Kernel.Create(device, spvDir);
        var matmulIq4Xs = MatMulIq4XsGemvF32Kernel.Create(device, spvDir);
        var matmulIq4XsGemm = MatMulIq4XsGemmF32Kernel.Create(device, spvDir);
        // IQ2 family — IQ-family follow-up. Always created. Codebook tables
        // (3 grids + ksigns) shared across all 6 IQ2 matmul kernels.
        var iq2Codebooks = Iq2Codebooks.Create(device);
        var matmulIq2Xxs     = MatMulIq2XxsGemvF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var matmulIq2XxsGemm = MatMulIq2XxsGemmF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var matmulIq2Xs      = MatMulIq2XsGemvF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var matmulIq2XsGemm  = MatMulIq2XsGemmF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var matmulIq2S       = MatMulIq2SGemvF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var matmulIq2SGemm   = MatMulIq2SGemmF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var iq3Codebooks = Iq3Codebooks.Create(device);
        var matmulIq3Xxs     = MatMulIq3XxsGemvF32Kernel.CreateWithCodebooks(device, spvDir, iq3Codebooks);
        var matmulIq3XxsGemm = MatMulIq3XxsGemmF32Kernel.CreateWithCodebooks(device, spvDir, iq3Codebooks);
        var matmulIq3S       = MatMulIq3SGemvF32Kernel.CreateWithCodebooks(device, spvDir, iq3Codebooks);
        var matmulIq3SGemm   = MatMulIq3SGemmF32Kernel.CreateWithCodebooks(device, spvDir, iq3Codebooks);
        // IQ1_S GEMV + GEMM — smallest GGUF quant.
        var matmulIq1S = MatMulIq1SGemvF32Kernel.Create(device, spvDir);
        var matmulIq1SGemm = MatMulIq1SGemmF32Kernel.Create(device, spvDir);
        // F16 / BF16 native matmul kernels — Phase 8. Always created. F16 GEMM coopmat
        // is opportunistic.
        var matmulF16 = MatMulF16GemvF32Kernel.Create(device, spvDir);
        var matmulF16Gemm = MatMulF16GemmF32Kernel.Create(device, spvDir);
        MatMulF16GemmCoopmatKernel? matmulF16GemmCoopmat = null;
        if (device.HasCooperativeMatrix)
        {
            try { matmulF16GemmCoopmat = MatMulF16GemmCoopmatKernel.Create(device, spvDir); }
            catch (InvalidOperationException) { /* No usable F16 tile shape; stay on scalar. */ }
        }
        var matmulBf16 = MatMulBf16GemvF32Kernel.Create(device, spvDir);
        var matmulBf16Gemm = MatMulBf16GemmF32Kernel.Create(device, spvDir);
        var rmsnorm = RmsNormF32Kernel.Create(device, spvDir);
        var attention = AttentionF32Kernel.Create(device, spvDir);
        VulkanFlashAttentionF32Kernel? flashAttention =
            VulkanAttentionFallbackDiagnostics.CreatePrefillFlashAttention(
                device, spvDir, config.HeadDim, "NemotronH");
        VulkanSplitKvAttentionKernel? splitKvAttention =
            VulkanTransformerModel.IsSplitDecodeDisabled() || config.HeadDim > VulkanSplitKvAttentionKernel.MaxHeadDim
                ? null
                : VulkanSplitKvAttentionKernel.TryCreate(device, spvDir);
        // Issue #1686: the GQA-grouped split-KV decode pass (Nemotron-3-Nano-4B 40 / 8 heads; the nemotron_h_moe Lightning file 32 / 2 =
        // two 8-head sub-groups). Also serves the DFlash verify decode. DOTLLM_VULKAN_SPLITKV_GQA=0 restores the per-head pass.
        splitKvAttention?.EnableGqaByDefault();
        var swiglu = SwiGluF32Kernel.Create(device, spvDir);
        var add = AddKernel.Create(device, spvDir);
        var biasAdd = BiasAddF32Kernel.Create(device, spvDir);
        var conv1dCausal = Conv1dCausalF32Kernel.Create(device, spvDir);
        var siluInplace = SiluInplaceF32Kernel.Create(device, spvDir);
        var mamba2Scan = Mamba2SelectiveScanF32Kernel.Create(device, spvDir);
        var mamba2ScanRegs = File.Exists(Path.Combine(spvDir, "mamba2_selective_scan_f32_regs.spv"))
            ? Mamba2SelectiveScanRegsF32Kernel.Create(device, spvDir) : null;
        var ssmDSkip = SsmDSkipF32Kernel.Create(device, spvDir);
        var groupRmsNorm = GroupRmsNormF32Kernel.Create(device, spvDir);
        var reluSquared = ReluSquaredInplaceF32Kernel.Create(device, spvDir);
        var ssmSplitXbc = SsmSplitXbcF32Kernel.Create(device, spvDir);

        var submit = device.CreateSubmitContext();

        MoeKernelSet? moeKernels = moeSpec is { } spec
            ? CreateMoeKernels(device, spvDir, spec.NumExperts, IqBankFormats(weights), iq2Codebooks, iq3Codebooks)
            : null;

        var created = new VulkanNemotronHTransformerModel(
            device, ownsDevice: false,
            config, weights, state, ssmCache,
            ssmLayerOrdinal, kvSlotForLayer, attentionLayerCount,
            matmul, matmulQ8, matmulQ8Gemm, matmulQ8GemmCoopmat,
            matmulQ2K, matmulQ2KGemm,
            matmulQ3K, matmulQ3KGemm,
            matmulQ4K, matmulQ4KGemm, matmulQ4KGemmCoopmat,
            matmulQ5_0, matmulQ5_0Gemm, matmulQ5_0GemmCoopmat,
            matmulQ5K, matmulQ5KGemm,
            matmulQ6K, matmulQ6KGemm, matmulQ6KGemmCoopmat,
            matmulIq4Nl, matmulIq4NlGemm,
            matmulIq4Xs, matmulIq4XsGemm,
            iq2Codebooks,
            matmulIq2Xxs, matmulIq2XxsGemm,
            matmulIq2Xs, matmulIq2XsGemm,
            matmulIq2S, matmulIq2SGemm,
            iq3Codebooks,
            matmulIq3Xxs, matmulIq3XxsGemm,
            matmulIq3S, matmulIq3SGemm,
            matmulIq1S, matmulIq1SGemm,
            matmulF16, matmulF16Gemm, matmulF16GemmCoopmat,
            matmulBf16, matmulBf16Gemm,
            rmsnorm, attention, flashAttention, splitKvAttention, swiglu, add, biasAdd,
            conv1dCausal, siluInplace, mamba2Scan, mamba2ScanRegs, ssmDSkip, groupRmsNorm, reluSquared,
            ssmSplitXbc,
            submit);
        created._moe = moeKernels;
        created._spvDir = spvDir;
        created._hostLayers = cpuLayers;   // caller-owned host weights: the DoRA norm pass reads them in place (#2375)
        created._hostTokenEmbed = tokenEmbedWeight;
        created._hostTokenEmbedQt = tokenEmbedQt;
        try
        {
            if (weights.TokenEmbeddingQuantType != QuantizationType.F32)
                created._embedGather = EmbedGatherF32Kernel.Create(device, spvDir, weights.TokenEmbeddingQuantType);
            created._matmulNvfp4 = MatMulNvfp4F32Kernel.Create(device, spvDir);
            created._matmulNvfp4Coopmat = MatMulNvfp4GemmCoopmatKernel.TryCreate(device, spvDir);
            created.CreateExactGemvKernels(device, spvDir);
            if (!VulkanTransformerModel.IsFlashAttentionDisabled() && !VulkanTransformerModel.IsCoopmatAttentionDisabled()
                && config.HeadDim <= VulkanFlashAttentionCoopmatKernel.WideMaxHeadDim
                && VulkanFlashAttentionCoopmatKernel.TryCreate(device, spvDir) is { } fac)
            {
                if (config.HeadDim <= fac.SupportedMaxHeadDim) created._flashAttentionCoopmat = fac;
                else fac.Dispose();
            }
            created._matmulIq2XxsCoopmat = MatMulIq2XxsGemmCoopmatKernel.TryCreate(device, spvDir, iq2Codebooks);
            // #1677: the other dense IQ formats on the same template (IQ1_S owns its own grid; the model has no shared Iq1Codebooks).
            created._matmulIq1SCoopmat = MatMulIqGemmCoopmatKernel.TryCreate(device, spvDir, QuantizationType.IQ1_S);
            created._matmulIq2XsCoopmat = MatMulIqGemmCoopmatKernel.TryCreate(device, spvDir, QuantizationType.IQ2_XS, iq2: iq2Codebooks);
            created._matmulIq2SCoopmat = MatMulIqGemmCoopmatKernel.TryCreate(device, spvDir, QuantizationType.IQ2_S, iq2: iq2Codebooks);
            created._matmulIq3XxsCoopmat = MatMulIqGemmCoopmatKernel.TryCreate(device, spvDir, QuantizationType.IQ3_XXS, iq3: iq3Codebooks);
            created._matmulIq3SCoopmat = MatMulIqGemmCoopmatKernel.TryCreate(device, spvDir, QuantizationType.IQ3_S, iq3: iq3Codebooks);
            // #1064 / #1069 / #1677: formats with a native coopmat GEMM need no F16 scratch; it is sized only for what it still serves.
            created._iqF16Prefill = IqF16PrefillMatmul.TryCreate(device, spvDir, matmulF16GemmCoopmat,
                MaxF16PrefillElements(weights, created.HasNativeCoopmatGemm));
        }
        catch
        {
            created.Dispose();
            throw;
        }
        return created;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
    {
        // Public Forward: run the shared core (embedding + layers + final RMSNorm)
        // into _state.NormOutput offset 0, then dispatch the lm_head + alloc + download
        // the per-seq logits tensor. ForwardBatch reuses RunForwardCore with a stacked
        // capture buffer (one slot per simple seq) instead of running per-seq lm_head.
        int vocabSize = Config.VocabSize;

        // Rows the LM head covers: 1 (last row) unless all-row logits were requested (#564) and
        // the batch fits. Resolved BEFORE any recording: growing the logits buffer invalidates the
        // kernels' descriptor caches, which must never happen against an open command buffer.
        int headRows = tokenIds.Length <= _allRowLogitsLimit ? tokenIds.Length : 1;
        var logitsBuf = headRows == 1 ? _state.Logits : EnsureMultiRowLogits(headRows, vocabSize);

        ProfBeginForward(tokenIds.Length);
        RunForwardCore(tokenIds, positions, kvCache,
            captureLastNormedRowTo: null, captureSlot: 0, headRows: headRows);

        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        _prof?.BeginSubmit(cmdBuf);
        KernelSupport.HostToComputeBarrier(cmdBuf);

        RecordMatmul(cmdBuf, _weights.OutputWeight, _weights.OutputDeviceQuantType,
            _state.NormOutput, logitsBuf,
            outputDim: _weights.OutputOutputDim, inputDim: _weights.OutputInputDim, seqLen: headRows);
        if (_currentLora is not null) ModelSite.ApplyHead(cmdBuf, _currentLora, _state.NormOutput, logitsBuf, headRows, Config.HiddenSize, vocabSize);   // #2333: lm_head delta on the raw logits
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.LmHead);

        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _prof?.BeforeSubmit(cmdBuf);
        _submit.SubmitAndWait();
        _prof?.AfterSubmit();
        ProfEndForward();

        var shape = new TensorShape(headRows, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
        unsafe
        {
            var dest = new Span<float>((void*)result.DataPointer, headRows * vocabSize);
            _device.Download(logitsBuf, dest);
        }
        return result;
    }

    // Batch length up to which Forward returns a logit row per position. Default 1 = last row only,
    // the historical behaviour; widened on request by TrySetAllRowLogitsLimit (#564).
    private int _allRowLogitsLimit = 1;
    private VulkanDevice.Buffer? _multiRowLogits;
    private int _multiRowLogitsRows;

    /// <inheritdoc/>
    public int MaxAllRowLogitsLength => _allRowLogitsLimit;

    /// <inheritdoc/>
    public bool TrySetAllRowLogitsLimit(int maxSeqLen)
    {
        if (maxSeqLen > _allRowLogitsLimit)
            _allRowLogitsLimit = maxSeqLen;
        return _allRowLogitsLimit >= maxSeqLen;
    }

    private VulkanDevice.Buffer EnsureMultiRowLogits(int rows, int vocab)
    {
        if (_multiRowLogits is not null && _multiRowLogitsRows >= rows)
            return _multiRowLogits;

        _multiRowLogits?.Dispose();
        _multiRowLogits = _device.AllocateHostReadback((long)rows * vocab * sizeof(float));
        _multiRowLogitsRows = rows;
        // A freed handle can be recycled into this allocation and the kernels key descriptor sets
        // on the handle; see VulkanQwen3HybridDenseTransformerModel.EnsureMultiRowLogits.
        InvalidateKernelCaches();
        return _multiRowLogits;
    }

    /// <summary>
    /// Forward with a caller-supplied per-sequence SSM state — the per-token recurrent state the
    /// continuous-batch scheduler threads so concurrent sequences don't share the model-owned default.
    /// Null falls back to <c>_ssmCache</c> (single-sequence behaviour). Attention layers use
    /// <paramref name="kvCache"/> as usual.
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ISsmState? ssmState)
    {
        VulkanSsmStateCache? prev = _activeSsm;
        _activeSsm = ResolveSsm(ssmState);
        try { return Forward(tokenIds, positions, deviceId, kvCache); }
        finally { _activeSsm = prev; }
    }

    private VulkanSsmStateCache? ResolveSsm(ISsmState? ssmState)
    {
        if (ssmState is null) return null; // use _ssmCache
        if (ssmState is VulkanSsmStateCache cache)
        {
            if (cache.NumSsmLayers != _ssmCache.NumSsmLayers)
                throw new ArgumentException(
                    $"SsmState covers {cache.NumSsmLayers} SSM layers but this model has {_ssmCache.NumSsmLayers}.",
                    nameof(ssmState));
            return cache;
        }
        throw new ArgumentException(
            $"VulkanNemotronHTransformerModel requires a {nameof(VulkanSsmStateCache)}; got {ssmState.GetType().Name}.",
            nameof(ssmState));
    }

    /// <inheritdoc/>
    public bool SupportsThreadedSequenceState => true;

    /// <inheritdoc/>
    public IRecurrentSequenceState? CreateSequenceState() => CreateSsmState();

    /// <summary>Allocates a fresh per-sequence SSM state for this model (device-local).</summary>
    public VulkanSsmStateCache CreateSsmState() => new(_device, _ssm, _ssmCache.NumSsmLayers);

    /// <summary>
    /// Runs the shared NemotronH forward body (embedding + per-layer SSM/GQA/FFN +
    /// final RMSNorm on the last token), leaving the post-final-RMSNorm row in
    /// <see cref="VulkanNemotronHForwardState.NormOutput"/> at offset 0. When
    /// <paramref name="captureLastNormedRowTo"/> is non-null, the same row is ALSO
    /// copied via <c>vkCmdCopyBuffer</c> to <c>captureLastNormedRowTo[captureSlot * hidden]</c>
    /// in the same submit — this is the snapshot the batched lm_head consumes in
    /// <see cref="ForwardBatch"/>. Submits and waits before returning.
    /// </summary>
    /// <remarks>
    /// <para>
    /// All per-layer dispatches (SSM scan, GQA attention, FFN) are dispatched per-seq:
    /// the NemotronH Mamba2 SSM state is per-token recurrent so it cannot be batched
    /// across sequences without an architecture-specific batched-scan kernel. The
    /// terminal lm_head IS amenable to fan-out — that's the only fusion target of the
    /// batched path, mirroring the Phase 5a CPU stacked-buffer pattern.
    /// </para>
    /// <para>
    /// Identical to the previous monolithic <c>Forward</c> body up to (and including)
    /// the final RMSNorm; the lm_head matmul + tensor allocation + download have been
    /// hoisted to the caller. The split has no observable effect on Forward semantics
    /// — the extra submit boundary between the core forward and the per-seq lm_head
    /// matmul carries only one extra submit/wait (the previous monolithic submit was
    /// already waited on at end-of-Forward).
    /// </para>
    /// </remarks>
    private void RunForwardCore(
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, IKvCache? kvCache,
        VulkanDevice.Buffer? captureLastNormedRowTo, int captureSlot, int headRows = 1)
    {
        if (tokenIds.Length != positions.Length)
            throw new ArgumentException("tokenIds and positions must have the same length.");

        int seqLen = tokenIds.Length;
        if (seqLen == 0) throw new ArgumentException("tokenIds must be non-empty.", nameof(tokenIds));

        // Argument checks and scratch growth first (#2539): a refused forward leaves the model-owned SSM state (another handle's sequence) as it was.
        ValidateTokenIds(tokenIds);
        bool scratchResized = _state.EnsureCapacity(seqLen);
        if (scratchResized)
            InvalidateKernelCaches();
        EnsureRoutingCapture(seqLen);   // test seam (#2143); a bool check when off

        // #1786: a forward on the model-owned SSM state that starts at position 0 is a new sequence (with or without a KV cache, #2531): drop the
        // previous prompt's conv history and SSM state before recording (mirrors the CPU host). Threaded state is untouched. Before the owner bind.
        if (_activeSsm is null && positions[0] == 0)
            ResetSequenceState();
        BindLoraOwners(kvCache, positions[0] > 0);   // #2143: before any recording; refuses a foreign continuation

        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        float eps = Config.NormEpsilon;

        UploadPositions(positions);

        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        _prof?.BeginSubmit(cmdBuf);
        KernelSupport.HostToComputeBarrier(cmdBuf);

        RecordPendingRecurrentOps(cmdBuf);   // #1237: a deferred rollback, then the verify's checkpoint

        _state.ResetHiddenSlot();
        RecordEmbeddingGather(cmdBuf, tokenIds);
        if (_embedGather is not null) KernelSupport.ComputeToComputeBarrier(cmdBuf);
        else KernelSupport.TransferToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Embed);
        if (_currentLora is not null) ModelSite.ApplyEmbedding(cmdBuf, _currentLora, tokenIds, _state.HiddenState, Config.VocabSize, Config.HiddenSize);   // #2333

        var kinds = _layout.LayerKind;
        for (int layer = 0; layer < Config.NumLayers; layer++)
        {
            ref readonly var lw = ref _weights.Layers[layer];
            RecordDFlashTap(cmdBuf, layer);

            // Pre-sublayer RMSNorm: HiddenState → NormOutput. Shared across all three kinds.
            _rmsnorm.Record(cmdBuf, _state.HiddenState, lw.AttnNormWeight, _state.NormOutput,
                rowCount: seqLen, n: hiddenSize, eps: eps);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);

            switch (kinds[layer])
            {
                case HybridLayerKind.Ssm:
                    RecordSsmLayer(cmdBuf, layer, lw.Ssm!.Value, seqLen, eps);
                    break;
                case HybridLayerKind.Attention:
                    RecordAttentionLayer(cmdBuf, layer, lw.Attention!.Value, seqLen, positions,
                        numHeads, numKvHeads, headDim, kvCache);
                    break;
                case HybridLayerKind.Ffn when lw.Moe is { } moeLayer:
                    RecordMoeFfnLayer(cmdBuf, layer, moeLayer, seqLen);
                    break;
                case HybridLayerKind.Ffn:
                    RecordFfnLayer(cmdBuf, layer, lw.Ffn!.Value, seqLen);
                    break;
                default:
                    throw new InvalidOperationException(
                        $"Unknown HybridLayerKind {kinds[layer]} at layer {layer}.");
            }

            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            // Residual add: NewHidden = OldHidden + NormOutput. OldHidden aliases Residual
            // (same slot); the add writes into AddScratch (alternate slot); we then rotate.
            _add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch, seqLen * hiddenSize);
            _state.RotateHiddenSlot();
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);

            if (layer < Config.NumLayers - 1)
            {
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
                if (_prof is not null)
                {
                    // Profiling submits per layer: the query pool holds one submit's marks (#1048). Changes timing, not results.
                    KernelSupport.ComputeToHostBarrier(cmdBuf);
                    _prof.BeforeSubmit(cmdBuf);
                    _submit.SubmitAndWait();
                    _prof.AfterSubmit();
                    _submit.Begin();
                    cmdBuf = _submit.CommandBuffer;
                    _prof.BeginSubmit(cmdBuf);
                    KernelSupport.HostToComputeBarrier(cmdBuf);
                }
            }
        }

        RecordDFlashTap(cmdBuf, Config.NumLayers);

        // Final RMSNorm on the last headRows tokens (1 unless all-row logits were requested).
        long rowBytes = (long)hiddenSize * sizeof(float);
        long headSrcOffset = (long)(seqLen - headRows) * rowBytes;
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.NormOutput,
            srcOffset: (ulong)headSrcOffset, dstOffset: 0, size: (ulong)(headRows * rowBytes));
        KernelSupport.TransferToComputeBarrier(cmdBuf);

        _rmsnorm.Record(cmdBuf, _state.NormOutput, _weights.OutputNormWeight, _state.NormOutput,
            rowCount: headRows, n: hiddenSize, eps: eps);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);

        // Optionally snapshot the normed last row into a caller-owned scratch buffer at
        // the given slot. Used by ForwardBatch to gather every simple seq's last hidden
        // row into a stacked [N_simple, hidden] scratch before dispatching one batched
        // lm_head matmul.
        if (captureLastNormedRowTo is not null)
        {
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.NormOutput, captureLastNormedRowTo,
                srcOffset: 0,
                dstOffset: (ulong)((long)captureSlot * rowBytes),
                size: (ulong)rowBytes);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
        }

        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _prof?.BeforeSubmit(cmdBuf);
        _submit.SubmitAndWait();
        _prof?.AfterSubmit();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Re-zeroes the model-owned SSM state cache (conv history + hidden state) used by every forward that does not carry a caller-supplied
    /// per-sequence state container. Callers that treat each forward as an independent sequence
    /// (perplexity windows) must call this between sequences — see issue #261.
    /// </remarks>
    public void ResetSequenceState()
    {
        DropPendingRecurrentOps();   // #1237: a deferred checkpoint save/restore is moot once the state is zeroed
        _ssmCache.Reset();
    }

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <summary>
    /// Phase 5f mirror — NemotronH <c>ForwardBatch</c> override. Mirrors the dense
    /// <see cref="VulkanTransformerModel.ForwardBatch"/> partition / fall-through
    /// shape but, because the NemotronH hybrid mixes per-token recurrent Mamba2 SSM
    /// layers with GQA layers, the entire per-layer loop runs per-sequence. Only the
    /// terminal RMSNorm + lm_head are fused into a single batched dispatch over a
    /// stacked <c>[N_simple, hidden]</c> buffer — same stacked-buffer pattern as the
    /// Phase 5a CPU lm_head fusion.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Per the task partitioning: SSM layers go per-seq (state is per-token recurrent);
    /// GQA layers could in principle batch at <c>seqLen = Σ N_i</c>, but interleaving
    /// batched/per-seq dispatches across layers would require unpacking/repacking the
    /// hidden state between layer boundaries — far more LoC than the win justifies for
    /// the typical 3-7 GQA layers per NemotronH stack. Future work could add an
    /// architecture-specific batched Mamba2 scan kernel and revisit; today the dense
    /// host's full layer-loop fusion does not apply here.
    /// </para>
    /// <para>
    /// Complex sequences (LoRA adapter — the NemotronH path does not support LoRA today
    /// so this is purely defensive — or a non-<see cref="VulkanNemotronHKvCache"/> cache
    /// type) fall through to the existing per-seq Forward.
    /// </para>
    /// </remarks>
    public IReadOnlyList<ITensor> ForwardBatch(
        IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();

        // Runtime LoRA (#2143): every request's adapter is admitted before any device work (#2108), so a refusal leaves no request half run.
        bool anyAdapter = false;
        for (int i = 0; i < requests.Count; i++)
            if (requests[i].Adapter is { } ra) { RequireAdapterAcceptable(ra); anyAdapter = true; }

        // 2+ requests need per-seq SSM state — a null would silently share the model-owned _ssmCache and
        // corrupt concurrent decode (mirrors the Mamba-3 / Qwen3-MoE multi-seq contract). Checked before
        // the adapter branch: adapted sequences share the same recurrent-state hazard.
        if (requests.Count >= 2)
        {
            for (int i = 0; i < requests.Count; i++)
            {
                if (requests[i].SsmState is null)
                    throw new ArgumentException(
                        $"VulkanNemotronHTransformerModel.ForwardBatch with {requests.Count} requests requires " +
                        $"every request to supply a per-seq SsmState; request[{i}] has none.",
                        nameof(requests));
            }
        }

        // A batch with an adapter runs per sequence through the adapter-aware forward, each request with its OWN adapter (or none):
        // no cross-sequence fusion, because the stacked LM-head fan below has no delta hook.
        // ... and every request's state ownership (#2143): a foreign continuation is refused before the first request runs.
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            CheckLoraOwners(r.KvCache, ResolveSsm(r.SsmState) ?? _ssmCache, NemotronHLora.Applied(r.Adapter), r.Positions.Span[0] > 0);
        }

        if (anyAdapter)
        {
            AdmitBatchLoraUploads(requests);   // every upload of the batch admitted before any request runs (#2140)
            var adapted = new ITensor[requests.Count];
            try
            {
                for (int i = 0; i < requests.Count; i++)
                {
                    var r = requests[i];
                    adapted[i] = ForwardAdapted(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.SsmState, r.Adapter);
                }
            }
            catch
            {
                foreach (var t in adapted) t?.Dispose();
                throw;
            }
            return adapted;
        }

        if (requests.Count == 1)
        {
            var r0 = requests[0];
            return new[] { Forward(r0.TokenIds.Span, r0.Positions.Span, deviceId, r0.KvCache, r0.SsmState) };
        }

        // Partition simple / complex. Simple = KvCache is a VulkanNemotronHKvCache
        // (or null — uncached SSM-only forwards are accepted by the per-seq path too).
        var simpleIdx = new List<int>(requests.Count);
        var complexIdx = new List<int>(requests.Count);
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            bool simple = r.KvCache is VulkanNemotronHKvCache || r.KvCache is null;
            (simple ? simpleIdx : complexIdx).Add(i);
        }

        var results = new ITensor[requests.Count];

        // Complex fallback — delegate to per-seq Forward. Today this is only a
        // non-Vulkan KvCache; the per-seq Forward will throw if it cannot honour
        // the cache type, identical to the un-batched contract.
        foreach (int i in complexIdx)
        {
            var r = requests[i];
            results[i] = Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.SsmState);
        }

        // Fewer than 2 simple seqs: no batching benefit; just run through per-seq Forward.
        if (simpleIdx.Count < 2)
        {
            foreach (int i in simpleIdx)
            {
                var r = requests[i];
                results[i] = Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.SsmState);
            }
            return results;
        }

        ForwardBatchSimpleLmHeadFan(requests, simpleIdx, deviceId, results);
        return results;
    }

    /// <summary>
    /// Inner batched dispatch for the simple sub-batch: per-seq <see cref="RunForwardCore"/>
    /// with a stacked capture buffer + one batched lm_head matmul over the stacked
    /// <c>[N_simple, hidden]</c> normed last-row snapshot.
    /// </summary>
    private unsafe void ForwardBatchSimpleLmHeadFan(
        IReadOnlyList<SequenceForwardRequest> requests,
        List<int> simpleIdx, int deviceId, ITensor[] results)
    {
        int hiddenSize = Config.HiddenSize;
        int vocabSize = Config.VocabSize;
        int simpleCount = simpleIdx.Count;

        // Ensure batch-scratch is large enough. Allocate lazily on first use.
        _batchScratch ??= new VulkanNemotronHForwardBatchScratch(_device, hiddenSize, vocabSize);
        bool batchResized = _batchScratch.EnsureCapacity(simpleCount);
        if (batchResized)
            InvalidateKernelCaches();

        var lastRowHidden = _batchScratch.LastRowHidden!;
        var batchedLogits = _batchScratch.BatchedLogits!;

        // Per-seq forward (with the captured-row hook) — every simple seq writes its
        // post-final-RMSNorm last row into lastRowHidden at its slot index.
        for (int s = 0; s < simpleCount; s++)
        {
            var r = requests[simpleIdx[s]];
            // Thread this sequence's per-seq SSM state through RecordSsmLayer (set on the instance,
            // single-threaded; ForwardBatch already guards count>=2 against null state).
            VulkanSsmStateCache? prev = _activeSsm;
            _activeSsm = ResolveSsm(r.SsmState);
            try
            {
                RunForwardCore(r.TokenIds.Span, r.Positions.Span, r.KvCache,
                    captureLastNormedRowTo: lastRowHidden, captureSlot: s);
            }
            finally { _activeSsm = prev; }
        }

        // Batched lm_head — one matmul over the stacked [N_simple, hidden] capture
        // buffer producing [N_simple, vocab].
        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);

        RecordMatmul(cmdBuf, _weights.OutputWeight, _weights.OutputDeviceQuantType,
            lastRowHidden, batchedLogits,
            outputDim: _weights.OutputOutputDim, inputDim: _weights.OutputInputDim, seqLen: simpleCount);

        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();

        // Download + split into per-seq [1, vocab] host tensors.
        int totalLogits = checked(simpleCount * vocabSize);
        float[] hostBuf = new float[totalLogits];
        _device.Download(batchedLogits, hostBuf.AsSpan());
        for (int s = 0; s < simpleCount; s++)
        {
            int reqIdx = simpleIdx[s];
            var shape = new TensorShape(1, vocabSize);
            var tensor = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
            var src = hostBuf.AsSpan(s * vocabSize, vocabSize);
            src.CopyTo(new Span<float>((void*)tensor.DataPointer, vocabSize));
            results[reqIdx] = tensor;
        }
    }

    /// <summary>
    /// Records the 12-step SSM sub-layer composed of the 6 SSM kernels plus reused matmuls.
    /// Mirrors the CPU oracle <c>NemotronHTransformerModel.ForwardSsmBody</c> step-for-step:
    /// (1) ssm_in matmul, (2) build conv_input by concatenating cached state with z's xBC slice,
    /// (3) conv1d_causal + (4) silu, (5) save the new state, (6) dt = dt slice + dtBias,
    /// (7) split xBC into x/B/C, (8) selective scan, (9) y += x*D, (10) silu(z)*y,
    /// (11) group rmsnorm, (12) ssm_out matmul into NormOutput.
    /// </summary>
    private void RecordSsmLayer(
        nint cmdBuf, int absoluteLayerIndex, VulkanNemotronHWeights.SsmLayerBuffers ssmW,
        int seqLen, float eps)
    {
        int dInner = _ssm.DInner;
        int dConv = _ssm.DConv;
        int nHead = _ssm.NHead;
        int headDim = _ssm.HeadDim;
        int dState = _ssm.DState;
        int nGroup = _ssm.NGroup;
        int convDim = _ssm.ConvDim;
        int groupDim = dInner / nGroup;
        int inProjDim = _ssm.InputProjectionDim;
        int bcDim = nGroup * dState;
        int dtOffset = 2 * dInner + 2 * nGroup * dState;

        int ssmOrdinal = _ssmLayerOrdinal[absoluteLayerIndex];
        var activeSsm = _activeSsm ?? _ssmCache;
        var convStateBuf = activeSsm.GetConvStateBuffer(ssmOrdinal);
        var ssmStateBuf = activeSsm.GetSsmStateBuffer(ssmOrdinal);

        // 1. ssm_in matmul: NormOutput[seqLen, hidden] @ InWeight^T → Zxbcdt[seqLen, inProjDim]
        RecordMatmul(cmdBuf, ssmW.InWeight, ssmW.InDeviceQuantType, _state.NormOutput, _state.Zxbcdt,
            outputDim: ssmW.InOutputDim, inputDim: ssmW.InInputDim, seqLen: seqLen, scale: ssmW.InScale);
        ApplyLoraVk(cmdBuf, absoluteLayerIndex, "in_proj", _state.NormOutput, _state.Zxbcdt, seqLen, ssmW.InInputDim, ssmW.InOutputDim);   // after the per-tensor scale (#2143)
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjGdn);

        // 2. ConvInput = concat(conv_state[(d_conv-1)*conv_dim], xBC rows from Zxbcdt)
        //    Step (a): copy cached conv_state into ConvInput[0 .. (d_conv-1)*conv_dim).
        //    Step (b): for each token t copy Zxbcdt[t, dInner..dInner+convDim] into
        //              ConvInput[((d_conv-1)+t)*convDim .. ].
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        long convStateBytes = (long)(dConv - 1) * convDim * sizeof(float);
        if (convStateBytes > 0)
        {
            RecordCopyBufferRange(cmdBuf, convStateBuf, _state.ConvInput,
                srcOffset: 0, dstOffset: 0, size: (ulong)convStateBytes);
        }
        long inProjRowBytes = (long)inProjDim * sizeof(float);
        long convDimBytes = (long)convDim * sizeof(float);
        for (int t = 0; t < seqLen; t++)
        {
            ulong srcOff = (ulong)((long)t * inProjRowBytes + dInner * sizeof(float));
            ulong dstOff = (ulong)(((long)(dConv - 1) + t) * convDimBytes);
            RecordCopyBufferRange(cmdBuf, _state.Zxbcdt, _state.ConvInput,
                srcOffset: srcOff, dstOffset: dstOff, size: (ulong)convDimBytes);
        }
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.CopyFanout);
        RecordSsmRowSnapshot(cmdBuf, ssmOrdinal, seqLen, convOnly: true);

        // 3. Conv1d causal → XBC.
        _conv1dCausal.Record(cmdBuf, _state.ConvInput, ssmW.Conv1dWeight, ssmW.Conv1dBias, _state.XBC,
            dConv: dConv, channels: convDim, seqLen: seqLen);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        // 4. SiLU on XBC in place.
        _siluInplace.Record(cmdBuf, _state.XBC, n: seqLen * convDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        // 5. Save state: copy last (d_conv-1) rows of ConvInput (pre-SiLU values) back into
        //    conv_state. The CPU oracle reads from indices [seqLen, seqLen+1, …, seqLen+dConv-2]
        //    of ConvInput, i.e. the rows numbered seqLen..(seqLen+dConv-2). Copy
        //    contiguous (d_conv-1)*convDim bytes starting at byte-offset seqLen*convDimBytes.
        // A read-only speculative verify (#1237) leaves the conv state alone: the commit writes the accepted row's window.
        if (convStateBytes > 0 && !_roVerify)
        {
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            ulong saveSrcOffset = (ulong)((long)seqLen * convDimBytes);
            RecordCopyBufferRange(cmdBuf, _state.ConvInput, convStateBuf,
                srcOffset: saveSrcOffset, dstOffset: 0, size: (ulong)convStateBytes);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
        }

        ProfMark(cmdBuf, VulkanOpProfiler.Cat.GdnPre);

        // 6. dt = Zxbcdt[:, dtOffset..dtOffset+nHead] + DtBias.
        //    Per-token copy Zxbcdt slice → DtBuf, then BiasAdd in place.
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        long dtRowBytes = (long)nHead * sizeof(float);
        for (int t = 0; t < seqLen; t++)
        {
            ulong srcOff = (ulong)((long)t * inProjRowBytes + dtOffset * sizeof(float));
            ulong dstOff = (ulong)((long)t * dtRowBytes);
            RecordCopyBufferRange(cmdBuf, _state.Zxbcdt, _state.DtBuf,
                srcOffset: srcOff, dstOffset: dstOff, size: (ulong)dtRowBytes);
        }
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.CopyFanout);
        _biasAdd.Record(cmdBuf, _state.DtBuf, ssmW.DtBias, seqLen, nHead);
        // The mamba2Scan call below is the consumer of DtBuf; the split kernel below
        // doesn't touch DtBuf, so it can run concurrently. The compute→compute barrier
        // after the split kernel covers both the bias_add → scan and split → scan deps.

        // 7. Split XBC[t, :] into SsmX[t, 0..dInner], SsmB[t, 0..bcDim], SsmC[t, 0..bcDim].
        //    XBC's row is laid out as [x | B | C]. One fused compute dispatch
        //    replaces the previous per-token loop of 3 vkCmdCopyBuffer regions
        //    (one each for x, B, C) — same math, no transfer↔compute stage
        //    transition, dispatch count drops from O(3·seqLen) to 1 per SSM
        //    layer. Bit-equal to the per-token-copy path (pure F32 strided
        //    load/store, no FP arithmetic).
        _ssmSplitXbc.Record(cmdBuf, _state.XBC, _state.SsmX, _state.SsmB, _state.SsmC,
            seqLen: seqLen, dInner: dInner, bcDim: bcDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.GdnPre);
        RecordSsmRowSnapshot(cmdBuf, ssmOrdinal, seqLen, convOnly: false);

        // 8. Mamba2 selective scan: state, SsmX, DtBuf, A, SsmB, SsmC -> SsmY.
        RecordMamba2Scan(cmdBuf, ssmStateBuf, _state.SsmX, _state.DtBuf, ssmW.A, _state.SsmB, _state.SsmC, _state.SsmY, seqLen,
            writeState: !_roVerify);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.GdnScanCore);

        // 9. SsmY += SsmX * D
        _ssmDSkip.Record(cmdBuf, _state.SsmY, _state.SsmX, ssmW.D,
            seqLen: seqLen, nHead: nHead, headDim: headDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.GdnPre);

        // 10. Extract z = Zxbcdt[t, 0..dInner] into SsmZ, then SwiGLU(SsmZ, SsmY) → SsmY.
        //     Per-token copy of dInner-wide slice from row offset 0.
        long ssmXRowBytes = (long)dInner * sizeof(float);
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        for (int t = 0; t < seqLen; t++)
        {
            ulong srcOff = (ulong)((long)t * inProjRowBytes);
            ulong dstOff = (ulong)((long)t * ssmXRowBytes);
            RecordCopyBufferRange(cmdBuf, _state.Zxbcdt, _state.SsmZ,
                srcOffset: srcOff, dstOffset: dstOff, size: (ulong)ssmXRowBytes);
        }
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.CopyFanout);

        // SwiGLU computes silu(gate) * up — feed z as gate, SsmY as up. The kernel
        // requires distinct buffers, so we route the result back through SsmZ then
        // copy SsmZ → SsmY for the next steps. (SwiGLU into SsmY would alias 'up'.)
        _swiglu.Record(cmdBuf, _state.SsmZ, _state.SsmY, _state.SsmZ, n: seqLen * dInner);
        // Barrier the SwiGLU shader_write before the device-to-device copy.
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        long ssmYTotalBytes = (long)seqLen * ssmXRowBytes;
        RecordCopyBufferRange(cmdBuf, _state.SsmZ, _state.SsmY,
            srcOffset: 0, dstOffset: 0, size: (ulong)ssmYTotalBytes);
        KernelSupport.TransferToComputeBarrier(cmdBuf);

        // 11. Group RMSNorm on SsmY in place.
        _groupRmsNorm.Record(cmdBuf, _state.SsmY, ssmW.NormWeight,
            seqLen: seqLen, nGroup: nGroup, groupDim: groupDim, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.GdnPostGate);

        // 12. ssm_out matmul: SsmY @ OutWeight^T → NormOutput.
        RecordMatmul(cmdBuf, ssmW.OutWeight, ssmW.OutDeviceQuantType, _state.SsmY, _state.NormOutput,
            outputDim: ssmW.OutOutputDim, inputDim: ssmW.OutInputDim, seqLen: seqLen, scale: ssmW.OutScale);
        ApplyLoraVk(cmdBuf, absoluteLayerIndex, "out_proj", _state.SsmY, _state.NormOutput, seqLen, ssmW.OutInputDim, ssmW.OutOutputDim);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjGdn);
    }

    /// <summary>
    /// The Mamba-2 selective scan of <paramref name="seqLen"/> rows into <paramref name="state"/> (in place). One dispatch serves the
    /// forward and the #1237 rollback replay, so a replay of rows 0..r leaves exactly the state the forward passed through after row r.
    /// </summary>
    private void RecordMamba2Scan(nint cmdBuf, VulkanDevice.Buffer state, VulkanDevice.Buffer x, VulkanDevice.Buffer dt, VulkanDevice.Buffer a,
        VulkanDevice.Buffer b, VulkanDevice.Buffer c, VulkanDevice.Buffer y, int seqLen, bool writeState = true)
    {
        int nHead = _ssm.NHead, headDim = _ssm.HeadDim, dState = _ssm.DState, nGroup = _ssm.NGroup;
        if (ScanKeepsStateInRegisters)
        {
            // Register-resident state, 4 lanes per row (#572): 3-4x on prefill, and it removes the
            // per-token global state round trip that dominated Nemotron-H prefill AND decode.
            _mamba2ScanRegs!.Record(cmdBuf, state, x, dt, a, b, c, y,
                nHead: nHead, headDim: headDim, dState: dState, nGroup: nGroup, seqLen: seqLen, writeState: writeState);
        }
        else
        {
            if (!writeState) throw new InvalidOperationException("Only the register scan can run read-only.");
            _mamba2Scan.Record(cmdBuf, state, x, dt, a, b, c, y,
                nHead: nHead, headDim: headDim, dState: dState, nGroup: nGroup, seqLen: seqLen);
        }
    }

    /// <summary>
    /// Records the GQA attention sub-layer for one layer. Reads from <c>NormOutput</c> (the
    /// post-pre-norm activation) and writes the o_proj result back into <c>NormOutput</c>.
    /// </summary>
    private void RecordAttentionLayer(
        nint cmdBuf, int absoluteLayerIndex, VulkanNemotronHWeights.AttentionLayerBuffers attnW,
        int seqLen, ReadOnlySpan<int> positions,
        int numHeads, int numKvHeads, int headDim, IKvCache? kvCache)
    {
        int kvStride = numKvHeads * headDim;

        // Q/K/V projections — read NormOutput, write Q/K/V.
        RecordMatmul(cmdBuf, attnW.Q, attnW.QDeviceQuantType, _state.NormOutput, _state.Q,
            outputDim: attnW.QOutputDim, inputDim: attnW.QInputDim, seqLen: seqLen);
        RecordMatmul(cmdBuf, attnW.K, attnW.KDeviceQuantType, _state.NormOutput, _state.K,
            outputDim: attnW.KOutputDim, inputDim: attnW.KInputDim, seqLen: seqLen);
        RecordMatmul(cmdBuf, attnW.V, attnW.VDeviceQuantType, _state.NormOutput, _state.V,
            outputDim: attnW.VOutputDim, inputDim: attnW.VInputDim, seqLen: seqLen);
        ApplyLoraVk(cmdBuf, absoluteLayerIndex, "q_proj", _state.NormOutput, _state.Q, seqLen, attnW.QInputDim, attnW.QOutputDim);
        ApplyLoraVk(cmdBuf, absoluteLayerIndex, "k_proj", _state.NormOutput, _state.K, seqLen, attnW.KInputDim, attnW.KOutputDim);
        ApplyLoraVk(cmdBuf, absoluteLayerIndex, "v_proj", _state.NormOutput, _state.V, seqLen, attnW.VInputDim, attnW.VOutputDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjAttn);

        // NO position encoding here (issue #372): llama.cpp's nemotron-h.cpp and HF's
        // NemotronHAttention rotate nothing — position information comes entirely
        // from the Mamba2 layers. Mirrors the CPU model's ForwardAttentionBody.

        VulkanDevice.Buffer kSrc, vSrc;
        int seqKv;
        int positionOffset;
        if (kvCache is VulkanNemotronHKvCache vkCache)
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            vkCache.RecordUpdate(cmdBuf, _state.K, _state.V, positions, seqLen, absoluteLayerIndex);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            kSrc = vkCache.GetKeysBuffer(absoluteLayerIndex);
            vSrc = vkCache.GetValuesBuffer(absoluteLayerIndex);
            seqKv = vkCache.CurrentLength;
            positionOffset = positions[0];
        }
        else
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            kSrc = _state.K;
            vSrc = _state.V;
            seqKv = seqLen;
            positionOffset = 0;
        }

        if (seqLen > 1 && seqLen <= RowExactMaxTokens && RowExactEnabled && kvCache is VulkanNemotronHKvCache)
        {
            // #1237: each row through the decode attention over the cache prefix it would see as a decode step (the batch's K/V
            // are already written): a small batch is bit-identical to seqLen decode steps.
            long rowBytes = (long)numHeads * headDim * sizeof(float);
            for (int r = 0; r < seqLen; r++)
            {
                KernelSupport.ComputeToTransferBarrier(cmdBuf);
                RecordCopyBufferRange(cmdBuf, _state.Q, _state.RowQ, (ulong)(r * rowBytes), 0, (ulong)rowBytes);
                KernelSupport.TransferToComputeBarrier(cmdBuf);
                RecordDecodeAttention(cmdBuf, _state.RowQ, kSrc, vSrc, _state.RowAttn, positions[r] + 1, positions[r],
                    numHeads, numKvHeads, headDim);
                KernelSupport.ComputeToTransferBarrier(cmdBuf);
                RecordCopyBufferRange(cmdBuf, _state.RowAttn, _state.AttnOutput, 0, (ulong)(r * rowBytes), (ulong)rowBytes);
                KernelSupport.TransferToComputeBarrier(cmdBuf);
            }
        }
        else if (_splitKvAttention is not null && seqLen == 1
            && headDim <= VulkanSplitKvAttentionKernel.MaxHeadDim
            && VulkanSplitKvAttentionKernel.WouldSplit(seqKv, numHeads))
        {
            // Decode: split the KV range across many workgroups (Flash-Decoding).
            // Engages from seqKv >= 17 with the shipping heuristic (issue #331);
            // only seqKv <= 16 falls through to the per-token kernel.
            _splitKvAttention.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0);
        }
        else if (_flashAttentionCoopmat is not null && seqLen > 1)
        {
            _flashAttentionCoopmat.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0);
        }
        else if (_flashAttention is not null && seqLen > 1 && headDim <= _flashAttention.SupportedMaxHeadDim)
        {
            _flashAttention.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0);
        }
        else
        {
            _attention.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0);
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        ProfMark(cmdBuf, VulkanOpProfiler.Cat.AttnCore);
        // Output projection → NormOutput (mirrors the GQA contract for the residual add).
        RecordMatmul(cmdBuf, attnW.O, attnW.ODeviceQuantType, _state.AttnOutput, _state.NormOutput,
            outputDim: attnW.OOutputDim, inputDim: attnW.OInputDim, seqLen: seqLen);
        ApplyLoraVk(cmdBuf, absoluteLayerIndex, "o_proj", _state.AttnOutput, _state.NormOutput, seqLen, attnW.OInputDim, attnW.OOutputDim);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjAttn);
    }

    /// <summary>
    /// Records the squared-ReLU FFN sub-layer for one layer. Up matmul → ReluSquaredInplace
    /// → Down matmul into NormOutput.
    /// </summary>
    private void RecordFfnLayer(
        nint cmdBuf, int layer, VulkanNemotronHWeights.FfnLayerBuffers ffnW, int seqLen)
    {
        int intermediateSize = ffnW.UpOutputDim;

        RecordMatmul(cmdBuf, ffnW.Up, ffnW.UpDeviceQuantType, _state.NormOutput, _state.FfnIntermediate,
            outputDim: ffnW.UpOutputDim, inputDim: ffnW.UpInputDim, seqLen: seqLen);
        ApplyLoraVk(cmdBuf, layer, "up_proj", _state.NormOutput, _state.FfnIntermediate, seqLen, ffnW.UpInputDim, ffnW.UpOutputDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        _reluSquared.Record(cmdBuf, _state.FfnIntermediate, n: seqLen * intermediateSize);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        RecordMatmul(cmdBuf, ffnW.Down, ffnW.DownDeviceQuantType, _state.FfnIntermediate, _state.NormOutput,
            outputDim: ffnW.DownOutputDim, inputDim: ffnW.DownInputDim, seqLen: seqLen);
        ApplyLoraVk(cmdBuf, layer, "down_proj", _state.FfnIntermediate, _state.NormOutput, seqLen, ffnW.DownInputDim, ffnW.DownOutputDim);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjFfn);
    }

    /// <summary>
    /// Kernels of the nemotron_h_moe routed layer (#402). Created only when the model has a router tensor; the dense Nemotron-H path never
    /// touches them. Expert banks are Q8_0 / Q5_1 (Q5_0 repacked at upload), the K-quants Q4_K / Q5_K / Q6_K (#1045, Nemotron 3.5 Bolt)
    /// or the IQ family (#1057, NVIDIA's official IQ2_XXS Bolt file), so only those indexed matmuls exist here.
    /// </summary>
    private sealed class MoeKernelSet : IDisposable
    {
        public required MoeTopKSigmoidBiasF32Kernel Router { get; init; }
        public required MoeBroadcastF32Kernel Broadcast { get; init; }
        public required MoeWeightedScatterF32Kernel Scatter { get; init; }
        public required MoeIndexedMatmulQ5_1F32Kernel IndexedQ5_1 { get; init; }
        /// <summary>F32-activation indexed kernel over PACKED Q5_0 banks (#1225).</summary>
        public required MoeIndexedMatmulQ5_1F32Kernel IndexedQ5_0 { get; init; }
        public required MoeIndexedMatmulQ8_0F32Kernel IndexedQ8_0 { get; init; }
        public required MoeIndexedMatmulQ4_KF32Kernel IndexedQ4_K { get; init; }
        public required MoeIndexedMatmulQ5_KF32Kernel IndexedQ5_K { get; init; }
        public required MoeIndexedMatmulQ6_KF32Kernel IndexedQ6_K { get; init; }
        public QuantizeQ8_1RowsKernel? Quantize { get; init; }
        public MoeIndexedMatmulQ5_1MmvqKernel? MmvqQ5_1 { get; init; }
        /// <summary>dp4a MMVQ over PACKED Q5_0 banks (#1225).</summary>
        public MoeIndexedMatmulQ5_1MmvqKernel? MmvqQ5_0 { get; init; }
        public MoeIndexedMatmulQ8_0MmvqKernel? MmvqQ8_0 { get; init; }
        public MoeIndexedMatmulKQuantMmvqKernel? MmvqQ4_K { get; init; }
        public MoeIndexedMatmulKQuantMmvqKernel? MmvqQ5_K { get; init; }
        public MoeIndexedMatmulKQuantMmvqKernel? MmvqQ6_K { get; init; }
        /// <summary>Multi-row (NR output rows per workgroup) Q4_K MMVQ with the xDiv broadcast (#1049); null when disabled or missing.</summary>
        public MoeIndexedMatmulKQuantMmvqKernel? MmvqQ4_KMr { get; init; }
        /// <summary>Multi-row Q5_K MMVQ (#1049), the down-projection twin; null when disabled or missing.</summary>
        public MoeIndexedMatmulKQuantMmvqKernel? MmvqQ5_KMr { get; init; }
        public required VulkanDevice.Buffer UnitScale { get; init; }   // per-expert output scale, all ones

        // Expert-grouped prefill (#1046); null when the device / SPIR-V set lacks them (the layer keeps the indexed path).
        public MoeExpertOffsetsKernel? ExpertOffsets { get; init; }
        public MoeBuildTileListKernel? BuildTileList { get; init; }
        public MoeExpandGatherGroupF32Kernel? GatherGroupF32 { get; init; }
        public MoeExpandGatherGroupQ8_1Kernel? GatherGroupQ8_1 { get; init; }
        public MoeWeightedScatterGroupedF32Kernel? ScatterGrouped { get; init; }
        public MoeGroupedMatmulKQuantMmqKernel? GroupedMmqQ4_K { get; init; }
        public MoeGroupedMatmulKQuantMmqKernel? GroupedMmqQ5_K { get; init; }
        public MoeGroupedMatmulKQuantCoopmatKernel? GroupedCoopmatQ4_K { get; init; }
        public MoeGroupedMatmulKQuantCoopmatKernel? GroupedCoopmatQ5_K { get; init; }
        public MoeGroupedMatmulKQuantCoopmatKernel? GroupedCoopmatQ6_K { get; init; }
        /// <summary>Grouped coopmat for Q5_1, Q5_0 and Q8_0 banks (#1225), 16-row tiles; null when unsupported.</summary>
        public IMoeGroupedF32Kernel? GroupedCoopmatQ5_1 { get; init; }
        public IMoeGroupedF32Kernel? GroupedCoopmatQ5_0 { get; init; }

        /// <summary>Int8-coopmat grouped GEMMs (#1226, RDNA3/3.5): Q8_1 expert-sorted activations, 64-row tiles; null elsewhere.</summary>
        public MatMulMmqCm1Kernel? GroupedCm1Q8_0 { get; init; }
        public MatMulMmqCm1Kernel? GroupedCm1Q5_0 { get; init; }
        public MatMulMmqCm1Kernel? GroupedCm1Q4_K { get; init; }

        /// <summary>The 32-row-tile twins of the grouped int8-coopmat kernels (#2041), keyed by (bank type, row tile); empty when unavailable.</summary>
        public IReadOnlyDictionary<(QuantizationType, int), MatMulMmqCm1Kernel> GroupedCm1Narrow { get; init; }
            = new Dictionary<(QuantizationType, int), MatMulMmqCm1Kernel>();

        /// <summary>The int8-coopmat grouped kernel for a bank of type <paramref name="qt"/> with <paramref name="rowTile"/> token rows per tile (64 or 32), or null.</summary>
        public MatMulMmqCm1Kernel? GroupedCm1(QuantizationType qt, int rowTile = MatMulMmqCm1Kernel.RowTile)
        {
            if (rowTile != MatMulMmqCm1Kernel.RowTile)
                return GroupedCm1Narrow.TryGetValue((qt, rowTile), out var narrow) ? narrow : null;
            return qt switch
            {
                QuantizationType.Q8_0 => GroupedCm1Q8_0,
                QuantizationType.Q5_0 => GroupedCm1Q5_0,
                QuantizationType.Q4_K => GroupedCm1Q4_K,
                _ => null,
            };
        }
        public IMoeGroupedF32Kernel? GroupedCoopmatQ8_0 { get; init; }

        // IQ-family banks (#1057, NVIDIA's official IQ2_XXS Bolt file): one indexed dp4a MMVQ kernel per bank format present in the model
        // (mandatory: there is no F32-activation IQ arm) and, where the device has them, the grouped coopmat prefill kernels.
        public required IReadOnlyDictionary<MoeIqQuant, MoeIndexedMatmulIqMmvqKernel> MmvqIq { get; init; }
        public required IReadOnlyDictionary<MoeIqQuant, MoeGroupedMatmulIqCoopmatKernel> GroupedCoopmatIq { get; init; }
        /// <summary>The iq1s grid for IQ1_M banks; owned here because the host's dense kernels never need it.</summary>
        public Iq1Codebooks? Iq1 { get; init; }

        /// <summary>The indexed IQ MMVQ kernel for a bank of type <paramref name="qt"/>, or null when <paramref name="qt"/> is not an IQ bank.</summary>
        public MoeIndexedMatmulIqMmvqKernel? IqMmvq(QuantizationType qt)
            => MoeIqFormats.FromQuantizationType(qt) is { } f && MmvqIq.TryGetValue(f, out var kernel) ? kernel : null;

        /// <summary>Whether the shared grouped glue (offsets, F32/Q8_1 gather, grouped scatter) exists.</summary>
        public bool HasGroupedGlue => ExpertOffsets is not null && ScatterGrouped is not null;

        /// <summary>The dp4a grouped MMQ kernel for a bank of type <paramref name="qt"/>, or null.</summary>
        public MoeGroupedMatmulKQuantMmqKernel? GroupedMmq(QuantizationType qt) => qt switch
        {
            QuantizationType.Q4_K => GroupedMmqQ4_K,
            QuantizationType.Q5_K => GroupedMmqQ5_K,
            _ => null,
        };

        /// <summary>The coopmat grouped kernel (F32 activations) for a bank of type <paramref name="qt"/>: K-quant or IQ family (#1057), or null.</summary>
        public IMoeGroupedF32Kernel? GroupedCoopmat(QuantizationType qt) => qt switch
        {
            QuantizationType.Q4_K => GroupedCoopmatQ4_K,
            QuantizationType.Q5_K => GroupedCoopmatQ5_K,
            QuantizationType.Q6_K => GroupedCoopmatQ6_K,
            QuantizationType.Q5_1 => GroupedCoopmatQ5_1,
            QuantizationType.Q5_0 => GroupedCoopmatQ5_0,
            QuantizationType.Q8_0 => GroupedCoopmatQ8_0,
            _ => MoeIqFormats.FromQuantizationType(qt) is { } f && GroupedCoopmatIq.TryGetValue(f, out var iq) ? iq : null,
        };

        /// <summary>True when a bank of type <paramref name="bankQt"/> has a dp4a MMVQ kernel (and the Q8_1 activation quantizer exists).</summary>
        public bool CanMmvq(QuantizationType bankQt) => Quantize is not null && bankQt switch
        {
            QuantizationType.Q5_1 => MmvqQ5_1 is not null,
            QuantizationType.Q5_0 => MmvqQ5_0 is not null,
            QuantizationType.Q8_0 => MmvqQ8_0 is not null,
            QuantizationType.Q4_K => MmvqQ4_K is not null,
            QuantizationType.Q5_K => MmvqQ5_K is not null,
            QuantizationType.Q6_K => MmvqQ6_K is not null,
            _ => IqMmvq(bankQt) is not null,
        };

        public void Invalidate()
        {
            Router.InvalidateDescriptorCache(); Broadcast.InvalidateDescriptorCache(); Scatter.InvalidateDescriptorCache();
            IndexedQ5_1.InvalidateDescriptorCache(); IndexedQ5_0.InvalidateDescriptorCache(); IndexedQ8_0.InvalidateDescriptorCache();
            IndexedQ4_K.InvalidateDescriptorCache(); IndexedQ5_K.InvalidateDescriptorCache(); IndexedQ6_K.InvalidateDescriptorCache();
            Quantize?.InvalidateDescriptorCache(); MmvqQ5_1?.InvalidateDescriptorCache(); MmvqQ5_0?.InvalidateDescriptorCache(); MmvqQ8_0?.InvalidateDescriptorCache();
            MmvqQ4_K?.InvalidateDescriptorCache(); MmvqQ5_K?.InvalidateDescriptorCache(); MmvqQ6_K?.InvalidateDescriptorCache();
            MmvqQ4_KMr?.InvalidateDescriptorCache(); MmvqQ5_KMr?.InvalidateDescriptorCache();
            ExpertOffsets?.InvalidateDescriptorCache(); BuildTileList?.InvalidateDescriptorCache();
            GatherGroupF32?.InvalidateDescriptorCache(); GatherGroupQ8_1?.InvalidateDescriptorCache(); ScatterGrouped?.InvalidateDescriptorCache();
            GroupedMmqQ4_K?.InvalidateDescriptorCache(); GroupedMmqQ5_K?.InvalidateDescriptorCache();
            GroupedCoopmatQ4_K?.InvalidateDescriptorCache(); GroupedCoopmatQ5_K?.InvalidateDescriptorCache(); GroupedCoopmatQ6_K?.InvalidateDescriptorCache();
            (GroupedCoopmatQ5_1 as LegacyGroupedKernel)?.Kernel.InvalidateDescriptorCache(); (GroupedCoopmatQ8_0 as LegacyGroupedKernel)?.Kernel.InvalidateDescriptorCache();
            (GroupedCoopmatQ5_0 as LegacyGroupedKernel)?.Kernel.InvalidateDescriptorCache();
            GroupedCm1Q8_0?.InvalidateDescriptorCache(); GroupedCm1Q5_0?.InvalidateDescriptorCache(); GroupedCm1Q4_K?.InvalidateDescriptorCache();
            foreach (var narrow in GroupedCm1Narrow.Values) narrow.InvalidateDescriptorCache();
            foreach (var kernel in MmvqIq.Values) kernel.InvalidateDescriptorCache();
            foreach (var kernel in GroupedCoopmatIq.Values) kernel.InvalidateDescriptorCache();
        }

        public void Dispose()
        {
            Router.Dispose(); Broadcast.Dispose(); Scatter.Dispose(); IndexedQ5_1.Dispose(); IndexedQ5_0.Dispose(); IndexedQ8_0.Dispose();
            IndexedQ4_K.Dispose(); IndexedQ5_K.Dispose(); IndexedQ6_K.Dispose();
            Quantize?.Dispose(); MmvqQ5_1?.Dispose(); MmvqQ5_0?.Dispose(); MmvqQ8_0?.Dispose();
            MmvqQ4_K?.Dispose(); MmvqQ5_K?.Dispose(); MmvqQ6_K?.Dispose(); MmvqQ4_KMr?.Dispose(); MmvqQ5_KMr?.Dispose();
            ExpertOffsets?.Dispose(); BuildTileList?.Dispose(); GatherGroupF32?.Dispose(); GatherGroupQ8_1?.Dispose(); ScatterGrouped?.Dispose();
            GroupedMmqQ4_K?.Dispose(); GroupedMmqQ5_K?.Dispose();
            GroupedCoopmatQ4_K?.Dispose(); GroupedCoopmatQ5_K?.Dispose(); GroupedCoopmatQ6_K?.Dispose();
            (GroupedCoopmatQ5_1 as LegacyGroupedKernel)?.Kernel.Dispose(); (GroupedCoopmatQ8_0 as LegacyGroupedKernel)?.Kernel.Dispose();
            (GroupedCoopmatQ5_0 as LegacyGroupedKernel)?.Kernel.Dispose();
            GroupedCm1Q8_0?.Dispose(); GroupedCm1Q5_0?.Dispose(); GroupedCm1Q4_K?.Dispose();
            foreach (var narrow in GroupedCm1Narrow.Values) narrow.Dispose();
            foreach (var kernel in MmvqIq.Values) kernel.Dispose();
            foreach (var kernel in GroupedCoopmatIq.Values) kernel.Dispose();
            Iq1?.Dispose();
            UnitScale.Dispose();
        }
    }

    private MoeKernelSet? _moe;

    /// <summary><c>DOTLLM_VK_NEMOTRON_MOE_MMVQ=0</c> routes the routed experts through the F32-activation indexed kernels (exact reference arm) instead of dp4a MMVQ.</summary>
    internal static bool MoeMmvqEnabled { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_VK_NEMOTRON_MOE_MMVQ") != "0";

    /// <summary>
    /// Widens the routed-MoE scratch spec to cover one more MoE layer (#1045). Nemotron 3.5 Bolt varies the expert count, top-k and
    /// width per layer and runs its experts in a LatentMoE bottleneck, so the scratch takes the maximum of each dimension and every
    /// layer dispatches with its own geometry.
    /// </summary>
    /// <param name="current">The spec covering the MoE layers seen so far, or null before the first one.</param>
    /// <param name="layer">The MoE layer to cover.</param>
    /// <param name="hiddenSize">Model hidden size: the expert input width of a non-latent layer.</param>
    /// <returns>The widened spec.</returns>
    internal static NemotronHMoeScratchSpec WidenMoeSpec(NemotronHMoeScratchSpec? current, NemotronHMoeWeights layer, int hiddenSize)
    {
        int expertDim = layer.HasLatent ? layer.LatentSize : hiddenSize;
        var c = current ?? default;
        return new NemotronHMoeScratchSpec(
            NumExperts: Math.Max(c.NumExperts, layer.NumExperts),
            TopK: Math.Max(c.TopK, layer.NumExpertsPerTok),
            MoeIntermediate: Math.Max(c.MoeIntermediate, layer.MoeIntermediateSize),
            ExpertDim: Math.Max(c.ExpertDim, expertDim),
            LatentSize: Math.Max(c.LatentSize, layer.HasLatent ? layer.LatentSize : 0));
    }

    /// <summary>The IQ-family formats (#1057) among the routed banks of <paramref name="weights"/>.</summary>
    /// <param name="weights">The uploaded layer buffers.</param>
    /// <returns>The distinct IQ bank formats; empty for a K-quant / legacy-quant model.</returns>
    private static HashSet<MoeIqQuant> IqBankFormats(VulkanNemotronHWeights weights)
    {
        var set = new HashSet<MoeIqQuant>();
        foreach (var layer in weights.Layers)
        {
            if (layer.Moe is not { } m) continue;
            if (MoeIqFormats.FromQuantizationType(m.UpBankQuantType) is { } up) set.Add(up);
            if (MoeIqFormats.FromQuantizationType(m.DownBankQuantType) is { } down) set.Add(down);
        }
        return set;
    }

    /// <summary>
    /// Creates the routed-MoE kernels. IQ-family banks (#1057) always get the dp4a MMVQ kernel, whatever <see cref="MoeMmvqEnabled"/> says:
    /// no other indexed arm reads them, so a missing kernel refuses the model instead of leaving the layer without one.
    /// </summary>
    /// <param name="device">Target device.</param>
    /// <param name="spvDir">SPIR-V directory.</param>
    /// <param name="numExperts">Largest expert count of any layer (sizes the unit scale).</param>
    /// <param name="iqFormats">IQ bank formats present in the model.</param>
    /// <param name="iq2">The host's IQ2 codebooks (grid + ksigns); the caller keeps ownership.</param>
    /// <param name="iq3">The host's IQ3 codebooks; the caller keeps ownership.</param>
    /// <returns>The kernel set.</returns>
    private static MoeKernelSet CreateMoeKernels(VulkanDevice device, string spvDir, int numExperts,
        IReadOnlyCollection<MoeIqQuant> iqFormats, Iq2Codebooks iq2, Iq3Codebooks iq3)
    {
        var ones = device.AllocateDeviceLocal((long)numExperts * sizeof(float));
        var host = new float[numExperts];
        Array.Fill(host, 1.0f);
        device.Upload(host, ones);
        bool mmvq = MoeMmvqEnabled && device.HasIntegerDotProduct;
        bool iqBanks = iqFormats.Count > 0;
        var g = MoeGroupedEnabled ? CreateGroupedMoeKernels(device, spvDir, mmvq) : default;

        var iq1 = iqFormats.Contains(MoeIqQuant.IQ1_M) ? Iq1Codebooks.Create(device) : null;
        var mmvqIq = new Dictionary<MoeIqQuant, MoeIndexedMatmulIqMmvqKernel>();
        var groupedIq = new Dictionary<MoeIqQuant, MoeGroupedMatmulIqCoopmatKernel>();
        foreach (var f in iqFormats)
        {
            mmvqIq[f] = MoeIndexedMatmulIqMmvqKernel.TryCreate(device, spvDir, f, iq3, iq2, iq1)
                ?? throw new NotSupportedException(
                    $"nemotron_h_moe has {f} expert banks, but the indexed {f} MMVQ kernel is unavailable (integer dot product or " +
                    $"{MoeIndexedMatmulIqMmvqKernel.ShaderName(f)}.spv missing). No other Vulkan arm reads IQ banks; use --device cpu.");
            if (MoeGroupedEnabled && g.Offsets is not null && MoeGroupedMatmulIqCoopmatKernel.IsSupportedOn(device, spvDir, f))
                groupedIq[f] = MoeGroupedMatmulIqCoopmatKernel.Create(device, spvDir, f, iq3, iq2, iq1);
        }

        return new MoeKernelSet
        {
            MmvqIq = mmvqIq, GroupedCoopmatIq = groupedIq, Iq1 = iq1,
            ExpertOffsets = g.Offsets, BuildTileList = g.Tiles, GatherGroupF32 = g.GatherF32, GatherGroupQ8_1 = g.GatherQ8,
            ScatterGrouped = g.Scatter, GroupedMmqQ4_K = g.Mmq4, GroupedMmqQ5_K = g.Mmq5,
            GroupedCoopmatQ4_K = g.Cm4, GroupedCoopmatQ5_K = g.Cm5, GroupedCoopmatQ6_K = g.Cm6,
            GroupedCoopmatQ5_1 = g.Offsets is not null ? LegacyGroupedKernel.TryCreate(device, spvDir, MoeGroupedLegacyQuant.Q5_1, ones) : null,
            GroupedCoopmatQ5_0 = g.Offsets is not null ? LegacyGroupedKernel.TryCreate(device, spvDir, MoeGroupedLegacyQuant.Q5_0, ones) : null,
            GroupedCm1Q8_0 = g.GatherQ8 is not null && g.Tiles is not null ? MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantizationType.Q8_0, grouped: true) : null,
            GroupedCm1Q5_0 = g.GatherQ8 is not null && g.Tiles is not null ? MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantizationType.Q5_0, grouped: true) : null,
            GroupedCm1Q4_K = g.GatherQ8 is not null && g.Tiles is not null ? MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantizationType.Q4_K, grouped: true) : null,
            GroupedCm1Narrow = g.GatherQ8 is not null && g.Tiles is not null ? CreateNarrowCm1(device, spvDir) : new Dictionary<(QuantizationType, int), MatMulMmqCm1Kernel>(),
            GroupedCoopmatQ8_0 = g.Offsets is not null ? LegacyGroupedKernel.TryCreate(device, spvDir, MoeGroupedLegacyQuant.Q8_0, ones) : null,
            Router = MoeTopKSigmoidBiasF32Kernel.Create(device, spvDir),
            Broadcast = MoeBroadcastF32Kernel.Create(device, spvDir),
            Scatter = MoeWeightedScatterF32Kernel.Create(device, spvDir),
            IndexedQ5_1 = MoeIndexedMatmulQ5_1F32Kernel.Create(device, spvDir),
            IndexedQ5_0 = MoeIndexedMatmulQ5_1F32Kernel.Create(device, spvDir, q5_0: true),
            IndexedQ8_0 = MoeIndexedMatmulQ8_0F32Kernel.Create(device, spvDir),
            IndexedQ4_K = MoeIndexedMatmulQ4_KF32Kernel.Create(device, spvDir),
            IndexedQ5_K = MoeIndexedMatmulQ5_KF32Kernel.Create(device, spvDir),
            IndexedQ6_K = MoeIndexedMatmulQ6_KF32Kernel.Create(device, spvDir),
            // IQ banks run on MMVQ only, so they need the Q8_1 activation quantizer even with the K-quant MMVQ arm switched off.
            Quantize = mmvq || iqBanks
                ? QuantizeQ8_1RowsKernel.TryCreate(device, spvDir)
                    ?? (iqBanks ? throw new NotSupportedException("nemotron_h_moe IQ expert banks need the Q8_1 row quantizer (quantize_q8_1_rows.spv missing).") : null)
                : null,
            MmvqQ5_1 = mmvq ? MoeIndexedMatmulQ5_1MmvqKernel.TryCreate(device, spvDir) : null,
            MmvqQ5_0 = mmvq ? MoeIndexedMatmulQ5_1MmvqKernel.TryCreate(device, spvDir, q5_0: true) : null,
            MmvqQ8_0 = mmvq ? MoeIndexedMatmulQ8_0MmvqKernel.TryCreate(device, spvDir) : null,
            MmvqQ4_K = mmvq ? MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q4_K) : null,
            MmvqQ5_K = mmvq ? MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q5_K) : null,
            MmvqQ6_K = mmvq ? MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q6_K) : null,
            MmvqQ4_KMr = mmvq && MoeUpMultiRow > 1 ? MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q4_K, MoeUpMultiRow) : null,
            MmvqQ5_KMr = mmvq && MoeUpMultiRow > 1 ? MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q5_K, MoeUpMultiRow) : null,
            UnitScale = ones,
        };
    }

    /// <summary>Which expert-matmul arm the last routed layer used; read by tests to prove the intended path ran.</summary>
    internal static class MoePathCounters
    {
        public static long Mmvq;
        public static long F32Indexed;
        /// <summary>Routed layers run on the expert-grouped dp4a MMQ prefill (#1046).</summary>
        public static long GroupedMmq;
        /// <summary>Routed layers run on the expert-grouped coopmat prefill (#1046).</summary>
        public static long GroupedCoopmat;
        /// <summary>Routed layers run on the int8-coopmat grouped prefill (#1226).</summary>
        public static long GroupedCm1;
        /// <summary>Grouped int8-coopmat layers per token-row tile (#2041): 64, 32.</summary>
        public static long Cm1Tile64, Cm1Tile32;
        internal static void RecordCm1RowTile(int rowTile)
            => Interlocked.Increment(ref rowTile == 32 ? ref Cm1Tile32 : ref Cm1Tile64);
        /// <summary>Up projections run on the xDiv broadcast MMVQ (#1049), one-row and multi-row kernels.</summary>
        public static long XDivUp;
        /// <summary>Up projections run on the multi-row Q4_K MMVQ (#1049).</summary>
        public static long MultiRowUp;
        /// <summary>Indexed projections (the down projection) run on the multi-row Q5_K MMVQ (#1049).</summary>
        public static long MultiRowDown;
        /// <summary>Indexed projections run on an IQ-family MMVQ kernel (#1057).</summary>
        public static long IqMmvq;
        /// <summary>Routed layers run on the IQ-family grouped coopmat prefill (#1057); also counted in <see cref="GroupedCoopmat"/>.</summary>
        public static long GroupedIqCoopmat;
        public static void Reset()
        {
            Interlocked.Exchange(ref IqMmvq, 0); Interlocked.Exchange(ref GroupedIqCoopmat, 0);
            Interlocked.Exchange(ref XDivUp, 0); Interlocked.Exchange(ref MultiRowUp, 0); Interlocked.Exchange(ref MultiRowDown, 0);
            Interlocked.Exchange(ref Mmvq, 0); Interlocked.Exchange(ref F32Indexed, 0);
            Interlocked.Exchange(ref GroupedMmq, 0); Interlocked.Exchange(ref GroupedCoopmat, 0); Interlocked.Exchange(ref GroupedCm1, 0);
            Interlocked.Exchange(ref Cm1Tile64, 0); Interlocked.Exchange(ref Cm1Tile32, 0);
        }
    }

    /// <summary>
    /// <c>DOTLLM_VK_NEMOTRON_MOE_XDIV=0</c> restores the broadcast + topK-fold quantize in front of the indexed K-quant up projection (#1049).
    /// On by default: the expert input is quantized once per token and the MMVQ reads row <c>r / topK</c> for routed row <c>r</c>.
    /// </summary>
    internal static bool MoeXDivEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_NEMOTRON_MOE_XDIV") != "0";

    /// <summary>
    /// Output rows per workgroup of the Q4_K up-projection MMVQ (#1049, the #876 multi-row kernel); <c>DOTLLM_VK_NEMOTRON_MOE_MR</c>
    /// overrides, and 0 / 1 keeps the one-row kernel. Read when the model is built.
    /// </summary>
    internal static int MoeUpMultiRow { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_NEMOTRON_MOE_MR"), out int mr) && mr >= 0 ? mr : 2;

    /// <summary><c>DOTLLM_VK_NEMOTRON_MOE_GROUPED=0</c> keeps every routed layer on the indexed (per-row) expert kernels (#1046).</summary>
    internal static bool MoeGroupedEnabled { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_VK_NEMOTRON_MOE_GROUPED") != "0";

    /// <summary>Smallest batch that takes the grouped prefill; below it the indexed MMVQ wins (same threshold as the Qwen3-MoE host).</summary>
    internal static int MoeGroupedMinTokens { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_NEMOTRON_MOE_GROUPED_MIN_TOKENS"), out int t) && t > 0 ? t : 16;

    private readonly record struct GroupedMoeKernels(
        MoeExpertOffsetsKernel? Offsets, MoeBuildTileListKernel? Tiles, MoeExpandGatherGroupF32Kernel? GatherF32,
        MoeExpandGatherGroupQ8_1Kernel? GatherQ8, MoeWeightedScatterGroupedF32Kernel? Scatter,
        MoeGroupedMatmulKQuantMmqKernel? Mmq4, MoeGroupedMatmulKQuantMmqKernel? Mmq5,
        MoeGroupedMatmulKQuantCoopmatKernel? Cm4, MoeGroupedMatmulKQuantCoopmatKernel? Cm5, MoeGroupedMatmulKQuantCoopmatKernel? Cm6);

    /// <summary>
    /// #2041: <c>DOTLLM_VK_NEMOTRON_MOE_CM1_TILE</c> = 32 / 64 pins the token-row tile of the grouped int8-coopmat expert GEMMs;
    /// unset or "auto" picks it per batch from the mean routed rows per expert (<see cref="SelectCm1RowTile"/>).
    /// </summary>
    private static readonly int Cm1RowTileOverride = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_NEMOTRON_MOE_CM1_TILE"), out int t) && t is 32 or 64 ? t : 0;

    /// <summary>The 32-row-tile grouped int8-coopmat kernels for every bank type the 64-row ones serve; entries missing when the SPIR-V is absent.</summary>
    private static Dictionary<(QuantizationType, int), MatMulMmqCm1Kernel> CreateNarrowCm1(VulkanDevice device, string spvDir)
    {
        var map = new Dictionary<(QuantizationType, int), MatMulMmqCm1Kernel>();
        foreach (var qt in new[] { QuantizationType.Q8_0, QuantizationType.Q5_0, QuantizationType.Q4_K })
            foreach (int rt in new[] { 32 })
                if (MatMulMmqCm1Kernel.TryCreate(device, spvDir, qt, grouped: true, rowTile: rt) is { } kernel)
                    map[(qt, rt)] = kernel;
        return map;
    }

    /// <summary>
    /// Token-row tile for the grouped int8-coopmat GEMMs: a 64-row tile over an expert that holds 24 rows is two thirds padding, so batches with a
    /// small mean of <c>seqLen * topK / numExperts</c> rows per expert use 32-row tiles (same arithmetic per row, so bit-identical output).
    /// </summary>
    /// <param name="rows">Routed (token, slot) rows.</param>
    /// <param name="numExperts">Experts in the layer.</param>
    /// <returns>32 or 64.</returns>
    internal static int SelectCm1RowTile(int rows, int numExperts)
    {
        if (Cm1RowTileOverride != 0) return Cm1RowTileOverride;
        int mean = rows / Math.Max(1, numExperts);
        return mean <= Cm1Tile32MaxMeanRows ? 32 : 64;
    }

    /// <summary>Measured on Nemotron 3.5 Lightning (#2041): 32 beats 64 by 13% at 6 rows/expert (pp128), ties at 24 (pp512); 16 loses at both.</summary>
    private const int Cm1Tile32MaxMeanRows = 40;

    /// <summary>
    /// Creates the expert-grouped prefill kernels (#1046), mirroring the Qwen3-MoE host's set (#637 / #691 / #986): the shared glue, the dp4a
    /// MMQ grouped kernels (Q4_K / Q5_K, Q8_1 activations, needs integer dot product) and the coopmat grouped kernels (Q4_K / Q5_K / Q6_K, F16
    /// activations, needs cooperative matrices). Anything missing stays null and the layers it would serve keep the indexed path.
    /// </summary>
    private static GroupedMoeKernels CreateGroupedMoeKernels(VulkanDevice device, string spvDir, bool dp4a)
    {
        if (!MoeExpandGatherGroupF32Kernel.IsSupportedOn(spvDir) || !MoeWeightedScatterGroupedF32Kernel.IsSupportedOn(spvDir))
            return default;
        var offsets = MoeExpertOffsetsKernel.Create(device, spvDir);
        var tiles = MoeBuildTileListKernel.IsSupportedOn(spvDir) ? MoeBuildTileListKernel.Create(device, spvDir) : null;
        var gatherF32 = MoeExpandGatherGroupF32Kernel.Create(device, spvDir);
        var scatter = MoeWeightedScatterGroupedF32Kernel.Create(device, spvDir);

        MoeExpandGatherGroupQ8_1Kernel? gatherQ8 = null;
        MoeGroupedMatmulKQuantMmqKernel? mmq4 = null, mmq5 = null;
        if (dp4a && MoeExpandGatherGroupQ8_1Kernel.IsSupportedOn(spvDir))
        {
            gatherQ8 = MoeExpandGatherGroupQ8_1Kernel.Create(device, spvDir);
            if (MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q4_K))
                mmq4 = MoeGroupedMatmulKQuantMmqKernel.Create(device, spvDir, MoeGroupedKQuant.Q4_K);
            if (MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q5_K))
                mmq5 = MoeGroupedMatmulKQuantMmqKernel.Create(device, spvDir, MoeGroupedKQuant.Q5_K);
        }

        MoeGroupedMatmulKQuantCoopmatKernel? cm4 = null, cm5 = null, cm6 = null;
        if (MoeGroupedMatmulKQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q4_K)
            && MoeGroupedMatmulKQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q5_K))
        {
            // Row-pair shaders (#691) need the indirect tile list; one tile list serves up and down, so all three share one row tile.
            bool rowPair = tiles is not null
                && File.Exists(Path.Combine(spvDir, "moe_grouped_matmul_q4_k_coopmat_m64r2.spv"))
                && File.Exists(Path.Combine(spvDir, "moe_grouped_matmul_q5_k_coopmat_m64r2.spv"))
                && File.Exists(Path.Combine(spvDir, "moe_grouped_matmul_q6_k_coopmat_m64r2.spv"));
            bool q6 = MoeGroupedMatmulKQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q6_K);
            cm4 = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q4_K, rowPair: rowPair);
            cm5 = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q5_K, rowPair: rowPair);
            cm6 = q6 ? MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q6_K, rowPair: rowPair) : null;
            if (cm4.RowTile != cm5.RowTile || (cm6 is not null && cm6.RowTile != cm4.RowTile))
            {
                // One kernel fell back to the 16-row shader: rebuild all on the 16-row form so one tile list fits every pair.
                cm4.Dispose(); cm5.Dispose(); cm6?.Dispose();
                cm4 = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q4_K);
                cm5 = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q5_K);
                cm6 = q6 ? MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q6_K) : null;
            }
        }
        return new GroupedMoeKernels(offsets, tiles, gatherF32, gatherQ8, scatter, mmq4, mmq5, cm4, cm5, cm6);
    }

    /// <summary>
    /// nemotron_h_moe routed-MoE FFN (#402), the Vulkan twin of <c>NemotronHTransformerModel.ForwardMoeFfnBody</c> (llama.cpp
    /// <c>build_ffn_layer</c> / <c>build_moe_ffn</c>): router on the full normed input, sigmoid + selection-only bias, top-k, weights from the
    /// unbiased probabilities (renorm, x scale), ungated relu-squared routed experts, plus the unweighted ungated relu-squared shared expert.
    /// LatentMoE layers (#1045, Nemotron 3.5 Bolt) run the routed experts on <c>ffn_latent_down(x)</c> and send their weighted sum through
    /// <c>ffn_latent_up</c>; the router and the shared expert still read the full x. Every dimension (experts, top-k, width, latent) is
    /// this layer's own. Reads the pre-normed activations from <c>NormOutput</c>, leaves the result there. The shared expert and
    /// <c>latent_down</c> run first: they read <c>NormOutput</c>, which the routed output overwrites.
    /// </summary>
    private void RecordMoeFfnLayer(nint cmdBuf, int layer, VulkanNemotronHWeights.MoeLayerBuffers m, int seqLen)
    {
        var k = _moe ?? throw new InvalidOperationException("MoE kernels were not created for a model with a routed layer.");
        int hidden = Config.HiddenSize;
        int numE = m.NumExperts, topK = m.NumExpertsPerTok, inter = m.MoeIntermediateSize, sharedInter = m.SharedIntermediateSize;
        int rows = seqLen * topK;
        bool latent = m.HasLatent;
        // Routed experts read (and write) the latent width on a LatentMoE layer, the hidden width otherwise.
        int expertDim = latent ? m.LatentSize : hidden;
        var expertIn = latent ? _state.MoeLatentIn! : _state.NormOutput;
        var routedOut = latent ? _state.MoeLatentOut! : _state.NormOutput;

        // Independent readers of NormOutput: shared-expert up, the router and (LatentMoE) latent_down.
        RecordMatmul(cmdBuf, m.SharedUp, m.SharedUpDeviceQuantType, _state.NormOutput, _state.FfnIntermediate,
            outputDim: sharedInter, inputDim: hidden, seqLen: seqLen);
        RecordMatmul(cmdBuf, m.Router, m.RouterDeviceQuantType, _state.NormOutput, _state.MoeRouterLogits!,
            outputDim: numE, inputDim: hidden, seqLen: seqLen);
        if (latent)
            RecordMatmul(cmdBuf, m.LatentDown!, m.LatentDownDeviceQuantType, _state.NormOutput, _state.MoeLatentIn!,
                outputDim: m.LatentSize, inputDim: hidden, seqLen: seqLen);
        // Runtime LoRA (#2143): the deltas of the dense MoE sites join their outputs BEFORE relu-squared / the router top-k / the expert broadcast read them.
        ApplyLoraVk(cmdBuf, layer, NemotronHLora.SharedUp, _state.NormOutput, _state.FfnIntermediate, seqLen, hidden, sharedInter);
        ApplyLoraVk(cmdBuf, layer, NemotronHLora.Router, _state.NormOutput, _state.MoeRouterLogits!, seqLen, hidden, numE);
        if (latent) ApplyLoraVk(cmdBuf, layer, NemotronHLora.LatentDown, _state.NormOutput, _state.MoeLatentIn!, seqLen, hidden, m.LatentSize);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.MoeDense);

        _reluSquared.Record(cmdBuf, _state.FfnIntermediate, n: seqLen * sharedInter);
        k.Router.Record(cmdBuf, _state.MoeRouterLogits!, m.SelectionBias, _state.MoeTopkIndices!, _state.MoeTopkWeights!,
            seqLen: seqLen, numExperts: numE, k: topK, normTopKProb: m.NormalizeWeights, weightsScale: m.WeightsScale);
        RecordRoutingCapture(cmdBuf, layer, seqLen, topK);
        // A small batch keeps the per-(token, slot) indexed kernels, so each row matches its decode step bit for bit (#1237).
        // An active adapter takes the indexed (non-grouped, no xDiv) expert path: its expanded rows are where the per-expert delta hooks in (the grouped coopmat / MMQ prefill has none).
        bool loraActive = _currentLora is not null;
        var grouped = !loraActive && seqLen >= MoeGroupedMinTokens && (seqLen > RowExactMaxTokens || !RowExactEnabled) ? SelectGroupedPath(k, m, expertDim) : GroupedPath.None;
        // #1049: a K-quant up bank on the MMVQ arm reads the per-token rows directly (xDiv = topK), so neither the topK-fold broadcast
        // nor the topK-fold quantize is needed.
        // #1057: so does an IQ-family up bank (its MMVQ kernel takes the same xDiv).
        bool xdivUp = grouped == GroupedPath.None && !loraActive && MoeXDivEnabled && k.CanMmvq(m.UpBankQuantType)
            && (m.UpBankQuantType is QuantizationType.Q4_K or QuantizationType.Q5_K or QuantizationType.Q6_K || k.IqMmvq(m.UpBankQuantType) is not null);
        if (grouped == GroupedPath.None && !xdivUp)
            k.Broadcast.Record(cmdBuf, expertIn, _state.MoeExpandedInput!, seqLen: seqLen, topK: topK, hidden: expertDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        if (_prof is not null)
        {
            // Profiling only: separate the shared-expert down from the routed experts it normally overlaps with.
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.MoeRouted);
        }
        RecordMatmul(cmdBuf, m.SharedDown, m.SharedDownDeviceQuantType, _state.FfnIntermediate, _state.MoeSharedOut!,
            outputDim: hidden, inputDim: sharedInter, seqLen: seqLen);
        ApplyLoraVk(cmdBuf, layer, NemotronHLora.SharedDown, _state.FfnIntermediate, _state.MoeSharedOut!, seqLen, sharedInter, hidden);
        if (_prof is not null)
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.MoeDense);
        }
        if (grouped != GroupedPath.None)
        {
            RecordGroupedExperts(cmdBuf, k, m, grouped, expertIn, routedOut, seqLen, expertDim);
        }
        else
        {
        if (xdivUp)
            RecordXDivUp(cmdBuf, k, m, expertIn, seqLen, expertDim);
        else
            RecordExpertMatmul(cmdBuf, k, m.UpBankQuantType, m.UpBank, _state.MoeExpandedInput!, _state.MoeExpandedInputXq!, _state.MoeExpandedInputXds!,
                _state.MoeUpInter!, mDim: inter, kDim: expertDim, rows: rows, numExperts: numE);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ApplyExpertLoraVk(cmdBuf, layer, "up_proj", _state.MoeExpandedInput!, _state.MoeUpInter!, rows, expertDim, inter);

        _reluSquared.Record(cmdBuf, _state.MoeUpInter!, n: rows * inter);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        RecordExpertMatmul(cmdBuf, k, m.DownBankQuantType, m.DownBank, _state.MoeUpInter!, _state.MoeUpInterXq!, _state.MoeUpInterXds!,
            _state.MoeDownRows!, mDim: expertDim, kDim: inter, rows: rows, numExperts: numE);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ApplyExpertLoraVk(cmdBuf, layer, "down_proj", _state.MoeUpInter!, _state.MoeDownRows!, rows, inter, expertDim);

        k.Scatter.Record(cmdBuf, _state.MoeDownRows!, _state.MoeTopkWeights!, routedOut, seqLen: seqLen, topK: topK, hiddenSize: expertDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }

        ProfMark(cmdBuf, VulkanOpProfiler.Cat.MoeRouted);
        if (latent)
        {
            // Back from the latent: NormOutput = latent_up(weighted expert sum). NormOutput's last readers (shared up, router, latent_down)
            // are behind the barriers above.
            RecordMatmul(cmdBuf, m.LatentUp!, m.LatentUpDeviceQuantType, _state.MoeLatentOut!, _state.NormOutput,
                outputDim: hidden, inputDim: m.LatentSize, seqLen: seqLen);
            ApplyLoraVk(cmdBuf, layer, NemotronHLora.LatentUp, _state.MoeLatentOut!, _state.NormOutput, seqLen, m.LatentSize, hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }

        // Shared expert added unweighted (elementwise, so the in-place a = a + b alias is safe).
        _add.Record(cmdBuf, _state.NormOutput, _state.MoeSharedOut!, _state.NormOutput, seqLen * hidden);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.MoeDense);
    }

    /// <summary>
    /// Indexed K-quant up projection with the xDiv broadcast (#1049): quantize the <c>[seqLen, expertDim]</c> expert input to Q8_1 once and let
    /// routed row <c>r</c> read activation row <c>r / topK</c>. A Q4_K bank takes the multi-row kernel when its width divides the row count.
    /// </summary>
    private void RecordXDivUp(nint cmdBuf, MoeKernelSet k, VulkanNemotronHWeights.MoeLayerBuffers m, VulkanDevice.Buffer expertIn,
        int seqLen, int expertDim)
    {
        int topK = m.NumExpertsPerTok, inter = m.MoeIntermediateSize;
        Interlocked.Increment(ref MoePathCounters.Mmvq);
        Interlocked.Increment(ref MoePathCounters.XDivUp);
        k.Quantize!.Record(cmdBuf, expertIn, _state.MoeTokenXq!, _state.MoeTokenXds!, n: seqLen, k: expertDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (k.IqMmvq(m.UpBankQuantType) is { } iq)
        {
            Interlocked.Increment(ref MoePathCounters.IqMmvq);
            iq.Record(cmdBuf, m.UpBank, _state.MoeTokenXq!, _state.MoeTokenXds!, _state.MoeTopkIndices!, _state.MoeUpInter!,
                m: inter, k: expertDim, n: seqLen * topK, numExperts: m.NumExperts, xDiv: topK);
            return;
        }
        var kernel = m.UpBankQuantType switch
        {
            QuantizationType.Q4_K when k.MmvqQ4_KMr is { } mr && inter % mr.RowsPerGroup == 0 => mr,
            QuantizationType.Q4_K => k.MmvqQ4_K!,
            QuantizationType.Q5_K when k.MmvqQ5_KMr is { } mr5 && inter % mr5.RowsPerGroup == 0 => mr5,
            QuantizationType.Q5_K => k.MmvqQ5_K!,
            _ => k.MmvqQ6_K!,
        };
        if (kernel.RowsPerGroup > 1) Interlocked.Increment(ref MoePathCounters.MultiRowUp);
        kernel.Record(cmdBuf, m.UpBank, _state.MoeTokenXq!, _state.MoeTokenXds!, _state.MoeTopkIndices!, _state.MoeUpInter!,
            m: inter, k: expertDim, n: seqLen * topK, numExperts: m.NumExperts, xDiv: topK);
    }

    /// <summary>Which expert-grouped prefill a routed layer takes (#1046).</summary>
    private enum GroupedPath { None, Mmq, Coopmat, Cm1 }

    /// <summary>
    /// Picks the grouped prefill for a layer: dp4a MMQ when both banks have an MMQ kernel (Q4_K / Q5_K), else coopmat when both have a coopmat
    /// kernel (Q4_K / Q5_K / Q6_K, or an IQ format #1057), else none (the layer keeps the indexed kernels, e.g. Q8_0 / Q5_1 banks). K must be whole 256-blocks.
    /// </summary>
    private static GroupedPath SelectGroupedPath(MoeKernelSet k, VulkanNemotronHWeights.MoeLayerBuffers m, int expertDim)
    {
        if (!k.HasGroupedGlue)
            return GroupedPath.None;
        // #1226: int8 coopmat (iu8 WMMA) on Q8_1 expert-sorted rows, the llama.cpp mul_mat_id path on RDNA3/3.5. Needs the Q8_1 gather,
        // the quantizer and the tile list (64-row tiles).
        if (k.GatherGroupQ8_1 is not null && k.Quantize is not null && k.BuildTileList is not null
            && k.GroupedCm1(m.UpBankQuantType) is { } cmUp && cmUp.SupportsK(expertDim)
            && k.GroupedCm1(m.DownBankQuantType) is { } cmDown && cmDown.SupportsK(m.MoeIntermediateSize))
            return GroupedPath.Cm1;
        // #1225: the legacy-quant (Q5_1 / Q8_0, 32-element block) kernels only need K in whole 64-element staging rounds; Nemotron-3.5
        // Lightning's 2688 / 1856 widths are not 256-multiples.
        // #2432: IQ4_NL joins them (18 B / 32-element blocks, K in whole 64-element rounds as well). Cascade-3 mixes Q5_0 and IQ4_NL banks
        // within a layer (13 of its 23 MoE layers hold an IQ4_NL bank), and those layers used to fall through the 256-multiple guard below
        // to the per-(token, slot) indexed MMVQ prefill. Both kernels tile 16 token rows, which the shared tile list requires.
        if (IsLegacyGroupedBank(m.UpBankQuantType) && IsLegacyGroupedBank(m.DownBankQuantType))
        {
            return expertDim % MoeGroupedMatmulLegacyQuantCoopmatKernel.KGroup == 0
                && m.MoeIntermediateSize % MoeGroupedMatmulLegacyQuantCoopmatKernel.KGroup == 0
                && k.GatherGroupF32 is not null
                && k.GroupedCoopmat(m.UpBankQuantType) is { } legacyUp && k.GroupedCoopmat(m.DownBankQuantType) is { } legacyDown
                && legacyUp.RowTile == legacyDown.RowTile
                ? GroupedPath.Coopmat : GroupedPath.None;
        }
        if (expertDim % 256 != 0 || m.MoeIntermediateSize % 256 != 0)
            return GroupedPath.None;
        if (k.GatherGroupQ8_1 is not null && k.Quantize is not null
            && k.GroupedMmq(m.UpBankQuantType) is not null && k.GroupedMmq(m.DownBankQuantType) is not null)
            return GroupedPath.Mmq;
        // One tile list serves up and down, so the two kernels must share a row tile (a K-quant row-pair kernel is 32 rows, IQ is 16).
        if (k.GatherGroupF32 is not null && k.GroupedCoopmat(m.UpBankQuantType) is { } up && k.GroupedCoopmat(m.DownBankQuantType) is { } down
            && up.RowTile == down.RowTile)
            return GroupedPath.Coopmat;
        return GroupedPath.None;
    }

    private static bool IsLegacyGroupedBank(QuantizationType qt) => qt is QuantizationType.Q5_0 or QuantizationType.Q5_1 or QuantizationType.Q8_0 or QuantizationType.IQ4_NL;

    /// <summary>
    /// <see cref="IMoeGroupedF32Kernel"/> view of a <see cref="MoeGroupedMatmulLegacyQuantCoopmatKernel"/> (#1225): binds the all-ones
    /// per-expert scale with the scale epilogue off, since nemotron_h_moe banks carry no output scale.
    /// </summary>
    private sealed class LegacyGroupedKernel(MoeGroupedMatmulLegacyQuantCoopmatKernel kernel, VulkanDevice.Buffer unitScale) : IMoeGroupedF32Kernel
    {
        public MoeGroupedMatmulLegacyQuantCoopmatKernel Kernel { get; } = kernel;

        public static LegacyGroupedKernel? TryCreate(VulkanDevice device, string spvDir, MoeGroupedLegacyQuant quant, VulkanDevice.Buffer unitScale)
            => MoeGroupedMatmulLegacyQuantCoopmatKernel.IsSupportedOn(device, spvDir, quant)
                ? new LegacyGroupedKernel(MoeGroupedMatmulLegacyQuantCoopmatKernel.Create(device, spvDir, quant), unitScale)
                : null;

        public int RowTile => Kernel.RowTile;

        public int MTiles(int m) => Kernel.MTiles(m);

        public void Record(nint cmdBuf, VulkanDevice.Buffer bank, VulkanDevice.Buffer packedInput, VulkanDevice.Buffer offsets,
            VulkanDevice.Buffer output, int m, int k, int rows, int numExperts, int maxRowsPerExpert = 0)
            => Kernel.Record(cmdBuf, bank, packedInput, offsets, output, unitScale, applyScale: false, m, k, rows, numExperts, maxRowsPerExpert);

        public void RecordIndirect(nint cmdBuf, VulkanDevice.Buffer bank, VulkanDevice.Buffer packedInput, VulkanDevice.Buffer offsetsAndTiles,
            VulkanDevice.Buffer output, VulkanDevice.Buffer dispatchArgs, int dispatchArgsOffset, int m, int k, int rows, int numExperts)
            => Kernel.RecordIndirect(cmdBuf, bank, packedInput, offsetsAndTiles, output, unitScale, applyScale: false, dispatchArgs, dispatchArgsOffset,
                m, k, rows, numExperts);
    }

    /// <summary>
    /// Expert-grouped routed experts for a prefill batch (#1046): sort the (token, slot) rows by expert, run each used expert's up and down
    /// projections as one grouped GEMM over its row tiles (the weights are read once per tile, not once per routed row), and combine through
    /// the inverse permutation. The routed sum lands in <paramref name="routedOut"/> (<c>[seqLen, expertDim]</c>), exactly where the indexed
    /// path's weighted scatter writes it. Buffer reuse: packed input in <c>MoeExpandedInput</c> (F32) or <c>MoeExpandedInputXq/Xds</c> (Q8_1),
    /// packed up rows in <c>MoeUpInter</c>, packed down rows in <c>MoeDownRows</c>.
    /// </summary>
    private void RecordGroupedExperts(
        nint cmdBuf, MoeKernelSet k, VulkanNemotronHWeights.MoeLayerBuffers m, GroupedPath path,
        VulkanDevice.Buffer expertIn, VulkanDevice.Buffer routedOut, int seqLen, int expertDim)
    {
        int numE = m.NumExperts, topK = m.NumExpertsPerTok, inter = m.MoeIntermediateSize;
        int rows = seqLen * topK;
        var indices = _state.MoeTopkIndices!;

        // Rows per expert and their prefix offsets (also resets the scatter cursors).
        k.ExpertOffsets!.Record(cmdBuf, indices, _state.MoeGroupCounts!, _state.MoeGroupOffsets!, _state.MoeGroupCounters!,
            rows: rows, numExperts: numE);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        if (path == GroupedPath.Cm1)
        {
            Interlocked.Increment(ref MoePathCounters.GroupedCm1);
            int rowTile = SelectCm1RowTile(rows, numE);
            var upK = k.GroupedCm1(m.UpBankQuantType, rowTile) ?? k.GroupedCm1(m.UpBankQuantType)!;
            var downK = k.GroupedCm1(m.DownBankQuantType, rowTile) ?? k.GroupedCm1(m.DownBankQuantType)!;
            if (upK.GroupedRowTile != downK.GroupedRowTile) { upK = k.GroupedCm1(m.UpBankQuantType)!; downK = k.GroupedCm1(m.DownBankQuantType)!; }
            rowTile = upK.GroupedRowTile;
            MoePathCounters.RecordCm1RowTile(rowTile);
            // Quantize the [seqLen, expertDim] token rows once, gather them (as Q8_1) into expert order.
            k.Quantize!.Record(cmdBuf, expertIn, _state.MoeTokenXq!, _state.MoeTokenXds!, n: seqLen, k: expertDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            k.GatherGroupQ8_1!.Record(cmdBuf, _state.MoeTokenXq!, _state.MoeTokenXds!, indices, _state.MoeGroupOffsets!, _state.MoeGroupCounters!,
                _state.MoeExpandedInputXq!, _state.MoeExpandedInputXds!, _state.MoeGroupPerm!, _state.MoeGroupInvPerm!,
                rows: rows, k: expertDim, numExperts: numE, topK: topK);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            BuildTiles(cmdBuf, k, numE, upK.MTiles(inter), downK.MTiles(expertDim), rowTile);
            upK.RecordGroupedIndirect(cmdBuf, m.UpBank, _state.MoeExpandedInputXq!, _state.MoeExpandedInputXds!, _state.MoeGroupOffsets!,
                _state.MoeUpInter!, _state.MoeGroupDispatchArgs!, 0, m: inter, k: expertDim, rows: rows, numExperts: numE);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            _reluSquared.Record(cmdBuf, _state.MoeUpInter!, n: rows * inter);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            k.Quantize!.Record(cmdBuf, _state.MoeUpInter!, _state.MoeUpInterXq!, _state.MoeUpInterXds!, n: rows, k: inter);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            downK.RecordGroupedIndirect(cmdBuf, m.DownBank, _state.MoeUpInterXq!, _state.MoeUpInterXds!, _state.MoeGroupOffsets!,
                _state.MoeDownRows!, _state.MoeGroupDispatchArgs!, MoeBuildTileListKernel.ArgsStrideBytes,
                m: expertDim, k: inter, rows: rows, numExperts: numE);
        }
        else if (path == GroupedPath.Mmq)
        {
            Interlocked.Increment(ref MoePathCounters.GroupedMmq);
            var upK = k.GroupedMmq(m.UpBankQuantType)!;
            var downK = k.GroupedMmq(m.DownBankQuantType)!;
            int tileN = upK.SelectRowTile(seqLen);

            // Quantize the [seqLen, expertDim] token rows ONCE, then gather them (as Q8_1) into expert order: topK x less quantize work.
            k.Quantize!.Record(cmdBuf, expertIn, _state.MoeTokenXq!, _state.MoeTokenXds!, n: seqLen, k: expertDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            k.GatherGroupQ8_1!.Record(cmdBuf, _state.MoeTokenXq!, _state.MoeTokenXds!, indices, _state.MoeGroupOffsets!, _state.MoeGroupCounters!,
                _state.MoeExpandedInputXq!, _state.MoeExpandedInputXds!, _state.MoeGroupPerm!, _state.MoeGroupInvPerm!,
                rows: rows, k: expertDim, numExperts: numE, topK: topK);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            bool indirect = BuildTiles(cmdBuf, k, numE, upK.MTiles(inter), downK.MTiles(expertDim), tileN);
            if (indirect)
                upK.RecordIndirect(cmdBuf, m.UpBank, _state.MoeExpandedInputXq!, _state.MoeExpandedInputXds!, _state.MoeGroupOffsets!,
                    _state.MoeUpInter!, _state.MoeGroupDispatchArgs!, 0, m: inter, k: expertDim, rows: rows, numExperts: numE, tileN: tileN);
            else
                upK.Record(cmdBuf, m.UpBank, _state.MoeExpandedInputXq!, _state.MoeExpandedInputXds!, _state.MoeGroupOffsets!,
                    _state.MoeUpInter!, m: inter, k: expertDim, rows: rows, numExperts: numE, tileN: tileN, maxRowsPerExpert: seqLen);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            _reluSquared.Record(cmdBuf, _state.MoeUpInter!, n: rows * inter);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            k.Quantize!.Record(cmdBuf, _state.MoeUpInter!, _state.MoeUpInterXq!, _state.MoeUpInterXds!, n: rows, k: inter);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            if (indirect)
                downK.RecordIndirect(cmdBuf, m.DownBank, _state.MoeUpInterXq!, _state.MoeUpInterXds!, _state.MoeGroupOffsets!,
                    _state.MoeDownRows!, _state.MoeGroupDispatchArgs!, MoeBuildTileListKernel.ArgsStrideBytes,
                    m: expertDim, k: inter, rows: rows, numExperts: numE, tileN: tileN);
            else
                downK.Record(cmdBuf, m.DownBank, _state.MoeUpInterXq!, _state.MoeUpInterXds!, _state.MoeGroupOffsets!,
                    _state.MoeDownRows!, m: expertDim, k: inter, rows: rows, numExperts: numE, tileN: tileN, maxRowsPerExpert: seqLen);
        }
        else
        {
            Interlocked.Increment(ref MoePathCounters.GroupedCoopmat);
            var upK = k.GroupedCoopmat(m.UpBankQuantType)!;
            var downK = k.GroupedCoopmat(m.DownBankQuantType)!;
            if (upK is MoeGroupedMatmulIqCoopmatKernel || downK is MoeGroupedMatmulIqCoopmatKernel)
                Interlocked.Increment(ref MoePathCounters.GroupedIqCoopmat);

            k.GatherGroupF32!.Record(cmdBuf, expertIn, indices, _state.MoeGroupOffsets!, _state.MoeGroupCounters!,
                _state.MoeExpandedInput!, _state.MoeGroupPerm!, _state.MoeGroupInvPerm!,
                rows: rows, hidden: expertDim, numExperts: numE, topK: topK);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            bool indirect = BuildTiles(cmdBuf, k, numE, upK.MTiles(inter), downK.MTiles(expertDim), upK.RowTile);
            if (indirect)
                upK.RecordIndirect(cmdBuf, m.UpBank, _state.MoeExpandedInput!, _state.MoeGroupOffsets!, _state.MoeUpInter!,
                    _state.MoeGroupDispatchArgs!, 0, m: inter, k: expertDim, rows: rows, numExperts: numE);
            else
                upK.Record(cmdBuf, m.UpBank, _state.MoeExpandedInput!, _state.MoeGroupOffsets!, _state.MoeUpInter!,
                    m: inter, k: expertDim, rows: rows, numExperts: numE, maxRowsPerExpert: seqLen);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            _reluSquared.Record(cmdBuf, _state.MoeUpInter!, n: rows * inter);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            if (indirect)
                downK.RecordIndirect(cmdBuf, m.DownBank, _state.MoeUpInter!, _state.MoeGroupOffsets!, _state.MoeDownRows!,
                    _state.MoeGroupDispatchArgs!, MoeBuildTileListKernel.ArgsStrideBytes, m: expertDim, k: inter, rows: rows, numExperts: numE);
            else
                downK.Record(cmdBuf, m.DownBank, _state.MoeUpInter!, _state.MoeGroupOffsets!, _state.MoeDownRows!,
                    m: expertDim, k: inter, rows: rows, numExperts: numE, maxRowsPerExpert: seqLen);
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        // out[t] = sum_slot w[t, slot] * downPacked[invPerm[t * topK + slot]]: no ungroup pass.
        k.ScatterGrouped!.Record(cmdBuf, _state.MoeDownRows!, _state.MoeGroupInvPerm!, _state.MoeTopkWeights!, routedOut,
            seqLen: seqLen, topK: topK, hiddenSize: expertDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
    }

    /// <summary>
    /// Builds the indirect (expert, row-tile) work list for one grouped layer when the kernel exists; returns false when the grouped GEMMs must
    /// use the dense legacy grid instead.
    /// </summary>
    private bool BuildTiles(nint cmdBuf, MoeKernelSet k, int numE, int upMTiles, int downMTiles, int tileRows)
    {
        if (k.BuildTileList is null) return false;
        k.BuildTileList.Record(cmdBuf, _state.MoeGroupOffsets!, _state.MoeGroupDispatchArgs!, numE, upMTiles, downMTiles, tileRows: tileRows);
        KernelSupport.ComputeToIndirectAndComputeBarrier(cmdBuf);
        return true;
    }

    /// <summary>
    /// One routed-expert projection over <paramref name="rows"/> (token, slot) rows: dp4a MMVQ on a Q8_1-quantized copy of the input when
    /// the bank type has one (the decode / default arm), else the F32-activation indexed kernel. <see cref="MoePathCounters"/> records which ran.
    /// Bank types: Q5_1, Q8_0, the K-quants Q4_K / Q5_K / Q6_K (#1045) and the IQ family (#1057, MMVQ only).
    /// </summary>
    private void RecordExpertMatmul(
        nint cmdBuf, MoeKernelSet k, QuantizationType bankQt, VulkanDevice.Buffer bank,
        VulkanDevice.Buffer x, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds, VulkanDevice.Buffer y,
        int mDim, int kDim, int rows, int numExperts)
    {
        var indices = _state.MoeTopkIndices!;
        if (k.CanMmvq(bankQt))
        {
            Interlocked.Increment(ref MoePathCounters.Mmvq);
            k.Quantize!.Record(cmdBuf, x, xq, xds, n: rows, k: kDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            switch (bankQt)
            {
                case QuantizationType.Q5_1:
                    k.MmvqQ5_1!.Record(cmdBuf, bank, xq, xds, indices, y, k.UnitScale, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                    break;
                case QuantizationType.Q5_0:
                    k.MmvqQ5_0!.Record(cmdBuf, bank, xq, xds, indices, y, k.UnitScale, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                    break;
                case QuantizationType.Q8_0:
                    k.MmvqQ8_0!.Record(cmdBuf, bank, xq, xds, indices, y, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                    break;
                case var _ when k.IqMmvq(bankQt) is { } iq:
                    // #1057: IQ-family bank (NVIDIA's official Bolt GGUF is IQ2_XXS).
                    Interlocked.Increment(ref MoePathCounters.IqMmvq);
                    iq.Record(cmdBuf, bank, xq, xds, indices, y, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                    break;
                default:
                    var kq = bankQt switch
                    {
                        QuantizationType.Q4_K => k.MmvqQ4_K!,
                        // #1049: the multi-row Q5_K kernel (the down projection of most Bolt Q4_K_M layers).
                        QuantizationType.Q5_K when k.MmvqQ5_KMr is { } mr5 && mDim % mr5.RowsPerGroup == 0 => mr5,
                        QuantizationType.Q5_K => k.MmvqQ5_K!,
                        _ => k.MmvqQ6_K!,
                    };
                    if (kq.RowsPerGroup > 1) Interlocked.Increment(ref MoePathCounters.MultiRowDown);
                    kq.Record(cmdBuf, bank, xq, xds, indices, y, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                    break;
            }
            return;
        }
        Interlocked.Increment(ref MoePathCounters.F32Indexed);
        switch (bankQt)
        {
            case QuantizationType.Q5_1:
                k.IndexedQ5_1.Record(cmdBuf, bank, x, indices, y, k.UnitScale, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                break;
            case QuantizationType.Q5_0:
                k.IndexedQ5_0.Record(cmdBuf, bank, x, indices, y, k.UnitScale, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                break;
            case QuantizationType.Q8_0:
                k.IndexedQ8_0.Record(cmdBuf, bank, x, indices, y, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                break;
            case QuantizationType.Q4_K:
                k.IndexedQ4_K.Record(cmdBuf, bank, x, indices, y, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                break;
            case QuantizationType.Q5_K:
                k.IndexedQ5_K.Record(cmdBuf, bank, x, indices, y, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                break;
            case QuantizationType.Q6_K:
                k.IndexedQ6_K.Record(cmdBuf, bank, x, indices, y, m: mDim, k: kDim, n: rows, numExperts: numExperts);
                break;
            default:
                throw new InvalidOperationException($"No indexed expert kernel for a resident {bankQt} bank (upload should have refused it).");
        }
    }

    // ── #1048: per-op GPU attribution (env-gated; zero cost when off) ───────────────────────────────────────────────
    // DOTLLM_VK_NEMOTRON_PROFILE=1 times every Forward with BOTTOM_OF_PIPE timestamps per op category (VulkanOpProfiler, #434),
    // submitting per layer so one query pool covers each submit. The table goes to stderr (and appends to
    // DOTLLM_VK_NEMOTRON_PROFILE_OUT). Buckets: proj_gdn = SSM in/out, gdn_pre = conv1d/silu/dt/split/D-skip, gdn_scan_core = the
    // selective scan, gdn_postgate = silu(z) gate + group norm, copy_fanout = the per-token copies, moe_dense = router / shared expert /
    // latent projections, moe_routed = routed experts.

    private static readonly bool ProfileEnabledFromEnv = Environment.GetEnvironmentVariable("DOTLLM_VK_NEMOTRON_PROFILE") == "1";

    /// <summary>Test hook: profile irrespective of the environment.</summary>
    internal bool ProfileOverride { get; set; }

    /// <summary>The most recent completed profile, or null.</summary>
    internal VulkanOpProfileReport? LastProfile { get; private set; }

    private VulkanOpProfiler? _profiler;
    private VulkanOpProfiler? _prof;

    private void ProfBeginForward(int seqLen)
    {
        if (!(ProfileEnabledFromEnv || ProfileOverride)) { _prof = null; return; }
        _profiler ??= new VulkanOpProfiler(_device, _submit);
        _prof = _profiler;
        _prof.BeginForward(seqLen, Config.NumLayers);
    }

    private void ProfEndForward()
    {
        if (_prof is null) return;
        var report = _prof.EndForward();
        _prof = null;
        LastProfile = report;
        string text = report.Format("nemotron-profile");
        if (ProfileEnabledFromEnv) Console.Error.Write(text);
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_NEMOTRON_PROFILE_OUT") is { Length: > 0 } path)
        {
            try { File.AppendAllText(path, text); }
            catch (IOException) { /* diagnostics only */ }
        }
    }

    private void ProfMark(nint cmdBuf, VulkanOpProfiler.Cat cat) => _prof?.Mark(cmdBuf, cat);

    private void InvalidateKernelCaches()
    {
        InvalidateLoraCaches();
        _matmul.InvalidateDescriptorCache();
        _embedGather?.InvalidateDescriptorCache();
        _matmulQ8.InvalidateDescriptorCache();
        _matmulQ8Gemm.InvalidateDescriptorCache();
        _matmulQ8GemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ2K.InvalidateDescriptorCache();
        _matmulQ2KGemm.InvalidateDescriptorCache();
        _matmulQ3K.InvalidateDescriptorCache();
        _matmulQ3KGemm.InvalidateDescriptorCache();
        _matmulQ4K.InvalidateDescriptorCache();
        _matmulQ4KGemm.InvalidateDescriptorCache();
        _matmulQ4KGemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ5_0.InvalidateDescriptorCache();
        _matmulQ5_0Gemm.InvalidateDescriptorCache();
        _matmulQ5_0GemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ5K.InvalidateDescriptorCache();
        _matmulQ5KGemm.InvalidateDescriptorCache();
        _matmulQ6K.InvalidateDescriptorCache();
        _matmulQ6KGemm.InvalidateDescriptorCache();
        _matmulQ6KGemmCoopmat?.InvalidateDescriptorCache();
        _matmulIq4Nl.InvalidateDescriptorCache();
        _matmulIq4NlGemm.InvalidateDescriptorCache();
        _matmulNvfp4?.InvalidateDescriptorCache();
        _exactQ8?.InvalidateDescriptorCache();
        _exactNvfp4?.InvalidateDescriptorCache();
        _exactIq2Xxs?.InvalidateDescriptorCache();
        _exactQ5_0?.InvalidateDescriptorCache(); _exactQ4_0?.InvalidateDescriptorCache();
        _exactQ4K?.InvalidateDescriptorCache(); _exactQ6K?.InvalidateDescriptorCache();
        _matmulNvfp4Coopmat?.InvalidateDescriptorCache();
        _flashAttentionCoopmat?.InvalidateDescriptorCache();
        _matmulIq2XxsCoopmat?.InvalidateDescriptorCache();
        _matmulIq1SCoopmat?.InvalidateDescriptorCache(); _matmulIq2XsCoopmat?.InvalidateDescriptorCache(); _matmulIq2SCoopmat?.InvalidateDescriptorCache();
        _matmulIq3XxsCoopmat?.InvalidateDescriptorCache(); _matmulIq3SCoopmat?.InvalidateDescriptorCache();
        _iqF16Prefill?.InvalidateDescriptorCache();
        _matmulIq4Xs.InvalidateDescriptorCache();
        _matmulIq4XsGemm.InvalidateDescriptorCache();
        _matmulIq2Xxs.InvalidateDescriptorCache();
        _matmulIq2XxsGemm.InvalidateDescriptorCache();
        _matmulIq2Xs.InvalidateDescriptorCache();
        _matmulIq2XsGemm.InvalidateDescriptorCache();
        _matmulIq2S.InvalidateDescriptorCache();
        _matmulIq2SGemm.InvalidateDescriptorCache();
        _matmulIq3Xxs.InvalidateDescriptorCache();
        _matmulIq3XxsGemm.InvalidateDescriptorCache();
        _matmulIq3S.InvalidateDescriptorCache();
        _matmulIq3SGemm.InvalidateDescriptorCache();
        _matmulIq1S.InvalidateDescriptorCache();
        _matmulIq1SGemm.InvalidateDescriptorCache();
        _matmulF16.InvalidateDescriptorCache();
        _matmulF16Gemm.InvalidateDescriptorCache();
        _matmulF16GemmCoopmat?.InvalidateDescriptorCache();
        _matmulBf16.InvalidateDescriptorCache();
        _matmulBf16Gemm.InvalidateDescriptorCache();
        _rmsnorm.InvalidateDescriptorCache();
        _attention.InvalidateDescriptorCache();
        _flashAttention?.InvalidateDescriptorCache();
        _splitKvAttention?.InvalidateDescriptorCache();
        _swiglu.InvalidateDescriptorCache();
        _add.InvalidateDescriptorCache();
        _biasAdd.InvalidateDescriptorCache();
        _conv1dCausal.InvalidateDescriptorCache();
        _siluInplace.InvalidateDescriptorCache();
        _mamba2Scan.InvalidateDescriptorCache();
        _mamba2ScanRegs?.InvalidateDescriptorCache();
        _ssmDSkip.InvalidateDescriptorCache();
        _groupRmsNorm.InvalidateDescriptorCache();
        _reluSquared.InvalidateDescriptorCache();
        _ssmSplitXbc.InvalidateDescriptorCache();
        _moe?.Invalidate();
    }

    /// <summary>
    /// Largest <c>m * k</c> of any projection whose device storage <see cref="IqF16PrefillMatmul"/> serves (#1060): the F16 scratch
    /// capacity. Routed expert banks are excluded (they have their own grouped kernels).
    /// </summary>
    /// <param name="weights">The uploaded layer buffers.</param>
    /// <param name="servedNatively">Formats a native coopmat GEMM serves at prefill (#1064 NVFP4, #1069 IQ2_XXS): they need no scratch.</param>
    /// <returns>The capacity in elements, at least 1.</returns>
    internal static long MaxF16PrefillElements(VulkanNemotronHWeights weights, Func<QuantizationType, bool> servedNatively)
    {
        long max = 1;
        void Take(QuantizationType qt, int m, int k)
        {
            if (IqF16PrefillMatmul.Handles(qt) && !servedNatively(qt))
                max = Math.Max(max, (long)m * k);
        }
        foreach (var layer in weights.Layers)
        {
            if (layer.Ssm is { } s)
            {
                Take(s.InDeviceQuantType, s.InOutputDim, s.InInputDim);
                Take(s.OutDeviceQuantType, s.OutOutputDim, s.OutInputDim);
            }
            if (layer.Attention is { } a)
            {
                Take(a.QDeviceQuantType, a.QOutputDim, a.QInputDim);
                Take(a.KDeviceQuantType, a.KOutputDim, a.KInputDim);
                Take(a.VDeviceQuantType, a.VOutputDim, a.VInputDim);
                Take(a.ODeviceQuantType, a.OOutputDim, a.OInputDim);
            }
            if (layer.Ffn is { } f)
            {
                Take(f.UpDeviceQuantType, f.UpOutputDim, f.UpInputDim);
                Take(f.DownDeviceQuantType, f.DownOutputDim, f.DownInputDim);
            }
            if (layer.Moe is { } m)
            {
                Take(m.SharedUpDeviceQuantType, m.SharedIntermediateSize, weights.HiddenSize);
                Take(m.SharedDownDeviceQuantType, weights.HiddenSize, m.SharedIntermediateSize);
            }
        }
        return max;
    }

    /// <summary>
    /// Dispatches a matmul for a single linear projection: chooses
    /// <see cref="MatMulQ8_0Kernel"/> (decode-path GEMV) when the device-side weight is
    /// Q8_0 and <paramref name="seqLen"/>==1, the batched <see cref="MatMulQ8_0GemmKernel"/>
    /// (or its coopmat variant when available) when Q8_0 and <paramref name="seqLen"/>&gt;1,
    /// and <see cref="MatMulF32Kernel"/> for every non-Q8_0 weight.
    /// </summary>
    /// <remarks>
    /// All Q8_0 kernels require <paramref name="inputDim"/> to be a multiple of 32 (the
    /// Q8_0 group size). The upload path (<see cref="VulkanNemotronHWeights"/>) only keeps
    /// Q8_0 sources on device when that constraint holds — otherwise the source is
    /// dequantised to F32 at upload and lands here as F32, sidestepping the kernel
    /// alignment requirement entirely.
    /// </remarks>
    private void RecordMatmul(
        nint cmdBuf,
        VulkanDevice.Buffer weights, QuantizationType weightQt,
        VulkanDevice.Buffer input, VulkanDevice.Buffer output,
        int outputDim, int inputDim, int seqLen, float scale = 1.0f)
    {
        // #1244: decode and every small batch of an NVFP4 / IQ2_XXS / Q8_0 projection share one deterministic multi-column GEMV that
        // decodes each weight block once for all rows; each row is bit-identical to a decode step.
        if (seqLen <= RowExactMaxTokens && (seqLen == 1 || RowExactEnabled)
            && TryRecordExactGemv(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen, scale))
            return;
        // #1237: a small batch (a speculative verify, its replay, a short prompt) runs the decode GEMV over its rows, so each row is
        // bit-identical to a decode step while every weight row is still read once.
        if (seqLen > 1 && seqLen <= RowExactMaxTokens && RowExactEnabled
            && TryRecordGemvColumns(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen, scale))
            return;
        // #1064: NVFP4 prefill decodes the blocks into shared memory inside the coopmat GEMM and applies X.scale once to the F32
        // accumulator: no F16 copy of the weight.
        if (seqLen > 1 && weightQt == QuantizationType.NVFP4 && _matmulNvfp4Coopmat is not null)
        {
            _matmulNvfp4Coopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen, scale: scale);
            return;
        }
        // #1069: dense IQ2_XXS prefill (Bolt's shared expert) decodes in shared memory too. IQ2_XXS never carries an X.scale.
        if (seqLen > 1 && weightQt == QuantizationType.IQ2_XXS && _matmulIq2XxsCoopmat is not null
            && inputDim % MatMulIq2XxsGemmCoopmatKernel.GroupSize == 0)
        {
            VulkanNemotronHWeights.ThrowIfScaleUnsupported("projection", scale, weightQt);
            _matmulIq2XxsCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
            return;
        }
        // #1677: IQ1_S / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S prefill decodes in shared memory on the same template; none carries an X.scale.
        if (seqLen > 1 && inputDim % MatMulIqGemmCoopmatKernel.GroupSize == 0 && NativeIqCoopmat(weightQt) is { } iqCoopmat)
        {
            VulkanNemotronHWeights.ThrowIfScaleUnsupported("projection", scale, weightQt);
            iqCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
            return;
        }
        // #1060: prefill on an NVFP4 or IQ1/IQ2/IQ3 projection dequantises it to F16 once and runs the coopmat GEMM (the scale, if
        // any, multiplies the output); the scalar GEMMs below were ~20x slower on NVIDIA's Bolt GGUF.
        if (seqLen > 1 && _iqF16Prefill is not null
            && _iqF16Prefill.TryRecord(cmdBuf, weightQt, weights, input, output, outputDim, inputDim, seqLen, scale))
            return;
        if (weightQt == QuantizationType.NVFP4)
        {
            // #1038: the only kernel that takes the per-tensor X.scale.
            (_matmulNvfp4 ?? throw new InvalidOperationException("NVFP4 matmul kernel was not created."))
                .Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen, scale: scale);
            return;
        }

        VulkanNemotronHWeights.ThrowIfScaleUnsupported("projection", scale, weightQt);

        if (weightQt == QuantizationType.Q8_0)
        {
            if (seqLen == 1)
            {
                _matmulQ8.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else if (_matmulQ8GemmCoopmat is not null)
            {
                _matmulQ8GemmCoopmat.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
            else
            {
                _matmulQ8Gemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.Q2_K)
        {
            if (seqLen == 1)
            {
                _matmulQ2K.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else
            {
                _matmulQ2KGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.Q3_K)
        {
            if (seqLen == 1)
            {
                _matmulQ3K.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else
            {
                _matmulQ3KGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.Q4_K)
        {
            if (seqLen == 1)
            {
                _matmulQ4K.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else if (_matmulQ4KGemmCoopmat is not null && seqLen >= 32)
            {
                // 128x128 blocked coopmat tile (#570); below ~32 rows the token tile is mostly padding.
                _matmulQ4KGemmCoopmat.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
            else
            {
                _matmulQ4KGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.Q5_0)
        {
            // Q5_0 (#568): 32-element, 22-byte blocks; F32-in GEMV (decode) / tiled GEMM (prefill).
            // Reaching the trailing F32 arm would reinterpret packed blocks as floats: silently
            // wrong logits, not a crash.
            if (seqLen == 1)
            {
                _matmulQ5_0.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else if (_matmulQ5_0GemmCoopmat is not null && seqLen >= 32)
            {
                // 128x128 blocked coopmat tile (#568): the 128-wide token tile wastes work below ~32 rows.
                _matmulQ5_0GemmCoopmat.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
            else
            {
                _matmulQ5_0Gemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.Q5_K)
        {
            // Q5_K_M decode-path GEMV (seqLen==1) or prefill-path tiled GEMM. Same
            // alignment requirement as Q4_K (inputDim % 256 == 0, enforced by upload).
            if (seqLen == 1)
            {
                _matmulQ5K.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else
            {
                _matmulQ5KGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.Q6_K)
        {
            // Q6_K_M decode-path GEMV (seqLen==1) or prefill-path tiled GEMM. Same
            // alignment as Q4_K / Q5_K (inputDim % 256 == 0, enforced by upload path).
            if (seqLen == 1)
            {
                _matmulQ6K.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else if (_matmulQ6KGemmCoopmat is not null && seqLen >= 32)
            {
                // 128x128 blocked coopmat tile (#578).
                _matmulQ6KGemmCoopmat.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
            else
            {
                _matmulQ6KGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.IQ4_NL)
        {
            if (seqLen == 1)
            {
                _matmulIq4Nl.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else
            {
                _matmulIq4NlGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.IQ4_XS)
        {
            if (seqLen == 1)
            {
                _matmulIq4Xs.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else
            {
                _matmulIq4XsGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.IQ2_XXS)
        {
            if (seqLen == 1)
                _matmulIq2Xxs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
            else
                _matmulIq2XxsGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
        }
        else if (weightQt == QuantizationType.IQ2_XS)
        {
            if (seqLen == 1)
                _matmulIq2Xs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
            else
                _matmulIq2XsGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
        }
        else if (weightQt == QuantizationType.IQ2_S)
        {
            if (seqLen == 1)
                _matmulIq2S.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
            else
                _matmulIq2SGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
        }
        else if (weightQt == QuantizationType.IQ3_XXS)
        {
            if (seqLen == 1)
                _matmulIq3Xxs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
            else
                _matmulIq3XxsGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
        }
        else if (weightQt == QuantizationType.IQ3_S)
        {
            if (seqLen == 1)
                _matmulIq3S.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
            else
                _matmulIq3SGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
        }
        else if (weightQt == QuantizationType.IQ1_S)
        {
            if (seqLen == 1)
            {
                _matmulIq1S.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else
            {
                _matmulIq1SGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.F16)
        {
            // Phase 8: native F16 weights — 2 bytes/element on device. Coopmat GEMM
            // when available, scalar tiled GEMM otherwise.
            if (seqLen == 1)
            {
                _matmulF16.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else if (_matmulF16GemmCoopmat is not null)
            {
                _matmulF16GemmCoopmat.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
            else
            {
                _matmulF16Gemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantizationType.BF16)
        {
            // Phase 8: native BF16 weights — 2 bytes/element on device. No coopmat
            // path for BF16 on this hardware.
            if (seqLen == 1)
            {
                _matmulBf16.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else
            {
                _matmulBf16Gemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else
        {
            _matmul.Record(cmdBuf, weights, input, output, outputDim, inputDim, seqLen);
        }
    }

    private static void RecordCopyBufferRange(
        nint cmdBuf, VulkanDevice.Buffer src, VulkanDevice.Buffer dst,
        ulong srcOffset, ulong dstOffset, ulong size)
    {
        var region = new VkBufferCopy { srcOffset = srcOffset, dstOffset = dstOffset, size = size };
        VulkanApi.vkCmdCopyBuffer(cmdBuf, src.Handle, dst.Handle, 1, region);
    }

    private void ValidateTokenIds(ReadOnlySpan<int> tokenIds)
    {
        int vocab = Config.VocabSize;
        for (int t = 0; t < tokenIds.Length; t++)
        {
            int id = tokenIds[t];
            if ((uint)id >= (uint)vocab)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token id {id} is out of range");
        }
    }

    private void RecordEmbeddingGather(nint cmdBuf, ReadOnlySpan<int> tokenIds)
    {
        int hiddenSize = Config.HiddenSize;
        if (_embedGather is not null)
        {
            // Packed table: a dequantizing compute gather, bit-identical to the F32 row copies (#352, #1174).
            _device.Upload(MemoryMarshal.AsBytes(tokenIds), _state.TokenIdsBuffer);
            _embedGather.Record(cmdBuf, _weights.TokenEmbedding, _state.TokenIdsBuffer, _state.HiddenState,
                tokenIds.Length, hiddenSize, Config.VocabSize);
            return;
        }

        long rowBytes = (long)hiddenSize * sizeof(float);
        var srcBuf = _weights.TokenEmbedding.Handle;
        var dstBuf = _state.HiddenState.Handle;
        for (int t = 0; t < tokenIds.Length; t++)
        {
            int id = tokenIds[t];
            var region = new VkBufferCopy
            {
                srcOffset = (ulong)((long)id * rowBytes),
                dstOffset = (ulong)((long)t * rowBytes),
                size = (ulong)rowBytes,
            };
            VulkanApi.vkCmdCopyBuffer(cmdBuf, srcBuf, dstBuf, 1, region);
        }
    }

    private void UploadPositions(ReadOnlySpan<int> positions)
    {
        var posBytes = MemoryMarshal.AsBytes(positions);
        _device.Upload(posBytes, _state.PositionsBuffer);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _gumbelHostDrawer?.Dispose();
        _loraCache?.Dispose(); _loraTmp?.Dispose(); DisposeLoraKernels(); DisposeRoutingCapture();
        _doraEpilogue?.Dispose(); _doraExpertEpilogue?.Dispose(); _doraCache?.Dispose();
        DisposeDFlash();
        // Phase 5f mirror — ForwardBatch lm_head scratch (null when never invoked).
        _batchScratch?.Dispose();
        _multiRowLogits?.Dispose();
        _submit.Dispose();
        _state.Dispose();
        _weights.Dispose();
        _ssmCache.Dispose();
        // Frees the CPU loader's dequantised norm arrays and detaches it from the GgufFile.
        // The GgufFile is owned by the BuildFromGguf caller, so it is not disposed here.
        _cpuModel?.Dispose();

        _moe?.Dispose();
        _embedGather?.Dispose();
        _profiler?.Dispose();
        _ssmSplitXbc.Dispose();
        _reluSquared.Dispose();
        _groupRmsNorm.Dispose();
        _ssmDSkip.Dispose();
        _mamba2Scan.Dispose();
        _mamba2ScanRegs?.Dispose();
        _siluInplace.Dispose();
        _conv1dCausal.Dispose();
        _biasAdd.Dispose();
        _add.Dispose();
        _swiglu.Dispose();
        _splitKvAttention?.Dispose();
        _flashAttention?.Dispose();
        _attention.Dispose();
        _rmsnorm.Dispose();
        _matmulBf16Gemm.Dispose();
        _matmulBf16.Dispose();
        _matmulF16GemmCoopmat?.Dispose();
        _matmulF16Gemm.Dispose();
        _matmulF16.Dispose();
        _matmulIq1SGemm.Dispose();
        _matmulIq1S.Dispose();
        _matmulIq4XsGemm.Dispose();
        _matmulIq4Xs.Dispose();
        _matmulIq4NlGemm.Dispose();
        _matmulIq4Nl.Dispose();
        _matmulNvfp4?.Dispose();
        _exactQ8?.Dispose();
        _exactQ5_0?.Dispose(); _exactQ4_0?.Dispose(); _exactQ4K?.Dispose(); _exactQ6K?.Dispose();
        _exactNvfp4?.Dispose();
        _exactIq2Xxs?.Dispose();
        _matmulNvfp4Coopmat?.Dispose();
        _flashAttentionCoopmat?.Dispose();
        _matmulIq2XxsCoopmat?.Dispose();
        _matmulIq1SCoopmat?.Dispose(); _matmulIq2XsCoopmat?.Dispose(); _matmulIq2SCoopmat?.Dispose(); _matmulIq3XxsCoopmat?.Dispose(); _matmulIq3SCoopmat?.Dispose();
        _iqF16Prefill?.Dispose();
        _matmulIq3SGemm.Dispose();
        _matmulIq3S.Dispose();
        _matmulIq3XxsGemm.Dispose();
        _matmulIq3Xxs.Dispose();
        _iq3Codebooks.Dispose();
        _matmulIq2SGemm.Dispose();
        _matmulIq2S.Dispose();
        _matmulIq2XsGemm.Dispose();
        _matmulIq2Xs.Dispose();
        _matmulIq2XxsGemm.Dispose();
        _matmulIq2Xxs.Dispose();
        _iq2Codebooks.Dispose();
        _matmulQ6KGemm.Dispose();
        _matmulQ6KGemmCoopmat?.Dispose();
        _matmulQ6K.Dispose();
        _matmulQ5KGemm.Dispose();
        _matmulQ5K.Dispose();
        _matmulQ4KGemm.Dispose();
        _matmulQ4KGemmCoopmat?.Dispose();
        _matmulQ5_0.Dispose();
        _matmulQ5_0Gemm.Dispose();
        _matmulQ5_0GemmCoopmat?.Dispose();
        _matmulQ4K.Dispose();
        _matmulQ3KGemm.Dispose();
        _matmulQ3K.Dispose();
        _matmulQ2KGemm.Dispose();
        _matmulQ2K.Dispose();
        _matmulQ8GemmCoopmat?.Dispose();
        _matmulQ8Gemm.Dispose();
        _matmulQ8.Dispose();
        _matmul.Dispose();

        if (_ownsDevice)
            _device.Dispose();
    }
}
