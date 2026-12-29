using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// Loads all PTX kernel modules and provides typed launch methods for each kernel.
/// Arguments are marshaled as pointer arrays for <see cref="CudaDriverApi.cuLaunchKernel"/>.
/// </summary>
public sealed unsafe partial class CudaKernels : IDisposable
{
    private const int BlockSize = 256;

    /// <summary>
    /// I2_S GEMV output rows processed per block (warp-per-row scheme): the block's
    /// <see cref="BlockSize"/>/32 = 8 warps each own <c>I2S_ROWS_PER_WARP</c> rows. Grid is sized
    /// ceil(n / this). Must stay in sync with <c>I2S_ROWS_PER_BLOCK</c> (= 8 × I2S_ROWS_PER_WARP)
    /// in native/kernels/i2_s_gemv.cu.
    /// </summary>
    private const int I2sRowsPerBlock = 16;

    /// <summary>
    /// PQ2_0 GEMV output rows processed per block (warp-per-row scheme, mirrors
    /// <see cref="I2sRowsPerBlock"/>): 8 warps each own <c>PQ2_0_ROWS_PER_WARP</c>=2 rows. Grid
    /// is sized ceil(n / this). Must stay in sync with <c>PQ2_0_ROWS_PER_BLOCK</c> in
    /// native/kernels/pq2_0_gemv.cu (ROWS_PER_WARP=4 was tried and measured worse — see that
    /// file's comment).
    /// </summary>
    private const int Pq2_0RowsPerBlock = 16;

    /// <summary>
    /// Upper bound on <c>k</c> for routing to the <c>_small</c> PQ2_0 F16 GEMV kernel variants
    /// (<c>pq2_0_gemv_f16in_small</c>/<c>pq2_0_gemv2_f16in_small</c>) instead of the default
    /// (<c>PQ2_0_MAX_K</c>=17408-sized) ones. Must match <c>PQ2_0_MAX_K_SMALL</c> in
    /// native/kernels/pq2_0_gemv.cu — see that file's "Small-K specialization" header comment for
    /// the occupancy-arithmetic rationale (shrinking the static <c>xs[]</c> shared-memory buffer
    /// raises the shared-mem occupancy limit above the register limit for these smaller-k
    /// launches). Exactly Bonsai-27B's attention/GDN input dim (qwen35.embedding_length); the FFN
    /// call sites (k=17408) always exceed this and stay on the default kernels.
    /// </summary>
    private const int Pq2_0MaxKSmall = 5120;

    /// <summary>
    /// Max CUDA blocks for dequant kernel launches. Kernels use grid-stride loops,
    /// so capping grid size amortizes block launch overhead on GPUs with many SMs
    /// (e.g. RTX 3050 has 20 SMs; launching 65K+ blocks per dequant overwhelms the
    /// hardware block scheduler). Value is ~4x typical consumer SM count.
    /// </summary>
    private const int MaxDequantGridSize = 256;

    private readonly CudaModule _rmsnormModule;
    private readonly CudaModule _ropeModule;
    private readonly CudaModule _swigluModule;
    private readonly CudaModule _addModule;
    private readonly CudaModule _softmaxModule;
    private readonly CudaModule _embeddingModule;
    private readonly CudaModule _attentionModule;
    private readonly CudaModule _kvCacheUpdateModule;
    private readonly CudaModule _biasAddModule;
    private readonly CudaModule _perHeadRmsNormModule;
    private readonly CudaModule _convertModule;
    private readonly CudaModule _dequantModule;
    private readonly CudaModule? _dequantIQuantsModule;
    private readonly CudaModule _quantizedGemvModule;
    private readonly CudaModule _fusedAddRmsNormModule;
    private readonly CudaModule _rmsnormF32InModule;
    private readonly CudaModule _addF32Module;
    private readonly CudaModule _embeddingF32OutModule;
    private readonly CudaModule _ropeF32Module;
    private readonly CudaModule _attentionF32Module;
    private readonly CudaModule _swigluF32Module;
    private readonly CudaModule _biasAddF32Module;
    private readonly CudaModule _perHeadRmsNormF32Module;
    private readonly CudaModule _rmsnormF32Module;
    private readonly CudaModule? _copyRmsNormF32Module;
    private readonly CudaModule? _loraDeltaF16Module;
    private readonly nint _loraBReduceF16Func, _loraAApplyF16Func;
    private readonly CudaModule? _loraDeltaQ8Module;
    private readonly nint _loraBReduceQ8Func, _loraAApplyQ8Func;
    private readonly CudaModule? _loraDeltaF16ActModule;
    private readonly CudaModule? _loraEmbedGatherModule;
    private readonly nint _loraBReduceF16ActFunc, _loraAApplyF16ActFunc;
    private readonly nint _loraScaleColsF32Func, _loraScaleColsF16Func;   // lora_embed_gather.ptx: DoRA per-feature scale (#2333)
    private readonly nint _loraEmbedGatherFunc;   // lora_embed_gather_f16.ptx (#2332)
    private readonly CudaModule _quantizedGemvF32InModule;
    private readonly CudaModule? _quantizedGemvMmqModule;
    private readonly nint _quantizedGemvQ2_KMmqFunc;
    private readonly nint _quantizedGemvQ4_KMmqFunc;
    private readonly nint _quantizedGemvQ5_KMmqFunc;
    private readonly nint _quantizedGemvQ6_KMmqFunc;
    private readonly nint _quantizedGemvIQ4_NLMmqFunc;
    private readonly nint _quantizedGemvIQ4_XSMmqFunc;
    // MMVQ-large variants — 1 row per CUDA block, 128 threads (4 warps).
    // Tuned for k≥1024 (≥4 super-blocks/row); fall back to MMQ-4-rows for smaller k.
    private readonly nint _quantizedGemvQ2_KMmvqLargeFunc;
    private readonly nint _quantizedGemvQ4_KMmvqLargeFunc;
    private readonly nint _quantizedGemvQ4_KMmvqCoalescedFunc;
    private readonly nint _quantizedGemvQ4_KMmvqLlamaCppFunc;
    private readonly nint _quantizedGemvQ5_KMmvqLargeFunc;
    private readonly nint _quantizedGemvQ6_KMmvqLargeFunc;
    private readonly nint _quantizedGemvIQ4_NLMmvqLargeFunc;
    private readonly nint _quantizedGemvIQ4_XSMmvqLargeFunc;
    // Pre-Q8_1 variants. Read INT8/dx/sx2 from device-resident scratch (populated
    // once per fused projection group via _quantizeXToQ8_1Func) instead of
    // re-quantizing the input inside every CUDA block. Eliminates the redundant
    // Stage 1 work that scales with output dim n (n× for MMVQ-large, n/4× for MMQ-4-rows).
    private readonly CudaModule? _quantizeXModule;
    private readonly nint _quantizeXToQ8_1Func;
    private readonly nint _quantizeXToQ8_1BatchedFunc;

    // TurboQuant (MSE-stage) KV codec — optional module (turboquant.ptx). The CUDA port of the
    // Vulkan turboquant_{dequant,encode}_f32 shaders. 0 funcs when the PTX is absent/stale.
    private readonly CudaModule? _turboquantModule;
    private readonly nint _turboquantDequantF32Func;
    private readonly nint _turboquantEncodeF32Func;
    private readonly nint _turboquantDequantF16Func;
    private readonly nint _turboquantEncodeF16Func;

    // TurboQuant Q/O rotation (#1892 step 2) — optional module (turboquant_rotate.ptx): rotates the query into K code space and
    // the accumulated attention output back out of V code space. `_dyn` twins read the row count from a device pointer.
    private readonly CudaModule? _tqRotateModule;
    private readonly nint _tqRotateQF16Func;
    private readonly nint _tqRotateQF16DynFunc;
    private readonly nint _tqRotateOF32Func;
    private readonly nint _tqRotateOF32DynFunc;
    private readonly nint _tqRotateQF32Func;   // #2299: F32 query rotation (the Qwen4Exp host keeps Q in F32)
    private readonly nint _tqRotateOF16Func;   // #1892 Task 6: F16 output rotation (the dense attention output is F16)

    // PrismML Hadamard activation transform (hadamard_fwht.ptx) — optional module. The CUDA twin
    // of the Vulkan hadamard_fwht_f32 shader and DotLLM.Cpu.Kernels.Hadamard (issue #479). 0 when
    // the PTX is absent/stale; Hadamard-folded checkpoints then refuse to load on CUDA.
    private readonly CudaModule? _hadamardFwhtModule;
    private readonly nint _hadamardFwhtF32Func;
    private readonly nint _hadamardFwht1024F32Func;   // #1222: blockSize == 1024 fast path

    // Small-S multi-column PQ2_0 GEMV (pq2_0_gemv_multi.ptx) — optional module (issue #482). One
    // exact-width entry point per S = 1..8; index 0 unused. All zero when the PTX is absent, stale or
    // fails to JIT: HasPQ2_0GemvMulti then reports false and seqLen 2..8 PQ2_0 projections keep the
    // dequant+cuBLAS path.
    private readonly CudaModule? _pq2_0GemvMultiModule;
    private readonly nint[] _pq2_0GemvMultiFuncs = new nint[Pq2_0GemvMultiMaxColumns + 1];
    private readonly string? _pq2_0GemvMultiUnavailableReason;
    private readonly bool _hasPQ2_0GemvMulti;   // cached: read on every seqLen 2..8 PQ2_0 projection

    // PQ2_0 GEMV v2 — int8 activations + dp4a (pq2_0_gemv_dp4a.ptx), optional module (issue #485).
    // One activation quantizer plus one exact-width GEMV entry point per S = 1..8 (index 0 unused).
    // All zero when the PTX is absent, stale or fails to JIT: HasPQ2_0GemvDp4a then reports false and
    // the #482 / single-column paths stay in charge.
    private readonly CudaModule? _pq2_0GemvDp4aModule;
    private readonly nint _pq2_0Dp4aQuantizeFunc;
    private readonly nint[] _pq2_0GemvDp4aFuncs = new nint[Pq2_0GemvMultiMaxColumns + 1];
    private readonly string? _pq2_0GemvDp4aUnavailableReason;
    private readonly bool _hasPQ2_0GemvDp4a;   // cached: read on every dp4a-eligible PQ2_0 projection

    // Packed PQ2_0 PREFILL GEMM (pq2_0_mmq_dp4a.ptx) — optional module (issue #490). Two tile
    // instantiations over the same body; consumes #485's quantizer output unchanged. All zero when
    // the PTX is absent, stale or fails to JIT: HasPQ2_0MmqDp4a then reports false and PQ2_0
    // projections wider than the GEMV keep the dequant-to-F16 + cuBLAS path.
    private readonly CudaModule? _pq2_0MmqDp4aModule;
    private readonly nint _pq2_0MmqDp4aBn32Func;
    private readonly nint _pq2_0MmqDp4aBn16Func;
    private readonly string? _pq2_0MmqDp4aUnavailableReason;
    private readonly bool _hasPQ2_0MmqDp4a;   // cached: read on every prefill-width PQ2_0 projection
    // int8 tensor-core tile of the same GEMM (pq2_0_mmq_mma.ptx, issue #1222): compute_86 PTX, so it
    // only loads on sm_80+; absent, the 64-column tile falls back to the dp4a 32-column one.
    private readonly CudaModule? _pq2_0MmqMmaModule;
    // Packed upstream-ggml Q2_0 PREFILL GEMM (issue #2079): q2_0_mmq_dp4a.ptx (two dp4a tiles) and q2_0_mmq_mma.ptx (sm_86+, compute_86 PTX
    // int8 tensor-core tile). Both optional and read the raw 18-byte GGUF blocks in place; they consume the PQ2_0 dp4a quantizer's
    // activation scratch, so HasPQ2_0GemvDp4a must hold too. All zero when absent/stale/unJITable: Q2_0 prefill then keeps the
    // #2074 dequant-to-F16 + cuBLAS expansion fallback.
    private readonly CudaModule? _q2_0MmqDp4aModule;
    private readonly nint _q2_0MmqDp4aBn32Func;
    private readonly nint _q2_0MmqDp4aBn16Func;
    private readonly string? _q2_0MmqUnavailableReason;
    private readonly CudaModule? _q2_0MmqMmaModule;
    private readonly nint _q2_0MmqMmaFunc;
    private readonly nint _pq2_0MmqMmaFunc;
    private readonly nint _quantizedGemvQ2_KMmqPreqFunc;
    private readonly nint _quantizedGemvQ4_KMmqPreqFunc;
    private readonly nint _quantizedGemvQ5_KMmqPreqFunc;
    private readonly nint _quantizedGemvQ6_KMmqPreqFunc;
    private readonly nint _quantizedGemvIQ4_NLMmqPreqFunc;
    private readonly nint _quantizedGemvIQ4_XSMmqPreqFunc;
    private readonly nint _quantizedGemvQ2_KMmvqLargePreqFunc;
    private readonly nint _quantizedGemvQ4_KMmvqLargePreqFunc;
    private readonly nint _quantizedGemvQ5_KMmvqLargePreqFunc;
    private readonly nint _quantizedGemvQ6_KMmvqLargePreqFunc;
    private readonly nint _quantizedGemvIQ4_NLMmvqLargePreqFunc;
    private readonly nint _quantizedGemvIQ4_XSMmvqLargePreqFunc;
    private readonly nint _quantizedGemvQ8_0MmvqLargePreqFunc;
    // Warp-per-row "rows4" GEMVs (#1298/#1316/#1375): [Rows4TypeIndex(qt), columns] -> quantized_gemv_<qt>_mmvq_rows4_preq
    // (columns == 1) or _c{columns} (2..KQuantRows4MaxColumns). 0 where the PTX lacks the symbol.
    private readonly nint[,] _rows4PreqFuncs = new nint[Rows4TypeCount, KQuantRows4MaxColumns + 1];
    // Batched-M dp4a MMQ prefill kernel (issue #349) — DESIGNED to amortize weight reads
    // across MMQ_BATCH_M_TILE(2) prefill tokens per block via L1/L2 cache reuse (see
    // native/kernels/quantized_gemv_mmq.cu for the kernel body), but measured 2x-51x
    // slower than the dequant->cuBLAS baseline in practice (Task 6 benchmark sweep,
    // RTX 3060) — the 2-token tile is too narrow for real amortization; see issue #367
    // for the redesign. Note MMQ_BATCH_M_TILE (the kernel's per-block tile width) is a
    // different number from MmqBatchedMinSeqLen (the dispatch threshold below, now
    // int.MaxValue) — don't conflate them. Disabled by default via that threshold.
    // Q4_K only for this PoC.
    private readonly nint _quantizedGemvQ4_KMmqBatchedFunc;
    /// <summary>
    /// Device's maximum opt-in dynamic shared-memory bytes per block (queried once at
    /// kernel-load via CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN). The
    /// on-the-fly MMQ kernels are opted into this cap via cuFuncSetAttribute so
    /// arbitrarily large k (up to ~k=53000 on a 100 KB cap) launches succeed without
    /// recompiling. 0 means we couldn't query — fall back to the default 48 KB cap.
    /// </summary>
    private readonly int _maxDynamicSharedBytesOptIn;
    private readonly CudaModule _i2sGemvModule;
    private readonly CudaModule _dequantI2sModule;
    private readonly CudaModule _pq2_0GemvModule;
    private readonly CudaModule _dequantPQ2_0Module;
    // #2074: upstream ggml Q2_0 packed GEMV (native/kernels/q2_0_gemv.cu); the F16 dequant for it lives in dequant.cu.
    private readonly CudaModule _q2_0GemvModule;
    private readonly nint _q2_0GemvF32IoFunc;
    private readonly nint _dequantQ2_0Func;
    private readonly CudaModule _pq2_0RepackModule;
    private readonly CudaModule _relu2Module;
    private readonly CudaModule _relu2F32Module;
    private readonly CudaModule _relu2GluRmsNormModule;
    private readonly CudaModule _fusedAddRmsNormF32ResModule;

    private readonly nint _rmsnormFunc;
    private readonly nint _rmsnormF32Func;
    private readonly nint _copyRmsNormF32Func;
    private readonly nint _quantizedGemvQ8_0F32InFunc;
    private readonly nint _fusedAddRmsNormFunc;
    private readonly nint _rmsnormF32InF16OutFunc;
    private readonly nint _addF32Func;
    private readonly nint _addF32F16Func;
    private readonly nint _embeddingF32OutF32Func;
    private readonly nint _embeddingF32OutF16Func;
    private readonly nint _embeddingF32OutQ8_0Func;
    private readonly nint _ropeF32Func;
    private readonly nint _attentionF32Func;
    private readonly nint _attentionF32SplitKvFunc;
    private int _attnSplitKvMaxCoResidentGrid = -1; // -1 = not yet queried
    private int _attnSplitKvCachedHeadDim = -1;      // headDim the cached query above is valid for
    // Issue #226 spike: fp64-combine variant of attention_f32_split_kv.
    private readonly nint _attentionF32SplitKvHpFunc;
    private int _attnSplitKvHpMaxCoResidentGrid = -1;
    private int _attnSplitKvHpCachedHeadDim = -1;
    // Combined GQA-group + split-KV kernel (issues #197 + #198): grid = (numKvHeads, kv_split).
    private readonly nint _attentionF32GqaSplitKvFunc;
    private int _attnGqaSplitMaxCoResidentGrid = -1; // -1 = not yet queried
    private int _attnGqaSplitCachedHeadDim = -1;      // headDim the cached query above is valid for
    private int _attnGqaSplitCachedGroup = -1;        // group (numHeads/numKvHeads) the cache is valid for
    private readonly nint _swigluF32Func;
    private readonly nint _relu2GluF32Func;
    private readonly nint _biasAddF32Func;
    private readonly nint _perHeadRmsNormF32Func;
    private readonly nint _ropeFunc;
    private readonly nint _swigluFunc;
    private readonly nint _addFunc;
    private readonly nint _softmaxFunc;
    private readonly nint _embeddingF32Func;
    private readonly nint _embeddingF16Func;
    private readonly nint _embeddingQ8_0Func;
    private readonly nint _embeddingQ4_KFunc;
    private readonly nint _embeddingQ5_KFunc;
    private readonly nint _embeddingQ6_KFunc;
    private readonly nint _attentionFunc;
    private readonly nint _attentionPosFunc;
    private readonly nint _kvCacheUpdatePosFunc;
    private readonly nint _biasAddFunc;
    private readonly nint _perHeadRmsNormFunc;
    private readonly nint _convertF16ToF32Func;
    private readonly nint _convertF32ToF16Func;
    private readonly nint _quantizedGemvQ8_0Func;
    private readonly nint _quantizedGemvQ2_KFunc;
    private readonly nint _quantizedGemvQ4_KFunc;
    private readonly nint _quantizedGemvQ5_0Func;
    private readonly nint _quantizedGemvQ5_KFunc;
    private readonly nint _quantizedGemvQ6_KFunc;
    private readonly nint _quantizedGemvIQ4_NLFunc;
    private readonly nint _quantizedGemvIQ4_XSFunc;
    private readonly nint _i2sGemvF16InFunc;
    private readonly nint _i2sGemv2F16InFunc;
    private readonly nint _i2sGemv3F16InFunc;
    private readonly nint _i2sGemvNormF16InFunc;
    private readonly nint _i2sGemvF32InFunc;
    // Batched GEMM (issue #250): decode-row-once-reuse-across-tokens twin of i2_s_gemv_f32in,
    // used by CudaMoeFfn.ForwardBitNetI2S's prefill path (seqLen>1 routes multiple tokens to the
    // same expert). TryGetFunction'd so a stale PTX (not yet recompiled) still loads gracefully —
    // gate any use on HasI2SBatchedGemm.
    private readonly nint _i2sGemmF32InFunc;
    private readonly nint _i2sGemvA8Func;
    private readonly nint _i2sGemvA8DeviceScaleFunc;
    private readonly nint _quantizeF16ToI8AbsMaxFunc;
    private readonly nint _dequantI2sF16Func;
    // Ragged K (k % 128 != 0) — issue #206.
    private readonly nint _i2sGemvF16InRaggedFunc;
    private readonly nint _i2sGemvF32InRaggedFunc;
    private readonly nint _dequantI2sF16RaggedFunc;
    private readonly nint _pq2_0GemvF32InFunc;
    private readonly nint _pq2_0GemvF16InFunc;
    private readonly nint _pq2_0Gemv2F16InFunc;
    private readonly nint _pq2_0GemvF16InSmallFunc;
    private readonly nint _pq2_0Gemv2F16InSmallFunc;
    private readonly nint _pq2_0GemvF32IoFunc;
    private readonly nint _pq2_0Gemv2F32IoFunc;
    private readonly nint _pq2_0GemvF32IoSmallFunc;
    private readonly nint _pq2_0Gemv2F32IoSmallFunc;
    private readonly nint _dequantPQ2_0F16Func;
    private readonly nint _pq2_0RepackSplitF16Func;
    private readonly nint _relu2Func;
    private readonly nint _relu2F32Func;
    private readonly nint _relu2GluRmsNormFunc;
    private readonly nint _fusedAddRmsNormF32ResFunc;
    private readonly nint _copyF16ToF32Func;
    private readonly nint _addF32ResF16Func;
    private readonly nint _rmsNormF32InF16WFunc;
    private readonly nint _dequantQ8_0Func;
    private readonly nint _dequantQ4_0Func;
    private readonly nint _dequantQ4_1Func;
    private readonly nint _dequantQ5_0Func;
    private readonly nint _dequantQ5_1Func;
    private readonly nint _dequantQ2_KFunc;
    private readonly nint _dequantQ3_KFunc;
    private readonly nint _dequantQ4_KFunc;
    private readonly nint _dequantQ5_KFunc;
    private readonly nint _dequantQ5_KF32Func;
    private readonly nint _dequantQ6_KFunc;
    private readonly nint _dequantIQ4_NLFunc;
    private readonly nint _dequantIQ4_XSFunc;
    private readonly nint _dequantIQ4_NLF32Func;
    private readonly nint _dequantIQ4_XSF32Func;

    // IQ2 family (iq2.ptx). Each format ships a F16 dequant, a F32 dequant, and a
    // legacy per-row quantized GEMV. IQ2_S doubles as the on-disk format for the
    // MOSTLY_IQ2_M file-type recipe. MMQ / MMVQ-large / MoE-grouped variants are
    // deferred — prefill falls back to dequant+cuBLAS for IQ2 weights.
    private readonly CudaModule? _iq2Module;
    private readonly nint _dequantIQ2_XXSFunc;
    private readonly nint _dequantIQ2_XSFunc;
    private readonly nint _dequantIQ2_SFunc;
    private readonly nint _dequantIQ2_XXSF32Func;
    private readonly nint _dequantIQ2_XSF32Func;
    private readonly nint _dequantIQ2_SF32Func;
    private readonly nint _quantizedGemvIQ2_XXSFunc;
    private readonly nint _quantizedGemvIQ2_XSFunc;
    private readonly nint _quantizedGemvIQ2_SFunc;

    // IQ3 family (dequant_iq3.ptx) and IQ1_S (dequant_iq1.ptx) — issue #258.
    // Dequant-only: prefill and decode both go through dequant + cuBLAS/dot,
    // matching how the IQ2 family shipped before its GEMVs were added.
    private readonly CudaModule? _dequantIQ3Module;
    private readonly nint _dequantIQ3_XXSFunc;
    private readonly nint _dequantIQ3_SFunc;
    private readonly nint _dequantIQ3_XXSF32Func;
    private readonly nint _dequantIQ3_SF32Func;
    private readonly CudaModule? _dequantIQ1Module;
    private readonly nint _dequantIQ1_SFunc;
    private readonly nint _dequantIQ1_SF32Func;

    // BF16 expansion and MXFP4 dequant (dequant_bf16_mxfp4.ptx) — issue #258.
    // BF16 is a pure bit-shift widening, not a quantization; MXFP4 is the
    // format gpt-oss models ship in exclusively.
    private readonly CudaModule? _dequantBf16Mxfp4Module;
    private readonly nint _dequantBF16Func;
    private readonly nint _dequantBF16F32Func;
    private readonly nint _dequantMXFP4Func;
    private readonly nint _dequantMXFP4F32Func;

    // NVFP4 (nvfp4.ptx) — issue #1038: dequant to F16/F32, the F32 decode GEMV with the per-tensor
    // X.scale, and the in-place scale applied after the dequant + cuBLAS prefill GEMM.
    private readonly CudaModule? _nvfp4Module;
    private readonly nint _dequantNVFP4Func;
    private readonly nint _dequantNVFP4F32Func;
    private readonly nint _nvfp4GemvF32Func;
    private readonly nint _scaleF32InplaceFunc;

    // NVFP4 dp4a decode GEMV on int8 activations (#1061).
    private readonly nint _nvfp4GemvQ8Func;

    private readonly CudaModule? _quantKvModule;
    private readonly nint _quantKvQ8_0Func;
    private readonly nint _quantKvQ4_0Func;
    // Graph-friendly KV-quant variants: read decode position from a device int
    // and predicate the FP16-row → quantized-row eviction.
    private readonly nint _quantKvQ8_0DynFunc;
    private readonly nint _quantKvQ4_0DynFunc;

    // Graph-friendly attention variant: reads seq_kv / position_offset from
    // 4-byte device buffers. Pointers stay stable across cuGraphLaunch replays;
    // host bumps the underlying ints via cuMemcpyHtoD between launches (~1 µs).
    private readonly nint _attentionDynFunc;
    // Issue #200: direct block-table-read paged decode attention -- reads K/V through a
    // small per-layer array of block base device pointers instead of a contiguous buffer,
    // eliminating CudaPagedKvCache.PrepareAttentionScratch's D2D gather. TryGetFunction so a
    // stale PTX without this symbol still loads gracefully (HasAttentionF16Paged reports
    // false and callers keep using the gather-based path).
    private readonly nint _attentionPagedFunc;
    // Decode-step KV-cache write: dst row is dst_base + posPtr[0] * kv_stride.
    // Replaces a host-side cuMemcpyDtoDAsync where the dst address would be
    // baked into the graph at instantiate time.
    private readonly CudaModule? _kvWriteModule;
    private readonly nint _kvWriteOneF16Func;
    // Graph-friendly FP16 ring write and the eager KV Q4_0 dequant (kv_write.ptx, sharing the device-resident pos_ptr
    // conventions). The graph dequant / window-scatter helpers went with the full-history scratch in #1850.
    private readonly nint _kvWriteOneF16RingFunc;
    private readonly nint _kvDequantQ4_0Func;

    // Fused decode-step RoPE + KV-cache write. Replaces three eager launches per
    // layer (rope_f16 + 2× cuMemcpyDtoDAsync) with one. Eager-only; the graph
    // path keeps a separate dyn variant.
    private readonly CudaModule? _fusedRopeKvWriteModule;
    private readonly nint _fusedRopeKvWriteF16Func;
    private readonly nint _fusedRopeKvWriteF16DynFunc;

    // ── MLA (Multi-head Latent Attention) Phase A naive forward kernel ──
    // F32 throughout to match the CPU MlaAttention.Execute oracle byte-for-byte
    // algorithmically. Optional — PTX may not be present on stale builds.
    private readonly CudaModule? _attentionMlaModule;
    private readonly nint _attentionMlaF32Func;

    // #region MLA FP16 — sibling FP16 attention kernel (FP32 softmax accum).
    // Loaded from the same attention_mla.ptx module via TryGetFunction so a
    // stale PTX (F32-only) still loads gracefully and HasMlaAttentionKernelF16
    // reports false.
    private readonly nint _attentionMlaF16Func;
    // #endregion

    // MLA forward-path helpers: per-head split of kv_b expansion, RoPE on
    // the rope sub-dim of Q (per head) and on the shared K_pe, and a
    // (numRows, dim) F32 RMSNorm used by q_a_layernorm / kv_a_layernorm.
    private readonly CudaModule? _mlaHelpersModule;
    private readonly nint _mlaSplitKvBF32Func;
    private readonly nint _mlaRopeQpeF32Func;
    private readonly nint _mlaRopeKpeF32Func;
    private readonly nint _mlaRmsNormF32Func;

    // #region MLA FP16 — sibling FP16 helper kernels (split / RoPE / RMSNorm).
    // Loaded from the same mla_helpers.ptx module via TryGetFunction.
    private readonly nint _mlaSplitKvBF16Func;
    private readonly nint _mlaRopeQpeF16Func;
    private readonly nint _mlaRopeKpeF16Func;
    private readonly nint _mlaRmsNormF16Func;
    // #endregion

    // ── MLA Phase B (latent KV cache + W_UK absorbed attention) ──────────
    // Optional — PTX may not be present on stale builds. Phase B's compact
    // cache is 8-16× smaller than Phase A's expanded form (V2-Lite: 7.22×).
    // The attention kernel reads c_kv directly and outputs into the latent
    // dim; the W_UV expansion happens in a follow-on helper.
    private readonly CudaModule? _attentionMlaLatentModule;
    private readonly nint _attentionMlaLatentF32Func;
    private readonly nint _mlaQAbsorbUkF32Func;
    private readonly nint _mlaVExpandUvF32Func;

    // ── MoE (Mixture-of-Experts) helper kernels (F32) ──
    // Routing softmax + top-k selection, output zero-init, weighted/unweighted
    // axpy accumulators, sigmoid-gate dot product, and per-expert token gather.
    // All optional — TryGetFunction so a stale PTX without the new symbols still
    // loads gracefully (HasMoeKernels reports false and the dispatcher skips MoE).
    private readonly CudaModule? _moeFfnModule;
    private readonly nint _moeSoftmaxTopkF32Func;
    private readonly nint _moeRenormTopkF32Func;
    private readonly nint _moeZeroF32Func;
    private readonly nint _moeAxpyScaledRowF32Func;
    private readonly nint _moeAxpyUnweightedF32Func;
    private readonly nint _moeAxpyScaledPerTokenF32Func;
    private readonly nint _moeSigmoidLogitF32Func;
    private readonly nint _moeGatherTokenRowsF32Func;
    // Issue #246 (BitNet-ternary MoE): additive router bias, applied before softmax/top-k.
    private readonly nint _moeGateBiasAddF32Func;
    // Issue #348 (gpt-oss MoE): OAI-clamped SwiGLU activation.
    private readonly nint _swigluOaiF32Func;

    // ── MoE grouped-GEMV kernels (Phase B — single launch across K_active experts) ──
    // One kernel computes (K_active × M) F16 outputs by walking K_active raw-quant
    // weight pointers + K_active output pointers, sharing a single F16 input row.
    // Reduces dispatch overhead from K_active per-projection launches to 1 per
    // projection. Optional — PTX may be missing on stale builds; HasMoeGroupedGemv
    // reports false and CudaMoeFfn falls back to the per-expert path.
    private readonly CudaModule? _moeGroupedGemvModule;

    // Q4_1 in-place kernels (q4_1_gemv.cu, #1172): dense GEMV / multi-token GEMM (F16 and F32 activations) and the MoE
    // grouped GEMV. Optional module; every entry is 0 on a stale PTX tree and the callers keep their old paths.
    private readonly CudaModule? _q4_1Module;
    private readonly CudaModule? _moeRouterQ8Module;
    private readonly nint _moeRouterQ8Func;
    private readonly nint _moeRouterBf16Func;
    private readonly nint _quantizedGemvQ4_1Func;
    private readonly nint _quantizedGemmQ4_1F16Func;
    private readonly nint _quantizedGemvQ4_1F32Func;
    private readonly nint _quantizedGemmQ4_1F32Func;
    private readonly nint _moeGroupedGemvQ4_1Func;
    private readonly nint _moeGroupedGemvQ4_1F32XeFunc;
    private readonly nint _moeWeightedRowsSumF32Func;
    private readonly nint _moeCombineBucketedF32Func;
    private readonly nint _moeAddF16F32Func;
    private readonly nint _moeBuildGroupedPtrsFunc;
    private readonly nint _moeSigmoidTopkF32Func;
    private readonly nint _moePow2RescaleRowsF32Func;
    private readonly nint _moeScaleRowsF32Func;
    private readonly nint _moeGroupedGemvQ2_KFunc;
    private readonly nint _moeGroupedGemvQ4_KFunc;
    private readonly nint _moeGroupedGemvQ5_KFunc;
    private readonly nint _moeGroupedGemvQ6_KFunc;
    private readonly nint _moeGroupedGemvQ8_0Func;
    private readonly nint _moeGroupedGemvIQ4_NLFunc;
    private readonly nint _moeGroupedGemvIQ4_XSFunc;

    // ── Qwen3MoeHybrid recurrence-path kernels (F32) ─────────────────────────
    // Optional kernels backing the Gated DeltaNet (GDN) recurrence and the post-
    // attention sigmoid-gate used by Qwen3MoeHybrid models. Each is a numerically
    // equivalent FP32 port of the CPU reference in DotLLM.Cpu.Kernels
    // (Conv1dCausal, GatedDeltaNetScan) / Qwen3MoeHybridTransformerModel forward
    // body. All call expf/logf — compiled with -fmad=false (see build_ptx.bat
    // NO_FMA list and DotLLM.Cuda.csproj FmadFlag metadata) to disable FMA
    // fusion. Numerical accuracy against the CPU oracle is within ≤1 ULP per
    // element on Ampere+; not strictly bit-equal across all inputs (CUDA's
    // precise expf is not guaranteed bit-identical to MathF.Exp), but matches
    // the CPU oracle's existing host fallback to within negligible tolerance.
    //   • conv1d_causal_f32        — depthwise causal 1-D convolution
    //   • gdn_scan_step_f32        — per-token GDN recurrence step (host loops over seqLen)
    //   • l2_normalize_heads_f32   — in-place per-head L2 normalisation (pre-scan)
    //   • gdn_deinterleave_l2norm_decode_f32 — decode-only (seqLen==1) fusion of
    //     deinterleave_gdn_qkv_f32 + both Q/K l2_normalize_heads_f32 calls
    //   • gdn_decay_f32            — fused softplus + exp for the per-token decay g
    //   • sigmoid_f32              — in-place elementwise sigmoid
    //   • silu_f32                 — in-place elementwise SiLU
    //   • sigmoid_mul_f32          — out[i] *= sigmoid(b[i])
    // PTX may be absent on stale builds; the Has* properties report false and
    // callers fall back to the host-side path or surface an error.
    private readonly CudaModule? _conv1dCausalF32Module;
    private readonly nint _conv1dCausalF32Func;
    private readonly nint _gdnConv1dCausalDecodeF32Func;
    private readonly CudaModule? _gdnScanF32Module;
    private readonly nint _gdnScanStepF32Func;
    private readonly nint _gdnScanReplayF32D128Func;   // issue #1194
    private readonly nint _gdnScanStepF32CoopSplit4Func;
    private readonly nint _gdnScanMultiF32Func;   // #1222
    private int _gdnScanCoopSplit4MaxCoResidentGrid = -1; // -1 = not yet queried
    private readonly CudaModule? _l2NormHeadsF32Module;
    private readonly nint _l2NormHeadsF32Func;
    private readonly nint _gdnDeinterleaveL2NormDecodeF32Func;
    private readonly nint _gdnDecayF32Func;
    private readonly nint _gdnDecaySigmoidF32Func;

    // Issue #346 (Mamba3 CUDA host): canonical data-dependent RoPE on B/C.
    private CudaModule? _mamba3DataRopeF32Module;
    private nint _mamba3DataRopeF32Func;

    // Issue #346 (Mamba3 CUDA host): streaming-decode chunk-boundary state correction.
    private CudaModule? _mamba3ChunkBoundaryF32Module;
    private nint _mamba3ChunkBoundaryF32Func;

    // Issue #346 (Mamba3 CUDA host): canonical SISO SSD scan.
    private CudaModule? _mamba3SsdScanSisoF32Module;
    private nint _mamba3SsdScanSisoF32Func;

    // Issue #346 (Mamba3 CUDA host): canonical MIMO SSD scan.
    private CudaModule? _mamba3SsdScanMimoF32Module;
    private nint _mamba3SsdScanMimoF32Func;

    private readonly CudaModule? _mamba2ScanF32Module;
    private readonly nint _mamba2ScanF32Func;
    private CudaModule? _groupRmsNormF32Module;
    private nint _groupRmsNormF32Func;
    private CudaModule? _reluSquaredInplaceF32Module;
    private nint _reluSquaredInplaceF32Func;
    private readonly CudaModule? _elementwiseF32Module;
    private readonly nint _sigmoidF32Func;
    private readonly nint _siluF32Func;
    private readonly nint _sigmoidMulF32Func;
    private readonly CudaModule? _museGlimmerModule;      // #2411: muse_glimmer.ptx (gated-attention output gate)
    private readonly nint _sigmoidGateMulF16Func;
    private readonly nint _deinterleaveQGateF32Func;
    private readonly nint _deinterleaveGdnQkvF32Func;
    private readonly nint _dequantQ6_KF32Func;

    // ── Gemma-4 (DiffusionGemma AR) F32 helper kernels ───────────────────────
    // Cover the gemma4 MoE forward ops absent from the generic F32 catalog:
    //   • geglu_tanh_f32         — tanh-approx GELU GeGLU (dense + experts)
    //   • rope_f32_partial_neox  — partial NeoX rope (pair (i, i+head_dim/2), full-head freq base)
    //   • scale_inplace_f32      — in-place scalar multiply (layer_output_scale)
    //   • rmsnorm_weightless_f32 — per-row RMSNorm with unit gamma (weight-less V-norm)
    //   • softcap_inplace_f32    — final-logit soft-capping c*tanh(x/c)
    // Optional — PTX may be absent on stale builds; HasGemma4Kernels reports false
    // and the gemma4 forward path surfaces a clear error instead of an NRE.
    private readonly CudaModule? _gemma4F32Module;
    private readonly nint _gegluTanhF32Func;
    private readonly nint _ropeF32PartialNeoxFunc;
    private readonly nint _scaleInplaceF32Func;
    private readonly nint _rmsnormWeightlessF32Func;
    private readonly nint _softcapInplaceF32Func;
    private readonly nint _moeRenormTopkClampedF32Func;
    private readonly nint _quantizeActQ8_0RoundtripF32Func;

    // Causal softmax over the column-major [s x s] FP16 score buffer produced by the
    // cuBLAS tensor-core prefill-attention path (QK GEMM -> THIS -> P*V GEMM).
    // Optional — PTX may be absent on stale builds; HasAttentionSoftmaxCausal reports
    // false and callers must keep the fused attention_f16 path. Required by a not-yet-
    // built module would throw across the whole shared-CudaKernels GPU test suite.
    private readonly CudaModule? _attentionSoftmaxCausalModule;
    private readonly nint _attentionSoftmaxCausalFunc;
    // Coalesced sibling: one thread per softmax row (consecutive threads → consecutive
    // query rows → consecutive addresses), avoiding the per-block strided-read penalty.
    private readonly nint _attentionSoftmaxCausalCoalescedFunc;
    // FP32-scores variant: reads FP32 QK scores, writes FP16 probs to a separate buffer.
    // Removes the dominant precision loss of rounding pre-softmax scores to FP16 (G3 e2e).
    private readonly nint _attentionSoftmaxCausalCoalescedF32InFunc;
    // Offset variant (#1594): [sq x skv] planes, query rows starting `offset` positions into the cache (prefix-cache hit).
    private readonly CudaModule? _attentionSoftmaxCausalOffsetModule;
    private readonly nint _attentionSoftmaxCausalOffsetF32InFunc;

    // Hand-fused FP16 tensor-core (mma.sync) flash-attention prefill kernel — keeps the
    // s x s scores in shared/registers, never materialising them to global memory.
    // Prototype for the long-context fused-kernel go/no-go. Optional PTX.
    private readonly CudaModule? _attentionFlashMmaModule;
    private readonly nint _attentionFlashMmaFunc;

    // Tensor-core (mma.sync) FP16 DECODE attention composed with the #197/#198 GQA-group +
    // split-KV grid design (issue #199 v2 — see native/kernels/attention_flash_mma_decode_gqa_split.cu).
    // v1 (single warp/block, grid=numHeads) was 4-5x slower than the F32 baseline at every
    // realistic depth due to ~4% occupancy; this kernel packs the GQA group into the mma
    // tile's M dimension (free — same instruction count as v1, up to 8x more useful
    // throughput) and grids (numKvHeads, kvSplit) like attention_f32_gqa_split_kv. Optional
    // PTX, Ampere-only (mma.sync is sm_80+).
    private readonly CudaModule? _attentionMmaDecodeGqaSplitModule;
    private readonly nint _attentionMmaDecodeGqaSplitFunc;

    // Quantized-KV fused-dequant variants of the mma decode kernel (issue #956), indexed by
    // KvqIndex(kDtype, vDtype): 0 = q8q8, 1 = q4q4, 2 = q8q4, 3 = q4q8. Best-effort load: absent
    // PTX or a pre-Ampere driver leaves them 0 and callers fall back to dequant-into-scratch.
    // Tensor-core flash-style PREFILL attention for head_dim 256 reading the F16 KV cache directly
    // (issue #962 -- native/kernels/attention_flash_mma_prefill_hd256.cu). Best-effort load,
    // Ampere-only; absent/unloadable leaves the func 0 and callers fall back to attention_f32.
    private readonly CudaModule? _attentionFlashPrefillHd256Module;
    private readonly nint _attentionFlashPrefillHd256Func;

    // Quantized-KV variants of the flash prefill kernel above (issue #1094 --
    // native/kernels/attention_flash_mma_prefill_hd256_kvq.cu): Q8_0/Q4_0 K/V blocks are
    // dequantized inside the tile load, so prefill needs no full-history F16 scratch. Indexed by
    // KvqIndex (0 = q8q8, 1 = q4q4, 2 = q8q4, 3 = q4q8); same best-effort load as the F16 kernel.
    private readonly CudaModule? _attentionFlashPrefillHd256KvqModule;
    private readonly nint[] _attentionFlashPrefillHd256KvqFuncs = new nint[4];

    // Dense quantized-KV attention read in place (issue #1850 -- native/kernels/attention_kvq.cu): attention_f16 with K/V
    // dequantized per element in registers from CudaQuantizedKvCache's Q8_0 / Q4_0 rows (+ optional FP16 ring), so the cache
    // needs no full-history FP16 scratch. Best-effort load: absent PTX leaves them 0 (HasAttentionKvq false).
    private readonly CudaModule? _attentionKvqModule;
    private readonly nint _attentionKvqFunc;
    private readonly nint _attentionKvqDynFunc;

    // Tensor-core flash prefill over the dense quantized KV cache, head_dim 64 / 128, F16 output (issue #1850 --
    // native/kernels/attention_flash_mma_prefill_kvq.cu). Indexed [hdIndex * 5 + fmtIndex]: hdIndex 0 = hd64, 1 = hd128;
    // fmtIndex = KvqIndex (0 q8q8, 1 q4q4, 2 q8q4, 3 q4q8) or 4 = f16f16 (the kernel-level oracle entry). Ampere-only, best effort.
    private readonly CudaModule? _attentionFlashPrefillKvqModule;
    private readonly nint[] _attentionFlashPrefillKvqFuncs = new nint[10];
    // #1943 (E4): static shared memory of each of the above as compiled (CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES). The E4 body keeps its
    // K / V tiles in static shared memory and takes no dynamic shared memory; a pre-E4 PTX reports 0 here and gets the legacy
    // dynamic layout (AttentionFlashPrefillKvqSmemBytes). Read from the function, so a swapped PTX can never be under-allocated.
    private readonly int[] _attentionFlashPrefillKvqStaticSmem = new int[10];
    // #1943: the pre-E4 body under <entry>_legacy (dynamic shared memory), taken when it keeps more blocks resident per SM than
    // the E4 entry (Q in registers costs ~30 registers: at GQA group 7, 224 threads, the E4 hd128 entries fit one block per SM
    // where the legacy body fits two). Choice cached per entry and group (bit 0x10 = decided, bit 0x1 = legacy).
    private readonly nint[] _attentionFlashPrefillKvqLegacyFuncs = new nint[10];
    private readonly byte[] _attentionFlashPrefillKvqLegacyChoice = new byte[10 * 9];
    // TurboQuant in-place twins of the above (#1892 Task 6, attention_flash_mma_prefill_kvq_hd{64,128}_tqtq, same module).
    // Indexed 0 = hd64, 1 = hd128. Not part of the KvqIndex table: TQ needs norm / centroid pointers the q8/q4 launch lacks.
    private readonly nint[] _attentionFlashPrefillKvTqFuncs = new nint[2];
    // #1924 E1: bit-specialised TurboQuant prefill entries (_hd{64,128}_tq{2,3,4,8}), deferred norms + shared-memory centroid
    // table. Indexed [hdIndex * 4 + TqSpecBitsIndex(bits)]. The generic _tqtq above stays for the other bit widths, F32 norms
    // and the A/B.
    private readonly nint[] _attentionFlashPrefillKvTqSpecFuncs = new nint[8];
    // #1924 E3: the same with cp.async-staged raw code rows and one decoded tile (_tq{bits}_cpa; no hd64 tq3: 24-byte rows).
    private readonly nint[] _attentionFlashPrefillKvTqCpaFuncs = new nint[8];

    // Dense in-place TurboQuant attention (#1892 Task 6 -- native/kernels/attention_kvtq.cu): attention_kvq's skeleton reading
    // CudaTurboQuantInPlaceKvCache's codes + norms in code space. Best-effort load: absent PTX leaves it 0 (HasAttentionKvTq false).
    private readonly CudaModule? _attentionKvTqModule;
    private readonly nint _attentionKvTqFunc;

    private readonly CudaModule? _attentionMmaDecodeKvqModule;
    private readonly nint[] _attentionMmaDecodeKvqFuncs = new nint[4];
    private readonly int[] _attentionMmaDecodeKvqMaxCoResident = { -1, -1, -1, -1 };
    private int _attnMmaDecodeGqaSplitMaxCoResidentGrid = -1; // -1 = not yet queried
    private int _attnMmaDecodeGqaSplitCachedGroup = -1;        // group the cached query above is valid for

    // Issue #988: v2 (warp-independent, register-resident) decode kernels living in the same PTX
    // modules as the v1 kernels above. v1 stays loaded as the DOTLLM_ATTN_MMA_DECODE_V2=0 fallback.
    private nint _attentionMmaDecodeGqaSplitV2Func;
    private readonly nint[] _attentionMmaDecodeKvqV2Funcs = new nint[4];
    private readonly int[] _attentionMmaDecodeKvqV2MaxCoResident = { -1, -1, -1, -1 };
    private int _attnMmaDecodeGqaSplitV2MaxCoResidentGrid = -1;

    /// <summary>
    /// Issue #988: selects the v2 mma decode kernels (default ON; <c>DOTLLM_ATTN_MMA_DECODE_V2=0</c>
    /// opts back out to v1). Mutable so tests/benchmarks can A/B within one process; the
    /// per-function co-residency ceilings are cached separately so toggling is safe.
    /// </summary>
    public static bool MmaDecodeV2Enabled =
        Environment.GetEnvironmentVariable("DOTLLM_ATTN_MMA_DECODE_V2") != "0";

    private bool UseMmaDecodeV2 => MmaDecodeV2Enabled && _attentionMmaDecodeGqaSplitV2Func != 0;
    private nint ActiveMmaDecodeFunc => UseMmaDecodeV2 ? _attentionMmaDecodeGqaSplitV2Func : _attentionMmaDecodeGqaSplitFunc;
    private bool UseMmaDecodeKvqV2(int idx) => MmaDecodeV2Enabled && _attentionMmaDecodeKvqV2Funcs[idx] != 0;


    /// <summary>
    /// The directory this instance loaded its PTX from — lets an optional, separately-owned kernel
    /// module (e.g. <see cref="CudaQ8_0StagedGemv"/>) resolve its file next to the rest.
    /// </summary>
    internal string PtxDirectory { get; }

    /// <summary>
    /// Every PTX file the <see cref="CudaKernels(string)"/> constructor loads <b>unconditionally</b>
    /// (i.e. via a bare <c>CudaModule.LoadFromFile</c>, not behind a <c>File.Exists</c> guard).
    /// A missing entry aborts construction, so these are exactly the files whose absence makes a
    /// CUDA model load impossible.
    /// </summary>
    /// <remarks>
    /// Kept in sync with the constructor by <c>CudaKernelsRequiredPtxListTests</c>, which parses
    /// the constructor body and asserts set equality — the list is a pre-flight mirror, not a
    /// second source of truth.
    /// </remarks>
    public static readonly IReadOnlyList<string> RequiredPtxFiles =
    [
        "rmsnorm.ptx", "rope.ptx", "swiglu.ptx", "add.ptx", "softmax.ptx", "embedding.ptx",
        "attention.ptx", "kv_cache_update.ptx", "bias_add.ptx", "per_head_rmsnorm.ptx",
        "convert.ptx", "dequant.ptx", "quantized_gemv.ptx", "fused_add_rmsnorm.ptx",
        "rmsnorm_f32in.ptx", "add_f32.ptx", "embedding_f32out.ptx", "rope_f32.ptx",
        "attention_f32.ptx", "swiglu_f32.ptx", "bias_add_f32.ptx", "per_head_rmsnorm_f32.ptx",
        "rmsnorm_f32.ptx", "quantized_gemv_f32in.ptx", "i2_s_gemv.ptx", "dequant_i2_s.ptx",
        "pq2_0_gemv.ptx", "dequant_pq2_0.ptx", "pq2_0_repack.ptx", "relu2.ptx", "relu2_f32.ptx",
        "relu2_glu_rmsnorm.ptx", "fused_add_rmsnorm_f32res.ptx", "nemotron_moe.ptx", "q2_0_gemv.ptx",
    ];

    /// <summary>
    /// Resolves <paramref name="ptxDir"/> (null =&gt; <c>AppContext.BaseDirectory/ptx</c>) and
    /// verifies the PTX deployment is complete, <b>without touching CUDA</b>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Issue #484. Every CUDA model factory follows the order
    /// <c>CudaContext.Create</c> → <c>CudaStream.Create</c> → <c>cublasCreate</c> →
    /// <c>new CudaKernels(ptxDir)</c>, so a bad or incomplete PTX directory used to throw only
    /// <i>after</i> a context, stream and cuBLAS handle already existed on the device. #383 added
    /// catch-blocks that dispose that trio, but "allocate three device-backed handles, then throw,
    /// then unwind" is a failure path that has to be re-proven correct at every one of the twelve
    /// factory call sites and on every driver.
    /// </para>
    /// <para>
    /// Calling this <b>before</b> <c>CudaContext.Create</c> makes the whole class of failure
    /// structurally impossible instead: a misconfigured PTX deployment — by far the most common
    /// way these factories throw — now fails with zero CUDA resources ever allocated, so there is
    /// nothing to leak whatever the unwind path does.
    /// </para>
    /// </remarks>
    /// <param name="ptxDir">Directory containing compiled .ptx files, or null to auto-detect.</param>
    /// <returns>The resolved, validated PTX directory to hand to <see cref="CudaKernels(string)"/>.</returns>
    /// <exception cref="DirectoryNotFoundException">The resolved directory does not exist.</exception>
    /// <exception cref="FileNotFoundException">The directory exists but is missing a required PTX file.</exception>
    public static string ResolveAndValidatePtxDirectory(string? ptxDir)
    {
        ptxDir ??= Path.Combine(AppContext.BaseDirectory, "ptx");

        if (!Directory.Exists(ptxDir))
            throw new DirectoryNotFoundException(
                $"CUDA PTX directory not found: '{ptxDir}'. Build the native PTX targets or pass an explicit ptxDir.");

        foreach (string required in RequiredPtxFiles)
        {
            string path = Path.Combine(ptxDir, required);
            if (!File.Exists(path))
                throw new FileNotFoundException(
                    $"CUDA PTX directory '{ptxDir}' is incomplete: required kernel module '{required}' is missing. "
                    + "Rebuild the native PTX targets.",
                    path);
        }

        return ptxDir;
    }

    /// <summary>
    /// Loads all PTX modules from the specified directory.
    /// </summary>
    /// <remarks>
    /// Callers that create CUDA resources before this point must run
    /// <see cref="ResolveAndValidatePtxDirectory"/> first — see its remarks (issue #484).
    /// </remarks>
    /// <param name="ptxDir">Directory containing compiled .ptx files.</param>
    public CudaKernels(string ptxDir)
    {
        PtxDirectory = ptxDir;
        _rmsnormModule =CudaModule.LoadFromFile(Path.Combine(ptxDir, "rmsnorm.ptx"));
        _ropeModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "rope.ptx"));
        _swigluModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "swiglu.ptx"));
        _addModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "add.ptx"));
        _softmaxModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "softmax.ptx"));
        _embeddingModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "embedding.ptx"));
        _attentionModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "attention.ptx"));
        _kvCacheUpdateModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "kv_cache_update.ptx"));
        _biasAddModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "bias_add.ptx"));
        _perHeadRmsNormModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "per_head_rmsnorm.ptx"));
        _convertModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "convert.ptx"));
        _dequantModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "dequant.ptx"));
        _quantizedGemvModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "quantized_gemv.ptx"));
        _fusedAddRmsNormModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "fused_add_rmsnorm.ptx"));
        _rmsnormF32InModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "rmsnorm_f32in.ptx"));
        _addF32Module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "add_f32.ptx"));
        _embeddingF32OutModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "embedding_f32out.ptx"));
        _ropeF32Module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "rope_f32.ptx"));
        _attentionF32Module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "attention_f32.ptx"));
        _swigluF32Module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "swiglu_f32.ptx"));
        _biasAddF32Module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "bias_add_f32.ptx"));
        _perHeadRmsNormF32Module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "per_head_rmsnorm_f32.ptx"));
        _rmsnormF32Module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "rmsnorm_f32.ptx"));
        // Optional — TryGetFunction so a stale PTX still loads gracefully and
        // HasCopyRmsNormF32 reports false (caller falls back to a separate D2D
        // copy + LaunchRmsNormF32 pair).
        string copyRmsNormF32Path = Path.Combine(ptxDir, "copy_rmsnorm_f32.ptx");
        if (File.Exists(copyRmsNormF32Path))
        {
            _copyRmsNormF32Module = CudaModule.LoadFromFile(copyRmsNormF32Path);
            _copyRmsNormF32Func = _copyRmsNormF32Module.TryGetFunction("copy_rmsnorm_f32");
        }
        // Optional (#2110): fused low-rank LoRA delta over F16 factors; HasLoraDeltaF16 is false on a stale PTX directory.
        string loraDeltaPath = Path.Combine(ptxDir, "lora_delta_f16.ptx");
        if (File.Exists(loraDeltaPath))
        {
            _loraDeltaF16Module = CudaModule.LoadFromFile(loraDeltaPath);
            _loraBReduceF16Func = _loraDeltaF16Module.TryGetFunction("lora_delta_b_reduce_f16");
            _loraAApplyF16Func = _loraDeltaF16Module.TryGetFunction("lora_delta_a_apply_f16");
        }
        // Optional (#2228): the q8_0 stage-1 tmp sibling; HasLoraDeltaQ8 is false on a stale PTX directory.
        string loraDeltaQ8Path = Path.Combine(ptxDir, "lora_delta_f16_q8.ptx");
        if (File.Exists(loraDeltaQ8Path))
        {
            _loraDeltaQ8Module = CudaModule.LoadFromFile(loraDeltaQ8Path);
            _loraBReduceQ8Func = _loraDeltaQ8Module.TryGetFunction("lora_delta_b_reduce_q8");
            _loraAApplyQ8Func = _loraDeltaQ8Module.TryGetFunction("lora_delta_a_apply_q8");
        }
        // Optional (#2143): the F16-activation sibling (F16 x / y in place, no F32 shadow); HasLoraDeltaF16Act is false on a stale PTX directory.
        string loraDeltaActPath = Path.Combine(ptxDir, "lora_delta_f16act.ptx");
        if (File.Exists(loraDeltaActPath))
        {
            _loraDeltaF16ActModule = CudaModule.LoadFromFile(loraDeltaActPath);
            _loraBReduceF16ActFunc = _loraDeltaF16ActModule.TryGetFunction("lora_delta_b_reduce_f16act");
            _loraAApplyF16ActFunc = _loraDeltaF16ActModule.TryGetFunction("lora_delta_a_apply_f16act");
        }
        // Optional (#2332): the embedding-LoRA column gather; HasLoraEmbedGather is false on a stale PTX directory.
        string loraEmbedGatherPath = Path.Combine(ptxDir, "lora_embed_gather.ptx");
        if (File.Exists(loraEmbedGatherPath))
        {
            _loraEmbedGatherModule = CudaModule.LoadFromFile(loraEmbedGatherPath);
            _loraEmbedGatherFunc = _loraEmbedGatherModule.TryGetFunction("lora_embed_gather_f16");
            _loraScaleColsF32Func = _loraEmbedGatherModule.TryGetFunction("lora_scale_cols_f32");
            _loraScaleColsF16Func = _loraEmbedGatherModule.TryGetFunction("lora_scale_cols_f16");
        }
        _quantizedGemvF32InModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "quantized_gemv_f32in.ptx"));
        _i2sGemvModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "i2_s_gemv.ptx"));
        _dequantI2sModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "dequant_i2_s.ptx"));
        _pq2_0GemvModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "pq2_0_gemv.ptx"));
        _dequantPQ2_0Module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "dequant_pq2_0.ptx"));
        _q2_0GemvModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "q2_0_gemv.ptx"));
        _pq2_0RepackModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "pq2_0_repack.ptx"));
        _relu2Module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "relu2.ptx"));
        _relu2F32Module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "relu2_f32.ptx"));
        _relu2GluRmsNormModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "relu2_glu_rmsnorm.ptx"));
        _fusedAddRmsNormF32ResModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "fused_add_rmsnorm_f32res.ptx"));
        _nemotronMoeModule = CudaModule.LoadFromFile(Path.Combine(ptxDir, "nemotron_moe.ptx"));
        LoadNemotronMoeFunctions();

        // Query the device's opt-in dynamic shared-memory cap ONCE, unconditionally (not gated
        // on the optional MMQ PTX below) — the always-loaded I2_S GEMV kernels need it too (see
        // issue #207: their x-staging shared buffer used to be a BitNet-2B-4T-sized static array;
        // it is now dynamic and must be opted into >48 KB for large-intermediate non-BitNet models).
        {
            int devForOptIn;
            if (CudaDriverApi.cuCtxGetDevice(out devForOptIn) == 0
                && CudaDriverApi.cuDeviceGetAttribute(out int optIn0,
                    CudaDriverApi.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, devForOptIn) == 0
                && optIn0 > 0)
            {
                _maxDynamicSharedBytesOptIn = optIn0;
            }
        }

        // MMQ-style fused dequant+matmul GEMV (optional — PTX may not be compiled yet).
        // Provides a faster Q4_K decode path via dp4a-packed INT8 multiply-add.
        string mmqPath = Path.Combine(ptxDir, "quantized_gemv_mmq.ptx");
        if (File.Exists(mmqPath))
        {
            _quantizedGemvMmqModule = CudaModule.LoadFromFile(mmqPath);
            _quantizedGemvQ4_KMmqFunc = _quantizedGemvMmqModule.GetFunction("quantized_gemv_q4_k_mmq");
            _quantizedGemvQ2_KMmqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q2_k_mmq");
            _quantizedGemvQ5_KMmqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q5_k_mmq");
            _quantizedGemvQ6_KMmqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q6_k_mmq");
            _quantizedGemvIQ4_NLMmqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_iq4_nl_mmq");
            _quantizedGemvIQ4_XSMmqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_iq4_xs_mmq");
            // MMVQ-large variants (k≥1024). TryGetFunction so a stale PTX without the
            // new kernels still loads — HasMmvqLarge* will report false and the dispatcher
            // will fall back to the MMQ-4-rows path.
            _quantizedGemvQ2_KMmvqLargeFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q2_k_mmvq_large");
            _quantizedGemvQ4_KMmvqLargeFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q4_k_mmvq_large");
            _quantizedGemvQ4_KMmvqCoalescedFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q4_k_mmvq_coalesced");
            _quantizedGemvQ4_KMmvqLlamaCppFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q4_k_mmvq_llamacpp");
            _quantizedGemvQ5_KMmvqLargeFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q5_k_mmvq_large");
            _quantizedGemvQ6_KMmvqLargeFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q6_k_mmvq_large");
            _quantizedGemvIQ4_NLMmvqLargeFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_iq4_nl_mmvq_large");
            _quantizedGemvIQ4_XSMmvqLargeFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_iq4_xs_mmvq_large");
            // Pre-quantized GEMV variants (consume scratch from quantize_x.ptx kernel).
            // TryGetFunction so a stale PTX without the new symbols still loads.
            _quantizedGemvQ2_KMmqPreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q2_k_mmq_preq");
            _quantizedGemvQ4_KMmqPreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q4_k_mmq_preq");
            _quantizedGemvQ5_KMmqPreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q5_k_mmq_preq");
            _quantizedGemvQ6_KMmqPreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q6_k_mmq_preq");
            _quantizedGemvIQ4_NLMmqPreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_iq4_nl_mmq_preq");
            _quantizedGemvIQ4_XSMmqPreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_iq4_xs_mmq_preq");
            _quantizedGemvQ2_KMmvqLargePreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q2_k_mmvq_large_preq");
            _quantizedGemvQ4_KMmvqLargePreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q4_k_mmvq_large_preq");
            _quantizedGemvQ5_KMmvqLargePreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q5_k_mmvq_large_preq");
            _quantizedGemvQ6_KMmvqLargePreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q6_k_mmvq_large_preq");
            _quantizedGemvIQ4_NLMmvqLargePreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_iq4_nl_mmvq_large_preq");
            _quantizedGemvIQ4_XSMmvqLargePreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_iq4_xs_mmvq_large_preq");
            _quantizedGemvQ8_0MmvqLargePreqFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q8_0_mmvq_large_preq");
            // rows4 (#1298) and its 2..8-column instantiations (#1316/#1375); TryGetFunction so an older PTX still loads.
            foreach (QuantizationType rqt in Rows4Types)
            {
                int ti = Rows4TypeIndex(rqt);
                string stem = $"quantized_gemv_{rqt.ToString().ToLowerInvariant()}_mmvq_rows4_preq";
                _rows4PreqFuncs[ti, 1] = _quantizedGemvMmqModule.TryGetFunction(stem);
                for (int c = 2; c <= KQuantRows4MaxColumns; c++)
                    _rows4PreqFuncs[ti, c] = _quantizedGemvMmqModule.TryGetFunction($"{stem}_c{c}");
            }
            // Batched-M prefill kernel (issue #349) — TryGetFunction so a stale PTX
            // without the new symbol still loads; HasMmqBatchedQ4K reports false.
            _quantizedGemvQ4_KMmqBatchedFunc = _quantizedGemvMmqModule.TryGetFunction("quantized_gemv_q4_k_mmq_batched");

            // The on-the-fly MMQ kernels size their per-chunk Stage 1 scratch (s_xq/s_dx/s_sx[2])
            // dynamically from `k`. For k up to ~12 KiB-shmem-worth (Qwen3-8B intermediate=12288)
            // we fit under the 48 KB default cap, but Llama-70B-class intermediate=14336 lands at
            // ~15.7 KB and Llama-405B-class intermediate=53248 lands at ~58 KB — past 48 KB. Opt
            // each on-the-fly variant into the device's full optin cap (typically 100+ KB on
            // Ampere/Ada/Hopper) so any in-budget k launches without recompiling.
            if (_maxDynamicSharedBytesOptIn > 0)
            {
                int optIn = _maxDynamicSharedBytesOptIn;
                SetMaxDynamicSharedBytes(_quantizedGemvQ4_KMmqFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvQ2_KMmqFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvQ5_KMmqFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvQ6_KMmqFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvIQ4_NLMmqFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvIQ4_XSMmqFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvQ2_KMmvqLargeFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvQ4_KMmvqLargeFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvQ4_KMmvqLlamaCppFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvQ5_KMmvqLargeFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvQ6_KMmvqLargeFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvIQ4_NLMmvqLargeFunc, optIn);
                SetMaxDynamicSharedBytes(_quantizedGemvIQ4_XSMmvqLargeFunc, optIn);
            }
        }

        // Pre-Q8_1 input quantization kernel (optional — PTX may be missing on stale builds).
        string quantizeXPath = Path.Combine(ptxDir, "quantize_x.ptx");
        if (File.Exists(quantizeXPath))
        {
            _quantizeXModule = CudaModule.LoadFromFile(quantizeXPath);
            _quantizeXToQ8_1Func = _quantizeXModule.GetFunction("quantize_x_to_q8_1");
            _quantizeXToQ8_1BatchedFunc = _quantizeXModule.TryGetFunction("quantize_x_to_q8_1_batched");
        }

        string turboquantPath = Path.Combine(ptxDir, "turboquant.ptx");
        if (File.Exists(turboquantPath))
        {
            _turboquantModule = CudaModule.LoadFromFile(turboquantPath);
            _turboquantDequantF32Func = _turboquantModule.TryGetFunction("turboquant_dequant_f32");
            _turboquantEncodeF32Func = _turboquantModule.TryGetFunction("turboquant_encode_f32");
            _turboquantDequantF16Func = _turboquantModule.TryGetFunction("turboquant_dequant_f16");
            _turboquantEncodeF16Func = _turboquantModule.TryGetFunction("turboquant_encode_f16");
        }

        string tqRotatePath = Path.Combine(ptxDir, "turboquant_rotate.ptx");
        if (File.Exists(tqRotatePath))
        {
            _tqRotateModule = CudaModule.LoadFromFile(tqRotatePath);
            _tqRotateQF16Func = _tqRotateModule.TryGetFunction("tq_rotate_q_f16");
            _tqRotateQF16DynFunc = _tqRotateModule.TryGetFunction("tq_rotate_q_f16_dyn");
            _tqRotateOF32Func = _tqRotateModule.TryGetFunction("tq_rotate_o_f32");
            _tqRotateOF32DynFunc = _tqRotateModule.TryGetFunction("tq_rotate_o_f32_dyn");
            _tqRotateOF16Func = _tqRotateModule.TryGetFunction("tq_rotate_o_f16");
            _tqRotateQF32Func = _tqRotateModule.TryGetFunction("tq_rotate_q_f32");
        }

        string hadamardFwhtPath = Path.Combine(ptxDir, "hadamard_fwht.ptx");
        if (File.Exists(hadamardFwhtPath))
        {
            _hadamardFwhtModule = CudaModule.LoadFromFile(hadamardFwhtPath);
            _hadamardFwhtF32Func = _hadamardFwhtModule.TryGetFunction("hadamard_fwht_f32");
            _hadamardFwht1024F32Func = _hadamardFwhtModule.TryGetFunction("hadamard_fwht1024_f32");
        }

        string pq2_0GemvMultiPath = Path.Combine(ptxDir, "pq2_0_gemv_multi.ptx");
        if (File.Exists(pq2_0GemvMultiPath))
        {
            try
            {
                _pq2_0GemvMultiModule = CudaModule.LoadFromFile(pq2_0GemvMultiPath);
                for (int s = 1; s <= Pq2_0GemvMultiMaxColumns; s++)
                    _pq2_0GemvMultiFuncs[s] = _pq2_0GemvMultiModule.TryGetFunction($"pq2_0_gemv_multi_f16x_f32y_{s}");
                _hasPQ2_0GemvMulti = AllPQ2_0GemvMultiFuncsLoaded();
                if (!_hasPQ2_0GemvMulti)
                    _pq2_0GemvMultiUnavailableReason =
                        "pq2_0_gemv_multi.ptx is stale (missing a pq2_0_gemv_multi_f16x_f32y_{1..8} entry point)";
            }
            catch (CudaException ex)
            {
                Array.Clear(_pq2_0GemvMultiFuncs);
                _hasPQ2_0GemvMulti = false;
                _pq2_0GemvMultiUnavailableReason = $"pq2_0_gemv_multi.ptx failed to load: {ex.Message}";
            }
        }
        else
        {
            _pq2_0GemvMultiUnavailableReason = $"pq2_0_gemv_multi.ptx not found in {ptxDir}";
        }

        string pq2_0GemvDp4aPath = Path.Combine(ptxDir, "pq2_0_gemv_dp4a.ptx");
        if (File.Exists(pq2_0GemvDp4aPath))
        {
            try
            {
                _pq2_0GemvDp4aModule = CudaModule.LoadFromFile(pq2_0GemvDp4aPath);
                _pq2_0Dp4aQuantizeFunc = _pq2_0GemvDp4aModule.TryGetFunction("pq2_0_dp4a_quantize_x");
                for (int s = 1; s <= Pq2_0GemvMultiMaxColumns; s++)
                    _pq2_0GemvDp4aFuncs[s] = _pq2_0GemvDp4aModule.TryGetFunction($"pq2_0_gemv_dp4a_f32y_{s}");
                _hasPQ2_0GemvDp4a = AllPQ2_0GemvDp4aFuncsLoaded();
                if (!_hasPQ2_0GemvDp4a)
                    _pq2_0GemvDp4aUnavailableReason =
                        "pq2_0_gemv_dp4a.ptx is stale (missing pq2_0_dp4a_quantize_x or a pq2_0_gemv_dp4a_f32y_{1..8} entry point)";
            }
            catch (CudaException ex)
            {
                Array.Clear(_pq2_0GemvDp4aFuncs);
                _pq2_0Dp4aQuantizeFunc = 0;
                _hasPQ2_0GemvDp4a = false;
                _pq2_0GemvDp4aUnavailableReason = $"pq2_0_gemv_dp4a.ptx failed to load: {ex.Message}";
            }
        }
        else
        {
            _pq2_0GemvDp4aUnavailableReason = $"pq2_0_gemv_dp4a.ptx not found in {ptxDir}";
        }

        string pq2_0MmqDp4aPath = Path.Combine(ptxDir, "pq2_0_mmq_dp4a.ptx");
        if (File.Exists(pq2_0MmqDp4aPath))
        {
            try
            {
                _pq2_0MmqDp4aModule = CudaModule.LoadFromFile(pq2_0MmqDp4aPath);
                _pq2_0MmqDp4aBn32Func = _pq2_0MmqDp4aModule.TryGetFunction("pq2_0_mmq_dp4a_f32y_bn32");
                _pq2_0MmqDp4aBn16Func = _pq2_0MmqDp4aModule.TryGetFunction("pq2_0_mmq_dp4a_f32y_bn16");
                _hasPQ2_0MmqDp4a = _pq2_0MmqDp4aBn32Func != 0 && _pq2_0MmqDp4aBn16Func != 0;
                if (!_hasPQ2_0MmqDp4a)
                    _pq2_0MmqDp4aUnavailableReason =
                        "pq2_0_mmq_dp4a.ptx is stale (missing pq2_0_mmq_dp4a_f32y_bn32 or pq2_0_mmq_dp4a_f32y_bn16)";
            }
            catch (CudaException ex)
            {
                _pq2_0MmqDp4aBn32Func = 0;
                _pq2_0MmqDp4aBn16Func = 0;
                _hasPQ2_0MmqDp4a = false;
                _pq2_0MmqDp4aUnavailableReason = $"pq2_0_mmq_dp4a.ptx failed to load: {ex.Message}";
            }
        }
        else
        {
            _pq2_0MmqDp4aUnavailableReason = $"pq2_0_mmq_dp4a.ptx not found in {ptxDir}";
        }

        string pq2_0MmqMmaPath = Path.Combine(ptxDir, "pq2_0_mmq_mma.ptx");
        if (File.Exists(pq2_0MmqMmaPath))
        {
            try
            {
                _pq2_0MmqMmaModule = CudaModule.LoadFromFile(pq2_0MmqMmaPath);
                _pq2_0MmqMmaFunc = _pq2_0MmqMmaModule.TryGetFunction("pq2_0_mmq_mma_f32y");
            }
            catch (CudaException)
            {
                _pq2_0MmqMmaFunc = 0;   // pre-Ampere device: the compute_86 PTX does not JIT
            }
        }

        string q2_0MmqDp4aPath = Path.Combine(ptxDir, "q2_0_mmq_dp4a.ptx");
        if (File.Exists(q2_0MmqDp4aPath))
        {
            try
            {
                _q2_0MmqDp4aModule = CudaModule.LoadFromFile(q2_0MmqDp4aPath);
                _q2_0MmqDp4aBn32Func = _q2_0MmqDp4aModule.TryGetFunction("q2_0_mmq_dp4a_f32y_bn32");
                _q2_0MmqDp4aBn16Func = _q2_0MmqDp4aModule.TryGetFunction("q2_0_mmq_dp4a_f32y_bn16");
                if (_q2_0MmqDp4aBn32Func == 0 || _q2_0MmqDp4aBn16Func == 0)
                    _q2_0MmqUnavailableReason = "q2_0_mmq_dp4a.ptx is stale (missing q2_0_mmq_dp4a_f32y_bn32 or _bn16)";
            }
            catch (CudaException ex)
            {
                _q2_0MmqDp4aBn32Func = 0;
                _q2_0MmqDp4aBn16Func = 0;
                _q2_0MmqUnavailableReason = $"q2_0_mmq_dp4a.ptx failed to load: {ex.Message}";
            }
        }
        else
        {
            _q2_0MmqUnavailableReason = $"q2_0_mmq_dp4a.ptx not found in {ptxDir}";
        }

        string q2_0MmqMmaPath = Path.Combine(ptxDir, "q2_0_mmq_mma.ptx");
        if (File.Exists(q2_0MmqMmaPath))
        {
            try
            {
                _q2_0MmqMmaModule = CudaModule.LoadFromFile(q2_0MmqMmaPath);
                _q2_0MmqMmaFunc = _q2_0MmqMmaModule.TryGetFunction("q2_0_mmq_mma_f32y");
                if (_q2_0MmqMmaFunc == 0)
                    Console.Error.WriteLine("[dotLLM.Cuda] q2_0_mmq_mma.ptx is stale (missing q2_0_mmq_mma_f32y) - Q2_0 prefill uses the dp4a MMQ tiles (issue #2079).");
            }
            catch (CudaException ex)
            {
                _q2_0MmqMmaFunc = 0;   // pre-sm_86 device: the compute_86 PTX does not JIT
                Console.Error.WriteLine($"[dotLLM.Cuda] q2_0_mmq_mma.ptx did not load (needs sm_86+: {ex.Message}) - Q2_0 prefill uses the dp4a MMQ tiles (issue #2079).");
            }
        }

        LoadMoeMmq(ptxDir);   // #2292: in-place K-quant / IQ4_XS expert prefill GEMM (sm_86+, optional)

        _rmsnormFunc = _rmsnormModule.GetFunction("rmsnorm_f16");
        _rmsnormF32Func = _rmsnormF32Module.GetFunction("rmsnorm_f32");
        _quantizedGemvQ8_0F32InFunc = _quantizedGemvF32InModule.GetFunction("quantized_gemv_q8_0_f32in");
        _fusedAddRmsNormFunc = _fusedAddRmsNormModule.GetFunction("fused_add_rmsnorm_f16");
        _rmsnormF32InF16OutFunc = _rmsnormF32InModule.GetFunction("rmsnorm_f32in_f16out");
        _addF32Func = _addF32Module.GetFunction("add_f32");
        _addF32F16Func = _addF32Module.GetFunction("add_f32_f16");
        _embeddingF32OutF32Func = _embeddingF32OutModule.GetFunction("embedding_lookup_f32_f32out");
        _embeddingF32OutF16Func = _embeddingF32OutModule.GetFunction("embedding_lookup_f16_f32out");
        _embeddingF32OutQ8_0Func = _embeddingF32OutModule.GetFunction("embedding_lookup_q8_0_f32out");
        _ropeF32Func = _ropeF32Module.GetFunction("rope_f32");
        _attentionF32Func = _attentionF32Module.GetFunction("attention_f32");
        // Optional (issue #183) — TryGetFunction so a stale PTX without the split-KV kernel
        // still loads gracefully; HasAttentionF32SplitKv reports false and callers fall back to
        // the exact LaunchAttentionF32 path unconditionally.
        _attentionF32SplitKvFunc = _attentionF32Module.TryGetFunction("attention_f32_split_kv");
        // Optional (issue #226 spike) -- fp64-combine variant of attention_f32_split_kv, see that
        // kernel's header for scope. TryGetFunction: stale PTX without it just disables the gate.
        _attentionF32SplitKvHpFunc = _attentionF32Module.TryGetFunction("attention_f32_split_kv_hp");
        // Optional (issues #197+#198) -- TryGetFunction so a stale PTX without the combined
        // GQA-group + split-KV kernel still loads gracefully; HasAttentionF32GqaSplitKv reports
        // false and callers fall back to attention_f32_split_kv / LaunchAttentionF32.
        _attentionF32GqaSplitKvFunc = _attentionF32Module.TryGetFunction("attention_f32_gqa_split_kv");
        _swigluF32Func = _swigluF32Module.GetFunction("swiglu_f32");
        _relu2GluF32Func = _swigluF32Module.GetFunction("relu2glu_f32");
        _biasAddF32Func = _biasAddF32Module.GetFunction("bias_add_f32");
        _perHeadRmsNormF32Func = _perHeadRmsNormF32Module.GetFunction("per_head_rmsnorm_f32");
        _ropeFunc = _ropeModule.GetFunction("rope_f16");
        _swigluFunc = _swigluModule.GetFunction("swiglu_f16");
        _addFunc = _addModule.GetFunction("add_f16");
        _softmaxFunc = _softmaxModule.GetFunction("softmax_f16");
        _embeddingF32Func = _embeddingModule.GetFunction("embedding_lookup_f32");
        _embeddingF16Func = _embeddingModule.GetFunction("embedding_lookup_f16");
        _embeddingQ8_0Func = _embeddingModule.GetFunction("embedding_lookup_q8_0");
        // Per-row K-quant lookups are optional — TryGetFunction so a stale PTX
        // (without the new symbols) still loads gracefully.
        _embeddingQ4_KFunc = _embeddingModule.TryGetFunction("embedding_lookup_q4_k");
        _embeddingQ5_KFunc = _embeddingModule.TryGetFunction("embedding_lookup_q5_k");
        _embeddingQ6_KFunc = _embeddingModule.TryGetFunction("embedding_lookup_q6_k");
        _attentionFunc = _attentionModule.GetFunction("attention_f16");
        _attentionDynFunc = _attentionModule.GetFunction("attention_f16_dyn");
        _attentionPosFunc = _attentionModule.GetFunction("attention_pos_f16");
        // Issue #200 -- optional, see field comment above.
        _attentionPagedFunc = _attentionModule.TryGetFunction("attention_f16_paged");
        _kvCacheUpdatePosFunc = _kvCacheUpdateModule.GetFunction("kv_cache_update_pos_f16");
        _biasAddFunc = _biasAddModule.GetFunction("bias_add_f16");
        _perHeadRmsNormFunc = _perHeadRmsNormModule.GetFunction("per_head_rmsnorm_f16");
        _convertF16ToF32Func = _convertModule.GetFunction("convert_f16_to_f32");
        _convertF32ToF16Func = _convertModule.GetFunction("convert_f32_to_f16");
        _quantizedGemvQ8_0Func = _quantizedGemvModule.GetFunction("quantized_gemv_q8_0");
        _quantizedGemvQ2_KFunc = _quantizedGemvModule.GetFunction("quantized_gemv_q2_k");
        _quantizedGemvQ4_KFunc = _quantizedGemvModule.GetFunction("quantized_gemv_q4_k");
        _quantizedGemvQ5_0Func = _quantizedGemvModule.GetFunction("quantized_gemv_q5_0");
        _quantizedGemvQ5_KFunc = _quantizedGemvModule.GetFunction("quantized_gemv_q5_k");
        _quantizedGemvQ6_KFunc = _quantizedGemvModule.GetFunction("quantized_gemv_q6_k");
        _quantizedGemvIQ4_NLFunc = _quantizedGemvModule.TryGetFunction("quantized_gemv_iq4_nl");
        _quantizedGemvIQ4_XSFunc = _quantizedGemvModule.TryGetFunction("quantized_gemv_iq4_xs");
        _i2sGemvF16InFunc = _i2sGemvModule.GetFunction("i2_s_gemv_f16in");
        _i2sGemv2F16InFunc = _i2sGemvModule.GetFunction("i2_s_gemv2_f16in");
        _i2sGemv3F16InFunc = _i2sGemvModule.GetFunction("i2_s_gemv3_f16in");
        _i2sGemvNormF16InFunc = _i2sGemvModule.GetFunction("i2_s_gemv_norm_f16in");
        _i2sGemvF32InFunc = _i2sGemvModule.GetFunction("i2_s_gemv_f32in");
        _i2sGemmF32InFunc = _i2sGemvModule.TryGetFunction("i2_s_gemm_f32in");
        _i2sGemvA8Func = _i2sGemvModule.GetFunction("i2_s_gemv_a8");
        _i2sGemvA8DeviceScaleFunc = _i2sGemvModule.GetFunction("i2_s_gemv_a8_device_scale");
        _quantizeF16ToI8AbsMaxFunc = _i2sGemvModule.GetFunction("quantize_f16_to_i8_absmax");
        _dequantI2sF16Func = _dequantI2sModule.GetFunction("dequant_i2_s_f16");
        // Ragged K (k % 128 != 0) — issue #206.
        _i2sGemvF16InRaggedFunc = _i2sGemvModule.GetFunction("i2_s_gemv_f16in_ragged");
        _i2sGemvF32InRaggedFunc = _i2sGemvModule.GetFunction("i2_s_gemv_f32in_ragged");
        _dequantI2sF16RaggedFunc = _dequantI2sModule.GetFunction("dequant_i2_s_f16_ragged");
        // Opt the x-staging I2_S GEMV kernels (dynamic shared memory, see i2_s_gemv.cu / issue #207)
        // into the device's full dynamic-shared cap, same as the on-the-fly MMQ kernels above.
        // Covers both the aligned fast-path kernels and the ragged (#206) fallback kernels — both
        // families stage x[k] into the same `extern __shared__ float xs[]` pattern now.
        // i2_s_gemv_a8[_device_scale] read activations from global (no xs[] staging) — no opt-in needed.
        if (_maxDynamicSharedBytesOptIn > 0)
        {
            SetMaxDynamicSharedBytes(_i2sGemvF16InFunc, _maxDynamicSharedBytesOptIn);
            SetMaxDynamicSharedBytes(_i2sGemv2F16InFunc, _maxDynamicSharedBytesOptIn);
            SetMaxDynamicSharedBytes(_i2sGemv3F16InFunc, _maxDynamicSharedBytesOptIn);
            SetMaxDynamicSharedBytes(_i2sGemvNormF16InFunc, _maxDynamicSharedBytesOptIn);
            SetMaxDynamicSharedBytes(_i2sGemvF32InFunc, _maxDynamicSharedBytesOptIn);
            SetMaxDynamicSharedBytes(_i2sGemvF16InRaggedFunc, _maxDynamicSharedBytesOptIn);
            SetMaxDynamicSharedBytes(_i2sGemvF32InRaggedFunc, _maxDynamicSharedBytesOptIn);
            // i2_s_gemm_f32in's shared cache is int8 (rowsPerBlock * k bytes) — strictly smaller
            // than the GEMV kernels' k*sizeof(float) staging buffer for the same k at
            // rowsPerBlock<=4, so this opt-in is a safety margin rather than a hard requirement.
            SetMaxDynamicSharedBytes(_i2sGemmF32InFunc, _maxDynamicSharedBytesOptIn);
        }
        _pq2_0GemvF32InFunc = _pq2_0GemvModule.GetFunction("pq2_0_gemv_f32in");
        _pq2_0GemvF16InFunc = _pq2_0GemvModule.GetFunction("pq2_0_gemv_f16in");
        _pq2_0Gemv2F16InFunc = _pq2_0GemvModule.GetFunction("pq2_0_gemv2_f16in");
        _pq2_0GemvF16InSmallFunc = _pq2_0GemvModule.GetFunction("pq2_0_gemv_f16in_small");
        _pq2_0Gemv2F16InSmallFunc = _pq2_0GemvModule.GetFunction("pq2_0_gemv2_f16in_small");
        _pq2_0GemvF32IoFunc = _pq2_0GemvModule.GetFunction("pq2_0_gemv_f32io");
        _pq2_0Gemv2F32IoFunc = _pq2_0GemvModule.GetFunction("pq2_0_gemv2_f32io");
        _pq2_0GemvF32IoSmallFunc = _pq2_0GemvModule.GetFunction("pq2_0_gemv_f32io_small");
        _pq2_0Gemv2F32IoSmallFunc = _pq2_0GemvModule.GetFunction("pq2_0_gemv2_f32io_small");
        _dequantPQ2_0F16Func = _dequantPQ2_0Module.GetFunction("dequant_pq2_0_f16");
        _q2_0GemvF32IoFunc = _q2_0GemvModule.GetFunction("q2_0_gemv_f32io");
        _dequantQ2_0Func = _dequantModule.GetFunction("dequant_q2_0_f16");
        _pq2_0RepackSplitF16Func = _pq2_0RepackModule.GetFunction("pq2_0_repack_split_f16");
        _relu2Func = _relu2Module.GetFunction("relu2_f16");
        _relu2F32Func = _relu2F32Module.GetFunction("relu2_f32");
        _relu2GluRmsNormFunc = _relu2GluRmsNormModule.GetFunction("relu2_glu_rmsnorm_f16");
        _fusedAddRmsNormF32ResFunc = _fusedAddRmsNormF32ResModule.GetFunction("fused_add_rmsnorm_f32res");
        _copyF16ToF32Func = _fusedAddRmsNormF32ResModule.GetFunction("copy_f16_to_f32");
        _addF32ResF16Func = _fusedAddRmsNormF32ResModule.GetFunction("add_f32res_f16");
        _rmsNormF32InF16WFunc = _fusedAddRmsNormF32ResModule.GetFunction("rmsnorm_f32in_f16w");
        _dequantQ8_0Func = _dequantModule.GetFunction("dequant_q8_0_f16");
        _dequantQ4_0Func = _dequantModule.GetFunction("dequant_q4_0_f16");
        _dequantQ4_1Func = _dequantModule.TryGetFunction("dequant_q4_1_f16");
        _dequantQ5_0Func = _dequantModule.GetFunction("dequant_q5_0_f16");
        _dequantQ5_1Func = _dequantModule.TryGetFunction("dequant_q5_1_f16");
        // Q2_K is optional — older PTX builds may not have it.
        _dequantQ2_KFunc = _dequantModule.TryGetFunction("dequant_q2_k_f16");
        // Q3_K is optional — older PTX builds (pre-Round 12) may not have it.
        _dequantQ3_KFunc = _dequantModule.TryGetFunction("dequant_q3_k_f16");
        _dequantQ4_KFunc = _dequantModule.GetFunction("dequant_q4_k_f16");
        _dequantQ5_KFunc = _dequantModule.GetFunction("dequant_q5_k_f16");
        _dequantQ5_KF32Func = _dequantModule.TryGetFunction("dequant_q5_k_f32");
        _dequantQ6_KFunc = _dequantModule.GetFunction("dequant_q6_k_f16");
        // F32 sibling for Q6_K — optional, falls back to a NotSupportedException
        // in LaunchDequantToF32 if absent on a stale PTX.
        _dequantQ6_KF32Func = _dequantModule.TryGetFunction("dequant_q6_k_f32");

        string dequantIQuantsPath = Path.Combine(ptxDir, "dequant_iquants.ptx");
        if (File.Exists(dequantIQuantsPath))
        {
            _dequantIQuantsModule = CudaModule.LoadFromFile(dequantIQuantsPath);
            _dequantIQ4_NLFunc = _dequantIQuantsModule.TryGetFunction("dequant_iq4_nl_f16");
            _dequantIQ4_XSFunc = _dequantIQuantsModule.TryGetFunction("dequant_iq4_xs_f16");
            _dequantIQ4_NLF32Func = _dequantIQuantsModule.TryGetFunction("dequant_iq4_nl_f32");
            _dequantIQ4_XSF32Func = _dequantIQuantsModule.TryGetFunction("dequant_iq4_xs_f32");
        }

        // IQ2 module bundles the 2-bit dequant + GEMV kernels (iq2_xxs / iq2_xs / iq2_s).
        // Optional: older PTX builds may pre-date this kernel, so the file is allowed to be
        // absent. Each function pointer is independently nullable so partial loads still work.
        string iq2Path = Path.Combine(ptxDir, "iq2.ptx");
        if (File.Exists(iq2Path))
        {
            _iq2Module = CudaModule.LoadFromFile(iq2Path);
            _dequantIQ2_XXSFunc = _iq2Module.TryGetFunction("dequant_iq2_xxs_f16");
            _dequantIQ2_XSFunc = _iq2Module.TryGetFunction("dequant_iq2_xs_f16");
            _dequantIQ2_SFunc = _iq2Module.TryGetFunction("dequant_iq2_s_f16");
            _dequantIQ2_XXSF32Func = _iq2Module.TryGetFunction("dequant_iq2_xxs_f32");
            _dequantIQ2_XSF32Func = _iq2Module.TryGetFunction("dequant_iq2_xs_f32");
            _dequantIQ2_SF32Func = _iq2Module.TryGetFunction("dequant_iq2_s_f32");
            _quantizedGemvIQ2_XXSFunc = _iq2Module.TryGetFunction("quantized_gemv_iq2_xxs");
            _quantizedGemvIQ2_XSFunc = _iq2Module.TryGetFunction("quantized_gemv_iq2_xs");
            _quantizedGemvIQ2_SFunc = _iq2Module.TryGetFunction("quantized_gemv_iq2_s");
        }

        // IQ3 dequant (iq3_xxs / iq3_s) — issue #258. Optional, like the IQ2 module.
        string iq3Path = Path.Combine(ptxDir, "dequant_iq3.ptx");
        if (File.Exists(iq3Path))
        {
            _dequantIQ3Module = CudaModule.LoadFromFile(iq3Path);
            _dequantIQ3_XXSFunc = _dequantIQ3Module.TryGetFunction("dequant_iq3_xxs_f16");
            _dequantIQ3_SFunc = _dequantIQ3Module.TryGetFunction("dequant_iq3_s_f16");
            _dequantIQ3_XXSF32Func = _dequantIQ3Module.TryGetFunction("dequant_iq3_xxs_f32");
            _dequantIQ3_SF32Func = _dequantIQ3Module.TryGetFunction("dequant_iq3_s_f32");
        }

        // IQ1_S dequant — issue #258.
        string iq1Path = Path.Combine(ptxDir, "dequant_iq1.ptx");
        if (File.Exists(iq1Path))
        {
            _dequantIQ1Module = CudaModule.LoadFromFile(iq1Path);
            _dequantIQ1_SFunc = _dequantIQ1Module.TryGetFunction("dequant_iq1_s_f16");
            _dequantIQ1_SF32Func = _dequantIQ1Module.TryGetFunction("dequant_iq1_s_f32");
        }

        // BF16 widening + MXFP4 dequant — issue #258.
        string bf16Mxfp4Path = Path.Combine(ptxDir, "dequant_bf16_mxfp4.ptx");
        if (File.Exists(bf16Mxfp4Path))
        {
            _dequantBf16Mxfp4Module = CudaModule.LoadFromFile(bf16Mxfp4Path);
            _dequantBF16Func = _dequantBf16Mxfp4Module.TryGetFunction("dequant_bf16_f16");
            _dequantBF16F32Func = _dequantBf16Mxfp4Module.TryGetFunction("dequant_bf16_f32");
            _dequantMXFP4Func = _dequantBf16Mxfp4Module.TryGetFunction("dequant_mxfp4_f16");
            _dequantMXFP4F32Func = _dequantBf16Mxfp4Module.TryGetFunction("dequant_mxfp4_f32");
        }

        // NVFP4 — issue #1038.
        string nvfp4Path = Path.Combine(ptxDir, "nvfp4.ptx");
        if (File.Exists(nvfp4Path))
        {
            _nvfp4Module = CudaModule.LoadFromFile(nvfp4Path);
            _dequantNVFP4Func = _nvfp4Module.TryGetFunction("dequant_nvfp4_f16");
            _dequantNVFP4F32Func = _nvfp4Module.TryGetFunction("dequant_nvfp4_f32");
            _nvfp4GemvF32Func = _nvfp4Module.TryGetFunction("nvfp4_gemv_f32");
            _scaleF32InplaceFunc = _nvfp4Module.TryGetFunction("scale_f32_inplace");
            _nvfp4GemvQ8Func = _nvfp4Module.TryGetFunction("nvfp4_gemv_q8");
        }

        // KV-cache quantization (optional — PTX may not be compiled yet)
        string quantKvPath = Path.Combine(ptxDir, "quant_kv.ptx");
        if (File.Exists(quantKvPath))
        {
            _quantKvModule = CudaModule.LoadFromFile(quantKvPath);
            _quantKvQ8_0Func = _quantKvModule.GetFunction("quant_f16_to_q8_0");
            _quantKvQ4_0Func = _quantKvModule.GetFunction("quant_f16_to_q4_0");
            _quantKvQ8_0DynFunc = _quantKvModule.GetFunction("quant_f16_to_q8_0_dyn");
            _quantKvQ4_0DynFunc = _quantKvModule.GetFunction("quant_f16_to_q4_0_dyn");
        }

        // Graph-friendly KV write (optional — only present when CUDA Graphs path is in use).
        string kvWritePath = Path.Combine(ptxDir, "kv_write.ptx");
        if (File.Exists(kvWritePath))
        {
            _kvWriteModule = CudaModule.LoadFromFile(kvWritePath);
            _kvWriteOneF16Func = _kvWriteModule.GetFunction("kv_write_one_f16");
            _kvWriteOneF16RingFunc = _kvWriteModule.GetFunction("kv_write_one_f16_ring");
            _kvDequantQ4_0Func = _kvWriteModule.TryGetFunction("kv_dequant_q4_0");
        }

        // Fused decode-step RoPE + KV-cache write (optional — eager decode optimization).
        string fusedRopeKvWritePath = Path.Combine(ptxDir, "fused_rope_kv_write.ptx");
        if (File.Exists(fusedRopeKvWritePath))
        {
            _fusedRopeKvWriteModule = CudaModule.LoadFromFile(fusedRopeKvWritePath);
            _fusedRopeKvWriteF16Func = _fusedRopeKvWriteModule.GetFunction("fused_rope_kv_write_f16");
            _fusedRopeKvWriteF16DynFunc = _fusedRopeKvWriteModule.GetFunction("fused_rope_kv_write_f16_dyn");
        }

        // MLA Phase A naive forward kernel (F32). Optional — only required when
        // the model is DeepSeek-V2 / V3 with MLA attention.
        string attentionMlaPath = Path.Combine(ptxDir, "attention_mla.ptx");
        if (File.Exists(attentionMlaPath))
        {
            _attentionMlaModule = CudaModule.LoadFromFile(attentionMlaPath);
            _attentionMlaF32Func = _attentionMlaModule.GetFunction("attention_mla_f32");
            _attentionMlaF16Func = _attentionMlaModule.TryGetFunction("attention_mla_f16");
        }

        // MLA forward-path helper kernels (F32 split / RoPE / RMSNorm).
        string mlaHelpersPath = Path.Combine(ptxDir, "mla_helpers.ptx");
        if (File.Exists(mlaHelpersPath))
        {
            _mlaHelpersModule = CudaModule.LoadFromFile(mlaHelpersPath);
            _mlaSplitKvBF32Func = _mlaHelpersModule.GetFunction("mla_split_kv_b_f32");
            _mlaRopeQpeF32Func = _mlaHelpersModule.GetFunction("mla_rope_q_pe_f32");
            _mlaRopeKpeF32Func = _mlaHelpersModule.GetFunction("mla_rope_k_pe_f32");
            _mlaRmsNormF32Func = _mlaHelpersModule.GetFunction("mla_rmsnorm_f32");
            // FP16 siblings — TryGetFunction so a stale PTX (F32-only) still loads.
            _mlaSplitKvBF16Func = _mlaHelpersModule.TryGetFunction("mla_split_kv_b_f16");
            _mlaRopeQpeF16Func = _mlaHelpersModule.TryGetFunction("mla_rope_q_pe_f16");
            _mlaRopeKpeF16Func = _mlaHelpersModule.TryGetFunction("mla_rope_k_pe_f16");
            _mlaRmsNormF16Func = _mlaHelpersModule.TryGetFunction("mla_rmsnorm_f16");
        }

        // MLA Phase B: absorbed-attention kernel + Q absorption + V expansion
        // helpers. Optional — PTX file may not be present on stale builds, in
        // which case HasMlaPhaseB returns false and callers can fall back to
        // Phase A.
        string attentionMlaLatentPath = Path.Combine(ptxDir, "attention_mla_latent.ptx");
        if (File.Exists(attentionMlaLatentPath))
        {
            _attentionMlaLatentModule = CudaModule.LoadFromFile(attentionMlaLatentPath);
            _attentionMlaLatentF32Func = _attentionMlaLatentModule.GetFunction("attention_mla_latent_f32");
            _mlaQAbsorbUkF32Func = _attentionMlaLatentModule.GetFunction("mla_q_absorb_uk_f32");
            _mlaVExpandUvF32Func = _attentionMlaLatentModule.GetFunction("mla_v_expand_uv_f32");
        }

        // MoE (Mixture-of-Experts) forward-path helper kernels (F32). Optional —
        // only required when the model has MoE layers (Mixtral / Qwen-MoE /
        // DeepSeek-V2/V3). TryGetFunction so a stale PTX without the new
        // symbols still loads.
        string moeFfnPath = Path.Combine(ptxDir, "moe_ffn.ptx");
        if (File.Exists(moeFfnPath))
        {
            _moeFfnModule = CudaModule.LoadFromFile(moeFfnPath);
            _moeSoftmaxTopkF32Func = _moeFfnModule.TryGetFunction("moe_softmax_topk_f32");
            _moeSigmoidTopkF32Func = _moeFfnModule.TryGetFunction("moe_sigmoid_topk_f32");
            _moeWeightedRowsSumF32Func = _moeFfnModule.TryGetFunction("moe_weighted_rows_sum_f32");
            _moeCombineBucketedF32Func = _moeFfnModule.TryGetFunction("moe_combine_bucketed_f32");
            _moeAddF16F32Func = _moeFfnModule.TryGetFunction("moe_add_f16_f32");
            _moeBuildGroupedPtrsFunc = _moeFfnModule.TryGetFunction("moe_build_grouped_ptrs");
            _moePow2RescaleRowsF32Func = _moeFfnModule.TryGetFunction("moe_pow2_rescale_rows_f32");
            _moeScaleRowsF32Func = _moeFfnModule.TryGetFunction("moe_scale_rows_f32");
            _moeRenormTopkF32Func = _moeFfnModule.TryGetFunction("moe_renorm_topk_f32");
            _moeZeroF32Func = _moeFfnModule.TryGetFunction("moe_zero_f32");
            _moeAxpyScaledRowF32Func = _moeFfnModule.TryGetFunction("moe_axpy_scaled_row_f32");
            _moeAxpyUnweightedF32Func = _moeFfnModule.TryGetFunction("moe_axpy_unweighted_f32");
            _moeAxpyScaledPerTokenF32Func = _moeFfnModule.TryGetFunction("moe_axpy_scaled_per_token_f32");
            _moeSigmoidLogitF32Func = _moeFfnModule.TryGetFunction("moe_sigmoid_logit_f32");
            _moeGatherTokenRowsF32Func = _moeFfnModule.TryGetFunction("moe_gather_token_rows_f32");
            _moeGateBiasAddF32Func = _moeFfnModule.TryGetFunction("moe_gate_bias_add_f32");
            _swigluOaiF32Func = _moeFfnModule.TryGetFunction("swiglu_oai_f32");
        }

        // MoE grouped-GEMV (Phase B). One kernel walks K_active raw-quant per-expert
        // pointers in a single launch. Q4_K + Q5_K + Q6_K + Q8_0 supported; per-quant
        // HasMoeGroupedGemv* gates the call so a stale PTX without one entry still
        // routes the others through the fast path and falls back per-expert for the
        // missing one.
        string moeGroupedGemvPath = Path.Combine(ptxDir, "moe_grouped_gemv.ptx");
        if (File.Exists(moeGroupedGemvPath))
        {
            _moeGroupedGemvModule = CudaModule.LoadFromFile(moeGroupedGemvPath);
            _moeGroupedGemvQ2_KFunc = _moeGroupedGemvModule.TryGetFunction("moe_grouped_gemv_q2_k_f16");
            _moeGroupedGemvQ4_KFunc = _moeGroupedGemvModule.TryGetFunction("moe_grouped_gemv_q4_k_f16");
            _moeGroupedGemvQ5_KFunc = _moeGroupedGemvModule.TryGetFunction("moe_grouped_gemv_q5_k_f16");
            _moeGroupedGemvQ6_KFunc = _moeGroupedGemvModule.TryGetFunction("moe_grouped_gemv_q6_k_f16");
            _moeGroupedGemvQ8_0Func = _moeGroupedGemvModule.TryGetFunction("moe_grouped_gemv_q8_0_f16");
            _moeGroupedGemvIQ4_NLFunc = _moeGroupedGemvModule.TryGetFunction("moe_grouped_gemv_iq4_nl_f16");
            _moeGroupedGemvIQ4_XSFunc = _moeGroupedGemvModule.TryGetFunction("moe_grouped_gemv_iq4_xs_f16");
        }

        // Optional (#2239): Q8_0 router GEMM, F32 activations, one launch for all tokens. HasMoeRouterQ8 is false on a stale PTX directory.
        string moeRouterQ8Path = Path.Combine(ptxDir, "moe_router_q8_0.ptx");
        if (File.Exists(moeRouterQ8Path))
        {
            _moeRouterQ8Module = CudaModule.LoadFromFile(moeRouterQ8Path);
            _moeRouterQ8Func = _moeRouterQ8Module.TryGetFunction("moe_router_q8_0_f32in");
            _moeRouterBf16Func = _moeRouterQ8Module.TryGetFunction("moe_router_bf16_f32in");
        }

        string q4_1Path = Path.Combine(ptxDir, "q4_1_gemv.ptx");
        if (File.Exists(q4_1Path))
        {
            _q4_1Module = CudaModule.LoadFromFile(q4_1Path);
            _quantizedGemvQ4_1Func = _q4_1Module.TryGetFunction("quantized_gemv_q4_1");
            _quantizedGemmQ4_1F16Func = _q4_1Module.TryGetFunction("quantized_gemm_q4_1_f16");
            _quantizedGemvQ4_1F32Func = _q4_1Module.TryGetFunction("quantized_gemv_q4_1_f32");
            _quantizedGemmQ4_1F32Func = _q4_1Module.TryGetFunction("quantized_gemm_q4_1_f32");
            _moeGroupedGemvQ4_1Func = _q4_1Module.TryGetFunction("moe_grouped_gemv_q4_1_f16");
            _moeGroupedGemvQ4_1F32XeFunc = _q4_1Module.TryGetFunction("moe_grouped_gemv_q4_1_f32_xe");
        }

        // Qwen3MoeHybrid recurrence-path kernels (optional — present only when
        // the GDN/conv1d CUDA path has been built). Each .cu file compiles to
        // a separate .ptx; build_ptx.bat auto-globs native/kernels/*.cu so no
        // script change is required.
        string conv1dCausalF32Path = Path.Combine(ptxDir, "conv1d_causal.ptx");
        if (File.Exists(conv1dCausalF32Path))
        {
            _conv1dCausalF32Module = CudaModule.LoadFromFile(conv1dCausalF32Path);
            _conv1dCausalF32Func = _conv1dCausalF32Module.TryGetFunction("conv1d_causal_f32");
            _gdnConv1dCausalDecodeF32Func = _conv1dCausalF32Module.TryGetFunction("gdn_conv1d_causal_decode_f32");
        }

        string gdnScanF32Path = Path.Combine(ptxDir, "gated_delta_net_scan.ptx");
        if (File.Exists(gdnScanF32Path))
        {
            _gdnScanF32Module = CudaModule.LoadFromFile(gdnScanF32Path);
            _gdnScanStepF32Func = _gdnScanF32Module.TryGetFunction("gdn_scan_step_f32");
            _gdnScanReplayF32D128Func = _gdnScanF32Module.TryGetFunction("gdn_scan_replay_f32_d128");
            // Opt-in, default-off row-split cooperative-groups variant (issue #180) — see
            // gated_delta_net_scan.cu's header for the full measured-speedup-vs-bit-parity-
            // tradeoff writeup. TryGetFunction so a stale PTX (pre-#180) still loads gracefully.
            _gdnScanStepF32CoopSplit4Func = _gdnScanF32Module.TryGetFunction("gdn_scan_step_f32_coop_split4");
            _gdnScanMultiF32Func = _gdnScanF32Module.TryGetFunction("gdn_scan_multi_f32");
            // The L2-norm and decay helpers live in the same .cu translation unit,
            // so they are in the same .ptx module — query each function pointer here.
            _l2NormHeadsF32Module = _gdnScanF32Module;
            _l2NormHeadsF32Func = _gdnScanF32Module.TryGetFunction("l2_normalize_heads_f32");
            _gdnDeinterleaveL2NormDecodeF32Func =
                _gdnScanF32Module.TryGetFunction("gdn_deinterleave_l2norm_decode_f32");
            _gdnDecayF32Func = _gdnScanF32Module.TryGetFunction("gdn_decay_f32");
            _gdnDecaySigmoidF32Func = _gdnScanF32Module.TryGetFunction("gdn_decay_sigmoid_f32");
        }

        // Interleaved M-RoPE (issue #2073). Optional: the PTX is generated on a CUDA box (no nvcc on the dev host).
        string mropeF32Path = Path.Combine(ptxDir, "rope_mrope_f32.ptx");
        if (File.Exists(mropeF32Path))
        {
            _mropeF32Module = CudaModule.LoadFromFile(mropeF32Path);
            _mropeF32Func = _mropeF32Module.TryGetFunction("rope_mrope_f32");
        }

        LoadQwen4ExpModule(ptxDir);   // issue #2168: optional, absent on a stale PTX directory

        string mamba3DataRopeF32Path = Path.Combine(ptxDir, "mamba3_data_rope_f32.ptx");
        if (File.Exists(mamba3DataRopeF32Path))
        {
            _mamba3DataRopeF32Module = CudaModule.LoadFromFile(mamba3DataRopeF32Path);
            _mamba3DataRopeF32Func = _mamba3DataRopeF32Module.TryGetFunction("mamba3_data_rope_f32");
        }

        string mamba3ChunkBoundaryF32Path = Path.Combine(ptxDir, "mamba3_chunk_boundary_f32.ptx");
        if (File.Exists(mamba3ChunkBoundaryF32Path))
        {
            _mamba3ChunkBoundaryF32Module = CudaModule.LoadFromFile(mamba3ChunkBoundaryF32Path);
            _mamba3ChunkBoundaryF32Func = _mamba3ChunkBoundaryF32Module.TryGetFunction("mamba3_chunk_boundary_f32");
        }

        string mamba3SsdScanSisoF32Path = Path.Combine(ptxDir, "mamba3_ssd_scan_siso_f32.ptx");
        if (File.Exists(mamba3SsdScanSisoF32Path))
        {
            _mamba3SsdScanSisoF32Module = CudaModule.LoadFromFile(mamba3SsdScanSisoF32Path);
            _mamba3SsdScanSisoF32Func = _mamba3SsdScanSisoF32Module.TryGetFunction("mamba3_ssd_scan_siso_f32");
        }

        string mamba3SsdScanMimoF32Path = Path.Combine(ptxDir, "mamba3_ssd_scan_mimo_f32.ptx");
        if (File.Exists(mamba3SsdScanMimoF32Path))
        {
            _mamba3SsdScanMimoF32Module = CudaModule.LoadFromFile(mamba3SsdScanMimoF32Path);
            _mamba3SsdScanMimoF32Func = _mamba3SsdScanMimoF32Module.TryGetFunction("mamba3_ssd_scan_mimo_f32");
        }

        string mamba2ScanF32Path = Path.Combine(ptxDir, "mamba2_selective_scan.ptx");
        if (File.Exists(mamba2ScanF32Path))
        {
            _mamba2ScanF32Module = CudaModule.LoadFromFile(mamba2ScanF32Path);
            _mamba2ScanF32Func = _mamba2ScanF32Module.TryGetFunction("mamba2_selective_scan_f32");
        }

        string groupRmsNormF32Path = Path.Combine(ptxDir, "group_rmsnorm.ptx");
        if (File.Exists(groupRmsNormF32Path))
        {
            _groupRmsNormF32Module = CudaModule.LoadFromFile(groupRmsNormF32Path);
            _groupRmsNormF32Func = _groupRmsNormF32Module.TryGetFunction("group_rmsnorm_f32");
        }

        // Plain elementwise squared-ReLU for NemotronH's non-gated FFN activation.
        // Optional — TryGetFunction so a stale PTX still loads gracefully.
        string reluSquaredInplaceF32Path = Path.Combine(ptxDir, "relu_squared_inplace.ptx");
        if (File.Exists(reluSquaredInplaceF32Path))
        {
            _reluSquaredInplaceF32Module = CudaModule.LoadFromFile(reluSquaredInplaceF32Path);
            _reluSquaredInplaceF32Func = _reluSquaredInplaceF32Module.TryGetFunction("relu_squared_inplace_f32");
        }

        // Pointwise FP32 helpers (sigmoid / silu / sigmoid_mul) for the post-
        // attention gating and the Qwen3MoeHybrid GDN body. Optional — TryGetFunction
        // so a stale PTX still loads gracefully and HasElementwiseF32 reports false.
        string elementwiseF32Path = Path.Combine(ptxDir, "elementwise_f32.ptx");
        if (File.Exists(elementwiseF32Path))
        {
            _elementwiseF32Module = CudaModule.LoadFromFile(elementwiseF32Path);
            _sigmoidF32Func = _elementwiseF32Module.TryGetFunction("sigmoid_f32");
            _siluF32Func = _elementwiseF32Module.TryGetFunction("silu_f32");
            _sigmoidMulF32Func = _elementwiseF32Module.TryGetFunction("sigmoid_mul_f32");
            _deinterleaveQGateF32Func = _elementwiseF32Module.TryGetFunction("deinterleave_qgate_f32");
            _deinterleaveGdnQkvF32Func = _elementwiseF32Module.TryGetFunction("deinterleave_gdn_qkv_f32");
        }

        // Muse Glimmer (#2411): F16 sigmoid(gate) * attention-output kernel. Optional so a stale PTX directory still loads;
        // HasMuseGlimmerKernels gates the forward.
        string museGlimmerPath = Path.Combine(ptxDir, "muse_glimmer.ptx");
        if (File.Exists(museGlimmerPath))
        {
            _museGlimmerModule = CudaModule.LoadFromFile(museGlimmerPath);
            _sigmoidGateMulF16Func = _museGlimmerModule.TryGetFunction("sigmoid_gate_mul_f16");
        }

        // Gemma-4 (DiffusionGemma AR) F32 helper kernels — optional PTX. Absent on
        // stale builds until native/build.{sh,ps1} regenerates it (no nvcc here on
        // the AMD dev box; regenerated on the CUDA box). HasGemma4Kernels gates the
        // gemma4 forward path so a stale PTX surfaces a clear error, not an NRE.
        string gemma4F32Path = Path.Combine(ptxDir, "gemma4_f32.ptx");
        if (File.Exists(gemma4F32Path))
        {
            _gemma4F32Module = CudaModule.LoadFromFile(gemma4F32Path);
            _gegluTanhF32Func = _gemma4F32Module.TryGetFunction("geglu_tanh_f32");
            _ropeF32PartialNeoxFunc = _gemma4F32Module.TryGetFunction("rope_f32_partial_neox");
            _scaleInplaceF32Func = _gemma4F32Module.TryGetFunction("scale_inplace_f32");
            _rmsnormWeightlessF32Func = _gemma4F32Module.TryGetFunction("rmsnorm_weightless_f32");
            _softcapInplaceF32Func = _gemma4F32Module.TryGetFunction("softcap_inplace_f32");
            _moeRenormTopkClampedF32Func = _gemma4F32Module.TryGetFunction("moe_renorm_topk_clamped_f32");
            _quantizeActQ8_0RoundtripF32Func = _gemma4F32Module.TryGetFunction("quantize_activation_q8_0_roundtrip_f32");
        }

        // Causal softmax for the cuBLAS tensor-core prefill-attention path (G3 prototype).
        // Optional — PTX may be missing on stale builds.
        string attentionSoftmaxCausalPath = Path.Combine(ptxDir, "attention_softmax_causal.ptx");
        if (File.Exists(attentionSoftmaxCausalPath))
        {
            _attentionSoftmaxCausalModule = CudaModule.LoadFromFile(attentionSoftmaxCausalPath);
            _attentionSoftmaxCausalFunc = _attentionSoftmaxCausalModule.TryGetFunction("attention_softmax_causal_f16");
            _attentionSoftmaxCausalCoalescedFunc = _attentionSoftmaxCausalModule.TryGetFunction("attention_softmax_causal_coalesced_f16");
            _attentionSoftmaxCausalCoalescedF32InFunc = _attentionSoftmaxCausalModule.TryGetFunction("attention_softmax_causal_coalesced_f32in_f16out");
        }

        // Offset causal softmax for G3 over a cached prefix (#1594). Optional, like the module above.
        string attentionSoftmaxCausalOffsetPath = Path.Combine(ptxDir, "attention_softmax_causal_offset.ptx");
        if (File.Exists(attentionSoftmaxCausalOffsetPath))
        {
            _attentionSoftmaxCausalOffsetModule = CudaModule.LoadFromFile(attentionSoftmaxCausalOffsetPath);
            _attentionSoftmaxCausalOffsetF32InFunc = _attentionSoftmaxCausalOffsetModule.TryGetFunction("attention_softmax_causal_offset_f32in_f16out");
        }

        // Hand-fused mma.sync flash-attention prefill kernel (G-flash). Optional, and the
        // ONLY module compiled to compute_86 (mma.sync.m16n8k16 is sm_80+). On a pre-Ampere
        // GPU (e.g. Turing sm_75) the driver cannot JIT this PTX: cuModuleLoadData JITs
        // eagerly and would throw, taking down model construction on hardware that should
        // simply fall back to G3/attention_f16. So the load is best-effort — a failure
        // leaves HasAttentionFlashMma false and the dispatch never selects it (it is also
        // arch-gated off in CudaFlashAttention.ConfigureDefault). This keeps non-Ampere
        // devices unregressed even though the sm_86 PTX ships in every package.
        string attentionFlashMmaPath = Path.Combine(ptxDir, "attention_flash_mma.ptx");
        if (File.Exists(attentionFlashMmaPath))
        {
            try
            {
                var flashModule = CudaModule.LoadFromFile(attentionFlashMmaPath);
                _attentionFlashMmaFunc = flashModule.TryGetFunction("attention_flash_mma_f16");
                _attentionFlashMmaModule = flashModule;
            }
            catch (CudaException)
            {
                // Pre-Ampere driver rejected the sm_86 module — leave flash disabled.
                _attentionFlashMmaModule = null;
                _attentionFlashMmaFunc = 0;
            }
        }

        // Tensor-core FP16 decode attention composed with the GQA-group + split-KV grid
        // (issue #199 v2). Same best-effort load pattern as attention_flash_mma above and for
        // the same reason (mma.sync PTX is sm_80+; cuModuleLoadData JITs eagerly and would
        // throw on Turing) — a failure leaves HasAttentionMmaDecodeGqaSplit false and the
        // gate/dispatch wrapper (CudaAttentionMmaDecodeGqaSplit) never selects it.
        string attentionMmaDecodeGqaSplitPath = Path.Combine(ptxDir, "attention_flash_mma_decode_gqa_split.ptx");
        if (File.Exists(attentionMmaDecodeGqaSplitPath))
        {
            try
            {
                var mmaDecodeGqaSplitModule = CudaModule.LoadFromFile(attentionMmaDecodeGqaSplitPath);
                _attentionMmaDecodeGqaSplitFunc = mmaDecodeGqaSplitModule.TryGetFunction("attention_flash_mma_decode_gqa_split_f16");
                _attentionMmaDecodeGqaSplitV2Func = mmaDecodeGqaSplitModule.TryGetFunction("attention_flash_mma_decode_gqa_split_f16_v2");
                _attentionMmaDecodeGqaSplitModule = mmaDecodeGqaSplitModule;
            }
            catch (CudaException)
            {
                _attentionMmaDecodeGqaSplitModule = null;
                _attentionMmaDecodeGqaSplitFunc = 0;
                _attentionMmaDecodeGqaSplitV2Func = 0;
            }
        }

        string attentionMmaDecodeKvqPath = Path.Combine(ptxDir, "attention_flash_mma_decode_gqa_split_kvq.ptx");
        if (File.Exists(attentionMmaDecodeKvqPath))
        {
            try
            {
                var kvqModule = CudaModule.LoadFromFile(attentionMmaDecodeKvqPath);
                string[] names =
                {
                    "attention_flash_mma_decode_gqa_split_kvq_q8q8",
                    "attention_flash_mma_decode_gqa_split_kvq_q4q4",
                    "attention_flash_mma_decode_gqa_split_kvq_q8q4",
                    "attention_flash_mma_decode_gqa_split_kvq_q4q8",
                };
                for (int i = 0; i < names.Length; i++)
                {
                    _attentionMmaDecodeKvqFuncs[i] = kvqModule.TryGetFunction(names[i]);
                    _attentionMmaDecodeKvqV2Funcs[i] = kvqModule.TryGetFunction(
                        names[i].Replace("_kvq_", "_kvq_v2_"));
                }
                _attentionMmaDecodeKvqModule = kvqModule;
            }
            catch (CudaException)
            {
                _attentionMmaDecodeKvqModule = null;
                Array.Clear(_attentionMmaDecodeKvqFuncs);
                Array.Clear(_attentionMmaDecodeKvqV2Funcs);
            }
        }

        // Dense split-KV v2 decode, head_dim 64 / 128 (+ TurboQuant), issue #1922. Same best-effort load.
        LoadDenseDecodeV2(ptxDir);

        // Flash-style tensor-core prefill attention, head_dim 256 (issue #962). Same best-effort
        // pattern as the decode kernels above: mma.sync/cp.async PTX is sm_80+, so a pre-Ampere
        // device (or stale PTX) throws CudaException at module load and the feature stays off.
        string attentionFlashPrefillHd256Path = Path.Combine(ptxDir, "attention_flash_mma_prefill_hd256.ptx");
        if (File.Exists(attentionFlashPrefillHd256Path))
        {
            try
            {
                var m = CudaModule.LoadFromFile(attentionFlashPrefillHd256Path);
                nint f = m.TryGetFunction("attention_flash_mma_prefill_hd256_f16");
                if (f != 0)
                    SetMaxDynamicSharedBytes(f, AttentionFlashPrefillHd256MaxSmemBytes);
                _attentionFlashPrefillHd256Func = f;
                _attentionFlashPrefillHd256Module = m;
            }
            catch (CudaException)
            {
                _attentionFlashPrefillHd256Module = null;
                _attentionFlashPrefillHd256Func = 0;
            }
        }

        // Quantized-KV flash prefill (issue #1094): same arch, geometry and shared-memory budget
        // as the F16 kernel, so the same opt-in cap applies to every entry.
        string attentionFlashPrefillHd256KvqPath = Path.Combine(ptxDir, "attention_flash_mma_prefill_hd256_kvq.ptx");
        if (File.Exists(attentionFlashPrefillHd256KvqPath))
        {
            try
            {
                var m = CudaModule.LoadFromFile(attentionFlashPrefillHd256KvqPath);
                string[] names =
                {
                    "attention_flash_mma_prefill_hd256_kvq_q8q8",
                    "attention_flash_mma_prefill_hd256_kvq_q4q4",
                    "attention_flash_mma_prefill_hd256_kvq_q8q4",
                    "attention_flash_mma_prefill_hd256_kvq_q4q8",
                };
                for (int i = 0; i < names.Length; i++)
                {
                    nint f = m.TryGetFunction(names[i]);
                    if (f != 0)
                        SetMaxDynamicSharedBytes(f, AttentionFlashPrefillHd256MaxSmemBytes);
                    _attentionFlashPrefillHd256KvqFuncs[i] = f;
                }
                _attentionFlashPrefillHd256KvqModule = m;
            }
            catch (CudaException)
            {
                _attentionFlashPrefillHd256KvqModule = null;
                Array.Clear(_attentionFlashPrefillHd256KvqFuncs);
            }
        }

        // Dense quantized-KV attention in place (issue #1850).
        string attentionKvqPath = Path.Combine(ptxDir, "attention_kvq.ptx");
        if (File.Exists(attentionKvqPath))
        {
            try
            {
                var m = CudaModule.LoadFromFile(attentionKvqPath);
                _attentionKvqFunc = m.TryGetFunction("attention_kvq");
                _attentionKvqDynFunc = m.TryGetFunction("attention_kvq_dyn");
                _attentionKvqModule = m;
            }
            catch (CudaException)
            {
                _attentionKvqModule = null;
                _attentionKvqFunc = _attentionKvqDynFunc = 0;
            }
        }

        string attentionFlashPrefillKvqPath = Path.Combine(ptxDir, "attention_flash_mma_prefill_kvq.ptx");
        if (File.Exists(attentionFlashPrefillKvqPath))
        {
            try
            {
                var m = CudaModule.LoadFromFile(attentionFlashPrefillKvqPath);
                string[] fmts = { "q8q8", "q4q4", "q8q4", "q4q8", "f16f16" };
                for (int hd = 0; hd < 2; hd++)
                    for (int f = 0; f < fmts.Length; f++)
                    {
                        nint fn = m.TryGetFunction($"attention_flash_mma_prefill_kvq_hd{(hd == 0 ? 64 : 128)}_{fmts[f]}");
                        if (fn != 0)
                        {
                            SetMaxDynamicSharedBytes(fn, AttentionFlashPrefillHd256MaxSmemBytes);
                            CudaDriverApi.cuFuncGetAttribute(out int staticSmem, CudaDriverApi.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn)
                                .ThrowOnError();
                            _attentionFlashPrefillKvqStaticSmem[hd * 5 + f] = staticSmem;
                            nint lf = m.TryGetFunction($"attention_flash_mma_prefill_kvq_hd{(hd == 0 ? 64 : 128)}_{fmts[f]}_legacy");
                            if (lf != 0)
                                SetMaxDynamicSharedBytes(lf, AttentionFlashPrefillHd256MaxSmemBytes);
                            _attentionFlashPrefillKvqLegacyFuncs[hd * 5 + f] = lf;
                        }
                        _attentionFlashPrefillKvqFuncs[hd * 5 + f] = fn;
                    }
                for (int hd = 0; hd < 2; hd++)
                {
                    nint fn = m.TryGetFunction($"attention_flash_mma_prefill_kvq_hd{(hd == 0 ? 64 : 128)}_tqtq");
                    if (fn != 0)
                        SetMaxDynamicSharedBytes(fn, AttentionFlashPrefillHd256MaxSmemBytes);
                    _attentionFlashPrefillKvTqFuncs[hd] = fn;
                    for (int b = 0; b < 4; b++)
                    {
                        nint fs = m.TryGetFunction($"attention_flash_mma_prefill_kvq_hd{(hd == 0 ? 64 : 128)}_tq{TqSpecBits[b]}");
                        if (fs != 0)
                            SetMaxDynamicSharedBytes(fs, AttentionFlashPrefillHd256MaxSmemBytes);
                        _attentionFlashPrefillKvTqSpecFuncs[hd * 4 + b] = fs;
                        nint fc = m.TryGetFunction($"attention_flash_mma_prefill_kvq_hd{(hd == 0 ? 64 : 128)}_tq{TqSpecBits[b]}_cpa");
                        if (fc != 0)
                            SetMaxDynamicSharedBytes(fc, AttentionFlashPrefillHd256MaxSmemBytes);
                        _attentionFlashPrefillKvTqCpaFuncs[hd * 4 + b] = fc;
                    }
                }
                _attentionFlashPrefillKvqModule = m;
            }
            catch (CudaException)
            {
                _attentionFlashPrefillKvqModule = null;
                Array.Clear(_attentionFlashPrefillKvqFuncs);
                Array.Clear(_attentionFlashPrefillKvqStaticSmem);
                Array.Clear(_attentionFlashPrefillKvqLegacyFuncs);
                Array.Clear(_attentionFlashPrefillKvTqFuncs);
                Array.Clear(_attentionFlashPrefillKvTqSpecFuncs);
                Array.Clear(_attentionFlashPrefillKvTqCpaFuncs);
            }
        }

        // Dense in-place TurboQuant attention (#1892 Task 6).
        string attentionKvTqPath = Path.Combine(ptxDir, "attention_kvtq.ptx");
        if (File.Exists(attentionKvTqPath))
        {
            try
            {
                var m = CudaModule.LoadFromFile(attentionKvTqPath);
                _attentionKvTqFunc = m.TryGetFunction("attention_kvtq");
                _attentionKvTqModule = m;
            }
            catch (CudaException)
            {
                _attentionKvTqModule = null;
                _attentionKvTqFunc = 0;
            }
        }
    }

    /// <summary>
    /// True when all Gemma-4 F32 helper kernels (GeGLU-tanh, partial-NeoX RoPE,
    /// scalar scale, weight-less RMSNorm, softcap, clamped top-k renorm) are
    /// available. Required by the gemma4 AR forward path
    /// (<see cref="CudaTransformerModel"/>).
    /// </summary>
    public bool HasGemma4Kernels =>
        _gegluTanhF32Func != 0 && _ropeF32PartialNeoxFunc != 0
        && _scaleInplaceF32Func != 0 && _rmsnormWeightlessF32Func != 0
        && _softcapInplaceF32Func != 0 && _moeRenormTopkClampedF32Func != 0
        && _quantizeActQ8_0RoundtripF32Func != 0;

    /// <summary>
    /// True when the head_dim-256 tensor-core flash prefill kernel (issue #962,
    /// <c>attention_flash_mma_prefill_hd256.ptx</c>) is loaded on this device.
    /// </summary>
    public bool HasAttentionFlashPrefillHd256 => _attentionFlashPrefillHd256Func != 0;

    /// <summary>Largest dynamic shared memory the flash prefill hd256 kernel is opted into (99 KB sm_86 cap).</summary>
    public const int AttentionFlashPrefillHd256MaxSmemBytes = 99 * 1024;

    /// <summary>KV rows per pipeline stage the kernel was compiled with -- MUST match <c>KV_TILE</c> in the .cu.</summary>
    public const int AttentionFlashPrefillHd256KvTile = 16;

    /// <summary>Double-buffered K/V stages -- MUST match <c>NBUF</c> in the .cu.</summary>
    public const int AttentionFlashPrefillHd256NumBuf = 2;

    /// <summary>
    /// Opt-out gate: <c>DOTLLM_ATTN_FLASH_PREFILL_HD256=0</c> forces the attention_f32 prefill
    /// path. Read once; default ON (issue #962).
    /// </summary>
    public static readonly bool EnableAttentionFlashPrefillHd256 =
        Environment.GetEnvironmentVariable("DOTLLM_ATTN_FLASH_PREFILL_HD256") != "0";

    /// <summary>Dynamic shared memory the kernel needs for a GQA <paramref name="group"/>.</summary>
    public static int AttentionFlashPrefillHd256SmemBytes(int group)
        => (group * 16 * (256 + 8) + AttentionFlashPrefillHd256NumBuf * 2 * AttentionFlashPrefillHd256KvTile * (256 + 8)) * 2;

    /// <summary>
    /// Pure shape check for <see cref="LaunchAttentionFlashPrefillHd256"/>: head_dim 256, real GQA
    /// (numKvHeads &lt; numHeads, evenly divisible), group &lt;= 8 and the shared-memory footprint fits
    /// the opt-in cap. Does not check whether the kernel is loaded.
    /// </summary>
    public static bool IsAttentionFlashPrefillHd256Shape(int numHeads, int numKvHeads, int headDim)
    {
        if (headDim != 256 || numKvHeads <= 0 || numKvHeads >= numHeads || numHeads % numKvHeads != 0) return false;
        int group = numHeads / numKvHeads;
        return group <= 8 && AttentionFlashPrefillHd256SmemBytes(group) <= AttentionFlashPrefillHd256MaxSmemBytes;
    }

    /// <summary>
    /// Flash-style tensor-core causal prefill attention (issue #962). <paramref name="q"/> is F16
    /// <c>[seqQ, numHeads*256]</c>, <paramref name="k"/>/<paramref name="v"/> are the F16 KV history
    /// <c>[seqKv, numKvHeads*256]</c>, <paramref name="output"/> is F32 <c>[seqQ, numHeads*256]</c> --
    /// the same output contract as <see cref="LaunchAttentionF32"/>. Query row i attends keys
    /// <c>0..positionOffset+i</c>. <paramref name="scale"/> 0 means <c>1/sqrt(256)</c>.
    /// </summary>
    public void LaunchAttentionFlashPrefillHd256(nint q, nint k, nint v, nint output,
        int seqQ, int seqKv, int numHeads, int numKvHeads, int positionOffset, nint stream,
        float scale = 0f)
    {
        if (_attentionFlashPrefillHd256Func == 0)
            throw new InvalidOperationException("attention_flash_mma_prefill_hd256 kernel is not loaded.");
        LaunchAttentionFlashPrefillHd256Core(_attentionFlashPrefillHd256Func, q, k, v, output,
            seqQ, seqKv, numHeads, numKvHeads, positionOffset, stream, scale);
    }

    /// <summary>
    /// True when the quantized-KV flash prefill kernel (issue #1094,
    /// <c>attention_flash_mma_prefill_hd256_kvq.ptx</c>) for this K/V format pair is loaded.
    /// Supported pairs: every combination of <see cref="KvCacheDType.Q8_0"/> and <see cref="KvCacheDType.Q4_0"/>.
    /// </summary>
    /// <param name="k">K cache element format.</param>
    /// <param name="v">V cache element format.</param>
    /// <returns><see langword="true"/> when <see cref="LaunchAttentionFlashPrefillHd256Kvq"/> can run this pair.</returns>
    public bool HasAttentionFlashPrefillHd256Kvq(KvCacheDType k, KvCacheDType v)
    {
        int i = KvqIndex(k, v);
        return i >= 0 && _attentionFlashPrefillHd256KvqFuncs[i] != 0;
    }

    /// <summary>
    /// <see cref="LaunchAttentionFlashPrefillHd256"/> reading the KV history straight from KV-format
    /// Q8_0 / Q4_0 blocks (issue #1094): each K/V tile is dequantized into the kernel's shared
    /// memory as it is loaded, so no full-history F16 scratch is needed. Same grid, block, shared
    /// memory and output contract as the F16 kernel; bit-identical to
    /// <see cref="LaunchKvDequantToF16"/> into scratch followed by the F16 kernel.
    /// </summary>
    /// <param name="q">F16 queries <c>[seqQ, numHeads*256]</c>.</param>
    /// <param name="k">Raw K blocks, logical layout <c>[seqKv, numKvHeads*256]</c> in <paramref name="kDtype"/>.</param>
    /// <param name="v">Raw V blocks, logical layout <c>[seqKv, numKvHeads*256]</c> in <paramref name="vDtype"/>.</param>
    /// <param name="kDtype">K block format (Q8_0 or Q4_0).</param>
    /// <param name="vDtype">V block format (Q8_0 or Q4_0).</param>
    /// <param name="output">F32 output <c>[seqQ, numHeads*256]</c>.</param>
    /// <param name="seqQ">Query rows.</param>
    /// <param name="seqKv">KV rows (history including the query rows).</param>
    /// <param name="numHeads">Query heads.</param>
    /// <param name="numKvHeads">KV heads.</param>
    /// <param name="positionOffset">Absolute position of query row 0.</param>
    /// <param name="stream">CUDA stream.</param>
    /// <param name="scale">Softmax scale; 0 means <c>1/sqrt(256)</c>.</param>
    /// <exception cref="InvalidOperationException">The kernel for this K/V pair is not loaded.</exception>
    /// <exception cref="ArgumentException"><paramref name="k"/> or <paramref name="v"/> is not 16-byte aligned.</exception>
    public void LaunchAttentionFlashPrefillHd256Kvq(nint q, nint k, nint v, KvCacheDType kDtype, KvCacheDType vDtype,
        nint output, int seqQ, int seqKv, int numHeads, int numKvHeads, int positionOffset, nint stream,
        float scale = 0f)
    {
        int idx = KvqIndex(kDtype, vDtype);
        if (idx < 0 || _attentionFlashPrefillHd256KvqFuncs[idx] == 0)
            throw new InvalidOperationException(
                $"attention_flash_mma_prefill_hd256_kvq kernel for {kDtype}/{vDtype} is not loaded.");
        // The kernel cp.async-copies whole raw KV rows (272 / 144 B, multiples of 16) in 16-byte chunks.
        if (((k | v) & 15) != 0)
            throw new ArgumentException("Quantized K/V base pointers must be 16-byte aligned.");
        LaunchAttentionFlashPrefillHd256Core(_attentionFlashPrefillHd256KvqFuncs[idx], q, k, v, output,
            seqQ, seqKv, numHeads, numKvHeads, positionOffset, stream, scale);
    }

    // Shared launch for the F16 and quantized-KV flash prefill entries: identical argument list,
    // grid (q tiles x KV heads), block (one warp per GQA query head) and dynamic shared memory.
    private static void LaunchAttentionFlashPrefillHd256Core(nint func, nint q, nint k, nint v, nint output,
        int seqQ, int seqKv, int numHeads, int numKvHeads, int positionOffset, nint stream, float scale)
    {
        DotLLM.Core.Attention.AttentionSpanInvariant.AssertTight(seqKv, positionOffset, seqQ, "CUDA");

        int group = numHeads / numKvHeads;
        nint qArg = q, kArg = k, vArg = v, oArg = output;
        int sqArg = seqQ, skvArg = seqKv, nhArg = numHeads, nkvArg = numKvHeads, poArg = positionOffset;
        float scArg = scale > 0f ? scale : 1f / MathF.Sqrt(256f);

        void** args = stackalloc void*[] { &qArg, &kArg, &vArg, &oArg, &sqArg, &skvArg, &nhArg, &nkvArg, &poArg, &scArg };
        uint gridX = (uint)((seqQ + 15) / 16);
        CudaDriverApi.cuLaunchKernel(func,
                gridX, (uint)numKvHeads, 1, (uint)(group * 32), 1, 1,
                (uint)AttentionFlashPrefillHd256SmemBytes(group), stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// True when the hand-fused mma.sync flash-attention prefill kernel is loaded
    /// (attention_flash_mma.ptx present). Prototype path, Llama-3.2-1B head shape only.
    /// </summary>
    public bool HasAttentionFlashMma => _attentionFlashMmaFunc != 0;

    /// <summary>
    /// True when the causal-softmax kernel for the cuBLAS tensor-core prefill-attention
    /// path is loaded (attention_softmax_causal.ptx present). When false, callers must
    /// keep the fused <c>attention_f16</c> path.
    /// </summary>
    public bool HasAttentionSoftmaxCausal => _attentionSoftmaxCausalFunc != 0;

    /// <summary>
    /// True when the coalesced (one-thread-per-row) causal-softmax kernel is loaded.
    /// This is the preferred variant — its global reads are coalesced, unlike the
    /// one-block-per-row sibling whose strided reads cap throughput.
    /// </summary>
    public bool HasAttentionSoftmaxCausalCoalesced => _attentionSoftmaxCausalCoalescedFunc != 0;

    /// <summary>
    /// True when the FP32-scores causal-softmax kernel is loaded (reads FP32 QK scores,
    /// writes FP16 probs). The G3 prefill path uses this to hold end-to-end logit parity
    /// at the 5e-3 bar — the all-FP16 variant loses too much precision rounding the
    /// pre-softmax scores at realistic activation magnitudes.
    /// </summary>
    public bool HasAttentionSoftmaxCausalCoalescedF32In => _attentionSoftmaxCausalCoalescedF32InFunc != 0;

    /// <summary>True when the offset causal softmax (<c>attention_softmax_causal_offset_f32in_f16out</c>, #1594) is loaded.</summary>
    public bool HasAttentionSoftmaxCausalOffsetF32In => _attentionSoftmaxCausalOffsetF32InFunc != 0;

    /// <summary>True when the MLA Phase A attention kernel is available on this kernel module.</summary>
    public bool HasMlaAttentionKernel => _attentionMlaF32Func != 0;

    /// <summary>True when all MLA forward-path helper kernels (split, RoPE, RMSNorm) are available.</summary>
    public bool HasMlaHelpers =>
        _mlaSplitKvBF32Func != 0 && _mlaRopeQpeF32Func != 0
        && _mlaRopeKpeF32Func != 0 && _mlaRmsNormF32Func != 0;

    #region MLA FP16
    /// <summary>True when the MLA Phase A attention kernel (FP16 sibling) is available on this kernel module.</summary>
    public bool HasMlaAttentionKernelF16 => _attentionMlaF16Func != 0;

    /// <summary>True when all FP16 MLA forward-path helper kernels (split, RoPE, RMSNorm) are available.</summary>
    public bool HasMlaHelpersF16 =>
        _mlaSplitKvBF16Func != 0 && _mlaRopeQpeF16Func != 0
        && _mlaRopeKpeF16Func != 0 && _mlaRmsNormF16Func != 0;
    #endregion

    /// <summary>True when the MLA Phase B (absorbed attention + helpers) PTX is available.</summary>
    public bool HasMlaPhaseB =>
        _attentionMlaLatentF32Func != 0
        && _mlaQAbsorbUkF32Func != 0 && _mlaVExpandUvF32Func != 0;

    /// <summary>
    /// True when all MoE FFN helper kernels (softmax-topk, renorm, zero, axpy
    /// variants, sigmoid logit, token gather) are available. Required by
    /// <see cref="CudaMoeFfn.Forward"/>.
    /// </summary>
    public bool HasMoeKernels =>
        _moeSoftmaxTopkF32Func != 0 && _moeRenormTopkF32Func != 0
        && _moeZeroF32Func != 0 && _moeAxpyScaledRowF32Func != 0
        && _moeAxpyUnweightedF32Func != 0 && _moeAxpyScaledPerTokenF32Func != 0
        && _moeSigmoidLogitF32Func != 0 && _moeGatherTokenRowsF32Func != 0;

    /// <summary>
    /// True when the additive router-bias kernel (<see cref="LaunchMoeGateBiasAddF32"/>,
    /// issue #246) is available. Required only when the MoE layer's router carries a
    /// non-null <c>gate.bias</c> (identity-MoTE / Qwen3 aux-loss-free routing); harmless
    /// (unused) otherwise.
    /// </summary>
    public bool HasMoeGateBiasAdd => _moeGateBiasAddF32Func != 0;

    /// <summary>
    /// True when the gpt-oss OAI-clamped-SwiGLU activation kernel (issue #348,
    /// <see cref="LaunchSwiGLUOaiF32"/>) is loaded. Optional — a stale PTX build
    /// without this symbol still loads; <see cref="CudaMoeFfn.Forward"/> throws
    /// a descriptive error only if a model actually needs it
    /// (<c>CudaMoeLayerWeights.UseSwiGluOai == true</c>).
    /// </summary>
    public bool HasSwiGluOai => _swigluOaiF32Func != 0;

    /// <summary>
    /// True when all kernels needed by <see cref="CudaMoeFfn"/>'s BitNet-ternary (I2_S)
    /// MoE forward path (issue #246) are available: the shared MoE orchestration kernels
    /// (<see cref="HasMoeKernels"/>), the F32 I2_S GEMV, the relu²·GLU activation, and F32
    /// RMSNorm (per-expert FFN Sub-LN). The additive router-bias kernel is checked
    /// separately via <see cref="HasMoeGateBiasAdd"/> — only required when the layer's
    /// router actually carries a bias.
    /// </summary>
    public bool HasBitNetMoeKernels =>
        HasMoeKernels && _i2sGemvF32InFunc != 0 && _relu2GluF32Func != 0 && _rmsnormF32Func != 0;

    /// <summary>
    /// True when the batched I2_S GEMM kernel (<see cref="LaunchI2_SGemmF32In"/>, issue #250) is
    /// available. Lets <see cref="CudaMoeFfn.ForwardBitNetI2S"/>'s prefill path (seqLen&gt;1, multiple
    /// tokens routed to the same expert) decode each expert's gate/up/down weight row ONCE and reuse
    /// it across all routed tokens, instead of the original per-row-GEMV-call loop (issue #246 scope
    /// note) that re-decoded the weight matrix once per token. Independent of
    /// <see cref="HasBitNetMoeKernels"/> so a stale PTX (not yet recompiled) still runs correctly via
    /// the per-row-loop fallback — this is a pure prefill-throughput optimization, never a correctness
    /// requirement.
    /// </summary>
    public bool HasI2SBatchedGemm => _i2sGemmF32InFunc != 0;

    /// <summary>
    /// True when all Qwen3MoeHybrid recurrence-path FP32 kernels (causal conv1d,
    /// per-token GDN scan step, per-head L2 normalize) are available. Required
    /// by the CUDA Qwen3MoeHybrid forward path.
    /// </summary>
    public bool HasGdnKernels =>
        _conv1dCausalF32Func != 0 && _gdnScanStepF32Func != 0 && _l2NormHeadsF32Func != 0;

    /// <summary>
    /// True when the Mamba-3 canonical data-RoPE kernel (issue #346,
    /// <see cref="LaunchMamba3DataRopeF32"/>) is loaded. Optional — a stale PTX build
    /// without this symbol still loads; the Mamba-3 model forward path (not yet wired,
    /// issue #346 follow-up task) throws a descriptive error only when it actually
    /// needs this kernel.
    /// </summary>
    public bool HasMamba3DataRope => _mamba3DataRopeF32Func != 0;

    /// <summary>
    /// True when the Mamba-3 streaming-decode chunk-boundary kernel (issue #346,
    /// <see cref="LaunchMamba3ChunkBoundaryF32"/>) is loaded.
    /// </summary>
    public bool HasMamba3ChunkBoundary => _mamba3ChunkBoundaryF32Func != 0;

    /// <summary>
    /// True when the Mamba-3 canonical SISO SSD scan kernel (issue #346,
    /// <see cref="LaunchMamba3SsdScanSisoF32"/>) is loaded.
    /// </summary>
    public bool HasMamba3SsdScanSiso => _mamba3SsdScanSisoF32Func != 0;

    /// <summary>
    /// True when the Mamba-3 canonical MIMO SSD scan kernel (issue #346,
    /// <see cref="LaunchMamba3SsdScanMimoF32"/>) is loaded.
    /// </summary>
    public bool HasMamba3SsdScanMimo => _mamba3SsdScanMimoF32Func != 0;

    /// <summary>
    /// True when the fused GDN decay kernel (softplus + exp) is available on the
    /// loaded gated_delta_net_scan.ptx module. When false, callers must use the
    /// host-side fallback that D2Hs / H2Ds alpha.
    /// </summary>
    public bool HasGdnDecayF32 => _gdnDecayF32Func != 0;

    /// <summary>
    /// True when all three FP32 pointwise activations (sigmoid, silu, sigmoid_mul)
    /// are loaded from elementwise_f32.ptx. When false, the Qwen3MoeHybrid forward
    /// path must keep its host-side fallbacks.
    /// </summary>
    public bool HasElementwiseF32 =>
        _sigmoidF32Func != 0 && _siluF32Func != 0 && _sigmoidMulF32Func != 0;

    /// <summary>True when muse_glimmer.ptx (the F16 gated-attention output gate, #2411) is loaded.</summary>
    public bool HasMuseGlimmerKernels => _sigmoidGateMulF16Func != 0;

    /// <summary>
    /// Muse Glimmer gated attention (#2411): <c>a[i] = a[i] * sigmoid(g[i])</c> in place over <paramref name="n"/> F16 elements
    /// (<paramref name="a"/> the attention output, <paramref name="g"/> the <c>attn_gate</c> projection of the normed block input).
    /// </summary>
    public void LaunchSigmoidGateMulF16(nint a, nint g, int n, nint stream)
    {
        if (n <= 0) return;
        nint aArg = a, gArg = g;
        int nArg = n;
        void** args = stackalloc void*[] {&aArg, &gArg, &nArg};
        CudaDriverApi.cuLaunchKernel(_sigmoidGateMulF16Func,
                (uint)((n + 255) / 256), 1, 1, 256, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// True when the gather-kernel de-interleave replacements for the hybrid-model decode
    /// host loops (Q+Gate split, GDN Q/K/V split) are loaded. When false, callers must fall
    /// back to the per-head/per-token <c>cuMemcpyDtoDAsync</c> loop.
    /// </summary>
    public bool HasDeinterleaveF32 =>
        _deinterleaveQGateF32Func != 0 && _deinterleaveGdnQkvF32Func != 0;

    /// <summary>True when the Phase-B Q2_K grouped-GEMV kernel is loaded (PTX present).</summary>
    /// <remarks>Set <see cref="DisableMoeGroupedGemv"/> to force the per-expert
    /// fallback for A/B comparison.</remarks>
    public bool HasMoeGroupedGemvQ2K =>
        _moeGroupedGemvQ2_KFunc != 0 && !DisableMoeGroupedGemv;

    /// <summary>True when the Phase-B Q4_K grouped-GEMV kernel is loaded (PTX present).</summary>
    /// <remarks>Set <see cref="DisableMoeGroupedGemv"/> to force the per-expert
    /// fallback for A/B comparison.</remarks>
    public bool HasMoeGroupedGemvQ4K =>
        _moeGroupedGemvQ4_KFunc != 0 && !DisableMoeGroupedGemv;

    /// <summary>True when the Phase-B Q5_K grouped-GEMV kernel is loaded (PTX present).</summary>
    public bool HasMoeGroupedGemvQ5K =>
        _moeGroupedGemvQ5_KFunc != 0 && !DisableMoeGroupedGemv;

    /// <summary>True when the Phase-B Q6_K grouped-GEMV kernel is loaded (PTX present).</summary>
    public bool HasMoeGroupedGemvQ6K =>
        _moeGroupedGemvQ6_KFunc != 0 && !DisableMoeGroupedGemv;

    /// <summary>True when the Phase-B Q8_0 grouped-GEMV kernel is loaded (PTX present).</summary>
    public bool HasMoeGroupedGemvQ8_0 =>
        _moeGroupedGemvQ8_0Func != 0 && !DisableMoeGroupedGemv;

    /// <summary>True when the MoE grouped IQ4_NL GEMV kernel is loaded and enabled.</summary>
    public bool HasMoeGroupedGemvIQ4_NL =>
        _moeGroupedGemvIQ4_NLFunc != 0 && !DisableMoeGroupedGemv;

    /// <summary>True when the MoE grouped IQ4_XS GEMV kernel is loaded and enabled.</summary>
    public bool HasMoeGroupedGemvIQ4_XS =>
        _moeGroupedGemvIQ4_XSFunc != 0 && !DisableMoeGroupedGemv;

    /// <summary>Disable the Phase-B grouped-GEMV path. Forces the per-expert
    /// <see cref="LaunchQuantizedGemv"/> fallback in <see cref="CudaMoeFfn"/>.</summary>
    public static bool DisableMoeGroupedGemv { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MOE_GROUPED_GEMV") == "1";

    /// <summary>Force direct GEMV path, disabling MMQ and MMVQ-Large variants.
    /// Useful for diagnostics to isolate dequant vs advanced GEMV kernels.
    /// Set environment variable DOTLLM_FORCE_DIRECT_GEMV=1 to enable.</summary>
    public static bool ForceDirectGemv { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_FORCE_DIRECT_GEMV") == "1";

    /// <summary>Force dequant-then-cuBLAS fallback instead of quantized GEMV.</summary>
    public static bool DisableQuantizedGemv { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_QUANTIZED_GEMV") == "1";

    /// <summary>
    /// Opt-in gate for persistently expanding a quant type CUDA has no native kernel for into
    /// a larger resident format (FP16/F32) kept for the model's entire lifetime. Default
    /// disabled: a checkpoint that can't actually be run in its compact form on this backend
    /// fails loudly at load time (see <see cref="EnsureQuantExpansionAllowed"/>) instead of
    /// silently ballooning VRAM and running a de-facto bigger, slower model than the one that
    /// was loaded. Set <c>DOTLLM_CUDA_ALLOW_QUANT_EXPANSION=1</c> to restore the old
    /// silent-fallback behavior.
    /// </summary>
    public static bool AllowQuantExpansion { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_CUDA_ALLOW_QUANT_EXPANSION") == "1";

    /// <summary>
    /// Call at every site that is about to fall back to a full, model-lifetime-resident
    /// dequant of <paramref name="qt"/> for <paramref name="tensorLabel"/> because no native
    /// CUDA kernel exists for it. Throws unless <see cref="AllowQuantExpansion"/> is set — see
    /// its remarks for why this defaults to a hard failure rather than a silent fallback.
    /// Not for the transient per-call scratch-buffer dequant used during prefill by types that
    /// DO have a native decode kernel — that path doesn't change the model's resident memory
    /// footprint and is not gated.
    /// </summary>
    /// <param name="qt">The quantization type with no native CUDA kernel.</param>
    /// <param name="tensorLabel">Human-readable tensor/layer identity for the error message.</param>
    /// <param name="compactBytes">Size of the tensor in its native on-disk quant format.</param>
    /// <param name="expandedBytes">Size of the tensor once expanded to the resident fallback format.</param>
    public static void EnsureQuantExpansionAllowed(
        QuantizationType qt, string tensorLabel, long compactBytes, long expandedBytes)
    {
        if (AllowQuantExpansion) return;
        throw new InvalidOperationException(
            $"CUDA has no native kernel for quantization type {qt} on '{tensorLabel}'. Running "
            + $"this model on CUDA as-is would silently expand this tensor from "
            + $"{FormatBytes(compactBytes)} (native quant, what you loaded) to "
            + $"{FormatBytes(expandedBytes)} (dequantized, resident for the model's whole "
            + "lifetime) — you would not be running the model you loaded, but a de-facto "
            + "larger, slower version of it, and every other tensor of this type in the model "
            + "would silently expand the same way. Set DOTLLM_CUDA_ALLOW_QUANT_EXPANSION=1 if "
            + "you explicitly want this fallback, or use a checkpoint requantized to a "
            + "CUDA-native type (F16, F32, BF16, Q8_0, Q2_K, Q4_K, Q5_0, Q5_K, Q6_K, IQ4_NL, "
            + "IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, I2_S, or PQ2_0).");
    }

    private static string FormatBytes(long bytes) => bytes >= (1L << 30)
        ? $"{bytes / (double)(1L << 30):F2} GiB"
        : $"{bytes / (double)(1L << 20):F1} MiB";

    /// <summary>MMVQ-large block size (threads). MUST equal the compiled <c>MMVQ_LARGE_THREADS</c> in
    /// quantized_gemv_mmq.cu. Tunable via <c>DOTLLM_CUDA_MMVQ_THREADS</c> (32–256, multiple of 32; default
    /// 128) to sweep occupancy for the decode GEMV — for small-k models (k≤~3072) the default leaves most
    /// threads idle in the dp4a stage. When overriding, recompile the kernel with the matching #define.</summary>
    public static uint MmvqLargeThreads { get; set; } = ParseMmvqLargeThreads();

    private static uint ParseMmvqLargeThreads()
    {
        if (uint.TryParse(Environment.GetEnvironmentVariable("DOTLLM_CUDA_MMVQ_THREADS"), out uint t)
            && t >= 32 && t <= 256 && (t % 32) == 0)
            return t;
        return 128;
    }

    /// <summary>Opt-in: route Q4_K decode GEMV (k ≥ <see cref="MmvqLargeKThreshold"/>) through the
    /// experimental coalesced MMVQ kernel (warp-per-superblock, coalesced 128-byte qs loads) instead of
    /// the default MMVQ-large. On-the-fly only (ignores preq scratch). Set <c>DOTLLM_CUDA_MMVQ_COALESCED=1</c>.</summary>
    public static bool MmvqCoalesced { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_CUDA_MMVQ_COALESCED") == "1";

    /// <summary>Opt-in: route Q4_K decode GEMV (k ≥ <see cref="MmvqLargeKThreshold"/>) through the
    /// llama.cpp-faithful coalesced+accumulate-once MMVQ kernel (<c>quantized_gemv_q4_k_mmvq_llamacpp</c>)
    /// instead of the default MMVQ-large. Unlike <see cref="MmvqCoalesced"/> (#363, warp-per-superblock
    /// with a per-iteration 8-wide reduction — bit-exact but 3x SLOWER on Kaggle T4), this kernel keeps
    /// the coalesced 128-byte qs read per super-block but defers ALL cross-lane combination to a single
    /// end-of-row reduction, matching MMVQ-large's accumulate-once property. On-the-fly only (ignores
    /// preq scratch). Set <c>DOTLLM_CUDA_MMVQ_LLAMACPP=1</c>.</summary>
    public static bool MmvqLlamaCpp { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_CUDA_MMVQ_LLAMACPP") == "1";

    /// <summary>Disable decode-time packed QKV upload/dispatch for diagnostics.</summary>
    public static bool DisablePackedQkv { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_PACKED_QKV") == "1";

    /// <summary>Disable decode-time packed Gate/Up upload/dispatch for diagnostics.</summary>
    public static bool DisablePackedGateUp { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_PACKED_GATEUP") == "1";

    /// <summary>True when a grouped-GEMV kernel is available for the given quant type.</summary>
    public bool HasMoeGroupedGemv(QuantizationType qt) => qt switch
    {
        QuantizationType.Q2_K => HasMoeGroupedGemvQ2K,
        QuantizationType.Q4_K => HasMoeGroupedGemvQ4K,
        QuantizationType.Q5_K => HasMoeGroupedGemvQ5K,
        QuantizationType.Q6_K => HasMoeGroupedGemvQ6K,
        QuantizationType.Q8_0 => HasMoeGroupedGemvQ8_0,
        QuantizationType.IQ4_NL => HasMoeGroupedGemvIQ4_NL,
        QuantizationType.IQ4_XS => HasMoeGroupedGemvIQ4_XS,
        QuantizationType.Q4_1 => !DisableQuantizedGemv && _moeGroupedGemvQ4_1Func != 0,
        _ => false,
    };

    /// <summary>
    /// K alignment <see cref="LaunchMoeGroupedGemv"/> requires for <paramref name="qt"/>: 32 for Q4_1 (whose kernel
    /// walks 32-element blocks), 256 for every other grouped type (the shared K-quant gate).
    /// </summary>
    /// <param name="qt">Expert weight quantization type.</param>
    /// <returns>The required divisor of K.</returns>
    public static int MoeGroupedGemvKAlignment(QuantizationType qt) => qt == QuantizationType.Q4_1 ? 32 : 256;

    /// <summary>
    /// Opt a kernel into >48 KB dynamic shared memory (up to the device's optin cap).
    /// Silently skipped when func == 0 (kernel not loaded — TryGetFunction returned 0).
    /// Errors are non-fatal; the kernel will still launch as long as the launch's
    /// requested sharedMemBytes stays within the static 48 KB default.
    /// </summary>
    private static void SetMaxDynamicSharedBytes(nint func, int bytes)
    {
        if (func == 0) return;
        // Best effort — if the driver rejects the attribute (older driver, kernel
        // already too large for occupancy=1), we silently fall back to the default.
        // Launches that need more than the default will fail with a clear CUDA error.
        CudaDriverApi.cuFuncSetAttribute(func,
            CudaDriverApi.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes);
    }

    /// <summary>RMS normalization. One block per row.</summary>
    public void LaunchRmsNorm(nint input, nint weight, nint output,
                               int hiddenSize, float eps, int rows, nint stream)
    {
        nint inputArg = input, weightArg = weight, outputArg = output;
        int nArg = hiddenSize;
        float epsArg = eps;

        void** args = stackalloc void*[] {&inputArg, &weightArg, &outputArg, &nArg, &epsArg};
        CudaDriverApi.cuLaunchKernel(_rmsnormFunc,
                (uint)rows, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Fused residual-add + RMS normalization. Avoids FP16 truncation at residual junction.</summary>
    /// <remarks>
    /// Allocates dynamic shared memory: <c>(hiddenSize + 32) * sizeof(float)</c> per block.
    /// hiddenSize rounded up to even is the FP32 sum cache; the trailing 32 floats are warp-reduce scratch (also stores rms_inv).
    /// For hidden=576 (SmolLM-135M), this is 2432 bytes — well within the SM86 default 48 KB budget.
    /// The sum is <c>residual * residualScale + x * xScale</c>: both are 1 except on a power-of-two scaled residual stream (#1191).
    /// </remarks>
    public void LaunchFusedAddRmsNorm(nint residual, nint x, nint weight, nint output,
                                        int hiddenSize, float eps, int rows, nint stream,
                                        float residualScale = 1f, float xScale = 1f)
    {
        nint resArg = residual, xArg = x, wArg = weight, outArg = output;
        int nArg = hiddenSize;
        float epsArg = eps, rScaleArg = residualScale, xScaleArg = xScale;

        void** args = stackalloc void*[] {&resArg, &xArg, &wArg, &outArg, &nArg, &epsArg, &rScaleArg, &xScaleArg};
        // Shared memory: n floats (sum cache, padded to even) + 32 floats (warp scratch)
        uint sharedBytes = (uint)((((hiddenSize + 1) & ~1) + 32) * sizeof(float));
        CudaDriverApi.cuLaunchKernel(_fusedAddRmsNormFunc,
                (uint)rows, 1, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Full FP32 RMS normalization: FP32 input, FP32 weight, FP32 output.</summary>
    public void LaunchRmsNormF32(nint input, nint weight, nint output,
                                   int hiddenSize, float eps, int rows, nint stream)
    {
        nint inputArg = input, weightArg = weight, outputArg = output;
        int nArg = hiddenSize;
        float epsArg = eps;

        void** args = stackalloc void*[] {&inputArg, &weightArg, &outputArg, &nArg, &epsArg};
        CudaDriverApi.cuLaunchKernel(_rmsnormF32Func,
                (uint)rows, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// True when the fused copy+RMSNorm kernel (<see cref="LaunchCopyRmsNormF32"/>) is loaded.
    /// When false, callers fall back to a separate D2D copy + <see cref="LaunchRmsNormF32"/> pair.
    /// </summary>
    public bool HasCopyRmsNormF32 => _copyRmsNormF32Func != 0;

    /// <summary>
    /// Fused "copy <paramref name="input"/> to <paramref name="residualOut"/>, then RMSNorm it
    /// into <paramref name="output"/>" — replaces the decode-time pattern of a separate
    /// <c>cuMemcpyDtoDAsync</c> (save the pre-norm value for a later residual add) immediately
    /// followed by <see cref="LaunchRmsNormF32"/> on the same input, halving the launch count for
    /// that pair. Numerics are byte-for-byte identical to <see cref="LaunchRmsNormF32"/> — only
    /// the fused residual store is new. <paramref name="input"/>, <paramref name="residualOut"/>,
    /// and <paramref name="output"/> must be three distinct buffers (no in-place aliasing).
    /// </summary>
    public void LaunchCopyRmsNormF32(nint input, nint residualOut, nint weight, nint output,
                                       int hiddenSize, float eps, int rows, nint stream)
    {
        nint inputArg = input, residualArg = residualOut, weightArg = weight, outputArg = output;
        int nArg = hiddenSize;
        float epsArg = eps;

        void** args = stackalloc void*[] {&inputArg, &residualArg, &weightArg, &outputArg, &nArg, &epsArg};
        CudaDriverApi.cuLaunchKernel(_copyRmsNormF32Func,
                (uint)rows, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when the fused F16-factor LoRA delta kernels (<see cref="LaunchLoraDeltaF16"/>) are loaded.</summary>
    public bool HasLoraDeltaF16 => _loraBReduceF16Func != 0 && _loraAApplyF16Func != 0;

    /// <summary>Token rows served by one block of the LoRA delta kernels (must match <c>ROWS</c> in lora_delta_f16.cu).</summary>
    private const int LoraRowsPerBlock = 4;

    /// <summary>
    /// Fused low-rank LoRA delta (#2110): <c>y[t,:] += scale * A (B x[t,:])</c> with F16 factors <paramref name="bF16"/> <c>[rank, inDim]</c> and
    /// <paramref name="aF16"/> <c>[outDim, rank]</c> widened in registers, F32 accumulation, F32 <paramref name="x"/>/<paramref name="y"/>. Two stream-ordered
    /// launches through <paramref name="tmpF32"/> <c>[rows, rank]</c> (F32, or BF16 when <paramref name="tmpBf16"/>); no allocation, no host sync (graph-capturable). Any rank. <paramref name="rankA"/> is
    /// defaults to the rank (it differs only in a test mutant).
    /// </summary>
    public void LaunchLoraDeltaF16(nint x, nint bF16, nint aF16, nint tmpF32, nint y, int rows, int inDim, int outDim, int rank, float scale, nint stream,
        int rankA = -1, bool tmpBf16 = false, bool truncateTmpMutant = false)
    {
        if (rankA < 0) rankA = rank;
        uint rowTiles = (uint)((rows + LoraRowsPerBlock - 1) / LoraRowsPerBlock);
        nint xArg = x, bArg = bF16, tmpArg = tmpF32;
        int inArg = inDim, rankArg = rank, rowsArg = rows, bf = tmpBf16 ? (truncateTmpMutant ? 2 : 1) : 0;
        void** a1 = stackalloc void*[] { &xArg, &bArg, &tmpArg, &inArg, &rankArg, &rowsArg, &bf };
        CudaDriverApi.cuLaunchKernel(_loraBReduceF16Func, (uint)rank, rowTiles, 1, 128, 1, 1, 0, stream, (nint)a1, 0).ThrowOnError();

        nint t2 = tmpF32, aArg = aF16, yArg = y;
        int outArg = outDim, rankArgA = rankA; float scaleArg = scale;
        void** a2 = stackalloc void*[] { &t2, &aArg, &yArg, &outArg, &rankArgA, &rowsArg, &scaleArg, &bf };
        CudaDriverApi.cuLaunchKernel(_loraAApplyF16Func, (uint)((outDim + 127) / 128), rowTiles, 1, 128, 1, 1, 0, stream, (nint)a2, 0).ThrowOnError();
    }

    /// <summary>True when the q8_0-tmp LoRA delta kernels (<see cref="LaunchLoraDeltaQ8"/>, lora_delta_f16_q8.ptx) are loaded.</summary>
    public bool HasLoraDeltaQ8 => _loraBReduceQ8Func != 0 && _loraAApplyQ8Func != 0;

    /// <summary>Bytes of the q8_0 stage-1 tmp for <paramref name="rows"/> rows of <paramref name="rank"/>: F16 scales <c>[rows, ceil(rank/32)]</c>, then (16-byte aligned) int8 quants <c>[rows, rank]</c>.</summary>
    public static long LoraQ8TmpBytes(long rows, int rank)
    {
        long nb = (rank + 31) / 32;
        return ((rows * nb * 2 + 15) & ~15L) + rows * rank;
    }

    /// <summary>
    /// <see cref="LaunchLoraDeltaF16"/> with a q8_0 stage-1 tmp (#2228): int8 quants plus one F16 scale per 32 ranks (layout in lora_delta_f16_q8.cu, size <see cref="LoraQ8TmpBytes"/>),
    /// written by stage 1 and widened in registers by stage 2 (no F32 / BF16 copy of the tmp). <paramref name="mutant"/> is a test seam (1 = scale stored as 1, 2 = truncate instead of round).
    /// </summary>
    public void LaunchLoraDeltaQ8(nint x, nint bF16, nint aF16, nint tmpQ8, nint y, int rows, int inDim, int outDim, int rank, float scale, nint stream, int mutant = 0)
    {
        uint rowTiles = (uint)((rows + LoraRowsPerBlock - 1) / LoraRowsPerBlock);
        nint xArg = x, bArg = bF16, tmpArg = tmpQ8;
        int inArg = inDim, rankArg = rank, rowsArg = rows, mut = mutant;
        void** a1 = stackalloc void*[] { &xArg, &bArg, &tmpArg, &inArg, &rankArg, &rowsArg, &mut };
        CudaDriverApi.cuLaunchKernel(_loraBReduceQ8Func, (uint)((rank + 31) / 32), rowTiles, 1, 128, 1, 1, 0, stream, (nint)a1, 0).ThrowOnError();

        nint t2 = tmpQ8, aArg = aF16, yArg = y;
        int outArg = outDim; float scaleArg = scale;
        void** a2 = stackalloc void*[] { &t2, &aArg, &yArg, &outArg, &rankArg, &rowsArg, &scaleArg };
        CudaDriverApi.cuLaunchKernel(_loraAApplyQ8Func, (uint)((outDim + 127) / 128), rowTiles, 1, 128, 1, 1, 0, stream, (nint)a2, 0).ThrowOnError();
    }

    /// <summary>True when the F16-activation LoRA delta kernels (<see cref="LaunchLoraDeltaF16Act"/>, lora_delta_f16act.ptx) are loaded.</summary>
    public bool HasLoraDeltaF16Act => _loraBReduceF16ActFunc != 0 && _loraAApplyF16ActFunc != 0;

    /// <summary>Stage-1 tmp storage of <see cref="LaunchLoraDeltaF16Act"/>.</summary>
    public enum LoraTmpMode
    {
        /// <summary>F32 partials (4 bytes per element).</summary>
        F32 = 0,
        /// <summary>BF16 partials, round to nearest even (2 bytes per element).</summary>
        Bf16 = 1,
        /// <summary>Test mutant: BF16 by truncation.</summary>
        Bf16TruncateMutant = 2,
    }

    /// <summary>
    /// Fused low-rank LoRA delta over F16 activations (#2143): <c>y[t,:] = rn_f16(y[t,:] + scale * A (B x[t,:]))</c> with F16 <paramref name="xF16"/> <c>[rows, inDim]</c> and
    /// <paramref name="yF16"/> <c>[rows, outDim]</c> read and written in place (no F32 copy of either), factors <paramref name="b"/> <c>[rank, inDim]</c> and <paramref name="a"/>
    /// <c>[outDim, rank]</c> as F16 (or BF16 bits when <paramref name="factorsBf16"/>) widened in registers, F32 accumulation. Two stream-ordered launches through
    /// <paramref name="tmp"/> <c>[rows, rank]</c> (<c>rows * rank * 4</c> bytes as F32, <c>* 2</c> as BF16); no allocation, no host sync. Any rank. The kernels are built
    /// without FMA contraction and reduce in a fixed order, so the result is bit-identical to the scalar reference the tests carry.
    /// </summary>
    public void LaunchLoraDeltaF16Act(nint xF16, nint b, nint a, nint tmp, nint yF16, int rows, int inDim, int outDim, int rank, float scale, nint stream,
        LoraTmpMode tmpMode = LoraTmpMode.Bf16, bool factorsBf16 = false)
    {
        LaunchLoraDeltaF16ActReduce(xF16, b, tmp, rows, inDim, rank, stream, tmpMode, factorsBf16);
        LaunchLoraDeltaF16ActApply(tmp, a, yF16, rows, outDim, rank, scale, stream, tmpMode, factorsBf16);
    }

    /// <summary>Stage 1 of <see cref="LaunchLoraDeltaF16Act"/>: <c>tmp[t, r] = sum_k B[r, k] * x[t, k]</c>.</summary>
    public void LaunchLoraDeltaF16ActReduce(nint xF16, nint b, nint tmp, int rows, int inDim, int rank, nint stream, LoraTmpMode tmpMode = LoraTmpMode.Bf16, bool factorsBf16 = false)
    {
        uint rowTiles = (uint)((rows + LoraRowsPerBlock - 1) / LoraRowsPerBlock);
        nint xArg = xF16, bArg = b, tmpArg = tmp;
        int inArg = inDim, rankArg = rank, rowsArg = rows, tm = (int)tmpMode, fb = factorsBf16 ? 1 : 0;
        void** args = stackalloc void*[] { &xArg, &bArg, &tmpArg, &inArg, &rankArg, &rowsArg, &tm, &fb };
        CudaDriverApi.cuLaunchKernel(_loraBReduceF16ActFunc, (uint)rank, rowTiles, 1, 128, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Stage 2 of <see cref="LaunchLoraDeltaF16Act"/>: <c>y[t, m] = rn_f16(y[t, m] + scale * sum_r A[m, r] * tmp[t, r])</c>, in place on the F16 rows.</summary>
    public void LaunchLoraDeltaF16ActApply(nint tmp, nint a, nint yF16, int rows, int outDim, int rank, float scale, nint stream, LoraTmpMode tmpMode = LoraTmpMode.Bf16, bool factorsBf16 = false)
    {
        uint rowTiles = (uint)((rows + LoraRowsPerBlock - 1) / LoraRowsPerBlock);
        nint tmpArg = tmp, aArg = a, yArg = yF16;
        int outArg = outDim, rankArg = rank, rowsArg = rows, tm = (int)tmpMode, fb = factorsBf16 ? 1 : 0; float scaleArg = scale;
        void** args = stackalloc void*[] { &tmpArg, &aArg, &yArg, &outArg, &rankArg, &rowsArg, &scaleArg, &tm, &fb };
        CudaDriverApi.cuLaunchKernel(_loraAApplyF16ActFunc, (uint)((outDim + 127) / 128), rowTiles, 1, 128, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    private static long _moeRouterBf16Launches;
    /// <summary>Test seam (#2239): number of <see cref="LaunchMoeRouterBf16"/> launches in this process, to prove a host selected the BF16 router kernel without relying on its numerics differing from cuBLAS.</summary>
    internal static long MoeRouterBf16Launches => Interlocked.Read(ref _moeRouterBf16Launches);
    /// <summary>Test seam (#2239): forces the BF16 router kernel's mutant (1 = truncate mantissa, 2 = drop sign) on every launch that passes none; 0 in production.</summary>
    internal static int MoeRouterBf16MutantOverrideForTest;

    /// <summary>True when the BF16 router kernel (<c>moe_router_bf16_f32in</c> in moe_router_q8_0.ptx) is loaded.</summary>
    public bool HasMoeRouterBf16 => _moeRouterBf16Func != 0;

    /// <summary>
    /// #2239: <c>logits[t, e] = W_bf16[e, :] . x_f32[t, :]</c> for <paramref name="tokens"/> rows in one launch, BF16 weights read in place (2 bytes per element, widened in
    /// registers), F32 activations and accumulation. <paramref name="mutant"/> is a test seam: 1 = truncate each weight's mantissa, 2 = drop the sign; 0 in production.
    /// </summary>
    public void LaunchMoeRouterBf16(nint routerBf16, nint xF32, nint logitsF32, int experts, int hidden, int tokens, nint stream, int mutant = 0)
    {
        if (_moeRouterBf16Func == 0) throw new NotSupportedException("moe_router_bf16_f32in is missing from moe_router_q8_0.ptx (stale PTX directory); rebuild native/ptx or set DOTLLM_MOE_ROUTER=f32.");
        Interlocked.Increment(ref _moeRouterBf16Launches);
        nint wArg = routerBf16, xArg = xF32, yArg = logitsF32;
        int nArg = experts, kArg = hidden, mArg = mutant != 0 ? mutant : MoeRouterBf16MutantOverrideForTest;
        void** args = stackalloc void*[] { &wArg, &xArg, &yArg, &nArg, &kArg, &mArg };
        CudaDriverApi.cuLaunchKernel(_moeRouterBf16Func, (uint)experts, (uint)tokens, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when the Q8_0 router kernel (moe_router_q8_0.ptx) is loaded.</summary>
    public bool HasMoeRouterQ8 => _moeRouterQ8Func != 0;

    /// <summary>
    /// #2239: <c>logits[t, e] = W_q8_0[e, :] . x_f32[t, :]</c> for <paramref name="tokens"/> rows in one launch (<paramref name="experts"/> x <paramref name="tokens"/> blocks), F32 accumulate.
    /// A 1-token launch is bit-identical to <see cref="LaunchQuantizedGemvF32In"/>.
    /// </summary>
    public void LaunchMoeRouterQ8(nint routerQ8, nint xF32, nint logitsF32, int experts, int hidden, int tokens, nint stream)
    {
        if (_moeRouterQ8Func == 0) throw new NotSupportedException("moe_router_q8_0.ptx is missing from the PTX directory (stale build); rebuild native/ptx or leave DOTLLM_MOE_ROUTER unset (F32 router).");
        nint wArg = routerQ8, xArg = xF32, yArg = logitsF32;
        int nArg = experts, kArg = hidden;
        void** args = stackalloc void*[] { &wArg, &xArg, &yArg, &nArg, &kArg };
        CudaDriverApi.cuLaunchKernel(_moeRouterQ8Func, (uint)experts, (uint)tokens, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Quantized GEMV with FP32 input: y_f32[n] = W_q8_0[n,k] @ x_f32[k].</summary>
    public void LaunchQuantizedGemvF32In(nint quantWeight, nint xF32, nint yF32,
                                            int n, int k, nint stream)
    {
        nint wArg = quantWeight, xArg = xF32, yArg = yF32;
        int nArg = n, kArg = k;

        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg};
        CudaDriverApi.cuLaunchKernel(_quantizedGemvQ8_0F32InFunc,
                (uint)n, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// I2_S ternary GEMV (W2A16): <c>y_f16[n] = scale · ternary(W[n,k]) @ x_f16[k]</c>.
    /// <paramref name="quantWeight"/> must point at the full I2_S tensor including the trailing
    /// per-tensor float32 scale at byte offset n·k/4 (the kernel reads it from the tail).
    /// </summary>
    public void LaunchI2_SGemvF16In(nint quantWeight, nint xF16, nint yF16, int n, int k, nint stream)
    {
        nint wArg = quantWeight, xArg = xF16, yArg = yF16;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg};
        // Dynamic shared memory: x[k] staged as FP32 (see i2_s_gemv.cu). Sized per-call since k
        // varies by projection (e.g. FFN-down's k = intermediateSize, which can exceed the old
        // BitNet-2B-4T-specific static bound — see issue #207).
        uint dynShmem = (uint)k * sizeof(float);
        CheckDynamicSharedBudget(dynShmem, $"I2_S GEMV k={k}");
        // v2 warp-per-row: I2sRowsPerBlock output rows per 256-thread block → ceil(n / rows) blocks.
        CudaDriverApi.cuLaunchKernel(_i2sGemvF16InFunc,
                (uint)((n + I2sRowsPerBlock - 1) / I2sRowsPerBlock), 1, 1, BlockSize, 1, 1,
                dynShmem, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Fused I2_S ternary GEMV for two projections sharing one FP16 input vector.</summary>
    public void LaunchI2_SGemv2F16In(
        nint quantWeight0, nint quantWeight1, nint xF16,
        nint yF16_0, nint yF16_1, int n0, int n1, int k, nint stream)
    {
        nint w0Arg = quantWeight0, w1Arg = quantWeight1, xArg = xF16;
        nint y0Arg = yF16_0, y1Arg = yF16_1;
        int n0Arg = n0, n1Arg = n1, kArg = k;
        int totalN = n0 + n1;
        uint grid = (uint)((totalN + I2sRowsPerBlock - 1) / I2sRowsPerBlock);

        void** args = stackalloc void*[]
        {
            &w0Arg, &w1Arg, &xArg, &y0Arg, &y1Arg, &n0Arg, &n1Arg, &kArg
        };
        uint dynShmem = (uint)k * sizeof(float);
        CheckDynamicSharedBudget(dynShmem, $"I2_S GEMV2 k={k}");
        CudaDriverApi.cuLaunchKernel(_i2sGemv2F16InFunc,
                grid, 1, 1, BlockSize, 1, 1,
                dynShmem, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Fused I2_S ternary GEMV for three projections sharing one FP16 input vector.</summary>
    public void LaunchI2_SGemv3F16In(
        nint quantWeight0, nint quantWeight1, nint quantWeight2, nint xF16,
        nint yF16_0, nint yF16_1, nint yF16_2, int n0, int n1, int n2, int k, nint stream)
    {
        nint w0Arg = quantWeight0, w1Arg = quantWeight1, w2Arg = quantWeight2, xArg = xF16;
        nint y0Arg = yF16_0, y1Arg = yF16_1, y2Arg = yF16_2;
        int n0Arg = n0, n1Arg = n1, n2Arg = n2, kArg = k;
        int totalN = n0 + n1 + n2;
        uint grid = (uint)((totalN + I2sRowsPerBlock - 1) / I2sRowsPerBlock);

        void** args = stackalloc void*[]
        {
            &w0Arg, &w1Arg, &w2Arg, &xArg, &y0Arg, &y1Arg, &y2Arg,
            &n0Arg, &n1Arg, &n2Arg, &kArg
        };
        uint dynShmem = (uint)k * sizeof(float);
        CheckDynamicSharedBudget(dynShmem, $"I2_S GEMV3 k={k}");
        CudaDriverApi.cuLaunchKernel(_i2sGemv3F16InFunc,
                grid, 1, 1, BlockSize, 1, 1,
                dynShmem, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>I2_S ternary GEMV whose FP16 input is RMS-normalized in-kernel before projection.</summary>
    public void LaunchI2_SGemvNormF16In(
        nint quantWeight, nint xF16, nint normWeightF16, nint yF16,
        int n, int k, float eps, nint stream)
    {
        nint wArg = quantWeight, xArg = xF16, normArg = normWeightF16, yArg = yF16;
        int nArg = n, kArg = k;
        float epsArg = eps;
        uint grid = (uint)((n + I2sRowsPerBlock - 1) / I2sRowsPerBlock);

        void** args = stackalloc void*[]
        {
            &wArg, &xArg, &normArg, &yArg, &nArg, &kArg, &epsArg
        };
        // Shared layout (i2_s_gemv.cu): xs[k] (even-aligned) + warp_sums[32] + rms_inv[1].
        uint dynShmem = (uint)(((k + 1) & ~1) + 33) * sizeof(float);
        CheckDynamicSharedBudget(dynShmem, $"I2_S GEMV-norm k={k}");
        CudaDriverApi.cuLaunchKernel(_i2sGemvNormF16InFunc,
                grid, 1, 1, BlockSize, 1, 1,
                dynShmem, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>I2_S ternary GEMV with FP32 activations/output. Exact-match twin for CPU-vs-GPU tests.</summary>
    public void LaunchI2_SGemvF32In(nint quantWeight, nint xF32, nint yF32, int n, int k, nint stream)
    {
        nint wArg = quantWeight, xArg = xF32, yArg = yF32;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg};
        uint dynShmem = (uint)k * sizeof(float);
        CheckDynamicSharedBudget(dynShmem, $"I2_S GEMV-f32 k={k}");
        CudaDriverApi.cuLaunchKernel(_i2sGemvF32InFunc,
                (uint)((n + I2sRowsPerBlock - 1) / I2sRowsPerBlock), 1, 1, BlockSize, 1, 1,
                dynShmem, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Weight rows decoded per block for <see cref="LaunchI2_SGemmF32In"/> (issue #250), before
    /// any shared-memory-budget shrink. One warp owns exactly one row (no ROWS_PER_WARP multiplier —
    /// see i2_s_gemv.cu's Variant C remarks for why).</summary>
    private const int I2sGemmMaxRowsPerBlock = 8;

    /// <summary>
    /// Batched I2_S ternary GEMM (issue #250): <c>C[t,row] = scale · dot(ternary(W[row,:]), B[t,:])</c>
    /// for <c>row in [0,n)</c>, <c>t in [0,numTokens)</c>. <paramref name="bF32"/> is <c>[numTokens,k]</c>
    /// row-major; <paramref name="cF32"/> is <c>[numTokens,n]</c> row-major (token-major — matches
    /// <c>CudaMoeScratch.GateBatch</c>/<c>UpBatch</c>/<c>DownBatch</c>'s layout). Decodes each weight row
    /// ONCE (into a per-warp shared int8 cache) and reuses it across every token, instead of the
    /// per-row-GEMV-call loop <see cref="CudaMoeFfn"/> used before this issue — see
    /// <c>i2_s_gemm_f32in</c> in i2_s_gemv.cu for the full rationale.
    /// </summary>
    /// <remarks>
    /// <paramref name="numTokens"/> == 1 degrades to a plain <see cref="LaunchI2_SGemvF32In"/> call: decoding
    /// a row to shared just to dot it once is strictly extra work versus the single-pass GEMV kernel.
    /// Caller must check <see cref="HasI2SBatchedGemm"/> first (this method assumes the kernel is loaded).
    /// </remarks>
    public void LaunchI2_SGemmF32In(nint quantWeight, nint bF32, nint cF32, int n, int k, int numTokens, nint stream)
    {
        if (numTokens <= 0) return;
        if (numTokens == 1)
        {
            LaunchI2_SGemvF32In(quantWeight, bF32, cF32, n, k, stream);
            return;
        }

        // The shared row cache costs rowsPerBlock * k BYTES (int8) — shrink rowsPerBlock so this
        // fits the device's dynamic-shared opt-in cap for large k (e.g. big FFN intermediate sizes)
        // instead of failing the launch. Skipped (keeps the max) if the cap couldn't be queried,
        // matching CheckDynamicSharedBudget's own "unknown cap → don't block" convention below.
        int rowsPerBlock = I2sGemmMaxRowsPerBlock;
        if (_maxDynamicSharedBytesOptIn > 0)
        {
            int maxRowsForBudget = _maxDynamicSharedBytesOptIn / k;
            if (maxRowsForBudget < 1) maxRowsForBudget = 1;
            if (maxRowsForBudget < rowsPerBlock) rowsPerBlock = maxRowsForBudget;
        }

        nint wArg = quantWeight, bArg = bF32, cArg = cF32;
        int nArg = n, kArg = k, tArg = numTokens, rpbArg = rowsPerBlock;
        void** args = stackalloc void*[] {&wArg, &bArg, &cArg, &nArg, &kArg, &tArg, &rpbArg};
        uint dynShmem = (uint)(rowsPerBlock * k); // int8 ternary cache, 1 byte/element
        CheckDynamicSharedBudget(dynShmem, $"I2_S GEMM-f32 k={k} rowsPerBlock={rowsPerBlock}");
        CudaDriverApi.cuLaunchKernel(_i2sGemmF32InFunc,
                (uint)((n + rowsPerBlock - 1) / rowsPerBlock), 1, 1, BlockSize, 1, 1,
                dynShmem, stream, (nint)args, 0).ThrowOnError();
    }

    // Ragged K (k % 128 != 0) — issue #206. i2_s_gemv_{f16,f32}in_ragged use ONE warp per row
    // (8 rows/block, fixed — not I2sRowsPerBlock, which encodes the aligned kernel's
    // ROWS_PER_WARP=2 tuning) since they don't share the aligned kernels' uint4/shared-block
    // launch contract. See i2_s_gemv.cu's issue #206 comment for why a ragged row cannot reuse the
    // aligned addressing even for a "tail cleanup".
    private const int I2sRaggedRowsPerBlock = 8;

    /// <summary>
    /// Ragged-K (<c>k % 128 != 0</c>) twin of <see cref="LaunchI2_SGemvF16In"/>. Scalar
    /// correctness-first fallback — see <c>i2_s_gemv_f16in_ragged</c> in i2_s_gemv.cu.
    /// </summary>
    public void LaunchI2_SGemvF16InRagged(nint quantWeight, nint xF16, nint yF16, int n, int k, nint stream)
    {
        nint wArg = quantWeight, xArg = xF16, yArg = yF16;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg};
        // Dynamic shared memory (issue #207 fix applied here too — the ragged kernel's x-staging
        // buffer used the same fixed BitNet-2B-4T-sized static array as the aligned kernels).
        uint dynShmem = (uint)k * sizeof(float);
        CheckDynamicSharedBudget(dynShmem, $"I2_S GEMV ragged k={k}");
        CudaDriverApi.cuLaunchKernel(_i2sGemvF16InRaggedFunc,
                (uint)((n + I2sRaggedRowsPerBlock - 1) / I2sRaggedRowsPerBlock), 1, 1, BlockSize, 1, 1,
                dynShmem, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Ragged-K (<c>k % 128 != 0</c>) twin of <see cref="LaunchI2_SGemvF32In"/>.</summary>
    public void LaunchI2_SGemvF32InRagged(nint quantWeight, nint xF32, nint yF32, int n, int k, nint stream)
    {
        nint wArg = quantWeight, xArg = xF32, yArg = yF32;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg};
        uint dynShmem = (uint)k * sizeof(float);
        CheckDynamicSharedBudget(dynShmem, $"I2_S GEMV ragged-f32 k={k}");
        CudaDriverApi.cuLaunchKernel(_i2sGemvF32InRaggedFunc,
                (uint)((n + I2sRaggedRowsPerBlock - 1) / I2sRaggedRowsPerBlock), 1, 1, BlockSize, 1, 1,
                dynShmem, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// I2_S ternary GEMV (W2A8, <c>__dp4a</c>): <c>y_f32[n] = scale · invActScale · int8dot(W[n,k], xq[k])</c>.
    /// Activations <paramref name="xqInt8"/> must be quantized per token (symmetric absmax,
    /// s_act = 127/absmax(x), xq_i = round(x_i·s_act)); <paramref name="invActScale"/> = absmax(x)/127
    /// = 1/s_act so x_i ≈ xq_i·invActScale. Output is FP32.
    /// <paramref name="quantWeight"/> must point at the full I2_S tensor including the trailing
    /// per-tensor float32 scale at byte offset n·k/4 (the kernel reads it from the tail).
    /// Requires sm_61+ (dotLLM builds compute_61). Validate against the int8 reference, not the
    /// float CPU path — the dp4a-vs-float diff is expected activation-quant error.
    /// </summary>
    public void LaunchI2_SGemvA8(nint quantWeight, nint xqInt8, nint yF32, int n, int k,
                                  float invActScale, nint stream)
    {
        nint wArg = quantWeight, xArg = xqInt8, yArg = yF32;
        int nArg = n, kArg = k;
        float sArg = invActScale;
        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg, &sArg};
        CudaDriverApi.cuLaunchKernel(_i2sGemvA8Func,
                (uint)((n + I2sRowsPerBlock - 1) / I2sRowsPerBlock), 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Quantizes one FP16 activation vector to int8 with symmetric absmax scaling.</summary>
    public void LaunchQuantizeF16ToI8AbsMax(nint xF16, nint xqInt8, nint invActScale, int k, nint stream)
    {
        nint xArg = xF16, xqArg = xqInt8, scaleArg = invActScale;
        int kArg = k;
        void** args = stackalloc void*[] {&xArg, &xqArg, &scaleArg, &kArg};
        CudaDriverApi.cuLaunchKernel(_quantizeF16ToI8AbsMaxFunc,
                1, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>I2_S W2A8 GEMV using a device-resident activation inverse scale for graph replay.</summary>
    public void LaunchI2_SGemvA8DeviceScale(nint quantWeight, nint xqInt8, nint yF32, int n, int k,
                                             nint invActScale, nint stream)
    {
        nint wArg = quantWeight, xArg = xqInt8, yArg = yF32, scaleArg = invActScale;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg, &scaleArg};
        CudaDriverApi.cuLaunchKernel(_i2sGemvA8DeviceScaleFunc,
                (uint)((n + I2sRowsPerBlock - 1) / I2sRowsPerBlock), 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Dequantizes an I2_S (BitNet ternary) weight matrix to dense FP16 on the GPU for prefill GEMM.
    /// <c>dst[row·k + col] = (code(W[row,col]) - 1) · scale</c>. Unlike the generic
    /// <see cref="LaunchDequantToF16"/> (keyed on total element count), this needs <paramref name="n"/>
    /// and <paramref name="k"/> to locate the per-tensor float32 scale at the tensor tail (offset n·k/4).
    /// <paramref name="src"/> must point at the full I2_S tensor including the trailing scale.
    /// </summary>
    public void LaunchDequantI2_SToF16(nint src, nint dst, int n, int k, nint stream)
    {
        nint srcArg = src, dstArg = dst;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&srcArg, &dstArg, &nArg, &kArg};

        long totalBlocks = (long)n * (k / 128);
        int warpsPerBlock = BlockSize / 32;
        uint gridDim = (uint)Math.Min((totalBlocks + warpsPerBlock - 1) / warpsPerBlock, MaxDequantGridSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_dequantI2sF16Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Ragged-K (<c>k % 128 != 0</c>) twin of <see cref="LaunchDequantI2_SToF16"/>. The aligned
    /// kernel's <c>blocks_per_row = k/128</c> integer division silently drops each row's tail
    /// elements for a ragged k, so this dispatches a one-thread-per-output-element grid-stride
    /// kernel (<c>dequant_i2_s_f16_ragged</c>) that derives each element's block/bit address
    /// directly from its flattened index instead. See issue #206.
    /// </summary>
    public void LaunchDequantI2_SToF16Ragged(nint src, nint dst, int n, int k, nint stream)
    {
        nint srcArg = src, dstArg = dst;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&srcArg, &dstArg, &nArg, &kArg};

        long totalElems = (long)n * k;
        uint gridDim = (uint)Math.Min((totalElems + BlockSize - 1) / BlockSize, MaxDequantGridSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_dequantI2sF16RaggedFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// PQ2_0 (PrismML Bonsai ternary) GEMV with FP32 activations/output. Exact-match twin for
    /// CPU-vs-GPU tests (see the CPU reference, MatMul.GemvPQ2_0). Correctness-first: one warp
    /// per output row, grid-strided over rows (unlike I2_S's fixed rows-per-block launch
    /// contract, this kernel loops internally so any grid size is correct).
    /// </summary>
    public void LaunchPQ2_0GemvF32In(nint quantWeight, nint xF32, nint yF32, int n, int k, nint stream)
    {
        nint wArg = quantWeight, xArg = xF32, yArg = yF32;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg};

        int warpsPerBlock = BlockSize / 32;
        uint gridDim = (uint)Math.Min((n + warpsPerBlock - 1) / warpsPerBlock, MaxDequantGridSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_pq2_0GemvF32InFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// PQ2_0 ternary GEMV with FP16 activations/output — the production decode path. v2:
    /// shared-x staging (half-width) + warp-per-row (<see cref="Pq2_0RowsPerBlock"/> rows/block),
    /// mirroring I2_S's proven scheme — see native/kernels/pq2_0_gemv.cu's file header for the
    /// full rationale. Grid is uncapped (not <see cref="MaxDequantGridSize"/>-limited like the
    /// v1 grid-stride kernel was) since each block now covers a fixed row count.
    /// Routes to the <c>_small</c> kernel variant when <paramref name="k"/> &lt;=
    /// <see cref="Pq2_0MaxKSmall"/> — a smaller static shared-memory footprint raises the
    /// occupancy ceiling for the attention/GDN-shaped calls (see pq2_0_gemv.cu's "Small-K
    /// specialization" comment for the arithmetic). Transparent to callers: same signature,
    /// same grid/block sizing (both variants share <see cref="Pq2_0RowsPerBlock"/>/<see cref="BlockSize"/>).
    /// </summary>
    public void LaunchPQ2_0GemvF16In(nint quantWeight, nint xF16, nint yF16, int n, int k, nint stream)
    {
        nint wArg = quantWeight, xArg = xF16, yArg = yF16;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg};

        uint gridDim = (uint)((n + Pq2_0RowsPerBlock - 1) / Pq2_0RowsPerBlock);
        if (gridDim == 0) gridDim = 1;

        nint func = k <= Pq2_0MaxKSmall ? _pq2_0GemvF16InSmallFunc : _pq2_0GemvF16InFunc;
        CudaDriverApi.cuLaunchKernel(func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Fused PQ2_0 ternary GEMV for two projections sharing one FP16 input vector (e.g. dense
    /// FFN gate+up, or full-attention K+V) — mirrors <see cref="LaunchI2_SGemv2F16In"/>. Stages
    /// x into shared memory once and reuses it across the virtual row-concatenation of both
    /// weight matrices, instead of two separate launches each re-staging x.
    /// Routes to the <c>_small</c> kernel variant when <paramref name="k"/> &lt;=
    /// <see cref="Pq2_0MaxKSmall"/> — see <see cref="LaunchPQ2_0GemvF16In"/>'s doc comment for the
    /// occupancy rationale (identical here; both fused call sites, alpha/beta and K+V, share k=5120).
    /// </summary>
    public void LaunchPQ2_0Gemv2F16In(
        nint quantWeight0, nint quantWeight1, nint xF16,
        nint yF16_0, nint yF16_1, int n0, int n1, int k, nint stream)
    {
        nint w0Arg = quantWeight0, w1Arg = quantWeight1, xArg = xF16;
        nint y0Arg = yF16_0, y1Arg = yF16_1;
        int n0Arg = n0, n1Arg = n1, kArg = k;
        int totalN = n0 + n1;
        uint grid = (uint)((totalN + Pq2_0RowsPerBlock - 1) / Pq2_0RowsPerBlock);
        if (grid == 0) grid = 1;

        void** args = stackalloc void*[]
        {
            &w0Arg, &w1Arg, &xArg, &y0Arg, &y1Arg, &n0Arg, &n1Arg, &kArg
        };
        nint func = k <= Pq2_0MaxKSmall ? _pq2_0Gemv2F16InSmallFunc : _pq2_0Gemv2F16InFunc;
        CudaDriverApi.cuLaunchKernel(func,
                grid, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// PQ2_0 ternary GEMV with FP32-native activations/output — the decode path used by
    /// <see cref="DotLLM.Cuda.Architectures.CudaQwen3HybridDenseTransformerModel"/> (issue #161).
    /// Converts F32&lt;-&gt;F16 inline in the kernel's own vectorized activation-staging/output-store
    /// steps (see native/kernels/pq2_0_gemv.cu's "F32-native activations" file-header section) —
    /// no surrounding <see cref="LaunchConvertF32ToF16"/>/<see cref="LaunchConvertF16ToF32"/>
    /// launches or F16 scratch-buffer round-trip needed at the call site, unlike
    /// <see cref="LaunchPQ2_0GemvF16In"/>. Same dispatch-by-k routing to the <c>_small</c> variant
    /// as <see cref="LaunchPQ2_0GemvF16In"/> — see that method's doc comment for the occupancy
    /// rationale (identical here; only the activation pointer types/conversion site differ).
    /// </summary>
    public void LaunchPQ2_0GemvF32Native(nint quantWeight, nint xF32, nint yF32, int n, int k, nint stream)
    {
        nint wArg = quantWeight, xArg = xF32, yArg = yF32;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg};

        uint gridDim = (uint)((n + Pq2_0RowsPerBlock - 1) / Pq2_0RowsPerBlock);
        if (gridDim == 0) gridDim = 1;

        nint func = k <= Pq2_0MaxKSmall ? _pq2_0GemvF32IoSmallFunc : _pq2_0GemvF32IoFunc;
        CudaDriverApi.cuLaunchKernel(func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Fused PQ2_0 ternary GEMV for two projections sharing one FP32-native input vector — the
    /// FP32-native analog of <see cref="LaunchPQ2_0Gemv2F16In"/> (issue #161), used by
    /// <see cref="DotLLM.Cuda.Architectures.CudaQwen3HybridDenseTransformerModel.TryFusedPQ2_0Gemm2"/>.
    /// See <see cref="LaunchPQ2_0GemvF32Native"/>'s doc comment for the no-convert-launch rationale.
    /// </summary>
    public void LaunchPQ2_0Gemv2F32Native(
        nint quantWeight0, nint quantWeight1, nint xF32,
        nint yF32_0, nint yF32_1, int n0, int n1, int k, nint stream)
    {
        nint w0Arg = quantWeight0, w1Arg = quantWeight1, xArg = xF32;
        nint y0Arg = yF32_0, y1Arg = yF32_1;
        int n0Arg = n0, n1Arg = n1, kArg = k;
        int totalN = n0 + n1;
        uint grid = (uint)((totalN + Pq2_0RowsPerBlock - 1) / Pq2_0RowsPerBlock);
        if (grid == 0) grid = 1;

        void** args = stackalloc void*[]
        {
            &w0Arg, &w1Arg, &xArg, &y0Arg, &y1Arg, &n0Arg, &n1Arg, &kArg
        };
        nint func = k <= Pq2_0MaxKSmall ? _pq2_0Gemv2F32IoSmallFunc : _pq2_0Gemv2F32IoFunc;
        CudaDriverApi.cuLaunchKernel(func,
                grid, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Widest column count of <see cref="LaunchQ2_0GemvF32"/>.</summary>
    public const int Q2_0GemvMaxCols = 8;

    /// <summary>
    /// Upstream ggml Q2_0 packed GEMV (#2074): <c>y[c, row] = sum_k W[row, k] * x[c, k]</c> for <paramref name="cols"/> (1..<see cref="Q2_0GemvMaxCols"/>)
    /// F32 activation rows, F32 out, F32 accumulate; the weight is read in place (18 B per 64 elements), one warp per output row.
    /// <paramref name="k"/> must be a multiple of 64.
    /// </summary>
    public void LaunchQ2_0GemvF32(nint quantWeight, nint xF32, nint yF32, int n, int k, int cols, nint stream)
    {
        if ((k % 64) != 0) throw new ArgumentException($"Q2_0 k must be a multiple of 64, got {k}", nameof(k));
        if (cols < 1 || cols > Q2_0GemvMaxCols) throw new ArgumentOutOfRangeException(nameof(cols), cols, "1..8 columns");
        nint wArg = quantWeight, xArg = xF32, yArg = yF32;
        int nArg = n, kArg = k, cArg = cols;
        void** args = stackalloc void*[] { &wArg, &xArg, &yArg, &nArg, &kArg, &cArg };
        uint grid = (uint)Math.Max(1, (n + 7) / 8);   // 8 warps (one row each) per 256-thread block
        CudaDriverApi.cuLaunchKernel(_q2_0GemvF32IoFunc, grid, 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Dequantizes a PQ2_0 (PrismML Bonsai ternary) weight matrix to dense FP16 on the GPU for
    /// prefill GEMM. <c>dst[row·k + col] = (code(W[row,col]) - 1) · group_scale</c>. Unlike I2_S,
    /// the scale is per-128-element-group (not per-tensor), so no tensor-tail offset is read —
    /// <paramref name="src"/> points at the packed row-major PQ2_0 payload only. v2: one WARP
    /// decodes each group (coalesced byte reads/writes) — see dequant_pq2_0.cu's v2 comment.
    /// </summary>
    public void LaunchDequantPQ2_0ToF16(nint src, nint dst, int n, int k, nint stream)
    {
        nint srcArg = src, dstArg = dst;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&srcArg, &dstArg, &nArg, &kArg};

        long totalGroups = (long)n * (k / 128);
        int warpsPerBlock = BlockSize / 32;
        uint gridDim = (uint)Math.Min((totalGroups + warpsPerBlock - 1) / warpsPerBlock, MaxDequantGridSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_dequantPQ2_0F16Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// One-time PQ2_0 weight repack: reorders a tensor from dotLLM's interleaved on-disk layout
    /// (per-group scale immediately followed by that group's 32 code bytes) into the split layout
    /// <see cref="LaunchPQ2_0GemvF16In"/>/<see cref="LaunchPQ2_0Gemv2F16In"/>/
    /// <see cref="LaunchDequantPQ2_0ToF16"/> now expect (all scales first, then all codes — see
    /// native/kernels/pq2_0_repack.cu's file header for the exact byte layout and the
    /// round-up-to-32 alignment rationale). Load-time only, never called on the decode hot path —
    /// see <c>CudaQwen3HybridDenseTransformerModel.UploadRawTensor</c> for the call site.
    /// <paramref name="split"/> must be sized <c>PQ2_0SplitLayoutBytes(n, k)</c>-worth of bytes
    /// (codes-region start rounded up to 32 — a few bytes larger than the interleaved source in
    /// the worst case, never smaller).
    /// </summary>
    public void LaunchPQ2_0RepackSplitF16(nint interleaved, nint split, int n, int k, nint stream)
    {
        nint srcArg = interleaved, dstArg = split;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] {&srcArg, &dstArg, &nArg, &kArg};

        long totalGroups = (long)n * (k / 128);
        int warpsPerBlock = BlockSize / 32;
        uint gridDim = (uint)Math.Min((totalGroups + warpsPerBlock - 1) / warpsPerBlock, MaxDequantGridSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_pq2_0RepackSplitF16Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Byte size of the split-layout buffer <see cref="LaunchPQ2_0RepackSplitF16"/> writes into,
    /// for a PQ2_0 tensor with <paramref name="n"/> rows and row length <paramref name="k"/>.
    /// Codes region start is rounded up to 32 bytes (see native/kernels/pq2_0_repack.cu's file
    /// header) so total size is at most 31 bytes larger than the interleaved source
    /// (<c>n * (k/128) * 34</c>), never smaller.
    /// </summary>
    public static long PQ2_0SplitLayoutBytes(int n, int k)
    {
        long totalGroups = (long)n * (k / 128);
        long codesBaseOffset = (totalGroups * sizeof(ushort) + 31) & ~31L;
        return codesBaseOffset + totalGroups * 32;
    }

    /// <summary>Fused squared-ReLU GLU (BitNet): <c>out = relu(gate)² · up</c>. FP16, half2 vectorized.</summary>
    public void LaunchReLU2(nint gate, nint up, nint output, int n, int seqLen, nint stream)
    {
        nint gateArg = gate, upArg = up, outArg = output;
        int nArg = n, slArg = seqLen;

        void** args = stackalloc void*[] {&gateArg, &upArg, &outArg, &nArg, &slArg};
        int total = n * seqLen;
        uint gridDim = (uint)((total / 2 + BlockSize - 1) / BlockSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_relu2Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Fused squared-ReLU GLU (BitNet), all FP32: <c>out = relu(gate)² · up</c>.</summary>
    public void LaunchReLU2F32(nint gate, nint up, nint output, int n, int seqLen, nint stream)
    {
        nint gateArg = gate, upArg = up, outArg = output;
        int nArg = n, slArg = seqLen;

        void** args = stackalloc void*[] {&gateArg, &upArg, &outArg, &nArg, &slArg};
        uint gridDim = (uint)((n * seqLen + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_relu2F32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Fused BitNet FFN: squared-ReLU GLU + Sub-LN RMSNorm. <c>out = rmsnorm(relu(gate)²·up) · weight</c>.
    /// The large pre-norm intermediate (relu² amplifies values past FP16 range) is held in FP32 and
    /// never materialized to FP16; only the normalized O(1) result is stored. One block per token row.
    /// </summary>
    public void LaunchReLU2GluRmsNorm(nint gate, nint up, nint weight, nint output,
                                        int n, float eps, int seqLen, nint stream)
    {
        nint gateArg = gate, upArg = up, wArg = weight, outArg = output;
        int nArg = n, slArg = seqLen;
        float epsArg = eps;

        void** args = stackalloc void*[] {&gateArg, &upArg, &wArg, &outArg, &nArg, &epsArg, &slArg};
        CudaDriverApi.cuLaunchKernel(_relu2GluRmsNormFunc,
                (uint)seqLen, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Fused residual-add + RMSNorm with an FP32 residual stream (BitNet, whose residual
    /// magnitude exceeds FP16 range). Residual is FP32 in/out; x/weight/output are FP16.</summary>
    public void LaunchFusedAddRmsNormF32Res(nint residualF32, nint xF16, nint weightF16, nint outputF16,
                                              int hiddenSize, float eps, int rows, nint stream)
    {
        nint resArg = residualF32, xArg = xF16, wArg = weightF16, outArg = outputF16;
        int nArg = hiddenSize;
        float epsArg = eps;

        void** args = stackalloc void*[] {&resArg, &xArg, &wArg, &outArg, &nArg, &epsArg};
        CudaDriverApi.cuLaunchKernel(_fusedAddRmsNormF32ResFunc,
                (uint)rows, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Widen an FP16 buffer to FP32 (seeds the FP32 residual from the FP16 embedding).</summary>
    public void LaunchCopyF16ToF32(nint srcF16, nint dstF32, int n, nint stream)
    {
        nint srcArg = srcF16, dstArg = dstF32;
        int nArg = n;
        void** args = stackalloc void*[] {&srcArg, &dstArg, &nArg};
        uint gridDim = (uint)((n + BlockSize - 1) / BlockSize);
        CudaDriverApi.cuLaunchKernel(_copyF16ToF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Final residual add with FP32 residual: <c>output_f16 = FP16(residual_f32 + x_f16)</c>.</summary>
    public void LaunchAddF32ResF16(nint residualF32, nint xF16, nint outputF16, int n, nint stream)
    {
        nint resArg = residualF32, xArg = xF16, outArg = outputF16;
        int nArg = n;
        void** args = stackalloc void*[] {&resArg, &xArg, &outArg, &nArg};
        uint gridDim = (uint)((n + BlockSize - 1) / BlockSize);
        CudaDriverApi.cuLaunchKernel(_addF32ResF16Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>RMSNorm with FP32 input, FP16 weight, FP16 output. For the BitNet final norm over the
    /// FP32 residual (norm weights are uploaded as FP16, unlike <see cref="LaunchRmsNormF32In"/>).</summary>
    public void LaunchRmsNormF32InF16W(nint inputF32, nint weightF16, nint outputF16,
                                         int hiddenSize, float eps, int rows, nint stream)
    {
        nint inputArg = inputF32, weightArg = weightF16, outputArg = outputF16;
        int nArg = hiddenSize;
        float epsArg = eps;
        void** args = stackalloc void*[] {&inputArg, &weightArg, &outputArg, &nArg, &epsArg};
        CudaDriverApi.cuLaunchKernel(_rmsNormF32InF16WFunc,
                (uint)rows, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>RMS normalization with FP32 input, FP32 weight, FP16 output. For FP32 residual stream.</summary>
    public void LaunchRmsNormF32In(nint input, nint weight, nint output,
                                     int hiddenSize, float eps, int rows, nint stream)
    {
        nint inputArg = input, weightArg = weight, outputArg = output;
        int nArg = hiddenSize;
        float epsArg = eps;

        void** args = stackalloc void*[] {&inputArg, &weightArg, &outputArg, &nArg, &epsArg};
        CudaDriverApi.cuLaunchKernel(_rmsnormF32InF16OutFunc,
                (uint)rows, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>FP32 element-wise add: output_f32 = a_f32 + b_f32.</summary>
    public void LaunchAddF32(nint a, nint b, nint output, int n, nint stream)
    {
        nint aArg = a, bArg = b, outArg = output;
        int nArg = n;

        void** args = stackalloc void*[] {&aArg, &bArg, &outArg, &nArg};
        uint gridDim = (uint)((n + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_addF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Mixed add: output_f32 = a_f32 + b_f16. For adding FP16 projection output into FP32 residual.</summary>
    public void LaunchAddF32F16(nint aF32, nint bF16, nint outputF32, int n, nint stream)
    {
        nint aArg = aF32, bArg = bF16, outArg = outputF32;
        int nArg = n;

        void** args = stackalloc void*[] {&aArg, &bArg, &outArg, &nArg};
        uint gridDim = (uint)((n + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_addF32F16Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Embedding lookup with FP32 output for the residual stream.</summary>
    public void LaunchEmbeddingLookupF32(nint embedTable, QuantizationType embedDtype,
                                           nint tokenIds, nint output,
                                           int seqLen, int hiddenSize, nint stream)
    {
        nint tableArg = embedTable, idsArg = tokenIds, outArg = output;
        int slArg = seqLen, hsArg = hiddenSize;

        nint func = embedDtype switch
        {
            QuantizationType.F32 => _embeddingF32OutF32Func,
            QuantizationType.F16 => _embeddingF32OutF16Func,
            QuantizationType.Q8_0 => _embeddingF32OutQ8_0Func,
            _ => throw new NotSupportedException($"FP32 embedding lookup not supported for {embedDtype}.")
        };

        void** args = stackalloc void*[] {&tableArg, &idsArg, &outArg, &slArg, &hsArg};

        CudaDriverApi.cuLaunchKernel(func,
                (uint)seqLen, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Translates the public C# <see cref="DotLLM.Core.Configuration.RoPEType"/>
    /// enum to the integer encoding the CUDA RoPE kernels expect.
    /// </summary>
    /// <remarks>
    /// The C# enum is a public API surface (used by <c>RoPEConfig</c>) and
    /// historically encodes <c>Norm = 0</c>, <c>NeoX = 2</c>. The CUDA kernels
    /// in <c>native/kernels/rope_f32.cu</c>, <c>rope.cu</c>, and
    /// <c>fused_rope_kv_write.cu</c> encode the pair pattern as <c>0 = GPT-J /
    /// Norm interleaved</c>, <c>1 = NeoX / rotate-half</c>. Casting the C#
    /// enum value straight to <see cref="int"/> would feed <c>NeoX == 2</c>
    /// into the kernel which falls into the "anything but 1 → interleaved"
    /// branch — silently running Qwen / Phi (NeoX) models with the GPT-J
    /// rotation pattern. This translator is the single chokepoint that maps
    /// between the two conventions. The Vulkan and CPU paths consume the
    /// <see cref="DotLLM.Core.Configuration.RoPEType"/> enum directly so this
    /// helper is CUDA-only.
    /// </remarks>
    /// <param name="type">The element-pairing convention from <see cref="DotLLM.Core.PositionEncoding.RoPEConfig"/>.</param>
    /// <returns><c>0</c> for <see cref="DotLLM.Core.Configuration.RoPEType.Norm"/>, <c>1</c> for <see cref="DotLLM.Core.Configuration.RoPEType.NeoX"/>.</returns>
    public static int ToCudaRopeType(DotLLM.Core.Configuration.RoPEType type) => type switch
    {
        DotLLM.Core.Configuration.RoPEType.NeoX => 1,
        _ => 0,
    };

    /// <summary>
    /// FP32 RoPE: in-place rotation on FP32 Q and K. <paramref name="freqDim"/> is the
    /// frequency-denominator dim for the exponent <c>2*pair/freqDim</c>: pass 0 (default) to use
    /// <paramref name="ropeDim"/> (full rotation + standard partial NeoX); for Gemma-4 partial
    /// global layers pass the FULL head dim so the exponent matches the CPU/Vulkan oracle.
    /// <paramref name="neoxPairOffset"/> is the NeoX rotate-half pairing offset: pass 0 (default)
    /// for the standard <c>ropeDim/2</c> (Qwen3 / NemotronH / Llama — matches CPU
    /// <c>RoPE.Execute</c>); pass <c>headDim/2</c> for Gemma-4 partial global layers (matches CPU
    /// <c>RoPE.ApplyRotationNeoXPartial</c>).
    /// <para>
    /// <paramref name="ropeInvFreq"/> / <paramref name="ropeMscale"/> carry the dense-YaRN
    /// scaling (#366): a device buffer of <c>ropeDim/2</c> floats holding the ramped
    /// inverse frequencies produced by <c>RoPE.ComputeYarnInverseFrequencies</c>, plus the
    /// cos/sin multiplier from <c>RoPEConfig.ComputeYarnMscaleMultiplier</c>. The defaults
    /// (<c>0</c> / <c>1.0f</c>) select the kernel's original in-kernel
    /// <c>powf(theta, ...)</c> and are bit-identical to the pre-#366 behaviour. When
    /// <paramref name="ropeInvFreq"/> is non-zero it supersedes <paramref name="freqDim"/>.
    /// </para>
    /// </summary>
    public void LaunchRoPEF32(nint q, nint k, nint positions,
                                int seqLen, int numHeads, int numKvHeads, int headDim,
                                int ropeDim, float theta, int ropeType, nint stream,
                                int freqDim = 0, int neoxPairOffset = 0,
                                nint ropeInvFreq = 0, float ropeMscale = 1.0f)
    {
        nint qArg = q, kArg = k, posArg = positions;
        int slArg = seqLen, nhArg = numHeads, nkvArg = numKvHeads;
        int hdArg = headDim, rdArg = ropeDim, rtArg = ropeType;
        int fdArg = freqDim; // 0 ⇒ kernel falls back to rope_dim
        int npoArg = neoxPairOffset; // 0 ⇒ kernel falls back to rope_dim/2 (standard)
        float thetaArg = theta;
        nint invFreqArg = ropeInvFreq; // 0 ⇒ nullptr ⇒ in-kernel powf(theta, ...)
        float mscaleArg = ropeMscale;

        void** args = stackalloc void*[] {&qArg, &kArg, &posArg, &slArg, &nhArg, &nkvArg,
                        &hdArg, &rdArg, &thetaArg, &rtArg, &fdArg, &npoArg,
                        &invFreqArg, &mscaleArg};

        int halfRope = ropeDim / 2;
        int totalPairs = seqLen * Math.Max(numHeads, numKvHeads) * halfRope;
        uint gridDim = (uint)((totalPairs + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_ropeF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// FP32 attention: Q/K/V/output all FP32.
    /// </summary>
    /// <param name="q">Device pointer to the query tensor, <c>[seqQ, numHeads, headDim]</c>.</param>
    /// <param name="k">Device pointer to the cached keys, <c>[seqKv, numKvHeads, headDim]</c>.</param>
    /// <param name="v">Device pointer to the cached values, <c>[seqKv, numKvHeads, headDim]</c>.</param>
    /// <param name="output">Device pointer to the output, <c>[seqQ, numHeads, headDim]</c>. Overwritten.</param>
    /// <param name="seqQ">Number of query positions in this launch.</param>
    /// <param name="seqKv">Cached KV length (causal upper bound is <paramref name="positionOffset"/>).</param>
    /// <param name="numHeads">Number of query attention heads.</param>
    /// <param name="numKvHeads">Number of KV heads (GQA broadcast group = numHeads/numKvHeads).</param>
    /// <param name="headDim">Per-head dimension.</param>
    /// <param name="positionOffset">Position of the first query row (causal mask upper bound).</param>
    /// <param name="slidingWindow">Sliding window size, or 0 for full causal attention.</param>
    /// <param name="stream">CUDA stream handle.</param>
    /// <param name="sinks">
    /// Optional device pointer to <c>numHeads</c> per-head gpt-oss sink logits (issue #365).
    /// <c>0</c> (default) selects nullptr, disabling the sink — bit-identical to pre-#365
    /// behaviour. When non-zero, the kernel folds each head's sink logit into that row's
    /// softmax denominator (extra "no-op" attention slot that absorbs probability mass but
    /// contributes no value vector), matching the CPU reference's
    /// <see cref="DotLLM.Cpu.Kernels.Attention.SoftmaxRowWithSink"/> convention.
    /// </param>
    /// <param name="scoreScale">
    /// Gemma <c>query_pre_attn_scalar</c> support: when &gt; 0 the kernel multiplies Q·K by this value
    /// instead of <c>1/sqrt(headDim)</c>. <c>0</c> (default) keeps the historical scale.
    /// </param>
    /// <param name="attnSoftcap">
    /// Gemma-2 attention-logit soft-cap: when &gt; 0 each (scaled) score becomes
    /// <c>cap * tanh(score / cap)</c> before masking/softmax. <c>0</c> (default) = off.
    /// </param>
    public void LaunchAttentionF32(nint q, nint k, nint v, nint output,
                                     int seqQ, int seqKv,
                                     int numHeads, int numKvHeads, int headDim,
                                     int positionOffset, int slidingWindow, nint stream,
                                     nint sinks = 0, float scoreScale = 0f, float attnSoftcap = 0f)
    {
        DotLLM.Core.Attention.AttentionSpanInvariant.AssertTight(seqKv, positionOffset, seqQ, "CUDA");

        nint qArg = q, kArg = k, vArg = v, outArg = output;
        int sqArg = seqQ, skvArg = seqKv;
        int nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int poArg = positionOffset, swArg = slidingWindow;
        nint sinksArg = sinks; // 0 ⇒ nullptr ⇒ sink disabled (pre-#365 behaviour)
        float scaleArg = scoreScale, capArg = attnSoftcap;

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &outArg,
                        &sqArg, &skvArg, &nhArg, &nkvArg, &hdArg,
                        &poArg, &swArg, &sinksArg, &scaleArg, &capArg};

        int numBlocks = seqQ * numHeads;
        // Tiled online softmax: q_shared[headDim] + score_tile[256] + out_accum[headDim] + warp_scratch[32]
        const int TileKv = 256;
        uint sharedBytes = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));

        CudaDriverApi.cuLaunchKernel(_attentionF32Func,
                (uint)numBlocks, 1, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Number of cooperating blocks per head in <see cref="LaunchAttentionF32SplitKv"/> — must match
    /// <c>ATTN_KV_SPLIT</c> in <c>attention_f32.cu</c>.</summary>
    public const int AttentionKvSplit = 4;

    /// <summary>
    /// Whether the opt-in split-KV ("Flash-Decoding") <c>attention_f32_split_kv</c> kernel is
    /// present in the loaded PTX (issue #183). Presence alone does not mean it's safe to launch —
    /// call <see cref="IsAttentionSplitKvSafe"/> first.
    /// </summary>
    public bool HasAttentionF32SplitKv => _attentionF32SplitKvFunc != 0;

    /// <summary>
    /// Opt-in (default OFF) env-var gate for <see cref="LaunchAttentionF32SplitKv"/>. <b>Enabling
    /// this trades away attention_f32's bit-near-CPU-equivalent output</b> for a reassociated
    /// (mathematically equal, not bit-identical) cross-block combine — same tradeoff shape as
    /// <see cref="EnableGdnScanApproxSplit4"/> (issue #180), but see
    /// <c>attention_f32.cu</c>'s header for why this kernel's error-compounding story across decode
    /// steps is expected to differ from GDN's recurrent-state case (attention reads the exact,
    /// unperturbed KV cache each step — it does not carry a persistent approximate state forward).
    /// Off by default per this project's Correctness-then-Performance priority order.
    /// </summary>
    public static bool EnableAttentionSplitKv { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_ATTN_SPLIT_KV") == "1";

    /// <summary>
    /// Minimum <c>seqKv</c> (cached KV length) before the split-KV kernel is worth its grid.sync +
    /// combine overhead versus the exact single-block kernel — below this, each split would save
    /// only a few iterations of the per-tile weighted-V accumulation loop, not worth 4x the blocks
    /// plus a grid-wide barrier. Tunable; not read from an env var (only the on/off gate is).
    /// </summary>
    public static int AttentionSplitKvMinSeqKv { get; set; } = 256;

    /// <summary>
    /// Queries (once per distinct <paramref name="headDim"/>, cached) whether split-KV cooperative
    /// launch is safe for this (numHeads, headDim) shape on THIS GPU — i.e. whether
    /// <c>numHeads*4</c> blocks can be simultaneously co-resident, a hard requirement of
    /// <c>cuLaunchCooperativeKernel</c>. Returns false (safe default: caller falls back to
    /// <see cref="LaunchAttentionF32"/>) if the split kernel isn't loaded, cooperative launch isn't
    /// supported on this device/driver, or the shape doesn't fit.
    /// </summary>
    public bool IsAttentionSplitKvSafe(int numHeads, int headDim)
    {
        if (_attentionF32SplitKvFunc == 0) return false;

        if (_attnSplitKvMaxCoResidentGrid < 0 || _attnSplitKvCachedHeadDim != headDim)
        {
            CudaDriverApi.cuCtxGetDevice(out int device);
            int coopSupported = 0;
            CudaDriverApi.cuDeviceGetAttribute(out coopSupported,
                CudaDriverApi.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device);
            if (coopSupported == 0)
            {
                _attnSplitKvMaxCoResidentGrid = 0;
            }
            else
            {
                CudaDriverApi.cuDeviceGetAttribute(out int numSms,
                    CudaDriverApi.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
                const int TileKv = 256;
                uint sharedBytesForQuery = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));
                int rc = CudaDriverApi.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    out int maxBlocksPerSm, _attentionF32SplitKvFunc, BlockSize, sharedBytesForQuery);
                _attnSplitKvMaxCoResidentGrid = rc == 0 ? numSms * maxBlocksPerSm : 0;
            }
            _attnSplitKvCachedHeadDim = headDim;
        }

        return _attnSplitKvMaxCoResidentGrid > 0 && numHeads * AttentionKvSplit <= _attnSplitKvMaxCoResidentGrid;
    }

    /// <summary>
    /// OPT-IN, default-OFF split-KV ("Flash-Decoding") variant of <see cref="LaunchAttentionF32"/>
    /// (issue #183), decode-only (<c>seqQ==1</c> implicit — no seqQ parameter). Splits the KV
    /// dimension across <see cref="AttentionKvSplit"/> cooperating blocks per head (grid =
    /// <c>numHeads * AttentionKvSplit</c> instead of <c>numHeads</c>) using CUDA Cooperative Groups
    /// <c>grid.sync()</c> — still exactly ONE kernel launch. NOT bit-exact vs
    /// <see cref="LaunchAttentionF32"/> (reassociated float reduction across the cross-block
    /// combine — see <see cref="EnableAttentionSplitKv"/>'s doc and attention_f32.cu's header for
    /// the full tradeoff). Callers MUST check <see cref="IsAttentionSplitKvSafe"/> first (exceeding
    /// the cooperative-launch co-residency ceiling is a hard CUDA error) and fall back to
    /// <see cref="LaunchAttentionF32"/> if it returns false.
    /// </summary>
    /// <param name="q">Device pointer to this step's query, <c>[numHeads, headDim]</c> (seqQ=1).</param>
    /// <param name="k">Device pointer to the cached keys, <c>[seqKv, numKvHeads, headDim]</c>.</param>
    /// <param name="v">Device pointer to the cached values, <c>[seqKv, numKvHeads, headDim]</c>.</param>
    /// <param name="output">Device pointer to the output, <c>[numHeads, headDim]</c>. Overwritten.</param>
    /// <param name="seqKv">Cached KV length (causal upper bound is <paramref name="positionOffset"/>).</param>
    /// <param name="numHeads">Number of query attention heads.</param>
    /// <param name="numKvHeads">Number of KV heads (GQA broadcast group = numHeads/numKvHeads).</param>
    /// <param name="headDim">Per-head dimension.</param>
    /// <param name="positionOffset">This step's query position (causal mask upper bound).</param>
    /// <param name="slidingWindow">Sliding window size, or 0 for full causal attention.</param>
    /// <param name="partialMax">Scratch, <c>[numHeads, AttentionKvSplit]</c> floats.</param>
    /// <param name="partialSum">Scratch, <c>[numHeads, AttentionKvSplit]</c> floats.</param>
    /// <param name="partialOut">Scratch, <c>[numHeads, AttentionKvSplit, headDim]</c> floats.</param>
    /// <param name="stream">CUDA stream handle.</param>
    /// <param name="sinks">
    /// Optional device pointer to <c>numHeads</c> per-head gpt-oss sink logits (issue #365).
    /// <c>0</c> (default) selects nullptr, disabling the sink — bit-identical to pre-#365
    /// behaviour. When non-zero, the kernel folds each head's sink logit into that row's
    /// softmax denominator (extra "no-op" attention slot that absorbs probability mass but
    /// contributes no value vector), matching the CPU reference's
    /// <see cref="DotLLM.Cpu.Kernels.Attention.SoftmaxRowWithSink"/> convention.
    /// </param>
    public void LaunchAttentionF32SplitKv(nint q, nint k, nint v, nint output,
                                     int seqKv, int numHeads, int numKvHeads, int headDim,
                                     int positionOffset, int slidingWindow,
                                     nint partialMax, nint partialSum, nint partialOut, nint stream,
                                     nint sinks = 0)
    {
        // split-KV is decode-only, so seqQ is 1 by construction.
        DotLLM.Core.Attention.AttentionSpanInvariant.AssertTight(seqKv, positionOffset, 1, "CUDA split-KV");

        nint qArg = q, kArg = k, vArg = v, outArg = output;
        int skvArg = seqKv, nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int poArg = positionOffset, swArg = slidingWindow;
        nint pmArg = partialMax, psArg = partialSum, poutArg = partialOut;
        nint sinksArg = sinks; // 0 ⇒ nullptr ⇒ sink disabled (pre-#365 behaviour)

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &outArg,
                        &skvArg, &nhArg, &nkvArg, &hdArg,
                        &poArg, &swArg, &pmArg, &psArg, &poutArg, &sinksArg};

        const int TileKv = 256;
        uint sharedBytes = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));

        CudaDriverApi.cuLaunchCooperativeKernel(_attentionF32SplitKvFunc,
                (uint)numHeads, AttentionKvSplit, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args).ThrowOnError();
    }

    // ─── Issue #226 spike: fp64-combine variant of attention_f32_split_kv ──────────────────────
    //
    // Same grid/block/shared-memory shape as LaunchAttentionF32SplitKv; the ONLY kernel-side
    // difference is the cross-split combine step accumulates in double instead of float (see
    // attention_f32_split_kv_hp's header in attention_f32.cu). Separate function pointer, separate
    // opt-in gate (DOTLLM_ATTN_SPLIT_KV_HP=1) so it can be A/B'd against the plain split-KV kernel
    // without a rebuild. Whether this actually reduces the #222-documented divergence, and at what
    // perf cost, is exactly what issue #226 measures -- no verdict assumed here.

    /// <summary>Whether the opt-in fp64-combine <c>attention_f32_split_kv_hp</c> kernel (issue
    /// #226) is present in the loaded PTX.</summary>
    public bool HasAttentionF32SplitKvHp => _attentionF32SplitKvHpFunc != 0;

    /// <summary>
    /// Opt-in (default OFF) env-var gate for <see cref="LaunchAttentionF32SplitKvHp"/>. Issue #226
    /// spike: does accumulating the cross-split combine (partial_max/partial_sum/partial_out
    /// merge) in double precision reduce the real-generation argmax divergence #222 found in the
    /// float-combine <see cref="LaunchAttentionF32SplitKv"/>? <c>fast_exp_neg</c> itself is
    /// untouched (still float, still the same approximation) -- only the summation of its already-
    /// computed outputs across the (up to) <see cref="AttentionKvSplit"/> terms changes precision.
    /// </summary>
    public static bool EnableAttentionSplitKvHp { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_ATTN_SPLIT_KV_HP") == "1";

    /// <summary>Same co-residency safety check as <see cref="IsAttentionSplitKvSafe"/>, queried
    /// independently against <c>attention_f32_split_kv_hp</c>'s own function pointer (its register
    /// footprint may differ slightly from the plain kernel's due to the double-precision locals in
    /// the combine block).</summary>
    public bool IsAttentionSplitKvHpSafe(int numHeads, int headDim)
    {
        if (_attentionF32SplitKvHpFunc == 0) return false;

        if (_attnSplitKvHpMaxCoResidentGrid < 0 || _attnSplitKvHpCachedHeadDim != headDim)
        {
            CudaDriverApi.cuCtxGetDevice(out int device);
            int coopSupported = 0;
            CudaDriverApi.cuDeviceGetAttribute(out coopSupported,
                CudaDriverApi.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device);
            if (coopSupported == 0)
            {
                _attnSplitKvHpMaxCoResidentGrid = 0;
            }
            else
            {
                CudaDriverApi.cuDeviceGetAttribute(out int numSms,
                    CudaDriverApi.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
                const int TileKv = 256;
                uint sharedBytesForQuery = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));
                int rc = CudaDriverApi.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    out int maxBlocksPerSm, _attentionF32SplitKvHpFunc, BlockSize, sharedBytesForQuery);
                _attnSplitKvHpMaxCoResidentGrid = rc == 0 ? numSms * maxBlocksPerSm : 0;
            }
            _attnSplitKvHpCachedHeadDim = headDim;
        }

        return _attnSplitKvHpMaxCoResidentGrid > 0 && numHeads * AttentionKvSplit <= _attnSplitKvHpMaxCoResidentGrid;
    }

    /// <summary>fp64-combine variant of <see cref="LaunchAttentionF32SplitKv"/> (issue #226) --
    /// identical signature/scratch-buffer layout, callers can share the same scratch allocation
    /// and safety-check call site pattern.</summary>
    public void LaunchAttentionF32SplitKvHp(nint q, nint k, nint v, nint output,
                                     int seqKv, int numHeads, int numKvHeads, int headDim,
                                     int positionOffset, int slidingWindow,
                                     nint partialMax, nint partialSum, nint partialOut, nint stream)
    {
        nint qArg = q, kArg = k, vArg = v, outArg = output;
        int skvArg = seqKv, nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int poArg = positionOffset, swArg = slidingWindow;
        nint pmArg = partialMax, psArg = partialSum, poutArg = partialOut;

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &outArg,
                        &skvArg, &nhArg, &nkvArg, &hdArg,
                        &poArg, &swArg, &pmArg, &psArg, &poutArg};

        const int TileKv = 256;
        uint sharedBytes = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));

        CudaDriverApi.cuLaunchCooperativeKernel(_attentionF32SplitKvHpFunc,
                (uint)numHeads, AttentionKvSplit, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args).ThrowOnError();
    }

    // ─── OPT-IN combined GQA-group + split-KV kernel (issues #197 + #198) ─────────────────────
    //
    // attention_f32_split_kv (above) grids one block per QUERY head. attention_f32_gqa_split_kv
    // grids one block per KV HEAD instead, register-blocking the QK/PV loops across the GQA
    // group of query heads sharing that KV head, AND composes that with a runtime (not
    // hardcoded) KV-split factor -- see native/kernels/attention_f32.cu's header on the combined
    // kernel for the full design and the two source issues' brainstorm comments for why the two
    // ideas MUST compose (grid=numKvHeads alone would make occupancy ~6x worse for Bonsai-27B's
    // real shape, numKvHeads=4 < numHeads=24).

    /// <summary>Max GQA group (query heads per KV head) the combined kernel supports -- MUST
    /// equal <c>MAX_GQA_GROUP</c> in <c>attention_f32.cu</c> (a compile-time cap on a
    /// runtime-loop-bounded register array; exceeding it is a correctness hazard, not just a
    /// perf one, so callers must gate on this before launch).</summary>
    public const int MaxGqaGroup = 8;

    /// <summary>
    /// Whether the opt-in combined GQA-group + split-KV <c>attention_f32_gqa_split_kv</c> kernel
    /// (issues #197 + #198) is present in the loaded PTX. Presence alone does not mean it's safe
    /// to launch for a given shape -- call <see cref="MaxSafeAttentionGqaSplit"/> first.
    /// </summary>
    public bool HasAttentionF32GqaSplitKv => _attentionF32GqaSplitKvFunc != 0;

    /// <summary>
    /// Opt-in (default OFF) env-var gate for <see cref="LaunchAttentionF32GqaSplit"/>. Same
    /// tradeoff shape as <see cref="EnableAttentionSplitKv"/> (issue #183) for the split-KV
    /// combine's reassociation, PLUS the (bit-exact, validated) GQA-group regrid on top -- see
    /// attention_f32.cu's combined-kernel header for the full correctness story. Off by default
    /// per this project's Correctness-then-Performance priority order.
    /// </summary>
    public static bool EnableAttentionGqaSplit { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_ATTN_GQA_SPLIT") == "1";

    /// <summary>
    /// Minimum <c>seqKv</c> before the combined kernel is worth its grid.sync + combine overhead
    /// -- same rationale as <see cref="AttentionSplitKvMinSeqKv"/>. Tunable; not read from an env
    /// var (only the on/off gate is).
    /// </summary>
    public static int AttentionGqaSplitMinSeqKv { get; set; } = 256;

    private static int EnvIntOrDefault(string envVar, int fallback)
    {
        var raw = Environment.GetEnvironmentVariable(envVar);
        return int.TryParse(raw, out int v) && v > 0 ? v : fallback;
    }

    /// <summary>
    /// Target total co-resident blocks for <see cref="ComputeAttentionKvSplit"/>'s occupancy
    /// term (<c>baseBlocks</c> is <c>numKvHeads</c> for the combined kernel). Default derived
    /// from an RTX-3060 sweep against the real Bonsai-27B shape (numKvHeads=4, headDim=256) --
    /// see the issue #197/#198 PR description for the sweep table. Override via
    /// <c>DOTLLM_CUDA_SPLIT_TARGET_BLOCKS</c> (kept permanently, like Vulkan kept its equivalent
    /// post-#347, so a different CUDA arch/GPU tier can be re-tuned without a native rebuild).
    /// </summary>
    private static readonly int AttnSplitTargetBlocks =
        EnvIntOrDefault("DOTLLM_CUDA_SPLIT_TARGET_BLOCKS", 32);

    /// <summary>
    /// Minimum KV rows per split before further splitting stops paying for its own grid.sync +
    /// combine overhead. Override via <c>DOTLLM_CUDA_SPLIT_MIN_KV</c>.
    /// </summary>
    /// <remarks>
    /// <b>Issue #219 fix (was 128):</b> at 128, this term was the BINDING clamp in
    /// <see cref="ComputeAttentionKvSplit"/> at real Bonsai-27B decode depths (seqKv~258-270),
    /// overriding <see cref="AttnSplitTargetBlocks"/>'s occupancy target entirely -- it forced
    /// <c>kv_split=3</c> (grid=12 blocks) when the occupancy term (<c>byOccupancy=8</c> for
    /// numKvHeads=4) and the co-residency ceiling (<c>maxSafeSplit=35</c>) both allowed far more.
    /// grid=12 is HALF the pre-split baseline's grid=24, i.e. the "fix" made grid fill worse, not
    /// better -- confirmed via <c>ncu --set full</c> (issue #199's finding, root-caused in #219):
    /// duration 174-176us, Achieved Occupancy 16.5-16.7% (statistically identical to the unsplit
    /// baseline's 16.6-16.8%), Waves/SM 0.09 (worse than baseline's 0.14).
    /// <para/>
    /// Lowering to 32 lets <c>byOccupancy</c> become the binding term at this shape/depth as the
    /// heuristic's own doc comment always intended (<c>S = clamp(TargetBlocks/baseBlocks, 1,
    /// ceil(seqKv/MinKvPerSplit))</c>, hard-clamped to <c>maxSafeSplit</c>) -- re-profiled
    /// (<c>ncu --set full</c>, same shape/depth): kv_split=8 (grid=32, now above the unsplit
    /// baseline's grid=24 as designed), duration 144-146us (~17% faster than the pre-fix 174-176us
    /// launches), Achieved Occupancy 18.7-19.2% (up from 16.5-16.7%), Waves/SM 0.23 (up from
    /// 0.09), Compute Throughput 15.7-15.8% (up from 9.3-9.4%).
    /// <para/>
    /// <b>This does NOT make the split kernel beat the plain unsplit path</b> at this shape/depth
    /// -- the fixed 144-146us launches are still ~37% slower than <c>attention_f32</c>'s
    /// 105-106us at the same seqKv (memory throughput only reaches 16.8-20.6% vs baseline's
    /// 44.6-45.0%; the cooperative-launch grid.sync()+combine overhead appears to dominate, not
    /// the intended K/V-read amortization). Pushing further (kv_split=16, grid=64, via
    /// <c>DOTLLM_CUDA_SPLIT_TARGET_BLOCKS=64</c> + this var at 16) raises Achieved Occupancy
    /// further (32-45%, avg ~38%) but duration is FLAT-TO-WORSE (148-150us) and Warp
    /// Cycles/Instruction regresses (28.5 vs 18.6-18.8 at kv_split=8) -- confirms occupancy is no
    /// longer the binding constraint past ~8 splits for this shape, so 32 (giving kv_split=8 at
    /// numKvHeads=4) is kept as the default rather than pushed further. Net: this fixes the
    /// heuristic to behave as documented (a real, ncu-validated improvement whenever
    /// <c>DOTLLM_ATTN_GQA_SPLIT=1</c> IS enabled), but the feature stays opt-in/default-OFF --
    /// even fixed, it does not beat the default path at this depth. Full data: issue #219.
    /// </remarks>
    private static readonly int AttnSplitMinKvPerSplit =
        EnvIntOrDefault("DOTLLM_CUDA_SPLIT_MIN_KV", 32);

    /// <summary>
    /// Occupancy-target split-count heuristic (issue #197), form ported from Vulkan's
    /// <c>VulkanSplitKvAttentionKernel.ComputeSplits</c> (issue #347's sweep) -- but the
    /// CONSTANTS are re-derived for CUDA, not copied: Vulkan's <c>TargetWorkgroups</c>/
    /// <c>MinKvPerSplit</c> were swept entirely on gfx1151 (Strix Halo) against a two-dispatch
    /// execution model with no co-residency constraint. CUDA's combined kernel is a single
    /// cooperative launch where ALL requested blocks must be co-resident simultaneously (a hard
    /// <c>cuLaunchCooperativeKernel</c> requirement), which the Vulkan formula has no equivalent
    /// clamp for -- that's exactly what <paramref name="maxSafeSplit"/> supplies here.
    /// <c>S = clamp(TargetBlocks/baseBlocks, 1, ceil(seqKv/MinKvPerSplit))</c>, then hard-clamped
    /// to <paramref name="maxSafeSplit"/>.
    /// </summary>
    /// <param name="seqKv">Cached KV length for this decode step.</param>
    /// <param name="baseBlocks">Grid.x base block count before splitting -- <c>numKvHeads</c> for
    /// the combined kernel.</param>
    /// <param name="maxSafeSplit">The real, GPU/shape-specific co-residency ceiling from
    /// <see cref="MaxSafeAttentionGqaSplit"/>. Hard clamp -- exceeding it is a CUDA launch error,
    /// not a soft perf regression.</param>
    public static int ComputeAttentionKvSplit(int seqKv, int baseBlocks, int maxSafeSplit)
    {
        if (seqKv <= 0 || baseBlocks <= 0 || maxSafeSplit <= 0) return 1;
        int byKv = (seqKv + AttnSplitMinKvPerSplit - 1) / AttnSplitMinKvPerSplit;
        int byOccupancy = Math.Max(1, AttnSplitTargetBlocks / baseBlocks);
        int s = Math.Min(byOccupancy, byKv);
        s = Math.Min(s, maxSafeSplit);
        return Math.Max(1, s);
    }

    /// <summary>
    /// True when <paramref name="numHeads"/>/<paramref name="numKvHeads"/> is a shape the
    /// combined kernel can handle at all: divides evenly (same convention
    /// <see cref="DotLLM.Cuda.CudaFlashAttention"/>'s <c>CanUse</c> gate already enforces -- no
    /// silent truncating-division mis-index) and the resulting group does not exceed
    /// <see cref="MaxGqaGroup"/>.
    /// </summary>
    public static bool IsGqaGroupShapeSupported(int numHeads, int numKvHeads)
    {
        if (numHeads <= 0 || numKvHeads <= 0 || numHeads % numKvHeads != 0) return false;
        int group = numHeads / numKvHeads;
        return group >= 1 && group <= MaxGqaGroup;
    }

    /// <summary>
    /// Queries (once per distinct (<paramref name="headDim"/>, group) pair, cached) the maximum
    /// safe <c>kv_split</c> for <see cref="LaunchAttentionF32GqaSplit"/> at this
    /// (numKvHeads, headDim) shape on THIS GPU -- i.e. the largest S such that
    /// <c>numKvHeads*S</c> blocks can be co-resident simultaneously (the same hard
    /// <c>cuLaunchCooperativeKernel</c> requirement <see cref="IsAttentionSplitKvSafe"/> already
    /// guards for the fixed-split kernel, generalized: this returns the ceiling itself, not a
    /// bool, so callers can feed it into <see cref="ComputeAttentionKvSplit"/>). Returns 0 if the
    /// kernel isn't loaded, cooperative launch isn't supported, or the shape doesn't fit even at
    /// split=1 -- callers must fall back to <see cref="LaunchAttentionF32SplitKv"/> or
    /// <see cref="LaunchAttentionF32"/> in that case.
    /// </summary>
    public int MaxSafeAttentionGqaSplit(int numKvHeads, int headDim, int group)
    {
        if (_attentionF32GqaSplitKvFunc == 0 || numKvHeads <= 0 || group <= 0) return 0;

        if (_attnGqaSplitMaxCoResidentGrid < 0
            || _attnGqaSplitCachedHeadDim != headDim
            || _attnGqaSplitCachedGroup != group)
        {
            CudaDriverApi.cuCtxGetDevice(out int device);
            int coopSupported = 0;
            CudaDriverApi.cuDeviceGetAttribute(out coopSupported,
                CudaDriverApi.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device);
            if (coopSupported == 0)
            {
                _attnGqaSplitMaxCoResidentGrid = 0;
            }
            else
            {
                CudaDriverApi.cuDeviceGetAttribute(out int numSms,
                    CudaDriverApi.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
                const int TileKv = 256;
                uint sharedBytesForQuery =
                    (uint)((group * headDim * 2 + group * TileKv + 32 + group * 2) * sizeof(float));
                int rc = CudaDriverApi.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    out int maxBlocksPerSm, _attentionF32GqaSplitKvFunc, BlockSize, sharedBytesForQuery);
                _attnGqaSplitMaxCoResidentGrid = rc == 0 ? numSms * maxBlocksPerSm : 0;
            }
            _attnGqaSplitCachedHeadDim = headDim;
            _attnGqaSplitCachedGroup = group;
        }

        if (_attnGqaSplitMaxCoResidentGrid <= 0) return 0;
        return _attnGqaSplitMaxCoResidentGrid / numKvHeads; // integer floor; 0 = unsafe at any split
    }

    /// <summary>
    /// OPT-IN, default-OFF combined GQA-group + split-KV kernel (issues #197 + #198),
    /// decode-only (<c>seqQ==1</c> implicit -- no seqQ parameter). Grid = <c>(numKvHeads,
    /// kvSplit)</c> using CUDA Cooperative Groups <c>grid.sync()</c> -- still exactly ONE kernel
    /// launch. Each block register-blocks the QK/PV loops across the GQA group of query heads
    /// sharing its KV head (see attention_f32.cu's header). Bit-exact per head vs
    /// <see cref="LaunchAttentionF32"/> at <c>kvSplit==1</c> (validated, not just asserted --
    /// see <c>CudaAttentionF32GqaSplitTests.cs</c>); inherits <see cref="LaunchAttentionF32SplitKv"/>'s
    /// existing reassociation tolerance at <c>kvSplit&gt;1</c>. Callers MUST have confirmed
    /// <see cref="IsGqaGroupShapeSupported"/> and clamped <paramref name="kvSplit"/> to
    /// <see cref="MaxSafeAttentionGqaSplit"/>'s result before calling (exceeding the
    /// cooperative-launch co-residency ceiling is a hard CUDA error).
    /// </summary>
    /// <param name="q">Device pointer to this step's query, <c>[numHeads, headDim]</c> (seqQ=1).</param>
    /// <param name="k">Device pointer to the cached keys, <c>[seqKv, numKvHeads, headDim]</c>.</param>
    /// <param name="v">Device pointer to the cached values, <c>[seqKv, numKvHeads, headDim]</c>.</param>
    /// <param name="output">Device pointer to the output, <c>[numHeads, headDim]</c>. Overwritten.</param>
    /// <param name="seqKv">Cached KV length (causal upper bound is <paramref name="positionOffset"/>).</param>
    /// <param name="numHeads">Number of query attention heads.</param>
    /// <param name="numKvHeads">Number of KV heads (GQA group = numHeads/numKvHeads).</param>
    /// <param name="headDim">Per-head dimension.</param>
    /// <param name="positionOffset">This step's query position (causal mask upper bound).</param>
    /// <param name="slidingWindow">Sliding window size, or 0 for full causal attention.</param>
    /// <param name="kvSplit">KV-dimension split factor -- see <see cref="ComputeAttentionKvSplit"/>.</param>
    /// <param name="partialMax">Scratch, <c>[numHeads, kvSplit]</c> floats.</param>
    /// <param name="partialSum">Scratch, <c>[numHeads, kvSplit]</c> floats.</param>
    /// <param name="partialOut">Scratch, <c>[numHeads, kvSplit, headDim]</c> floats.</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchAttentionF32GqaSplit(nint q, nint k, nint v, nint output,
                                     int seqKv, int numHeads, int numKvHeads, int headDim,
                                     int positionOffset, int slidingWindow, int kvSplit,
                                     nint partialMax, nint partialSum, nint partialOut, nint stream)
    {
        nint qArg = q, kArg = k, vArg = v, outArg = output;
        int skvArg = seqKv, nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int poArg = positionOffset, swArg = slidingWindow, ksArg = kvSplit;
        nint pmArg = partialMax, psArg = partialSum, poutArg = partialOut;

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &outArg,
                        &skvArg, &nhArg, &nkvArg, &hdArg,
                        &poArg, &swArg, &ksArg, &pmArg, &psArg, &poutArg};

        int group = numHeads / numKvHeads;
        const int TileKv = 256;
        uint sharedBytes =
            (uint)((group * headDim * 2 + group * TileKv + 32 + group * 2) * sizeof(float));

        CudaDriverApi.cuLaunchCooperativeKernel(_attentionF32GqaSplitKvFunc,
                (uint)numKvHeads, (uint)kvSplit, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args).ThrowOnError();
    }

    // ─── OPT-IN tensor-core (mma.sync) FP16 decode attention, composed with the GQA-group +
    // split-KV grid (issue #199 v2) ─────────────────────────────────────────────────────────
    //
    // Same grid shape as attention_f32_gqa_split_kv above -- (numKvHeads, kvSplit) via
    // cuLaunchCooperativeKernel -- but each block packs the `group` query heads sharing its
    // KV head into ONE mma.sync.m16n8k16 tile's M dimension instead of register-blocking them
    // (see attention_flash_mma_decode_gqa_split.cu's header for the full design and why this
    // keeps the kernel's STATIC shared-memory footprint group-independent, unlike the sibling
    // kernel's dynamic per-group shared arrays). Reads Q/K/V as FP16 (K/V straight from the
    // FP16 KV cache) and writes F32 output directly, same convention as v1
    // (attention_flash_mma_decode.cu, issue #199 v1, not merged).

    /// <summary>Block size (NUM_WARPS*32) the composed tensor-core decode kernel is compiled
    /// with -- MUST match <c>NUM_WARPS</c> in <c>attention_flash_mma_decode_gqa_split.cu</c>.</summary>
    public const int AttentionMmaDecodeGqaSplitBlockSize = 256;

    /// <summary>Head dimension the composed tensor-core decode kernel is compiled for
    /// (Bonsai-27B's qwen35moe shape) -- MUST match <c>HEAD_DIM</c> in
    /// <c>attention_flash_mma_decode_gqa_split.cu</c>.</summary>
    public const int AttentionMmaDecodeGqaSplitHeadDim = 256;

    /// <summary>
    /// True when the composed tensor-core decode kernel (issue #199 v2) is loaded
    /// (<c>attention_flash_mma_decode_gqa_split.ptx</c> present and the sm_86 module loaded
    /// successfully on this device). Presence alone does not mean it's safe to launch for a
    /// given shape -- call <see cref="MaxSafeAttentionMmaDecodeGqaSplit"/> first. See
    /// <see cref="DotLLM.Cuda.CudaAttentionMmaDecodeGqaSplit"/> for the gating/dispatch wrapper.
    /// </summary>
    public bool HasAttentionMmaDecodeGqaSplit => _attentionMmaDecodeGqaSplitFunc != 0;

    /// <summary>
    /// Queries (once per distinct <paramref name="group"/>, cached) the maximum safe
    /// <c>kvSplit</c> for <see cref="LaunchAttentionMmaDecodeGqaSplit"/> at this
    /// (numKvHeads, group) shape on THIS GPU -- i.e. the largest S such that
    /// <c>numKvHeads*S</c> blocks can be co-resident simultaneously (the same hard
    /// <c>cuLaunchCooperativeKernel</c> requirement <see cref="MaxSafeAttentionGqaSplit"/>
    /// already guards for the sibling FP32 kernel). Unlike that kernel, this one's shared
    /// memory is STATIC and group-independent (see the .cu file's header), so the occupancy
    /// query passes <c>dynamicSMemSize=0</c> -- the driver already knows the static footprint
    /// from the compiled module. <paramref name="headDim"/> is accepted for API symmetry with
    /// <see cref="MaxSafeAttentionGqaSplit"/> but is not used in the query (the kernel is
    /// compiled for a single fixed <see cref="AttentionMmaDecodeGqaSplitHeadDim"/>). Returns 0
    /// if the kernel isn't loaded, cooperative launch isn't supported, or the shape doesn't
    /// fit even at split=1.
    /// </summary>
    public int MaxSafeAttentionMmaDecodeGqaSplit(int numKvHeads, int headDim, int group)
    {
        if (_attentionMmaDecodeGqaSplitFunc == 0 || numKvHeads <= 0 || group <= 0) return 0;

        if (UseMmaDecodeV2)
        {
            if (_attnMmaDecodeGqaSplitV2MaxCoResidentGrid < 0)
                _attnMmaDecodeGqaSplitV2MaxCoResidentGrid = QueryCoResidentGrid(_attentionMmaDecodeGqaSplitV2Func);
            return _attnMmaDecodeGqaSplitV2MaxCoResidentGrid <= 0
                ? 0 : _attnMmaDecodeGqaSplitV2MaxCoResidentGrid / numKvHeads;
        }

        if (_attnMmaDecodeGqaSplitMaxCoResidentGrid < 0 || _attnMmaDecodeGqaSplitCachedGroup != group)
        {
            CudaDriverApi.cuCtxGetDevice(out int device);
            int coopSupported = 0;
            CudaDriverApi.cuDeviceGetAttribute(out coopSupported,
                CudaDriverApi.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device);
            if (coopSupported == 0)
            {
                _attnMmaDecodeGqaSplitMaxCoResidentGrid = 0;
            }
            else
            {
                CudaDriverApi.cuDeviceGetAttribute(out int numSms,
                    CudaDriverApi.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
                int rc = CudaDriverApi.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    out int maxBlocksPerSm, _attentionMmaDecodeGqaSplitFunc,
                    AttentionMmaDecodeGqaSplitBlockSize, dynamicSMemSize: 0);
                _attnMmaDecodeGqaSplitMaxCoResidentGrid = rc == 0 ? numSms * maxBlocksPerSm : 0;
            }
            _attnMmaDecodeGqaSplitCachedGroup = group;
        }

        if (_attnMmaDecodeGqaSplitMaxCoResidentGrid <= 0) return 0;
        return _attnMmaDecodeGqaSplitMaxCoResidentGrid / numKvHeads; // integer floor; 0 = unsafe at any split
    }

    private int QueryCoResidentGrid(nint func)
    {
        CudaDriverApi.cuCtxGetDevice(out int device);
        CudaDriverApi.cuDeviceGetAttribute(out int coopSupported,
            CudaDriverApi.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device);
        if (coopSupported == 0) return 0;
        CudaDriverApi.cuDeviceGetAttribute(out int numSms,
            CudaDriverApi.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
        int rc = CudaDriverApi.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            out int maxBlocksPerSm, func, AttentionMmaDecodeGqaSplitBlockSize, dynamicSMemSize: 0);
        return rc == 0 ? numSms * maxBlocksPerSm : 0;
    }

    /// <summary>True when the v2 fused quantized-KV kernel for this K/V pair is loaded AND v2 is selected (issue #988).</summary>
    public bool HasAttentionMmaDecodeKvqV2(KvCacheDType kDtype, KvCacheDType vDtype)
    {
        int i = KvqIndex(kDtype, vDtype);
        return i >= 0 && UseMmaDecodeKvqV2(i);
    }

    /// <summary>True when the v2 decode kernel (issue #988) is loaded AND selected.</summary>
    public bool MmaDecodeV2Active => UseMmaDecodeV2;

    /// <summary>
    /// Minimum KV rows per split for the v2 kernel (8 warps x 16-key tiles = 128 keys keeps every
    /// warp busy). <c>DOTLLM_ATTN_MMA_V2_MIN_KV</c> overrides.
    /// </summary>
    private static readonly int MmaV2MinKvPerSplit = EnvIntOrDefault("DOTLLM_ATTN_MMA_V2_MIN_KV", 128);

    /// <summary>
    /// kvSplit for the v2 decode kernels: <c>clamp(ceil(seqKv / MmaV2MinKvPerSplit), 1, maxSafe)</c>.
    /// v2 blocks are independent warp streams (no per-tile barrier), so the split only has to
    /// fill the SMs, not hide sync latency like v1's heuristic assumes.
    /// </summary>
    public static int ComputeAttentionMmaV2KvSplit(int seqKv, int maxSafeSplit)
    {
        if (seqKv <= 0 || maxSafeSplit <= 0) return 1;
        int byKv = (seqKv + MmaV2MinKvPerSplit - 1) / MmaV2MinKvPerSplit;
        return Math.Max(1, Math.Min(byKv, maxSafeSplit));
    }

    /// <summary>
    /// OPT-IN, default-OFF composed tensor-core decode kernel (issue #199 v2), decode-only
    /// (<c>seqQ==1</c> implicit). Grid = <c>(numKvHeads, kvSplit)</c> using CUDA Cooperative
    /// Groups <c>grid.sync()</c> -- still exactly ONE kernel launch, same shape and combine
    /// algebra as <see cref="LaunchAttentionF32GqaSplit"/> (ported verbatim -- see the .cu
    /// file's header). Callers MUST have confirmed <see cref="CudaKernels.IsGqaGroupShapeSupported"/>
    /// and clamped <paramref name="kvSplit"/> to <see cref="MaxSafeAttentionMmaDecodeGqaSplit"/>'s
    /// result before calling (exceeding the cooperative-launch co-residency ceiling is a hard
    /// CUDA error).
    /// </summary>
    /// <param name="q">Device pointer to this step's query, FP16, <c>[numHeads, headDim]</c> (seqQ=1).</param>
    /// <param name="k">Device pointer to the FP16 KV cache's keys, <c>[seqKv, numKvHeads, headDim]</c>.</param>
    /// <param name="v">Device pointer to the FP16 KV cache's values, <c>[seqKv, numKvHeads, headDim]</c>.</param>
    /// <param name="output">Device pointer to the F32 output, <c>[numHeads, headDim]</c>. Overwritten.</param>
    /// <param name="seqKv">Cached KV length.</param>
    /// <param name="numHeads">Number of query attention heads.</param>
    /// <param name="numKvHeads">Number of KV heads (GQA group = numHeads/numKvHeads).</param>
    /// <param name="kvSplit">KV-dimension split factor -- see <see cref="ComputeAttentionKvSplit"/>.</param>
    /// <param name="partialMax">Scratch, <c>[numHeads, kvSplit]</c> floats.</param>
    /// <param name="partialSum">Scratch, <c>[numHeads, kvSplit]</c> floats.</param>
    /// <param name="partialOut">Scratch, <c>[numHeads, kvSplit, headDim]</c> floats.</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchAttentionMmaDecodeGqaSplit(nint q, nint k, nint v, nint output,
        int seqKv, int numHeads, int numKvHeads, int kvSplit,
        nint partialMax, nint partialSum, nint partialOut, nint stream)
    {
        nint qArg = q, kArg = k, vArg = v, outArg = output;
        int skvArg = seqKv, nhArg = numHeads, nkvArg = numKvHeads, ksArg = kvSplit;
        float scArg = 1.0f / MathF.Sqrt(AttentionMmaDecodeGqaSplitHeadDim);
        nint pmArg = partialMax, psArg = partialSum, poutArg = partialOut;

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &outArg,
                        &skvArg, &nhArg, &nkvArg, &scArg, &ksArg, &pmArg, &psArg, &poutArg};

        CudaDriverApi.cuLaunchCooperativeKernel(ActiveMmaDecodeFunc,
                (uint)numKvHeads, (uint)kvSplit, 1, AttentionMmaDecodeGqaSplitBlockSize, 1, 1,
                0, stream, (nint)args).ThrowOnError();
    }


    private static int KvqIndex(KvCacheDType k, KvCacheDType v) => (k, v) switch
    {
        (KvCacheDType.Q8_0, KvCacheDType.Q8_0) => 0,
        (KvCacheDType.Q4_0, KvCacheDType.Q4_0) => 1,
        (KvCacheDType.Q8_0, KvCacheDType.Q4_0) => 2,
        (KvCacheDType.Q4_0, KvCacheDType.Q8_0) => 3,
        _ => -1,
    };

    /// <summary>True when the fused quantized-KV mma decode kernel for this K/V format pair is loaded (issue #956).</summary>
    public bool HasAttentionMmaDecodeKvq(KvCacheDType kDtype, KvCacheDType vDtype)
    {
        int i = KvqIndex(kDtype, vDtype);
        return i >= 0 && _attentionMmaDecodeKvqFuncs[i] != 0;
    }

    /// <summary>
    /// Cooperative co-residency ceiling (max safe kvSplit) for the fused quantized-KV kernel, using ITS
    /// OWN occupancy (its register count differs from the F16 kernel's). 0 = unsupported/unsafe.
    /// </summary>
    public int MaxSafeAttentionMmaDecodeKvq(int numKvHeads, KvCacheDType kDtype, KvCacheDType vDtype)
    {
        int idx = KvqIndex(kDtype, vDtype);
        if (idx < 0 || _attentionMmaDecodeKvqFuncs[idx] == 0 || numKvHeads <= 0) return 0;

        if (UseMmaDecodeKvqV2(idx))
        {
            if (_attentionMmaDecodeKvqV2MaxCoResident[idx] < 0)
                _attentionMmaDecodeKvqV2MaxCoResident[idx] = QueryCoResidentGrid(_attentionMmaDecodeKvqV2Funcs[idx]);
            int g2 = _attentionMmaDecodeKvqV2MaxCoResident[idx];
            return g2 <= 0 ? 0 : g2 / numKvHeads;
        }

        if (_attentionMmaDecodeKvqMaxCoResident[idx] < 0)
        {
            CudaDriverApi.cuCtxGetDevice(out int device);
            CudaDriverApi.cuDeviceGetAttribute(out int coopSupported,
                CudaDriverApi.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device);
            if (coopSupported == 0)
            {
                _attentionMmaDecodeKvqMaxCoResident[idx] = 0;
            }
            else
            {
                CudaDriverApi.cuDeviceGetAttribute(out int numSms,
                    CudaDriverApi.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
                int rc = CudaDriverApi.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    out int maxBlocksPerSm, _attentionMmaDecodeKvqFuncs[idx],
                    AttentionMmaDecodeGqaSplitBlockSize, dynamicSMemSize: 0);
                _attentionMmaDecodeKvqMaxCoResident[idx] = rc == 0 ? numSms * maxBlocksPerSm : 0;
            }
        }
        int grid = _attentionMmaDecodeKvqMaxCoResident[idx];
        return grid <= 0 ? 0 : grid / numKvHeads;
    }

    /// <summary>
    /// Fused quantized-KV variant of <see cref="LaunchAttentionMmaDecodeGqaSplit"/> (issue #956):
    /// <paramref name="k"/>/<paramref name="v"/> are KV-format Q8_0/Q4_0 block bytes
    /// (<c>[seqKv, numKvHeads*headDim]</c> logical elements) read in-kernel, bit-identical to
    /// dequantizing into F16 first. <paramref name="kvSplit"/> must be clamped to
    /// <see cref="MaxSafeAttentionMmaDecodeKvq"/>.
    /// </summary>
    public void LaunchAttentionMmaDecodeGqaSplitKvq(nint q, nint k, nint v,
        KvCacheDType kDtype, KvCacheDType vDtype, nint output,
        int seqKv, int numHeads, int numKvHeads, int kvSplit,
        nint partialMax, nint partialSum, nint partialOut, nint stream)
    {
        int idx = KvqIndex(kDtype, vDtype);
        if (idx < 0 || _attentionMmaDecodeKvqFuncs[idx] == 0)
            throw new InvalidOperationException($"Fused KV decode kernel for {kDtype}/{vDtype} is not loaded.");

        nint qArg = q, kArg = k, vArg = v, outArg = output;
        int skvArg = seqKv, nhArg = numHeads, nkvArg = numKvHeads, ksArg = kvSplit;
        float scArg = 1.0f / MathF.Sqrt(AttentionMmaDecodeGqaSplitHeadDim);
        nint pmArg = partialMax, psArg = partialSum, poutArg = partialOut;

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &outArg,
                        &skvArg, &nhArg, &nkvArg, &scArg, &ksArg, &pmArg, &psArg, &poutArg};

        nint kvqFunc = UseMmaDecodeKvqV2(idx) ? _attentionMmaDecodeKvqV2Funcs[idx] : _attentionMmaDecodeKvqFuncs[idx];
        CudaDriverApi.cuLaunchCooperativeKernel(kvqFunc,
                (uint)numKvHeads, (uint)kvSplit, 1, AttentionMmaDecodeGqaSplitBlockSize, 1, 1,
                0, stream, (nint)args).ThrowOnError();
    }

    /// <summary>FP32 SwiGLU: out = SiLU(gate) * up, all FP32.</summary>
    public void LaunchSwiGLUF32(nint gate, nint up, nint output,
                                  int n, int seqLen, nint stream)
    {
        nint gateArg = gate, upArg = up, outArg = output;
        int nArg = n, slArg = seqLen;

        void** args = stackalloc void*[] {&gateArg, &upArg, &outArg, &nArg, &slArg};
        uint gridDim = (uint)((n * seqLen + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_swigluF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// FP32 BitNet-MoE gate activation: <c>out = relu(gate)^2 * up</c> (issue #246). Replaces
    /// <see cref="LaunchSwiGLUF32"/> for ternary I2_S expert bodies — same launch shape (one
    /// thread per element, grid-strided over <c>n * seqLen</c>).
    /// </summary>
    public void LaunchReLU2GLUF32(nint gate, nint up, nint output,
                                    int n, int seqLen, nint stream)
    {
        nint gateArg = gate, upArg = up, outArg = output;
        int nArg = n, slArg = seqLen;

        void** args = stackalloc void*[] {&gateArg, &upArg, &outArg, &nArg, &slArg};
        uint gridDim = (uint)((n * seqLen + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_relu2GluF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>FP32 bias add: output_f32[i] += bias_f16[i % dim].</summary>
    public void LaunchBiasAddF32(nint output, nint biasF16, int dim, int seqLen, nint stream)
    {
        nint outArg = output, biasArg = biasF16;
        int dimArg = dim, slArg = seqLen;

        void** args = stackalloc void*[] {&outArg, &biasArg, &dimArg, &slArg};
        uint gridDim = (uint)((dim * seqLen + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_biasAddF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>FP32 per-head RmsNorm: FP32 data, FP16 weight.</summary>
    public void LaunchPerHeadRmsNormF32(nint qk, nint weightF16, float eps,
                                          int numHeads, int headDim, int seqLen, nint stream)
    {
        nint qkArg = qk, wArg = weightF16;
        float epsArg = eps;
        int nhArg = numHeads, hdArg = headDim, slArg = seqLen;

        void** args = stackalloc void*[] {&qkArg, &wArg, &epsArg, &nhArg, &hdArg, &slArg};

        CudaDriverApi.cuLaunchKernel(_perHeadRmsNormF32Func,
                (uint)(seqLen * numHeads), 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Per-group F32 RmsNorm (NVIDIA Nemotron-H Mamba2 SSM output norm). Each group has
    /// its own weight slice — unlike <see cref="LaunchPerHeadRmsNormF32"/>'s single shared weight
    /// array. See native/kernels/group_rmsnorm.cu.</summary>
    /// <param name="x">Device pointer, <c>[seqLen, nGroup, groupDim]</c> F32, normalized in place.</param>
    /// <param name="weight">Device pointer, <c>[nGroup, groupDim]</c> F32 (== ssm_norm.weight).</param>
    /// <param name="eps">Variance epsilon added before the reciprocal square root.</param>
    /// <param name="seqLen">Number of tokens (rows) in <paramref name="x"/>.</param>
    /// <param name="nGroup">Number of SSM groups (grid.x == seqLen * nGroup).</param>
    /// <param name="groupDim">Elements per group (== d_inner / nGroup).</param>
    /// <param name="stream">CUDA stream to launch on.</param>
    public void LaunchGroupRmsNormF32(nint x, nint weight, float eps,
                                        int seqLen, int nGroup, int groupDim, nint stream)
    {
        nint xArg = x, wArg = weight;
        float epsArg = eps;
        int slArg = seqLen, ngArg = nGroup, gdArg = groupDim;

        void** args = stackalloc void*[] {&xArg, &wArg, &epsArg, &slArg, &ngArg, &gdArg};

        CudaDriverApi.cuLaunchKernel(_groupRmsNormF32Func,
                (uint)(seqLen * nGroup), 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    // ── Gemma-4 (DiffusionGemma AR) F32 launchers ────────────────────────────

    /// <summary>
    /// In-place Q8_0 round-trip of an F32 activation buffer <c>[rows, k]</c>:
    /// per 32-block, quantize to Q8_0 (FP16 block scale, round-nearest-even,
    /// clamp ±127) then dequantize back to F32. Reproduces the CPU oracle's
    /// on-the-fly activation quantization for Q8_0-weight GEMMs so the gemma4
    /// F32 forward stays within parity tolerance of <c>MatMul.GemmQ8_0</c>.
    /// Requires <c>k % 32 == 0</c> (gemma4 K dims always satisfy this).
    /// </summary>
    public void LaunchQuantizeActivationQ8_0RoundtripF32(nint xF32, int k, int rows, nint stream)
    {
        if ((k & 31) != 0) return; // CPU only quantizes whole 32-blocks
        nint xArg = xF32;
        int kArg = k, rowsArg = rows;
        void** args = stackalloc void*[] {&xArg, &kArg, &rowsArg};
        long nb = (long)rows * (k / 32);
        CudaDriverApi.cuLaunchKernel(_quantizeActQ8_0RoundtripF32Func,
                (uint)nb, 1, 1, 32, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>FP32 GeGLU (tanh-approx GELU): out = gelu_tanh(gate) * up.</summary>
    public void LaunchGeGLUTanhF32(nint gate, nint up, nint output,
                                     int n, int seqLen, nint stream)
    {
        nint gateArg = gate, upArg = up, outArg = output;
        int nArg = n, slArg = seqLen;

        void** args = stackalloc void*[] {&gateArg, &upArg, &outArg, &nArg, &slArg};
        uint gridDim = (uint)(((long)n * seqLen + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_gegluTanhF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Partial NeoX RoPE (FP32, in place on Q and K). Rotates the leading
    /// <paramref name="rotatedPairs"/> pairs of each head, coupling
    /// <c>(vec[i], vec[i + headDim/2])</c>; freq base over the full
    /// <paramref name="headDim"/>. Mirrors <c>RoPE.ExecutePartialNeoX</c>.
    /// </summary>
    public void LaunchRoPEF32PartialNeoX(nint q, nint k, nint positions,
                                           int seqLen, int numHeads, int numKvHeads,
                                           int headDim, int rotatedPairs, float theta, nint stream)
    {
        nint qArg = q, kArg = k, posArg = positions;
        int slArg = seqLen, nhArg = numHeads, nkvArg = numKvHeads;
        int hdArg = headDim, rpArg = rotatedPairs;
        float thetaArg = theta;

        void** args = stackalloc void*[] {&qArg, &kArg, &posArg, &slArg, &nhArg, &nkvArg,
                        &hdArg, &rpArg, &thetaArg};

        int totalPairs = seqLen * Math.Max(numHeads, numKvHeads) * rotatedPairs;
        uint gridDim = (uint)((totalPairs + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_ropeF32PartialNeoxFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>In-place FP32 scalar multiply: x[i] *= scale (layer_output_scale).</summary>
    public void LaunchScaleInplaceF32(nint x, int n, float scale, nint stream)
    {
        nint xArg = x;
        int nArg = n;
        float scaleArg = scale;

        void** args = stackalloc void*[] {&xArg, &nArg, &scaleArg};
        uint gridDim = (uint)((n + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_scaleInplaceF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// FP32 weight-less per-row RMSNorm (unit gamma). One block per row;
    /// <paramref name="rows"/> rows of width <paramref name="n"/>. Used for the
    /// gemma4 weight-less V-norm with one row per (token, kv-head).
    /// </summary>
    public void LaunchRmsNormWeightlessF32(nint input, nint output,
                                             int n, float eps, int rows, nint stream)
    {
        nint inputArg = input, outputArg = output;
        int nArg = n;
        float epsArg = eps;

        void** args = stackalloc void*[] {&inputArg, &outputArg, &nArg, &epsArg};
        CudaDriverApi.cuLaunchKernel(_rmsnormWeightlessF32Func,
                (uint)rows, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>In-place FP32 final-logit soft-capping: x[i] = cap * tanh(x[i] / cap).</summary>
    public void LaunchSoftcapInplaceF32(nint x, int n, float cap, nint stream)
    {
        nint xArg = x;
        int nArg = n;
        float capArg = cap;

        void** args = stackalloc void*[] {&xArg, &nArg, &capArg};
        uint gridDim = (uint)((n + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_softcapInplaceF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Gemma-4 top-k renorm with the 6.1e-5 denominator clamp:
    /// <c>w[i] *= 1 / max(Σ w, 2^-14)</c>. One block per token.
    /// </summary>
    public void LaunchMoeRenormTopkClampedF32(nint topkWeight, int seqLen, int topK, nint stream)
    {
        nint wArg = topkWeight;
        int slArg = seqLen, kArg = topK;

        void** args = stackalloc void*[] {&wArg, &slArg, &kArg};
        CudaDriverApi.cuLaunchKernel(_moeRenormTopkClampedF32Func,
                (uint)seqLen, 1, 1, 32, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Depthwise causal 1-D convolution (FP32). Bit-perfect port of the CPU
    /// <c>Conv1dCausal.ExecuteScalar</c> reference.
    /// </summary>
    /// <param name="input">
    /// Device pointer to <c>[d_conv-1+seqLen, channels]</c> FP32 input, row-major.
    /// Caller must prepend the cached <c>conv_state</c> (d_conv-1 rows) before
    /// the new activations.
    /// </param>
    /// <param name="weight">
    /// Device pointer to <c>[d_conv, channels]</c> FP32 weight in GGUF
    /// channel-major layout: element (k, c) at <c>c * d_conv + k</c>.
    /// </param>
    /// <param name="bias">
    /// Device pointer to per-channel FP32 bias (<c>channels</c> elements). Pass
    /// a zero-filled buffer when the model has no bias — the add is unconditional.
    /// </param>
    /// <param name="output">
    /// Device pointer to <c>[seqLen, channels]</c> FP32 output, row-major.
    /// </param>
    /// <param name="dConv">Convolution kernel width (4 for Qwen3MoeHybrid).</param>
    /// <param name="channels">Number of channels (depthwise width).</param>
    /// <param name="seqLen">Number of output time steps.</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchConv1dCausalF32(nint input, nint weight, nint bias, nint output,
                                        int dConv, int channels, int seqLen, nint stream)
    {
        nint inArg = input, wArg = weight, bArg = bias, outArg = output;
        int dcArg = dConv, chArg = channels, slArg = seqLen;

        void** args = stackalloc void*[] {&inArg, &wArg, &bArg, &outArg,
                        &dcArg, &chArg, &slArg};

        int total = seqLen * channels;
        uint gridDim = (uint)((total + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_conv1dCausalF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// True when the fused decode-time causal-conv1d kernel
    /// (<see cref="LaunchGdnConv1dCausalDecodeF32"/>) is loaded. When false, callers must fall
    /// back to the general <see cref="LaunchConv1dCausalF32"/> path (state/qkv concat memcpy,
    /// conv1d, <see cref="LaunchSiluF32"/>, trailing-state extract memcpy — 5 launches).
    /// </summary>
    public bool HasGdnConv1dCausalDecodeF32 => _gdnConv1dCausalDecodeF32Func != 0;

    /// <summary>
    /// Fused decode-time (single new row, <c>seqLen==1</c>) causal conv1d + SiLU + rolling
    /// conv-state update — issue #168. Reads <paramref name="state"/> (the existing
    /// <c>[(dConv-1), channels]</c> rolling history) and <paramref name="qkvIn"/> (the one new
    /// pre-conv row) directly — no physical <c>[state; qkv]</c> concat buffer — computes the
    /// causal conv1d output, applies SiLU in place, and writes the shifted trailing state back
    /// into <paramref name="state"/>. Replaces the general path's 3
    /// <c>cuMemcpyDtoDAsync</c> launches (concat-in ×2, trailing-state-extract ×1) + separate
    /// <see cref="LaunchConv1dCausalF32"/> + <see cref="LaunchSiluF32"/> — 5 launches down to 1
    /// — for the decode (<c>seqLen==1</c>) case only; prefill (<c>seqLen&gt;1</c>) keeps using
    /// the general path.
    /// </summary>
    /// <remarks>
    /// <paramref name="state"/> is read AND written in place (safe — see the kernel's own header
    /// comment in <c>conv1d_causal.cu</c> for the per-channel-ownership aliasing argument).
    /// <paramref name="qkvOut"/> may alias <paramref name="qkvIn"/> (also safe, same argument).
    /// Bit-exact vs. the general path's (memcpy → conv1d_causal_f32 → silu_f32 → memcpy)
    /// sequence for <c>seqLen==1</c> — same accumulation order, same SiLU formula, compiled from
    /// the same <c>-fmad=false</c> translation unit.
    /// </remarks>
    /// <param name="state">Device pointer to <c>[(dConv-1), channels]</c> FP32 rolling conv state, in/out.</param>
    /// <param name="qkvIn">Device pointer to the new <c>[channels]</c> FP32 pre-conv row.</param>
    /// <param name="weight">Device pointer to <c>[channels, dConv]</c> FP32 weight (GGUF channel-major layout).</param>
    /// <param name="bias">Device pointer to per-channel FP32 bias (<c>channels</c> elements).</param>
    /// <param name="qkvOut">Device pointer to <c>[channels]</c> FP32 output (SiLU(conv output)); may alias <paramref name="qkvIn"/>.</param>
    /// <param name="dConv">Convolution kernel width (4 for Qwen3HybridDense/Qwen3MoeHybrid).</param>
    /// <param name="channels">Number of channels (depthwise width).</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchGdnConv1dCausalDecodeF32(nint state, nint qkvIn, nint weight, nint bias,
                                                 nint qkvOut, int dConv, int channels, nint stream)
    {
        nint stArg = state, qiArg = qkvIn, wArg = weight, bArg = bias, qoArg = qkvOut;
        int dcArg = dConv, chArg = channels;

        void** args = stackalloc void*[] {&stArg, &qiArg, &wArg, &bArg, &qoArg, &dcArg, &chArg};

        uint gridDim = (uint)((channels + BlockSize - 1) / BlockSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_gdnConv1dCausalDecodeF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when <see cref="LaunchGdnScanReplayF32"/> is available (issue #1194; needs a PTX that has it).</summary>
    public bool HasGdnScanReplayF32 => _gdnScanReplayF32D128Func != 0;

    /// <summary>
    /// Rebuilds the GDN state after <paramref name="rows"/> tokens from the state before them (issue #1194): bit-identical to
    /// <paramref name="rows"/> launches of <see cref="LaunchGdnScanStepF32"/> on the same k / v / g / beta, minus the read-out, with
    /// each column held in registers across the rows. <c>dState</c> must be 128.
    /// </summary>
    /// <param name="state">Device pointer, <c>[nVHead, 128, 128]</c> F32: receives the state after the rows.</param>
    /// <param name="source">Device pointer to the state before the rows (same shape); may equal <paramref name="state"/>.</param>
    /// <param name="k">Device pointer, <c>[rows, nKHead, 128]</c> L2-normalised keys.</param>
    /// <param name="v">Device pointer, <c>[rows, nVHead, 128]</c> values.</param>
    /// <param name="g">Device pointer, <c>[rows, nVHead]</c> decays.</param>
    /// <param name="beta">Device pointer, <c>[rows, nVHead]</c> write gates.</param>
    /// <param name="rows">Tokens to replay (&gt;= 1).</param>
    /// <param name="nVHead">Value heads.</param>
    /// <param name="nKHead">Key heads (value head <c>vh</c> uses key head <c>vh % nKHead</c>).</param>
    /// <param name="dState">Per-head state dimension; only 128 is compiled.</param>
    /// <param name="stream">CUDA stream handle.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="dState"/> is not 128 or <paramref name="rows"/> is below 1.</exception>
    public void LaunchGdnScanReplayF32(nint state, nint source, nint k, nint v, nint g, nint beta,
                                       int rows, int nVHead, int nKHead, int dState, nint stream)
    {
        if (dState != 128) throw new ArgumentOutOfRangeException(nameof(dState), $"dState={dState}; only gdn_scan_replay_f32_d128 is compiled.");
        if (rows < 1) throw new ArgumentOutOfRangeException(nameof(rows));
        nint sArg = state, srcArg = source, kArg = k, vArg = v, gArg = g, bArg = beta;
        int rowsArg = rows, nvArg = nVHead, nkArg = nKHead;
        void** args = stackalloc void*[] { &sArg, &srcArg, &kArg, &vArg, &gArg, &bArg, &rowsArg, &nvArg, &nkArg };
        CudaDriverApi.cuLaunchKernel(_gdnScanReplayF32D128Func,
                (uint)nVHead, 1, 1, 128, 1, 1,
                128 * sizeof(float), stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Whether <see cref="LaunchGdnScanMultiF32"/> can run a <paramref name="dState"/>-wide scan:
    /// the kernel is loaded (a stale pre-#1222 PTX lacks it) and <paramref name="dState"/> is 128.
    /// </summary>
    /// <param name="dState">Per-head state dimension.</param>
    /// <returns><see langword="true"/> when the multi-token kernel covers this shape.</returns>
    public bool CanGdnScanMultiF32(int dState) => _gdnScanMultiF32Func != 0 && dState == 128;

    /// <summary>
    /// Gated DeltaNet recurrence over <paramref name="seqLen"/> contiguous tokens in ONE launch
    /// (issue #1222). Each thread keeps its state column in registers for the whole sequence, so
    /// the state is read and written once instead of four passes per token, and a prefill no longer
    /// pays one launch per token. Bit-identical to <paramref name="seqLen"/> calls of
    /// <see cref="LaunchGdnScanStepF32"/> on the same buffers.
    /// </summary>
    /// <param name="state">Device pointer to <c>[nVHead, 128, 128]</c> FP32 state, updated in place (read only when <paramref name="writeState"/> is false).</param>
    /// <param name="q">Device pointer to <c>[seqLen, nKHead, 128]</c> L2-normalised queries.</param>
    /// <param name="k">Device pointer to <c>[seqLen, nKHead, 128]</c> L2-normalised keys.</param>
    /// <param name="v">Device pointer to <c>[seqLen, nVHead, 128]</c> values.</param>
    /// <param name="g">Device pointer to <c>[seqLen, nVHead]</c> decay scalars.</param>
    /// <param name="beta">Device pointer to <c>[seqLen, nVHead]</c> write gates.</param>
    /// <param name="output">Device pointer to <c>[seqLen, nVHead, 128]</c> output, overwritten.</param>
    /// <param name="nVHead">Number of value heads.</param>
    /// <param name="nKHead">Number of key heads (tiled broadcast, <c>kh = vh % nKHead</c>).</param>
    /// <param name="seqLen">Number of tokens.</param>
    /// <param name="stream">CUDA stream handle.</param>
    /// <param name="writeState">
    /// False (#1194 read-only speculative verify): emit the outputs but leave <paramref name="state"/> untouched; the accepted rows are
    /// replayed into it afterwards with <see cref="LaunchGdnScanReplayF32"/>.
    /// </param>
    public void LaunchGdnScanMultiF32(nint state, nint q, nint k, nint v, nint g, nint beta, nint output,
                                      int nVHead, int nKHead, int seqLen, nint stream, bool writeState = true)
    {
        nint sArg = state, qArg = q, kArg = k, vArg = v, gArg = g, bArg = beta, oArg = output;
        int nvArg = nVHead, nkArg = nKHead, slArg = seqLen, wsArg = writeState ? 1 : 0;
        void** args = stackalloc void*[] { &sArg, &qArg, &kArg, &vArg, &gArg, &bArg, &oArg, &nvArg, &nkArg, &slArg, &wsArg };
        CudaDriverApi.cuLaunchKernel(_gdnScanMultiF32Func,
                (uint)nVHead, 1, 1, 128, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Gated DeltaNet (GDN) recurrence — one token step. Bit-perfect port of the
    /// CPU <c>GatedDeltaNetScan.Execute</c> per-token inner body. The host loops
    /// over <c>seqLen</c> and calls this once per token, advancing the
    /// <paramref name="qT"/>/<paramref name="kT"/>/<paramref name="vT"/>/<paramref name="gT"/>/<paramref name="betaT"/>/<paramref name="outputT"/>
    /// pointers by one token-stride per call. The recurrence on <paramref name="state"/>
    /// flows automatically through the in-place update.
    /// </summary>
    /// <param name="state">
    /// Device pointer to <c>[nVHead, dState, dState]</c> FP32 state matrix
    /// (row-major: <c>S[vh, row, col]</c>, row = key dim, col = value dim).
    /// Updated in place.
    /// </param>
    /// <param name="qT">Device pointer to this token's Q vectors, <c>[nKHead, dState]</c>. Caller must have L2-normalised per head.</param>
    /// <param name="kT">Device pointer to this token's K vectors, <c>[nKHead, dState]</c>. Caller must have L2-normalised per head.</param>
    /// <param name="vT">Device pointer to this token's V vectors, <c>[nVHead, dState]</c>.</param>
    /// <param name="gT">Device pointer to this token's per-head decay scalars, <c>[nVHead]</c>.</param>
    /// <param name="betaT">Device pointer to this token's per-head write-gate scalars, <c>[nVHead]</c>.</param>
    /// <param name="outputT">Device pointer to this token's output, <c>[nVHead, dState]</c>. Overwritten.</param>
    /// <param name="nVHead">Number of value heads.</param>
    /// <param name="nKHead">Number of key heads (must divide <paramref name="nVHead"/> evenly).</param>
    /// <param name="dState">
    /// Per-head state dimension. The kernel launches with <c>blockDim.x == dState</c>
    /// and is compiled with <c>__launch_bounds__(128)</c>, so the upper bound is
    /// 128 — the universal Qwen3MoeHybrid configuration. Larger <c>dState</c> would
    /// fail launch validation; this method throws on out-of-range values rather than
    /// silently failing inside <c>cuLaunchKernel</c>.
    /// </param>
    /// <param name="stream">CUDA stream handle.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when <paramref name="dState"/> is outside (0, 128].
    /// </exception>
    public void LaunchGdnScanStepF32(nint state, nint qT, nint kT, nint vT,
                                       nint gT, nint betaT, nint outputT,
                                       int nVHead, int nKHead, int dState, nint stream)
    {
        if (dState <= 0 || dState > 128)
            throw new ArgumentOutOfRangeException(nameof(dState),
                $"dState={dState}; gdn_scan_step_f32 is compiled with __launch_bounds__(128).");

        nint sArg = state, qArg = qT, kArg = kT, vArg = vT;
        nint gArg = gT, bArg = betaT, oArg = outputT;
        int nvArg = nVHead, nkArg = nKHead, dsArg = dState;

        void** args = stackalloc void*[] {&sArg, &qArg, &kArg, &vArg,
                        &gArg, &bArg, &oArg,
                        &nvArg, &nkArg, &dsArg};

        // Shared memory: k_shared[dState] + q_shared[dState]
        uint sharedBytes = (uint)(2 * dState * sizeof(float));

        CudaDriverApi.cuLaunchKernel(_gdnScanStepF32Func,
                (uint)nVHead, 1, 1, (uint)dState, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Mamba2 selective-scan (NVIDIA Nemotron-H), one launch per SSM-layer forward call —
    /// bit-order-faithful port of <see cref="DotLLM.Cpu.Kernels.Mamba2SelectiveScan.Execute"/>,
    /// fused with the raw-dt + dtBias guarded-softplus decay and the D-skip term. See
    /// native/kernels/mamba2_selective_scan.cu for the full layout and fusion documentation.
    /// </summary>
    /// <param name="state">Device pointer, <c>[nHead, headDim, dState]</c> F32, updated in place.</param>
    /// <param name="x">Device pointer, <c>[seqLen, dInner]</c> F32 (dInner = nHead*headDim).</param>
    /// <param name="dtRaw">Device pointer, <c>[seqLen, nHead]</c> F32, NOT yet bias-added.</param>
    /// <param name="dtBias">Device pointer, <c>[nHead]</c> F32.</param>
    /// <param name="a">Device pointer, <c>[nHead]</c> F32 (stored negative by the GGUF converter).</param>
    /// <param name="d">Device pointer, <c>[nHead]</c> F32 (D skip parameter).</param>
    /// <param name="b">Device pointer, <c>[seqLen, nGroup, dState]</c> F32.</param>
    /// <param name="c">Device pointer, <c>[seqLen, nGroup, dState]</c> F32.</param>
    /// <param name="y">Device pointer, <c>[seqLen, dInner]</c> F32, overwritten (includes D-skip).</param>
    /// <param name="nHead">Number of Mamba2 heads.</param>
    /// <param name="headDim">Channels per head (dInner / nHead). Must be in (0, 256] — the kernel
    /// is compiled with <c>__launch_bounds__(256)</c> and launches with blockDim.x == headDim.</param>
    /// <param name="dState">SSM state width.</param>
    /// <param name="nGroup">Number of B/C groups (must divide nHead evenly).</param>
    /// <param name="seqLen">Number of tokens in this call.</param>
    /// <param name="stream">CUDA stream handle.</param>
    /// <exception cref="ArgumentOutOfRangeException">headDim outside (0, 256].</exception>
    public void LaunchMamba2SelectiveScanF32(nint state, nint x, nint dtRaw, nint dtBias,
                                               nint a, nint d, nint b, nint c, nint y,
                                               int nHead, int headDim, int dState, int nGroup,
                                               int seqLen, nint stream)
    {
        if (headDim <= 0 || headDim > 256)
            throw new ArgumentOutOfRangeException(nameof(headDim),
                $"headDim={headDim}; mamba2_selective_scan_f32 is compiled with __launch_bounds__(256) " +
                "and launches with blockDim.x == headDim.");

        nint sArg = state, xArg = x, dtArg = dtRaw, dtbArg = dtBias;
        nint aArg = a, dArg = d, bArg = b, cArg = c, yArg = y;
        int nhArg = nHead, hdArg = headDim, dsArg = dState, ngArg = nGroup, slArg = seqLen;

        void** args = stackalloc void*[] {&sArg, &xArg, &dtArg, &dtbArg,
                        &aArg, &dArg, &bArg, &cArg, &yArg,
                        &nhArg, &hdArg, &dsArg, &ngArg, &slArg};

        // Shared memory: b_shared[dState] + c_shared[dState]
        uint sharedBytes = (uint)(2 * dState * sizeof(float));

        CudaDriverApi.cuLaunchKernel(_mamba2ScanF32Func,
                (uint)nHead, 1, 1, (uint)headDim, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Mamba-3 canonical data-dependent RoPE on B/C (issue #346). One CUDA block per
    /// head; sequential loop over t inside the kernel (mirrors
    /// native/vulkan/shaders/mamba3_data_rope_f32.comp's one-workgroup-per-head design,
    /// itself validated against <c>DotLLM.Cpu.Kernels.Mamba3DataRoPE.ExecuteCanonical</c>).
    /// <paramref name="b"/>/<paramref name="c"/> are mutated in place, shape
    /// <c>[seqLen, nRank, nHead, dState]</c>. <paramref name="mode"/>: 0=Pairwise (SISO),
    /// 1=Halved (MIMO). Pass <paramref name="hasCumPrev"/>=false to start the cumulative
    /// angle from zero (fresh sequence); pass <paramref name="writeCumOut"/>=false if the
    /// caller does not need the final angle (rare — decode continuity needs it every call).
    /// </summary>
    /// <remarks>
    /// <b>numRopeAngles is capped at 256 (MAX_ROPE_ANGLES), the kernel's shared-memory bound</b>
    /// (<c>sharedCum</c>/<c>sharedCos</c>/<c>sharedSin</c> are each sized <c>[256]</c>). The
    /// shared-memory fill, rotation, and <c>cumOut</c> writeback loops are all strided by the
    /// 64-thread block (<c>for (k = tid; k &lt; nra; k += WG_SIZE)</c>), so all three scale
    /// correctly to nra up to 256 (issue #376: the rotation loop was previously a one-shot
    /// <c>if (tid &lt; nra)</c> with no stride, silently leaving lanes k &gt;= 64 unrotated
    /// whenever nra &gt; 64 — this guard was temporarily tightened to 64 as a stopgap on
    /// <c>issue/346-mamba3-cuda-host</c> until the kernel itself was fixed; the fix landed here
    /// and the same construct was corrected in the Vulkan sibling
    /// native/vulkan/shaders/mamba3_data_rope_f32.comp).
    /// </remarks>
    public void LaunchMamba3DataRopeF32(nint b, nint c, nint anglesRaw, nint dt,
        nint cumPrev, nint cumOut, int seqLen, int nRank, int nHead, int dState,
        int numRopeAngles, int mode, bool hasCumPrev, bool writeCumOut, nint stream)
    {
        if (_mamba3DataRopeF32Func == 0)
            throw new InvalidOperationException(
                "mamba3_data_rope_f32 kernel not available. Recompile native/kernels/mamba3_data_rope_f32.cu to PTX.");
        if (numRopeAngles > 256)
            throw new ArgumentOutOfRangeException(nameof(numRopeAngles),
                $"numRopeAngles={numRopeAngles}; mamba3_data_rope_f32's shared-memory tables " +
                "(sharedCum/sharedCos/sharedSin) are sized MAX_ROPE_ANGLES=256.");
        // Mirrors the Vulkan sibling's second guard (Mamba3DataRopeF32Kernel.cs:178-180).
        // Without it, numRopeAngles > dState/2 writes OOB on device: the kernel indexes
        // bcBase + 2*tid + 1 / bcBase + halfDState + tid, both of which assume
        // 2*numRopeAngles <= dState. Unreachable today (rope_fraction <= 1.0 in practice)
        // but cross-backend guard symmetry on this exact kernel is a principle here
        // (commit 417d4950), not an optimization to skip.
        int rotaryDim = 2 * numRopeAngles;
        if (rotaryDim > dState)
            throw new ArgumentException(
                $"2*numRopeAngles ({rotaryDim}) > dState ({dState}).", nameof(numRopeAngles));

        nint bArg = b, cArg = c, anglesArg = anglesRaw, dtArg = dt, cumPrevArg = cumPrev, cumOutArg = cumOut;
        int seqArg = seqLen, rankArg = nRank, headArg = nHead, stateArg = dState, nraArg = numRopeAngles, modeArg = mode;
        int hasCumArg = hasCumPrev ? 1 : 0, writeCumArg = writeCumOut ? 1 : 0;

        void** args = stackalloc void*[] {
            &bArg, &cArg, &anglesArg, &dtArg, &cumPrevArg, &cumOutArg,
            &seqArg, &rankArg, &headArg, &stateArg, &nraArg, &modeArg, &hasCumArg, &writeCumArg };

        CudaDriverApi.cuLaunchKernel(_mamba3DataRopeF32Func,
                (uint)nHead, 1, 1, 64, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Mamba-3 streaming-decode chunk-boundary state correction (issue #346):
    /// <c>state[h,p,n] += vState[h,p] * (sum_r kState[r,h,n]) * coef[h]</c>. Fully
    /// parallel 3D dispatch over (dState, headDim, nHead) — no time recurrence. Call
    /// BEFORE the SSD scan kernel for a chunk that carries a non-empty prior
    /// (kState, vState) pair (see Mamba3Block.Forward's Step 5.5 doc comment for why
    /// this must run before, not after, the scan).
    /// </summary>
    /// <remarks>
    /// The kernel's final combine multiplies <c>(v*kSum)*coef</c>
    /// (native/kernels/mamba3_chunk_boundary_f32.cu), while the CPU references
    /// (<c>Mamba3Block.ApplyChunkBoundaryAdjustment</c>,
    /// <c>Mamba3CanonicalSsd.ExecuteMimoStreaming</c>) compute <c>(v*coef)*kSum</c> — an
    /// inherited, documented O(ulp) difference from the Vulkan original (see
    /// src/DotLLM.Vulkan/Kernels/Mamba3ChunkBoundaryF32Kernel.cs). The rank-sum reduction
    /// itself is bit-exact (identical accumulation order on both sides); only the final
    /// multiply order differs, so callers comparing against the CPU oracle should use a
    /// small tolerance, not bit-exact equality.
    /// </remarks>
    public void LaunchMamba3ChunkBoundaryF32(nint state, nint vState, nint kState, nint coef,
        int nHead, int headDim, int dState, int nRank, nint stream)
    {
        if (_mamba3ChunkBoundaryF32Func == 0)
            throw new InvalidOperationException(
                "mamba3_chunk_boundary_f32 kernel not available. Recompile native/kernels/mamba3_chunk_boundary_f32.cu to PTX.");

        nint stateArg = state, vArg = vState, kArg = kState, coefArg = coef;
        int hArg = nHead, pArg = headDim, nArg = dState, rArg = nRank;

        void** args = stackalloc void*[] { &stateArg, &vArg, &kArg, &coefArg, &hArg, &pArg, &nArg, &rArg };

        uint gridX = (uint)((dState + 15) / 16);
        uint gridY = (uint)((headDim + 15) / 16);
        uint gridZ = (uint)nHead;

        CudaDriverApi.cuLaunchKernel(_mamba3ChunkBoundaryF32Func,
                gridX, gridY, gridZ, 16, 16, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Mamba-3 canonical SISO SSD scan (issue #346). One CUDA block per head, block
    /// size 256 (matches <see cref="BlockSize"/> and Vulkan's WG_SIZE); covers ALL
    /// <paramref name="seqLen"/> tokens in a single kernel launch (unlike the GDN scan
    /// kernel's per-token host loop) via a sequential internal loop with
    /// <c>__syncthreads()</c> barriers. <paramref name="state"/> is mutated in place —
    /// pass the persistent <c>[nHead, headDim, dState]</c> SSM state buffer from
    /// the Mamba-3 CUDA state cache (not yet wired, issue #346 follow-up task).
    /// Pass <paramref name="z"/>=0
    /// and <paramref name="hasZ"/>=false to skip the silu(z) gate (never done in
    /// practice — every known checkpoint has a gate — but the CPU/Vulkan kernels both
    /// support it, so this launcher mirrors that for interface parity).
    /// </summary>
    /// <remarks>
    /// <b>No-aliasing contract.</b> The kernel declares <c>v</c>, <c>qRoped</c>,
    /// <c>kRoped</c>, and <c>z</c> <c>__restrict__</c> (native/kernels/mamba3_ssd_scan_siso_f32.cu),
    /// which nvcc compiles to read-only <c>ld.global.nc</c> loads for those buffers. Callers MUST
    /// NOT pass <paramref name="y"/> or <paramref name="state"/> aliasing any of
    /// <paramref name="v"/>, <paramref name="qRoped"/>, <paramref name="kRoped"/>, or
    /// <paramref name="z"/> — e.g. an in-place <c>y == v</c> would read stale (pre-write) data
    /// through the read-only cache instead of the just-written value, since the compiler has
    /// been told those pointers are never written through any alias.
    /// </remarks>
    public void LaunchMamba3SsdScanSisoF32(nint state, nint v, nint qRoped, nint kRoped,
        nint qkPreDot, nint scale, nint gamma, nint adt, nint d, nint z, nint y,
        int seqLen, int nHead, int headDim, int dState, bool hasZ, nint stream)
    {
        if (_mamba3SsdScanSisoF32Func == 0)
            throw new InvalidOperationException(
                "mamba3_ssd_scan_siso_f32 kernel not available. Recompile native/kernels/mamba3_ssd_scan_siso_f32.cu to PTX.");

        nint stateArg = state, vArg = v, qArg = qRoped, kArg = kRoped;
        nint qkpArg = qkPreDot, sclArg = scale, gmArg = gamma, adtArg = adt, dArg = d, zArg = z, yArg = y;
        int seqArg = seqLen, headArg = nHead, hdArg = headDim, dsArg = dState, hasZArg = hasZ ? 1 : 0;

        void** args = stackalloc void*[] {
            &stateArg, &vArg, &qArg, &kArg, &qkpArg, &sclArg, &gmArg, &adtArg, &dArg, &zArg, &yArg,
            &seqArg, &headArg, &hdArg, &dsArg, &hasZArg };

        CudaDriverApi.cuLaunchKernel(_mamba3SsdScanSisoF32Func,
                (uint)nHead, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Mamba-3 canonical MIMO SSD scan (issue #346). Same one-block-per-head,
    /// covers-all-seqLen-in-one-launch structure as
    /// <see cref="LaunchMamba3SsdScanSisoF32"/>, extended with a rank axis
    /// <paramref name="nRank"/> (state stays rank-free: K is rank-summed inside the
    /// state update, matching <c>Mamba3CanonicalSsd.ExecuteMimo</c>).
    /// </summary>
    /// <remarks>
    /// <b>No-aliasing contract.</b> The kernel declares <c>v</c>, <c>qRoped</c>,
    /// <c>kRoped</c>, <c>z</c>, <c>mimoZ</c>, and <c>mimoO</c> <c>__restrict__</c>
    /// (native/kernels/mamba3_ssd_scan_mimo_f32.cu), which nvcc compiles to read-only
    /// <c>ld.global.nc</c> loads for those buffers. Callers MUST NOT pass
    /// <paramref name="y"/> or <paramref name="state"/> aliasing any of
    /// <paramref name="v"/>, <paramref name="qRoped"/>, <paramref name="kRoped"/>,
    /// <paramref name="z"/>, <paramref name="mimoZ"/>, or <paramref name="mimoO"/> — e.g. an
    /// in-place <c>y == v</c> would read stale (pre-write) data through the read-only cache
    /// instead of the just-written value, since the compiler has been told those pointers are
    /// never written through any alias.
    /// </remarks>
    public void LaunchMamba3SsdScanMimoF32(nint state, nint v, nint qRoped, nint kRoped,
        nint qkPreDotSum, nint scale, nint gamma, nint adt, nint d, nint z, nint mimoZ, nint mimoO, nint y,
        int seqLen, int nRank, int nHead, int headDim, int dState, bool hasZ, nint stream)
    {
        if (_mamba3SsdScanMimoF32Func == 0)
            throw new InvalidOperationException(
                "mamba3_ssd_scan_mimo_f32 kernel not available. Recompile native/kernels/mamba3_ssd_scan_mimo_f32.cu to PTX.");

        nint stateArg = state, vArg = v, qArg = qRoped, kArg = kRoped, qkpArg = qkPreDotSum;
        nint sclArg = scale, gmArg = gamma, adtArg = adt, dArg = d, zArg = z, mzArg = mimoZ, moArg = mimoO, yArg = y;
        int seqArg = seqLen, rankArg = nRank, headArg = nHead, hdArg = headDim, dsArg = dState, hasZArg = hasZ ? 1 : 0;

        void** args = stackalloc void*[] {
            &stateArg, &vArg, &qArg, &kArg, &qkpArg, &sclArg, &gmArg, &adtArg, &dArg, &zArg, &mzArg, &moArg, &yArg,
            &seqArg, &rankArg, &headArg, &hdArg, &dsArg, &hasZArg };

        CudaDriverApi.cuLaunchKernel(_mamba3SsdScanMimoF32Func,
                (uint)nHead, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Whether the opt-in row-split cooperative-groups <c>gdn_scan_step_f32_coop_split4</c> kernel
    /// is present in the loaded PTX (issue #180). Presence alone does not mean it's SAFE to launch
    /// for a given (nVHead, dState) shape on this GPU — call <see cref="IsGdnScanCoopSplit4Safe"/>
    /// first, every time nVHead changes (e.g. a different model), since exceeding the cooperative
    /// launch's co-residency ceiling is a hard CUDA error, not a silent fallback.
    /// </summary>
    public bool HasGdnScanStepF32CoopSplit4 => _gdnScanStepF32CoopSplit4Func != 0;

    /// <summary>
    /// Opt-in (default OFF) env-var gate for <see cref="LaunchGdnScanStepF32CoopSplit4"/>.
    /// <b>Enabling this trades away gdn_scan_step_f32's documented bit-exact CPU/GPU parity</b> —
    /// the row-split reduction reassociates the retrieve/read accumulation (independent partial
    /// sums combined across blocks, not the CPU's strict sequential 0..dState-1 order), which is
    /// mathematically equal but not bit-identical (measured ~2e-6 abs / ~4.6e-4 rel diff on a
    /// single fresh-state step with random inputs). Since the GDN state persists across the ENTIRE
    /// generation, a 500-decode-step characterization found the ABSOLUTE diff stays bounded
    /// (~1e-6 to 2.7e-3, no runaway growth, no NaN/Inf) but not characterized beyond 500 synthetic
    /// steps this session. Real gain when enabled: ~26-27% faster gdn_scan_step_f32 kernel time,
    /// ~1.8% average end-to-end decode throughput across 5 independent A/B rounds, never losing a
    /// round (measured on RTX 3060 / Bonsai-27B — see gated_delta_net_scan.cu's header and issue
    /// #180 for the full writeup). Off by default per this project's stated
    /// Correctness-then-Performance priority order.
    /// </summary>
    public static bool EnableGdnScanApproxSplit4 { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_GDN_SCAN_APPROX_SPLIT4") == "1";

    /// <summary>
    /// Queries (once, cached) whether <c>split=4</c> cooperative launch is safe for this exact
    /// (nVHead, dState) shape on THIS GPU — i.e. whether <c>nVHead*4</c> blocks can be
    /// simultaneously co-resident (a hard requirement of <c>cuLaunchCooperativeKernel</c>; asking
    /// for more than the device can hold is a launch ERROR, not a graceful degrade). Returns false
    /// (safe default: caller falls back to the exact, non-split kernel) if the coop kernel isn't
    /// loaded, cooperative launch isn't supported on this device/driver, or the shape doesn't fit.
    /// </summary>
    public bool IsGdnScanCoopSplit4Safe(int nVHead, int dState)
    {
        if (_gdnScanStepF32CoopSplit4Func == 0) return false;
        if (dState != 128) return false; // kernel hardcodes SPLIT=4 dividing d_state=128 evenly

        if (_gdnScanCoopSplit4MaxCoResidentGrid < 0)
        {
            CudaDriverApi.cuCtxGetDevice(out int device);
            int coopSupported = 0;
            CudaDriverApi.cuDeviceGetAttribute(out coopSupported,
                CudaDriverApi.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device);
            if (coopSupported == 0)
            {
                _gdnScanCoopSplit4MaxCoResidentGrid = 0;
            }
            else
            {
                CudaDriverApi.cuDeviceGetAttribute(out int numSms,
                    CudaDriverApi.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
                uint sharedBytesForQuery = (uint)(2 * dState * sizeof(float));
                int rc = CudaDriverApi.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    out int maxBlocksPerSm, _gdnScanStepF32CoopSplit4Func, dState, sharedBytesForQuery);
                _gdnScanCoopSplit4MaxCoResidentGrid = rc == 0 ? numSms * maxBlocksPerSm : 0;
            }
        }

        return _gdnScanCoopSplit4MaxCoResidentGrid > 0 && nVHead * 4 <= _gdnScanCoopSplit4MaxCoResidentGrid;
    }

    /// <summary>
    /// OPT-IN, default-OFF row-split cooperative-groups variant of <see cref="LaunchGdnScanStepF32"/>
    /// (issue #180) — splits each V-head's [dState,dState] state-matrix row range across 4
    /// cooperating blocks (grid = nVHead*4 instead of nVHead) using CUDA Cooperative Groups
    /// <c>grid.sync()</c>, still exactly ONE kernel launch. Measured ~26-27% faster kernel time on
    /// RTX 3060 (real cudaEvent/CUevent timing, both standalone and via this exact PTX-JIT +
    /// driver-API path) — but is NOT bit-exact vs the CPU oracle (reassociated float reduction;
    /// see <see cref="EnableGdnScanApproxSplit4"/>'s doc and gated_delta_net_scan.cu's header for
    /// the full tradeoff). Callers MUST check <see cref="IsGdnScanCoopSplit4Safe"/> first (exceeding
    /// the cooperative-launch co-residency ceiling is a hard CUDA error) and fall back to
    /// <see cref="LaunchGdnScanStepF32"/> if it returns false.
    /// </summary>
    /// <param name="state">Device pointer to the GDN recurrence state, <c>[nVHead, dState, dState]</c> (in/out).</param>
    /// <param name="qT">Device pointer to this token's Q vectors, <c>[nKHead, dState]</c>, L2-normalised.</param>
    /// <param name="kT">Device pointer to this token's K vectors, <c>[nKHead, dState]</c>, L2-normalised.</param>
    /// <param name="vT">Device pointer to this token's V vectors, <c>[nVHead, dState]</c>.</param>
    /// <param name="gT">Device pointer to this token's per-head decay scalars, <c>[nVHead]</c>.</param>
    /// <param name="betaT">Device pointer to this token's per-head write-gate scalars, <c>[nVHead]</c>.</param>
    /// <param name="outputT">Device pointer to this token's output, <c>[nVHead, dState]</c>. Overwritten.</param>
    /// <param name="partialTmp">Scratch, <c>[nVHead, 4, dState]</c> floats — retrieve-phase partials.</param>
    /// <param name="partialOut">Scratch, <c>[nVHead, 4, dState]</c> floats — read-phase partials.</param>
    /// <param name="nVHead">Number of value heads.</param>
    /// <param name="nKHead">Number of key heads (must divide <paramref name="nVHead"/> evenly).</param>
    /// <param name="dState">Per-head state dimension. Must be exactly 128 (SPLIT=4 hardcoded).</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchGdnScanStepF32CoopSplit4(nint state, nint qT, nint kT, nint vT,
                                       nint gT, nint betaT, nint outputT,
                                       nint partialTmp, nint partialOut,
                                       int nVHead, int nKHead, int dState, nint stream)
    {
        if (dState != 128)
            throw new ArgumentOutOfRangeException(nameof(dState),
                $"dState={dState}; gdn_scan_step_f32_coop_split4 hardcodes SPLIT=4 dividing dState=128 evenly.");

        nint sArg = state, qArg = qT, kArg = kT, vArg = vT;
        nint gArg = gT, bArg = betaT, oArg = outputT;
        nint ptArg = partialTmp, poArg = partialOut;
        int nvArg = nVHead, nkArg = nKHead, dsArg = dState;

        void** args = stackalloc void*[] {&sArg, &qArg, &kArg, &vArg,
                        &gArg, &bArg, &oArg, &ptArg, &poArg,
                        &nvArg, &nkArg, &dsArg};

        // Shared memory: k_shared[dState] + q_shared[dState] (same layout as the non-split kernel).
        uint sharedBytes = (uint)(2 * dState * sizeof(float));

        CudaDriverApi.cuLaunchCooperativeKernel(_gdnScanStepF32CoopSplit4Func,
                (uint)nVHead, 4, 1, (uint)dState, 1, 1,
                sharedBytes, stream, (nint)args).ThrowOnError();
    }

    /// <summary>
    /// In-place per-head L2 normalisation (FP32). Bit-perfect port of the CPU
    /// <c>GatedDeltaNetScan.L2NormalizeHeads</c> reference — the sum-of-squares
    /// is computed serially in thread 0 of each block to preserve the CPU's
    /// 0..dState-1 float-add order exactly.
    /// </summary>
    /// <param name="x">
    /// Device pointer to a flat FP32 buffer of <c>totalHeads × dState</c> elements.
    /// Each <c>dState</c>-element slice is normalised independently to unit norm.
    /// </param>
    /// <param name="totalHeads">Number of head vectors to normalise (e.g. <c>seqLen × nKHead</c>).</param>
    /// <param name="dState">Dimension of each head vector.</param>
    /// <param name="eps">Epsilon added to the L2 norm for numerical stability (default 1e-6 in the CPU code).</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchL2NormalizeHeadsF32(nint x, int totalHeads, int dState, float eps, nint stream)
    {
        if (dState <= 0 || dState > 128)
            throw new ArgumentOutOfRangeException(nameof(dState),
                $"dState={dState}; l2_normalize_heads_f32 is compiled with __launch_bounds__(128).");

        nint xArg = x;
        int thArg = totalHeads, dsArg = dState;
        float epsArg = eps;

        void** args = stackalloc void*[] {&xArg, &thArg, &dsArg, &epsArg};

        // One block per head; dState threads per block. The kernel's serial-sum
        // phase runs in thread 0 only, but the broadcast multiply uses all
        // threads via a grid-stride loop, so blockDim can equal dState exactly.
        CudaDriverApi.cuLaunchKernel(_l2NormHeadsF32Func,
                (uint)totalHeads, 1, 1, (uint)dState, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// True when the fused decode-time GDN deinterleave+L2-normalize kernel
    /// (<see cref="LaunchGdnDeinterleaveL2NormDecodeF32"/>) is loaded. When false,
    /// callers fall back to <see cref="LaunchDeinterleaveGdnQkvF32"/> (or the host-loop
    /// fallback) plus two separate <see cref="LaunchL2NormalizeHeadsF32"/> calls.
    /// </summary>
    public bool HasGdnDeinterleaveL2NormDecodeF32 => _gdnDeinterleaveL2NormDecodeF32Func != 0;

    /// <summary>
    /// Decode-time (seqLen==1) fusion of <see cref="LaunchDeinterleaveGdnQkvF32"/> + two
    /// <see cref="LaunchL2NormalizeHeadsF32"/> calls (Q then K) into one launch. Also removes
    /// the runtime integer division/modulo <c>deinterleave_gdn_qkv_f32</c> pays per element for
    /// the general (seqLen&gt;1) case — SASS-confirmed (issue #170) — since decode's single row
    /// makes every index directly computable from block/thread indices alone. Requires
    /// <c>n_k_head*dState</c> and <c>n_v_head*dState</c> (the actual Q/K and V buffer sizes) to
    /// each be exact multiples of <paramref name="dState"/>, which always holds for GDN.
    /// </summary>
    /// <param name="src">Device pointer to the single decode row: <c>[Q(kDim) | K(kDim) | V(vDim)]</c>.</param>
    /// <param name="q">Destination for the L2-normalized Q heads, <c>[kDim]</c>.</param>
    /// <param name="k">Destination for the L2-normalized K heads, <c>[kDim]</c>.</param>
    /// <param name="v">Destination for the straight-copied V heads, <c>[vDim]</c>.</param>
    /// <param name="nKHead">Number of key/query heads (kDim = nKHead * dState).</param>
    /// <param name="nVHead">Number of value heads (vDim = nVHead * dState).</param>
    /// <param name="dState">Per-head dimension.</param>
    /// <param name="eps">Epsilon added to the L2 norm, matching <see cref="LaunchL2NormalizeHeadsF32"/>.</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchGdnDeinterleaveL2NormDecodeF32(
        nint src, nint q, nint k, nint v, int nKHead, int nVHead, int dState, float eps, nint stream)
    {
        if (dState <= 0 || dState > 128)
            throw new ArgumentOutOfRangeException(nameof(dState),
                $"dState={dState}; gdn_deinterleave_l2norm_decode_f32 is compiled with __launch_bounds__(128).");

        nint srcArg = src, qArg = q, kArg = k, vArg = v;
        int nkArg = nKHead, dsArg = dState;
        float epsArg = eps;
        void** args = stackalloc void*[] {&srcArg, &qArg, &kArg, &vArg, &nkArg, &dsArg, &epsArg};

        uint gridDim = (uint)(2 * nKHead + nVHead);

        CudaDriverApi.cuLaunchKernel(_gdnDeinterleaveL2NormDecodeF32Func,
                gridDim, 1, 1, (uint)dState, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Per-token GDN decay: in place transforms <paramref name="alphaBuf"/> via
    /// <c>g[t, vh] = exp(softplus(alpha[t, vh] + dt_bias[vh]) * A[vh])</c>, with
    /// <c>softplus(x) = log(1 + exp(x))</c> (no <c>x &gt; 20</c> short-circuit —
    /// matches the Qwen3MoeHybrid CPU oracle exactly, see
    /// <c>Qwen3MoeHybridTransformerModel.ForwardGdnBody</c>).
    /// </summary>
    /// <remarks>
    /// Compiled with <c>-fmad=false</c>; CUDA's precise expf/logf are within
    /// ≤1 ULP of <see cref="MathF.Exp(float)"/> / <see cref="MathF.Log(float)"/>
    /// on Ampere+, so the result matches the CPU host fallback to within
    /// negligible tolerance — not strictly bit-equal across every input, but
    /// numerically equivalent for any well-conditioned alpha.
    /// </remarks>
    /// <param name="alphaBuf">Device pointer to <c>[seqLen, nVHead]</c> FP32, in/out.</param>
    /// <param name="dtBias">Device pointer to per-head FP32 bias, <c>[nVHead]</c>.</param>
    /// <param name="a">Device pointer to per-head FP32 decay coefficient, <c>[nVHead]</c>.</param>
    /// <param name="seqLen">Number of tokens (rows of <paramref name="alphaBuf"/>).</param>
    /// <param name="nVHead">Number of value heads (columns of <paramref name="alphaBuf"/>).</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchGdnDecayF32(nint alphaBuf, nint dtBias, nint a,
                                    int seqLen, int nVHead, nint stream)
    {
        nint alphaArg = alphaBuf, dtArg = dtBias, aArg = a;
        int slArg = seqLen, nvArg = nVHead;

        void** args = stackalloc void*[] {&alphaArg, &dtArg, &aArg, &slArg, &nvArg};

        int total = seqLen * nVHead;
        uint gridDim = (uint)((total + BlockSize - 1) / BlockSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_gdnDecayF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// True when the fused decay+sigmoid kernel (<see cref="LaunchGdnDecaySigmoidF32"/>) is
    /// loaded. When false, callers fall back to separate <see cref="LaunchGdnDecayF32"/> +
    /// <see cref="LaunchSigmoidF32"/> calls.
    /// </summary>
    public bool HasGdnDecaySigmoidF32 => _gdnDecaySigmoidF32Func != 0;

    /// <summary>
    /// Fused <see cref="LaunchGdnDecayF32"/> (on <paramref name="alphaBuf"/>) +
    /// in-place sigmoid (on the independent, identically-shaped <paramref name="betaBuf"/>) —
    /// GDN's decode path always calls both back-to-back on two same-size <c>[seqLen, nVHead]</c>
    /// buffers, so one launch handling both halves the launch count. Numerics are byte-for-byte
    /// identical to the two separate calls (same translation unit, same <c>-fmad=false</c>
    /// compile flag).
    /// </summary>
    public void LaunchGdnDecaySigmoidF32(nint alphaBuf, nint betaBuf, nint dtBias, nint a,
                                           int seqLen, int nVHead, nint stream)
    {
        nint alphaArg = alphaBuf, betaArg = betaBuf, dtArg = dtBias, aArg = a;
        int slArg = seqLen, nvArg = nVHead;

        void** args = stackalloc void*[] {&alphaArg, &betaArg, &dtArg, &aArg, &slArg, &nvArg};

        int total = seqLen * nVHead;
        uint gridDim = (uint)((total + BlockSize - 1) / BlockSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_gdnDecaySigmoidF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// In-place elementwise sigmoid: <c>buf[i] = 1 / (1 + exp(-buf[i]))</c>.
    /// Matches the host fallback at
    /// <c>CudaQwen3MoeHybridTransformerModel.LaunchSigmoidHostFallback</c>.
    /// </summary>
    /// <param name="buf">Device pointer to FP32 buffer of length <paramref name="n"/>.</param>
    /// <param name="n">Number of elements.</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchSigmoidF32(nint buf, long n, nint stream)
    {
        if (n <= 0) return;
        if (n > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(n),
                $"n={n}; sigmoid_f32 takes an int count to match CUDA driver param size.");

        nint bufArg = buf;
        int nArg = (int)n;

        void** args = stackalloc void*[] {&bufArg, &nArg};

        uint gridDim = (uint)((n + BlockSize - 1) / BlockSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_sigmoidF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// In-place elementwise SiLU: <c>buf[i] = buf[i] * sigmoid(buf[i])</c>.
    /// Matches the host fallback at
    /// <c>CudaQwen3MoeHybridTransformerModel.LaunchSiluHostFallback</c>.
    /// </summary>
    /// <param name="buf">Device pointer to FP32 buffer of length <paramref name="n"/>.</param>
    /// <param name="n">Number of elements.</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchSiluF32(nint buf, long n, nint stream)
    {
        if (n <= 0) return;
        if (n > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(n),
                $"n={n}; silu_f32 takes an int count to match CUDA driver param size.");

        nint bufArg = buf;
        int nArg = (int)n;

        void** args = stackalloc void*[] {&bufArg, &nArg};

        uint gridDim = (uint)((n + BlockSize - 1) / BlockSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_siluF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Plain elementwise squared-ReLU in place: x = max(0,x)^2. NVIDIA Nemotron-H's
    /// non-gated FFN activation — distinct from <see cref="LaunchReLU2F32"/>'s GLU-fused form.
    /// See native/kernels/relu_squared_inplace.cu.</summary>
    public void LaunchReluSquaredInplaceF32(nint x, int n, nint stream)
    {
        if (n <= 0) return;
        nint xArg = x;
        int nArg = n;
        void** args = stackalloc void*[] {&xArg, &nArg};
        uint gridDim = (uint)((n + BlockSize - 1) / BlockSize);
        CudaDriverApi.cuLaunchKernel(_reluSquaredInplaceF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Elementwise <c>a[i] *= sigmoid(b[i])</c>, in place on <paramref name="a"/>.
    /// Matches the host fallback at
    /// <c>CudaQwen3MoeHybridTransformerModel.LaunchSigmoidMulHostFallback</c>.
    /// </summary>
    /// <param name="a">Device pointer to FP32 in/out buffer of length <paramref name="n"/>.</param>
    /// <param name="b">Device pointer to FP32 gate buffer of length <paramref name="n"/>.</param>
    /// <param name="n">Number of elements.</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchSigmoidMulF32(nint a, nint b, long n, nint stream)
    {
        if (n <= 0) return;
        if (n > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(n),
                $"n={n}; sigmoid_mul_f32 takes an int count to match CUDA driver param size.");

        nint aArg = a, bArg = b;
        int nArg = (int)n;

        void** args = stackalloc void*[] {&aArg, &bArg, &nArg};

        uint gridDim = (uint)((n + BlockSize - 1) / BlockSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_sigmoidMulF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Gather-kernel replacement for the decode-time host loop that split a fused Q+Gate
    /// projection's output into separate Q and Gate tensors via numHeads separate
    /// <c>cuMemcpyDtoDAsync</c> calls. Per-token <paramref name="qg"/> layout:
    /// <c>[Q_h0(headDim), Gate_h0(headDim), Q_h1(headDim), Gate_h1(headDim), ...]</c>.
    /// </summary>
    public void LaunchDeinterleaveQGateF32(nint qg, nint q, nint gate, int numHeads, int headDim, int seqLen, nint stream)
    {
        nint qgArg = qg, qArg = q, gateArg = gate;
        int nhArg = numHeads, hdArg = headDim, slArg = seqLen;
        void** args = stackalloc void*[] {&qgArg, &qArg, &gateArg, &nhArg, &hdArg, &slArg};

        long total = (long)seqLen * numHeads * headDim;
        uint gridDim = (uint)((total + BlockSize - 1) / BlockSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_deinterleaveQGateF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Gather-kernel replacement for the decode-time host loop that split a GDN layer's fused
    /// conv1d output into separate Q/K/V tensors. Per-token <paramref name="src"/> layout:
    /// <c>[Q(kDim) | K(kDim) | V(vDim)]</c>.
    /// </summary>
    public void LaunchDeinterleaveGdnQkvF32(nint src, nint q, nint k, nint v, int kDim, int vDim, int seqLen, nint stream)
    {
        nint srcArg = src, qArg = q, kArg = k, vArg = v;
        int kdArg = kDim, vdArg = vDim, slArg = seqLen;
        void** args = stackalloc void*[] {&srcArg, &qArg, &kArg, &vArg, &kdArg, &vdArg, &slArg};

        long total = (long)seqLen * (2 * kDim + vDim);
        uint gridDim = (uint)((total + BlockSize - 1) / BlockSize);
        if (gridDim == 0) gridDim = 1;

        CudaDriverApi.cuLaunchKernel(_deinterleaveGdnQkvF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Rotary position embedding. In-place on Q and K.
    /// <paramref name="ropeInvFreq"/> / <paramref name="ropeMscale"/> carry the dense-YaRN
    /// scaling (#366) — see <see cref="LaunchRoPEF32"/> for the contract. The defaults
    /// (<c>0</c> / <c>1.0f</c>) are bit-identical to the pre-#366 behaviour.
    /// </summary>
    public void LaunchRoPE(nint q, nint k, nint positions,
                            int seqLen, int numHeads, int numKvHeads, int headDim,
                            int ropeDim, float theta, int ropeType, nint stream,
                            nint ropeInvFreq = 0, float ropeMscale = 1.0f)
    {
        nint qArg = q, kArg = k, posArg = positions;
        int slArg = seqLen, nhArg = numHeads, nkvArg = numKvHeads;
        int hdArg = headDim, rdArg = ropeDim, rtArg = ropeType;
        float thetaArg = theta;
        nint invFreqArg = ropeInvFreq;
        float mscaleArg = ropeMscale;

        void** args = stackalloc void*[] {&qArg, &kArg, &posArg, &slArg, &nhArg, &nkvArg,
                        &hdArg, &rdArg, &thetaArg, &rtArg, &invFreqArg, &mscaleArg};

        int halfRope = ropeDim / 2;
        int totalPairs = seqLen * Math.Max(numHeads, numKvHeads) * halfRope;
        uint gridDim = (uint)((totalPairs + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_ropeFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Fused SwiGLU: out = SiLU(gate) * up. half2 vectorized (2 elements/thread).</summary>
    public void LaunchSwiGLU(nint gate, nint up, nint output,
                              int n, int seqLen, nint stream)
    {
        nint gateArg = gate, upArg = up, outArg = output;
        int nArg = n, slArg = seqLen;

        void** args = stackalloc void*[] {&gateArg, &upArg, &outArg, &nArg, &slArg};
        int total = n * seqLen;
        // half2: each thread processes 2 elements
        uint gridDim = (uint)((total / 2 + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_swigluFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Element-wise add: output = a + b. half2 vectorized (2 elements/thread).</summary>
    public void LaunchAdd(nint a, nint b, nint output, int n, nint stream)
    {
        nint aArg = a, bArg = b, outArg = output;
        int nArg = n;

        void** args = stackalloc void*[] {&aArg, &bArg, &outArg, &nArg};
        // half2: each thread processes 2 elements
        uint gridDim = (uint)((n / 2 + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_addFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Softmax over last dimension. One block per row.</summary>
    /// <remarks>
    /// Not used in the GPU forward pass — softmax is fused into <c>attention.cu</c>.
    /// Available for standalone use and testing.
    /// </remarks>
    public void LaunchSoftmax(nint input, nint output, int rows, int cols, nint stream)
    {
        nint inputArg = input, outputArg = output;
        int rowsArg = rows, colsArg = cols;

        void** args = stackalloc void*[] {&inputArg, &outputArg, &rowsArg, &colsArg};

        CudaDriverApi.cuLaunchKernel(_softmaxFunc,
                (uint)rows, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Causal softmax over the column-major <c>[s x s]</c> FP16 score buffer produced by
    /// the cuBLAS tensor-core prefill-attention path. Operates in place: one plane per
    /// query head (base <c>hq * s * s</c>), element <c>(tq, tk)</c> at <c>tq + tk * s</c>.
    /// Each block softmaxes one query row (fixed <c>tq</c>) over the strided key axis,
    /// applies the causal mask (<c>tk &gt; tq</c> → 0), and normalizes. The QK GEMM
    /// already applied the <c>1/sqrt(headDim)</c> scale; it is not re-applied here.
    /// One block per <c>(query head, query row)</c>; grid = <c>numHeads * s</c>.
    /// </summary>
    /// <param name="scores">Device pointer to the FP16 score buffer (<c>numHeads * s * s</c> elements), modified in place.</param>
    /// <param name="s">Sequence length (rows and columns of each per-head score plane).</param>
    /// <param name="numHeads">Number of query heads (score planes).</param>
    /// <param name="stream">CUDA stream handle.</param>
    /// <param name="coalesced">
    /// When true (default), uses the one-thread-per-row variant whose global reads are
    /// coalesced — the preferred path. When false, uses the one-block-per-row variant
    /// (warp-reduced per row, but strided/uncoalesced reads) for A/B comparison.
    /// </param>
    public void LaunchAttentionSoftmaxCausal(nint scores, int s, int numHeads, nint stream, bool coalesced = true)
    {
        nint scoresArg = scores;
        int sArg = s, nhArg = numHeads;

        void** args = stackalloc void*[] {&scoresArg, &sArg, &nhArg};

        if (coalesced)
        {
            // One thread per row; grid sized to cover numHeads*s rows.
            int totalRows = numHeads * s;
            uint gridDim = (uint)((totalRows + BlockSize - 1) / BlockSize);
            CudaDriverApi.cuLaunchKernel(_attentionSoftmaxCausalCoalescedFunc,
                    gridDim, 1, 1, BlockSize, 1, 1,
                    0, stream, (nint)args, 0).ThrowOnError();
        }
        else
        {
            // One block per row.
            int numBlocks = numHeads * s;
            CudaDriverApi.cuLaunchKernel(_attentionSoftmaxCausalFunc,
                    (uint)numBlocks, 1, 1, BlockSize, 1, 1,
                    0, stream, (nint)args, 0).ThrowOnError();
        }
    }

    /// <summary>
    /// Launches the offset causal softmax (#1594): FP32 QK <paramref name="scores"/> per head col-major [sq × skv], query row
    /// tq at absolute position <paramref name="offset"/> + tq attending keys 0..offset+tq; normalized FP16 probs into
    /// <paramref name="probs"/> with the same layout, masked tail zeroed. Coalesced one-thread-per-row.
    /// </summary>
    /// <param name="scores">Device pointer to FP32 QK scores ([numHeads × sq × skv]).</param>
    /// <param name="probs">Device pointer to FP16 output probs ([numHeads × sq × skv]).</param>
    /// <param name="sq">Query rows.</param>
    /// <param name="skv">Key rows (the cached prefix plus the query rows).</param>
    /// <param name="offset">Absolute position of query row 0.</param>
    /// <param name="numHeads">Number of query heads (score planes).</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchAttentionSoftmaxCausalOffsetF32In(nint scores, nint probs, int sq, int skv, int offset, int numHeads, nint stream)
    {
        nint scoresArg = scores, probsArg = probs;
        int sqArg = sq, skvArg = skv, offArg = offset, nhArg = numHeads;
        void** args = stackalloc void*[] {&scoresArg, &probsArg, &sqArg, &skvArg, &offArg, &nhArg};

        int totalRows = numHeads * sq;
        uint gridDim = (uint)((totalRows + BlockSize - 1) / BlockSize);
        CudaDriverApi.cuLaunchKernel(_attentionSoftmaxCausalOffsetF32InFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Launches the FP32-scores causal softmax: reads FP32 QK <paramref name="scores"/>
    /// (per-head col-major [s × s]), writes normalized FP16 probs into
    /// <paramref name="probs"/> with the same layout. Coalesced one-thread-per-row.
    /// </summary>
    /// <param name="scores">Device pointer to FP32 QK scores ([numHeads × s × s]).</param>
    /// <param name="probs">Device pointer to FP16 output probs ([numHeads × s × s]).</param>
    /// <param name="s">Sequence length (square scores).</param>
    /// <param name="numHeads">Number of query heads (score planes).</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchAttentionSoftmaxCausalF32In(nint scores, nint probs, int s, int numHeads, nint stream)
    {
        nint scoresArg = scores, probsArg = probs;
        int sArg = s, nhArg = numHeads;
        void** args = stackalloc void*[] {&scoresArg, &probsArg, &sArg, &nhArg};

        int totalRows = numHeads * s;
        uint gridDim = (uint)((totalRows + BlockSize - 1) / BlockSize);
        CudaDriverApi.cuLaunchKernel(_attentionSoftmaxCausalCoalescedF32InFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Launches the hand-fused mma.sync flash-attention prefill kernel. Prototype:
    /// headDim must be 64, causal, position_offset 0, FP16 in/out, output row-major
    /// [seq, numHeads, headDim] (matching <c>attention_f16</c>). One warp per
    /// (query head, 16-query tile).
    /// </summary>
    /// <param name="q">Device pointer to Q [seq, numHeads, headDim] FP16.</param>
    /// <param name="k">Device pointer to K [seq, numKvHeads, headDim] FP16.</param>
    /// <param name="v">Device pointer to V [seq, numKvHeads, headDim] FP16.</param>
    /// <param name="output">Device pointer to output [seq, numHeads, headDim] FP16.</param>
    /// <param name="seq">Sequence length (prefill).</param>
    /// <param name="numHeads">Number of query heads.</param>
    /// <param name="numKvHeads">Number of KV heads (GQA).</param>
    /// <param name="headDim">Head dimension; must be 64 for this prototype.</param>
    /// <param name="scale">QK softmax scale (1/sqrt(headDim)).</param>
    /// <param name="stream">CUDA stream handle.</param>
    public void LaunchAttentionFlashMma(nint q, nint k, nint v, nint output,
        int seq, int numHeads, int numKvHeads, int headDim, float scale, nint stream)
    {
        nint qArg = q, kArg = k, vArg = v, oArg = output;
        int seqArg = seq, nhArg = numHeads, nkvArg = numKvHeads;
        float scArg = scale;

        void** args = stackalloc void*[] { &qArg, &kArg, &vArg, &oArg, &seqArg, &nhArg, &nkvArg, &scArg };

        // TUNED layout: one block per (kv head, 16-query tile); `group` warps per block,
        // one warp per query head sharing that kv head (K/V loaded once, reused group×).
        int group = numHeads / numKvHeads;
        uint gridX = (uint)numKvHeads;
        uint gridY = (uint)((seq + 15) / 16);   // 16-query tiles
        uint blockX = (uint)(group * 32);       // group warps per block
        CudaDriverApi.cuLaunchKernel(_attentionFlashMmaFunc,
                gridX, gridY, 1, blockX, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Embedding lookup with per-format dispatch.</summary>
    /// <remarks>
    /// Per-row K-quant lookups (Q4_K/Q5_K/Q6_K) require <paramref name="hiddenSize"/>
    /// to be a multiple of 256 (the K-quant super-block size). Caller
    /// (<see cref="HasEmbeddingLookup"/>) gates this — types without an available
    /// per-row kernel must be dequant-expanded to FP16 at load.
    /// </remarks>
    public void LaunchEmbeddingLookup(nint embedTable, QuantizationType embedDtype,
                                       nint tokenIds, nint output,
                                       int seqLen, int hiddenSize, nint stream)
    {
        nint tableArg = embedTable, idsArg = tokenIds, outArg = output;
        int slArg = seqLen, hsArg = hiddenSize;

        nint func = embedDtype switch
        {
            QuantizationType.F32 => _embeddingF32Func,
            QuantizationType.F16 => _embeddingF16Func,
            QuantizationType.Q8_0 => _embeddingQ8_0Func,
            QuantizationType.Q4_K => _embeddingQ4_KFunc,
            QuantizationType.Q5_K => _embeddingQ5_KFunc,
            QuantizationType.Q6_K => _embeddingQ6_KFunc,
            _ => 0,
        };

        if (func == 0)
            throw new NotSupportedException($"Embedding type {embedDtype} not supported on GPU.");

        void** args = stackalloc void*[] {&tableArg, &idsArg, &outArg, &slArg, &hsArg};

        CudaDriverApi.cuLaunchKernel(func,
                (uint)seqLen, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// True when a per-row embedding lookup kernel exists for <paramref name="qt"/>
    /// at the given <paramref name="hiddenSize"/>. K-quant variants require
    /// <c>hiddenSize % 256 == 0</c> (the super-block size); other types have no
    /// such constraint.
    /// </summary>
    public bool HasEmbeddingLookup(QuantizationType qt, int hiddenSize) => qt switch
    {
        QuantizationType.F32 or QuantizationType.F16 or QuantizationType.Q8_0 => true,
        QuantizationType.Q4_K => _embeddingQ4_KFunc != 0 && (hiddenSize % 256) == 0,
        QuantizationType.Q5_K => _embeddingQ5_KFunc != 0 && (hiddenSize % 256) == 0,
        QuantizationType.Q6_K => _embeddingQ6_KFunc != 0 && (hiddenSize % 256) == 0,
        _ => false,
    };

    /// <summary>Launches since process start of <see cref="LaunchAttention"/> with more than one query row (prefill; #1923 diagnostics).</summary>
    internal static long AttentionF16PrefillLaunches;

    /// <summary>
    /// Naive scaled dot-product attention with causal mask and GQA.
    /// <para>
    /// <c>sinks</c> (issue #365): optional device pointer to gpt-oss per-head sink logits —
    /// <b>F32</b>, <c>numHeads</c> elements, indexed by QUERY head. 0 ⇒ nullptr ⇒ sink disabled,
    /// which is bit-identical to the pre-#365 kernel.
    /// </para>
    /// </summary>
    public void LaunchAttention(nint q, nint k, nint v, nint output,
                                 int seqQ, int seqKv,
                                 int numHeads, int numKvHeads, int headDim,
                                 int positionOffset, int slidingWindow, nint stream,
                                 nint sinks = 0)
    {
        nint qArg = q, kArg = k, vArg = v, outArg = output;
        int sqArg = seqQ, skvArg = seqKv;
        int nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int poArg = positionOffset, swArg = slidingWindow;
        nint sinksArg = sinks; // 0 ⇒ nullptr ⇒ sink disabled (pre-#365 behaviour)

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &outArg,
                        &sqArg, &skvArg, &nhArg, &nkvArg, &hdArg,
                        &poArg, &swArg, &sinksArg};

        int numBlocks = seqQ * numHeads;
        // Tiled online softmax: q_shared[headDim] + score_tile[256] + out_accum[headDim] + warp_scratch[32]
        const int TileKv = 256;
        uint sharedBytes = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));
        if (seqQ > 1) Interlocked.Increment(ref AttentionF16PrefillLaunches);

        CudaDriverApi.cuLaunchKernel(_attentionFunc,
                (uint)numBlocks, 1, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Decode-step attention with device-resident <c>seqKv</c> and <c>positionOffset</c>.
    /// Identical body to <see cref="LaunchAttention"/> but reads the two scalars via
    /// pointer dereferences inside the kernel — letting CUDA Graphs replay the same
    /// instantiated graph across decode steps where only the KV-cache length changes.
    /// <c>seqKvPtr</c> and <c>positionOffsetPtr</c> are device pointers to 4-byte
    /// ints; the host bumps them via <c>cuMemcpyHtoD</c> between <c>cuGraphLaunch</c> calls.
    /// </summary>
    #pragma warning disable CS1573 // match LaunchAttention; params are self-documenting
    public void LaunchAttentionDyn(nint q, nint k, nint v, nint output,
                                    int seqQ, nint seqKvPtr,
                                    int numHeads, int numKvHeads, int headDim,
                                    nint positionOffsetPtr, int slidingWindow, nint stream,
                                    nint sinks = 0)
    {
        nint qArg = q, kArg = k, vArg = v, outArg = output;
        int sqArg = seqQ;
        nint skvPtrArg = seqKvPtr;
        int nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        nint poPtrArg = positionOffsetPtr;
        int swArg = slidingWindow;
        // 0 ⇒ nullptr ⇒ sink disabled. Graph-safe: the sink buffer is a fixed per-layer
        // allocation whose CONTENTS never change between decode steps, so baking this
        // pointer into the captured graph is valid across every replay (unlike seqKv /
        // positionOffset, which is exactly why those two are passed indirectly).
        nint sinksArg = sinks;

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &outArg,
                        &sqArg, &skvPtrArg, &nhArg, &nkvArg, &hdArg,
                        &poPtrArg, &swArg, &sinksArg};

        int numBlocks = seqQ * numHeads;
        const int TileKv = 256;
        uint sharedBytes = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));

        CudaDriverApi.cuLaunchKernel(_attentionDynFunc,
                (uint)numBlocks, 1, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }
    #pragma warning restore CS1573

    /// <summary>True when the in-place quantized-KV attention kernels (issue #1850, <c>attention_kvq.ptx</c>) are loaded.</summary>
    public bool HasAttentionKvq => _attentionKvqFunc != 0 && _attentionKvqDynFunc != 0;

    /// <summary>
    /// Launches since process start of the eager <see cref="LaunchAttentionKvq"/> only (<see cref="LaunchAttentionKvqDyn"/> is
    /// issued once at graph capture and never per replay, so it is not counted). Diagnostics: lets a test prove the in-place path ran.
    /// </summary>
    internal static long AttentionKvqLaunches;

    /// <summary>Launches since process start of <see cref="LaunchAttentionFlashPrefillKvq"/> with a quantized K/V pair.</summary>
    internal static long AttentionFlashPrefillKvqLaunches;

    /// <summary>Launches since process start of <see cref="LaunchAttentionFlashPrefillKvq"/> with F16 K/V (null formats; #1923).</summary>
    internal static long AttentionFlashPrefillF16Launches;

    private static int KvqFormatCode(KvCacheDType dtype) => dtype switch
    {
        KvCacheDType.Q8_0 => 1,
        KvCacheDType.Q4_0 => 2,
        _ => throw new NotSupportedException($"In-place KV attention does not support {dtype} blocks."),
    };

    /// <summary>
    /// <see cref="LaunchAttention"/> over <see cref="CudaQuantizedKvCache"/> storage read in place (issue #1850): row
    /// <c>t &lt; quantLen</c> of the history is a KV-format <paramref name="kDtype"/> / <paramref name="vDtype"/> row
    /// (Q8_0 or Q4_0) of <paramref name="kQuant"/> / <paramref name="vQuant"/>; later rows are FP16 at ring slot
    /// <c>t % window</c> of <paramref name="kRing"/> / <paramref name="vRing"/> (window 0: no ring). Same grid, shared memory,
    /// masking, sinks and output as <c>attention_f16</c>, and bit-identical to dequantizing the history into an FP16 scratch
    /// and running it.
    /// </summary>
    #pragma warning disable CS1573 // match LaunchAttention; params are self-documenting
    public void LaunchAttentionKvq(nint q, nint kQuant, nint vQuant, nint kRing, nint vRing, nint output,
                                   int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                   int positionOffset, int slidingWindow, nint stream, nint sinks,
                                   KvCacheDType kDtype, KvCacheDType vDtype, int quantLen, int window)
    {
        if (_attentionKvqFunc == 0)
            throw new InvalidOperationException("attention_kvq kernel is not loaded (attention_kvq.ptx missing/stale).");
        if (window <= 0 && quantLen < seqKv)
            throw new ArgumentException("Without a window every row must be quantized (quantLen >= seqKv).", nameof(quantLen));
        nint qArg = q, kArg = kQuant, vArg = vQuant, krArg = kRing, vrArg = vRing, outArg = output, sinksArg = sinks;
        int sqArg = seqQ, skvArg = seqKv, nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int poArg = positionOffset, swArg = slidingWindow;
        int kfArg = KvqFormatCode(kDtype), vfArg = KvqFormatCode(vDtype), qlArg = quantLen, wArg = window;

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &krArg, &vrArg, &outArg,
                        &sqArg, &skvArg, &nhArg, &nkvArg, &hdArg, &poArg, &swArg, &sinksArg,
                        &kfArg, &vfArg, &qlArg, &wArg};

        const int TileKv = 256;
        uint sharedBytes = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));
        Interlocked.Increment(ref AttentionKvqLaunches);
        CudaDriverApi.cuLaunchKernel(_attentionKvqFunc,
                (uint)(seqQ * numHeads), 1, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Graph-capture variant of <see cref="LaunchAttentionKvq"/>: <c>seqKv</c> and <c>positionOffset</c> are read from the
    /// device ints at <paramref name="seqKvPtr"/> / <paramref name="positionOffsetPtr"/>, and the quantized row count is derived
    /// device-side as <c>max(0, seqKv - window)</c> (window 0: every row), the invariant the captured quantize-on-evict keeps.
    /// </summary>
    public void LaunchAttentionKvqDyn(nint q, nint kQuant, nint vQuant, nint kRing, nint vRing, nint output,
                                      int seqQ, nint seqKvPtr, int numHeads, int numKvHeads, int headDim,
                                      nint positionOffsetPtr, int slidingWindow, nint stream, nint sinks,
                                      KvCacheDType kDtype, KvCacheDType vDtype, int window)
    {
        if (_attentionKvqDynFunc == 0)
            throw new InvalidOperationException("attention_kvq_dyn kernel is not loaded (attention_kvq.ptx missing/stale).");
        nint qArg = q, kArg = kQuant, vArg = vQuant, krArg = kRing, vrArg = vRing, outArg = output, sinksArg = sinks;
        int sqArg = seqQ;
        nint skvPtrArg = seqKvPtr, poPtrArg = positionOffsetPtr;
        int nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim, swArg = slidingWindow;
        int kfArg = KvqFormatCode(kDtype), vfArg = KvqFormatCode(vDtype), wArg = window;

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &krArg, &vrArg, &outArg,
                        &sqArg, &skvPtrArg, &nhArg, &nkvArg, &hdArg, &poPtrArg, &swArg, &sinksArg,
                        &kfArg, &vfArg, &wArg};

        const int TileKv = 256;
        uint sharedBytes = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));
        CudaDriverApi.cuLaunchKernel(_attentionKvqDynFunc,
                (uint)(seqQ * numHeads), 1, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }
    #pragma warning restore CS1573

    /// <summary>
    /// Dynamic shared memory of the pre-E4 flash prefill kvq layout (Q tile + double-buffered K / V) for a head dim and GQA group:
    /// what the legacy TurboQuant <c>_tqtq</c> entries (and a pre-#1943 PTX) take, and an upper bound on the E4 entries' static
    /// shared memory at every group (those hold no Q tile).
    /// </summary>
    public static int AttentionFlashPrefillKvqSmemBytes(int headDim, int group)
        => (group * 16 * (headDim + 8) + 2 * 2 * 16 * (headDim + 8)) * 2;

    /// <summary>
    /// Pure shape check for <see cref="LaunchAttentionFlashPrefillKvq"/>: head_dim 64 or 128, GQA dividing evenly with a group
    /// of at most 8 (one warp per query head) and the shared memory within the opt-in cap.
    /// </summary>
    public static bool IsAttentionFlashPrefillKvqShape(int numHeads, int numKvHeads, int headDim)
    {
        if (headDim is not (64 or 128) || numKvHeads <= 0 || numHeads % numKvHeads != 0) return false;
        int group = numHeads / numKvHeads;
        return group <= 8 && AttentionFlashPrefillKvqSmemBytes(headDim, group) <= AttentionFlashPrefillHd256MaxSmemBytes;
    }

    private int FlashPrefillKvqIndex(int headDim, KvCacheDType? kDtype, KvCacheDType? vDtype)
    {
        int hd = headDim == 64 ? 0 : headDim == 128 ? 1 : -1;
        int f = kDtype is null && vDtype is null ? 4 : kDtype is { } k && vDtype is { } v ? KvqIndex(k, v) : -1;
        return hd < 0 || f < 0 ? -1 : hd * 5 + f;
    }

    /// <summary>
    /// True when the dense flash prefill kvq kernel (issue #1850) for this head dim and K/V pair is loaded. Null formats name the
    /// F16-KV entry (the kernel-level oracle).
    /// </summary>
    public bool HasAttentionFlashPrefillKvq(int headDim, KvCacheDType? kDtype, KvCacheDType? vDtype)
    {
        int i = FlashPrefillKvqIndex(headDim, kDtype, vDtype);
        return i >= 0 && _attentionFlashPrefillKvqFuncs[i] != 0;
    }

    /// <summary>
    /// Tensor-core causal prefill attention over the dense quantized KV cache (issue #1850). <paramref name="q"/> is F16
    /// <c>[seqQ, numHeads*headDim]</c>; <paramref name="k"/> / <paramref name="v"/> are the raw KV-format blocks of rows
    /// <c>[0, seqKv)</c> (or F16 rows when both formats are null); <paramref name="output"/> is F16 <c>[seqQ, numHeads*headDim]</c>,
    /// the <c>attention_f16</c> layout. Query row i attends keys <c>0..positionOffset+i</c> with scale <c>1/sqrt(headDim)</c>.
    /// Caller checks <see cref="IsAttentionFlashPrefillKvqShape"/> and <see cref="HasAttentionFlashPrefillKvq"/>; no sliding
    /// window, sinks or FP16 ring.
    /// </summary>
    public void LaunchAttentionFlashPrefillKvq(nint q, nint k, nint v, KvCacheDType? kDtype, KvCacheDType? vDtype,
        nint output, int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim, int positionOffset, nint stream)
    {
        int idx = FlashPrefillKvqIndex(headDim, kDtype, vDtype);
        if (idx < 0 || _attentionFlashPrefillKvqFuncs[idx] == 0)
            throw new InvalidOperationException(
                $"attention_flash_mma_prefill_kvq kernel for hd{headDim} {kDtype?.ToString() ?? "F16"}/{vDtype?.ToString() ?? "F16"} is not loaded.");
        if (!IsAttentionFlashPrefillKvqShape(numHeads, numKvHeads, headDim))
            throw new ArgumentException($"Unsupported shape for the flash prefill kvq kernel: {numHeads}/{numKvHeads}/{headDim}.");
        DotLLM.Core.Attention.AttentionSpanInvariant.AssertTight(seqKv, positionOffset, seqQ, "CUDA");
        if (kDtype is not null)
        {
            // #1923: the quantized entries copy raw head rows with cp.async of 8 B (hd128) / 4 B (hd64); every head row is then
            // aligned iff the base is.
            int align = headDim == 128 ? 8 : 4;
            if ((k % align) != 0 || (v % align) != 0)
                throw new ArgumentException($"flash prefill kvq needs {align}-byte-aligned K/V block bases (hd{headDim}).");
            Interlocked.Increment(ref AttentionFlashPrefillKvqLaunches);
        }
        else
        {
            // F16 K/V tiles are copied with 16-byte cp.async and Q tiles read as uint4 (#1923 review M4).
            if (((k | v | q) & 15) != 0)
                throw new ArgumentException("flash prefill kvq needs 16-byte-aligned Q and F16 K/V bases.");
            Interlocked.Increment(ref AttentionFlashPrefillF16Launches);
        }

        int group = numHeads / numKvHeads;
        bool legacy = UseFlashPrefillKvqLegacy(idx, headDim, group);
        nint fn = legacy ? _attentionFlashPrefillKvqLegacyFuncs[idx] : _attentionFlashPrefillKvqFuncs[idx];
        uint smem = (uint)(!legacy && _attentionFlashPrefillKvqStaticSmem[idx] > 0 ? 0 : AttentionFlashPrefillKvqSmemBytes(headDim, group));
        if (legacy) Interlocked.Increment(ref AttentionFlashPrefillKvqLegacyBodyLaunches);
        nint qArg = q, kArg = k, vArg = v, oArg = output;
        int sqArg = seqQ, skvArg = seqKv, nhArg = numHeads, nkvArg = numKvHeads, poArg = positionOffset;
        float scArg = 1f / MathF.Sqrt(headDim);
        if (FlashPrefillKvqScaleUlpNudge != 0)   // #1953 control arm only: one F32 ulp on the softmax scale
            scArg = FlashPrefillKvqScaleUlpNudge > 0 ? MathF.BitIncrement(scArg) : MathF.BitDecrement(scArg);
        void** args = stackalloc void*[] { &qArg, &kArg, &vArg, &oArg, &sqArg, &skvArg, &nhArg, &nkvArg, &poArg, &scArg };
        CudaDriverApi.cuLaunchKernel(fn,
                (uint)((seqQ + 15) / 16), (uint)numKvHeads, 1, (uint)(group * 32), 1, 1,
                smem, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Launches since process start of the flash prefill kvq kernel that took the <c>_legacy</c> (pre-E4) body (#1943).</summary>
    internal static long AttentionFlashPrefillKvqLegacyBodyLaunches;

    /// <summary>Test / A/B override of the #1943 body choice: null = by occupancy, true = always legacy, false = always E4.</summary>
    internal static bool? FlashPrefillKvqLegacyBodyOverride;

    /// <summary>
    /// True when the <c>_legacy</c> twin of entry <paramref name="idx"/> keeps more blocks resident per SM than the E4 entry at this
    /// group (cuOccupancyMaxActiveBlocksPerMultiprocessor, each with its own shared memory); ties go to E4. A PTX without twins (pre-E4,
    /// or a test build) always takes the plain entry.
    /// </summary>
    internal bool UseFlashPrefillKvqLegacy(int idx, int headDim, int group)
    {
        nint lf = _attentionFlashPrefillKvqLegacyFuncs[idx];
        if (lf == 0 || _attentionFlashPrefillKvqStaticSmem[idx] == 0) return false;
        if (FlashPrefillKvqLegacyBodyOverride is { } forced) return forced;
        int slot = idx * 9 + group;
        byte c = _attentionFlashPrefillKvqLegacyChoice[slot];
        if (c == 0)
        {
            CudaDriverApi.cuOccupancyMaxActiveBlocksPerMultiprocessor(out int e4, _attentionFlashPrefillKvqFuncs[idx], group * 32, 0)
                .ThrowOnError();
            CudaDriverApi.cuOccupancyMaxActiveBlocksPerMultiprocessor(out int old, lf, group * 32,
                (nuint)AttentionFlashPrefillKvqSmemBytes(headDim, group)).ThrowOnError();
            c = (byte)(0x10 | (old > e4 ? 1 : 0));
            _attentionFlashPrefillKvqLegacyChoice[slot] = c;
        }
        return (c & 1) != 0;
    }

    /// <summary>Static shared memory of the loaded flash prefill kvq entry (0 = a pre-E4 entry on the dynamic layout; #1943).</summary>
    internal int AttentionFlashPrefillKvqStaticSmemBytes(int headDim, KvCacheDType? kDtype, KvCacheDType? vDtype)
    {
        int i = FlashPrefillKvqIndex(headDim, kDtype, vDtype);
        return i < 0 ? 0 : _attentionFlashPrefillKvqStaticSmem[i];
    }

    /// <summary>True when the scalar in-place TurboQuant attention kernel (#1892 Task 6, <c>attention_kvtq.ptx</c>) is loaded.</summary>
    public bool HasAttentionKvTq => _attentionKvTqFunc != 0;

    /// <summary>Launches since process start of <see cref="LaunchAttentionKvTq"/> (diagnostics: a test can prove the scalar TQ arm ran).</summary>
    internal static long AttentionKvTqLaunches;

    /// <summary>Launches since process start of <see cref="LaunchAttentionFlashPrefillKvTq"/>.</summary>
    internal static long AttentionFlashPrefillKvTqLaunches;

    private static void CheckKvTq(int headDim, int mseBits, int codeUintsPerVec, TqNormFormat normFormat)
    {
        if (headDim <= 0 || (headDim & (headDim - 1)) != 0 || headDim > 256)
            throw new ArgumentException($"TurboQuant attention needs a power-of-two head_dim <= 256; got {headDim}.", nameof(headDim));
        if (mseBits is < 1 or > 8) throw new ArgumentOutOfRangeException(nameof(mseBits));
        if (codeUintsPerVec <= 0) throw new ArgumentOutOfRangeException(nameof(codeUintsPerVec));
        if (normFormat is not (TqNormFormat.F32Reference or TqNormFormat.F16 or TqNormFormat.Bf16))
            throw new NotSupportedException($"TurboQuant attention supports F32Reference, F16 and Bf16 norms; got {normFormat}.");
    }

    /// <summary>
    /// Scalar attention over the dense in-place TurboQuant KV cache, read in code space (#1892 Task 6, <c>attention_kvtq</c>).
    /// <paramref name="q"/> is F16 <c>[seqQ, numHeads*headDim]</c> ALREADY rotated into K code space (<see cref="LaunchTqRotateQ"/>
    /// with the K signs); <paramref name="output"/> receives the F16 V-code-space output, which the caller rotates back with
    /// <see cref="LaunchTqRotateOF16"/> and the V signs. K / V rows <c>[0, seqKv)</c> are <paramref name="mseBits"/>-bit codes at
    /// <paramref name="codeUintsPerVec"/> words per (position, kv head) plus one norm per head vector in
    /// <paramref name="normFormat"/>; <paramref name="centroids"/> is the F32 Lloyd-Max table. Same grid, shared memory, causal
    /// masking, sliding window and sinks as <see cref="LaunchAttentionKvq"/>; there is no FP16 window ring.
    /// </summary>
    #pragma warning disable CS1573
    public void LaunchAttentionKvTq(nint q, nint kCodes, nint vCodes, nint kNorms, nint vNorms, nint centroids, nint output,
                                    int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                    int positionOffset, int slidingWindow, nint stream, nint sinks,
                                    int mseBits, int codeUintsPerVec, TqNormFormat normFormat)
    {
        if (_attentionKvTqFunc == 0)
            throw new InvalidOperationException("attention_kvtq kernel is not loaded (attention_kvtq.ptx missing/stale).");
        CheckKvTq(headDim, mseBits, codeUintsPerVec, normFormat);
        if (numKvHeads <= 0 || numHeads % numKvHeads != 0)
            throw new ArgumentException($"num_heads {numHeads} must be a multiple of num_kv_heads {numKvHeads}.");
        if (seqQ <= 0) return;
        nint qArg = q, kcArg = kCodes, vcArg = vCodes, knArg = kNorms, vnArg = vNorms, ceArg = centroids, outArg = output, sinksArg = sinks;
        int sqArg = seqQ, skvArg = seqKv, nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int poArg = positionOffset, swArg = slidingWindow, mbArg = mseBits, cuArg = codeUintsPerVec, nfArg = (int)normFormat;

        void** args = stackalloc void*[] {&qArg, &kcArg, &vcArg, &knArg, &vnArg, &ceArg, &outArg,
                        &sqArg, &skvArg, &nhArg, &nkvArg, &hdArg, &poArg, &swArg, &sinksArg,
                        &mbArg, &cuArg, &nfArg};

        const int TileKv = 256;
        uint sharedBytes = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));
        Interlocked.Increment(ref AttentionKvTqLaunches);
        CudaDriverApi.cuLaunchKernel(_attentionKvTqFunc,
                (uint)(seqQ * numHeads), 1, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }
    #pragma warning restore CS1573

    /// <summary>True when the tensor-core in-place TurboQuant prefill kernel (#1892 Task 6) for this head dim (64 / 128) is loaded.</summary>
    public bool HasAttentionFlashPrefillKvTq(int headDim)
        => headDim switch { 64 => _attentionFlashPrefillKvTqFuncs[0] != 0, 128 => _attentionFlashPrefillKvTqFuncs[1] != 0, _ => false };

    /// <summary>Bit widths with a specialised tensor-core TurboQuant prefill entry (#1924 E1).</summary>
    private static readonly int[] TqSpecBits = { 2, 3, 4, 8 };

    private static int TqSpecBitsIndex(int bits) => bits switch { 2 => 0, 3 => 1, 4 => 2, 8 => 3, _ => -1 };

    /// <summary>Which tensor-core TurboQuant prefill entry <see cref="LaunchAttentionFlashPrefillKvTq"/> runs (#1924 A/B).</summary>
    public enum TqPrefillVariant
    {
        /// <summary>The generic <c>_tqtq</c> entry: runtime bits, per-element <c>half(norm * centroid)</c> from global memory.</summary>
        Legacy,
        /// <summary>The bit-specialised <c>_tq{2,3,4,8}</c> entry: shared-memory centroid table, norms applied to the score and P (E1).</summary>
        Specialized,
        /// <summary>E1 plus cp.async-staged raw code rows and one decoded K / V tile (<c>_tq{2,3,4,8}_cpa</c>, E3).</summary>
        Staged,
    }

    /// <summary>
    /// <c>DOTLLM_CUDA_TQ_PREFILL</c> = <c>legacy</c> | <c>spec</c> | <c>cpa</c> picks the TurboQuant prefill entry for the #1924 A/B;
    /// unset = <see cref="DefaultTqPrefillVariantFor"/>. A variant that does not apply to a launch falls back (cpa -> spec -> legacy).
    /// </summary>
    private static readonly TqPrefillVariant? s_tqPrefillEnvVariant = Environment.GetEnvironmentVariable("DOTLLM_CUDA_TQ_PREFILL")?.ToLowerInvariant() switch
    {
        "legacy" => TqPrefillVariant.Legacy,
        "spec" => TqPrefillVariant.Specialized,
        "cpa" or "staged" or "e3" => TqPrefillVariant.Staged,
        "specialized" or "specialised" or "e1" => TqPrefillVariant.Specialized,
        null or "" => null,
        var other => WarnUnknownTqPrefill(other),
    };

    /// <summary>The TurboQuant prefill entry used when neither the environment nor a test override picks one.</summary>
    /// <remarks>#1924, James 2026-11-22: Staged (E3), on the model-level bench (framework RTX 3060, Qwen3-4B Q4_K_M tq4, prefill
    /// chunk 1024): 1.34x legacy at 7K and 2.16x at 32K; 0.983x q4_0 at 7K (counted as parity) and 1.113x at 32K, with 8% fewer KV
    /// bytes per token. tq3 has its own default (<see cref="DefaultTq3PrefillVariant"/>). Legacy stays reachable with
    /// <c>DOTLLM_CUDA_TQ_PREFILL=legacy</c>. Staged falls back to Specialized (hd64 tq3, unaligned code buffers), then Legacy.</remarks>
    internal const TqPrefillVariant DefaultTqPrefillVariant = TqPrefillVariant.Staged;

    /// <summary>
    /// The tq3 default (#1924). Staged: after #1922's v2 TurboQuant decode merged, Qwen3-4B tq3 had better KL than legacy (0.4259 vs
    /// 0.4311) but 24/33 top-1 against a fixed floor of legacy 26 - 1. James 2026-11-23 ("band top-1 too"): the top-1 floor is legacy
    /// minus the control arms' own top-1 spread (they spanned 22-26/33 on that run), derived per run like the KL band.
    /// </summary>
    internal const TqPrefillVariant DefaultTq3PrefillVariant = TqPrefillVariant.Staged;

    /// <summary>The entry used for <paramref name="mseBits"/> when neither the environment nor a test override picks one.</summary>
    internal static TqPrefillVariant DefaultTqPrefillVariantFor(int mseBits)
        => mseBits == 3 ? DefaultTq3PrefillVariant : DefaultTqPrefillVariant;

    private static int s_tqPrefillEntryReported;

    /// <summary>
    /// Test-only (#1924, James 2026-11-22): +1 / -1 moves the TurboQuant prefill's softmax scale by one F32 ulp, a deliberate 1-ULP
    /// perturbation of an otherwise unchanged entry. Its KL-to-F16 movement is the drift band the depth gate's tolerance comes from.
    /// </summary>
    internal static int TqPrefillScaleUlpNudge;

    /// <summary>
    /// #1953 sensitivity control for the F16 flash KL gate (James 2026-11-24, as #1928): +1 / -1 moves the kvq flash prefill's
    /// softmax scale by one F32 ulp, an arm that differs from the real one by a single rounding. 0 (default) in production.
    /// </summary>
    internal static int FlashPrefillKvqScaleUlpNudge;

    /// <summary>
    /// An unrecognised non-empty <c>DOTLLM_CUDA_TQ_PREFILL</c> is said once on stderr (an A/B arm labelled with a typo would otherwise
    /// silently run the default) and then ignored.
    /// </summary>
    private static TqPrefillVariant? WarnUnknownTqPrefill(string value)
    {
        Console.Error.WriteLine($"dotLLM CUDA: DOTLLM_CUDA_TQ_PREFILL={value} is not legacy|spec|cpa (or staged|e1|e3); using the default entry");
        return null;
    }

    /// <summary>Test / bench override of the TurboQuant prefill entry; null = automatic (<see cref="DefaultTqPrefillVariantFor"/>).</summary>
    internal static TqPrefillVariant? TqPrefillVariantOverride;

    /// <summary>Launches since process start that ran a specialised <c>_tq{bits}</c> entry (a subset of <see cref="AttentionFlashPrefillKvTqLaunches"/>).</summary>
    internal static long AttentionFlashPrefillKvTqSpecLaunches;

    /// <summary>Launches since process start that ran a staged <c>_tq{bits}_cpa</c> entry (a subset of <see cref="AttentionFlashPrefillKvTqLaunches"/>).</summary>
    internal static long AttentionFlashPrefillKvTqCpaLaunches;

    /// <summary>True when the cp.async-staged TurboQuant prefill entry (#1924 E3) for this head dim and bit width is loaded.</summary>
    public bool HasAttentionFlashPrefillKvTqStaged(int headDim, int mseBits)
    {
        int hd = headDim == 64 ? 0 : headDim == 128 ? 1 : -1, b = TqSpecBitsIndex(mseBits);
        return hd >= 0 && b >= 0 && _attentionFlashPrefillKvTqCpaFuncs[hd * 4 + b] != 0;
    }

    /// <summary>True when the bit-specialised TurboQuant prefill entry for this head dim and bit width is loaded (#1924 E1).</summary>
    public bool HasAttentionFlashPrefillKvTqSpecialized(int headDim, int mseBits)
    {
        int hd = headDim == 64 ? 0 : headDim == 128 ? 1 : -1, b = TqSpecBitsIndex(mseBits);
        return hd >= 0 && b >= 0 && _attentionFlashPrefillKvTqSpecFuncs[hd * 4 + b] != 0;
    }

    /// <summary>
    /// Dynamic shared memory of a specialised TurboQuant prefill entry (#1924), matching the layouts in attention_flash_mma_prefill_kvq.cu:
    /// Q <c>[group][16][hd+8]</c> halves, then for E1 two decoded K and V tiles plus the raw 16-bit norms of both (2 x 2 x 16 x 2 B); for
    /// E3 (<paramref name="staged"/>) one decoded K and V tile, the raw code rows of two tiles per side (2 x 2 x 16 x CodeUintsPerVec x 4 B)
    /// and one tile's norms (2 x 16 x 2 B). Both end with the F16 centroid table (<c>PkTqSpec&lt;BITS&gt;::TABLE_BYTES</c>: tq2 256 x 4
    /// halves, tq3 64 x half2, tq4 256 x half2, tq8 256 halves).
    /// </summary>
    public static int AttentionFlashPrefillKvTqSpecSmemBytes(int headDim, int group, int mseBits, bool staged)
    {
        int table = mseBits switch { 2 => 2048, 3 => 256, 4 => 1024, 8 => 512, _ => throw new ArgumentOutOfRangeException(nameof(mseBits)) };
        int q = group * 16 * (headDim + 8) * 2;
        if (!staged) return q + 2 * 2 * 16 * (headDim + 8) * 2 + table + 2 * 2 * 16 * 2;
        int cu = headDim * mseBits / 32;
        return q + 2 * 16 * (headDim + 8) * 2 + 2 * 2 * 16 * cu * 4 + table + 2 * 16 * 2;
    }

    /// <summary>
    /// Tensor-core causal prefill attention over the dense in-place TurboQuant KV cache (#1892 Task 6,
    /// <c>attention_flash_mma_prefill_kvq_hd{64,128}_tqtq</c>): the <see cref="LaunchAttentionFlashPrefillKvq"/> body with a TQ tile
    /// loader (each element <c>half(norm * centroid[code])</c>). Same code-space contract as <see cref="LaunchAttentionKvTq"/>:
    /// <paramref name="q"/> already rotated with the K signs, <paramref name="output"/> rotated back by the caller. Caller checks
    /// <see cref="IsAttentionFlashPrefillKvqShape"/> and <see cref="HasAttentionFlashPrefillKvTq"/>; no sliding window or sinks.
    /// </summary>
    #pragma warning disable CS1573
    public void LaunchAttentionFlashPrefillKvTq(nint q, nint kCodes, nint vCodes, nint kNorms, nint vNorms, nint centroids, nint output,
        int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim, int positionOffset,
        int mseBits, int codeUintsPerVec, TqNormFormat normFormat, nint stream)
    {
        int hdIdx = headDim == 64 ? 0 : headDim == 128 ? 1 : -1;
        if (hdIdx < 0 || _attentionFlashPrefillKvTqFuncs[hdIdx] == 0)
            throw new InvalidOperationException($"attention_flash_mma_prefill_kvq kernel for hd{headDim} TurboQuant is not loaded.");
        if (!IsAttentionFlashPrefillKvqShape(numHeads, numKvHeads, headDim))
            throw new ArgumentException($"Unsupported shape for the flash prefill kvq kernel: {numHeads}/{numKvHeads}/{headDim}.");
        CheckKvTq(headDim, mseBits, codeUintsPerVec, normFormat);
        DotLLM.Core.Attention.AttentionSpanInvariant.AssertTight(seqKv, positionOffset, seqQ, "CUDA");

        // #1924: a specialised entry needs a compiled-in bit width, a 16-bit norm format (staged raw in shared memory; the F32 oracle
        // format stays on the generic entry) and the TurboQuantLayout word count it was compiled for; the staged one also 16-byte
        // aligned code buffers (cp.async). Fallback order cpa -> spec -> legacy; a test override that cannot be honoured throws.
        int group = numHeads / numKvHeads;
        nint fn = _attentionFlashPrefillKvTqFuncs[hdIdx];
        int smem = AttentionFlashPrefillKvqSmemBytes(headDim, group);
        TqPrefillVariant want = TqPrefillVariantOverride ?? s_tqPrefillEnvVariant ?? DefaultTqPrefillVariantFor(mseBits);
        int bIdx = TqSpecBitsIndex(mseBits);
        bool specOk = bIdx >= 0 && normFormat is TqNormFormat.F16 or TqNormFormat.Bf16
                      && codeUintsPerVec == ((headDim * mseBits + 7) / 8 + 3) / 4;
        TqPrefillVariant ran = TqPrefillVariant.Legacy;
        if (want == TqPrefillVariant.Staged && specOk && _attentionFlashPrefillKvTqCpaFuncs[hdIdx * 4 + bIdx] != 0
            && ((kCodes | vCodes) & 15) == 0)
        {
            fn = _attentionFlashPrefillKvTqCpaFuncs[hdIdx * 4 + bIdx];
            smem = AttentionFlashPrefillKvTqSpecSmemBytes(headDim, group, mseBits, staged: true);
            ran = TqPrefillVariant.Staged;
            Interlocked.Increment(ref AttentionFlashPrefillKvTqCpaLaunches);
        }
        else if (want != TqPrefillVariant.Legacy && specOk && _attentionFlashPrefillKvTqSpecFuncs[hdIdx * 4 + bIdx] != 0
                 && (mseBits != 8 || ((kCodes | vCodes) & 7) == 0))   // E1 tq8 reads uint2 code pairs from global memory
        {
            fn = _attentionFlashPrefillKvTqSpecFuncs[hdIdx * 4 + bIdx];
            smem = AttentionFlashPrefillKvTqSpecSmemBytes(headDim, group, mseBits, staged: false);
            ran = TqPrefillVariant.Specialized;
            Interlocked.Increment(ref AttentionFlashPrefillKvTqSpecLaunches);
        }
        if (TqPrefillVariantOverride is { } forced && forced != ran)
            throw new InvalidOperationException($"TurboQuant prefill variant {forced} requested but not applicable (hd{headDim} b{mseBits} {normFormat}).");
        if (smem > AttentionFlashPrefillHd256MaxSmemBytes)
            throw new ArgumentException($"TurboQuant prefill needs {smem} B of shared memory (> {AttentionFlashPrefillHd256MaxSmemBytes}).");
        Interlocked.Increment(ref AttentionFlashPrefillKvTqLaunches);
        // A/B proof: when the switch is set, say once per process which entry actually ran (the CLI exposes no launch counters).
        if (s_tqPrefillEnvVariant is not null && Interlocked.Exchange(ref s_tqPrefillEntryReported, 1) == 0)
            Console.Error.WriteLine($"dotLLM CUDA: TurboQuant prefill entry {ran} (DOTLLM_CUDA_TQ_PREFILL={s_tqPrefillEnvVariant}, hd{headDim} tq{mseBits})");

        nint qArg = q, kcArg = kCodes, vcArg = vCodes, knArg = kNorms, vnArg = vNorms, ceArg = centroids, oArg = output;
        int sqArg = seqQ, skvArg = seqKv, nhArg = numHeads, nkvArg = numKvHeads, poArg = positionOffset;
        float scArg = 1f / MathF.Sqrt(headDim);
        if (TqPrefillScaleUlpNudge != 0)   // #1924 drift control only: one F32 ulp on the softmax scale
            scArg = TqPrefillScaleUlpNudge > 0 ? MathF.BitIncrement(scArg) : MathF.BitDecrement(scArg);
        int mbArg = mseBits, cuArg = codeUintsPerVec, nfArg = (int)normFormat;
        void** args = stackalloc void*[] { &qArg, &kcArg, &vcArg, &knArg, &vnArg, &ceArg, &oArg,
                                           &sqArg, &skvArg, &nhArg, &nkvArg, &poArg, &scArg, &mbArg, &cuArg, &nfArg };
        CudaDriverApi.cuLaunchKernel(fn,
                (uint)((seqQ + 15) / 16), (uint)numKvHeads, 1, (uint)(group * 32), 1, 1,
                (uint)smem, stream, (nint)args, 0).ThrowOnError();
    }
    #pragma warning restore CS1573

    /// <summary>
    /// Whether the opt-in direct block-table-read paged decode attention kernel (issue #200,
    /// <c>attention_f16_paged</c>) is available in the loaded PTX. False on a stale build --
    /// callers must keep using <see cref="CudaPagedKvCache"/>'s gather-based
    /// <c>PrepareAttentionScratch</c> + <see cref="LaunchAttention"/> path unconditionally.
    /// </summary>
    public bool HasAttentionF16Paged => _attentionPagedFunc != 0;

    /// <summary>
    /// Enables <see cref="LaunchAttentionPaged"/> in <c>CudaTransformerModel</c>'s paged-cache
    /// decode dispatch, in place of the gather-into-scratch path. Default ON since #1839: the
    /// gather issued two D2D copies per block per layer every decode step (~3,440 copies/token at
    /// 686 tokens on a 40-layer model) and made paged decode 5x slower than non-paged on an
    /// RTX 3060. Set <c>DOTLLM_ATTN_PAGED_NATIVE=0</c> to force the gather path.
    /// </summary>
    public static bool EnableNativePagedAttention { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_ATTN_PAGED_NATIVE") != "0";

    /// <summary>
    /// Issue #200: direct block-table-read paged decode attention. Same online-softmax math
    /// and launch geometry as <see cref="LaunchAttention"/> (one block per (query_token,
    /// query_head), same tiled shared-memory layout) -- the only difference is that K/V rows
    /// are resolved through <paramref name="kBlockPtrs"/>/<paramref name="vBlockPtrs"/> (a
    /// small per-layer device array of block base pointers, see
    /// <see cref="CudaPagedKvCache.PrepareNativeBlockPtrs"/>) instead of a flat contiguous
    /// buffer, eliminating the D2D gather <see cref="CudaPagedKvCache.PrepareAttentionScratch"/>
    /// would otherwise need to run before this launch.
    /// </summary>
    /// <param name="kBlockPtrs">Device pointer to an array of <c>ceil(seqKv/blockSize)</c> device pointers (K blocks, this layer).</param>
    /// <param name="vBlockPtrs">Device pointer to an array of <c>ceil(seqKv/blockSize)</c> device pointers (V blocks, this layer).</param>
    /// <param name="blockSize">Tokens per block (<see cref="CudaKvBlockPool.BlockSize"/>).</param>
    #pragma warning disable CS1573 // match LaunchAttention; remaining params are self-documenting
    public void LaunchAttentionPaged(nint q, nint kBlockPtrs, nint vBlockPtrs, nint output,
                                      int seqQ, int seqKv, int blockSize,
                                      int numHeads, int numKvHeads, int headDim,
                                      int positionOffset, int slidingWindow, nint stream)
    {
        if (_attentionPagedFunc == 0)
            throw new InvalidOperationException(
                "attention_f16_paged is not available in the loaded PTX (stale build). " +
                "Check HasAttentionF16Paged before calling LaunchAttentionPaged.");

        nint qArg = q, kbpArg = kBlockPtrs, vbpArg = vBlockPtrs, outArg = output;
        int sqArg = seqQ, skvArg = seqKv, bsArg = blockSize;
        int nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int poArg = positionOffset, swArg = slidingWindow;

        void** args = stackalloc void*[] {&qArg, &kbpArg, &vbpArg, &outArg,
                        &sqArg, &skvArg, &bsArg, &nhArg, &nkvArg, &hdArg,
                        &poArg, &swArg};

        int numBlocks = seqQ * numHeads;
        // Same shared-memory layout/size as LaunchAttention (q_shared+score_tile+out_accum+warp_scratch).
        const int TileKv = 256;
        uint sharedBytes = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));

        CudaDriverApi.cuLaunchKernel(_attentionPagedFunc,
                (uint)numBlocks, 1, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }
    #pragma warning restore CS1573

    /// <summary>
    /// Diagnostic-only (issue #213): reports register/local-memory usage for the
    /// <c>attention_f16</c> vs <c>attention_f16_dyn</c> compiled functions, to check for an
    /// occupancy-affecting compiled-code difference between the two entry points without
    /// needing Nsight Compute. Returns (numRegsScalar, numRegsDyn, localBytesScalar, localBytesDyn).
    /// </summary>
    internal (int regsScalar, int regsDyn, int localScalar, int localDyn) DebugGetAttentionFuncStats()
    {
        CudaDriverApi.cuFuncGetAttribute(out int regsScalar,
            CudaDriverApi.CU_FUNC_ATTRIBUTE_NUM_REGS, _attentionFunc).ThrowOnError();
        CudaDriverApi.cuFuncGetAttribute(out int regsDyn,
            CudaDriverApi.CU_FUNC_ATTRIBUTE_NUM_REGS, _attentionDynFunc).ThrowOnError();
        CudaDriverApi.cuFuncGetAttribute(out int localScalar,
            CudaDriverApi.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, _attentionFunc).ThrowOnError();
        CudaDriverApi.cuFuncGetAttribute(out int localDyn,
            CudaDriverApi.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, _attentionDynFunc).ThrowOnError();
        return (regsScalar, regsDyn, localScalar, localDyn);
    }

    /// <summary>Attention variant that reads the query position from device memory.</summary>
    public void LaunchAttentionPos(nint q, nint k, nint v, nint output, nint positions,
                                   int seqQ, int seqKv,
                                   int numHeads, int numKvHeads, int headDim,
                                   int slidingWindow, nint stream)
    {
        nint qArg = q, kArg = k, vArg = v, outArg = output, posArg = positions;
        int sqArg = seqQ, skvArg = seqKv;
        int nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int swArg = slidingWindow;

        void** args = stackalloc void*[] {&qArg, &kArg, &vArg, &outArg, &posArg,
                        &sqArg, &skvArg, &nhArg, &nkvArg, &hdArg, &swArg};

        int numBlocks = seqQ * numHeads;
        const int TileKv = 256;
        uint sharedBytes = (uint)((headDim + TileKv + headDim + 32) * sizeof(float));

        CudaDriverApi.cuLaunchKernel(_attentionPosFunc,
                (uint)numBlocks, 1, 1, BlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when the graph-friendly KV write kernel is loaded (PTX present).</summary>
    public bool HasKvWriteKernel => _kvWriteModule != null;

    /// <summary>
    /// Writes one row of <paramref name="kvStride"/> FP16 elements from
    /// <paramref name="src"/> to <paramref name="dstBase"/><c> + posPtr[0] * kvStride</c>.
    /// Replaces a host-side <c>cuMemcpyDtoDAsync</c> for the decode KV-cache
    /// update so the destination address is computed device-side and stable
    /// across <c>cuGraphLaunch</c> replays.
    /// </summary>
    public void LaunchKvWriteOneF16(nint src, nint dstBase, int kvStride, nint posPtr, nint stream)
    {
        if (_kvWriteModule == null)
            throw new InvalidOperationException(
                "KV write kernel not available. Compile native/kernels/kv_write.cu to PTX.");

        nint srcArg = src, dstArg = dstBase, posArg = posPtr;
        int kvArg = kvStride;
        void** args = stackalloc void*[] { &srcArg, &dstArg, &kvArg, &posArg };
        uint gridDim = (uint)((kvStride + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_kvWriteOneF16Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Writes a single FP16 row into the per-layer ring buffer at slot
    /// <c>posPtr[0] % windowSize</c>. Graph-friendly counterpart to a
    /// host-computed <c>cuMemcpyDtoDAsync</c> into <c>_keysWindow[layer]</c>.
    /// </summary>
    public void LaunchKvWriteOneF16Ring(nint src, nint ringBase, int kvStride, int windowSize,
                                         nint posPtr, nint stream)
    {
        if (_kvWriteModule == null)
            throw new InvalidOperationException(
                "KV write kernel not available. Compile native/kernels/kv_write.cu to PTX.");

        nint srcArg = src, ringArg = ringBase, posArg = posPtr;
        int kvArg = kvStride, wsArg = windowSize;
        void** args = stackalloc void*[] { &srcArg, &ringArg, &kvArg, &wsArg, &posArg };
        uint gridDim = (uint)((kvStride + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_kvWriteOneF16RingFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Eager dequantization of a contiguous run of KV-format blocks (as written by
    /// <see cref="LaunchQuantKv"/>) to FP16. KV Q4_0 packs ADJACENT PAIRS (low nibble = even
    /// element), which differs from the GGUF weight layout <see cref="LaunchDequantToF16"/>
    /// unpacks -- use this, not the generic weight dequant, for any KV-cache data (issue #956).
    /// Q8_0 shares the weight layout and is forwarded to the generic kernel.
    /// </summary>
    public void LaunchKvDequantToF16(nint src, KvCacheDType dtype, nint dst, int totalElements, nint stream)
    {
        switch (dtype)
        {
            case KvCacheDType.Q8_0:
                LaunchDequantToF16(src, QuantizationType.Q8_0, dst, totalElements, stream);
                return;
            case KvCacheDType.Q4_0:
            {
                if (_kvDequantQ4_0Func == 0)
                    throw new InvalidOperationException(
                        "kv_dequant_q4_0 not loaded (kv_write.ptx missing/stale). Rebuild native PTX.");
                nint srcArg = src, dstArg = dst;
                int totalBlocks = totalElements / 32;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] { &srcArg, &dstArg, &tbArg };
                uint gridDim = (uint)Math.Min((totalBlocks + 7) / 8, MaxDequantGridSize);
                if (gridDim == 0) gridDim = 1;
                CudaDriverApi.cuLaunchKernel(_kvDequantQ4_0Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }
            default:
                throw new NotSupportedException($"KV dequant not supported for {dtype}.");
        }
    }

    /// <summary>True when the fused decode-step RoPE+KV-write kernel is loaded (PTX present).</summary>
    public bool HasFusedRopeKvWriteKernel => _fusedRopeKvWriteModule != null;

    /// <summary>
    /// Fused decode-step (seqLen=1) RoPE + KV-cache write.
    /// Replaces three eager launches per layer (rope_f16 + 2× cuMemcpyDtoDAsync) with one.
    /// Q is rotated in place on <paramref name="qSrc"/>; K is rotated and the rotated row
    /// is written to <paramref name="kCacheBase"/><c> + cachePos * kvStride</c>; V is plain-copied
    /// to <paramref name="vCacheBase"/><c> + cachePos * kvStride</c>.
    /// <para>
    /// <paramref name="ropeInvFreq"/> / <paramref name="ropeMscale"/> carry the dense-YaRN
    /// scaling (#366) — see <see cref="LaunchRoPEF32"/> for the contract. This launcher is
    /// the one that matters most for YaRN: decode takes it by default, so leaving it
    /// unscaled would mis-rotate every generated token. Both values are model constants,
    /// so baking them into a captured CUDA graph is safe (the per-step values — positions
    /// and cache row — are already read from device memory by the Dyn variant).
    /// </para>
    /// </summary>
    public void LaunchFusedRopeKvWriteF16(
        nint qSrc, nint kSrc, nint vSrc,
        nint kCacheBase, nint vCacheBase,
        nint positionsDevice, int cachePos,
        int numHeads, int numKvHeads, int headDim,
        int ropeDim, int kvStride, float theta, int ropeType,
        nint stream, nint ropeInvFreq = 0, float ropeMscale = 1.0f)
    {
        if (_fusedRopeKvWriteModule == null)
            throw new InvalidOperationException(
                "Fused RoPE+KV-write kernel not available. Compile native/kernels/fused_rope_kv_write.cu to PTX.");

        nint qArg = qSrc, kArg = kSrc, vArg = vSrc;
        nint kCacheArg = kCacheBase, vCacheArg = vCacheBase;
        nint posArg = positionsDevice;
        int cachePosArg = cachePos;
        int nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int rdArg = ropeDim, kvStrideArg = kvStride;
        float thetaArg = theta;
        int rtArg = ropeType;
        nint invFreqArg = ropeInvFreq;
        float mscaleArg = ropeMscale;

        void** args = stackalloc void*[] {
            &qArg, &kArg, &vArg, &kCacheArg, &vCacheArg,
            &posArg, &cachePosArg,
            &nhArg, &nkvArg, &hdArg,
            &rdArg, &kvStrideArg,
            &thetaArg, &rtArg,
            &invFreqArg, &mscaleArg
        };

        int halfRope = ropeDim / 2;
        int tail = headDim - ropeDim;
        int totalThreads = numHeads * halfRope                     // Q rotation pairs
                         + numKvHeads * halfRope                   // K rotation pairs
                         + numKvHeads * tail                       // K tail copy
                         + numKvHeads * headDim;                   // V copy
        uint gridDim = (uint)((totalThreads + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_fusedRopeKvWriteF16Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Graph-friendly variant of <see cref="LaunchFusedRopeKvWriteF16"/>: <c>cachePos</c>
    /// is read from a device pointer (<paramref name="cachePosPtr"/>) so its value can
    /// change between <c>cuGraphLaunch</c> replays without re-instantiating the graph.
    /// </summary>
    public void LaunchFusedRopeKvWriteF16Dyn(
        nint qSrc, nint kSrc, nint vSrc,
        nint kCacheBase, nint vCacheBase,
        nint positionsDevice, nint cachePosPtr,
        int numHeads, int numKvHeads, int headDim,
        int ropeDim, int kvStride, float theta, int ropeType,
        nint stream, nint ropeInvFreq = 0, float ropeMscale = 1.0f)
    {
        if (_fusedRopeKvWriteModule == null)
            throw new InvalidOperationException(
                "Fused RoPE+KV-write kernel not available. Compile native/kernels/fused_rope_kv_write.cu to PTX.");

        nint qArg = qSrc, kArg = kSrc, vArg = vSrc;
        nint kCacheArg = kCacheBase, vCacheArg = vCacheBase;
        nint posArg = positionsDevice;
        nint cachePosPtrArg = cachePosPtr;
        int nhArg = numHeads, nkvArg = numKvHeads, hdArg = headDim;
        int rdArg = ropeDim, kvStrideArg = kvStride;
        float thetaArg = theta;
        int rtArg = ropeType;
        nint invFreqArg = ropeInvFreq;
        float mscaleArg = ropeMscale;

        void** args = stackalloc void*[] {
            &qArg, &kArg, &vArg, &kCacheArg, &vCacheArg,
            &posArg, &cachePosPtrArg,
            &nhArg, &nkvArg, &hdArg,
            &rdArg, &kvStrideArg,
            &thetaArg, &rtArg,
            &invFreqArg, &mscaleArg
        };

        int halfRope = ropeDim / 2;
        int tail = headDim - ropeDim;
        int totalThreads = numHeads * halfRope
                         + numKvHeads * halfRope
                         + numKvHeads * tail
                         + numKvHeads * headDim;
        uint gridDim = (uint)((totalThreads + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_fusedRopeKvWriteF16DynFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Single-token KV-cache update that reads the target position from device memory.</summary>
    public void LaunchKvCacheUpdatePos(nint key, nint value, nint cacheKey, nint cacheValue,
                                       nint positions, int kvStride, nint stream)
    {
        nint keyArg = key, valueArg = value, cacheKeyArg = cacheKey, cacheValueArg = cacheValue;
        nint posArg = positions;
        int strideArg = kvStride;
        int blocks = Math.Min(32, (kvStride + BlockSize - 1) / BlockSize);

        void** args = stackalloc void*[]
        {
            &keyArg, &valueArg, &cacheKeyArg, &cacheValueArg, &posArg, &strideArg
        };
        CudaDriverApi.cuLaunchKernel(_kvCacheUpdatePosFunc,
                (uint)blocks, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Bias add: output[t, :] += bias[:]. half2 vectorized (2 elements/thread).</summary>
    public void LaunchBiasAdd(nint output, nint bias, int dim, int seqLen, nint stream)
    {
        nint outArg = output, biasArg = bias;
        int dimArg = dim, slArg = seqLen;

        void** args = stackalloc void*[] {&outArg, &biasArg, &dimArg, &slArg};
        int total = dim * seqLen;
        // half2: each thread processes 2 elements
        uint gridDim = (uint)((total / 2 + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_biasAddFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Per-head RMS norm (QK-norm, Qwen3-style).</summary>
    public void LaunchPerHeadRmsNorm(nint qk, nint weight, float eps,
                                       int numHeads, int headDim, int seqLen, nint stream)
    {
        nint qkArg = qk, wArg = weight;
        float epsArg = eps;
        int nhArg = numHeads, hdArg = headDim, slArg = seqLen;

        void** args = stackalloc void*[] {&qkArg, &wArg, &epsArg, &nhArg, &hdArg, &slArg};
        int numBlocks = seqLen * numHeads;

        CudaDriverApi.cuLaunchKernel(_perHeadRmsNormFunc,
                (uint)numBlocks, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Convert FP16 → FP32. half2/float2 vectorized (2 elements/thread).</summary>
    public void LaunchConvertF16ToF32(nint src, nint dst, int n, nint stream)
    {
        nint srcArg = src, dstArg = dst;
        int nArg = n;

        void** args = stackalloc void*[] {&srcArg, &dstArg, &nArg};
        // half2/float2: each thread processes 2 elements
        uint gridDim = (uint)((n / 2 + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_convertF16ToF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Convert FP32 → FP16. float2/half2 vectorized (2 elements/thread).</summary>
    public void LaunchConvertF32ToF16(nint src, nint dst, int n, nint stream)
    {
        nint srcArg = src, dstArg = dst;
        int nArg = n;

        void** args = stackalloc void*[] {&srcArg, &dstArg, &nArg};
        // float2/half2: each thread processes 2 elements
        uint gridDim = (uint)((n / 2 + BlockSize - 1) / BlockSize);

        CudaDriverApi.cuLaunchKernel(_convertF32ToF16Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when the NVFP4 kernels (nvfp4.ptx) are loaded (#1038).</summary>
    public bool HasNvfp4 => _nvfp4GemvF32Func != 0 && _scaleF32InplaceFunc != 0 && _dequantNVFP4Func != 0;

    /// <summary>Output rows per CUDA block of the NVFP4 dp4a GEMV: <c>NV4D_WARPS_PER_BLOCK × NV4D_ROWS_PER_WARP</c> in nvfp4.cu.</summary>
    private const int Nvfp4GemvQ8RowsPerBlock = 4 * 2;

    /// <summary>
    /// Smallest NVFP4 weight (bytes) whose decode GEMV takes the dp4a path under
    /// <see cref="Nvfp4DecodeGemv.Auto"/> (#1061). The dp4a GEMV is never slower on the GPU, but it costs a
    /// second launch (the activation quantize). On T5500's RTX 3060, a host loop of quantize + dp4a lost to the
    /// single FP32-activation GEMV at 0.6-2.4 MB of weights (launch-bound: 0.51-0.99x), won 1.47x at 4.7 MB and
    /// 2.4-3.2x from 9.4 MB up. Bolt's SSM projections are 18.9 and 42.8 MB.
    /// </summary>
    public const long Nvfp4Dp4aMinWeightBytes = 4L << 20;

    /// <summary>
    /// Which NVFP4 decode GEMV <see cref="UseNvfp4Dp4a"/> picks (#1061). Environment variable
    /// <c>DOTLLM_NVFP4_DECODE_GEMV=auto|dp4a|f32</c>; anything else is <see cref="Nvfp4DecodeGemv.Auto"/>.
    /// </summary>
    public static Nvfp4DecodeGemv Nvfp4DecodeGemvMode { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_NVFP4_DECODE_GEMV")?.ToLowerInvariant() switch
        {
            "dp4a" => Nvfp4DecodeGemv.Dp4a,
            "f32" => Nvfp4DecodeGemv.F32,
            _ => Nvfp4DecodeGemv.Auto,
        };

    /// <summary>
    /// True when the NVFP4 dp4a decode GEMV and the F32 → int8 activation quantizer it consumes
    /// (<see cref="LaunchPQ2_0Dp4aQuantizeX"/>) are both loaded (#1061).
    /// </summary>
    public bool HasNvfp4Dp4a => _nvfp4GemvQ8Func != 0 && _pq2_0Dp4aQuantizeFunc != 0;

    /// <summary>
    /// Whether an <c>m × k</c> NVFP4 decode GEMV should run on the dp4a kernel (quantize + <see cref="LaunchNvfp4GemvQ8"/>)
    /// rather than <see cref="LaunchNvfp4GemvF32"/>, per <see cref="Nvfp4DecodeGemvMode"/> (#1061).
    /// </summary>
    /// <param name="m">Output rows.</param>
    /// <param name="k">Contraction length.</param>
    /// <returns>True for the dp4a path; never true when <see cref="HasNvfp4Dp4a"/> is false.</returns>
    public bool UseNvfp4Dp4a(int m, int k) => HasNvfp4Dp4a && Nvfp4DecodeGemvMode switch
    {
        Nvfp4DecodeGemv.Dp4a => true,
        Nvfp4DecodeGemv.F32 => false,
        _ => (long)m * (k / QuantFormat.Nvfp4GroupSize) * QuantFormat.Nvfp4BlockBytes >= Nvfp4Dp4aMinWeightBytes,
    };

    /// <summary>
    /// NVFP4 decode GEMV on int8 activations (#1061): <c>y[m] = scale · Σ_k W[m, k] · x[k]</c>, with
    /// <c>x</c> already quantized by <see cref="LaunchPQ2_0Dp4aQuantizeX"/> over its <paramref name="k"/>
    /// elements — the CPU's Q8_0 activation quantizer, byte for byte. Numerically the CPU's NVFP4 × Q8_0
    /// GEMV (<c>MatMul.GemmNvfp4</c>, llama.cpp's <c>ggml_vec_dot_nvfp4_q8_0</c>); only the FP32
    /// summation order differs. The per-tensor <c>X.scale</c> is applied once, in the kernel.
    /// </summary>
    /// <param name="weight">Packed NVFP4 weights, <paramref name="m"/> rows of <c>k / 64</c> 36-byte blocks.</param>
    /// <param name="xQ8">Quantized activations (int8, permuted layout), <paramref name="k"/> bytes, 16-byte aligned.</param>
    /// <param name="xMeta">Activation block metadata, <c>k / 32</c> 8-byte pairs.</param>
    /// <param name="y">FP32 output, length <paramref name="m"/>.</param>
    /// <param name="m">Output rows.</param>
    /// <param name="k">Contraction length; a multiple of 64.</param>
    /// <param name="scale">The weight's per-tensor <c>X.scale</c> (1 when absent).</param>
    /// <param name="stream">CUDA stream.</param>
    /// <exception cref="InvalidOperationException">The kernel is not loaded.</exception>
    /// <exception cref="ArgumentException"><paramref name="k"/> is not a multiple of 64.</exception>
    public void LaunchNvfp4GemvQ8(nint weight, nint xQ8, nint xMeta, nint y, int m, int k, float scale, nint stream)
    {
        if (k % QuantFormat.Nvfp4GroupSize != 0)
            throw new ArgumentException($"NVFP4 k must be a multiple of {QuantFormat.Nvfp4GroupSize}, got {k}.", nameof(k));
        if (_nvfp4GemvQ8Func == 0)
            throw new InvalidOperationException("NVFP4 dp4a GEMV kernel not present — rebuild nvfp4.ptx (#1061).");
        nint wArg = weight, qArg = xQ8, mtArg = xMeta, yArg = y;
        int mArg = m, bArg = k / QuantFormat.Nvfp4GroupSize;
        float sArg = scale;
        void** args = stackalloc void*[] {&wArg, &qArg, &mtArg, &yArg, &mArg, &bArg, &sArg};
        CudaDriverApi.cuLaunchKernel(_nvfp4GemvQ8Func,
                (uint)((m + Nvfp4GemvQ8RowsPerBlock - 1) / Nvfp4GemvQ8RowsPerBlock), 1, 1, 128, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// NVFP4 decode GEMV with FP32 activations: <c>y[m] = scale · Σ_k W[m, k] · x[k]</c> (#1038).
    /// </summary>
    /// <param name="weight">Packed NVFP4 weights, <paramref name="m"/> rows of <c>k / 64</c> 36-byte blocks.</param>
    /// <param name="x">FP32 input, length <paramref name="k"/>.</param>
    /// <param name="y">FP32 output, length <paramref name="m"/>.</param>
    /// <param name="m">Output rows.</param>
    /// <param name="k">Contraction length; a multiple of 64.</param>
    /// <param name="scale">The weight's per-tensor <c>X.scale</c> (1 when absent).</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchNvfp4GemvF32(nint weight, nint x, nint y, int m, int k, float scale, nint stream)
    {
        if (_nvfp4GemvF32Func == 0)
            throw new InvalidOperationException("NVFP4 GEMV kernel not present — rebuild nvfp4.ptx (#1038).");
        if (k % QuantFormat.Nvfp4GroupSize != 0)
            throw new ArgumentException($"NVFP4 k must be a multiple of {QuantFormat.Nvfp4GroupSize}, got {k}.", nameof(k));
        nint wArg = weight, xArg = x, yArg = y;
        int mArg = m, bArg = k / QuantFormat.Nvfp4GroupSize;
        float sArg = scale;
        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &mArg, &bArg, &sArg};
        // One warp per row, four rows per 128-thread block.
        CudaDriverApi.cuLaunchKernel(_nvfp4GemvF32Func,
                (uint)((m + 3) / 4), 1, 1, 128, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>In place <c>y[i] *= scale</c> over <paramref name="n"/> floats — a weight's per-tensor <c>X.scale</c> (#1038).</summary>
    /// <param name="y">FP32 buffer.</param>
    /// <param name="n">Element count.</param>
    /// <param name="scale">Multiplier.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchScaleF32Inplace(nint y, int n, float scale, nint stream)
    {
        if (_scaleF32InplaceFunc == 0)
            throw new InvalidOperationException("scale_f32_inplace kernel not present — rebuild nvfp4.ptx (#1038).");
        nint yArg = y;
        int nArg = n;
        float sArg = scale;
        void** args = stackalloc void*[] {&yArg, &nArg, &sArg};
        uint gridDim = (uint)Math.Min((n + BlockSize - 1) / BlockSize, 1024);
        CudaDriverApi.cuLaunchKernel(_scaleF32InplaceFunc,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Quantized GEMV: y[n] = W_quant[n,k] @ x[k]. Operates directly on quantized weights.</summary>
    public void LaunchQuantizedGemv(nint quantWeight, QuantizationType qt,
                                      nint x, nint y, int n, int k, nint stream)
    {
        if (qt == QuantizationType.Q4_1)
        {
            LaunchQ4_1(_quantizedGemvQ4_1Func, "quantized_gemv_q4_1", quantWeight, x, y, n, k, null, 1, stream);
            return;
        }
        nint wArg = quantWeight, xArg = x, yArg = y;
        int nArg = n, kArg = k;

        nint func = qt switch
        {
            QuantizationType.Q8_0 => _quantizedGemvQ8_0Func,
            QuantizationType.Q2_K => _quantizedGemvQ2_KFunc,
            QuantizationType.Q4_K => _quantizedGemvQ4_KFunc,
            QuantizationType.Q5_0 => _quantizedGemvQ5_0Func,
            QuantizationType.Q5_K => _quantizedGemvQ5_KFunc,
            QuantizationType.Q6_K => _quantizedGemvQ6_KFunc,
            QuantizationType.IQ4_NL => _quantizedGemvIQ4_NLFunc,
            QuantizationType.IQ4_XS => _quantizedGemvIQ4_XSFunc,
            QuantizationType.IQ2_XXS => _quantizedGemvIQ2_XXSFunc,
            QuantizationType.IQ2_XS => _quantizedGemvIQ2_XSFunc,
            QuantizationType.IQ2_S => _quantizedGemvIQ2_SFunc,
            _ => 0
        };

        if (func == 0)
            throw new NotSupportedException($"Quantized GEMV not supported for {qt}.");

        void** args = stackalloc void*[] {&wArg, &xArg, &yArg, &nArg, &kArg};

        CudaDriverApi.cuLaunchKernel(func,
                (uint)n, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Whether a quantization type has a custom quantized GEMV kernel.</summary>
    public static bool HasQuantizedGemv(QuantizationType qt) =>
        qt is QuantizationType.Q8_0 or QuantizationType.Q4_K or QuantizationType.Q5_0
            or QuantizationType.Q5_K or QuantizationType.Q6_K
            or QuantizationType.Q2_K or QuantizationType.Q4_1
            or QuantizationType.IQ4_NL or QuantizationType.IQ4_XS
            or QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS or QuantizationType.IQ2_S;

    /// <summary>
    /// True when the legacy per-row quantized GEMV kernel function is loaded for
    /// the given type. Unlike <see cref="HasQuantizedGemv"/>, this is runtime PTX
    /// capability, not static type-support metadata.
    /// </summary>
    public bool HasQuantizedGemvKernel(QuantizationType qt) => qt switch
    {
        QuantizationType.Q8_0 => !DisableQuantizedGemv && _quantizedGemvQ8_0Func != 0,
        QuantizationType.Q2_K => !DisableQuantizedGemv && _quantizedGemvQ2_KFunc != 0,
        QuantizationType.Q4_K => !DisableQuantizedGemv && _quantizedGemvQ4_KFunc != 0,
        QuantizationType.Q5_0 => !DisableQuantizedGemv && _quantizedGemvQ5_0Func != 0,
        QuantizationType.Q5_K => !DisableQuantizedGemv && _quantizedGemvQ5_KFunc != 0,
        QuantizationType.Q6_K => !DisableQuantizedGemv && _quantizedGemvQ6_KFunc != 0,
        QuantizationType.IQ4_NL => !DisableQuantizedGemv && _quantizedGemvIQ4_NLFunc != 0,
        QuantizationType.IQ4_XS => !DisableQuantizedGemv && _quantizedGemvIQ4_XSFunc != 0,
        QuantizationType.IQ2_XXS => !DisableQuantizedGemv && _quantizedGemvIQ2_XXSFunc != 0,
        QuantizationType.IQ2_XS => !DisableQuantizedGemv && _quantizedGemvIQ2_XSFunc != 0,
        QuantizationType.IQ2_S => !DisableQuantizedGemv && _quantizedGemvIQ2_SFunc != 0,
        QuantizationType.Q4_1 => !DisableQuantizedGemv && _quantizedGemvQ4_1Func != 0,
        _ => false,
    };

    /// <summary>
    /// True when the in-place Q4_1 multi-token GEMMs are loaded (<see cref="LaunchQuantizedGemmQ4_1F16"/>,
    /// <see cref="LaunchQuantizedGemmQ4_1F32"/>): prefill and MoE expert batches read the Q4_1 blocks directly instead of
    /// dequantizing the weight into scratch (#1172, CLAUDE.md rule 2).
    /// </summary>
    public bool HasQ4_1Gemm => !DisableQuantizedGemv && _quantizedGemmQ4_1F16Func != 0 && _quantizedGemmQ4_1F32Func != 0
        && _quantizedGemvQ4_1F32Func != 0 && _quantizedGemvQ4_1Func != 0;

    /// <summary>
    /// Q4_1 multi-token GEMM with FP16 activations: <c>Y[m, n] = X[m, k] * W[n, k]^T</c>, reading the Q4_1 blocks in
    /// place (8 tokens share each weight load). <paramref name="k"/> must be a multiple of 32.
    /// </summary>
    /// <param name="quantWeight">Device Q4_1 weight <c>[n, k]</c>.</param>
    /// <param name="x">Device FP16 input <c>[m, k]</c>.</param>
    /// <param name="y">Device FP16 output <c>[m, n]</c>.</param>
    /// <param name="n">Output rows.</param>
    /// <param name="k">Input width.</param>
    /// <param name="m">Activation rows (tokens).</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchQuantizedGemmQ4_1F16(nint quantWeight, nint x, nint y, int n, int k, int m, nint stream)
    {
        if (m == 1)
            LaunchQ4_1(_quantizedGemvQ4_1Func, "quantized_gemv_q4_1", quantWeight, x, y, n, k, null, 1, stream);
        else
            LaunchQ4_1(_quantizedGemmQ4_1F16Func, "quantized_gemm_q4_1_f16", quantWeight, x, y, n, k, m,
                (uint)((m + Q4_1TokTile - 1) / Q4_1TokTile), stream);
    }

    /// <summary>
    /// Q4_1 GEMV / multi-token GEMM with FP32 activations (the MoE expert path): <c>Y[m, n] = X[m, k] * W[n, k]^T</c>,
    /// reading the Q4_1 blocks in place. F32 inputs also mean a large routed SwiGLU output never passes through F16.
    /// </summary>
    /// <param name="quantWeight">Device Q4_1 weight <c>[n, k]</c>.</param>
    /// <param name="x">Device FP32 input <c>[m, k]</c>.</param>
    /// <param name="y">Device FP32 output <c>[m, n]</c>.</param>
    /// <param name="n">Output rows.</param>
    /// <param name="k">Input width, a multiple of 32.</param>
    /// <param name="m">Activation rows (tokens).</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchQuantizedGemmQ4_1F32(nint quantWeight, nint x, nint y, int n, int k, int m, nint stream)
    {
        if (m == 1)
            LaunchQ4_1(_quantizedGemvQ4_1F32Func, "quantized_gemv_q4_1_f32", quantWeight, x, y, n, k, null, 1, stream);
        else
            LaunchQ4_1(_quantizedGemmQ4_1F32Func, "quantized_gemm_q4_1_f32", quantWeight, x, y, n, k, m,
                (uint)((m + Q4_1TokTile - 1) / Q4_1TokTile), stream);
    }

    /// <summary>
    /// True when the fully grouped Q4_1 decode expert body is loaded: <see cref="LaunchMoeGroupedGemvQ4_1F32PerExpertInput"/>
    /// (routed down projection) and <see cref="LaunchMoeWeightedRowsSum"/> (combine), #1172.
    /// </summary>
    public bool HasMoeGroupedDownQ4_1 => !DisableQuantizedGemv && _moeGroupedGemvQ4_1F32XeFunc != 0
        && _moeWeightedRowsSumF32Func != 0;

    /// <summary>
    /// MoE grouped decode GEMV with one F32 input row per expert: <c>y[e, m] = W_e[m, K] @ x[e, :]</c> for the
    /// <paramref name="kActive"/> experts in one launch (the routed down projection, each expert reading its own SwiGLU row).
    /// </summary>
    /// <param name="xF32">Contiguous F32 inputs <c>[kActive, K]</c>.</param>
    /// <param name="weightPtrsDevice">Device array of <paramref name="kActive"/> Q4_1 weight pointers (<c>[M, K]</c> each).</param>
    /// <param name="yF32">Contiguous F32 outputs <c>[kActive, M]</c>.</param>
    /// <param name="M">Output rows per expert.</param>
    /// <param name="K">Input width, a multiple of 32.</param>
    /// <param name="kActive">Active experts.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchMoeGroupedGemvQ4_1F32PerExpertInput(nint xF32, nint weightPtrsDevice, nint yF32,
        int M, int K, int kActive, nint stream)
    {
        if (kActive <= 0) return;
        LaunchQ4_1(_moeGroupedGemvQ4_1F32XeFunc, "moe_grouped_gemv_q4_1_f32_xe", xF32, weightPtrsDevice, yF32,
            M, K, kActive, (uint)kActive, stream);
    }

    /// <summary>
    /// Grouped-decode combine: <c>out[h] += sum_e topkWeight[slot[e]] * rows[e, h]</c> over the <paramref name="kActive"/>
    /// expert rows of one token, replacing one weighted axpy launch per expert.
    /// </summary>
    /// <param name="outF32">F32 output row <c>[hidden]</c>, accumulated into.</param>
    /// <param name="rowsF32">F32 expert rows <c>[kActive, hidden]</c>.</param>
    /// <param name="topkWeight">F32 routing weights of the token (indexed by slot).</param>
    /// <param name="slotIdxDevice">Device int64 array: the routing slot of each expert row.</param>
    /// <param name="kActive">Expert rows.</param>
    /// <param name="hidden">Row width.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchMoeWeightedRowsSum(nint outF32, nint rowsF32, nint topkWeight, nint slotIdxDevice,
        int kActive, int hidden, nint stream)
    {
        if (_moeWeightedRowsSumF32Func == 0)
            throw new InvalidOperationException("moe_weighted_rows_sum_f32 not available. Recompile native/kernels/moe_ffn.cu to PTX.");
        nint o = outF32, r = rowsF32, w = topkWeight, sl = slotIdxDevice;
        int ka = kActive, h = hidden;
        void** args = stackalloc void*[] { &o, &r, &w, &sl, &ka, &h };
        CudaDriverApi.cuLaunchKernel(_moeWeightedRowsSumF32Func, (uint)((hidden + BlockSize - 1) / BlockSize), 1, 1,
            BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when <see cref="LaunchMoeCombineBucketedF32"/> is loaded (the multi-token bucketed expert body, #1202).</summary>
    public bool HasMoeCombineBucketed => _moeCombineBucketedF32Func != 0 && _moeGatherTokenRowsF32Func != 0;

    /// <summary>Most top-k slots per token <see cref="LaunchMoeCombineBucketedF32"/> supports.</summary>
    public const int MoeCombineMaxTopK = 32;

    /// <summary>
    /// Multi-token MoE combine: <c>out[t, :] += sum_slot topkWeight[t, slot] * rows[pos[t, slot], :]</c>, summed in ascending
    /// row position (= ascending expert id of the bucketed layout), replacing one weighted axpy per expert and slot.
    /// </summary>
    /// <param name="outF32">F32 output <c>[seqLen, hidden]</c>, accumulated into.</param>
    /// <param name="rowsF32">F32 expert output rows <c>[seqLen * topK, hidden]</c>, bucketed by expert.</param>
    /// <param name="topkWeight">F32 routing weights <c>[seqLen, topK]</c>.</param>
    /// <param name="posDevice">Int32 row of each assignment <c>[seqLen, topK]</c>; negative = no row.</param>
    /// <param name="seqLen">Tokens.</param>
    /// <param name="hidden">Row width.</param>
    /// <param name="topK">Slots per token, at most <see cref="MoeCombineMaxTopK"/>.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchMoeCombineBucketedF32(nint outF32, nint rowsF32, nint topkWeight, nint posDevice,
        int seqLen, int hidden, int topK, nint stream)
    {
        if (_moeCombineBucketedF32Func == 0)
            throw new InvalidOperationException("moe_combine_bucketed_f32 not available. Recompile native/kernels/moe_ffn.cu to PTX.");
        if ((uint)topK > MoeCombineMaxTopK)
            throw new ArgumentOutOfRangeException(nameof(topK), topK, $"At most {MoeCombineMaxTopK} slots per token.");
        nint o = outF32, r = rowsF32, w = topkWeight, p = posDevice;
        int sl = seqLen, h = hidden, k = topK;
        void** args = stackalloc void*[] { &o, &r, &w, &p, &sl, &h, &k };
        CudaDriverApi.cuLaunchKernel(_moeCombineBucketedF32Func, (uint)seqLen, 1, 1,
            BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when <see cref="LaunchMoeAddF16F32"/> is loaded.</summary>
    public bool HasMoeAddF16F32 => _moeAddF16F32Func != 0;

    /// <summary>
    /// <c>out[i] += (float)in[i] * factor</c>: adds an F16 partial (the CPU part of a split expert layer, #1202), stored
    /// divided by the power of two <paramref name="factor"/>, to an F32 output.
    /// </summary>
    /// <param name="outF32">F32 output, accumulated into.</param>
    /// <param name="inF16">F16 addend.</param>
    /// <param name="n">Elements.</param>
    /// <param name="factor">Power-of-two scale the addend was divided by.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchMoeAddF16F32(nint outF32, nint inF16, int n, float factor, nint stream)
    {
        if (_moeAddF16F32Func == 0)
            throw new InvalidOperationException("moe_add_f16_f32 not available. Recompile native/kernels/moe_ffn.cu to PTX.");
        nint o = outF32, i = inF16;
        int count = n;
        float f = factor;
        void** args = stackalloc void*[] { &o, &i, &count, &f };
        CudaDriverApi.cuLaunchKernel(_moeAddF16F32Func, (uint)((n + BlockSize - 1) / BlockSize), 1, 1,
            BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when <see cref="LaunchMoeBuildGroupedPtrs"/> is loaded (device-routed decode, #1182).</summary>
    public bool HasMoeBuildGroupedPtrs => _moeBuildGroupedPtrsFunc != 0;

    /// <summary>
    /// Builds the grouped decode body's six pointer arrays (<c>[6, topK]</c> int64: gate W / out, up W / out, down W, slot)
    /// on the device from the top-k ids of one token, experts in ascending id order, so no host read-back is needed.
    /// </summary>
    /// <param name="topkIdx">Device int32 top-k ids <c>[topK]</c>.</param>
    /// <param name="expertTable">Device int64 expert pointers <c>[gate E | up E | down E]</c>.</param>
    /// <param name="outPtrs">Device int64 output <c>[6 * topK]</c>.</param>
    /// <param name="numExperts">Experts per bank.</param>
    /// <param name="topK">Selected experts (at most <see cref="MoeCombineMaxTopK"/>).</param>
    /// <param name="gateOut">Device base of the F16 gate outputs <c>[topK, I]</c>.</param>
    /// <param name="upOut">Device base of the F16 up outputs <c>[topK, I]</c>.</param>
    /// <param name="outRowBytes">Bytes of one output row.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchMoeBuildGroupedPtrs(nint topkIdx, nint expertTable, nint outPtrs, int numExperts, int topK,
        nint gateOut, nint upOut, long outRowBytes, nint stream)
    {
        if (_moeBuildGroupedPtrsFunc == 0)
            throw new InvalidOperationException("moe_build_grouped_ptrs not available. Recompile native/kernels/moe_ffn.cu to PTX.");
        if ((uint)topK > MoeCombineMaxTopK)
            throw new ArgumentOutOfRangeException(nameof(topK), topK, $"At most {MoeCombineMaxTopK} slots per token.");
        nint ids = topkIdx, table = expertTable, o = outPtrs;
        int e = numExperts, k = topK;
        long g = gateOut, u = upOut, rb = outRowBytes;
        void** args = stackalloc void*[] { &ids, &table, &o, &e, &k, &g, &u, &rb };
        CudaDriverApi.cuLaunchKernel(_moeBuildGroupedPtrsFunc, 1, 1, 1, 32, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    // q4_1_gemv.cu: 8 rows (warps) per 256-thread block, 8 tokens per GEMM tile.
    private const int Q4_1RowsPerBlock = 8;
    private const int Q4_1TokTile = 8;

    // Shared launcher for the q4_1_gemv.cu entries: (a0, a1, a2, rows, k[, m]) args, grid (ceil(rows / 8), gridY).
    // The GEMV entries take five arguments; the trailing m is ignored by them.
    private void LaunchQ4_1(nint func, string name, nint a0, nint a1, nint a2, int rows, int k, int? m, uint gridY,
        nint stream)
    {
        if (func == 0)
            throw new NotSupportedException($"{name} not available. Compile native/kernels/q4_1_gemv.cu to PTX.");
        if ((k & 31) != 0)
            throw new ArgumentException($"Q4_1 kernels need k % 32 == 0 (got {k}).", nameof(k));
        nint p0 = a0, p1 = a1, p2 = a2;
        int rowsArg = rows, kArg = k, mArg = m ?? 0;
        void** args = stackalloc void*[] { &p0, &p1, &p2, &rowsArg, &kArg, &mArg };
        CudaDriverApi.cuLaunchKernel(func,
                (uint)((rows + Q4_1RowsPerBlock - 1) / Q4_1RowsPerBlock), gridY, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// True when any loaded decode-time quantized GEMV implementation can execute
    /// this type (MMQ/MMVQ-large or the legacy per-row kernel).
    /// </summary>
    public bool HasLoadedQuantizedGemv(QuantizationType qt) =>
        HasMmq(qt) || HasQuantizedGemvKernel(qt);

    /// <summary>
    /// Minimum K alignment required by the per-call <see cref="LaunchQuantizedGemv"/>
    /// kernel for the given quant type. Block-32 quants (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0)
    /// require <c>K % 32 == 0</c>; K-quants (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K) require
    /// <c>K % 256 == 0</c>. Caller-side gates use this to decide between the
    /// direct-GEMV fast path and the dequant-then-GEMM fallback.
    /// </summary>
    /// <remarks>
    /// V2-Lite's <c>ffn_down_exps</c> is stored at K=intermediate=1408 with quant
    /// type Q8_0 (Q4_K_M mix) or Q5_0 (Q3_K_M mix). 1408 is a multiple of 32 but
    /// not 256; the previous unconditional <c>K % 256</c> gate locked these
    /// projections out of the GEMV fast path. The block-32 kernels handle K=1408
    /// natively (<c>blocks_per_row = K/32 = 44</c>).
    /// </remarks>
    public static int MinKAlignmentFor(QuantizationType qt) => qt switch
    {
        QuantizationType.Q4_0 or QuantizationType.Q4_1
            or QuantizationType.Q5_0 or QuantizationType.Q5_1
            or QuantizationType.Q8_0 or QuantizationType.IQ4_NL => 32,
        QuantizationType.Q3_K or QuantizationType.Q4_K
            or QuantizationType.Q5_K or QuantizationType.Q6_K
            or QuantizationType.Q2_K or QuantizationType.IQ4_XS
            or QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS
            or QuantizationType.IQ2_S => 256,
        _ => int.MaxValue,  // unsupported types — gate always fails
    };

    /// <summary>
    /// Phase-B MoE grouped quantized GEMV. Computes K_active independent
    /// <c>y_e[m] = W_e[m,k] @ x[k]</c> projections in a single launch where
    /// <c>x</c> (FP16, length K) is shared across all experts and each
    /// <c>W_e</c> / <c>y_e</c> pair is selected from the K_active per-expert
    /// pointer arrays. Supports Q2_K, Q4_K, Q5_K, Q6_K, and Q8_0 — gate the
    /// call with <see cref="HasMoeGroupedGemv"/>.
    /// </summary>
    /// <param name="weightPtrsDevice">Device pointer to <c>K_active</c> contiguous
    /// <c>nint</c>-sized weight pointers (one per active expert, raw quant bytes).</param>
    /// <param name="outputPtrsDevice">Device pointer to <c>K_active</c> contiguous
    /// <c>nint</c>-sized output pointers (one per active expert, FP16 [M] each).</param>
    /// <param name="x">Device pointer to the shared FP16 input row, length K.</param>
    /// <param name="qt">Quantization type. Must be one of Q2_K, Q4_K, Q5_K, Q6_K, Q8_0.</param>
    /// <param name="M">Per-expert output rows.</param>
    /// <param name="K">Input dim. Must satisfy <c>K % 256 == 0</c> for K-quants and
    /// <c>K % 32 == 0</c> for Q8_0. The shared dispatch keeps the 256 alignment so
    /// callers can use the same gate regardless of quant type.</param>
    /// <param name="kActive">Number of active experts.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchMoeGroupedGemv(nint weightPtrsDevice, nint outputPtrsDevice,
                                       nint x, QuantizationType qt,
                                       int M, int K, int kActive, nint stream)
    {
        if (kActive <= 0 || M <= 0 || K <= 0) return;
        int kAlign = MoeGroupedGemvKAlignment(qt);
        if (K % kAlign != 0)
            throw new ArgumentException($"K must be a multiple of {kAlign} for {qt} (got {K}).", nameof(K));
        if (qt == QuantizationType.Q4_1)
        {
            LaunchQ4_1(_moeGroupedGemvQ4_1Func, "moe_grouped_gemv_q4_1_f16",
                x, weightPtrsDevice, outputPtrsDevice, M, K, kActive, (uint)kActive, stream);
            return;
        }

        nint func = qt switch
        {
            QuantizationType.Q2_K => _moeGroupedGemvQ2_KFunc,
            QuantizationType.Q4_K => _moeGroupedGemvQ4_KFunc,
            QuantizationType.Q5_K => _moeGroupedGemvQ5_KFunc,
            QuantizationType.Q6_K => _moeGroupedGemvQ6_KFunc,
            QuantizationType.Q8_0 => _moeGroupedGemvQ8_0Func,
            QuantizationType.IQ4_NL => _moeGroupedGemvIQ4_NLFunc,
            QuantizationType.IQ4_XS => _moeGroupedGemvIQ4_XSFunc,
            _ => 0,
        };
        if (func == 0)
            throw new NotSupportedException(
                $"MoE grouped GEMV not available for {qt}. Compile native/kernels/moe_grouped_gemv.cu to PTX.");

        nint xArg = x, wArg = weightPtrsDevice, yArg = outputPtrsDevice;
        int mArg = M, kArg = K, kActiveArg = kActive;
        void** args = stackalloc void*[] { &xArg, &wArg, &yArg, &mArg, &kArg, &kActiveArg };

        // Grid: (M output rows, K_active experts, 1). Block: 256 threads.
        CudaDriverApi.cuLaunchKernel(func,
                (uint)M, (uint)kActive, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when the MMQ-style Q2_K GEMV kernel is loaded (PTX present).</summary>
    public bool HasMmqQ2K => _quantizedGemvQ2_KMmqFunc != 0 && !DisableQuantizedGemv && !DisableMmqQ2K;

    /// <summary>True when the MMQ-style Q4_K GEMV kernel is loaded (PTX present).</summary>
    public bool HasMmqQ4K => _quantizedGemvMmqModule != null && !DisableQuantizedGemv && !DisableMmqQ4K;

    /// <summary>True when the MMQ-style Q5_K GEMV kernel is loaded (PTX present).</summary>
    public bool HasMmqQ5K => _quantizedGemvQ5_KMmqFunc != 0 && !DisableQuantizedGemv && !DisableMmqQ5K;

    /// <summary>True when the MMQ-style Q6_K GEMV kernel is loaded (PTX present).</summary>
    public bool HasMmqQ6K => _quantizedGemvQ6_KMmqFunc != 0 && !DisableQuantizedGemv && !DisableMmqQ6K;

    /// <summary>True when the MMQ-style IQ4_NL GEMV kernel is loaded (PTX present).</summary>
    public bool HasMmqIQ4_NL => !DisableQuantizedGemv && _quantizedGemvIQ4_NLMmqFunc != 0;

    /// <summary>True when the Q8_0 dp4a MMVQ-large kernel (<c>quantized_gemv_q8_0_mmvq_large_preq</c>, #1297) and the
    /// pre-Q8_1 quantiser are loaded and not disabled. Q8_0 has only this pre-quantized variant (no on-the-fly twin):
    /// <c>LaunchQuantizedGemvMmq</c> falls back to the legacy FP kernel when the caller supplies no pre-Q8_1 scratch
    /// (k &lt; <see cref="MmvqLargeKThreshold"/>).</summary>
    public bool HasMmqQ8_0 => _quantizedGemvQ8_0MmvqLargePreqFunc != 0 && _quantizedGemvQ8_0Func != 0
        && HasPreQ8_1 && !DisableQuantizedGemv && !DisableMmqQ8_0;

    /// <summary>True when the MMQ-style IQ4_XS GEMV kernel is loaded (PTX present).</summary>
    public bool HasMmqIQ4_XS => !DisableQuantizedGemv && _quantizedGemvIQ4_XSMmqFunc != 0;

    /// <summary>True when the MMVQ-large Q2_K GEMV kernel is loaded and not disabled.</summary>
    public bool HasMmvqLargeQ2K => _quantizedGemvQ2_KMmvqLargeFunc != 0 && !DisableMmvqLargeQ2K;

    /// <summary>True when the MMVQ-large Q4_K GEMV kernel (1 row × 128 threads) is loaded
    /// AND not disabled. Default ON — pre-Q8_1 input quantization (<see cref="HasPreQ8_1"/>)
    /// removes the redundant Stage 1 cost that previously made this kernel regress
    /// (<c>docs/perf/MLPUP_GEMV_GAP.md</c> §H4). Per-quant-type override:
    /// <c>DOTLLM_DISABLE_MMVQ_LARGE_Q4K=1</c>.</summary>
    public bool HasMmvqLargeQ4K => _quantizedGemvQ4_KMmvqLargeFunc != 0 && !DisableMmvqLargeQ4K;

    /// <summary>True when the llama.cpp-faithful coalesced+accumulate-once Q4_K MMVQ kernel
    /// (<c>quantized_gemv_q4_k_mmvq_llamacpp</c>) is loaded (PTX present). Independent of
    /// <see cref="MmvqLlamaCpp"/>, which additionally gates whether the dispatcher routes to it.</summary>
    public bool HasMmvqLlamaCppQ4K => _quantizedGemvQ4_KMmvqLlamaCppFunc != 0;

    /// <summary>True when the MMVQ-large Q5_K GEMV kernel is loaded and not disabled.</summary>
    public bool HasMmvqLargeQ5K => _quantizedGemvQ5_KMmvqLargeFunc != 0 && !DisableMmvqLargeQ5K;

    /// <summary>True when the MMVQ-large Q6_K GEMV kernel is loaded and not disabled.</summary>
    public bool HasMmvqLargeQ6K => _quantizedGemvQ6_KMmvqLargeFunc != 0 && !DisableMmvqLargeQ6K;

    /// <summary>True when the MMVQ-large IQ4_NL GEMV kernel is loaded and not disabled.</summary>
    public bool HasMmvqLargeIQ4_NL => _quantizedGemvIQ4_NLMmvqLargeFunc != 0 && !DisableMmvqLargeIQ4_NL;

    /// <summary>True when the MMVQ-large IQ4_XS GEMV kernel is loaded and not disabled.</summary>
    public bool HasMmvqLargeIQ4_XS => _quantizedGemvIQ4_XSMmvqLargeFunc != 0 && !DisableMmvqLargeIQ4_XS;

    /// <summary>True when the pre-Q8_1 input-quantization kernel is loaded and not disabled.
    /// When this is on (default) and a scratch buffer is provided to the MMQ GEMV launcher,
    /// Stage 1 runs once via <see cref="LaunchQuantizeXToQ8_1"/> and the GEMV uses the
    /// <c>_preq</c> kernel variants — eliminating the per-block redundant input quant.
    /// Override: <c>DOTLLM_DISABLE_PREQ8_1=1</c>.</summary>
    public bool HasPreQ8_1 => _quantizeXToQ8_1Func != 0 && !DisablePreQ8_1;

    /// <summary>True when the batched (multi-row) Q8_1 activation quantiser is loaded (feeds the rows4 multi-column GEMVs, #1316/#1375).</summary>
    public bool HasQuantizeXToQ8_1Batched => _quantizeXToQ8_1BatchedFunc != 0;

    /// <summary>
    /// True when the batched-M dp4a MMQ Q4_K prefill kernel AND its batched input-quantization
    /// companion are both loaded (issue #349 proof of concept — Q4_K only). Gates the prefill
    /// dispatcher in <c>CudaTransformerModel.Project</c>: when true (and <see cref="MmqBatchedMinSeqLen"/>
    /// is met), prefill skips dequant→cuBLAS HGEMM entirely for Q4_K weights.
    /// <b>In practice this path is dormant by default</b>: <see cref="MmqBatchedMinSeqLen"/>'s default
    /// is <see cref="int.MaxValue"/> (Task 6 benchmark sweep measured the batched-MMQ kernel 2x-51x
    /// slower than the dequant→cuBLAS fallback at every tested prefill length), so
    /// <c>HasMmqBatchedQ4K</c> being true does NOT mean the batched-MMQ path is actually taken —
    /// see issue #367 for the wider-tile redesign needed before the threshold can be safely lowered.
    /// </summary>
    public bool HasMmqBatchedQ4K => _quantizedGemvQ4_KMmqBatchedFunc != 0 && _quantizeXToQ8_1BatchedFunc != 0
        && !DisableQuantizedGemv && !DisableMmqBatchedQ4K;

    /// <summary>Force Q8_0 decode back to the legacy FP GEMV (A/B switch for #1297). <c>DOTLLM_DISABLE_MMQ_Q8_0=1</c>.</summary>
    public static bool DisableMmqQ8_0 { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMQ_Q8_0") == "1";

    /// <summary>
    /// K-quant decode GEMV selector (#1298), <c>DOTLLM_KQUANT_GEMV</c>: <c>auto</c> (default, per-shape rule in
    /// <see cref="UseKQuantRows4"/>), <c>rows4</c> (force the warp-per-row kernel wherever it exists) or
    /// <c>large</c> (force the legacy one-row-per-block MMVQ-large kernel). A/B switch; also settable in tests.
    /// </summary>
    public static string KQuantGemvMode { get; set; } =
        (Environment.GetEnvironmentVariable("DOTLLM_KQUANT_GEMV") ?? "auto").ToLowerInvariant();

    /// <summary>Largest column count the rows4 multi-column GEMVs are instantiated for (<c>_c2.._c8</c>; #1316/#1375).</summary>
    public const int KQuantRows4MaxColumns = 8;

    /// <summary>Quant types with a rows4 kernel family (decode + 2..8 columns), in <see cref="Rows4TypeIndex"/> order.</summary>
    public static readonly QuantizationType[] Rows4Types =
    {
        QuantizationType.Q4_K, QuantizationType.Q5_K, QuantizationType.Q6_K, QuantizationType.Q2_K,
        QuantizationType.IQ4_XS, QuantizationType.IQ4_NL,
    };

    private const int Rows4TypeCount = 6;

    /// <summary>Row of <see cref="_rows4PreqFuncs"/> for <paramref name="qt"/>, or -1 when no rows4 family exists for it.</summary>
    private static int Rows4TypeIndex(QuantizationType qt) => qt switch
    {
        QuantizationType.Q4_K => 0,
        QuantizationType.Q5_K => 1,
        QuantizationType.Q6_K => 2,
        QuantizationType.Q2_K => 3,
        QuantizationType.IQ4_XS => 4,
        QuantizationType.IQ4_NL => 5,
        _ => -1,
    };

    /// <summary>True when the warp-per-row (4 rows / block) pre-Q8_1 decode kernel is loaded for <paramref name="qt"/> (#1298/#1316).</summary>
    public bool HasMmvqRows4Preq(QuantizationType qt) => HasMmvqRows4Multi(qt, 1);

    /// <summary>
    /// True when the rows4 kernel instantiated for exactly <paramref name="columns"/> activation columns is loaded for
    /// <paramref name="qt"/> (#1316/#1375). <c>columns</c> outside 1..<see cref="KQuantRows4MaxColumns"/> is false.
    /// </summary>
    public bool HasMmvqRows4Multi(QuantizationType qt, int columns)
    {
        int ti = Rows4TypeIndex(qt);
        return ti >= 0 && (uint)(columns - 1) < KQuantRows4MaxColumns && _rows4PreqFuncs[ti, columns] != 0;
    }

    /// <summary>
    /// Shape rule shared by every rows4 launch: the kernels walk 256-element superblocks (IQ4_NL: groups of 8 blocks),
    /// 16 lanes each, so <c>k</c> must be a multiple of 256; <see cref="MmvqLargeKThreshold"/> keeps the small-k decode
    /// shapes on the MMQ-4-rows kernel whose in-kernel quantisation amortises better there (#1298).
    /// </summary>
    public static bool Rows4ShapeOk(int k) => k >= MmvqLargeKThreshold && (k & 255) == 0;

    /// <summary>
    /// Per-shape kernel rule for the K-quant / IQ4 decode GEMV (#1298, #1316). Each entry cites its measurement in docs/CUDA.md.
    /// </summary>
    private bool UseKQuantRows4(QuantizationType qt, int n, int k)
    {
        if (!HasMmvqRows4Preq(qt) || !Rows4ShapeOk(k)) return false;
        return KQuantGemvMode switch
        {
            "large" => false,
            "rows4" => true,
            _ => true,
        };
    }

    /// <summary>
    /// Multi-column rows4 GEMV (#1316/#1375): <c>y[c, n] = W[n, k] x_c</c> for <paramref name="columns"/> activation
    /// columns in one launch, the quantized blocks read in place once for all columns (no F16 dequant scratch, no
    /// cuBLAS). <paramref name="batchedScratch"/> holds <see cref="LaunchQuantizeXToQ8_1Batched"/>'s output for
    /// <c>m = columns</c> rows of length <paramref name="k"/>; <paramref name="y"/> is <c>[columns, n]</c> FP16.
    /// Gate with <see cref="HasMmvqRows4Multi"/> and <see cref="Rows4ShapeOk"/> (relaxed to <c>k % 256 == 0</c> is fine
    /// for the multi-column use: there is no MMQ-4-rows twin to prefer at small k).
    /// </summary>
    public void LaunchQuantizedGemvMmvqRows4Multi(nint quantWeight, QuantizationType qt, nint batchedScratch,
                                                   nint y, int n, int k, int columns, nint stream)
    {
        if ((uint)(columns - 1) >= KQuantRows4MaxColumns)
            throw new ArgumentOutOfRangeException(nameof(columns), columns,
                $"rows4 multi-column GEMV supports 1..{KQuantRows4MaxColumns} columns.");
        if ((k & 255) != 0)
            throw new ArgumentException($"k must be a multiple of 256 (got {k}).", nameof(k));
        int ti = Rows4TypeIndex(qt);
        if (ti < 0 || _rows4PreqFuncs[ti, columns] == 0)
            throw new InvalidOperationException(
                $"quantized_gemv_{qt.ToString().ToLowerInvariant()}_mmvq_rows4_preq{(columns == 1 ? "" : $"_c{columns}")} not loaded (stale quantized_gemv_mmq.ptx?).");

        int chunks = k >> 5;
        // Batched layout (quantize_x_to_q8_1_batched): xq[m,k] | dx[m,k/32] | sx2[m,k/16], sections concatenated.
        nint wA = quantWeight, xqA = batchedScratch,
             dxA = batchedScratch + (nint)((long)columns * k),
             sx2A = dxA + (nint)((long)columns * chunks * 2), yA = y;
        int nA = n, kA = k;
        void** args = stackalloc void*[] { &wA, &xqA, &dxA, &sx2A, &yA, &nA, &kA };
        CudaDriverApi.cuLaunchKernel(_rows4PreqFuncs[ti, columns],
                (uint)((n + 3) / 4), 1, 1, 128, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Test/benchmark hook to force the legacy Q2_K GEMV kernel even when MMQ is loaded.</summary>
    public static bool DisableMmqQ2K { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMQ_Q2K") == "1";

    /// <summary>Test/benchmark hook to force the legacy Q4_K GEMV kernel even when MMQ is loaded.</summary>
    public static bool DisableMmqQ4K { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMQ_Q4K") == "1";

    /// <summary>Test/benchmark hook to force the legacy Q5_K GEMV kernel even when MMQ is loaded.</summary>
    public static bool DisableMmqQ5K { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMQ_Q5K") == "1";

    /// <summary>Test/benchmark hook to force the legacy Q6_K GEMV kernel even when MMQ is loaded.</summary>
    public static bool DisableMmqQ6K { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMQ_Q6K") == "1";

    /// <summary>Disable MMVQ-large routing for Q2_K (forces MMQ-4-rows for k ≥ <see cref="MmvqLargeKThreshold"/>).</summary>
    public static bool DisableMmvqLargeQ2K { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMVQ_LARGE_Q2K") == "1";

    /// <summary>Disable MMVQ-large routing (forces MMQ-4-rows for k ≥ <see cref="MmvqLargeKThreshold"/>).</summary>
    public static bool DisableMmvqLargeQ4K { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMVQ_LARGE_Q4K") == "1";

    /// <summary>Disable MMVQ-large routing for Q5_K.</summary>
    public static bool DisableMmvqLargeQ5K { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMVQ_LARGE_Q5K") == "1";

    /// <summary>Disable MMVQ-large routing for Q6_K.</summary>
    public static bool DisableMmvqLargeQ6K { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMVQ_LARGE_Q6K") == "1";

    /// <summary>Disable MMVQ-large routing for IQ4_NL.</summary>
    public static bool DisableMmvqLargeIQ4_NL { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMVQ_LARGE_IQ4_NL") == "1";

    /// <summary>Disable MMVQ-large routing for IQ4_XS.</summary>
    public static bool DisableMmvqLargeIQ4_XS { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMVQ_LARGE_IQ4_XS") == "1";

    /// <summary>Disable pre-Q8_1 input quantization (falls back to on-the-fly Stage 1 in every GEMV).</summary>
    /// <remarks>Useful for A/B comparison or when the model's max k makes the pre-quant scratch
    /// buffer awkward to size. Default off — pre-Q8_1 is the recommended path.</remarks>
    public static bool DisablePreQ8_1 { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_PREQ8_1") == "1";

    /// <summary>Test/benchmark hook to force the dequant→cuBLAS prefill fallback even when the
    /// batched-MMQ Q4_K kernel is loaded. Override: <c>DOTLLM_DISABLE_MMQ_BATCHED_Q4K=1</c>.</summary>
    public static bool DisableMmqBatchedQ4K { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_MMQ_BATCHED_Q4K") == "1";

    /// <summary>
    /// Minimum prefill seqLen (inclusive) at which the batched-MMQ Q4_K kernel is preferred over
    /// the dequant→cuBLAS HGEMM fallback — mirrors llama.cpp's MMVQ_MAX_BATCH_SIZE /
    /// MMQ_DP4A_MAX_BATCH_SIZE crossover gating (docs/perf/MMA_BATCHED_MMQ.md §1d).
    /// </summary>
    /// <remarks>
    /// <b>KNOWN LIMITATION (Task 6 benchmark sweep, RTX 3060, 2026-08-12) — set to
    /// <see cref="int.MaxValue"/>, effectively disabled for all realistic prefill lengths.</b>
    /// Measured on Qwen3-4B-Q4_K_M and the pure Q4_K
    /// <c>Llama-3.2-1B-pure-Q4_K.gguf</c> ladder fixture (no Q6_K-mixture dilution) across
    /// <c>-p</c> ∈ {4, 8, 16, 32, 64, 128, 256, 512}: the batched-MMQ path was slower than the
    /// dequant→cuBLAS fallback at <b>every</b> seqLen ≥ 8 tested, by a margin that *grows* with
    /// seqLen instead of shrinking (Qwen3-4B: ~2× slower at p=8, ~13x at p=64, ~39x at p=256,
    /// ~51× at p=512; the dilution-free Llama-3.2-1B pure-Q4_K fixture showed ~22× at p=128,
    /// i.e. the regression is not a Q4_K_M-mixture artifact). Reproduced with interleaved
    /// baseline/new-path pairs (ruling out ordering/thermal noise) and confirmed the dispatcher
    /// gate genuinely fires (prefill tok/s differs sharply at p≥8 vs the p=4 control pair, where
    /// both paths are identical because the gate is off in both). Root cause (not fixed here —
    /// out of this task's file scope): <see cref="LaunchQuantizedGemvMmqBatchedQ4K"/> launches
    /// <c>gridY = ceil(m / MmqBatchMTile)</c> with <c>MmqBatchMTile = 2</c>, so each pair of
    /// prefill rows re-reads the entire Q4_K weight matrix from global memory independently —
    /// weight-read volume (and thus wall time) scales ~linearly with seqLen instead of being
    /// amortized the way cuBLAS's HGEMM tiling amortizes it, which is why per-token prefill cost
    /// stays roughly flat at decode-GEMV levels (~19–23 ms/token on the 3060) instead of dropping
    /// as seqLen grows. A real fix needs a larger per-block M-tile (with correspondingly larger
    /// register/shared-memory reuse across the batch) before this default can be safely lowered;
    /// track as a follow-up issue: #367. Until then, prefer <c>DOTLLM_DISABLE_MMQ_BATCHED_Q4K=1</c>'s
    /// effective state (dequant→cuBLAS) for all prefill. Override with
    /// <c>DOTLLM_MMQ_BATCHED_MIN_SEQLEN</c> for A/B comparison once a fix lands.
    /// <para>
    /// <b>Lowering this at runtime is not fully retroactive.</b> <see cref="CudaForwardState.EnsureCapacity"/>
    /// only allocates <c>PreQ8_1BatchedScratch</c> when the capacity it is growing to already
    /// clears whatever this threshold was <i>at that call</i>; lowering the property afterward does
    /// not go back and allocate the buffer for already-grown state (<see cref="CudaTransformerModel.Project"/>
    /// guards against dispatching into the kernel with a null scratch pointer in that case and falls
    /// back to dequant→cuBLAS, but that means the lowered threshold silently has no effect until the
    /// next capacity growth or a freshly constructed forward state). Setting this via the env var
    /// override before process start is therefore the most reliable way to get the lowered threshold
    /// to actually take effect.
    /// </para>
    /// </remarks>
    public static int MmqBatchedMinSeqLen { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_MMQ_BATCHED_MIN_SEQLEN"), out int v) ? v : int.MaxValue;

    /// <summary>True when this MMQ GEMV variant is available for the given quantization type.</summary>
    public bool HasMmq(QuantizationType qt) => qt switch
    {
        QuantizationType.Q2_K => HasMmqQ2K,
        QuantizationType.Q4_K => HasMmqQ4K,
        QuantizationType.Q5_K => HasMmqQ5K,
        QuantizationType.Q6_K => HasMmqQ6K,
        QuantizationType.IQ4_NL => HasMmqIQ4_NL,
        QuantizationType.IQ4_XS => HasMmqIQ4_XS,
        QuantizationType.Q8_0 => HasMmqQ8_0,
        _ => false,
    };

    /// <summary>True when the MMVQ-large variant is available for the given quantization type.</summary>
    public bool HasMmvqLarge(QuantizationType qt) => qt switch
    {
        QuantizationType.Q2_K => HasMmvqLargeQ2K,
        QuantizationType.Q4_K => HasMmvqLargeQ4K,
        QuantizationType.Q5_K => HasMmvqLargeQ5K,
        QuantizationType.Q6_K => HasMmvqLargeQ6K,
        QuantizationType.IQ4_NL => HasMmvqLargeIQ4_NL,
        QuantizationType.IQ4_XS => HasMmvqLargeIQ4_XS,
        _ => false,
    };

    /// <summary>True when the 4-rows pre-Q8_1 MMQ variant is loaded for the given quantization type.</summary>
    public bool HasMmqPreq(QuantizationType qt) => qt switch
    {
        QuantizationType.Q2_K => _quantizedGemvQ2_KMmqPreqFunc != 0,
        QuantizationType.Q4_K => _quantizedGemvQ4_KMmqPreqFunc != 0,
        QuantizationType.Q5_K => _quantizedGemvQ5_KMmqPreqFunc != 0,
        QuantizationType.Q6_K => _quantizedGemvQ6_KMmqPreqFunc != 0,
        QuantizationType.IQ4_NL => _quantizedGemvIQ4_NLMmqPreqFunc != 0,
        QuantizationType.IQ4_XS => _quantizedGemvIQ4_XSMmqPreqFunc != 0,
        _ => false,
    };

    /// <summary>True when the MMVQ-large pre-Q8_1 variant is loaded for the given quantization type.</summary>
    public bool HasMmvqLargePreq(QuantizationType qt) => qt switch
    {
        QuantizationType.Q2_K => _quantizedGemvQ2_KMmvqLargePreqFunc != 0,
        QuantizationType.Q4_K => _quantizedGemvQ4_KMmvqLargePreqFunc != 0,
        QuantizationType.Q5_K => _quantizedGemvQ5_KMmvqLargePreqFunc != 0,
        QuantizationType.Q6_K => _quantizedGemvQ6_KMmvqLargePreqFunc != 0,
        QuantizationType.IQ4_NL => _quantizedGemvIQ4_NLMmvqLargePreqFunc != 0,
        QuantizationType.IQ4_XS => _quantizedGemvIQ4_XSMmvqLargePreqFunc != 0,
        _ => false,
    };

    /// <summary>k threshold (inclusive) below which the MMQ-4-rows kernel is preferred over MMVQ-large.</summary>
    /// <remarks>
    /// At k&lt;1024 (≤3 super-blocks per row) the input-quantization amortization across 4 rows
    /// outweighs the per-row warp parallelism of the MMVQ-large kernel. At k≥1024 the per-row
    /// work saturates 128 threads and the row-coherent register accumulator wins.
    /// SmolLM-135M (k=576) stays on MMQ-4-rows; Qwen3-8B (k=4096) gets MMVQ-large.
    /// </remarks>
    public const int MmvqLargeKThreshold = 1024;

    /// <summary>
    /// Pre-Q8_1 input quantization. Quantizes <paramref name="x"/>[k] to INT8 with one FP16 scale
    /// per 32-element chunk and per-half-chunk FP16 sums. Output layout (single contiguous buffer):
    /// <code>int8_t xq[k] | half dx[k/32] | half sx2[k/16]</code>
    /// Use <see cref="CudaForwardState.PreQ8_1ScratchBytes"/> to size the scratch.
    /// Consumed by the <c>_preq</c> MMQ kernel variants (see the MMQ GEMV launcher overload
    /// taking a <c>preqScratch</c> pointer).
    /// </summary>
    public void LaunchQuantizeXToQ8_1(nint x, nint scratch, int k, nint stream)
    {
        if (_quantizeXToQ8_1Func == 0)
            throw new InvalidOperationException(
                "Pre-Q8_1 quantization kernel not available. Compile native/kernels/quantize_x.cu to PTX.");
        if ((k & 31) != 0)
            throw new ArgumentException($"k must be a multiple of 32 (got {k}).", nameof(k));

        int numChunks = k >> 5;
        // xq starts at offset 0; dx at offset k; sx2 at offset k + 2*numChunks.
        nint xqPtr  = scratch;
        nint dxPtr  = scratch + k;
        nint sx2Ptr = scratch + k + (nint)(numChunks * 2);

        nint xArg = x, xqArg = xqPtr, dxArg = dxPtr, sx2Arg = sx2Ptr;
        int kArg = k;
        void** args = stackalloc void*[] { &xArg, &xqArg, &dxArg, &sx2Arg, &kArg };

        // Must mirror QX_THREADS_X / QX_WARPS_PER_BLOCK in quantize_x.cu (32 × 8 = 256).
        const uint QxThreadsX = 32;
        const uint QxWarpsPerBlock = 8;
        uint gridDim = (uint)((numChunks + (int)QxWarpsPerBlock - 1) / (int)QxWarpsPerBlock);
        CudaDriverApi.cuLaunchKernel(_quantizeXToQ8_1Func,
                gridDim, 1, 1, QxThreadsX, QxWarpsPerBlock, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// MMQ-style fused dequant+matmul GEMV. Quantizes the input activation to
    /// INT8 (per-32-element scale) and accumulates the dot product via __dp4a
    /// (packed 4×INT8 multiply-add) instead of FP fmuladd. Lossy on the input
    /// quantization but matches CPU output within K-quant tolerance.
    /// Routes between two kernel variants based on k:
    /// <list type="bullet">
    /// <item>k ≥ <see cref="MmvqLargeKThreshold"/> (1024): MMVQ-large kernel — 1 row per CUDA block,
    /// 128 threads (4 warps), no cross-row shmem accumulator. Modeled on llama.cpp's
    /// <c>mul_mat_vec_q&lt;Q4_K, 1&gt;</c>. Optimal for Qwen3-8B-class shapes (k=4096).</item>
    /// <item>k &lt; 1024: MMQ-4-rows kernel — 4 rows per block, 256 threads, cross-row reduction.
    /// Optimal for SmolLM-135M-class shapes (k=576) where rows are small (≤3 super-blocks).</item>
    /// </list>
    /// Supports Q2_K, Q4_K, Q5_K, Q6_K, IQ4_NL, and IQ4_XS — gate the call with
    /// <see cref="HasMmq"/>. These quant types have MMQ + MMVQ-large coverage in both
    /// on-the-fly and pre-Q8_1 modes when the corresponding PTX symbols are present.
    /// On-the-fly Stage 1 input quantization. Use the overload taking a <c>preqScratch</c>
    /// pointer for the pre-Q8_1 path (eliminates per-block redundant Stage 1).
    /// </summary>
    public void LaunchQuantizedGemvMmq(nint quantWeight, QuantizationType qt,
                                         nint x, nint y, int n, int k, nint stream)
        => LaunchQuantizedGemvMmq(quantWeight, qt, x, y, n, k, preqScratch: 0, stream);

    /// <summary>
    /// MMQ-style fused dequant+matmul GEMV with optional pre-Q8_1 scratch. When
    /// <paramref name="preqScratch"/> is non-zero, <see cref="HasPreQ8_1"/> is true, and the
    /// <c>_preq</c> variant is loaded for the chosen quant type, the GEMV reads INT8/dx/sx2
    /// from the device-resident scratch (populated upstream by <see cref="LaunchQuantizeXToQ8_1"/>)
    /// and skips Stage 1 entirely. Otherwise falls back to the on-the-fly Stage 1 kernel.
    /// </summary>
    public void LaunchQuantizedGemvMmq(nint quantWeight, QuantizationType qt,
                                         nint x, nint y, int n, int k, nint preqScratch, nint stream)
    {
        if (_quantizedGemvMmqModule == null)
            throw new InvalidOperationException(
                "MMQ GEMV kernel not available. Compile native/kernels/quantized_gemv_mmq.cu to PTX.");

        bool usePreq = preqScratch != 0 && HasPreQ8_1;

        // Q8_0 (#1297): dp4a MMVQ over the pre-quantized activations, reading the 34-byte blocks in place.
        // No on-the-fly / 4-rows twin exists, so without scratch (k < MmvqLargeKThreshold) use the legacy kernel.
        if (qt == QuantizationType.Q8_0)
        {
            if (!usePreq || _quantizedGemvQ8_0MmvqLargePreqFunc == 0)
            {
                LaunchQuantizedGemv(quantWeight, qt, x, y, n, k, stream);
                return;
            }
            int chunks = k >> 5;
            nint wQ = quantWeight, xqQ = preqScratch, dxQ = preqScratch + k,
                 sx2Q = preqScratch + k + (nint)(chunks * 2), yQ = y;
            int nQ = n, kQ = k;
            void** argsQ = stackalloc void*[] { &wQ, &xqQ, &dxQ, &sx2Q, &yQ, &nQ, &kQ };
            // 128 = compiled MMVQ_LARGE_THREADS (the kernel's block stride is baked in; not tunable via env).
            CudaDriverApi.cuLaunchKernel(_quantizedGemvQ8_0MmvqLargePreqFunc,
                    (uint)n, 1, 1, 128, 1, 1,
                    0, stream, (nint)argsQ, 0).ThrowOnError();
            return;
        }

        // K-quant warp-per-row decode GEMV (#1298): 4 rows per 128-thread block, pre-quantised activations only.
        if (usePreq && UseKQuantRows4(qt, n, k))
        {
            int chunksR = k >> 5;
            nint wR = quantWeight, xqR = preqScratch, dxR = preqScratch + k,
                 sx2R = preqScratch + k + (nint)(chunksR * 2), yR = y;
            int nR = n, kR = k;
            void** argsR = stackalloc void*[] { &wR, &xqR, &dxR, &sx2R, &yR, &nR, &kR };
            // 128 = launch_bounds of the rows4 kernels (4 warps, one row each).
            CudaDriverApi.cuLaunchKernel(_rows4PreqFuncs[Rows4TypeIndex(qt), 1],
                    (uint)((n + 3) / 4), 1, 1, 128, 1, 1,
                    0, stream, (nint)argsR, 0).ThrowOnError();
            return;
        }

        // llama.cpp-faithful coalesced+accumulate-once Q4_K MMVQ (opt-in, DOTLLM_CUDA_MMVQ_LLAMACPP=1):
        // same warp-per-superblock coalesced 128-byte qs load as MmvqCoalesced below, but defers ALL
        // cross-lane reduction to a single end-of-row reduce (MMVQ-large's accumulate-once property).
        // Checked ahead of MmvqCoalesced so it takes priority if both toggles are set. On-the-fly only.
        if (MmvqLlamaCpp && qt == QuantizationType.Q4_K && k >= MmvqLargeKThreshold
            && _quantizedGemvQ4_KMmvqLlamaCppFunc != 0)
        {
            nint wLc = quantWeight, xLc = x, yLc = y;
            int nLc = n, kLc = k;
            void** argsLc = stackalloc void*[] { &wLc, &xLc, &yLc, &nLc, &kLc };
            uint dynShmemLc = (uint)ComputeMmqDynamicSharedBytes(qt, k);
            CheckDynamicSharedBudget(dynShmemLc, qt, k);
            CudaDriverApi.cuLaunchKernel(_quantizedGemvQ4_KMmvqLlamaCppFunc,
                    (uint)n, 1, 1, MmvqLargeThreads, 1, 1,
                    dynShmemLc, stream, (nint)argsLc, 0).ThrowOnError();
            return;
        }

        // Experimental coalesced Q4_K MMVQ (opt-in, DOTLLM_CUDA_MMVQ_COALESCED=1): warp-per-superblock
        // with coalesced 128-byte qs loads. On-the-fly only (does its own Stage-1 from x, ignores preq).
        // Same 1-row-per-block launch as MMVQ-large; gated to Q4_K + k ≥ threshold.
        if (MmvqCoalesced && qt == QuantizationType.Q4_K && k >= MmvqLargeKThreshold
            && _quantizedGemvQ4_KMmvqCoalescedFunc != 0)
        {
            nint wC = quantWeight, xC = x, yC = y;
            int nC = n, kC = k;
            void** argsC = stackalloc void*[] { &wC, &xC, &yC, &nC, &kC };
            uint dynShmemC = (uint)ComputeMmqDynamicSharedBytes(qt, k);
            CheckDynamicSharedBudget(dynShmemC, qt, k);
            CudaDriverApi.cuLaunchKernel(_quantizedGemvQ4_KMmvqCoalescedFunc,
                    (uint)n, 1, 1, MmvqLargeThreads, 1, 1,
                    dynShmemC, stream, (nint)argsC, 0).ThrowOnError();
            return;
        }

        // Prefer MMVQ-large for k ≥ threshold when the variant is loaded and not disabled.
        // The DOTLLM_DISABLE_MMVQ_LARGE_<QT> env vars (separate from DOTLLM_DISABLE_MMQ_<QT>)
        // force the MMQ-4-rows path for A/B comparison without bypassing dp4a entirely.
        if (k >= MmvqLargeKThreshold && HasMmvqLarge(qt))
        {
            nint largePreqFunc = usePreq
                ? qt switch
                {
                    QuantizationType.Q2_K => _quantizedGemvQ2_KMmvqLargePreqFunc,
                    QuantizationType.Q4_K => _quantizedGemvQ4_KMmvqLargePreqFunc,
                    QuantizationType.Q5_K => _quantizedGemvQ5_KMmvqLargePreqFunc,
                    QuantizationType.Q6_K => _quantizedGemvQ6_KMmvqLargePreqFunc,
                    QuantizationType.IQ4_NL => _quantizedGemvIQ4_NLMmvqLargePreqFunc,
                    QuantizationType.IQ4_XS => _quantizedGemvIQ4_XSMmvqLargePreqFunc,
                    _ => 0,
                }
                : 0;
            nint largeOnTheFlyFunc = qt switch
            {
                QuantizationType.Q2_K => _quantizedGemvQ2_KMmvqLargeFunc,
                QuantizationType.Q4_K => _quantizedGemvQ4_KMmvqLargeFunc,
                QuantizationType.Q5_K => _quantizedGemvQ5_KMmvqLargeFunc,
                QuantizationType.Q6_K => _quantizedGemvQ6_KMmvqLargeFunc,
                QuantizationType.IQ4_NL => _quantizedGemvIQ4_NLMmvqLargeFunc,
                QuantizationType.IQ4_XS => _quantizedGemvIQ4_XSMmvqLargeFunc,
                _ => 0,
            };
            bool useLargePreq = largePreqFunc != 0;
            nint largeFunc = useLargePreq ? largePreqFunc : largeOnTheFlyFunc;
            if (largeFunc != 0)
            {
                // Block size mirrors MMVQ_LARGE_THREADS in quantized_gemv_mmq.cu (tunable via the
                // MmvqLargeThreads property / DOTLLM_CUDA_MMVQ_THREADS for occupancy sweeps).
                if (useLargePreq)
                {
                    int numChunks = k >> 5;
                    nint xqPtr  = preqScratch;
                    nint dxPtr  = preqScratch + k;
                    nint sx2Ptr = preqScratch + k + (nint)(numChunks * 2);
                    nint wL = quantWeight, xqL = xqPtr, dxL = dxPtr, sx2L = sx2Ptr, yL = y;
                    int nL = n, kL = k;
                    void** argsL = stackalloc void*[] { &wL, &xqL, &dxL, &sx2L, &yL, &nL, &kL };
                    // _preq variants don't use dynamic shmem — only static s_warp_partials (16 B).
                    CudaDriverApi.cuLaunchKernel(largeFunc,
                            (uint)n, 1, 1, MmvqLargeThreads, 1, 1,
                            0, stream, (nint)argsL, 0).ThrowOnError();
                }
                else
                {
                    nint wL = quantWeight, xL = x, yL = y;
                    int nL = n, kL = k;
                    void** argsL = stackalloc void*[] { &wL, &xL, &yL, &nL, &kL };
                    uint dynShmem = (uint)ComputeMmqDynamicSharedBytes(qt, k);
                    CheckDynamicSharedBudget(dynShmem, qt, k);
                    CudaDriverApi.cuLaunchKernel(largeFunc,
                            (uint)n, 1, 1, MmvqLargeThreads, 1, 1,
                            dynShmem, stream, (nint)argsL, 0).ThrowOnError();
                }
                return;
            }
        }

        nint func = usePreq
            ? qt switch
            {
                QuantizationType.Q2_K => _quantizedGemvQ2_KMmqPreqFunc,
                QuantizationType.Q4_K => _quantizedGemvQ4_KMmqPreqFunc,
                QuantizationType.Q5_K => _quantizedGemvQ5_KMmqPreqFunc,
                QuantizationType.Q6_K => _quantizedGemvQ6_KMmqPreqFunc,
                QuantizationType.IQ4_NL => _quantizedGemvIQ4_NLMmqPreqFunc,
                QuantizationType.IQ4_XS => _quantizedGemvIQ4_XSMmqPreqFunc,
                _ => 0,
            }
            : qt switch
            {
                QuantizationType.Q2_K => _quantizedGemvQ2_KMmqFunc,
                QuantizationType.Q4_K => _quantizedGemvQ4_KMmqFunc,
                QuantizationType.Q5_K => _quantizedGemvQ5_KMmqFunc,
                QuantizationType.Q6_K => _quantizedGemvQ6_KMmqFunc,
                QuantizationType.IQ4_NL => _quantizedGemvIQ4_NLMmqFunc,
                QuantizationType.IQ4_XS => _quantizedGemvIQ4_XSMmqFunc,
                _ => 0,
            };

        if (func == 0)
        {
            // Fallback: requested preq variant missing (stale PTX) — try the on-the-fly path.
            if (usePreq)
            {
                LaunchQuantizedGemvMmq(quantWeight, qt, x, y, n, k, 0, stream);
                return;
            }
            throw new NotSupportedException($"MMQ GEMV not available for {qt}.");
        }

        // Must mirror MMQ_ROWS_PER_BLOCK in quantized_gemv_mmq.cu.
        const int MmqRowsPerBlock = 4;
        uint gridDim = (uint)((n + MmqRowsPerBlock - 1) / MmqRowsPerBlock);

        if (usePreq)
        {
            int numChunks = k >> 5;
            nint xqPtr  = preqScratch;
            nint dxPtr  = preqScratch + k;
            nint sx2Ptr = preqScratch + k + (nint)(numChunks * 2);
            nint wArg = quantWeight, xqArg = xqPtr, dxArg = dxPtr, sx2Arg = sx2Ptr, yArg = y;
            int nArg = n, kArg = k;
            void** args = stackalloc void*[] { &wArg, &xqArg, &dxArg, &sx2Arg, &yArg, &nArg, &kArg };
            // _preq variants don't use dynamic shmem — only static s_acc (4 KB).
            CudaDriverApi.cuLaunchKernel(func,
                    gridDim, 1, 1, BlockSize, 1, 1,
                    0, stream, (nint)args, 0).ThrowOnError();
        }
        else
        {
            nint wArg = quantWeight, xArg = x, yArg = y;
            int nArg = n, kArg = k;
            void** args = stackalloc void*[] { &wArg, &xArg, &yArg, &nArg, &kArg };
            uint dynShmem = (uint)ComputeMmqDynamicSharedBytes(qt, k);
            CheckDynamicSharedBudget(dynShmem, qt, k);
            CudaDriverApi.cuLaunchKernel(func,
                    gridDim, 1, 1, BlockSize, 1, 1,
                    dynShmem, stream, (nint)args, 0).ThrowOnError();
        }
    }

    /// <summary>
    /// Batched pre-Q8_1 input quantization for prefill (issue #349). Quantizes
    /// <paramref name="x"/>[m, k] (row-major, row stride k) to INT8 in ONE launch covering all
    /// m activation rows, instead of m separate <see cref="LaunchQuantizeXToQ8_1"/> calls.
    /// Scratch layout is the single-row layout's sections concatenated by row (NOT interleaved
    /// per-row blocks): <c>int8_t xq[m,k] | half dx[m,k/32] | half sx2[m,k/16]</c>, each section
    /// itself row-major with row stride k, k/32, k/16 respectively. Size the scratch as
    /// <c>m * CudaForwardState.PreQ8_1ScratchBytes(k)</c> bytes. Consumed by
    /// <see cref="LaunchQuantizedGemvMmqBatchedQ4K"/>.
    /// </summary>
    public void LaunchQuantizeXToQ8_1Batched(nint x, nint scratch, int k, int m, nint stream)
    {
        if (_quantizeXToQ8_1BatchedFunc == 0)
            throw new InvalidOperationException(
                "Batched pre-Q8_1 quantization kernel not available. Compile native/kernels/quantize_x.cu to PTX.");
        if ((k & 31) != 0)
            throw new ArgumentException($"k must be a multiple of 32 (got {k}).", nameof(k));

        int numChunks = k >> 5;
        nint xqPtr  = scratch;
        nint dxPtr  = scratch + (nint)((long)m * k);
        nint sx2Ptr = dxPtr + (nint)((long)m * numChunks * 2);

        nint xArg = x, xqArg = xqPtr, dxArg = dxPtr, sx2Arg = sx2Ptr;
        int kArg = k;
        void** args = stackalloc void*[] { &xArg, &xqArg, &dxArg, &sx2Arg, &kArg };

        // Must mirror QX_THREADS_X / QX_WARPS_PER_BLOCK in quantize_x.cu (32 × 8 = 256).
        const uint QxThreadsX = 32;
        const uint QxWarpsPerBlock = 8;
        uint gridX = (uint)((numChunks + QxWarpsPerBlock - 1) / QxWarpsPerBlock);
        CudaDriverApi.cuLaunchKernel(_quantizeXToQ8_1BatchedFunc,
                gridX, (uint)m, 1, QxThreadsX, QxWarpsPerBlock, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Batched-M dp4a MMQ prefill GEMV for Q4_K (issue #349 proof of concept). Computes
    /// <c>Y[m, n] = X[m, k] × W[n, k]^T</c> for Q4_K-quantized W in a single launch — replacing
    /// the dequant→cuBLAS HGEMM prefill fallback. Requires <paramref name="preqScratch"/> to
    /// already hold the output of <see cref="LaunchQuantizeXToQ8_1Batched"/> for the same x/k/m.
    /// Gate calls with <see cref="HasMmqBatchedQ4K"/>.
    /// </summary>
    public void LaunchQuantizedGemvMmqBatchedQ4K(nint quantWeight, nint preqScratch,
                                                   nint y, int n, int k, int m, nint stream)
    {
        if (_quantizedGemvQ4_KMmqBatchedFunc == 0)
            throw new InvalidOperationException(
                "Batched MMQ GEMV kernel not available. Compile native/kernels/quantized_gemv_mmq.cu to PTX.");

        int numChunks = k >> 5;
        nint xqPtr  = preqScratch;
        nint dxPtr  = preqScratch + (nint)((long)m * k);
        nint sx2Ptr = dxPtr + (nint)((long)m * numChunks * 2);

        nint wArg = quantWeight, xqArg = xqPtr, dxArg = dxPtr, sx2Arg = sx2Ptr, yArg = y;
        int nArg = n, kArg = k, mArg = m;
        void** args = stackalloc void*[] { &wArg, &xqArg, &dxArg, &sx2Arg, &yArg, &nArg, &kArg, &mArg };

        // Must mirror MMQ_ROWS_PER_BLOCK / MMQ_BATCH_M_TILE in quantized_gemv_mmq.cu.
        const int MmqRowsPerBlock = 4;
        const int MmqBatchMTile = 2;
        uint gridX = (uint)((n + MmqRowsPerBlock - 1) / MmqRowsPerBlock);
        uint gridY = (uint)((m + MmqBatchMTile - 1) / MmqBatchMTile);

        // No dynamic shmem — pure register + warp-shfl accumulation, no budget check needed.
        CudaDriverApi.cuLaunchKernel(_quantizedGemvQ4_KMmqBatchedFunc,
                gridX, gridY, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>MMQ-GEMV-specific overload of <see cref="CheckDynamicSharedBudget(uint, string)"/>.</summary>
    private void CheckDynamicSharedBudget(uint dynShmem, QuantizationType qt, int k)
        => CheckDynamicSharedBudget(dynShmem, $"MMQ GEMV {qt} k={k}");

    /// <summary>
    /// Pre-launch check that the requested dynamic shmem fits the device budget. Failing
    /// fast here gives a much clearer error than CUDA's generic CUDA_ERROR_INVALID_VALUE
    /// (or, worse, a downstream "illegal memory access" from an out-of-bounds shared-memory
    /// write inside the kernel) when sharedMemBytes exceeds the opt-in cap. Skipped if we
    /// couldn't query the cap.
    /// </summary>
    private void CheckDynamicSharedBudget(uint dynShmem, string label)
    {
        if (_maxDynamicSharedBytesOptIn <= 0) return;
        if (dynShmem <= (uint)_maxDynamicSharedBytesOptIn) return;
        throw new InvalidOperationException(
            $"{label} requires {dynShmem} bytes of dynamic shared memory, " +
            $"exceeding the device cap of {_maxDynamicSharedBytesOptIn} bytes. " +
            "Either route through the dequantize-then-cuBLAS-FP16 fallback or fan the matmul " +
            "across multiple kernel launches.");
    }

    /// <summary>
    /// Compute the dynamic shared-memory bytes needed by an on-the-fly MMQ kernel
    /// for the given quant type and k. Layout per chunk (32 elements):
    /// <list type="bullet">
    /// <item>Q4_K / Q5_K: 32 INT8 (s_xq) + 1 half (s_dx) + 1 half (s_sx) = 36 bytes/chunk</item>
    /// <item>Q2_K / Q6_K: 32 INT8 (s_xq) + 1 half (s_dx) + 2 halves (s_sx2 lo, hi) = 38 bytes/chunk</item>
    /// </list>
    /// Q2_K and Q6_K both use 16-element sub-blocks so the chunk-32 covers two
    /// sub-blocks and the dmin/min term needs per-half-chunk xsum precomputation.
    /// SmolLM-135M k=576 → 18 chunks → 648 B (Q4_K) / 684 B (Q2_K, Q6_K). Qwen3-8B
    /// k=12288 → 384 chunks → 13.5 KB / 14.25 KB. Llama-405B k=53248 → 1664 chunks
    /// → ~58 KB / ~62 KB (still under the 100 KB sm_86 optin cap).
    /// </summary>
    private static int ComputeMmqDynamicSharedBytes(QuantizationType qt, int k)
    {
        int numChunks = k >> 5;
        int bytesPerChunk = (qt == QuantizationType.Q6_K || qt == QuantizationType.Q2_K) ? 38 : 36;
        return numChunks * bytesPerChunk;
    }

    /// <summary>Largest Hadamard block width <see cref="LaunchHadamardFwhtF32"/> supports (its shared-memory staging size).</summary>
    public const int HadamardFwhtMaxBlockSize = 1024;

    /// <summary>Threads per CUDA block for <c>hadamard_fwht_f32</c>. Must match <c>HADAMARD_THREADS</c> in native/kernels/hadamard_fwht.cu.</summary>
    private const int HadamardFwhtThreads = 256;

    /// <summary>Whether the PrismML Hadamard FWHT kernel is loaded (hadamard_fwht.ptx present and current).</summary>
    public bool HasHadamardFwht => _hadamardFwhtF32Func != 0;

    /// <summary>Test hook (#1222): route 1024-wide blocks through the generic kernel, the fast path's oracle.</summary>
    internal bool ForceGenericHadamardForTest { get; set; }

    /// <summary>
    /// Blockwise normalized Sylvester Walsh-Hadamard transform over a <c>[rows, width]</c> F32
    /// activation (PrismML <c>prism.hadamard.*</c> fold, issue #479). One CUDA block per
    /// (row, <paramref name="blockSize"/>-wide block), staged in shared memory.
    /// </summary>
    /// <remarks>
    /// Forward (<paramref name="inverse"/> false): optional GDN tiled→grouped permute → sign flip →
    /// FWHT. Inverse: FWHT → sign flip. <paramref name="src"/> may equal <paramref name="dst"/>
    /// only when <paramref name="permute"/> is false (the permute reads across blocks).
    /// <paramref name="scale"/> must be <c>1f / MathF.Sqrt(blockSize)</c> — computed on the host so
    /// the kernel matches the CPU oracle exactly.
    /// </remarks>
    /// <param name="src">Source activation, device F32 <c>[rows, width]</c>.</param>
    /// <param name="dst">Destination, device F32 <c>[rows, width]</c>.</param>
    /// <param name="signs">Device F32 ±1 vector of <paramref name="width"/> elements; may be 0 when <paramref name="applySigns"/> is false.</param>
    /// <param name="rows">Token rows.</param>
    /// <param name="width">Row width; a positive multiple of <paramref name="blockSize"/>.</param>
    /// <param name="blockSize">Power of two in <c>[1, HadamardFwhtMaxBlockSize]</c>.</param>
    /// <param name="applySigns">False for the identity sign step.</param>
    /// <param name="inverse">True for the inverse order (signs after the rotation).</param>
    /// <param name="permute">True to apply the GDN value-head permute on load (<c>ssm_out</c> input only).</param>
    /// <param name="permDState">Head width for the permute.</param>
    /// <param name="permNKHead">Key heads for the permute.</param>
    /// <param name="permRep">Value heads per key head for the permute.</param>
    /// <param name="scale"><c>1f / MathF.Sqrt(blockSize)</c>.</param>
    /// <param name="stream">CUDA stream.</param>
    public unsafe void LaunchHadamardFwhtF32(
        nint src, nint dst, nint signs, int rows, int width, int blockSize,
        bool applySigns, bool inverse, bool permute, int permDState, int permNKHead, int permRep,
        float scale, nint stream)
    {
        if (_hadamardFwhtF32Func == 0)
            throw new InvalidOperationException("hadamard_fwht_f32 not loaded (hadamard_fwht.ptx missing/stale).");
        if (blockSize <= 0 || (blockSize & (blockSize - 1)) != 0 || blockSize > HadamardFwhtMaxBlockSize)
            throw new ArgumentOutOfRangeException(nameof(blockSize),
                $"Hadamard block size must be a power of two <= {HadamardFwhtMaxBlockSize}, got {blockSize}.");
        if (width <= 0 || width % blockSize != 0)
            throw new ArgumentException($"Activation width {width} is not a positive multiple of Hadamard block size {blockSize}.", nameof(width));
        if (permute && src == dst)
            throw new ArgumentException("The GDN permute reads across blocks; src must not alias dst.", nameof(dst));
        if (permute && (permDState <= 0 || permNKHead <= 0 || permRep <= 0 || permDState * permNKHead * permRep != width))
            throw new ArgumentException(
                $"GDN permute geometry {permDState}x{permNKHead}x{permRep} does not match width {width}.", nameof(width));
        if (rows <= 0) return;

        nint s = src, d = dst, sg = signs;
        int r = rows, w = width, bs = blockSize;
        int aps = applySigns ? 1 : 0, inv = inverse ? 1 : 0, perm = permute ? 1 : 0;
        int pds = permDState, pnk = permNKHead, prp = permRep;
        float sc = scale;
        void** args = stackalloc void*[] { &s, &d, &sg, &r, &w, &bs, &aps, &inv, &perm, &pds, &pnk, &prp, &sc };
        // #1222: 1024-wide blocks (Bonsai 2) take the register/shuffle kernel — same butterflies, bit-identical.
        nint func = blockSize == 1024 && _hadamardFwht1024F32Func != 0 && !ForceGenericHadamardForTest
            ? _hadamardFwht1024F32Func : _hadamardFwhtF32Func;
        CudaDriverApi.cuLaunchKernel(func,
                (uint)(width / blockSize), (uint)rows, 1, HadamardFwhtThreads, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Widest column count the multi-column PQ2_0 GEMV has an exact-width entry point for.</summary>
    public const int Pq2_0GemvMultiMaxColumns = 8;

    /// <summary>Rows per block of <c>pq2_0_gemv_multi_*</c>. Must match <c>PQ2M_ROWS_PER_BLOCK</c> in native/kernels/pq2_0_gemv_multi.cu.</summary>
    private const int Pq2_0GemvMultiRowsPerBlock = 16;

    /// <summary>
    /// Whether every exact-width entry point of the small-S multi-column PQ2_0 GEMV
    /// (<c>pq2_0_gemv_multi.ptx</c>, issue #482) is loaded.
    /// </summary>
    public bool HasPQ2_0GemvMulti => _hasPQ2_0GemvMulti;

    private bool AllPQ2_0GemvMultiFuncsLoaded()
    {
        for (int s = 1; s <= Pq2_0GemvMultiMaxColumns; s++)
            if (_pq2_0GemvMultiFuncs[s] == 0) return false;
        return true;
    }

    /// <summary>Why <see cref="HasPQ2_0GemvMulti"/> is false, or <see langword="null"/> when it is true.</summary>
    public string? PQ2_0GemvMultiUnavailableReason => HasPQ2_0GemvMulti ? null : _pq2_0GemvMultiUnavailableReason;

    /// <summary>
    /// Multi-column PQ2_0 GEMV (issue #482): <c>y[s, row] = W[row, :] · x[s, :]</c> for
    /// <c>s &lt; columns</c>, reading and decoding each packed weight byte once for all columns.
    /// </summary>
    /// <remarks>
    /// <paramref name="quantWeight"/> is the load-time SPLIT layout (see
    /// <see cref="LaunchPQ2_0RepackSplitF16"/>). <paramref name="xF16"/> is HALF activations,
    /// <c>[columns, k]</c> row-major and 16-byte aligned — convert F32 activations with
    /// <see cref="LaunchConvertF32ToF16"/> first, which applies the same rounding the single-column
    /// kernel's own staging does. <paramref name="yF32"/> is <c>[columns, n]</c> row-major.
    /// Not bit-identical to <paramref name="columns"/> single-column launches (FP32 reassociation);
    /// see native/kernels/pq2_0_gemv_multi.cu.
    /// </remarks>
    /// <param name="quantWeight">Split-layout PQ2_0 weight <c>[n, k]</c>.</param>
    /// <param name="xF16">Half activations <c>[columns, k]</c>.</param>
    /// <param name="yF32">F32 output <c>[columns, n]</c>.</param>
    /// <param name="n">Output rows.</param>
    /// <param name="k">Input width, a multiple of 128.</param>
    /// <param name="columns">Token columns, 1..<see cref="Pq2_0GemvMultiMaxColumns"/>.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchPQ2_0GemvMulti(nint quantWeight, nint xF16, nint yF32, int n, int k, int columns, nint stream)
    {
        if ((uint)(columns - 1) >= Pq2_0GemvMultiMaxColumns)
            throw new ArgumentOutOfRangeException(nameof(columns), columns,
                $"Multi-column PQ2_0 GEMV supports 1..{Pq2_0GemvMultiMaxColumns} columns.");
        if (k <= 0 || k % 128 != 0)
            throw new ArgumentException($"PQ2_0 k must be a positive multiple of 128, got {k}.", nameof(k));
        nint func = _pq2_0GemvMultiFuncs[columns];
        if (func == 0)
            throw new InvalidOperationException(
                $"pq2_0_gemv_multi_f16x_f32y_{columns} not loaded ({_pq2_0GemvMultiUnavailableReason}).");
        if (n <= 0) return;

        nint wArg = quantWeight, xArg = xF16, yArg = yF32;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] { &wArg, &xArg, &yArg, &nArg, &kArg };
        uint grid = (uint)((n + Pq2_0GemvMultiRowsPerBlock - 1) / Pq2_0GemvMultiRowsPerBlock);
        CudaDriverApi.cuLaunchKernel(func,
                grid, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Elements per activation quantization block of the dp4a PQ2_0 GEMV (the CPU Q8_0 block).</summary>
    public const int Pq2_0Dp4aQuantBlock = 32;

    /// <summary>
    /// Bytes of per-block metadata the dp4a quantizer writes: one <c>{ float d, int sum }</c> pair per
    /// <see cref="Pq2_0Dp4aQuantBlock"/> activations.
    /// </summary>
    public const int Pq2_0Dp4aMetaBytesPerBlock = 8;

    /// <summary>
    /// Whether the int8-activation dp4a PQ2_0 GEMV (<c>pq2_0_gemv_dp4a.ptx</c>, issue #485) — its
    /// activation quantizer and every exact-width entry point — is loaded.
    /// </summary>
    public bool HasPQ2_0GemvDp4a => _hasPQ2_0GemvDp4a;

    /// <summary>Why <see cref="HasPQ2_0GemvDp4a"/> is false, or <see langword="null"/> when it is true.</summary>
    public string? PQ2_0GemvDp4aUnavailableReason => HasPQ2_0GemvDp4a ? null : _pq2_0GemvDp4aUnavailableReason;

    private bool AllPQ2_0GemvDp4aFuncsLoaded()
    {
        if (_pq2_0Dp4aQuantizeFunc == 0) return false;
        for (int s = 1; s <= Pq2_0GemvMultiMaxColumns; s++)
            if (_pq2_0GemvDp4aFuncs[s] == 0) return false;
        return true;
    }

    /// <summary>
    /// Quantizes F32 activations to the int8 layout the dp4a PQ2_0 GEMV consumes (issue #485): per
    /// block of 32, exactly the CPU W2A8 activation quantizer's rounding
    /// (<c>MatMul.QuantizeF32ToQ8_0</c>), with the int8 values permuted within each 16-element chunk
    /// and one <c>{ half-rounded scale as float bits, int32 sum of the block's int8 values }</c> pair
    /// per block. The layout contract is in native/kernels/pq2_0_gemv_dp4a.cu.
    /// </summary>
    /// <param name="xF32">F32 activations, <paramref name="elements"/> long (e.g. <c>[S, k]</c>), 16-byte aligned.</param>
    /// <param name="xQ8">Output int8, <paramref name="elements"/> bytes, 16-byte aligned.</param>
    /// <param name="xMeta">Output metadata, <c>elements / 32 * 8</c> bytes, 8-byte aligned.</param>
    /// <param name="elements">Element count, a positive multiple of 32.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchPQ2_0Dp4aQuantizeX(nint xF32, nint xQ8, nint xMeta, int elements, nint stream)
    {
        if (elements <= 0 || elements % Pq2_0Dp4aQuantBlock != 0)
            throw new ArgumentException(
                $"elements must be a positive multiple of {Pq2_0Dp4aQuantBlock}, got {elements}.", nameof(elements));
        if (_pq2_0Dp4aQuantizeFunc == 0)
            throw new InvalidOperationException($"pq2_0_dp4a_quantize_x not loaded ({_pq2_0GemvDp4aUnavailableReason}).");

        nint xArg = xF32, qArg = xQ8, mArg = xMeta;
        int blocks = elements / Pq2_0Dp4aQuantBlock;
        void** args = stackalloc void*[] { &xArg, &qArg, &mArg, &blocks };
        CudaDriverApi.cuLaunchKernel(_pq2_0Dp4aQuantizeFunc,
                (uint)((blocks + BlockSize - 1) / BlockSize), 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// dp4a PQ2_0 GEMV (issue #485): <c>y[s, row] = W[row, :] · x[s, :]</c> for <c>s &lt; columns</c>
    /// on int8 activations produced by <see cref="LaunchPQ2_0Dp4aQuantizeX"/> over the same
    /// <c>[columns, k]</c> rows. Numerically the CPU W2A8 tier; only FP32 summation order differs.
    /// </summary>
    /// <param name="quantWeight">Split-layout PQ2_0 weight <c>[n, k]</c> (see <see cref="LaunchPQ2_0RepackSplitF16"/>).</param>
    /// <param name="xQ8">Quantized activations <c>[columns, k]</c>.</param>
    /// <param name="xMeta">Quantizer metadata <c>[columns, k/32]</c>.</param>
    /// <param name="yF32">F32 output <c>[columns, n]</c>.</param>
    /// <param name="n">Output rows.</param>
    /// <param name="k">Input width, a multiple of 128.</param>
    /// <param name="columns">Token columns, 1..<see cref="Pq2_0GemvMultiMaxColumns"/>.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchPQ2_0GemvDp4a(nint quantWeight, nint xQ8, nint xMeta, nint yF32, int n, int k, int columns, nint stream)
    {
        if ((uint)(columns - 1) >= Pq2_0GemvMultiMaxColumns)
            throw new ArgumentOutOfRangeException(nameof(columns), columns,
                $"dp4a PQ2_0 GEMV supports 1..{Pq2_0GemvMultiMaxColumns} columns.");
        if (k <= 0 || k % 128 != 0)
            throw new ArgumentException($"PQ2_0 k must be a positive multiple of 128, got {k}.", nameof(k));
        nint func = _pq2_0GemvDp4aFuncs[columns];
        if (func == 0)
            throw new InvalidOperationException(
                $"pq2_0_gemv_dp4a_f32y_{columns} not loaded ({_pq2_0GemvDp4aUnavailableReason}).");
        if (n <= 0) return;

        nint wArg = quantWeight, qArg = xQ8, mArg = xMeta, yArg = yF32;
        int nArg = n, kArg = k;
        void** args = stackalloc void*[] { &wArg, &qArg, &mArg, &yArg, &nArg, &kArg };
        uint grid = (uint)((n + Pq2_0GemvMultiRowsPerBlock - 1) / Pq2_0GemvMultiRowsPerBlock);
        CudaDriverApi.cuLaunchKernel(func,
                grid, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Token columns per block tile of the wide (default) PQ2_0 MMQ instantiation. Must match <c>pq2_0_mmq_dp4a_f32y_bn32</c>.</summary>
    public const int Pq2_0MmqTileColumnsWide = 32;

    /// <summary>Output rows per block tile of the wide PQ2_0 MMQ instantiation (<c>BM = 32 * TM</c>).</summary>
    public const int Pq2_0MmqTileRowsWide = 128;

    /// <summary>Token columns per block tile of the narrow PQ2_0 MMQ instantiation (<c>pq2_0_mmq_dp4a_f32y_bn16</c>).</summary>
    public const int Pq2_0MmqTileColumnsNarrow = 16;

    /// <summary>Output rows per block tile of the narrow PQ2_0 MMQ instantiation.</summary>
    public const int Pq2_0MmqTileRowsNarrow = 256;

    /// <summary>Token columns per block tile of the int8 tensor-core PQ2_0 MMQ (<c>pq2_0_mmq_mma_f32y</c>, issue #1222).</summary>
    public const int Pq2_0MmqTileColumnsMma = 64;

    /// <summary>Output rows per block tile of the int8 tensor-core PQ2_0 MMQ.</summary>
    public const int Pq2_0MmqTileRowsMma = 128;

    /// <summary>
    /// Whether the int8 tensor-core PQ2_0 prefill GEMM (<c>pq2_0_mmq_mma.ptx</c>, issue #1222) loaded
    /// (sm_80+ only). It shares <see cref="LaunchPQ2_0MmqDp4a"/>'s inputs and is bit-identical to its
    /// dp4a tiles; select it with <see cref="Pq2_0MmqTileColumnsMma"/>.
    /// </summary>
    public bool HasPQ2_0MmqMma => _pq2_0MmqMmaFunc != 0;

    /// <summary>
    /// Whether the packed PQ2_0 prefill GEMM (<c>pq2_0_mmq_dp4a.ptx</c>, issue #490) is loaded. It
    /// consumes <see cref="LaunchPQ2_0Dp4aQuantizeX"/>'s output, so
    /// <see cref="HasPQ2_0GemvDp4a"/> must hold too for the path to be usable.
    /// </summary>
    public bool HasPQ2_0MmqDp4a => _hasPQ2_0MmqDp4a;

    /// <summary>Why <see cref="HasPQ2_0MmqDp4a"/> is false, or <see langword="null"/> when it is true.</summary>
    public string? PQ2_0MmqDp4aUnavailableReason => HasPQ2_0MmqDp4a ? null : _pq2_0MmqDp4aUnavailableReason;

    /// <summary>
    /// Packed PQ2_0 prefill GEMM (issue #490): <c>y[s, row] = W[row, :] · x[s, :]</c> for
    /// <c>s &lt; columns</c>, reading the weights PACKED and decoding them in registers instead of
    /// dequantizing the whole matrix to F16 for cuBLAS. Numerically the CPU W2A8 tier, exactly like
    /// <see cref="LaunchPQ2_0GemvDp4a"/> (whose quantizer output it consumes unchanged); only the
    /// FP32 summation order differs.
    /// </summary>
    /// <remarks>
    /// The grid is (column tile, row tile) in that order on purpose — the blocks sharing a weight row
    /// tile are scheduled together so the weight stream is read from DRAM about once and served to its
    /// siblings from L2. See native/kernels/pq2_0_mmq_dp4a.cu.
    /// </remarks>
    /// <param name="quantWeight">Split-layout PQ2_0 weight <c>[n, k]</c> (see <see cref="LaunchPQ2_0RepackSplitF16"/>).</param>
    /// <param name="xQ8">Quantized activations <c>[columns, k]</c> from <see cref="LaunchPQ2_0Dp4aQuantizeX"/>.</param>
    /// <param name="xMeta">Quantizer metadata <c>[columns, k/32]</c>.</param>
    /// <param name="yF32">F32 output <c>[columns, n]</c>.</param>
    /// <param name="n">Output rows.</param>
    /// <param name="k">Input width, a multiple of 128.</param>
    /// <param name="columns">Token columns (any positive count; tails are masked).</param>
    /// <param name="tileColumns">
    /// Column tile: <see cref="Pq2_0MmqTileColumnsWide"/>, <see cref="Pq2_0MmqTileColumnsNarrow"/>, or
    /// <see cref="Pq2_0MmqTileColumnsMma"/> (the int8 tensor-core tile; falls back to the wide dp4a
    /// tile when <see cref="HasPQ2_0MmqMma"/> is false).
    /// </param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchPQ2_0MmqDp4a(nint quantWeight, nint xQ8, nint xMeta, nint yF32,
        int n, int k, int columns, int tileColumns, nint stream)
    {
        if (columns <= 0)
            throw new ArgumentOutOfRangeException(nameof(columns), columns, "columns must be positive.");
        if (k <= 0 || k % 128 != 0)
            throw new ArgumentException($"PQ2_0 k must be a positive multiple of 128, got {k}.", nameof(k));

        if (tileColumns == Pq2_0MmqTileColumnsMma)
        {
            if (_pq2_0MmqMmaFunc != 0)
            {
                if (n <= 0) return;
                nint wA = quantWeight, qA = xQ8, mA = xMeta, yA = yF32;
                int nA = n, kA = k, cA = columns;
                void** a = stackalloc void*[] { &wA, &qA, &mA, &yA, &nA, &kA, &cA };
                CudaDriverApi.cuLaunchKernel(_pq2_0MmqMmaFunc,
                        (uint)((columns + Pq2_0MmqTileColumnsMma - 1) / Pq2_0MmqTileColumnsMma),   // x = column tile
                        (uint)((n + Pq2_0MmqTileRowsMma - 1) / Pq2_0MmqTileRowsMma), 1,
                        BlockSize, 1, 1,
                        0, stream, (nint)a, 0).ThrowOnError();
                return;
            }
            tileColumns = Pq2_0MmqTileColumnsWide;
        }

        bool narrow = tileColumns == Pq2_0MmqTileColumnsNarrow;
        if (!narrow && tileColumns != Pq2_0MmqTileColumnsWide)
            throw new ArgumentOutOfRangeException(nameof(tileColumns), tileColumns,
                $"PQ2_0 MMQ tiles are {Pq2_0MmqTileColumnsNarrow} or {Pq2_0MmqTileColumnsWide} columns.");

        nint func = narrow ? _pq2_0MmqDp4aBn16Func : _pq2_0MmqDp4aBn32Func;
        if (func == 0)
            throw new InvalidOperationException(
                $"pq2_0_mmq_dp4a_f32y_bn{tileColumns} not loaded ({_pq2_0MmqDp4aUnavailableReason}).");
        if (n <= 0) return;

        int tileRows = narrow ? Pq2_0MmqTileRowsNarrow : Pq2_0MmqTileRowsWide;
        nint wArg = quantWeight, qArg = xQ8, mArg = xMeta, yArg = yF32;
        int nArg = n, kArg = k, cArg = columns;
        void** args = stackalloc void*[] { &wArg, &qArg, &mArg, &yArg, &nArg, &kArg, &cArg };
        CudaDriverApi.cuLaunchKernel(func,
                (uint)((columns + tileColumns - 1) / tileColumns),   // x = column tile (L2 reuse order)
                (uint)((n + tileRows - 1) / tileRows), 1,
                BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Token columns per tile of the Q2_0 int8 tensor-core MMQ (<c>q2_0_mmq_mma_f32y</c>, issue #2079).</summary>
    public const int Q2_0MmqTileColumnsMma = 64;

    /// <summary>Output rows per tile of the Q2_0 int8 tensor-core MMQ.</summary>
    public const int Q2_0MmqTileRowsMma = 128;

    /// <summary>Whether the Q2_0 int8 tensor-core prefill GEMM (<c>q2_0_mmq_mma.ptx</c>, sm_86+ / compute_86 PTX) loaded.</summary>
    public bool HasQ2_0MmqMma => _q2_0MmqMmaFunc != 0;

    /// <summary>
    /// Whether the in-place Q2_0 prefill GEMM (<c>q2_0_mmq_dp4a.ptx</c>, issue #2079) is loaded. It consumes
    /// <see cref="LaunchPQ2_0Dp4aQuantizeX"/>'s output, so <see cref="HasPQ2_0GemvDp4a"/> must hold too.
    /// </summary>
    public bool HasQ2_0Mmq => _q2_0MmqDp4aBn32Func != 0 && _q2_0MmqDp4aBn16Func != 0 && _hasPQ2_0GemvDp4a;

    /// <summary>Why <see cref="HasQ2_0Mmq"/> is false, or <see langword="null"/> when it is true.</summary>
    public string? Q2_0MmqUnavailableReason =>
        HasQ2_0Mmq ? null : _q2_0MmqUnavailableReason ?? _pq2_0GemvDp4aUnavailableReason ?? "pq2_0_gemv_dp4a.ptx (activation quantizer) not loaded";

    /// <summary>
    /// In-place upstream-ggml Q2_0 prefill GEMM (issue #2079): <c>y[s, row] = W[row, :] · x[s, :]</c> for <c>s &lt; columns</c>,
    /// reading the raw GGUF Q2_0 blocks (18 B per 64 elements, row stride <c>k/64*18</c>) and decoding them in registers, on int8
    /// activations from <see cref="LaunchPQ2_0Dp4aQuantizeX"/> (the CPU W2A8 numerics). No F16 weight scratch.
    /// </summary>
    /// <param name="quantWeight">Raw Q2_0 weight <c>[n, k]</c>.</param>
    /// <param name="xQ8">Quantized activations <c>[columns, k]</c>.</param>
    /// <param name="xMeta">Quantizer metadata <c>[columns, k/32]</c>.</param>
    /// <param name="yF32">F32 output <c>[columns, n]</c>.</param>
    /// <param name="n">Output rows.</param>
    /// <param name="k">Input width, a multiple of 64.</param>
    /// <param name="columns">Token columns (any positive count; tails are masked).</param>
    /// <param name="tileColumns">16 or 32 (dp4a tiles) or <see cref="Q2_0MmqTileColumnsMma"/> (falls back to 32 when not loaded).</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchQ2_0Mmq(nint quantWeight, nint xQ8, nint xMeta, nint yF32,
        int n, int k, int columns, int tileColumns, nint stream)
    {
        if (columns <= 0)
            throw new ArgumentOutOfRangeException(nameof(columns), columns, "columns must be positive.");
        if (k <= 0 || k % 64 != 0)
            throw new ArgumentException($"Q2_0 k must be a positive multiple of 64, got {k}.", nameof(k));
        if (n <= 0) return;

        nint wArg = quantWeight, qArg = xQ8, mArg = xMeta, yArg = yF32;
        int nArg = n, kArg = k, cArg = columns;
        void** args = stackalloc void*[] { &wArg, &qArg, &mArg, &yArg, &nArg, &kArg, &cArg };

        if (tileColumns == Q2_0MmqTileColumnsMma)
        {
            if (_q2_0MmqMmaFunc != 0)
            {
                CudaDriverApi.cuLaunchKernel(_q2_0MmqMmaFunc,
                        (uint)((columns + Q2_0MmqTileColumnsMma - 1) / Q2_0MmqTileColumnsMma),
                        (uint)((n + Q2_0MmqTileRowsMma - 1) / Q2_0MmqTileRowsMma), 1,
                        BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
                return;
            }
            tileColumns = Pq2_0MmqTileColumnsWide;
        }

        bool narrow = tileColumns == Pq2_0MmqTileColumnsNarrow;
        if (!narrow && tileColumns != Pq2_0MmqTileColumnsWide)
            throw new ArgumentOutOfRangeException(nameof(tileColumns), tileColumns,
                $"Q2_0 MMQ tiles are {Pq2_0MmqTileColumnsNarrow}, {Pq2_0MmqTileColumnsWide} or {Q2_0MmqTileColumnsMma} columns.");
        nint func = narrow ? _q2_0MmqDp4aBn16Func : _q2_0MmqDp4aBn32Func;
        if (func == 0)
            throw new InvalidOperationException($"q2_0_mmq_dp4a_f32y_bn{tileColumns} not loaded ({_q2_0MmqUnavailableReason}).");
        int tileRows = narrow ? Pq2_0MmqTileRowsNarrow : Pq2_0MmqTileRowsWide;
        CudaDriverApi.cuLaunchKernel(func,
                (uint)((columns + tileColumns - 1) / tileColumns),
                (uint)((n + tileRows - 1) / tileRows), 1,
                BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Whether the TurboQuant KV codec kernels are loaded (turboquant.ptx present).</summary>
    public bool TurboQuantAvailable => _turboquantDequantF32Func != 0 && _turboquantEncodeF32Func != 0;

    /// <summary>
    /// TurboQuant (MSE-stage) dequant: per-head-vector codes + fp32 norm → contiguous fp32 scratch.
    /// One CUDA block per head-vector (<paramref name="numVectors"/> = positions × numKvHeads), 256
    /// threads. Mirrors the Vulkan turboquant_dequant_f32 shader and the CPU codec.
    /// </summary>
    public unsafe void LaunchTurboQuantDequantF32(
        nint codes, nint norms, nint centroids, nint signs, nint dst,
        int numVectors, int headDim, int numKvHeads, int mseBits, int codeUintsPerVec, float invSqrtD, nint stream,
        TqNormFormat normFormat = TqNormFormat.F32Reference)
    {
        if (_turboquantDequantF32Func == 0)
            throw new InvalidOperationException("turboquant_dequant_f32 not loaded (turboquant.ptx missing/stale).");
        nint c = codes, n = norms, ce = centroids, s = signs, d = dst;
        int nv = numVectors, hd = headDim, nkv = numKvHeads, mb = mseBits, cu = codeUintsPerVec;
        float isd = invSqrtD; int nf = (int)normFormat;
        void** args = stackalloc void*[] { &c, &n, &ce, &s, &d, &nv, &hd, &nkv, &mb, &cu, &isd, &nf };
        CudaDriverApi.cuLaunchKernel(_turboquantDequantF32Func,
                (uint)numVectors, 1, 1, 256, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// TurboQuant (MSE-stage) encode: contiguous fresh fp32 K/V <c>[seqLen, numKvHeads*headDim]</c> →
    /// per-head-vector codes + fp32 norm. One CUDA block per head-vector (<paramref name="seqLen"/> ×
    /// numKvHeads), 256 threads. Destination head-vector index is <c>(startPos + srcRow)*numKvHeads + h</c>.
    /// </summary>
    public unsafe void LaunchTurboQuantEncodeF32(
        nint src, nint centroids, nint signs, nint codes, nint norms,
        int seqLen, int headDim, int numKvHeads, int mseBits, int codeUintsPerVec, int levelCount, int startPos,
        float invSqrtD, nint stream, TqNormFormat normFormat = TqNormFormat.F32Reference)
    {
        if (_turboquantEncodeF32Func == 0)
            throw new InvalidOperationException("turboquant_encode_f32 not loaded (turboquant.ptx missing/stale).");
        nint sr = src, ce = centroids, sg = signs, co = codes, no = norms;
        int hd = headDim, nkv = numKvHeads, mb = mseBits, cu = codeUintsPerVec, lc = levelCount, sp = startPos;
        float isd = invSqrtD; int nf = (int)normFormat;
        void** args = stackalloc void*[] { &sr, &ce, &sg, &co, &no, &hd, &nkv, &mb, &cu, &lc, &sp, &isd, &nf };
        CudaDriverApi.cuLaunchKernel(_turboquantEncodeF32Func,
                (uint)(seqLen * numKvHeads), 1, 1, 256, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Whether the FP16 TurboQuant KV codec kernels are loaded (for the CUDA forward path).</summary>
    public bool TurboQuantF16Available => _turboquantDequantF16Func != 0 && _turboquantEncodeF16Func != 0;

    /// <summary>FP16 TurboQuant dequant: codes + fp32 norm → contiguous <c>half</c> scratch (attention input).</summary>
    public unsafe void LaunchTurboQuantDequantF16(
        nint codes, nint norms, nint centroids, nint signs, nint dst,
        int numVectors, int headDim, int numKvHeads, int mseBits, int codeUintsPerVec, float invSqrtD, nint stream,
        TqNormFormat normFormat = TqNormFormat.F32Reference)
    {
        if (_turboquantDequantF16Func == 0)
            throw new InvalidOperationException("turboquant_dequant_f16 not loaded (turboquant.ptx missing/stale).");
        nint c = codes, n = norms, ce = centroids, s = signs, d = dst;
        int nv = numVectors, hd = headDim, nkv = numKvHeads, mb = mseBits, cu = codeUintsPerVec;
        float isd = invSqrtD; int nf = (int)normFormat;
        void** args = stackalloc void*[] { &c, &n, &ce, &s, &d, &nv, &hd, &nkv, &mb, &cu, &isd, &nf };
        CudaDriverApi.cuLaunchKernel(_turboquantDequantF16Func,
                (uint)numVectors, 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>FP16 TurboQuant encode: fresh <c>half</c> K/V <c>[seqLen, numKvHeads*headDim]</c> → codes + fp32 norm.</summary>
    public unsafe void LaunchTurboQuantEncodeF16(
        nint src, nint centroids, nint signs, nint codes, nint norms,
        int seqLen, int headDim, int numKvHeads, int mseBits, int codeUintsPerVec, int levelCount, int startPos,
        float invSqrtD, nint stream, TqNormFormat normFormat = TqNormFormat.F32Reference)
    {
        if (_turboquantEncodeF16Func == 0)
            throw new InvalidOperationException("turboquant_encode_f16 not loaded (turboquant.ptx missing/stale).");
        nint sr = src, ce = centroids, sg = signs, co = codes, no = norms;
        int hd = headDim, nkv = numKvHeads, mb = mseBits, cu = codeUintsPerVec, lc = levelCount, sp = startPos;
        float isd = invSqrtD; int nf = (int)normFormat;
        void** args = stackalloc void*[] { &sr, &ce, &sg, &co, &no, &hd, &nkv, &mb, &cu, &lc, &sp, &isd, &nf };
        CudaDriverApi.cuLaunchKernel(_turboquantEncodeF16Func,
                (uint)(seqLen * numKvHeads), 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Whether the TurboQuant Q/O rotation kernels (and their <c>_dyn</c> twins) are loaded.</summary>
    public bool TqRotateAvailable => _tqRotateQF16Func != 0 && _tqRotateQF16DynFunc != 0
                                     && _tqRotateOF32Func != 0 && _tqRotateOF32DynFunc != 0;

    private static void CheckTqRotate(int numHeads, int headDim)
    {
        if (numHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (headDim <= 0 || (headDim & (headDim - 1)) != 0 || headDim > 256)
            throw new ArgumentException($"headDim must be a power of two <= 256; got {headDim}.", nameof(headDim));
    }

    /// <summary>
    /// Rotates the FP16 query <c>[rows, numHeads, headDim]</c> into K code space in place: <c>q~ = H(S_k * q)/sqrt(d)</c>.
    /// One block per (row, head). <paramref name="signsK"/> is the device F32 K-side +/-1 sign vector (<c>headDim</c> floats).
    /// </summary>
    public unsafe void LaunchTqRotateQ(nint qF16, int rows, int numHeads, int headDim, nint signsK, nint stream)
    {
        if (_tqRotateQF16Func == 0)
            throw new InvalidOperationException("tq_rotate_q_f16 not loaded (turboquant_rotate.ptx missing/stale).");
        CheckTqRotate(numHeads, headDim);
        if (rows <= 0) return;
        nint q = qF16, sg = signsK; int r = rows, nh = numHeads, hd = headDim;
        float isd = 1.0f / MathF.Sqrt(headDim);
        void** args = stackalloc void*[] { &q, &sg, &r, &nh, &hd, &isd };
        CudaDriverApi.cuLaunchKernel(_tqRotateQF16Func,
                (uint)(rows * numHeads), 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// CUDA-graph-capture-safe twin of <see cref="LaunchTqRotateQ"/>: the live row count is read from the device int at
    /// <paramref name="rowsPtr"/>; the grid covers <paramref name="maxRows"/> (the capture-time maximum) and surplus blocks exit.
    /// <para>The live count is effectively clamped to <paramref name="maxRows"/>: the grid cannot grow, so a device-side count above it
    /// leaves the rows past <paramref name="maxRows"/> unrotated, silently. The caller must pass a <paramref name="maxRows"/> at least as
    /// large as any live count it will ever store.</para>
    /// </summary>
    public unsafe void LaunchTqRotateQDyn(nint qF16, nint rowsPtr, int maxRows, int numHeads, int headDim, nint signsK, nint stream)
    {
        if (_tqRotateQF16DynFunc == 0)
            throw new InvalidOperationException("tq_rotate_q_f16_dyn not loaded (turboquant_rotate.ptx missing/stale).");
        CheckTqRotate(numHeads, headDim);
        if (maxRows <= 0) return;
        nint q = qF16, sg = signsK, rp = rowsPtr; int nh = numHeads, hd = headDim;
        float isd = 1.0f / MathF.Sqrt(headDim);
        void** args = stackalloc void*[] { &q, &sg, &rp, &nh, &hd, &isd };
        CudaDriverApi.cuLaunchKernel(_tqRotateQF16DynFunc,
                (uint)(maxRows * numHeads), 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Rotates the F32 code-space attention output <c>[rows, numHeads, headDim]</c> back in place: <c>o = S_v * H(a~)/sqrt(d)</c>.
    /// One block per (row, head). <paramref name="signsV"/> is the device F32 V-side +/-1 sign vector.
    /// </summary>
    public unsafe void LaunchTqRotateO(nint oF32, int rows, int numHeads, int headDim, nint signsV, nint stream)
    {
        if (_tqRotateOF32Func == 0)
            throw new InvalidOperationException("tq_rotate_o_f32 not loaded (turboquant_rotate.ptx missing/stale).");
        CheckTqRotate(numHeads, headDim);
        if (rows <= 0) return;
        nint o = oF32, sg = signsV; int r = rows, nh = numHeads, hd = headDim;
        float isd = 1.0f / MathF.Sqrt(headDim);
        void** args = stackalloc void*[] { &o, &sg, &r, &nh, &hd, &isd };
        CudaDriverApi.cuLaunchKernel(_tqRotateOF32Func,
                (uint)(rows * numHeads), 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Whether the F32 query rotation (<c>tq_rotate_q_f32</c>, #2299) is loaded.</summary>
    public bool TqRotateQF32Available => _tqRotateQF32Func != 0;

    /// <summary>
    /// Rotates the F32 query <c>[rows, numHeads, headDim]</c> into K code space in place: <c>q~ = H(S_k * q)/sqrt(d)</c> (#2299). The Qwen4Exp host keeps its
    /// query in F32 after QK-norm and RoPE, so this is <see cref="LaunchTqRotateQ"/> without the F16 round trip. One block per (row, head).
    /// <paramref name="signsK"/> is the device F32 K-side +/-1 sign vector (<c>headDim</c> floats).
    /// </summary>
    public unsafe void LaunchTqRotateQF32(nint qF32, int rows, int numHeads, int headDim, nint signsK, nint stream)
    {
        if (_tqRotateQF32Func == 0)
            throw new InvalidOperationException("tq_rotate_q_f32 not loaded (turboquant_rotate.ptx missing/stale).");
        CheckTqRotate(numHeads, headDim);
        if (rows <= 0) return;
        nint q = qF32, sg = signsK; int r = rows, nh = numHeads, hd = headDim;
        float isd = 1.0f / MathF.Sqrt(headDim);
        void** args = stackalloc void*[] { &q, &sg, &r, &nh, &hd, &isd };
        CudaDriverApi.cuLaunchKernel(_tqRotateQF32Func,
                (uint)(rows * numHeads), 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Whether the F16 output rotation (<c>tq_rotate_o_f16</c>, #1892 Task 6) is loaded.</summary>
    public bool TqRotateOF16Available => _tqRotateOF16Func != 0;

    /// <summary>
    /// Rotates the F16 code-space attention output <c>[rows, numHeads, headDim]</c> back in place: <c>o = S_v * H(a~)/sqrt(d)</c>,
    /// with the WHT in F32 shared memory and one F16 store (the dense attention arms write F16; no F32 copy is stored).
    /// <paramref name="signsV"/> is the device F32 V-side +/-1 sign vector.
    /// </summary>
    public unsafe void LaunchTqRotateOF16(nint oF16, int rows, int numHeads, int headDim, nint signsV, nint stream)
    {
        if (_tqRotateOF16Func == 0)
            throw new InvalidOperationException("tq_rotate_o_f16 not loaded (turboquant_rotate.ptx missing/stale).");
        CheckTqRotate(numHeads, headDim);
        if (rows <= 0) return;
        nint o = oF16, sg = signsV; int r = rows, nh = numHeads, hd = headDim;
        float isd = 1.0f / MathF.Sqrt(headDim);
        void** args = stackalloc void*[] { &o, &sg, &r, &nh, &hd, &isd };
        CudaDriverApi.cuLaunchKernel(_tqRotateOF16Func,
                (uint)(rows * numHeads), 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// CUDA-graph-capture-safe twin of <see cref="LaunchTqRotateO"/> (row count read from a device pointer). As for
    /// <see cref="LaunchTqRotateQDyn"/>, a live count above <paramref name="maxRows"/> is clamped to it, leaving later rows unrotated.
    /// </summary>
    public unsafe void LaunchTqRotateODyn(nint oF32, nint rowsPtr, int maxRows, int numHeads, int headDim, nint signsV, nint stream)
    {
        if (_tqRotateOF32DynFunc == 0)
            throw new InvalidOperationException("tq_rotate_o_f32_dyn not loaded (turboquant_rotate.ptx missing/stale).");
        CheckTqRotate(numHeads, headDim);
        if (maxRows <= 0) return;
        nint o = oF32, sg = signsV, rp = rowsPtr; int nh = numHeads, hd = headDim;
        float isd = 1.0f / MathF.Sqrt(headDim);
        void** args = stackalloc void*[] { &o, &sg, &rp, &nh, &hd, &isd };
        CudaDriverApi.cuLaunchKernel(_tqRotateOF32DynFunc,
                (uint)(maxRows * numHeads), 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Dequantizes a quantized weight/KV blob to a contiguous fp32 buffer on device.</summary>
    public void LaunchDequantToF32(nint src, QuantizationType srcDtype,
                                     nint dst, int totalElements, nint stream)
    {
        nint srcArg = src, dstArg = dst;

        switch (srcDtype)
        {
            case QuantizationType.F32:
                // (long) widening is load-bearing: `totalElements * 4` overflows int at
                // totalElements > 2^29 (a 2 GiB F32 tensor — reachable for a large
                // embedding / LM head inside a 12–16 GB budget).
                CudaDriverApi.cuMemcpyDtoD_v2(dst, src, (nuint)((long)totalElements * sizeof(float))).ThrowOnError();
                return;

            case QuantizationType.F16:
                LaunchConvertF16ToF32(src, dst, totalElements, stream);
                return;

            case QuantizationType.BF16:
            {
                if (_dequantBF16F32Func == 0)
                    break;
                int teArg = totalElements;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &teArg};
                uint gridDim = (uint)Math.Min((totalElements + (int)BlockSize - 1) / (int)BlockSize,
                    MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantBF16F32Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.NVFP4:
            {
                if (_dequantNVFP4F32Func == 0)
                    break;
                int totalBlocks = totalElements / QuantFormat.Nvfp4GroupSize;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                // Each 256-thread CUDA block covers 4 NVFP4 blocks (64 elements each).
                uint gridDim = (uint)Math.Min((totalBlocks + 3) / 4, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantNVFP4F32Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.MXFP4:
            {
                if (_dequantMXFP4F32Func == 0)
                    break;
                int totalBlocks = totalElements / 32;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                uint gridDim = (uint)Math.Min((totalBlocks + 7) / 8, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantMXFP4F32Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.IQ3_XXS:
            case QuantizationType.IQ3_S:
            case QuantizationType.IQ1_S:
            {
                nint f32Func = srcDtype switch
                {
                    QuantizationType.IQ3_XXS => _dequantIQ3_XXSF32Func,
                    QuantizationType.IQ3_S => _dequantIQ3_SF32Func,
                    _ => _dequantIQ1_SF32Func
                };
                if (f32Func == 0)
                    break;
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(f32Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.IQ4_NL:
            {
                if (_dequantIQ4_NLF32Func == 0)
                    break;
                int totalBlocks = totalElements / 32;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                // 8 IQ4_NL blocks (256 elements) per CTA — matches the kernel's
                // thread grouping fixed in issue #265.
                uint gridDim = (uint)Math.Min((totalBlocks + 7) / 8, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantIQ4_NLF32Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.IQ4_XS:
            {
                if (_dequantIQ4_XSF32Func == 0)
                    break;
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantIQ4_XSF32Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.IQ2_XXS:
            case QuantizationType.IQ2_XS:
            case QuantizationType.IQ2_S:
            {
                // All three IQ2 dequant F32 kernels share the same launch shape (one
                // thread per element within a 256-element super-block). Resolve the
                // function by quant type and fall through to break (-> NotSupported)
                // when the PTX hasn't shipped the symbol.
                nint func = srcDtype switch
                {
                    QuantizationType.IQ2_XXS => _dequantIQ2_XXSF32Func,
                    QuantizationType.IQ2_XS => _dequantIQ2_XSF32Func,
                    QuantizationType.IQ2_S => _dequantIQ2_SF32Func,
                    _ => 0
                };
                if (func == 0)
                    break;
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q5_K:
            {
                if (_dequantQ5_KF32Func == 0)
                    break;
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ5_KF32Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q6_K:
            {
                if (_dequantQ6_KF32Func == 0)
                    break;
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ6_KF32Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }
        }

        throw new NotSupportedException($"GPU FP32 dequantization not supported directly for {srcDtype}.");
    }

    /// <summary>Dequantize a weight matrix to FP16 on the GPU.</summary>
    /// <param name="src">Device pointer to quantized weight data.</param>
    /// <param name="srcDtype">Source quantization type.</param>
    /// <param name="dst">Device pointer to FP16 output buffer.</param>
    /// <param name="totalElements">Total number of output elements.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchDequantToF16(nint src, QuantizationType srcDtype,
                                     nint dst, int totalElements, nint stream)
    {
        nint srcArg = src, dstArg = dst;

        switch (srcDtype)
        {
            case QuantizationType.F16:
                // Already FP16, just copy.
                // (long) widening is load-bearing: `totalElements * 2` overflows int at
                // totalElements > 2^30 (a 2 GiB F16 tensor).
                CudaDriverApi.cuMemcpyDtoD_v2(dst, src, (nuint)((long)totalElements * 2)).ThrowOnError();
                return;

            case QuantizationType.F32:
                // FP32 → FP16 conversion
                LaunchConvertF32ToF16(src, dst, totalElements, stream);
                return;

            case QuantizationType.Q8_0:
            {
                int totalBlocks = totalElements / 32;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                // Grid-stride loop: cap grid at MaxDequantGridSize CUDA blocks.
                // Each CUDA block has 8 warps, so natural 1:1 mapping is ceil(totalBlocks/8).
                uint gridDim = (uint)Math.Min((totalBlocks + 7) / 8, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ8_0Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q2_0:
            {
                // #2074: upstream ggml Q2_0, 64 elements per block, 4 blocks per 256-thread CUDA block.
                int totalBlocks = totalElements / 64;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                uint gridDim = (uint)Math.Max(1, Math.Min((totalBlocks + 3) / 4, MaxDequantGridSize));
                CudaDriverApi.cuLaunchKernel(_dequantQ2_0Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q4_0:
            {
                int totalBlocks = totalElements / 32;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                uint gridDim = (uint)Math.Min((totalBlocks + 7) / 8, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ4_0Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q5_0:
            {
                int totalBlocks = totalElements / 32;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                uint gridDim = (uint)Math.Min((totalBlocks + 7) / 8, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ5_0Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q4_1:
            {
                if (_dequantQ4_1Func == 0)
                    throw new InvalidOperationException(
                        "Q4_1 dequant kernel not in dequant.ptx — rebuild PTX from native/kernels/dequant.cu.");
                int totalBlocks = totalElements / 32;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                uint gridDim = (uint)Math.Min((totalBlocks + 7) / 8, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ4_1Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q5_1:
            {
                if (_dequantQ5_1Func == 0)
                    throw new InvalidOperationException(
                        "Q5_1 dequant kernel not in dequant.ptx — rebuild PTX from native/kernels/dequant.cu.");
                int totalBlocks = totalElements / 32;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                uint gridDim = (uint)Math.Min((totalBlocks + 7) / 8, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ5_1Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q2_K:
            {
                if (_dequantQ2_KFunc == 0)
                    throw new InvalidOperationException(
                        "Q2_K dequant kernel not present in dequant.ptx — rebuild PTX from " +
                        "native/kernels/dequant.cu.");
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ2_KFunc,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.IQ4_NL:
            {
                if (_dequantIQ4_NLFunc == 0)
                    throw new InvalidOperationException(
                        "IQ4_NL dequant kernel not present in dequant_iquants.ptx - rebuild PTX from " +
                        "native/kernels/dequant_iquants.cu.");
                int totalBlocks = totalElements / 32;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                // Issue #265: kernel now groups 8 IQ4_NL blocks (256 elements) per
                // CTA so all 256 threads participate (was 32/256, 1/8 occupancy).
                // Grid dim must match that grouping, same formula already used by
                // LaunchDequantToF32's IQ4_NL case below.
                uint gridDim = (uint)Math.Min((totalBlocks + 7) / 8, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantIQ4_NLFunc,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.IQ4_XS:
            {
                if (_dequantIQ4_XSFunc == 0)
                    throw new InvalidOperationException(
                        "IQ4_XS dequant kernel not present in dequant_iquants.ptx - rebuild PTX from " +
                        "native/kernels/dequant_iquants.cu.");
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantIQ4_XSFunc,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.IQ2_XXS:
            case QuantizationType.IQ2_XS:
            case QuantizationType.IQ2_S:
            {
                // All three IQ2 dequant F16 kernels follow IQ4_XS's super-block shape
                // (one thread per element within a 256-element block). IQ2_S doubles
                // as the on-disk format for IQ2_M file-type GGUFs (e.g. Qwen3.6-A3B-IQ2_M).
                nint func = srcDtype switch
                {
                    QuantizationType.IQ2_XXS => _dequantIQ2_XXSFunc,
                    QuantizationType.IQ2_XS => _dequantIQ2_XSFunc,
                    QuantizationType.IQ2_S => _dequantIQ2_SFunc,
                    _ => 0
                };
                if (func == 0)
                    throw new InvalidOperationException(
                        $"{srcDtype} dequant kernel not present in iq2.ptx — rebuild PTX from " +
                        "native/kernels/iq2.cu.");
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.BF16:
            {
                // BF16 is the high 16 bits of an F32; widening is a bit-shift,
                // so this is elementwise rather than block-structured.
                if (_dequantBF16Func == 0)
                    throw new InvalidOperationException(
                        "BF16 dequant kernel not present in dequant_bf16_mxfp4.ptx — rebuild PTX from " +
                        "native/kernels/dequant_bf16_mxfp4.cu.");
                int teArg = totalElements;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &teArg};
                uint gridDim = (uint)Math.Min((totalElements + (int)BlockSize - 1) / (int)BlockSize,
                    MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantBF16Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.NVFP4:
            {
                if (_dequantNVFP4Func == 0)
                    throw new InvalidOperationException(
                        "NVFP4 dequant kernel not present — rebuild nvfp4.ptx from native/kernels/nvfp4.cu (#1038).");
                int totalBlocks = totalElements / QuantFormat.Nvfp4GroupSize;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                uint gridDim = (uint)Math.Min((totalBlocks + 3) / 4, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantNVFP4Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.MXFP4:
            {
                if (_dequantMXFP4Func == 0)
                    throw new InvalidOperationException(
                        "MXFP4 dequant kernel not present in dequant_bf16_mxfp4.ptx — rebuild PTX from " +
                        "native/kernels/dequant_bf16_mxfp4.cu.");
                int totalBlocks = totalElements / 32;
                int tbArg = totalBlocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tbArg};
                // Each 256-thread CUDA block covers 8 MXFP4 blocks (32 elements each).
                uint gridDim = (uint)Math.Min((totalBlocks + 7) / 8, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantMXFP4Func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.IQ3_XXS:
            case QuantizationType.IQ3_S:
            case QuantizationType.IQ1_S:
            {
                // Super-block shaped like the IQ2/IQ4_XS kernels: one thread per
                // element within a 256-element super-block, one CUDA block per
                // super-block, grid-strided.
                (nint func, string ptx) = srcDtype switch
                {
                    QuantizationType.IQ3_XXS => (_dequantIQ3_XXSFunc, "dequant_iq3"),
                    QuantizationType.IQ3_S => (_dequantIQ3_SFunc, "dequant_iq3"),
                    _ => (_dequantIQ1_SFunc, "dequant_iq1")
                };
                if (func == 0)
                    throw new InvalidOperationException(
                        $"{srcDtype} dequant kernel not present in {ptx}.ptx — rebuild PTX from " +
                        $"native/kernels/{ptx}.cu.");
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(func,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q3_K:
            {
                if (_dequantQ3_KFunc == 0)
                    throw new InvalidOperationException(
                        "Q3_K dequant kernel not present in dequant.ptx — rebuild PTX from " +
                        "native/kernels/dequant.cu (Round 12+ adds Q3_K support).");
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ3_KFunc,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q4_K:
            {
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                // Grid-stride loop: 1 CUDA block per superblock naturally, capped at MaxDequantGridSize
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ4_KFunc,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q5_K:
            {
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ5_KFunc,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            case QuantizationType.Q6_K:
            {
                int totalSuperblocks = totalElements / 256;
                int tsbArg = totalSuperblocks;
                void** args = stackalloc void*[] {&srcArg, &dstArg, &tsbArg};
                uint gridDim = (uint)Math.Min(totalSuperblocks, MaxDequantGridSize);
                CudaDriverApi.cuLaunchKernel(_dequantQ6_KFunc,
                        gridDim, 1, 1, BlockSize, 1, 1,
                        0, stream, (nint)args, 0).ThrowOnError();
                return;
            }

            default:
                throw new NotSupportedException($"GPU dequantization not supported for {srcDtype}.");
        }
    }

    /// <summary>
    /// Quantizes a single row of FP16 KV data to Q8_0 or Q4_0 on the GPU.
    /// Used for KV-cache quantize-on-evict.
    /// </summary>
    /// <param name="src">Device pointer to FP16 input [elementCount].</param>
    /// <param name="dst">Device pointer to quantized output buffer.</param>
    /// <param name="elementCount">Number of elements to quantize (must be multiple of 32).</param>
    /// <param name="dtype">Target quantization type.</param>
    /// <param name="stream">CUDA stream.</param>
    public unsafe void LaunchQuantKv(nint src, nint dst, int elementCount,
                                      Core.Configuration.KvCacheDType dtype, nint stream)
    {
        if (_quantKvModule == null)
            throw new InvalidOperationException(
                "KV-cache quantization kernels not available. Compile native/kernels/quant_kv.cu to PTX.");

        int totalBlocks = elementCount / 32;
        nint srcArg = src, dstArg = dst;
        int tbArg = totalBlocks;
        void** args = stackalloc void*[] { &srcArg, &dstArg, &tbArg };
        uint gridDim = (uint)((totalBlocks + BlockSize - 1) / BlockSize);

        nint func = dtype switch
        {
            Core.Configuration.KvCacheDType.Q8_0 => _quantKvQ8_0Func,
            Core.Configuration.KvCacheDType.Q4_0 => _quantKvQ4_0Func,
            _ => throw new NotSupportedException($"KV quantization not supported for {dtype}")
        };

        CudaDriverApi.cuLaunchKernel(func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Predicated FP16 → Q8_0 / Q4_0 KV-row quantizer for the CUDA Graphs
    /// decode path. Source row is selected from <paramref name="windowBase"/>
    /// (FP16 ring buffer) and destination row in <paramref name="quantBase"/>
    /// (per-layer Q-cache) using the absolute decode position read from
    /// <paramref name="posPtr"/>. Until the FP16 window fills (i.e.
    /// <c>pos &lt; windowSize</c>) the kernel returns immediately, so it is
    /// safe to launch on every decode step. One CUDA block of <c>kvStride/32</c>
    /// threads quantizes a single row.
    /// </summary>
    public void LaunchQuantKvDyn(nint windowBase, nint quantBase, int kvStride, int windowSize,
                                   KvCacheDType dtype, nint posPtr, nint stream)
    {
        if (_quantKvModule == null)
            throw new InvalidOperationException(
                "KV-cache quantization kernels not available. Compile native/kernels/quant_kv.cu to PTX.");

        nint wArg = windowBase, qArg = quantBase, posArg = posPtr;
        int kvArg = kvStride, wsArg = windowSize;
        void** args = stackalloc void*[] { &wArg, &qArg, &kvArg, &wsArg, &posArg };

        int totalBlocksPerRow = kvStride / 32;
        // Single CUDA block per row covers up to 256 quant blocks (kvStride ≤ 8192) at
        // 256 threads/block — typical models stay well under that.
        uint gridDim = (uint)((totalBlocksPerRow + BlockSize - 1) / BlockSize);
        if (gridDim == 0) gridDim = 1;

        nint func = dtype switch
        {
            KvCacheDType.Q8_0 => _quantKvQ8_0DynFunc,
            KvCacheDType.Q4_0 => _quantKvQ4_0DynFunc,
            _ => throw new NotSupportedException($"Dynamic KV quantization not supported for {dtype}.")
        };

        CudaDriverApi.cuLaunchKernel(func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Multi-head Latent Attention (MLA) Phase A naive forward — F32 throughout.
    /// One CUDA block per (query_token, head) pair. Computes the equivalent of
    /// <c>MlaAttention.Execute</c>'s attention loop:
    /// <c>scores = Q_nope · K_nope_per_head + Q_pe · K_pe_shared, scaled by softmax_scale,
    /// causal-masked, softmaxed, then weighted sum over per-head V (which has its own
    /// vHead dim — typically 128 vs the 192-wide attention score dim).</c>
    /// </summary>
    /// <param name="q">F32 [seqQ, numHeads, qkNopeHeadDim + qkRopeHeadDim] (per-head Q with split dims).</param>
    /// <param name="kNope">F32 [seqKv, numHeads, qkNopeHeadDim] (per-head K_nope cache slice).</param>
    /// <param name="kPe">F32 [seqKv, qkRopeHeadDim] (MQA-shared K_pe cache slice, RoPE-applied).</param>
    /// <param name="v">F32 [seqKv, numHeads, vHeadDim] (per-head V cache slice).</param>
    /// <param name="output">F32 [seqQ, numHeads, vHeadDim] (per-head attention output).</param>
    /// <param name="seqQ">Number of query tokens this call produces output for.</param>
    /// <param name="seqKv">Total cached length the queries attend over (= cachedLength + seqQ in autoregression).</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="qkNopeHeadDim">Per-head non-rope Q·K dim.</param>
    /// <param name="qkRopeHeadDim">Per-head rope Q·K dim (must be even).</param>
    /// <param name="vHeadDim">Per-head V dim (may differ from qkHeadDim).</param>
    /// <param name="positionOffset">Absolute position of query token 0 (for the causal mask).</param>
    /// <param name="softmaxScale">Combined softmax scale: <c>(1 / sqrt(qk_head_dim)) * yarn_mscale²</c>.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchAttentionMla(
        nint q, nint kNope, nint kPe, nint v, nint output,
        int seqQ, int seqKv,
        int numHeads, int qkNopeHeadDim, int qkRopeHeadDim, int vHeadDim,
        int positionOffset, float softmaxScale, nint stream)
    {
        if (_attentionMlaF32Func == 0)
            throw new InvalidOperationException(
                "MLA attention kernel not available. Compile native/kernels/attention_mla.cu to PTX.");

        nint qArg = q, kNopeArg = kNope, kPeArg = kPe, vArg = v, outArg = output;
        int sqArg = seqQ, skvArg = seqKv;
        int nhArg = numHeads;
        int nopeArg = qkNopeHeadDim, ropeArg = qkRopeHeadDim, vhArg = vHeadDim;
        int poArg = positionOffset;
        float scaleArg = softmaxScale;

        void** args = stackalloc void*[] {
            &qArg, &kNopeArg, &kPeArg, &vArg, &outArg,
            &sqArg, &skvArg,
            &nhArg, &nopeArg, &ropeArg, &vhArg,
            &poArg, &scaleArg
        };

        int numBlocks = seqQ * numHeads;
        // Shared memory layout: q_nope[qkNope] + q_pe[qkRope] + score_tile[128] + out_accum[vHead] + warp_scratch[32]
        const int TileKv = 128;
        uint sharedBytes = (uint)((qkNopeHeadDim + qkRopeHeadDim + TileKv + vHeadDim + 32) * sizeof(float));
        // Block size is 128 (matches __launch_bounds__ in attention_mla.cu).
        const uint MlaBlockSize = 128;

        CudaDriverApi.cuLaunchKernel(_attentionMlaF32Func,
                (uint)numBlocks, 1, 1, MlaBlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Per-head split of the kv_b expansion for MLA Phase A. Reads packed
    /// <c>[seqLen, numHeads * (qkNope + vHead)]</c> F32 and writes per-head
    /// K_nope <c>[seqLen, numHeads * qkNope]</c> + per-head V
    /// <c>[seqLen, numHeads * vHead]</c>. One CUDA block per (token, head).
    /// </summary>
    public void LaunchMlaSplitKvB(
        nint kvBExpanded, nint kNopeDst, nint vDst,
        int seqLen, int numHeads, int qkNopeHeadDim, int vHeadDim, nint stream)
    {
        if (_mlaSplitKvBF32Func == 0)
            throw new InvalidOperationException(
                "MLA helper kernels not available. Compile native/kernels/mla_helpers.cu to PTX.");

        nint srcArg = kvBExpanded, kArg = kNopeDst, vArg = vDst;
        int slArg = seqLen, nhArg = numHeads, nopeArg = qkNopeHeadDim, vhArg = vHeadDim;
        void** args = stackalloc void*[] {
            &srcArg, &kArg, &vArg,
            &slArg, &nhArg, &nopeArg, &vhArg
        };
        uint blocks = (uint)(seqLen * numHeads);
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_mlaSplitKvBF32Func,
                blocks, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// In-place RoPE on the rope sub-dim of Q (per head). Norm-pair convention.
    /// One CUDA block per (token, head).
    /// </summary>
    public void LaunchMlaRopeQpe(
        nint q, nint cosTab, nint sinTab,
        int seqLen, int numHeads, int qkNopeHeadDim, int qkRopeHeadDim,
        int positionOffset, nint stream)
    {
        if (_mlaRopeQpeF32Func == 0)
            throw new InvalidOperationException("MLA helper kernels not available.");

        nint qArg = q, cosArg = cosTab, sinArg = sinTab;
        int slArg = seqLen, nhArg = numHeads;
        int nopeArg = qkNopeHeadDim, ropeArg = qkRopeHeadDim;
        int poArg = positionOffset;
        void** args = stackalloc void*[] {
            &qArg, &cosArg, &sinArg,
            &slArg, &nhArg, &nopeArg, &ropeArg, &poArg
        };
        uint blocks = (uint)(seqLen * numHeads);
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_mlaRopeQpeF32Func,
                blocks, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// In-place RoPE on the MQA-shared K_pe (one rope vector per token, no head dim).
    /// One CUDA block per token.
    /// </summary>
    public void LaunchMlaRopeKpe(
        nint kPe, nint cosTab, nint sinTab,
        int seqLen, int qkRopeHeadDim, int positionOffset, nint stream)
    {
        if (_mlaRopeKpeF32Func == 0)
            throw new InvalidOperationException("MLA helper kernels not available.");

        nint kArg = kPe, cosArg = cosTab, sinArg = sinTab;
        int slArg = seqLen, ropeArg = qkRopeHeadDim, poArg = positionOffset;
        void** args = stackalloc void*[] {
            &kArg, &cosArg, &sinArg,
            &slArg, &ropeArg, &poArg
        };
        uint blocks = (uint)seqLen;
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_mlaRopeKpeF32Func,
                blocks, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// F32 RMSNorm with explicit (numRows, dim) layout. One CUDA block per row.
    /// Used by MLA's q_a_layernorm and kv_a_layernorm.
    /// </summary>
    public void LaunchMlaRmsNormF32(
        nint input, nint weight, nint output,
        int numRows, int dim, float epsilon, nint stream)
    {
        if (_mlaRmsNormF32Func == 0)
            throw new InvalidOperationException("MLA helper kernels not available.");

        nint inArg = input, wArg = weight, outArg = output;
        int dimArg = dim;
        float epsArg = epsilon;
        void** args = stackalloc void*[] {
            &inArg, &wArg, &outArg, &dimArg, &epsArg
        };
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_mlaRmsNormF32Func,
                (uint)numRows, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    // ── MoE launchers ────────────────────────────────────────────────────

    /// <summary>
    /// Additive router-bias add (issue #246): <c>logits[t, e] += bias[e]</c> for every
    /// token. Must be called BEFORE <see cref="LaunchMoeSoftmaxTopk"/> — mirrors
    /// <c>MoeSwiGluMlp.Route</c>'s CPU ordering (bias added to raw logits, then
    /// softmax, then top-k). Used by identity-MoTE / Qwen3 aux-loss-free routing.
    /// </summary>
    public void LaunchMoeGateBiasAddF32(nint logits, nint bias, int seqLen, int numExperts, nint stream)
    {
        if (_moeGateBiasAddF32Func == 0)
            throw new InvalidOperationException("MoE gate-bias-add kernel not available.");

        nint logitsArg = logits, biasArg = bias;
        int slArg = seqLen, neArg = numExperts;
        void** args = stackalloc void*[] {&logitsArg, &biasArg, &slArg, &neArg};
        uint gridDim = (uint)((seqLen * numExperts + BlockSize - 1) / BlockSize);
        CudaDriverApi.cuLaunchKernel(_moeGateBiasAddF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// gpt-oss clamped SwiGLU activation (issue #348): <c>out = x/(1+exp(-alpha*x)) * (y+1)</c>
    /// where <c>x=min(gate,limit)</c>, <c>y=clamp(up,-limit,limit)</c>. Safe to call with
    /// <paramref name="output"/> aliasing <paramref name="gate"/>.
    /// </summary>
    public void LaunchSwiGLUOaiF32(nint gate, nint up, nint output, int n, int seqLen,
        float alpha, float limit, nint stream)
    {
        if (_swigluOaiF32Func == 0)
            throw new InvalidOperationException(
                "swiglu_oai_f32 kernel not available. Recompile native/kernels/moe_ffn.cu to PTX.");

        nint gateArg = gate, upArg = up, outArg = output;
        int nArg = n, slArg = seqLen;
        float alphaArg = alpha, limitArg = limit;
        void** args = stackalloc void*[] {&gateArg, &upArg, &outArg, &nArg, &slArg, &alphaArg, &limitArg};
        uint total = (uint)(n * seqLen);
        uint gridDim = (total + BlockSize - 1) / BlockSize;
        CudaDriverApi.cuLaunchKernel(_swigluOaiF32Func,
                gridDim, 1, 1, BlockSize, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Per-token softmax + top-k selection for MoE routing. Reads
    /// <c>logits[seqLen, numExperts]</c>; writes <c>topkIdx[seqLen, topK]</c>
    /// (int32) and <c>topkWeight[seqLen, topK]</c> (F32, raw softmax probabilities
    /// — caller invokes <see cref="LaunchMoeRenormTopk"/> separately when
    /// <c>norm_topk_prob</c> is true).
    /// </summary>
    public void LaunchMoeSoftmaxTopk(
        nint logits, nint topkIdx, nint topkWeight,
        int seqLen, int numExperts, int topK, nint stream)
    {
        if (_moeSoftmaxTopkF32Func == 0)
            throw new InvalidOperationException(
                "MoE kernels not available. Compile native/kernels/moe_ffn.cu to PTX.");
        if (topK > 64)
            throw new ArgumentOutOfRangeException(nameof(topK),
                "topK > 64 is not supported by the GPU MoE kernel (kernel-side fixed-size scratch).");

        nint logitsArg = logits, idxArg = topkIdx, wArg = topkWeight;
        int slArg = seqLen, neArg = numExperts, kArg = topK;
        void** args = stackalloc void*[] {
            &logitsArg, &idxArg, &wArg,
            &slArg, &neArg, &kArg
        };
        // Shared memory: numExperts floats (softmax probs) + 4 floats (warp scratch).
        uint sharedBytes = (uint)((numExperts + 4) * sizeof(float));
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_moeSoftmaxTopkF32Func,
                (uint)seqLen, 1, 1, block, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Divides each row of <paramref name="x"/> whose max|x| exceeds 1024 by a power of two in place and writes the factor
    /// to undo it (1 for untouched rows) to <paramref name="factors"/>: the F16-safe MoE down input of the CPU
    /// (<c>MoeSwiGluMlp.RescaleDownInputForF16Sums</c>, #1158) for Q8_1 paths with F16 block sums. Undo with
    /// <see cref="LaunchMoeScaleRows"/> on the projected rows.
    /// </summary>
    /// <param name="x">F32 rows <c>[rows, n]</c>, rescaled in place.</param>
    /// <param name="factors">F32 <c>[rows]</c> output factors.</param>
    /// <param name="rows">Row count.</param>
    /// <param name="n">Row length.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchMoePow2RescaleRows(nint x, nint factors, int rows, int n, nint stream)
        => LaunchRowKernel(_moePow2RescaleRowsF32Func, "moe_pow2_rescale_rows_f32", x, factors, rows, n, stream);

    /// <summary>Multiplies each row of <paramref name="y"/> by <paramref name="factors"/>[row] (skips rows whose factor is 1).</summary>
    /// <param name="y">F32 rows <c>[rows, n]</c>, scaled in place.</param>
    /// <param name="factors">F32 <c>[rows]</c> factors from <see cref="LaunchMoePow2RescaleRows"/>.</param>
    /// <param name="rows">Row count.</param>
    /// <param name="n">Row length.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchMoeScaleRows(nint y, nint factors, int rows, int n, nint stream)
        => LaunchRowKernel(_moeScaleRowsF32Func, "moe_scale_rows_f32", y, factors, rows, n, stream);

    private void LaunchRowKernel(nint func, string name, nint a0, nint a1, int rows, int n, nint stream)
    {
        if (func == 0)
            throw new InvalidOperationException($"{name} not available. Recompile native/kernels/moe_ffn.cu to PTX.");
        if (rows <= 0) return;
        nint p0 = a0, p1 = a1;
        int nArg = n;
        void** args = stackalloc void*[] { &p0, &p1, &nArg };
        CudaDriverApi.cuLaunchKernel(func, (uint)rows, 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when the sigmoid top-k router kernel is loaded (moe_ffn.cu, #1172).</summary>
    public bool HasMoeSigmoidTopk => _moeSigmoidTopkF32Func != 0;

    /// <summary>
    /// Per-token sigmoid + top-k selection for MoE routing (Flint; llama.cpp SIGMOID gating, no selection bias):
    /// <paramref name="topkWeight"/> holds the chosen sigmoid probabilities, renormalised (sum clamped at 6.1035e-5,
    /// as the CPU <c>MoeSwiGluMlp.Route</c>) when <paramref name="normalize"/> is set.
    /// </summary>
    /// <param name="logits">Router logits <c>[seqLen, numExperts]</c> (F32).</param>
    /// <param name="topkIdx">Output expert ids <c>[seqLen, topK]</c> (int32).</param>
    /// <param name="topkWeight">Output gating weights <c>[seqLen, topK]</c> (F32).</param>
    /// <param name="seqLen">Tokens.</param>
    /// <param name="numExperts">Routed experts.</param>
    /// <param name="topK">Experts per token (at most 64).</param>
    /// <param name="normalize">Renormalise the chosen weights to sum to 1.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchMoeSigmoidTopk(nint logits, nint topkIdx, nint topkWeight,
        int seqLen, int numExperts, int topK, bool normalize, nint stream)
    {
        if (_moeSigmoidTopkF32Func == 0)
            throw new InvalidOperationException(
                "moe_sigmoid_topk_f32 not available. Recompile native/kernels/moe_ffn.cu to PTX.");
        if (topK > 64)
            throw new ArgumentOutOfRangeException(nameof(topK), "topK > 64 is not supported by the GPU MoE kernel.");
        nint logitsArg = logits, idxArg = topkIdx, wArg = topkWeight;
        int slArg = seqLen, neArg = numExperts, kArg = topK, normArg = normalize ? 1 : 0;
        void** args = stackalloc void*[] { &logitsArg, &idxArg, &wArg, &slArg, &neArg, &kArg, &normArg };
        CudaDriverApi.cuLaunchKernel(_moeSigmoidTopkF32Func,
                (uint)seqLen, 1, 1, 128, 1, 1,
                (uint)(numExperts * sizeof(float)), stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Per-token in-place renormalisation of top-k weights to sum to 1.0
    /// (Mixtral / Qwen3-MoE convention; skip for Qwen1.5-MoE).
    /// </summary>
    public void LaunchMoeRenormTopk(nint topkWeight, int seqLen, int topK, nint stream)
    {
        if (_moeRenormTopkF32Func == 0)
            throw new InvalidOperationException("MoE kernels not available.");
        nint wArg = topkWeight;
        int slArg = seqLen, kArg = topK;
        void** args = stackalloc void*[] { &wArg, &slArg, &kArg };
        const uint block = 32;
        CudaDriverApi.cuLaunchKernel(_moeRenormTopkF32Func,
                (uint)seqLen, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Zero a flat F32 device buffer of <paramref name="n"/> elements.</summary>
    public void LaunchMoeZeroF32(nint buf, int n, nint stream)
    {
        if (_moeZeroF32Func == 0)
            throw new InvalidOperationException("MoE kernels not available.");
        nint bArg = buf;
        int nArg = n;
        void** args = stackalloc void*[] { &bArg, &nArg };
        const uint block = 256;
        uint grid = (uint)Math.Min(MaxDequantGridSize, (n + (int)block - 1) / (int)block);
        if (grid == 0) grid = 1;
        CudaDriverApi.cuLaunchKernel(_moeZeroF32Func,
                grid, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Per-expert weighted accumulator. For each batch row b at output token
    /// <c>tokenIndices[b]</c>: <c>output[t,:] += topkWeight[t, slotIndex] * down[b,:]</c>.
    /// Single block per batch row.
    /// </summary>
    public void LaunchMoeAxpyScaledRowF32(
        nint output, nint down, nint topkWeight, nint tokenIndices,
        int batchSize, int hidden, int topK, int slotIndex, nint stream)
    {
        if (_moeAxpyScaledRowF32Func == 0)
            throw new InvalidOperationException("MoE kernels not available.");
        nint outArg = output, downArg = down, wArg = topkWeight, tiArg = tokenIndices;
        int bArg = batchSize, hArg = hidden, kArg = topK, sArg = slotIndex;
        void** args = stackalloc void*[] {
            &outArg, &downArg, &wArg, &tiArg,
            &bArg, &hArg, &kArg, &sArg
        };
        const uint block = 256;
        CudaDriverApi.cuLaunchKernel(_moeAxpyScaledRowF32Func,
                (uint)batchSize, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Unweighted accumulator: <c>output[t,:] += down[t,:]</c> for all tokens.
    /// Used by the shared-expert path (no per-token gating, e.g. DeepSeek).
    /// </summary>
    public void LaunchMoeAxpyUnweightedF32(
        nint output, nint down, int seqLen, int hidden, nint stream)
    {
        if (_moeAxpyUnweightedF32Func == 0)
            throw new InvalidOperationException("MoE kernels not available.");
        nint outArg = output, downArg = down;
        int slArg = seqLen, hArg = hidden;
        void** args = stackalloc void*[] { &outArg, &downArg, &slArg, &hArg };
        const uint block = 256;
        CudaDriverApi.cuLaunchKernel(_moeAxpyUnweightedF32Func,
                (uint)seqLen, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Per-token sigmoid-gated accumulator: <c>output[t,:] += scale[t] * down[t,:]</c>.
    /// Used by Qwen1.5-MoE shared_expert_gate path.
    /// </summary>
    public void LaunchMoeAxpyScaledPerTokenF32(
        nint output, nint down, nint scale, int seqLen, int hidden, nint stream)
    {
        if (_moeAxpyScaledPerTokenF32Func == 0)
            throw new InvalidOperationException("MoE kernels not available.");
        nint outArg = output, downArg = down, scArg = scale;
        int slArg = seqLen, hArg = hidden;
        void** args = stackalloc void*[] {
            &outArg, &downArg, &scArg, &slArg, &hArg
        };
        const uint block = 256;
        CudaDriverApi.cuLaunchKernel(_moeAxpyScaledPerTokenF32Func,
                (uint)seqLen, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Per-token sigmoid-gated dot product:
    /// <c>scaleOut[t] = sigmoid(Σ hidden[t,k] * g[k])</c>. One block per token.
    /// </summary>
    public void LaunchMoeSigmoidLogitF32(
        nint hidden, nint g, nint scaleOut, int seqLen, int hiddenSize, nint stream)
    {
        if (_moeSigmoidLogitF32Func == 0)
            throw new InvalidOperationException("MoE kernels not available.");
        nint hArg = hidden, gArg = g, sArg = scaleOut;
        int slArg = seqLen, hsArg = hiddenSize;
        void** args = stackalloc void*[] {
            &hArg, &gArg, &sArg, &slArg, &hsArg
        };
        const uint block = 128;
        // Shared memory: 4 floats for warp-reduce scratch.
        uint sharedBytes = 4 * sizeof(float);
        CudaDriverApi.cuLaunchKernel(_moeSigmoidLogitF32Func,
                (uint)seqLen, 1, 1, block, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Gathers <paramref name="batchSize"/> rows from <c>src[seqLen, hidden]</c>
    /// into <c>dst[batchSize, hidden]</c> indexed by
    /// <c>tokenIndices[b]</c>. Used to assemble per-expert input batches.
    /// </summary>
    public void LaunchMoeGatherTokenRowsF32(
        nint src, nint dst, nint tokenIndices, int batchSize, int hidden, nint stream)
    {
        if (_moeGatherTokenRowsF32Func == 0)
            throw new InvalidOperationException("MoE kernels not available.");
        nint srcArg = src, dstArg = dst, tiArg = tokenIndices;
        int bArg = batchSize, hArg = hidden;
        void** args = stackalloc void*[] {
            &srcArg, &dstArg, &tiArg, &bArg, &hArg
        };
        const uint block = 256;
        CudaDriverApi.cuLaunchKernel(_moeGatherTokenRowsF32Func,
                (uint)batchSize, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    #region MLA FP16 launchers
    /// <summary>
    /// FP16 sibling of <see cref="LaunchAttentionMla"/>. Same online-softmax
    /// algorithm; FP16 inputs/outputs (Q, K_nope, K_pe, V, output) with FP32
    /// softmax accumulator. Shared memory layout matches the F32 kernel
    /// (all FP32 scratch).
    /// </summary>
    public void LaunchAttentionMlaF16(
        nint q, nint kNope, nint kPe, nint v, nint output,
        int seqQ, int seqKv,
        int numHeads, int qkNopeHeadDim, int qkRopeHeadDim, int vHeadDim,
        int positionOffset, float softmaxScale, nint stream)
    {
        if (_attentionMlaF16Func == 0)
            throw new InvalidOperationException(
                "MLA FP16 attention kernel not available. Rebuild PTX from native/kernels/attention_mla.cu.");

        nint qArg = q, kNopeArg = kNope, kPeArg = kPe, vArg = v, outArg = output;
        int sqArg = seqQ, skvArg = seqKv;
        int nhArg = numHeads;
        int nopeArg = qkNopeHeadDim, ropeArg = qkRopeHeadDim, vhArg = vHeadDim;
        int poArg = positionOffset;
        float scaleArg = softmaxScale;

        void** args = stackalloc void*[] {
            &qArg, &kNopeArg, &kPeArg, &vArg, &outArg,
            &sqArg, &skvArg,
            &nhArg, &nopeArg, &ropeArg, &vhArg,
            &poArg, &scaleArg
        };

        int numBlocks = seqQ * numHeads;
        // Shared layout (FP32): q_nope[qkNope] + q_pe[qkRope] + score_tile[128] + out_accum[vHead] + warp_scratch[32]
        const int TileKv = 128;
        uint sharedBytes = (uint)((qkNopeHeadDim + qkRopeHeadDim + TileKv + vHeadDim + 32) * sizeof(float));
        const uint MlaBlockSize = 128;

        CudaDriverApi.cuLaunchKernel(_attentionMlaF16Func,
                (uint)numBlocks, 1, 1, MlaBlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// FP16 sibling of <see cref="LaunchMlaSplitKvB"/>. Per-head split of the
    /// kv_b expansion: FP16 in / FP16 out.
    /// </summary>
    public void LaunchMlaSplitKvBF16(
        nint kvBExpanded, nint kNopeDst, nint vDst,
        int seqLen, int numHeads, int qkNopeHeadDim, int vHeadDim, nint stream)
    {
        if (_mlaSplitKvBF16Func == 0)
            throw new InvalidOperationException(
                "MLA FP16 split helper not available. Rebuild PTX from native/kernels/mla_helpers.cu.");

        nint srcArg = kvBExpanded, kArg = kNopeDst, vArg = vDst;
        int slArg = seqLen, nhArg = numHeads, nopeArg = qkNopeHeadDim, vhArg = vHeadDim;
        void** args = stackalloc void*[] {
            &srcArg, &kArg, &vArg,
            &slArg, &nhArg, &nopeArg, &vhArg
        };
        uint blocks = (uint)(seqLen * numHeads);
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_mlaSplitKvBF16Func,
                blocks, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// FP16 sibling of <see cref="LaunchMlaRopeQpe"/>. Cos/sin tables stay F32.
    /// </summary>
    public void LaunchMlaRopeQpeF16(
        nint q, nint cosTab, nint sinTab,
        int seqLen, int numHeads, int qkNopeHeadDim, int qkRopeHeadDim,
        int positionOffset, nint stream)
    {
        if (_mlaRopeQpeF16Func == 0)
            throw new InvalidOperationException("MLA FP16 RoPE-Q-pe helper not available.");

        nint qArg = q, cosArg = cosTab, sinArg = sinTab;
        int slArg = seqLen, nhArg = numHeads;
        int nopeArg = qkNopeHeadDim, ropeArg = qkRopeHeadDim;
        int poArg = positionOffset;
        void** args = stackalloc void*[] {
            &qArg, &cosArg, &sinArg,
            &slArg, &nhArg, &nopeArg, &ropeArg, &poArg
        };
        uint blocks = (uint)(seqLen * numHeads);
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_mlaRopeQpeF16Func,
                blocks, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// FP16 sibling of <see cref="LaunchMlaRopeKpe"/>. Cos/sin tables stay F32.
    /// </summary>
    public void LaunchMlaRopeKpeF16(
        nint kPe, nint cosTab, nint sinTab,
        int seqLen, int qkRopeHeadDim, int positionOffset, nint stream)
    {
        if (_mlaRopeKpeF16Func == 0)
            throw new InvalidOperationException("MLA FP16 RoPE-K-pe helper not available.");

        nint kArg = kPe, cosArg = cosTab, sinArg = sinTab;
        int slArg = seqLen, ropeArg = qkRopeHeadDim, poArg = positionOffset;
        void** args = stackalloc void*[] {
            &kArg, &cosArg, &sinArg,
            &slArg, &ropeArg, &poArg
        };
        uint blocks = (uint)seqLen;
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_mlaRopeKpeF16Func,
                blocks, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// FP16 sibling of <see cref="LaunchMlaRmsNormF32"/>. FP16 input, FP32 weight,
    /// FP16 output, FP32 reduction. Used by MLA's q_a_layernorm and
    /// kv_a_layernorm on the FP16 path.
    /// </summary>
    public void LaunchMlaRmsNormF16(
        nint inputF16, nint weightF32, nint outputF16,
        int numRows, int dim, float epsilon, nint stream)
    {
        if (_mlaRmsNormF16Func == 0)
            throw new InvalidOperationException("MLA FP16 RMSNorm helper not available.");

        nint inArg = inputF16, wArg = weightF32, outArg = outputF16;
        int dimArg = dim;
        float epsArg = epsilon;
        void** args = stackalloc void*[] {
            &inArg, &wArg, &outArg, &dimArg, &epsArg
        };
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_mlaRmsNormF16Func,
                (uint)numRows, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }
    #endregion

    #region MLA Phase B launchers

    /// <summary>
    /// MLA Phase B absorbed attention — F32. One CUDA block per (query_token, head).
    /// Reads the compact latent KV cache (<paramref name="cKv"/>, <paramref name="kPe"/>)
    /// and writes the per-head latent V output (<paramref name="cVOut"/>) of shape
    /// <c>[seqQ, numHeads, kvLoraRank]</c>. Caller is responsible for the W_UK
    /// absorption that produces <paramref name="qAbsorbed"/> and the W_UV
    /// expansion that turns <paramref name="cVOut"/> into the post-attention
    /// per-head output (use <see cref="LaunchMlaQAbsorbUk"/> /
    /// <see cref="LaunchMlaVExpandUv"/> respectively, or cuBLAS GEMM).
    /// </summary>
    /// <param name="qAbsorbed">F32 [seqQ, numHeads, kvLoraRank].</param>
    /// <param name="qPe">F32 [seqQ, numHeads, qkRopeHeadDim] (RoPE-applied Q rope sub-dim).</param>
    /// <param name="cKv">F32 [seqKv, kvLoraRank] (shared latent cache).</param>
    /// <param name="kPe">F32 [seqKv, qkRopeHeadDim] (shared rope-K cache, RoPE-applied).</param>
    /// <param name="cVOut">F32 [seqQ, numHeads, kvLoraRank] (latent attention output).</param>
    /// <param name="seqQ">Number of query tokens this call produces output for.</param>
    /// <param name="seqKv">Total cached length the queries attend over (= cachedLength + seqQ in autoregression).</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="kvLoraRank">Latent KV rank (the compressed dim).</param>
    /// <param name="qkRopeHeadDim">Per-token rope-K dim (must be even).</param>
    /// <param name="positionOffset">Absolute position of query token 0 (causal mask base).</param>
    /// <param name="softmaxScale">Combined softmax scale: <c>(1 / sqrt(qk_head_dim)) * yarn_mscale²</c>.</param>
    /// <param name="stream">CUDA stream.</param>
    public void LaunchAttentionMlaLatent(
        nint qAbsorbed, nint qPe, nint cKv, nint kPe, nint cVOut,
        int seqQ, int seqKv,
        int numHeads, int kvLoraRank, int qkRopeHeadDim,
        int positionOffset, float softmaxScale, nint stream)
    {
        if (_attentionMlaLatentF32Func == 0)
            throw new InvalidOperationException(
                "MLA Phase B kernel not available. Compile native/kernels/attention_mla_latent.cu to PTX.");

        nint qaArg = qAbsorbed, qpeArg = qPe, ckvArg = cKv, kpeArg = kPe, outArg = cVOut;
        int sqArg = seqQ, skvArg = seqKv;
        int nhArg = numHeads, klArg = kvLoraRank, ropeArg = qkRopeHeadDim;
        int poArg = positionOffset;
        float scaleArg = softmaxScale;

        void** args = stackalloc void*[] {
            &qaArg, &qpeArg, &ckvArg, &kpeArg, &outArg,
            &sqArg, &skvArg,
            &nhArg, &klArg, &ropeArg,
            &poArg, &scaleArg
        };

        int numBlocks = seqQ * numHeads;
        // Shared memory layout: q_abs[kvLora] + q_pe[qkRope] + score_tile[128]
        //                       + out_accum[kvLora] + warp_scratch[32]
        const int TileKv = 128;
        uint sharedBytes = (uint)((kvLoraRank + qkRopeHeadDim + TileKv + kvLoraRank + 32) * sizeof(float));
        // Block size 128 (matches __launch_bounds__ in attention_mla_latent.cu).
        const uint MlaBlockSize = 128;

        CudaDriverApi.cuLaunchKernel(_attentionMlaLatentF32Func,
                (uint)numBlocks, 1, 1, MlaBlockSize, 1, 1,
                sharedBytes, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Q absorption: <c>Q_absorbed[h, t] = W_UK[h]^T @ Q_nope[h, t]</c> per
    /// (token, head). One block per (t, h); each block emits the kvLoraRank-wide
    /// absorbed Q vector. Reads <c>kv_b_proj</c> directly (W_UK lives at the
    /// per-head row offset <c>h * (qkNope + vHead)</c>; W_UV is offset by
    /// <c>+ qkNope</c> in the same packed layout). No separate W_UK upload.
    /// </summary>
    public void LaunchMlaQAbsorbUk(
        nint q, nint kvBProj, nint qAbsorbed,
        int seqQ, int numHeads,
        int qkNopeHeadDim, int qkRopeHeadDim, int vHeadDim, int kvLoraRank,
        nint stream)
    {
        if (_mlaQAbsorbUkF32Func == 0)
            throw new InvalidOperationException("MLA Phase B helpers not available.");

        nint qArg = q, wArg = kvBProj, outArg = qAbsorbed;
        int sqArg = seqQ, nhArg = numHeads;
        int nopeArg = qkNopeHeadDim, ropeArg = qkRopeHeadDim, vhArg = vHeadDim, klArg = kvLoraRank;
        void** args = stackalloc void*[] {
            &qArg, &wArg, &outArg,
            &sqArg, &nhArg, &nopeArg, &ropeArg, &vhArg, &klArg
        };
        uint blocks = (uint)(seqQ * numHeads);
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_mlaQAbsorbUkF32Func,
                blocks, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// V expansion: <c>out[h, t] = W_UV[h] @ c_v_out[h, t]</c> per (token, head).
    /// One block per (t, h); each block emits the vHeadDim-wide expanded output.
    /// Reads <c>kv_b_proj</c> directly (W_UV lives at row offset
    /// <c>h * (qkNope + vHead) + qkNope</c>).
    /// </summary>
    public void LaunchMlaVExpandUv(
        nint cVOut, nint kvBProj, nint attnOut,
        int seqQ, int numHeads,
        int qkNopeHeadDim, int vHeadDim, int kvLoraRank,
        nint stream)
    {
        if (_mlaVExpandUvF32Func == 0)
            throw new InvalidOperationException("MLA Phase B helpers not available.");

        nint inArg = cVOut, wArg = kvBProj, outArg = attnOut;
        int sqArg = seqQ, nhArg = numHeads;
        int nopeArg = qkNopeHeadDim, vhArg = vHeadDim, klArg = kvLoraRank;
        void** args = stackalloc void*[] {
            &inArg, &wArg, &outArg,
            &sqArg, &nhArg, &nopeArg, &vhArg, &klArg
        };
        uint blocks = (uint)(seqQ * numHeads);
        const uint block = 128;
        CudaDriverApi.cuLaunchKernel(_mlaVExpandUvF32Func,
                blocks, 1, 1, block, 1, 1,
                0, stream, (nint)args, 0).ThrowOnError();
    }

    #endregion

    /// <inheritdoc/>
    public void Dispose()
    {
        _attentionSoftmaxCausalOffsetModule?.Dispose();
        _denseDecodeV2Module?.Dispose();
        _rmsnormModule.Dispose();
        _ropeModule.Dispose();
        _swigluModule.Dispose();
        _addModule.Dispose();
        _softmaxModule.Dispose();
        _embeddingModule.Dispose();
        _attentionModule.Dispose();
        _kvCacheUpdateModule.Dispose();
        _biasAddModule.Dispose();
        _perHeadRmsNormModule.Dispose();
        _convertModule.Dispose();
        _dequantModule.Dispose();
        _dequantIQuantsModule?.Dispose();
        _iq2Module?.Dispose();
        _dequantIQ3Module?.Dispose();
        _dequantIQ1Module?.Dispose();
        _dequantBf16Mxfp4Module?.Dispose();
        _nvfp4Module?.Dispose();
        _quantizedGemvModule.Dispose();
        _fusedAddRmsNormModule.Dispose();
        _rmsnormF32InModule.Dispose();
        _addF32Module.Dispose();
        _embeddingF32OutModule.Dispose();
        _ropeF32Module.Dispose();
        _attentionF32Module.Dispose();
        _swigluF32Module.Dispose();
        _biasAddF32Module.Dispose();
        _perHeadRmsNormF32Module.Dispose();
        _rmsnormF32Module.Dispose();
        _copyRmsNormF32Module?.Dispose();
        _loraDeltaF16Module?.Dispose();
        _loraDeltaQ8Module?.Dispose();
        _loraDeltaF16ActModule?.Dispose();
        _loraEmbedGatherModule?.Dispose();
        _quantizedGemvF32InModule.Dispose();
        _quantizedGemvMmqModule?.Dispose();
        _i2sGemvModule.Dispose();
        _dequantI2sModule.Dispose();
        _pq2_0GemvModule.Dispose();
        _dequantPQ2_0Module.Dispose();
        _q2_0GemvModule.Dispose();
        _pq2_0RepackModule.Dispose();
        _relu2Module.Dispose();
        _relu2F32Module.Dispose();
        _relu2GluRmsNormModule.Dispose();
        _fusedAddRmsNormF32ResModule.Dispose();
        _nemotronMoeModule?.Dispose();
        _quantKvModule?.Dispose();
        _turboquantModule?.Dispose();
        _tqRotateModule?.Dispose();
        _hadamardFwhtModule?.Dispose();
        _pq2_0GemvMultiModule?.Dispose();
        _pq2_0GemvDp4aModule?.Dispose();
        _pq2_0MmqDp4aModule?.Dispose();
        _pq2_0MmqMmaModule?.Dispose();
        _q2_0MmqDp4aModule?.Dispose();
        _q2_0MmqMmaModule?.Dispose();
        _moeMmqModule?.Dispose();
        _kvWriteModule?.Dispose();
        _fusedRopeKvWriteModule?.Dispose();
        _attentionMlaModule?.Dispose();
        _mlaHelpersModule?.Dispose();
        _moeFfnModule?.Dispose();
        _moeGroupedGemvModule?.Dispose();
        _q4_1Module?.Dispose();
        _attentionMlaLatentModule?.Dispose();
        // GDN/conv1d modules: _l2NormHeadsF32Module aliases _gdnScanF32Module
        // (same .ptx file), so dispose only the scan module — disposing both
        // would double-free the underlying CUmodule handle.
        _conv1dCausalF32Module?.Dispose();
        _gdnScanF32Module?.Dispose();
        _mamba3DataRopeF32Module?.Dispose();
        _mropeF32Module?.Dispose();
        DisposeQwen4ExpModule();
        _mamba3ChunkBoundaryF32Module?.Dispose();
        _mamba3SsdScanSisoF32Module?.Dispose();
        _mamba3SsdScanMimoF32Module?.Dispose();
        _mamba2ScanF32Module?.Dispose();
        _groupRmsNormF32Module?.Dispose();
        _reluSquaredInplaceF32Module?.Dispose();
        _elementwiseF32Module?.Dispose();
        _museGlimmerModule?.Dispose();
        _gemma4F32Module?.Dispose();
    }
}
