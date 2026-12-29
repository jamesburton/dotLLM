using DotLLM.Core.Configuration;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Container for the Vulkan kernels needed by the Qwen3MoeHybrid forward path.
/// Created once per model and owned by it; <see cref="Dispose"/> releases every
/// kernel descriptor pool and SPIR-V module. Splitting this off from the model
/// keeps the model's constructor signature manageable and makes the kernel set
/// auditable from one place.
/// </summary>
internal sealed class VulkanQwen3MoeHybridKernels : IDisposable
{
    // ── Matmul kernels (Q8_0 / K-quants / F16 / BF16 / F32) ─────────────────
    public MatMulF32Kernel MatMul { get; }
    public MatMulQ8_0Kernel MatMulQ8 { get; }
    public MatMulQ8_0GemmKernel MatMulQ8Gemm { get; }
    public MatMulQ8_0GemmCoopmatKernel? MatMulQ8GemmCoopmat { get; }

    // Blocked 128x128 coopmat K-quant / IQ4_XS prefill GEMMs (issue #607): attached after construction in Create so the
    // (already huge) constructor is untouched. Null when the device lacks wave64 cooperative matrix or the SPIR-V is absent.
    public MatMulQ2KGemmCoopmatKernel? MatMulQ2KGemmCoopmat { get; private set; }
    public MatMulQ3KGemmCoopmatKernel? MatMulQ3KGemmCoopmat { get; private set; }
    public MatMulQ4KGemmCoopmatKernel? MatMulQ4KGemmCoopmat { get; private set; }
    /// <summary>Int8-coopmat MMQ prefill GEMM for Q8_0 weights (#1226, RDNA3/3.5 only); null elsewhere or with <c>DOTLLM_VK_MMQ_CM1=0</c>.</summary>
    public MatMulMmqCm1Kernel? MatMulQ8MmqCm1 { get; private set; }
    /// <summary>Int8-coopmat MMQ prefill GEMM for Q4_K weights (#1226).</summary>
    public MatMulMmqCm1Kernel? MatMulQ4KMmqCm1 { get; private set; }
    /// <summary>Int8-coopmat Q8_0 GEMM for the shared expert's gate/up at prefill (#2239 P4); independent of the opt-in dense switch. Null when unsupported.</summary>
    public MatMulMmqCm1Kernel? SharedQ8MmqCm1 { get; private set; }
    /// <summary>The fused shared-expert gate + up + SwiGLU int8-coopmat kernel (#2239 P4).</summary>
    public MatMulMmqCm1Kernel? SharedGateUpSwiGluCm1 { get; private set; }
    /// <summary>Row-wise Q8_1 activation quantizer feeding the int8-coopmat GEMMs; non-null exactly when one of them is.</summary>
    public QuantizeQ8_1RowsKernel? QuantizeQ8_1RowsCm1 { get; private set; }
    public MatMulQ5KGemmCoopmatKernel? MatMulQ5KGemmCoopmat { get; private set; }
    public MatMulQ6KGemmCoopmatKernel? MatMulQ6KGemmCoopmat { get; private set; }
    public MatMulIq4XsGemmCoopmatKernel? MatMulIq4XsGemmCoopmat { get; private set; }

    // #1149: the dense host's dp4a MMQ prefill GEMMs (Q8_1 activation rows, int32 accumulate) for the dense projections of the hybrid
    // hosts. Null without integer dot products, with DOTLLM_VULKAN_DISABLE_MMQ=1 (the dense host's switch), with
    // DOTLLM_VK_HYBRID_PREFILL_MMQ=0 (A/B: the pre-#1149 dispatch), or when the SPIR-V is absent. The row quantizer is non-null exactly
    // when at least one of them is. Selection between these, the coopmat GEMMs and the scalar GEMMs is VulkanDensePrefillGemmPolicy's.
    /// <summary>Row-wise Q8_1 activation quantizer feeding the dp4a MMQ prefill GEMMs (#1149).</summary>
    public QuantizeQ8_1RowsKernel? QuantizeQ8_1RowsMmq { get; private set; }
    public MatMulQ8_0MmqKernel? MatMulQ8Mmq { get; private set; }
    public MatMulQ2KMmqKernel? MatMulQ2KMmq { get; private set; }
    public MatMulQ3KMmqKernel? MatMulQ3KMmq { get; private set; }
    public MatMulQ4KMmqKernel? MatMulQ4KMmq { get; private set; }
    public MatMulQ5KMmqKernel? MatMulQ5KMmq { get; private set; }
    public MatMulQ6KMmqKernel? MatMulQ6KMmq { get; private set; }
    public MatMulIq4XsMmqKernel? MatMulIq4XsMmq { get; private set; }
    public MatMulIq4NlMmqKernel? MatMulIq4NlMmq { get; private set; }

    /// <summary>Opt-out of the hybrid hosts' dp4a MMQ prefill (#1149): <c>0</c> restores the coopmat-or-scalar dispatch for A/B.</summary>
    public const string HybridPrefillMmqEnvVar = "DOTLLM_VK_HYBRID_PREFILL_MMQ";

    /// <summary>
    /// The dp4a MMQ prefill GEMM's block alignment for <paramref name="qt"/> (elements of the input width), or 0 when the bundle has no
    /// MMQ for it. Covers the formats the hybrid loaders keep packed that the dense host serves on MMQ.
    /// </summary>
    public int MmqPrefillAlignment(DotLLM.Core.Configuration.QuantizationType qt) => qt switch
    {
        DotLLM.Core.Configuration.QuantizationType.Q8_0 when MatMulQ8Mmq is not null => MatMulQ8_0MmqKernel.Q8_0GroupSize,
        DotLLM.Core.Configuration.QuantizationType.Q2_K when MatMulQ2KMmq is not null => MatMulQ2KMmqKernel.Q2KGroupSize,
        DotLLM.Core.Configuration.QuantizationType.Q3_K when MatMulQ3KMmq is not null => MatMulQ3KMmqKernel.Q3KGroupSize,
        DotLLM.Core.Configuration.QuantizationType.Q4_K when MatMulQ4KMmq is not null => MatMulQ4KMmqKernel.Q4KGroupSize,
        DotLLM.Core.Configuration.QuantizationType.Q5_K when MatMulQ5KMmq is not null => MatMulQ5KMmqKernel.Q5KGroupSize,
        DotLLM.Core.Configuration.QuantizationType.Q6_K when MatMulQ6KMmq is not null => MatMulQ6KMmqKernel.Q6KGroupSize,
        DotLLM.Core.Configuration.QuantizationType.IQ4_XS when MatMulIq4XsMmq is not null => MatMulIq4XsMmqKernel.Iq4XsGroupSize,
        DotLLM.Core.Configuration.QuantizationType.IQ4_NL when MatMulIq4NlMmq is not null => MatMulIq4NlMmqKernel.Iq4NlGroupSize,
        _ => 0,
    };

    /// <summary>Records the dp4a MMQ prefill GEMM for <paramref name="qt"/> on already quantized Q8_1 rows; the caller checked <see cref="MmqPrefillAlignment"/>.</summary>
    public void RecordMmqPrefill(nint cmdBuf, DotLLM.Core.Configuration.QuantizationType qt,
        VulkanDevice.Buffer weights, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds, VulkanDevice.Buffer output, int m, int k, int n)
    {
        switch (qt)
        {
            case DotLLM.Core.Configuration.QuantizationType.Q8_0: MatMulQ8Mmq!.Record(cmdBuf, weights, xq, xds, output, m: m, k: k, n: n); break;
            case DotLLM.Core.Configuration.QuantizationType.Q2_K: MatMulQ2KMmq!.Record(cmdBuf, weights, xq, xds, output, m: m, k: k, n: n); break;
            case DotLLM.Core.Configuration.QuantizationType.Q3_K: MatMulQ3KMmq!.Record(cmdBuf, weights, xq, xds, output, m: m, k: k, n: n); break;
            case DotLLM.Core.Configuration.QuantizationType.Q4_K: MatMulQ4KMmq!.Record(cmdBuf, weights, xq, xds, output, m: m, k: k, n: n); break;
            case DotLLM.Core.Configuration.QuantizationType.Q5_K: MatMulQ5KMmq!.Record(cmdBuf, weights, xq, xds, output, m: m, k: k, n: n); break;
            case DotLLM.Core.Configuration.QuantizationType.Q6_K: MatMulQ6KMmq!.Record(cmdBuf, weights, xq, xds, output, m: m, k: k, n: n); break;
            case DotLLM.Core.Configuration.QuantizationType.IQ4_XS: MatMulIq4XsMmq!.Record(cmdBuf, weights, xq, xds, output, m: m, k: k, n: n); break;
            case DotLLM.Core.Configuration.QuantizationType.IQ4_NL: MatMulIq4NlMmq!.Record(cmdBuf, weights, xq, xds, output, m: m, k: k, n: n); break;
            default: throw new InvalidOperationException($"No hybrid prefill MMQ kernel for {qt}; check MmqPrefillAlignment first.");
        }
    }

    /// <summary>True when the bundle has a coopmat prefill GEMM for <paramref name="qt"/> (all of them need the input width % 256 == 0 except Q8_0).</summary>
    public bool HasCoopmatPrefill(DotLLM.Core.Configuration.QuantizationType qt, int inputDim) => qt switch
    {
        DotLLM.Core.Configuration.QuantizationType.Q8_0 => MatMulQ8GemmCoopmat is not null,
        DotLLM.Core.Configuration.QuantizationType.Q2_K => MatMulQ2KGemmCoopmat is not null && (inputDim % 256) == 0,
        DotLLM.Core.Configuration.QuantizationType.Q3_K => MatMulQ3KGemmCoopmat is not null && (inputDim % 256) == 0,
        DotLLM.Core.Configuration.QuantizationType.Q4_K => MatMulQ4KGemmCoopmat is not null && (inputDim % 256) == 0,
        DotLLM.Core.Configuration.QuantizationType.Q5_K => MatMulQ5KGemmCoopmat is not null && (inputDim % 256) == 0,
        DotLLM.Core.Configuration.QuantizationType.Q6_K => MatMulQ6KGemmCoopmat is not null && (inputDim % 256) == 0,
        DotLLM.Core.Configuration.QuantizationType.IQ4_XS => MatMulIq4XsGemmCoopmat is not null && (inputDim % 256) == 0,
        _ => false,
    };
    // Grouped-by-expert prefill path for resident Q4_K gate/up + Q5_K down banks (issue #637). All null/absent together unless every piece loads.
    public MoeExpertOffsetsKernel? MoeExpertOffsets { get; private set; }
    public MoeBuildTileListKernel? MoeBuildTileList { get; private set; }
    /// <summary>#2239 prefill-B: two-list (16-row / 32-row) grouped work-list builder; null when the SPIR-V is absent.</summary>
    public MoeBuildTileListSplitKernel? MoeBuildTileListSplit { get; private set; }
    public MoeExpandGatherGroupF32Kernel? MoeExpandGatherGroup { get; private set; }
    public MoeWeightedScatterGroupedF32Kernel? MoeWeightedScatterGrouped { get; private set; }
    /// <summary>Single-token fused weighted scatter + shared-expert sigmoid-gated add (#885); null when the SPIR-V is missing.</summary>
    public MoeScatterGatedAddDecodeF32Kernel? MoeScatterGatedAddDecode { get; private set; }
    /// <summary>Fused shared-expert gate + sigmoid-gated add for prefill (issue #693); null when disabled or the SPIR-V is missing.</summary>
    public MoeSharedGateAddF32Kernel? MoeSharedGateAdd { get; private set; }
    /// <summary>Fused conv + SiLU for the GDN prefill (issue #695); null when disabled or the SPIR-V is missing.</summary>
    public GdnConvSiluF32Kernel? GdnConvSilu { get; private set; }
    /// <summary>LFM2 gated short-conv mixer core (#1015); null when the blob is absent.</summary>
    public Lfm2ShortConvF32Kernel? Lfm2ShortConv { get; private set; }
    /// <summary>Sigmoid + selection-bias top-k router (DeepSeek-V3 / GLM / MiMo / LFM2-MoE); null when the blob is absent.</summary>
    public MoeTopKSigmoidBiasF32Kernel? MoeTopkSigmoid { get; private set; }
    public MoeExpandGroupByExpertF32Kernel? MoeExpandGroupByExpert { get; private set; }
    public MoeUngroupScatterF32Kernel? MoeUngroupScatter { get; private set; }
    public MoeGroupedMatmulKQuantCoopmatKernel? MoeGroupedQ4K { get; private set; }
    public MoeGroupedMatmulKQuantCoopmatKernel? MoeGroupedQ5K { get; private set; }
    public MoeGroupedMatmulKQuantCoopmatKernel? MoeGroupedQ6K { get; private set; }
    /// <summary>dp4a register-tiled grouped Q4_K MMQ (issue #986); preferred over coopmat when available.</summary>
    public MoeGroupedMatmulKQuantMmqKernel? MoeGroupedQ4KMmq { get; private set; }

    /// <summary>#2239 V4: int8 cooperative-matrix grouped Q4_K GEMM (llama.cpp's <c>mul_mmq_cm1</c> MUL_MAT_ID form), 32-row tiles; null when unsupported.</summary>
    public MatMulMmqCm1Kernel? MoeGroupedQ4KCm1N32 { get; private set; }

    /// <summary>#2239 V4: the 64-row-tile twin of <see cref="MoeGroupedQ4KCm1N32"/>.</summary>
    public MatMulMmqCm1Kernel? MoeGroupedQ4KCm1N64 { get; private set; }
    /// <summary>dp4a register-tiled grouped Q5_K MMQ (issue #986).</summary>
    public MoeGroupedMatmulKQuantMmqKernel? MoeGroupedQ5KMmq { get; private set; }

    /// <summary>
    /// #2467: dp4a grouped MMQ for Q6_K expert banks (32-row tile). Routed only where no cooperative-matrix grouped Q6_K kernel exists
    /// (<see cref="MoeGroupedQ6K"/> null: Intel Arc, or <c>DOTLLM_VULKAN_DISABLE_COOPMAT=1</c>), so the coopmat default is unchanged.
    /// </summary>
    public MoeGroupedMatmulKQuantMmqKernel? MoeGroupedQ6KMmq { get; private set; }
    /// <summary>#2239 V1: dp4a grouped IQ4_XS gate/up MMQ on Q8_1 activations (class A of qwen4exp: IQ4_XS gate/up + Q5_K down), or null.</summary>
    public MoeGroupedMatmulKQuantMmqKernel? MoeGroupedIq4XsMmq { get; private set; }
    /// <summary>Fused SwiGLU + Q8_1 row quantize for the grouped MMQ prefill path (#986); eliminates a barrier + BW pass.</summary>
    public SwiGluQuantizeRowsKernel? SwiGluQuantizeRows { get; private set; }
    /// <summary>Q8_1 broadcast+gather for the quantize-once MMQ path (#986); replaces F32 gather + quantize.</summary>
    public MoeExpandGatherGroupQ8_1Kernel? MoeExpandGatherGroupQ8_1 { get; private set; }
    // Decode-path (small expanded-row count) indexed dp4a MMVQ GEMVs: coalesced subgroup-per-cell, replacing the one-thread-per-cell MMQ/scalar kernels.
    public MoeIndexedMatmulKQuantMmvqKernel? MoeMmvqQ4K { get; private set; }
    /// <summary>Multi-row (NR output rows per workgroup) Q4_K indexed MMVQ for the 2..15-token MoE steps (#876); null = off.</summary>
    public MoeIndexedMatmulKQuantMmvqKernel? MoeMmvqQ4KMr { get; private set; }
    /// <summary>Multi-row Q5_1 indexed MMVQ (down bank) for the 2..15-token MoE steps (#876); null = off.</summary>
    public MoeIndexedMatmulQ5_1MmvqKernel? MoeMmvqQ5_1Mr { get; private set; }
    /// <summary>Dense Q8_0 decode MMVQ GEMV (dp4a, coalesced) for the GDN / attention / shared-expert projections (all Q8_0 in the UD-Q4_K_M GGUF).</summary>
    public MatMulQ8_0MmvqKernel? MatMulQ8Mmvq { get; private set; }
    /// <summary>Wide Q8_0 MMVQ twins (#885): 4 rows per workgroup (small-K tall matrices) and 4 subgroups per row (large-K short matrices).</summary>
    public MatMulQ8_0MmvqWideKernel? MatMulQ8MmvqWideRows { get; private set; }
    public MatMulQ8_0MmvqWideKernel? MatMulQ8MmvqWideKSplit { get; private set; }
    /// <summary>Q8_0 multi-column MMVQ GEMV for 2..8 rows (#876); null when disabled (<c>DOTLLM_VK_SMALLROW_GEMV=0</c>) or unsupported.</summary>
    public MatMulQ8_0MmvqMultiKernel? MatMulQ8MmvqMulti { get; private set; }
    /// <summary>F32 multi-column GEMV for 2..8 rows (#876); null when disabled or unsupported.</summary>
    public MatMulF32GemvMultiKernel? MatMulF32Multi { get; private set; }
    /// <summary>F16 multi-column GEMV for 2..8 rows (#876); null when unsupported.</summary>
    public MatMulF16GemvMultiKernel? MatMulF16Multi { get; private set; }

    /// <summary>Q8_0 multi-column GEMV with FP32 activations, bit-identical per column to the coalesced 1-row GEMV (#1185); null when unavailable.</summary>
    public MatMulQ8_0GemvMultiKernel? MatMulQ8Multi { get; private set; }

    /// <summary>Multi-column (2..8 rows) F32-in GEMVs for the K-quant / IQ dense-projection formats (#902); null when the shader is missing.</summary>
    public MatMulQuantGemvMultiKernel? MatMulQ4KMulti { get; private set; }

    /// <summary>
    /// Output rows per workgroup of <see cref="MatMulQ4KMulti"/> (#1220) for one column: <c>DOTLLM_VK_Q4K_ROWS</c> (1..8), default 2; <c>DOTLLM_VK_Q4K_ROWS_MULTI</c> (default 4) for 2..8 columns. The kernel also serves
    /// Q4_K decode (one column) so that a verify batch's columns are bit-identical to plain decode.
    /// </summary>
    internal static int Q4KRowsPerWorkgroup { get; } = RowsFromEnv("DOTLLM_VK_Q4K_ROWS", 2);

    /// <summary>
    /// Per-column-count NR for the Q4_K multi-column GEMV, measured on the 8060S at the Qwen3.8-27B FFN shapes (50 MB weights).
    /// #1511: with the software-pipelined 16-byte-load shader NR 4 is best for 2..12 columns (245 us at 2..4 columns = 190-204 GB/s,
    /// 256 at 5, 271 at 6, 291 at 7, 308 at 8) and NR 3 for 13..16 (502-582 us against 570-1117 at NR 4). Before #1511 the
    /// kernel fell off a compiler-scheduling cliff at 5 and 7 columns (#1220: <c>3:3,5:3,7:2</c> + 5/7 -> 6/8 padding), which the
    /// new shader does not have, so there is no table below 13 and padding is off by default. A row's bits do not depend on NR.
    /// <c>DOTLLM_VK_Q4K_ROWS_BYN</c> = <c>n:nr,n:nr</c> overrides, <c>off</c> disables; <c>DOTLLM_VK_Q4K_PADODD=1</c> enables 5/7 -> 6/8 padding.
    /// </summary>
    private static int[]? Q4KRowsByColumns()
    {
        string spec = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4K_ROWS_BYN") ?? "13:3,14:3,15:3,16:3";
        if (spec == "off") return null;
        var table = new int[17];
        foreach (string part in spec.Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] kv = part.Split(':');
            if (kv.Length == 2 && int.TryParse(kv[0], out int n) && int.TryParse(kv[1], out int nr) && n is >= 2 and <= 16 && nr is >= 1 and <= 4) table[n] = nr;
        }
        return table;
    }

    /// <summary>
    /// Rows-per-workgroup knob (1..8) from <paramref name="name"/>, else <paramref name="fallback"/>. #1220 on Strix: NR = 2 is best for one column
    /// (decode), NR = 4 for the 3..4-column MTP verify; the <c>*_MULTI</c> variables set the latter.
    /// </summary>
    private static int RowsFromEnv(string name, int fallback) =>
        int.TryParse(Environment.GetEnvironmentVariable(name), out int v) && v is >= 1 and <= 8 ? v : fallback;

    /// <summary>Q6_K GEMV for the dense qwen35 decode and verify (#1220; NR from <c>DOTLLM_VK_Q6K_ROWS</c> / <c>_MULTI</c>, default 2 / 4); null without the shader or with <c>DOTLLM_VK_Q6K_ROWS_DECODE=0</c>.</summary>
    public MatMulQuantGemvMultiKernel? MatMulQ6KRows { get; private set; }

    /// <summary>
    /// Q8_0 decode GEMV on <see cref="MatMulQ8Multi"/> at one column for the dense qwen35 model (#1220) unless <c>DOTLLM_VK_Q8_ROWS_DECODE=0</c>
    /// (A/B: the coalesced 1-row kernel, ULP-close to the verify columns).
    /// </summary>
    internal MatMulQ8_0GemvMultiKernel? Q8DecodeOnRows =>
        Environment.GetEnvironmentVariable("DOTLLM_VK_Q8_ROWS_DECODE") != "0" ? MatMulQ8Multi : null;

    /// <summary>Output rows per workgroup of <see cref="MatMulQ8Multi"/> (#1220) for one column: <c>DOTLLM_VK_Q8_ROWS</c> (1..8), default 2; <c>DOTLLM_VK_Q8_ROWS_MULTI</c> (default 4) for 2..8 columns.</summary>
    internal static int Q8RowsPerWorkgroup { get; } = RowsFromEnv("DOTLLM_VK_Q8_ROWS", 2);

    /// <summary>
    /// Q4_K decode GEMV on <see cref="MatMulQ4KMulti"/> at one column (#1220) unless <c>DOTLLM_VK_Q4K_ROWS_DECODE=0</c>, which restores the
    /// coalesced 1-row kernel (A/B; MTP verify columns are then only ULP-close to decode).
    /// </summary>
    internal MatMulQuantGemvMultiKernel? Q4KDecodeOnRows =>
        Environment.GetEnvironmentVariable("DOTLLM_VK_Q4K_ROWS_DECODE") != "0" && MatMulQ4KMulti is { SupportsSingleColumn: true } k ? k : null;

    /// <inheritdoc cref="MatMulQ4KMulti"/>
    public MatMulQuantGemvMultiKernel? MatMulQ5KMulti { get; private set; }
    /// <inheritdoc cref="MatMulQ4KMulti"/>
    public MatMulQuantGemvMultiKernel? MatMulQ6KMulti { get; private set; }
    /// <summary>Q6_K multi-column GEMV with two output rows per workgroup (#996), used from 3 columns (#1193: the lm-head over a verify or a DFlash block).</summary>
    public MatMulQuantGemvMultiKernel? MatMulQ6KMultiR2 { get; private set; }
    /// <inheritdoc cref="MatMulQ4KMulti"/>
    public MatMulQuantGemvMultiKernel? MatMulIq4XsMulti { get; private set; }
    /// <inheritdoc cref="MatMulQ4KMulti"/>
    public MatMulQuantGemvMultiKernel? MatMulIq3SMulti { get; private set; }
    // One-dispatch replacements for the per-token vkCmdCopyBuffer fan-out loops (GDN [Q|K|V] split, attention Q+gate de-interleave).
    public DeinterleaveF32Kernel? GdnQkvSplit { get; private set; }
    public DeinterleaveF32Kernel? QGateDeinterleave { get; private set; }
    // Decode-only fused ops for the MoE layer (issue #647): RMSNorm + Q8_1 quantize, and SwiGLU + Q8_1 quantize.
    public RmsNormQuantizeQ8_1FusedKernel? RmsNormQuantizeFused { get; private set; }
    public SwiGluQuantizeQ8_1FusedKernel? SwiGluQuantizeFused { get; private set; }
    public MoeIndexedMatmulKQuantMmvqKernel? MoeMmvqQ5K { get; private set; }

    /// <summary>Q5_K routed down on an F32 activation with the SwiGLU fused into the read and the router weight folded in, for one decode row (#2239 D1). Null = off or SPV missing.</summary>
    public MoeIndexedMatmulQ5KF32InSwigluKernel? MoeQ5KDownF32In { get; private set; }

    /// <summary>Gated-residual low-rank down + inject as one F32-activation Q8_0 GEMV over both weight tensors, one decode row (#2239 D2). Null = off, SPV missing or no wave32 pin.</summary>
    public MatMulQ8_0F32InPairKernel? GrDownInjectPair { get; private set; }

    /// <summary>Multi-row (NR output rows per workgroup) Q5_K indexed MMVQ for 2..8-row verify forwards (#2239 V2). Null = off or SPV missing.</summary>
    public MoeIndexedMatmulKQuantMmvqKernel? MoeMmvqQ5KMr { get; private set; }

    /// <summary>#2239 D3: <see cref="MoeMmvqQ5KMr"/> with vectorised (uvec4) super-block reads; bit-identical. Null when the multi-row kernels are off.</summary>
    public MoeIndexedMatmulKQuantMmvqKernel? MoeMmvqQ5KMrVec { get; private set; }

    /// <summary>Token-grouped indexed MMVQ (#2239 multi-row experts): 2..8-row steps read each selected expert's weights once for all tokens selecting it.</summary>
    public MoeIndexedMatmulTokenGroupedKernel? MoeTgQ4K { get; private set; }
    /// <inheritdoc cref="MoeTgQ4K"/>
    public MoeIndexedMatmulTokenGroupedKernel? MoeTgQ5K { get; private set; }
    /// <inheritdoc cref="MoeTgQ4K"/>
    public MoeIndexedMatmulTokenGroupedKernel? MoeTgQ6K { get; private set; }
    /// <inheritdoc cref="MoeTgQ4K"/>
    public MoeIndexedMatmulTokenGroupedKernel? MoeTgIq4Xs { get; private set; }

    /// <summary>Token-grouped Q5_K down on the F32 gate/up rows with SwiGLU fused into the read (#2239 D4), keyed by output rows per workgroup (0 = default). Null = SPV missing.</summary>
    public MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel? MoeTgQ5KDownF32In(int rowsPerGroup = 0)
    {
        if (rowsPerGroup <= 0) rowsPerGroup = 2;
        if (!_moeTgF32InByRows.TryGetValue(rowsPerGroup, out var k))
            _moeTgF32InByRows[rowsPerGroup] = k = MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel.TryCreate(_device!, _spvDir!, rowsPerGroup);
        return k;
    }

    private readonly Dictionary<int, MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel?> _moeTgF32InByRows = new();

    private readonly Dictionary<(DotLLM.Core.Configuration.QuantizationType, int), MoeIndexedMatmulTokenGroupedKernel?> _moeTgByRows = new();

    /// <summary>
    /// The token-grouped kernel for a routed bank type with <paramref name="rowsPerGroup"/> output rows per workgroup (0 = the default instance), or null.
    /// Non-default row counts are built on first use (A/B of the output-rows-per-workgroup choice).
    /// </summary>
    public MoeIndexedMatmulTokenGroupedKernel? MoeTg(DotLLM.Core.Configuration.QuantizationType qt, int rowsPerGroup = 0)
    {
        var dflt = qt switch
        {
            DotLLM.Core.Configuration.QuantizationType.Q4_K => MoeTgQ4K,
            DotLLM.Core.Configuration.QuantizationType.Q5_K => MoeTgQ5K,
            DotLLM.Core.Configuration.QuantizationType.Q6_K => MoeTgQ6K,
            DotLLM.Core.Configuration.QuantizationType.IQ4_XS => MoeTgIq4Xs,
            _ => null,
        };
        if (dflt is null || rowsPerGroup <= 0 || rowsPerGroup == dflt.RowsPerGroup) return dflt;
        if (!_moeTgByRows.TryGetValue((qt, rowsPerGroup), out var k))
            _moeTgByRows[(qt, rowsPerGroup)] = k = MoeIndexedMatmulTokenGroupedKernel.TryCreate(_device!, _spvDir!, dflt.Quant, rowsPerGroup);
        return k;
    }

    /// <summary>Multi-row Q6_K indexed MMVQ (#2239 V2), same contract as <see cref="MoeMmvqQ5KMr"/>.</summary>
    public MoeIndexedMatmulKQuantMmvqKernel? MoeMmvqQ6KMr { get; private set; }
    // #849: legacy 32-element-block expert banks (Q5_1 / Q8_0 down projections of UD-Q4_K_XL files). Scalar F32-in indexed kernels are the
    // always-available correctness path; MMVQ (dp4a) serves decode, the legacy coopmat grouped kernels serve prefill (always 16-row tiles).
    /// <summary>Scalar F32-in indexed Q5_1 matmul (applies a per-expert output scale; the MoE path passes a unit-scale buffer).</summary>
    public MoeIndexedMatmulQ5_1F32Kernel? MoeIndexedMatmulQ5_1 { get; private set; }
    /// <summary>Scalar F32-in indexed Q8_0 matmul.</summary>
    public MoeIndexedMatmulQ8_0F32Kernel? MoeIndexedMatmulQ8_0 { get; private set; }
    /// <summary>Indexed Q5_1 MMVQ (dp4a) decode GEMV.</summary>
    public MoeIndexedMatmulQ5_1MmvqKernel? MoeMmvqQ5_1 { get; private set; }
    /// <summary>Indexed Q8_0 MMVQ (dp4a) decode GEMV.</summary>
    public MoeIndexedMatmulQ8_0MmvqKernel? MoeMmvqQ8_0 { get; private set; }
    /// <summary>Dense native Q4_0 decode MMVQ GEMV (dp4a; #1018). Null without integer-dot-product, or with <c>DOTLLM_VK_Q4_0_NATIVE=0</c>.</summary>
    public MatMulQ4_0MmvqKernel? MatMulQ4_0Mmvq { get; private set; }
    /// <summary>Dense native Q4_0 prefill GEMM on the 128x128x4 coopmat tile (#1018). Null without cooperative matrices / wave64.</summary>
    public MatMulQ4_0GemmCoopmatKernel? MatMulQ4_0GemmCoopmat { get; private set; }
    /// <summary>Portable packed Q4_0 GEMM fallback when cooperative matrices are unavailable.</summary>
    public MatMulQ4_0GemmF32Kernel? MatMulQ4_0Gemm { get; private set; }
    /// <summary>Dense native Q4_0 F32-in decode GEMV (#921): the decode arm on devices without integer dot product (no <see cref="MatMulQ4_0Mmvq"/>).</summary>
    public MatMulQ4_0GemvF32Kernel? MatMulQ4_0Gemv { get; private set; }
    // #921: the legacy-quant projection kernels the dense host (VulkanTransformerModel) already runs, so VulkanQwen3MoeHybridWeights can keep
    // Q4_1 / Q5_0 / Q5_1 projections packed instead of widening them to F32. Null only when the SPIR-V is missing (older spv cache) or, for
    // the dp4a / coopmat forms, when the device lacks the feature; the F32-in GEMV + tiled GEMM pair is the always-present correctness arm.
    /// <summary>Dense Q4_1 F32-in decode GEMV (#921).</summary>
    public MatMulQ4_0GemvF32Kernel? MatMulQ4_1Gemv { get; private set; }
    /// <summary>Dense Q4_1 tiled F32-in prefill GEMM (#921).</summary>
    public MatMulQ4_0GemmF32Kernel? MatMulQ4_1Gemm { get; private set; }
    /// <summary>Dense Q4_1 dp4a MMVQ decode GEMV on Q8_1 activations (#921); null without integer dot product.</summary>
    public MatMulQ4_0MmvqKernel? MatMulQ4_1Mmvq { get; private set; }
    /// <summary>Dense Q4_1 128x128x4 coopmat prefill GEMM (#921); null without cooperative matrices / wave64.</summary>
    public MatMulQ4_0GemmCoopmatKernel? MatMulQ4_1GemmCoopmat { get; private set; }
    // #2074: upstream ggml Q2_0 (18 B per 64 elements; the Q4_0 kernel classes' Q2_0 variants): F32-in GEMV, tiled GEMM, 128x128x4 coopmat GEMM.
    /// <summary>Dense Q2_0 F32-in decode GEMV (#2074).</summary>
    public MatMulQ4_0GemvF32Kernel? MatMulQ2_0Gemv { get; private set; }
    /// <summary>Dense Q2_0 tiled F32-in prefill GEMM (#2074).</summary>
    public MatMulQ4_0GemmF32Kernel? MatMulQ2_0Gemm { get; private set; }
    /// <summary>Dense Q2_0 128x128x4 coopmat prefill GEMM (#2074); null without cooperative matrices / wave64.</summary>
    public MatMulQ4_0GemmCoopmatKernel? MatMulQ2_0GemmCoopmat { get; private set; }
    /// <summary>Dense Q5_0 F32-in decode GEMV (#921).</summary>
    public MatMulQ5_0GemvF32Kernel? MatMulQ5_0Gemv { get; private set; }
    /// <summary>Dense Q5_0 tiled F32-in prefill GEMM (#921).</summary>
    public MatMulQ5_0GemmF32Kernel? MatMulQ5_0Gemm { get; private set; }
    /// <summary>Dense Q5_0 128x128x4 coopmat prefill GEMM (#921); null without cooperative matrices / wave64.</summary>
    public MatMulQ5_0GemmCoopmatKernel? MatMulQ5_0GemmCoopmat { get; private set; }
    /// <summary>Dense Q5_1 F32-in decode GEMV (#921; the #1600 kernel).</summary>
    public MatMulQ5_1GemvF32Kernel? MatMulQ5_1Gemv { get; private set; }
    /// <summary>Dense Q5_1 tiled F32-in prefill GEMM (#921; the #1600 kernel).</summary>
    public MatMulQ5_1GemmF32Kernel? MatMulQ5_1Gemm { get; private set; }
    /// <summary>Grouped coopmat Q5_1 prefill kernel (16-row tiles).</summary>
    public MoeGroupedMatmulLegacyQuantCoopmatKernel? MoeGroupedQ5_1 { get; private set; }
    /// <summary>Grouped coopmat Q8_0 prefill kernel (16-row tiles).</summary>
    public MoeGroupedMatmulLegacyQuantCoopmatKernel? MoeGroupedQ8_0 { get; private set; }
    private readonly Dictionary<string, MoeGroupedMatmulLegacyQuantCoopmatKernel> _q8Wide = new();
    /// <summary>#1354/#1353: the wide-tile Q8_0 grouped kernel for variant suffix <paramref name="variant"/> (<c>n32diet</c>, <c>n64diet</c>), or null.</summary>
    public MoeGroupedMatmulLegacyQuantCoopmatKernel? MoeGroupedQ8_0Wide(string variant) => _q8Wide.GetValueOrDefault(variant);
    /// <summary>16-row Q4_K grouped kernel, present only when <see cref="MoeGroupedQ4K"/> is the 32-row row-pair form: a layer whose down
    /// bank is legacy-quant (16-row tiles only) needs gate/up on the same 16-row tile list.</summary>
    public MoeGroupedMatmulKQuantCoopmatKernel? MoeGroupedQ4K16 { get; private set; }
    /// <summary>16-row Q5_K twin (#821): a layer with Q5_K gate/up and a legacy-quant (Q5_1/Q8_0) down - UD-Q4_K_XL layer 2 - shares one 16-row tile list. Present under the same condition as <see cref="MoeGroupedQ4K16"/>.</summary>
    public MoeGroupedMatmulKQuantCoopmatKernel? MoeGroupedQ5K16 { get; private set; }
    public MoeIndexedMatmulKQuantMmvqKernel? MoeMmvqQ6K { get; private set; }
    /// <summary>The iq1s grid for the IQ1_M expert kernels (#823), uploaded once per kernel set.</summary>
    internal Iq1Codebooks Iq1CodebooksOwned { get; private set; } = null!;
    private readonly Dictionary<MoeIqQuant, MoeIndexedMatmulIqMmvqKernel> _iqMmvq = new();
    private readonly Dictionary<MoeIqQuant, MoeGroupedMatmulIqCoopmatKernel> _iqGrouped = new();
    private readonly Dictionary<(MoeIqQuant, string), MoeGroupedMatmulIqCoopmatKernel> _iqGroupedVariants = new();

    /// <summary>#1348: the experimental grouped coopmat IQ kernel variant <paramref name="variant"/> for a bank of type <paramref name="qt"/>, or <c>null</c>.</summary>
    public MoeGroupedMatmulIqCoopmatKernel? MoeGroupedIqVariant(DotLLM.Core.Configuration.QuantizationType qt, string variant)
        => MoeIqFormats.FromQuantizationType(qt) is { } f && _iqGroupedVariants.TryGetValue((f, variant), out var kern) ? kern : null;

    /// <summary>#823: the indexed IQ-family MMVQ (dp4a) decode kernel serving a resident expert bank of <paramref name="qt"/>, or <c>null</c> (not an IQ bank type / no kernel / no integer-dot).</summary>
    public MoeIndexedMatmulIqMmvqKernel? MoeMmvqIq(DotLLM.Core.Configuration.QuantizationType qt)
        => MoeIqFormats.FromQuantizationType(qt) is { } f && _iqMmvq.TryGetValue(f, out var kern) ? kern : null;

    /// <summary>#823: the grouped coopmat IQ-family prefill kernel (16-row tiles; wave64 + cooperative matrix only), or <c>null</c>.</summary>
    public MoeGroupedMatmulIqCoopmatKernel? MoeGroupedIq(DotLLM.Core.Configuration.QuantizationType qt)
        => MoeIqFormats.FromQuantizationType(qt) is { } f && _iqGrouped.TryGetValue(f, out var kern) ? kern : null;
    public MatMulQ2KGemvF32Kernel MatMulQ2K { get; }
    public MatMulQ2KGemmF32Kernel MatMulQ2KGemm { get; }
    public MatMulQ3KGemvF32Kernel MatMulQ3K { get; }
    public MatMulQ3KGemmF32Kernel MatMulQ3KGemm { get; }
    public MatMulQ4KGemvF32Kernel MatMulQ4K { get; }
    public MatMulQ4KGemmF32Kernel MatMulQ4KGemm { get; }
    public MatMulQ5KGemvF32Kernel MatMulQ5K { get; }
    public MatMulQ5KGemmF32Kernel MatMulQ5KGemm { get; }
    public MatMulQ6KGemvF32Kernel MatMulQ6K { get; }
    public MatMulQ6KGemmF32Kernel MatMulQ6KGemm { get; }
    public MatMulIq4NlGemvF32Kernel MatMulIq4Nl { get; }
    public MatMulIq4NlGemmF32Kernel MatMulIq4NlGemm { get; }
    public MatMulIq4XsGemvF32Kernel MatMulIq4Xs { get; }
    public MatMulIq4XsGemmF32Kernel MatMulIq4XsGemm { get; }
    /// <summary>Shared IQ2 codebooks (3 grids + ksigns) backing all 6 IQ2 matmul kernels.</summary>
    public Iq2Codebooks Iq2Codebooks { get; }
    /// <summary>IQ2_XXS GEMV (decode).</summary>
    public MatMulIq2XxsGemvF32Kernel MatMulIq2Xxs { get; }
    /// <summary>IQ2_XXS GEMM (prefill).</summary>
    public MatMulIq2XxsGemmF32Kernel MatMulIq2XxsGemm { get; }
    /// <summary>IQ2_XS GEMV.</summary>
    public MatMulIq2XsGemvF32Kernel MatMulIq2Xs { get; }
    /// <summary>IQ2_XS GEMM.</summary>
    public MatMulIq2XsGemmF32Kernel MatMulIq2XsGemm { get; }
    /// <summary>IQ2_S GEMV.</summary>
    public MatMulIq2SGemvF32Kernel MatMulIq2S { get; }
    /// <summary>IQ2_S GEMM.</summary>
    public MatMulIq2SGemmF32Kernel MatMulIq2SGemm { get; }
    /// <summary>Shared IQ3 codebooks (IQ3_XXS 256×4 grid + IQ3_S 512×4 grid) backing all 4 IQ3 matmul kernels.</summary>
    public Iq3Codebooks Iq3Codebooks { get; }
    /// <summary>IQ3_XXS GEMV (decode).</summary>
    public MatMulIq3XxsGemvF32Kernel MatMulIq3Xxs { get; }
    /// <summary>IQ3_XXS GEMM (prefill).</summary>
    public MatMulIq3XxsGemmF32Kernel MatMulIq3XxsGemm { get; }
    /// <summary>IQ3_S GEMV.</summary>
    public MatMulIq3SGemvF32Kernel MatMulIq3S { get; }
    /// <summary>IQ3_S GEMM.</summary>
    public MatMulIq3SGemmF32Kernel MatMulIq3SGemm { get; }
    public MatMulIq1SGemvF32Kernel MatMulIq1S { get; }
    public MatMulIq1SGemmF32Kernel MatMulIq1SGemm { get; }
    /// <summary>PQ2_0 (PrismML Bonsai ternary) GEMV — decode.</summary>
    public MatMulPQ2_0GemvF32Kernel MatMulPQ2_0 { get; }
    /// <summary>PQ2_0 GEMM — prefill. Variant chosen per device by <c>PQ2_0GemmVariant.SelectFor</c>.</summary>
    public MatMulPQ2_0GemmF32Kernel MatMulPQ2_0Gemm { get; }
    /// <summary>PTQ1_0 (PrismML Bonsai dense-trit ternary) GEMV — decode.</summary>
    public MatMulPTQ1_0GemvF32Kernel MatMulPTQ1_0 { get; }
    /// <summary>PTQ1_0 small-n (2..8 column) GEMV for speculative verify (#2094).</summary>
    public MatMulPTQ1_0GemvMultiF32Kernel MatMulPTQ1_0Multi { get; }
    /// <summary>PTQ1_0 GEMM — prefill. Untiled correctness-first kernel (#436), not a tuned one.</summary>
    public MatMulPTQ1_0GemmF32Kernel MatMulPTQ1_0Gemm { get; }
    public MatMulF16GemvF32Kernel MatMulF16 { get; }
    public MatMulF16GemmF32Kernel MatMulF16Gemm { get; }
    public MatMulF16GemmCoopmatKernel? MatMulF16GemmCoopmat { get; }
    public MatMulBf16GemvF32Kernel MatMulBf16 { get; }
    public MatMulBf16GemmF32Kernel MatMulBf16Gemm { get; }
    /// <summary>Multi-column BF16 GEMV for 2..8-row batches (MTP verify, small stacked decode; issue #706). Null when its SPIR-V is absent.</summary>
    public MatMulBf16GemvMultiF32Kernel? MatMulBf16Multi { get; private set; }

    // ── Shared norms / attention / SwiGLU / Add ─────────────────────────────
    public RmsNormF32Kernel RmsNorm { get; }
    public RopeF32Kernel Rope { get; }

    /// <summary>
    /// Dense-YaRN rotation (issue #1101), or null when the model's RoPE has no active YaRN. Owned by this set once
    /// attached: <see cref="InvalidateAll"/> and <see cref="Dispose"/> cover it.
    /// </summary>
    public VulkanDenseYarnRope? YarnRope { get; private set; }

    /// <summary>Attaches (and takes ownership of) the model's YaRN rotation; null keeps the theta-derived <see cref="Rope"/>.</summary>
    /// <param name="yarnRope">The rotation, or null.</param>
    internal void AttachYarnRope(VulkanDenseYarnRope? yarnRope)
    {
        if (!ReferenceEquals(YarnRope, yarnRope))
            YarnRope?.Dispose();
        YarnRope = yarnRope;
    }

    /// <summary>
    /// Records the NeoX RoPE on Q and K: YaRN-ramped when <see cref="YarnRope"/> is attached, the theta-derived
    /// <see cref="Rope"/> otherwise. Every RoPE call site of a host that may carry YaRN goes through here, so none can
    /// silently keep the unscaled rotation (issue #1101).
    /// </summary>
    /// <param name="cmdBuf">Command buffer being recorded.</param>
    /// <param name="q">Q rows, <c>[seqLen, numHeads, headDim]</c>.</param>
    /// <param name="k">K rows, <c>[seqLen, numKvHeads, headDim]</c>.</param>
    /// <param name="positions">Per-row positions.</param>
    /// <param name="seqLen">Rows.</param>
    /// <param name="numHeads">Q heads to rotate.</param>
    /// <param name="numKvHeads">K heads to rotate.</param>
    /// <param name="headDim">Head width.</param>
    /// <param name="ropeDim">Rotated dims per head.</param>
    /// <param name="theta">RoPE base (used only without YaRN).</param>
    public void RecordRopeNeoX(nint cmdBuf, VulkanDevice.Buffer q, VulkanDevice.Buffer k, VulkanDevice.Buffer positions,
        int seqLen, int numHeads, int numKvHeads, int headDim, int ropeDim, float theta)
    {
        if (YarnRope is { } yarn)
        {
            yarn.Record(cmdBuf, q, k, positions, seqLen, numHeads, numKvHeads, headDim);
            return;
        }

        Rope.Record(cmdBuf, q, k, positions,
            seqLen: seqLen, numHeads: numHeads, numKvHeads: numKvHeads,
            headDim: headDim, ropeDim: ropeDim, theta: theta,
            variant: RopeF32Kernel.Variant.NeoX);
    }

    public AttentionF32Kernel Attention { get; }
    /// <summary>
    /// Optional Flash-Attention prefill kernel. Null when the SPV is missing,
    /// when the env-var opt-out is set, or when the model's head_dim exceeds
    /// the shader bound. Callers MUST route decode (seqQ == 1) and large
    /// head_dim to <see cref="Attention"/>.
    /// </summary>
    public VulkanFlashAttentionF32Kernel? FlashAttention { get; }
    /// <summary>
    /// Optional cooperative-matrix Flash-Attention prefill kernel with the hd256 pipeline (issue #685): preferred over
    /// <see cref="FlashAttention"/> for <c>seqQ &gt; 1</c> when it can dispatch the model's head_dim. Null when coopmat attention is
    /// disabled/unsupported, or when the hd256 SPIR-V is missing for a wide-head model.
    /// </summary>
    public VulkanFlashAttentionCoopmatKernel? FlashAttentionCoopmat { get; }
    /// <summary>
    /// Optional split-KV (Flash-Decoding) kernel for the decode path
    /// (seqQ == 1). Null when the SPVs are missing or the env-var opt-out
    /// is set; only used for shapes that actually split — which with the shipping
    /// defaults means every seqKv &gt;= 17 on a model with &lt;= 128 heads (issue
    /// #331), so only seqKv &lt;= 16 falls back to <see cref="Attention"/>. See
    /// <see cref="VulkanTransformerModel.DisableSplitDecodeEnvVar"/> for the
    /// threshold derivation and the ON-by-default evidence.
    /// </summary>
    public VulkanSplitKvAttentionKernel? SplitKvAttention { get; }

    /// <summary>
    /// The attention kernels for a narrow (F16) KV cache (issue #1102), or null until a host selects one with
    /// <see cref="EnsureNarrowKv"/>. Owned here so <see cref="InvalidateAll"/> and <see cref="Dispose"/> cover them.
    /// </summary>
    public VulkanNarrowKvAttentionKernels? NarrowKv { get; private set; }

    private VulkanDevice? _device;
    private string? _spvDir;

    /// <summary>Directory the compiled <c>.spv</c> modules are loaded from (the LoRA delta kernels load lazily from it, #2121).</summary>
    internal string SpvDir => _spvDir ?? throw new InvalidOperationException("The kernel registry has no SPIR-V directory.");

    /// <summary>
    /// Returns the narrow-KV kernels for <paramref name="storage"/>, building them on first use (issue #1102).
    /// </summary>
    /// <param name="storage">The narrow storage the host's caches use.</param>
    /// <param name="headDim">The model's per-head dimension (gates which prefill kernels are worth building).</param>
    /// <param name="tq">The TurboQuant layout for <see cref="VulkanKvStorage.Tq"/> (the set is rebuilt when it changes).</param>
    /// <returns>The kernel set.</returns>
    /// <exception cref="NotSupportedException">The storage has no narrow kernels, or this build lacks their SPIR-V.</exception>
    internal VulkanNarrowKvAttentionKernels EnsureNarrowKv(VulkanKvStorage storage, int headDim, DotLLM.Core.Attention.TurboQuantLayout? tq = null)
    {
        if (NarrowKv is { } existing && existing.Storage == storage && existing.Layout == tq) return existing;
        var made = VulkanNarrowKvAttentionKernels.Create(_device!, _spvDir!, headDim, storage, tq);
        if (_gqaDecode) made.SplitKvAttention?.EnableGqaByDefault();
        NarrowKv?.Dispose();
        NarrowKv = made;
        return made;
    }

    /// <summary>Gets or sets a value indicating whether <see cref="EnsureGqaFlash"/> returns null (an A/B and test switch).</summary>
    internal bool GqaFlashDisabled { get; set; }

    /// <summary>Gets the GQA-grouped prefill dispatches recorded so far, both KV formats.</summary>
    internal long GqaFlashDispatches => (_gqaFlashF32?.Dispatches ?? 0) + (_gqaFlashF16?.Dispatches ?? 0);

    private VulkanFlashAttentionGqaKernel? _gqaFlashF32;
    private VulkanFlashAttentionGqaKernel? _gqaFlashF16;
    private bool _gqaFlashF32Tried;
    private bool _gqaFlashF16Tried;

    /// <summary>
    /// Returns the GQA-grouped tiled prefill attention for <paramref name="storage"/> (issue #441), building it on first use, or null
    /// when it is disabled (<see cref="VulkanFlashAttentionGqaKernel.DisableEnvVar"/>, the flash opt-out), unavailable on this device,
    /// or not worth it for this head width: heads of 128 or less keep the per-head flash kernels, which serve them well.
    /// </summary>
    /// <param name="storage">The KV storage the host's cache uses.</param>
    /// <param name="headDim">The model's per-head dimension.</param>
    /// <returns>The kernel, or null.</returns>
    internal VulkanFlashAttentionGqaKernel? EnsureGqaFlash(VulkanKvStorage storage, int headDim)
    {
        if (GqaFlashDisabled) return null;
        if (headDim <= VulkanFlashAttentionF32Kernel.MaxHeadDim || headDim > VulkanFlashAttentionGqaKernel.MaxHeadDim) return null;
        bool f16 = storage == VulkanKvStorage.F16;
        if (f16 ? _gqaFlashF16Tried : _gqaFlashF32Tried) return f16 ? _gqaFlashF16 : _gqaFlashF32;
        VulkanFlashAttentionGqaKernel? made = VulkanTransformerModel.IsFlashAttentionDisabled()
            ? null
            : VulkanFlashAttentionGqaKernel.TryCreate(_device!, _spvDir!, storage,
                allowCoopmat: !VulkanTransformerModel.IsCoopmatAttentionDisabled());
        if (f16)
        {
            _gqaFlashF16 = made;
            _gqaFlashF16Tried = true;
        }
        else
        {
            _gqaFlashF32 = made;
            _gqaFlashF32Tried = true;
        }

        return made;
    }

    private bool _gqaDecode;

    /// <summary>
    /// Opts this host's split-KV decode kernels (the F32 set and any narrow set) into the GQA-grouped pass (issue #1102), which
    /// reads each cached K / V element once per KV head instead of once per query head. <c>DOTLLM_VULKAN_SPLITKV_GQA</c> still wins.
    /// </summary>
    internal void EnableGqaDecode()
    {
        _gqaDecode = true;
        SplitKvAttention?.EnableGqaByDefault();
        NarrowKv?.SplitKvAttention?.EnableGqaByDefault();
    }

    /// <summary>Test hook: forces the grouped decode pass on or off for every split-KV kernel of this set.</summary>
    /// <param name="on">Whether the grouped pass may run.</param>
    internal void SetGqaDecodeForTest(bool on)
    {
        _gqaDecode = on;
        if (SplitKvAttention is { } f32) f32.PreferGqa = on;
        if (NarrowKv?.SplitKvAttention is { } narrow) narrow.PreferGqa = on;
    }

    /// <summary>Split-KV attention with per-row query offsets for 2..8-row verify forwards (null when its SPIR-V is missing or split decode is disabled).</summary>
    public VulkanSplitKvRowsAttentionKernel? SplitKvRowsAttention { get; private set; }
    public SwiGluF32Kernel SwiGlu { get; }
    public AddKernel Add { get; }
    public SiluInplaceF32Kernel SiluInplace { get; }
    public Conv1dCausalF32Kernel Conv1dCausal { get; }

    // ── GDN-specific kernels ────────────────────────────────────────────────
    public GdnL2NormalizeHeadsF32Kernel GdnL2Normalize { get; }
    public GdnScanStepF32Kernel GdnScanStep { get; }
    public GdnScanMultiTokenF32Kernel GdnScanMultiToken { get; }
    public GdnPostScanGateF32Kernel GdnPostScanGate { get; }
    public GdnDecayF32Kernel GdnDecay { get; }
    public SigmoidInplaceF32Kernel SigmoidInplace { get; }

    // ── Full-attention sigmoid-gated multiply ───────────────────────────────
    public SigmoidGateMulF32Kernel SigmoidGateMul { get; }

    // ── MoE kernels ─────────────────────────────────────────────────────────
    public MoeTopKSoftmaxF32Kernel MoeTopkSoftmax { get; }
    public MoeBroadcastF32Kernel MoeBroadcast { get; }
    public MoeIndexedMatmulF32Kernel MoeIndexedMatmul { get; }
    /// <summary>Q6_K-resident MoE indexed matmul — used when a per-layer routed bank is uploaded as raw Q6_K
    /// (see <see cref="VulkanQwen3MoeMoeUpload.LayerBundle"/>'s per-bank quant types); enables resident MoE on
    /// Strix Halo for Qwen3.6-A3B-Q6_K_XL where the F32 layout would not fit.</summary>
    public MoeIndexedMatmulQ6_KF32Kernel MoeIndexedMatmulQ6K { get; }
    /// <summary>Q4_K-resident MoE indexed matmul — used when a per-layer routed bank is uploaded as raw Q4_K
    /// (see <see cref="VulkanQwen3MoeMoeUpload.LayerBundle"/>'s per-bank quant types); unblocks resident MoE on
    /// Strix Halo for the cached unsloth/Qwen3.6-35B-A3B-GGUF UD-Q4_K_XL checkpoint's gate/up banks.</summary>
    public MoeIndexedMatmulQ4_KF32Kernel MoeIndexedMatmulQ4K { get; }
    /// <summary>Q5_K-resident MoE indexed matmul — used when a per-layer routed bank is uploaded as raw Q5_K
    /// (see <see cref="VulkanQwen3MoeMoeUpload.LayerBundle"/>'s per-bank quant types); covers llama.cpp "UD"
    /// mixed-quant GGUFs whose down-projection bank quantizes to Q5_K while gate/up stay Q4_K (#372).</summary>
    public MoeIndexedMatmulQ5_KF32Kernel MoeIndexedMatmulQ5K { get; }
    /// <summary>Q4_K-resident MoE indexed matmul via dp4a (issue #383) — same routed-bank contract as
    /// <see cref="MoeIndexedMatmulQ4K"/> but activations are pre-quantized to Q8_1
    /// (<see cref="QuantizeQ8_1RowsActivations"/>) so every output cell runs an integer-dot dequant instead of
    /// scalar float, mirroring the dense <c>matmul_q4_k_mmq.comp</c> lever. Null when the device lacks
    /// <c>VK_KHR_shader_integer_dot_product</c> or the SPV is missing — callers fall back to
    /// <see cref="MoeIndexedMatmulQ4K"/>.</summary>
    public MoeIndexedMatmulQ4KMmqKernel? MoeIndexedMatmulQ4KMmq { get; }
    /// <summary>Row-wise F32-to-Q8_1 activation quantizer feeding <see cref="MoeIndexedMatmulQ4KMmq"/> and
    /// <see cref="MoeIndexedMatmulQ5KMmq"/> (shared kernel, different scratch buffers per call site — the
    /// quantizer itself is stateless). Same lifetime gating as those kernels (all three null together, all
    /// three non-null together).</summary>
    public QuantizeQ8_1RowsKernel? QuantizeQ8_1RowsActivations { get; }
    /// <summary>Q5_K-resident MoE indexed matmul via dp4a (issue #383 follow-up) — the down/W2 sibling of
    /// <see cref="MoeIndexedMatmulQ4KMmq"/>, feeding the cached unsloth/Qwen3.6-35B-A3B-GGUF UD-Q4_K_XL
    /// checkpoint's down-projection bank (Q5_K per #372). Null when the device lacks
    /// <c>VK_KHR_shader_integer_dot_product</c> or the SPV is missing — callers fall back to
    /// <see cref="MoeIndexedMatmulQ5K"/>.</summary>
    public MoeIndexedMatmulQ5KMmqKernel? MoeIndexedMatmulQ5KMmq { get; }
    public MoeWeightedScatterF32Kernel MoeWeightedScatter { get; }
    public MoeSigmoidGatedAddF32Kernel MoeSigmoidGatedAdd { get; }

    private VulkanQwen3MoeHybridKernels(
        MatMulF32Kernel matmul, MatMulQ8_0Kernel matmulQ8, MatMulQ8_0GemmKernel matmulQ8Gemm,
        MatMulQ8_0GemmCoopmatKernel? matmulQ8GemmCoopmat,
        MatMulQ2KGemvF32Kernel matmulQ2K, MatMulQ2KGemmF32Kernel matmulQ2KGemm,
        MatMulQ3KGemvF32Kernel matmulQ3K, MatMulQ3KGemmF32Kernel matmulQ3KGemm,
        MatMulQ4KGemvF32Kernel matmulQ4K, MatMulQ4KGemmF32Kernel matmulQ4KGemm,
        MatMulQ5KGemvF32Kernel matmulQ5K, MatMulQ5KGemmF32Kernel matmulQ5KGemm,
        MatMulQ6KGemvF32Kernel matmulQ6K, MatMulQ6KGemmF32Kernel matmulQ6KGemm,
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
        MatMulPQ2_0GemvF32Kernel matmulPQ2_0, MatMulPQ2_0GemmF32Kernel matmulPQ2_0Gemm,
        MatMulPTQ1_0GemvF32Kernel matmulPTQ1_0, MatMulPTQ1_0GemvMultiF32Kernel matmulPTQ1_0Multi, MatMulPTQ1_0GemmF32Kernel matmulPTQ1_0Gemm,
        MatMulF16GemvF32Kernel matmulF16, MatMulF16GemmF32Kernel matmulF16Gemm,
        MatMulF16GemmCoopmatKernel? matmulF16GemmCoopmat,
        MatMulBf16GemvF32Kernel matmulBf16, MatMulBf16GemmF32Kernel matmulBf16Gemm,
        RmsNormF32Kernel rmsnorm, RopeF32Kernel rope, AttentionF32Kernel attention,
        VulkanFlashAttentionF32Kernel? flashAttention,
        VulkanFlashAttentionCoopmatKernel? flashAttentionCoopmat,
        VulkanSplitKvAttentionKernel? splitKvAttention,
        SwiGluF32Kernel swiglu, AddKernel add, SiluInplaceF32Kernel silu, Conv1dCausalF32Kernel conv1d,
        GdnL2NormalizeHeadsF32Kernel gdnL2,
        GdnScanStepF32Kernel gdnScan, GdnScanMultiTokenF32Kernel gdnScanMulti,
        GdnPostScanGateF32Kernel gdnPost,
        GdnDecayF32Kernel gdnDecay, SigmoidInplaceF32Kernel sigmoidInplace,
        SigmoidGateMulF32Kernel sigmoidGateMul,
        MoeTopKSoftmaxF32Kernel moeTopk, MoeBroadcastF32Kernel moeBroadcast,
        MoeIndexedMatmulF32Kernel moeIndexedMatmul, MoeIndexedMatmulQ6_KF32Kernel moeIndexedMatmulQ6K,
        MoeIndexedMatmulQ4_KF32Kernel moeIndexedMatmulQ4K, MoeIndexedMatmulQ5_KF32Kernel moeIndexedMatmulQ5K,
        MoeIndexedMatmulQ4KMmqKernel? moeIndexedMatmulQ4KMmq, QuantizeQ8_1RowsKernel? quantizeQ8_1RowsActivations,
        MoeIndexedMatmulQ5KMmqKernel? moeIndexedMatmulQ5KMmq,
        MoeWeightedScatterF32Kernel moeWeightedScatter,
        MoeSigmoidGatedAddF32Kernel moeSigmoidGatedAdd)
    {
        MatMul = matmul; MatMulQ8 = matmulQ8; MatMulQ8Gemm = matmulQ8Gemm;
        MatMulQ8GemmCoopmat = matmulQ8GemmCoopmat;
        MatMulQ2K = matmulQ2K; MatMulQ2KGemm = matmulQ2KGemm;
        MatMulQ3K = matmulQ3K; MatMulQ3KGemm = matmulQ3KGemm;
        MatMulQ4K = matmulQ4K; MatMulQ4KGemm = matmulQ4KGemm;
        MatMulQ5K = matmulQ5K; MatMulQ5KGemm = matmulQ5KGemm;
        MatMulQ6K = matmulQ6K; MatMulQ6KGemm = matmulQ6KGemm;
        MatMulIq4Nl = matmulIq4Nl; MatMulIq4NlGemm = matmulIq4NlGemm;
        MatMulIq4Xs = matmulIq4Xs; MatMulIq4XsGemm = matmulIq4XsGemm;
        Iq2Codebooks = iq2Codebooks;
        MatMulIq2Xxs = matmulIq2Xxs; MatMulIq2XxsGemm = matmulIq2XxsGemm;
        MatMulIq2Xs = matmulIq2Xs; MatMulIq2XsGemm = matmulIq2XsGemm;
        MatMulIq2S = matmulIq2S; MatMulIq2SGemm = matmulIq2SGemm;
        Iq3Codebooks = iq3Codebooks;
        MatMulIq3Xxs = matmulIq3Xxs; MatMulIq3XxsGemm = matmulIq3XxsGemm;
        MatMulIq3S = matmulIq3S; MatMulIq3SGemm = matmulIq3SGemm;
        MatMulIq1S = matmulIq1S; MatMulIq1SGemm = matmulIq1SGemm;
        MatMulPQ2_0 = matmulPQ2_0; MatMulPQ2_0Gemm = matmulPQ2_0Gemm;
        MatMulPTQ1_0 = matmulPTQ1_0; MatMulPTQ1_0Multi = matmulPTQ1_0Multi; MatMulPTQ1_0Gemm = matmulPTQ1_0Gemm;
        MatMulF16 = matmulF16; MatMulF16Gemm = matmulF16Gemm;
        MatMulF16GemmCoopmat = matmulF16GemmCoopmat;
        MatMulBf16 = matmulBf16; MatMulBf16Gemm = matmulBf16Gemm;
        RmsNorm = rmsnorm; Rope = rope; Attention = attention;
        FlashAttention = flashAttention;
        FlashAttentionCoopmat = flashAttentionCoopmat;
        SplitKvAttention = splitKvAttention;
        SwiGlu = swiglu; Add = add; SiluInplace = silu; Conv1dCausal = conv1d;
        GdnL2Normalize = gdnL2;
        GdnScanStep = gdnScan; GdnScanMultiToken = gdnScanMulti;
        GdnPostScanGate = gdnPost;
        GdnDecay = gdnDecay; SigmoidInplace = sigmoidInplace;
        SigmoidGateMul = sigmoidGateMul;
        MoeTopkSoftmax = moeTopk; MoeBroadcast = moeBroadcast;
        MoeIndexedMatmul = moeIndexedMatmul; MoeIndexedMatmulQ6K = moeIndexedMatmulQ6K;
        MoeIndexedMatmulQ4K = moeIndexedMatmulQ4K; MoeIndexedMatmulQ5K = moeIndexedMatmulQ5K;
        MoeIndexedMatmulQ4KMmq = moeIndexedMatmulQ4KMmq; QuantizeQ8_1RowsActivations = quantizeQ8_1RowsActivations;
        MoeIndexedMatmulQ5KMmq = moeIndexedMatmulQ5KMmq;
        MoeWeightedScatter = moeWeightedScatter;
        MoeSigmoidGatedAdd = moeSigmoidGatedAdd;
    }

    /// <summary>
    /// Strict parse of <c>DOTLLM_VK_MOE_CM1_GATEUP</c> (#2239 P8): <c>0</c> or <c>1</c> is an explicit value that applies to every host; unset is the default (on, qwen4exp only);
    /// anything else warns on stderr and falls back to the default.
    /// </summary>
    internal static (bool On, bool Explicit) ParseCm1GateUp(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return (true, false);
        string t = raw.Trim();
        if (t is "0" or "1") return (t == "1", true);
        Console.Error.WriteLine($"[vulkan] DOTLLM_VK_MOE_CM1_GATEUP='{raw}' is not 0 or 1; using the default (on for qwen4exp, off elsewhere).");
        return (true, false);
    }

    /// <summary>
    /// Strict parse of <c>DOTLLM_VK_SHARED_CM1</c> (#2239 P4): <c>0</c>, <c>1</c> or <c>2</c> is an explicit mode that applies to every host; unset is the default (mode 2,
    /// qwen4exp only, the one host it was measured on); anything else warns on stderr and falls back to the default.
    /// </summary>
    /// <param name="raw">The raw environment value.</param>
    /// <returns>The mode and whether it was set explicitly.</returns>
    internal static (int Mode, bool Explicit) ParseSharedCm1(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return (2, false);
        string t = raw.Trim();
        if (t is "0" or "1" or "2") return (t[0] - '0', true);
        Console.Error.WriteLine($"[vulkan] DOTLLM_VK_SHARED_CM1='{raw}' is not 0, 1 or 2; using the default (2 on qwen4exp, off elsewhere).");
        return (2, false);
    }

    /// <param name="device">Device the pipelines are created on.</param>
    /// <param name="spvDir">Directory the compiled <c>.spv</c> shader modules are loaded from.</param>
    /// <param name="headDim">
    /// Attention head dimension, used for the same compile-time capability gate
    /// <see cref="VulkanTransformerModel"/> and <c>VulkanNemotronHTransformerModel</c> apply
    /// at construction: the flash and split-KV shaders bake in a maximum head_dim, so a model
    /// above that bound can never dispatch them and creating them only wastes pipelines,
    /// descriptor pools and device memory.
    /// <para>
    /// This is an alignment/resource fix, <b>not</b> a correctness fix — both models backed by
    /// these kernels already re-check <c>headDim &lt;= MaxHeadDim</c> at every dispatch site and
    /// fall back to the per-token attention kernel, so an over-bound head was never dispatched
    /// to a shader that could not represent it. The parameter is required (not defaulted) so a
    /// new call site cannot silently reintroduce the ungated construction.
    /// </para>
    /// </param>
    /// <param name="architecture">The model architecture; the #2239 P4 fused shared-expert kernels are created by default for <see cref="DotLLM.Core.Configuration.Architecture.Qwen4Exp"/> only.</param>
    public static VulkanQwen3MoeHybridKernels Create(VulkanDevice device, string spvDir, int headDim, DotLLM.Core.Configuration.Architecture architecture)
    {
        var matmul = MatMulF32Kernel.Create(device, spvDir);
        var matmulQ8 = MatMulQ8_0Kernel.Create(device, spvDir);
        var matmulQ8Gemm = MatMulQ8_0GemmKernel.Create(device, spvDir);
        MatMulQ8_0GemmCoopmatKernel? matmulQ8GemmCoopmat = null;
        if (device.HasCooperativeMatrix)
        {
            try { matmulQ8GemmCoopmat = MatMulQ8_0GemmCoopmatKernel.Create(device, spvDir); }
            catch (InvalidOperationException) { /* No usable Q8_0 tile shape — stay on scalar. */ }
        }
        var matmulQ2K = MatMulQ2KGemvF32Kernel.Create(device, spvDir);
        var matmulQ2KGemm = MatMulQ2KGemmF32Kernel.Create(device, spvDir);
        var matmulQ3K = MatMulQ3KGemvF32Kernel.Create(device, spvDir);
        var matmulQ3KGemm = MatMulQ3KGemmF32Kernel.Create(device, spvDir);
        var matmulQ4K = MatMulQ4KGemvF32Kernel.Create(device, spvDir);
        var matmulQ4KGemm = MatMulQ4KGemmF32Kernel.Create(device, spvDir);
        var matmulQ5K = MatMulQ5KGemvF32Kernel.Create(device, spvDir);
        var matmulQ5KGemm = MatMulQ5KGemmF32Kernel.Create(device, spvDir);
        var matmulQ6K = MatMulQ6KGemvF32Kernel.Create(device, spvDir);
        var matmulQ6KGemm = MatMulQ6KGemmF32Kernel.Create(device, spvDir);
        var matmulIq4Nl = MatMulIq4NlGemvF32Kernel.Create(device, spvDir);
        var matmulIq4NlGemm = MatMulIq4NlGemmF32Kernel.Create(device, spvDir);
        var matmulIq4Xs = MatMulIq4XsGemvF32Kernel.Create(device, spvDir);
        var matmulIq4XsGemm = MatMulIq4XsGemmF32Kernel.Create(device, spvDir);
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
        var matmulIq1S = MatMulIq1SGemvF32Kernel.Create(device, spvDir);
        var matmulIq1SGemm = MatMulIq1SGemmF32Kernel.Create(device, spvDir);
        // PQ2_0 GEMV + GEMM. Always created, same as the generic VulkanTransformerModel:
        // the GEMM variant is picked per device by PQ2_0GemmVariant.SelectFor, which falls
        // back to the register-blocked shader when cooperative matrix is unavailable.
        var matmulPQ2_0 = MatMulPQ2_0GemvF32Kernel.Create(device, spvDir);
        var matmulPQ2_0Gemm = MatMulPQ2_0GemmF32Kernel.Create(device, spvDir);
        var matmulPTQ1_0 = MatMulPTQ1_0GemvF32Kernel.Create(device, spvDir);
        var matmulPTQ1_0Multi = MatMulPTQ1_0GemvMultiF32Kernel.Create(device, spvDir);
        var matmulPTQ1_0Gemm = MatMulPTQ1_0GemmF32Kernel.Create(device, spvDir);
        var matmulF16 = MatMulF16GemvF32Kernel.Create(device, spvDir);
        var matmulF16Gemm = MatMulF16GemmF32Kernel.Create(device, spvDir);
        MatMulF16GemmCoopmatKernel? matmulF16GemmCoopmat = null;
        if (device.HasCooperativeMatrix)
        {
            try { matmulF16GemmCoopmat = MatMulF16GemmCoopmatKernel.Create(device, spvDir); }
            catch (InvalidOperationException) { /* No usable F16 tile shape — stay on scalar. */ }
        }
        var matmulBf16 = MatMulBf16GemvF32Kernel.Create(device, spvDir);
        var matmulBf16Gemm = MatMulBf16GemmF32Kernel.Create(device, spvDir);

        var rmsnorm = RmsNormF32Kernel.Create(device, spvDir);
        var rope = RopeF32Kernel.Create(device, spvDir);
        var attention = AttentionF32Kernel.Create(device, spvDir);
        // Same two-part gate as VulkanTransformerModel / VulkanNemotronHTransformerModel:
        // global env-var opt-out, plus the shaders' compile-time head_dim bound. Both models
        // backed by these kernels (Qwen3-MoE-Hybrid and Qwen3-Hybrid-Dense) were missing the
        // capability half here, so an over-bound model still paid to build pipelines it could
        // never dispatch. Their dispatch sites already re-check the same bound and fall back to
        // the per-token attention kernel, so no output was ever wrong — this is resource and
        // consistency alignment, not a correctness fix.
        VulkanFlashAttentionF32Kernel? flashAttention =
            VulkanAttentionFallbackDiagnostics.CreatePrefillFlashAttention(
                device, spvDir, headDim, "Qwen3Hybrid");
        // #685: coopmat FA for the wide-head (hd256) hybrids. Only kept when this instance can dispatch the model's head_dim
        // (an older SPV cache without the hd256 shader leaves SupportedMaxHeadDim at 128: keep the scalar kernel then).
        VulkanFlashAttentionCoopmatKernel? flashAttentionCoopmat =
            VulkanTransformerModel.IsFlashAttentionDisabled() || VulkanTransformerModel.IsCoopmatAttentionDisabled()
                || headDim > VulkanFlashAttentionCoopmatKernel.WideMaxHeadDim
                ? null
                : VulkanFlashAttentionCoopmatKernel.TryCreate(device, spvDir);
        if (flashAttentionCoopmat is not null && headDim > flashAttentionCoopmat.SupportedMaxHeadDim)
        {
            flashAttentionCoopmat.Dispose();
            flashAttentionCoopmat = null;
        }
        VulkanSplitKvAttentionKernel? splitKvAttention =
            VulkanTransformerModel.IsSplitDecodeDisabled() || headDim > VulkanSplitKvAttentionKernel.MaxHeadDim
                ? null
                : VulkanSplitKvAttentionKernel.TryCreate(device, spvDir);
        var swiglu = SwiGluF32Kernel.Create(device, spvDir);
        var add = AddKernel.Create(device, spvDir);
        var silu = SiluInplaceF32Kernel.Create(device, spvDir);
        var conv1d = Conv1dCausalF32Kernel.Create(device, spvDir);

        var gdnL2 = GdnL2NormalizeHeadsF32Kernel.Create(device, spvDir);
        var gdnScan = GdnScanStepF32Kernel.Create(device, spvDir);
        var gdnScanMulti = GdnScanMultiTokenF32Kernel.Create(device, spvDir);
        var gdnPost = GdnPostScanGateF32Kernel.Create(device, spvDir);
        var gdnDecay = GdnDecayF32Kernel.Create(device, spvDir);
        var sigmoidInplace = SigmoidInplaceF32Kernel.Create(device, spvDir);
        var sigGateMul = SigmoidGateMulF32Kernel.Create(device, spvDir);

        var moeTopk = MoeTopKSoftmaxF32Kernel.Create(device, spvDir);
        var moeBroadcast = MoeBroadcastF32Kernel.Create(device, spvDir);
        var moeIndexed = MoeIndexedMatmulF32Kernel.Create(device, spvDir);
        var moeIndexedQ6K = MoeIndexedMatmulQ6_KF32Kernel.Create(device, spvDir);
        var moeIndexedQ4K = MoeIndexedMatmulQ4_KF32Kernel.Create(device, spvDir);
        var moeIndexedQ5K = MoeIndexedMatmulQ5_KF32Kernel.Create(device, spvDir);
        // #383: dp4a MoE indexed matmul + its Q8_1 activation quantizer. Both null
        // together when the device lacks integer-dot-product support or the SPVs
        // are missing (older builds) -- the F32 scalar kernel above stays the
        // fallback either way.
        var moeIndexedQ4KMmq = MoeIndexedMatmulQ4KMmqKernel.TryCreate(device, spvDir);
        var quantizeQ8_1Rows = moeIndexedQ4KMmq is not null
            ? QuantizeQ8_1RowsKernel.TryCreate(device, spvDir)
            : null;
        // #383 follow-up: the down/W2 Q5_K sibling, same quantizer, same gating.
        var moeIndexedQ5KMmq = quantizeQ8_1Rows is not null
            ? MoeIndexedMatmulQ5KMmqKernel.TryCreate(device, spvDir)
            : null;
        if (quantizeQ8_1Rows is null)
        {
            // Keep the "both/all null together" invariant documented on the properties:
            // if the quantizer SPV is missing even though an MMQ kernel loaded, don't
            // leave a half-wired dp4a path -- fall back entirely to F32.
            moeIndexedQ4KMmq?.Dispose();
            moeIndexedQ4KMmq = null;
            moeIndexedQ5KMmq?.Dispose();
            moeIndexedQ5KMmq = null;
        }
        var moeScatter = MoeWeightedScatterF32Kernel.Create(device, spvDir);
        var moeSigmoidGatedAdd = MoeSigmoidGatedAddF32Kernel.Create(device, spvDir);
        MoeSharedGateAddF32Kernel? moeSharedGateAdd = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_SHARED_GATE_FUSED") != "0"
            && File.Exists(Path.Combine(spvDir, "moe_shared_gate_add_f32.spv")) ? MoeSharedGateAddF32Kernel.Create(device, spvDir) : null;

        var matmulBf16Multi = File.Exists(Path.Combine(spvDir, "matmul_bf16_gemv_multi_f32.spv"))
            ? MatMulBf16GemvMultiF32Kernel.Create(device, spvDir) : null;

        var kernels = new VulkanQwen3MoeHybridKernels(
            matmul, matmulQ8, matmulQ8Gemm, matmulQ8GemmCoopmat,
            matmulQ2K, matmulQ2KGemm,
            matmulQ3K, matmulQ3KGemm,
            matmulQ4K, matmulQ4KGemm,
            matmulQ5K, matmulQ5KGemm,
            matmulQ6K, matmulQ6KGemm,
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
            matmulPQ2_0, matmulPQ2_0Gemm,
            matmulPTQ1_0, matmulPTQ1_0Multi, matmulPTQ1_0Gemm,
            matmulF16, matmulF16Gemm, matmulF16GemmCoopmat,
            matmulBf16, matmulBf16Gemm,
            rmsnorm, rope, attention, flashAttention, flashAttentionCoopmat, splitKvAttention, swiglu, add, silu, conv1d,
            gdnL2, gdnScan, gdnScanMulti, gdnPost,
            gdnDecay, sigmoidInplace,
            sigGateMul,
            moeTopk, moeBroadcast, moeIndexed, moeIndexedQ6K, moeIndexedQ4K, moeIndexedQ5K,
            moeIndexedQ4KMmq, quantizeQ8_1Rows, moeIndexedQ5KMmq, moeScatter, moeSigmoidGatedAdd);
        kernels.SplitKvRowsAttention = splitKvAttention is null ? null : VulkanSplitKvRowsAttentionKernel.TryCreate(device, spvDir);
        kernels._device = device;
        kernels._spvDir = spvDir;
        kernels.Iq1CodebooksOwned = Iq1Codebooks.Create(device);   // #823: grid for the IQ1_M expert kernels
        kernels.MoeSharedGateAdd = moeSharedGateAdd;
        kernels.MatMulBf16Multi = matmulBf16Multi;
        kernels.MatMulF32Multi = MatMulF32GemvMultiKernel.TryCreate(device, spvDir);
        kernels.MatMulF16Multi = MatMulF16GemvMultiKernel.TryCreate(device, spvDir);
        kernels.MatMulQ8Multi = MatMulQ8_0GemvMultiKernel.TryCreate(device, spvDir, Q8RowsPerWorkgroup,
            RowsFromEnv("DOTLLM_VK_Q8_ROWS_MULTI", 4), RowsFromEnv("DOTLLM_VK_Q8_ROWS_WIDE", 4));
        // #1220 (supersedes #1193's Q4_K_R4): NR rows per workgroup share the activation loads; deterministic, and also the qwen35 decode GEMV.
        kernels.MatMulQ4KMulti = MatMulQuantGemvMultiKernel.TryCreate(device, spvDir, QuantGemvMultiFormat.Q4_K, Q4KRowsPerWorkgroup,
            RowsFromEnv("DOTLLM_VK_Q4K_ROWS_MULTI", 4), RowsFromEnv("DOTLLM_VK_Q4K_ROWS_WIDE", 4), Q4KRowsByColumns());
        if (kernels.MatMulQ4KMulti is { } q4kMulti) q4kMulti.PadOddColumns = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4K_PADODD") == "1";   // #1511: the pipelined shader has no 5/7-column cliff, so padding only adds work
        kernels.MatMulQ5KMulti = MatMulQuantGemvMultiKernel.TryCreate(device, spvDir, QuantGemvMultiFormat.Q5_K);
        kernels.MatMulQ6KMulti = MatMulQuantGemvMultiKernel.TryCreate(device, spvDir, QuantGemvMultiFormat.Q6_K);
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_Q6K_ROWS_DECODE") != "0")
            kernels.MatMulQ6KRows = MatMulQuantGemvMultiKernel.TryCreate(device, spvDir, QuantGemvMultiFormat.Q6_K_Rows,
                RowsFromEnv("DOTLLM_VK_Q6K_ROWS", 2), RowsFromEnv("DOTLLM_VK_Q6K_ROWS_MULTI", 4), RowsFromEnv("DOTLLM_VK_Q6K_ROWS_WIDE", 4));
        kernels.MatMulQ6KMultiR2 = MatMulQuantGemvMultiKernel.TryCreate(device, spvDir, QuantGemvMultiFormat.Q6_K_R2);
        kernels.MatMulIq4XsMulti = MatMulQuantGemvMultiKernel.TryCreate(device, spvDir, QuantGemvMultiFormat.IQ4_XS);
        kernels.MatMulIq3SMulti = MatMulQuantGemvMultiKernel.TryCreate(device, spvDir, QuantGemvMultiFormat.IQ3_S);
        kernels.MatMulQ8MmvqMulti = MatMulQ8_0MmvqMultiKernel.TryCreate(device, spvDir);
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_GDN_CONV_FUSED") != "0" && GdnConvSiluF32Kernel.IsSupportedOn(spvDir))
            kernels.GdnConvSilu = GdnConvSiluF32Kernel.Create(device, spvDir);
        if (Lfm2ShortConvF32Kernel.IsSupportedOn(spvDir))
            kernels.Lfm2ShortConv = Lfm2ShortConvF32Kernel.Create(device, spvDir);
        kernels.MoeTopkSigmoid = MoeTopKSigmoidBiasF32Kernel.Create(device, spvDir);

        // Opt-outs are the same env vars the dense VulkanTransformerModel honours (kernel-level LEGACY vars are inside IsSupportedOn).
        if (Environment.GetEnvironmentVariable(VulkanTransformerModel.DisableQ2KCoopmatEnvVar) != "1" && MatMulQ2KGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            kernels.MatMulQ2KGemmCoopmat = MatMulQ2KGemmCoopmatKernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable(VulkanTransformerModel.DisableQ3KCoopmatEnvVar) != "1" && MatMulQ3KGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            kernels.MatMulQ3KGemmCoopmat = MatMulQ3KGemmCoopmatKernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable(VulkanTransformerModel.DisableQ4KCoopmatEnvVar) != "1" && MatMulQ4KGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            kernels.MatMulQ4KGemmCoopmat = MatMulQ4KGemmCoopmatKernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable(VulkanTransformerModel.DisableQ5KCoopmatEnvVar) != "1" && MatMulQ5KGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            kernels.MatMulQ5KGemmCoopmat = MatMulQ5KGemmCoopmatKernel.Create(device, spvDir);
        // #1226: opt-in (DOTLLM_VK_MMQ_CM1_DENSE=1). Measured on the 8060S (Qwen3.8-27B pp512): 300 tok/s against 335-348 for the F16
        // coopmat GEMM, whose 128x128 tile already runs these shapes at 17-20 TFLOP/s; the MoE grouped form is where the int8 path wins.
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_MMQ_CM1_DENSE") == "1")
        {
            kernels.MatMulQ8MmqCm1 = MatMulMmqCm1Kernel.TryCreate(device, spvDir, DotLLM.Core.Configuration.QuantizationType.Q8_0);
            kernels.MatMulQ4KMmqCm1 = MatMulMmqCm1Kernel.TryCreate(device, spvDir, DotLLM.Core.Configuration.QuantizationType.Q4_K);
        }
        // #2239 P4: independent of the dense switch above (DOTLLM_VK_MMQ_CM1_DENSE=1 must not silently drop the fused shared-expert kernel). Created only for a mode
        // that can run: the default (unset env) is qwen4exp only, an explicit DOTLLM_VK_SHARED_CM1 0/1/2 applies to every host. Mode 1 needs the plain GEMM,
        // mode 2 the fused kernel (and keeps the plain GEMM for the LoRA fallback).
        {
            var (sharedMode, sharedExplicit) = ParseSharedCm1(Environment.GetEnvironmentVariable("DOTLLM_VK_SHARED_CM1"));
            int create = sharedExplicit || architecture == DotLLM.Core.Configuration.Architecture.Qwen4Exp ? sharedMode : 0;
            if (create >= 1) kernels.SharedQ8MmqCm1 = MatMulMmqCm1Kernel.TryCreate(device, spvDir, DotLLM.Core.Configuration.QuantizationType.Q8_0);
            if (create >= 2) kernels.SharedGateUpSwiGluCm1 = MatMulMmqCm1Kernel.TryCreateGateUpSwiGlu(device, spvDir);
        }
        if (kernels.MatMulQ8MmqCm1 is not null || kernels.MatMulQ4KMmqCm1 is not null)
        {
            kernels.QuantizeQ8_1RowsCm1 = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir);
            if (kernels.QuantizeQ8_1RowsCm1 is null)
            {
                kernels.MatMulQ8MmqCm1?.Dispose(); kernels.MatMulQ8MmqCm1 = null;
                kernels.MatMulQ4KMmqCm1?.Dispose(); kernels.MatMulQ4KMmqCm1 = null;
            }
        }
        if (Environment.GetEnvironmentVariable(VulkanTransformerModel.DisableQ6KCoopmatEnvVar) != "1" && MatMulQ6KGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            kernels.MatMulQ6KGemmCoopmat = MatMulQ6KGemmCoopmatKernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable(VulkanTransformerModel.DisableIq4XsCoopmatEnvVar) != "1" && MatMulIq4XsGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            kernels.MatMulIq4XsGemmCoopmat = MatMulIq4XsGemmCoopmatKernel.Create(device, spvDir);
        // #1149: the dense host's dp4a MMQ prefill GEMMs (same creation gate as VulkanTransformerModel: integer dot + DOTLLM_VULKAN_DISABLE_MMQ).
        if (Environment.GetEnvironmentVariable(HybridPrefillMmqEnvVar) != "0" && !VulkanTransformerModel.IsMmqDisabled() && device.HasIntegerDotProduct
            && QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) is { } mmqRows)
        {
            kernels.MatMulQ8Mmq = MatMulQ8_0MmqKernel.TryCreate(device, spvDir);
            kernels.MatMulQ2KMmq = MatMulQ2KMmqKernel.TryCreate(device, spvDir);
            kernels.MatMulQ3KMmq = MatMulQ3KMmqKernel.TryCreate(device, spvDir);
            kernels.MatMulQ4KMmq = MatMulQ4KMmqKernel.TryCreate(device, spvDir);
            if (kernels.MatMulQ4KMmq is not null)
                Console.Error.WriteLine($"[vulkan] Q4_K dp4a prefill GEMM (dense): {kernels.MatMulQ4KMmq.ShaderName} (vendor 0x{device.VendorId:X4}; {MatMulQ4KMmqKernel.L128EnvVar}=0/1 overrides)");
            kernels.MatMulQ5KMmq = MatMulQ5KMmqKernel.TryCreate(device, spvDir);
            kernels.MatMulQ6KMmq = MatMulQ6KMmqKernel.TryCreate(device, spvDir);
            kernels.MatMulIq4XsMmq = MatMulIq4XsMmqKernel.TryCreate(device, spvDir);
            kernels.MatMulIq4NlMmq = MatMulIq4NlMmqKernel.TryCreate(device, spvDir);
            bool any = kernels.MatMulQ8Mmq is not null || kernels.MatMulQ2KMmq is not null || kernels.MatMulQ3KMmq is not null
                || kernels.MatMulQ4KMmq is not null || kernels.MatMulQ5KMmq is not null || kernels.MatMulQ6KMmq is not null
                || kernels.MatMulIq4XsMmq is not null || kernels.MatMulIq4NlMmq is not null;
            if (any) kernels.QuantizeQ8_1RowsMmq = mmqRows; else mmqRows.Dispose();
        }
        // #2465 (T1): the grouped-prefill glue (expert offsets, tile list, gather / scatter) uses neither cooperative matrix nor subgroup operations,
        // so it is created when EITHER the coopmat grouped kernels or the dp4a grouped MMQ kernels (#986, integer dot only) exist. Before #2465 it
        // sat inside the coopmat gate and a dp4a-only device (Intel Arc) never reached the grouped MMQ path: every routed row re-read its expert.
        // The glue is created BEFORE the coopmat kernels because their row-pair choice reads MoeBuildTileList.
        bool groupedOn = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_GROUPED") != "0";
        bool coopGrouped = groupedOn
            && MoeGroupedMatmulKQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q4_K)
            && MoeGroupedMatmulKQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q5_K);
        bool mmqGroupedOn = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_GROUPED_MMQ") != "0";
        bool mmqGrouped = groupedOn && mmqGroupedOn
            && (MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q4_K)
                || MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q5_K)
                || MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q6_K)
                || MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Iq4Xs));
        if (coopGrouped || mmqGrouped)
        {
            kernels.MoeExpertOffsets = MoeExpertOffsetsKernel.Create(device, spvDir);
            if (Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_INDIRECT_TILES") != "0" && MoeBuildTileListKernel.IsSupportedOn(spvDir))
                kernels.MoeBuildTileList = MoeBuildTileListKernel.Create(device, spvDir);
            if (VulkanQwen3MoeHybridTransformerModel.MoeTileSplit)   // #2239 prefill-B: only when the (measured-neutral) A/B switch is on at load
            {
                kernels.MoeBuildTileListSplit = MoeBuildTileListSplitKernel.TryCreate(device, spvDir);
            }
            if (Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_FUSED_GLUE") != "0"
                && MoeExpandGatherGroupF32Kernel.IsSupportedOn(spvDir) && MoeWeightedScatterGroupedF32Kernel.IsSupportedOn(spvDir))
            {
                kernels.MoeExpandGatherGroup = MoeExpandGatherGroupF32Kernel.Create(device, spvDir);
                kernels.MoeWeightedScatterGrouped = MoeWeightedScatterGroupedF32Kernel.Create(device, spvDir);
            }
            kernels.MoeExpandGroupByExpert = MoeExpandGroupByExpertF32Kernel.Create(device, spvDir);
            kernels.MoeUngroupScatter = MoeUngroupScatterF32Kernel.Create(device, spvDir);
        }
        if (coopGrouped)
        {
            // Row-pair shaders (issue #691): one workgroup covers 32 token rows of an expert and dequantises each weight super-block once
            // for both 16-row tiles. They need the indirect tile list (built with 32-row tiles) and ONE tile list serves gate/up (Q4_K) and
            // down (Q5_K/Q6_K), so it is all-or-nothing. DOTLLM_VK_MOE_ROWPAIR=0 opts out.
            bool rowPair = kernels.MoeBuildTileList is not null
                && Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROWPAIR") != "0"
                && File.Exists(Path.Combine(spvDir, "moe_grouped_matmul_q4_k_coopmat_m64r2.spv"))
                && File.Exists(Path.Combine(spvDir, "moe_grouped_matmul_q5_k_coopmat_m64r2.spv"))
                && File.Exists(Path.Combine(spvDir, "moe_grouped_matmul_q6_k_coopmat_m64r2.spv"));
            var q4 = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q4_K, rowPair: rowPair);
            var q5 = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q5_K, rowPair: rowPair);
            MoeGroupedMatmulKQuantCoopmatKernel? q6 = MoeGroupedMatmulKQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q6_K)
                ? MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q6_K, rowPair: rowPair) : null;
            if (rowPair && (q4.RowTile != q5.RowTile || (q6 is not null && q6.RowTile != q4.RowTile)))
            {
                // A kernel fell back to the 16-row shader (e.g. wave32): rebuild everything on the 16-row form so one tile list fits all.
                q4.Dispose(); q5.Dispose(); q6?.Dispose();
                q4 = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q4_K);
                q5 = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q5_K);
                q6 = MoeGroupedMatmulKQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q6_K)
                    ? MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q6_K) : null;
            }
            kernels.MoeGroupedQ4K = q4;
            kernels.MoeGroupedQ5K = q5;
            kernels.MoeGroupedQ6K = q6;
            // #849: legacy-quant grouped down kernels (16-row tiles). They need the indirect tile list (the legacy grid is Q4_K-agnostic too,
            // but keeping one gate keeps the all-or-nothing invariant simple).
            if (MoeGroupedMatmulLegacyQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedLegacyQuant.Q5_1))
                kernels.MoeGroupedQ5_1 = MoeGroupedMatmulLegacyQuantCoopmatKernel.Create(device, spvDir, MoeGroupedLegacyQuant.Q5_1);
            if (MoeGroupedMatmulLegacyQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedLegacyQuant.Q8_0))
                kernels.MoeGroupedQ8_0 = MoeGroupedMatmulLegacyQuantCoopmatKernel.Create(device, spvDir, MoeGroupedLegacyQuant.Q8_0);
            foreach (var wv in MoeGroupedMatmulLegacyQuantCoopmatKernel.WideVariants)
                if (MoeGroupedMatmulLegacyQuantCoopmatKernel.IsVariantSupportedOn(device, spvDir, MoeGroupedLegacyQuant.Q8_0, wv))
                    kernels._q8Wide[wv] = MoeGroupedMatmulLegacyQuantCoopmatKernel.Create(device, spvDir, MoeGroupedLegacyQuant.Q8_0, wv);
            // #823: grouped IQ kernels (16-row tiles). DOTLLM_VK_MOE_IQ_GROUPED=0 leaves IQ banks on the MMVQ path for every row count.
            if (Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_IQ_GROUPED") != "0")
            {
                foreach (var f in Enum.GetValues<MoeIqQuant>())
                    if (MoeGroupedMatmulIqCoopmatKernel.IsSupportedOn(device, spvDir, f))
                        kernels._iqGrouped[f] = MoeGroupedMatmulIqCoopmatKernel.Create(device, spvDir, f, iq3Codebooks, iq2Codebooks, kernels.Iq1CodebooksOwned);
                // #1348: experimental variants (IQ3_S / IQ4_XS / IQ4_NL), selected per layer call by DOTLLM_VK_MOE_IQ_VARIANT.
                foreach (var f in Enum.GetValues<MoeIqQuant>())
                    foreach (var v in MoeGroupedMatmulIqCoopmatKernel.Variants)
                        if (MoeGroupedMatmulIqCoopmatKernel.IsVariantSupportedOn(device, spvDir, f, v))
                            kernels._iqGroupedVariants[(f, v)] = MoeGroupedMatmulIqCoopmatKernel.Create(device, spvDir, f, iq3Codebooks, iq2Codebooks, kernels.Iq1CodebooksOwned, variant: v);
            }
            if ((kernels.MoeGroupedQ5_1 is not null || kernels.MoeGroupedQ8_0 is not null || kernels._iqGrouped.Count > 0) && q4.RowTile != 16)
            {
                kernels.MoeGroupedQ4K16 = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q4_K);
                if (q5.RowTile != 16) kernels.MoeGroupedQ5K16 = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q5_K);
            }
        }
        // #986: dp4a grouped MMQ kernels (preferred over coopmat when available). DOTLLM_VK_MOE_GROUPED_MMQ=0 disables.
        if (mmqGroupedOn)
        {
            if (MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q4_K))
                kernels.MoeGroupedQ4KMmq = MoeGroupedMatmulKQuantMmqKernel.Create(device, spvDir, MoeGroupedKQuant.Q4_K);
            if (VulkanQwen3MoeHybridTransformerModel.MoeTileSplit) kernels.MoeGroupedQ4KMmq?.EnsureSixteenRow(spvDir);   // #2239 prefill-B (A/B switch on at load)
            if (MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q5_K))
                kernels.MoeGroupedQ5KMmq = MoeGroupedMatmulKQuantMmqKernel.Create(device, spvDir, MoeGroupedKQuant.Q5_K);
            if (VulkanQwen3MoeHybridTransformerModel.MoeTileSplit) kernels.MoeGroupedQ5KMmq?.EnsureSixteenRow(spvDir);   // #2239 prefill-B (A/B switch on at load)
            // #2467: Q6_K banks (Qwen4-35B-A3B class C down). The shipped form has no 16-row twin; the Intel l128 form (#2486) does,
            // so on Intel a Q6_K layer can take the prefill-B split too (EnsureSixteenRow returns false elsewhere).
            if (MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q6_K))
                kernels.MoeGroupedQ6KMmq = MoeGroupedMatmulKQuantMmqKernel.Create(device, spvDir, MoeGroupedKQuant.Q6_K);
            if (VulkanQwen3MoeHybridTransformerModel.MoeTileSplit) kernels.MoeGroupedQ6KMmq?.EnsureSixteenRow(spvDir);
            if (MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Iq4Xs))
                kernels.MoeGroupedIq4XsMmq = MoeGroupedMatmulKQuantMmqKernel.Create(device, spvDir, MoeGroupedKQuant.Iq4Xs);
            kernels.SwiGluQuantizeRows = SwiGluQuantizeRowsKernel.TryCreate(device, spvDir);
            if (kernels.MoeGroupedQ4KMmq is not null && VulkanQwen3MoeHybridTransformerModel.Cm1GateUp
                && (VulkanQwen3MoeHybridTransformerModel.Cm1GateUpExplicit || architecture == Architecture.Qwen4Exp))   // #2239 P8: qwen4exp default-on; other hosts only on an explicit =1
            {
                kernels.MoeGroupedQ4KCm1N32 = MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantizationType.Q4_K, grouped: true, rowTile: 32);
                kernels.MoeGroupedQ4KCm1N64 = MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantizationType.Q4_K, grouped: true, rowTile: 64);
            }
            if (MoeExpandGatherGroupQ8_1Kernel.IsSupportedOn(spvDir))
                kernels.MoeExpandGatherGroupQ8_1 = MoeExpandGatherGroupQ8_1Kernel.Create(device, spvDir);
        }
        if (File.Exists(Path.Combine(spvDir, "moe_indexed_matmul_q5_1_f32.spv")))
            kernels.MoeIndexedMatmulQ5_1 = MoeIndexedMatmulQ5_1F32Kernel.Create(device, spvDir);
        if (File.Exists(Path.Combine(spvDir, "moe_indexed_matmul_q8_0_f32.spv")))
            kernels.MoeIndexedMatmulQ8_0 = MoeIndexedMatmulQ8_0F32Kernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_DEINTERLEAVE") != "0")
        {
            kernels.GdnQkvSplit = DeinterleaveF32Kernel.TryCreate(device, spvDir, DeinterleaveF32Kernel.Kind.GdnQkvSplit);
            kernels.QGateDeinterleave = DeinterleaveF32Kernel.TryCreate(device, spvDir, DeinterleaveF32Kernel.Kind.QGateDeinterleave);
        }
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_MMVQ") != "0")
        {
            kernels.MoeMmvqQ4K = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q4_K);
            if (File.Exists(Path.Combine(spvDir, "moe_scatter_gated_add_decode_f32.spv")))
                kernels.MoeScatterGatedAddDecode = MoeScatterGatedAddDecodeF32Kernel.Create(device, spvDir);
            // Multi-row variants (#876): measured best at NR = 2 for the ALU-heavy Q4_K gate/up and NR = 4 for the Q5_1 down;
            // DOTLLM_VK_MOE_MR=<n> forces n for both, DOTLLM_VK_MOE_MR=0 disables them.
            int moeMrEnv = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_MR"), out int mrv) ? mrv : -1;
            if (moeMrEnv != 0 && moeMrEnv != 1)
            {
                kernels.MoeMmvqQ4KMr = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q4_K, moeMrEnv > 1 ? moeMrEnv : 2);
                kernels.MoeMmvqQ5_1Mr = MoeIndexedMatmulQ5_1MmvqKernel.TryCreate(device, spvDir, moeMrEnv > 1 ? moeMrEnv : 4);
            }
            if (Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_Q8_MMVQ") != "0")
                kernels.MatMulQ8Mmvq = MatMulQ8_0MmvqKernel.TryCreate(device, spvDir);
                kernels.MatMulQ8MmvqWideRows = MatMulQ8_0MmvqWideKernel.TryCreate(device, spvDir, rows: 4, ksplit: 1);
                kernels.MatMulQ8MmvqWideKSplit = MatMulQ8_0MmvqWideKernel.TryCreate(device, spvDir, rows: 1, ksplit: 4);
            if (Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_DECODE_FUSED") != "0")
            {
                kernels.RmsNormQuantizeFused = RmsNormQuantizeQ8_1FusedKernel.TryCreate(device, spvDir);
                kernels.SwiGluQuantizeFused = SwiGluQuantizeQ8_1FusedKernel.TryCreate(device, spvDir);
            }
            kernels.MoeMmvqQ5K = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q5_K);
            kernels.MoeQ5KDownF32In = MoeIndexedMatmulQ5KF32InSwigluKernel.TryCreate(device, spvDir,
                int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_Q5K_F32IN_NR"), out int f32InNr) && f32InNr >= 1 ? f32InNr : 4);   // #2239 D1
            kernels.GrDownInjectPair = MatMulQ8_0F32InPairKernel.TryCreate(device, spvDir);   // #2239 D2
            // #2239 V2: Q5_K / Q6_K multi-row variants. DOTLLM_VK_MOE_KMR=<n> forces NR (default 2), =0/1 disables.
            int kMrEnv = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_KMR"), out int kmv) ? kmv : -1;
            if (kMrEnv != 0 && kMrEnv != 1)
            {
                kernels.MoeMmvqQ5KMr = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q5_K, kMrEnv > 1 ? kMrEnv : 2);
                kernels.MoeMmvqQ5KMrVec = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q5_K, kMrEnv > 1 ? kMrEnv : 2, vectorized: true);
                kernels.MoeMmvqQ6KMr = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q6_K, kMrEnv > 1 ? kMrEnv : 2);
            }
            kernels.MoeMmvqQ5_1 = MoeIndexedMatmulQ5_1MmvqKernel.TryCreate(device, spvDir);
            kernels.MoeMmvqQ8_0 = MoeIndexedMatmulQ8_0MmvqKernel.TryCreate(device, spvDir);
            if (VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled)
            {
                kernels.MatMulQ4_0Mmvq = MatMulQ4_0MmvqKernel.TryCreate(device, spvDir);
                if (File.Exists(Path.Combine(spvDir, "matmul_q4_0_f32_gemm.spv")))
                    kernels.MatMulQ4_0Gemm = MatMulQ4_0GemmF32Kernel.Create(device, spvDir);
                if (MatMulQ4_0GemmCoopmatKernel.IsSupportedOn(device, spvDir))
                    kernels.MatMulQ4_0GemmCoopmat = MatMulQ4_0GemmCoopmatKernel.Create(device, spvDir);
            }
            kernels.MoeMmvqQ6K = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q6_K);
            // #2239 multi-row experts: token-grouped 2..8-row expert GEMVs. DOTLLM_VK_MOE_TG=0 does not load them (the per-row kernels run).
            if (Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_TG") != "0")
            {
                kernels.MoeTgQ4K = MoeIndexedMatmulTokenGroupedKernel.TryCreate(device, spvDir, MoeTokenGroupedQuant.Q4_K, 2);
                kernels.MoeTgQ5K = MoeIndexedMatmulTokenGroupedKernel.TryCreate(device, spvDir, MoeTokenGroupedQuant.Q5_K, 2);
                kernels.MoeTgQ6K = MoeIndexedMatmulTokenGroupedKernel.TryCreate(device, spvDir, MoeTokenGroupedQuant.Q6_K, 2);
                kernels.MoeTgIq4Xs = MoeIndexedMatmulTokenGroupedKernel.TryCreate(device, spvDir, MoeTokenGroupedQuant.IQ4_XS, 1);
            }
            foreach (var f in Enum.GetValues<MoeIqQuant>())
                if (MoeIndexedMatmulIqMmvqKernel.TryCreate(device, spvDir, f, iq3Codebooks, iq2Codebooks, kernels.Iq1CodebooksOwned) is { } mk)
                    kernels._iqMmvq[f] = mk;
        }
        // #921: legacy-quant projection kernels (the dense host's set) so VulkanQwen3MoeHybridWeights keeps Q4_0 / Q4_1 / Q5_0 / Q5_1 packed.
        // Created outside the MoE-MMVQ opt-out above: the loader's keep-packed decision does not consult that switch, so the F32-in arms must exist
        // whenever the SPIR-V does. Q4_0 keeps its DOTLLM_VK_Q4_0_NATIVE=0 opt-out (the loader widens under it, so no kernel is needed then).
        if (VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled && File.Exists(Path.Combine(spvDir, "matmul_q4_0_f32_gemv.spv")))
        {
            kernels.MatMulQ4_0Gemv = MatMulQ4_0GemvF32Kernel.Create(device, spvDir);
            kernels.MatMulQ4_0Gemm ??= File.Exists(Path.Combine(spvDir, "matmul_q4_0_f32_gemm.spv")) ? MatMulQ4_0GemmF32Kernel.Create(device, spvDir) : null;
            kernels.MatMulQ4_0Mmvq ??= MatMulQ4_0MmvqKernel.TryCreate(device, spvDir);
            if (kernels.MatMulQ4_0GemmCoopmat is null && MatMulQ4_0GemmCoopmatKernel.IsSupportedOn(device, spvDir))
                kernels.MatMulQ4_0GemmCoopmat = MatMulQ4_0GemmCoopmatKernel.Create(device, spvDir);
        }
        if (File.Exists(Path.Combine(spvDir, "matmul_q4_1_f32_gemv.spv")) && File.Exists(Path.Combine(spvDir, "matmul_q4_1_f32_gemm.spv")))
        {
            kernels.MatMulQ4_1Gemv = MatMulQ4_0GemvF32Kernel.Create(device, spvDir, QuantizationType.Q4_1);
            kernels.MatMulQ4_1Gemm = MatMulQ4_0GemmF32Kernel.Create(device, spvDir, QuantizationType.Q4_1);
            kernels.MatMulQ4_1Mmvq = MatMulQ4_0MmvqKernel.TryCreate(device, spvDir, quant: QuantizationType.Q4_1);
            if (MatMulQ4_0GemmCoopmatKernel.IsSupportedOn(device, spvDir, QuantizationType.Q4_1))
                kernels.MatMulQ4_1GemmCoopmat = MatMulQ4_0GemmCoopmatKernel.Create(device, spvDir, QuantizationType.Q4_1);
        }
        if (File.Exists(Path.Combine(spvDir, "matmul_q2_0_f32_gemv.spv")) && File.Exists(Path.Combine(spvDir, "matmul_q2_0_f32_gemm.spv")))
        {
            kernels.MatMulQ2_0Gemv = MatMulQ4_0GemvF32Kernel.Create(device, spvDir, QuantizationType.Q2_0);
            kernels.MatMulQ2_0Gemm = MatMulQ4_0GemmF32Kernel.Create(device, spvDir, QuantizationType.Q2_0);
            if (MatMulQ4_0GemmCoopmatKernel.IsSupportedOn(device, spvDir, QuantizationType.Q2_0))
                kernels.MatMulQ2_0GemmCoopmat = MatMulQ4_0GemmCoopmatKernel.Create(device, spvDir, QuantizationType.Q2_0);
        }
        if (File.Exists(Path.Combine(spvDir, "matmul_q5_0_f32_gemv.spv")) && File.Exists(Path.Combine(spvDir, "matmul_q5_0_f32_gemm.spv")))
        {
            kernels.MatMulQ5_0Gemv = MatMulQ5_0GemvF32Kernel.Create(device, spvDir);
            kernels.MatMulQ5_0Gemm = MatMulQ5_0GemmF32Kernel.Create(device, spvDir);
            if (MatMulQ5_0GemmCoopmatKernel.IsSupportedOn(device, spvDir))
                kernels.MatMulQ5_0GemmCoopmat = MatMulQ5_0GemmCoopmatKernel.Create(device, spvDir);
        }
        if (File.Exists(Path.Combine(spvDir, "matmul_q5_1_f32_gemv.spv")) && File.Exists(Path.Combine(spvDir, "matmul_q5_1_f32_gemm.spv")))
        {
            kernels.MatMulQ5_1Gemv = MatMulQ5_1GemvF32Kernel.Create(device, spvDir);
            kernels.MatMulQ5_1Gemm = MatMulQ5_1GemmF32Kernel.Create(device, spvDir);
        }
        // #921: the hybrid-dense host quantises its decode row for the Q4_0 / Q4_1 MMVQs into the cm1 rows scratch, which only exists with the
        // (opt-in) int8-coopmat GEMMs. Create the rows quantizer whenever a legacy MMVQ exists so that host gets the dp4a decode arm by default;
        // the MoE-hybrid host has its own quantizer (QuantizeQ8_1RowsActivations) and ignores this one.
        if (kernels.QuantizeQ8_1RowsCm1 is null && (kernels.MatMulQ4_0Mmvq is not null || kernels.MatMulQ4_1Mmvq is not null))
            kernels.QuantizeQ8_1RowsCm1 = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir);
        return kernels;
    }

    /// <summary>Invalidates every kernel's cached descriptor sets. Call after scratch buffers re-allocate.</summary>
    public void InvalidateAll()
    {
        YarnRope?.InvalidateDescriptorCache();
        MatMul.InvalidateDescriptorCache();
        MatMulQ8.InvalidateDescriptorCache();
        MatMulQ8Gemm.InvalidateDescriptorCache();
        MatMulQ8GemmCoopmat?.InvalidateDescriptorCache();
        MatMulQ2KGemmCoopmat?.InvalidateDescriptorCache();
        MatMulQ3KGemmCoopmat?.InvalidateDescriptorCache();
        MatMulQ4KGemmCoopmat?.InvalidateDescriptorCache();
        MatMulQ8MmqCm1?.InvalidateDescriptorCache(); SharedQ8MmqCm1?.InvalidateDescriptorCache(); SharedGateUpSwiGluCm1?.InvalidateDescriptorCache(); MatMulQ4KMmqCm1?.InvalidateDescriptorCache(); QuantizeQ8_1RowsCm1?.InvalidateDescriptorCache();
        QuantizeQ8_1RowsMmq?.InvalidateDescriptorCache(); MatMulQ8Mmq?.InvalidateDescriptorCache(); MatMulQ2KMmq?.InvalidateDescriptorCache();
        MatMulQ3KMmq?.InvalidateDescriptorCache(); MatMulQ4KMmq?.InvalidateDescriptorCache(); MatMulQ5KMmq?.InvalidateDescriptorCache();
        MatMulQ6KMmq?.InvalidateDescriptorCache(); MatMulIq4XsMmq?.InvalidateDescriptorCache(); MatMulIq4NlMmq?.InvalidateDescriptorCache();
        MatMulQ5KGemmCoopmat?.InvalidateDescriptorCache();
        MatMulQ6KGemmCoopmat?.InvalidateDescriptorCache();
        MatMulIq4XsGemmCoopmat?.InvalidateDescriptorCache();
        MatMulQ2K.InvalidateDescriptorCache();
        MatMulQ2KGemm.InvalidateDescriptorCache();
        MatMulQ3K.InvalidateDescriptorCache();
        MatMulQ3KGemm.InvalidateDescriptorCache();
        MatMulQ4K.InvalidateDescriptorCache();
        MatMulQ4KGemm.InvalidateDescriptorCache();
        MatMulQ5K.InvalidateDescriptorCache();
        MatMulQ5KGemm.InvalidateDescriptorCache();
        MatMulQ6K.InvalidateDescriptorCache();
        MatMulQ6KGemm.InvalidateDescriptorCache();
        MatMulIq4Nl.InvalidateDescriptorCache();
        MatMulIq4NlGemm.InvalidateDescriptorCache();
        MatMulIq4Xs.InvalidateDescriptorCache();
        MatMulIq4XsGemm.InvalidateDescriptorCache();
        MatMulIq2Xxs.InvalidateDescriptorCache();
        MatMulIq2XxsGemm.InvalidateDescriptorCache();
        MatMulIq2Xs.InvalidateDescriptorCache();
        MatMulIq2XsGemm.InvalidateDescriptorCache();
        MatMulIq2S.InvalidateDescriptorCache();
        MatMulIq2SGemm.InvalidateDescriptorCache();
        MatMulIq3Xxs.InvalidateDescriptorCache();
        MatMulIq3XxsGemm.InvalidateDescriptorCache();
        MatMulIq3S.InvalidateDescriptorCache();
        MatMulIq3SGemm.InvalidateDescriptorCache();
        MatMulIq1S.InvalidateDescriptorCache();
        MatMulIq1SGemm.InvalidateDescriptorCache();
        MatMulPQ2_0.InvalidateDescriptorCache();
        MatMulPQ2_0Gemm.InvalidateDescriptorCache();
        MatMulPTQ1_0.InvalidateDescriptorCache();
        MatMulPTQ1_0Multi.InvalidateDescriptorCache();
        MatMulPTQ1_0Gemm.InvalidateDescriptorCache();
        MatMulF16.InvalidateDescriptorCache();
        MatMulF16Gemm.InvalidateDescriptorCache();
        MatMulF16GemmCoopmat?.InvalidateDescriptorCache();
        MatMulBf16.InvalidateDescriptorCache();
        MatMulBf16Gemm.InvalidateDescriptorCache();
        MatMulBf16Multi?.InvalidateDescriptorCache();
        RmsNorm.InvalidateDescriptorCache();
        Rope.InvalidateDescriptorCache();
        Attention.InvalidateDescriptorCache();
        FlashAttention?.InvalidateDescriptorCache();
        FlashAttentionCoopmat?.InvalidateDescriptorCache();
        SplitKvAttention?.InvalidateDescriptorCache();
        SplitKvRowsAttention?.InvalidateDescriptorCache();
        NarrowKv?.InvalidateAll();
        _gqaFlashF32?.InvalidateDescriptorCache();
        _gqaFlashF16?.InvalidateDescriptorCache();
        SwiGlu.InvalidateDescriptorCache();
        Add.InvalidateDescriptorCache();
        SiluInplace.InvalidateDescriptorCache();
        Conv1dCausal.InvalidateDescriptorCache();
        GdnL2Normalize.InvalidateDescriptorCache();
        GdnScanStep.InvalidateDescriptorCache();
        GdnScanMultiToken.InvalidateDescriptorCache();
        GdnPostScanGate.InvalidateDescriptorCache();
        GdnDecay.InvalidateDescriptorCache();
        SigmoidInplace.InvalidateDescriptorCache();
        SigmoidGateMul.InvalidateDescriptorCache();
        MoeTopkSoftmax.InvalidateDescriptorCache();
        MoeBroadcast.InvalidateDescriptorCache();
        MoeIndexedMatmul.InvalidateDescriptorCache();
        MoeIndexedMatmulQ6K.InvalidateDescriptorCache();
        MoeIndexedMatmulQ4K.InvalidateDescriptorCache();
        MoeIndexedMatmulQ5K.InvalidateDescriptorCache();
        MoeIndexedMatmulQ4KMmq?.InvalidateDescriptorCache();
        QuantizeQ8_1RowsActivations?.InvalidateDescriptorCache();
        MoeIndexedMatmulQ5KMmq?.InvalidateDescriptorCache();
        MoeWeightedScatter.InvalidateDescriptorCache();
        MoeSigmoidGatedAdd.InvalidateDescriptorCache();
        MoeSharedGateAdd?.InvalidateDescriptorCache();
        GdnConvSilu?.InvalidateDescriptorCache();
        Lfm2ShortConv?.InvalidateDescriptorCache();
        MoeTopkSigmoid?.InvalidateDescriptorCache();
        MoeExpertOffsets?.InvalidateDescriptorCache();
        MoeBuildTileList?.InvalidateDescriptorCache();
        MoeBuildTileListSplit?.InvalidateDescriptorCache();
        MoeExpandGatherGroup?.InvalidateDescriptorCache();
        MoeWeightedScatterGrouped?.InvalidateDescriptorCache();
        MoeScatterGatedAddDecode?.InvalidateDescriptorCache();
        MoeExpandGroupByExpert?.InvalidateDescriptorCache();
        MoeUngroupScatter?.InvalidateDescriptorCache();
        MoeGroupedQ4K?.InvalidateDescriptorCache();
        MoeGroupedQ5K?.InvalidateDescriptorCache();
        MoeGroupedQ6K?.InvalidateDescriptorCache();
        MoeGroupedQ4KMmq?.InvalidateDescriptorCache();
        MoeGroupedQ4KCm1N32?.InvalidateDescriptorCache();
        MoeGroupedQ4KCm1N64?.InvalidateDescriptorCache();
        MoeGroupedQ5KMmq?.InvalidateDescriptorCache();
        MoeGroupedQ6KMmq?.InvalidateDescriptorCache();
        MoeGroupedIq4XsMmq?.InvalidateDescriptorCache();
        SwiGluQuantizeRows?.InvalidateDescriptorCache();
        MoeExpandGatherGroupQ8_1?.InvalidateDescriptorCache();
        MoeMmvqQ4K?.InvalidateDescriptorCache();
        MoeQ5KDownF32In?.InvalidateDescriptorCache();
        foreach (var tk in _moeTgF32InByRows.Values) tk?.InvalidateDescriptorCache();
        GrDownInjectPair?.InvalidateDescriptorCache();
        MoeMmvqQ4KMr?.InvalidateDescriptorCache();
        MoeMmvqQ5_1Mr?.InvalidateDescriptorCache();
        MatMulQ8Mmvq?.InvalidateDescriptorCache();
        MatMulQ8MmvqWideRows?.InvalidateDescriptorCache();
        MatMulQ8MmvqWideKSplit?.InvalidateDescriptorCache();
        MatMulQ8MmvqMulti?.InvalidateDescriptorCache();
        MatMulF32Multi?.InvalidateDescriptorCache();
        MatMulF16Multi?.InvalidateDescriptorCache();
        MatMulQ8Multi?.InvalidateDescriptorCache();
        MatMulQ4KMulti?.InvalidateDescriptorCache();
        MatMulQ6KRows?.InvalidateDescriptorCache();
        MatMulQ5KMulti?.InvalidateDescriptorCache();
        MatMulQ6KMulti?.InvalidateDescriptorCache();
        MatMulQ6KMultiR2?.InvalidateDescriptorCache();
        MatMulIq4XsMulti?.InvalidateDescriptorCache();
        MatMulIq3SMulti?.InvalidateDescriptorCache();
        GdnQkvSplit?.InvalidateDescriptorCache();
        QGateDeinterleave?.InvalidateDescriptorCache();
        RmsNormQuantizeFused?.InvalidateDescriptorCache();
        SwiGluQuantizeFused?.InvalidateDescriptorCache();
        MoeMmvqQ5K?.InvalidateDescriptorCache();
        MoeMmvqQ5KMr?.InvalidateDescriptorCache();
        MoeMmvqQ5KMrVec?.InvalidateDescriptorCache();
        MoeMmvqQ6KMr?.InvalidateDescriptorCache();
        MoeTgQ4K?.InvalidateDescriptorCache(); MoeTgQ5K?.InvalidateDescriptorCache(); MoeTgQ6K?.InvalidateDescriptorCache(); MoeTgIq4Xs?.InvalidateDescriptorCache();
        foreach (var k in _moeTgByRows.Values) k?.InvalidateDescriptorCache();
        MoeMmvqQ6K?.InvalidateDescriptorCache();
        MoeIndexedMatmulQ5_1?.InvalidateDescriptorCache();
        MoeIndexedMatmulQ8_0?.InvalidateDescriptorCache();
        foreach (var gk in _iqGrouped.Values) gk.InvalidateDescriptorCache();
        foreach (var gk in _iqGroupedVariants.Values) gk.InvalidateDescriptorCache();
        foreach (var mk in _iqMmvq.Values) mk.InvalidateDescriptorCache();
        MoeMmvqQ5_1?.InvalidateDescriptorCache();
        MoeMmvqQ8_0?.InvalidateDescriptorCache();
        MatMulQ4_0Mmvq?.InvalidateDescriptorCache();
        MatMulQ4_0GemmCoopmat?.InvalidateDescriptorCache();
        MatMulQ4_0Gemm?.InvalidateDescriptorCache();
        MatMulQ4_0Gemv?.InvalidateDescriptorCache();
        MatMulQ2_0Gemv?.InvalidateDescriptorCache(); MatMulQ2_0Gemm?.InvalidateDescriptorCache(); MatMulQ2_0GemmCoopmat?.InvalidateDescriptorCache();
        MatMulQ4_1Gemv?.InvalidateDescriptorCache(); MatMulQ4_1Gemm?.InvalidateDescriptorCache(); MatMulQ4_1Mmvq?.InvalidateDescriptorCache(); MatMulQ4_1GemmCoopmat?.InvalidateDescriptorCache();
        MatMulQ5_0Gemv?.InvalidateDescriptorCache(); MatMulQ5_0Gemm?.InvalidateDescriptorCache(); MatMulQ5_0GemmCoopmat?.InvalidateDescriptorCache();
        MatMulQ5_1Gemv?.InvalidateDescriptorCache(); MatMulQ5_1Gemm?.InvalidateDescriptorCache();
        MoeGroupedQ5_1?.InvalidateDescriptorCache();
        MoeGroupedQ8_0?.InvalidateDescriptorCache();
        foreach (var wk in _q8Wide.Values) wk.InvalidateDescriptorCache();
        MoeGroupedQ4K16?.InvalidateDescriptorCache();
        MoeGroupedQ5K16?.InvalidateDescriptorCache();
    }

    public void Dispose()
    {
        YarnRope?.Dispose();
        MatMulQ4_0Gemm?.Dispose();
        MatMulQ4_0Gemv?.Dispose();
        MatMulQ2_0Gemv?.Dispose(); MatMulQ2_0Gemm?.Dispose(); MatMulQ2_0GemmCoopmat?.Dispose();
        MatMulQ4_1Gemv?.Dispose(); MatMulQ4_1Gemm?.Dispose(); MatMulQ4_1Mmvq?.Dispose(); MatMulQ4_1GemmCoopmat?.Dispose();
        MatMulQ5_0Gemv?.Dispose(); MatMulQ5_0Gemm?.Dispose(); MatMulQ5_0GemmCoopmat?.Dispose();
        MatMulQ5_1Gemv?.Dispose(); MatMulQ5_1Gemm?.Dispose();
        foreach (var gk in _iqGrouped.Values) gk.Dispose();
        foreach (var gk in _iqGroupedVariants.Values) gk.Dispose();
        foreach (var wk in _q8Wide.Values) wk.Dispose();
        foreach (var mk in _iqMmvq.Values) mk.Dispose();
        MoeIndexedMatmulQ5_1?.Dispose(); MoeIndexedMatmulQ8_0?.Dispose(); MoeMmvqQ5_1?.Dispose(); MoeMmvqQ8_0?.Dispose(); MatMulQ4_0Mmvq?.Dispose(); MatMulQ4_0GemmCoopmat?.Dispose(); MoeMmvqQ4KMr?.Dispose(); MoeMmvqQ5_1Mr?.Dispose();
        MoeGroupedQ5_1?.Dispose(); MoeGroupedQ8_0?.Dispose(); MoeGroupedQ4K16?.Dispose(); MoeGroupedQ5K16?.Dispose();
        MoeQ5KDownF32In?.Dispose(); GrDownInjectPair?.Dispose();
        QGateDeinterleave?.Dispose(); GdnQkvSplit?.Dispose(); SwiGluQuantizeFused?.Dispose(); RmsNormQuantizeFused?.Dispose(); MatMulQ8Mmvq?.Dispose(); MatMulQ8MmvqWideRows?.Dispose(); MatMulQ8MmvqWideKSplit?.Dispose(); MoeMmvqQ6K?.Dispose(); MoeMmvqQ5K?.Dispose(); MoeMmvqQ5KMr?.Dispose(); MoeMmvqQ5KMrVec?.Dispose(); MoeMmvqQ6KMr?.Dispose(); MoeMmvqQ4K?.Dispose();
        MoeTgQ4K?.Dispose(); MoeTgQ5K?.Dispose(); MoeTgQ6K?.Dispose(); MoeTgIq4Xs?.Dispose();
        foreach (var k in _moeTgByRows.Values) k?.Dispose();
        foreach (var k in _moeTgF32InByRows.Values) k?.Dispose();
        MoeGroupedQ4KMmq?.Dispose(); MoeGroupedQ4KCm1N32?.Dispose(); MoeGroupedQ4KCm1N64?.Dispose(); MoeGroupedQ5KMmq?.Dispose(); MoeGroupedQ6KMmq?.Dispose(); MoeGroupedIq4XsMmq?.Dispose(); SwiGluQuantizeRows?.Dispose(); MoeExpandGatherGroupQ8_1?.Dispose();
        MoeGroupedQ6K?.Dispose(); MoeGroupedQ5K?.Dispose(); MoeGroupedQ4K?.Dispose(); MoeUngroupScatter?.Dispose();
        MoeExpandGroupByExpert?.Dispose(); MoeExpertOffsets?.Dispose(); MoeBuildTileList?.Dispose(); MoeBuildTileListSplit?.Dispose(); MoeExpandGatherGroup?.Dispose(); MoeWeightedScatterGrouped?.Dispose(); MoeScatterGatedAddDecode?.Dispose();
        MoeSigmoidGatedAdd.Dispose();
        MoeSharedGateAdd?.Dispose();
        GdnConvSilu?.Dispose();
        Lfm2ShortConv?.Dispose();
        MoeTopkSigmoid?.Dispose();
        MoeWeightedScatter.Dispose();
        MoeIndexedMatmulQ4KMmq?.Dispose();
        QuantizeQ8_1RowsActivations?.Dispose();
        MoeIndexedMatmulQ5KMmq?.Dispose();
        MoeIndexedMatmulQ5K.Dispose();
        MoeIndexedMatmulQ4K.Dispose();
        MoeIndexedMatmulQ6K.Dispose();
        MoeIndexedMatmul.Dispose();
        MoeBroadcast.Dispose();
        MoeTopkSoftmax.Dispose();
        SigmoidGateMul.Dispose();
        SigmoidInplace.Dispose();
        GdnDecay.Dispose();
        GdnPostScanGate.Dispose();
        GdnScanMultiToken.Dispose();
        GdnScanStep.Dispose();
        GdnL2Normalize.Dispose();
        Conv1dCausal.Dispose();
        SiluInplace.Dispose();
        Add.Dispose();
        SwiGlu.Dispose();
        SplitKvAttention?.Dispose();
        SplitKvRowsAttention?.Dispose();
        NarrowKv?.Dispose();
        _gqaFlashF32?.Dispose();
        _gqaFlashF16?.Dispose();
        FlashAttention?.Dispose();
        FlashAttentionCoopmat?.Dispose();
        Attention.Dispose();
        Rope.Dispose();
        RmsNorm.Dispose();
        MatMulBf16Gemm.Dispose();
        MatMulBf16Multi?.Dispose();
        MatMulQ8MmvqMulti?.Dispose();
        MatMulF32Multi?.Dispose();
        MatMulF16Multi?.Dispose();
        MatMulQ8Multi?.Dispose();
        MatMulQ4KMulti?.Dispose();
        MatMulQ6KRows?.Dispose();
        MatMulQ5KMulti?.Dispose();
        MatMulQ6KMulti?.Dispose();
        MatMulQ6KMultiR2?.Dispose();
        MatMulIq4XsMulti?.Dispose();
        MatMulIq3SMulti?.Dispose();
        MatMulBf16.Dispose();
        MatMulF16GemmCoopmat?.Dispose();
        MatMulF16Gemm.Dispose();
        MatMulF16.Dispose();
        MatMulPTQ1_0Gemm.Dispose();
        MatMulPTQ1_0.Dispose();
        MatMulPTQ1_0Multi.Dispose();
        MatMulPQ2_0Gemm.Dispose();
        MatMulPQ2_0.Dispose();
        MatMulIq1SGemm.Dispose();
        MatMulIq1S.Dispose();
        MatMulIq4XsGemm.Dispose();
        MatMulIq4Xs.Dispose();
        MatMulIq4NlGemm.Dispose();
        MatMulIq4Nl.Dispose();
        MatMulIq3SGemm.Dispose();
        MatMulIq3S.Dispose();
        MatMulIq3XxsGemm.Dispose();
        MatMulIq3Xxs.Dispose();
        Iq3Codebooks.Dispose();
        Iq1CodebooksOwned?.Dispose();
        MatMulIq2SGemm.Dispose();
        MatMulIq2S.Dispose();
        MatMulIq2XsGemm.Dispose();
        MatMulIq2Xs.Dispose();
        MatMulIq2XxsGemm.Dispose();
        MatMulIq2Xxs.Dispose();
        Iq2Codebooks.Dispose();
        MatMulQ6KGemm.Dispose();
        MatMulQ6K.Dispose();
        MatMulQ5KGemm.Dispose();
        MatMulQ5K.Dispose();
        MatMulQ4KGemm.Dispose();
        MatMulQ4K.Dispose();
        MatMulQ3KGemm.Dispose();
        MatMulQ3K.Dispose();
        MatMulQ2KGemm.Dispose();
        MatMulQ2K.Dispose();
        MatMulQ8GemmCoopmat?.Dispose();
        MatMulQ2KGemmCoopmat?.Dispose();
        MatMulQ3KGemmCoopmat?.Dispose();
        MatMulQ4KGemmCoopmat?.Dispose();
        MatMulQ8MmqCm1?.Dispose(); SharedQ8MmqCm1?.Dispose(); SharedGateUpSwiGluCm1?.Dispose(); MatMulQ4KMmqCm1?.Dispose(); QuantizeQ8_1RowsCm1?.Dispose();
        QuantizeQ8_1RowsMmq?.Dispose(); MatMulQ8Mmq?.Dispose(); MatMulQ2KMmq?.Dispose(); MatMulQ3KMmq?.Dispose(); MatMulQ4KMmq?.Dispose();
        MatMulQ5KMmq?.Dispose(); MatMulQ6KMmq?.Dispose(); MatMulIq4XsMmq?.Dispose(); MatMulIq4NlMmq?.Dispose();
        MatMulQ5KGemmCoopmat?.Dispose();
        MatMulQ6KGemmCoopmat?.Dispose();
        MatMulIq4XsGemmCoopmat?.Dispose();
        MatMulQ8Gemm.Dispose();
        MatMulQ8.Dispose();
        MatMul.Dispose();
    }
}
