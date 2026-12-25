using DotLLM.Core.Configuration;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Dense-prefill coopmat GEMM (#2505, epic #2464): at prefill, the Q8_0 projections (SSM / attention / indexer in-projections, gates, output projections,
/// latent and shared-expert matrices, dense FFN) run through the blocked 128x128 coopmat GEMM with F16 activations in and out
/// (<see cref="MatMulEncoderGemmKernel"/>, Q8_0 blocks dequantised in the LDS tile load, F32 accumulation, one F16 rounding at the store) instead of the
/// multi-column GEMV. The GEMV's fused epilogues follow as one in-place pass: the clamped relu^2 (<c>nemochonk_act</c>) or the residual add
/// (<c>nemochonk_add</c>). F16 arm only; decode (few rows), the BF16 / F32 arms, F32-weight and F32-output sites (the LM head), an input offset and a K
/// that is not a multiple of 64 keep the GEMV.
/// </summary>
public sealed unsafe partial class VulkanNemoChonkTransformerModel
{
    /// <summary>Tokens from which a projection takes the GEMM. Override with <c>DOTLLM_NEMOCHONK_VK_DENSE_GEMM_MIN_T</c> (0 disables the path).</summary>
    internal const int DefaultDenseGemmMinTokens = 16;

    private MatMulEncoderGemmKernel? _dGemm;
    private bool _dGemmUnavailable;

    /// <summary>Test seam: the token threshold of the dense GEMM path (null = <see cref="DefaultDenseGemmMinTokens"/> or the env override).</summary>
    internal int? DenseGemmMinTokensOverride { get; set; }

    /// <summary>Projections the last forward ran through the dense GEMM (test evidence that the path ran).</summary>
    internal int DenseGemmCallsLastForward { get; private set; }

    /// <summary>Projections of the last forward that were otherwise eligible but kept the GEMV because their output width is not a multiple of 8.</summary>
    internal int DenseGemmOutAlignFallbacksLastForward { get; private set; }

    private int DenseGemmMinTokens
    {
        get
        {
            if (DenseGemmMinTokensOverride is { } o) return o;
            // DOTLLM_NEMOCHONK_VK_DENSE_GEMM_MIN_T: tokens from which the nemochonk Vulkan host runs its dense Q8_0 projections through the coopmat GEMM instead of the multi-column GEMV at prefill (default 16; 0 disables it).
            string? env = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_DENSE_GEMM_MIN_T");
            return env is not null && int.TryParse(env, out int v) ? v : DefaultDenseGemmMinTokens;
        }
    }

    private bool TryDenseGemm(Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int T, int epi, VulkanDevice.Buffer? aux, bool f32Out, long xOff)
    {
        if (_opt.Activation != NemoChonkVkActivation.F16 || f32Out || xOff != 0 || w.Qt != QuantizationType.Q8_0 || _dGemmUnavailable) return false;
        int min = DenseGemmMinTokens;
        if (min <= 0 || T < min || !MatMulEncoderGemmKernel.SupportsK(EncoderWeightFormat.Q8_0, w.In)) return false;
        if (epi is not (0 or 1 or 2 or 3)) throw new ArgumentOutOfRangeException(nameof(epi), epi, "unknown nemochonk GEMV epilogue code");
        // The GEMM's full-tile path stores each 16x16 F16 fragment straight to C with coopMatStore at a row stride of Out elements: that stride must be a
        // multiple of 8 halves (16 bytes). Narrower or odd widths (the tiny fixture's ssm_alpha / ssm_beta, Out 2 / 6) keep the GEMV.
        if (w.Out % 8 != 0) { DenseGemmOutAlignFallbacksLastForward++; return false; }
        if (_dGemm is null)
        {
            if (!MatMulEncoderGemmKernel.IsSupportedOn(_device, _spvDir, EncoderWeightFormat.Q8_0)) { _dGemmUnavailable = true; return false; }
            _dGemm = MatMulEncoderGemmKernel.Create(_device, _spvDir, EncoderWeightFormat.Q8_0);
        }
        int n = Mutant == NemoChonkVkMutant.DenseGemmDropLastRow ? T - 1 : T;
        Track([w.Buf, x, y], 1u << 2);
        _dGemm.Record(_cmd, w.Buf, x, y, w.Out, w.In, n);
        DenseGemmCallsLastForward++;
        uint count = (uint)(T * w.Out), groups = (count + 255u) / 256u;
        uint gx = Math.Min(groups, 65535u), gy = (groups + 65534u) / 65535u;
        if (epi is 1 or 3 && Mutant != NemoChonkVkMutant.DenseGemmSkipEpilogue)
            Run(Kernel("nemochonk_act", 1, 2), 1u, [count, (uint)epi], gx, gy, 1, y);
        else if (epi == 2 && Mutant != NemoChonkVkMutant.DenseGemmSkipResidual)
            Run(Kernel("nemochonk_add", 2, 1), 1u << 1, [count], gx, gy, 1, aux!, y);
        return true;
    }
}
