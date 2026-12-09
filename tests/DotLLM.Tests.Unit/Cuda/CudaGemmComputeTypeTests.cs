using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2311: the pure decisions behind (a) the F32 GEMMs' fallback from <c>CUBLAS_COMPUTE_32F_PEDANTIC</c> to <c>CUBLAS_COMPUTE_32F</c> when a cuBLAS
/// (ZLUDA's) refuses PEDANTIC, and (b) the CPU oracle's top-k router margin used to set near-tie rows aside. No GPU needed.
/// </summary>
public sealed class CudaGemmComputeTypeTests
{
    [Theory]
    [InlineData(CublasApi.CUBLAS_STATUS_NOT_SUPPORTED, true)]
    [InlineData(CublasApi.CUBLAS_STATUS_INVALID_VALUE, true)]
    [InlineData(0, false)]    // success: keep PEDANTIC (NVIDIA)
    [InlineData(13, false)]   // EXECUTION_FAILED is a real error, never a reason to change the compute type
    [InlineData(14, false)]   // INTERNAL_ERROR
    public void PedanticRefusal_OnlyNotSupportedOrInvalidValue(int status, bool fallBack)
        => Assert.Equal(fallBack, CudaGemm.IsPedanticRefusal(status, CublasApi.CUBLAS_COMPUTE_32F_PEDANTIC));

    [Theory]
    [InlineData(CublasApi.CUBLAS_STATUS_NOT_SUPPORTED)]
    [InlineData(CublasApi.CUBLAS_STATUS_INVALID_VALUE)]
    public void Compute32F_RefusalIsNotRetried(int status)
        => Assert.False(CudaGemm.IsPedanticRefusal(status, CublasApi.CUBLAS_COMPUTE_32F));   // one retry only: a refusal of the fallback itself throws

    [Fact]
    public void TopKMargin_IsGapBetweenKthAndNextLargest()
    {
        float[] logits = [0.5f, 3f, 1f, 2f, 0.9f];
        Assert.Equal(1f - 0.9f, Qwen4ExpTransformerModel.TopKMargin(logits, 3), 6);   // sorted 3, 2, 1 | 0.9, 0.5
        Assert.Equal(1f, Qwen4ExpTransformerModel.TopKMargin(logits, 1), 6);
        Assert.Equal(0f, Qwen4ExpTransformerModel.TopKMargin([1f, 2f, 2f, 0f], 1), 6);   // an exact tie
        Assert.True(float.IsPositiveInfinity(Qwen4ExpTransformerModel.TopKMargin(logits, 5)));
    }
}
