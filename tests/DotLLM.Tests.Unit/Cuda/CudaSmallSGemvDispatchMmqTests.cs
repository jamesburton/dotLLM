using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The #490 dispatch policy — which token counts go to the packed PQ2_0 prefill GEMM and on which
/// tile. Pure policy, so it runs without a GPU.
/// </summary>
/// <remarks>
/// #502: needs no GPU, but joins the serialized CUDA collection anyway. <c>CudaSmallSGemvDispatch</c>
/// is read <b>per projection</b> on the live forward path, so setting its overrides while a model
/// test runs in another collection reroutes that test's kernel choice — a policy test silently
/// changing which GEMV a parity test measures.
/// </remarks>
[Collection(CudaCollection.Name)]
public sealed class CudaSmallSGemvDispatchMmqTests : IDisposable
{
    public void Dispose()
    {
        CudaSmallSGemvDispatch.MmqOverride = null;
        CudaSmallSGemvDispatch.MmqTileOverride = null;
        CudaSmallSGemvDispatch.MaxColumnsOverride = null;
        CudaSmallSGemvDispatch.Q2_0MmqOverride = null;
    }

    [Fact]
    public void Mmq_IsOptIn()
    {
        CudaSmallSGemvDispatch.MmqOverride = null;
        Assert.False(CudaSmallSGemvDispatch.CoversMmq(64),
            "the MMQ path must stay off unless DOTLLM_CUDA_PQ2_0_MMQ=1 (or the test override) asks for it");
    }

    [Theory]
    [InlineData(1, false)]
    [InlineData(8, false)]    // the GEMV's range
    [InlineData(9, true)]
    [InlineData(512, true)]
    public void CoversMmq_StartsWhereTheGemvStops(int seqLen, bool expected)
    {
        CudaSmallSGemvDispatch.MmqOverride = true;
        CudaSmallSGemvDispatch.MaxColumnsOverride = null;
        Assert.Equal(expected, CudaSmallSGemvDispatch.CoversMmq(seqLen));
    }

    /// <summary>
    /// <c>DOTLLM_CUDA_SMALL_S_MAX=0</c> turns the GEMV range off. Single-token decode must NOT then
    /// fall into a GEMM tile that idles 31 of its 32 columns — the floor is <c>max(1, MaxColumns)</c>.
    /// </summary>
    [Fact]
    public void CoversMmq_NeverClaimsSingleTokenDecode_EvenWithTheGemvRangeDisabled()
    {
        CudaSmallSGemvDispatch.MmqOverride = true;
        CudaSmallSGemvDispatch.MaxColumnsOverride = 0;
        Assert.False(CudaSmallSGemvDispatch.CoversMmq(1));
        Assert.True(CudaSmallSGemvDispatch.CoversMmq(2));
    }

    [Theory]
    [InlineData(9, CudaKernels.Pq2_0MmqTileColumnsNarrow)]
    [InlineData(16, CudaKernels.Pq2_0MmqTileColumnsNarrow)]
    [InlineData(17, CudaKernels.Pq2_0MmqTileColumnsWide)]
    [InlineData(1024, CudaKernels.Pq2_0MmqTileColumnsWide)]
    public void MmqTileColumns_PicksTheNarrowTileOnlyUpTo16(int seqLen, int expected)
    {
        CudaSmallSGemvDispatch.MmqTileOverride = null;
        Assert.Equal(expected, CudaSmallSGemvDispatch.MmqTileColumns(seqLen));
    }

    [Fact]
    public void MmqTileColumns_OverridePinsTheTile()
    {
        CudaSmallSGemvDispatch.MmqTileOverride = CudaKernels.Pq2_0MmqTileColumnsWide;
        Assert.Equal(CudaKernels.Pq2_0MmqTileColumnsWide, CudaSmallSGemvDispatch.MmqTileColumns(9));
        CudaSmallSGemvDispatch.MmqTileOverride = CudaKernels.Pq2_0MmqTileColumnsNarrow;
        Assert.Equal(CudaKernels.Pq2_0MmqTileColumnsNarrow, CudaSmallSGemvDispatch.MmqTileColumns(512));
    }

    // ───────────── upstream-ggml Q2_0 in-place prefill GEMM (#2079): default ON, DOTLLM_CUDA_Q2_0_MMQ=0 off ─────────────

    /// <summary>With no override the policy is the env default: ON unless <c>DOTLLM_CUDA_Q2_0_MMQ=0</c> (the opposite default of the PQ2_0 MMQ).</summary>
    [Fact]
    public void Q2_0Mmq_IsOnByDefault_UnlessTheEnvVarSaysZero()
    {
        CudaSmallSGemvDispatch.Q2_0MmqOverride = null;
        bool envOff = Environment.GetEnvironmentVariable(CudaSmallSGemvDispatch.Q2_0MmqEnvVar) == "0";
        Assert.Equal(!envOff, CudaSmallSGemvDispatch.UseQ2_0Mmq);
        Assert.Equal(!envOff, CudaSmallSGemvDispatch.CoversQ2_0Mmq(512));
    }

    [Fact]
    public void Q2_0Mmq_OptOutTurnsEveryWidthOff()
    {
        CudaSmallSGemvDispatch.Q2_0MmqOverride = false;
        foreach (int s in new[] { 1, 8, 9, 512, 4096 })
            Assert.False(CudaSmallSGemvDispatch.CoversQ2_0Mmq(s), $"seqLen {s} must stay on the dequant + cuBLAS arm with the opt-out");
    }

    [Theory]
    [InlineData(1, false)]
    [InlineData(8, false)]   // the 8-column packed GEMV's range (CudaKernels.Q2_0GemvMaxCols)
    [InlineData(9, true)]
    [InlineData(512, true)]
    public void Q2_0Mmq_StartsWhereTheGemvStops(int seqLen, bool expected)
    {
        CudaSmallSGemvDispatch.Q2_0MmqOverride = true;
        Assert.Equal(expected, CudaSmallSGemvDispatch.CoversQ2_0Mmq(seqLen));
        Assert.Equal(8, CudaKernels.Q2_0GemvMaxCols);
    }
}
