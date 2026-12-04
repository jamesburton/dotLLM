using DotLLM.Tests.Unit.Cuda;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// The CPU half of the same-backend any-rank checks (#2143) that <c>CudaLoraAnyRankTests</c> runs on CUDA, on the SAME adapter builders: the zero-padded arm must agree with the adapter (the harness pads
/// correctly and keeps alpha / rank), the rank-32 truncation must not (it can see a cap), and the dense test's last-row effect must clear its threshold. Run here, on the CPU, so the harness itself is shown
/// right before the runner reports CUDA numbers.
/// </summary>
public sealed class LoraAnyRankHarnessCpuTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _scratch = Directory.CreateTempSubdirectory("dotllm-anyrank-harness-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_scratch, true); } catch { /* best-effort */ }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(128)]
    [InlineData(300)]
    public void DenseHarness_PaddedArmAgrees_TruncationDiffers(int rank)
    {
        string path = CudaLoraAnyRankTests.WriteMixtral(_scratch);
        using var ad = CudaLoraAnyRankTests.AttentionAdapter(rank);
        int padTo = (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)rank + 1);
        using var padded = CudaLoraAnyRankTests.AttentionAdapter(rank, padTo: padTo);
        float[] baseRow = CudaLoraAnyRankTests.CpuDense(path, null), full = CudaLoraAnyRankTests.CpuDense(path, ad), pad = CudaLoraAnyRankTests.CpuDense(path, padded);
        float effect = CudaLoraAnyRankTests.MaxDiff(baseRow, full), padDiff = CudaLoraAnyRankTests.MaxDiff(full, pad);
        string msg = $"rank {rank}: last-row effect {effect:E3}, padded to {padTo} {padDiff:E3}";
        if (rank > 32)
        {
            using var a32 = CudaLoraAnyRankTests.AttentionAdapter(rank, keep: 32);
            float trunc = CudaLoraAnyRankTests.MaxDiff(full, CudaLoraAnyRankTests.CpuDense(path, a32));
            msg += $", rank-32 truncation {trunc:E3}";
            Assert.True(trunc > 0.05f * effect, msg);
            Assert.True(padDiff < 0.02f * trunc, msg);
        }
        output.WriteLine(msg);
        Assert.True(effect > 0.02f, msg);
        Assert.True(padDiff <= 1e-5f, msg);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(128)]
    public void Qwen35MoeHarness_PaddedArmAgrees_TruncationDiffers(int rank)
    {
        using var fx = Fx.Build(5);
        using var adapter = Qwen3MoeHybridLoraAnyRankRoutingMarginTests.Adapter(rank);
        using var padded = CudaLoraAnyRankTests.Pad(adapter, rank, 2 * rank);
        float[] baseRows = CudaLoraAnyRankTests.Cpu(fx, null), full = CudaLoraAnyRankTests.Cpu(fx, adapter), pad = CudaLoraAnyRankTests.Cpu(fx, padded);
        float effect = CudaLoraAnyRankTests.MaxDiff(baseRows, full), padDiff = CudaLoraAnyRankTests.MaxDiff(full, pad);
        string msg = $"rank {rank}: effect {effect:E3}, padded to {2 * rank} {padDiff:E3}";
        if (rank > 32)
        {
            using var a32 = CudaLoraAnyRankTests.Truncate(adapter, rank, 32);
            float trunc = CudaLoraAnyRankTests.MaxDiff(full, CudaLoraAnyRankTests.Cpu(fx, a32));
            msg += $", rank-32 truncation {trunc:E3}";
            Assert.True(trunc > 0.05f * effect, msg);
        }
        output.WriteLine(msg);
        Assert.True(effect > 4e-3f, msg);
        Assert.True(padDiff <= 1e-5f, msg);
    }
}
