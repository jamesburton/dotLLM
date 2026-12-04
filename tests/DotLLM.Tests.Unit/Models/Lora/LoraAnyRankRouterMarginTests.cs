using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Cuda;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Router top-k margins of the fixtures <c>CudaLoraAnyRankTests</c> compares across backends (#2143), measured on the CPU with <see cref="MoeRoutingProbe.LogitsSink"/>: the gap between the last
/// selected and the first unselected router logit over every (layer, token), for the base model and with each adapter. It must exceed <see cref="CudaTransformerModelMoeLoraTests.MinRouterGap"/> (well
/// above the 9e-4..1.3e-3 CPU-vs-CUDA base drift measured on the RTX 3060, #2145), so a CPU-vs-CUDA difference cannot be an expert flip at a near-tie (the first RTX 3060 run of the qwen35moe any-rank
/// test failed at rank 128 exactly that way).
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe is process-global
public sealed class LoraAnyRankRouterMarginTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _scratch = Directory.CreateTempSubdirectory("dotllm-anyrank-margin-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_scratch, true); } catch { /* best-effort */ }
    }

    private static float MinGap(Action run)
    {
        var gap = new DenseMoeMargin.GapSink();
        MoeRoutingProbe.LogitsSink = gap;
        try { run(); }
        finally { MoeRoutingProbe.LogitsSink = null; }
        Assert.True(gap.Count > 0, "the router logits tap measured nothing");
        return gap.MinGap;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(128)]
    [InlineData(300)]
    public void CudaDenseFixture_HasNoRouterNearTie(int rank)
    {
        string path = CudaLoraAnyRankTests.WriteMixtral(_scratch);
        using var ad = CudaLoraAnyRankTests.AttentionAdapter(rank);
        float b = MinGap(() => CudaLoraAnyRankTests.CpuDense(path, null)), a = MinGap(() => CudaLoraAnyRankTests.CpuDense(path, ad));
        output.WriteLine($"dense rank {rank}: min router gap base {b:E3}, adapted {a:E3}");
        Assert.True(MathF.Min(a, b) >= CudaTransformerModelMoeLoraTests.MinRouterGap, $"rank {rank}: base {b:E3}, adapted {a:E3} < {CudaTransformerModelMoeLoraTests.MinRouterGap}");
    }

    /// <summary>
    /// The qwen35moe margin: no adapter seed of 11-50 reaches the dense suite's 0.05 at all four ranks on this all-sites fixture (best 0.025, seed 12; seed 17, the one pinned for its +-3% scale
    /// stability, is 0.020 at rank 128 and 0.041-0.149 elsewhere), so this host's margin is 0.015: still 11x the largest CPU-vs-CUDA base drift measured (1.3e-3, the F16-activation dense host; the
    /// qwen35moe host runs F32 activations). Only the ADAPTED run is compared across backends; the base run's gap (1.5e-2 on this fixture) is reported.
    /// </summary>
    internal const float Qwen35MoeMinRouterGap = 0.015f;

    [Theory]
    [InlineData(1)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(128)]
    public void Qwen35MoeFixture_HasNoRouterNearTie(int rank)
    {
        using var fx = Fx.Build(5);
        using var ad = Qwen3MoeHybridLoraAnyRankRoutingMarginTests.Adapter(rank);
        float b = MinGap(() => CudaLoraAnyRankTests.Cpu(fx, null)), a = MinGap(() => CudaLoraAnyRankTests.Cpu(fx, ad));
        output.WriteLine($"qwen35moe rank {rank}: min router gap base {b:E3}, adapted {a:E3}");
        Assert.True(a >= Qwen35MoeMinRouterGap, $"rank {rank}: adapted {a:E3} < {Qwen35MoeMinRouterGap} (base {b:E3})");
    }

    /// <summary>The check can fail: the default seed (11) of the first RTX 3060 run has a gap of ~0 at rank 128, the flip that run measured.</summary>
    [Fact]
    public void FormerQwen35MoeSeed_IsANearTieAtRank128()
    {
        using var fx = Fx.Build(5);
        using var ad = Qwen3MoeHybridLoraAnyRankRoutingMarginTests.Adapter(128, seed: 11);
        float a = MinGap(() => CudaLoraAnyRankTests.Cpu(fx, ad));
        output.WriteLine($"seed 11 rank 128: min router gap {a:E3}");
        Assert.True(a < 1e-3f, $"seed 11 rank 128 gap {a:E3}");
    }
}
