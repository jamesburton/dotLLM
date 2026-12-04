using DotLLM.Core.Configuration;
using Xunit;
using Xunit.Abstractions;
using Vk = DotLLM.Tests.Unit.Vulkan.VulkanLoraAnyRankHostTests;
using LegacyFx = DotLLM.Tests.Unit.Vulkan.VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// The CPU reference of the Vulkan any-rank host fixtures (#2143), with the Vulkan test's own adapter builders: the zero-padded arm agrees, the alpha-preserving rank-32 truncation differs by far
/// more (the same-backend check <c>VulkanLoraAnyRankHostTests</c> asserts on Vulkan), and each effect clears its threshold. Shows the harness before the runner reports Vulkan numbers.
/// </summary>
public sealed class VulkanAnyRankFixtureHarnessCpuTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _scratch = Directory.CreateTempSubdirectory("dotllm-vk-anyrank-harness-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_scratch, true); } catch { /* best-effort */ }
    }

    /// <param name="digitized">
    /// The CPU dense hybrid quantises activations for its Q4_0 projections, which digitises the ~1e-7 relative reduction-order drift of the CPU LoRA GEMM (its SIMD grouping changes with K, so a
    /// zero-padded rank is not bit-identical there: measured 3e-8 on the delta, 1.3e-2 on the logits at rank 97 padded to >= 160, 0 at every other case). The Vulkan kernels walk the rank in order and
    /// the padded terms are exact zeros, so the Vulkan test keeps the 1e-5 bound; this CPU arm only requires the padded run to be far closer than the truncation.
    /// </param>
    private static string Arms(int rank, float[] full, float[] pad, float[]? trunc, bool digitized = false)
    {
        float padDiff = Vk.MaxDiff(full, pad);
        string m = $"rank {rank}: padded {padDiff:E3}";
        if (trunc is not null)
        {
            float t = Vk.MaxDiff(full, trunc);
            m += $", rank-32 truncation {t:E3}";
            Assert.True(t > (digitized ? 10f : 50f) * Math.Max(padDiff, 1e-6f), m);
        }
        if (!digitized) Assert.True(padDiff <= 1e-5f, m);
        return m;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(97)]
    [InlineData(128)]
    public void DenseHostFixture_Arms(int rank)
    {
        string path = Vk.WriteMixtral(_scratch);
        var sites = Vk.DenseAdapterSites(rank);
        using var ad = Vk.ToAdapter("r", sites, rank, 2f * rank);
        using var pad = Vk.ToAdapter("p", sites, rank, 2f * rank, padTo: 2 * rank);
        using var a32 = rank > 32 ? Vk.ToAdapter("t", sites, rank, 2f * rank, keep: 32) : null;
        float[] b = Vk.CpuDenseLastRow(path, null), f = Vk.CpuDenseLastRow(path, ad);
        string m = Arms(rank, f, Vk.CpuDenseLastRow(path, pad), a32 is null ? null : Vk.CpuDenseLastRow(path, a32));
        float effect = Vk.MaxDiff(b, f);
        output.WriteLine($"dense {m}, effect {effect:E3}");
        Assert.True(effect > 0.02f, m);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(97)]
    [InlineData(128)]
    public void DenseHybridFixture_Arms(int rank)
    {
        using var fx = LegacyFx.Build(seed: 2143, QuantizationType.Q4_0);
        var sites = Vk.HybridAdapterSites(fx, rank);
        using var ad = Vk.ToAdapter("r", sites, rank, 2f * rank);
        using var pad = Vk.ToAdapter("p", sites, rank, 2f * rank, padTo: 2 * rank);
        using var a32 = rank > 32 ? Vk.ToAdapter("t", sites, rank, 2f * rank, keep: 32) : null;
        float[] b = Vk.CpuHybrid(fx, null), f = Vk.CpuHybrid(fx, ad);
        string m = Arms(rank, f, Vk.CpuHybrid(fx, pad), a32 is null ? null : Vk.CpuHybrid(fx, a32), digitized: true);
        float effect = Vk.MaxDiff(b, f);
        output.WriteLine($"hybrid {m}, effect {effect:E3}, base max |logit| {b.Max(MathF.Abs):E3}");
        Assert.True(effect > 0.02f, m);
    }
}
