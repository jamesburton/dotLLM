using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>#2486: the grouped MMQ form policy. Env "1" / "0" wins in both directions; otherwise Intel only; only Q4_K / Q5_K / Q6_K 16- and 32-row tiles have an l128 twin.</summary>
public sealed class GroupedMmqL128PolicyTests
{
    [Theory]
    [InlineData(null, 0x8086u, true)]
    [InlineData(null, 0x1002u, false)]
    [InlineData(null, 0x10DEu, false)]
    [InlineData("1", 0x1002u, true)]
    [InlineData("0", 0x8086u, false)]
    [InlineData("yes", 0x8086u, true)]
    [InlineData("yes", 0x1002u, false)]
    [InlineData("", 0x8086u, true)]
    public void Resolve(string? env, uint vendor, bool expected) => Assert.Equal(expected, GroupedMmqL128Policy.Resolve(env, vendor));

    [Theory]
    [InlineData(MoeGroupedKQuant.Q4_K, 16, "moe_grouped_matmul_q4_k_mmq_l128_n16.spv")]
    [InlineData(MoeGroupedKQuant.Q4_K, 32, "moe_grouped_matmul_q4_k_mmq_l128_n32.spv")]
    [InlineData(MoeGroupedKQuant.Q5_K, 16, "moe_grouped_matmul_q5_k_mmq_l128_n16.spv")]
    [InlineData(MoeGroupedKQuant.Q5_K, 32, "moe_grouped_matmul_q5_k_mmq_l128_n32.spv")]
    [InlineData(MoeGroupedKQuant.Q6_K, 16, "moe_grouped_matmul_q6_k_mmq_l128_n16.spv")]
    [InlineData(MoeGroupedKQuant.Q6_K, 32, "moe_grouped_matmul_q6_k_mmq_l128_n32.spv")]
    [InlineData(MoeGroupedKQuant.Q4_K, 64, null)]
    [InlineData(MoeGroupedKQuant.Iq4Xs, 32, null)]
    public void L128Name(MoeGroupedKQuant q, int tileN, string? expected) => Assert.Equal(expected, GroupedMmqL128Policy.L128Name(q, tileN));
}
