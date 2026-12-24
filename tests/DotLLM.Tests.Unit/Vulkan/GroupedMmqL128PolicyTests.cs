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

    /// <summary>
    /// A temp SPIR-V dir holding every shipped and l128 grouped name (empty files), so the choice depends only on env and vendor.
    /// </summary>
    private sealed class FakeSpvDir : IDisposable
    {
        public string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "dotllm-2486-" + Guid.NewGuid().ToString("N"));

        public FakeSpvDir()
        {
            Directory.CreateDirectory(Path);
            foreach (var q in new[] { MoeGroupedKQuant.Q4_K, MoeGroupedKQuant.Q5_K, MoeGroupedKQuant.Q6_K, MoeGroupedKQuant.Iq4Xs })
            foreach (int n in new[] { 16, 32, 64 })
            {
                File.WriteAllBytes(System.IO.Path.Combine(Path, MoeGroupedMatmulKQuantMmqKernel.SpvName(q, n)), []);
                if (GroupedMmqL128Policy.L128Name(q, n) is { } l) File.WriteAllBytes(System.IO.Path.Combine(Path, l), []);
            }
        }

        public void Dispose() { try { Directory.Delete(Path, recursive: true); } catch (IOException) { } }
    }

    // Pre-#2486 names, spelled out (not derived from SpvName) so a change to the shipped mapping is caught here too.
    [Theory]
    [InlineData(0x1002u, null)]
    [InlineData(0x10DEu, null)]
    [InlineData(0x8086u, "0")]
    public void NonIntelOrOptOut_LoadsPrePrShaders_AndNoQ6KSixteenRowTwin(uint vendor, string? env)
    {
        using var dir = new FakeSpvDir();
        (MoeGroupedKQuant q, int n, string name)[] expected =
        [
            (MoeGroupedKQuant.Q4_K, 16, "moe_grouped_matmul_q4_k_mmq_n16.spv"),
            (MoeGroupedKQuant.Q4_K, 32, "moe_grouped_matmul_q4_k_mmq_n32.spv"),
            (MoeGroupedKQuant.Q4_K, 64, "moe_grouped_matmul_q4_k_mmq.spv"),
            (MoeGroupedKQuant.Q5_K, 16, "moe_grouped_matmul_q5_k_mmq_n16.spv"),
            (MoeGroupedKQuant.Q5_K, 32, "moe_grouped_matmul_q5_k_mmq_n32.spv"),
            (MoeGroupedKQuant.Q5_K, 64, "moe_grouped_matmul_q5_k_mmq.spv"),
            (MoeGroupedKQuant.Q6_K, 32, "moe_grouped_matmul_q6_k_mmq_n32.spv"),
            (MoeGroupedKQuant.Q6_K, 64, "moe_grouped_matmul_q6_k_mmq.spv"),
            (MoeGroupedKQuant.Iq4Xs, 32, "moe_grouped_matmul_iq4_xs_mmq_n32.spv"),
        ];
        foreach (var (q, n, name) in expected)
            Assert.Equal(name, MoeGroupedMatmulKQuantMmqKernel.VariantFileName(q, n, env, vendor, dir.Path));

        Assert.False(MoeGroupedMatmulKQuantMmqKernel.WantsSixteenRow(MoeGroupedKQuant.Q6_K, env, vendor, dir.Path));
        Assert.False(MoeGroupedMatmulKQuantMmqKernel.WantsSixteenRow(MoeGroupedKQuant.Iq4Xs, env, vendor, dir.Path));
        Assert.True(MoeGroupedMatmulKQuantMmqKernel.WantsSixteenRow(MoeGroupedKQuant.Q4_K, env, vendor, dir.Path));
        Assert.True(MoeGroupedMatmulKQuantMmqKernel.WantsSixteenRow(MoeGroupedKQuant.Q5_K, env, vendor, dir.Path));
    }

    [Theory]
    [InlineData(0x8086u, null)]
    [InlineData(0x1002u, "1")]
    public void IntelOrOptIn_LoadsL128_AndQ6KSixteenRowTwin(uint vendor, string? env)
    {
        using var dir = new FakeSpvDir();
        Assert.Equal("moe_grouped_matmul_q4_k_mmq_l128_n16.spv", MoeGroupedMatmulKQuantMmqKernel.VariantFileName(MoeGroupedKQuant.Q4_K, 16, env, vendor, dir.Path));
        Assert.Equal("moe_grouped_matmul_q5_k_mmq_l128_n32.spv", MoeGroupedMatmulKQuantMmqKernel.VariantFileName(MoeGroupedKQuant.Q5_K, 32, env, vendor, dir.Path));
        Assert.Equal("moe_grouped_matmul_q6_k_mmq_l128_n16.spv", MoeGroupedMatmulKQuantMmqKernel.VariantFileName(MoeGroupedKQuant.Q6_K, 16, env, vendor, dir.Path));
        Assert.Equal("moe_grouped_matmul_q4_k_mmq.spv", MoeGroupedMatmulKQuantMmqKernel.VariantFileName(MoeGroupedKQuant.Q4_K, 64, env, vendor, dir.Path));
        Assert.Equal("moe_grouped_matmul_iq4_xs_mmq_n32.spv", MoeGroupedMatmulKQuantMmqKernel.VariantFileName(MoeGroupedKQuant.Iq4Xs, 32, env, vendor, dir.Path));
        Assert.True(MoeGroupedMatmulKQuantMmqKernel.WantsSixteenRow(MoeGroupedKQuant.Q6_K, env, vendor, dir.Path));
    }

    [Fact]
    public void Intel_MissingL128Spv_FallsBackToShipped_AndNoQ6KTwin()
    {
        string empty = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "dotllm-2486-empty-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(empty);
        try
        {
            Assert.Equal("moe_grouped_matmul_q4_k_mmq_n32.spv", MoeGroupedMatmulKQuantMmqKernel.VariantFileName(MoeGroupedKQuant.Q4_K, 32, null, 0x8086u, empty));
            Assert.False(MoeGroupedMatmulKQuantMmqKernel.WantsSixteenRow(MoeGroupedKQuant.Q6_K, null, 0x8086u, empty));
        }
        finally { Directory.Delete(empty, recursive: true); }
    }
}
