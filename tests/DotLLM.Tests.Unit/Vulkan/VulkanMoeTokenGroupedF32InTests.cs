using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 D4: <see cref="MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel"/> (token-grouped Q5_K down on the F32 gate/up rows with SwiGLU in the read) against a
/// host reference over the SAME packed weight bytes, and bit-for-bit against the one-row D1 kernel run per row. The routing patterns are the ones grouping
/// can get wrong: experts shared by several tokens, experts used once, all rows on one expert (group larger than the pass specialization: extra passes),
/// and rows on both halves of the 2x32-lane leader ballot (n &gt; 32). The output is pre-filled with a NaN sentinel, so a row a non-leader workgroup should
/// have left to its leader but that the leader never wrote is visible. The kernel does not apply the router weight (the multi-row combine does): a folded
/// weight would move every row against the reference (the double-weighting mutant, see the PR).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMoeTokenGroupedF32InTests
{
    private const double Tol = 2e-4;   // F32 activation, F32 accumulation: reduction-order noise only

    public enum Routing { Shared, Disjoint, AllSame, TwoHalves }

    private static int[] Indices(Routing r, int n, int numExperts) => r switch
    {
        Routing.Disjoint => Enumerable.Range(0, n).Select(i => (i * 5 + 2) % numExperts).ToArray(),
        Routing.AllSame => Enumerable.Repeat(numExperts / 2, n).ToArray(),
        // rows 0..n-1 take experts from a pool of 5: ~n/5 rows per expert (some 3-4, some 1-2), spread over both ballot halves
        Routing.TwoHalves => Enumerable.Range(0, n).Select(i => (i * 3 + (i >= 32 ? 1 : 0)) % 5 % numExperts).ToArray(),
        _ => Enumerable.Range(0, n).Select(i => (i / 3 * 7 + i % 3) % numExperts).ToArray(),   // groups of up to 3 neighbours share an expert, others differ
    };

    [SkippableTheory]
    [InlineData(2, Routing.Shared, 3, 24, 2048, 512, false)]    // Qwen4-35B-A3B verify down at 3 tokens: n = 24, M = hidden, K = expert intermediate
    [InlineData(4, Routing.Shared, 3, 24, 2048, 512, false)]
    [InlineData(2, Routing.Disjoint, 2, 16, 2048, 512, false)]
    [InlineData(2, Routing.TwoHalves, 5, 40, 2048, 512, false)]  // rows 32..39 live in the second ballot word
    [InlineData(2, Routing.AllSame, 8, 64, 512, 1024, false)]    // 64 rows, one expert: every row is a member of one leader
    [InlineData(2, Routing.AllSame, 2, 20, 256, 512, false)]     // 20 rows on one expert, 2 per pass: extra passes
    [InlineData(1, Routing.AllSame, 3, 9, 8, 256, false)]        // single super-block, NR = 1
    [InlineData(2, Routing.Shared, 3, 24, 2048, 512, true)]      // wave64 default subgroup (32-lane workgroup, upper half inactive)
    public void MatchesHostReference(int nr, Routing routing, int tokensPerPass, int n, int m, int k, bool wave64)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string? savedWave = Environment.GetEnvironmentVariable(Wave32SubgroupControl.DisableWave32EnvVar);
        Environment.SetEnvironmentVariable(Wave32SubgroupControl.DisableWave32EnvVar, wave64 ? "1" : null);
        try
        {
            using var device = VulkanDevice.Create();
            Skip.If(wave64 && device.SubgroupSize != 64 && device.SubgroupSize < 32, "needs a wave64 default subgroup");
            using var kernel = MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel.TryCreate(device, spvDir, nr);
            Skip.If(kernel is null, "the token-grouped F32-activation down needs 32-lane subgroups.");

            const int numExperts = 16;
            var rng = new Random(0x2239D4 + nr * 13 + n * 7 + m + k);
            var experts = Enumerable.Range(0, numExperts)
                .Select(_ => Q5KFixture.QuantizeRows(Q4KFixture.RandomFloats(rng, m * k, 0.1f), m, k)).ToArray();
            byte[] bank = experts.SelectMany(b => b).ToArray();
            float[] gate = Q4KFixture.RandomFloats(rng, n * k, 3f);
            float[] up = Q4KFixture.RandomFloats(rng, n * k, 1.5f);
            int[] indices = Indices(routing, n, numExperts);

            using var bankBuf = device.Allocate(((long)bank.Length + 3) & ~3L);
            using var gateBuf = device.Allocate((long)gate.Length * sizeof(float));
            using var upBuf = device.Allocate((long)up.Length * sizeof(float));
            using var idxBuf = device.Allocate((long)n * sizeof(int));
            using var yBuf = device.Allocate((long)n * m * sizeof(float));
            device.Upload(new ReadOnlySpan<byte>(bank), bankBuf);
            device.Upload(gate, gateBuf);
            device.Upload(up, upBuf);
            device.Upload(MemoryMarshal.AsBytes<int>(indices), idxBuf);
            device.Upload(Enumerable.Repeat(float.NaN, n * m).ToArray(), yBuf);   // sentinel: an unwritten row stays NaN
            kernel!.Launch(bankBuf, gateBuf, upBuf, idxBuf, yBuf, m, k, n, numExperts, tokensPerPass);
            float[] y = new float[(long)n * m];
            device.Download(yBuf, y);

            float maxAbs = 0;
            var expected = new float[(long)n * m];
            for (int r = 0; r < n; r++)
            {
                float[] x = new float[k];
                for (int i = 0; i < k; i++)
                {
                    float g = gate[r * k + i];
                    x[i] = g * (1.0f / (1.0f + MathF.Exp(-g))) * up[r * k + i];
                }
                float[] row = Q5KFixture.CpuGemmQ5K(experts[indices[r]], x, m, k, 1);
                for (int c = 0; c < m; c++) { expected[(long)r * m + c] = row[c]; maxAbs = MathF.Max(maxAbs, MathF.Abs(row[c])); }
            }
            Assert.True(maxAbs > 0, "the oracle is all zero - the comparison is vacuous");
            int shared = indices.GroupBy(i => i).Count(g => g.Count() > 1);
            if (routing is Routing.Shared or Routing.AllSame or Routing.TwoHalves) Assert.True(shared > 0, "the fixture shares no expert between rows - grouping is not exercised");
            for (int i = 0; i < expected.Length; i++)
                Assert.True(MathF.Abs(expected[i] - y[i]) <= Tol * maxAbs + 1e-6, $"cell {i} (row {i / m}, col {i % m}, expert {indices[i / m]}): expected {expected[i]:G7} got {y[i]:G7} (maxAbs {maxAbs:G6})");
        }
        finally { Environment.SetEnvironmentVariable(Wave32SubgroupControl.DisableWave32EnvVar, savedWave); }
    }

    /// <summary>The grouped kernel equals the one-row D1 kernel row for row (same per-row arithmetic), with the router weight folded to 1.</summary>
    [SkippableFact]
    public void EqualsOneRowKernelPerRow()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var tg = MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel.TryCreate(device, spvDir, 4);
        using var one = MoeIndexedMatmulQ5KF32InSwigluKernel.TryCreate(device, spvDir, 4);
        Skip.If(tg is null || one is null, "needs the wave32 F32-activation kernels");
        const int n = 24, m = 2048, k = 512, numExperts = 16;
        var rng = new Random(0x2239D4F);
        byte[] bank = Enumerable.Range(0, numExperts).SelectMany(_ => Q5KFixture.QuantizeRows(Q4KFixture.RandomFloats(rng, m * k, 0.1f), m, k)).ToArray();
        float[] gate = Q4KFixture.RandomFloats(rng, n * k, 3f), up = Q4KFixture.RandomFloats(rng, n * k, 1.5f);
        int[] indices = Indices(Routing.Shared, n, numExperts);
        using var bankBuf = device.Allocate(((long)bank.Length + 3) & ~3L);
        using var gateBuf = device.Allocate((long)gate.Length * 4);
        using var upBuf = device.Allocate((long)up.Length * 4);
        using var idxBuf = device.Allocate((long)n * 4);
        using var wBuf = device.Allocate((long)n * 4);
        using var yTg = device.Allocate((long)n * m * 4);
        using var yOne = device.Allocate((long)n * m * 4);
        device.Upload(new ReadOnlySpan<byte>(bank), bankBuf); device.Upload(gate, gateBuf); device.Upload(up, upBuf);
        device.Upload(MemoryMarshal.AsBytes<int>(indices), idxBuf); device.Upload(Enumerable.Repeat(1f, n).ToArray(), wBuf);
        tg!.Launch(bankBuf, gateBuf, upBuf, idxBuf, yTg, m, k, n, numExperts, 3);
        one!.Launch(bankBuf, gateBuf, upBuf, idxBuf, wBuf, yOne, m, k, n, numExperts);
        float[] a = new float[n * m], b = new float[n * m];
        device.Download(yTg, a); device.Download(yOne, b);
        float maxAbs = b.Max(MathF.Abs);
        Assert.True(maxAbs > 0);
        for (int i = 0; i < a.Length; i++) Assert.True(MathF.Abs(a[i] - b[i]) <= 1e-6 * maxAbs, $"cell {i}: grouped {a[i]:G9} vs one-row {b[i]:G9}");
    }
}
