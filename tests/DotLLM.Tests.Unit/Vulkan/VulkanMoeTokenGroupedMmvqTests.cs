using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 multi-row experts: the token-grouped indexed MMVQ (<see cref="MoeIndexedMatmulTokenGroupedKernel"/>), where the workgroup of the first
/// expanded row that selects an expert computes every row selecting it from one pass over the weights. Two oracles per case:
/// (1) the shipped per-row kernel (multi-row K-quant MMVQ / IQ4_XS V2 MMVQ) on the same Q8_1 bytes: same lane layout and per-row accumulation order,
/// so the bound is a few ULP; (2) the CPU dequant GEMM (int8-activation tolerance). Routing patterns are real top-k shapes (topK = 8 distinct experts
/// per token): tokens sharing experts, disjoint tokens, and all tokens on the same experts (the largest groups), at the real Qwen4-35B-A3B shapes
/// (gate/up M = 512, K = 2048 with the per-token activation via xDiv = topK; down M = 2048, K = 512 with a per-row activation), wave32 and wave64.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMoeTokenGroupedMmvqTests
{
    public enum Routing { Shared, Disjoint, AllSame }

    private const int TopK = 8;
    private const int NumExperts = 32;

    public static IEnumerable<object[]> Cases()
    {
        foreach (var q in new[] { MoeTokenGroupedQuant.Q4_K, MoeTokenGroupedQuant.Q5_K, MoeTokenGroupedQuant.Q6_K, MoeTokenGroupedQuant.IQ4_XS })
        {
            // gate/up shape (per-token activation broadcast to its topK slots) and down shape (per-row activation)
            yield return new object[] { q, 3, Routing.Shared, 512, 2048, true, false };
            yield return new object[] { q, 2, Routing.Disjoint, 512, 2048, true, false };
            yield return new object[] { q, 8, Routing.AllSame, 512, 2048, true, true };
            yield return new object[] { q, 5, Routing.Shared, 2048, 512, false, false };
            yield return new object[] { q, 4, Routing.Disjoint, 2048, 512, false, true };
            yield return new object[] { q, 7, Routing.AllSame, 2048, 512, false, false };
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void MatchesPerRowKernelAndCpu(MoeTokenGroupedQuant q, int tokens, Routing routing, int m, int k, bool perToken, bool wave64)
        => Run(q, tokens, routing, m, k, perToken, wave64, tokensPerPass: tokens);

    /// <summary>Groups larger than the tokens-per-pass specialization take further passes over the weights (chunk loop).</summary>
    [SkippableTheory]
    [InlineData(MoeTokenGroupedQuant.Q4_K, 5, 2)]
    [InlineData(MoeTokenGroupedQuant.Q5_K, 8, 3)]
    [InlineData(MoeTokenGroupedQuant.Q6_K, 6, 4)]
    [InlineData(MoeTokenGroupedQuant.IQ4_XS, 7, 2)]
    public void GroupsLargerThanTokensPerPass_TakeExtraPasses(MoeTokenGroupedQuant q, int tokens, int tokensPerPass)
        => Run(q, tokens, Routing.AllSame, 512, 2048, perToken: true, wave64: false, tokensPerPass);

    /// <summary>
    /// #2239 D5: the vectorised-read Q5_K shader (<c>moe_indexed_matmul_q5_k_mmvq_tg_v.comp</c>) is BIT-identical to the scalar-read one (same integer dots, same float
    /// expressions), on the gate/up shape (per-token activation) and the down shape, including the multi-pass group.
    /// </summary>
    [SkippableTheory]
    [InlineData(3, Routing.Shared, 512, 2048, true, 3)]
    [InlineData(2, Routing.Disjoint, 512, 2048, true, 2)]
    [InlineData(5, Routing.AllSame, 2048, 512, false, 2)]
    [InlineData(8, Routing.Shared, 2048, 512, false, 8)]
    public void Q5K_VectorisedReads_AreBitIdenticalToScalarReads(int tokens, Routing routing, int m, int k, bool perToken, int tokensPerPass)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "integer-dot-product unavailable.");
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var tg = MoeIndexedMatmulTokenGroupedKernel.TryCreate(device, spvDir, MoeTokenGroupedQuant.Q5_K, 2);
        Skip.If(tg is null, "token-grouped kernel unavailable");
        Assert.True(tg!.HasVectorisedVariant, "moe_indexed_matmul_q5_k_mmvq_tg_v.spv missing: vectorized:true would silently run the scalar shader and the comparison would be vacuous");
        var rng = new Random(0x2239D5 + tokens * 13 + m);
        byte[] bank = Enumerable.Range(0, NumExperts).SelectMany(_ => Q5KFixture.QuantizeRows(Q4KFixture.RandomFloats(rng, m * k, 0.1f), m, k)).ToArray();
        int[] indices = Route(rng, tokens, routing);
        int n = tokens * TopK, xDiv = perToken ? TopK : 1, xRows = perToken ? tokens : n;
        float[] x = Q4KFixture.RandomFloats(rng, xRows * k, 1f);
        float[] scalar = Launch(device, quant, bank, x, indices, xRows, k, m, n, (cb, b, xq, xds, idx, y) => tg!.Record(cb, b, xq, xds, idx, y, m, k, n, NumExperts, tokensPerPass, xDiv, vectorized: false));
        float[] vec = Launch(device, quant, bank, x, indices, xRows, k, m, n, (cb, b, xq, xds, idx, y) => tg!.Record(cb, b, xq, xds, idx, y, m, k, n, NumExperts, tokensPerPass, xDiv, vectorized: true));
        Assert.True(scalar.Max(MathF.Abs) > 0);
        for (int i = 0; i < scalar.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(scalar[i]) == BitConverter.SingleToInt32Bits(vec[i]), $"cell {i}: scalar {scalar[i]:G9} vs vectorised {vec[i]:G9}");
    }

    private static void Run(MoeTokenGroupedQuant q, int tokens, Routing routing, int m, int k, bool perToken, bool wave64, int tokensPerPass)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string? savedWave = Environment.GetEnvironmentVariable(Wave32SubgroupControl.DisableWave32EnvVar);
        Environment.SetEnvironmentVariable(Wave32SubgroupControl.DisableWave32EnvVar, wave64 ? "1" : null);
        try
        {
            using var device = VulkanDevice.Create();
            Skip.IfNot(device.HasIntegerDotProduct, "integer-dot-product unavailable.");
            using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
            using var tg = MoeIndexedMatmulTokenGroupedKernel.TryCreate(device, spvDir, q, rowsPerGroup: q == MoeTokenGroupedQuant.IQ4_XS ? 1 : 2)
                ?? throw new Xunit.Sdk.XunitException($"{MoeIndexedMatmulTokenGroupedKernel.SpvName(q)} missing or unsupported.");
            using var kq = q == MoeTokenGroupedQuant.IQ4_XS ? null : MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, (MoeGroupedKQuant)(int)q, rowsPerGroup: 2);
            using var iq = q == MoeTokenGroupedQuant.IQ4_XS ? MoeIndexedMatmulIqMmvqKernel.TryCreate(device, spvDir, MoeIqQuant.IQ4_XS, v2: true) : null;
            Assert.True(kq is not null || iq is not null, "reference kernel missing");

            var rng = new Random(0x2239 + (int)q * 101 + tokens * 13 + (int)routing * 7 + m);
            var experts = Enumerable.Range(0, NumExperts).Select(_ => QuantizeRows(q, Q4KFixture.RandomFloats(rng, m * k, 0.1f), m, k)).ToArray();
            byte[] bank = experts.SelectMany(b => b).ToArray();
            int[] indices = Route(rng, tokens, routing);
            int n = tokens * TopK;
            int xDiv = perToken ? TopK : 1;
            int xRows = perToken ? tokens : n;
            float[] x = Q4KFixture.RandomFloats(rng, xRows * k, 1f);
            if (routing != Routing.Disjoint) Assert.True(indices.Distinct().Count() < n, "fixture must contain rows sharing an expert");

            float[] viaTg = Launch(device, quant, bank, x, indices, xRows, k, m, n,
                (cb, b, xq, xds, idx, y) => tg.Record(cb, b, xq, xds, idx, y, m, k, n, NumExperts, tokensPerPass, xDiv));
            float[] viaRef = Launch(device, quant, bank, x, indices, xRows, k, m, n, (cb, b, xq, xds, idx, y) =>
            {
                if (kq is not null) kq.Record(cb, b, xq, xds, idx, y, m, k, n, NumExperts, xDiv);
                else iq!.Record(cb, b, xq, xds, idx, y, m, k, n, NumExperts, xDiv);
            });
            Assert.True(tg.RecordCount > 0);

            float scale = viaRef.Max(MathF.Abs);
            for (int i = 0; i < viaRef.Length; i++)
                Assert.True(MathF.Abs(viaRef[i] - viaTg[i]) <= 1e-5f * scale + 1e-6f,
                    $"{q} T={tokens} {routing} cell {i} (row {i / m}, expert {indices[i / m]}): per-row kernel {viaRef[i]:G9} vs token-grouped {viaTg[i]:G9}");

            for (int r = 0; r < n; r++)
            {
                float[] cpu = CpuGemm(q, experts[indices[r]], x.AsSpan((r / xDiv) * k, k).ToArray(), m, k);
                for (int c = 0; c < m; c++)
                    Assert.True(MathF.Abs(cpu[c] - viaTg[r * m + c]) <= 0.02f * scale + 1e-3f,
                        $"{q} row {r} col {c}: cpu {cpu[c]:G6} vs token-grouped {viaTg[r * m + c]:G6}");
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable(Wave32SubgroupControl.DisableWave32EnvVar, savedWave);
        }
    }

    /// <summary>Top-k-shaped ids: every token picks <see cref="TopK"/> DISTINCT experts.</summary>
    internal static int[] Route(Random rng, int tokens, Routing routing)
    {
        var ids = new int[tokens * TopK];
        var first = Enumerable.Range(0, NumExperts).OrderBy(_ => rng.Next()).Take(TopK).ToArray();
        for (int t = 0; t < tokens; t++)
        {
            int[] pick = routing switch
            {
                Routing.AllSame => first.OrderBy(_ => rng.Next()).ToArray(),   // same set, different slot order per token
                Routing.Disjoint => Enumerable.Range(0, TopK).Select(j => (t * TopK + j * 1 + 3) % NumExperts).ToArray(),
                // Shared: half of the experts drawn from a small common pool, half random, still distinct within the token.
                _ => first.Take(4).OrderBy(_ => rng.Next()).Take(2 + (t % 3))
                        .Concat(Enumerable.Range(0, NumExperts).OrderBy(_ => rng.Next())).Distinct().Take(TopK).OrderBy(_ => rng.Next()).ToArray(),
            };
            Assert.Equal(TopK, pick.Distinct().Count());
            pick.CopyTo(ids, t * TopK);
        }
        if (routing == Routing.Disjoint) Assert.Equal(ids.Length, ids.Distinct().Count());
        return ids;
    }

    internal static byte[] QuantizeRows(MoeTokenGroupedQuant q, float[] w, int m, int k) => q switch
    {
        MoeTokenGroupedQuant.Q4_K => Q4KFixture.QuantizeRows(w, m, k),
        MoeTokenGroupedQuant.Q5_K => Q5KFixture.QuantizeRows(w, m, k),
        MoeTokenGroupedQuant.Q6_K => Q6KFixture.QuantizeRows(w, m, k),
        _ => Iq4Fixture.QuantizeRowsIq4Xs(w, m, k),
    };

    internal static float[] CpuGemm(MoeTokenGroupedQuant q, byte[] w, float[] x, int m, int k) => q switch
    {
        MoeTokenGroupedQuant.Q4_K => Q4KFixture.CpuGemmQ4K(w, x, m, k, 1),
        MoeTokenGroupedQuant.Q5_K => Q5KFixture.CpuGemmQ5K(w, x, m, k, 1),
        MoeTokenGroupedQuant.Q6_K => Q6KFixture.CpuGemmQ6K(w, x, m, k, 1),
        _ => Iq4Fixture.CpuGemmIq4Xs(w, x, m, k, 1),
    };

    internal delegate void RecordFn(nint cmdBuf, VulkanDevice.Buffer bank, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds, VulkanDevice.Buffer idx, VulkanDevice.Buffer y);

    internal static float[] Launch(VulkanDevice device, QuantizeQ8_1RowsKernel quant, byte[] bank, float[] x, int[] indices, int xRows, int k, int m, int n, RecordFn record)
    {
        using var bankBuf = device.Allocate(((long)bank.Length + 3) & ~3L);
        using var xBuf = device.Allocate((long)x.Length * sizeof(float));
        using var xqBuf = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(xRows, k));
        using var xdsBuf = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(xRows, k));
        using var idxBuf = device.Allocate((long)indices.Length * sizeof(int));
        using var yBuf = device.Allocate((long)n * m * sizeof(float));
        device.Upload(new ReadOnlySpan<byte>(bank), bankBuf);
        device.Upload(x, xBuf);
        device.Upload(MemoryMarshal.AsBytes<int>(indices), idxBuf);
        device.Upload(Enumerable.Repeat(float.NaN, n * m).ToArray(), yBuf);   // a row the kernel forgets stays NaN and fails both oracles
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quant.Record(ctx.CommandBuffer, xBuf, xqBuf, xdsBuf, xRows, k);
            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            record(ctx.CommandBuffer, bankBuf, xqBuf, xdsBuf, idxBuf, yBuf);
            ctx.SubmitAndWait();
        }
        float[] y = new float[(long)n * m];
        device.Download(yBuf, y);
        return y;
    }
}
