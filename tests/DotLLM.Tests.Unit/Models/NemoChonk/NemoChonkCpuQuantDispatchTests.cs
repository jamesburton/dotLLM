using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Models.NemoChonk;

/// <summary>
/// #2525: the unsloth UD files carry Q2_K / Q3_K / IQ4_XS / IQ-codebook tensors. The CPU host must read them in place with the type's own packed x Q8_K
/// kernel (not the non-in-place <c>GemmDequantRows</c> fallback), and both hosts must say which tensor and type they cannot take.
/// Tiny fixtures: random valid blocks (non-finite scales re-rolled), m = 9 rows, K = 512 (two super-blocks), 3 activation columns.
/// </summary>
public sealed unsafe class NemoChonkCpuQuantDispatchTests
{
    public static IEnumerable<object[]> Types() =>
    [
        [QuantizationType.Q2_K], [QuantizationType.Q3_K], [QuantizationType.IQ4_XS],
        [QuantizationType.IQ1_S], [QuantizationType.IQ1_M], [QuantizationType.IQ2_XXS], [QuantizationType.IQ2_XS],
        [QuantizationType.IQ2_S], [QuantizationType.IQ3_XXS], [QuantizationType.IQ3_S],
    ];

    private const int M = 9, K = 512, N = 3;

    private static byte* RandomWeights(QuantizationType qt, int seed)
    {
        long rowBytes = Dequantize.RowByteSize(K, qt);
        byte* w = (byte*)NativeMemory.AlignedAlloc((nuint)(M * rowBytes), 64);
        var rng = new Random(seed);
        var row = new byte[rowBytes];
        var deq = new float[K];
        for (int r = 0; r < M; r++)
        {
            while (true)
            {
                rng.NextBytes(row);
                fixed (byte* p = row) Dequantize.ToFloat32((nint)p, K, qt, deq);
                if (deq.All(float.IsFinite) && deq.Max(MathF.Abs) < 1e4f) break;   // random fp16 scales can be Inf / NaN / huge: re-roll
            }
            row.CopyTo(new Span<byte>(w + r * rowBytes, (int)rowBytes));
        }
        return w;
    }

    private static float* Activations(int seed)
    {
        float* b = (float*)NativeMemory.AlignedAlloc((nuint)(N * K * sizeof(float)), 64);
        var rng = new Random(seed);
        for (int i = 0; i < N * K; i++) b[i] = rng.NextSingle() * 2f - 1f;
        return b;
    }

    private static void Direct(QuantizationType qt, byte* w, float* b, float* c)
    {
        switch (qt)
        {
            case QuantizationType.Q2_K: MatMul.GemmQ2_K(w, b, c, M, K, N, null, null); break;
            case QuantizationType.Q3_K: MatMul.GemmQ3_K(w, b, c, M, K, N, null, null); break;
            case QuantizationType.IQ4_XS: MatMul.GemmIQ4_XS(w, b, c, M, K, N, null, null); break;
            default: MatMul.GemmIQCodebook(qt, w, b, c, M, K, N, null, null); break;
        }
    }

    /// <summary>
    /// The host's GEMM equals the type's own in-place kernel bit for bit, and (fixture sensitivity) differs from the row-dequant fallback it replaces,
    /// so a host that still routed the type to <c>GemmDequantRows</c> fails the first assertion. Substitution run recorded in the PR.
    /// </summary>
    [Theory]
    [MemberData(nameof(Types))]
    public void HostGemm_ReadsTypeInPlace_NotThroughRowDequant(QuantizationType qt)
    {
        byte* w = RandomWeights(qt, 2525 + (int)qt);
        float* b = Activations(7 + (int)qt);
        float* host = (float*)NativeMemory.AlignedAlloc((nuint)(N * M * sizeof(float)), 64);
        float* direct = (float*)NativeMemory.AlignedAlloc((nuint)(N * M * sizeof(float)), 64);
        float* fallback = (float*)NativeMemory.AlignedAlloc((nuint)(N * M * sizeof(float)), 64);
        try
        {
            NemoChonkTransformerModel.Gemm((nint)w, qt, b, host, M, K, N, null);
            Direct(qt, w, b, direct);
            MatMul.GemmDequantRows(w, qt, b, fallback, M, K, N, null);
            var h = new ReadOnlySpan<float>(host, N * M); var d = new ReadOnlySpan<float>(direct, N * M); var f = new ReadOnlySpan<float>(fallback, N * M);
            Assert.True(h.SequenceEqual(d), $"{qt}: host GEMM differs from the in-place kernel");
            Assert.False(h.SequenceEqual(f), $"{qt}: fixture cannot tell the in-place kernel from the row-dequant fallback");
            // Both are the same product to within the Q8_K activation rounding: a wrong-type kernel would be far off.
            // Bound scaled by the sum of |w||x| (random weights cancel, so the output itself is a poor scale for the Q8_K rounding error).
            long rowBytes = Dequantize.RowByteSize(K, qt);
            var deq = new float[K];
            for (int r = 0; r < M; r++)
            {
                Dequantize.ToFloat32((nint)(w + r * rowBytes), K, qt, deq);
                for (int t = 0; t < N; t++)
                {
                    double mag = 0; for (int j = 0; j < K; j++) mag += Math.Abs(deq[j]) * Math.Abs(b[t * K + j]);
                    Assert.True(Math.Abs(h[t * M + r] - f[t * M + r]) <= 0.01 * mag + 1e-3, $"{qt}[{t},{r}] {h[t * M + r]} vs {f[t * M + r]} (|w||x| = {mag})");
                }
            }
        }
        finally { NativeMemory.AlignedFree(w); NativeMemory.AlignedFree(b); NativeMemory.AlignedFree(host); NativeMemory.AlignedFree(direct); NativeMemory.AlignedFree(fallback); }
    }

    [Theory]
    [MemberData(nameof(Types))]
    public void ReadsInPlace_CoversTheType(QuantizationType qt) => Assert.True(NemoChonkTransformerModel.ReadsInPlace(qt));

    [Fact]
    public void FallbackNotice_NamesFirstTensorAndTypeOfEachFallbackType()
    {
        var notice = NemoChonkTransformerModel.FallbackNotice([
            ("blk.0.attn_q.weight", QuantizationType.Q8_0), ("blk.3.ffn_up_exps.weight", QuantizationType.IQ3_S),
            ("blk.4.attn_k.weight", QuantizationType.Q4_0), ("blk.5.attn_k.weight", QuantizationType.Q4_0), ("blk.5.ffn_up_exps.weight", QuantizationType.MXFP4)]);
        Assert.NotNull(notice);
        Assert.Contains("2 tensor(s) of type Q4_0 (first: blk.4.attn_k.weight)", notice);
        Assert.DoesNotContain("IQ3_S", notice);   // read in place now
        Assert.Null(NemoChonkTransformerModel.FallbackNotice([("blk.0.attn_q.weight", QuantizationType.Q8_0), ("blk.1.x", QuantizationType.IQ4_XS)]));
    }

    /// <summary>
    /// The Vulkan pre-scan is per ROLE (#2525): a type passes only where that role has an in-place kernel, and a refusal names role, type, count and first tensor.
    /// </summary>
    [Fact]
    public void VulkanRefusal_NamesRoleTypeCountAndFirstTensor_BeforeAnyUpload()
    {
        var msg = VulkanNemoChonkTransformerModel.UnsupportedWeightSummary([
            ("token_embd.weight", QuantizationType.IQ4_XS), ("output.weight", QuantizationType.IQ3_S), ("blk.0.attn_q.weight", QuantizationType.Q3_K),
            ("blk.1.attn_q.weight", QuantizationType.Q3_K), ("blk.2.attn_norm.weight", QuantizationType.F32), ("blk.3.ffn_up_exps.weight", QuantizationType.Q6_K),
            ("blk.4.ffn_up_exps.weight", QuantizationType.MXFP4), ("blk.5.attn_q.weight", QuantizationType.Q8_0), ("blk.6.ffn_down_exps.weight", QuantizationType.IQ1_M),
            ("blk.7.attn_k.weight", QuantizationType.F16), ("blk.8.ffn_norm.weight", QuantizationType.Q6_K),
            ("blk.40.ffn_up_exps.weight", QuantizationType.Q4_0)], trunkLayers: 40, allowF32Weights: false);
        Assert.NotNull(msg);
        Assert.Contains("1 embedding tensor(s) of type IQ4_XS (first: token_embd.weight)", msg);
        Assert.Contains("1 dense tensor(s) of type IQ3_S (first: output.weight)", msg);
        Assert.Contains("2 dense tensor(s) of type Q3_K (first: blk.0.attn_q.weight)", msg);
        Assert.Contains("1 routed-expert tensor(s) of type Q6_K (first: blk.3.ffn_up_exps.weight)", msg);
        Assert.Contains("1 routed-expert tensor(s) of type IQ1_M (first: blk.6.ffn_down_exps.weight)", msg);
        Assert.Contains("1 dense tensor(s) of type F16 (first: blk.7.attn_k.weight)", msg);
        Assert.Contains("1 other tensor(s) of type Q6_K (first: blk.8.ffn_norm.weight)", msg);
        Assert.DoesNotContain("Q4_0", msg);   // past the trunk (the unloaded nextn block)
        Assert.DoesNotContain("MXFP4 (first", msg);
        Assert.Null(VulkanNemoChonkTransformerModel.UnsupportedWeightSummary([("blk.0.attn_q.weight", QuantizationType.Q8_0), ("blk.1.ffn_up_exps.weight", QuantizationType.MXFP4), ("blk.0.attn_norm.weight", QuantizationType.F32)], 40, false));
    }

    /// <summary>The per-role type mixes of the six unsloth files (issue #2525 header survey): every one passes the Vulkan pre-scan.</summary>
    [Theory]
    [InlineData("UD-IQ2_XXS", "IQ2_XXS,IQ1_S,IQ2_XS,IQ2_S", "Q5_K,Q6_K,Q8_0,Q4_K,IQ4_XS", "Q4_K")]
    [InlineData("UD-Q2_K_XL", "IQ3_XXS,IQ3_S,IQ2_S,IQ2_XS,Q2_K", "Q6_K,Q8_0,BF16,Q5_K", "Q5_K")]
    [InlineData("UD-IQ3_XXS", "IQ3_XXS,MXFP4,IQ3_S,Q3_K,Q2_K,IQ2_S", "Q6_K,Q8_0,BF16,Q5_K", "Q5_K")]
    [InlineData("UD-Q3_K_XL", "MXFP4,IQ3_S,IQ3_XXS", "Q8_0,Q6_K,BF16,Q5_K", "Q6_K")]
    [InlineData("UD-Q4_K_XL", "MXFP4", "Q8_0", "Q8_0")]
    [InlineData("UD-Q8_K_XL", "MXFP4", "BF16", "BF16")]
    public void VulkanPreScan_AcceptsEveryUnslothFileMix(string file, string experts, string dense, string embedding)
    {
        static QuantizationType P(string s) => Enum.Parse<QuantizationType>(s);
        var w = new List<(string, QuantizationType)> { ("token_embd.weight", P(embedding)), ("blk.0.attn_norm.weight", QuantizationType.F32), ("blk.1.ffn_gate_inp.weight", QuantizationType.F32) };
        int i = 0;
        string[] denseNames = ["attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "ssm_alpha", "ssm_beta", "indexer.attn_q_b", "indexer.attn_k", "ffn_up", "ffn_down",
            "ffn_latent_down", "ffn_latent_up", "ffn_up_shexp", "ffn_down_shexp"];
        foreach (string t in dense.Split(','))
        {
            w.Add(("output.weight", P(t)));
            foreach (string n in denseNames) w.Add(($"blk.{i++ % 40}.{n}.weight", P(t)));
        }
        foreach (string t in experts.Split(',')) { w.Add(($"blk.{i++ % 40}.ffn_up_exps.weight", P(t))); w.Add(($"blk.{i++ % 40}.ffn_down_exps.weight", P(t))); }
        string? msg = VulkanNemoChonkTransformerModel.UnsupportedWeightSummary(w, 40, false);
        Assert.True(msg is null, $"{file}: {msg}");
    }
}
