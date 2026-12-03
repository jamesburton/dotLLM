using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Tests.Unit.Models.Flint;
using Xunit;

namespace DotLLM.Tests.Unit.Cpu.Kernels;

/// <summary>
/// #1158: the routed-expert down projection rescales its input row by a power of two when <c>max|row| &gt; 1024</c>
/// (llama.cpp <c>build_amax_src1_f16</c>). Real Flint reaches ~13000 there; the Q8_1 block sum <c>s = d * Σq</c> is stored as F16,
/// overflowed to inf and turned the layer into NaN (an out-of-range expert index in the next layer's routing).
/// </summary>
public sealed unsafe class MoeDownInputRescaleTests
{
    [Fact]
    public void Small_Rows_Are_Untouched()
    {
        var row = new float[64];
        for (int i = 0; i < row.Length; i++) row[i] = (i - 32) * 32f;   // max |x| = 1024: the boundary stays untouched
        var copy = (float[])row.Clone();
        fixed (float* p = row)
            Assert.Equal(1f, MoeSwiGluMlp.RescaleDownInputForF16Sums(p, row.Length));
        Assert.Equal(copy, row);
    }

    [Fact]
    public void Large_Rows_Are_Divided_Exactly_By_A_Power_Of_Two()
    {
        var row = new float[64];
        var rng = new Random(1158);
        for (int i = 0; i < row.Length; i++) row[i] = (float)(rng.NextDouble() * 2 - 1) * 1000f;
        row[5] = 13036.78f;   // the real-model maximum: ceil(log2(13036.78 / 1024)) = 4
        var copy = (float[])row.Clone();
        float e;
        fixed (float* p = row)
            e = MoeSwiGluMlp.RescaleDownInputForF16Sums(p, row.Length);
        Assert.Equal(16f, e);
        for (int i = 0; i < row.Length; i++)
            Assert.Equal(copy[i], row[i] * e);   // exact: power-of-two scaling round-trips bit for bit
    }

    /// <summary>
    /// One Q4_1 expert whose SwiGLU output is ~2e5 per element: without the rescale every Q8_1 block sum of the down input
    /// overflows F16. Both routed paths (grouped GEMM and the n=1 decode fast path) must stay finite and match an F32 reference.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Q4_1_Expert_With_Huge_SwiGLU_Output_Stays_Finite(bool decodeFastPath)
    {
        const int hidden = 64, inter = 64;
        var rng = new Random(7);
        float[] gate = Fill(inter * hidden, () => 1.5f + 0.05f * (float)rng.NextDouble());
        float[] up = Fill(inter * hidden, () => 1.5f + 0.05f * (float)rng.NextDouble());
        float[] down = Fill(hidden * inter, () => 0.01f * (float)(rng.NextDouble() * 2 - 1));
        float[] x = Fill(hidden, () => 5f + (float)rng.NextDouble());
        byte[] gq = SyntheticFlintGguf.EncodeQ4_1(gate), uq = SyntheticFlintGguf.EncodeQ4_1(up), dq = SyntheticFlintGguf.EncodeQ4_1(down);

        var (expected, scale) = Reference(gq, uq, dq, x, hidden, inter);
        var output = new float[hidden];
        using var pool = decodeFastPath ? new ComputeThreadPool(4) : null;
        fixed (byte* g = gq) fixed (byte* u = uq) fixed (byte* d = dq)
        {
            MoeSwiGluMlp.ExecuteRoutedFromAssignments(
                hidden: x,
                gateExpsRawBase: (nint)g, gateExpsQt: QuantizationType.Q4_1, gateExpsRowBytes: gq.Length, gateExpsF32Ptrs: default,
                upExpsRawBase: (nint)u, upExpsQt: QuantizationType.Q4_1, upExpsRowBytes: uq.Length, upExpsF32Ptrs: default,
                downExpsRawBase: (nint)d, downExpsQt: QuantizationType.Q4_1, downExpsRowBytes: dq.Length, downExpsF32Ptrs: default,
                assignExpert: [0], assignWeight: [1f],
                bucketCursors: [0, 1], bucketTokens: [0], bucketSlots: [0],
                uniqueExperts: [0], uniqueExpertCount: 1,
                output: output,
                numExperts: 1, numExpertsPerTok: 1, hiddenSize: hidden, intermediateSize: inter, seqLen: 1,
                sharedGateProj: default, sharedUpProj: default, sharedDownProj: default,
                sharedIntermediateSize: 0, sharedExpertGate: default,
                loraAdapter: null, loraLayer: -1,
                threadPool: pool,
                packedLegacyExperts: true);
        }

        for (int i = 0; i < hidden; i++)
        {
            Assert.True(float.IsFinite(output[i]), $"output[{i}] = {output[i]}");
            // Each output is a cancelling sum of ~3000-sized terms, so the Q8_1 activation error is judged against sum |term|.
            Assert.True(MathF.Abs(output[i] - expected[i]) <= 0.01f * scale[i],
                $"output[{i}] = {output[i]}, expected {expected[i]} (sum |term| {scale[i]})");
        }
    }

    /// <summary>
    /// #2130: a per-expert down_proj LoRA delta under the F16-range rescale. The down input is divided by 2^k (k per row), the delta is computed from the
    /// SAME rescaled input, and base + delta are multiplied back by 2^k together. Two tokens with different k (huge row, and a 100x smaller row) pin the
    /// per-row mapping. Oracle: F32 base reference + double-precision delta <c>alpha/rank * A * (B . h)</c> from the UN-rescaled h. The two plausible
    /// regressions (delta added after the scatter, i.e. missing the 2^k; delta from the un-rescaled input but still multiplied by 2^k) are shown to be
    /// far from the oracle on this fixture, so a surviving kernel can only be the right one.
    /// </summary>
    [Fact]
    public void Down_Lora_Delta_Is_Rescaled_With_The_Base()
    {
        const int hidden = 64, inter = 64, tokens = 2;
        var rng = new Random(2130);
        float[] gate = Fill(inter * hidden, () => 1.5f + 0.05f * (float)rng.NextDouble());
        float[] up = Fill(inter * hidden, () => 1.5f + 0.05f * (float)rng.NextDouble());
        float[] down = Fill(hidden * inter, () => 0.01f * (float)(rng.NextDouble() * 2 - 1));
        float[] x = new float[tokens * hidden];
        for (int i = 0; i < hidden; i++) { x[i] = 5f + (float)rng.NextDouble(); x[hidden + i] = 0.1f * x[i]; }
        byte[] gq = SyntheticFlintGguf.EncodeQ4_1(gate), uq = SyntheticFlintGguf.EncodeQ4_1(up), dq = SyntheticFlintGguf.EncodeQ4_1(down);

        // Rank-1 down_proj adapter (alpha/rank = 1): B [inter], A [hidden].
        nint bHandle = LoraAdapter.AllocAligned(inter), aHandle = LoraAdapter.AllocAligned(hidden);
        var bSpan = new Span<float>((void*)bHandle, inter);
        var aSpan = new Span<float>((void*)aHandle, hidden);
        for (int i = 0; i < inter; i++) bSpan[i] = 0.2f * (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < hidden; i++) aSpan[i] = (rng.Next(2) == 0 ? -1f : 1f) * (0.5f + 0.5f * (float)rng.NextDouble());
        using var adapter = new LoraAdapter("rescale-down", rank: 1, alpha: 1f, targetModules: ["mlp.experts.0.down_proj"]);
        adapter.AddLayerWeights(0, "mlp.experts.0.down_proj", new LoraLayerWeights(AHandle: aHandle, BHandle: bHandle, InputDim: inter, OutputDim: hidden));

        float[] G = Dequant(gq, inter * hidden), U = Dequant(uq, inter * hidden);
        var expected = new float[tokens * hidden];
        var tolerance = new float[tokens * hidden];
        var tooSmall = new float[tokens * hidden];   // delta added after the scatter (missing x 2^k)
        var tooBig = new float[tokens * hidden];     // delta from the un-rescaled input, then x 2^k again
        var rescale = new float[tokens];
        for (int t = 0; t < tokens; t++)
        {
            var (y, abs) = Reference(gq, uq, dq, x.AsSpan(t * hidden, hidden).ToArray(), hidden, inter);
            var h = new double[inter];
            double amax = 0;
            for (int r = 0; r < inter; r++)
            {
                double gs = 0, us = 0;
                for (int c = 0; c < hidden; c++) { gs += G[r * hidden + c] * (double)x[t * hidden + c]; us += U[r * hidden + c] * (double)x[t * hidden + c]; }
                h[r] = gs / (1 + Math.Exp(-gs)) * us;
                amax = Math.Max(amax, Math.Abs(h[r]));
            }
            rescale[t] = amax > 1024 ? (float)Math.Pow(2, Math.Ceiling(Math.Log2(amax / 1024))) : 1f;
            double bh = 0;
            for (int r = 0; r < inter; r++) bh += bSpan[r] * h[r];
            for (int o = 0; o < hidden; o++)
            {
                double delta = aSpan[o] * bh;
                int i = t * hidden + o;
                expected[i] = (float)(y[o] + delta);
                tolerance[i] = 0.01f * abs[o] + 1e-4f * (float)Math.Abs(delta);
                tooSmall[i] = (float)(y[o] + delta / rescale[t]);
                tooBig[i] = (float)(y[o] + delta * rescale[t]);
            }
        }
        Assert.True(rescale[0] >= 256f, $"fixture must exceed the rescale threshold by a wide margin (2^k = {rescale[0]})");
        Assert.NotEqual(rescale[0], rescale[1]);

        var output = new float[tokens * hidden];
        fixed (byte* g = gq) fixed (byte* u = uq) fixed (byte* d = dq)
        {
            MoeSwiGluMlp.ExecuteRoutedFromAssignments(
                hidden: x,
                gateExpsRawBase: (nint)g, gateExpsQt: QuantizationType.Q4_1, gateExpsRowBytes: gq.Length, gateExpsF32Ptrs: default,
                upExpsRawBase: (nint)u, upExpsQt: QuantizationType.Q4_1, upExpsRowBytes: uq.Length, upExpsF32Ptrs: default,
                downExpsRawBase: (nint)d, downExpsQt: QuantizationType.Q4_1, downExpsRowBytes: dq.Length, downExpsF32Ptrs: default,
                assignExpert: [0, 0], assignWeight: [1f, 1f],
                bucketCursors: [0, 2], bucketTokens: [0, 1], bucketSlots: [0, 0],
                uniqueExperts: [0], uniqueExpertCount: 1,
                output: output,
                numExperts: 1, numExpertsPerTok: 1, hiddenSize: hidden, intermediateSize: inter, seqLen: tokens,
                sharedGateProj: default, sharedUpProj: default, sharedDownProj: default,
                sharedIntermediateSize: 0, sharedExpertGate: default,
                loraAdapter: adapter, loraLayer: 0,
                threadPool: null,
                packedLegacyExperts: true);
        }

        // Fixture sensitivity: each wrong variant is outside the tolerance on most outputs (so the assertion below can fail).
        foreach (var (name, wrong) in new[] { ("delta/2^k", tooSmall), ("delta*2^k", tooBig) })
        {
            int apart = 0;
            for (int i = 0; i < output.Length; i++) if (MathF.Abs(wrong[i] - expected[i]) > 4 * tolerance[i]) apart++;
            Assert.True(apart > output.Length * 3 / 4, $"fixture cannot tell '{name}' from the correct result ({apart}/{output.Length} outputs apart)");
        }
        for (int i = 0; i < output.Length; i++)
        {
            Assert.True(float.IsFinite(output[i]), $"output[{i}] = {output[i]}");
            Assert.True(MathF.Abs(output[i] - expected[i]) <= tolerance[i],
                $"output[{i}] = {output[i]}, expected {expected[i]} (tolerance {tolerance[i]}; delta/2^k would give {tooSmall[i]}, delta*2^k {tooBig[i]})");
        }
    }

    private static float[] Fill(int n, Func<float> f)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = f();
        return a;
    }

    /// <summary>Dequantised weights, F32 activations, double accumulation; also returns sum |term| per output row.</summary>
    private static (float[] Y, float[] AbsSum) Reference(byte[] gq, byte[] uq, byte[] dq, float[] x, int hidden, int inter)
    {
        float[] G = Dequant(gq, inter * hidden), U = Dequant(uq, inter * hidden), D = Dequant(dq, hidden * inter);
        var h = new double[inter];
        for (int r = 0; r < inter; r++)
        {
            double gs = 0, us = 0;
            for (int c = 0; c < hidden; c++) { gs += G[r * hidden + c] * (double)x[c]; us += U[r * hidden + c] * (double)x[c]; }
            h[r] = gs / (1 + Math.Exp(-gs)) * us;
        }
        var y = new float[hidden];
        var abs = new float[hidden];
        for (int r = 0; r < hidden; r++)
        {
            double s = 0, a = 0;
            for (int c = 0; c < inter; c++) { s += D[r * inter + c] * h[c]; a += Math.Abs(D[r * inter + c] * h[c]); }
            y[r] = (float)s;
            abs[r] = (float)a;
        }
        return (y, abs);
    }

    private static float[] Dequant(byte[] q, int n)
    {
        var f = new float[n];
        fixed (byte* p = q)
            Dequantize.ToFloat32((nint)p, n, QuantizationType.Q4_1, f);
        return f;
    }
}
