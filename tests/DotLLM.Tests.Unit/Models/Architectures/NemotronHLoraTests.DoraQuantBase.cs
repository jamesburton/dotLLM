using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// DoRA over a QUANTIZED base (#2375): every site of the synthetic Nemotron-H fixture is F32 and its dimensions (16, 24, 20, 28) are not multiples of a 32-element quant block, so the quantized
/// path is tested here on the shared cache the host uses (<see cref="DoraScaleCache.Ensure"/>), on a Q8_0 base with the host's per-tensor base scale K (<c>ssm_in.scale</c>).
/// Oracle: g formed in double from the DEQUANTIZED weights (what a row decode yields) plus the delta, rounded to F16 as stored.
/// </summary>
public sealed unsafe partial class NemotronHLoraTests
{
    [Theory]
    [InlineData(1.0f)]
    [InlineData(0.7f)]   // a per-tensor base scale outside the row, as ssm_in.scale
    public void Dora_Q8_0_Base_StoredG_MatchesTheDequantizedOracle_AndTheUnquantizedWeightsWouldNot(float baseScale)
    {
        const int outDim = 40, inDim = 64, rank = 3; const float s = 1.5f;
        var rng = new Random(77);
        var w0 = new float[outDim * inDim]; for (int i = 0; i < w0.Length; i++) w0[i] = ((float)rng.NextDouble() * 2f - 1f) * 0.6f;
        byte[] q8 = Quantize.FromFloat32(w0, w0.Length, QuantizationType.Q8_0);
        var handle = System.Runtime.InteropServices.GCHandle.Alloc(q8, System.Runtime.InteropServices.GCHandleType.Pinned);
        var deq = new float[w0.Length];
        for (int r = 0; r < outDim; r++) Dequantize.ToFloat32(handle.AddrOfPinnedObject() + (nint)(r * Dequantize.RowByteSize(inDim, QuantizationType.Q8_0)), inDim, QuantizationType.Q8_0, deq.AsSpan(r * inDim, inDim));
        nint a = LoraAdapter.AllocAligned((long)outDim * rank), b = LoraAdapter.AllocAligned((long)rank * inDim), m = LoraAdapter.AllocAligned(outDim);
        for (int i = 0; i < outDim * rank; i++) ((float*)a)[i] = ((float)rng.NextDouble() * 2f - 1f) * 0.3f;
        for (int i = 0; i < rank * inDim; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * 0.3f;
        double Norm(float[] w, int r) { double ss = 0; for (int c = 0; c < inDim; c++) { double d = 0; for (int k = 0; k < rank; k++) d += ((float*)a)[r * rank + k] * (double)((float*)b)[k * inDim + c]; double e = baseScale * (double)w[r * inDim + c] + s * d; ss += e * e; } return Math.Sqrt(ss); }
        for (int r = 0; r < outDim; r++) ((float*)m)[r] = (float)(Norm(deq, r) * (0.5 + 1.5 * rng.NextDouble()));
        using var ad = new LoraAdapter("q8", rank, s * rank, ["x"]);
        ad.AddLayerWeights(0, "q_proj", new LoraLayerWeights(a, b, inDim, outDim, MagnitudeHandle: m));
        try
        {
            using var cache = new DoraScaleCache(null);
            cache.Ensure(ad, "test", (l, p) => new DoraBaseSite(handle.AddrOfPinnedObject(), QuantizationType.Q8_0, outDim, inDim, baseScale));
            var g = cache.Snapshot(ad, 0, "q_proj", outDim)!;
            double worst = 0, vsUnquantized = 0;
            for (int r = 0; r < outDim; r++)
            {
                double expect = (double)(Half)(float)(((float*)m)[r] / Norm(deq, r));
                double unq = (double)(Half)(float)(((float*)m)[r] / Norm(w0, r));
                worst = Math.Max(worst, Math.Abs((double)g[r] - expect) / expect);
                vsUnquantized = Math.Max(vsUnquantized, Math.Abs(expect - unq) / expect);
            }
            _output.WriteLine($"Q8_0 base, K = {baseScale}: max relative |g - oracle| = {worst:E2}; the same g from the UNQUANTIZED weights would be off by {vsUnquantized:E2}");
            Assert.True(worst < 1e-3, $"stored g differs from the dequantized-weight oracle by {worst:E2}");
            Assert.True(vsUnquantized > 5 * worst + 1e-4, "the fixture cannot tell the quantized base from the original weights");
        }
        finally { handle.Free(); }
    }
}
