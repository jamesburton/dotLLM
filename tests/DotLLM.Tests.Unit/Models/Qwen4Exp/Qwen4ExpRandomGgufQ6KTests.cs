using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>The fixture builder's Q6_K encoder (#2239) produces blocks the CPU dequantizer reads back as the input, to 6-bit precision.</summary>
public sealed class Qwen4ExpRandomGgufQ6KTests
{
    [Fact]
    public unsafe void EncodeQ6K_RoundTripsThroughTheCpuDequantizer()
    {
        var rng = new Random(7);
        var x = new float[4 * 256];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * (1 + (i / 16) % 5);   // per-16 magnitudes differ, so the scales do
        byte[] q = Qwen4ExpRandomGguf.EncodeQ6K(x);
        Assert.Equal(Dequantize.RowByteSize(x.Length, QuantizationType.Q6_K), q.Length);
        var y = new float[x.Length];
        fixed (byte* p = q) Dequantize.ToFloat32((nint)p, x.Length, QuantizationType.Q6_K, y);
        double num = 0, den = 0;
        for (int i = 0; i < x.Length; i++) { num += (x[i] - y[i]) * (double)(x[i] - y[i]); den += (double)x[i] * x[i]; }
        double rel = Math.Sqrt(num / den);
        // 6-bit values (step = group amax / 31) plus an 8-bit scale per 16 elements: about 1-2 % relative error. A scrambled layout gives ~100 %.
        Assert.True(rel < 0.03, $"Q6_K round-trip relative L2 {rel:E3}");
    }
}
