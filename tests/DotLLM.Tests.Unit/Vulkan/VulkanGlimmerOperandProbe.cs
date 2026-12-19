using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2425 lever-3 gate, opt-in (<c>DOTLLM_GEMM_SHAPE_PROBE=1</c>): the Muse Glimmer 1.5 Q4_K prefill shapes at n rows x {F32-B coopmat, F16-B
/// coopmat (<c>_bh</c>), int8-coopmat on Q8_1 rows (cm1)}. Weights device-local (as in a real run). Activations rotate across enough
/// buffers (>= 96 MB) that no operand is cache-resident from the previous dispatch ("cold"), i.e. the worst case of a GEMM whose producer
/// wrote its input long enough ago. The Q8_1 quantize is timed separately (in the model one quantize serves q/k/v/gate or gate/up).
/// Timing only: buffer contents are arbitrary.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanGlimmerOperandProbe
{
    private readonly ITestOutputHelper _out;
    public VulkanGlimmerOperandProbe(ITestOutputHelper output) => _out = output;

    [SkippableFact]
    public void Probe_GlimmerShapes_F32_F16_Q8_1()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GEMM_SHAPE_PROBE") == "1", "opt-in probe");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(MatMulQ4KGemmCoopmatKernel.IsSupportedOn(device, spvDir), "Q4_K coopmat kernel unsupported here.");
        using var kf32 = MatMulQ4KGemmCoopmatKernel.Create(device, spvDir);
        var kf16 = kf32.F16Activation ?? throw new InvalidOperationException("F16 activation GEMM unavailable");
        using var cm1 = MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantizationType.Q4_K);
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir);
        _out.WriteLine($"cm1 available: {cm1 is not null}, quantize available: {quant is not null}");

        int[] ns = Environment.GetEnvironmentVariable("DOTLLM_GLIMMER_PROBE_N") is { Length: > 0 } nv
            ? nv.Split(',').Select(int.Parse).ToArray() : [512, 256];
        (string Name, int M, int K)[] shapes =
        [
            ("ffn down   ", 6656, 19968),
            ("ffn gate/up", 19968, 6656),
            ("attn o     ", 6656, 4096),
            ("attn q/gate", 4096, 6656),
        ];
        const int Reps = 8;
        foreach (int n in ns)
        foreach (var (name, m, k) in shapes)
        {
            long wBytes = (long)m * (k / 256) * 144;
            using var w = device.AllocateDeviceLocal((wBytes + 3) & ~3L);
            using var c = device.AllocateDeviceLocal((long)n * m * 4);
            int rot = (int)Math.Max(2, Math.Ceiling(96.0 * 1024 * 1024 / ((double)n * k * 4)));
            var b32 = Enumerable.Range(0, rot).Select(_ => device.AllocateDeviceLocal((long)n * k * 4)).ToArray();
            var b16 = Enumerable.Range(0, rot).Select(_ => device.AllocateDeviceLocal((long)n * k * 2)).ToArray();
            var xq = Enumerable.Range(0, rot).Select(_ => device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.PackedBytes(n, k))).ToArray();
            var xds = Enumerable.Range(0, rot).Select(_ => device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.ScaleBytes(n, k))).ToArray();
            try
            {
                double Time(Action<nint, int> rec)
                {
                    double best = double.MaxValue;
                    for (int trial = 0; trial < 4; trial++)
                    {
                        using var ctx = device.CreateSubmitContext();
                        ctx.Begin();
                        for (int r = 0; r < Reps; r++) { rec(ctx.CommandBuffer, r % rot); KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer); }
                        var sw = Stopwatch.StartNew();
                        ctx.SubmitAndWait();
                        best = Math.Min(best, sw.Elapsed.TotalMilliseconds / Reps);
                    }
                    return best;
                }
                string T(double ms) => $"{ms,7:F3} ms {2.0 * m * k * n / (ms * 1e-3) / 1e12,5:F1} TF";
                // Two passes, arms interleaved, so a clock ramp cannot favour one arm.
                for (int pass = 0; pass < 2; pass++)
                {
                    double t32 = Time((cb, i) => kf32.Record(cb, w, b32[i], c, m, k, n));
                    double t16 = Time((cb, i) => kf16.Record(cb, w, b16[i], c, m, k, n));
                    string line = $"pass {pass} n={n,4} {name} m={m,5} k={k,5} rot={rot,2} | f32 {T(t32)} | f16 {T(t16)}";
                    if (cm1 is not null && cm1.SupportsK(k))
                    {
                        double tq = Time((cb, i) => cm1.Record(cb, w, xq[i], xds[i], c, m, k, n));
                        line += $" | q8_1 cm1 {T(tq)}";
                    }
                    if (quant is not null)
                    {
                        double tz = Time((cb, i) => quant.Record(cb, b32[i], xq[i], xds[i], n, k));
                        line += $" | quantize {tz,6:F3} ms";
                    }
                    _out.WriteLine(line);
                }
            }
            finally
            {
                foreach (var x in b32.Concat(b16).Concat(xq).Concat(xds)) x.Dispose();
            }
        }
    }
}
