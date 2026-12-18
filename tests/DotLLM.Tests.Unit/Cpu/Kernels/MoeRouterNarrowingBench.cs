using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cpu.Kernels;

/// <summary>#2239: router GEMM cost, F32 router (GemvF32 / TensorPrimitives dot, what Route did) vs the Q8_0 router (F32 activations). Prints ranges; set DOTLLM_RUN_BENCH=1 to run (needs cpu-bench).</summary>
public sealed unsafe class MoeRouterNarrowingBench
{
    private readonly ITestOutputHelper _out;
    public MoeRouterNarrowingBench(ITestOutputHelper output) => _out = output;

    [SkippableTheory]
    [InlineData(1, 256, 2048)]
    [InlineData(5, 256, 2048)]
    [InlineData(512, 256, 2048)]
    public void RouterCost(int tokens, int e, int h)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_RUN_BENCH") == "1", "set DOTLLM_RUN_BENCH=1 (and hold cpu-bench)");
        var rng = new Random(1);
        var w = new float[e * h]; for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() - 0.5) * 0.05f;
        var x = new float[tokens * h]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() - 0.5);
        var y = new float[tokens * e];
        MoeRouterNarrowing.Q8Router? slot = null;
        nint q8 = MoeRouterNarrowing.GetQ8(w, e, h, ref slot);
        using var pool = new ComputeThreadPool(Math.Max(1, Environment.ProcessorCount / 2));
        fixed (float* pw = w) fixed (float* px = x) fixed (float* py = y)
        {
            double Time(Action a) { for (int i = 0; i < 20; i++) a(); var sw = Stopwatch.StartNew(); int n = 200; for (int i = 0; i < n; i++) a(); return sw.Elapsed.TotalMilliseconds * 1000 / n; }
            var f32 = new List<double>(); var qq = new List<double>(); var qp = new List<double>();
            float* pwl = pw, pxl = px, pyl = py; nint q = q8;
            for (int rep = 0; rep < 5; rep++)
            {
                f32.Add(Time(() => { for (int t = 0; t < tokens; t++) MatMul.GemvF32(pwl, pxl + t * h, pyl + t * e, e, h); }));
                qq.Add(Time(() => MoeRouterNarrowing.GemmF32Act(q, pxl, pyl, e, h, tokens, null)));
                qp.Add(Time(() => MoeRouterNarrowing.GemmF32Act(q, pxl, pyl, e, h, tokens, pool)));
            }
            _out.WriteLine($"tokens={tokens}: F32 router {f32.Min():F1}-{f32.Max():F1} us; Q8_0 router serial {qq.Min():F1}-{qq.Max():F1} us, pooled {qp.Min():F1}-{qp.Max():F1} us (per layer, one thread unless pooled)");
        }
    }
}
