using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2531: where the "first forward after load differs from every later identical forward" offset comes from. It is the frozen split's calibration round (#2270): until
/// <see cref="CudaQwen3MoeHybridTransformerModel.MoeSplitCalibrated"/>, each prefill-sized CPU leg re-measures the CPU cost and the GPU/CPU expert split of later layers
/// moves with it, so the first prefill(s) route some experts through the GPU kernels and others through the CPU leg (Q8_K activations) differently from every later one.
/// Arms (opt-in, <c>DOTLLM_GPU_TESTS=1</c>, hold the GPU lock; every run is a fresh KV cache after <c>ResetSequenceState()</c>):
/// <c>fixed</c>: run 1 == run 2 == run 3 bit-for-bit (no calibration exists); <c>frozen</c>: run 1 may differ from run 2 (reported, that is the cold-start offset), and once
/// calibrated, consecutive runs are bit-identical.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaColdStartRepeatTests(ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData("holo4", 2)]
    [InlineData("holo4", 1)]
    [InlineData("qwen4", 2)]
    [InlineData("qwen4", 1)]
    public void FirstForwardAfterLoad_IsTheCalibrationRound_NotAFault(string which, int modeId)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "needs DOTLLM_GPU_TESTS=1 and the GPU lock");
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string? path = which == "holo4" ? CudaQwen35MoeRealModelTests.FindGguf() : Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(path is null, "model missing");
        int T = int.Parse(Environment.GetEnvironmentVariable("PROBE_T") ?? "256");
        var mode = (MoeSplitMode)modeId;
        var prior = MoeSplitCostModel.ModeByDefault;
        MoeSplitCostModel.ModeByDefault = mode;
        try
        {
            using var gguf = GgufFile.Open(path!);
            var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
            // holo4 on a 12 GB card: the automatic placement (23 CPU layers at a 512-token context) leaves ~282 MiB free, and the 256-row prefill's 64 MiB F16
            // weight-dequant scratch plus the 256 MiB reserve does not fit, so every arm was refused (DeviceMemoryAdmissionException) before it measured anything.
            // The test is about the split's calibration round, not the placement, so it pins the CPU-layer count the paired-KL probe runs with
            // (DOTLLM_N_CPU_MOE / DOTLLM_CPU_MOE, when set, still win).
            int cpuMoeLayers = which == "holo4" && Environment.GetEnvironmentVariable("DOTLLM_N_CPU_MOE") is null && Environment.GetEnvironmentVariable("DOTLLM_CPU_MOE") is null
                ? HoloCpuMoeLayers : 0;
            var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = 512, Log = output.WriteLine, CpuMoeLayers = cpuMoeLayers });
            using var cuda = which == "holo4"
                ? CudaQwen3MoeHybridTransformerModel.LoadFromGguf(gguf, cfg, 0, ptx, offload)
                : CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
            output.WriteLine($"[{which}/{mode}] {cuda.MoeOffloadSummary ?? "all experts resident"}; CPU layers {cuda.CpuMoeLayers}; calibrated at load {cuda.MoeSplitCalibrated}");
            int[] ids = Enumerable.Range(0, T).Select(i => 1000 + 37 * i % 20000).ToArray();
            int V = cfg.VocabSize;
            float[] Run()
            {
                cuda.ResetSequenceState();
                var kv = cuda.CreateKvCache(512);
                try
                {
                    using var t = cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv);
                    var a = new float[(long)t.Shape[0] * V];
                    new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
                    return a;
                }
                finally { (kv as IDisposable)?.Dispose(); }
            }
            var r1 = Run(); string c1 = cuda.MoeSplitCalibrationStatus;
            var r2 = Run(); string c2 = cuda.MoeSplitCalibrationStatus;
            var r3 = Run(); var r4 = Run();
            output.WriteLine($"calibration after run1 [{c1}] after run2 [{c2}] calibrated after run4: {cuda.MoeSplitCalibrated}");
            double d12 = Kl(r1, r2, V), d23 = Kl(r2, r3, V), d34 = Kl(r3, r4, V);
            long n12 = Diff(r1, r2), n23 = Diff(r2, r3), n34 = Diff(r3, r4);
            output.WriteLine($"COLD-START [{which}/{mode}] run1v2: {n12} differing logits, mean KL {d12:E3}; run2v3: {n23}, {d23:E3}; run3v4: {n34}, {d34:E3}");
            if (mode == MoeSplitMode.Fixed)
                Assert.True(n12 == 0 && n23 == 0 && n34 == 0, "a fixed split has no calibration round: every reset-and-repeat run must be bit-identical");
            else
            {
                Assert.True(cuda.MoeSplitCalibrated, "the frozen split never finished calibrating in 4 prefills");
                Assert.True(n34 == 0, "after calibration, repeats must be bit-identical");
            }
        }
        finally { MoeSplitCostModel.ModeByDefault = prior; }
    }

    /// <summary>CPU-expert layers for the holo4 arms on a 12 GB card: enough headroom for the prefill's scratch above the reserve (see the arm).</summary>
    private const int HoloCpuMoeLayers = 28;

    private static long Diff(float[] a, float[] b) { long n = 0; for (long i = 0; i < a.LongLength; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) n++; return n; }

    private static double Kl(float[] a, float[] b, int V)
    {
        int rows = a.Length / V; double sum = 0;
        for (int r = 0; r < rows; r++)
        {
            long o = (long)r * V; double ma = double.MinValue, mb = double.MinValue;
            for (int v = 0; v < V; v++) { if (a[o + v] > ma) ma = a[o + v]; if (b[o + v] > mb) mb = b[o + v]; }
            double za = 0, zb = 0;
            for (int v = 0; v < V; v++) { za += Math.Exp(a[o + v] - ma); zb += Math.Exp(b[o + v] - mb); }
            double lza = Math.Log(za) + ma, lzb = Math.Log(zb) + mb, kl = 0;
            for (int v = 0; v < V; v++) { double lp = a[o + v] - lza; double p = Math.Exp(lp); if (p > 1e-12) kl += p * (lp - (b[o + v] - lzb)); }
            sum += kl;
        }
        return sum / rows;
    }
}
