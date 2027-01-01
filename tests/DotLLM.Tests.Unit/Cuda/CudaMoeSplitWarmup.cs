using DotLLM.Cuda.Architectures;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2531: the frozen GPU/CPU expert split measures its CPU cost over the first prefill-sized CPU legs of a model's life (#2270), so the FIRST forward(s) after load plan part of their
/// layers with a different split than every later one (measured on the RTX 3060: Holo4 mean KL 2.9e-3, Qwen4 4.2e-2 between run 1 and run 2, bit-identical from the calibrated run on;
/// with <c>DOTLLM_CUDA_MOE_SPLIT=fixed</c> run 1 is already bit-identical). A KL gate that scored run 1 would score the calibration round as model error, so gates call this first.
/// </summary>
internal static class CudaMoeSplitWarmup
{
    /// <summary>Extra prefills allowed for the frozen split to finish calibrating.</summary>
    internal const int MaxForwards = 6;

    /// <summary>
    /// Runs discarded last-row-only prefills of <paramref name="tokens"/> tokens until <see cref="CudaQwen3MoeHybridTransformerModel.MoeSplitCalibrated"/> (no-op when it already is, e.g.
    /// fixed split or all-resident), then <see cref="CudaQwen3MoeHybridTransformerModel.ResetSequenceState"/>. Fails loudly if calibration never completes, with the per-ring counts.
    /// </summary>
    internal static void Calibrate(CudaQwen3MoeHybridTransformerModel cuda, int vocab, int tokens, ITestOutputHelper output)
    {
        if (cuda.MoeSplitCalibrated) return;
        int[] ids = Enumerable.Range(0, tokens).Select(i => (1000 + 37 * i + (i * i) % 911) % (vocab - 1)).ToArray();
        int[] pos = Enumerable.Range(0, tokens).ToArray();
        for (int i = 0; i < MaxForwards && !cuda.MoeSplitCalibrated; i++)
        {
            cuda.ResetSequenceState();
            using var warm = cuda.Forward(ids, pos, -1, cuda.CreateKvCache(tokens + 16), lastTokenLogitsOnly: true);
            output.WriteLine($"split calibration warm-up {i + 1}: {cuda.MoeSplitCalibrationStatus}");
        }
        cuda.ResetSequenceState();
        if (!cuda.MoeSplitCalibrated)
            throw new Xunit.Sdk.XunitException($"the frozen split did not finish calibrating in {MaxForwards} warm-up prefills ({cuda.MoeSplitCalibrationStatus}); a KL gate would score the calibration round");
    }
}
