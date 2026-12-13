using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Host staging of the n-gram (PLE) layer's residual on the CUDA Qwen4-Exp host (#2228): <c>DOTLLM_CUDA_Q4E_PLE_STAGE=bf16</c> stages the BF16 bits (2 bytes per element) instead of an
/// F32 copy (6 bytes with the BF16 bounce). The BF16 entry adds in F32 and rounds once, exactly as the widen / Apply / round of the F32 staging, so the two must give
/// BIT-IDENTICAL logits; the test proves it on a fixture where the n-gram layer demonstrably matters (skipping it moves the logits).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpPleStageTests
{
    private readonly ITestOutputHelper _out;
    public CudaQwen4ExpPleStageTests(ITestOutputHelper output) => _out = output;

    [Theory]
    [InlineData(null, false)]
    [InlineData("", false)]
    [InlineData("f32", false)]
    [InlineData("F32", false)]
    [InlineData("bf16", true)]
    [InlineData("BF16", true)]
    public void StageEnv_Parses(string? value, bool bf16) => Assert.Equal(bf16, CudaQwen3MoeHybridTransformerModel.ParsePleStageEnv(value));

    [Theory]
    [InlineData("fp16")]
    [InlineData("bf32")]
    public void StageEnv_RejectsUnknownValues(string value) => Assert.Throws<ArgumentException>(() => CudaQwen3MoeHybridTransformerModel.ParsePleStageEnv(value));

    private static float[][] Run(CudaQwen3MoeHybridTransformerModel m, int[] ids, int[] pos)
    {
        var kv = m.CreateKvCache(128);
        var rows = new List<float[]>();
        foreach (var (a, n) in new[] { (0, 40), (40, ids.Length - 40) })   // two chunks: the carried n-gram state must agree too
            using (var r = m.Forward(ids.AsSpan(a, n), pos.AsSpan(a, n), -1, kv))
                for (int i = 0; i < r.Shape[0]; i++) rows.Add(Q4eCudaRig.Row(r, i));
        return [.. rows];
    }

    [SkippableFact]
    public void Bf16Staging_GivesBitIdenticalLogits_ToF32Staging_AndThePleLayerMatters()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Tiny with { Budget = 16, Context = 256, Layers = 8 }, Q4eQuant.F32));
        int T = 90;
        var ids = VulkanQwen4ExpParityTests.Ids(T, rig.Config.VocabSize, seed: 5);
        var pos = Enumerable.Range(0, T).ToArray();

        float[][] f32, bf16, skip;
        using (var m = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var g)) { using var _ = g; m.PleStageBf16Override = false; f32 = Run(m, ids, pos); }
        using (var m = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var g)) { using var _ = g; m.PleStageBf16Override = true; bf16 = Run(m, ids, pos); }
        using (var m = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var g)) { using var _ = g; m.PleStageBf16Override = false; m.Q4Mutation = CudaQwen3MoeHybridTransformerModel.Q4Mutant.SkipPle; skip = Run(m, ids, pos); }

        double Rel(float[][] a, float[][] b)
        {
            double num = 0, den = 0;
            for (int i = 0; i < a.Length; i++) for (int j = 0; j < a[i].Length; j++) { double d = a[i][j] - b[i][j]; num += d * d; den += (double)a[i][j] * a[i][j]; }
            return Math.Sqrt(num / den);
        }
        double skipRel = Rel(f32, skip);
        _out.WriteLine($"relL2 f32 vs bf16 staging {Rel(f32, bf16):E3}; f32 vs PLE-skipped {skipRel:E3}");
        Assert.True(skipRel > 1e-3, $"skipping the n-gram layer moves the logits by only {skipRel:E3}: the fixture cannot see the layer");
        for (int i = 0; i < f32.Length; i++) Assert.Equal(f32[i], bf16[i]);
    }
}
