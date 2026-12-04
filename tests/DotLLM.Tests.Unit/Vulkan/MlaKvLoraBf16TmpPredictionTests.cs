using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2158, CPU only. (1) The absorbed-MLA emulator with F32 intermediates equals the CPU model under the same adapter (so it is the same network). (2) The same emulator
/// with the stage-1 intermediate of both absorbed kv_b chains rounded to BF16 (round-to-nearest-even, where <c>mla_lora_head_bo</c> stores it) predicts how far the Vulkan
/// BF16-intermediate arm may sit from the F32-intermediate arm: <see cref="VulkanMlaKvLoraTests"/> bounds the measured BF16-vs-F32 difference by <see cref="PredictionSlack"/>
/// times this prediction. Figures are printed for the PR body.
/// </summary>
public sealed class MlaKvLoraBf16TmpPredictionTests(ITestOutputHelper output)
{
    /// <summary>Slack over the prediction: the emulator rounds at the same points, but the GPU's accumulation order flips some BF16 roundings.</summary>
    public const float PredictionSlack = 3f;

    public static IEnumerable<object[]> Cases()
    {
        foreach (int rank in new[] { 5, 40 })
            foreach ((bool a, bool b) in new[] { (false, true), (true, true) })
                yield return [rank, a, b];
    }

    /// <summary>Predicted max |output(BF16 tmp) - output(F32 tmp)| for one configuration of the absorbed fixture.</summary>
    internal static float Predict(int rank, bool kvA, bool kvB, out float control)
    {
        var s = MlaKvLoraShape.Absorbed;
        var sites = MlaKvLoraFixture.Sites(s, rank, kvA, kvB);
        float alpha = rank * 2f;
        int[] prefill = [1, 3, 5];
        float[] f32 = MlaAbsorbedLoraEmulator.Stream(s, prefill, 3, sites, rank, alpha, bf16Tmp: false);
        float[] bf = MlaAbsorbedLoraEmulator.Stream(s, prefill, 3, sites, rank, alpha, bf16Tmp: true);
        float[] none = MlaAbsorbedLoraEmulator.Stream(s, prefill, 3, [], rank, alpha, bf16Tmp: false);
        control = MlaKvLoraFixture.MaxAbsDiff(none, f32);
        return MlaKvLoraFixture.MaxAbsDiff(f32, bf);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Emulator_MatchesCpuModel_AndPredictsTheBf16Shift(int rank, bool kvA, bool kvB)
    {
        var s = MlaKvLoraShape.Absorbed;
        var sites = MlaKvLoraFixture.Sites(s, rank, kvA, kvB);
        float alpha = rank * 2f;
        int[] prefill = [1, 3, 5];
        string path = MlaKvLoraFixture.Write(s);
        try
        {
            using var adapter = MlaKvLoraFixture.Adapter(sites, rank, alpha);
            float[] cpu = MlaKvLoraFixture.CpuStream(path, s, prefill, 3, adapter);
            float[] emu = MlaAbsorbedLoraEmulator.Stream(s, prefill, 3, sites, rank, alpha, bf16Tmp: false);
            float err = MlaKvLoraFixture.MaxAbsDiff(cpu, emu);
            float predicted = Predict(rank, kvA, kvB, out float control);
            output.WriteLine($"absorbed rank={rank} kvA={kvA} kvB={kvB}: emulator(F32) vs CPU model = {err:E3}; control = {control:E3}; predicted BF16-vs-F32 tmp shift = {predicted:E3} ({predicted / control:P2} of the adapter's effect)");
            Assert.True(err <= 2e-3f + 2e-4f * control, $"the emulator is not the CPU network (diff {err:E3}, control {control:E3})");
            Assert.True(predicted > 0f, "BF16 rounding changed nothing: the emulation does not exercise the rounding");
        }
        finally { File.Delete(path); }
    }
}
