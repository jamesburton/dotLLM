using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using F = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Mamba-3 host (#2164): the Vulkan mirror of <c>Mamba3LoraTests</c> on the same two-layer SISO and MIMO fixtures (<see cref="Mamba3LoraFixture"/>). Oracles: the adapter
/// MERGED into the F32 weights of an identical Vulkan model (same kernels, only the delta differs) and the CPU model running the adapter. F32 factors are the tight control; the default F16 factors
/// carry the scale-folded rounding of <c>B</c>, bounded as a fixed floor plus a fraction of the adapter's effect. Mutants (skip in_proj, skip out_proj, wrong layer, applied twice) must each fail.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanMamba3LoraTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly List<string> _files = [];
    public VulkanMamba3LoraTests(ITestOutputHelper output) => _out = output;
    public void Dispose() { foreach (string f in _files) try { File.Delete(f); } catch (IOException) { } }

    private const float EffectMin = 1e-3f;
    public static IEnumerable<object[]> Shapes() => [[false], [true]];

    private string Fixture(F.Shape s)
    {
        string p = Path.Combine(Path.GetTempPath(), $"dotllm-vkm3lora-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        _files.Add(p);
        F.WriteFixture(s, p);
        return p;
    }

    private static float[] Copy(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1])).ToArray();

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    /// <summary>Last-token logits of the prompt on a fresh Vulkan model (optionally over merged weights); <paramref name="configure"/> runs before the forward (mutants, formats).</summary>
    private static float[] Gpu(F.Shape s, string path, string spv, ILoraAdapter? adapter, ILoraAdapter? merge = null, Action<VulkanMamba3TransformerModel>? configure = null)
    {
        using var device = VulkanDevice.Create();
        using var sf = SafetensorsFile.Open(path);
        using var weights = F.LoadWeights(s, sf, merge);
        using var m = VulkanMamba3TransformerModel.BuildOnDevice(device, F.Config(s), weights, spv);
        configure?.Invoke(m);
        using ITensor r = m.Forward(F.Prompt, Enumerable.Range(0, F.Prompt.Length).ToArray(), -1, null, adapter);
        return Copy(r);
    }

    private static float[] Cpu(F.Shape s, string path, ILoraAdapter? adapter)
    {
        using var sf = SafetensorsFile.Open(path);
        using var m = Mamba3TransformerModel.FromLoadedWeights(F.Config(s), F.LoadWeights(s, sf), sf);
        using ITensor r = ((IModel)m).Forward(F.Prompt, Enumerable.Range(0, F.Prompt.Length).ToArray(), -1, null, adapter);
        var all = Copy(r);
        return all[^F.Vocab..];
    }

    private static IEnumerable<(int, string)> Sites(string group) => F.AllSites().Where(x => group == "*" || x.Item2 == group);

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void F32Factors_MatchTheMergedWeights_EverySiteGroup(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, spv, null);
        foreach (string g in new[] { "in_proj", "out_proj", "*" })
        {
            using var ad = F.Adapter(s, g, Sites(g));
            float[] a = Gpu(s, path, spv, ad, configure: m => m.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32);
            float[] o = Gpu(s, path, spv, null, merge: ad);
            float effect = MaxDiff(a, baseLogits), err = MaxDiff(a, o);
            _out.WriteLine($"mimo={mimo} {g} F32 factors: effect {effect:G4}, runtime-vs-merged {err:G3}");
            Assert.True(effect > EffectMin, $"{g}: the adapter must move the logits (effect {effect})");
            Assert.True(err < 2e-4f + 1e-3f * effect, $"{g}: runtime LoRA differs from the merged oracle by {err}");
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void F16Factors_Default_MatchTheMergedWeights_AndTheCpuModel(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        float[] baseLogits = Gpu(s, path, spv, null);
        using var ad = F.Adapter(s, "f16", F.AllSites(), narrowToF16: true);
        float[] a = Gpu(s, path, spv, ad);
        float[] o = Gpu(s, path, spv, null, merge: ad), c = Cpu(s, path, ad);
        float effect = MaxDiff(a, baseLogits), errMerged = MaxDiff(a, o), errCpu = MaxDiff(a, c);
        _out.WriteLine($"mimo={mimo} F16 factors: effect {effect:G4}, vs merged {errMerged:G3}, vs CPU adapter {errCpu:G3}");
        Assert.True(effect > EffectMin);
        Assert.True(errMerged < 2e-3f + 0.01f * effect, $"vs merged {errMerged}");
        Assert.True(errCpu < 5e-3f + 0.02f * effect, $"vs CPU {errCpu}");
    }

    public static IEnumerable<object[]> Mutants() =>
        new[] { false, true }.SelectMany(m => new[] { "SkipIn", "SkipOut", "WrongLayer", "ApplyTwice" }.Select(x => new object[] { m, x }));

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_ChangesTheLogits_SoTheParityTestsCanFail(bool mimo, string mutant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        using var ad = F.Adapter(s, "m", F.AllSites());
        float[] baseLogits = Gpu(s, path, spv, null);
        float[] good = Gpu(s, path, spv, ad, configure: m => m.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32);
        float[] bad = Gpu(s, path, spv, ad, configure: m => { m.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32; m.LoraMut = Enum.Parse<VulkanMamba3TransformerModel.LoraMutantVk>(mutant); });
        float effect = MaxDiff(good, baseLogits), moved = MaxDiff(good, bad);
        _out.WriteLine($"mimo={mimo} {mutant}: effect {effect:G4}, mutant moves the logits by {moved:G4}");
        Assert.True(moved > 2e-4f + 1e-3f * effect, $"{mutant} survived (moved {moved}, effect {effect})");
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void ZeroScale_IsBitIdentical_AndTheBaseIsUntouched(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        using var device = VulkanDevice.Create();
        using var sf = SafetensorsFile.Open(path);
        using var weights = F.LoadWeights(s, sf);
        using var m = VulkanMamba3TransformerModel.BuildOnDevice(device, F.Config(s), weights, spv);
        int[] pos = Enumerable.Range(0, F.Prompt.Length).ToArray();
        float[] Run(ILoraAdapter? a) { using var r = ((IModel)m).Forward(F.Prompt, pos, -1, null, a); return Copy(r); }
        float[] b = Run(null);
        using var zero = F.Adapter(s, "z", F.AllSites(), alpha: 0f);
        float[] z = Run(zero);
        for (int i = 0; i < b.Length; i++) Assert.True(b[i] == z[i], $"zero-scale adapter changed logit {i}: {b[i]} vs {z[i]}");
        using var live = F.Adapter(s, "l", F.AllSites());
        Assert.True(MaxDiff(Run(live), b) > EffectMin);
        float[] again = Run(null);
        for (int i = 0; i < b.Length; i++) Assert.True(b[i] == again[i]);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Admission_RefusesWhatCannotBeAppliedWhole_AndRanksAboveTheKernelLimit(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        using var device = VulkanDevice.Create();
        using var sf = SafetensorsFile.Open(path);
        using var weights = F.LoadWeights(s, sf);
        using var m = VulkanMamba3TransformerModel.BuildOnDevice(device, F.Config(s), weights, spv);
        using var ok = F.Adapter(s, "ok", F.AllSites());
        m.RequireAdapterAcceptable(ok);
        using var tooBig = F.Adapter(s, "r33", F.AllSites(), rank: 33);
        Assert.Contains("rank", Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(tooBig)).Message);
        var bad = new LoraAdapter("bad", F.Rank, F.Alpha, ["x"]);
        bad.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned((long)s.Hidden * F.Rank), LoraAdapter.AllocAligned((long)F.Rank * s.Hidden), s.Hidden, s.Hidden));
        using (bad) Assert.Contains("q_proj", Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(bad)).Message);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void RecurrentState_IsBoundToTheAdapter_AndForwardBatchCarriesIt(bool mimo)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var s = F.S(mimo); string path = Fixture(s);
        using var device = VulkanDevice.Create();
        using var sf = SafetensorsFile.Open(path);
        using var weights = F.LoadWeights(s, sf);
        using var m = VulkanMamba3TransformerModel.BuildOnDevice(device, F.Config(s), weights, spv);
        using var ad = F.Adapter(s, "bound", F.AllSites());
        using var other = F.Adapter(s, "other", F.AllSites(), seed: 99);
        int[] pre = F.Prompt[..4];
        using var st = m.CreateMambaState();
        using (m.ForwardWithAdapter(pre, [0, 1, 2, 3], -1, null, st, ad)) { }
        Assert.Throws<InvalidOperationException>(() => m.ForwardWithAdapter([F.Prompt[4]], [4], -1, null, st, null));
        Assert.Throws<InvalidOperationException>(() => m.ForwardWithAdapter([F.Prompt[4]], [4], -1, null, st, other));
        using (m.ForwardWithAdapter([F.Prompt[4]], [4], -1, null, st, ad)) { }

        // The model-owned state obeys the same rule; a position-0 forward starts a new sequence and may switch.
        using (m.ForwardWithAdapter(pre, [0, 1, 2, 3], -1, null, null, ad)) { }
        Assert.Throws<InvalidOperationException>(() => m.ForwardWithAdapter([F.Prompt[4]], [4], -1, null, null, null));
        using (m.ForwardWithAdapter(pre, [0, 1, 2, 3], -1, null, null, null)) { }

        // ForwardBatch applies each request's own adapter to its own state.
        int[] pos = Enumerable.Range(0, F.Prompt.Length).ToArray();
        using var s1 = m.CreateMambaState(); using var s2 = m.CreateMambaState();
        var outs = ((IModel)m).ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = F.Prompt, Positions = pos, KvCache = null!, Adapter = ad, MambaState = s1 },
            new SequenceForwardRequest { TokenIds = F.Prompt, Positions = pos, KvCache = null!, Adapter = null, MambaState = s2 },
        ], -1);
        try
        {
            float[] viaBatchAdapter = Copy(outs[0]), viaBatchBase = Copy(outs[1]);
            float[] direct = Gpu(s, path, spv, ad), baseDirect = Gpu(s, path, spv, null);
            Assert.True(MaxDiff(viaBatchAdapter, direct) < 1e-4f, "ForwardBatch dropped or mis-applied request 0's adapter");
            Assert.True(MaxDiff(viaBatchBase, baseDirect) < 1e-4f, "ForwardBatch leaked request 0's adapter into request 1");
            Assert.True(MaxDiff(viaBatchAdapter, viaBatchBase) > EffectMin);
        }
        finally { foreach (var t in outs) t.Dispose(); }
    }
}
