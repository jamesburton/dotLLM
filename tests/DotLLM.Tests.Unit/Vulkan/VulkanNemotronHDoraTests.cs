using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.NemotronHLoraGpuFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// DoRA at every adapted site of the Vulkan Nemotron-H / Nemotron-H MoE host (#2375), on <see cref="Fx"/> (SSM projections F32, scale 1: the only SSM storage the Vulkan loader and a row-decodable DoRA
/// base share; routed-expert banks Q8_0, so the quantized path is exercised). Oracle: the CPU host on the F32-bank twin of the fixture (same values, F32 activations on both sides), whose DoRA is itself checked
/// against an adapter merged into the weights (NemotronHLoraTests.Dora, #2375). Per site group the Vulkan DoRA effect must equal the CPU's within the base floor, DoRA must differ from the plain-LoRA reading of
/// the same factors, and a dropped or shifted epilogue (mutants) must move the logits, so each assertion can fail.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanNemotronHDoraTests : IDisposable
{
    private const string Storage = nameof(Fx.SsmStorage.F32Unscaled);
    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    private VulkanDevice? _dev;
    private string _spv = "";
    private readonly bool _savedMmvq = VulkanNemotronHTransformerModel.MoeMmvqEnabled;

    public VulkanNemotronHDoraTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        VulkanNemotronHTransformerModel.MoeMmvqEnabled = _savedMmvq;
        for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose();
        _dev?.Dispose();
    }

    private void EnsureDevice()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _spv);
        _dev ??= VulkanDevice.Create();
    }

    private Fx NewFx(bool f32Banks = false) { var fx = new Fx(f32Banks: f32Banks, ssm: Enum.Parse<Fx.SsmStorage>(Storage)); _owned.Add(fx); return fx; }

    private VulkanNemotronHTransformerModel Vk(Fx fx)
    {
        EnsureDevice();
        VulkanNemotronHTransformerModel.MoeMmvqEnabled = false;   // F32-activation indexed MoE arm: the CPU twin's activations are F32 too
        var vk = VulkanNemotronHTransformerModel.BuildFromPrebuiltWeights(_dev!, fx.Config, fx.Layers, fx.OutNorm, fx.Output, QuantizationType.F32, Fx.Vocab, Fx.Hidden, fx.Embed, QuantizationType.F32, _spv);
        _owned.Add(vk);
        Assert.True(vk.TrySetAllRowLogitsLimit(Fx.Prompt.Length), "FIXTURE BROKEN: the Vulkan model refused all-row logits");
        vk.CaptureRouting = true;
        vk.LoraTmpBf16Override = false;
        return vk;
    }

    private NemotronHTransformerModel Cpu(Fx twin) { var cpu = twin.BuildCpu(); _owned.Add(cpu); return cpu; }

    /// <summary>The DoRA adapter with <paramref name="src"/>'s factors (copied) and a magnitude per output row at <paramref name="lo"/>..<paramref name="hi"/> x the true row norm of <c>K W0 + s B A</c> (double, from the fixture's own base rows).</summary>
    private static LoraAdapter WithMagnitudes(Fx fx, LoraAdapter src, float lo = 0.6f, float hi = 1.6f, int seed = 5, Action<int, string, float[]>? edit = null)
    {
        var ad = new LoraAdapter(src.Name + "-dora", src.Rank, src.Alpha, ["fixture"]);
        foreach (var (layer, proj, _, w) in src.EnumerateWeights()!)
        {
            int rank = w.SiteRank > 0 ? w.SiteRank : src.Rank, i = w.InputDim, o = w.OutputDim;
            nint a = LoraAdapter.AllocAligned((long)o * rank), b = LoraAdapter.AllocAligned((long)rank * i), mh = LoraAdapter.AllocAligned(o);
            new ReadOnlySpan<float>((void*)w.AHandle, o * rank).CopyTo(new Span<float>((void*)a, o * rank));
            new ReadOnlySpan<float>((void*)w.BHandle, rank * i).CopyTo(new Span<float>((void*)b, rank * i));
            float s = ((ILoraAdapter)src).ScaleFor(in w);
            var site = NemotronHDoraBase.Resolve(fx.Layers, Fx.Hidden, layer, proj)!.Value;
            var row = new float[i]; var rng = new Random(seed * 1000 + layer * 31 + proj.Length);
            var m = new float[o];
            for (int r = 0; r < o; r++)
            {
                Dequantize.ToFloat32(site.Weight + (nint)(r * Dequantize.RowByteSize(i, site.QuantType)), i, site.QuantType, row);
                double ss = 0;
                for (int c = 0; c < i; c++)
                {
                    double d = 0; for (int k = 0; k < rank; k++) d += (double)((float*)a)[r * rank + k] * ((float*)b)[k * i + c];
                    double e = site.BaseScale * (double)row[c] + s * d; ss += e * e;
                }
                m[r] = (float)(Math.Sqrt(ss) * (lo + (hi - lo) * rng.NextDouble()));
            }
            edit?.Invoke(layer, proj, m);
            for (int r = 0; r < o; r++) ((float*)mh)[r] = m[r];
            ad.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, i, o, MagnitudeHandle: mh, SiteRank: w.SiteRank, SiteScale: w.SiteScale));
        }
        return ad;
    }

    public static IEnumerable<object[]> Groups() => Fx.CrossCheckGroups().Select(g => new object[] { g });

    [SkippableTheory]
    [MemberData(nameof(Groups))]
    public void Group_DoraEffectMatchesTheCpu_AndPlainLoraAndTheMutantsDiffer(string group)
    {
        var fx = NewFx(); var vk = Vk(fx);
        var cpu = Cpu(NewFx(f32Banks: true));
        using var plain = Fx.GroupAdapter(group);
        // the router site moves the expert selection: keep its magnitudes close to the norm (a flipped top-k is a fixture failure, not a DoRA result)
        bool router = group == NemotronHLora.Router;
        using var ad = WithMagnitudes(fx, plain, router ? 0.97f : 0.6f, router ? 1.03f : 1.6f);
        float[] vb = Fx.Run(vk, null), cb = Fx.Run(cpu, null);
        float floor = Fx.MaxDiff(vb, cb, "base Vulkan vs CPU");
        long tok0 = vk.DoraEpilogueRecords, exp0 = vk.DoraExpertEpilogueRecords;
        float[] va = Fx.Run(vk, ad), ca = Fx.Run(cpu, ad);
        var recordedToken = vk.DoraEpilogueRecords - tok0; var recordedExperts = vk.DoraExpertEpilogueRecords - exp0;
        float vEffect = Fx.MaxDiff(va, vb, "Vulkan DoRA effect"), cEffect = Fx.MaxDiff(ca, cb, "CPU DoRA effect");
        float cross = Fx.MaxDiff(Fx.Sub(va, vb), Fx.Sub(ca, cb), "effect Vulkan vs CPU");
        float asPlain = Fx.MaxDiff(va, Fx.Run(vk, plain), "DoRA vs its plain-LoRA reading");
        vk.DoraMutation = VulkanNemotronHTransformerModel.DoraMutantNh.DropEpilogue; float dropped = Fx.MaxDiff(Fx.Run(vk, ad), va, "dropped epilogue");
        vk.DoraMutation = VulkanNemotronHTransformerModel.DoraMutantNh.ShiftedG; float shifted = Fx.MaxDiff(Fx.Run(vk, ad), va, "shifted g");
        vk.DoraMutation = VulkanNemotronHTransformerModel.DoraMutantNh.None;
        _output.WriteLine($"{group}: Vulkan effect {vEffect:G4}, CPU effect {cEffect:G4}, difference {cross:G3}, base floor {floor:G3}, vs plain {asPlain:G3}, dropped {dropped:G3}, shifted {shifted:G3}, epilogues {recordedToken}+{recordedExperts}");
        Assert.True(floor < 0.02f, $"FIXTURE BROKEN: base Vulkan-vs-CPU {floor}");
        Assert.True(vEffect > Fx.MinEffect, $"{group}: DoRA must move the Vulkan logits ({vEffect})");
        Assert.True(recordedToken + recordedExperts > 0, $"{group}: no DoRA epilogue was recorded");
        Assert.True(group.StartsWith("experts:", StringComparison.Ordinal) ? recordedExperts > 0 : recordedToken > 0, $"{group}: the wrong epilogue kind ran");
        float tol = 3f * floor + 0.02f + 0.03f * cEffect;
        Assert.True(cross < tol, $"{group}: Vulkan DoRA effect differs from the CPU's by {cross} (tolerance {tol})");
        Assert.True(asPlain > Fx.MinEffect, $"{group}: DoRA equals plain LoRA, the magnitude is not exercised");
        Assert.True(dropped > Fx.MinEffect, $"{group}: a dropped epilogue is not detected");
        Assert.True(shifted > Fx.MinEffect, $"{group}: a shifted g is not detected");
    }

    [SkippableFact]
    public void AdapterSwitch_IsExact_BaseAfterDoraIsBitIdentical_AndScaleZeroStillAppliesG()
    {
        var fx = NewFx(); var vk = Vk(fx);
        using var pa = Fx.RandomAdapter("a", Fx.NonExpertSites(), seed: 11); using var pb = Fx.RandomAdapter("b", Fx.NonExpertSites(), seed: 12);
        using var a = WithMagnitudes(fx, pa, seed: 1); using var b = WithMagnitudes(fx, pb, seed: 2);
        float[] baseRun = Fx.Run(vk, null), ra = Fx.Run(vk, a), rb = Fx.Run(vk, b), ra2 = Fx.Run(vk, a);
        Assert.True(Fx.MaxDiff(ra, ra2) == 0f, "adapter A after B differs from A before B: a stale g");
        Assert.True(Fx.MaxDiff(ra, rb) > Fx.MinEffect, "fixture: the two adapters must differ");
        float[] again = Fx.Run(vk, null);
        for (int i = 0; i < baseRun.Length; i++) Assert.True(baseRun[i] == again[i], $"base after DoRA differs at {i}");
        // scale 0: the delta vanishes, g does not
        using var p0 = Fx.RandomAdapter("z", Fx.NonExpertSites(), alpha: 0f);
        using var z = WithMagnitudes(fx, p0, seed: 3);
        var cpu = Cpu(NewFx(f32Banks: true));
        float[] vz = Fx.Run(vk, z), cz = Fx.Run(cpu, z);
        float eff = Fx.MaxDiff(vz, baseRun, "scale-0 effect");
        _output.WriteLine($"scale 0: effect {eff:G4}, Vulkan vs CPU {Fx.MaxDiff(vz, cz):G3}");
        Assert.True(eff > Fx.MinEffect, "scale 0 must still apply g");
        Assert.True(Fx.MaxDiff(vz, cz) < 3f * Fx.MaxDiff(baseRun, Fx.Run(cpu, null)) + 0.03f);
    }

    [SkippableTheory]
    [InlineData(0.0, true)]
    [InlineData(0.005, true)]
    [InlineData(0.5, false)]
    public void ZeroNormRow_UsesTheSharedRule_OnThisHost(double frac, bool accepted)
    {
        const int row = 3;
        int l = Fx.Group("in_proj").First().Layer;
        var fx = NewFx(); var twin = NewFx(f32Banks: true);
        var (inD, outD) = Fx.Dims(l, "in_proj");
        foreach (var f in new[] { fx, twin }) { float* w = (float*)f.Mats[(l, "in_proj")]; for (int c = 0; c < inD; c++) w[row * inD + c] = 0f; }
        var vk = Vk(fx);
        using var plain = Fx.RandomAdapter("zr", [(l, "in_proj")]);
        foreach (var (_, _, _, w) in plain.EnumerateWeights()!) for (int k = 0; k < plain.Rank; k++) ((float*)w.AHandle)[row * plain.Rank + k] = 0f;   // effective row exactly zero
        using var ad = WithMagnitudes(fx, plain, edit: (layer, proj, m) =>
        {
            var others = Enumerable.Range(0, outD).Where(r => r != row).Select(r => (double)m[r]).OrderBy(x => x).ToArray();
            m[row] = (float)(frac * others[others.Length / 2] / 1.1);   // ~ frac x the median row norm (magnitudes were drawn at 0.6..1.6 x the norm)
        });
        if (!accepted)
        {
            var ex = Assert.Throws<LoraNotSupportedException>(() => vk.RequireAdapterAcceptable(ad));
            Assert.Contains("in_proj", ex.Message); Assert.Contains($"row {row}", ex.Message); Assert.Contains("does not belong to this model", ex.Message);
            return;
        }
        var cpu = Cpu(twin);
        float[] vb = Fx.Run(vk, null), va = Fx.Run(vk, ad), ca = Fx.Run(cpu, ad), cb = Fx.Run(cpu, null);
        float cross = Fx.MaxDiff(Fx.Sub(va, vb), Fx.Sub(ca, cb)), eff = Fx.MaxDiff(va, vb);
        _output.WriteLine($"zero row, m = {frac:P1} of the median: effect {eff:G4}, Vulkan vs CPU effect difference {cross:G3}; {vk.DoraStore.LastZeroRowReport}");
        Assert.True(eff > Fx.MinEffect); Assert.True(cross < 0.03f + 0.03f * eff);
        Assert.Contains("1 zero-norm rows accepted with g = 1", vk.DoraStore.LastZeroRowReport ?? "(no report)");
    }
}
