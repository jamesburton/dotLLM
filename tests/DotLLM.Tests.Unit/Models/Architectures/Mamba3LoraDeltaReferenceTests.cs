using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using F = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraFixture;
using R = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraDeltaReference;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// CPU validation of the scalar references that <c>CudaMamba3LoraKernelTests</c> holds the CUDA kernels to (#2164): at the Mamba-3 fixture's exact site shapes, the double
/// reference must agree with the CPU host's own delta path (<see cref="LoraProjection.Apply"/>, i.e. <see cref="LoraDelta"/>), and must be able to disagree (an unscaled delta
/// and a delta from the other layer are rejected by the same bound). So a GPU kernel failure against the reference is a kernel failure, not a reference bug.
/// </summary>
public sealed unsafe class Mamba3LoraDeltaReferenceTests
{
    private readonly ITestOutputHelper _out;
    public Mamba3LoraDeltaReferenceTests(ITestOutputHelper output) => _out = output;

    public static IEnumerable<object[]> Cases() => R.Cases();

    private static float[] CpuDelta(DotLLM.Core.Lora.ILoraAdapter ad, int layer, string proj, float[] x, float[] y0, int rows, int inDim, int outDim)
    {
        var y = (float[])y0.Clone();
        fixed (float* xp = x) fixed (float* yp = y)
            LoraProjection.Apply(ad, layer, proj, xp, yp, rows, inDim, outDim, threadPool: null);
        return y;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void ScalarDeltaReference_MatchesTheCpuLoraDelta_AtTheFixtureShapes_AndCanFail(bool mimo, string proj, int rows)
    {
        var s = F.S(mimo);
        var (inDim, outDim) = F.Dims(s, proj);
        using var ad = F.Adapter(s, "ref", F.AllSites(), narrowToF16: true);
        float scale = ad.Alpha / ad.Rank;
        float[] x = R.Activations(rows * inDim, 1 + rows), y0 = R.Activations(rows * outDim, 2 + rows);
        var (want, mag) = R.Delta(ad, 1, proj, x, y0, rows, scale);

        float[] cpu = CpuDelta(ad, 1, proj, x, y0, rows, inDim, outDim);
        var (ratio, maxAbs) = R.Worst(cpu, want, mag, rel: 1e-5, abs: 1e-6);
        _out.WriteLine($"mimo={mimo} {proj} {inDim}->{outDim} rows={rows}: CPU LoraDelta vs scalar reference max |err| {maxAbs:E2}, worst/allowed {ratio:F4}");
        Assert.True(ratio <= 1, $"CPU LoraDelta differs from the scalar reference by {maxAbs:E2}");

        // The reference and its bound can fail: an unscaled delta and the other layer's delta are both rejected.
        var (unscaled, _) = R.Delta(ad, 1, proj, x, y0, rows, 1f);
        var (otherLayer, _) = R.Delta(ad, 0, proj, x, y0, rows, scale);
        var (rU, aU) = R.Worst(unscaled.Select(v => (float)v).ToArray(), want, mag, 1e-5, 1e-6);
        var (rL, aL) = R.Worst(otherLayer.Select(v => (float)v).ToArray(), want, mag, 1e-5, 1e-6);
        _out.WriteLine($"  mutants: unscaled deviates {aU:E2} (worst/allowed {rU:F1}), wrong layer deviates {aL:E2} (worst/allowed {rL:F1})");
        Assert.True(rU > 1 && rL > 1, "the reference bound cannot tell a mutant delta from the right one");
    }

    /// <summary>
    /// Preconditions of the GPU suites (#2164), measured on the CPU with EXACTLY their adapters: the shared builder (<c>F.Adapter(..., gpuAmp: true, narrowToF16: true)</c>), the
    /// same fixture, every site set they run (<see cref="F.GpuCases"/>: each site alone and each group) and the same row (the last token's logits). Every effect must clear the
    /// precondition <see cref="F.GpuMinSiteEffect"/> 3x, and every hook mutant the CUDA and Vulkan suites apply (skip in_proj, skip out_proj, wrong layer, dropped scale, applied
    /// twice), emulated here as the adapter it effectively runs, must move the logits by at least 3x the larger of the two suites' required deviations
    /// (CUDA: <c>max(5% effect, 2e-3 + 0.3% effect)</c>; Vulkan: <c>2e-4 + 0.1% effect</c>). Also checks the CPU runtime against the merged oracle and measures the F16 rounding of
    /// the scale-folded B that the Vulkan default stores. Prints every value. (The first CUDA run showed why the groups matter: SISO in_proj sites moved the logits by
    /// 0.109 and 0.769 alone but only 0.019 together.)
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GpuSuiteAdapters_MeetEveryGpuPrecondition_WithMargin(bool mimo)
    {
        var s = F.S(mimo);
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-m3effect-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        const float Margin = 3f;
        try
        {
            F.WriteFixture(s, path);
            float[] Run(DotLLM.Core.Lora.ILoraAdapter? ad, DotLLM.Core.Lora.ILoraAdapter? merge = null)
            {
                using var sf = DotLLM.Models.SafeTensors.SafetensorsFile.Open(path);
                using var m = Mamba3TransformerModel.FromLoadedWeights(F.Config(s), F.LoadWeights(s, sf, merge), sf);
                using var r = ((DotLLM.Core.Models.IModel)m).Forward(F.Prompt, Enumerable.Range(0, F.Prompt.Length).ToArray(), -1, null, ad);
                return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray()[^F.Vocab..];   // last token, as the GPU suites compare
            }
            static float Diff(float[] x, float[] y) { float e = 0; for (int i = 0; i < x.Length; i++) e = MathF.Max(e, float.IsFinite(x[i] - y[i]) ? MathF.Abs(x[i] - y[i]) : float.PositiveInfinity); return e; }
            var failures = new List<string>();
            float[] b = Run(null);
            _out.WriteLine($"mimo={mimo} recipe: in amp {F.GpuInAmp}, out amp {F.GpuOutAmp}, alpha {F.GpuAlpha} (scale {F.GpuAlpha / F.Rank}), seed {F.GpuSeed}; base max|logit| {b.Max(MathF.Abs):G4}");
            float worstFoldFrac = 0;
            foreach (var (name, sites) in F.GpuCases())
            {
                using var ad = F.Adapter(s, "eff", sites, gpuAmp: true, narrowToF16: true);
                using var folded = FoldScaleIntoBAsF16(ad);
                float[] a = Run(ad), merged = Run(null, merge: ad), fold = Run(folded);
                float e = Diff(a, b), err = Diff(a, merged), foldErr = Diff(fold, a);
                _out.WriteLine($"mimo={mimo} {name}: effect {e:G4} (needs {Margin * F.GpuMinSiteEffect:G3}), runtime-vs-merged {err:G3}, F16 scale-fold {foldErr:G3} ({foldErr / e:P3})");
                if (!(e >= Margin * F.GpuMinSiteEffect)) failures.Add($"{name}: effect {e}");
                if (!(err < 1e-5f + 1e-5f * e)) failures.Add($"{name}: runtime vs merged {err}");
                worstFoldFrac = MathF.Max(worstFoldFrac, foldErr / e);
            }

            using var full = F.Adapter(s, "full", F.AllSites(), gpuAmp: true, narrowToF16: true);
            float[] good = Run(full);
            float effect = Diff(good, b);
            float required = MathF.Max(MathF.Max(0.05f * effect, 2e-3f + 0.003f * effect), 2e-4f + 1e-3f * effect);
            var mutants = new (string Name, Func<DotLLM.Core.Lora.LoraAdapter> Make)[]
            {
                ("SkipInProj", () => F.Adapter(s, "m", F.AllSites().Where(x => x.Item2 != "in_proj"), gpuAmp: true, narrowToF16: true)),
                ("SkipOutProj", () => F.Adapter(s, "m", F.AllSites().Where(x => x.Item2 != "out_proj"), gpuAmp: true, narrowToF16: true)),
                ("WrongLayer", () => F.Adapter(s, "m", F.AllSites(), gpuAmp: true, narrowToF16: true, layerOf: l => l ^ 1)),
                ("DropScale", () => F.Adapter(s, "m", F.AllSites(), alpha: F.Rank, gpuAmp: true, narrowToF16: true)),
                ("ApplyTwice", () => F.Adapter(s, "m", F.AllSites(), alpha: 2 * F.GpuAlpha, gpuAmp: true, narrowToF16: true)),
            };
            foreach (var (name, make) in mutants)
            {
                using var mad = make();
                float d = Diff(Run(mad), good);
                _out.WriteLine($"mimo={mimo} mutant {name}: deviates {d:G4} from the full adapter (GPU suites require {required:G3}; with margin {Margin * required:G3})");
                if (!(d >= Margin * required)) failures.Add($"mutant {name}: deviation {d} < {Margin * required}");
            }
            _out.WriteLine($"mimo={mimo}: all-sites effect {effect:G4}; worst F16 scale-fold rounding {worstFoldFrac:P3} of the effect");
            Assert.True(failures.Count == 0, string.Join("; ", failures));
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    /// <summary>
    /// The first Radeon run of #2164 lost every Mamba-3 <c>in_proj</c> delta to the uploader's old name allow-list. Device-free guard under the #2215 contract: both Mamba-3
    /// sites are admitted by the Vulkan host and staged (not skipped, packed or declared elsewhere) under its own <c>LoraSiteContract</c>.
    /// </summary>
    [Theory]
    [InlineData("in_proj")]
    [InlineData("out_proj")]
    public void VulkanUploader_StagesEveryMamba3Site(string site)
    {
        Assert.True(Mamba3Lora.IsSite(site));
        Assert.True(DotLLM.Vulkan.VulkanMamba3TransformerModel.IsVulkanLoraSiteName(site));
        Assert.Contains(site, DotLLM.Vulkan.VulkanMamba3TransformerModel.VulkanLoraSiteNames);
        Assert.Equal(DotLLM.Vulkan.VulkanLoraAdapter.SiteDisposition.Upload,
            DotLLM.Vulkan.VulkanLoraAdapter.DispositionOf(site, DotLLM.Core.Lora.LoraRegion.Any, DotLLM.Vulkan.VulkanMamba3TransformerModel.LoraSiteContract));
    }

    /// <summary>A copied binding keeps its owner, so a clone of adapter-advanced state refuses the base model and other adapters (CUDA <c>CudaMamba3StateCache.CopyTo</c> uses it).</summary>
    [Fact]
    public void RecurrentAdapterBinding_CopyFrom_CarriesTheOwner()
    {
        using var ad = F.Adapter(F.Siso, "own", F.AllSites());
        using var other = F.Adapter(F.Siso, "other", F.AllSites(), seed: 99);
        var src = new DotLLM.Core.Lora.RecurrentAdapterBinding();
        src.Bind(ad, "src");
        var dst = new DotLLM.Core.Lora.RecurrentAdapterBinding();
        dst.CopyFrom(src);
        Assert.Equal(src.Owner, dst.Owner);
        Assert.Throws<InvalidOperationException>(() => dst.Bind(null, "dst"));
        Assert.Throws<InvalidOperationException>(() => dst.Bind(other, "dst"));
        dst.Bind(ad, "dst");   // the owner itself may continue
        var unbound = new DotLLM.Core.Lora.RecurrentAdapterBinding();
        dst.CopyFrom(unbound);
        Assert.False(dst.IsBound);
    }

    /// <summary>
    /// The CPU and Vulkan Mamba-3 states have no clone / copy / snapshot path today (only the CUDA cache does, and it carries the binding). If one is added, it must carry
    /// <c>AdapterBinding</c> too: this test names the members so the addition is noticed.
    /// </summary>
    [Theory]
    [InlineData(typeof(Mamba3State))]
    [InlineData(typeof(DotLLM.Vulkan.VulkanMamba3State))]
    public void CpuAndVulkanStates_HaveNoCopyPath_ThatCouldDropTheBinding(Type stateType)
    {
        string[] copyLike = ["Clone", "CopyTo", "CopyFrom", "Snapshot", "Restore", "Checkpoint"];
        var found = stateType.GetMethods(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.DeclaredOnly)
            .Where(m => copyLike.Any(c => m.Name.Contains(c, StringComparison.Ordinal))).Select(m => m.Name).ToArray();
        Assert.True(found.Length == 0, $"{stateType.Name} gained a copy path ({string.Join(", ", found)}): carry AdapterBinding in it (see CudaMamba3StateCache.CopyTo) and test it, then update this test.");
    }

    /// <summary>
    /// CPU prediction of the GPU suites' BF16 stage-1 tmp error (#2164): since #2142 the CUDA / Vulkan LoRA default stores <c>tmp = x B</c> as BF16. The CPU model's
    /// <c>LoraEmulateBf16Tmp</c> seam rounds tmp exactly that way; the deviation from the F32-tmp CPU model, per GPU case, is the error a BF16-default GPU run carries on top of
    /// its F32 noise. It explains the RTX 3060 run at 97b2d8ab to the printed digits (all-sites group 0.0104 SISO / 0.0045 MIMO, MIMO L0 in_proj 0.0024: over the F32-tmp
    /// bounds once the default flipped), so the CUDA suite pins F32 tmp for its tight comparisons and checks BF16 against this prediction. Asserts the seam is not inert and the
    /// prediction stays inside the BF16 bound <c>2e-3 + 2% effect</c>.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Bf16Tmp_CpuPrediction_PerGpuCase_IsInsideTheBf16Bound(bool mimo)
    {
        var s = F.S(mimo);
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-m3bf16-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        try
        {
            F.WriteFixture(s, path);
            float[] Run(DotLLM.Core.Lora.ILoraAdapter? ad, bool bf16)
            {
                using var sf = DotLLM.Models.SafeTensors.SafetensorsFile.Open(path);
                using var m = Mamba3TransformerModel.FromLoadedWeights(F.Config(s), F.LoadWeights(s, sf), sf);
                m.LoraEmulateBf16Tmp = bf16;
                using var r = ((DotLLM.Core.Models.IModel)m).Forward(F.Prompt, Enumerable.Range(0, F.Prompt.Length).ToArray(), -1, null, ad);
                return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray()[^F.Vocab..];
            }
            static float Diff(float[] x, float[] y) { float e = 0; for (int i = 0; i < x.Length; i++) e = MathF.Max(e, MathF.Abs(x[i] - y[i])); return e; }
            float[] b = Run(null, false);
            var failures = new List<string>();
            foreach (var (name, sites) in F.GpuCases())
            {
                using var ad = F.Adapter(s, "bf", sites, gpuAmp: true, narrowToF16: true);
                float[] f32 = Run(ad, false), bf = Run(ad, true);
                float effect = Diff(f32, b), pred = Diff(bf, f32), bound = 2e-3f + 0.02f * effect;
                _out.WriteLine($"mimo={mimo} {name}: effect {effect:G4}, BF16-tmp CPU prediction {pred:G3} ({pred / effect:P2} of the effect); F32-tmp CUDA bound {2e-3f + 0.003f * effect:G3}, BF16 bound {bound:G3}");
                if (!(pred > 0)) failures.Add($"{name}: the emulation changed nothing (inert seam)");
                if (!(pred < bound)) failures.Add($"{name}: prediction {pred} outside the BF16 bound {bound}");
            }
            Assert.True(failures.Count == 0, string.Join("; ", failures));
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    /// <summary>The Vulkan host's default factor storage, emulated on the CPU: <c>B' = f16(scale * B)</c>, <c>A</c> as is, scale 1 (alpha = rank).</summary>
    private static DotLLM.Core.Lora.LoraAdapter FoldScaleIntoBAsF16(DotLLM.Core.Lora.ILoraAdapter ad)
    {
        float scale = ad.Alpha / ad.Rank;
        var o = new DotLLM.Core.Lora.LoraAdapter(ad.Name + "-fold", ad.Rank, ad.Rank, ["x"]);
        foreach (var (l, proj, _, w) in ad.EnumerateWeights()!)
        {
            long nb = (long)ad.Rank * w.InputDim, na = (long)w.OutputDim * ad.Rank;
            nint bb = DotLLM.Core.Lora.LoraAdapter.AllocAligned(nb), aa = DotLLM.Core.Lora.LoraAdapter.AllocAligned(na);
            for (long k = 0; k < nb; k++) ((float*)bb)[k] = (float)(Half)(scale * ((float*)w.BHandle)[k]);
            for (long k = 0; k < na; k++) ((float*)aa)[k] = ((float*)w.AHandle)[k];
            o.AddLayerWeights(l, proj, new DotLLM.Core.Lora.LoraLayerWeights(aa, bb, w.InputDim, w.OutputDim));
        }
        return o;
    }

    [Theory]
    [InlineData(7, 7)]
    [InlineData(6, 7)]
    [InlineData(15, 3)]
    [InlineData(12, 1)]
    public void ScalarRmsNormReference_MatchesTheCpuRmsNorm(int n, int rows)
    {
        float[] x = R.Activations(n * rows, n), w = R.Activations(n, 100 + n);
        double[] want = R.RmsNorm(x, w, n, rows, 1e-5f);
        var got = new float[n * rows];
        for (int t = 0; t < rows; t++)
            RmsNorm.Execute(x.AsSpan(t * n, n), w, 1e-5f, got.AsSpan(t * n, n));
        var (ratio, maxAbs) = R.Worst(got, want, want.Select(Math.Abs).ToArray(), rel: 1e-5, abs: 1e-6);
        _out.WriteLine($"n={n} rows={rows}: CPU RmsNorm vs scalar reference max |err| {maxAbs:E2}");
        Assert.True(ratio <= 1);
    }
}
