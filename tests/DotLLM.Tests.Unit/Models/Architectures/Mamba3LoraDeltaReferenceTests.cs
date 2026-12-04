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
    /// Precondition of the GPU suites (#2164): at the GPU amplitudes (<see cref="F.GpuInAmp"/>, <see cref="F.GpuOutAmp"/>) every single site, alone, must move the CPU model's
    /// last-token logits far above the GPU tolerances (a site with ~zero effect turns a silently dropped delta into a surviving mutant, as the first Vulkan run showed), the
    /// CPU runtime adapter must still match the merged-weights oracle there, and the F16 rounding of the scale-folded <c>B</c> that the Vulkan host stores (default factors) is
    /// measured here on the CPU so the Vulkan F16 bound rests on a number. Prints every value.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GpuSuiteAdapter_EverySiteAlone_MovesTheCpuLogits(bool mimo)
    {
        var s = F.S(mimo);
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-m3effect-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        try
        {
            F.WriteFixture(s, path);
            float[] Run(DotLLM.Core.Lora.ILoraAdapter? ad, DotLLM.Core.Lora.ILoraAdapter? merge = null)
            {
                using var sf = DotLLM.Models.SafeTensors.SafetensorsFile.Open(path);
                using var m = Mamba3TransformerModel.FromLoadedWeights(F.Config(s), F.LoadWeights(s, sf, merge), sf);
                using var r = ((DotLLM.Core.Models.IModel)m).Forward(F.Prompt, Enumerable.Range(0, F.Prompt.Length).ToArray(), -1, null, ad);
                return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray()[^F.Vocab..];
            }
            static float Diff(float[] x, float[] y) { float e = 0; for (int i = 0; i < x.Length; i++) e = MathF.Max(e, float.IsFinite(x[i] - y[i]) ? MathF.Abs(x[i] - y[i]) : float.PositiveInfinity); return e; }
            float[] b = Run(null);
            float min = float.MaxValue, worstFoldFrac = 0;
            foreach (var site in F.AllSites().Append((-1, "*")))
            {
                var sites = site.Item1 < 0 ? F.AllSites() : new[] { site };
                using var ad = F.Adapter(s, "eff", sites, gpuAmp: true, narrowToF16: true);
                using var folded = FoldScaleIntoBAsF16(ad);
                float[] a = Run(ad), merged = Run(null, merge: ad), fold = Run(folded);
                float e = Diff(a, b), err = Diff(a, merged), foldErr = Diff(fold, a);
                string name = site.Item1 < 0 ? "all" : $"L{site.Item1} {site.Item2}";
                _out.WriteLine($"mimo={mimo} amp in/out={F.GpuInAmp}/{F.GpuOutAmp} site {name}: CPU effect {e:G4}, runtime-vs-merged {err:G3}, F16 scale-fold rounding moves the logits {foldErr:G3} ({foldErr / e:P3} of the effect)");
                Assert.True(float.IsFinite(e), "non-finite logits");
                Assert.True(err < 1e-5f + 1e-5f * e, $"{name}: CPU runtime differs from the merged oracle by {err}");
                min = MathF.Min(min, e);
                worstFoldFrac = MathF.Max(worstFoldFrac, foldErr / e);
            }
            _out.WriteLine($"mimo={mimo}: smallest per-site effect {min:G4}; worst F16 scale-fold rounding {worstFoldFrac:P3} of the effect");
            Assert.True(min > F.GpuMinSiteEffect, $"a site moves the logits by only {min} (< {F.GpuMinSiteEffect})");
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    /// <summary>
    /// The Vulkan uploader stages only site names on its allow-list and skips the rest; <c>in_proj</c> was missing, so every Mamba-3 in_proj delta was silently dropped on
    /// Vulkan (first RTX-less Radeon run of #2164: SkipIn "moved 0"). Device-free guard: every Mamba-3 site passes the uploader's filter.
    /// </summary>
    [Theory]
    [InlineData("in_proj")]
    [InlineData("out_proj")]
    public void VulkanUploader_StagesEveryMamba3Site(string site)
    {
        Assert.True(Mamba3Lora.IsSite(site));
        var filter = typeof(DotLLM.Vulkan.VulkanLoraAdapter).GetMethod("IsStandardTransformerProj",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
        Assert.True((bool)filter.Invoke(null, [site])!, $"VulkanLoraAdapter would skip the Mamba-3 site '{site}' at upload (a silent drop)");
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
