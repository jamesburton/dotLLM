using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2122: the study-only in-place rounding kernel (<c>inkling2_simround</c>) that lets the F32 activation arm simulate "this one store is F16 / BF16 / 10-bit-mantissa / noisy". If it rounded differently
/// from real storage the per-store attribution would measure the instrument, so each format is checked against an independent host computation over the #2075 rounding fixture; the all-stores arm is
/// additionally compared with the real F16 / BF16 arms in the study (docs/INKLING2.md 16b). Mutants are compiled copies of the shader (the tracked .spv are never edited).
/// </summary>
public sealed class Inkling2SimRoundTests : IDisposable
{
    private readonly VulkanDevice? _dev;
    public Inkling2SimRoundTests() { if (Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") != "1" && VulkanDevice.IsAvailable()) _dev = VulkanDevice.Create(); }
    public void Dispose() => _dev?.Dispose();

    private float[] Round(uint fmt, float[] x, string? dir = null, uint seed = 0, float eps = 0f, uint off = 0)
    {
        var dev = _dev!;
        using var k = new OlalaKernel(dev, dir ?? Inkling2VulkanTests.SpvDir(), "inkling2_simround", 1, 4, [fmt]);
        var b = dev.AllocateDeviceLocal(x.Length * 4L); dev.Upload(x, b);
        using (var sub = dev.CreateSubmitContext())
        {
            sub.Begin();
            KernelSupport.HostToComputeBarrier(sub.CommandBuffer);
            k.Record(sub.CommandBuffer, [b], [(uint)(x.Length - (int)off), off, seed, BitConverter.SingleToUInt32Bits(eps)], (uint)((x.Length + 255) / 256), 1, 1);
            sub.SubmitAndWait();
        }
        var r = new float[x.Length]; dev.Download(b, r); b.Dispose();
        return r;
    }

    private static float[] Fixture() => Inkling2F16RoundingTests.Inputs().Select(BitConverter.UInt32BitsToSingle).ToArray();

    private static string? CompileMutant(string find, string replace)
    {
        string d = AppContext.BaseDirectory, shaders = "";
        for (int i = 0; i < 10 && d is not null; i++, d = Path.GetDirectoryName(d)!)
            if (Directory.Exists(Path.Combine(d, "native", "vulkan", "shaders"))) { shaders = Path.Combine(d, "native", "vulkan", "shaders"); break; }
        string src = File.ReadAllText(Path.Combine(shaders, "inkling2_simround.comp")).ReplaceLineEndings("\n");
        Assert.Contains(find, src);
        string dir = Path.Combine(Path.GetTempPath(), "simround-mutant-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string comp = Path.Combine(dir, "inkling2_simround.comp");
        File.WriteAllText(comp, src.Replace(find, replace));
        try
        {
            var psi = new System.Diagnostics.ProcessStartInfo("glslc", $"--target-env=vulkan1.2 -O -o \"{Path.Combine(dir, "inkling2_simround.spv")}\" \"{comp}\"") { RedirectStandardError = true, UseShellExecute = false };
            using var pr = System.Diagnostics.Process.Start(psi)!;
            string err = pr.StandardError.ReadToEnd();
            pr.WaitForExit();
            Assert.True(pr.ExitCode == 0, err);
            return dir;
        }
        catch (System.ComponentModel.Win32Exception) { return null; }
    }

    private static bool Same(float want, float got) => float.IsNaN(want) ? float.IsNaN(got) : BitConverter.SingleToUInt32Bits(want) == BitConverter.SingleToUInt32Bits(got);

    private static float HostBf16(float v) => BitConverter.Int32BitsToSingle(Inkling2ConvState.ToBf16(v) << 16);

    /// <summary>10-bit mantissa, full F32 range, round to nearest even; NaN and infinities untouched.</summary>
    private static float HostM10(float v)
    {
        uint b = BitConverter.SingleToUInt32Bits(v);
        if ((b & 0x7fffffffu) >= 0x7f800000u) return v;
        b += 0xfffu + ((b >> 13) & 1u);
        return BitConverter.UInt32BitsToSingle(b & 0xffffe000u);
    }

    private static int Mismatches(float[] x, float[] y, Func<float, float> host) { int bad = 0; for (int i = 0; i < x.Length; i++) if (!Same(host(x[i]), y[i])) bad++; return bad; }

    [SkippableFact]
    public void F16_MatchesNetHalf()
    {
        Skip.If(_dev is null, "No Vulkan device");
        var x = Fixture();
        Assert.Equal(0, Mismatches(x, Round(1, x), v => (float)(Half)v));
    }

    [SkippableFact]
    public void Bf16_MatchesEngineRounding()
    {
        Skip.If(_dev is null, "No Vulkan device");
        var x = Fixture();
        Assert.Equal(0, Mismatches(x, Round(2, x), HostBf16));
    }

    [SkippableFact]
    public void M10_MatchesHostRounding_AndIsNotRangeLimited()
    {
        Skip.If(_dev is null, "No Vulkan device");
        var x = Fixture();
        var y = Round(3, x);
        Assert.Equal(0, Mismatches(x, y, HostM10));
        // the control's point: values F16 would overflow or flush survive (65536 stays finite, 1e-10 stays non-zero)
        var z = Round(3, [65536f, 1e-10f, -3e38f, 1.0004883f]);
        Assert.True(float.IsFinite(z[0]) && z[1] != 0f && float.IsFinite(z[2]));
    }

    /// <summary>Noise: every element moves by at most eps (relative), deterministically per (seed, element), differently per seed, and a region offset leaves the elements before it untouched.</summary>
    [SkippableFact]
    public void Noise_IsBoundedDeterministicSeedDependentAndRegionLocal()
    {
        Skip.If(_dev is null, "No Vulkan device");
        var x = Enumerable.Range(0, 5000).Select(i => 0.5f + i * 0.01f).ToArray();
        float eps = MathF.Pow(2f, -11);
        var a = Round(4, x, seed: 3, eps: eps); var a2 = Round(4, x, seed: 3, eps: eps); var b = Round(4, x, seed: 4, eps: eps);
        Assert.True(a.AsSpan().SequenceEqual(a2), "same seed must reproduce");
        Assert.True(a.Zip(b).Count(t => t.First != t.Second) > 4000, "different seeds must give different noise");
        double worst = 0, mean = 0; int moved = 0;
        for (int i = 0; i < x.Length; i++) { double r = Math.Abs(a[i] / x[i] - 1); worst = Math.Max(worst, r); mean += a[i] / x[i] - 1; if (a[i] != x[i]) moved++; }
        Assert.True(worst <= eps * 1.0001, $"noise exceeded eps: {worst}");
        Assert.True(worst > eps * 0.9, "noise never approached eps (uniform over [-eps, eps) expected)");
        Assert.True(moved > 4900, "noise left elements unchanged");
        Assert.True(Math.Abs(mean / x.Length) < eps * 0.1, "noise is biased");
        var c = Round(4, x, seed: 3, eps: eps, off: 2500);   // the first 2500 elements are outside the processed region
        for (int i = 0; i < 2500; i++) Assert.Equal(x[i], c[i]);
        Assert.True(c.Skip(2500).Zip(x.Skip(2500)).Count(t => t.First != t.Second) > 2400);
    }

    /// <summary>Mutants that must die: truncation instead of RNE in the F16 branch, ties rounded up in M10, noise that ignores eps, noise that ignores the seed.</summary>
    [SkippableTheory]
    [InlineData("uint r = a + 0xfffu + ((a >> 13u) & 1u);", "uint r = a;", "f16-truncate")]
    [InlineData("b += 0xfffu + ((b >> 13) & 1u);", "b += 0x1000u;", "m10-ties-up")]
    [InlineData("v * (1.0 + pc.eps * noiseU(pc.off + i, pc.seed))", "v * (1.0 + 1.0 * noiseU(pc.off + i, pc.seed))", "noise-ignores-eps")]
    [InlineData("v * (1.0 + pc.eps * noiseU(pc.off + i, pc.seed))", "v * (1.0 + pc.eps * noiseU(pc.off + i, 0u))", "noise-ignores-seed")]
    public void Mutant_IsCaught(string find, string replace, string name)
    {
        Skip.If(_dev is null, "No Vulkan device");
        string? dir = CompileMutant(find, replace);
        Skip.If(dir is null, "glslc not on PATH");
        var x = Fixture();
        bool caught;
        switch (name)
        {
            case "f16-truncate": caught = Mismatches(x, Round(1, x, dir), v => (float)(Half)v) > 0; break;
            case "m10-ties-up": caught = Mismatches(x, Round(3, x, dir), HostM10) > 0; break;
            case "noise-ignores-eps":
            {
                var n = Enumerable.Range(0, 1000).Select(i => 1f + i * 0.01f).ToArray();
                var r = Round(4, n, dir, seed: 1, eps: MathF.Pow(2f, -11));
                caught = n.Zip(r).Any(t => Math.Abs(t.Second / t.First - 1) > MathF.Pow(2f, -11) * 1.0001);
                break;
            }
            default:
            {
                var n = Enumerable.Range(0, 1000).Select(i => 1f + i * 0.01f).ToArray();
                var r1 = Round(4, n, dir, seed: 1, eps: 0.01f); var r2 = Round(4, n, dir, seed: 2, eps: 0.01f);
                caught = r1.AsSpan().SequenceEqual(r2);   // the seed is ignored: the two seeds agree, which the shipped kernel never does
                break;
            }
        }
        Assert.True(caught, $"the '{name}' mutant survived");
    }

    [Theory]
    [InlineData("resid+norm:f16", 1u)]
    [InlineData("all:bf16", 2u)]
    [InlineData("kvc:m10", 3u)]
    [InlineData("all:n11s7", 4u)]
    public void ParseSimSpec_AcceptsTheDocumentedForms(string spec, uint fmt)
    {
        var m = VulkanInkling2TransformerModel.ParseSimSpec(spec, out float eps, out uint seed);
        Assert.All(m.Values, v => Assert.Equal(fmt, v));
        if (fmt == 4u) { Assert.Equal(MathF.Pow(2f, -11), eps); Assert.Equal(7u, seed); }
    }

    [Theory]
    [InlineData("resid")]                 // no ':'
    [InlineData("resid:f32")]             // unknown format
    [InlineData("residd:f16")]            // unknown class
    [InlineData("resid+typo:f16")]
    [InlineData("all:nxs1")]              // malformed noise
    [InlineData("a:b:c")]
    public void ParseSimSpec_RejectsMalformedSpecs(string spec)
        => Assert.Throws<ArgumentException>(() => VulkanInkling2TransformerModel.ParseSimSpec(spec, out _, out _));
}
