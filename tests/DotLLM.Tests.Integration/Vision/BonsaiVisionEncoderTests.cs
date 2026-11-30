using DotLLM.Core.Configuration;
using DotLLM.Core.Vision;
using DotLLM.Models.Vision;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>
/// CPU Qwen3-VL vision tower of Bonsai 2.5 against llama.cpp b12780 CPU (<c>mtmd_encode_chunk</c>, F32 embeddings cached by
/// <c>tools/bonsai25-vision-oracle</c>), issue #2073. The reference runs Q8_0 activation quantisation through 27 blocks, so the embedding gap is a noise
/// floor (see docs/INKLING2.md section 12 for the same finding on Inkling 2): this gate catches gross errors, the checkpoint-free sharp gate is the
/// end-to-end KL in BonsaiVisionEndToEndTests.
/// </summary>
[Trait("Category", "Heavy")]
public sealed class BonsaiVisionEncoderTests
{
    private readonly ITestOutputHelper _out;
    public BonsaiVisionEncoderTests(ITestOutputHelper output) => _out = output;

    [SkippableTheory]
    [InlineData("rainbow80", 9)]
    [InlineData("news224x168", 35)]
    [InlineData("news640x488", 300)]
    [InlineData("news488x640", 300)]    // portrait: a tall 15x20 grid (gw < gh)
    [InlineData("news1280x960", 1200)]  // large: 4800 patches, over 2048
    public void Embeddings_MatchLlamaCpp(string name, int tokens)
    {
        var o = BonsaiVisionFixtures.LoadOracle(name);
        using var enc = QwenVlVisionEncoder.Load(BonsaiVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto);
        Assert.Equal(tokens, enc.CountTokens(o.Image.Width, o.Image.Height));
        Assert.Equal(tokens, o.ImageTokens);
        using var e = enc.Encode(o.Image);
        Assert.Equal(tokens, e.Tokens);
        Assert.Equal(5120, e.Dimension);
        foreach (var h in e.Rows) if (!Half.IsFinite(h)) Assert.Fail("the encoder produced a non-finite embedding");
        var (rel, cos) = BonsaiVisionFixtures.Compare(e, o.Embd);
        _out.WriteLine($"{name}: tokens {e.Tokens} grid {e.GridWidth}x{e.GridHeight} relRMS {rel:E3} minRowCos {cos:F5}");
        // Gross-error gates at the noise floor of the shipped Q8_0 mmproj (measured on the default BF16 arm: 1.8e-2 / 2.5e-1 / 8.1e-2): llama.cpp itself moves 11% on
        // news224x168 when one input byte changes by 1 LSB, so the two news images cannot be gated tighter. The sharp gates are the F32-weights control and the end-to-end KL.
        var (maxRel, minCos) = name switch { "rainbow80" => (0.04, 0.99), "news224x168" => (0.40, 0.80), _ => (0.15, 0.80) };
        Assert.True(rel < maxRel, $"relRMS {rel} (gate {maxRel})");
        Assert.True(cos > minCos, $"min row cosine {cos} (gate {minCos})");
    }

    [SkippableFact]
    public void Report_Arms()
    {
        foreach (string name in BonsaiVisionFixtures.Images)
        {
            var o = BonsaiVisionFixtures.LoadOracle(name);
            foreach (var prec in new[] { VisionEmbedPrecision.F32, VisionEmbedPrecision.BF16 })
                foreach (bool exactGelu in new[] { false, true })
                    foreach (bool skipF16 in new[] { false, true })
                    {
                        using var enc = QwenVlVisionEncoder.Load(BonsaiVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto, embedPrecision: prec);
                        enc.ExactGelu = exactGelu; enc.SkipIm2colF16Rounding = skipF16;
                        using var e = enc.Encode(o.Image);
                        var (rel, cos) = BonsaiVisionFixtures.Compare(e, o.Embd);
                        _out.WriteLine($"{name} embd={prec} exactGelu={exactGelu} skipIm2colF16={skipF16}: relRMS {rel:E3} minCos {cos:F5}");
                    }
        }
    }
    private static float[] ReadF32(string path) { var b = File.ReadAllBytes(path); var f = new float[b.Length / 4]; Buffer.BlockCopy(b, 0, f, 0, b.Length); return f; }

    /// <summary>
    /// The F32-weights control (INKLING2 section 12): the mmproj with its Q8_0 matrices dequantised to F32 (<c>mmproj-f32-control.gguf</c>, made by
    /// <c>tools/bonsai25-vision-oracle/f32_mmproj.py</c>) removes the Q8_0 activation quantisation on both sides. A systematic error would survive it.
    /// </summary>
    [SkippableTheory]
    [InlineData("rainbow80")]
    [InlineData("news224x168")]
    [InlineData("news640x488")]
    [InlineData("news488x640")]
    [InlineData("news1280x960")]
    public void Control_F32WeightsMmproj_IsAtTheF16StorageFloor(string name)
    {
        string dir = BonsaiVisionFixtures.OracleDir;
        string ctl = Path.Combine(dir, "mmproj-f32-control.gguf"), emb = Path.Combine(dir, "control", "f32-" + name, "embd.f32");
        Skip.If(!File.Exists(ctl) || !File.Exists(emb), "F32-weights control oracle not generated");
        var o = BonsaiVisionFixtures.LoadOracle(name);
        using var enc = QwenVlVisionEncoder.Load(ctl, ThreadingConfig.Auto, embedPrecision: VisionEmbedPrecision.F32);
        using var e = enc.Encode(o.Image);
        var (rel, cos) = BonsaiVisionFixtures.Compare(e, ReadF32(emb));
        _out.WriteLine($"{name} F32-weights control: relRMS {rel:E3} minRowCos {cos:F6}");
        foreach (bool exact in new[] { true })
        foreach (bool skip in new[] { false, true })
        {
            enc.ExactGelu = exact; enc.SkipIm2colF16Rounding = skip;
            using var e2 = enc.Encode(o.Image);
            var (r2, c2) = BonsaiVisionFixtures.Compare(e2, ReadF32(emb));
            _out.WriteLine($"{name} F32-weights control exactGelu={exact} skipIm2colF16={skip}: relRMS {r2:E3} minRowCos {c2:F6}");
        }
        Assert.True(rel < ControlGate(name), $"relRMS {rel} (gate {ControlGate(name):E1})");
    }

    [SkippableFact]
    public void Report_OneLsbPerturbation()
    {
        string dir = BonsaiVisionFixtures.OracleDir;
        string lsb = Path.Combine(dir, "control", "lsb-news224x168", "embd.f32");
        Skip.If(!File.Exists(lsb), "LSB control oracle not generated");
        var o = BonsaiVisionFixtures.LoadOracle("news224x168");
        var a = o.Embd; var b = ReadF32(lsb);
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { num += (a[i] - b[i]) * (double)(a[i] - b[i]); den += (double)a[i] * a[i]; }
        _out.WriteLine($"llama.cpp itself, one input byte +-1 LSB (news224x168): relRMS {Math.Sqrt(num / den):E3}");
    }

    /// <summary>The control gate per image: the F32-weights control sits at 4e-4 / 8e-3 / 1.5e-3 (relRMS), so a bound of about 2-3x each separates a real error.</summary>
    private static double ControlGate(string name) => name switch { "news224x168" => 1.5e-2, "news1280x960" => 3e-3, "news488x640" => 1.5e-3, _ => 4e-3 };

    /// <summary>
    /// Prove-the-test-can-fail (CLAUDE.md): every deliberately wrong encoder must leave the control gate at one image at least. The control removes the Q8_0 activation
    /// noise that hides most errors in the shipped-mmproj gate, so this is the sharp instrument; mutants that survive are listed in docs/INKLING2.md section 12d.
    /// </summary>
    [SkippableTheory]
    [InlineData(QwenVlVisionMutant.PosembHalfPixel)]
    [InlineData(QwenVlVisionMutant.RasterOrder)]
    [InlineData(QwenVlVisionMutant.RopeAxesSwapped)]
    [InlineData(QwenVlVisionMutant.RopeAdjacentPairs)]
    [InlineData(QwenVlVisionMutant.FirstPatchKernelOnly)]
    [InlineData(QwenVlVisionMutant.NoPostLn)]
    [InlineData(QwenVlVisionMutant.GeluErf)]
    [InlineData(QwenVlVisionMutant.WrongAttnScale)]
    public void Control_Mutants_AreKilled(QwenVlVisionMutant mutant)
    {
        string dir = BonsaiVisionFixtures.OracleDir;
        string ctl = Path.Combine(dir, "mmproj-f32-control.gguf");
        Skip.If(!File.Exists(ctl), "F32-weights control not generated");
        using var enc = QwenVlVisionEncoder.Load(ctl, ThreadingConfig.Auto, embedPrecision: VisionEmbedPrecision.F32);
        enc.Mutant = mutant;
        bool killed = false;
        foreach (string name in BonsaiVisionFixtures.Images)
        {
            string emb = Path.Combine(dir, "control", "f32-" + name, "embd.f32");
            Skip.If(!File.Exists(emb), "F32-weights control oracle not generated");
            var o = BonsaiVisionFixtures.LoadOracle(name);
            using var e = enc.Encode(o.Image);
            var (rel, _) = BonsaiVisionFixtures.Compare(e, ReadF32(emb));
            _out.WriteLine($"{mutant} {name}: relRMS {rel:E3} (gate {ControlGate(name):E1})");
            killed |= rel > ControlGate(name);
        }
        Assert.True(killed, $"mutant {mutant} stayed inside the control gate on every image");
    }
}
