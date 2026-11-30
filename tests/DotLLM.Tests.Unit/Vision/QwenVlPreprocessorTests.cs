using DotLLM.Core.Configuration;
using DotLLM.Core.Vision;
using DotLLM.Models.Vision;
using Xunit;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>Qwen3-VL image planning and normalisation (issue #2073); expected sizes hand-worked from llama.cpp b12780 <c>calc_size_preserved_ratio</c> (half-even rounding, single precision).</summary>
public sealed class QwenVlPreprocessorTests
{
    [Theory]
    [InlineData(640, 488, 640, 480, 300)]   // 488 / 32 = 15.25 -> 15
    [InlineData(224, 168, 224, 160, 35)]    // 168 / 32 = 5.25 -> 5; matches the llama.cpp oracle (35 image tokens)
    [InlineData(80, 80, 96, 96, 9)]         // 2.5 -> 2 (half-even) = 64x64 = 4096 px < 8192: enlarged by sqrt(8192 / 6400), ceil to 96; oracle: 9 tokens
    [InlineData(1, 1, 96, 96, 9)]           // an edge rounds to zero, clamps to 32, then the minimum enlarges it
    [InlineData(32, 32, 96, 96, 9)]
    [InlineData(100, 100, 96, 96, 9)]       // 3.125 -> 3: 96x96 = 9216 px, over the minimum, unchanged
    [InlineData(1000, 40, 992, 32, 31)]
    public void PlanSize_FollowsTheReference(int w, int h, int pw, int ph, int tokens)
    {
        Assert.Equal((pw, ph), QwenVlImagePreprocessor.PlanSize(w, h));
        Assert.Equal(tokens, QwenVlImagePreprocessor.CountTokens(w, h));
    }

    [Fact]
    public void PlanSize_RoundsHalfToEven_NotAwayFromZero()
    {
        // 2000 / 32 = 62.5: Python round() and std::nearbyint give 62 (1984), a half-away rounding would give 63 (2016).
        var (_, h) = QwenVlImagePreprocessor.PlanSize(1000, 2000);
        Assert.Equal(1984, h);
        // 80 / 32 = 2.5 -> 2 (64): visible through the enlargement path (beta uses the original size, but 64x64 is what falls under the minimum).
        Assert.Equal(96, QwenVlImagePreprocessor.PlanSize(80, 80).Width);
    }

    [Fact]
    public void OverLimit_IsRefusedByDefault_AndDownscaledOnRequest()
    {
        // 3000 x 2000 rounds to 3008 x 1984 = 5.97 Mpx > 4096 * 1024 = 4.19 Mpx.
        var ex = Assert.Throws<NotSupportedException>(() => QwenVlImagePreprocessor.PlanSize(3000, 2000));
        Assert.Contains("4096", ex.Message, StringComparison.Ordinal);
        var (w, h) = QwenVlImagePreprocessor.PlanSize(3000, 2000, ImageOverLimit.Downscale);
        Assert.Equal((2496, 1664), (w, h));   // beta = sqrt(6e6 / 4194304); floor(3000/beta/32) = 78, floor(2000/beta/32) = 52
        Assert.Equal(78 * 52, QwenVlImagePreprocessor.CountTokens(3000, 2000, ImageOverLimit.Downscale));
        Assert.True(QwenVlImagePreprocessor.CountTokens(3000, 2000, ImageOverLimit.Downscale) <= QwenVlImagePreprocessor.MaxTokens);
    }

    [Fact]
    public void ExtremeAspectRatio_IsRefusedUnderBothPolicies()
    {
        Assert.Throws<NotSupportedException>(() => QwenVlImagePreprocessor.PlanSize(200_000, 1));
        Assert.Throws<NotSupportedException>(() => QwenVlImagePreprocessor.PlanSize(200_000, 1, ImageOverLimit.Downscale));
    }

    [Fact]
    public void Normalize_IsHalfMeanStd_AfterAnExactSizeNoResize()
    {
        var rgb = new byte[64 * 64 * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)(i % 3 == 0 ? 0 : i % 3 == 1 ? 255 : 128);
        var img = new DecodedImage(64, 64, rgb);
        var dest = new float[96 * 96 * 3];
        // 64x64 is below the minimum: planned 96x96, so the image is resized (bicubic) and the corners of a flat-per-channel image stay flat.
        var (w, h) = QwenVlImagePreprocessor.Normalize(img, dest);
        Assert.Equal((96, 96), (w, h));
        Assert.Equal(-1.0f, dest[0], 1e-6f);
        Assert.Equal(1.0f, dest[1], 1e-6f);
        Assert.Equal((128 - 127.5f) / 127.5f, dest[2], 1e-6f);
        // BGR swap exchanges the first and third channel
        var swapped = new float[96 * 96 * 3];
        QwenVlImagePreprocessor.Normalize(img, swapped, swapRgb: true);
        Assert.Equal(dest[2], swapped[0], 1e-6f);
        Assert.Equal(dest[0], swapped[2], 1e-6f);
    }

    [Fact]
    public void ImagePlaceholderText_IsPerArchitecture()
    {
        Assert.Equal("<|image_pad|>", VisionSupport.ImagePlaceholderText(Architecture.Qwen3HybridDense));
        Assert.Equal(VisionSupport.Inkling2ImageToken, VisionSupport.ImagePlaceholderText(Architecture.Inkling2));
    }

    [Fact]
    public void FindMmproj_AcceptsTheBonsaiNaming_AndPrefersTheModelsOwnProjector()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-mmproj-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string model = Path.Combine(dir, "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf");
            File.WriteAllBytes(model, []);
            Assert.Null(VisionSupport.FindMmproj(model));
            string bonsai = Path.Combine(dir, "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf");
            File.WriteAllBytes(bonsai, []);
            Assert.Equal(bonsai, VisionSupport.FindMmproj(model));
            string plain = Path.Combine(dir, "mmproj-other.gguf");
            File.WriteAllBytes(plain, []);
            Assert.Equal(bonsai, VisionSupport.FindMmproj(model));   // the model's own projector beats the generic llama.cpp name
        }
        finally { Directory.Delete(dir, recursive: true); }
    }

    [Fact]
    public void FindMmproj_SiblingModelsOfDifferentSizes_NeverGetEachOthersProjector()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-mmproj-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string m27 = Path.Combine(dir, "Foo-27B-Q4_K_M.gguf"), m9 = Path.Combine(dir, "Foo-9B-Q4_K_M.gguf");
            string p27 = Path.Combine(dir, "Foo-27B-mmproj-F16.gguf"), p9 = Path.Combine(dir, "Foo-9B-mmproj-F16.gguf");
            foreach (var f in new[] { m27, m9, p27, p9 }) File.WriteAllBytes(f, []);
            Assert.Equal(p27, VisionSupport.FindMmproj(m27));   // a 12-character common prefix would have matched both (and sorted "9B" first)
            Assert.Equal(p9, VisionSupport.FindMmproj(m9));
            Assert.True(VisionSupport.MmprojRank(p27, m27) < VisionSupport.MmprojRank(p9, m27));
            // a model with no projector of its own and no generic one still gets a last-resort file (the encoder width is checked before it is used)
            string m4 = Path.Combine(dir, "Foo-4B-Q4_K_M.gguf");
            File.WriteAllBytes(m4, []);
            Assert.NotNull(VisionSupport.FindMmproj(m4));
        }
        finally { Directory.Delete(dir, recursive: true); }
    }

    [Fact]
    public void FindMmproj_InAFlatFolder_PrefersTheProjectorOfThisModel()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-mmproj-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string bonsai = Path.Combine(dir, "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf");
            string other = Path.Combine(dir, "Some-Other-Model-9B-Q4_K_M.gguf");
            foreach (var f in new[] { bonsai, other }) File.WriteAllBytes(f, []);
            // sorted order would hand "Another..." / "mmproj-..." first: the model's own projector must win over both
            string otherProj = Path.Combine(dir, "Another-Model-mmproj-F16.gguf");
            string generic = Path.Combine(dir, "mmproj-generic.gguf");
            string own = Path.Combine(dir, "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf");
            foreach (var f in new[] { otherProj, generic, own }) File.WriteAllBytes(f, []);
            Assert.Equal(own, VisionSupport.FindMmproj(bonsai));
            File.Delete(own);
            Assert.Equal(generic, VisionSupport.FindMmproj(bonsai));   // no projector of its own: the llama.cpp-convention file, not another model's name
            Assert.Equal(generic, VisionSupport.FindMmproj(other));
        }
        finally { Directory.Delete(dir, recursive: true); }
    }
}
