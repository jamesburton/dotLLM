using DotLLM.Core.Vision;
using DotLLM.Models.Vision;
using DotLLM.Server;
using Xunit;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>
/// Context-limit checks of an image request through <see cref="ImageInput"/> with the Qwen3-VL token counts (issue #2073): the counts are the encoder's
/// (<see cref="QwenVlImagePreprocessor"/>), the budget arithmetic is the server's. Expected counts are the llama.cpp oracle's (9 / 35 / 300 tokens).
/// </summary>
public sealed class QwenVlServerBudgetTests
{
    private sealed class CountingEncoder(ImageOverLimit policy) : IImageEncoder
    {
        public int EmbeddingDimension => 5120;
        public int CountTokens(int width, int height) => QwenVlImagePreprocessor.CountTokens(width, height, policy);
        public ImageEmbeddings Encode(DecodedImage image, CancellationToken cancellationToken = default) => throw new NotSupportedException();
        public void Dispose() { }
    }

    private static DecodedImage Img(int w, int h) => new(w, h, new byte[w * h * 3]);

    [Fact]
    public void TinyImage_IsEnlargedTo9Tokens_AndCountsEightExtraPositions()
    {
        // 80 x 80 is under the 8-token minimum: the reference enlarges it, so it costs 9 tokens (8 beyond its one placeholder), not 1.
        Assert.Equal(8, ImageInput.CheckTokenBudget(new CountingEncoder(ImageOverLimit.Refuse), [Img(80, 80)], extraTokenBudget: 8));
    }

    [Fact]
    public void BudgetIsExact_OneTooFewIsAContextLengthRefusal()
    {
        var enc = new CountingEncoder(ImageOverLimit.Refuse);
        Assert.Equal(299, ImageInput.CheckTokenBudget(enc, [Img(640, 488)], 299));
        var ex = Assert.Throws<ImageInputException>(() => ImageInput.CheckTokenBudget(enc, [Img(640, 488)], 298));
        Assert.Equal("context_length_exceeded", ex.Code);
        // several images add up: 299 + 34 + 8
        Assert.Equal(341, ImageInput.CheckTokenBudget(enc, [Img(640, 488), Img(224, 168), Img(80, 80)], 341));
        Assert.Throws<ImageInputException>(() => ImageInput.CheckTokenBudget(enc, [Img(640, 488), Img(224, 168), Img(80, 80)], 340));
    }

    [Fact]
    public void OverLimitImage_IsAnUnusableImageUnderRefuse_AndFitsUnderDownscale()
    {
        var refuse = Assert.Throws<ImageInputException>(() => ImageInput.CheckTokenBudget(new CountingEncoder(ImageOverLimit.Refuse), [Img(3000, 2000)], int.MaxValue / 2));
        Assert.StartsWith("Unusable image", refuse.Message, StringComparison.Ordinal);
        Assert.NotEqual("context_length_exceeded", refuse.Code);
        // downscaled to 78 x 52 = 4056 tokens (4055 extra)
        Assert.Equal(4055, ImageInput.CheckTokenBudget(new CountingEncoder(ImageOverLimit.Downscale), [Img(3000, 2000)], 4055));
        Assert.Throws<ImageInputException>(() => ImageInput.CheckTokenBudget(new CountingEncoder(ImageOverLimit.Downscale), [Img(3000, 2000)], 4054));
    }

    /// <summary>
    /// The admission check of an image the encoder refuses (over 4096 tokens under the refuse policy) raises <see cref="ImageInputException"/> with the OpenAI code
    /// <c>invalid_image</c> (the code <c>ChatCompletionEndpoint</c> writes into its 400 body; this test stops at the exception and does NOT exercise the HTTP path): landscape,
    /// portrait and a thin extreme-aspect image, none of them mistaken for a context overflow.
    /// </summary>
    [Theory]
    [InlineData(3000, 2000)]    // landscape, 5828 tokens
    [InlineData(2000, 3000)]    // portrait
    [InlineData(200_000, 1)]    // extreme aspect: refused under every policy
    public void OverLimitImage_RaisesInvalidImage_NotContextLengthExceeded(int w, int h)
    {
        var ex = Assert.Throws<ImageInputException>(() => ImageInput.CheckTokenBudget(new CountingEncoder(ImageOverLimit.Refuse), [Img(w, h)], int.MaxValue / 2));
        Assert.Equal("invalid_image", ex.Code);
        Assert.StartsWith("Unusable image", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void LargeAndPortraitImages_WithinTheLimit_AreAdmitted()
    {
        var enc = new CountingEncoder(ImageOverLimit.Refuse);
        Assert.Equal(1199, ImageInput.CheckTokenBudget(enc, [Img(1280, 960)], 1199));   // 40 x 30 merged tokens
        Assert.Equal(299, ImageInput.CheckTokenBudget(enc, [Img(488, 640)], 299));       // 15 x 20, portrait
    }

    [Fact]
    public void WithImages_ClampsMaxTokensToTheRoomLeftAfterTheWidening()
    {
        using var emb = new ImageEmbeddings(20, 15, 8, "x");   // 300 tokens
        var options = new DotLLM.Core.Configuration.InferenceOptions { MaxTokens = 100_000 };
        // context 1000, prompt of 50 tokens (one placeholder among them): 1000 - 50 - 299 = 651 left
        var o = ImageInput.WithImages(options, [emb], placeholderTokenId: 248056, contextLength: 1000, promptTokenCount: 50);
        Assert.Equal(651, o.MaxTokens);
        Assert.Equal(248056, o.ImagePlaceholderTokenId);
    }
}
