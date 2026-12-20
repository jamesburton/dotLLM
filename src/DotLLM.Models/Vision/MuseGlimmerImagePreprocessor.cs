using DotLLM.Core.Vision;

namespace DotLLM.Models.Vision;

/// <summary>
/// Image preprocessing of Muse Glimmer 1.5 (llama.cpp 79513e8 <c>mtmd_image_preprocessor_muse_glimmer</c> / transformers <c>get_aspect_ratio_preserving_size</c>;
/// docs/MUSE_GLIMMER_VISION.md). The image is stretched (no padding, no crop) to an aspect-ratio-preserving grid of 28-px cells with the Pillow Lanczos
/// filter, then normalised as <c>(u8 / 255 - 0.5) / 0.5</c>.
/// </summary>
public static class MuseGlimmerImagePreprocessor
{
    /// <summary>Patch size of the vision tower in pixels.</summary>
    public const int PatchSize = 14;

    /// <summary>Spatial merge (pixel-shuffle) factor.</summary>
    public const int Merge = 2;

    /// <summary>One merged token covers <c>PatchSize * Merge</c> pixels per side.</summary>
    public const int Cell = PatchSize * Merge;

    /// <summary>
    /// llama.cpp's default cap on merged image tokens (<c>set_default_max_tokens(32 * 32)</c>). The HF processor allows 4096 (<see cref="HfMaxTokens"/>).
    /// Overridable with <c>DOTLLM_GLIMMER_IMAGE_MAX_TOKENS</c> or the encoder's <c>maxTokens</c> argument.
    /// </summary>
    public const int DefaultMaxTokens = 1024;

    /// <summary>The transformers processor's <c>max_image_tokens</c>.</summary>
    public const int HfMaxTokens = 4096;

    /// <summary>Environment variable that overrides <see cref="DefaultMaxTokens"/>.</summary>
    public const string MaxTokensEnvVar = "DOTLLM_GLIMMER_IMAGE_MAX_TOKENS";

    /// <summary>Reads <see cref="MaxTokensEnvVar"/>; unset means <see cref="DefaultMaxTokens"/>, a malformed value is an error.</summary>
    public static int MaxTokensFromEnvironment(Func<string, string?>? env = null)
    {
        string? text = (env ?? Environment.GetEnvironmentVariable)(MaxTokensEnvVar);
        if (string.IsNullOrWhiteSpace(text)) return DefaultMaxTokens;
        if (!int.TryParse(text.Trim(), out int n) || n < 1 || n > HfMaxTokens * 4)
            throw new ArgumentException($"{MaxTokensEnvVar} must be an integer in [1, {HfMaxTokens * 4}], got '{text}'.");
        return n;
    }

    /// <summary>The patch-aligned target size (pixels) for a <paramref name="width"/> x <paramref name="height"/> image under <paramref name="maxTokens"/>.</summary>
    public static (int Width, int Height) GridSize(int width, int height, int maxTokens)
    {
        double iNph = (double)height / Cell, iNpw = (double)width / Cell;
        double ratio = iNph > 0.0 ? iNpw / iNph : 1.0;
        if (iNph * iNpw > maxTokens)
        {
            iNph = Math.Sqrt(maxTokens / ratio);
            iNpw = iNph * ratio;
        }
        int[] hs = { (int)Math.Floor(iNph), (int)Math.Ceiling(iNph) };
        int[] ws = { (int)Math.Floor(iNpw), (int)Math.Ceiling(iNpw) };
        double targetAr = (double)height / width;
        int bestH = -1, bestW = -1;
        double bestD = 0.0;
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++)
            {
                int nph = hs[a], npw = ws[b];
                if (nph < 1 || npw < 1 || (long)nph * npw > maxTokens) continue;
                double d = Math.Abs((double)nph / npw - targetAr);
                int n = nph * npw, bestN = bestH * bestW;
                if (bestH < 0 || d < bestD || (d == bestD && n > bestN)) { bestH = nph; bestW = npw; bestD = d; }
            }
        if (bestH < 0)
        {
            bestH = Math.Max(1, (int)Math.Round(iNph, MidpointRounding.AwayFromZero));
            bestW = Math.Max(1, (int)Math.Round(iNpw, MidpointRounding.AwayFromZero));
        }
        return (bestW * Cell, bestH * Cell);
    }

    /// <summary>Merged tokens the image occupies in the prompt.</summary>
    public static int CountTokens(int width, int height, int maxTokens)
    {
        var (w, h) = GridSize(width, height, maxTokens);
        return w / Cell * (h / Cell);
    }

    /// <summary>The 8-bit image stretched to its target grid (Lanczos); no copy when it already has the size.</summary>
    public static (byte[] Pixels, int Width, int Height) Resize(DecodedImage image, int maxTokens, bool bicubicMutant = false)
    {
        var (w, h) = GridSize(image.Width, image.Height, maxTokens);
        if (w > ImageResampler.MaxTarget || h > ImageResampler.MaxTarget) throw new NotSupportedException($"image {image.Width}x{image.Height} plans an unreasonable target {w}x{h}");
        byte[] px = w == image.Width && h == image.Height ? image.Rgb
            : bicubicMutant ? ImageResampler.ResizeBicubic(image.Rgb, image.Width, image.Height, w, h)
            : ImageResampler.ResizeLanczos(image.Rgb, image.Width, image.Height, w, h);
        return (px, w, h);
    }

    /// <summary>
    /// Writes the normalised image as interleaved float RGB (<c>HWC</c>, llama.cpp <c>mtmd_image_f32</c> / the <c>inp_raw</c> tensor) into <paramref name="dest"/>
    /// (<c>W * H * 3</c> floats). Returns the size.
    /// </summary>
    public static (int Width, int Height) Normalize(DecodedImage image, int maxTokens, Span<float> dest, bool swapRgb = false, bool bicubicMutant = false)
    {
        var (px, w, h) = Resize(image, maxTokens, bicubicMutant);
        if (dest.Length < (long)w * h * 3) throw new ArgumentException("dest too small", nameof(dest));
        for (int i = 0; i < w * h * 3; i++) dest[i] = (px[i] / 255.0f - 0.5f) / 0.5f;
        if (swapRgb)
            for (int i = 0; i < w * h; i++) (dest[i * 3], dest[i * 3 + 2]) = (dest[i * 3 + 2], dest[i * 3]);
        return (w, h);
    }
}
