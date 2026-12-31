using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Vision;
using DotLLM.Models.Gguf;

namespace DotLLM.Models.Vision;

/// <summary>Resolution of the vision projector (<c>mmproj</c>) that belongs to a model, and construction of its <see cref="IImageEncoder"/>.</summary>
public static class VisionSupport
{
    /// <summary>The chat template's single image placeholder token of Inkling 2 (<c>processor_config.json</c> <c>image_token</c>).</summary>
    public const string Inkling2ImageToken = "<|unused_200054|>";

    /// <summary>The Qwen3-VL image placeholder (<c>&lt;|image_pad|&gt;</c>) the Qwen3.5+ chat template renders between <c>&lt;|vision_start|&gt;</c> and <c>&lt;|vision_end|&gt;</c> (issue #2073).</summary>
    public const string QwenVlImageToken = "<|image_pad|>";

    /// <summary>The token text the chat template of <paramref name="architecture"/> renders once per image, which the engine widens to the image's token count.</summary>
    public static string ImagePlaceholderText(DotLLM.Core.Configuration.Architecture architecture)
        => architecture switch
        {
            DotLLM.Core.Configuration.Architecture.Qwen3HybridDense => QwenVlImageToken,
            DotLLM.Core.Configuration.Architecture.MuseGlimmer => MuseGlimmerImageToken,
            _ => Inkling2ImageToken,
        };

    /// <summary>The Muse Glimmer image placeholder rendered once per image by its chat template; the engine wraps its expansion in <c>&lt;|image_start|&gt;</c> / <c>&lt;|image_end|&gt;</c>.</summary>
    public const string MuseGlimmerImageToken = "<|patch|>";

    /// <summary>Start / end marker texts of an image's token run (Muse Glimmer), or null when the architecture has none beyond the placeholder.</summary>
    public static (string Start, string End)? ImageBoundaryTexts(DotLLM.Core.Configuration.Architecture architecture)
        => architecture == DotLLM.Core.Configuration.Architecture.MuseGlimmer ? ("<|image_start|>", "<|image_end|>") : null;

    /// <summary>
    /// The mmproj GGUF next to <paramref name="modelPath"/> (the layout of a Hugging Face GGUF repo snapshot and of a local folder): the first
    /// <c>mmproj*.gguf</c> in the same directory, or null.
    /// </summary>
    public static string? FindMmproj(string modelPath)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(modelPath));
        if (dir is null || !Directory.Exists(dir)) return null;
        return Directory.EnumerateFiles(dir, "*mmproj*.gguf")
            .OrderBy(p => MmprojRank(p, modelPath))
            .ThenBy(p => p, StringComparer.OrdinalIgnoreCase).FirstOrDefault();
    }

    /// <summary>
    /// Preference among the <c>*mmproj*.gguf</c> files of one directory (lower is better). A projector is <b>named after the model</b> when the part of its file name before
    /// <c>mmproj</c>, trimmed of <c>-_.</c>, is a non-empty prefix of the model's file name (<c>Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf</c> beside
    /// <c>Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf</c>; <c>Foo-9B-mmproj</c> is NOT a projector of <c>Foo-27B-Q4.gguf</c>): those first, longest name first; then the llama.cpp
    /// convention <c>mmproj*.gguf</c> (no model name); then any other file, which is only a last resort (the encoder's width is checked against the model before it is used).
    /// </summary>
    internal static int MmprojRank(string candidate, string modelPath)
    {
        string c = Path.GetFileName(candidate), m = Path.GetFileName(modelPath);
        int at = c.IndexOf("mmproj", StringComparison.OrdinalIgnoreCase);
        string name = at > 0 ? c[..at].Trim('-', '_', '.') : "";
        if (name.Length > 0 && m.StartsWith(name, StringComparison.OrdinalIgnoreCase)) return -name.Length;
        return at == 0 ? 0 : 1;
    }

    /// <summary>Environment variable that forces the CPU vision encoder even when the model can build a device encoder (<c>cpu</c>).</summary>
    public const string DeviceEnvVar = "DOTLLM_VISION_DEVICE";

    /// <summary>
    /// The encoder for <paramref name="model"/>: the model's own device encoder when it provides one (<see cref="IImageEncoderProvider"/>: the Vulkan Inkling 2 model's Vulkan ViT, issue #2062),
    /// unless <c>DOTLLM_VISION_DEVICE=cpu</c>; otherwise the CPU encoder (<see cref="LoadEncoder"/>).
    /// </summary>
    public static IImageEncoder LoadEncoderFor(object? model, string mmprojPath, ThreadingConfig threading, ImageOverLimit overLimit = ImageOverLimit.Refuse)
    {
        bool cpu = ForceCpuFromEnvironment();
        if (!cpu && model is IImageEncoderProvider provider)
        {
            // A device encoder covers a narrower contract than the CPU one (the Vulkan ViT reads Q8_0 matrices only and needs subgroup arithmetic / 16-bit storage);
            // an mmproj or device it declines still gets the CPU encoder, as before the device encoder existed, rather than losing image input.
            try { return provider.CreateImageEncoder(mmprojPath, overLimit); }
            catch (NotSupportedException ex) { Console.Error.WriteLine($"[vision] device encoder declined ({ex.Message}); using the CPU encoder."); }
        }
        return LoadEncoder(mmprojPath, threading, overLimit);
    }

    /// <summary>
    /// <see cref="LoadEncoderFor"/> plus the compatibility check: the projector must produce rows as wide as the text model's hidden size, else a projector of another model
    /// (a flat folder, an explicit wrong <c>--mmproj</c>) would only fail later inside the forward pass.
    /// </summary>
    /// <exception cref="NotSupportedException">The projector's output width differs from the model's hidden size.</exception>
    public static IImageEncoder LoadEncoderForChecked(IModel model, string mmprojPath, ThreadingConfig threading, ImageOverLimit overLimit = ImageOverLimit.Refuse)
    {
        var encoder = LoadEncoderFor(model, mmprojPath, threading, overLimit);
        if (encoder.EmbeddingDimension != model.Config.HiddenSize)
        {
            int got = encoder.EmbeddingDimension;
            encoder.Dispose();
            throw new NotSupportedException($"the vision projector '{Path.GetFileName(mmprojPath)}' produces {got}-wide image embeddings but this model's hidden size is {model.Config.HiddenSize}: " +
                "it belongs to a different model (pass the right one with --mmproj / DOTLLM_MMPROJ).");
        }
        return encoder;
    }

    /// <summary>
    /// Reads <see cref="DeviceEnvVar"/>: <c>cpu</c> forces the CPU encoder; unset, empty, <c>auto</c>, <c>gpu</c> or <c>device</c> use the model's own device encoder when it has one.
    /// Anything else is an error (a typo must not silently run the other encoder, as for <c>DOTLLM_VISION_EMBD_PRECISION</c>).
    /// </summary>
    /// <exception cref="ArgumentException">An unrecognised value.</exception>
    public static bool ForceCpuFromEnvironment(Func<string, string?>? env = null)
    {
        string? text = (env ?? Environment.GetEnvironmentVariable)(DeviceEnvVar)?.Trim();
        if (string.IsNullOrEmpty(text)) return false;
        return text.ToLowerInvariant() switch
        {
            "cpu" => true,
            "auto" or "gpu" or "device" => false,
            _ => throw new ArgumentException($"{DeviceEnvVar} must be cpu, auto, gpu or device, got '{text}'."),
        };
    }

    /// <summary>Opens <paramref name="mmprojPath"/> and builds the CPU encoder its projector type needs.</summary>
    /// <exception cref="NotSupportedException">The projector type has no encoder yet.</exception>
    /// <param name="mmprojPath">The projector GGUF.</param>
    /// <param name="threading">Thread configuration.</param>
    /// <param name="overLimit">What happens to an image over the token limit (default: refuse).</param>
    /// <param name="embedPrecision">Storage format of the patch / position embeddings; null reads <c>DOTLLM_VISION_EMBD_PRECISION</c> (default BF16, <see cref="Inkling2VisionEncoder.DefaultEmbedPrecision"/>).</param>
    public static IImageEncoder LoadEncoder(string mmprojPath, ThreadingConfig threading,
        ImageOverLimit overLimit = ImageOverLimit.Refuse, VisionEmbedPrecision? embedPrecision = null)
    {
        var gguf = GgufFile.Open(mmprojPath);
        try
        {
            string projector = gguf.Metadata.GetStringOrDefault("clip.vision.projector_type");
            if (projector.Length == 0) projector = gguf.Metadata.GetStringOrDefault("clip.projector_type");
            if (projector == "inkling2v") return Inkling2VisionEncoder.Load(gguf, threading, ownsGguf: true, overLimit, embedPrecision);
            if (projector == "qwen3vl_merger") return QwenVlVisionEncoder.Load(gguf, threading, ownsGguf: true, overLimit, embedPrecision);
            if (projector == "muse-glimmer-1.5") return MuseGlimmerVisionEncoder.Load(gguf, threading, ownsGguf: true);
            throw new NotSupportedException($"mmproj projector type '{projector}' is not supported (supported: inkling2v, qwen3vl_merger, muse-glimmer-1.5).");
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }
}

/// <summary>
/// The loud side of the vision-LoRA CPU substitution (#2170): when an adapter has vision-tower / projector sites and the model's own (device) encoder cannot apply them,
/// the encode runs on the CPU tower. That is a different device than the text model's, so it is never silent: one warning per request naming the encoders and the cost,
/// and a process-wide counter the load summary and tests read.
/// </summary>
public static class VisionLoraFallback
{
    private static long s_count;

    /// <summary>Number of requests that were encoded by the CPU tower because the device encoder had no adapter hooks.</summary>
    public static long Count => Interlocked.Read(ref s_count);

    /// <summary>One-line description of the fallback and its cost (also the text of the warning).</summary>
    public static string Describe(string deviceEncoder, string? adapterName)
        => $"[vision] LoRA adapter '{adapterName}' has vision-tower / projector sites and {deviceEncoder} cannot apply them: this request's images are encoded by the CPU vision tower " +
           "(host F32 activations, several times slower than the device ViT and it competes with the CPU for threads); the text model still runs on its device.";

    private static long s_textOnly;

    /// <summary>Number of text-only requests that carried a vision-only adapter and so ran on the base model (#2187 review).</summary>
    public static long TextOnlyCount => Interlocked.Read(ref s_textOnly);

    /// <summary>The text of the warning for a request without images under a vision-only adapter.</summary>
    public static string DescribeTextOnly(string? adapterName)
        => $"[vision] LoRA adapter '{adapterName}' is vision-only (vision-tower / projector sites, no text sites) and this request carries no image: nothing is applied and the answer is the base model's.";

    /// <summary>Warns once per such request (stderr, like <see cref="Warn"/>) and counts it. Applying nothing is correct; saying nothing is not.</summary>
    public static void WarnTextOnly(string? adapterName, TextWriter? sink = null)
    {
        Interlocked.Increment(ref s_textOnly);
        (sink ?? Console.Error).WriteLine("warning: " + DescribeTextOnly(adapterName));
    }

    /// <summary>Warns once for a request (stderr) and counts it.</summary>
    public static void Warn(string deviceEncoder, string? adapterName, TextWriter? sink = null)
    {
        Interlocked.Increment(ref s_count);
        (sink ?? Console.Error).WriteLine("warning: " + Describe(deviceEncoder, adapterName));
    }
}
