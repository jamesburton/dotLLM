using DotLLM.Core.Tensors;

namespace DotLLM.Core.Vision;

/// <summary>
/// Turns an image into rows of text-model embeddings (a vision tower plus its projector). Backend-pluggable: the CPU implementation is
/// <c>Inkling2VisionEncoder</c>; a Vulkan one produces the same <see cref="ImageEmbeddings"/> (a device-side encoder can copy its output into
/// the host F16 buffer, or a later device-resident variant can extend this interface).
/// </summary>
public interface IImageEncoder : IDisposable
{
    /// <summary>The text model hidden size the embeddings are projected to.</summary>
    int EmbeddingDimension { get; }

    /// <summary>
    /// Number of prompt tokens (embedding rows) the image will occupy after preprocessing (resize/pad to the patch grid), without encoding it.
    /// The caller needs this to expand the chat template's single image placeholder into the right number of positions.
    /// </summary>
    int CountTokens(int width, int height);

    /// <summary>Preprocesses and encodes <paramref name="image"/>. The result is owned by the caller.</summary>
    ImageEmbeddings Encode(DecodedImage image, CancellationToken cancellationToken = default);

    /// <summary>
    /// True when <see cref="Encode(DecodedImage, DotLLM.Core.Lora.ILoraAdapter?, CancellationToken)"/> applies vision-tower / projector LoRA factors on this
    /// encoder (issue #2170). Callers that hold an adapter with vision sites route the encode to an encoder that does (the CPU tower) instead of refusing.
    /// </summary>
    bool SupportsVisionLora => false;

    /// <summary>
    /// Encodes under a runtime LoRA adapter: the factors of <see cref="DotLLM.Core.Lora.ILoraAdapter.GetVisionWeights"/> are added after each adapted linear of
    /// the tower and projector (never merged), and the result is stamped with <see cref="ImageEmbeddings.VisionAdapterIdentity"/>. An adapter without vision
    /// sites is the base encode. The default refuses an adapter that has vision sites, so an encoder that did not wire them never answers from the base tower.
    /// </summary>
    ImageEmbeddings Encode(DecodedImage image, DotLLM.Core.Lora.ILoraAdapter? adapter, CancellationToken cancellationToken = default)
    {
        if (!DotLLM.Core.Lora.VisionLoraSites.HasVision(adapter)) return Encode(image, cancellationToken);
        throw new DotLLM.Core.Lora.LoraNotSupportedException($"{GetType().Name} does not apply vision-tower / projector LoRA; encode with the CPU tower.");
    }
}

/// <summary>An image occupying <see cref="Embeddings"/>.Tokens consecutive prompt positions starting at <see cref="Start"/>.</summary>
/// <param name="Start">Absolute position (in the sequence) of the first image row.</param>
/// <param name="Embeddings">The encoded image; the model reads it during the forward call only.</param>
public readonly record struct ImageSpan(int Start, ImageEmbeddings Embeddings)
{
    /// <summary>One past the last position the image covers.</summary>
    public int End => Start + Embeddings.Tokens;
}

/// <summary>
/// A model whose prompt can carry image embeddings in place of token embeddings. The token ids at the covered positions are ignored (they hold
/// the template placeholder); everything else is an ordinary forward.
/// </summary>
public interface IImageInputModel
{
    /// <summary>
    /// Admission check run BEFORE any image is decoded or encoded (server, CLI, engine): throws <see cref="NotSupportedException"/> when this model instance cannot run an
    /// image prefill in its current configuration, so the refusal does not come mid-prefill after the encode (issue #2073: the Vulkan model refuses M-RoPE with YaRN).
    /// The default accepts.
    /// </summary>
    void EnsureImagesSupported() { }

    /// <summary>
    /// Whether <see cref="ForwardWithImages(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IReadOnlyList{ImageSpan}, DotLLM.Core.Attention.IKvCache?, bool, DotLLM.Core.Lora.ILoraAdapter?)"/>
    /// applies a LoRA adapter on this model instance (issue #2097). Callers (engine, server, CLI) check it BEFORE the image encode so an unsupported combination is
    /// refused up front. The default is false.
    /// </summary>
    bool SupportsImageLora => false;

    /// <summary>
    /// Forward over <paramref name="tokenIds"/> at <paramref name="positions"/>; for every position covered by an entry of
    /// <paramref name="images"/> the corresponding embedding row is used instead of the token embedding.
    /// </summary>
    /// <param name="tokenIds">Token ids of this chunk (the ids at image positions are ignored).</param>
    /// <param name="positions">Absolute sequence positions of <paramref name="tokenIds"/>.</param>
    /// <param name="deviceId">Device id (-1 = host).</param>
    /// <param name="images">Image spans in absolute sequence positions (the same list for every chunk of a chunked prefill).</param>
    /// <param name="kvCache">
    /// The KV cache (or external KV handle) the engine allocated for this request, the same object it passes to <c>IModel.Forward</c>. A model that
    /// keeps its own sequence state may ignore it (the CPU and Vulkan Inkling 2 models both do: the Vulkan model's <c>Inkling2KvHandle</c> only reports
    /// the length of the state the model owns); a model that stores K/V through the handle writes the image rows' K/V into it. Added in review of #2035
    /// so the interface is not CPU-only.
    /// This overload has no LoRA adapter or MTP state parameter; use the adapter overload for a LoRA request (a model without it refuses, never ignores).
    /// </param>
    /// <param name="lastTokenLogitsOnly">Return only the last row's logits.</param>
    ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images,
        DotLLM.Core.Attention.IKvCache? kvCache, bool lastTokenLogitsOnly);

    /// <summary>
    /// <see cref="ForwardWithImages(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IReadOnlyList{ImageSpan}, DotLLM.Core.Attention.IKvCache?, bool)"/> with a runtime LoRA
    /// <paramref name="adapter"/> (issue #2097). The adapter applies to EVERY row of the text graph (image-embedding rows and text rows alike); its vision-tower sites are
    /// applied by the image encoder instead (<see cref="IImageEncoder.Encode(DecodedImage, DotLLM.Core.Lora.ILoraAdapter?, CancellationToken)"/>, #2170). The default accepts only a null adapter and throws <see cref="NotSupportedException"/> otherwise, so a model that has not wired adapters refuses
    /// instead of silently answering from the base model.
    /// </summary>
    ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images,
        DotLLM.Core.Attention.IKvCache? kvCache, bool lastTokenLogitsOnly, DotLLM.Core.Lora.ILoraAdapter? adapter)
        => adapter is null
            ? ForwardWithImages(tokenIds, positions, deviceId, images, kvCache, lastTokenLogitsOnly)
            : throw new NotSupportedException($"{GetType().Name} does not apply a LoRA adapter on image prompts.");
}

/// <summary>
/// A model that can build the image encoder for its own device: the Vulkan Inkling 2 model returns the Vulkan ViT (<c>VulkanInkling2VisionEncoder</c>) so the vision tower runs on the
/// GPU the text model runs on. Callers (CLI, server) prefer it over the CPU encoder; <c>DOTLLM_VISION_DEVICE=cpu</c> forces the CPU encoder (issue #2062).
/// </summary>
public interface IImageEncoderProvider
{
    /// <summary>Builds the encoder for <paramref name="mmprojPath"/> on the model's device. The caller owns (disposes) it.</summary>
    /// <param name="mmprojPath">The projector GGUF.</param>
    /// <param name="overLimit">What happens to an image over the token limit.</param>
    IImageEncoder CreateImageEncoder(string mmprojPath, ImageOverLimit overLimit);
}
