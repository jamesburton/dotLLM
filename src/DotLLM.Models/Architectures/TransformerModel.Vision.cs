using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Image input on the dense CPU host (Muse Glimmer 1.5, issue #2439). The image embedding rows of <c>MuseGlimmerVisionEncoder</c> (pre-norm projector output) replace the
/// token embedding rows at the positions the spans cover and then take the SAME weight-less embedding RMS norm as token rows (llama.cpp <c>build_inp_embd</c> then
/// <c>build_norm(RMS)</c>; HF <c>perception_emb_norm</c>); embedding LoRA never touches them. Positions, attention (causal, SWA ring on the local layers) and KV handling are
/// those of text rows.
/// </summary>
public sealed unsafe partial class TransformerModel : IImageInputModel
{
    private IReadOnlyList<ImageSpan>? _imageSpans;

    /// <summary>Test seam (deliberately wrong): image rows skip the embedding RMS norm.</summary>
    internal bool ImageRowsBypassEmbeddingNormMutant { get; set; }

    /// <inheritdoc/>
    public void EnsureImagesSupported()
    {
        if (Config.MuseGlimmer is null)
            throw new NotSupportedException($"The {Config.Architecture} model has no vision support on this host (image input is implemented for Muse Glimmer 1.5 here).");
    }

    /// <inheritdoc/>
    /// <remarks>True: the adapter applies on every row of the text graph, image rows included (the vision tower is adapted by the encoder, not here).</remarks>
    public bool SupportsImageLora => Config.MuseGlimmer is not null;

    /// <inheritdoc/>
    public ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images,
        DotLLM.Core.Attention.IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardWithImages(tokenIds, positions, deviceId, images, kvCache, lastTokenLogitsOnly, adapter: null);

    /// <inheritdoc/>
    public ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images,
        DotLLM.Core.Attention.IKvCache? kvCache, bool lastTokenLogitsOnly, ILoraAdapter? adapter)
    {
        EnsureImagesSupported();
        ArgumentNullException.ThrowIfNull(images);
        foreach (var span in images)
            if (span.Embeddings.Dimension != Config.HiddenSize)
                throw new ArgumentException($"image embeddings are {span.Embeddings.Dimension} wide but the model's hidden size is {Config.HiddenSize}.", nameof(images));
        _imageSpans = images;
        try
        {
            return adapter is null
                ? Forward(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly)
                : ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, lastTokenLogitsOnly);
        }
        finally { _imageSpans = null; }
    }

    /// <summary>Overwrites the rows of <paramref name="hidden"/> whose absolute position lies inside an image span, after the token lookup.</summary>
    private void InjectImageRows(float* hidden, int hiddenSize, ReadOnlySpan<int> positions)
    {
        var spans = _imageSpans;
        if (spans is null) return;
        for (int t = 0; t < positions.Length; t++)
        {
            int pos = positions[t];
            foreach (var span in spans)
            {
                if (pos < span.Start || pos >= span.End) continue;
                var dest = new Span<float>(hidden + (long)t * hiddenSize, hiddenSize);
                span.Embeddings.ReadRow(pos - span.Start, dest);
                if (_embeddingRmsNorm && !ImageRowsBypassEmbeddingNormMutant)
                    RmsNorm.ExecuteUnit(dest, Config.NormEpsilon, dest);
                break;
            }
        }
    }
}
