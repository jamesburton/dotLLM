using System.Buffers;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Image input on the dense Vulkan host, Muse Glimmer 1.5 only (issue #2447), mirroring the CPU host (<c>TransformerModel.Vision.cs</c>): the pre-norm projector rows of the
/// image encoder REPLACE the token rows (after the embedding gather and the <c>embed_tokens</c> LoRA delta, so neither touches them) and then take the same weight-less
/// embedding RMS norm as token rows. Positions are plain 1-D and attention is causal, so KV, the sliding-window ring and every later forward are those of text rows.
/// </summary>
/// <remarks>
/// The class hosts every dense architecture, so interface membership says nothing about an instance: <see cref="EnsureImagesSupported"/> is the capability, and
/// <see cref="LoraAdmission"/> asks it before accepting a vision-only adapter.
/// </remarks>
public sealed partial class VulkanTransformerModel : IImageInputModel, IImageEncoderProvider
{
    /// <summary>
    /// Builds the Vulkan Muse Glimmer tower (<see cref="VulkanMuseGlimmerVisionEncoder"/>) on this model's device. Another architecture, another projector, or a device its kernels do not fit
    /// throws <see cref="NotSupportedException"/>, and <c>VisionSupport.LoadEncoderFor</c> then logs the reason and uses the CPU encoder.
    /// </summary>
    public IImageEncoder CreateImageEncoder(string mmprojPath, ImageOverLimit overLimit)
    {
        EnsureImagesSupported();
        return VulkanMuseGlimmerVisionEncoder.Load(_device, mmprojPath, _visionSpvDir!);   // images are always resized to the token cap, as on the CPU: there is no over-limit case
    }

    private string? _visionSpvDir;                   // set with _imgInject

    /// <summary>Test seam: deliberately wrong injections (CLAUDE.md "Prove the Test Can Fail").</summary>
    internal enum ImageInjectMutant
    {
        /// <summary>The correct implementation.</summary>
        None,
        /// <summary>The placeholder token rows stay.</summary>
        NoInject,
        /// <summary>Image rows are written after the embedding RMS norm, so they skip it.</summary>
        AfterNorm,
        /// <summary>Image rows are written before the embed_tokens LoRA delta, which then lands on them.</summary>
        BeforeEmbedLora,
    }

    /// <summary>Test seam: the deliberate defect to apply (default none).</summary>
    internal ImageInjectMutant ImageMutant { get; set; }

    private IReadOnlyList<ImageSpan>? _imageSpans;   // set for the duration of ForwardWithImages
    private EmbedInjectF16Kernel? _imgInject;        // created at load for Muse Glimmer only
    private VulkanDevice.Buffer? _imgRows, _imgSel;  // host-visible: F16 rows of the current chunk, and one selector word per row
    private uint[] _imgSelHost = [];
    private int[] _imgRowSpan = [], _imgRowIndex = [];
    private bool _imgActive;                         // this forward has image rows to inject

    /// <inheritdoc/>
    public void EnsureImagesSupported()
    {
        if (Config.MuseGlimmer is null)
            throw new NotSupportedException($"The {Config.Architecture} model has no vision support on this host (image input is implemented for Muse Glimmer 1.5 here).");
        if (_headless || _noTokenEmbed || _firstLayer != 0)
            throw new NotSupportedException($"The {Config.Architecture} model has no vision support on a Vulkan pipeline stage.");
        if (_imgInject is null)
            throw new NotSupportedException($"The {Config.Architecture} model has no vision support here: embed_inject_f16_f32.spv is missing.");
    }

    /// <inheritdoc/>
    /// <remarks>True on Muse Glimmer: the adapter applies to every row of the text graph, image rows included (the vision tower is adapted by the encoder, not here).</remarks>
    public bool SupportsImageLora => Config.MuseGlimmer is not null;

    /// <inheritdoc/>
    public ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images,
        IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardWithImages(tokenIds, positions, deviceId, images, kvCache, lastTokenLogitsOnly, adapter: null);

    /// <inheritdoc/>
    /// <remarks>Returns the rows the regular forward returns: the last one, or all of them up to <see cref="MaxAllRowLogitsLength"/>.</remarks>
    public ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images,
        IKvCache? kvCache, bool lastTokenLogitsOnly, ILoraAdapter? adapter)
    {
        EnsureImagesSupported();
        ArgumentNullException.ThrowIfNull(images);
        foreach (var span in images)
            if (span.Embeddings.Dimension != Config.HiddenSize)
                throw new ArgumentException($"image embeddings are {span.Embeddings.Dimension} wide but the model's hidden size is {Config.HiddenSize}.", nameof(images));
        _imageSpans = images;
        try { return Forward(tokenIds, positions, deviceId, kvCache, adapter); }
        finally { _imageSpans = null; }
    }

    /// <summary>
    /// Uploads the F16 rows of the image positions in this forward (as they are: never widened on the host) and the per-row selector. Runs before the command buffer opens, because a
    /// grown buffer invalidates the descriptor caches. Sets <see cref="_imgActive"/>; a chunk without an image position records the unchanged text path.
    /// </summary>
    private void StageImageRows(ReadOnlySpan<int> positions)
    {
        _imgActive = false;
        if (_imageSpans is not { } images || ImageMutant == ImageInjectMutant.NoInject) return;
        int n = positions.Length, hidden = Config.HiddenSize, count = 0;
        if (_imgSelHost.Length < n) { _imgSelHost = new uint[n]; _imgRowSpan = new int[n]; _imgRowIndex = new int[n]; }
        for (int r = 0; r < n; r++)
        {
            _imgSelHost[r] = EmbedInjectF16Kernel.KeepRow;
            int pos = positions[r];
            for (int i = 0; i < images.Count; i++)
            {
                if (pos < images[i].Start || pos >= images[i].End) continue;
                _imgRowSpan[count] = i; _imgRowIndex[count] = pos - images[i].Start;
                _imgSelHost[r] = (uint)count++;
                break;
            }
        }
        if (count == 0) return;

        long rowBytes = (long)hidden * sizeof(ushort), selBytes = Math.Max(16, (long)n * sizeof(uint));
        bool grown = false;
        if (_imgRows is null || _imgRows.Size < count * rowBytes) { _imgRows?.Dispose(); _imgRows = null; _imgRows = _device.Allocate(Math.Max(16, count * rowBytes)); grown = true; }
        if (_imgSel is null || _imgSel.Size < selBytes) { _imgSel?.Dispose(); _imgSel = null; _imgSel = _device.Allocate(selBytes); grown = true; }
        if (grown) InvalidateKernelCaches();

        bool contiguous = true;
        for (int j = 1; j < count && contiguous; j++) contiguous = _imgRowSpan[j] == _imgRowSpan[0] && _imgRowIndex[j] == _imgRowIndex[0] + j;
        if (contiguous)
            _device.Upload(MemoryMarshal.AsBytes(images[_imgRowSpan[0]].Embeddings.Rows.Slice(_imgRowIndex[0] * hidden, count * hidden)), _imgRows);
        else
        {
            int bytes = checked((int)(count * rowBytes));
            byte[] scratch = ArrayPool<byte>.Shared.Rent(bytes);
            try
            {
                for (int j = 0; j < count; j++)
                    MemoryMarshal.AsBytes(images[_imgRowSpan[j]].Embeddings.Rows.Slice(_imgRowIndex[j] * hidden, hidden)).CopyTo(scratch.AsSpan((int)(j * rowBytes)));
                _device.Upload(scratch.AsSpan(0, bytes), _imgRows);
            }
            finally { ArrayPool<byte>.Shared.Return(scratch); }
        }
        _device.Upload(MemoryMarshal.AsBytes(_imgSelHost.AsSpan(0, n)), _imgSel);
        _imgActive = true;
    }

    /// <summary>Records the replacement of this forward's image rows in the hidden stream, fenced on both sides.</summary>
    private void RecordImageInject(nint cmdBuf, int seqLen)
    {
        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        _imgInject!.Record(cmdBuf, _state.HiddenState, _imgRows!, _imgSel!, seqLen, Config.HiddenSize);
        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
    }

    private void DisposeVision()
    {
        _imgInject?.Dispose();
        _imgRows?.Dispose();
        _imgSel?.Dispose();
    }
}
