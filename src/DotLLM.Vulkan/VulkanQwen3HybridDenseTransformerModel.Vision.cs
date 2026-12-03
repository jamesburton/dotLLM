using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Image input of the Vulkan Qwen3.5 hybrid (Bonsai 2.5 27B with its Qwen3-VL mmproj, issue #2073), mirroring the CPU model
/// (<c>Qwen3HybridDenseTransformerModel.Vision.cs</c>): image rows replace the token embeddings of their slots (injected after the embedding gather
/// and the inverse Hadamard, so they stay in the primal basis), and the full-attention layers rotate Q/K with the interleaved M-RoPE on the image
/// grid's (t, y, x) positions. The KV cache and the recurrent state stay indexed by slot; text after an image is rotated at <c>slot - delta</c>
/// (the per-KV-cache "rope delta"), which every non-image forward of that sequence (decode, small-row verify, later prefill chunks, the stacked batch
/// forward) applies by uploading the shifted positions into the one positions buffer the plain NeoX kernel already reads.
/// </summary>
/// <remarks>
/// MTP and DFlash (trunk forwards carrying an <see cref="IMtpState"/>) are not supported for a sequence that has an image or a non-zero rope delta:
/// the drafters rotate at slot positions, so they would silently run a wrong rotation. Such a forward throws <see cref="NotSupportedException"/>.
/// </remarks>
public sealed partial class VulkanQwen3HybridDenseTransformerModel : IImageInputModel
{
    /// <summary>Test seam: deliberately wrong behaviour (CLAUDE.md "Prove the Test Can Fail").</summary>
    internal enum VisionMutant
    {
        /// <summary>The correct implementation.</summary>
        None,
        /// <summary>Image rows are not injected (the placeholder token embedding stays).</summary>
        NoInject,
        /// <summary>Plain single-axis RoPE at the slot position (no grid positions, no delta).</summary>
        PlainRope,
        /// <summary>Image grid positions are used but the text after an image is not shifted back (no rope delta).</summary>
        NoDelta,
        /// <summary>The y and x axes are swapped inside images.</summary>
        SwapYx,
        /// <summary>Non-interleaved (sectioned) M-RoPE pair-to-axis mapping.</summary>
        SectionedRope,
    }

    /// <summary>Test seam: the deliberate defect to apply (default none).</summary>
    internal VisionMutant Mutant { get; set; }

    private IReadOnlyList<ImageSpan>? _pendingImages;
    private bool _lastRowOnly;
    private readonly ImageRopeRegistry _imageRope = new();
    private int[] _batchHostTokens = [], _batchHostPositions = [], _batchHostRope = [];
    private MropeF32Kernel? _mropeKernel;
    private EmbedInjectF16Kernel? _injectKernel;
    private VulkanDevice.Buffer? _mropePos, _mropeAxisBuf, _injRows, _injSel;
    private long _mropePosRows, _injRowsBytes, _injSelRows;
    private bool _ropeMropeActive;
    private int _injectCount;
    private int[] _ropeT = [], _ropeY = [], _ropeX = [], _ropeScratch = [], _injSpan = [], _injIdx = [], _ropeAxes3 = [];
    private uint[] _injSelHost = [];
    private byte[]? _mropeAxisCache;

    /// <inheritdoc/>
    public void EnsureImagesSupported()
    {
        if (_kernels.YarnRope is not null)
            throw new NotSupportedException("Vulkan Qwen3.5 hybrid: image input (M-RoPE) is not implemented together with YaRN rope scaling; run without --rope-scaling yarn.");
    }

    /// <summary>Rope delta currently recorded for <paramref name="kvCache"/> (test seam).</summary>
    internal int RopeDeltaFor(IKvCache? kvCache) => _imageRope.DeltaFor((object?)kvCache ?? this);

    /// <summary>Logical (rope) position of a text slot of the sequence of <paramref name="kvCache"/> (test seam).</summary>
    internal int LogicalPositionFor(IKvCache? kvCache, int slot)
    {
        Span<int> l = stackalloc int[1];
        return _imageRope.PeekLogicalPositions((object?)kvCache ?? this, [slot], l) ? l[0] : slot;   // read-only: a query must not drop the image
    }

    /// <summary>
    /// Forward with image embeddings: the F16 rows of every <see cref="ImageSpan"/> replace the token embeddings at the positions they cover (the token
    /// ids there are ignored) and the attention layers use M-RoPE positions. Spans are in absolute slots, so a chunked prefill passes the same list for
    /// every chunk. The model-owned recurrent state is used, as by the regular forward. With <paramref name="lastTokenLogitsOnly"/> the logits tensor has one row.
    /// </summary>
    /// <param name="tokenIds">Token ids of this chunk.</param>
    /// <param name="positions">Absolute slots of <paramref name="tokenIds"/>.</param>
    /// <param name="deviceId">Device id of the returned logits tensor's consumer (ignored; logits are host tensors).</param>
    /// <param name="images">Image spans in absolute slots, sorted by start.</param>
    /// <param name="kvCache">The request's KV cache (also the key of its rope delta).</param>
    /// <param name="lastTokenLogitsOnly">Return only the last row's logits.</param>
    /// <param name="adapter">Optional runtime LoRA adapter (#2097): applied to every row of the text graph, image-embedding rows included; never to the image encoder.</param>
    public ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images,
        IKvCache? kvCache, bool lastTokenLogitsOnly, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        ArgumentNullException.ThrowIfNull(images);
        for (int i = 0; i < images.Count; i++)
            if (images[i].Embeddings.Dimension != Config.HiddenSize)
                throw new ArgumentException($"image embeddings are {images[i].Embeddings.Dimension}-wide, the model hidden size is {Config.HiddenSize}.", nameof(images));
        _pendingImages = images.Count > 0 ? images : null;
        _lastRowOnly = lastTokenLogitsOnly;
        try { return ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, mtpState: null); }
        finally { _pendingImages = null; _lastRowOnly = false; }
    }

    /// <inheritdoc/>
    public bool SupportsImageLora => true;

    /// <inheritdoc/>
    public ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images,
        IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardWithImages(tokenIds, positions, deviceId, images, kvCache, lastTokenLogitsOnly, adapter: null);

    /// <summary>
    /// Runs before the command buffer opens: stages the image rows, decides the rope mode and uploads the rope positions (the plain positions buffer,
    /// shifted by the sequence's rope delta, or the three-axis M-RoPE buffer).
    /// </summary>
    private void PrepareRopeAndImages(ReadOnlySpan<int> positions, IKvCache? kvCache, IMtpState? mtpState)
    {
        object key = (object?)kvCache ?? this;
        int n = positions.Length;
        _ropeMropeActive = false;
        _injectCount = 0;
        bool reallocated = false;

        if (_pendingImages is { } images)
        {
            if (mtpState is not null)
                throw new NotSupportedException("Vulkan Qwen3.5 hybrid: MTP/DFlash cannot draft for a request with image input (the drafters rotate at slot positions, not M-RoPE positions).");
            if (Mutant is VisionMutant.NoDelta or VisionMutant.PlainRope) _imageRope.Clear(key); else _imageRope.Register(key, images);
            if (Mutant != VisionMutant.NoInject) reallocated |= StageImageRows(images, positions);
            if (Mutant == VisionMutant.PlainRope) { UploadPositions(positions); }
            else
            {
                if (_ropeT.Length < n) { _ropeT = new int[n]; _ropeY = new int[n]; _ropeX = new int[n]; }
                var t = _ropeT.AsSpan(0, n); var y = _ropeY.AsSpan(0, n); var x = _ropeX.AsSpan(0, n);
                MropePositions.Fill(positions, images, t, y, x);
                bool anyImage = false;
                for (int r = 0; r < n && !anyImage; r++)
                    for (int i = 0; i < images.Count; i++)
                        if (positions[r] >= images[i].Start && positions[r] < images[i].End) { anyImage = true; break; }
                if (Mutant == VisionMutant.NoDelta)
                    for (int r = 0; r < n; r++) if (t[r] == y[r] && y[r] == x[r]) t[r] = y[r] = x[r] = positions[r];   // text keeps its slot position
                if (Mutant == VisionMutant.SwapYx) for (int r = 0; r < n; r++) (y[r], x[r]) = (x[r], y[r]);
                if (!anyImage) UploadPositions(t);   // equal axes: the plain kernel, bit-identical to M-RoPE with equal axes
                else
                {
                    if (_kernels.YarnRope is not null)
                        throw new NotSupportedException("Vulkan Qwen3.5 hybrid: M-RoPE with YaRN scaling is not implemented.");
                    reallocated |= EnsureMropeBuffers(n);
                    if (_ropeAxes3.Length < 3 * n) _ropeAxes3 = new int[3 * n];
                    for (int r = 0; r < n; r++) { _ropeAxes3[3 * r] = t[r]; _ropeAxes3[3 * r + 1] = y[r]; _ropeAxes3[3 * r + 2] = x[r]; }
                    _device.Upload(MemoryMarshal.AsBytes(_ropeAxes3.AsSpan(0, 3 * n)), _mropePos!);
                    var axis = MropeAxis();
                    var axisWords = new uint[axis.Length];
                    for (int j = 0; j < axis.Length; j++) axisWords[j] = axis[j];
                    _device.Upload(MemoryMarshal.AsBytes(axisWords.AsSpan()), _mropeAxisBuf!);
                    _ropeMropeActive = true;
                }
            }
            if (reallocated) InvalidateDescriptorCaches();
            return;
        }

        // No images in this call: a new sequence clears the delta; a continuation (decode, verify rows, a later prefill chunk) applies it.
        // A restart at / a rollback below an image drops it; text after a recorded image rotates at its logical position (slot-scoped delta).
        if (_ropeScratch.Length < n) _ropeScratch = new int[n];
        if (!_imageRope.TryLogicalPositions(key, positions, _ropeScratch.AsSpan(0, n))) { UploadPositions(positions); return; }
        if (mtpState is not null)
            throw new NotSupportedException("Vulkan Qwen3.5 hybrid: this sequence holds an image (rope delta " + _imageRope.DeltaFor(key) + "); MTP/DFlash cannot draft for it (the drafters rotate at slot positions).");
        UploadPositions(_ropeScratch.AsSpan(0, n));
    }

    /// <summary>Stacked-batch counterpart of the delta shift: the rope positions of one request (no images, no MTP).</summary>
    private void FillBatchRopePositions(ReadOnlySpan<int> positions, IKvCache? kvCache, Span<int> dst)
    {
        object key = (object?)kvCache ?? this;
        if (!_imageRope.TryLogicalPositions(key, positions, dst)) positions.CopyTo(dst);
    }

    /// <summary>
    /// Gathers the image rows of the call into the compact F16 staging buffer (uploaded as they are: no F32 copy) and the per-row selector.
    /// Returns true when a device buffer was (re)allocated (descriptor caches must be invalidated).
    /// </summary>
    private bool StageImageRows(IReadOnlyList<ImageSpan> images, ReadOnlySpan<int> positions)
    {
        int n = positions.Length, H = Config.HiddenSize;
        if (_injSelHost.Length < n) { _injSelHost = new uint[n]; _injSpan = new int[n]; _injIdx = new int[n]; }
        int count = 0;
        for (int r = 0; r < n; r++)
        {
            _injSelHost[r] = EmbedInjectF16Kernel.KeepRow;
            int p = positions[r];
            for (int i = 0; i < images.Count; i++)
            {
                var sp = images[i];
                if (p < sp.Start || p >= sp.End) continue;
                _injSpan[count] = i; _injIdx[count] = p - sp.Start;
                _injSelHost[r] = (uint)count++;
                break;
            }
        }
        if (count == 0) return false;

        bool direct = true;
        for (int j = 1; j < count && direct; j++) direct = _injSpan[j] == _injSpan[0] && _injIdx[j] == _injIdx[0] + j;

        bool realloc = false;
        if (_injectKernel is null) { _injectKernel = EmbedInjectF16Kernel.Create(_device, _spvDir!); }
        long bytes = (long)count * H * sizeof(ushort);
        if (_injRows is null || _injRowsBytes < bytes)
        {
            _injRows?.Dispose();
            _injRowsBytes = Math.Max(bytes, 16);
            _injRows = _device.Allocate(_injRowsBytes);
            realloc = true;
        }
        if (_injSel is null || _injSelRows < n)
        {
            _injSel?.Dispose();
            _injSelRows = Math.Max(n, 4);
            _injSel = _device.Allocate(_injSelRows * sizeof(uint));
            realloc = true;
        }
        if (realloc) InvalidateDescriptorCaches();

        if (direct)
        {
            var rows = images[_injSpan[0]].Embeddings.Rows.Slice(_injIdx[0] * H, count * H);
            _device.Upload(MemoryMarshal.AsBytes(rows), _injRows!);
        }
        else
        {
            byte[] scratch = ArrayPool<byte>.Shared.Rent((int)bytes);
            try
            {
                for (int j = 0; j < count; j++)
                {
                    var row = images[_injSpan[j]].Embeddings.Rows.Slice(_injIdx[j] * H, H);
                    MemoryMarshal.AsBytes(row).CopyTo(scratch.AsSpan(j * H * sizeof(ushort)));
                }
                _device.Upload(scratch.AsSpan(0, (int)bytes), _injRows!);
            }
            finally { ArrayPool<byte>.Shared.Return(scratch); }
        }
        _device.Upload(MemoryMarshal.AsBytes(_injSelHost.AsSpan(0, n)), _injSel!);
        _injectCount = count;
        return false;
    }

    /// <summary>Records the image-row injection into the hidden stream (after the gather and the inverse Hadamard).</summary>
    private void RecordImageInject(nint cmdBuf, int seqLen)
    {
        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        _injectKernel!.Record(cmdBuf, _state.HiddenState, _injRows!, _injSel!, seqLen, Config.HiddenSize);
        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Embed);
    }

    private bool EnsureMropeBuffers(int n)
    {
        _mropeKernel ??= MropeF32Kernel.Create(_device, _spvDir!);
        bool realloc = false;
        if (_mropePos is null || _mropePosRows < n)
        {
            _mropePos?.Dispose();
            _mropePosRows = Math.Max(n, 8);
            _mropePos = _device.Allocate(_mropePosRows * 3 * sizeof(int));
            realloc = true;
        }
        if (_mropeAxisBuf is null)
        {
            _mropeAxisBuf = _device.Allocate(Math.Max(16, (long)(_ropeDim / 2) * sizeof(uint)));
            realloc = true;
        }
        return realloc;
    }

    private byte[] MropeAxis()
    {
        if (_mropeAxisCache is { } cached && Mutant != VisionMutant.SectionedRope) return cached;
        int[] sections = MropePositions.DefaultSections.ToArray();
        if (_gguf is not null)
        {
            string arch = _gguf.Metadata.GetStringOrDefault("general.architecture");
            string key = $"{arch}.rope.dimension_sections";
            if (_gguf.Metadata.ContainsKey(key))
            {
                try { sections = _gguf.Metadata.GetInt32Array(key); }
                catch { sections = Array.ConvertAll(_gguf.Metadata.GetUInt32Array(key), v => (int)v); }
            }
        }
        var axis = MropePositions.AxisPerPair(sections, _ropeDim / 2);
        if (Mutant == VisionMutant.SectionedRope)
        {
            int s0 = sections[0], s1 = sections[1];
            for (int j = 0; j < axis.Length; j++) axis[j] = (byte)(j < s0 ? 0 : j < s0 + s1 ? 1 : 2);
            return axis;
        }
        _mropeAxisCache = axis;
        return axis;
    }

    private void DisposeVision()
    {
        _mropeKernel?.Dispose();
        _injectKernel?.Dispose();
        DisposeLora();
        _mropePos?.Dispose();
        _mropeAxisBuf?.Dispose();
        _injRows?.Dispose();
        _injSel?.Dispose();
    }
}
