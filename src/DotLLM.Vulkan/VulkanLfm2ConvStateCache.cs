using DotLLM.Core.Models;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Device-resident per-sequence recurrent state of the LFM2 gated short-convolution layers: for each conv layer the last
/// <c>L_cache - 1</c> projected inputs (<c>B*X</c>) per channel, time-major (<c>[slot 0 = oldest .. L-2][channel]</c>), matching
/// <see cref="DotLLM.Models.Architectures.Lfm2ConvStateCache"/> and llama.cpp's <c>conv_state</c> (#1015).
/// </summary>
public sealed class VulkanLfm2ConvStateCache : ISsmState
{
    private readonly VulkanDevice _device;
    private readonly VulkanDevice.Buffer[] _buffers;
    private readonly long _bytesPerLayer;
    private bool _disposed;

    /// <summary>Creates a zero-initialised state.</summary>
    public VulkanLfm2ConvStateCache(VulkanDevice device, int numConvLayers, int stateSlots, int hiddenSize)
    {
        ArgumentNullException.ThrowIfNull(device);
        _device = device;
        NumSsmLayers = numConvLayers;
        StateSlots = stateSlots;
        HiddenSize = hiddenSize;
        _bytesPerLayer = (long)stateSlots * hiddenSize * sizeof(float);
        _buffers = new VulkanDevice.Buffer[numConvLayers];
        for (int i = 0; i < numConvLayers; i++)
            _buffers[i] = device.AllocateDeviceLocal(_bytesPerLayer);
        Reset();
    }

    /// <inheritdoc/>
    public int NumSsmLayers { get; }

    /// <summary>Rows per layer (<c>L_cache - 1</c>).</summary>
    public int StateSlots { get; }

    /// <summary>Channels per row.</summary>
    public int HiddenSize { get; }

    /// <summary>Total device bytes.</summary>
    public long AllocatedBytes => _bytesPerLayer * NumSsmLayers;

    internal VulkanDevice Device => _device;

    internal void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

    /// <summary>Creates an independent device copy with the same geometry.</summary>
    public VulkanLfm2ConvStateCache Clone()
    {
        ThrowIfDisposed();
        var copy = new VulkanLfm2ConvStateCache(_device, NumSsmLayers, StateSlots, HiddenSize);
        try { copy.CopyFrom(this); return copy; }
        catch { copy.Dispose(); throw; }
    }

    /// <summary>Copies state from a live cache with identical geometry on the same device.</summary>
    public void CopyFrom(VulkanLfm2ConvStateCache source)
    {
        ArgumentNullException.ThrowIfNull(source);
        ThrowIfDisposed(); source.ThrowIfDisposed();
        if (!ReferenceEquals(_device, source._device) || NumSsmLayers != source.NumSsmLayers ||
            StateSlots != source.StateSlots || HiddenSize != source.HiddenSize)
            throw new ArgumentException("State device or geometry mismatch.", nameof(source));
        if (ReferenceEquals(source, this)) return;
        _loraOwner = source._loraOwner;
        _loraOwnerSet = source._loraOwnerSet;
        if (AllocatedBytes == 0) return;
        using var submit = _device.CreateSubmitContext();
        submit.Begin();
        nint cmd = submit.CommandBuffer;
        KernelSupport.ComputeToTransferBarrier(cmd);
        var region = new VkBufferCopy { size = (ulong)_bytesPerLayer };
        for (int i = 0; i < NumSsmLayers; i++)
            VulkanApi.vkCmdCopyBuffer(cmd, source._buffers[i].Handle, _buffers[i].Handle, 1, region);
        KernelSupport.TransferToComputeBarrier(cmd);
        submit.SubmitAndWait();
    }

    internal VulkanDevice.Buffer GetBuffer(int convOrdinal)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _buffers[convOrdinal];
    }

    // Adapter that produced this state (#2167): the short-conv history is the adapter-projected B*X of the preceding tokens, so it is only
    // valid for the same adapter (or none) that wrote it. Tracked by reference; copied with the state; cleared by Reset.
    private object? _loraOwner;
    private bool _loraOwnerSet;

    /// <summary>
    /// Binds this state to the adapter (null = the base model) of the forward that is about to run. A state that already holds another owner's
    /// history and is being CONTINUED (<paramref name="continuing"/>, position &gt; 0) is refused: reusing it would feed one adapter's conv history
    /// into another adapter's (or the base model's) forward. A forward that restarts at position 0 drops the stale history instead.
    /// </summary>
    internal void BindLoraOwner(object? adapter, bool continuing)
    {
        if (_loraOwnerSet && !ReferenceEquals(_loraOwner, adapter))
        {
            if (continuing)
                throw new DotLLM.Core.Lora.LoraStateConflictException(
                    "LFM2 conv state belongs to " + (_loraOwner is null ? "the base model" : "another LoRA adapter")
                    + " and cannot be continued under " + (adapter is null ? "the base model" : "this LoRA adapter")
                    + ": a recurrent state is never shared across adapters. Start a new sequence (position 0) or use a fresh state.");
            Reset();
        }
        _loraOwner = adapter;
        _loraOwnerSet = true;
    }

    /// <summary>Test seam: whether the state is bound, and to what.</summary>
    internal (bool Set, object? Owner) LoraOwnerForTest => (_loraOwnerSet, _loraOwner);

    /// <inheritdoc/>
    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _loraOwner = null;
        _loraOwnerSet = false;
        if (NumSsmLayers == 0 || _bytesPerLayer == 0) return;
        byte[] zeros = new byte[_bytesPerLayer];
        using var staging = _device.Allocate(_bytesPerLayer);
        _device.Upload(zeros.AsSpan(), staging);
        foreach (var b in _buffers)
            _device.CopyBufferSynchronous(staging, b, (ulong)_bytesPerLayer);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var b in _buffers) b.Dispose();
    }
}
