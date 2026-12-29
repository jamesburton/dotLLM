using System.Numerics.Tensors;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Diagnostics;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures.DFlash;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// DFlash2 block drafting on the generic dense Vulkan host, for Muse Glimmer 1.5 (#2430, epic #2404). The target's layer inputs reach the drafter through
/// the host's hidden-state taps (F32 rows, as on the CPU and CUDA hosts); the drafter itself (<see cref="VulkanDFlashBackend"/>) runs on this model's
/// device with its weights as stored, and the drafter takes the MTP slot of <see cref="IModel"/>, which the MTP members of this host
/// (<c>VulkanTransformerModel.Gemma4Mtp.cs</c>) route to it when one is attached.
/// </summary>
public sealed partial class VulkanTransformerModel : IDFlashDraftAttachable, IDFlashTargetOps, IVulkanDFlashHost, IMtpDraftWidth
{
    private DFlashDrafter? _dflash;
    private VulkanDFlashBackend? _dflashGpu;
    private int[] _dflashSlotForLayerInput = [];
    private HiddenStateTapSubscription? _dflashTapSub;

    /// <summary>Directory of the SPIR-V blobs this model was loaded with (the drafter's kernels come from the same place).</summary>
    internal string DFlashSpvDir { get; set; } = Path.Combine(AppContext.BaseDirectory, "spv");

    /// <inheritdoc/>
    public bool HasDFlashDrafter => _dflash is not null;

    /// <inheritdoc/>
    public int MtpMaxDraftTokens => _dflash is null ? int.MaxValue : _dflash.DraftTokensPerRound;

    /// <summary>Default drafts per round for the Muse drafter on Vulkan: 8 beat the full block's 15 on every measured prompt (a 16-row verify is the largest cost) (#2430).</summary>
    internal const int DFlashDefaultDrafts = 8;

    /// <inheritdoc/>
    public void SetMtpDraftWidth(int k)
    {
        if (_dflash is { } d) d.RequestedDrafts = k;
    }

    /// <inheritdoc/>
    public void AttachDFlashDrafter(string path)
    {
        if (_dflash is not null) throw new InvalidOperationException("A DFlash drafter is already attached.");
        if (!_museGlimmer)
            throw new NotSupportedException($"DFlash drafting on the generic Vulkan host is validated for muse-glimmer only (architecture {Config.Architecture}).");
        if (_weights.TokenEmbeddingOnHost)
            throw new NotSupportedException("DFlash drafting needs the token embedding table on the device.");
        var drafter = DFlashDrafter.Open(path, Config.HiddenSize, Config.NumLayers, Config.VocabSize,
            new VulkanDFlashBackend(this, VulkanDFlashKernels.Create(_device, DFlashSpvDir)));
        int[] slots;
        try { slots = drafter.SlotForLayerInput(Config.NumLayers); }
        catch { drafter.Dispose(); throw; }
        _dflashSlotForLayerInput = slots;
        _dflashGpu = (VulkanDFlashBackend)drafter.Backend;
        var points = new List<HookPoint>();
        var layers = new List<int>();
        if (slots[0] >= 0) points.Add(HookPoint.PostEmbedding);
        for (int input = 1; input <= Config.NumLayers; input++)
            if (slots[input] >= 0) layers.Add(input - 1);
        if (layers.Count > 0) points.Add(HookPoint.PostLayer);
        _dflashTapSub = new HiddenStateTapSubscription(layers.ToArray(), points.ToArray(), TapRows.All);
        drafter.DefaultDrafts = DFlashDefaultDrafts;
        _dflash = drafter;
        // Sized now so a draft never grows them mid-recording (a grow flushes the recorded draft early).
        if (_state.EnsureCapacity(drafter.BlockSize)) InvalidateKernelCaches();
        EnsureDiffusionLogits(drafter.BlockSize, Config.VocabSize);
        TrySetAllRowLogitsLimit(drafter.BlockSize);
    }

    private unsafe ITensor ForwardDFlash(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
                                  ILoraAdapter? adapter, DFlashMtpState state)
    {
        int seqLen = tokenIds.Length;
        int first = Math.Max(0, seqLen - state.RingCapacity);
        state.EnsureTapRows(seqLen - first);
        ITensor result;
        using (RegisterTap(_dflashTapSub!, sample => CaptureDFlashSample(state, sample, first)))
            result = Forward(tokenIds, positions, deviceId, kvCache, adapter);
        try
        {
            state.InjectCaptured(positions.Slice(first));
            state.TrimTapRows();
        }
        catch
        {
            result.Dispose();
            throw;
        }
        return result;
    }

    private unsafe void CaptureDFlashSample(DFlashMtpState state, HiddenStateSample sample, int first)
    {
        if (sample.RowIndex < first) return;
        int input = sample.Point == HookPoint.PostEmbedding ? 0 : sample.LayerIndex + 1;
        int slot = _dflashSlotForLayerInput[input];
        if (slot < 0) return;
        state.CaptureTap(sample.RowIndex - first, slot, sample.Data.Span);
    }

    private unsafe ITensor ForwardDFlashDraft(DFlashMtpState state, int tokenId, int position)
    {
        state.NextDraft(this, tokenId, position, state.Drafter.DraftTokensPerRound);
        var row = state.DraftLogits(position);
        var result = UnmanagedTensor.Allocate(new TensorShape(1, row.Length), DType.Float32, -1);
        row.CopyTo(new Span<float>((void*)result.DataPointer, row.Length));
        return result;
    }

    // IDFlashTargetOps: the target's raw embedding rows and lm-head (llama.cpp get_rows(tok_embd) and the shared output; no embedding norm, no logit scale / soft-cap).

    /// <inheritdoc/>
    void IDFlashTargetOps.EmbedForDraft(ReadOnlySpan<int> tokens, nint dst)
    {
        var g = _dflashGpu!;
        if (_state.EnsureCapacity(tokens.Length)) InvalidateKernelCaches();
        nint cmd = g.Command();
        RecordEmbeddingGather(cmd, tokens);   // the Muse embedding norm is a separate step of the forward, not applied here
        KernelSupport.ComputeTransferFullBarrier(cmd);
        var (buf, off) = g.Resolve(dst);
        RecordCopyBufferRange(cmd, _state.HiddenState, buf, 0, (ulong)off, (ulong)((long)tokens.Length * Config.HiddenSize * sizeof(float)));
        KernelSupport.ComputeTransferFullBarrier(cmd);
    }

    /// <inheritdoc/>
    bool IDFlashTargetOps.SupportsDraftVocabLimit => true;

    /// <inheritdoc/>
    unsafe void IDFlashTargetOps.ProjectForDraft(nint hidden, int rows, float* logits)
        => ProjectDraftRows(hidden, rows, logits, _weights.OutputOutputDim);

    /// <inheritdoc/>
    unsafe void IDFlashTargetOps.ProjectForDraftLimited(nint hidden, int rows, float* logits, int limit)
        => ProjectDraftRows(hidden, rows, logits, Math.Clamp(limit, 1, _weights.OutputOutputDim));

    private unsafe void ProjectDraftRows(nint hidden, int rows, float* logits, int outRows)
    {
        var g = _dflashGpu!;
        int h = Config.HiddenSize, vocab = Config.VocabSize;
        bool resized = _state.EnsureCapacity(rows);
        var logitsBuf = rows == 1 ? _state.Logits : EnsureDiffusionLogits(rows, vocab);
        if (resized) InvalidateKernelCaches();
        nint cmd = g.Command();
        var (buf, off) = g.Resolve(hidden);
        RecordCopyBufferRange(cmd, buf, _state.NormOutput, (ulong)off, 0, (ulong)((long)rows * h * sizeof(float)));
        KernelSupport.ComputeTransferFullBarrier(cmd);
        RecordMatmul(cmd, _weights.OutputWeight, _weights.OutputDeviceQuantType, _state.NormOutput, logitsBuf,
            outputDim: outRows, inputDim: _weights.OutputInputDim, seqLen: rows);
        g.Flush();
        _device.Download(logitsBuf, new Span<float>(logits, rows * outRows));
    }

    private void DisposeDFlash()
    {
        _dflash?.Dispose();
        _dflashGpu = null;
    }

    // IVulkanDFlashHost

    VulkanDevice IVulkanDFlashHost.Device => _device;

    RmsNormF32Kernel IVulkanDFlashHost.DFlashRmsNorm => _rmsnorm;

    SwiGluF32Kernel IVulkanDFlashHost.DFlashSwiGlu => _swiglu;

    AddKernel IVulkanDFlashHost.DFlashAdd => _add;

    long IVulkanDFlashHost.DFlashUploadBytes(in DFlashDrafter.Matrix w)
        => VulkanQwen3MoeHybridWeights.ProjectionUploadBytes(w.Out, w.In, w.Qt);

    VulkanDevice.Buffer IVulkanDFlashHost.UploadDFlashMatrix(VulkanStagingBuffer stage, in DFlashDrafter.Matrix w,
        out QuantizationType deviceQt, out long bytes)
    {
        var buf = VulkanQwen3MoeHybridWeights.UploadProjectionMatrix(_device, stage, w.Ptr, w.Qt, w.Out, w.In, forceF32: false, out deviceQt, out bytes);
        // CLAUDE.md precision rule 2: a quantized / 16-bit drafter matrix must stay in its stored type on the device. A silent widening to F32 is a defect, not a fallback.
        if (deviceQt == QuantizationType.F32 && w.Qt != QuantizationType.F32)
        {
            buf.Dispose();
            throw new NotSupportedException($"The DFlash drafter matrix ({w.Out}x{w.In}, {w.Qt}) would be widened to F32 on the device ({bytes} bytes); no in-place kernel covers it.");
        }
        return buf;
    }

    void IVulkanDFlashHost.RecordDFlashMatmul(nint cmd, VulkanDevice.Buffer w, QuantizationType qt, VulkanDevice.Buffer x, VulkanDevice.Buffer y,
        int outDim, int inDim, int rows, float scale)
    {
        if (scale != 1f) throw new NotSupportedException("The generic Vulkan host does not apply per-tensor weight scales (X.scale) to DFlash projections.");
        RecordMatmul(cmd, w, qt, x, y, outDim, inDim, rows);
    }

    void IVulkanDFlashHost.OnDFlashBackendDisposed(VulkanDFlashBackend backend)
    {
        if (ReferenceEquals(_dflashGpu, backend)) _dflashGpu = null;
    }
}
