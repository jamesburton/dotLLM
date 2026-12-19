using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Diagnostics;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures.DFlash;

namespace DotLLM.Cuda;

/// <summary>
/// DFlash2 block drafting on the dense CUDA host, for Muse Glimmer 1.5 (#2430, epic #2404). Same shape as the CPU host: the drafter takes the MTP
/// slot, the target's layer inputs arrive through the hidden-state tap host (F32 rows, widened from the F16 / F32-residual stream), and the shared
/// <see cref="CudaDFlashBackend"/> runs the drafter on this model's stream with its weights as stored (Q4_K read in place; the two BF16 families, the
/// convolution projections and the selector hidden map, are widened one matrix at a time into a bounded grow-only F32 scratch).
/// </summary>
public sealed unsafe partial class CudaTransformerModel : IDFlashDraftAttachable, IDFlashTargetOps, ICudaDFlashHost
{
    private DFlashDrafter? _dflash;
    private int[] _dflashSlotForLayerInput = [];
    private HiddenStateTapSubscription? _dflashTapSub;
    private nint _dflashWiden;          // F32 scratch of one widened matrix (BF16 projections), grow-only
    private long _dflashWidenElems;
    private nint _dflashHeadIn;         // F16 [rows, hidden]
    private nint _dflashLogitsF16;      // F16 [rows, limit]
    private long _dflashLogitsElems;

    /// <inheritdoc/>
    public bool HasDFlashDrafter => _dflash is not null;

    /// <inheritdoc/>
    public void AttachDFlashDrafter(string path)
    {
        if (_dflash is not null) throw new InvalidOperationException("A DFlash drafter is already attached.");
        if (!_isMuse)
            throw new NotSupportedException($"DFlash drafting on the generic CUDA host is validated for muse-glimmer only (architecture {Config.Architecture}).");
        if (_weights.TokenEmbedHost != 0)
            throw new NotSupportedException("DFlash drafting needs the token embedding table on the device.");
        _context.MakeCurrent();
        var kernels = CudaDFlashKernels.TryLoad(_kernels.PtxDirectory)
            ?? throw new NotSupportedException($"{CudaDFlashKernels.PtxFileName} is missing from {_kernels.PtxDirectory}: the CUDA DFlash drafter needs it.");
        var drafter = DFlashDrafter.Open(path, Config.HiddenSize, Config.NumLayers, Config.VocabSize, new CudaDFlashBackend(this, kernels));
        int[] slots;
        try { slots = drafter.SlotForLayerInput(Config.NumLayers); }
        catch { drafter.Dispose(); throw; }
        _dflashSlotForLayerInput = slots;
        var points = new List<HookPoint>();
        var layers = new List<int>();
        if (slots[0] >= 0) points.Add(HookPoint.PostEmbedding);
        for (int input = 1; input <= Config.NumLayers; input++)
            if (slots[input] >= 0) layers.Add(input - 1);
        if (layers.Count > 0) points.Add(HookPoint.PostLayer);
        _dflashTapSub = new HiddenStateTapSubscription(layers.ToArray(), points.ToArray(), TapRows.All);
        _dflash = drafter;
    }

    /// <inheritdoc/>
    public bool SupportsMtp => _dflash is not null;

    /// <summary>Draft tokens per round: the block's drafts, capped by <c>DOTLLM_DFLASH_DRAFT</c> when set.</summary>
    public int MtpPreferredDraftTokens => _dflash?.DraftTokensPerRound ?? 0;

    /// <inheritdoc/>
    public int MtpMaxDraftTokens => _dflash?.DraftTokensPerRound ?? int.MaxValue;

    /// <inheritdoc/>
    public IMtpState? CreateMtpState() => _dflash is null ? null : new DFlashMtpState(_dflash);

    /// <inheritdoc/>
    public bool SupportsMtpArgMax => _dflash is not null;

    /// <inheritdoc/>
    public int ForwardMtpArgMax(IMtpState state, int tokenId, int position)
    {
        if (state is not DFlashMtpState dflash)
            throw new NotSupportedException($"{nameof(CudaTransformerModel)} drafts only through an attached DFlash drafter.");
        _context.MakeCurrent();
        return dflash.NextDraft(this, tokenId, position, dflash.Drafter.DraftTokensPerRound);
    }

    /// <inheritdoc/>
    public ITensor ForwardMtp(IMtpState state, int tokenId, int position)
    {
        if (state is not DFlashMtpState dflash)
            throw new NotSupportedException($"{nameof(CudaTransformerModel)} drafts only through an attached DFlash drafter.");
        ForwardMtpArgMax(dflash, tokenId, position);
        var row = dflash.DraftLogits(position);
        var result = UnmanagedTensor.Allocate(new TensorShape(1, row.Length), DType.Float32, -1);
        row.CopyTo(new Span<float>((void*)result.DataPointer, row.Length));
        return result;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
                           ILoraAdapter? adapter, IMtpState? mtpState)
    {
        var state = _dflash is not null ? mtpState as DFlashMtpState : null;
        if (state is null) return Forward(tokenIds, positions, deviceId, kvCache, adapter);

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

    private void CaptureDFlashSample(DFlashMtpState state, HiddenStateSample sample, int first)
    {
        if (sample.RowIndex < first) return;
        int input = sample.Point == HookPoint.PostEmbedding ? 0 : sample.LayerIndex + 1;
        int slot = _dflashSlotForLayerInput[input];
        if (slot < 0) return;
        state.CaptureTap(sample.RowIndex - first, slot, sample.Data.Span);
    }

    // ── IDFlashTargetOps: the target's raw embedding rows and lm-head (llama.cpp get_rows(tok_embd) and the shared output; no embedding norm, no logit scale / soft-cap) ──

    /// <inheritdoc/>
    void IDFlashTargetOps.EmbedForDraft(ReadOnlySpan<int> tokens, nint dst)
    {
        nint s = _stream.Handle;
        _state.EnsureCapacity(tokens.Length);
        fixed (int* p = tokens)
            CudaDriverApi.cuMemcpyHtoD_v2(_state.TokenIdsDevice, (nint)p, (nuint)(tokens.Length * sizeof(int))).ThrowOnError();
        _kernels.LaunchEmbeddingLookupF32(_weights.TokenEmbedDevice, _weights.TokenEmbedQuantType, _state.TokenIdsDevice, dst,
            tokens.Length, Config.HiddenSize, s);
    }

    /// <inheritdoc/>
    bool IDFlashTargetOps.SupportsDraftVocabLimit => true;

    /// <inheritdoc/>
    void IDFlashTargetOps.ProjectForDraft(nint hidden, int rows, float* logits)
        => ProjectDraftRows(hidden, rows, logits, _weights.OutputOutputDim);

    /// <inheritdoc/>
    void IDFlashTargetOps.ProjectForDraftLimited(nint hidden, int rows, float* logits, int limit)
        => ProjectDraftRows(hidden, rows, logits, Math.Clamp(limit, 1, _weights.OutputOutputDim));

    private void ProjectDraftRows(nint hidden, int rows, float* logits, int outRows)
    {
        nint s = _stream.Handle;
        int h = Config.HiddenSize;
        _state.EnsureCapacity(rows);
        if (_dflashHeadIn == 0)
            CudaDriverApi.cuMemAlloc_v2(out _dflashHeadIn, (nuint)((long)_dflash!.BlockSize * h * sizeof(ushort))).ThrowOnError();
        long need = (long)rows * outRows;
        if (need > _dflashLogitsElems)
        {
            if (_dflashLogitsF16 != 0) { _stream.Synchronize(); CudaDriverApi.cuMemFree_v2(_dflashLogitsF16); }
            CudaDriverApi.cuMemAlloc_v2(out _dflashLogitsF16, (nuint)(need * sizeof(ushort))).ThrowOnError();
            _dflashLogitsElems = need;
        }
        _kernels.LaunchConvertF32ToF16(hidden, _dflashHeadIn, rows * h, s);
        for (int r = 0; r < rows; r++)
            Project(_weights.OutputWeightQuant, _weights.OutputQuantType, _weights.OutputWeight,
                _dflashHeadIn + (nint)((long)r * h * sizeof(ushort)), _dflashLogitsF16 + (nint)((long)r * outRows * sizeof(ushort)),
                outRows, _weights.OutputInputDim, 1);
        // F16 rows to the host, widened there: no wider device store.
        var f16 = new Half[need];
        _stream.Synchronize();
        fixed (Half* p = f16)
            CudaDriverApi.cuMemcpyDtoH_v2((nint)p, _dflashLogitsF16, (nuint)(need * sizeof(ushort))).ThrowOnError();
        System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(f16, new Span<float>(logits, (int)need));
    }

    // ── ICudaDFlashHost ──

    CudaStream ICudaDFlashHost.Stream => _stream;

    CudaKernels ICudaDFlashHost.Kernels => _kernels;

    void ICudaDFlashHost.DFlashGemm(nint weight, QuantizationType qt, nint x, nint y, int m, int k, int rows)
    {
        if (qt is not (QuantizationType.BF16 or QuantizationType.F16 or QuantizationType.F32))
            throw new NotSupportedException($"The CUDA Muse DFlash drafter has no projection for {qt} weights (Q4_K / Q6_K run in place; BF16 / F16 / F32 are widened).");
        nint s = _stream.Handle;
        if (qt == QuantizationType.F32) { CudaGemm.LinearF32(_cublas.Handle, x, weight, y, rows, k, m, s); return; }
        long elems = (long)m * k;
        if (elems > _dflashWidenElems)
        {
            if (_dflashWiden != 0) { _stream.Synchronize(); CudaDriverApi.cuMemFree_v2(_dflashWiden); }
            CudaDriverApi.cuMemAlloc_v2(out _dflashWiden, (nuint)(elems * sizeof(float))).ThrowOnError();
            _dflashWidenElems = elems;
        }
        _kernels.LaunchDequantToF32(weight, qt, _dflashWiden, checked((int)elems), s);   // BF16 / F16 to F32 is exact
        CudaGemm.LinearF32(_cublas.Handle, x, _dflashWiden, y, rows, k, m, s);
    }

    private void DisposeDFlash()
    {
        _dflash?.Dispose();
        foreach (nint p in new[] { _dflashWiden, _dflashHeadIn, _dflashLogitsF16 })
            if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        _dflashWiden = _dflashHeadIn = _dflashLogitsF16 = 0;
    }
}
