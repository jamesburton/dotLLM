using System.Numerics.Tensors;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures.DFlash;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// DFlash on the CUDA <c>qwen35</c> trunk (issue #1175), all on the GPU: the verify forward copies the tapped layer inputs to
/// pinned host memory (F16 there), and the drafter (<see cref="CudaDFlashBackend"/>) runs on the device with its weights
/// uploaded as stored, its context ring in device F16, and the target's own lm-head.
/// </summary>
public sealed unsafe partial class CudaQwen3HybridDenseTransformerModel : IDFlashDraftAttachable, IDFlashTargetOps, ICudaDFlashHost
{
    private DFlashDrafter? _dflash;
    private int[] _dflashSlotForLayerInput = [];
    private DFlashMtpState? _dflashCall;     // the DFlash state of the forward in flight, null otherwise
    private nint _dflashTapPinned;           // [slot][row][hidden] F32, page-locked
    private long _dflashTapPinnedBytes;

    /// <inheritdoc/>
    public bool HasDFlashDrafter => _dflash is not null;

    /// <inheritdoc/>
    public void AttachDFlashDrafter(string path)
    {
        if (_dflash is not null) throw new InvalidOperationException("A DFlash drafter is already attached.");
        var drafter = DFlashDrafter.Open(path, Config.HiddenSize, Config.NumLayers, Config.VocabSize, CreateDFlashBackend());
        int[] slots;
        try { slots = drafter.SlotForLayerInput(Config.NumLayers); }
        catch { drafter.Dispose(); throw; }
        _dflashSlotForLayerInput = slots;
        _dflash = drafter;
    }

    /// <summary>A drafter backend on this model's device and stream (also the tests' handle on the CUDA kernels).</summary>
    /// <returns>The backend.</returns>
    internal IDFlashBackend CreateDFlashBackend()
    {
        _context.MakeCurrent();
        var kernels = CudaDFlashKernels.TryLoad(_kernels.PtxDirectory)
            ?? throw new NotSupportedException($"{CudaDFlashKernels.PtxFileName} is missing from {_kernels.PtxDirectory}: the CUDA DFlash drafter needs it.");
        return new CudaDFlashBackend(this, kernels);
    }

    /// <summary>Draft tokens per round (see the CPU host).</summary>
    public int MtpPreferredDraftTokens => _dflash?.DraftTokensPerRound ?? 0;

    /// <inheritdoc/>
    public int MtpMaxDraftTokens => _dflash?.DraftTokensPerRound ?? int.MaxValue;

    private int ForwardDFlashArgMax(DFlashMtpState state, int tokenId, int position)
    {
        _context.MakeCurrent();
        return state.NextDraft(this, tokenId, position, state.Drafter.DraftTokensPerRound);
    }

    private ITensor ForwardDFlashDraft(DFlashMtpState state, int tokenId, int position)
    {
        ForwardDFlashArgMax(state, tokenId, position);
        var row = state.DraftLogits(position);
        var result = UnmanagedTensor.Allocate(new TensorShape(1, row.Length), DType.Float32, -1);
        row.CopyTo(new Span<float>((void*)result.DataPointer, row.Length));
        return result;
    }

    /// <summary>Rows of this tile the drafter's ring can hold: <c>[first, seqLen)</c>.</summary>
    private int DFlashTapFirst(int seqLen) => Math.Max(0, seqLen - _dflashCall!.RingCapacity);

    private void EnsureDFlashTapPinned(int rows)
    {
        long bytes = (long)_dflash!.TargetLayers.Length * rows * Config.HiddenSize * sizeof(float);
        if (_dflashTapPinned != 0 && _dflashTapPinnedBytes >= bytes) return;
        FreeDFlashTapPinned();
        CudaDriverApi.cuMemHostAlloc(out _dflashTapPinned, (nuint)bytes, 0).ThrowOnError();
        _dflashTapPinnedBytes = bytes;
    }

    private void FreeDFlashTapPinned()
    {
        if (_dflashTapPinned != 0) CudaDriverApi.cuMemFreeHost(_dflashTapPinned);
        _dflashTapPinned = 0;
        _dflashTapPinnedBytes = 0;
    }

    /// <summary>Queues the D2H copy of <c>HiddenState</c> rows <c>[first, seqLen)</c> into the tap slot of <paramref name="layerInput"/>.</summary>
    private void QueueDFlashTap(int layerInput, int seqLen)
    {
        int slot = _dflashSlotForLayerInput[layerInput];
        if (slot < 0) return;
        int first = DFlashTapFirst(seqLen), rows = seqLen - first;
        long rowBytes = (long)Config.HiddenSize * sizeof(float);
        CudaDriverApi.cuMemcpyDtoHAsync_v2(_dflashTapPinned + (nint)((long)slot * rows * rowBytes),
            _state.HiddenState + (nint)(first * rowBytes), (nuint)(rows * rowBytes), _stream.Handle).ThrowOnError();
    }

    /// <summary>After the tile's stream synchronize: hands the taps to the state and injects them.</summary>
    private void FinishDFlashTaps(ReadOnlySpan<int> positions)
    {
        var state = _dflashCall!;
        int first = DFlashTapFirst(positions.Length), rows = positions.Length - first, h = Config.HiddenSize;
        state.EnsureTapRows(rows);
        float* host = (float*)_dflashTapPinned;
        for (int s = 0; s < _dflash!.TargetLayers.Length; s++)
            for (int r = 0; r < rows; r++)
                state.CaptureTap(r, s, new ReadOnlySpan<float>(host + ((long)s * rows + r) * h, h));
        state.InjectCaptured(positions.Slice(first));
        state.TrimTapRows();
        if (rows > 4 * _dflash.BlockSize) FreeDFlashTapPinned();   // a long prefill tile grew it
    }

    /// <inheritdoc/>
    void IDFlashTargetOps.EmbedForDraft(ReadOnlySpan<int> tokens, nint dst)
    {
        // The trunk's own host-side lookup (rows from the mapped table, Hadamard-latent rows restored), then one upload.
        int h = Config.HiddenSize;
        var host = new float[tokens.Length * h];
        fixed (float* p = host)
        {
            for (int t = 0; t < tokens.Length; t++)
            {
                nint rowSrc = _embedDataBase + (nint)(_embedDataOffset + (ulong)tokens[t] * (ulong)_embedRowBytes);
                Dequantize.ToFloat32(rowSrc, h, _tokenEmbedQt, host.AsSpan(t * h, h));
            }
            _hadamard?.RotateInverseInPlaceHost(p, tokens.Length, h);
            CudaDriverApi.cuMemcpyHtoD_v2(dst, (nint)p, (nuint)(host.Length * sizeof(float))).ThrowOnError();
        }
    }

    /// <inheritdoc/>
    bool IDFlashTargetOps.SupportsDraftVocabLimit => true;

    /// <inheritdoc/>
    void IDFlashTargetOps.ProjectForDraft(nint hidden, int rows, float* logits)
        => ProjectDraftRows(hidden, rows, logits, _outputOutputDim);

    /// <inheritdoc/>
    void IDFlashTargetOps.ProjectForDraftLimited(nint hidden, int rows, float* logits, int limit)
        => ProjectDraftRows(hidden, rows, logits, Math.Clamp(limit, 1, _outputOutputDim));

    private void ProjectDraftRows(nint hidden, int rows, float* logits, int outRows)
    {
        nint streamH = _stream.Handle;
        _state.EnsureCapacity(rows);
        _state.EnsureLogitsCapacity(rows);
        nint headIn = hidden;
        if (_hadamard is { } headRot)
        {
            headIn = _state.FfnGate;   // #1222: FFN scratch is dead after the trunk
            headRot.RotateForward(hidden, headIn, rows, _outputInputDim, permuteGdnValueHeads: false, streamH);
        }
        GemmLmHead(_outputDevice, _outputQt, headIn, _state.Logits, outRows, _outputInputDim, rows);
        _stream.Synchronize();
        CudaDriverApi.cuMemcpyDtoH_v2((nint)logits, _state.Logits,
            (nuint)((long)rows * outRows * sizeof(float))).ThrowOnError();
    }

    CudaStream ICudaDFlashHost.Stream => _stream;

    CudaKernels ICudaDFlashHost.Kernels => _kernels;

    void ICudaDFlashHost.DFlashGemm(nint weight, QuantizationType qt, nint x, nint y, int m, int k, int rows) => Gemm(weight, qt, x, y, m, k, rows);

    private void DisposeDFlash()
    {
        FreeDFlashTapPinned();
        _dflash?.Dispose();
    }
}
