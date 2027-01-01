using System.Numerics;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// Pre-allocated GPU scratch buffers for the CUDA forward pass. Activation buffers
/// are FP16, logits output is FP32. Mirrors <c>TransformerForwardState</c>
/// but on GPU memory allocated via <c>cuMemAlloc_v2</c>.
/// </summary>
internal sealed class CudaForwardState : IDisposable
{
    private readonly int _hiddenSize;
    private readonly int _numHeads;
    private readonly int _numKvHeads;
    private readonly int _headDim;
    private readonly int _intermediateSize;
    private readonly int _vocabSize;

    private int _currentSeqLen;

    /// <summary>Bumped whenever the sequence buffers are reallocated: a captured graph that uses them is then stale.</summary>
    public int Generation { get; private set; }

    /// <summary>Total bytes currently allocated on GPU.</summary>
    public long AllocatedBytes { get; private set; }

    // All activation pointers are cuMemAlloc'd device memory, FP16 (sizeof(ushort) = 2 bytes)
    public nint HiddenState;    // [seqLen, hiddenSize]
    public nint Residual;       // [seqLen, hiddenSize]
    public nint NormOutput;     // [seqLen, hiddenSize]
    public nint Q;              // [seqLen, numHeads * headDim]
    public nint K;              // [seqLen, numKvHeads * headDim]
    public nint V;              // [seqLen, numKvHeads * headDim]
    public nint AttnOutput;     // [seqLen, numHeads * headDim]
    public nint FfnGate;        // [seqLen, intermediateSize]
    public nint FfnUp;          // [seqLen, intermediateSize]
    public nint SiluOutput;     // [seqLen, intermediateSize]

    // Optional high-precision activation buffers. Used by correctness paths
    // where cumulative FP16 activation truncation dominates real-model parity.
    public nint HiddenStateF32;  // [seqLen, hiddenSize]
    /// <summary>FP32 residual stream [seqLen, hiddenSize]. Used by high-precision F32 paths
    /// (e.g. Gemma) and by BitNet, whose residual magnitude can exceed FP16's ~65504 ceiling.</summary>
    public nint ResidualF32;     // [seqLen, hiddenSize]
    public nint NormOutputF32;   // [seqLen, hiddenSize]
    public nint QF32;            // [seqLen, numHeads * headDim]
    public nint KF32;            // [seqLen, numKvHeads * headDim]
    public nint VF32;            // [seqLen, numKvHeads * headDim]
    public nint AttnOutputF32;   // [seqLen, numHeads * headDim]
    public nint FfnGateF32;      // [seqLen, intermediateSize]
    public nint FfnUpF32;        // [seqLen, intermediateSize]
    public nint SiluOutputF32;   // [seqLen, intermediateSize]

    // Fused-projection scratches — written by a single packed quantized GEMV
    // when the layer has CudaLayerWeights.QkvPacked / GateUpPacked set.
    // Decode-only: only safe when seqLen==1 because consumers downstream
    // (RoPE, KV update, attention, SwiGLU) read each slice with the per-tensor
    // stride, not the packed (n_q+2*n_kv) / (2*intermediate) stride.
    public nint QkvPacked;      // [n_q + 2 * n_kv] (seqLen=1 decode only)
    public nint GateUpPacked;   // [2 * intermediateSize] (seqLen=1 decode only)

    // Logits — FP16 on device, then converted to FP32
    public nint LogitsF16;      // [vocabSize] FP16
    public nint LogitsF32;      // [vocabSize] FP32

    // General-purpose FP16 scratch buffer
    public nint GemmOutputF16;

    // I2_S W2A8 decode scratch. Activations are quantized per token on GPU.
    public nint A8Input;        // int8 [max input dim]
    public nint A8InvScale;     // float [1]
    public nint A8OutputF32;    // float [max non-LM-head projection output dim]

    // On-the-fly dequantization scratch: holds one projection's FP16 weights
    // for cuBLAS GEMM. Sized for the largest projection (max of Gate/Up/Down/Q/O).
    // Reused across all cuBLAS calls — safe because all ops are on the same stream.
    // Allocated on first use (#1211): a model whose projections all run in place (Q4_1 / Q4_K / Q8_0 ... kernels)
    // never reads them, and they cost 72 MiB on Flint.
    private nint _dequantScratch;
    private nint _dequantScratchF32;
    private readonly long _maxProjectionElements;

    /// <summary>FP16 dequant target for the largest projection, allocated on first use.</summary>
    public nint DequantScratch => _dequantScratch != 0 ? _dequantScratch
        : _dequantScratch = AllocDeviceAnyCapture(_maxProjectionElements * sizeof(ushort), "FP16 weight dequant scratch");

    /// <summary>
    /// Bytes the lazily allocated dequant scratch will still take on first use (#1833): the FP16 target, plus the F32 one when
    /// this state carries F32 activations. A planner sizing a context-length allocation (the paged KV pool) must leave room for
    /// it: on Windows a later allocation past dedicated VRAM is backed by shared system memory, and the FP16 dequant + cuBLAS
    /// prefill then streams every projection's weights across PCIe.
    /// </summary>
    public long PendingLazyScratchBytes
        => (_dequantScratch != 0 ? 0 : _maxProjectionElements * sizeof(ushort))
           + (!_f32Activations || _dequantScratchF32 != 0 ? 0 : _maxProjectionElements * sizeof(float));

    /// <summary>
    /// What a state of the same shape built with <paramref name="f32Activations"/> adds to this one's <see cref="PendingLazyScratchBytes"/> and
    /// <see cref="ActivationBytesPerToken"/> (#2538): the F32 dequant scratch, and per token the F32 residual plus the F32 activation twins.
    /// Lets the auto split charge the whole-model host (<see cref="CudaTransformerModel"/>) without building its state. Zero when this state
    /// already has what the other would.
    /// </summary>
    /// <param name="f32Activations">Whether the other state carries the F32 activation twins.</param>
    /// <param name="useFp32Residual">Whether the other state keeps the F32 residual.</param>
    /// <returns>Extra fixed bytes and extra bytes per token of capacity.</returns>
    internal (long LazyBytes, long BytesPerToken) ExtraOver(bool f32Activations, bool useFp32Residual)
        => ExtraOver(_hiddenSize, _numHeads, _numKvHeads, _headDim, _intermediateSize, _maxProjectionElements,
            _f32Activations, _useFp32Residual, f32Activations, useFp32Residual);

    /// <summary>Pure form of <see cref="ExtraOver(bool, bool)"/> (unit-testable without a device).</summary>
    internal static (long LazyBytes, long BytesPerToken) ExtraOver(int hiddenSize, int numHeads, int numKvHeads, int headDim, int intermediateSize,
        long maxProjectionElements, bool haveF32Activations, bool haveFp32Residual, bool wantF32Activations, bool wantFp32Residual)
    {
        long q = (long)numHeads * headDim, kv = (long)numKvHeads * headDim;
        long lazy = wantF32Activations && !haveF32Activations ? maxProjectionElements * sizeof(float) : 0;
        long perToken = 0;
        if ((wantF32Activations || wantFp32Residual) && !(haveF32Activations || haveFp32Residual)) perToken += (long)hiddenSize * sizeof(float);
        if (wantF32Activations && !haveF32Activations) perToken += (2L * hiddenSize + 2 * q + 2 * kv + 3L * intermediateSize) * sizeof(float);
        return (lazy, perToken);
    }

    /// <summary>
    /// Device bytes <see cref="EnsureCapacity"/> allocates per token of capacity (#1833), mirroring its buffer list, so a planner
    /// can charge a prompt's activation growth against free VRAM. Excludes the fixed-size buffers and the power-of-two rounding.
    /// </summary>
    public long ActivationBytesPerToken
    {
        get
        {
            long q = (long)_numHeads * _headDim, kv = (long)_numKvHeads * _headDim;
            long fp16 = 3L * _hiddenSize + 2 * q + 2 * kv + 3L * _intermediateSize
                        + Math.Max(Math.Max(q, _intermediateSize), _hiddenSize)   // GemmOutputF16
                        + LoraRankCapacity;
            long bytes = fp16 * sizeof(ushort) + 2 * sizeof(int);               // + token ids / positions
            if (_f32Activations || _useFp32Residual) bytes += (long)_hiddenSize * sizeof(float);
            if (_f32Activations) bytes += (2L * _hiddenSize + 2 * q + 2 * kv + 3L * _intermediateSize) * sizeof(float);
            if (CudaKernels.MmqBatchedMinSeqLen != int.MaxValue) bytes += PreQ8_1ScratchBytes(PreQ8_1ScratchK);
            return bytes;
        }
    }

    /// <summary>Whether <see cref="DequantScratch"/> or <see cref="DequantScratchF32"/> has been allocated (tests).</summary>
    internal bool DequantScratchAllocated => _dequantScratch != 0 || _dequantScratchF32 != 0;

    /// <summary>F32 dequant / norm-weight target for the largest projection, allocated on first use.</summary>
    public nint DequantScratchF32 => _dequantScratchF32 != 0 ? _dequantScratchF32
        : _dequantScratchF32 = AllocDeviceAnyCapture(_maxProjectionElements * sizeof(float), "F32 weight dequant scratch");

    // Pre-Q8_1 input quantization scratch (single buffer per forward state, sized
    // for the largest GEMV input vector across all call sites in the model).
    // Layout: int8_t xq[K] | half dx[K/32] | half sx2[K/16]. Consumed by the MMQ
    // `_preq` GEMV kernel variants which skip Stage 1. Populated once per fused
    // projection group via LaunchQuantizeXToQ8_1, then reused across all rows
    // (eliminates the redundant Stage 1 work the on-the-fly kernels run per block).
    public nint PreQ8_1Scratch;
    public int  PreQ8_1ScratchK;        // capacity in elements (must be a multiple of 32)

    // Batched pre-Q8_1 input-quantization scratch for prefill (issue #349): holds ALL
    // seqLen activation rows quantized in one shot, feeding the batched-MMQ prefill
    // kernel. Grows with EnsureCapacity like the other per-token buffers below (unlike
    // PreQ8_1Scratch, which is a fixed one-row buffer sized once in the constructor).
    // Per-row byte count uses the same PreQ8_1ScratchBytes(k) formula as the decode
    // scratch, with k = PreQ8_1ScratchK (the largest GEMV input dim across call sites).
    public nint PreQ8_1BatchedScratch;

    // Small-S (2..CudaKernels.KQuantRows4MaxColumns rows) batched pre-Q8_1 scratch for the rows4 multi-column K-quant /
    // IQ4 GEMVs (#1316/#1375): KQuantRows4MaxColumns rows of PreQ8_1ScratchBytes(PreQ8_1ScratchK) in the
    // quantize_x_to_q8_1_batched section layout. Fixed-size (~1.2 * 8 * K bytes, 165 KB at K = 17408) and allocated
    // on first use so a model that never runs a 2..8-row forward pays nothing.
    private nint _kquantMultiScratch;

    /// <summary>Batched pre-Q8_1 scratch for the rows4 multi-column GEMVs, allocated on first use (#1316/#1375).</summary>
    public nint KQuantMultiScratch => _kquantMultiScratch != 0 ? _kquantMultiScratch
        : _kquantMultiScratch = AllocDeviceAnyCapture((long)CudaKernels.KQuantRows4MaxColumns * PreQ8_1ScratchBytes(PreQ8_1ScratchK),
            "multi-row GEMV input scratch");

    // Small device buffers for H2D copy of token IDs and positions
    public nint TokenIdsDevice; // [maxSeqLen] int32
    public nint PositionsDevice;// [maxSeqLen] int32

    // LoRA intermediate scratch: tmp[seqLen, rank] for the two-GEMV delta path.
    // Sized at capacity x LoraRankCapacity in FP16. LoraRankCapacity starts at DefaultLoraRank and follows the staged adapter's rank: EnsureLoraRank grows it at
    // staging, and the next EnsureCapacity regrow shrinks it back once the active rank is far below it. There is no rank cap (#2143).
    internal const int DefaultLoraRank = 256;
    public nint LoraTmp;        // [seqLen, LoraRankCapacity] FP16

    /// <summary>Rank columns of <see cref="LoraTmp"/> (its row stride is the adapter's rank, so the buffer must hold capacity x rank halves).</summary>
    internal int LoraRankCapacity { get; private set; } = DefaultLoraRank;

    /// <summary>Rank of the adapter last staged (<see cref="EnsureLoraRank"/>); 0 before any. Bounds the shrink at the next regrow.</summary>
    private int _activeLoraRank;

    /// <summary>
    /// The rank columns <see cref="LoraTmp"/> should hold for an adapter of <paramref name="needed"/> rank when it holds <paramref name="current"/> (#2143), with hysteresis:
    /// grow to exactly <paramref name="needed"/> when it does not fit; shrink only when <paramref name="needed"/> (floored at <paramref name="floor"/>) is below a quarter of
    /// <paramref name="current"/>, and then to that floored value; otherwise keep <paramref name="current"/>. Never below <paramref name="floor"/> (the default 256 columns,
    /// 512 B per token of capacity), so alternating adapters of ordinary ranks never reallocate. Pure, so the policy is unit-testable without a GPU.
    /// </summary>
    /// <param name="current">Columns held now.</param>
    /// <param name="needed">Rank of the active adapter (0 = none).</param>
    /// <param name="floor">Smallest column count kept.</param>
    /// <returns>The column count to hold.</returns>
    internal static int ChooseLoraRankCapacity(int current, int needed, int floor = DefaultLoraRank)
    {
        if (needed > current) return needed;
        int target = Math.Max(needed, floor);
        return target < current / 4 ? target : current;
    }

    /// <summary>Device bytes of <see cref="LoraTmp"/> at <paramref name="capacity"/> tokens and <paramref name="rankColumns"/> columns (FP16).</summary>
    /// <param name="capacity">Token capacity.</param>
    /// <param name="rankColumns">Rank columns.</param>
    /// <returns>Bytes.</returns>
    internal static long LoraTmpBytes(int capacity, int rankColumns) => (long)capacity * rankColumns * sizeof(ushort);

    /// <summary>
    /// Makes <see cref="LoraTmp"/> hold an adapter of <paramref name="rank"/> (#2143). Called when an adapter is staged, before its factors are uploaded, never inside a
    /// forward or a graph capture (no graph is captured while an adapter is active). A growth is admitted against free VRAM (#1848) and allocated BEFORE the old buffer is
    /// freed, so a refusal (<see cref="Core.Configuration.DeviceMemoryAdmissionException"/>) or a failed allocation leaves the state exactly as it was (old buffer, old
    /// capacity); only a completed swap advances <see cref="LoraRankCapacity"/>, <see cref="SequenceBytes"/> and <see cref="Generation"/>. With no sequence buffers
    /// (capacity 0) only the active rank is recorded and <see cref="EnsureCapacity"/> sizes the buffer from it (the capacity is unchanged until then). Never shrinks here: a shrink waits for the next regrow,
    /// which reallocates anyway.
    /// </summary>
    /// <param name="rank">The staged adapter's rank.</param>
    /// <exception cref="Core.Configuration.DeviceMemoryAdmissionException">The grown scratch does not fit in free VRAM.</exception>
    internal void EnsureLoraRank(int rank)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rank);
        if (rank <= LoraRankCapacity) { _activeLoraRank = rank; return; }
        if (_currentSeqLen == 0)
        {
            // Nothing allocated: only the active rank is recorded, and EnsureCapacity sizes capacity x rank from it (NextLoraColumns). LoraRankCapacity is NOT advanced here:
            // no growth was admitted or allocated yet, and a staging that is then refused must leave the columns as they were (the caller clears the active rank).
            _activeLoraRank = rank;
            return;
        }
        long oldBytes = LoraTmpBytes(_currentSeqLen, LoraRankCapacity);
        long newBytes = LoraTmpBytes(_currentSeqLen, rank);
        // Allocated while the old buffer is still live, so nothing counts as released.
        CudaAdmission.EnsureFits($"LoRA rank-{rank} delta scratch for {_currentSeqLen} tokens", newBytes,
            remedies: "Use a lower-rank adapter, a shorter prompt, or free GPU memory");
        nint grown = AllocDevice(newBytes);   // throws before any state changes
        if (LoraTmp != 0) { CudaDriverApi.cuMemFree_v2(LoraTmp); AllocatedBytes -= oldBytes; }
        LoraTmp = grown;
        LoraRankCapacity = rank;
        SequenceBytes += newBytes - oldBytes;
        Generation++;
        _activeLoraRank = rank;   // only after the growth succeeded: a refused adapter must not size (or refuse) the next regrow
    }

    /// <summary>
    /// Records that the forward about to run has no adapter (#2131 review): the active rank drops to 0, so the next regrow sizes <see cref="LoraTmp"/> at the default
    /// columns again instead of a previous large adapter's (base-only traffic gives the columns back, and a base request is never refused for an adapter's scratch).
    /// </summary>
    internal void NoteNoActiveAdapter() => _activeLoraRank = 0;

    /// <summary>The rank of the adapter last staged successfully, 0 when the last forward had none (test seam).</summary>
    internal int ActiveLoraRank => _activeLoraRank;

    private readonly bool _useFp32Residual;
    private readonly bool _f32Activations;

    /// <summary>Creates the scratch for a model's forward.</summary>
    /// <param name="hiddenSize">Model hidden size.</param>
    /// <param name="numHeads">Query heads.</param>
    /// <param name="numKvHeads">KV heads (the larger of the layer types).</param>
    /// <param name="headDim">Head dim (the larger of the layer types).</param>
    /// <param name="intermediateSize">Dense FFN width.</param>
    /// <param name="vocabSize">Vocabulary size.</param>
    /// <param name="useFp32Residual">Keep <see cref="ResidualF32"/> (BitNet) even without the F32 activations.</param>
    /// <param name="f32Activations">
    /// Allocate the F32 shadow of every activation (<see cref="HiddenStateF32"/> ... <see cref="SiluOutputF32"/>). Only the
    /// Gemma, high-precision I-quant and pipeline forwards read them; the FP16 forward passes false and saves twice the
    /// FP16 activations' size (#1211, rule 1 of #1107).
    /// </param>
    public CudaForwardState(int hiddenSize, int numHeads, int numKvHeads, int headDim,
                              int intermediateSize, int vocabSize, bool useFp32Residual = false,
                              bool f32Activations = true)
    {
        _useFp32Residual = useFp32Residual;
        _f32Activations = f32Activations;
        _hiddenSize = hiddenSize;
        _numHeads = numHeads;
        _numKvHeads = numKvHeads;
        _headDim = headDim;
        _intermediateSize = intermediateSize;
        _vocabSize = vocabSize;
        _currentSeqLen = 0;

        // Logits are fixed-size (only last token)
        LogitsF16 = AllocDevice((long)vocabSize * sizeof(ushort));
        LogitsF32 = AllocDevice((long)vocabSize * sizeof(float));

        // Dequant scratch: sized for the largest per-layer projection in FP16.
        // Used for on-the-fly dequantization of quantized weights before cuBLAS GEMM.
        _maxProjectionElements = Math.Max(
            (long)Math.Max(numHeads * headDim, numKvHeads * headDim) * hiddenSize,
            (long)intermediateSize * hiddenSize);

        // Fused decode scratches (seqLen=1 only). Sized once — tiny.
        long qkvPackedFp16Bytes = (long)(numHeads * headDim + 2 * numKvHeads * headDim) * sizeof(ushort);
        long gateUpPackedFp16Bytes = (long)(2 * intermediateSize) * sizeof(ushort);
        QkvPacked = AllocDevice(qkvPackedFp16Bytes);
        GateUpPacked = AllocDevice(gateUpPackedFp16Bytes);

        // Pre-Q8_1 scratch: sized for the largest GEMV input vector.
        // Inputs are: hidden (Q/K/V/Gate/Up/LmHead read NormOutput), intermediate (Down reads SiluOutput),
        // num_q*head_dim (O reads AttnOutput). Take the max and round up to a 32-element multiple.
        int preQ8K = Math.Max(hiddenSize, Math.Max(intermediateSize, numHeads * headDim));
        preQ8K = ((preQ8K + 31) / 32) * 32;
        PreQ8_1ScratchK = preQ8K;
        PreQ8_1Scratch = AllocDevice(PreQ8_1ScratchBytes(preQ8K));

        int maxA8Input = Math.Max(hiddenSize, intermediateSize);
        int maxA8Output = Math.Max(hiddenSize, intermediateSize);
        A8Input = AllocDevice(maxA8Input);
        A8InvScale = AllocDevice(sizeof(float));
        A8OutputF32 = AllocDevice((long)maxA8Output * sizeof(float));

        // Initial allocation for decode (seqLen=1)
        EnsureCapacity(1);
    }

    /// <summary>
    /// Upper bound on the power-of-two rounding of <see cref="EnsureCapacity"/> (#1848): the model's served context. Rounding a
    /// 10K-token prompt up to 16K costs ~0.9 GB on an 8B model that no context fit counted. Default: unbounded.
    /// </summary>
    internal int CapacityCap { get; set; } = int.MaxValue;

    /// <summary>Device bytes the per-token sequence buffers currently hold (#1848).</summary>
    internal long SequenceBytes { get; private set; }

    /// <summary>
    /// Device bytes the per-token sequence buffers take at <paramref name="capacity"/> tokens (#1848): exactly what
    /// <see cref="EnsureCapacity"/> allocates, from the same buffer list.
    /// </summary>
    /// <param name="capacity">Capacity in tokens.</param>
    /// <returns>Bytes.</returns>
    internal long SequenceBytesAt(int capacity) => SequenceBuffers(capacity, NextLoraColumns, allocate: false);

    /// <summary>LoRA columns the next regrow allocates (#2143): <see cref="ChooseLoraRankCapacity"/> of the held columns and the active rank.</summary>
    private int NextLoraColumns => ChooseLoraRankCapacity(LoraRankCapacity, _activeLoraRank);

    /// <summary>
    /// Ensures all scratch buffers are large enough for <paramref name="seqLen"/> tokens.
    /// Uses power-of-2 growth to amortize reallocation cost.
    /// </summary>
    /// <remarks>
    /// #1848: the growth is admitted against free VRAM (the buffers it replaces count as free) BEFORE the old buffers are released,
    /// so a refusal leaves the state intact at its old capacity. When the power-of-two capacity does not fit but the exact one does,
    /// the exact one is taken.
    /// </remarks>
    /// <exception cref="Core.Configuration.DeviceMemoryAdmissionException">Not even the exact capacity fits.</exception>
    public void EnsureCapacity(int seqLen)
    {
        if (seqLen <= _currentSeqLen)
            return;

        long held = SequenceBytes;
        int loraColumns = NextLoraColumns;   // #2143: a regrow also drops the LoRA columns a far larger, no longer active adapter left behind
        int newCapacity = ChooseCapacity(seqLen, CapacityCap, c => SequenceBuffers(c, loraColumns, allocate: false),
            bytes => CudaAdmission.TryFit(bytes, out _, releasedBytes: held));
        if (newCapacity < 0)
        {
            CudaAdmission.EnsureFits($"forward scratch for a {seqLen}-token forward pass", SequenceBuffers(seqLen, loraColumns, allocate: false),
                releasedBytes: held,
                remedies: "Bound it with --prefill-chunk-size (e.g. 1024), shorten the prompt, or free GPU memory");
            newCapacity = seqLen;   // admitted on the re-check (free memory moved): exact size
        }

        FreeSequenceBuffers();
        Generation++;
        LoraRankCapacity = loraColumns;
        SequenceBytes = SequenceBuffers(newCapacity, loraColumns, allocate: true);
        _currentSeqLen = newCapacity;
    }

    /// <summary>
    /// The capacity a growth to <paramref name="seqLen"/> takes (#1848): the power of two at or above it (capped at
    /// <paramref name="cap"/>, never below <paramref name="seqLen"/>) when that fits, else <paramref name="seqLen"/> itself when that
    /// fits, else -1. Pure, so the choice is unit-testable without a GPU.
    /// </summary>
    /// <param name="seqLen">Tokens the forward needs.</param>
    /// <param name="cap">Upper bound on the rounding (the served context).</param>
    /// <param name="bytesAt">Device bytes at a capacity.</param>
    /// <param name="fits">Whether that many bytes are admitted.</param>
    /// <returns>The capacity, or -1 when nothing fits.</returns>
    internal static int ChooseCapacity(int seqLen, int cap, Func<int, long> bytesAt, Func<long, bool> fits)
    {
        int rounded = (int)Math.Min(BitOperations.RoundUpToPowerOf2((uint)seqLen), (uint)Math.Max(seqLen, cap));
        if (fits(bytesAt(rounded))) return rounded;
        if (rounded != seqLen && fits(bytesAt(seqLen))) return seqLen;
        return -1;
    }

    /// <summary>
    /// The per-token sequence buffers at <paramref name="newCapacity"/>: allocates them when <paramref name="allocate"/>, else only
    /// adds up their sizes (one list, so the admission and the allocation cannot drift apart).
    /// </summary>
    private long SequenceBuffers(int newCapacity, int loraColumns, bool allocate)
    {
        long total = 0;
        nint A(long bytes)
        {
            total += bytes;
            return allocate ? AllocDevice(bytes) : 0;
        }

        int half = sizeof(ushort); // FP16 = 2 bytes

        // All activation buffers are FP16 — per GPU.md spec for memory-bandwidth-optimal inference.
        // Only LogitsF32 (output to host) stays FP32.
        nint hiddenState = A((long)newCapacity * _hiddenSize * half);
        nint residual = A((long)newCapacity * _hiddenSize * half);
        nint normOutput = A((long)newCapacity * _hiddenSize * half);
        nint q = A((long)newCapacity * _numHeads * _headDim * half);
        nint k = A((long)newCapacity * _numKvHeads * _headDim * half);
        nint v = A((long)newCapacity * _numKvHeads * _headDim * half);
        nint attnOutput = A((long)newCapacity * _numHeads * _headDim * half);
        nint ffnGate = A((long)newCapacity * _intermediateSize * half);
        nint ffnUp = A((long)newCapacity * _intermediateSize * half);
        nint siluOutput = A((long)newCapacity * _intermediateSize * half);
        nint residualF32 = 0, hiddenStateF32 = 0, normOutputF32 = 0, qF32 = 0, kF32 = 0, vF32 = 0, attnOutputF32 = 0,
             ffnGateF32 = 0, ffnUpF32 = 0, siluOutputF32 = 0, preQ8Batched = 0;
        if (_f32Activations || _useFp32Residual)
            residualF32 = A((long)newCapacity * _hiddenSize * sizeof(float));
        if (_f32Activations)
        {
            hiddenStateF32 = A((long)newCapacity * _hiddenSize * sizeof(float));
            normOutputF32 = A((long)newCapacity * _hiddenSize * sizeof(float));
            qF32 = A((long)newCapacity * _numHeads * _headDim * sizeof(float));
            kF32 = A((long)newCapacity * _numKvHeads * _headDim * sizeof(float));
            vF32 = A((long)newCapacity * _numKvHeads * _headDim * sizeof(float));
            attnOutputF32 = A((long)newCapacity * _numHeads * _headDim * sizeof(float));
            ffnGateF32 = A((long)newCapacity * _intermediateSize * sizeof(float));
            ffnUpF32 = A((long)newCapacity * _intermediateSize * sizeof(float));
            siluOutputF32 = A((long)newCapacity * _intermediateSize * sizeof(float));
        }
        // General scratch: must fit largest projection output or LM head logits
        long maxPerLayer = (long)newCapacity * Math.Max(Math.Max(_numHeads * _headDim, _intermediateSize), _hiddenSize);
        long maxLmHead = _vocabSize;
        nint gemmOutputF16 = A(Math.Max(maxPerLayer, maxLmHead) * half);
        nint tokenIds = A((long)newCapacity * sizeof(int));
        nint positions = A((long)newCapacity * sizeof(int));
        nint loraTmp = A(LoraTmpBytes(newCapacity, loraColumns));
        // Only allocate the batched-MMQ prefill scratch when the dispatcher gate can actually
        // fire (issue #349/#367): at the shipped default (MmqBatchedMinSeqLen=int.MaxValue) the
        // buffer would otherwise sit allocated-but-unreadable for every model, CPU or GPU-bound,
        // costing real VRAM (~30-478 MB depending on context/model size) for zero benefit — the
        // exact unconditional-EnsureCapacity failure mode documented in issue #188. newCapacity is
        // always >= seqLen (power-of-2 rounded), so this guard can only under-allocate relative to
        // MmqBatchedMinSeqLen, never leave a live dispatch path pointing at a smaller-than-needed
        // buffer; see CudaTransformerModel.Project's PreQ8_1BatchedScratch != 0 check for the
        // complementary guard covering the case where MmqBatchedMinSeqLen is lowered after this
        // allocation decision was made.
        if (newCapacity >= CudaKernels.MmqBatchedMinSeqLen)
            preQ8Batched = A((long)newCapacity * PreQ8_1ScratchBytes(PreQ8_1ScratchK));

        if (allocate)
        {
            HiddenState = hiddenState; Residual = residual; NormOutput = normOutput;
            Q = q; K = k; V = v; AttnOutput = attnOutput;
            FfnGate = ffnGate; FfnUp = ffnUp; SiluOutput = siluOutput;
            ResidualF32 = residualF32; HiddenStateF32 = hiddenStateF32; NormOutputF32 = normOutputF32;
            QF32 = qF32; KF32 = kF32; VF32 = vF32; AttnOutputF32 = attnOutputF32;
            FfnGateF32 = ffnGateF32; FfnUpF32 = ffnUpF32; SiluOutputF32 = siluOutputF32;
            GemmOutputF16 = gemmOutputF16; TokenIdsDevice = tokenIds; PositionsDevice = positions; LoraTmp = loraTmp;
            PreQ8_1BatchedScratch = preQ8Batched;
        }
        return total;
    }

    private nint AllocDevice(long bytes)
    {
        CudaDriverApi.cuMemAlloc_v2(out nint ptr, (nuint)bytes).ThrowOnError();
        AllocatedBytes += bytes;
        return ptr;
    }

    /// <summary>
    /// Allocates even while this thread's stream is being captured (a lazily allocated buffer may first be needed inside a
    /// decode-graph capture): switches the thread to relaxed capture mode for the call. The allocation is not a graph node.
    /// </summary>
    private nint AllocDeviceAnyCapture(long bytes, string what)
    {
        uint mode = CudaDriverApi.CU_STREAM_CAPTURE_MODE_RELAXED;
        CudaDriverApi.cuThreadExchangeStreamCaptureMode(ref mode).ThrowOnError();
        try
        {
            // #1848: admitted like every runtime-sized allocation, inside the relaxed capture mode the allocation itself needs.
            CudaAdmission.EnsureFits(what, bytes, remedies: "Free GPU memory or use a smaller model");
            return AllocDevice(bytes);
        }
        finally
        {
            CudaDriverApi.cuThreadExchangeStreamCaptureMode(ref mode).ThrowOnError();
        }
    }

    private void FreeIfNonZero(ref nint ptr)
    {
        if (ptr != 0)
        {
            CudaDriverApi.cuMemFree_v2(ptr);
            ptr = 0;
        }
    }

    private void FreeSequenceBuffers()
    {
        FreeIfNonZero(ref HiddenState);
        FreeIfNonZero(ref Residual);
        FreeIfNonZero(ref NormOutput);
        FreeIfNonZero(ref Q);
        FreeIfNonZero(ref K);
        FreeIfNonZero(ref V);
        FreeIfNonZero(ref AttnOutput);
        FreeIfNonZero(ref FfnGate);
        FreeIfNonZero(ref FfnUp);
        FreeIfNonZero(ref SiluOutput);
        FreeIfNonZero(ref HiddenStateF32);
        FreeIfNonZero(ref ResidualF32);
        FreeIfNonZero(ref NormOutputF32);
        FreeIfNonZero(ref QF32);
        FreeIfNonZero(ref KF32);
        FreeIfNonZero(ref VF32);
        FreeIfNonZero(ref AttnOutputF32);
        FreeIfNonZero(ref FfnGateF32);
        FreeIfNonZero(ref FfnUpF32);
        FreeIfNonZero(ref SiluOutputF32);
        FreeIfNonZero(ref GemmOutputF16);
        FreeIfNonZero(ref TokenIdsDevice);
        FreeIfNonZero(ref PositionsDevice);
        FreeIfNonZero(ref LoraTmp);
        FreeIfNonZero(ref PreQ8_1BatchedScratch);
        AllocatedBytes -= SequenceBytes;   // AllocatedBytes is what is live (ComputeMemoryBytes), not a running total of every allocation
        SequenceBytes = 0;
    }

    public void Dispose()
    {
        FreeSequenceBuffers();
        FreeIfNonZero(ref LogitsF16);
        FreeIfNonZero(ref LogitsF32);
        FreeIfNonZero(ref _dequantScratch);
        FreeIfNonZero(ref _dequantScratchF32);
        FreeIfNonZero(ref QkvPacked);
        FreeIfNonZero(ref GateUpPacked);
        FreeIfNonZero(ref PreQ8_1Scratch);
        FreeIfNonZero(ref _kquantMultiScratch);
        PreQ8_1ScratchK = 0;
        FreeIfNonZero(ref A8Input);
        FreeIfNonZero(ref A8InvScale);
        FreeIfNonZero(ref A8OutputF32);
        _currentSeqLen = 0;
    }

    /// <summary>
    /// Total bytes required for the pre-Q8_1 scratch buffer holding a vector of <paramref name="k"/> elements.
    /// Layout: int8_t xq[k] | half dx[k/32] | half sx2[k/16].
    /// </summary>
    /// <remarks>k must be a multiple of 32 (pre-quant kernel chunks 32 elements at a time).</remarks>
    public static long PreQ8_1ScratchBytes(int k)
    {
        // xq: k bytes, dx: (k/32) halves = k/16 bytes, sx2: (k/16) halves = k/8 bytes.
        // Total: k + k/16 + k/8 = k * (1 + 0.0625 + 0.125) = k * 1.1875.
        return (long)k + ((long)k / 16) + ((long)k / 8);
    }
}
