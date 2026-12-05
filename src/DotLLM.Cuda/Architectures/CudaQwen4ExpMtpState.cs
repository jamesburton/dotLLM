using DotLLM.Core.Models;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Per-sequence state of the CUDA qwen4exp MTP draft head (issue #2185): the head's own dense K/V cells (F16, device resident, grown lazily),
/// the head's input residual for the next draft step (<c>Pending</c>, one 4-stream residual row BEFORE the head mixer), the trunk residual of the
/// last absorbed position (<c>Carry</c>, the <c>R_{p-1}</c> the next absorb pairs its first token with, #469) and the trunk residual rows of the
/// last forward (<c>Captured</c>) that <see cref="SeedFromCapturedRow"/> picks from.
/// </summary>
/// <remarks>
/// <para>Every residual row is stored in the trunk's residual element type (BF16 compact, F32 only in the reference arm), so seeding is a plain
/// device-to-device copy and nothing visits the host. The head's K/V cells are F16: <c>2 * numKvHeads * headDim * 2</c> bytes per position
/// (2 KiB on Qwen4-35B-A3B). A q8_0 head KV would halve that, which at a served context of 8192 is 8 MiB: not worth a kernel (precision rule 1
/// asks to evaluate it; the arithmetic is in docs/SPECULATIVE.md).</para>
/// <para>The cell numbering is the CPU oracle's (<see cref="Qwen4ExpMtpState"/>): the head predicts the token at position <c>p + 1</c> from the pair
/// <c>(R_{p-1}, token_p)</c>, its K/V cell is <c>p - 1</c>, and a sequence of <c>n</c> absorbed tokens holds <c>max(n - 1, 0)</c> cells.</para>
/// </remarks>
public sealed class CudaQwen4ExpMtpState : IMtpState
{
    /// <summary>Trunk residual rows kept after a forward (a verify batch is at most this long; a longer prefill keeps its last rows).</summary>
    internal const int CaptureRows = 32;

    private readonly CudaQwen3MoeHybridTransformerModel _owner;
    private readonly int _kvElems;
    private readonly int _rowElems;
    private readonly int _maxLength;
    private int _covered;
    private int _capacityCells;
    private bool _disposed;

    internal long RowBytes { get; }
    internal nint K { get; private set; }
    internal nint V { get; private set; }
    internal nint Pending { get; private set; }
    internal nint Carry { get; private set; }
    internal nint Captured { get; private set; }

    /// <summary>First absolute row index (within the last forward) held in <see cref="Captured"/>.</summary>
    internal int CapturedFirst { get; set; }

    /// <summary>Row count of the last forward (rows <c>[CapturedFirst, CapturedTotal)</c> are held).</summary>
    internal int CapturedTotal { get; set; }

    internal CudaQwen4ExpMtpState(CudaQwen3MoeHybridTransformerModel owner, int rowElems, long rowBytes, int kvElems, int maxLength)
    {
        _owner = owner; _rowElems = rowElems; RowBytes = rowBytes; _kvElems = kvElems; _maxLength = maxLength;
        _capacityCells = MtpKvCapacity.Initial(maxLength);
        long cellBytes = (long)kvElems * sizeof(ushort);
        try
        {
            K = owner.MtpAlloc(_capacityCells * cellBytes, "Qwen4Exp MTP head K cells");
            V = owner.MtpAlloc(_capacityCells * cellBytes, "Qwen4Exp MTP head V cells");
            Pending = owner.MtpAlloc(rowBytes, "Qwen4Exp MTP head pending row");
            Carry = owner.MtpAlloc(rowBytes, "Qwen4Exp MTP head carry row");
            Captured = owner.MtpAlloc(rowBytes * CaptureRows, "Qwen4Exp MTP head captured rows");
            // Start defined, not garbage: a first draft step on a sequence whose prefill never ran (tests) reads these.
            CudaDriverApi.cuMemsetD8_v2(Pending, 0, (nuint)rowBytes).ThrowOnError();
            CudaDriverApi.cuMemsetD8_v2(Carry, 0, (nuint)rowBytes).ThrowOnError();
        }
        catch { FreeAll(); throw; }
    }

    /// <inheritdoc/>
    public int CurrentLength => _covered;

    /// <summary>Longest sequence, in positions, the head can hold.</summary>
    public int MaxLength => _maxLength;

    /// <inheritdoc/>
    /// <remarks>The captured rows live on the device; use <see cref="DownloadCapturedRow"/> to read one.</remarks>
    public ReadOnlySpan<float> CapturedHiddenRows => ReadOnlySpan<float>.Empty;

    /// <inheritdoc/>
    public int CapturedRowCount => CapturedTotal;

    /// <inheritdoc/>
    public int HiddenSize => _rowElems;

    /// <summary>Head K/V cells currently held (<c>max(CurrentLength - 1, 0)</c>).</summary>
    public int CellCount => Math.Max(_covered - 1, 0);

    /// <summary>Resident device bytes of the state.</summary>
    public long Bytes => 2L * _capacityCells * _kvElems * sizeof(ushort) + RowBytes * (2 + CaptureRows);

    /// <inheritdoc/>
    public void Rollback(int length)
    {
        ThrowIfDisposed();
        if (length < 0 || length > _covered) throw new ArgumentOutOfRangeException(nameof(length));
        _covered = length;   // cells beyond length - 1 are simply never read again (attention is bounded by each row's own cell position)
    }

    /// <inheritdoc/>
    public void SeedFromCapturedRow(int rowIndex)
    {
        ThrowIfDisposed();
        if (rowIndex < CapturedFirst || rowIndex >= CapturedTotal)
            throw new ArgumentOutOfRangeException(nameof(rowIndex),
                $"rowIndex {rowIndex} out of range [{CapturedFirst}, {CapturedTotal}): the last trunk forward did not carry this state, or the row was not kept.");
        _owner.MtpSeed(this, rowIndex - CapturedFirst);
    }

    /// <summary>Test / diagnostic: the captured trunk residual row <paramref name="rowIndex"/> (absolute index within the last forward), widened to F32.</summary>
    public float[] DownloadCapturedRow(int rowIndex)
    {
        if (rowIndex < CapturedFirst || rowIndex >= CapturedTotal) throw new ArgumentOutOfRangeException(nameof(rowIndex));
        return _owner.MtpDownloadRow(Captured + (nint)((long)(rowIndex - CapturedFirst) * RowBytes));
    }

    /// <summary>Test / diagnostic: the head's K row of cell <paramref name="cell"/> (all KV heads), widened from F16.</summary>
    public float[] DownloadKCell(int cell) => _owner.MtpDownloadCell(K, cell, _kvElems);

    /// <summary>Test / diagnostic: the pending row (the next draft step's input residual), widened to F32.</summary>
    public float[] DownloadPending() => _owner.MtpDownloadRow(Pending);

    /// <summary>Test / diagnostic: the carry row, widened to F32.</summary>
    public float[] DownloadCarry() => _owner.MtpDownloadRow(Carry);

    internal void MarkCovered(int position) => _covered = position + 1;
    internal void SetCovered(int length) => _covered = length;

    /// <summary>Grows the K/V cells to hold <paramref name="cells"/> (copying the live ones); admitted against free device memory.</summary>
    internal void EnsureCells(int cells)
    {
        if (cells <= _capacityCells) return;
        int next = MtpKvCapacity.Next(_capacityCells, cells, _maxLength);
        long cellBytes = (long)_kvElems * sizeof(ushort);
        long live = (long)Math.Max(Math.Min(_covered - 1, _capacityCells), 0) * cellBytes;
        nint nk = 0, nv = 0;
        try
        {
            nk = _owner.MtpAlloc((long)next * cellBytes, "Qwen4Exp MTP head K cells (growth)");
            nv = _owner.MtpAlloc((long)next * cellBytes, "Qwen4Exp MTP head V cells (growth)");
            _owner.MtpCopy(nk, K, live);
            _owner.MtpCopy(nv, V, live);
            _owner.MtpSync();
        }
        catch
        {
            if (nk != 0) CudaDriverApi.cuMemFree_v2(nk);
            if (nv != 0) CudaDriverApi.cuMemFree_v2(nv);
            throw;
        }
        CudaDriverApi.cuMemFree_v2(K); CudaDriverApi.cuMemFree_v2(V);
        K = nk; V = nv; _capacityCells = next;
    }

    internal void BeginAbsorb(int firstPosition, int count)
    {
        ThrowIfDisposed();
        if (_covered > firstPosition) Rollback(firstPosition);
        else if (_covered < firstPosition)
            throw new InvalidOperationException(
                $"MTP absorb at position {firstPosition} but the head only covers {_covered} positions. Every trunk forward of the " +
                "sequence must pass the MTP state so the head absorbs it (prefill included).");
        if ((long)firstPosition + count > _maxLength)
            throw new InvalidOperationException(
                $"CudaQwen4ExpMtpState covers {_maxLength} positions; absorbing [{firstPosition}, {firstPosition + count}) exceeds it. " +
                "Create the state with CreateMtpState(maxSequenceLength) covering the whole sequence.");
    }

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(nameof(CudaQwen4ExpMtpState)); }

    private void FreeAll()
    {
        foreach (nint p in new[] { K, V, Pending, Carry, Captured })
            if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        K = V = Pending = Carry = Captured = 0;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_owner.MtpMakeCurrent()) FreeAll();   // a disposed model has already destroyed the context (and with it these buffers)
    }
}
