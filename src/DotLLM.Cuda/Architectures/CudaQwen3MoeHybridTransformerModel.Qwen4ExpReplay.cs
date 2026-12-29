using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Read-only speculative verify + replay on the CUDA qwen4exp trunk (#2291, the CUDA twin of the Vulkan #2379 and of the dense hybrid's #1194).
/// </summary>
/// <remarks>
/// <para>
/// A verify forward (<see cref="ForwardWithRecurrentSnapshots"/>) leaves the GDN state and conv window untouched: per GDN layer it records each row's scan inputs (k | v | g | beta, F32) and the
/// ConvInput rows every row's conv window lies in. A rollback to row r (<see cref="RestoreRecurrentStateToRow"/>) replays rows 0..r into the live state in place
/// (<c>gdn_scan_replay_f32_d128</c>, bit-identical to the scan); with no rollback the next forward (or checkpoint) replays every row first. No copy of the recurrent state exists, so the
/// ~113 MiB checkpoint and the second (replay) forward of the checkpoint path are gone.
/// </para>
/// <para>
/// The two small states that advance inside the verify are rolled back by recomputation from kilobytes of record, with the same kernels the forward used:
/// the QSA indexer (the pre-verify partial-block tail and the chunk's raw keys; the tail after row r is <c>q4e_idx_tail</c> over the first r+1 raw rows and the count is
/// <c>first + r + 1</c>; pooled blocks are position-addressed, a block completed by a rejected row is never read and is rewritten when its last row is re-forwarded) and the n-gram (PLE)
/// branch (the host hash window per row; the device conv history is rows [r+1, r+1+hist) of [pre-verify history ; normed rows], which is <c>q4e_ple_hist</c> from the buffer the verify
/// did not write).
/// </para>
/// </remarks>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel
{
    /// <summary>Test seam (mutants, #2291): a deliberately wrong commit / restore; <see cref="ReplayMutant.None"/> in production.</summary>
    internal enum ReplayMutant
    {
        None,
        /// <summary>The replay forgets the last accepted row.</summary>
        SkipLastAccepted,
        /// <summary>The replay also applies the first rejected row.</summary>
        ReplayRejected,
        /// <summary>The conv window is taken after the wrong row.</summary>
        ConvFromWrongRow,
        /// <summary>The verify scan writes the live state (<c>write_state</c> stuck on), so the replay runs on top of an already advanced state.</summary>
        VerifyWritesState,
        /// <summary>The indexer tail is rebuilt from one row too many (the full verify chunk).</summary>
        IndexerTailFullChunk,
        /// <summary>The indexer token count is left where the verify put it.</summary>
        IndexerCountNotRestored,
        /// <summary>The device n-gram conv history is rebuilt one row off.</summary>
        PleHistOffByOne,
        /// <summary>The n-gram hash window is left where the verify put it.</summary>
        PleWindowNotRestored,
    }

    /// <summary>Test seam (#2291): see <see cref="ReplayMutant"/>.</summary>
    internal ReplayMutant ReplayMutation { get; set; }

    /// <summary>Switch (#2291): <c>DOTLLM_CUDA_Q4E_READONLY_VERIFY=0</c> (or setting this false) keeps the checkpoint + replay-forward rollback.</summary>
    internal static bool ReadOnlyVerifyEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_CUDA_Q4E_READONLY_VERIFY") != "0";

    private nint _rowRec;
    private nint _rowSnapConv;
    private int _rowSnapCapacity;
    private int _rowSnapshotRequestRows;   // > 0 only while ForwardWithRecurrentSnapshots runs
    private int _rowSnapshotValidRows;     // rows the last such forward recorded and not yet committed; 0 = none
    private int _rowSnapshotBase;          // position of the verify's first row
    private nint[]? _ixRecPre, _ixRecKeys; // per layer: the pre-verify tail and the chunk's raw keys
    private int[]? _ixRecFirst;            // per layer: the indexer's token count before the verify
    private int _ixRecKeyCapacity;
    private nint[]? _pleRecNormed;         // per n-gram layer: the verify's normed rows (the stage arena's copy is overwritten by later stages)

    private const int RowRecK = 0, RowRecV = 1, RowRecG = 2, RowRecBeta = 3;

    private int RowRecFloatsPerRow => _gdn.NKHead * _gdn.DState + _gdn.NVHead * _gdn.DState + 2 * _gdn.NVHead;
    private int RowConvDim => (2 * _gdn.NKHead + _gdn.NVHead) * _gdn.DState;
    private int RowSnapConvRows(int rows) => _gdn.DConv > 1 ? rows + _gdn.DConv - 2 : 0;

    private int RowRecWidth(int kind) => kind switch
    {
        RowRecK => _gdn.NKHead * _gdn.DState,
        RowRecV => _gdn.NVHead * _gdn.DState,
        _ => _gdn.NVHead,
    };

    private nint RowRecPtr(int gdnOrdinal, int kind, int row)
    {
        long off = (long)gdnOrdinal * _rowSnapCapacity * RowRecFloatsPerRow;
        for (int i = 0; i < kind; i++) off += (long)_rowSnapCapacity * RowRecWidth(i);
        return _rowRec + (nint)((off + (long)row * RowRecWidth(kind)) * sizeof(float));
    }

    private nint RowSnapshotConvPtr(int row, int gdnOrdinal)
        => _rowSnapConv + (nint)(((long)gdnOrdinal * RowSnapConvRows(_rowSnapCapacity) + row) * RowConvDim * sizeof(float));

    /// <summary>Rows the GDN layers record in the forward that is running: the verify's row count, 0 outside a read-only verify (or for a different row count: a chunked forward).</summary>
    private int GdnSnapshotRows(int seqLen)
        => _q4 is not null && _rowSnapshotRequestRows > 0 && seqLen == _rowSnapshotRequestRows ? seqLen : 0;

    /// <summary>Device bytes the replay record holds for <paramref name="rows"/> rows (scan inputs + conv rows, all GDN layers; the indexer / n-gram records are kilobytes).</summary>
    private long RowSnapshotBytes(int rows)
        => (long)_gdnCache.NumGdnLayers * ((long)rows * RowRecFloatsPerRow + (long)RowSnapConvRows(rows) * RowConvDim) * sizeof(float);

    /// <summary>Device bytes currently held by the read-only verify record (#2291): the replay inputs and the indexer rows.</summary>
    public long RecurrentRowSnapshotBytes
    {
        get
        {
            if (_rowSnapCapacity == 0) return 0;
            long bytes = RowSnapshotBytes(_rowSnapCapacity);
            if (_q4 is { } q4 && _ixRecPre is not null)
                foreach (var ix in q4.Indexers)
                    if (ix is not null) bytes += (long)(q4.IndexerBlockSize + _ixRecKeyCapacity) * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement;
            return bytes;
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Read-only verify (#2291): the verify forward leaves the GDN and conv state untouched and records what a rollback to any row rebuilds the state from (see the type remarks).
    /// Needs the register scan and the replay kernel (d_state 128); otherwise false and the decoder uses checkpoint + replay forward. <c>DOTLLM_CUDA_Q4E_READONLY_VERIFY=0</c> or
    /// <c>DOTLLM_MTP_GDN_SNAPSHOTS=0</c> force that too. Not available under a per-request state (the batched path).
    /// </remarks>
    public bool SupportsRecurrentRowSnapshots
        => ReadOnlyVerifyEnabled && _q4 is not null && _gdnCache.NumGdnLayers > 0 && _kernels.CanGdnScanMultiF32(_gdn.DState) && _kernels.HasGdnScanReplayF32
           && ReferenceEquals(_activeGdn, _gdnCache);

    /// <inheritdoc/>
    public ITensor ForwardWithRecurrentSnapshots(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, IMtpState? mtpState)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!SupportsRecurrentRowSnapshots)
            throw new NotSupportedException($"{GetType().Name}: no read-only GDN verify on this device/kernel set (SupportsRecurrentRowSnapshots=false).");
        int rows = tokenIds.Length;
        if (rows == 0) throw new ArgumentException("tokenIds must be non-empty.", nameof(tokenIds));
        _context.MakeCurrent();
        CommitPendingRows(synchronize: false);   // before the records are reused or regrown
        EnsureRowSnapshotCapacity(rows);
        _rowSnapshotRequestRows = rows;
        _rowSnapshotBase = positions[0];
        ITensor logits;
        try
        {
            logits = ForwardWithMtp(tokenIds, positions, deviceId, kvCache, adapter: null, mtpState, lastTokenLogitsOnly: false);
        }
        finally
        {
            _rowSnapshotRequestRows = 0;
        }
        _rowSnapshotValidRows = rows;
        return logits;
    }

    /// <inheritdoc/>
    public void RestoreRecurrentStateToRow(int row)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)row >= (uint)_rowSnapshotValidRows)
            throw new InvalidOperationException(
                $"No recurrent snapshot for row {row}: the last ForwardWithRecurrentSnapshots recorded {_rowSnapshotValidRows} row(s), or a later forward invalidated them.");
        if (MtpSkipRestore) return;   // test mutant (#2185): restores nothing
        int recorded = _rowSnapshotValidRows;
        _context.MakeCurrent();
        int n = ReplayMutation switch
        {
            ReplayMutant.SkipLastAccepted => row,
            ReplayMutant.ReplayRejected => Math.Min(row + 2, recorded),
            _ => row + 1,
        };
        int convRow = ReplayMutation == ReplayMutant.ConvFromWrongRow ? Math.Max(row - 1, 0) : row;
        CommitRows(n, convRow, synchronize: false);
        if (row < recorded - 1) RestoreSmallStates(row, recorded);   // the last row is the live indexer / n-gram state already
        _rowSnapshotValidRows = 0;
        _stream.Synchronize();
    }

    /// <summary>Replays every row of a not-yet-committed read-only verify into the live state (the next forward, a checkpoint).</summary>
    private void CommitPendingRows(bool synchronize)
    {
        if (_rowSnapshotValidRows > 0)
        {
            int rows = _rowSnapshotValidRows;
            _rowSnapshotValidRows = 0;
            CommitRows(rows, rows - 1, synchronize);
        }
    }

    /// <summary>Advances the untouched live GDN and conv state through the first <paramref name="rows"/> recorded rows, in place, on the model's stream; the conv window is the one after <paramref name="convRow"/>.</summary>
    private void CommitRows(int rows, int convRow, bool synchronize)
    {
        _rowSnapshotValidRows = 0;
        _context.MakeCurrent();
        nint streamH = _stream.Handle;
        long convStateBytes = (long)(_gdn.DConv - 1) * RowConvDim * sizeof(float);
        for (int l = 0; l < _gdnCache.NumGdnLayers; l++)
        {
            if (convStateBytes > 0)
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_gdnCache.GetConvStatePtr(l), RowSnapshotConvPtr(convRow, l), (nuint)convStateBytes, streamH).ThrowOnError();
            if (rows <= 0) continue;
            nint stateDev = _gdnCache.GetGdnStatePtr(l);
            _kernels.LaunchGdnScanReplayF32(stateDev, stateDev, RowRecPtr(l, RowRecK, 0), RowRecPtr(l, RowRecV, 0),
                RowRecPtr(l, RowRecG, 0), RowRecPtr(l, RowRecBeta, 0), rows, _gdn.NVHead, _gdn.NKHead, _gdn.DState, streamH);
        }
        if (synchronize) _stream.Synchronize();
    }

    private void EnsureRowSnapshotCapacity(int rows)
    {
        var q4 = _q4!;
        if (rows <= _rowSnapCapacity && (_ixRecPre is not null || q4.Indexers.All(i => i is null))) return;
        int cap = Math.Max(rows, _rowSnapCapacity);
        FreeRowSnapshots();
        long gdnBytes = RowSnapshotBytes(cap);
        long ixBytes = 0;
        foreach (var ix in q4.Indexers) if (ix is not null) ixBytes += (long)(q4.IndexerBlockSize + cap) * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement;
        AdmitDeviceGrowth(gdnBytes + ixBytes, $"read-only verify record for a {cap}-token verify");
        int layers = _gdnCache.NumGdnLayers;
        _rowRec = AllocDevice(Math.Max((long)layers * cap * RowRecFloatsPerRow * sizeof(float), 4));
        _rowSnapConv = AllocDevice(Math.Max((long)layers * RowSnapConvRows(cap) * RowConvDim * sizeof(float), 4));
        _rowSnapCapacity = cap;
        _pleRecNormed = new nint[q4.Indexers.Length];
        for (int i = 0; i < _pleRecNormed.Length; i++)
            if (q4.PleDev?[i] is { HistA: not 0 } pd) { AdmitDeviceGrowth((long)cap * pd.Row * sizeof(float), "n-gram rows of the read-only verify record"); _pleRecNormed[i] = AllocDevice((long)cap * pd.Row * sizeof(float)); }
        _ixRecPre = new nint[q4.Indexers.Length];
        _ixRecKeys = new nint[q4.Indexers.Length];
        _ixRecFirst = new int[q4.Indexers.Length];
        _ixRecKeyCapacity = cap;
        long tailBytes = (long)q4.IndexerBlockSize * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement;
        long keyBytes = (long)cap * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement;
        for (int i = 0; i < q4.Indexers.Length; i++)
            if (q4.Indexers[i] is not null) { _ixRecPre[i] = AllocDevice(tailBytes); _ixRecKeys[i] = AllocDevice(keyBytes); }
    }

    private void FreeRowSnapshots()
    {
        FreeIfNonZero(ref _rowRec);
        FreeIfNonZero(ref _rowSnapConv);
        if (_ixRecPre is not null)
            for (int i = 0; i < _ixRecPre.Length; i++) { FreeIfNonZero(ref _ixRecPre[i]); FreeIfNonZero(ref _ixRecKeys![i]); }
        if (_pleRecNormed is not null) for (int i = 0; i < _pleRecNormed.Length; i++) FreeIfNonZero(ref _pleRecNormed[i]);
        _pleRecNormed = null;
        _ixRecPre = null; _ixRecKeys = null; _ixRecFirst = null;
        _rowSnapCapacity = 0; _ixRecKeyCapacity = 0;
        _rowSnapshotValidRows = 0;
    }

    /// <summary>The conv windows after every row of a read-only verify: window after row t is ConvInput rows t+1 .. t+dConv-1, so all of them lie in rows 1 .. rows+dConv-2: one copy.</summary>
    private void RecordGdnConvRows(int gdnOrdinal, nint convInput, int rows, int convDim, int dConv, nint streamH)
    {
        if (dConv <= 1) return;
        CudaDriverApi.cuMemcpyDtoDAsync_v2(RowSnapshotConvPtr(0, gdnOrdinal), convInput + (nint)((long)convDim * sizeof(float)),
            (nuint)((long)RowSnapConvRows(rows) * convDim * sizeof(float)), streamH).ThrowOnError();
    }

    /// <summary>Records the scan inputs the commit replays: L2-normalised k, v, decay g and write gate beta of every row.</summary>
    private void RecordGdnScanInputs(int gdnOrdinal, nint kBuf, nint vBuf, nint gBuf, nint betaBuf, int rows, nint streamH)
    {
        (int Kind, nint Src)[] parts = [(RowRecK, kBuf), (RowRecV, vBuf), (RowRecG, gBuf), (RowRecBeta, betaBuf)];
        foreach (var (kind, src) in parts)
            CudaDriverApi.cuMemcpyDtoDAsync_v2(RowRecPtr(gdnOrdinal, kind, 0), src, (nuint)((long)rows * RowRecWidth(kind) * sizeof(float)), streamH).ThrowOnError();
    }

    /// <summary>Records one n-gram layer's normed rows (the device conv history after row r is rebuilt from them).</summary>
    private void RecordPleRows(int layer, Q4PleDevice pd, int tc, nint streamH)
        => CudaDriverApi.cuMemcpyDtoDAsync_v2(_pleRecNormed![layer], pd.Normed, (nuint)((long)tc * pd.Row * sizeof(float)), streamH).ThrowOnError();

    /// <summary>Records one QSA layer's pre-verify partial-block tail and the chunk's raw indexer keys (called before the verify rewrites the tail).</summary>
    private void RecordIndexerRows(int layer, Q4Indexer ix, int first, int tc, int bs, int idxDim, nint streamH)
    {
        var q4 = _q4!;
        long tailBytes = (long)bs * idxDim * q4.IndexerBytesPerElement;
        CudaDriverApi.cuMemcpyDtoDAsync_v2(_ixRecPre![layer], ix.Tail, (nuint)tailBytes, streamH).ThrowOnError();
        CudaDriverApi.cuMemcpyDtoDAsync_v2(_ixRecKeys![layer], q4.Ik, (nuint)((long)tc * idxDim * q4.IndexerBytesPerElement), streamH).ThrowOnError();
        _ixRecFirst![layer] = first;
    }

    /// <summary>Rolls the QSA indexers and the n-gram branches back to the state after verify row <paramref name="row"/> (the GDN state is handled by the replay).</summary>
    private void RestoreSmallStates(int row, int recordedRows)
    {
        var q4 = _q4!;
        nint streamH = _stream.Handle;
        int bs = q4.IndexerBlockSize, idxDim = q4.Q4.IndexerKeyLength;
        long tailBytes = (long)bs * idxDim * q4.IndexerBytesPerElement;
        int tokens = ReplayMutation == ReplayMutant.IndexerTailFullChunk ? recordedRows : row + 1;
        for (int i = 0; i < q4.Indexers.Length; i++)
        {
            if (q4.Indexers[i] is { } ix)
            {
                int first = _ixRecFirst![i];
                CudaDriverApi.cuMemcpyDtoDAsync_v2(ix.Tail, _ixRecPre![i], (nuint)tailBytes, streamH).ThrowOnError();
                _kernels.LaunchQ4eIdxTail(q4.Reference, _ixRecKeys![i], ix.Tail, first, tokens, bs, idxDim, streamH);
                if (ReplayMutation != ReplayMutant.IndexerCountNotRestored) ix.TokenCount = first + row + 1;
            }
            if (q4.PleState[i] is { } ps)
            {
                if (ReplayMutation != ReplayMutant.PleWindowNotRestored) ps.RestoreRow(row);
                if (q4.PleDev?[i] is { HistA: not 0 } pd && PleDeviceEnabled)
                {
                    // history after row r = rows [r+1, r+1+hist) of [pre-verify history ; normed rows]; the pre-verify history is the buffer the verify did not write.
                    int shift = row + 1 + (ReplayMutation == ReplayMutant.PleHistOffByOne ? 1 : 0);
                    _kernels.LaunchQ4ePleHist(pd.Other, _pleRecNormed![i], pd.Live, pd.Row, pd.HistRows, shift, streamH);
                }
            }
        }
    }

    /// <summary>Test seam (#2291): the live GDN state of GDN ordinal <paramref name="ordinal"/>, with a pending commit applied first.</summary>
    internal float[] Q4DownloadGdnStateForTests(int ordinal)
    {
        _context.MakeCurrent();
        CommitPendingRows(synchronize: true);
        _stream.Synchronize();
        var host = new float[_gdnCache.GdnStateElements];
        fixed (float* p = host) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, _gdnCache.GetGdnStatePtr(ordinal), (nuint)(host.Length * sizeof(float))).ThrowOnError();
        return host;
    }

    /// <summary>Test seam (#2291): the live conv window of GDN ordinal <paramref name="ordinal"/>, with a pending commit applied first.</summary>
    internal float[] Q4DownloadConvStateForTests(int ordinal)
    {
        _context.MakeCurrent();
        CommitPendingRows(synchronize: true);
        _stream.Synchronize();
        var host = new float[(_gdn.DConv - 1) * RowConvDim];
        fixed (float* p = host) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, _gdnCache.GetConvStatePtr(ordinal), (nuint)(host.Length * sizeof(float))).ThrowOnError();
        return host;
    }

    /// <summary>Test seam (#2291): the indexer's partial-block tail (host copy, raw bytes) and token count of <paramref name="layer"/>; -1 / empty for a layer with no indexer.</summary>
    internal (byte[] Tail, int Count) Q4DownloadIndexerForTests(int layer)
    {
        var q4 = _q4!;
        if (q4.Indexers[layer] is not { } ix) return ([], -1);
        _context.MakeCurrent();
        CommitPendingRows(synchronize: true);
        _stream.Synchronize();
        var host = new byte[(long)q4.IndexerBlockSize * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement];
        fixed (byte* p = host) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, ix.Tail, (nuint)host.Length).ThrowOnError();
        return (host, ix.TokenCount);
    }

    /// <summary>Test seam (#2291): the n-gram branch's hash window and, when it runs on the device, its live conv history, for <paramref name="layer"/>.</summary>
    internal (int[] Window, float[] History)? Q4DownloadPleForTests(int layer)
    {
        var q4 = _q4!;
        if (q4.PleState[layer] is not { } ps) return null;
        _context.MakeCurrent();
        CommitPendingRows(synchronize: true);
        _stream.Synchronize();
        float[] hist = [];
        if (q4.PleDev?[layer] is { HistA: not 0 } pd)
        {
            hist = new float[(long)pd.HistRows * pd.Row];
            fixed (float* p = hist) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, pd.Live, (nuint)(hist.Length * sizeof(float))).ThrowOnError();
        }
        return ((int[])ps.TokenHistory.Clone(), hist);
    }
}
