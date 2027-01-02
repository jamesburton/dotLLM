using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// The qwen4exp host's side of <see cref="PrefillScratchPlanner"/> (#2292): the one list of everything a forward can allocate, run for real before the forward changes
/// any K/V or recurrent state. A buffer a forward needs belongs in <see cref="EnsureQ4Rows"/> (per chunk), <see cref="EnsureQ4HeadTile"/> (LM head) or
/// <see cref="EnsureQ4Fixed"/>; one that is missing shows up in <see cref="Q4LateAllocations"/>, which the tests require to be 0.
/// </summary>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel
{
    private PrefillScratchPlanner? _q4Scratch;
    internal PrefillScratchPlanner Q4Scratch => _q4Scratch ??= NewQ4Scratch();

    private PrefillScratchPlanner NewQ4Scratch()
    {
        var host = new Q4ScratchHost(this);
        return new PrefillScratchPlanner(host, Q4AutoChunkMax, Q4AutoChunkFloor, Q4AutoDecisionRows, Q4HeadTileRows,
            m => Console.Error.WriteLine($"[dotllm] qwen4exp CUDA {m}{host.MemoryNote()}"));
    }

    /// <summary>The automatic chunk once chosen (0 before the first forward longer than <see cref="Q4AutoDecisionRows"/>). It shrinks when a later forward needs buffers that no longer fit beside it, and grows back one doubling at the start of a new sequence once the card has had room for a while (#2343, <see cref="PrefillScratchPlanner.GrowAfterForwards"/>).</summary>
    internal int Q4AutoChunkChosen => _q4Scratch?.ChosenRows ?? 0;

    /// <summary>Times the chosen chunk had to shrink.</summary>
    internal int Q4ChunkStepDowns => _q4Scratch?.StepDowns ?? 0;

    /// <summary>LM-head rows per tile of the last forward.</summary>
    internal int Q4HeadTileChosen => _q4Scratch?.HeadTileRows ?? 1;

    /// <summary>Device allocations made inside a forward after its scratch was prepared (count and bytes): each is a buffer missing from the prepared list. Must stay 0.</summary>
    internal (int Count, long Bytes) Q4LateAllocations { get; private set; }

    /// <summary>Whether an expert streaming ring is held (test observable).</summary>
    internal bool Q4HasStreamingRing => _moeStreams.Values.Any(s => s is { HasRing: true });

    /// <summary>Test mutant: names one consumer the prepared list forgets (null in production).</summary>
    internal string? Q4ScratchForget { get; set; } = Q4ScratchForgetAtLoad;

    /// <summary>
    /// Test mutant: the value <see cref="Q4ScratchForget"/> starts with for models constructed on this thread. The load-time proof (#2357) already allocates the streaming rings and
    /// the row buffers, so a mutant set after the load would forget nothing the forward still has to allocate (#2581).
    /// </summary>
    [ThreadStatic] internal static string? Q4ScratchForgetAtLoad;

    /// <summary>K/V positions the indexer buffers are sized for: the handle's length, or the window of an uncached forward.</summary>
    private int _q4KvTokens;

    /// <summary>The forward being prepared has more than one row (only those stream experts), and its end position.</summary>
    private bool _q4FixedStream;
    private int _q4FixedEnd;

    private void CountLateAllocation(long bytes)
    {
        Q4LateAllocations = (Q4LateAllocations.Count + 1, Q4LateAllocations.Bytes + bytes);
        if (Q4LateAllocations.Count == 1)
            Console.Error.WriteLine($"[dotllm] WARNING: qwen4exp CUDA allocated {bytes:N0} bytes inside a forward after its scratch was prepared (#2292); DOTLLM_CUDA_MEM_TRACE=1 names the call site.");
    }

    private Action<long>? _countLate;

    /// <summary>Counts every allocation of this thread until disposed (<see cref="Q4LateAllocations"/>); no managed allocation per call.</summary>
    internal CudaAdmission.HookScope CountLateAllocations() => CudaAdmission.HookAllocations(_countLate ??= CountLateAllocation);

    private sealed class Q4ScratchHost : IPrefillScratchHost
    {
        private readonly CudaQwen3MoeHybridTransformerModel m;
        private readonly Action<long> _gate;   // one delegate for every call: this runs per decode token, and the message is built only for a refusal
        private string _what = "";
        private int _rows;
        private long _freeBeforeFixed = -1, _freeAfterFixed = -1;

        /// <summary>
        /// Free device memory around the last attempt of a multi-row forward before the chunk was chosen (#2349): before the streaming rings, after them, and now; and the stage
        /// arena's size. Read only when a chunk decision is logged.
        /// </summary>
        public string MemoryNote()
        {
            static string Mib(long b) => b < 0 ? "?" : (b >> 20).ToString();
            var a = m._q4Arena;
            string arena = a is null ? "" : $", stage arena {Mib(a.Bytes)} MiB for {a.Rows} rows ({a.Bytes / 1024.0 / a.Rows:F1} KiB per row, {a.Shape.Sharing})";
            return $"; device free: {Mib(_freeBeforeFixed)} MiB before the expert rings, {Mib(_freeAfterFixed)} MiB after them, {Mib(CudaAdmission.QueryFreeBytes() ?? -1)} MiB with this chunk's scratch{arena}";
        }

        public Q4ScratchHost(CudaQwen3MoeHybridTransformerModel model) { m = model; _gate = Admit; }

        private void Admit(long bytes)
        {
            if (CudaAdmission.TryFit(bytes, out long free)) return;
            throw new DeviceMemoryAdmissionException(DeviceMemoryBudget.DescribeRefusal($"{_what} ({_rows} rows)", bytes, free, CudaAdmission.ReserveBytes), bytes, free, CudaAdmission.ReserveBytes);
        }

        private CudaAdmission.HookScope Gate(string what, int rows) { _what = what; _rows = rows; return CudaAdmission.HookAllocations(_gate); }

        public void EnsureFixed(bool scratchHeld)
        {
            bool note = m.Q4AutoChunkChosen == 0 && m._q4FixedStream;   // multi-row forwards before the chunk is chosen only: no driver query per decode token
            if (note) _freeBeforeFixed = CudaAdmission.QueryFreeBytes() ?? -1;
            using var gate = Gate("Qwen4Exp streaming rings / MTP cells", 0);
            m.EnsureQ4Fixed(scratchHeld);
            if (note) _freeAfterFixed = CudaAdmission.QueryFreeBytes() ?? -1;
        }

        public void EnsureRows(int rows)
        {
            using var gate = Gate("Qwen4Exp forward scratch per chunk", rows);
            m.EnsureQ4Rows(rows);
        }

        public void EnsureHeadTile(int tileRows)
        {
            using var gate = Gate("Qwen4Exp LM head scratch", tileRows);
            m.EnsureQ4HeadTile(tileRows);
        }

        public void ReleaseScratch() => m.ReleaseQ4Scratch();

        public bool GiveUpOptional()
        {
            bool any = false;
            foreach (var s in m._moeStreams.Values) any |= s?.GiveUpRing() ?? false;
            return any;
        }
    }

    /// <summary>
    /// Load-time proof (#2357) that a prefill can run at the chunk floor beside the K/V cache of the served context: allocates the floor chunk's scratch for real (the
    /// streaming rings and every row buffer, through the same admission as a forward), with the K/V bytes set aside, then hands the scratch back. A refusal here is a clear
    /// load-time error naming the way out; without it the same shortage surfaced as a <see cref="DeviceMemoryAdmissionException"/> in the middle of the first long prefill, after the
    /// model had loaded.
    /// </summary>
    /// <param name="contextTokens">Context the K/V cache will be created for.</param>
    /// <param name="kvBytes">Bytes of that K/V cache (set aside while the scratch is allocated).</param>
    /// <exception cref="DeviceMemoryAdmissionException">The floor chunk does not fit.</exception>
    private void ProveMinimumForward(int contextTokens, long kvBytes)
    {
        _context.MakeCurrent();
        _q4KvTokens = contextTokens;
        _q4FixedStream = true;
        _q4FixedEnd = Q4AutoChunkFloor;
        try
        {
            using var held = CudaAdmission.Hold(kvBytes);
            using var inUse = Q4Scratch.Use();
            Q4Scratch.Prepare(Q4AutoChunkFloor, 1, Q4AutoChunkFloor);
        }
        catch (DeviceMemoryAdmissionException e)
        {
            throw new DeviceMemoryAdmissionException(
                $"Qwen4Exp CUDA: the weights loaded, but a prefill chunk of the smallest size ({Q4AutoChunkFloor} rows) does not fit beside them and the K/V cache for {contextTokens} tokens ({kvBytes >> 20} MiB). " +
                $"Put more routed experts on the CPU (--n-cpu-moe N, or --cpu-moe for all of them), pass a smaller --ctx-size, or free GPU memory. {e.Message}",
                e.RequiredBytes ?? 0, e.FreeBytes ?? 0, e.ReserveBytes ?? 0);
        }
        Q4Scratch.Yield();   // the first forward chooses its chunk from what is free then
    }

    // ───────────────────────────── what a forward needs ─────────────────────────────

    /// <summary>
    /// The streaming rings (before any row-dependent buffer, so the chunk is sized around them: allocated after it, a ring that no longer fits silently turns streaming
    /// off) and the MTP head's cells for this forward.
    /// </summary>
    private void EnsureQ4Fixed(bool scratchHeld)
    {
        if (_q4FixedStream && Q4ScratchForget != "rings")
            foreach (var s in _moeStreams.Values)
                if (s is { HasRing: false, RingOff: false } && !s.EnsureRing(latchFailure: !scratchHeld) && scratchHeld)
                    throw new DeviceMemoryAdmissionException("The MoE expert streaming ring does not fit beside the scratch of an earlier forward.");   // retried without that scratch
        if (_fwdMtp is { } st && Q4ScratchForget != "mtp") st.EnsureCells(Math.Min(_q4FixedEnd, st.MaxLength));
        EnsureQ4UncachedTables();   // the one-entry page tables of the uncached window (#2299 S2): 4 x 8 B per attention layer, allocated with the fixed buffers, not in the layers
    }

    private void EnsureQ4Rows(int rows)
    {
        var q4 = _q4!;
        var dims = Q4Dims();
        int H = Config.HiddenSize, nH = Config.NumAttentionHeads, nKv = Config.NumKvHeads, d = Config.HeadDim;

        Q4EnsureChunkScratch(rows);
        _state.EnsureCapacity(rows);

        // Activation staging and the F16 weight scratch of the dequant + GEMM path, at the widest projection of the model.
        if (Q4ScratchForget != "activations")
        {
            EnsureActivF16InScratch(rows * dims.In);
            EnsureActivF16OutScratch(rows * dims.Out);
        }
        long dequant = rows > 1 ? dims.Dequant : dims.DequantOneRow;
        if (dequant > 0) EnsureDequantScratchF16Weight(dequant);
        if (dims.GateWiden > 0) EnsureGateWidenScratch(dims.GateWiden);
        if (!_q4eKvQ8 && _q4eTq is null) EnsureF16KvWriteStaging(rows, nKv * d);

        if (rows > 1 && _q4FixedStream)
            foreach (var s in _moeStreams.Values)
                if (s is { HasRing: true }) s.EnsureCpuOut((long)rows * H, _stream.Handle);

        // QSA: the pooled keys, the score matrix and the selection for every position this K/V can hold, and the grouped gather's partials for its 1..15-row calls.
        int bs = q4.IndexerBlockSize, budget = q4.BudgetBlocks, blocks = _q4KvTokens / bs;
        foreach (var ix in q4.Indexers)
            if (ix is not null) Q4EnsureIndexerCapacity(ix, blocks + 1);
        if (blocks > budget)
        {
            long e = q4.IndexerBytesPerElement;
            Q4Ensure(ref q4.Scores, ref q4.ScoresBytes, Math.Min((long)rows * blocks * e, Math.Max(Q4ScoreBudgetBytes, blocks * e)), "Qwen4Exp indexer scores");
            Q4Ensure(ref q4.Sel, ref q4.SelBytes, (long)rows * budget * sizeof(int), "Qwen4Exp selected blocks");
        }
        if (_q4eTq is null && Q4QsaUsesGrouped(_q4eKvQ8, Q4QsaGqa, _kernels.HasQwen4ExpQsaGqa, 1, nH, nKv, d))
        {
            int maxKeys = Math.Min(_q4KvTokens, budget * bs + bs);
            long partial = 0;
            for (int r = 1; r <= rows && CudaKernels.Qwen4ExpGqaSupports(r, nH, nKv, d); r++)
                partial = Math.Max(partial, CudaKernels.Qwen4ExpGqaPartialBytes(r, nH, CudaKernels.Qwen4ExpGqaSplits(r, nKv, maxKeys)));
            Q4Ensure(ref q4.GqaPartial, ref q4.GqaPartialBytes, partial, "Qwen4Exp grouped QSA gather partials");
        }

        if (_mtp is not null && Q4ScratchForget != "mtp") EnsureMtpScratch(rows);
        if (Q4ScratchForget != "lora") _moeLora?.ReserveTmp(rows);
        if (_edge0 is { } e0)
        {
            long latent = e0.Pack.Latent;
            Q4Ensure(ref e0.XF16, ref e0.XF16Bytes, (long)rows * H * sizeof(ushort), "Edge0 block input (F16)");
            Q4Ensure(ref e0.Uo, ref e0.UoBytes, (long)rows * H * sizeof(ushort), "Edge0 U / host-tier output (F16)");
            if (e0.CpuLayers < _layers.Length)
            {
                Q4Ensure(ref e0.Xl, ref e0.XlBytes, e0.Pack.Groups * rows * latent * sizeof(ushort), "Edge0 D output (F16, all groups)");
                Q4Ensure(ref e0.Z, ref e0.ZBytes, rows * latent * sizeof(ushort), "Edge0 group sum z (F16)");
            }
        }
        EnsureQ4HeadTile(1);   // every forward can return a row, and the one-row head is the head's last step down
    }

    /// <summary>LM head scratch for tiles of <paramref name="rows"/> rows, in the sizes <see cref="GemmLmHead"/> asks for. One row reads the quantized head in place: no weight expansion.</summary>
    private void EnsureQ4HeadTile(int rows)
    {
        if (Q4ScratchForget == "head") return;
        _state.EnsureLogitsCapacity(rows);
        if (_outputQt == QuantizationType.F32) return;
        EnsureActivF16InScratch((long)rows * _outputInputDim);
        EnsureActivF16OutScratch((long)rows * _outputOutputDim);
        if (rows == 1 && ReadsInPlace(_outputQt)) return;
        long whole = (long)_outputOutputDim * _outputInputDim, bound = Math.Max(_dequantScratchElems, CudaWideProjection.TileFloorElems);
        bool tiled = rows > 1 && whole > bound && CudaWideProjection.SupportsRowTiles(_outputQt) && CudaWideProjection.BoundedLmHeadOverride != false;
        EnsureDequantScratchF16Weight(tiled ? (long)CudaWideProjection.TileRows(_outputOutputDim, _outputInputDim, bound) * _outputInputDim : whole);
    }

    /// <summary>Frees every row-dependent buffer. K/V, recurrent and indexer state, the n-gram conv history, MTP cells and the rings stay.</summary>
    private void ReleaseQ4Scratch()
    {
        _context.MakeCurrent();
        _stream.Synchronize();
        var q4 = _q4!;
        static void Drop(ref nint p, ref long have) { FreeIfNonZero(ref p); have = 0; }
        Drop(ref q4.Residual, ref q4.ResidualBytes);
        Drop(ref q4.Gains, ref q4.GainsBytes);
        Drop(ref q4.Scores, ref q4.ScoresBytes);
        Drop(ref q4.Sel, ref q4.SelBytes);
        Drop(ref q4.GqaPartial, ref q4.GqaPartialBytes);
        if (_mtp is { } h)
        {
            Drop(ref h.Res, ref h.ResBytes);
            Drop(ref h.Pair, ref h.PairBytes);
        }
        if (_edge0 is { } e0)
        {
            Drop(ref e0.XF16, ref e0.XF16Bytes);
            Drop(ref e0.Uo, ref e0.UoBytes);
            Drop(ref e0.Xl, ref e0.XlBytes);
            Drop(ref e0.Z, ref e0.ZBytes);
        }
        Drop(ref _tqMutScratch, ref _tqMutScratchBytes);
        Drop(ref _activF16InScratch, ref _activF16InScratchElems);
        Drop(ref _activF16OutScratch, ref _activF16OutScratchElems);
        Drop(ref _dequantScratchF16Weight, ref _dequantScratchElems);
        Drop(ref _gateWidenScratch, ref _gateWidenScratchElems);
        Drop(ref _f16KvWriteStaging, ref _f16KvWriteStagingElems);
        ReleaseQ4Arena();   // every stage's rows, the GDN, attention and expert buffers included (#2349)
        _state.ReleaseScratch();
        _moeLoraStaged?.ReleaseTmp();
        foreach (var s in _moeStreams.Values) s?.ReleaseCpuOut();
    }

    // ───────────────────────────── the projections' scratch demand ─────────────────────────────

    /// <summary>Per-row F16 staging elements in / out and the F16 weight elements of the widest dequant + GEMM projection (multi-row and one-row calls), from the model's own weights.</summary>
    private readonly record struct Q4ScratchDims(long In, long Out, long Dequant, long DequantOneRow, long GateWiden, int SharedIntermediate,
        int MoeExperts, int MoeTopK, int MoeIntermediate, bool MoeQuantized);

    private Q4ScratchDims? _q4Dims;
    private MtpHeadDevice? _q4DimsMtp;

    /// <summary>True when a one-row projection reads <paramref name="qt"/> blocks in place (no F16 weight copy).</summary>
    private bool ReadsInPlace(QuantizationType qt)
        => qt is QuantizationType.Q8_0 or QuantizationType.F16 || _kernels.HasMmq(qt) || _kernels.HasQuantizedGemvKernel(qt);

    private Q4ScratchDims Q4Dims()
    {
        if (_q4Dims is { } cached && ReferenceEquals(_q4DimsMtp, _mtp)) return cached;
        var q4 = _q4!;
        bool h = !q4.Reference;   // compact arm: the mixer scratch is F16 and those projections need no staging
        int H = Config.HiddenSize, shared = 0, experts = 0, topK = 0, moeInter = 0;
        bool moeQuantized = false;
        long inElems = _tokenEmbedQt is QuantizationType.F32 or QuantizationType.F16 or QuantizationType.Q8_0 ? 0 : H;
        long outElems = 0, dequant = 0, dequantOneRow = 0, widen = 0;

        // Mirrors Gemm (neither side F16) and Q4Gemm. rowMul: rows of the projection per token row.
        void Add(nint w, QuantizationType qt, int m, int k, bool xF16 = false, bool yF16 = false, int rowMul = 1)
        {
            if (w == 0 || (!xF16 && !yF16 && qt == QuantizationType.F32)) return;
            if (!xF16) inElems = Math.Max(inElems, (long)k * rowMul);
            if (!yF16) outElems = Math.Max(outElems, (long)m * rowMul);
            dequant = Math.Max(dequant, (long)m * k);
            if (rowMul > 1 || qt == QuantizationType.F32 || !ReadsInPlace(qt)) dequantOneRow = Math.Max(dequantOneRow, (long)m * k);
        }
        void AddMixer(Q4GrWeights g)
        {
            Add(g.Down, g.DownQt, g.DownOut, g.DownIn, h, h);
            Add(g.Up, g.UpQt, g.UpOut, g.UpIn, h, h);
            Add(g.Inject, g.InjectQt, g.InjectOut, g.InjectIn, h, h);
        }
        void AddLayer(in DeviceLayer lw)
        {
            if (lw.Moe.NumExperts > 0)
            {
                // One set of expert buffers serves the trunk and the MTP head, whose expert counts differ.
                experts = Math.Max(experts, lw.Moe.NumExperts);
                topK = Math.Max(topK, lw.Moe.NumExpertsPerTok);
                moeInter = Math.Max(moeInter, lw.Moe.IntermediateSize);
                moeQuantized |= lw.Moe.GateExpsQt != QuantizationType.F32 || lw.Moe.UpExpsQt != QuantizationType.F32 || lw.Moe.DownExpsQt != QuantizationType.F32;
            }
            if (lw.Gdn is { } g)
            {
                Add(g.QkvDevice, g.QkvQt, g.QkvOutputDim, g.QkvInputDim);
                Add(g.GateDevice, g.GateQt, g.GateOutputDim, g.GateInputDim);
                Add(g.AlphaDevice, g.AlphaQt, g.AlphaOutputDim, g.AlphaInputDim);
                Add(g.BetaDevice, g.BetaQt, g.BetaOutputDim, g.BetaInputDim);
                Add(g.OutDevice, g.OutQt, g.OutOutputDim, g.OutInputDim);
                if (g.GatesNarrowedToBf16)
                    widen = Math.Max(widen, Math.Max((long)g.AlphaOutputDim * g.AlphaInputDim, (long)g.BetaOutputDim * g.BetaInputDim));
            }
            if (lw.FullAttn is { } a)
            {
                Add(a.QDevice, a.QQt, a.QOutputDim, a.QInputDim);
                Add(a.KDevice, a.KQt, a.KOutputDim, a.KInputDim);
                Add(a.VDevice, a.VQt, a.VOutputDim, a.VInputDim);
                Add(a.ODevice, a.OQt, a.OOutputDim, a.OInputDim);
            }
            if (lw.Moe.SharedGateDevice is { Length: > 0 })
            {
                int sI = lw.Moe.SharedIntermediateSize;
                shared = Math.Max(shared, sI);
                if (lw.Moe.SharedRaw)
                {
                    Add(lw.Moe.SharedGateDevice[0], lw.Moe.SharedGateQt, sI, H);
                    Add(lw.Moe.SharedUpDevice[0], lw.Moe.SharedUpQt, sI, H);
                    Add(lw.Moe.SharedDownDevice[0], lw.Moe.SharedDownQt, H, sI);
                }
            }
        }
        for (int il = 0; il < _layers.Length; il++)
        {
            AddLayer(_layers[il]);
            AddMixer(q4.AttnGr[il]);
            AddMixer(q4.FfnGr[il]);
            if (q4.Indexers[il] is { } ix)
            {
                Add(ix.QProj, ix.QQt, ix.QOut, ix.QIn, false, h);
                Add(ix.KProj, ix.KQt, ix.KOut, ix.KIn, false, h);
            }
            if (q4.PleDev?[il] is { } pd)
            {
                Add(pd.KeyW, pd.KeyQt, pd.KeyOut, pd.KeyIn, true, true);
                Add(pd.ValW, pd.ValQt, pd.ValOut, pd.ValIn, true, true);
            }
        }
        AddMixer(q4.Head);
        if (_mtp is { } mh)
        {
            AddLayer(mh.Layer);
            AddMixer(mh.AttnGr);
            AddMixer(mh.FfnGr);
            AddMixer(mh.HeadGr);
            Add(mh.EhProj, mh.EhQt, H, 2 * H, h, h, rowMul: q4.Streams);
        }
        if (_edge0 is { } e0) Add(1, e0.Pack.LatentDenseType, H, e0.Pack.Latent, true, true);
        _q4DimsMtp = _mtp;
        var dims = new Q4ScratchDims(inElems, outElems, dequant, dequantOneRow, widen, shared, experts, topK, moeInter, moeQuantized);
        _q4Dims = dims;
        return dims;
    }
}
