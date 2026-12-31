using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Recurrent checkpoint / restore of the model-owned sequence state (#2290 LoRA follow-up). Before this the host offered only the MTP loop's per-row snapshots, so
/// <c>SpeculationSupport.TargetBlocker</c> sent draft-model, prompt-lookup and planned (suffix / forced) rounds to plain decode: the engine's
/// verify rolls a rejection back as <c>checkpoint, forward, restore, replay the accepted prefix</c>.
/// </summary>
/// <remarks>
/// What a rejected row mutates on this host, and how the checkpoint covers each piece:
/// <list type="bullet">
/// <item>Gated-DeltaNet recurrent state and conv window of every GDN layer: copied device to device (pooled spare).</item>
/// <item>The n-gram (PLE) hash window and dilated-conv history: host state, <see cref="Qwen4ExpPleState.CopyFrom"/>. When the sequence runs the PLE branch on the device
/// (#2239, <c>PleOnDevice</c>) the conv history lives in <c>PleDev</c> (a ping-pong pair; the host conv history is stale by design), so the live buffer is also copied
/// device to device into a pooled spare, and the choice (<c>PleOnDevice</c>, format, zero-fill flag) is restored with it.</item>
/// <item>The sequence length <c>state.Length</c>: the forward refuses <c>positions[0] != state.Length</c>, so a replay after a rollback needs it restored.</item>
/// <item>The QSA indexer: pooled blocks are position-addressed (a pure function of raw rows, re-derived when their last row is rewritten), so the restored length IS their
/// rollback; the raw-key ring (the tail block's rows, #2306) is overwritten by later forwards, so the checkpoint copies it (~320 KiB) and the restore writes it back.</item>
/// <item>The engine KV rows: the caller's <c>IKvCache.Rollback</c>.</item>
/// <item>The MTP head's K/V: not touched by a forward that carries no MTP state, and the MTP loop has its own row-snapshot rollback.</item>
/// </list>
/// </remarks>
public sealed unsafe partial class VulkanQwen4ExpTransformerModel
{
    /// <summary>Test seam (mutants): drop one component of the restore (default none).</summary>
    internal enum CheckpointMutant
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Does not restore the Gated-DeltaNet recurrent state (the conv window is).</summary>
        SkipGdnState,
        /// <summary>Does not restore the Gated-DeltaNet conv window (the recurrent state is).</summary>
        SkipConv,
        /// <summary>Does not restore the n-gram hash window / conv history.</summary>
        SkipPle,
        /// <summary>Does not restore the sequence length.</summary>
        SkipLength,
        /// <summary>Does not restore the QSA indexer's raw-key ring (the tail block's rows, #2306).</summary>
        SkipIndexerRing,
        /// <summary>Restores nothing (the whole restore is a no-op).</summary>
        SkipAll,
    }

    /// <summary>Test seam: the deliberate restore defect to apply (default none).</summary>
    internal CheckpointMutant CheckpointMutation { get; set; }

    /// <summary>Test seam (mutant, #2290): a forward over more than one row ignores the adapter (it is applied on single-row forwards only).</summary>
    internal bool AdapterOnSingleRowOnlyMutant { get; set; }

    private VulkanGdnStateCache? _spareGdnCheckpoint;
    private VulkanDevice.Buffer? _sparePleHistCheckpoint;

    /// <inheritdoc/>
    public bool SupportsRecurrentStateCheckpoint => true;

    /// <inheritdoc/>
    public long RecurrentStateCheckpointBytes => _defaultState.Gdn.AllocatedBytes + (_defaultState.Ple?.StateBytes ?? 0) + (_defaultState.PleDev?.Live.Size ?? 0);

    /// <summary>One checkpoint: the GDN snapshot (returned to the model's spare slot on dispose), a private PLE copy and the length.</summary>
    private sealed class Q4Checkpoint(VulkanQwen4ExpTransformerModel owner, VulkanGdnStateCache gdn, Qwen4ExpPleState? ple, int length,
        bool? pleOnDevice, PleConvFormat pleFmt, bool pleNeedsZero, VulkanDevice.Buffer? pleHist) : IDisposable
    {
        /// <summary>The sequence's <c>PleOnDevice</c> at checkpoint time (null = undecided: no forward yet).</summary>
        public bool? PleOnDevice { get; } = pleOnDevice;
        public PleConvFormat PleFmt { get; } = pleFmt;
        public bool PleNeedsZero { get; } = pleNeedsZero;
        /// <summary>Copy of the live device PLE conv history, or null when the sequence does not run PLE on the device.</summary>
        public VulkanDevice.Buffer? PleHist { get; } = pleHist;
        /// <summary>Copy of the indexer's raw-key ring (the tail block's rows, #2306), or null when the sequence had no indexer state yet.</summary>
        public VulkanDevice.Buffer? RingSnapshot { get; set; }

        private VulkanGdnStateCache? _gdn = gdn;
        public VulkanGdnStateCache Gdn => _gdn ?? throw new ObjectDisposedException(nameof(Q4Checkpoint));
        public Qwen4ExpPleState? Ple { get; } = ple;
        public int Length { get; } = length;

        public void Dispose()
        {
            Ple?.Dispose();
            RingSnapshot?.Dispose();
            if (PleHist is { } h && (owner._disposed || Interlocked.CompareExchange(ref owner._sparePleHistCheckpoint, h, null) is not null)) h.Dispose();
            var g = Interlocked.Exchange(ref _gdn, null);
            if (g is null) return;
            if (owner._disposed || Interlocked.CompareExchange(ref owner._spareGdnCheckpoint, g, null) is not null)
                g.Dispose();
        }
    }

    /// <inheritdoc/>
    public object? CheckpointRecurrentState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _core.Q4Submit.DrainPipelined();   // an aborted pipelined forward may still be writing the state (#2239 V4)
        FlushPendingRestore();             // a lazy MTP restore is not yet in the live state
        var st = _defaultState;
        var snapshot = Interlocked.Exchange(ref _spareGdnCheckpoint, null) ?? st.Gdn.CloneGeometry();
        CopyGdn(st.Gdn, snapshot, state: true, conv: true);
        Qwen4ExpPleState? ple = null;
        if (st.Ple is { } live && _ple is { } branch)
        {
            ple = branch.CreateState();
            ple.CopyFrom(live);
        }
        VulkanDevice.Buffer? hist = null;
        if (st.PleOnDevice == true && st.PleDev is { } pd)
        {
            var spare = Interlocked.Exchange(ref _sparePleHistCheckpoint, null);
            hist = spare is not null && spare.Size >= pd.Live.Size ? spare : _device.Allocate(pd.Live.Size);
            if (spare is not null && !ReferenceEquals(spare, hist)) spare.Dispose();
            CopyPleHist(pd.Live, hist, pd.Live.Size);
        }
        var cpt = new Q4Checkpoint(this, snapshot, ple, st.Length, st.PleOnDevice, st.PleDev?.Fmt ?? default, st.PleDev?.NeedsZero ?? true, hist);
        if (st.IndexerIfCreated is { } ix && st.Length > 0)
        {
            cpt.RingSnapshot = ix.AllocateRingSnapshot();   // the tail block's raw rows: later forwards overwrite their ring slots
            ix.CopyRingTo(cpt.RingSnapshot);
        }
        return cpt;
    }

    /// <inheritdoc/>
    public void RestoreRecurrentState(object? checkpoint)
    {
        if (checkpoint is null) return;
        if (checkpoint is not Q4Checkpoint cp)
            throw new ArgumentException($"{GetType().Name}.RestoreRecurrentState expects a checkpoint from CheckpointRecurrentState; got {checkpoint.GetType().Name}.", nameof(checkpoint));
        ObjectDisposedException.ThrowIf(_disposed, this);
        var mutant = CheckpointMutation;
        if (mutant == CheckpointMutant.SkipAll) return;
        _core.Q4Submit.DrainPipelined();
        var st = _defaultState;
        st.PendingRestoreRow = -1;   // the live state is overwritten below; a pending row copy must not land on top of it later
        st.PendingCommitRows = -1;   // #2291: nor a pending verify commit
        _snapValid = false;          // per-row snapshots described the state this restore replaces
        CopyGdn(cp.Gdn, st.Gdn, state: mutant != CheckpointMutant.SkipGdnState, conv: mutant != CheckpointMutant.SkipConv);
        if (cp.Ple is { } saved && st.Ple is { } live && mutant != CheckpointMutant.SkipPle) live.CopyFrom(saved);
        st.Ple?.InvalidateRows();
        if (mutant != CheckpointMutant.SkipPle)
        {
            st.PleOnDevice = cp.PleOnDevice;
            if (st.PleDev is { } pd)
            {
                pd.Fmt = cp.PleFmt;
                if (cp.PleHist is { } hist) { CopyPleHist(hist, pd.Live, hist.Size); pd.NeedsZero = cp.PleNeedsZero; }
                else pd.NeedsZero = true;   // checkpoint predates the first device-PLE forward: the next sequence start zero-fills both buffers
            }
        }
        if (cp.RingSnapshot is { } ring && st.IndexerIfCreated is { } ix && mutant != CheckpointMutant.SkipIndexerRing) ix.CopyRingFrom(ring);
        if (mutant != CheckpointMutant.SkipLength) st.Length = cp.Length;
    }

    private void CopyPleHist(VulkanDevice.Buffer src, VulkanDevice.Buffer dst, long bytes)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        nint cmd = ctx.CommandBuffer;
        KernelSupport.ComputeTransferFullBarrier(cmd);
        VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, src, dst, 0, 0, (ulong)bytes);
        KernelSupport.ComputeTransferFullBarrier(cmd);
        ctx.SubmitAndWait();
    }

    private void CopyGdn(VulkanGdnStateCache src, VulkanGdnStateCache dst, bool state, bool conv)
    {
        long stateBytes = (long)src.GdnStateElements * sizeof(float), convBytes = (long)src.ConvStateElements * sizeof(float);
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        nint cmd = ctx.CommandBuffer;
        KernelSupport.ComputeTransferFullBarrier(cmd);
        for (int l = 0; l < src.NumGdnLayers; l++)
        {
            if (state && stateBytes > 0)
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, src.GetGdnStateBuffer(l), dst.GetGdnStateBuffer(l), 0, 0, (ulong)stateBytes);
            if (conv && convBytes > 0)
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, src.GetConvStateBuffer(l), dst.GetConvStateBuffer(l), 0, 0, (ulong)convBytes);
        }
        KernelSupport.ComputeTransferFullBarrier(cmd);
        ctx.SubmitAndWait();
    }
}
