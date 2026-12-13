using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>The qwen4exp host's stage arena (#2349): one allocation behind the row scratch of every stage, laid out by <see cref="Q4StageArena"/>.</summary>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel
{
    private nint _q4ArenaDevice;
    private Q4StageArena? _q4Arena;

    /// <summary>The current layout (null while no scratch is held).</summary>
    internal Q4StageArena? Q4Arena => _q4Arena;

    /// <summary>Test seam: which buffers share memory. A change takes effect at the next forward.</summary>
    internal Q4ArenaSharing Q4Sharing { get; set; } = s_q4Sharing;

    /// <summary>
    /// <c>DOTLLM_Q4E_CUDA_ARENA</c> = <c>none</c> / <c>moe</c> / <c>mixers</c> / <c>stages</c> / <c>within</c> (default): how much of the stage arena is shared. A diagnostic switch
    /// (#2349): every level gives the same logits, and <c>none</c> costs about 3.6x the row scratch.
    /// </summary>
    private static readonly Q4ArenaSharing s_q4Sharing = Environment.GetEnvironmentVariable("DOTLLM_Q4E_CUDA_ARENA")?.Trim().ToLowerInvariant() switch
    {
        "none" => Q4ArenaSharing.None,
        "moe" => Q4ArenaSharing.MoeWithTokenMixers,
        "mixers" => Q4ArenaSharing.TokenMixers,
        "stages" => Q4ArenaSharing.Stages,
        _ => Q4StageArena.Default,
    };

    /// <summary>Test seam: a deliberate sharing mistake (none in production).</summary>
    internal Q4ArenaMutant Q4ArenaMutation { get; set; }

    /// <summary>Test seam: fill the whole arena with NaN at every stage boundary, so a buffer read after its stage ended, or before its own stage wrote it, reaches the logits.</summary>
    internal bool Q4PoisonStages { get; set; }

    /// <summary>Stage boundaries poisoned so far (shows a test that its poison ran).</summary>
    internal long Q4PoisonedStages { get; private set; }

    /// <summary>
    /// The shared expert's input. The routed experts read <c>NormOutput</c> and write <c>HiddenState</c>, so the block input is still there when the shared expert runs and needs no
    /// copy (the Qwen3.5 forward keeps one in <c>GateScratch</c>, which here belongs to the token-mixer stage). The mutant keeps it in the arena.
    /// </summary>
    private nint Q4SharedExpertInput => Q4ArenaMutation == Q4ArenaMutant.SharedInputInArena ? _state.GdnConvInput : _state.NormOutput;

    private void Q4SaveSharedInputMutant(int rows)
        => CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.GdnConvInput, _state.NormOutput, (nuint)((long)rows * Config.HiddenSize * sizeof(float)), _stream.Handle).ThrowOnError();

    /// <summary>Marks the start of a stage that writes arena buffers: nothing in the arena is live here. Costs one flag test in production.</summary>
    private void Q4EnterStage()
    {
        if (Q4PoisonStages) PoisonArena();
    }

    private void PoisonArena()
    {
        if (_q4ArenaDevice == 0) return;
        _stream.Synchronize();
        CudaDriverApi.cuMemsetD8_v2(_q4ArenaDevice, 0xFF, (nuint)_q4Arena!.Bytes).ThrowOnError();
        _stream.Synchronize();
        Q4PoisonedStages++;
    }

    private Q4ArenaShape Q4ArenaShapeFor(bool ple, bool mtp)
    {
        var q4 = _q4!;
        var dims = Q4Dims();
        int pleEmb = 0;
        long packed = 0;
        if (ple && !q4.Reference && q4.PleDev is { } pds)
            foreach (var pd in pds)
                if (pd is not null)
                {
                    pleEmb = Math.Max(pleEmb, pd.NumHeads * pd.RowDim);
                    packed = Math.Max(packed, pd.NumHeads * pd.RowBytes);
                }
        bool routed = _edge0 is null && dims.MoeExperts > 0;   // Edge0 runs its routed experts elsewhere (#2183)
        return new Q4ArenaShape(
            Hidden: Config.HiddenSize, Streams: q4.Streams, LowRank: q4.LowRank, Elem: q4.ScratchBytesPerElement,
            QElems: Config.NumAttentionHeads * Config.HeadDim, KvElems: Config.NumKvHeads * Config.HeadDim,
            IdxQ: q4.Q4.IndexerHeadCount * q4.Q4.IndexerKeyLength, IdxK: q4.Q4.IndexerKeyLength,
            ConvDim: (2 * _gdn.NKHead + _gdn.NVHead) * _gdn.DState, ConvKernel: _gdn.DConv, GdnK: _gdn.NKHead * _gdn.DState, GdnV: _gdn.NVHead * _gdn.DState, GdnHeads: _gdn.NVHead,
            Experts: routed ? dims.MoeExperts : 0, TopK: dims.MoeTopK, MoeInter: dims.MoeIntermediate, SharedInter: dims.SharedIntermediate,
            PleEmb: pleEmb, PlePacked: packed, Mtp: mtp, Sharing: Q4Sharing, Mutant: Q4ArenaMutation);
    }

    /// <summary>
    /// Makes the arena hold <paramref name="rows"/> rows, with the n-gram branch's and the MTP front's buffers when asked. It only grows (until <see cref="ReleaseQ4Arena"/>). Its content
    /// does not survive a growth, so it may be called between stages but not inside one.
    /// </summary>
    private void EnsureQ4Arena(int rows, bool ple, bool mtp)
    {
        if (_q4Arena is { } have)
        {
            ple |= have.Shape.PleEmb > 0;
            mtp |= have.Shape.Mtp;
            rows = Math.Max(rows, have.Rows);
        }
        var shape = Q4ArenaShapeFor(ple, mtp);
        if (_q4Arena is { } cur && rows <= cur.Rows && shape == cur.Shape) return;

        ReleaseQ4Arena();
        var arena = Q4StageArena.Build(shape, CudaQwen3MoeHybridForwardState.RoundUpCapacity(rows));
        _q4ArenaDevice = AllocDevice(arena.Bytes);
        _q4Arena = arena;
        // A failed attach must not leave a half-attached arena: the next call would see an equal shape and return early, and every forward would then throw
        // "not prepared" until something released it (#2356 review). Release frees the device block and detaches whatever was attached.
        try { AttachQ4Arena(arena); }
        catch { ReleaseQ4Arena(); throw; }
        // One line per build or growth (rare): states which sharing level really ran, so an A/B log proves its arm (#2349).
        Console.Error.WriteLine($"[dotllm] qwen4exp CUDA stage arena: sharing {shape.Sharing} (DOTLLM_Q4E_CUDA_ARENA={Environment.GetEnvironmentVariable("DOTLLM_Q4E_CUDA_ARENA") ?? "unset"}), {arena.Rows} rows, {arena.Bytes >> 20} MiB{(shape.Mutant != default ? $", MUTANT {shape.Mutant}" : "")}");
    }

    private void ReleaseQ4Arena()
    {
        if (_q4Arena is null) return;
        if (_q4ArenaDevice != 0) _stream.Synchronize();
        _q4Arena = null;
        AttachQ4Arena(null);
        FreeIfNonZero(ref _q4ArenaDevice);
    }

    /// <summary>Points every stage's buffers into <paramref name="arena"/>, or clears them.</summary>
    private void AttachQ4Arena(Q4StageArena? arena)
    {
        nint At(Q4Buf b) => arena is null || arena[b].Bytes == 0 ? 0 : _q4ArenaDevice + (nint)arena[b].Offset;
        var q4 = _q4!;
        q4.ArenaBytes = arena?.Bytes ?? 0;
        q4.Xn = At(Q4Buf.Xn); q4.Mix = At(Q4Buf.Mix); q4.Low = At(Q4Buf.Low);
        q4.Iq = At(Q4Buf.Iq); q4.Ik = At(Q4Buf.Ik);
        if (_mtp is { } head) head.Cat = At(Q4Buf.MtpCat);
        if (q4.PleDev is { } ple)
            foreach (var pd in ple)
            {
                if (pd is null) continue;
                pd.Emb = At(Q4Buf.PleEmb); pd.Key = At(Q4Buf.PleKey); pd.Val = At(Q4Buf.PleVal);
                pd.Normed = At(Q4Buf.PleNormed); pd.Gate = At(Q4Buf.PleGate); pd.Rows = At(Q4Buf.PleRows);
            }

        _state.GdnConvInput = At(Q4Buf.GdnConvInput); _state.GdnQkvBuf = At(Q4Buf.GdnQkv); _state.GdnZBuf = At(Q4Buf.GdnZ);
        _state.GdnAlphaBuf = At(Q4Buf.GdnAlpha); _state.GdnBetaBuf = At(Q4Buf.GdnBeta);
        _state.GdnQBuf = At(Q4Buf.GdnQ); _state.GdnKBuf = At(Q4Buf.GdnK); _state.GdnVBuf = At(Q4Buf.GdnV); _state.GdnOut = At(Q4Buf.GdnOut);
        _state.QGateScratch = At(Q4Buf.QGate); _state.QScratch = At(Q4Buf.Q); _state.GateScratch = At(Q4Buf.Gate);
        _state.KScratch = At(Q4Buf.K); _state.VScratch = At(Q4Buf.V); _state.AttnOutput = At(Q4Buf.AttnOut);

        _sharedGateBuf = At(Q4Buf.SharedGate); _sharedUpBuf = At(Q4Buf.SharedUp); _sharedSiluBuf = At(Q4Buf.SharedSilu);
        _sharedDownBuf = At(Q4Buf.SharedDown); _sharedScaleBuf = At(Q4Buf.SharedScale);
        _sharedScratchSeqLen = arena?.Rows ?? 0;

        if (arena is null) _moeScratch.ReleaseScratch();
        else if (arena.Shape.Experts > 0)
            _moeScratch.UseRowBuffers(new CudaMoeScratch.RowBuffers(
                    Logits: At(Q4Buf.Logits), TopkIdx: At(Q4Buf.TopkIdx), TopkWeight: At(Q4Buf.TopkWeight), TokenIndices: At(Q4Buf.TokenIndices), Gathered: At(Q4Buf.Gathered),
                    Gate: At(Q4Buf.GateBatch), Up: At(Q4Buf.UpBatch), Silu: At(Q4Buf.SiluBatch), Down: At(Q4Buf.DownBatch), RowScale: At(Q4Buf.RowScale)),
                arena.Rows, arena.Shape.Experts, arena.Shape.TopK, arena.Shape.Hidden, arena.Shape.MoeInter, Q4Dims().MoeQuantized);
    }
}
