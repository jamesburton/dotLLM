namespace DotLLM.Vulkan;

/// <summary>
/// Owns all per-forward-pass scratch buffers on the Vulkan device.
/// Sized for the maximum <c>seqLen</c> the caller has used so far; grows monotonically.
/// Mirrors <c>DotLLM.Cuda.CudaForwardState</c> but for FP32 storage on a Vulkan device.
/// </summary>
/// <remarks>
/// All buffers are host-visible host-coherent. The Vulkan scaffold does not
/// have a staging path yet; <see cref="VulkanDevice.Allocate"/> returns memory
/// that is mappable from both host and GPU, which is slower than device-local
/// memory for real kernels but keeps weight upload / result download trivial.
/// Optimising this is explicitly out of scope for the end-to-end wave.
/// </remarks>
internal sealed class VulkanForwardState : IDisposable
{
    private readonly VulkanDevice _device;
    private readonly int _hiddenSize;
    private readonly int _numHeads;
    private readonly int _numKvHeads;
    private readonly int _headDim;
    private readonly int _intermediateSize;
    private readonly int _vocabSize;
    // MLA dims — zero unless the model carries an MLA layer.
    private readonly bool _mlaAbsorbed;
    private readonly int _mlaQLoraRank;
    private readonly int _mlaKvLoraRank;
    private readonly int _mlaQkNopeHeadDim;
    private readonly int _mlaQkRopeHeadDim;
    private readonly int _mlaVHeadDim;
    private readonly int _mlaNumHeads;
    // MoE dims — zero unless the model carries a MoE layer.
    private readonly int _moeNumExperts;
    private readonly int _moeTopK;
    private readonly int _moeIntermediateSize;
    // MoE shared-expert dims — zero unless any MoE layer carries shared experts.
    private readonly int _moeSharedIntermediateSize;
    private readonly int _moeNumSharedExperts;
    // True when the dp4a MMVQ decode path is wired — allocates the Q8_1
    // activation-quantization scratch (Q8_1Xq / Q8_1Xds). Zero VRAM when off.
    private readonly bool _mmvqEnabled;
    // Largest matmul inputDim (K) — drives the size of both the decode and the
    // prefill Q8_1 activation scratch. Computed once at construction. Zero when
    // mmvq is disabled.
    private readonly int _q8_1MaxK;
    private readonly bool _gemma4DualFfn;
    private int _capacitySeqLen;

    // ── Transformer layer scratch (all FP32) ──────────────────────────
    //
    // Hidden / AddScratch form a 2-slot pair. The "current hidden" sits in
    // one slot; the "scratch that the residual-add writes into" sits in the
    // other. After each residual add we swap the slot indices — the buffer
    // that was just written becomes the new HiddenState, and the previous
    // HiddenState becomes the new AddScratch. This replaces two vkCmdCopyBuffer
    // dispatches per residual cycle (HiddenState→Residual snapshot copy and
    // AddScratch→HiddenState writeback copy) with pure pointer relabelling —
    // Residual is simply an alias for the current HiddenState, because the
    // snapshot read and the norm read come from the same buffer.
    private readonly VulkanDevice.Buffer[] _hiddenSlots = new VulkanDevice.Buffer[2];
    private int _hiddenIdx; // index into _hiddenSlots of the current HiddenState

    /// <summary>Currently active hidden-state buffer (rotates on each residual add).</summary>
    public VulkanDevice.Buffer HiddenState => _hiddenSlots[_hiddenIdx];

    /// <summary>
    /// Residual snapshot for the current pre-norm → post-add cycle. By design
    /// it aliases <see cref="HiddenState"/>: the snapshot is always the
    /// hidden state as-of the start of the cycle, and rotating the hidden
    /// slot only happens after the residual add finishes reading from here.
    /// </summary>
    public VulkanDevice.Buffer Residual => _hiddenSlots[_hiddenIdx];

    /// <summary>Alternate hidden slot — residual-add writes here, then <see cref="RotateHiddenSlot"/> promotes it.</summary>
    public VulkanDevice.Buffer AddScratch => _hiddenSlots[_hiddenIdx ^ 1];

    /// <summary>
    /// Flips <see cref="HiddenState"/> and <see cref="AddScratch"/>. Call after
    /// the residual add has been dispatched and the post-add barrier is in
    /// place — the old <see cref="AddScratch"/> now carries the new hidden
    /// state and the old <see cref="HiddenState"/> becomes free scratch.
    /// </summary>
    public void RotateHiddenSlot() => _hiddenIdx ^= 1;

    /// <summary>
    /// Resets the hidden-slot rotation so the next forward starts with the
    /// canonical slot 0 as <see cref="HiddenState"/>. Called at the start of
    /// every forward — without this, the forward pass would alternate the
    /// physical buffer it writes the initial embedding into, defeating any
    /// per-buffer descriptor-set caching that depends on the buffer handle
    /// staying stable across forwards.
    /// </summary>
    public void ResetHiddenSlot() => _hiddenIdx = 0;

    public VulkanDevice.Buffer NormOutput { get; private set; } = null!;
    public VulkanDevice.Buffer Q { get; private set; } = null!;
    public VulkanDevice.Buffer K { get; private set; } = null!;
    public VulkanDevice.Buffer V { get; private set; } = null!;
    public VulkanDevice.Buffer AttnOutput { get; private set; } = null!;
    public VulkanDevice.Buffer FfnGate { get; private set; } = null!;
    public VulkanDevice.Buffer FfnUp { get; private set; } = null!;
    public VulkanDevice.Buffer SiluOutput { get; private set; } = null!;

    // ── MoE scratch (Mixtral / Qwen-MoE) ─────────────────────────────
    // Allocated only when the model carries a MoE layer (moeNumExperts > 0
    // at construction). Sizes are seqLen-dependent so they grow with
    // EnsureCapacity. Names mirror the steps in MoeSwiGluMlp.Execute.
    public VulkanDevice.Buffer? MoeRouterLogits { get; private set; }   // [seqLen, numExperts]
    public VulkanDevice.Buffer? MoeTopkIndices { get; private set; }    // [seqLen, topK]   int32
    public VulkanDevice.Buffer? MoeTopkWeights { get; private set; }    // [seqLen, topK]   F32
    public VulkanDevice.Buffer? MoeExpandedInput { get; private set; }  // [seqLen * topK, hidden] (broadcast of NormOutput)
    public VulkanDevice.Buffer? MoeGateInter { get; private set; }      // [seqLen * topK, intermediate]
    public VulkanDevice.Buffer? MoeUpInter { get; private set; }        // [seqLen * topK, intermediate]
    public VulkanDevice.Buffer? MoeSiluInter { get; private set; }      // [seqLen * topK, intermediate]
    public VulkanDevice.Buffer? MoeDownRows { get; private set; }       // [seqLen * topK, hidden]
    public VulkanDevice.Buffer? MoeExpertCounts { get; private set; }   // [numExperts] uint32
    // [numExperts + 1] uint32 group offsets, followed by the (expert, row-tile) work list of the indirect grouped GEMMs (#773);
    // sized with MoeBuildTileListKernel.OffsetsBufferUints, a superset of the plain offsets array.
    public VulkanDevice.Buffer? MoeExpertOffsets { get; private set; }
    public VulkanDevice.Buffer? MoeGroupDispatchArgs { get; private set; }  // 2 x (x, y, z) uint32 indirect-dispatch triples
    public VulkanDevice.Buffer? MoeExpertCounters { get; private set; } // [numExperts] uint32
    public VulkanDevice.Buffer? MoePermutation { get; private set; }    // [seqLen * topK] uint32
    public VulkanDevice.Buffer? MoeRowScale { get; private set; }       // [seqLen * topK] F32 power-of-two down-input scale (#1171)
    public VulkanDevice.Buffer? MoeGroupedHidden { get; private set; }  // [seqLen * topK, hidden]
    public VulkanDevice.Buffer? MoeGroupedGateInter { get; private set; } // [seqLen * topK, intermediate]
    public VulkanDevice.Buffer? MoeGroupedUpInter { get; private set; } // [seqLen * topK, intermediate]

    // ── MoE dp4a activation scratch (issue #137) ──────────────────────
    // Row-major Q8_1 quantization of the EXPANDED MoE activations
    // ([seqLen*topK, K] — K = hidden for the gate/up banks, K = moe
    // intermediate for the down bank; both fit the _q8_1MaxK stride).
    // Feeds the indexed MMVQ expert kernels. Allocated only when both the
    // dp4a path (mmvqEnabled) and a MoE layer are present. NOTE: rows use
    // stride K (natural row-major from quantize_q8_1_rows), NOT _q8_1MaxK —
    // the buffers are simply sized for the largest K.
    public VulkanDevice.Buffer? MoeQ8_1Xq { get; private set; }   // [seqLen*topK * maxK/4] packed int8
    public VulkanDevice.Buffer? MoeQ8_1Xds { get; private set; }  // [seqLen*topK * maxK/32] (d, s)

    // ── Gemma-4 dual-FFN scratch ──────────────────────────────────────
    // Allocated only for Gemma-4 (gemma4DualFfn). The dense ("shared") FFN
    // and the routed MoE both read attn_out (HiddenState) and produce a
    // [seqLen, hidden] result; these hold each branch's post-norm output
    // while the other branch computes, then they are summed into NormOutput.
    public VulkanDevice.Buffer? Gemma4DenseResult { get; private set; }  // [seqLen, hidden]
    public VulkanDevice.Buffer? Gemma4MoeResult { get; private set; }    // [seqLen, hidden]

    // ── MoE shared-expert scratch (DeepSeek-V2/V3) ────────────────────
    // Allocated only when the model carries an MoE layer with shared
    // experts (moeNumSharedExperts > 0 at construction). Each shared
    // expert is a dense SwiGLU MLP run over the full [seqLen, hidden]
    // input; the running sum is accumulated via a SumA / SumB ping-pong
    // pair so we never have to alias a buffer in the add kernel.
    public VulkanDevice.Buffer? MoeSharedInput { get; private set; }    // [seqLen, hidden] — post-rmsnorm hidden state, fed to every shared expert
    public VulkanDevice.Buffer? MoeSharedGate { get; private set; }     // [seqLen, sharedIntermediate]
    public VulkanDevice.Buffer? MoeSharedUp { get; private set; }       // [seqLen, sharedIntermediate]
    public VulkanDevice.Buffer? MoeSharedSilu { get; private set; }     // [seqLen, sharedIntermediate]
    public VulkanDevice.Buffer? MoeSharedDown { get; private set; }     // [seqLen, hidden] — per-expert down output
    public VulkanDevice.Buffer? MoeSharedSumA { get; private set; }     // [seqLen, hidden] — running shared sum, ping side A
    public VulkanDevice.Buffer? MoeSharedSumB { get; private set; }     // [seqLen, hidden] — running shared sum, ping side B
    public VulkanDevice.Buffer? MoeSharedGateLogits { get; private set; } // [seqLen] — pre-sigmoid gate logits (Qwen1.5-MoE)

    // ── MLA scratch (DeepSeek-V2/V3) ──────────────────────────────────
    // Allocated only when the model carries an MLA layer (mla* dims > 0
    // at construction). Names match MlaAttention.Execute one-for-one.
    public VulkanDevice.Buffer? MlaQLatent { get; private set; }       // [seqLen, qLoraRank]
    public VulkanDevice.Buffer? MlaQLatentNorm { get; private set; }   // [seqLen, qLoraRank]
    public VulkanDevice.Buffer? MlaQ { get; private set; }             // [seqLen, numHeads * (qkNope + qkRope)]
    public VulkanDevice.Buffer? MlaKvLatent { get; private set; }      // [seqLen, kvLoraRank]
    public VulkanDevice.Buffer? MlaKvLatentNorm { get; private set; }  // [seqLen, kvLoraRank]
    public VulkanDevice.Buffer? MlaKvBExpanded { get; private set; }   // [seqLen, numHeads * (qkNope + vHead)]
    public VulkanDevice.Buffer? MlaKNope { get; private set; }         // [seqLen, numHeads * qkNope]
    public VulkanDevice.Buffer? MlaV { get; private set; }             // [seqLen, numHeads * vHead]
    public VulkanDevice.Buffer? MlaKPe { get; private set; }           // [seqLen, qkRope]
    public VulkanDevice.Buffer? MlaAttnOutput { get; private set; }    // [seqLen, numHeads * vHead]

    // Absorbed-MLA scratch (#913), allocated instead of the expanded K/V scratch when _mlaAbsorbed.
    public VulkanDevice.Buffer? MlaKvA { get; private set; }           // [seqLen, kvLoraRank + qkRope]  raw kv_a_mqa output
    public VulkanDevice.Buffer? MlaCKvScratch { get; private set; }    // [seqLen, kvLoraRank + qkRope]  latent rows for cache-less forwards
    public VulkanDevice.Buffer? MlaQAbs { get; private set; }          // [seqLen, numHeads, kvLoraRank + qkRope]  absorbed query
    public VulkanDevice.Buffer? MlaLatOut { get; private set; }        // [seqLen, numHeads, kvLoraRank]  softmax(QK)·C, pre v_b
    public VulkanDevice.Buffer? MlaSplitO { get; private set; }        // [MaxSplits, MaxSplitRows, kvLoraRank]
    public VulkanDevice.Buffer? MlaSplitML { get; private set; }       // [MaxSplits, MaxSplitRows, 2]

    // ── Q8_1 activation-quantization scratch (dp4a MMVQ decode path) ───
    // Allocated only when the device supports integer dot product AND the
    // MMVQ kernels were created (mmvqEnabled at construction). Sized for the
    // single decode token (seqLen==1) over the largest matmul inputDim
    // (max(hidden, intermediate)). The quantize kernel writes a packed-int8
    // buffer (K/4 uints) and a (scale, sum) buffer (K/32 vec2); the MMVQ GEMV
    // reads both. One pair is reused across all per-row quantizations in a
    // forward — re-quantized per distinct activation row (NormOutput,
    // AttnOutput, SiluOutput) since each is consumed by its own matmul(s).
    public VulkanDevice.Buffer? Q8_1Xq { get; private set; }   // [maxK/4] packed int8
    public VulkanDevice.Buffer? Q8_1Xds { get; private set; }  // [maxK/32] (d, s)

    // ── Q8_1 multi-row activation-quantization scratch (dp4a MMQ prefill) ──
    // Allocated only when mmvqEnabled (same gate as the decode scratch above:
    // the device supports integer dot product). Unlike the decode pair, this is
    // sized by seqLen × maxK (the whole [N, K] activation tile) and grows with
    // EnsureCapacity. The multi-row quantizer (QuantizeQ8_1RowsKernel) writes a
    // packed-int8 buffer (N*K/4 uints) and a (scale, sum) buffer (N*K/32 vec2);
    // the MMQ GEMM (MatMulQ8_0MmqKernel) reads both.
    public VulkanDevice.Buffer? Q8_1XqRows { get; private set; }   // [seqLen*maxK/4] packed int8
    public VulkanDevice.Buffer? Q8_1XdsRows { get; private set; }  // [seqLen*maxK/32] (d, s)
    private int _q8_1RowsMaxK; // per-row K the rows-scratch is currently sized for

    /// <summary>
    /// Whether a <c>[seqLen, inputDim]</c> activation fits the multi-row Q8_1 scratch (<see cref="Q8_1XqRows"/> / <see cref="Q8_1XdsRows"/>), i.e. whether the
    /// dp4a MMQ / small-row Q8 paths may quantize it. Decided on the row WIDTH the scratch was sized for - a property of the model - and never on the
    /// scratch's current byte size, which tracks the largest forward seen so far (<c>capacity x maxK</c>). The two coincide for every K &lt;= maxK, but a
    /// projection wider than maxK (gpt-oss / Gemma-4 attention output: numHeads x headDim &gt; max(hidden, intermediate)) used to fit only once an earlier
    /// forward had grown the capacity enough, so the same N-row forward took the MMQ path after a bigger forward and the fallback GEMM before it (#1016).
    /// </summary>
    internal bool Q8_1RowsFit(int seqLen, int inputDim)
        => Q8_1XqRows is not null && Q8_1XdsRows is not null && inputDim <= _q8_1RowsMaxK && seqLen <= _capacitySeqLen;

    // ── Logits (last token only) ──────────────────────────────────────
    public VulkanDevice.Buffer Logits { get; private set; }

    // ── Host → device transfer scratch (tokens + positions) ──────────
    public VulkanDevice.Buffer PositionsBuffer { get; private set; }

    /// <summary>
    /// Per-forward token ids, host-written before recording. Only consumed by
    /// the device-resident (quantized) embedding gather (issue #352); the F32
    /// gather path resolves rows host-side into <c>vkCmdCopyBuffer</c> offsets
    /// and never reads this buffer.
    /// </summary>
    public VulkanDevice.Buffer TokenIdsBuffer { get; private set; }

    // ── LoRA delta scratch (Phase 4b) ─────────────────────────────────
    // Allocated lazily on first LoRA-aware forward via EnsureLoraScratch
    // (otherwise null — forward pass with no adapter pays no extra VRAM).
    // Sized for [seqLen, max(rank)] / [seqLen, max(outputDim)] so we can
    // dispatch the two-stage LoRA delta as:
    //   LoraTmp[seqLen, rank] = matmul_f32(B_scaled, x)
    //   LoraDelta[seqLen, outputDim] = matmul_f32(A, LoraTmp)
    //   LoraDeltaSum[seqLen, outputDim] = AddKernel(y, LoraDelta)
    //   vkCmdCopyBuffer(LoraDeltaSum -> y)
    // The third buffer is needed because AddKernel writes to a separate
    // output (read-only A, write-only C); we copy the sum back into y.
    private int _loraCapacityRank;
    private int _loraCapacityOutputDim;
    public VulkanDevice.Buffer? LoraTmp { get; private set; }       // [seqLen, rank]
    public VulkanDevice.Buffer? LoraDelta { get; private set; }     // [seqLen, outputDim]
    public VulkanDevice.Buffer? LoraDeltaSum { get; private set; }  // [seqLen, outputDim]

    // Absorbed-MLA kv_b LoRA stage-1 scratch (#2158): [seqLen, numHeads * rank], BF16 by default (2 bytes) or F32. Lazy (null without such an adapter); released with the layer scratch when the capacity grows.
    private int _mlaLoraHeadPerTokBytes;
    public VulkanDevice.Buffer? MlaLoraHeadTmp { get; private set; }

    /// <summary>Ensures <see cref="MlaLoraHeadTmp"/> holds <paramref name="perTokenBytes"/> bytes per token (heads * rank elements, 2 bytes each as BF16, 4 as F32); true when it was (re)allocated (descriptor sets are stale).</summary>
    public bool EnsureMlaLoraHeadTmp(int perTokenBytes)
    {
        if (perTokenBytes <= 0) throw new ArgumentOutOfRangeException(nameof(perTokenBytes));
        if (MlaLoraHeadTmp is not null && perTokenBytes <= _mlaLoraHeadPerTokBytes) return false;
        // #2143: this scratch grows with the adapter's rank and no rank is capped, so the growth is admitted against free device memory and allocated BEFORE the old buffer
        // is released (as EnsureLoraScratch does): a refusal or a failed allocation leaves the previous, still valid scratch in place.
        int newPerTok = Math.Max(_mlaLoraHeadPerTokBytes, perTokenBytes);
        long bytes = (long)_capacitySeqLen * newPerTok;
        VulkanLoraAdmission.EnsureFits(_device, $"absorbed-MLA kv_b LoRA stage-1 scratch for {_capacitySeqLen} tokens", bytes);
        var grown = _device.AllocateDeviceLocal(bytes);
        MlaLoraHeadTmp?.Dispose();
        MlaLoraHeadTmp = grown;
        _mlaLoraHeadPerTokBytes = newPerTok;
        return true;
    }

    private bool _disposed;

    public long AllocatedBytes { get; private set; }

    public VulkanForwardState(
        VulkanDevice device,
        int hiddenSize, int numHeads, int numKvHeads, int headDim,
        int intermediateSize, int vocabSize, int initialSeqLen,
        int mlaNumHeads = 0, int mlaQkNopeHeadDim = 0, int mlaQkRopeHeadDim = 0,
        int mlaVHeadDim = 0, int mlaQLoraRank = 0, int mlaKvLoraRank = 0,
        int moeNumExperts = 0, int moeTopK = 0, int moeIntermediateSize = 0,
        int moeSharedIntermediateSize = 0, int moeNumSharedExperts = 0,
        bool mmvqEnabled = false,
        bool gemma4DualFfn = false,
        bool mlaAbsorbed = false)
    {
        _device = device;
        _mlaAbsorbed = mlaAbsorbed;
        _mmvqEnabled = mmvqEnabled;
        _gemma4DualFfn = gemma4DualFfn;
        _hiddenSize = hiddenSize;
        _numHeads = numHeads;
        _numKvHeads = numKvHeads;
        _headDim = headDim;
        _intermediateSize = intermediateSize;
        _vocabSize = vocabSize;
        _mlaNumHeads = mlaNumHeads;
        _mlaQkNopeHeadDim = mlaQkNopeHeadDim;
        _mlaQkRopeHeadDim = mlaQkRopeHeadDim;
        _mlaVHeadDim = mlaVHeadDim;
        _mlaQLoraRank = mlaQLoraRank;
        _mlaKvLoraRank = mlaKvLoraRank;
        _moeNumExperts = moeNumExperts;
        _moeTopK = moeTopK;
        _moeIntermediateSize = moeIntermediateSize;
        _moeSharedIntermediateSize = moeSharedIntermediateSize;
        _moeNumSharedExperts = moeNumSharedExperts;

        // Largest matmul inputDim (K) drives both Q8_1 activation scratches.
        // Sized to the down-projection's intermediate size, or hidden /
        // moe-intermediate where larger. int8 quant is per-32-block, so K must
        // be a multiple of 32 — round up defensively (any caller dispatches at
        // the model's natural K which is already a 32-multiple for Q8_0).
        if (_mmvqEnabled)
        {
            // numHeads * headDim: the o_proj input, wider than hidden and the FFN on some models (#1235: synthetic Flint at head_dim 128).
            int maxK = Math.Max(Math.Max(hiddenSize, intermediateSize), numHeads * headDim);
            if (moeIntermediateSize > 0) maxK = Math.Max(maxK, moeIntermediateSize);
            if (moeSharedIntermediateSize > 0) maxK = Math.Max(maxK, moeSharedIntermediateSize);
            _q8_1MaxK = (maxK + 31) / 32 * 32;
        }

        // LM-head logits are always one token (last). Positions buffer sized for some reasonable
        // default; grows with EnsureCapacity.
        // Logits are read back by the host EVERY decoded token — prefer a
        // HOST_CACHED memory type (the default write-combined host-visible type
        // reads at <1 GB/s on the CPU: ~0.4 ms per 49k-vocab row — issue #143).
        Logits = device.AllocateHostReadback((long)vocabSize * sizeof(float));
        PositionsBuffer = device.Allocate(Math.Max(1, initialSeqLen) * sizeof(int));
        TokenIdsBuffer = device.Allocate(Math.Max(1, initialSeqLen) * sizeof(int));

        // AllocateForCapacity allocates the per-seqLen prefill MMQ scratch
        // (Q8_1XqRows / Q8_1XdsRows) sized by _q8_1MaxK, so it must run after
        // _q8_1MaxK is set above.
        AllocateForCapacity(Math.Max(1, initialSeqLen));

        // Q8_1 activation-quantization scratch — decode-only (one row), so its
        // size is independent of seqLen capacity.
        if (_mmvqEnabled)
        {
            // Packed int8: K/4 uints. Scales: K/32 vec2.
            Q8_1Xq = device.AllocateDeviceLocal((long)(_q8_1MaxK / 4) * sizeof(uint));
            Q8_1Xds = device.AllocateDeviceLocal((long)(_q8_1MaxK / 32) * 2 * sizeof(float));
            AllocatedBytes += Q8_1Xq.Size + Q8_1Xds.Size;
        }
    }

    /// <summary>
    /// Ensures all scratch buffers are large enough to host <paramref name="seqLen"/> tokens.
    /// Grows monotonically; never shrinks.
    /// </summary>
    /// <returns><c>true</c> when scratch was re-allocated (so every cached VkBuffer handle
    /// is now stale); <c>false</c> when existing capacity was already sufficient.</returns>
    public bool EnsureCapacity(int seqLen)
    {
        if (seqLen <= _capacitySeqLen) return false;

        ReleaseLayerScratch();
        AllocateForCapacity(seqLen);
        return true;
    }

    /// <summary>
    /// Ensures the LoRA scratch buffers are sized for at least
    /// <paramref name="rank"/> × <paramref name="outputDim"/> at the current
    /// <see cref="EnsureCapacity"/>-honoured seqLen capacity. Allocated
    /// lazily (so non-LoRA forwards never pay this VRAM cost) and grows
    /// monotonically — multiple adapters with different ranks share one
    /// scratch sized to the largest seen so far.
    /// </summary>
    /// <returns>
    /// <c>true</c> when scratch was re-allocated (so cached descriptor sets
    /// pointing at the old <see cref="LoraTmp"/> / <see cref="LoraDelta"/> /
    /// <see cref="LoraDeltaSum"/> handles are now stale); <c>false</c> when
    /// existing capacity was sufficient.
    /// </returns>
    public bool EnsureLoraScratch(int rank, int outputDim)
    {
        if (rank <= 0) throw new ArgumentOutOfRangeException(nameof(rank));
        if (outputDim <= 0) throw new ArgumentOutOfRangeException(nameof(outputDim));

        bool needRealloc =
            LoraTmp is null || LoraDelta is null || LoraDeltaSum is null
            || rank > _loraCapacityRank
            || outputDim > _loraCapacityOutputDim;
        if (!needRealloc) return false;

        // Grow to the max ever requested (monotonic — small adapters
        // benefit from a previous larger allocation; large adapters force
        // a one-shot resize).
        int newRank = Math.Max(_loraCapacityRank, rank);
        int newOutputDim = Math.Max(_loraCapacityOutputDim, outputDim);

        long tmpBytes = (long)_capacitySeqLen * newRank * sizeof(float);
        long deltaBytes = (long)_capacitySeqLen * newOutputDim * sizeof(float);

        // #2143: no rank cap, so the growth is admitted against free device memory, and the new buffers are allocated BEFORE the old ones are released: a refusal or a failed
        // allocation leaves the previous (valid) scratch and capacities in place, never disposed buffers behind non-null fields. The capacities reset to 0 at every EnsureCapacity
        // regrow, so a far larger adapter's columns are given back at the next regrow.
        VulkanLoraAdmission.EnsureFits(_device, $"LoRA rank-{newRank} scratch for {_capacitySeqLen} tokens", tmpBytes + 2 * deltaBytes);
        VulkanDevice.Buffer? tmp = null, delta = null, deltaSum = null;
        try
        {
            // Device-local: written by matmul_f32 / add kernels, never host-mapped.
            tmp = _device.AllocateDeviceLocal(tmpBytes);
            delta = _device.AllocateDeviceLocal(deltaBytes);
            deltaSum = _device.AllocateDeviceLocal(deltaBytes);
        }
        catch
        {
            tmp?.Dispose(); delta?.Dispose(); deltaSum?.Dispose();
            throw;
        }
        LoraTmp?.Dispose();
        LoraDelta?.Dispose();
        LoraDeltaSum?.Dispose();
        LoraTmp = tmp;
        LoraDelta = delta;
        LoraDeltaSum = deltaSum;
        _loraCapacityRank = newRank;
        _loraCapacityOutputDim = newOutputDim;
        return true;
    }

    private void AllocateForCapacity(int seqLen)
    {
        long hiddenBytes = (long)seqLen * _hiddenSize * sizeof(float);
        long qBytes = (long)seqLen * _numHeads * _headDim * sizeof(float);
        long kvBytes = (long)seqLen * _numKvHeads * _headDim * sizeof(float);
        long ffnBytes = (long)seqLen * _intermediateSize * sizeof(float);

        // Buffers never read or written from the host go device-local — the
        // driver can pick its tiled / swizzled native layout instead of the
        // host-coherent linear layout that Allocate() returns. On UMA (Strix
        // Halo iGPU) this lets the compute path use the GPU's preferred
        // memory access pattern; on dGPU it keeps the bytes off the
        // PCIe-host-coherent path.
        //
        // Bias-add receiver buffers (Q, K, V, NormOutput, FfnGate, FfnUp)
        // stay host-visible because AddBiasRows host-maps them when a bias
        // tensor is present. SmolLM-135M has no biases so the host-map
        // never fires, but Phi-3 / Qwen3 / DeepSeek-V2 do — moving them
        // requires a bias_add_f32 compute kernel (issue #7).
        _hiddenSlots[0] = _device.AllocateDeviceLocal(hiddenBytes);
        _hiddenSlots[1] = _device.AllocateDeviceLocal(hiddenBytes);
        _hiddenIdx = 0;
        NormOutput = _device.Allocate(hiddenBytes);

        Q = _device.Allocate(qBytes);
        K = _device.Allocate(kvBytes);
        V = _device.Allocate(kvBytes);
        AttnOutput = _device.AllocateDeviceLocal(qBytes);

        FfnGate = _device.Allocate(ffnBytes);
        FfnUp = _device.Allocate(ffnBytes);
        SiluOutput = _device.AllocateDeviceLocal(ffnBytes);

        long mlaBytes = AllocateMlaScratch(seqLen);
        long moeBytes = AllocateMoeScratch(seqLen);

        long gemma4Bytes = 0;
        if (_gemma4DualFfn)
        {
            Gemma4DenseResult = _device.AllocateDeviceLocal(hiddenBytes);
            Gemma4MoeResult = _device.AllocateDeviceLocal(hiddenBytes);
            gemma4Bytes = hiddenBytes * 2;
        }

        // Resize positions buffer — host writes positions per forward.
        PositionsBuffer.Dispose();
        PositionsBuffer = _device.Allocate((long)seqLen * sizeof(int));
        TokenIdsBuffer.Dispose();
        TokenIdsBuffer = _device.Allocate((long)seqLen * sizeof(int));

        // Prefill MMQ activation scratch — [seqLen, maxK] packed int8 + scales.
        // Only when the dp4a path is wired (mmvqEnabled). Released alongside the
        // other layer scratch in ReleaseLayerScratch, re-allocated here.
        long mmqRowsBytes = 0;
        if (_mmvqEnabled && _q8_1MaxK > 0)
        {
            Q8_1XqRows = _device.AllocateDeviceLocal((long)seqLen * (_q8_1MaxK / 4) * sizeof(uint));
            Q8_1XdsRows = _device.AllocateDeviceLocal((long)seqLen * (_q8_1MaxK / 32) * 2 * sizeof(float));
            _q8_1RowsMaxK = _q8_1MaxK;
            mmqRowsBytes = Q8_1XqRows.Size + Q8_1XdsRows.Size;
        }

        _capacitySeqLen = seqLen;

        // hiddenBytes × 3: two hidden slots (HiddenState/AddScratch rotate) + NormOutput.
        AllocatedBytes = hiddenBytes * 3 + qBytes * 2 + kvBytes * 2 + ffnBytes * 3
                       + mlaBytes + moeBytes + mmqRowsBytes + gemma4Bytes
                       + (long)_vocabSize * sizeof(float) + (long)seqLen * sizeof(int);
    }

    private long AllocateMoeScratch(int seqLen)
    {
        if (_moeNumExperts == 0) return 0;

        long routerBytes = (long)seqLen * _moeNumExperts * sizeof(float);
        long topkIdxBytes = (long)seqLen * _moeTopK * sizeof(int);
        long topkWtBytes = (long)seqLen * _moeTopK * sizeof(float);
        long expandedBytes = (long)seqLen * _moeTopK * _hiddenSize * sizeof(float);
        long interBytes = (long)seqLen * _moeTopK * _moeIntermediateSize * sizeof(float);
        long downBytes = expandedBytes;
        long expertCountsBytes = (long)_moeNumExperts * sizeof(uint);
        long expertOffsetsBytes = (long)(_moeNumExperts + 1) * sizeof(uint);
        long routedRowsBytes = (long)seqLen * _moeTopK * sizeof(uint);

        MoeRouterLogits = _device.AllocateDeviceLocal(routerBytes);
        MoeTopkIndices = _device.AllocateDeviceLocal(topkIdxBytes);
        MoeTopkWeights = _device.AllocateDeviceLocal(topkWtBytes);
        MoeExpandedInput = _device.AllocateDeviceLocal(expandedBytes);
        MoeGateInter = _device.AllocateDeviceLocal(interBytes);
        MoeUpInter = _device.AllocateDeviceLocal(interBytes);
        MoeSiluInter = _device.AllocateDeviceLocal(interBytes);
        MoeDownRows = _device.AllocateDeviceLocal(downBytes);
        MoeExpertCounts = _device.AllocateDeviceLocal(expertCountsBytes);
        MoeExpertOffsets = _device.AllocateDeviceLocal(
            Math.Max(expertOffsetsBytes, Kernels.MoeBuildTileListKernel.OffsetsBufferUints(_moeNumExperts, seqLen * _moeTopK) * sizeof(uint)));
        MoeGroupDispatchArgs = _device.AllocateDeviceLocal(2 * Kernels.MoeBuildTileListKernel.ArgsStrideBytes);
        MoeExpertCounters = _device.AllocateDeviceLocal(expertCountsBytes);
        MoePermutation = _device.AllocateDeviceLocal(routedRowsBytes);
        MoeRowScale = _device.AllocateDeviceLocal(routedRowsBytes);
        MoeGroupedHidden = _device.AllocateDeviceLocal(expandedBytes);
        MoeGroupedGateInter = _device.AllocateDeviceLocal(interBytes);
        MoeGroupedUpInter = _device.AllocateDeviceLocal(interBytes);

        long total = routerBytes + topkIdxBytes + topkWtBytes + expandedBytes
                   + interBytes * 3 + downBytes
                   + expertCountsBytes * 2 + expertOffsetsBytes + routedRowsBytes
                   + expandedBytes + interBytes * 2 + routedRowsBytes;

        // Indexed-MMVQ expanded-activation Q8_1 scratch (issue #137): sized
        // for seqLen*topK rows of the largest contraction dim (_q8_1MaxK
        // covers hidden AND moeIntermediate). Shared by the gate/up (K =
        // hidden) and down (K = moeIntermediate) quantizations within a layer
        // — the second overwrites the first after the gate/up dispatches.
        if (_mmvqEnabled && _q8_1MaxK > 0)
        {
            long moeRows = (long)seqLen * _moeTopK;
            MoeQ8_1Xq = _device.AllocateDeviceLocal(moeRows * (_q8_1MaxK / 4) * sizeof(uint));
            MoeQ8_1Xds = _device.AllocateDeviceLocal(moeRows * (_q8_1MaxK / 32) * 2 * sizeof(float));
            total += MoeQ8_1Xq.Size + MoeQ8_1Xds.Size;
        }

        if (_moeNumSharedExperts > 0)
        {
            long sharedInterBytes = (long)seqLen * _moeSharedIntermediateSize * sizeof(float);
            long sharedHiddenBytes = (long)seqLen * _hiddenSize * sizeof(float);

            MoeSharedInput = _device.AllocateDeviceLocal(sharedHiddenBytes);
            MoeSharedGate = _device.AllocateDeviceLocal(sharedInterBytes);
            MoeSharedUp = _device.AllocateDeviceLocal(sharedInterBytes);
            MoeSharedSilu = _device.AllocateDeviceLocal(sharedInterBytes);
            MoeSharedDown = _device.AllocateDeviceLocal(sharedHiddenBytes);
            MoeSharedSumA = _device.AllocateDeviceLocal(sharedHiddenBytes);
            MoeSharedSumB = _device.AllocateDeviceLocal(sharedHiddenBytes);

            // Per-token gate logits — only used by the Qwen1.5-MoE sigmoid
            // gate path. Allocated unconditionally when shared experts exist
            // so the same state object covers both DeepSeek (unused) and
            // Qwen1.5-MoE (used) layers; the size is tiny (seqLen × 4B).
            long gateLogitBytes = (long)seqLen * sizeof(float);
            MoeSharedGateLogits = _device.AllocateDeviceLocal(gateLogitBytes);

            total += sharedInterBytes * 3 + sharedHiddenBytes * 4 + gateLogitBytes;
        }

        return total;
    }

    /// <summary>Upper bound on split-KV partitions of the absorbed-MLA decode attention (must match the shader).</summary>
    public const int MlaSplitMaxSplits = 32;
    /// <summary>Largest token count (rows = tokens x heads) the split-KV absorbed attention handles; larger chunks run unsplit.</summary>
    public const int MlaSplitMaxRows = 4;

    private long AllocateMlaScratch(int seqLen)
    {
        if (_mlaNumHeads == 0) return 0;

        int qkHeadDim = _mlaQkNopeHeadDim + _mlaQkRopeHeadDim;
        long qLatentBytes = _mlaQLoraRank > 0 ? (long)seqLen * _mlaQLoraRank * sizeof(float) : 0;
        long qBytes = (long)seqLen * _mlaNumHeads * qkHeadDim * sizeof(float);
        long kvLatentBytes = (long)seqLen * _mlaKvLoraRank * sizeof(float);
        long kvBExpandedBytes = (long)seqLen * _mlaNumHeads * (_mlaQkNopeHeadDim + _mlaVHeadDim) * sizeof(float);
        long kNopeBytes = (long)seqLen * _mlaNumHeads * _mlaQkNopeHeadDim * sizeof(float);
        long vBytes = (long)seqLen * _mlaNumHeads * _mlaVHeadDim * sizeof(float);
        long kPeBytes = (long)seqLen * _mlaQkRopeHeadDim * sizeof(float);
        long attnOutBytes = (long)seqLen * _mlaNumHeads * _mlaVHeadDim * sizeof(float);

        // Latent / latent-norm only when the Q path is LoRA-factored.
        if (_mlaQLoraRank > 0)
        {
            MlaQLatent = _device.AllocateDeviceLocal(qLatentBytes);
            MlaQLatentNorm = _device.AllocateDeviceLocal(qLatentBytes);
        }
        MlaQ = _device.AllocateDeviceLocal(qBytes);
        if (_mlaAbsorbed)
        {
            // Absorbed MLA (#913): no expanded per-head K/V, no standalone latent buffers. The attention reads the
            // [kvLoraRank + qkRope] latent cache directly; Q is pre-multiplied by k_b into the same 576-wide space.
            long cDim = _mlaKvLoraRank + _mlaQkRopeHeadDim;
            long kvABytes = (long)seqLen * cDim * sizeof(float);
            long qAbsBytes = (long)seqLen * _mlaNumHeads * cDim * sizeof(float);
            long latOutBytes = (long)seqLen * _mlaNumHeads * _mlaKvLoraRank * sizeof(float);
            long absAttnOut = (long)seqLen * _mlaNumHeads * _mlaVHeadDim * sizeof(float);
            long splitO = (long)MlaSplitMaxSplits * MlaSplitMaxRows * _mlaNumHeads * _mlaKvLoraRank * sizeof(float);
            long splitML = (long)MlaSplitMaxSplits * MlaSplitMaxRows * _mlaNumHeads * 2 * sizeof(float);
            MlaKvA = _device.AllocateDeviceLocal(kvABytes);
            MlaCKvScratch = _device.AllocateDeviceLocal(kvABytes);
            MlaQAbs = _device.AllocateDeviceLocal(qAbsBytes);
            MlaLatOut = _device.AllocateDeviceLocal(latOutBytes);
            MlaAttnOutput = _device.AllocateDeviceLocal(absAttnOut);
            MlaSplitO = _device.AllocateDeviceLocal(splitO);
            MlaSplitML = _device.AllocateDeviceLocal(splitML);
            return qLatentBytes * 2 + qBytes + kvABytes * 2 + qAbsBytes + latOutBytes + absAttnOut + splitO + splitML;
        }
        MlaKvLatent = _device.AllocateDeviceLocal(kvLatentBytes);
        MlaKvLatentNorm = _device.AllocateDeviceLocal(kvLatentBytes);
        MlaKvBExpanded = _device.AllocateDeviceLocal(kvBExpandedBytes);
        MlaKNope = _device.AllocateDeviceLocal(kNopeBytes);
        MlaV = _device.AllocateDeviceLocal(vBytes);
        MlaKPe = _device.AllocateDeviceLocal(kPeBytes);
        MlaAttnOutput = _device.AllocateDeviceLocal(attnOutBytes);

        return qLatentBytes * 2 + qBytes + kvLatentBytes * 2 + kvBExpandedBytes
             + kNopeBytes + vBytes + kPeBytes + attnOutBytes;
    }

    private void ReleaseLayerScratch()
    {
        _hiddenSlots[0]?.Dispose();
        _hiddenSlots[1]?.Dispose();
        _hiddenSlots[0] = null!;
        _hiddenSlots[1] = null!;
        NormOutput?.Dispose();
        Q?.Dispose();
        K?.Dispose();
        V?.Dispose();
        AttnOutput?.Dispose();
        FfnGate?.Dispose();
        FfnUp?.Dispose();
        SiluOutput?.Dispose();

        MlaQLatent?.Dispose(); MlaQLatent = null;
        MlaQLatentNorm?.Dispose(); MlaQLatentNorm = null;
        MlaQ?.Dispose(); MlaQ = null;
        MlaKvLatent?.Dispose(); MlaKvLatent = null;
        MlaKvLatentNorm?.Dispose(); MlaKvLatentNorm = null;
        MlaKvBExpanded?.Dispose(); MlaKvBExpanded = null;
        MlaKNope?.Dispose(); MlaKNope = null;
        MlaV?.Dispose(); MlaV = null;
        MlaKPe?.Dispose(); MlaKPe = null;
        MlaAttnOutput?.Dispose(); MlaAttnOutput = null;
        MlaKvA?.Dispose(); MlaKvA = null;
        MlaCKvScratch?.Dispose(); MlaCKvScratch = null;
        MlaQAbs?.Dispose(); MlaQAbs = null;
        MlaLatOut?.Dispose(); MlaLatOut = null;
        MlaSplitO?.Dispose(); MlaSplitO = null;
        MlaSplitML?.Dispose(); MlaSplitML = null;

        MoeRouterLogits?.Dispose(); MoeRouterLogits = null;
        MoeTopkIndices?.Dispose(); MoeTopkIndices = null;
        MoeTopkWeights?.Dispose(); MoeTopkWeights = null;
        MoeExpandedInput?.Dispose(); MoeExpandedInput = null;
        MoeGateInter?.Dispose(); MoeGateInter = null;
        MoeUpInter?.Dispose(); MoeUpInter = null;
        MoeSiluInter?.Dispose(); MoeSiluInter = null;
        MoeDownRows?.Dispose(); MoeDownRows = null;
        MoeExpertCounts?.Dispose(); MoeExpertCounts = null;
        MoeExpertOffsets?.Dispose(); MoeExpertOffsets = null;
        MoeGroupDispatchArgs?.Dispose(); MoeGroupDispatchArgs = null;
        MoeExpertCounters?.Dispose(); MoeExpertCounters = null;
        MoePermutation?.Dispose(); MoePermutation = null;
        MoeRowScale?.Dispose(); MoeRowScale = null;
        MoeGroupedHidden?.Dispose(); MoeGroupedHidden = null;
        MoeGroupedGateInter?.Dispose(); MoeGroupedGateInter = null;
        MoeGroupedUpInter?.Dispose(); MoeGroupedUpInter = null;
        MoeQ8_1Xq?.Dispose(); MoeQ8_1Xq = null;
        MoeQ8_1Xds?.Dispose(); MoeQ8_1Xds = null;

        Gemma4DenseResult?.Dispose(); Gemma4DenseResult = null;
        Gemma4MoeResult?.Dispose(); Gemma4MoeResult = null;

        MoeSharedInput?.Dispose(); MoeSharedInput = null;
        MoeSharedGate?.Dispose(); MoeSharedGate = null;
        MoeSharedUp?.Dispose(); MoeSharedUp = null;
        MoeSharedSilu?.Dispose(); MoeSharedSilu = null;
        MoeSharedDown?.Dispose(); MoeSharedDown = null;
        MoeSharedSumA?.Dispose(); MoeSharedSumA = null;
        MoeSharedSumB?.Dispose(); MoeSharedSumB = null;
        MoeSharedGateLogits?.Dispose(); MoeSharedGateLogits = null;

        // LoRA scratch (Phase 4b) — sized in seqLen × rank / outputDim, so
        // it grows alongside the main scratch on EnsureCapacity. Reset the
        // capacity counters so the next EnsureLoraScratch call re-allocates
        // at the new seqLen.
        LoraTmp?.Dispose(); LoraTmp = null;
        LoraDelta?.Dispose(); LoraDelta = null;
        LoraDeltaSum?.Dispose(); LoraDeltaSum = null;
        MlaLoraHeadTmp?.Dispose(); MlaLoraHeadTmp = null;
        _mlaLoraHeadPerTokBytes = 0;
        _loraCapacityRank = 0;
        _loraCapacityOutputDim = 0;

        // Prefill MMQ activation scratch — sized in seqLen × maxK, grows with
        // EnsureCapacity, so it is released here and re-allocated in
        // AllocateForCapacity at the new seqLen.
        Q8_1XqRows?.Dispose(); Q8_1XqRows = null;
        Q8_1XdsRows?.Dispose(); Q8_1XdsRows = null;
        _q8_1RowsMaxK = 0;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        ReleaseLayerScratch();
        Logits?.Dispose();
        PositionsBuffer?.Dispose();
        TokenIdsBuffer?.Dispose();
        Q8_1Xq?.Dispose();
        Q8_1Xds?.Dispose();
    }
}
