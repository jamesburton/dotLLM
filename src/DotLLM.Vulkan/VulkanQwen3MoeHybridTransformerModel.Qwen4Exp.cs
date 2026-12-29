using DotLLM.Core.Models;
using DotLLM.Core.Configuration;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Narrow internal surface through which <see cref="VulkanQwen4ExpTransformerModel"/> drives this class's already-validated
/// building blocks (Gated-DeltaNet layer, full-GQA attention layer, routed+shared MoE layer, quant-aware matmul dispatcher) on its
/// own residual plumbing. Qwen4-Exp is a Qwen3.5-style GDN/attention + MoE hybrid whose only structural differences are the
/// 4-stream gated residual around each block (which replaces the pre-norms and residual adds) and the sigmoid GDN output gate,
/// so it composes this model instead of forking ~1500 lines of kernels.
/// </summary>
public sealed partial class VulkanQwen3MoeHybridTransformerModel
{
    internal VulkanDevice Q4Device => _device;
    internal VulkanQwen3MoeHybridForwardState Q4State => _state;
    internal VulkanQwen3MoeHybridWeights Q4Weights => _weights;
    internal VulkanQwen3MoeHybridKernels Q4Kernels => _kernels;
    internal VulkanDevice.SubmitContext Q4Submit => _submit;

    /// <summary>Grows the per-forward scratch to <paramref name="seqLen"/> rows; true when buffers were re-created (descriptor caches were dropped).</summary>
    internal bool Q4EnsureCapacity(int seqLen)
    {
        _submit.DrainPipelined();   // never re-create scratch / reset descriptor pools under submissions an aborted forward left in flight (#2239 V4)
        bool resized;
        try { resized = _state.EnsureCapacity(seqLen); }
        catch (Interop.VulkanException e) when (e.ErrorCode is -2 or -1)   // out of device / host memory (#880)
        {
            throw new InvalidOperationException(Qwen4ExpResidencyPlan.ScratchGrowthMessage(seqLen, e.Message), e);
        }
        if (resized) { _kernels.InvalidateAll(); _iqF16Prefill?.InvalidateDescriptorCache(); _edge0Kernels?.InvalidateDescriptorCache(); _draftRows?.InvalidateDescriptorCache(); }
        return resized;
    }

    /// <summary>Drops every cached descriptor set (call after re-creating buffers the caller feeds into this model's kernels).</summary>
    internal void Q4InvalidateCaches() { _kernels.InvalidateAll(); _iqF16Prefill?.InvalidateDescriptorCache(); _edge0Kernels?.InvalidateDescriptorCache(); _draftRows?.InvalidateDescriptorCache(); }

    internal void Q4UploadPositions(ReadOnlySpan<int> positions) => UploadPositions(positions);

    internal void Q4RecordEmbedding(nint cmdBuf, ReadOnlySpan<int> tokenIds) => RecordEmbeddingGather(cmdBuf, tokenIds);

    /// <summary>Test seam (mutant, #2291): the read-only verify scan writes the live GDN state (<c>write_state</c> stuck on), so the commit replays the rows on top of an already-advanced state. False in production.</summary>
    internal bool Q4MutantVerifyWritesState { get; set; }

    internal void Q4RecordGdn(nint cmdBuf, int layer, int seqLen, float eps, VulkanGdnStateCache gdnCache, GdnPostScanGateF32Kernel sigmoidGate,
                              Q4GdnRowSnapshots? snap = null, Q4GdnReplayRecord? rec = null)
        => RecordGdnLayer(cmdBuf, layer, _weights.Layers[layer].Gdn!.Value, seqLen, eps, gdnCache, sigmoidGate, snap, rec);

    /// <summary>
    /// Copies between the forward's scan-input buffers (q, k, v, g, beta) and GDN layer <paramref name="gdnOrdinal"/>'s region of <paramref name="rec"/>, rows 0 ..
    /// <paramref name="rows"/>-1: into the record (<paramref name="toRecord"/>), or back out of it for a replay.
    /// </summary>
    private void RecordGdnRowRecs(nint cmdBuf, Q4GdnReplayRecord rec, int gdnOrdinal, int rows, bool toRecord)
    {
        int kDim = _gdn.NKHead * _gdn.DState, vDim = _gdn.NVHead * _gdn.DState, nV = _gdn.NVHead;
        long off = rec.RecOffset(gdnOrdinal);
        Span<(VulkanDevice.Buffer Buf, int Width)> parts =
        [
            (_state.GdnQBuf, kDim), (_state.GdnKBuf, kDim), (_state.GdnVBuf, vDim), (_state.GdnAlphaBuf, nV), (_state.GdnBetaBuf, nV),
        ];
        foreach (var (buf, width) in parts)
        {
            ulong size = (ulong)((long)rows * width * sizeof(float));
            if (toRecord) RecordCopyBufferRange(cmdBuf, buf, rec.Rec, srcOffset: 0, dstOffset: (ulong)off, size: size);
            else RecordCopyBufferRange(cmdBuf, rec.Rec, buf, srcOffset: (ulong)off, dstOffset: 0, size: size);
            off += (long)rec.Capacity * width * sizeof(float);
        }
    }

    /// <summary>
    /// Records the commit of the first <paramref name="rows"/> recorded verify rows into the untouched live GDN state (#2291): each layer's conv window after row
    /// <paramref name="convRow"/> (= <c>rows - 1</c>), then the shipping multi-token scan over the recorded inputs (its output is scratch). The state it leaves is the one the same scan would have
    /// left over those rows, i.e. what a forward of <paramref name="rows"/> rows leaves. The scratch rows it borrows were sized by the verify forward that recorded them.
    /// </summary>
    internal void Q4RecordGdnReplay(nint cmdBuf, Q4GdnReplayRecord rec, VulkanGdnStateCache gdnCache, int rows, int convRow)
    {
        long convBytes = (long)gdnCache.ConvStateElements * sizeof(float);
        int nVHead = _gdn.NVHead, nKHead = _gdn.NKHead, dState = _gdn.DState;
        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        if (convBytes > 0)
            for (int l = 0; l < gdnCache.NumGdnLayers; l++)
                RecordCopyBufferRange(cmdBuf, rec.ConvRows, gdnCache.GetConvStateBuffer(l),
                    srcOffset: (ulong)rec.ConvOffset(l, convRow), dstOffset: 0, size: (ulong)convBytes);
        for (int l = 0; l < gdnCache.NumGdnLayers; l++)
        {
            if (l > 0) KernelSupport.ComputeToTransferBarrier(cmdBuf);   // the previous layer's scan has read the staging buffers
            RecordGdnRowRecs(cmdBuf, rec, l, rows, toRecord: false);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            _kernels.GdnScanMultiToken.Record(cmdBuf,
                state: gdnCache.GetGdnStateBuffer(l),
                q: _state.GdnQBuf, k: _state.GdnKBuf, v: _state.GdnVBuf,
                g: _state.GdnAlphaBuf, beta: _state.GdnBetaBuf,
                output: _state.GdnOut,
                seqLen: rows, nVHead: nVHead, nKHead: nKHead, dState: dState);
        }
        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
    }

    /// <summary>Device bytes of a <see cref="Q4GdnReplayRecord"/> for <paramref name="rows"/> rows over <paramref name="gdnLayers"/> GDN layers.</summary>
    internal long Q4ReplayRecordBytes(int gdnLayers, int rows) => Q4GdnReplayRecord.Bytes(_gdn, gdnLayers, rows).Total;

    /// <summary>Allocates a replay record for <paramref name="rows"/> rows (the caller drops the descriptor caches afterwards).</summary>
    internal Q4GdnReplayRecord Q4CreateReplayRecord(VulkanDevice device, int gdnLayers, int rows)
    {
        var (rec, conv, _) = Q4GdnReplayRecord.Bytes(_gdn, gdnLayers, rows);
        return new Q4GdnReplayRecord(_gdn, rows, device.AllocateDeviceLocal(Math.Max(rec, 4)), device.AllocateDeviceLocal(Math.Max(conv, 4)));
    }

    /// <summary>GDN ordinal of absolute layer <paramref name="layer"/> (-1 for attention layers).</summary>
    internal int Q4GdnOrdinal(int layer) => _gdnLayerOrdinal[layer];

    /// <summary>Optional QSA hook (#819): consulted by the full-attention layer after the K/V cache update; true = it produced <c>AttnOutput</c>.</summary>
    internal IQ4AttentionHook? Q4AttentionHook { get; set; }

    /// <summary>
    /// qwen4exp 2..8-row verify forwards attend with the per-row split-KV kernel (the 1-row decode kernel's arithmetic at each row's own length) instead of the
    /// f16 coopmat flash attention. <c>DOTLLM_VK_Q4E_SPLITKV_ROWS=0</c> (or setting this) restores the flash path.
    /// </summary>
    internal static bool Q4SplitKvRows { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_SPLITKV_ROWS") != "0";

    /// <summary>Test hook: dispatches recorded through the per-row split-KV kernel.</summary>
    internal long Q4SplitKvRowsDispatches => _kernels.SplitKvRowsAttention?.RecordCount ?? 0;

    private static bool IsConsecutive(ReadOnlySpan<int> positions)
    {
        for (int i = 1; i < positions.Length; i++) if (positions[i] != positions[0] + i) return false;
        return true;
    }

    internal void Q4RecordAttention(nint cmdBuf, int layer, int seqLen, ReadOnlySpan<int> positions, VulkanNemotronHKvCache kvCache)
        => RecordFullAttnLayer(cmdBuf, layer, _weights.Layers[layer].Attention!.Value, seqLen, positions,
            Config.NumAttentionHeads, _weights.Layers[layer].Attention!.Value.NumKvHeads, Config.HeadDim, kvCache);

    /// <summary>MoE on the block input already in <c>NormOutput</c>; the caller staged a copy of it in <c>MoeSharedInput</c> (no post-attention norm exists). Result lands in <c>NormOutput</c>.</summary>
    internal void Q4RecordMoe(nint cmdBuf, VulkanQwen3MoeMoeUpload.LayerBundle bundle, int seqLen, int layer = -1)
    {
        if (_currentLora is not null && layer < 0) throw new InvalidOperationException("A LoRA adapter is active but the MoE record was not told its layer.");
        _loraLayer = layer;   // both branches below record the MoE with this layer's LoRA sites
        // Diagnostics only (#2239 S0), both off by default: the class suffix labels the MoE stage rows, the census logs per-layer counter deltas.
        if (MoeStageProfileEnabled) Q4MoeClass = Q4MoeClassLast = MoeClassLabel(bundle);
        _q4RouteLayer = layer;
        Q4Tap(cmdBuf, "moe.in", layer, _state.NormOutput, seqLen, Config.HiddenSize);   // #2290 test-only taps
        if (!Q4CensusEnabled) { RecordMoeLayer(cmdBuf, bundle, postAttnNormWeight: null, seqLen, Config.HiddenSize, Config.NormEpsilon); Q4MoeClass = null; Q4Tap(cmdBuf, "moe.out", layer, _state.NormOutput, seqLen, Config.HiddenSize); return; }
        var moe0 = (long[])MoePathCounts.Clone(); var sr0 = (long[])SmallRowPathCounts.Clone(); long f0 = Q4MoeFusedLayers, c0 = Q4CombineFusedLayers;
        RecordMoeLayer(cmdBuf, bundle, postAttnNormWeight: null, seqLen, Config.HiddenSize, Config.NormEpsilon);
        var parts = new List<string>();
        foreach (var p in Enum.GetValues<MoePath>()) if (MoePathCounts[(int)p] != moe0[(int)p]) parts.Add($"{p}+{MoePathCounts[(int)p] - moe0[(int)p]}");
        foreach (var p in Enum.GetValues<SmallRowPath>()) if (SmallRowPathCounts[(int)p] != sr0[(int)p]) parts.Add($"{p}+{SmallRowPathCounts[(int)p] - sr0[(int)p]}");
        if (Q4MoeFusedLayers != f0) parts.Add("Q4MoeFused");
        if (Q4CombineFusedLayers != c0) parts.Add("Q4CombineFused");
        Q4MoeClass = null;
        Q4CensusLog.Add((layer, seqLen, MoeClassLabel(bundle), string.Join(" ", parts)));
    }

    /// <summary>
    /// Diagnostic (#2239 multi-row experts), timing/analysis only, off by default: 1 = capture the 2..8-row top-k expert ids of every layer
    /// (read with <see cref="Q4TakeRouteCapture"/>); 2 = overwrite rows 1..N-1 of the ids with row 0's (perfect expert reuse ceiling arm: OUTPUTS ARE GARBAGE).
    /// </summary>
    internal static int Q4RouteDebug { get; set; }
    private int _q4RouteLayer = -1;
    private VulkanDevice.Buffer? _q4RouteCapture;
    private const int RouteCaptureSlots = 64;
    internal const int RouteFullLayers = 64, RouteFullRows = 2048, RouteFullSlots = RouteFullRows * 8;
    private VulkanDevice.Buffer? _q4RouteFull, _q4RouteReplayBuf;
    private int[]? _q4RouteReplaySrc;
    /// <summary>Diagnostic (#2239 P8): <c>[RouteFullLayers][RouteFullSlots]</c> top-k ids replayed while <see cref="Q4RouteDebug"/> = 4.</summary>
    internal static int[]? Q4RouteReplay { get; set; }

    /// <summary>Reads back the ids captured by <see cref="Q4RouteDebug"/> = 3: <c>[RouteFullLayers][RouteFullSlots]</c>.</summary>
    internal int[] Q4TakeRouteFull()
    {
        var raw = new float[RouteFullLayers * RouteFullSlots];
        if (_q4RouteFull is null) return new int[raw.Length];
        _device.Download(_q4RouteFull, raw);
        return System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(raw.AsSpan()).ToArray();
    }

    private void RecordRouteDebug(nint cmdBuf, int seqLen, int topK)
    {
        int bytes = seqLen * topK * sizeof(int);
        if (Q4RouteDebug == 1 && _q4RouteLayer >= 0 && seqLen * topK <= RouteCaptureSlots)
        {
            _q4RouteCapture ??= _device.AllocateDeviceLocal(256L * RouteCaptureSlots * sizeof(int));
            if (_q4RouteLayer >= 256) return;
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.MoeTopkIndices, _q4RouteCapture, 0, (ulong)(_q4RouteLayer * RouteCaptureSlots * sizeof(int)), (ulong)bytes);
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        }
        else if (Q4RouteDebug == 3 && _q4RouteLayer is >= 0 and < RouteFullLayers && seqLen <= RouteFullRows && topK <= 8)
        {
            // #2239 P8: capture every row's top-k ids of every layer (real-vs-random routing histograms).
            _q4RouteFull ??= _device.AllocateDeviceLocal((long)RouteFullLayers * RouteFullSlots * sizeof(int));
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.MoeTopkIndices, _q4RouteFull, 0, (ulong)((long)_q4RouteLayer * RouteFullSlots * sizeof(int)), (ulong)bytes);
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        }
        else if (Q4RouteDebug == 4 && _q4RouteLayer is >= 0 and < RouteFullLayers && seqLen <= RouteFullRows && topK <= 8 && Q4RouteReplay is { } replay)
        {
            // #2239 P8: replay a captured routing (ids only; the router weights stay this forward's) so the MoE runs another prompt's
            // expert histogram on this prompt's activations. Timing attribution only: OUTPUTS ARE GARBAGE.
            if (_q4RouteReplayBuf is null || _q4RouteReplaySrc != replay)
            {
                _q4RouteReplayBuf?.Dispose();
                _q4RouteReplayBuf = _device.AllocateDeviceLocal((long)replay.Length * sizeof(int));
                _device.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(replay.AsSpan()), _q4RouteReplayBuf);
                _q4RouteReplaySrc = replay;
            }
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _q4RouteReplayBuf, _state.MoeTopkIndices, (ulong)((long)_q4RouteLayer * RouteFullSlots * sizeof(int)), 0, (ulong)bytes);
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        }
        else if (Q4RouteDebug == 2)
        {
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            for (int r = 1; r < seqLen; r++)
                RecordCopyBufferRange(cmdBuf, _state.MoeTopkIndices, _state.MoeTopkIndices, 0, (ulong)(r * topK * sizeof(int)), (ulong)(topK * sizeof(int)));
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        }
    }

    /// <summary>Reads back the ids captured by <see cref="Q4RouteDebug"/> = 1: <c>[layers][RouteCaptureSlots]</c>, valid slots = rows * topK.</summary>
    internal int[] Q4TakeRouteCapture(int layers)
    {
        var raw = new float[layers * RouteCaptureSlots];
        if (_q4RouteCapture is null) return new int[raw.Length];
        _device.Download(_q4RouteCapture, raw);
        return System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(raw.AsSpan()).ToArray();
    }

    /// <summary>Diagnostic (#2239 S0): per-layer record of which MoE arms ran (counter deltas around one <see cref="Q4RecordMoe"/>). Off unless <see cref="Q4CensusEnabled"/>.</summary>
    internal static bool Q4CensusEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_CENSUS") == "1";
    internal readonly List<(int Layer, int Rows, string Class, string Paths)> Q4CensusLog = new();

    /// <summary>Layer-class suffix appended to MoE stage labels while stage profiling is on, e.g. <c>[IQ4_XS/Q5_K]</c> = gate+up type / down type.</summary>
    internal string? Q4MoeClass;
    internal string? Q4MoeClassLast;
    private static string MoeClassLabel(VulkanQwen3MoeMoeUpload.LayerBundle b)
        => $"[{b.W1QuantType}{(b.W3QuantType == b.W1QuantType ? "" : "+" + b.W3QuantType)}/{b.W2QuantType}]";

    /// <summary>The delta of a qwen4exp site the host records itself (the gated-residual mixers, #2252): <paramref name="proj"/> of <paramref name="layer"/> (-1 = the head mixer), a no-op without an active adapter or a staged entry.</summary>
    internal void Q4RecordLora(nint cmdBuf, int layer, string proj, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int rows, int inputDim, int outputDim)
        => ApplyLoraVk(cmdBuf, layer, proj, x, y, rows, inputDim, outputDim);

    /// <summary>True while a LoRA adapter is active and targets <paramref name="proj"/> of <paramref name="layer"/> (lets a host skip a fused path that has no delta hook).</summary>
    /// <remarks>A non-counting probe (<see cref="VulkanLoraAdapter.Has(int, string)"/>, #2219): the delta's own apply is the read. Honours the wrong-layer mutants like the apply.</remarks>
    internal bool Q4LoraTargets(int layer, string proj) => _currentLora is { } l && l.Scale != 0f && l.Has(LoraLayerOf(layer), proj);

    /// <summary>Test seam (#2252): the active LoRA mutant, for the host-side mutants (<see cref="LoraMutantVk.InjectAfterActivation"/>).</summary>
    internal LoraMutantVk Q4LoraMut => LoraMut;

    internal void Q4RecordMatmul(nint cmdBuf, VulkanDevice.Buffer weights, QuantizationType qt, VulkanDevice.Buffer input,
        VulkanDevice.Buffer output, int outputDim, int inputDim, int seqLen, bool xqReady = false)
        => RecordMatmul(cmdBuf, weights, qt, input, output, outputDim, inputDim, seqLen, xqReady);

    /// <summary>
    /// Records a Q8_0 GEMV through the wide MMVQ twin (#885) against the row the last <see cref="Q4PrepareQ8Row"/> quantized: <paramref name="kSplit"/> picks the
    /// 4-subgroups-per-row kernel (large K, few rows), otherwise the 4-rows-per-workgroup kernel (small K, many rows). False when the twin is unavailable or switched off.
    /// </summary>
    internal bool Q4RecordQ8Wide(nint cmdBuf, bool kSplit, VulkanDevice.Buffer weights, VulkanDevice.Buffer output, int m, int k)
    {
        var kern = kSplit ? _kernels.MatMulQ8MmvqWideKSplit : _kernels.MatMulQ8MmvqWideRows;
        if (kern is null || !Q4WideEnabled) return false;
        kern.Record(cmdBuf, weights, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, output, m: m, k: k);
        Q4WideDispatches++;
        return true;
    }

    /// <summary>
    /// #2239 D2: records the gated-residual low-rank down (<paramref name="m0"/> rows of <paramref name="down"/> into <paramref name="yDown"/>) and the inject
    /// projection (<paramref name="m1"/> rows of <paramref name="inject"/> into <paramref name="yInject"/>) as one F32-activation Q8_0 GEMV over
    /// <paramref name="x"/>. False when the paired kernel is unavailable (the caller records the two projections itself).
    /// </summary>
    internal bool Q4RecordGrDownInjectPair(nint cmdBuf, VulkanDevice.Buffer down, VulkanDevice.Buffer inject, VulkanDevice.Buffer x,
        VulkanDevice.Buffer yDown, VulkanDevice.Buffer yInject, int m0, int m1, int k)
    {
        if (_kernels.GrDownInjectPair is not { } pair) return false;
        pair.Record(cmdBuf, down, inject, x, yDown, yInject, m0, m1, k);
        return true;
    }

    /// <summary>Test hook (#885): GEMVs recorded through the wide Q8_0 MMVQ twins.</summary>
    internal long Q4WideDispatches { get; private set; }

    /// <summary>Wide Q8_0 MMVQ twins for the gated-residual down / up projections. On by default; <c>DOTLLM_VK_Q4E_Q8_WIDE=0</c> (or setting this) restores the one-wave-per-row kernel.</summary>
    internal static bool Q4WideEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_Q8_WIDE") != "0";

    /// <summary>
    /// Quantizes the single decode row <paramref name="input"/> to Q8_1 into the shared activation scratch (and records the barrier that makes it
    /// readable) so several Q8_0 / independent GEMVs can then be recorded back to back without a barrier between them (pass <c>xqReady: true</c>).
    /// False when the Q8 MMVQ kernels are unavailable or the row does not fit.
    /// </summary>
    internal bool Q4PrepareQ8Row(nint cmdBuf, VulkanDevice.Buffer input, int k) => TryPrepareQ8Activations(cmdBuf, input, k);

    /// <summary>
    /// 2..8 rows (#2239): quantizes <paramref name="n"/> rows of <paramref name="input"/> into the shared activation scratch, behind a barrier, so several
    /// Q8_0 multi-column GEMVs over the same rows can then be recorded with <c>xqReady: true</c>. False when the small-row Q8 path does not apply.
    /// </summary>
    internal bool Q4PrepareQ8Rows(nint cmdBuf, VulkanDevice.Buffer input, int k, int n)
        => SmallRowQ8(n) && (k & 31) == 0 && SmallRowQ8Prepare(cmdBuf, input, k, n, xqReady: false);

    internal static void Q4Copy(nint cmdBuf, VulkanDevice.Buffer src, VulkanDevice.Buffer dst, ulong srcOffset, ulong dstOffset, ulong size)
        => RecordCopyBufferRange(cmdBuf, src, dst, srcOffset, dstOffset, size);

    /// <summary>Per-sequence GDN state sized for this model's GDN layers.</summary>
    internal VulkanGdnStateCache Q4CreateGdnState() => CreateGdnStateCache();

    /// <summary>Sparse per-attention-layer KV cache sized for <paramref name="maxSeqLen"/> positions.</summary>
    internal VulkanNemotronHKvCache Q4CreateKvCache(int maxSeqLen, VulkanKvStorage storage = VulkanKvStorage.F32, bool lazy = false, int growthLimit = 0)
        => CreateKvCache(maxSeqLen, storage, lazy, growthLimit);

    /// <summary>In-place TurboQuant KV cache sized for <paramref name="maxSeqLen"/> positions (#2299).</summary>
    internal VulkanNemotronHKvCache Q4CreateKvCache(int maxSeqLen, VulkanTqConstants tq, bool lazy = false, int growthLimit = 0)
        => CreateKvCache(maxSeqLen, tq, lazy, growthLimit);

    /// <summary>Builds the TurboQuant kernel set (encode, rotations and the dense twins a hook-less head reads with) for <paramref name="layout"/> now, so a missing blob refuses at configure time.</summary>
    internal void Q4EnsureTurboQuantKernels(DotLLM.Core.Attention.TurboQuantLayout layout)
        => _kernels.EnsureNarrowKv(VulkanKvStorage.Tq, Config.HeadDim, layout);

    /// <summary>Builds the F16 narrow kernel set the hook-less MTP head attends an F16 cache with (D6, #2299).</summary>
    internal void Q4EnsureF16HeadKernels() => _kernels.EnsureNarrowKv(VulkanKvStorage.F16, Config.HeadDim);
}

/// <summary>
/// Replaces the dense attention dispatch of a full-attention layer (issue #819). Called after Q/K were normed + rotated and the chunk's K/V were
/// written to the cache; the block input is still in <c>NormOutput</c>. Return true after writing <c>AttnOutput</c>; false = run the dense kernels.
/// </summary>
internal interface IQ4AttentionHook
{
    /// <remarks><paramref name="kvStorage"/> is the element format of <paramref name="kSrc"/> / <paramref name="vSrc"/>; a non-F32 cache (F16 or Q8_0) MUST be handled (true), the dense kernels cannot read it.</remarks>
    bool RecordAttention(nint cmd, int layer, int seqLen, ReadOnlySpan<int> positions, VulkanDevice.Buffer kSrc, VulkanDevice.Buffer vSrc,
        VulkanKvStorage kvStorage = VulkanKvStorage.F32, Kernels.TqKvOperands? tq = null);

    /// <summary>
    /// #2239 P9: optional early issue of this layer's indexer key / query projections in the q projection's barrier window (they read NormOutput and write indexer scratch only).
    /// Returns true when recorded; <see cref="RecordAttention"/> then skips them. Default: not supported.
    /// </summary>
    bool RecordIndexerProjection(nint cmd, int layer, int seqLen, ReadOnlySpan<int> positions) => false;

    /// <summary>Kernels that convert the F32 K/V rows into an F16 cache (null when F16 caches are unsupported).</summary>
    Kernels.Qwen4ExpQsaKernels? F16Writer { get; }
}

/// <summary>
/// Read-only verify record (#2291, as #1194 on the dense host): what a verify forward over <see cref="Capacity"/> rows keeps instead of a copy of the recurrent state.
/// The scan reads the live GDN state and never writes it (nor the conv state); per layer and row the record holds the scan inputs (q | k | v | g | beta, in the scan's
/// own F32) and, per layer, the ConvInput rows every row's conv window lies in. A rollback to row r replays rows 0..r into the live state in place with the shipping
/// scan, so no per-row state copy exists (the old snapshots were ~113 MiB per row; this is ~1.8 MiB per row on Qwen4-35B-A3B).
/// </summary>
internal sealed class Q4GdnReplayRecord : IDisposable
{
    private readonly int _nK, _nV, _dState, _dConv;

    public Q4GdnReplayRecord(GatedDeltaNetConfig gdn, int capacity, VulkanDevice.Buffer rec, VulkanDevice.Buffer convRows)
    {
        (_nK, _nV, _dState, _dConv) = (gdn.NKHead, gdn.NVHead, gdn.DState, gdn.DConv);
        Capacity = capacity; Rec = rec; ConvRows = convRows;
    }

    /// <summary>Layer-major <c>[q | k | v | g | beta][Capacity rows]</c> scan inputs.</summary>
    public VulkanDevice.Buffer Rec { get; }

    /// <summary>Layer-major ConvInput rows <c>[ConvRowCount(Capacity)][convDim]</c>.</summary>
    public VulkanDevice.Buffer ConvRows { get; }

    /// <summary>Rows each layer's region holds.</summary>
    public int Capacity { get; }

    /// <summary>Rows the forward being recorded fills (0 = none being recorded).</summary>
    public int Rows { get; set; }

    private int ConvDim => (2 * _nK + _nV) * _dState;

    /// <summary>Floats of scan input per row per layer.</summary>
    public int FloatsPerRow => 2 * _nK * _dState + _nV * _dState + 2 * _nV;

    /// <summary>ConvInput rows the conv windows of <paramref name="rows"/> rows span: rows 1 .. rows + dConv - 2.</summary>
    public int ConvRowCount(int rows) => _dConv > 1 ? rows + _dConv - 2 : 0;

    /// <summary>Byte offset in <see cref="Rec"/> of GDN layer <paramref name="gdnOrdinal"/>'s region.</summary>
    public long RecOffset(int gdnOrdinal) => (long)gdnOrdinal * Capacity * FloatsPerRow * sizeof(float);

    /// <summary>Byte offset in <see cref="ConvRows"/> of GDN layer <paramref name="gdnOrdinal"/>'s conv window after row <paramref name="row"/>.</summary>
    public long ConvOffset(int gdnOrdinal, int row) => ((long)gdnOrdinal * ConvRowCount(Capacity) + row) * ConvDim * sizeof(float);

    /// <summary>Device bytes for <paramref name="rows"/> rows over <paramref name="gdnLayers"/> layers: scan inputs, conv rows, total.</summary>
    public static (long Rec, long Conv, long Total) Bytes(GatedDeltaNetConfig gdn, int gdnLayers, int rows)
    {
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState;
        int floats = 2 * gdn.NKHead * gdn.DState + gdn.NVHead * gdn.DState + 2 * gdn.NVHead;
        long r = (long)gdnLayers * rows * floats * sizeof(float);
        long c = (long)gdnLayers * (gdn.DConv > 1 ? rows + gdn.DConv - 2 : 0) * convDim * sizeof(float);
        return (r, c, r + c);
    }

    public void Dispose() { Rec.Dispose(); ConvRows.Dispose(); }
}

/// <summary>
/// Per-row recurrent-state snapshots a speculative verify forward asks the Gated-DeltaNet layers to record (#820): the state after each
/// of the first <see cref="Rows"/> rows (scan twin kernel, owned by the model, bit-identical to the shipping scan) and the conv window after each of them.
/// Buffers are indexed by GDN ordinal: <c>Gdn[l]</c> holds <c>Rows x stateElements</c> floats, <c>Conv[l]</c> <c>Rows x convStateElements</c>.
/// </summary>
internal sealed class Q4GdnRowSnapshots : IDisposable
{
    public required GdnScanMultiTokenSnapshotF32Kernel Kernel { get; init; }
    public required VulkanDevice.Buffer[] Gdn { get; init; }
    public required VulkanDevice.Buffer[] Conv { get; init; }
    public int Rows { get; set; }

    public void Dispose()
    {
        foreach (var b in Gdn) b?.Dispose();
        foreach (var b in Conv) b?.Dispose();
    }
}
