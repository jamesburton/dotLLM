using System.Buffers;
using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Runtime LoRA on the CUDA Nemotron-H / Nemotron-H MoE model (#2143), matching the CPU <see cref="NemotronHTransformerModel"/> and the shared site contract <see cref="NemotronHLora"/>.
/// Factors are resident F16 (<see cref="CudaLoraWeightsF16"/>) and the delta is the fused low-rank kernel (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, BF16 stage-1 tmp by default since #2142,
/// F32 with <c>DOTLLM_LORA_TMP=f32</c>) through <see cref="CudaMoeLoraHook"/>, added after the base projection and after its per-tensor output scale: Mamba2 in / out, attention q / k / v / o, dense FFN
/// up / down, the router (the delta joins the logits before they are copied to the host for routing), the shared expert and the LatentMoE projections.
/// <para>
/// <b>Routed experts.</b> A RESIDENT layer whose adapter targets an expert replays its schedule in schedule order on the same device expert kernels (up without the fused
/// relu-squared, the up delta, relu-squared, down, the down delta, gather back to slot order; <see cref="RunLoraDeviceExperts"/>), so the base arithmetic (F32
/// activations) is unchanged: the host path rounds expert activations to int8, which alone moved these logits by 0.103 on the RTX 3060. An OFFLOADED layer
/// (whose experts are not all resident) runs its experts on the host with <see cref="NemotronHMoeExpertCompute"/> (the CPU model's exact expert computation including the LoRA hooks): the expert
/// input is read back, each scheduled group runs on the host weights, and the slot rows go back to the device before the weighted sum. This is correct for any adapter and any rank and slower than the
/// device kernels; it is used only on layers whose adapter touches an expert. Layers with offloaded experts (#1070, including
/// <c>--cpu-moe</c> layers) take the same host path: <c>moe.Host</c> holds the CPU weights in both cases, and such a layer call plans no expert-cache copies.
/// </para>
/// <b>Build-verified only on the dev host (no NVIDIA GPU).</b>
/// </summary>
public sealed unsafe partial class CudaNemotronHTransformerModel
{
    private CudaModelSiteLora? _modelSite;   // #2332: LM-head LoRA (factors: the hook's (ModelLayerIndex, lm_head) entry); the embedding delta is added to the host rows
    private CudaMoeLoraHook? _nemLora;          // the active adapter's hook during a forward
    private CudaMoeLoraHook? _nemLoraStaged;    // cached staging of the last adapter
    private ILoraAdapter? _nemLoraValidated;

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <summary>Test seam: deliberately wrong device expert paths (#2143 review: they must move the output).</summary>
    internal enum DeviceExpertMutant
    {
        /// <summary>The real path.</summary>
        None,
        /// <summary>The up delta joins AFTER relu-squared (the base fuses relu-squared into the up GEMV; the delta must precede it).</summary>
        UpDeltaAfterRelu,
        /// <summary>The schedule-order rows are copied back without the inverse gather (slot order lost).</summary>
        SkipInverseGather,
    }

    /// <summary>See <see cref="DeviceExpertMutant"/>.</summary>
    internal DeviceExpertMutant LoraDeviceExpertMutant { get; set; }

    /// <summary>Test seam: drop one of the two state-ownership guards (#2143).</summary>
    internal NemotronHLora.OwnerMutant LoraOwnerMutant { get; set; }

    /// <summary>Test seam: a deliberately wrong delta (mutants).</summary>
    internal CudaMoeLoraHook.Mutant LoraMutation { get; set; }

    /// <summary>Test seam: stage-1 tmp storage (true = BF16); null follows <c>DOTLLM_LORA_TMP</c>.</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    /// <summary>The staged hook of the last adapter, for tests (applied-site counts); null before the first adapter forward.</summary>
    internal CudaMoeLoraHook? StagedLoraHook => _nemLoraStaged;

    /// <summary>Offloaded layers whose experts ran on the host because the adapter targets them (test / proof hook).</summary>
    internal long LoraHostExpertLayers { get; private set; }

    /// <summary>Resident layers whose experts ran the unfused device path with the deltas (test / proof hook).</summary>
    internal long LoraDeviceExpertLayers { get; private set; }

    private nint _loraXSched, _loraOSched, _loraIdx;
    private long _loraRowsCap, _loraIdxCap;
    private int[] _loraIdxHost = [];

    /// <summary>
    /// Sizes the device expert-path scratch for <paramref name="slots"/> routed rows of width <paramref name="expertDim"/>. #2140: admitted against free memory for the FULL
    /// new size (the new buffers are allocated before the old ones are released), so a refusal or a failed allocation leaves the old buffers valid.
    /// </summary>
    private void EnsureLoraExpertScratch(long slots, int expertDim)
    {
        long rowsNeeded = slots * expertDim, idxNeeded = 3L * slots;
        if (rowsNeeded > _loraRowsCap)
        {
            long bytes = 2 * rowsNeeded * sizeof(float);
            CudaAdmission.EnsureFits("LoRA expert-path row scratch", bytes, remedies: "Use a shorter prompt or free GPU memory");
            CudaDriverApi.cuMemAlloc_v2(out nint x, (nuint)(rowsNeeded * sizeof(float))).ThrowOnError();
            nint o;
            try { CudaDriverApi.cuMemAlloc_v2(out o, (nuint)(rowsNeeded * sizeof(float))).ThrowOnError(); }
            catch { CudaDriverApi.cuMemFree_v2(x); throw; }
            if (_loraXSched != 0) CudaDriverApi.cuMemFree_v2(_loraXSched);
            if (_loraOSched != 0) CudaDriverApi.cuMemFree_v2(_loraOSched);
            _loraXSched = x; _loraOSched = o;
            _loraRowsCap = rowsNeeded;
        }
        if (idxNeeded > _loraIdxCap)
        {
            CudaAdmission.EnsureFits("LoRA expert-path index scratch", idxNeeded * sizeof(int));
            CudaDriverApi.cuMemAlloc_v2(out nint idx, (nuint)(idxNeeded * sizeof(int))).ThrowOnError();
            if (_loraIdx != 0) CudaDriverApi.cuMemFree_v2(_loraIdx);
            _loraIdx = idx;
            _loraIdxCap = idxNeeded;
        }
    }

    /// <summary>Rows of one forward the delta scratch must hold: token-level sites see every token, expert sites one MoE block of routed rows.</summary>
    private (long TokenRows, long ExpertSlots) LoraRows(int tokens)
    {
        long block = Math.Min(tokens, Math.Max(1, _moeScratchTokens));
        return (tokens, block * Math.Max(1, _moeSpec.TopK));
    }

    /// <summary>True when <paramref name="adapter"/> targets an expert of a RESIDENT MoE layer (those run the device expert path and need its scratch).</summary>
    private bool TargetsResidentExperts(ILoraAdapter adapter)
    {
        foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)
            if (NemotronHLora.TryParseExpertSite(proj, out _, out _) && _layers[layer].Moe is { Offloaded: false }) return true;
        return false;
    }

    private int LoraTmpElem => (LoraTmpBf16Override ?? (DotLLM.Cuda.Architectures.CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")))) ? sizeof(ushort) : sizeof(float);

    /// <summary>
    /// Admits the device memory a batch's adapters need before any of its requests runs (#2140, the pattern of <c>CudaTransformerModel.AdmitBatchF32DenseLora</c>): the
    /// requests run one at a time and <see cref="BeginNemLora"/> stages a new adapter's factors BEFORE releasing the previous one's, so the factor peak is walked in
    /// request order; the stage-1 tmp and the device expert-path scratch are counted at their largest size when they have to grow. A refusal leaves every request un-run.
    /// </summary>
    private void AdmitBatchNemLora(IReadOnlyList<SequenceForwardRequest> requests)
    {
        ILoraAdapter? staged = _nemLoraStaged?.Source;
        long stagedBytes = _nemLoraStaged?.DeviceBytes ?? 0, extra = 0, peak = 0, tmp = 0, rows = 0, idx = 0;
        int adapters = 0;
        foreach (var r in requests)
        {
            if (r.Adapter is not { } a || DotLLM.Core.Lora.LoraScale.IsZero(a)) continue;   // a zero-scale adapter runs the base forward: nothing is staged
            adapters++;
            var (tokenRows, slots) = LoraRows(r.TokenIds.Length);
            tmp = Math.Max(tmp, Math.Max(tokenRows, slots) * a.Rank * LoraTmpElem);
            if (TargetsResidentExperts(a)) { rows = Math.Max(rows, slots * _moeSpec.ExpertDim); idx = Math.Max(idx, 3 * slots); }
            if (ReferenceEquals(staged, a)) continue;
            long bytes = CudaLoraWeightsF16.PlannedBytes(a);
            extra += bytes;                 // the new factors, while the previous adapter's are still resident
            peak = Math.Max(peak, extra);
            extra -= stagedBytes;           // then the previous adapter's are released
            staged = a; stagedBytes = bytes;
        }
        if (adapters == 0) return;
        long tmpGrowth = tmp > (_nemLoraStaged?.TmpCapacityBytes ?? 0) ? tmp : 0;
        long scratchGrowth = (rows > _loraRowsCap ? 2 * rows * sizeof(float) : 0) + (idx > _loraIdxCap ? idx * sizeof(int) : 0);
        CudaAdmission.EnsureFits($"LoRA staging of a {adapters}-request adapter batch (Nemotron-H)", peak + tmpGrowth + scratchGrowth,
            remedies: "Use lower-rank adapters, fewer distinct adapters per batch, or free GPU memory");
    }

    private void FreeLoraExpertScratch()
    {
        if (_loraXSched != 0) { CudaDriverApi.cuMemFree_v2(_loraXSched); _loraXSched = 0; }
        if (_loraOSched != 0) { CudaDriverApi.cuMemFree_v2(_loraOSched); _loraOSched = 0; }
        if (_loraIdx != 0) { CudaDriverApi.cuMemFree_v2(_loraIdx); _loraIdx = 0; }
        _loraRowsCap = 0; _loraIdxCap = 0;
    }

    /// <summary>
    /// The routed experts of one block of a RESIDENT layer whose adapter targets an expert, on the device, with the same expert kernels and F32 activations as
    /// the base forward, so attaching an adapter never changes the base arithmetic (the host path rounds activations to int8). The base path fuses relu-squared
    /// into the up GEMV and writes slot-indexed rows; here the schedule is replayed in SCHEDULE ORDER (an identity slot list), so every expert's rows are
    /// contiguous: up (no relu) -> + up delta on the gathered input rows -> relu-squared -> down -> + down delta -> gather back to slot order.
    /// </summary>
    private nint RunLoraDeviceExperts(DeviceMoe moe, in MoeSchedule sched, int n, nint expertIn, int expertDim, nint streamH)
    {
        LoraDeviceExpertLayers++;
        var hook = _nemLora!;
        hook.NumExperts = moe.NumExperts;
        int topK = moe.NumExpertsPerTok, slots = n * topK, inter = moe.MoeIntermediateSize;
        byte* stage = (byte*)_moePinned + _moePinnedScheduleOffset;
        int* groupStart = (int*)(stage + sched.GroupStartOffset), slotIds = (int*)(stage + sched.SlotIdsOffset), slotToken = (int*)(stage + sched.SlotTokenOffset);

        // Index arrays: identity (schedule position = slot id of the replay), token of each position, and the inverse permutation (slot -> position).
        if (_loraIdxHost.Length < 3 * slots) _loraIdxHost = new int[3 * slots];
        for (int p = 0; p < slots; p++)
        {
            int s = slotIds[p];
            _loraIdxHost[p] = p;
            _loraIdxHost[slots + p] = slotToken[s];
            _loraIdxHost[2 * slots + s] = p;
        }
        long idxNeeded = 3L * slots;
        CudaDriverApi.cuStreamSynchronize(streamH).ThrowOnError();   // the previous adapted layer's kernels may still read the index / scratch buffers
        EnsureLoraExpertScratch(slots, expertDim);   // normally pre-sized by BeginNemLora: a no-op here
        fixed (int* h = _loraIdxHost) CudaDriverApi.cuMemcpyHtoD_v2(_loraIdx, (nint)h, (nuint)(idxNeeded * sizeof(int))).ThrowOnError();
        nint ident = _loraIdx, tok = _loraIdx + (nint)((long)slots * sizeof(int)), inv = _loraIdx + (nint)(2L * slots * sizeof(int));

        nint upPtrs = _moeSchedDevice + (nint)sched.UpPtrsOffset, downPtrs = _moeSchedDevice + (nint)sched.DownPtrsOffset;
        nint gs = _moeSchedDevice + (nint)sched.GroupStartOffset;
        long fl = sizeof(float);

        _kernels.LaunchMoeExpertGroupedGemvF32(moe.UpQt, upPtrs, gs, ident, tok, expertIn, _moeMid, inter, expertDim, sched.Groups, relu2: false, streamH);
        MoePathCounters.CountLaunch(moe.UpQt, sched.Groups);
        _kernels.LaunchMoeGatherTokenRowsF32(expertIn, _loraXSched, tok, slots, expertDim, streamH);
        bool upAfterRelu = LoraDeviceExpertMutant == DeviceExpertMutant.UpDeltaAfterRelu;
        if (upAfterRelu) _kernels.LaunchReluSquaredInplaceF32(_moeMid, slots * inter, streamH);
        for (int g = 0; g < sched.Groups; g++)
        {
            int s0 = groupStart[g], cnt = groupStart[g + 1] - s0;
            hook.Apply(_kernels, streamH, _moeGroupExperts[g], "up_proj", _loraXSched + (nint)(s0 * expertDim * fl), _moeMid + (nint)(s0 * inter * fl), cnt);
        }
        if (!upAfterRelu) _kernels.LaunchReluSquaredInplaceF32(_moeMid, slots * inter, streamH);
        _kernels.LaunchMoeExpertGroupedGemvF32(moe.DownQt, downPtrs, gs, ident, xRow: 0, _moeMid, _loraOSched, expertDim, inter, sched.Groups, relu2: false, streamH);
        MoePathCounters.CountLaunch(moe.DownQt, sched.Groups);
        for (int g = 0; g < sched.Groups; g++)
        {
            int s0 = groupStart[g], cnt = groupStart[g + 1] - s0;
            hook.Apply(_kernels, streamH, _moeGroupExperts[g], "down_proj", _moeMid + (nint)(s0 * inter * fl), _loraOSched + (nint)(s0 * expertDim * fl), cnt);
        }
        if (LoraDeviceExpertMutant == DeviceExpertMutant.SkipInverseGather)
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_moeSlotOut, _loraOSched, (nuint)((long)slots * expertDim * sizeof(float)), streamH).ThrowOnError();
        else
            _kernels.LaunchMoeGatherTokenRowsF32(_loraOSched, _moeSlotOut, inv, slots, expertDim, streamH);
        return _moeSlotOut;
    }

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaNemotronHTransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // #2171: first, so even an unbuilt host refuses a layer-level DoRA by name (#2375); the two model sites apply it (#2333)
        if (ReferenceEquals(adapter, _nemLoraValidated)) return;
        // #2332: the embedding / LM-head sites are admitted once by LoraModelSites.Require (embedding applied on the host rows, head by CudaModelSiteLora); the per-layer contract sees the layer sites only.
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(CudaNemotronHTransformerModel), Config.VocabSize, Config.HiddenSize, ModelSiteSupport.BothWithDora);
        NemotronHLora.Validate(new CudaDoraFreeLayerView(new LayerWindowLoraAdapter(adapter, 0, _layers.Length)), nameof(CudaNemotronHTransformerModel), _layers.Length, LoraSiteShape);
        _nemLoraValidated = adapter;
    }

    private (int In, int Out)? LoraSiteShape(int layer, string proj)
    {
        var lw = _layers[layer];
        int h = Config.HiddenSize;
        if (NemotronHLora.TryParseExpertSite(proj, out int e, out string kind))
        {
            if (lw.Moe is not { } m || e >= m.NumExperts) return null;
            int ed = m.ExpertDim(h);
            return kind == "up_proj" ? (ed, m.MoeIntermediateSize) : (m.MoeIntermediateSize, ed);
        }
        switch (proj)
        {
            case "in_proj": return lw.Ssm is { } s ? (s.InInputDim, s.InOutputDim) : null;
            case "out_proj": return lw.Ssm is { } s2 ? (s2.OutInputDim, s2.OutOutputDim) : null;
            case "q_proj": return lw.Attention is { } a ? (a.QInputDim, a.QOutputDim) : null;
            case "k_proj": return lw.Attention is { } a2 ? (a2.KInputDim, a2.KOutputDim) : null;
            case "v_proj": return lw.Attention is { } a3 ? (a3.VInputDim, a3.VOutputDim) : null;
            case "o_proj": return lw.Attention is { } a4 ? (a4.OInputDim, a4.OOutputDim) : null;
            case "up_proj": return lw.Ffn is { } f ? (f.UpInputDim, f.UpOutputDim) : null;
            case "down_proj": return lw.Ffn is { } f2 ? (f2.DownInputDim, f2.DownOutputDim) : null;
            case NemotronHLora.Router: return lw.Moe is { } m1 ? (h, m1.NumExperts) : null;
            case NemotronHLora.LatentDown: return lw.Moe is { LatentSize: > 0 } m2 ? (h, m2.LatentSize) : null;
            case NemotronHLora.LatentUp: return lw.Moe is { LatentSize: > 0 } m3 ? (m3.LatentSize, h) : null;
            case NemotronHLora.SharedUp: return lw.Moe is { } m4 ? (h, m4.SharedIntermediateSize) : null;
            case NemotronHLora.SharedDown: return lw.Moe is { } m5 ? (m5.SharedIntermediateSize, h) : null;
            default: return null;
        }
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
    {
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache);
        var prev = BeginNemLora(adapter, tokenIds.Length);
        try { return Forward(tokenIds, positions, deviceId, kvCache); }
        finally { _nemLora = prev; }
    }

    /// <summary>Admits and stages <paramref name="adapter"/> (before any state change) and returns the previously active hook to restore.</summary>
    private CudaMoeLoraHook? BeginNemLora(ILoraAdapter adapter, int tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        RequireAdapterAcceptable(adapter);
        if (DotLLM.Core.Lora.LoraScale.IsZero(adapter))
        {
            // Every site's effective scale is 0: the base forward, bit for bit (no staging, no unfused expert route).
            var prev0 = _nemLora;
            _nemLora = null;
            return prev0;
        }
        _context.MakeCurrent();
        if (!_kernels.HasLoraDeltaF16)
            throw new NotSupportedException("CUDA Nemotron-H: lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (!ReferenceEquals(_nemLoraStaged?.Source, adapter))
        {
            // #2140: admitted for the FULL upload, then staged BEFORE the previous adapter is released (a refusal or a failed upload leaves the previous staging usable).
            CudaAdmission.EnsureFits($"LoRA '{adapter.Name}' factor upload", CudaLoraWeightsF16.PlannedBytes(adapter), remedies: "Use a lower-rank adapter or free GPU memory");
            var staged = new CudaMoeLoraHook(adapter, _layers.Where(l => l.Moe is not null).Select(l => l.Moe!.NumExperts).DefaultIfEmpty(1).Max());
            _nemLoraStaged?.Dispose();
            _nemLoraStaged = staged;
            var expertLayers = new HashSet<int>();
            foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)
                if (NemotronHLora.TryParseExpertSite(proj, out _, out _)) expertLayers.Add(layer);
            _nemExpertLayers = expertLayers;
        }
        _nemLoraStaged.TmpBf16Override = LoraTmpBf16Override;
        _nemLoraStaged.Mutation = LoraMutation;
        _modelSite ??= new CudaModelSiteLora(_kernels) { DoraTables = site => site == LoraAdapter.EmbedTokensSite ? new CudaModelSiteLora.DoraTable(_tokenEmbedHostPtr, _tokenEmbedQt) : new CudaModelSiteLora.DoraTable(_outputDevice, _outputQt, OnDevice: true) };   // host embedding table; the head is the raw quantized device copy
        _modelSite.RequireKernels(nameof(CudaNemotronHTransformerModel), f16Activations: false);
        _modelSite.EnsureScratch(adapter, tokens);   // #2332: LM-head stage-1 scratch, admitted before the forward
        // Pre-sized BEFORE the forward (#2140 review): nothing is admitted or allocated mid-forward, after earlier layers advanced the state.
        var (tokenRows, slots) = LoraRows(tokens);
        _nemLoraStaged.ReserveTmp((int)Math.Max(tokenRows, slots));
        if (TargetsResidentExperts(adapter)) EnsureLoraExpertScratch(slots, _moeSpec.ExpertDim);
        var prev = _nemLora;
        _nemLora = _nemLoraStaged;
        return prev;
    }

    /// <summary>Adds the active adapter's delta for (<see cref="CudaMoeLoraHook.Layer"/>, <paramref name="proj"/>) to <paramref name="y"/> after its base projection; no-op without an adapter or that site.</summary>
    private void ApplyNemLora(string proj, nint x, nint y, int rows)
    {
        if (_nemLora is { } hook) hook.ApplySite(_kernels, _stream.Handle, proj, x, y, rows);
    }

    /// <summary>Test seam: the embedding / LM-head LoRA applier (mutants, launch count).</summary>
    internal CudaModelSiteLora? ModelSiteLoraForTest => _modelSite;

    private void DisposeNemLora()
    {
        _modelSite?.Dispose();
        _modelSite = null;
        FreeLoraExpertScratch();
        _nemLoraStaged?.Dispose();
        _nemLoraStaged = null;
        _nemLora = null;
    }

    /// <summary>True when the active adapter targets a routed expert of this MoE layer (then its experts run through <see cref="RunLoraHostExperts"/>).</summary>
    private bool NemLoraTargetsExperts(DeviceMoe moe)
    {
        if (_nemLora is not { } hook || hook.Mutation == CudaMoeLoraHook.Mutant.SkipAll) return false;
        int layer = hook.Mutation == CudaMoeLoraHook.Mutant.WrongLayer ? hook.Layer ^ 1 : hook.Layer;
        return _nemExpertLayers.Contains(layer);   // precomputed when the adapter is staged: no per-forward string building
    }

    /// <summary>Layers on which the staged adapter targets a routed expert.</summary>
    private HashSet<int> _nemExpertLayers = [];

    /// <summary>
    /// The routed experts of one block on the host with the adapter's expert deltas (the CPU model's expert computation), for a layer whose adapter targets an expert: reads the expert input back,
    /// runs every scheduled group on the host weights, scatters the rows to slot order and uploads them to <c>_moeSlotOut</c>. Returns the device slot rows.
    /// </summary>
    private nint RunLoraHostExperts(DeviceMoe moe, in MoeSchedule sched, int n, nint expertIn, int expertDim, nint streamH)
    {
        _stream.Synchronize();   // the schedule upload and the router are behind us; the host reads the pinned schedule and the device expert input
        LoraHostExpertLayers++;
        var hook = _nemLora!;
        int topK = moe.NumExpertsPerTok, slots = n * topK, inter = moe.MoeIntermediateSize;
        byte* stage = (byte*)_moePinned + _moePinnedScheduleOffset;
        int* groupStart = (int*)(stage + sched.GroupStartOffset), slotIds = (int*)(stage + sched.SlotIdsOffset), slotToken = (int*)(stage + sched.SlotTokenOffset);
        int maxCnt = 0;
        for (int g = 0; g < sched.Groups; g++) maxCnt = Math.Max(maxCnt, groupStart[g + 1] - groupStart[g]);

        var pool = ArrayPool<float>.Shared;
        float[] xin = pool.Rent(n * expertDim), slotOut = pool.Rent(slots * expertDim), gIn = pool.Rent(Math.Max(1, maxCnt) * expertDim),
            gMid = pool.Rent(Math.Max(1, maxCnt) * inter), gOut = pool.Rent(Math.Max(1, maxCnt) * expertDim);
        try
        {
            fixed (float* xp = xin, so = slotOut, gi = gIn, gm = gMid, go = gOut)
            {
                CudaDriverApi.cuMemcpyDtoH_v2((nint)xp, expertIn, (nuint)((long)n * expertDim * sizeof(float))).ThrowOnError();
                int layer = hook.Mutation == CudaMoeLoraHook.Mutant.WrongLayer ? hook.Layer ^ 1 : hook.Layer;
                var names = NemotronHLora.ExpertSiteNames(moe.NumExperts);
                for (int g = 0; g < sched.Groups; g++)
                {
                    int e = _moeGroupExperts[g], s0 = groupStart[g], cnt = groupStart[g + 1] - s0;
                    for (int j = 0; j < cnt; j++)
                        new ReadOnlySpan<float>(xp + (long)slotToken[slotIds[s0 + j]] * expertDim, expertDim).CopyTo(new Span<float>(gi + (long)j * expertDim, expertDim));
                    var lora = new NemotronHMoeLora(hook.Source, layer, layer, names.Up[e], names.Down[e]);
                    NemotronHMoeExpertCompute.Compute(moe.Host, e, expertDim, gi, cnt, gm, go, null, lora);
                    for (int j = 0; j < cnt; j++)
                        new ReadOnlySpan<float>(go + (long)j * expertDim, expertDim).CopyTo(new Span<float>(so + (long)slotIds[s0 + j] * expertDim, expertDim));
                }
                CudaDriverApi.cuMemcpyHtoD_v2(_moeSlotOut, (nint)so, (nuint)((long)slots * expertDim * sizeof(float))).ThrowOnError();
            }
        }
        finally { pool.Return(xin); pool.Return(slotOut); pool.Return(gIn); pool.Return(gMid); pool.Return(gOut); }
        return _moeSlotOut;
    }
}
