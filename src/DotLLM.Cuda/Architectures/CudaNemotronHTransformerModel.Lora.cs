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
/// Factors are resident F16 (<see cref="CudaLoraWeightsF16"/>) and the delta is the fused low-rank kernel (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, F32 stage-1 tmp unless
/// <c>DOTLLM_LORA_TMP=bf16</c>) through <see cref="CudaMoeLoraHook"/>, added after the base projection and after its per-tensor output scale: Mamba2 in / out, attention q / k / v / o, dense FFN
/// up / down, the router (the delta joins the logits before they are copied to the host for routing), the shared expert and the LatentMoE projections.
/// <para>
/// <b>Routed experts.</b> The grouped expert kernels fuse up and relu-squared and write slot-indexed rows, so there is no contiguous per-expert row block to hook the device delta into. A MoE layer
/// whose adapter targets an expert therefore runs its experts on the host with <see cref="NemotronHMoeExpertCompute"/> (the CPU model's exact expert computation including the LoRA hooks): the expert
/// input is read back, each scheduled group runs on the host weights, and the slot rows go back to the device before the weighted sum. This is correct for any adapter and any rank and slower than the
/// device kernels; it is used only on layers whose adapter touches an expert. Layers with offloaded experts (#1070) are refused whole for expert targets until the offload path gets the same hook.
/// </para>
/// <b>Build-verified only on the dev host (no NVIDIA GPU).</b>
/// </summary>
public sealed unsafe partial class CudaNemotronHTransformerModel
{
    private CudaMoeLoraHook? _nemLora;          // the active adapter's hook during a forward
    private CudaMoeLoraHook? _nemLoraStaged;    // cached staging of the last adapter
    private ILoraAdapter? _nemLoraValidated;

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <summary>Test seam: a deliberately wrong delta (mutants).</summary>
    internal CudaMoeLoraHook.Mutant LoraMutation { get; set; }

    /// <summary>Test seam: stage-1 tmp storage (true = BF16); null follows <c>DOTLLM_LORA_TMP</c>.</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    /// <summary>The staged hook of the last adapter, for tests (applied-site counts); null before the first adapter forward.</summary>
    internal CudaMoeLoraHook? StagedLoraHook => _nemLoraStaged;

    /// <summary>Layers whose experts ran on the host because the adapter targets them (test / proof hook).</summary>
    internal long LoraHostExpertLayers { get; private set; }

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _nemLoraValidated)) return;
        NemotronHLora.Validate(adapter, nameof(CudaNemotronHTransformerModel), _layers.Length, LoraSiteShape);
        foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)
            if (NemotronHLora.TryParseExpertSite(proj, out _, out _) && _layers[layer].Moe is { Offloaded: true })
                throw new LoraNotSupportedException(
                    $"LoRA '{adapter.Name}' layer {layer} '{proj}': the layer's experts are offloaded to the host store (#1070); the offloaded expert path has no LoRA hook yet "
                    + "(the resident path runs adapted experts on the host). Load the model without expert offload to adapt its experts.");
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
        var prev = BeginNemLora(adapter);
        try { return Forward(tokenIds, positions, deviceId, kvCache); }
        finally { _nemLora = prev; }
    }

    /// <summary>Admits and stages <paramref name="adapter"/> (before any state change) and returns the previously active hook to restore.</summary>
    private CudaMoeLoraHook? BeginNemLora(ILoraAdapter adapter)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        RequireAdapterAcceptable(adapter);
        _context.MakeCurrent();
        if (!_kernels.HasLoraDeltaF16)
            throw new NotSupportedException("CUDA Nemotron-H: lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (!ReferenceEquals(_nemLoraStaged?.Source, adapter))
        {
            _nemLoraStaged?.Dispose();
            _nemLoraStaged = null;
            _nemLoraStaged = new CudaMoeLoraHook(adapter, _layers.Where(l => l.Moe is not null).Select(l => l.Moe!.NumExperts).DefaultIfEmpty(1).Max());
        }
        _nemLoraStaged.TmpBf16Override = LoraTmpBf16Override;
        _nemLoraStaged.Mutation = LoraMutation;
        var prev = _nemLora;
        _nemLora = _nemLoraStaged;
        return prev;
    }

    /// <summary>Adds the active adapter's delta for (<see cref="CudaMoeLoraHook.Layer"/>, <paramref name="proj"/>) to <paramref name="y"/> after its base projection; no-op without an adapter or that site.</summary>
    private void ApplyNemLora(string proj, nint x, nint y, int rows)
    {
        if (_nemLora is { } hook) hook.ApplySite(_kernels, _stream.Handle, proj, x, y, rows);
    }

    private void DisposeNemLora()
    {
        _nemLoraStaged?.Dispose();
        _nemLoraStaged = null;
        _nemLora = null;
    }

    /// <summary>True when the active adapter targets a routed expert of this MoE layer (then its experts run through <see cref="RunLoraHostExperts"/>).</summary>
    private bool NemLoraTargetsExperts(DeviceMoe moe)
    {
        if (_nemLora is not { } hook || hook.Mutation == CudaMoeLoraHook.Mutant.SkipAll) return false;
        int layer = hook.Mutation == CudaMoeLoraHook.Mutant.WrongLayer ? hook.Layer ^ 1 : hook.Layer;
        var ad = hook.Source;
        for (int e = 0; e < moe.NumExperts; e++)
            if (ad.GetLayerWeights(layer, $"mlp.experts.{e}.up_proj") is not null || ad.GetLayerWeights(layer, $"mlp.experts.{e}.down_proj") is not null) return true;
        return false;
    }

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
