using DotLLM.Core.Models;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

public sealed partial class VulkanQwen3MoeHybridTransformerModel
{
    /// <summary>
    /// Builds a layer-less "host" of this class's recording machinery (kernel registry, scratch state, matmul / routed-MoE / embedding
    /// recorders) for <see cref="VulkanLfm2MoeTransformerModel"/>, the same composition pattern <c>VulkanQwen4ExpTransformerModel</c> uses.
    /// The host owns no per-layer weights and no Gated-DeltaNet state (a one-tap dummy GDN config sizes the unused scratch).
    /// </summary>
    internal static VulkanQwen3MoeHybridTransformerModel CreateLayerlessHost(
        VulkanDevice device, ModelConfig config, string spvDir, VulkanQwen3MoeHybridWeights headWeights,
        int[] kvSlotForLayer, int attentionLayerCount, int ropeDim, float ropeTheta)
    {
        var gdn = new GatedDeltaNetConfig(FullAttnInterval: 4, NVHead: 1, NKHead: 1, DState: 1, DInner: 1, DConv: 2);
        var state = new VulkanQwen3MoeHybridForwardState(device, config, gdn, initialSeqLen: 1);
        var gdnCache = new VulkanGdnStateCache(device, gdn, 0);
        var kernels = VulkanQwen3MoeHybridKernels.Create(device, spvDir, config.HeadDim, config.Architecture);
        return new VulkanQwen3MoeHybridTransformerModel(
            device, ownsDevice: false, config, gguf: null, cpuModel: null,
            Array.Empty<DotLLM.Models.Architectures.Qwen3MoeLayerWeights>(), headWeights, state, gdnCache, kernels,
            kvSlotForLayer, attentionLayerCount, new int[config.NumLayers], ropeDim, ropeTheta, nCpuMoeLayers: 0);
    }

    /// <summary>Routed-MoE FFN for one layer with the pre-FFN norm already applied to <c>NormOutput</c>; result lands in <c>NormOutput</c>.</summary>
    internal void LfmRecordMoe(nint cmdBuf, VulkanQwen3MoeMoeUpload.LayerBundle bundle, VulkanDevice.Buffer ffnNorm, int seqLen)
        => RecordMoeLayer(cmdBuf, bundle, ffnNorm, seqLen, Config.HiddenSize, Config.NormEpsilon);

    /// <summary>
    /// <see cref="LfmRecordMoe(nint, VulkanQwen3MoeMoeUpload.LayerBundle, VulkanDevice.Buffer, int)"/> with the layer's LoRA (#2210). The host's active-adapter state is set for THIS layer only when
    /// <paramref name="lora"/> targets its router or its routed experts, so a layer without such sites keeps the fast routes (grouped coopmat experts, fused single-token layer, overlapped shared chain) that
    /// have no delta hooks; a layer with them takes the adapter-aware routes (indexed expert kernels with the packed delta kernel, the router delta before the top-k).
    /// </summary>
    internal void LfmRecordMoe(nint cmdBuf, VulkanQwen3MoeMoeUpload.LayerBundle bundle, VulkanDevice.Buffer ffnNorm, int seqLen, int layer, VulkanLoraAdapter? lora)
    {
        bool sites = lora is not null && (lora.Get(layer, "mlp.gate") is not null || lora.GetExperts(layer, "gate_proj") is not null
            || lora.GetExperts(layer, "up_proj") is not null || lora.GetExperts(layer, "down_proj") is not null);
        var prev = _currentLora;
        _loraLayer = layer;
        _currentLora = sites ? lora : null;
        try { RecordMoeLayer(cmdBuf, bundle, ffnNorm, seqLen, Config.HiddenSize, Config.NormEpsilon); }
        finally { _currentLora = prev; }
    }

    /// <summary>Test seam: the host's LoRA mutant (router / expert hooks), set by the LFM2 model's mutant.</summary>
    internal LoraMutantVk LfmHostMutant { get => LoraMut; set => LoraMut = value; }

    internal int LfmGroupedMinTokens { get => GroupedMinTokens; set => GroupedMinTokens = value; }

    internal long[] LfmMoePathCounts => MoePathCounts;

    /// <summary>
    /// LoRA site hook for <see cref="VulkanLfm2MoeTransformerModel"/> (#2167): adds the delta of (<paramref name="layer"/>, <paramref name="proj"/>) to <paramref name="y"/> (the base projection
    /// output, any quantization: the delta reads the F32 input <paramref name="x"/> and never touches the base weights) when <paramref name="lora"/> targets that site. A leading barrier
    /// orders it after the base projection's write of <paramref name="y"/>; a trailing one orders the shared stage-1 tmp and the read-modify-write of <paramref name="y"/> before the next dispatch.
    /// The host's own active-adapter state is NOT used or set, so the host's MoE route decisions are untouched by a conv / attention / dense-FFN adapter.
    /// </summary>
    internal bool LfmApplyLora(nint cmdBuf, VulkanLoraAdapter lora, int layer, string proj, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int seqLen, int inputDim, int outputDim)
    {
        if (lora.Get(layer, proj) is not { } w) return false;
        if (w.InputDim != inputDim || w.OutputDim != outputDim)
            throw new InvalidOperationException($"LoRA layer {layer} '{proj}' is {w.InputDim}x{w.OutputDim}; the base projection is {inputDim}x{outputDim}.");
        var kernel = LoraKernel(lora.Format);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        kernel.Record(cmdBuf, x, w.B, w.A, y, _loraTmp!, seqLen: seqLen, inputDim: inputDim, outputDim: outputDim, rank: w.Rank);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        LoraSiteDispatches++;
        return true;
    }

    /// <summary>Drops the LoRA delta kernels' descriptor caches (a scratch buffer the layer-less host's user owns was reallocated, so a cached set could bind a recycled handle).</summary>
    internal void LfmInvalidateLoraCaches() => InvalidateLoraCaches();

    internal long LfmLoraSiteDispatches => LoraSiteDispatches;

    /// <summary>Packed expert buffers <paramref name="adapter"/> would upload in this host's factor format (split groups counted), for a layer-less user's descriptor budget.</summary>
    internal int LfmCountPackedLoraBuffers(DotLLM.Core.Lora.ILoraAdapter adapter)
        => VulkanLoraAdapter.CountPackedBuffers(adapter, FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment()), VulkanLoraAdapter.PackedRange(_device));

    internal long LfmLoraExpertDispatches => LoraExpertDispatches;
}
