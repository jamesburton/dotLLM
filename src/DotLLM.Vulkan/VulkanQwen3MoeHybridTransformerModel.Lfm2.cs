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
        var kernels = VulkanQwen3MoeHybridKernels.Create(device, spvDir, config.HeadDim);
        return new VulkanQwen3MoeHybridTransformerModel(
            device, ownsDevice: false, config, gguf: null, cpuModel: null,
            Array.Empty<DotLLM.Models.Architectures.Qwen3MoeLayerWeights>(), headWeights, state, gdnCache, kernels,
            kvSlotForLayer, attentionLayerCount, new int[config.NumLayers], ropeDim, ropeTheta, nCpuMoeLayers: 0);
    }

    /// <summary>Routed-MoE FFN for one layer with the pre-FFN norm already applied to <c>NormOutput</c>; result lands in <c>NormOutput</c>.</summary>
    internal void LfmRecordMoe(nint cmdBuf, VulkanQwen3MoeMoeUpload.LayerBundle bundle, VulkanDevice.Buffer ffnNorm, int seqLen)
        => RecordMoeLayer(cmdBuf, bundle, ffnNorm, seqLen, Config.HiddenSize, Config.NormEpsilon);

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
}
