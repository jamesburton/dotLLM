using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan LFM3 model (#2204, epic #2143): the shared site contract <see cref="Lfm3LoraSites"/> (conv in / out, attention q / k / v / attn_gate / o, dense gate / up / down), the delta added to the
/// output of whatever in-place kernel runs the base projection (packed Q4_0 / Q8_0 / F32; nothing is expanded), F16 factors and the stage-1 tmp of <c>DOTLLM_LORA_TMP</c> through the layer-less host's fused delta kernels
/// (<see cref="VulkanQwen3MoeHybridTransformerModel.LfmApplyLora"/>). The conv state and the KV cache are bound to the adapter that wrote them (<see cref="VulkanLfm2ConvStateCache.BindLoraOwner"/>).
/// </summary>
public sealed unsafe partial class VulkanLfm3TransformerModel
{
    private ILoraAdapter? _loraValidated;
    private VulkanLoraAdapter? _lora;   // the adapter active for the forward in flight (null = base)

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <summary>Test seam (mutants): the deliberate defect to apply (default none).</summary>
    internal enum LoraMutantVk { None, SkipConv, SkipAttention, SkipAttnGate, SkipDense, WrongLayer, NoStateGuard }

    internal LoraMutantVk LoraMut { get; set; }

    /// <summary>Delta dispatches recorded (proof hook: the hooks ran).</summary>
    internal long LoraSiteDispatches => _host.LfmLoraSiteDispatches;

    /// <inheritdoc/>
    /// <remarks>
    /// Whole-adapter admission before any device work or state change: <see cref="Lfm3LoraSites.Validate"/> (sites, layer kinds, shapes, regions), the Vulkan delta-kernel rank limit, and the delta kernels' descriptor budget.
    /// Cached per adapter instance.
    /// </remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        Lfm3LoraSites.Validate(adapter, nameof(VulkanLfm3TransformerModel), Config);
        if (adapter.Rank > LoraDeltaGemvFusedF32Kernel.MaxRank)
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': rank {adapter.Rank} exceeds the Vulkan delta-kernel limit of {LoraDeltaGemvFusedF32Kernel.MaxRank} on VulkanLfm3TransformerModel. Run it on CPU, or re-export at a lower rank.");
        int sites = 0;
        foreach (var _ in adapter.EnumerateWeights()!) sites++;
        if (sites > DescriptorSetCache.Capacity)
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {sites} sites exceed the {DescriptorSetCache.Capacity} descriptor sets one Vulkan delta kernel can hold; refused rather than failing mid-forward.");
        _loraValidated = adapter;
    }

    private void LoraSite(nint cmd, int layer, string proj, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int seqLen, int inputDim, int outputDim)
    {
        if (_lora is not { } lora) return;
        switch (LoraMut)
        {
            case LoraMutantVk.SkipConv when proj is Lfm3LoraSites.InProj or Lfm3LoraSites.OutProj: return;
            case LoraMutantVk.SkipAttention when proj is Lfm3LoraSites.QProj or Lfm3LoraSites.KProj or Lfm3LoraSites.VProj or Lfm3LoraSites.OProj: return;
            case LoraMutantVk.SkipAttnGate when proj is Lfm3LoraSites.AttnGate: return;
            case LoraMutantVk.SkipDense when proj is Lfm3LoraSites.GateProj or Lfm3LoraSites.UpProj or Lfm3LoraSites.DownProj: return;
            case LoraMutantVk.WrongLayer: layer = (layer + 2) % Config.NumLayers; break;
        }
        _host.LfmApplyLora(cmd, lora, layer, proj, x, y, seqLen, inputDim, outputDim);
    }

    private void BindLoraOwners(ILoraAdapter? adapter, VulkanLfm2ConvStateCache state, IKvCache? kvCache, bool continuing)
    {
        if (LoraMut == LoraMutantVk.NoStateGuard) return;
        if (kvCache is VulkanNemotronHKvCache kv) kv.BindLoraOwner(adapter, continuing);
        state.BindLoraOwner(adapter, continuing);
    }

    /// <summary>Test seam: the binding of the model-owned default state.</summary>
    internal (bool Set, object? Owner) DefaultStateOwnerForTest => _defaultState.LoraOwnerForTest;
}
