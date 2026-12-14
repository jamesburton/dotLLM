using DotLLM.Core.Lora;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// 16-bit LoRA factor storage for the Gemma 4 backbone (Gemma 4, DiffusionGemma; #2159). The dense host's historical LoRA path keeps the factors as F32 and runs the
/// F32 fused delta kernel; the Gemma 4 sites instead upload F16 factors (<c>DOTLLM_VK_LORA_FACTORS</c> = f32 | f16 | bf16, default f16, half the bytes) and run the same two-dispatch
/// delta kernel built over the <c>lora_delta_*_w16</c> shaders (factors widened in registers, F32 accumulate; the stage-1 tmp is BF16 by default (<c>DOTLLM_LORA_TMP=f32</c> opts out, #2142) behind
/// <c>storageBuffer16BitAccess</c>, same parser as the Qwen3.5 hybrid). The fused kernels take any rank (#2143), so every
/// Gemma 4 adapter keeps 16-bit factors and no adapter is refused for its rank.
/// </summary>
public sealed partial class VulkanTransformerModel
{
    private string? _loraSpvDir;   // set right after construction; the 16-bit delta kernels are created on first use
    private readonly LoraDeltaGemvFusedF32Kernel?[] _loraW16Kernels = new LoraDeltaGemvFusedF32Kernel?[4];   // F16, BF16 factors, then the same two with BF16 tmp
    private readonly bool[] _loraW16Tried = new bool[4];

    /// <summary>Factor format and device bytes of the adapter the last adapter-carrying forward used (test / reporting seam).</summary>
    internal VulkanLoraAdapter.FactorFormat? LastLoraFormat { get; private set; }

    /// <summary>Whether the 16-bit delta kernels of the adapter-carrying forward last run stored the stage-1 tmp as BF16 (test / reporting seam; false for F32 factors).</summary>
    internal bool LastLoraTmpBf16 { get; private set; }

    /// <summary>Resident device bytes of the factors of the adapter last used.</summary>
    internal long LastLoraDeviceBytes { get; private set; }

    /// <summary>Count of adapter sites that got a delta dispatch recorded, across forwards (test seam: a site that silently did not run shows as a short count, whatever the bound).</summary>
    internal long LoraAppliedSites { get; private set; }

    /// <summary>Test seam: the factor format the next Gemma 4 adapter upload uses (null = <c>DOTLLM_VK_LORA_FACTORS</c>).</summary>
    internal VulkanLoraAdapter.FactorFormat? LoraFactorFormatOverride { get; set; }

    /// <summary>Test seam: BF16 stage-1 tmp (true), F32 tmp (false) or the environment (null).</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    private bool LoraTmpBf16Wanted
        => (LoraTmpBf16Override ?? VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")))
           && _device.NumericFeatures.StorageBuffer16BitAccess;

    private LoraDeltaGemvFusedF32Kernel? LoraW16Kernel(VulkanLoraAdapter.FactorFormat f)
    {
        bool tmp16 = LoraTmpBf16Wanted;
        int i = (int)f + (tmp16 ? 2 : 0);
        if (!_loraW16Tried[i])
        {
            _loraW16Tried[i] = true;
            if (_loraSpvDir is not null)
                _loraW16Kernels[i] = LoraDeltaGemvFusedF32Kernel.TryCreate(_device, _loraSpvDir, (int)f, tmp16);
        }
        return _loraW16Kernels[i];
    }

    /// <summary>
    /// The factor format to upload <paramref name="adapter"/> in: 16-bit on the Gemma 4 backbone when the fused 16-bit kernels exist (any rank), F32 otherwise
    /// (every other layout, a build without the shaders).
    /// </summary>
    private VulkanLoraAdapter.FactorFormat ChooseLoraFactorFormat(ILoraAdapter adapter)
    {
        if (!IsGemma4Backbone) return VulkanLoraAdapter.FactorFormat.F32;
        var f = LoraFactorFormatOverride ?? VulkanLoraAdapter.FormatFromEnvironment();
        if (f == VulkanLoraAdapter.FactorFormat.F32 || LoraW16Kernel(f) is null) return VulkanLoraAdapter.FactorFormat.F32;
        return f;
    }

    /// <summary>Test seam (mutants), default none: a deliberately wrong site application the Gemma 4 LoRA tests must catch.</summary>
    internal enum LoraMutant
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Applies no site at all.</summary>
        SkipAll,
        /// <summary>Skips the attention sites (q/k/v/o) and applies the dense FFN only.</summary>
        SkipAttention,
        /// <summary>Skips the dense gate/up/down sites and applies attention only.</summary>
        SkipFfn,
        /// <summary>Applies the delta of the NEXT layer of the same kind (sliding / global) instead of this layer's.</summary>
        WrongLayer,
    }

    internal LoraMutant LoraMutation { get; set; }

    /// <summary>Applies <see cref="LoraMutation"/> to one site: true = skip it; <see cref="LoraMutant.WrongLayer"/> rewrites <paramref name="layer"/> in place.</summary>
    private bool LoraMutantSkips(ref int layer, string proj)
    {
        bool attention = proj is "q_proj" or "k_proj" or "v_proj" or "o_proj";
        switch (LoraMutation)
        {
            case LoraMutant.SkipAll: return true;
            case LoraMutant.SkipAttention: return attention;
            case LoraMutant.SkipFfn: return !attention;
            case LoraMutant.WrongLayer:
                bool full = Config.IsFullAttentionLayer(layer);
                for (int i = 1; i < Config.NumLayers; i++)
                {
                    int cand = (layer + i) % Config.NumLayers;
                    if (Config.IsFullAttentionLayer(cand) == full) { layer = cand; break; }
                }
                return false;
            default: return false;
        }
    }

    private VulkanModelSiteLora? _modelSite;

    /// <summary>The embedding / LM-head LoRA helper (#2333), created on first use (zero cost without an adapter).</summary>
    private VulkanModelSiteLora ModelSite => _modelSite ??= new VulkanModelSiteLora(_device, _loraSpvDir ?? throw new InvalidOperationException("The SPIR-V directory of this model is unknown."))
    {
        // DoRA's g is computed from the host-readable base tables (#2333 phase 2); a tied head reads the embedding table (the loader gives the head that pointer).
        TableProvider = embedding => embedding
            ? new ModelSiteTable(_cpuWeights.TokenEmbedWeight, _cpuWeights.TokenEmbedQuantType, Config.VocabSize, Config.HiddenSize)
            : new ModelSiteTable(_cpuWeights.OutputWeight, _cpuWeights.OutputQuantType, Config.VocabSize, Config.HiddenSize),
    };

    /// <summary>Test seam: DoRA <c>g</c> applications recorded (embedding, head).</summary>
    internal (long Embedding, long Head) ModelSiteDoraApplied => ModelSite.AppliedDora;

    /// <summary>Test seam: the host <c>g</c> last computed for a model site, or null.</summary>
    internal float[]? ModelSiteG(string site) => ModelSite.LastG(site);

    /// <summary>Test seam: the model-site mutant of this host's helper (creates it).</summary>
    internal ModelSiteLoraMutant ModelSiteMutant { get => ModelSite.Mutant; set => ModelSite.Mutant = value; }

    /// <summary>Test seam: where the embedding delta joins relative to the Gemma embedding scale (mutant <see cref="ModelSiteLoraMutantOrder.EmbeddingAfterScale"/>).</summary>
    internal ModelSiteLoraMutantOrder ModelSiteMutantOrder { get; set; }

    /// <summary>Embedding / head delta dispatch chains recorded (proof hooks).</summary>
    internal (long Embedding, long Head) ModelSiteApplied => (_modelSite?.AppliedEmbedding ?? 0, _modelSite?.AppliedHead ?? 0);

    private void InvalidateLoraW16Caches()
    {
        _modelSite?.InvalidateDescriptorCaches();
        foreach (var k in _loraW16Kernels) k?.InvalidateDescriptorCache();
    }

    private void DisposeLoraW16Kernels()
    {
        foreach (var k in _loraW16Kernels) k?.Dispose();
    }
}
