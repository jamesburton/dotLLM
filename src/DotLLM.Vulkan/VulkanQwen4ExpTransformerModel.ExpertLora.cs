using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;

namespace DotLLM.Vulkan;

/// <summary>
/// Routed-expert LoRA on the qwen4exp Vulkan composition (#2162): the expert half of the CPU model's site contract on the layouts the generic Qwen3.5 MoE host used to refuse -
/// tiered routed experts (slot-rewritten ids) and Edge0 latent-MoE layers (the experts run at the latent width: gate / up read the gathered, 1/s-scaled latent row, down writes the
/// latent row, which the group combine then weights and U expands). The packed expert kernel and the F16 factors are the host's (<c>VulkanQwen3MoeHybridTransformerModel</c>).
/// <para>
/// This is the expert-site seam only: the public adapter overloads of this model still refuse an adapter until the attention / Gated-DeltaNet / MTP sites land (#2161). The seam
/// refuses an adapter that targets any non-expert site, so it can never half apply one.
/// </para>
/// </summary>
public sealed unsafe partial class VulkanQwen4ExpTransformerModel
{
    private ILoraAdapter? _expertSeamAdapter;
    private ILoraAdapter? _expertSeamValidated;

    /// <summary>
    /// Makes every following forward apply <paramref name="adapter"/>'s routed-expert deltas (null clears it). Admission is whole and before any device work: only
    /// <c>mlp.experts.{j}.{gate,up,down}_proj</c> entries, on a layer that has that expert, with the expert's shape (Edge0 layers: the latent width). Throws
    /// <see cref="LoraNotSupportedException"/> otherwise.
    /// </summary>
    internal void SetExpertAdapter(ILoraAdapter? adapter)
    {
        if (adapter is not null) RequireExpertAdapter(adapter);
        _expertSeamAdapter = adapter;
    }

    private void RequireExpertAdapter(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _expertSeamValidated)) return;
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException("The Vulkan qwen4exp model needs an enumerable LoRA adapter so every target can be validated before compute.");
        foreach (var (layer, proj, _, _) in entries)
            if (!Qwen3MoeHybridLora.TryParseExpertSite(proj, out _, out _))
                throw new LoraNotSupportedException(
                    $"LoRA '{adapter.Name}' layer {layer} '{proj}': the Vulkan qwen4exp model applies routed-expert sites only so far (#2161 adds attention and Gated-DeltaNet); the adapter is refused rather than half applied.");
        var moe = Config.Moe!;
        Qwen3MoeHybridLora.RequireFit(adapter, nameof(VulkanQwen4ExpTransformerModel), Config.NumLayers, Config.HiddenSize,
            layer => (uint)layer < (uint)_moe.Length ? (_moe[layer].NumExperts, _moe[layer].IntermediateSize) : (0, 0),
            (_, _) => null,
            expertWidth: layer => (uint)layer < (uint)_moe.Length && _moe[layer].Edge0 is { } e0 ? e0.Latent : Config.HiddenSize);
        _expertSeamValidated = adapter;
    }

    private ITensor ForwardCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, VulkanQwen4ExpSequenceState state,
                                IKvCache? kvCache, bool lastTokenLogitsOnly, VulkanQwen4ExpMtpState? mtp = null, int snapRows = 0, bool allRows = false)
    {
        if (_expertSeamAdapter is not { } adapter)
            return ForwardCoreImpl(tokenIds, positions, deviceId, state, kvCache, lastTokenLogitsOnly, mtp, snapRows, allRows);
        _core.Q4BeginLora(adapter, Math.Max(tokenIds.Length, 1));
        try { return ForwardCoreImpl(tokenIds, positions, deviceId, state, kvCache, lastTokenLogitsOnly, mtp, snapRows, allRows); }
        finally { _core.Q4EndLora(); }
    }

    /// <summary>Test seam: the core's LoRA mutant and proof counters.</summary>
    internal VulkanQwen3MoeHybridTransformerModel LoraCore => _core;
}
