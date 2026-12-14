using DotLLM.Core.Lora;
using DotLLM.Core.Models;

namespace DotLLM.Models.Architectures;

/// <summary>Validates the runtime projections implemented by the LFM2 hybrid model.</summary>
internal static class Lfm2Lora
{
    /// <summary>The router site (hidden -> numExperts), shared with the dense-MoE hosts' name.</summary>
    public const string Router = "mlp.gate";

    /// <param name="adapter">The adapter to admit.</param>
    /// <param name="config">The model's config.</param>
    /// <param name="allowRoutedExperts">False on a backend with no routed-expert hook: such an entry is refused whole, naming it (a <see cref="LoraNotSupportedException"/>), never skipped.</param>
    /// <param name="host">The model named in a refusal (the DoRA refusal names the host that cannot apply it).</param>
    /// <param name="modelSites">What the host applies of the embedding / LM-head sites (#2334); null = neither, and such an entry is refused.</param>
    public static void Validate(ILoraAdapter adapter, ModelConfig config, bool allowRoutedExperts = true, string host = nameof(Lfm2MoeTransformerModel), ModelSiteSupport? modelSites = null)
    {
        if (adapter.Rank <= 0) throw new LoraNotSupportedException($"LoRA '{adapter.Name}': rank must be positive.");
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, host, modelSites);   // #2171
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException("LFM2 LoRA requires an enumerable adapter so every target can be validated before state changes.");
        if (modelSites is { } ms) LoraModelSites.Require(adapter, host, config.VocabSize, config.HiddenSize, ms);
        foreach (var (layer, proj, region, w) in entries)
        {
            if (modelSites is not null && LoraModelSites.IsModelSiteEntry(layer)) continue;   // embedding / LM head: admitted by LoraModelSites.Require above
            string site = $"LoRA '{adapter.Name}' layer {layer} projection '{proj}'";
            if (region != LoraRegion.Any) throw new LoraNotSupportedException($"{site}: region-scoped entries are not supported by LFM2 (a text-only model: the region would be silently dropped).");
            if ((uint)layer >= (uint)config.NumLayers) throw new LoraNotSupportedException($"{site}: layer is outside the model.");
            int h = config.HiddenSize, q = config.NumAttentionHeads * config.HeadDim;
            int kv = config.HybridLayout!.HeadCountKv[layer] * config.HeadDim;
            bool conv = config.HybridLayout.LayerKind[layer] == HybridLayerKind.ShortConv;
            bool moe = config.Moe!.IsMoeLayer(layer);
            (int In, int Out) expected;
            switch (proj)
            {
                case "in_proj" when conv: expected = (h, 3 * h); break;
                case "out_proj" when conv: expected = (h, h); break;
                case "q_proj" when !conv: expected = (h, q); break;
                case "k_proj" or "v_proj" when !conv: expected = (h, kv); break;
                case "o_proj" when !conv: expected = (q, h); break;
                case "gate_proj" or "up_proj" when !moe: expected = (h, config.IntermediateSize); break;
                case "down_proj" when !moe: expected = (config.IntermediateSize, h); break;
                case Router when moe:
                    if (!allowRoutedExperts)
                        throw new LoraNotSupportedException($"{site}: this LFM2 backend has no router LoRA hook yet. The adapter is refused rather than half applied.");
                    expected = (h, config.Moe!.NumExperts); break;
                default:
                    if (proj.StartsWith("mlp.experts.", StringComparison.Ordinal))
                    {
                        if (!allowRoutedExperts)
                            throw new LoraNotSupportedException($"{site}: this LFM2 backend has no routed-expert LoRA hook yet (conv in_proj / out_proj, attention q / k / v / o and dense gate / up / down apply). The adapter is refused rather than half applied.");
                        string[] parts = proj.Split('.');
                        if (moe && parts.Length == 4 && int.TryParse(parts[2], out int e) && (uint)e < (uint)config.Moe.NumExperts && parts[2] == e.ToString(System.Globalization.CultureInfo.InvariantCulture) && parts[3] is "gate_proj" or "up_proj" or "down_proj")
                        { expected = parts[3] == "down_proj" ? (config.Moe.MoeIntermediateSize, h) : (h, config.Moe.MoeIntermediateSize); break; }
                    }
                    if (proj is "in_proj" or "out_proj" or "q_proj" or "k_proj" or "v_proj" or "o_proj" or "gate_proj" or "up_proj" or "down_proj" or Router)
                        throw new LoraNotSupportedException($"{site}: projection does not exist on this layer kind.");
                    throw new LoraNotSupportedException($"{site}: unsupported LFM2 LoRA target. Norms, convolution kernels, embeddings and LM head cannot be adapted.");
            }
            if (w.InputDim != expected.In || w.OutputDim != expected.Out)
                throw new LoraNotSupportedException($"{site}: factor shape {w.InputDim}x{w.OutputDim} differs from projection {expected.In}x{expected.Out}.");
        }
    }
}
