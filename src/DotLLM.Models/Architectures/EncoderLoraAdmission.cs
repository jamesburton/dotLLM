using DotLLM.Core.Lora;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Whole-adapter admission shared by the embedding encoders (BERT / nomic-bert on CPU and Vulkan, EmbeddingGemma on Vulkan; #2163). The encoders apply an adapter at the
/// attention linears (<c>q_proj</c>, <c>k_proj</c>, <c>v_proj</c>, <c>o_proj</c>) and the dense FFN linears (<c>up_proj</c>, <c>down_proj</c>, and <c>gate_proj</c> on a
/// gated FFN: nomic-bert, EmbeddingGemma). Anything else (a site the layer does not have, such as an FFN site on a nomic-bert-moe sparse layer; a layer outside the model; a
/// factor shape that differs from the base projection; a region-tagged entry) is refused WHOLE, naming every offending site, before any compute.
/// </summary>
public static class EncoderLoraAdmission
{
    /// <summary>The projection names an encoder can adapt (a given model/layer may lack some).</summary>
    public static readonly IReadOnlyList<string> KnownSites = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

    /// <summary>
    /// Throws <see cref="LoraNotSupportedException"/> naming every entry of <paramref name="adapter"/> that has no apply site.
    /// </summary>
    /// <param name="adapter">The adapter being admitted.</param>
    /// <param name="modelName">Model type name for the message.</param>
    /// <param name="numLayers">Layer count of the model.</param>
    /// <param name="siteShape">The base projection's (input, output) dims for <c>(layer, proj)</c>, or null when the layer has no such projection.</param>
    /// <param name="modelSites">What the host applies of the embedding / LM-head sites (#2334; an encoder has the embedding only, <see cref="ModelSiteSupport.EmbeddingOnly"/>); null = neither, and such an entry is refused.</param>
    /// <param name="vocab">Vocabulary size (read when <paramref name="modelSites"/> is set).</param>
    /// <param name="hidden">Hidden size (read when <paramref name="modelSites"/> is set).</param>
    public static void RequireAcceptable(ILoraAdapter adapter, string modelName, int numLayers, Func<int, string, (int In, int Out)?> siteShape,
                                          ModelSiteSupport? modelSites = null, int vocab = 0, int hidden = 0)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        ArgumentNullException.ThrowIfNull(siteShape);
        var entries = LoraAdmission.RequireEnumerable(adapter, modelName);   // #2401: an adapter that cannot enumerate is refused, not passed
        if (modelSites is { } ms) LoraModelSites.Require(adapter, modelName, vocab, hidden, ms);
        var bad = new List<string>();
        foreach (var (layer, proj, region, w) in entries)
        {
            if (modelSites is not null && LoraModelSites.IsModelSiteEntry(layer)) continue;   // embedding (#2334): admitted by LoraModelSites.Require above
            if (region != LoraRegion.Any) { bad.Add($"layer {layer} '{proj}' (region {region})"); continue; }
            if (layer < 0 || layer >= numLayers) { bad.Add($"layer {layer} '{proj}' (the model has {numLayers} layers)"); continue; }
            if (siteShape(layer, proj) is not { } shape) { bad.Add($"layer {layer} '{proj}'"); continue; }
            if (w.InputDim != shape.In || w.OutputDim != shape.Out)
                bad.Add($"layer {layer} '{proj}' (factor {w.InputDim}x{w.OutputDim}, base projection {shape.In}x{shape.Out})");
        }
        if (bad.Count == 0) return;
        throw new LoraNotSupportedException(
            $"LoRA adapter '{adapter.Name}': {modelName} has no apply site for: {string.Join(", ", bad.Take(8))}{(bad.Count > 8 ? $", and {bad.Count - 8} more" : "")}. " +
            "Encoders adapt the attention q/k/v/o linears and the dense FFN up/down (and gate) linears only. The adapter is refused rather than partly applied.");
    }
}
