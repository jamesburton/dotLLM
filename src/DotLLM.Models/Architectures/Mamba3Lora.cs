using DotLLM.Core.Lora;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Runtime-LoRA hook of a Mamba-3 block (#2164): called right after the base GEMM of a linear site (<c>in_proj</c> or <c>out_proj</c>) with the site's input
/// <paramref name="x"/> (<c>[n, inDim]</c>) and output <paramref name="y"/> (<c>[n, outDim]</c>); the implementation adds <c>(alpha / rank) (x B) A</c> to <paramref name="y"/>.
/// </summary>
/// <param name="site">Site name, <c>in_proj</c> or <c>out_proj</c>.</param>
/// <param name="x">Site input.</param>
/// <param name="y">Site output, updated in place.</param>
/// <param name="n">Rows (tokens).</param>
/// <param name="inDim">Input width.</param>
/// <param name="outDim">Output width.</param>
public delegate void Mamba3LoraSite(string site, ReadOnlySpan<float> x, Span<float> y, int n, int inDim, int outDim);

/// <summary>
/// The runtime-LoRA site contract of Mamba-3 (#2164, epic #2143). A Mamba-3 layer has exactly two linear maps of an activation, both sites:
/// <list type="bullet">
/// <item><c>in_proj</c> (<c>d_model -> d_in_proj</c>, the fused z / x / B / C / dt / lambda / theta projection, SISO and MIMO alike): the delta
/// <c>y += (alpha / rank) (x B) A</c> joins the projection output before it is split, so it flows through the dt softplus, the B / C norms and
/// data-dependent RoPE, the trapezoid gates and the scan exactly as a merged <c>W + (alpha / rank) A B</c> would;</item>
/// <item><c>out_proj</c> (<c>d_inner -> d_model</c>): the delta takes the scan output (after the D skip and the z gate) as its input and joins the block output.</item>
/// </list>
/// There is no per-tensor output scale on this architecture. The names follow the HF checkpoint (<c>backbone.layers.N.mixer.{in_proj,out_proj}</c>, verified against the
/// <c>ib-ssm/mamba3-370M-10BT</c> safetensors header). Norms, B/C norm and bias, D, dt_bias, the MIMO per-rank weights, the embeddings and the LM head are not linear maps of
/// an activation and are refused by name.
/// </summary>
public static class Mamba3Lora
{
    /// <summary>True when <paramref name="proj"/> is an adaptable Mamba-3 site.</summary>
    public static bool IsSite(string proj) => proj is "in_proj" or "out_proj";

    /// <summary>
    /// Refuses, before any compute, an adapter with a target that has no apply site, an out-of-range layer, a region-scoped entry or factor shapes that differ from the
    /// base projection. The message names every offending site (up to eight).
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="modelName">Model name for the message.</param>
    /// <param name="numLayers">Layers in the model.</param>
    /// <param name="siteShape">Base projection (input, output) of a site.</param>
    /// <param name="modelSites">What the host applies of the embedding / LM-head sites (#2344); null = neither, and such an entry is refused.</param>
    /// <param name="vocab">Vocabulary size (read when <paramref name="modelSites"/> is set).</param>
    /// <param name="hidden">Hidden size (read when <paramref name="modelSites"/> is set).</param>
    public static void Validate(ILoraAdapter adapter, string modelName, int numLayers, Func<string, (int In, int Out)> siteShape, ModelSiteSupport? modelSites = null, int vocab = 0, int hidden = 0)
    {
        LoraDora.RequireNoLayerSiteDora(adapter, modelName, modelSites);   // no Mamba-3 host applies the DoRA per-output scale (#2171)
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"{modelName} needs an enumerable LoRA adapter so every target can be validated before compute.");
        if (adapter.Rank <= 0) throw new LoraNotSupportedException($"LoRA '{adapter.Name}': rank must be positive.");
        if (modelSites is { } ms) LoraModelSites.Require(adapter, modelName, vocab, hidden, ms);
        List<string>? bad = null;
        foreach (var (layer, proj, _, _) in entries)
        {
            if (modelSites is not null && LoraModelSites.IsModelSiteEntry(layer)) continue;   // embedding / LM head (#2344): admitted by LoraModelSites.Require above
            if (!IsSite(proj)) (bad ??= []).Add($"layer {layer} '{proj}'");
        }
        if (bad is not null)
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {modelName} has no apply site for these adapter targets: {string.Join(", ", bad.Take(8))}{(bad.Count > 8 ? $", and {bad.Count - 8} more" : "")}. "
                + "Adaptable: in_proj and out_proj of every layer. Norms, B/C norm and bias, D, dt_bias, the MIMO per-rank weights, the embeddings and the LM head cannot be adapted. "
                + "The adapter is refused rather than half applied.");
        foreach (var (layer, proj, region, w) in entries)
        {
            if (modelSites is not null && LoraModelSites.IsModelSiteEntry(layer)) continue;
            string site = $"LoRA '{adapter.Name}' layer {layer} '{proj}'";
            if (region != LoraRegion.Any) throw new LoraNotSupportedException($"{site}: region-scoped entries are not supported by {modelName}.");
            if ((uint)layer >= (uint)numLayers) throw new LoraNotSupportedException($"{site}: the model has {numLayers} layers.");
            var shape = siteShape(proj);
            if (w.InputDim != shape.In || w.OutputDim != shape.Out)
                throw new LoraNotSupportedException($"{site}: factor shape {w.InputDim}x{w.OutputDim} differs from the base projection {shape.In}x{shape.Out} (input x output).");
        }
    }
}
