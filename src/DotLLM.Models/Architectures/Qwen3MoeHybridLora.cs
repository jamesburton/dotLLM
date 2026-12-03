using System.Globalization;
using DotLLM.Core.Lora;

namespace DotLLM.Models.Architectures;

/// <summary>
/// The runtime-LoRA site contract shared by the CPU and CUDA Qwen3.5 / 3.6 MoE hybrid models (#2108): only the routed-expert projections
/// <c>mlp.experts.{j}.{gate,up,down}_proj</c> carry an adapter. The delta is added to the expert's gate / up GEMM output (before SwiGLU) and to its
/// down GEMM output, scale <c>alpha / rank</c>; the shared expert, router, GDN and attention projections are not adaptable (#2121 tracks them).
/// </summary>
public static class Qwen3MoeHybridLora
{
    /// <summary>Issue that tracks applying LoRA to the non-expert targets.</summary>
    public const string NonExpertTracker = "#2121";

    /// <summary>Parses <c>mlp.experts.{j}.{gate|up|down}_proj</c>; false for any other projection name.</summary>
    /// <param name="proj">Projection name of an adapter entry.</param>
    /// <param name="expert">The expert index <c>j</c>.</param>
    /// <param name="kind">One of <c>gate_proj</c>, <c>up_proj</c>, <c>down_proj</c>.</param>
    public static bool TryParseExpertSite(string proj, out int expert, out string kind)
    {
        expert = -1; kind = "";
        if (proj.Split('.') is not ["mlp", "experts", var idx, var k and ("gate_proj" or "up_proj" or "down_proj")]) return false;
        if (!int.TryParse(idx, NumberStyles.None, CultureInfo.InvariantCulture, out expert) || expert.ToString(CultureInfo.InvariantCulture) != idx) return false;
        kind = k;
        return true;
    }

    /// <summary>
    /// Refuses, before any compute or state change, an adapter that carries any entry other than a routed-expert projection, or whose expert entries do not fit
    /// the model (layer outside the model, layer without routed experts, expert index out of range, factor shape different from the expert projection). A
    /// half-applicable adapter is never run: the message names every unsupported site (up to eight) and points at the tracking issue. Throws
    /// <see cref="LoraNotSupportedException"/> so the server answers 400 and the CLI prints one line, before any prefill.
    /// </summary>
    /// <param name="adapter">The adapter to check.</param>
    /// <param name="modelName">Model name for the message.</param>
    /// <param name="numLayers">Layers in the model.</param>
    /// <param name="hidden">Hidden size.</param>
    /// <param name="layerExperts">Per layer: routed expert count and expert intermediate size (experts 0 when the layer has none).</param>
    public static void Validate(ILoraAdapter adapter, string modelName, int numLayers, int hidden, Func<int, (int Experts, int Intermediate)> layerExperts)
    {
        RequireExpertSitesOnly(adapter, modelName);
        RequireFit(adapter, modelName, numLayers, hidden, layerExperts);
    }

    /// <summary>The site-name half of <see cref="Validate"/> (needs no model state): refuses an adapter with any non-routed-expert entry, naming the sites and #2121.</summary>
    /// <param name="adapter">The adapter to check.</param>
    /// <param name="modelName">Model name for the message.</param>
    public static void RequireExpertSitesOnly(ILoraAdapter adapter, string modelName)
    {
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"{modelName} needs an enumerable LoRA adapter so every target can be validated before compute.");
        if (adapter.Rank <= 0) throw new LoraNotSupportedException($"LoRA '{adapter.Name}': rank must be positive.");
        List<string>? bad = null;
        foreach (var (layer, proj, _, _) in entries)
            if (!TryParseExpertSite(proj, out _, out _)) (bad ??= []).Add($"layer {layer} '{proj}'");
        if (bad is not null)
        {
            string sites = string.Join(", ", bad.Take(8)) + (bad.Count > 8 ? $", and {bad.Count - 8} more" : "");
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {modelName} applies only routed-expert projections (mlp.experts.{{j}}.{{gate,up,down}}_proj). Unsupported adapter sites: {sites}. "
                + $"The adapter is refused rather than half applied; LoRA on GDN, attention and shared-expert targets is tracked in {NonExpertTracker}.");
        }
    }

    /// <summary>The fit half of <see cref="Validate"/>: layer, expert index and factor shapes against the model (assumes <see cref="RequireExpertSitesOnly"/> passed).</summary>
    /// <param name="adapter">The adapter to check.</param>
    /// <param name="modelName">Model name for the message.</param>
    /// <param name="numLayers">Layers in the model.</param>
    /// <param name="hidden">Hidden size.</param>
    /// <param name="layerExperts">Per layer: routed expert count and expert intermediate size (experts 0 when the layer has none).</param>
    public static void RequireFit(ILoraAdapter adapter, string modelName, int numLayers, int hidden, Func<int, (int Experts, int Intermediate)> layerExperts)
    {
        var entries = adapter.EnumerateWeights()!;
        foreach (var (layer, proj, region, w) in entries)
        {
            string site = $"LoRA '{adapter.Name}' layer {layer} '{proj}'";
            if (region != LoraRegion.Any) throw new LoraNotSupportedException($"{site}: region-scoped entries are not supported by {modelName}.");
            if ((uint)layer >= (uint)numLayers) throw new LoraNotSupportedException($"{site}: the model has {numLayers} layers.");
            var (experts, inter) = layerExperts(layer);
            if (experts == 0) throw new LoraNotSupportedException($"{site}: layer {layer} has no routed experts.");
            TryParseExpertSite(proj, out int expert, out string kind);
            if (expert >= experts) throw new LoraNotSupportedException($"{site}: expert {expert} is outside the layer's {experts} experts.");
            (int inDim, int outDim) = kind == "down_proj" ? (inter, hidden) : (hidden, inter);
            if (w.InputDim != inDim || w.OutputDim != outDim)
                throw new LoraNotSupportedException($"{site}: factor shape {w.InputDim}x{w.OutputDim} differs from the expert projection {inDim}x{outDim} (input x output).");
        }
    }
}
