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
    /// Refuses, before any compute or state change, an adapter that carries any entry other than a routed-expert projection. A half-applicable adapter is
    /// never run: the message names every unsupported site (up to eight) and points at the tracking issue.
    /// </summary>
    /// <param name="adapter">The adapter to check.</param>
    /// <param name="modelName">Model name for the message.</param>
    public static void RequireExpertSitesOnly(ILoraAdapter adapter, string modelName)
    {
        var entries = adapter.EnumerateWeights()
            ?? throw new NotSupportedException($"{modelName} needs an enumerable LoRA adapter so every target can be validated before compute.");
        var bad = new List<string>();
        foreach (var (layer, proj, _, _) in entries)
            if (!TryParseExpertSite(proj, out _, out _)) bad.Add($"layer {layer} '{proj}'");
        if (bad.Count == 0) return;
        string sites = string.Join(", ", bad.Take(8)) + (bad.Count > 8 ? $", and {bad.Count - 8} more" : "");
        throw new NotSupportedException(
            $"LoRA '{adapter.Name}': {modelName} applies only routed-expert projections (mlp.experts.{{j}}.{{gate,up,down}}_proj). Unsupported adapter sites: {sites}. "
            + $"The adapter is refused rather than half applied; LoRA on GDN, attention and shared-expert targets is tracked in {NonExpertTracker}.");
    }
}
