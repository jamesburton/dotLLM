using System.Globalization;
using DotLLM.Core.Lora;

namespace DotLLM.Models.Architectures;

/// <summary>
/// The runtime-LoRA site contract shared by the CPU and CUDA Qwen3.5 / 3.6 MoE hybrid models (#2108, #2121). Every projection that has an apply site carries an
/// adapter, delta <c>y += (alpha / rank) (x B) A</c> added after the base projection (and after its output scale):
/// <list type="bullet">
/// <item>routed experts <c>mlp.experts.{j}.{gate,up,down}_proj</c> (gate / up before SwiGLU, down before the router weight);</item>
/// <item>Gated-DeltaNet layers <c>in_proj_qkv</c>, <c>in_proj_z</c>, <c>in_proj_a</c>, <c>in_proj_b</c>, <c>out_proj</c> (HF names; the factors are in the GGUF layout the model consumes, like the dense hybrid and qwen4exp);</item>
/// <item>full-attention layers <c>q_proj</c> (the FUSED <c>[q | gate]</c> projection, <c>2 * heads * headDim</c> wide), <c>k_proj</c>, <c>v_proj</c>, <c>o_proj</c>;</item>
/// <item>the single shared expert <c>mlp.shared_expert.{gate,up,down}_proj</c> (the delta joins the shared down output before the sigmoid shared-expert gate scales it);</item>
/// <item>the router <c>mlp.gate</c> (<c>hidden -> numExperts</c>; llama.cpp <c>build_moe_ffn</c> adapts <c>gate_inp</c> with <c>build_lora_mm</c>): the delta joins the router logits BEFORE the router bias, softmax and
/// top-k, so an adapter can change which experts are selected (#2131);</item>
/// <item>the shared-expert gate vector <c>mlp.shared_expert_gate</c> (<c>hidden -> 1</c>, only where the model has the vector): the delta joins the gate LOGIT before the sigmoid (#2131).</item>
/// </list>
/// Anything else has no hook (a bare dense <c>gate_proj</c> / <c>up_proj</c> / <c>down_proj</c>
/// this architecture does not have, the embeddings and LM head) and the adapter is refused whole, naming those sites.
/// </summary>
public static class Qwen3MoeHybridLora
{
    /// <summary>Adapter site name of the shared expert gate projection.</summary>
    public const string SharedGateProj = "mlp.shared_expert.gate_proj";

    /// <summary>Adapter site name of the shared expert up projection.</summary>
    public const string SharedUpProj = "mlp.shared_expert.up_proj";

    /// <summary>Adapter site name of the shared expert down projection.</summary>
    public const string SharedDownProj = "mlp.shared_expert.down_proj";

    /// <summary>Adapter site name of the router (<c>hidden -> numExperts</c>).</summary>
    public const string RouterSite = "mlp.gate";

    /// <summary>Adapter site name of the shared-expert gate vector (<c>hidden -> 1</c>).</summary>
    public const string SharedGateVectorSite = "mlp.shared_expert_gate";

    /// <summary>Which part of a layer a site belongs to.</summary>
    public enum SiteKind
    {
        /// <summary>Not an adaptable site.</summary>
        None,
        /// <summary>A routed expert projection.</summary>
        Expert,
        /// <summary>A Gated-DeltaNet token-mixing projection (only on GDN layers).</summary>
        Gdn,
        /// <summary>A full-attention projection (only on full-attention layers).</summary>
        Attention,
        /// <summary>A shared-expert projection.</summary>
        Shared,
        /// <summary>The router <c>mlp.gate</c> (delta joins the logits before softmax / top-k).</summary>
        Router,
        /// <summary>The shared-expert gate vector <c>mlp.shared_expert_gate</c> (delta joins the logit before the sigmoid).</summary>
        SharedGateVector,
    }

    /// <summary>Classifies an adapter projection name (stateless: no model needed).</summary>
    /// <param name="proj">Projection name of an adapter entry.</param>
    public static SiteKind Classify(string proj)
    {
        if (TryParseExpertSite(proj, out _, out _)) return SiteKind.Expert;
        return proj switch
        {
            "in_proj_qkv" or "in_proj_z" or "in_proj_a" or "in_proj_b" or "out_proj" => SiteKind.Gdn,
            "q_proj" or "k_proj" or "v_proj" or "o_proj" => SiteKind.Attention,
            SharedGateProj or SharedUpProj or SharedDownProj => SiteKind.Shared,
            RouterSite => SiteKind.Router,
            SharedGateVectorSite => SiteKind.SharedGateVector,
            _ => SiteKind.None,
        };
    }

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
    /// Refuses, before any compute or state change, an adapter that carries an entry with no hook, or whose entries do not fit the model (layer outside the model,
    /// a site on the wrong layer kind, expert index out of range, factor shape different from the projection). A half-applicable adapter is never run: the message
    /// names every offending site (up to eight). Throws <see cref="LoraNotSupportedException"/> so the server answers 400 and the CLI prints one line, before any prefill.
    /// </summary>
    /// <param name="adapter">The adapter to check.</param>
    /// <param name="modelName">Model name for the message.</param>
    /// <param name="numLayers">Layers in the model.</param>
    /// <param name="hidden">Hidden size.</param>
    /// <param name="layerExperts">Per layer: routed expert count and expert intermediate size (experts 0 when the layer has none).</param>
    /// <param name="siteShape">Per (layer, non-expert site name): the base projection's (input, output) dims, or null when that layer has no such projection (a GDN site on an attention layer, a shared-expert site on a layer without one).</param>
    public static void Validate(ILoraAdapter adapter, string modelName, int numLayers, int hidden, Func<int, (int Experts, int Intermediate)> layerExperts,
        Func<int, string, (int In, int Out)?> siteShape)
    {
        RequireKnownSites(adapter, modelName);
        RequireFit(adapter, modelName, numLayers, hidden, layerExperts, siteShape);
    }

    /// <summary>The site-name half of <see cref="Validate"/> (needs no model state): refuses an adapter with any entry that has no hook, naming the sites.</summary>
    /// <param name="adapter">The adapter to check.</param>
    /// <param name="modelName">Model name for the message.</param>
    /// <param name="modelSitesApplied">True when the host applies the two MODEL-level sites (embedding, LM head, #2334): those entries are then skipped here (the host calls <see cref="LoraModelSites.Require"/>); false keeps them refused by name.</param>
    public static void RequireKnownSites(ILoraAdapter adapter, string modelName, bool modelSitesApplied = false)
    {
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"{modelName} needs an enumerable LoRA adapter so every target can be validated before compute.");
        if (adapter.Rank <= 0) throw new LoraNotSupportedException($"LoRA '{adapter.Name}': rank must be positive.");
        List<string>? bad = null;
        foreach (var (layer, proj, _, _) in entries)
        {
            if (modelSitesApplied && LoraModelSites.IsModelSiteEntry(layer)) continue;   // the host applies the embedding / head sites and admits them through LoraModelSites.Require
            if (Classify(proj) == SiteKind.None) (bad ??= []).Add($"layer {layer} '{proj}'");
        }
        if (bad is not null)
        {
            string sites = string.Join(", ", bad.Take(8)) + (bad.Count > 8 ? $", and {bad.Count - 8} more" : "");
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {modelName} has no apply site for these adapter targets: {sites}. Adaptable: routed experts (mlp.experts.{{j}}.{{gate,up,down}}_proj), "
                + "Gated-DeltaNet in_proj_qkv / in_proj_z / in_proj_a / in_proj_b / out_proj, attention q_proj / k_proj / v_proj / o_proj, and the shared expert "
                + "(mlp.shared_expert.{gate,up,down}_proj), the router (mlp.gate) and the shared-expert gate vector (mlp.shared_expert_gate). The embeddings and the LM head cannot be adapted. "
                + "The adapter is refused rather than half applied.");
        }
    }

    /// <summary>The fit half of <see cref="Validate"/>: layer, layer kind, expert index and factor shapes against the model (assumes <see cref="RequireKnownSites"/> passed).</summary>
    /// <param name="adapter">The adapter to check.</param>
    /// <param name="modelName">Model name for the message.</param>
    /// <param name="numLayers">Layers in the model.</param>
    /// <param name="hidden">Hidden size.</param>
    /// <param name="layerExperts">Per layer: routed expert count and expert intermediate size (experts 0 when the layer has none).</param>
    /// <param name="siteShape">Per (layer, non-expert site name): the base projection's (input, output) dims, or null when that layer has no such projection.</param>
    /// <param name="modelSitesApplied">See <see cref="RequireKnownSites"/>.</param>
    /// <param name="expertWidth">Per layer: the width the routed experts' gate / up read and the down projection writes. Null = <paramref name="hidden"/>; an Edge0 latent-MoE layer runs its experts at the latent width (#2162).</param>
    public static void RequireFit(ILoraAdapter adapter, string modelName, int numLayers, int hidden, Func<int, (int Experts, int Intermediate)> layerExperts,
        Func<int, string, (int In, int Out)?> siteShape, Func<int, int>? expertWidth = null, bool modelSitesApplied = false)
    {
        var entries = adapter.EnumerateWeights()!;
        foreach (var (layer, proj, region, w) in entries)
        {
            if (modelSitesApplied && LoraModelSites.IsModelSiteEntry(layer)) continue;
            string site = $"LoRA '{adapter.Name}' layer {layer} '{proj}'";
            if (region != LoraRegion.Any) throw new LoraNotSupportedException($"{site}: region-scoped entries are not supported by {modelName}.");
            if ((uint)layer >= (uint)numLayers) throw new LoraNotSupportedException($"{site}: the model has {numLayers} layers.");
            int inDim, outDim;
            if (TryParseExpertSite(proj, out int expert, out string kind))
            {
                var (experts, inter) = layerExperts(layer);
                if (experts == 0) throw new LoraNotSupportedException($"{site}: layer {layer} has no routed experts.");
                if (expert >= experts) throw new LoraNotSupportedException($"{site}: expert {expert} is outside the layer's {experts} experts.");
                int width = expertWidth?.Invoke(layer) ?? hidden;
                (inDim, outDim) = kind == "down_proj" ? (inter, width) : (width, inter);
            }
            else
            {
                if (siteShape(layer, proj) is not { } shape)
                {
                    string why = Classify(proj) switch
                    {
                        SiteKind.Gdn => "it is not a Gated-DeltaNet layer",
                        SiteKind.Attention => "it is not a full-attention layer",
                        SiteKind.Router => "it has no routed experts",
                        SiteKind.SharedGateVector => "it has no shared-expert gate vector",
                        _ => "it has no (single) shared expert",
                    };
                    throw new LoraNotSupportedException($"{site}: layer {layer} has no '{proj}' projection ({why}).");
                }
                (inDim, outDim) = shape;
            }
            if (w.InputDim != inDim || w.OutputDim != outDim)
                throw new LoraNotSupportedException($"{site}: factor shape {w.InputDim}x{w.OutputDim} differs from the base projection {inDim}x{outDim} (input x output).");
        }
    }
}
