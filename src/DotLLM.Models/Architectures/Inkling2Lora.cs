using System.Globalization;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;

namespace DotLLM.Models.Architectures;

/// <summary>
/// The runtime-LoRA site contract of Inkling 2 (<c>inkling2</c> / <c>inkling2_loop</c>) shared by the CPU and Vulkan models (#2143). Every linear projection of the model is an
/// adaptable site; the delta <c>y += (alpha / rank) (x B) A</c> joins the projection's output exactly where the merged weight <c>W + (alpha / rank) A B</c> would, i.e.
/// BEFORE everything that follows it (the Q/K L2 clip, the short convolutions, the relative-bias clip, the router sigmoid and top-k, SITU). The layer index of an entry is the PHYSICAL layer: a
/// looped core layer's adapter applies on every pass (the weights are shared across passes).
/// <list type="bullet">
/// <item>attention: <c>q_proj</c>, <c>k_proj</c>, <c>v_proj</c>, <c>o_proj</c>, <c>gate_attn</c> (the output gate), <c>attn_sink_proj</c> (the per-head sink logit), <c>rel_proj</c> (the relative-position projection,
/// <c>wr_du</c> in the HF checkpoint) and, on global layers only, <c>k_conv_proj</c> / <c>v_conv_proj</c> (the dynamic short-conv weights);</item>
/// <item>the router <c>mlp.gate</c> (the delta joins the logits before the sigmoid, the selection bias and the top-k);</item>
/// <item>routed experts <c>mlp.experts.{j}.{gate,up,down}_proj</c> (the GGUF bank is fused gate-up: gate rows first, then up rows; a per-expert NVFP4 scale multiplies the BASE matmul only,
/// the delta is added after it and before SITU / before the routing weight, like an unscaled adapter would be on the dequantised weight);</item>
/// <item>the loop controllers of the core layers <c>controllers.{attn,k,v,mlp}.{down,gain,forget}_weight</c> (Q, K, V and FFN controllers), applied on every pass &gt; 0 where they run.</item>
/// </list>
/// Everything else (the depth-mix queries, the norm gains, the conv taps, the Q / relative clips, the relative bias table, the router selection bias, the embeddings and the LM head) is not a
/// linear map of an activation and has no LoRA form: such an entry is refused whole, naming it.
/// </summary>
public static class Inkling2Lora
{
    /// <summary>Adapter site name of the router.</summary>
    public const string Router = "mlp.gate";

    /// <summary>Controller kind names in controller order (Q, K, V, FFN): the HF module names.</summary>
    public static readonly string[] ControllerKinds = ["attn", "k", "v", "mlp"];

    /// <summary>Controller matrix names in storage order.</summary>
    public static readonly string[] ControllerMats = ["down_weight", "gain_weight", "forget_weight"];

    private static readonly string[] s_controllerSites = BuildControllerSites();

    private static string[] BuildControllerSites()
    {
        var all = new string[ControllerKinds.Length * ControllerMats.Length];
        for (int k = 0; k < ControllerKinds.Length; k++)
            for (int m = 0; m < ControllerMats.Length; m++)
                all[k * ControllerMats.Length + m] = $"controllers.{ControllerKinds[k]}.{ControllerMats[m]}";
        return all;
    }

    /// <summary>The adapter site name of controller <paramref name="ctrl"/> (0..3 = Q, K, V, FFN) matrix <paramref name="mat"/> (0 = down, 1 = gain, 2 = forget).</summary>
    public static string ControllerSite(int ctrl, int mat) => s_controllerSites[ctrl * ControllerMats.Length + mat];

    /// <summary>Which part of a layer a site belongs to.</summary>
    public enum SiteKind
    {
        /// <summary>Not an adaptable site.</summary>
        None,
        /// <summary>An attention projection present on every layer.</summary>
        Attention,
        /// <summary>A dynamic short-conv projection (global layers only).</summary>
        GlobalConvProj,
        /// <summary>The router.</summary>
        Router,
        /// <summary>A routed expert projection.</summary>
        Expert,
        /// <summary>A loop-controller matrix (core layers only).</summary>
        Controller,
    }

    /// <summary>Classifies an adapter projection name (stateless: no model needed).</summary>
    /// <param name="proj">Projection name of an adapter entry.</param>
    public static SiteKind Classify(string proj)
    {
        if (TryParseExpertSite(proj, out _, out _)) return SiteKind.Expert;
        if (TryParseControllerSite(proj, out _, out _)) return SiteKind.Controller;
        return proj switch
        {
            "q_proj" or "k_proj" or "v_proj" or "o_proj" or "gate_attn" or "attn_sink_proj" or "rel_proj" => SiteKind.Attention,
            "k_conv_proj" or "v_conv_proj" => SiteKind.GlobalConvProj,
            Router => SiteKind.Router,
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

    /// <summary>Parses <c>controllers.{attn|k|v|mlp}.{down|gain|forget}_weight</c> into the controller (0..3) and matrix (0 = down, 1 = gain, 2 = forget).</summary>
    /// <param name="proj">Projection name of an adapter entry.</param>
    /// <param name="ctrl">Controller index in Q, K, V, FFN order.</param>
    /// <param name="mat">Matrix index.</param>
    public static bool TryParseControllerSite(string proj, out int ctrl, out int mat)
    {
        ctrl = mat = -1;
        if (proj.Split('.') is not ["controllers", var kind, var m]) return false;
        ctrl = Array.IndexOf(ControllerKinds, kind);
        mat = Array.IndexOf(ControllerMats, m);
        return ctrl >= 0 && mat >= 0;
    }

    /// <summary>Per-expert site name tables (so the forward hot path builds no strings): index <c>[expert]</c>.</summary>
    /// <param name="experts">Routed expert count.</param>
    public static (string[] Gate, string[] Up, string[] Down) ExpertSiteNames(int experts)
    {
        var g = new string[experts]; var u = new string[experts]; var d = new string[experts];
        for (int e = 0; e < experts; e++)
        {
            string p = $"mlp.experts.{e.ToString(CultureInfo.InvariantCulture)}.";
            g[e] = p + "gate_proj"; u[e] = p + "up_proj"; d[e] = p + "down_proj";
        }
        return (g, u, d);
    }

    /// <summary>The base projection's (input, output) dims of <paramref name="proj"/> on physical layer <paramref name="layer"/>, or null when that layer has no such projection.</summary>
    /// <param name="config">The model configuration (<see cref="ModelConfig.Inkling2"/> must be set).</param>
    /// <param name="layer">Physical layer.</param>
    /// <param name="proj">Adapter projection name.</param>
    public static (int In, int Out)? SiteShape(ModelConfig config, int layer, string proj)
    {
        var c = config.Inkling2!;
        int H = config.HiddenSize, nh = config.NumAttentionHeads, nkv = config.NumKvHeads, hd = config.HeadDim;
        bool local = c.IsLocalLayer[layer];
        if (TryParseExpertSite(proj, out int expert, out string kind))
        {
            if (expert >= c.ExpertCount) return null;
            return kind == "down_proj" ? (c.ExpertFfLength, H) : (H, c.ExpertFfLength);
        }
        if (TryParseControllerSite(proj, out _, out int mat))
        {
            if (c.LoopPasses <= 1 || layer < c.LoopStart || layer >= c.LoopEnd) return null;
            return mat == 0 ? (2 * H, c.LoopGateRank) : (c.LoopGateRank, H);
        }
        return proj switch
        {
            "q_proj" => (H, nh * hd),
            "k_proj" or "v_proj" => (H, nkv * hd),
            "o_proj" => (nh * hd, H),
            "gate_attn" => (H, nh * hd),
            "attn_sink_proj" => (H, nh),
            "rel_proj" => (H, c.RelativeLength * nh),
            "k_conv_proj" or "v_conv_proj" => local ? null : (H, c.ConvKernel * nkv),
            Router => (H, c.ExpertCount),
            _ => null,
        };
    }

    /// <summary>
    /// The refusal of the recurrent-snapshot verify forward (<c>ForwardWithRecurrentSnapshots</c>, used by the DSpark / MTP decoder) on a sequence that ran with a LoRA adapter:
    /// that forward has no adapter parameter, so it would verify drafts against the base model (#2143).
    /// </summary>
    public static LoraNotSupportedException SnapshotVerifyUnderAdapter(string modelName)
        => new($"{modelName}: the recurrent-snapshot verify forward (ForwardWithRecurrentSnapshots) carries no LoRA adapter, but this sequence ran with one; " +
               "verifying drafts there would check them against the base model. Speculative decoding under a LoRA adapter is not supported on Inkling 2: decode without speculation.");

    /// <summary>
    /// Refuses, before any compute or state change, an adapter with an entry that has no hook (a non-linear tensor), is on a layer that lacks the projection (a conv projection on a local layer,
    /// a controller outside the loop core, an expert index out of range), is region-scoped, or whose factor shapes differ from the base projection. A half-applicable adapter is never run: the
    /// message names every offending site (up to eight).
    /// </summary>
    /// <param name="adapter">The adapter to check.</param>
    /// <param name="config">The model configuration.</param>
    /// <param name="modelName">Model class name for the message.</param>
    /// <param name="modelSites">What the host applies of the embedding / LM-head sites (#2334); null = neither, and such an entry is refused.</param>
    /// <param name="appliesDora">The host applies DoRA at every layer site (#2516): the layer-site DoRA refusal is skipped and the host's own admission checks the base weights.</param>
    public static void Validate(ILoraAdapter adapter, ModelConfig config, string modelName, ModelSiteSupport? modelSites = null, bool appliesDora = false)
    {
        if (!appliesDora) LoraDora.RequireNoLayerSiteDora(adapter, modelName, modelSites);   // first: DoRA is not additive, and nothing below (Config included) may run for one
        var entries = LoraAdmission.RequireEnumerable(adapter, modelName);   // whole adapter or a typed refusal (#2401)
        if (adapter.Rank <= 0) throw new LoraNotSupportedException($"LoRA '{adapter.Name}': rank must be positive.");
        if (modelSites is { } ms) LoraModelSites.Require(adapter, modelName, config.VocabSize, config.HiddenSize, ms);
        List<string>? bad = null;
        foreach (var (layer, proj, _, _) in entries)
        {
            if (modelSites is not null && LoraModelSites.IsModelSiteEntry(layer)) continue;   // embedding / LM head (#2334): admitted by LoraModelSites.Require above
            if (Classify(proj) == SiteKind.None) (bad ??= []).Add($"layer {layer} '{proj}'");
        }
        if (bad is not null)
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {modelName} has no apply site for these adapter targets: {Join(bad)}. Adaptable: q_proj / k_proj / v_proj / o_proj / gate_attn / attn_sink_proj / rel_proj, "
                + "k_conv_proj / v_conv_proj (global layers), the router mlp.gate, the routed experts mlp.experts.{j}.{gate,up,down}_proj and the loop controllers controllers.{attn,k,v,mlp}.{down,gain,forget}_weight. "
                + "The depth-mix queries, norm gains, conv taps, clips, relative bias, the embeddings and the LM head are not linear maps and cannot be adapted. The adapter is refused rather than half applied.");

        int numLayers = config.NumLayers;
        foreach (var (layer, proj, region, w) in entries)
        {
            if (modelSites is not null && LoraModelSites.IsModelSiteEntry(layer)) continue;
            string site = $"LoRA '{adapter.Name}' layer {layer} '{proj}'";
            if (region != LoraRegion.Any) throw new LoraNotSupportedException($"{site}: region-scoped entries are not supported by {modelName}.");
            if ((uint)layer >= (uint)numLayers) throw new LoraNotSupportedException($"{site}: the model has {numLayers} layers.");
            if (SiteShape(config, layer, proj) is not { } shape)
            {
                string why = Classify(proj) switch
                {
                    SiteKind.GlobalConvProj => "it is a local (sliding-window) layer, which has no dynamic conv projection",
                    SiteKind.Controller => "it is outside the looped core (or the model has no loop)",
                    SiteKind.Expert => $"the expert index is outside the layer's {config.Inkling2!.ExpertCount} experts",
                    _ => "it has no such projection",
                };
                throw new LoraNotSupportedException($"{site}: layer {layer} has no '{proj}' projection ({why}).");
            }
            if (w.InputDim != shape.In || w.OutputDim != shape.Out)
                throw new LoraNotSupportedException($"{site}: factor shape {w.InputDim}x{w.OutputDim} differs from the base projection {shape.In}x{shape.Out} (input x output).");
        }
    }

    private static string Join(List<string> bad) => string.Join(", ", bad.Take(8)) + (bad.Count > 8 ? $", and {bad.Count - 8} more" : "");
}
