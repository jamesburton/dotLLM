using System.Globalization;
using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// The runtime-LoRA site contract of Mistral 5 Nano (<c>nemochonk</c>, #2477, epic #2464 phase 5). Every linear projection is a site, named after its GGUF tensor (the
/// <c>blk.N.</c> prefix and the <c>.weight</c> suffix removed), so the GGUF adapter mapping is the identity; the routed experts are per-expert sites
/// (<c>ffn_up_exps.{j}</c> / <c>ffn_down_exps.{j}</c>; the GGUF tensor is the fused 3-D bank). llama.cpp's <c>nemochonk.cpp</c> routes every one of these projections through
/// <c>build_lora_mm</c> / the MoE id path, which is the reference for where each delta joins. The delta <c>y += (alpha / rank) (x A^T) B^T</c> joins the projection's output
/// after the base GEMM and before whatever consumes it:
/// <list type="bullet">
/// <item>SSM (gated delta product) layers: <c>attn_q</c>, <c>attn_k</c>, <c>attn_v</c> (before the causal conv), <c>ssm_beta</c> (before the sigmoid), <c>ssm_alpha</c>
/// (before the softplus), <c>attn_gate</c> (before the SiLU), <c>attn_output</c>. The k / v / beta output rows are in the GGUF order: the converter reorders them update-major
/// (<c>_reorder_updates</c>), so a PEFT adapter trained on the checkpoint needs the same row permutation of its B factor (done by the PEFT loader, not here);</item>
/// <item>attention (MQA) layers: <c>attn_q</c>, <c>attn_k</c>, <c>attn_v</c>, <c>attn_output</c>, and the lightning indexer <c>indexer.attn_q_b</c> (after the indexer's
/// LayerNorm of the input), <c>indexer.attn_k</c> (before its LayerNorm), <c>indexer.proj</c> (before the 1/sqrt scale);</item>
/// <item>dense-FFN layers: <c>ffn_up</c> (before the clamped ReLU^2), <c>ffn_down</c>;</item>
/// <item>MoE layers: the router <c>ffn_gate_inp</c> (the delta joins the logit BEFORE the sigmoid, the score bias and the top-k), <c>ffn_latent_down</c>,
/// <c>ffn_latent_up</c> (after the routed RMSNorm), the shared expert <c>ffn_up_shexp</c> (before the clamped ReLU^2) / <c>ffn_down_shexp</c>, and the routed experts
/// <c>ffn_up_exps.{j}</c> (before the clamped ReLU^2) / <c>ffn_down_exps.{j}</c> (weighted by the routing weight like the expert output).</item>
/// </list>
/// The embedding and the LM head are the model-level sites of #2173 / #2334. Norm gains and biases, the hyper-connection read / write / mix vectors (sigmoid-folded
/// constants of the converter, not a linear map of an activation), the conv kernel, the SSM decay scalars and the unloaded nextn block cannot be adapted and are refused by
/// name, never ignored.
/// </summary>
public static class NemoChonkLoraSites
{
    /// <summary>Query projection (both layer kinds).</summary>
    public const string AttnQ = "attn_q";
    /// <summary>Key projection (both layer kinds).</summary>
    public const string AttnK = "attn_k";
    /// <summary>Value projection (both layer kinds).</summary>
    public const string AttnV = "attn_v";
    /// <summary>Mixer output projection (both layer kinds).</summary>
    public const string AttnOutput = "attn_output";
    /// <summary>SSM output gate (SiLU).</summary>
    public const string AttnGate = "attn_gate";
    /// <summary>SSM decay input (softplus).</summary>
    public const string SsmAlpha = "ssm_alpha";
    /// <summary>SSM per-update beta (sigmoid).</summary>
    public const string SsmBeta = "ssm_beta";
    /// <summary>Indexer query projection.</summary>
    public const string IndexerQ = "indexer.attn_q_b";
    /// <summary>Indexer key projection.</summary>
    public const string IndexerK = "indexer.attn_k";
    /// <summary>Indexer head-weight projection.</summary>
    public const string IndexerProj = "indexer.proj";
    /// <summary>Dense FFN up.</summary>
    public const string FfnUp = "ffn_up";
    /// <summary>Dense FFN down.</summary>
    public const string FfnDown = "ffn_down";
    /// <summary>The router.</summary>
    public const string Router = "ffn_gate_inp";
    /// <summary>Latent down projection.</summary>
    public const string LatentDown = "ffn_latent_down";
    /// <summary>Latent up projection.</summary>
    public const string LatentUp = "ffn_latent_up";
    /// <summary>Shared expert up.</summary>
    public const string SharedUp = "ffn_up_shexp";
    /// <summary>Shared expert down.</summary>
    public const string SharedDown = "ffn_down_shexp";
    /// <summary>Prefix of a routed expert up site, followed by the expert index.</summary>
    public const string ExpertUpPrefix = "ffn_up_exps.";
    /// <summary>Prefix of a routed expert down site, followed by the expert index.</summary>
    public const string ExpertDownPrefix = "ffn_down_exps.";

    /// <summary>Every dense (non-expert) site name, in a stable order.</summary>
    public static IReadOnlyList<string> DenseSites { get; } =
        [AttnQ, AttnK, AttnV, AttnOutput, AttnGate, SsmAlpha, SsmBeta, IndexerQ, IndexerK, IndexerProj, FfnUp, FfnDown, Router, LatentDown, LatentUp, SharedUp, SharedDown];

    /// <summary>Parses <c>ffn_up_exps.{j}</c> / <c>ffn_down_exps.{j}</c> (canonical decimal index, no sign or padding).</summary>
    /// <param name="proj">Adapter projection name.</param>
    /// <param name="expert">The expert index.</param>
    /// <param name="up">True for the up projection, false for the down projection.</param>
    public static bool TryParseExpertSite(string proj, out int expert, out bool up)
    {
        expert = -1; up = false;
        string? idx = null;
        if (proj.StartsWith(ExpertUpPrefix, StringComparison.Ordinal)) { idx = proj[ExpertUpPrefix.Length..]; up = true; }
        else if (proj.StartsWith(ExpertDownPrefix, StringComparison.Ordinal)) idx = proj[ExpertDownPrefix.Length..];
        if (idx is null || !int.TryParse(idx, NumberStyles.None, CultureInfo.InvariantCulture, out expert)) return false;
        return expert.ToString(CultureInfo.InvariantCulture) == idx;
    }

    /// <summary>True when <paramref name="proj"/> names a site of this contract on some layer kind.</summary>
    /// <param name="proj">Adapter projection name.</param>
    public static bool IsSite(string proj) => TryParseExpertSite(proj, out _, out _) || DenseSites.Contains(proj);

    /// <summary>Per-expert site name tables, so a forward builds no strings.</summary>
    /// <param name="experts">Experts per layer.</param>
    public static (string[] Up, string[] Down) ExpertSiteNames(int experts)
    {
        var up = new string[experts]; var down = new string[experts];
        for (int e = 0; e < experts; e++)
        {
            string i = e.ToString(CultureInfo.InvariantCulture);
            up[e] = ExpertUpPrefix + i; down[e] = ExpertDownPrefix + i;
        }
        return (up, down);
    }

    /// <summary>The base projection (input, output) of <paramref name="proj"/> on <paramref name="layer"/>, or null when that layer has no such projection.</summary>
    /// <param name="config">nemochonk model configuration (<see cref="ModelConfig.NemoChonk"/> must be set).</param>
    /// <param name="layer">Trunk layer index.</param>
    /// <param name="proj">Adapter projection name.</param>
    public static (int In, int Out)? SiteShape(ModelConfig config, int layer, string proj)
    {
        var n = config.NemoChonk ?? throw new ArgumentException("A nemochonk configuration is required.", nameof(config));
        if ((uint)layer >= (uint)n.TrunkLayers) return null;
        bool ssm = n.IsSsm(layer);
        int h = config.HiddenSize, ff = n.FfnLength[layer], eff = n.ExpertFfLength[layer], lat = n.MoeLatentSize;
        bool dense = ff > 0, moe = eff > 0;
        int hs = n.SsmHeads, d = n.SsmStateSize, v = n.SsmValueHeadDim, r = NemoChonkConfig.HouseholderCount;
        int nh = config.NumAttentionHeads, hd = config.HeadDim, ih = n.IndexerHeads, id = n.IndexerHeadDim;
        if (TryParseExpertSite(proj, out int e, out bool up))
            return !moe || e >= n.ExpertCount ? null : up ? (lat, eff) : (eff, lat);
        return proj switch
        {
            AttnQ => ssm ? (h, hs * d) : (h, nh * hd),
            AttnK => ssm ? (h, r * hs * d) : (h, hd),
            AttnV => ssm ? (h, r * hs * v) : (h, hd),
            AttnOutput => ssm ? (hs * v, h) : (nh * hd, h),
            AttnGate => ssm ? (h, hs * v) : null,
            SsmAlpha => ssm ? (h, hs) : null,
            SsmBeta => ssm ? (h, r * hs) : null,
            IndexerQ => ssm ? null : (h, ih * id),
            IndexerK => ssm ? null : (h, id),
            IndexerProj => ssm ? null : (h, ih),
            FfnUp => dense ? (h, ff) : null,
            FfnDown => dense ? (ff, h) : null,
            Router => moe ? (h, n.ExpertCount) : null,
            LatentDown => moe ? (h, lat) : null,
            LatentUp => moe ? (lat, h) : null,
            SharedUp => moe ? (h, eff) : null,
            SharedDown => moe ? (eff, h) : null,
            _ => null,
        };
    }

    /// <summary>The per-entry shape check used by <see cref="LoraAdapter.IsCompatible"/> for a nemochonk base configuration.</summary>
    internal static bool IsCompatibleEntry(int layer, string proj, LoraLayerWeights w, ModelConfig config)
        => SiteShape(config, layer, proj) is { } s && w.InputDim == s.In && w.OutputDim == s.Out;

    /// <summary>
    /// Refuses, before any compute, an adapter with a non-linear target, a site on a layer without that projection, an out-of-range layer or expert, a region-scoped
    /// entry, a non-positive rank, or factor shapes that differ from the base projection. The message names every offending site (up to eight); the adapter is refused
    /// whole, never half applied. DoRA magnitudes are admitted here (the CPU host applies them through its DoRA store, #2375); the caller builds <c>g</c> after this.
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="modelName">Model name for the message.</param>
    /// <param name="config">nemochonk model configuration.</param>
    /// <param name="modelSites">What the host applies of the embedding / LM-head sites (#2334).</param>
    public static void Validate(ILoraAdapter adapter, string modelName, ModelConfig config, ModelSiteSupport modelSites)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        var entries = LoraAdmission.RequireEnumerable(adapter, modelName);   // whole adapter or a typed refusal (#2401)
        if (adapter.Rank <= 0) throw new LoraNotSupportedException($"LoRA '{adapter.Name}': rank must be positive.");
        LoraModelSites.Require(adapter, modelName, config.VocabSize, config.HiddenSize, modelSites);
        List<string>? bad = null;
        foreach (var (layer, proj, _, _) in entries)
        {
            if (LoraModelSites.IsModelSiteEntry(layer)) continue;   // embedding / LM head: admitted by LoraModelSites.Require above
            if (!IsSite(proj)) (bad ??= []).Add($"layer {layer} '{proj}'");
        }
        if (bad is not null)
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {modelName} has no apply site for these adapter targets: {string.Join(", ", bad.Take(8))}{(bad.Count > 8 ? $", and {bad.Count - 8} more" : "")}. Adaptable: "
                + "attn_q / attn_k / attn_v / attn_output on every layer, attn_gate / ssm_alpha / ssm_beta on SSM layers, indexer.attn_q_b / indexer.attn_k / indexer.proj on attention layers, "
                + "ffn_up / ffn_down on dense-FFN layers, ffn_gate_inp / ffn_latent_down / ffn_latent_up / ffn_up_shexp / ffn_down_shexp and the routed experts ffn_up_exps.{j} / ffn_down_exps.{j} "
                + "on MoE layers, plus the embedding and the LM head. Norms, biases, the hyper-connection read / write / mix vectors, the conv kernel and the SSM decay scalars cannot be adapted. "
                + "The adapter is refused rather than half applied.");
        var n = config.NemoChonk!;
        foreach (var (layer, proj, region, w) in entries)
        {
            if (LoraModelSites.IsModelSiteEntry(layer)) continue;
            string site = $"LoRA '{adapter.Name}' layer {layer} '{proj}'";
            if (region != LoraRegion.Any) throw new LoraNotSupportedException($"{site}: region-scoped entries are not supported by {modelName}.");
            if ((uint)layer >= (uint)n.TrunkLayers)
                throw new LoraNotSupportedException($"{site}: the model has {n.TrunkLayers} trunk layers{(layer < n.TotalLayers ? " (the nextn / MTP block is not loaded)" : "")}.");
            if (SiteShape(config, layer, proj) is not { } shape)
            {
                string kind = n.IsSsm(layer) ? "an SSM" : "an attention";
                string ffn = n.ExpertFfLength[layer] > 0 ? "MoE" : n.FfnLength[layer] > 0 ? "dense-FFN" : "FFN-less";
                throw new LoraNotSupportedException($"{site}: layer {layer} is {kind}, {ffn} layer without a '{proj}' projection"
                                                    + (TryParseExpertSite(proj, out _, out _) ? $", or the expert index is not below {n.ExpertCount}." : "."));
            }
            if (w.InputDim != shape.In || w.OutputDim != shape.Out)
                throw new LoraNotSupportedException($"{site}: factor shape {w.InputDim}x{w.OutputDim} differs from the base projection {shape.In}x{shape.Out} (input x output).");
        }
    }
}
