using System.Globalization;
using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// The runtime-LoRA site contract of OVHcloud Olala (#1984, epic #2143). Every linear projection of the architecture is a site, named after its GGUF tensor
/// (the <c>blk.N.</c> prefix and the <c>.weight</c> suffix removed), so the GGUF adapter mapping (<c>GgufLoraAdapterLoader.MapSiteOlala</c>) is the identity for every dense site; the routed experts are per-expert
/// sites with no GGUF-adapter spelling (the GGUF tensor is the fused 3-D <c>ffn_up_exps</c>) and arrive through PEFT or in-memory adapters. The delta <c>y += (alpha / rank) (x B) A</c> joins the
/// projection's output after the base GEMV and before whatever consumes it (for the sites that feed a non-linearity, before it):
/// <list type="bullet">
/// <item>M layers (Mamba-3 MIMO): <c>ssm_in</c> (the per-head interleaved <c>[z, x, dt, A, trap]</c> projection, output rows in the GGUF order), <c>ssm_in_dyn</c> (<c>B</c>, <c>C</c>, angles), <c>attn_output</c>;</item>
/// <item>V layers (differential TPA): <c>attn_q</c>, <c>attn_wa_k</c>, <c>attn_wa_v</c>, <c>attn_wb_k</c>, <c>attn_wb_v</c>, <c>attn_shift_k</c>, <c>attn_shift_v</c>, <c>attn_lambda</c>, <c>attn_gate</c>, <c>attn_output</c>;</item>
/// <item>every layer's latent MoE: the router <c>ffn_gate_inp</c> (the delta joins the F32 logit BEFORE the sigmoid, the selection bias and the top-k), <c>ffn_latent_down</c>, <c>ffn_latent_up</c>, the shared expert
/// <c>ffn_up_shexp</c> (the delta joins before the ReLU^2) and <c>ffn_down_shexp</c>, and the routed experts <c>ffn_up_exps.{j}</c> (before the ReLU^2) and <c>ffn_down_exps.{j}</c> (the delta of expert j is weighted by
/// its routing weight like the expert output).</item>
/// </list>
/// The factors are in the runtime layout of the base projection (input x output of the GGUF tensor). Norm gains, biases, the MIMO projections, the geodesic scalars, the embedding and the LM head are not
/// linear maps of an activation (or are not in the checkpoint's adapter surface) and are refused by name rather than ignored. A PEFT adapter trained against the HF module layout needs the PEFT-to-GGUF row
/// permutation for <c>ssm_in</c> (HF layout vs the per-head interleave); that mapping lives with the adapter loaders, not here.
/// </summary>
public static class OlalaLoraSites
{
    /// <summary>The M-layer in projection (per-head interleaved z / x / dt / A / trap).</summary>
    public const string SsmIn = "ssm_in";
    /// <summary>The M-layer dynamic projection (B, C, rotary angles).</summary>
    public const string SsmInDyn = "ssm_in_dyn";
    /// <summary>The mixer output projection (both layer kinds).</summary>
    public const string AttnOutput = "attn_output";
    /// <summary>Query projection (V layers).</summary>
    public const string AttnQ = "attn_q";
    /// <summary>TPA A factor of K.</summary>
    public const string AttnWaK = "attn_wa_k";
    /// <summary>TPA A factor of V.</summary>
    public const string AttnWaV = "attn_wa_v";
    /// <summary>TPA B factor of K.</summary>
    public const string AttnWbK = "attn_wb_k";
    /// <summary>TPA B factor of V.</summary>
    public const string AttnWbV = "attn_wb_v";
    /// <summary>Token-shift gate of K.</summary>
    public const string AttnShiftK = "attn_shift_k";
    /// <summary>Token-shift gate of V.</summary>
    public const string AttnShiftV = "attn_shift_v";
    /// <summary>Differential lambda.</summary>
    public const string AttnLambda = "attn_lambda";
    /// <summary>Output gate.</summary>
    public const string AttnGate = "attn_gate";
    /// <summary>The F32 router.</summary>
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

    /// <summary>Which layer kinds a site exists on.</summary>
    public enum SiteKind
    {
        /// <summary>Not an adaptable site.</summary>
        None,
        /// <summary>M (Mamba-3) layers only.</summary>
        Ssm,
        /// <summary>V (differential TPA) layers only.</summary>
        Attention,
        /// <summary>Every layer.</summary>
        Any,
    }

    /// <summary>Classifies a projection name by the layer kind it needs (<see cref="SiteKind.None"/>: not a site).</summary>
    /// <param name="proj">Adapter projection name.</param>
    public static SiteKind Classify(string proj)
    {
        if (TryParseExpertSite(proj, out _, out _)) return SiteKind.Any;
        return proj switch
        {
            SsmIn or SsmInDyn => SiteKind.Ssm,
            AttnQ or AttnWaK or AttnWaV or AttnWbK or AttnWbV or AttnShiftK or AttnShiftV or AttnLambda or AttnGate => SiteKind.Attention,
            AttnOutput or Router or LatentDown or LatentUp or SharedUp or SharedDown => SiteKind.Any,
            _ => SiteKind.None,
        };
    }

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

    /// <summary>The base projection (input, output) of <paramref name="proj"/> on <paramref name="layer"/>, or null when the layer kind or expert index has no such projection.</summary>
    /// <param name="config">Olala model configuration (<see cref="ModelConfig.Olala"/> must be set).</param>
    /// <param name="layer">Layer index.</param>
    /// <param name="proj">Adapter projection name.</param>
    public static (int In, int Out)? SiteShape(ModelConfig config, int layer, string proj)
    {
        var o = config.Olala ?? throw new ArgumentException("An Olala configuration is required.", nameof(config));
        if ((uint)layer >= (uint)config.NumLayers) return null;
        bool ssm = o.IsSsmLayer(layer);
        int h = config.HiddenSize, hd = config.HeadDim, nq = o.NumSignalHeads + o.NumNoiseHeads;
        if (TryParseExpertSite(proj, out int e, out bool up))
            return e >= o.ExpertCount ? null : up ? (o.MoeLatentSize, o.ExpertFfLength) : (o.ExpertFfLength, o.MoeLatentSize);
        switch (proj)
        {
            case SsmIn: return ssm ? (h, o.NumSsmHeads * o.SsmInPerHead) : null;
            case SsmInDyn: return ssm ? (h, 2 * o.MimoRank * o.StateSize + o.NumRopeAngles) : null;
            case AttnOutput: return ssm ? (o.NumSsmHeads * o.MambaHeadDim, h) : (o.NumSignalHeads * hd, h);
            case AttnQ: return ssm ? null : (h, nq * hd);
            case AttnWaK or AttnWaV: return ssm ? null : (h, o.NumNoiseHeads * o.TpaRank);
            case AttnWbK or AttnWbV: return ssm ? null : (h, o.TpaRank * hd);
            case AttnShiftK or AttnShiftV or AttnLambda: return ssm ? null : (h, o.NumNoiseHeads);
            case AttnGate: return ssm ? null : (h, o.NumSignalHeads * hd);
            case Router: return (h, o.ExpertCount);
            case LatentDown: return (h, o.MoeLatentSize);
            case LatentUp: return (o.MoeLatentSize, h);
            case SharedUp: return (h, o.SharedExpertFfLength);
            case SharedDown: return (o.SharedExpertFfLength, h);
            default: return null;
        }
    }

    /// <summary>The per-entry shape check used by <see cref="LoraAdapter.IsCompatible"/> for an Olala base configuration.</summary>
    internal static bool IsCompatibleEntry(int layer, string proj, LoraLayerWeights w, ModelConfig config)
        => SiteShape(config, layer, proj) is { } s && w.InputDim == s.In && w.OutputDim == s.Out;

    /// <summary>
    /// Refuses, before any compute, an adapter with a non-linear target, a site on the wrong layer kind, an out-of-range layer or expert, a region-scoped entry, a
    /// non-positive rank, or factor shapes that differ from the base projection. The message names every offending site (up to eight); the adapter is refused whole, never half applied.
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="modelName">Model name for the message.</param>
    /// <param name="config">Olala model configuration.</param>
    /// <param name="modelSites">What the host applies of the embedding / LM-head sites (#2334); null = neither, and such an entry is refused.</param>
    public static void Validate(ILoraAdapter adapter, string modelName, ModelConfig config, ModelSiteSupport? modelSites = null)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        LoraDora.RequireNoLayerSiteDora(adapter, modelName, modelSites);   // #2171: DoRA is not additive; no Olala host applies the per-output magnitude scale
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"{modelName} needs an enumerable LoRA adapter so every target can be validated before compute.");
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
                $"LoRA '{adapter.Name}': {modelName} has no apply site for these adapter targets: {string.Join(", ", bad.Take(8))}{(bad.Count > 8 ? $", and {bad.Count - 8} more" : "")}. Adaptable: M layers ssm_in / ssm_in_dyn, "
                + "V layers attn_q / attn_wa_k / attn_wa_v / attn_wb_k / attn_wb_v / attn_shift_k / attn_shift_v / attn_lambda / attn_gate, every layer's attn_output, the router ffn_gate_inp, "
                + "ffn_latent_down / ffn_latent_up, the shared expert ffn_up_shexp / ffn_down_shexp and the routed experts ffn_up_exps.{j} / ffn_down_exps.{j}. Norms, biases, the MIMO projections, "
                + "the geodesic scalars, the embedding and the LM head cannot be adapted. The adapter is refused rather than half applied.");
        foreach (var (layer, proj, region, w) in entries)
        {
            if (modelSites is not null && LoraModelSites.IsModelSiteEntry(layer)) continue;
            string site = $"LoRA '{adapter.Name}' layer {layer} '{proj}'";
            if (region != LoraRegion.Any) throw new LoraNotSupportedException($"{site}: region-scoped entries are not supported by {modelName}.");
            if ((uint)layer >= (uint)config.NumLayers) throw new LoraNotSupportedException($"{site}: the model has {config.NumLayers} layers.");
            if (SiteShape(config, layer, proj) is not { } shape)
                throw new LoraNotSupportedException($"{site}: layer {layer} is a {(config.Olala!.IsSsmLayer(layer) ? "Mamba-3 (M)" : "differential-TPA (V)")} layer without a '{proj}' projection"
                                                    + (TryParseExpertSite(proj, out _, out _) ? $", or the expert index is not below {config.Olala!.ExpertCount}." : "."));
            if (w.InputDim != shape.In || w.OutputDim != shape.Out)
                throw new LoraNotSupportedException($"{site}: factor shape {w.InputDim}x{w.OutputDim} differs from the base projection {shape.In}x{shape.Out} (input x output).");
        }
    }
}
