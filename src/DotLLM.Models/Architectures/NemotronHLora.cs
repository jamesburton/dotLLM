using System.Globalization;
using DotLLM.Core.Lora;

namespace DotLLM.Models.Architectures;

/// <summary>
/// The runtime-LoRA site contract of Nemotron-H and Nemotron-H MoE (#2143). Every linear projection is a site; the delta <c>y += (alpha / rank) (x B) A</c> joins the projection's output after the
/// base GEMM AND after any per-tensor output scale (<c>ssm_in.scale</c>, <c>ssm_out.scale</c>), i.e. where the merged weight <c>W + (alpha / rank) A B</c> acts on the unscaled product divided by that scale.
/// <list type="bullet">
/// <item>Mamba2 layers: <c>in_proj</c> (the fused z/x/B/C/dt projection), <c>out_proj</c>;</item>
/// <item>attention layers: <c>q_proj</c>, <c>k_proj</c>, <c>v_proj</c>, <c>o_proj</c>;</item>
/// <item>dense FFN layers (ungated relu-squared): <c>up_proj</c>, <c>down_proj</c>;</item>
/// <item>MoE layers: the router <c>mlp.gate</c> (delta joins the logits before the sigmoid, selection bias and top-k), routed experts <c>mlp.experts.{j}.{up,down}_proj</c> (the delta of up joins before relu-squared),
/// the shared expert <c>mlp.shared_expert.{up,down}_proj</c>, and the LatentMoE projections <c>mlp.latent_down</c> / <c>mlp.latent_up</c> when the layer has a latent.</item>
/// </list>
/// The names follow the HF checkpoint (<c>backbone.layers.N.mixer.*</c>). Norms, the conv1d, A / D / dt-bias and the embeddings are not linear maps of an activation and are refused by name.
/// </summary>
public static class NemotronHLora
{
    /// <summary>Which layer kind a site lives on.</summary>
    public enum SiteKind
    {
        /// <summary>Not an adaptable site.</summary>
        None,
        /// <summary>A Mamba2 layer projection.</summary>
        Ssm,
        /// <summary>An attention layer projection.</summary>
        Attention,
        /// <summary>A dense FFN layer projection.</summary>
        Ffn,
        /// <summary>A MoE layer projection (router, expert, shared expert, latent).</summary>
        Moe,
    }

    /// <summary>The router site.</summary>
    public const string Router = "mlp.gate";
    /// <summary>LatentMoE down projection site.</summary>
    public const string LatentDown = "mlp.latent_down";
    /// <summary>LatentMoE up projection site.</summary>
    public const string LatentUp = "mlp.latent_up";
    /// <summary>Shared expert up site.</summary>
    public const string SharedUp = "mlp.shared_expert.up_proj";
    /// <summary>Shared expert down site.</summary>
    public const string SharedDown = "mlp.shared_expert.down_proj";

    /// <summary>Classifies a projection name by the layer kind it needs.</summary>
    /// <param name="proj">Adapter projection name.</param>
    public static SiteKind Classify(string proj)
    {
        if (TryParseExpertSite(proj, out _, out _)) return SiteKind.Moe;
        return proj switch
        {
            "in_proj" or "out_proj" => SiteKind.Ssm,
            "q_proj" or "k_proj" or "v_proj" or "o_proj" => SiteKind.Attention,
            "up_proj" or "down_proj" => SiteKind.Ffn,
            Router or LatentDown or LatentUp or SharedUp or SharedDown => SiteKind.Moe,
            _ => SiteKind.None,
        };
    }

    /// <summary>Test seam: a deliberately missing ownership guard (mutants of the #2157 review's HIGH 1).</summary>
    internal enum OwnerMutant
    {
        /// <summary>Both guards.</summary>
        None,
        /// <summary>The KV cache is never bound or checked.</summary>
        SkipKv,
        /// <summary>The recurrent (SSM + conv) state is never bound or checked.</summary>
        SkipState,
    }

    private const string StateWhat = "Nemotron-H SSM / conv state";

    /// <summary>
    /// Refuses (without binding) a forward that would continue a KV cache or a recurrent state another adapter (or the base model) wrote: the conv history and the SSM
    /// state are functions of the adapted in_proj / out_proj, the cached K/V of the adapted q/k/v. Used to admit a whole batch before any request runs.
    /// </summary>
    /// <param name="kvCache">The request's KV cache, or null.</param>
    /// <param name="kvOwner">Reads a KV cache's owner (hosts whose cache tracks it itself), or null for <see cref="LoraOwnership"/>.</param>
    /// <param name="state">The recurrent state the forward will advance.</param>
    /// <param name="adapter">The adapter that will be APPLIED (null for none or a zero-scale adapter).</param>
    /// <param name="continuing">Position 0 of the forward is greater than 0.</param>
    /// <param name="mutant">Test seam.</param>
    internal static void CheckOwners(KvOwnerView? kvCache, Func<object, (bool Bound, object? Owner)>? kvOwner, object state, ILoraAdapter? adapter, bool continuing,
        OwnerMutant mutant = OwnerMutant.None)
    {
        if (!continuing) return;
        if (kvCache is { } kv && mutant != OwnerMutant.SkipKv && kv.CurrentLength > 0)
        {
            var (bound, owner) = (kvOwner ?? LoraOwnership.Get)(kv.Holder);
            if (bound && !ReferenceEquals(owner, adapter)) throw Conflict("KV cache", owner, adapter);
        }
        if (mutant != OwnerMutant.SkipState)
        {
            var (bound, owner) = LoraOwnership.Get(state);
            if (bound && !ReferenceEquals(owner, adapter)) throw Conflict(StateWhat, owner, adapter);
        }
    }

    /// <summary>
    /// Binds the recurrent state (and, through <see cref="LoraOwnership"/>, a KV cache that does not track its owner itself) to the adapter of the forward about to run.
    /// Throws <see cref="LoraStateConflictException"/> for a foreign continuation; returns true when the state held another owner's stale history and must be reset
    /// (a forward at position 0). Call <see cref="CheckOwners"/> first when the KV cache tracks its own owner.
    /// </summary>
    internal static bool BindOwners(KvOwnerView? kvCache, object state, ILoraAdapter? adapter, bool continuing, OwnerMutant mutant = OwnerMutant.None)
    {
        CheckOwners(kvCache, null, state, adapter, continuing, mutant);
        if (kvCache is { } kv && mutant != OwnerMutant.SkipKv) LoraOwnership.Bind(kv.Holder, adapter, continuing, kv.CurrentLength > 0, "KV cache");
        if (mutant == OwnerMutant.SkipState) return false;
        bool stale = LoraOwnership.Bind(state, adapter, continuing, hasHistory: true, StateWhat);
        return stale;
    }

    /// <summary>Rebinds a state that was just reset (its owner cleared) to <paramref name="adapter"/>.</summary>
    internal static void RebindState(object state, ILoraAdapter? adapter) => LoraOwnership.Bind(state, adapter, continuing: false, hasHistory: false, StateWhat);

    /// <summary>The adapter a forward APPLIES: null for none and for a zero-scale adapter (which runs the base forward, so its state is the base model's).</summary>
    internal static ILoraAdapter? Applied(ILoraAdapter? adapter) => adapter is not null && !LoraScale.IsZero(adapter) ? adapter : null;

    /// <summary>A KV cache as the ownership guard sees it: the instance and its current length.</summary>
    internal readonly record struct KvOwnerView(object Holder, int CurrentLength);

    private static LoraStateConflictException Conflict(string what, object? owner, ILoraAdapter? adapter) => new(
        $"The {what} belongs to {(owner is null ? "the base model" : "another LoRA adapter")} and cannot be continued under {(adapter is null ? "the base model" : "this LoRA adapter")}: "
        + "Nemotron-H sequence state is never shared across adapters. Start a new sequence (position 0) or use a fresh state (#2143).");

    /// <summary>Parses <c>mlp.experts.{j}.{up|down}_proj</c>.</summary>
    public static bool TryParseExpertSite(string proj, out int expert, out string kind)
    {
        expert = -1; kind = "";
        if (proj.Split('.') is not ["mlp", "experts", var idx, var k and ("up_proj" or "down_proj")]) return false;
        if (!int.TryParse(idx, NumberStyles.None, CultureInfo.InvariantCulture, out expert) || expert.ToString(CultureInfo.InvariantCulture) != idx) return false;
        kind = k;
        return true;
    }

    /// <summary>Per-expert site name tables, so the forward hot path builds no strings.</summary>
    public static (string[] Up, string[] Down) ExpertSiteNames(int experts)
    {
        var up = new string[experts]; var down = new string[experts];
        for (int e = 0; e < experts; e++)
        {
            string p = $"mlp.experts.{e.ToString(CultureInfo.InvariantCulture)}.";
            up[e] = p + "up_proj"; down[e] = p + "down_proj";
        }
        return (up, down);
    }

    /// <summary>
    /// Refuses, before any compute, an adapter with a non-linear target, a site on the wrong layer kind, an out-of-range layer or expert, a region-scoped entry, or factor shapes that differ from the base
    /// projection. The message names every offending site (up to eight).
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="modelName">Model name for the message.</param>
    /// <param name="numLayers">Layers in the model.</param>
    /// <param name="siteShape">Base projection (input, output) for (layer, site), or null when the layer has no such projection.</param>
    /// <param name="modelSites">What the host applies of the embedding / LM-head sites (#2334); null = neither, and such an entry is refused.</param>
    /// <param name="vocab">Vocabulary size (read when <paramref name="modelSites"/> is set).</param>
    /// <param name="hidden">Hidden size (read when <paramref name="modelSites"/> is set).</param>
    /// <param name="appliesDora">The host applies DoRA at every site (#2375): the DoRA refusal is skipped and the host's own admission checks the base weights.</param>
    public static void Validate(ILoraAdapter adapter, string modelName, int numLayers, Func<int, string, (int In, int Out)?> siteShape, ModelSiteSupport? modelSites = null, int vocab = 0, int hidden = 0, bool appliesDora = false)
    {
        if (!appliesDora) LoraDora.RequireNoLayerSiteDora(adapter, modelName, modelSites);   // #2171: DoRA is not additive; only the CPU host applies the magnitude (#2375), the GPU hosts still refuse a layer-site one
        var entries = LoraAdmission.RequireEnumerable(adapter, modelName);   // whole adapter or a typed refusal (#2401)
        if (adapter.Rank <= 0) throw new LoraNotSupportedException($"LoRA '{adapter.Name}': rank must be positive.");
        if (modelSites is { } ms) LoraModelSites.Require(adapter, modelName, vocab, hidden, ms);
        List<string>? bad = null;
        foreach (var (layer, proj, _, _) in entries)
        {
            if (modelSites is not null && LoraModelSites.IsModelSiteEntry(layer)) continue;   // embedding / LM head: admitted by LoraModelSites.Require above
            if (Classify(proj) == SiteKind.None) (bad ??= []).Add($"layer {layer} '{proj}'");
        }
        if (bad is not null)
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {modelName} has no apply site for these adapter targets: {string.Join(", ", bad.Take(8))}{(bad.Count > 8 ? $", and {bad.Count - 8} more" : "")}. Adaptable: Mamba2 in_proj / out_proj, "
                + "attention q_proj / k_proj / v_proj / o_proj, dense FFN up_proj / down_proj, and on MoE layers the router mlp.gate, routed experts mlp.experts.{j}.{up,down}_proj, the shared expert "
                + "mlp.shared_expert.{up,down}_proj and the latent projections mlp.latent_{down,up}. Norms, the conv1d, A / D / dt_bias and the embeddings cannot be adapted. The adapter is refused rather than half applied.");
        foreach (var (layer, proj, region, w) in entries)
        {
            if (modelSites is not null && LoraModelSites.IsModelSiteEntry(layer)) continue;
            string site = $"LoRA '{adapter.Name}' layer {layer} '{proj}'";
            if (region != LoraRegion.Any) throw new LoraNotSupportedException($"{site}: region-scoped entries are not supported by {modelName}.");
            if ((uint)layer >= (uint)numLayers) throw new LoraNotSupportedException($"{site}: the model has {numLayers} layers.");
            if (siteShape(layer, proj) is not { } shape)
                throw new LoraNotSupportedException($"{site}: layer {layer} is not a layer with a '{proj}' projection (it needs a {Classify(proj)} layer{(proj.StartsWith("mlp.experts.", StringComparison.Ordinal) ? " with that expert" : proj.StartsWith("mlp.latent", StringComparison.Ordinal) ? " with a latent" : "")}).");
            if (w.InputDim != shape.In || w.OutputDim != shape.Out)
                throw new LoraNotSupportedException($"{site}: factor shape {w.InputDim}x{w.OutputDim} differs from the base projection {shape.In}x{shape.Out} (input x output).");
        }
    }
}
