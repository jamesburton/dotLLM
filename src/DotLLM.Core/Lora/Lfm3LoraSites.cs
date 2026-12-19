using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// The runtime-LoRA site contract of Liquid LFM3 (#2199, epic #2143), shared by every device so the CPU, Vulkan and CUDA hosts hook the SAME sites and refuse the SAME adapters.
/// The delta is added to the output of the base projection (after its GEMM, never merged), at:
/// <list type="bullet">
/// <item>gated short-conv layers: <c>in_proj</c> (the fused B/C/X output, before the gate and the depthwise conv; <c>H -> 3H</c>) and <c>out_proj</c> (takes the gated conv output; <c>H -> H</c>);</item>
/// <item>attention layers (sliding and global alike): <c>q_proj</c> / <c>k_proj</c> / <c>v_proj</c> (before QK-norm and RoPE), the per-head gate <c>attn_gate</c> (<c>H -> n_heads</c>; the delta joins the gate logits
/// before the sigmoid) and <c>o_proj</c> (takes the sigmoid-gated attention output);</item>
/// <item>every layer's dense SwiGLU FFN: <c>gate_proj</c> / <c>up_proj</c> (before SwiGLU) and <c>down_proj</c> (takes the SwiGLU output).</item>
/// </list>
/// The sandwich norms (<c>post_operator_norm</c>, <c>post_ffn_norm</c>), the QK norms, the conv kernel, the embeddings and the tied LM head have no site; an entry for any of them, for a site on the wrong
/// layer kind, with a wrong shape, a region scope, or a layer outside the model is refused whole (<see cref="LoraNotSupportedException"/>, naming every offender), never skipped.
/// PEFT names (verified against the tensor index of <c>LiquidAI/LFM3-1.7B</c>): <c>conv.in_proj</c>, <c>conv.out_proj</c>, <c>self_attn.{q,k,v,o}_proj</c>, <c>self_attn.gate_proj</c> (= <see cref="AttnGate"/>, not the FFN gate),
/// <c>feed_forward.w1</c> / <c>w3</c> / <c>w2</c> (= gate / up / down); GGUF: <c>shortconv.in_proj</c>, <c>shortconv.out_proj</c>, <c>attn_q/k/v/output</c>, <c>attn_gate</c>, <c>ffn_gate/up/down</c>.
/// </summary>
public static class Lfm3LoraSites
{
    /// <summary>Fused B/C/X short-conv input projection.</summary>
    public const string InProj = "in_proj";
    /// <summary>Short-conv output projection.</summary>
    public const string OutProj = "out_proj";
    /// <summary>Attention query projection.</summary>
    public const string QProj = "q_proj";
    /// <summary>Attention key projection.</summary>
    public const string KProj = "k_proj";
    /// <summary>Attention value projection.</summary>
    public const string VProj = "v_proj";
    /// <summary>Attention output projection.</summary>
    public const string OProj = "o_proj";
    /// <summary>Per-head attention gate (<c>H -> n_heads</c>).</summary>
    public const string AttnGate = "attn_gate";
    /// <summary>Dense FFN gate projection.</summary>
    public const string GateProj = "gate_proj";
    /// <summary>Dense FFN up projection.</summary>
    public const string UpProj = "up_proj";
    /// <summary>Dense FFN down projection.</summary>
    public const string DownProj = "down_proj";

    /// <summary>Every site name this contract defines.</summary>
    public static IReadOnlyList<string> AllSites { get; } = [InProj, OutProj, QProj, KProj, VProj, OProj, AttnGate, GateProj, UpProj, DownProj];

    /// <summary>True when <paramref name="proj"/> is a site name of this contract (on some layer kind).</summary>
    public static bool IsSite(string proj) => AllSites.Contains(proj);

    /// <summary>The base projection's (input, output) dims of <paramref name="proj"/> at <paramref name="layer"/>, or null when that layer has no such projection (wrong layer kind, unknown name, layer out of range).</summary>
    /// <param name="config">The LFM3 model config (its <see cref="ModelConfig.HybridLayout"/> must be set).</param>
    /// <param name="layer">Layer index.</param>
    /// <param name="proj">Site name.</param>
    public static (int In, int Out)? SiteShape(ModelConfig config, int layer, string proj)
    {
        var layout = config.HybridLayout ?? throw new ArgumentException("LFM3 LoRA needs a hybrid layer layout.", nameof(config));
        if ((uint)layer >= (uint)config.NumLayers) return null;
        int h = config.HiddenSize;
        bool conv = layout.LayerKind[layer] == HybridLayerKind.ShortConv;
        int q = config.NumAttentionHeads * config.HeadDim;
        int kv = layout.HeadCountKv[layer] * config.HeadDim;
        int f = layout.FeedForwardLength is { Length: > 0 } ff && ff[layer] > 0 ? ff[layer] : config.IntermediateSize;
        return proj switch
        {
            InProj when conv => (h, 3 * h),
            OutProj when conv => (h, h),
            QProj when !conv => (h, q),
            KProj or VProj when !conv => (h, kv),
            OProj when !conv => (q, h),
            AttnGate when !conv => (h, config.NumAttentionHeads),
            GateProj or UpProj => (h, f),
            DownProj => (f, h),
            _ => null,
        };
    }

    /// <summary>
    /// Whole-adapter admission shared by every device: refuses (never skips) any entry that is not a site of this contract on a layer that has it, with the base projection's shape, in the region <see cref="LoraRegion.Any"/>.
    /// Device limits (rank caps, descriptor budgets) are the host's own checks on top.
    /// </summary>
    /// <param name="adapter">The adapter to admit; must be enumerable.</param>
    /// <param name="modelName">Model name for the message.</param>
    /// <param name="config">The model config.</param>
    /// <param name="modelSites">What the host applies of the embedding / LM-head sites (#2334); null = neither, and such an entry is refused.</param>
    /// <exception cref="LoraNotSupportedException">Any entry cannot be applied; the message names every offending site (up to eight).</exception>
    public static void Validate(ILoraAdapter adapter, string modelName, ModelConfig config, ModelSiteSupport? modelSites = null)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        LoraDora.RequireNoLayerSiteDora(adapter, modelName, modelSites);   // #2171: DoRA is not additive; no LFM3 host applies the per-output scale
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"{modelName} needs an enumerable LoRA adapter so every target can be validated before compute.");
        if (adapter.Rank <= 0) throw new LoraNotSupportedException($"LoRA '{adapter.Name}': rank must be positive.");
        if (modelSites is { } ms) LoraModelSites.Require(adapter, modelName, config.VocabSize, config.HiddenSize, ms);
        List<string>? bad = null;
        foreach (var (layer, proj, region, w) in entries)
        {
            if (modelSites is not null && LoraModelSites.IsModelSiteEntry(layer)) continue;   // embedding / LM head: admitted by LoraModelSites.Require above
            string site = $"layer {layer} '{proj}'";
            if (region != LoraRegion.Any) { (bad ??= []).Add($"{site} (region-scoped entries are not supported)"); continue; }
            if ((uint)layer >= (uint)config.NumLayers) { (bad ??= []).Add($"{site} (the model has {config.NumLayers} layers)"); continue; }
            if (!IsSite(proj)) { (bad ??= []).Add($"{site} (no such site)"); continue; }
            if (SiteShape(config, layer, proj) is not { } shape) { (bad ??= []).Add($"{site} (that layer has no '{proj}')"); continue; }
            if (w.InputDim != shape.In || w.OutputDim != shape.Out) (bad ??= []).Add($"{site} (factors {w.InputDim}x{w.OutputDim}, projection {shape.In}x{shape.Out})");
        }
        if (bad is null) return;
        string list = string.Join(", ", bad.Take(8)) + (bad.Count > 8 ? $", and {bad.Count - 8} more" : "");
        throw new LoraNotSupportedException(
            $"LoRA '{adapter.Name}': {modelName} cannot apply these adapter targets: {list}. Adaptable: conv in_proj / out_proj, attention q_proj / k_proj / v_proj / attn_gate / o_proj, dense gate_proj / up_proj / down_proj. "
            + "Norms, the conv kernel, embeddings and the LM head cannot be adapted. The adapter is refused rather than half applied.");
    }
}
