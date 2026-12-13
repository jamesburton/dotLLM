using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cpu.Threading;

namespace DotLLM.Models.Architectures;

/// <summary>
/// The qwen4exp adapter sites beyond the attention / Gated-DeltaNet / routed-expert ones (#2252), shared by the CPU, CUDA and Vulkan hosts so the three agree on names and shapes.
/// <list type="bullet">
/// <item>The single shared expert <c>mlp.shared_expert.{gate,up,down}_proj</c> (the <see cref="Qwen3MoeHybridLora"/> names; the delta joins the shared projection outputs before SwiGLU / before the sigmoid gate scales the row).</item>
/// <item>The router <c>mlp.gate</c> (<c>hidden -> experts</c>; the delta joins the raw logits before softmax and top-k, so it can change the selected experts) and the shared-expert gate vector
/// <c>mlp.shared_expert_gate</c> (<c>hidden -> 1</c>; the delta joins the gate logit before the sigmoid).</item>
/// <item>The gated-residual (hyper-connection) mixers, HF module names: per layer <c>attn_hyper_connection</c> (token-mixer read) and <c>mlp_hyper_connection</c> (MoE read), each with
/// <c>input_mix_weight_down</c> (<c>S*H -> lowRank</c>, delta before the low-rank activation), <c>input_mix_weight_up</c> (<c>lowRank -> S*H</c>, delta before the mix-and-mean) and
/// <c>block_inject_weight</c> (<c>S*H -> S</c>, delta before the inject-gain activation); and the model-level head mixer <c>hyper_connection_mixer</c> (down and up only; stored at
/// layer <see cref="HeadLayer"/>, the model-level sentinel <see cref="LoraAdapter.SelfConditioningLayerIndex"/> uses too).</item>
/// </list>
/// </summary>
public static class Qwen4ExpLoraSites
{
    /// <summary>Layer index of the model-level head mixer sites (no transformer layer owns them).</summary>
    public const int HeadLayer = -1;

    /// <summary>Module stem of the token-mixer gated-residual read of a layer.</summary>
    public const string AttnHc = "attn_hyper_connection";
    /// <summary>Module stem of the MoE gated-residual read of a layer.</summary>
    public const string MlpHc = "mlp_hyper_connection";
    /// <summary>Module stem of the head mixer (model level, layer <see cref="HeadLayer"/>).</summary>
    public const string HeadHc = "hyper_connection_mixer";
    /// <summary>Suffix of a mixer's down projection.</summary>
    public const string Down = ".input_mix_weight_down";
    /// <summary>Suffix of a mixer's up projection.</summary>
    public const string Up = ".input_mix_weight_up";
    /// <summary>Suffix of a mixer's block-inject projection.</summary>
    public const string Inject = ".block_inject_weight";

    /// <summary>True for a gated-residual mixer site name (any stem).</summary>
    public static bool IsHyperConnection(string proj)
        => proj.StartsWith(AttnHc, StringComparison.Ordinal) || proj.StartsWith(MlpHc, StringComparison.Ordinal) || proj.StartsWith(HeadHc, StringComparison.Ordinal);

    /// <summary>True for a site of the MoE FFN other than the routed experts (shared expert, router, shared-expert gate vector).</summary>
    public static bool IsMoeNonExpert(string proj)
        => proj is Qwen3MoeHybridLora.SharedGateProj or Qwen3MoeHybridLora.SharedUpProj or Qwen3MoeHybridLora.SharedDownProj
            or Qwen3MoeHybridLora.RouterSite or Qwen3MoeHybridLora.SharedGateVectorSite;

    /// <summary>True for any site of the MoE FFN: a routed expert <c>mlp.experts.{j}.*</c> or <see cref="IsMoeNonExpert"/>.</summary>
    public static bool IsMoeSite(string proj) => proj.StartsWith("mlp.experts.", StringComparison.Ordinal) || IsMoeNonExpert(proj);

    /// <summary>
    /// The (input, output) dims of a site of this module that is NOT an attention / GDN / routed-expert projection, or null when <paramref name="proj"/> is none of them. Layer and layer-kind
    /// admission is the caller's.
    /// </summary>
    public static (int In, int Out)? Shape(ModelConfig config, string proj)
    {
        var moe = config.Moe!;
        int hidden = config.HiddenSize;
        int sI = moe.SharedExpertIntermediateSize ?? moe.MoeIntermediateSize;
        switch (proj)
        {
            case Qwen3MoeHybridLora.SharedGateProj: case Qwen3MoeHybridLora.SharedUpProj: return (hidden, sI);
            case Qwen3MoeHybridLora.SharedDownProj: return (sI, hidden);
            case Qwen3MoeHybridLora.RouterSite: return (hidden, moe.NumExperts);
            case Qwen3MoeHybridLora.SharedGateVectorSite: return (hidden, 1);
        }
        var q4 = config.Qwen4Exp!;
        int row = q4.HyperConnectionCount * hidden, low = q4.HyperConnectionLowRank;
        foreach (string stem in new[] { AttnHc, MlpHc, HeadHc })
        {
            if (!proj.StartsWith(stem, StringComparison.Ordinal)) continue;
            string tail = proj[stem.Length..];
            return tail switch
            {
                Down => (row, low),
                Up => (low, row),
                Inject when stem != HeadHc => (row, q4.HyperConnectionCount),
                _ => null,
            };
        }
        return null;
    }
}

/// <summary>
/// Runtime LoRA state of one <see cref="Qwen4ExpTransformerModel"/> (#845): the adapter active for the current forward call and the shared
/// delta application the model's projections call after their base GEMM. Adapters are never merged into the weights (docs/LORA.md).
/// </summary>
internal sealed unsafe class Qwen4ExpLoraContext(ComputeThreadPool? pool)
{
    /// <summary>The adapter of the forward call in progress, or null.</summary>
    public ILoraAdapter? Adapter;

    /// <summary><c>y += (alpha / rank) * (x B) A</c> for the site, when <see cref="Adapter"/> targets it.</summary>
    public void Apply(int layer, string projName, ReadOnlySpan<float> x, Span<float> y, int tokens, int inDim, int outDim)
    {
        if (Adapter is not { } adapter) return;
        fixed (float* xp = x)
        fixed (float* yp = y)
            LoraProjection.Apply(adapter, layer, projName, xp, yp, tokens, inDim, outDim, pool);
    }

    /// <summary>
    /// Supported sites and their shapes, for <paramref name="config"/>:
    /// QSA layers <c>q_proj</c> (the FUSED <c>[q | gate]</c> projection, <c>2 * heads * headDim</c> wide), <c>k_proj</c>, <c>v_proj</c>, <c>o_proj</c>;
    /// Gated-DeltaNet layers <c>in_proj_qkv</c>, <c>in_proj_z</c>, <c>in_proj_a</c>, <c>in_proj_b</c>, <c>out_proj</c> (HF names; the factors must be
    /// expressed in the GGUF layout the model consumes - value heads TILED - exactly like the base weights); the routed experts
    /// <c>mlp.experts.{j}.{gate,up,down}_proj</c> on every layer; and (#2252) the shared expert, router, shared-expert gate and gated-residual mixers (<see cref="Qwen4ExpLoraSites"/>).
    /// Anything else is rejected with <see cref="NotSupportedException"/> (unsupported target) or <see cref="ArgumentException"/> (a supported name at the wrong layer or with the wrong shape).
    /// On an Edge0 latent-MoE model (<paramref name="edge0Latent"/> &gt; 0) the routed experts run at the latent width: gate / up are <c>latent -&gt; ff</c>, down is <c>ff -&gt; latent</c> (#2162).
    /// </summary>
    public static void Validate(ILoraAdapter adapter, ModelConfig config, int edge0Latent = 0)
    {
        if (adapter is not LoraAdapter concrete) return;   // an adapter type that cannot be enumerated is checked site by site at apply time
        var layout = config.HybridLayout!;
        var gdn = config.GdnConfig!.Value;
        var moe = config.Moe!;
        int hidden = config.HiddenSize, nH = config.NumAttentionHeads, d = config.HeadDim;
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState, vDim = gdn.NVHead * gdn.DState;

        foreach (var ((layer, proj), w) in concrete.LayerWeights)
        {
            string site = $"LoRA adapter '{adapter.Name}' layer {layer} projection '{proj}'";
            if (Qwen4ExpLoraSites.IsHyperConnection(proj) && proj.StartsWith(Qwen4ExpLoraSites.HeadHc, StringComparison.Ordinal))
            {
                // The head mixer is model level: it lives at the sentinel layer and nowhere else.
                if (layer != Qwen4ExpLoraSites.HeadLayer)
                    throw new ArgumentException($"{site}: the head mixer is a model-level site, stored at layer {Qwen4ExpLoraSites.HeadLayer}, not at a transformer layer.");
            }
            else if (layer < 0 || layer >= config.NumLayers)
                throw new ArgumentException($"{site}: the model has {config.NumLayers} layers (the MTP block takes no adapter).");
            bool gdnLayer = layer >= 0 && layout.LayerKind[layer] == HybridLayerKind.GatedDeltaNet;

            (int In, int Out)? expected = null;
            string? family = null;                              // which layer kind owns the name
            switch (proj)
            {
                case "q_proj": family = "qsa"; expected = (hidden, 2 * nH * d); break;
                case "k_proj":
                case "v_proj": family = "qsa"; expected = (hidden, layout.HeadCountKv[Math.Max(layer, 0)] * d); break;
                case "o_proj": family = "qsa"; expected = (nH * d, hidden); break;
                case "in_proj_qkv": family = "gdn"; expected = (hidden, convDim); break;
                case "in_proj_z": family = "gdn"; expected = (hidden, vDim); break;
                case "in_proj_a":
                case "in_proj_b": family = "gdn"; expected = (hidden, gdn.NVHead); break;
                case "out_proj": family = "gdn"; expected = (vDim, hidden); break;
                default:
                    if (TryExpert(proj, moe, edge0Latent > 0 ? edge0Latent : hidden, out var ex)) { expected = ex; break; }
                    if (Qwen4ExpLoraSites.Shape(config, proj) is { } other) { expected = other; break; }
                    throw new NotSupportedException(
                        $"{site} is not supported on qwen4exp. Supported targets: QSA q_proj/k_proj/v_proj/o_proj, Gated-DeltaNet in_proj_qkv/in_proj_z/" +
                        "in_proj_a/in_proj_b/out_proj, routed-expert mlp.experts.{j}.{gate|up|down}_proj, the shared expert mlp.shared_expert.{gate|up|down}_proj, " +
                        "the router mlp.gate, the shared-expert gate mlp.shared_expert_gate, and the gated-residual mixers {attn_hyper_connection|mlp_hyper_connection}." +
                        "{input_mix_weight_down|input_mix_weight_up|block_inject_weight} and hyper_connection_mixer.{input_mix_weight_down|input_mix_weight_up}. " +
                        "The QSA indexer, the n-gram (PLE) branch, the embeddings and the LM head cannot be adapted.");
            }
            if (family == "qsa" && gdnLayer || family == "gdn" && !gdnLayer)
                throw new ArgumentException(
                    $"{site}: layer {layer} is a {(gdnLayer ? "Gated-DeltaNet" : "QSA attention")} layer, which has no '{proj}' projection.");
            if (w.InputDim != expected!.Value.In || w.OutputDim != expected.Value.Out)
                throw new ArgumentException(
                    $"{site}: factor shape {w.InputDim}x{w.OutputDim} does not match the base projection {expected.Value.In}x{expected.Value.Out}.");
        }
    }

    /// <summary>
    /// <see cref="Validate"/> for admission (<see cref="IModel.RequireAdapterAcceptable"/>, #2161): the same checks, but every refusal is a
    /// <see cref="LoraNotSupportedException"/> naming the site, so the server answers 400 <c>lora_not_supported</c> and the CLI prints one line before any prefill.
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="config">The model's configuration.</param>
    /// <param name="isEdge0MoeLayer">True for a layer whose MoE runs through an Edge0 latent-MoE pack (no delta hook for its routed experts, shared expert, router or shared-expert
    /// gate); null when the host has no such layer. An adapter targeting a MoE site of such a layer is refused naming the sites; its other sites on that layer stay admissible.</param>
    /// <param name="host">The host named in the DoRA refusal.</param>
    /// <param name="edge0Latent">The Edge0 latent width of an Edge0 latent-MoE model whose host applies routed-expert deltas (CPU, Vulkan; 0 otherwise, and for CUDA, which refuses them, #2260): its routed experts are validated at that width and admitted on an Edge0 layer (#2162).</param>
    /// <remarks>
    /// The whole admission of every qwen4exp host (CPU, CUDA, Vulkan; #2252 review): DoRA, site names, layer kinds, shapes and the Edge0 MoE sites, all before the host touches its
    /// sequence state or KV cache.
    /// </remarks>
    public static void RequireAcceptable(ILoraAdapter adapter, ModelConfig config, Func<int, bool>? isEdge0MoeLayer = null, string host = "qwen4exp", int edge0Latent = 0)
    {
        LoraDora.RequireNone(adapter, host);   // #2171
        try { Validate(adapter, config, edge0Latent); }
        catch (LoraNotSupportedException) { throw; }
        catch (Exception e) when (e is NotSupportedException or ArgumentException) { throw new LoraNotSupportedException(e.Message); }
        if (isEdge0MoeLayer is not null) RequireNoEdge0MoeSites(adapter, config, isEdge0MoeLayer, allowExperts: edge0Latent > 0);   // a host that applies Edge0 expert deltas (CPU, Vulkan) passes the latent width; CUDA does not (#2260)
    }

    /// <summary>
    /// An Edge0 latent-MoE layer runs its router, shared expert and routed experts through the Edge0 pack, which has no adapter hook (#2162 tracks it): an adapter that targets any MoE site
    /// (routed experts, shared expert, router, shared-expert gate) of such a layer is refused naming the sites, never silently dropped.
    /// </summary>
    private static void RequireNoEdge0MoeSites(ILoraAdapter adapter, ModelConfig config, Func<int, bool> isEdge0MoeLayer, bool allowExperts)
    {
        if (adapter.EnumerateWeights() is not { } entries) return;
        List<string>? bad = null;
        foreach (var (layer, proj, _, _) in entries)
            if ((uint)layer < (uint)config.NumLayers && Qwen4ExpLoraSites.IsMoeSite(proj) && !(allowExperts && proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) && isEdge0MoeLayer(layer))
                (bad ??= []).Add($"layer {layer} '{proj}'");
        if (bad is not null)
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}': {string.Join(", ", bad.Take(8))}{(bad.Count > 8 ? $", and {bad.Count - 8} more" : "")} target an Edge0 latent-MoE layer, whose experts, router and shared expert " +
                "run through the Edge0 pack and have no LoRA hook; the adapter is refused rather than half applied.");
    }

    private static bool TryExpert(string proj, MoeConfig moe, int hidden, out (int In, int Out) shape)
    {
        shape = default;
        const string prefix = "mlp.experts.";
        if (!proj.StartsWith(prefix, StringComparison.Ordinal)) return false;
        var rest = proj.AsSpan(prefix.Length);
        int dot = rest.IndexOf('.');
        if (dot <= 0 || !int.TryParse(rest[..dot], out int expert) || (uint)expert >= (uint)moe.NumExperts) return false;
        int inter = moe.MoeIntermediateSize;
        switch (rest[(dot + 1)..].ToString())
        {
            case "gate_proj":
            case "up_proj": shape = (hidden, inter); return true;
            case "down_proj": shape = (inter, hidden); return true;
            default: return false;
        }
    }
}
