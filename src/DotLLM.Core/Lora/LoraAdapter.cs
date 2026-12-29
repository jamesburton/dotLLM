using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// Default <see cref="ILoraAdapter"/> implementation. Owns native-aligned
/// F32 buffers for every <c>(layerIndex, projName) → (A, B)</c> pair declared
/// by the loader and frees them in <see cref="Dispose"/>.
/// </summary>
/// <remarks>
/// <para>
/// All A/B buffers are allocated via
/// <see cref="NativeMemory.AlignedAlloc(nuint, nuint)"/> with 64-byte
/// alignment so AVX-512-friendly kernels can consume them without copies.
/// The class is sealed so the dispose chain is unambiguous; callers compose
/// adapters via <see cref="ILoraAdapter"/> rather than subclassing.
/// </para>
/// <para>
/// Construction is two-stage: callers <c>new</c> the adapter with its
/// metadata, then call <see cref="AddLayerWeights"/> for each loaded
/// <c>(layerIndex, projName)</c> tensor pair. The loader is responsible for
/// shape-validation against the base <see cref="ModelConfig"/> before
/// adding — see <see cref="IsCompatible"/> for the acceptance criteria.
/// </para>
/// </remarks>
public sealed unsafe class LoraAdapter : ILoraAdapter
{
    /// <summary>
    /// Sentinel layer index reserved for DiffusionGemma's model-level
    /// <c>decoder.self_conditioning.*</c> module. Self-conditioning runs ONCE per
    /// forward (not inside the per-layer loop) and has no real transformer layer
    /// index — real layer indices are always <c>&gt;= 0</c> and
    /// <c>&lt; ModelConfig.NumLayers</c>, so a negative sentinel can never collide
    /// with one. Entries are keyed with this sentinel + the SAME proj names used by
    /// the dense FFN (<c>gate_proj</c>/<c>up_proj</c>/<c>down_proj</c>) so
    /// <see cref="IsCompatibleEntry"/>'s existing shape-validation switch applies
    /// unchanged (self-conditioning's gate/up/down are the same
    /// <c>[HiddenSize→IntermediateSize]</c> / <c>[IntermediateSize→HiddenSize]</c>
    /// shape family as the dense FFN's). Region is always <see cref="LoraRegion.Any"/>
    /// — self-conditioning only ever touches canvas rows structurally, so there is no
    /// prompt/canvas split to make for it.
    /// </summary>
    public const int SelfConditioningLayerIndex = -1;

    /// <summary>
    /// Sentinel layer index for the MODEL-level sites (#2173): the token embedding and the LM head belong to no transformer layer. Entries are keyed with this index and the names
    /// <see cref="EmbedTokensSite"/> / <see cref="LmHeadSite"/>.
    /// </summary>
    public const int ModelLayerIndex = -2;

    /// <summary>
    /// Site name of the token-embedding LoRA (PEFT <c>embed_tokens</c> <c>lora_embedding_A/B</c>; llama.cpp <c>token_embd</c>). Stored like any other site, with the embedding as a
    /// linear map from a one-hot input: <c>InputDim = vocab</c>, <c>OutputDim = hidden</c>, B (down) row-major <c>[rank, vocab]</c> (= PEFT <c>lora_embedding_A</c> verbatim), A (up) row-major
    /// <c>[hidden, rank]</c> (= PEFT <c>lora_embedding_B</c>). The delta row of token <c>t</c> is <c>scale * A * B[:, t]</c>: a column gather, not a GEMM.
    /// </summary>
    public const string EmbedTokensSite = "embed_tokens";

    /// <summary>Site name of the LM-head LoRA (PEFT <c>lm_head</c>; llama.cpp <c>output</c>): <c>InputDim = hidden</c>, <c>OutputDim = vocab</c>, an ordinary linear site.</summary>
    public const string LmHeadSite = "lm_head";

    private readonly Dictionary<(int Layer, string Proj), LoraLayerWeights> _layers;
    // Lazily allocated: only non-null when a region-tagged (Encoder/Decoder) entry is
    // added (real DiffusionGemma PEFT adapters trained with separate encoder/decoder
    // LoRA deltas over the same shared backbone weight). Kept SEPARATE from _layers
    // rather than folding region into its key, so every existing consumer that
    // enumerates/looks up _layers (Vulkan adapter upload, MoE per-expert validation,
    // the stage-2 outer-product cache) is unaffected for the single-region case.
    private Dictionary<(int Layer, string Proj, LoraRegion Region), LoraLayerWeights>? _regionLayers;
    private readonly object _lock = new();
    private bool _disposed;

    /// <inheritdoc/>
    public string Name { get; }

    /// <inheritdoc/>
    public int Rank { get; }

    /// <inheritdoc/>
    public float Alpha { get; }

    /// <inheritdoc/>
    public IReadOnlyList<string> TargetModules { get; }

    /// <inheritdoc/>
    public bool HasDora { get; private set; }

    /// <summary>
    /// Row order of the stored <c>q_proj</c> / <c>k_proj</c> up-projections, set by the loader that produced them (#2200). Admission refuses the adapter
    /// on a base whose order differs (<see cref="LoraQkRowOrders.RequireMatches"/>). <see cref="LoraQkRowOrder.Unspecified"/> (the default, and any
    /// programmatic adapter) is not checked.
    /// </summary>
    public LoraQkRowOrder QkRowOrder { get; set; }

    /// <summary>
    /// Per-projection layer weights. Exposes the underlying dictionary as a
    /// read-only view for diagnostics; runtime lookups should use
    /// <see cref="GetLayerWeights"/>.
    /// </summary>
    public IReadOnlyDictionary<(int Layer, string Proj), LoraLayerWeights> LayerWeights { get { ThrowIfDisposed(); return _layers; } }

    /// <summary>
    /// Creates a new adapter shell. Per-layer factors are added with
    /// <see cref="AddLayerWeights"/>.
    /// </summary>
    public LoraAdapter(string name, int rank, float alpha, IReadOnlyList<string> targetModules)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        if (rank <= 0)
            throw new ArgumentOutOfRangeException(nameof(rank), rank, "Rank must be positive.");
        ArgumentNullException.ThrowIfNull(targetModules);

        Name = name;
        Rank = rank;
        Alpha = alpha;
        TargetModules = targetModules;
        _layers = new Dictionary<(int, string), LoraLayerWeights>();
    }

    /// <summary>
    /// Records a freshly-allocated <c>(A, B)</c> pair for
    /// <paramref name="layerIndex"/> / <paramref name="projName"/>. Both
    /// pointers are taken over by the adapter — callers MUST allocate them
    /// via <see cref="AllocAligned"/> (or the equivalent
    /// <c>NativeMemory.AlignedAlloc(_, 64)</c>) so <see cref="Dispose"/> can
    /// safely free them.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// Thrown when an entry already exists for that <c>(layer, proj, region)</c>
    /// key (PEFT shipped duplicate <c>lora_A</c> / <c>lora_B</c> tensors).
    /// </exception>
    public void AddLayerWeights(int layerIndex, string projName, LoraLayerWeights weights,
                                LoraRegion region = LoraRegion.Any)
    {
        ArgumentException.ThrowIfNullOrEmpty(projName);
        if (layerIndex < 0 && layerIndex != SelfConditioningLayerIndex && layerIndex != ModelLayerIndex)
            throw new ArgumentOutOfRangeException(nameof(layerIndex), layerIndex,
                $"Layer index must be non-negative (or the {nameof(SelfConditioningLayerIndex)} / {nameof(ModelLayerIndex)} sentinel).");

        lock (_lock)
        {
            if (weights.HasMagnitude) HasDora = true;
            if (region == LoraRegion.Any)
            {
                if (!_layers.TryAdd((layerIndex, projName), weights))
                {
                    throw new InvalidOperationException(
                        $"LoRA adapter '{Name}' already has weights for layer {layerIndex} projection '{projName}'.");
                }
                return;
            }

            _regionLayers ??= new Dictionary<(int, string, LoraRegion), LoraLayerWeights>();
            if (!_regionLayers.TryAdd((layerIndex, projName, region), weights))
            {
                throw new InvalidOperationException(
                    $"LoRA adapter '{Name}' already has weights for layer {layerIndex} projection "
                    + $"'{projName}' region {region}.");
            }
        }
    }

    /// <inheritdoc/>
    /// <exception cref="ObjectDisposedException">The adapter was disposed: its factors are freed, and answering "no weights" would run the base model silently (#2143).</exception>
    public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any)
    {
        ThrowIfDisposed();
        if (string.IsNullOrEmpty(projName)) return null;

        if (region != LoraRegion.Any
            && _regionLayers is { } regional
            && regional.TryGetValue((layerIndex, projName, region), out var regionalW))
        {
            return regionalW;
        }

        // Falls back to the single-region entry for: (a) region == Any, (b) a
        // region-specific query against an adapter with no region split at all.
        return _layers.TryGetValue((layerIndex, projName), out var w) ? w : null;
    }

    /// <inheritdoc/>
    /// <exception cref="ObjectDisposedException">The adapter was disposed (#2143).</exception>
    public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights()
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            var all = new List<(int, string, LoraRegion, LoraLayerWeights)>(_layers.Count + (_regionLayers?.Count ?? 0));
            foreach (var ((layer, proj), w) in _layers) all.Add((layer, proj, LoraRegion.Any, w));
            if (_regionLayers is not null)
                foreach (var ((layer, proj, region), w) in _regionLayers) all.Add((layer, proj, region, w));
            return all;
        }
    }

    private Dictionary<(int Index, string Site), LoraLayerWeights>? _vision;

    /// <summary>
    /// Records a vision-tower / projector factor pair (issue #2170, <see cref="VisionLoraSites"/>); the adapter takes ownership of both buffers.
    /// Vision entries are kept apart from the text entries and never appear in <see cref="EnumerateWeights"/>.
    /// </summary>
    /// <exception cref="ArgumentException">Not a known vision site, or a singleton site with a non-zero index.</exception>
    public void AddVisionWeights(int index, string site, LoraLayerWeights weights)
    {
        ArgumentException.ThrowIfNullOrEmpty(site);
        if (!VisionLoraSites.IsKnownSite(site)) throw new ArgumentException($"'{site}' is not a vision LoRA site.", nameof(site));
        if (index < 0 || (VisionLoraSites.IsSingletonSite(site) && index != 0))
            throw new ArgumentException($"vision LoRA site '{site}' has index {index}.", nameof(index));
        lock (_lock)
        {
            _vision ??= new Dictionary<(int, string), LoraLayerWeights>();
            if (!_vision.TryAdd((index, site), weights))
                throw new InvalidOperationException($"LoRA adapter '{Name}' already has vision weights for {VisionLoraSites.TensorName(index, site)}.");
        }
    }

    /// <inheritdoc/>
    public LoraLayerWeights? GetVisionWeights(int index, string site)
    {
        lock (_lock) return _vision is not null && _vision.TryGetValue((index, site), out var w) ? w : null;
    }

    /// <inheritdoc/>
    public IReadOnlyList<(int Index, string Site, LoraLayerWeights Weights)> EnumerateVisionWeights()
    {
        lock (_lock)
        {
            if (_vision is null || _vision.Count == 0) return [];
            return _vision.Select(kv => (kv.Key.Index, kv.Key.Site, kv.Value)).ToArray();
        }
    }

    /// <summary>Number of (layer, projection[, region]) entries; O(1), no allocation (hosts read it per forward to detect an adapter changed after admission).</summary>
    public int EntryCount { get { lock (_lock) return _layers.Count + (_regionLayers?.Count ?? 0); } }

    /// <summary>
    /// Entry count of <paramref name="adapter"/>: O(1) for a <see cref="LoraAdapter"/> (or a <see cref="ScaledLoraAdapter"/> view of one), else the length of
    /// <see cref="ILoraAdapter.EnumerateWeights"/> (-1 when it cannot be enumerated).
    /// </summary>
    public static int EntryCountOf(ILoraAdapter adapter)
        => AsConcrete(adapter) is { } concrete ? concrete.EntryCount : adapter.EnumerateWeights()?.Count ?? -1;

    /// <summary>The concrete <see cref="LoraAdapter"/> behind <paramref name="adapter"/> (looking through <see cref="ScaledLoraAdapter"/> views), or null.</summary>
    public static LoraAdapter? AsConcrete(ILoraAdapter? adapter)
    {
        while (adapter is ScaledLoraAdapter scaled) adapter = scaled.Inner;
        return adapter as LoraAdapter;
    }

    /// <inheritdoc/>
    public bool IsCompatible(ModelConfig baseConfig)
    {
        ArgumentNullException.ThrowIfNull(baseConfig);
        ThrowIfDisposed();   // #2143: its weight table is cleared, and "compatible" would let a forward run as the base model

        foreach (var ((layer, proj), w) in _layers)
        {
            if (!IsCompatibleEntry(layer, proj, w, baseConfig))
                return false;
        }
        if (_regionLayers is not null)
        {
            foreach (var ((layer, proj, _), w) in _regionLayers)
            {
                if (!IsCompatibleEntry(layer, proj, w, baseConfig))
                    return false;
            }
        }
        return true;
    }

    internal static bool IsCompatibleEntry(int layer, string proj, LoraLayerWeights w, ModelConfig baseConfig, bool checkLayerBound = true)
    {
        {
            // The self-conditioning sentinel is not a real transformer layer index —
            // skip the layer-count bound check for it. Every other entry validates
            // against the real per-layer bound as before.
            if (layer == ModelLayerIndex)
                return proj switch
                {
                    EmbedTokensSite => w.InputDim == baseConfig.VocabSize && w.OutputDim == baseConfig.HiddenSize,
                    LmHeadSite => w.InputDim == baseConfig.HiddenSize && w.OutputDim == baseConfig.VocabSize,
                    _ => false,
                };
            if (checkLayerBound && layer != SelfConditioningLayerIndex && (uint)layer >= (uint)baseConfig.NumLayers)
                return false;

            // OVHcloud Olala (#1984): its sites are the GGUF projection names (OlalaLoraSites), checked per layer kind.
            if (baseConfig.Olala is not null)
                return OlalaLoraSites.IsCompatibleEntry(layer, proj, w, baseConfig);

            // Mistral 5 Nano (#2477): GGUF-named sites (NemoChonkLoraSites), checked per layer kind.
            if (baseConfig.NemoChonk is not null)
                return NemoChonkLoraSites.IsCompatibleEntry(layer, proj, w, baseConfig);

            // Gemma-4-family models have a PER-LAYER head dim / kv-head count: global
            // (full-attention) layers use GlobalHeadDim/NumGlobalKvHeads, sliding layers use
            // the uniform HeadDim/NumKvHeads. A single model-wide qOut/kvOut (as if every
            // layer were uniform) would wrongly reject a correctly-shaped adapter entry at a
            // global layer (or wrongly ACCEPT a wrong-shaped one at a sliding layer) — compute
            // per-layer, exactly like the forward pass does via GetLayerHeadDim/GetLayerKvHeads.
            int qOut = baseConfig.NumAttentionHeads * baseConfig.GetLayerHeadDim(layer);
            int kvOut = baseConfig.GetLayerKvHeads(layer) * baseConfig.GetLayerHeadDim(layer);

            // Qwen3.5-style hybrids (#2097): Gated DeltaNet layers carry in_proj_qkv / in_proj_z / in_proj_a / in_proj_b / out_proj, and the full-attention
            // q_proj is the fused [q | gate] projection, twice as wide as the heads. Checked against the per-layer kind, like the models' own validators.
            bool hybrid = baseConfig.HybridLayout is { } layout && baseConfig.GdnConfig is not null && layer >= 0 && layer < layout.LayerKind.Length;
            bool gdnLayer = hybrid && baseConfig.HybridLayout!.LayerKind[layer] == HybridLayerKind.GatedDeltaNet;
            if (gdnLayer && proj is "in_proj_qkv" or "in_proj_z" or "in_proj_a" or "in_proj_b" or "out_proj")
            {
                var g = baseConfig.GdnConfig!.Value;
                int vDim = g.NVHead * g.DState;
                (int gin, int gout) = proj switch
                {
                    "in_proj_qkv" => (baseConfig.HiddenSize, (2 * g.NKHead + g.NVHead) * g.DState),
                    "in_proj_z" => (baseConfig.HiddenSize, vDim),
                    "in_proj_a" or "in_proj_b" => (baseConfig.HiddenSize, g.NVHead),
                    _ => (vDim, baseConfig.HiddenSize),
                };
                return w.InputDim == gin && w.OutputDim == gout;
            }
            if (hybrid && !gdnLayer && proj == "q_proj")
                return w.InputDim == baseConfig.HiddenSize && w.OutputDim == 2 * qOut;

            // Liquid LFM2 / LFM2-MoE / LFM3 (#2167): the gated short-conv in_proj (fused B/C/X) / out_proj and LFM3's per-head attention gate.
            if (baseConfig.Architecture is Configuration.Architecture.Lfm2Moe or Configuration.Architecture.Lfm3 && proj is "in_proj" or "out_proj" or "attn_gate" or "mlp.gate")
            {
                return proj switch
                {
                    "mlp.gate" => baseConfig.Architecture == Configuration.Architecture.Lfm2Moe && baseConfig.Moe is { } lm && w.InputDim == baseConfig.HiddenSize && w.OutputDim == lm.NumExperts,
                    "in_proj" => w.InputDim == baseConfig.HiddenSize && w.OutputDim == 3 * baseConfig.HiddenSize,
                    "out_proj" => w.InputDim == baseConfig.HiddenSize && w.OutputDim == baseConfig.HiddenSize,
                    _ => baseConfig.Architecture == Configuration.Architecture.Lfm3 && w.InputDim == baseConfig.HiddenSize && w.OutputDim == baseConfig.NumAttentionHeads,
                };
            }

            // Muse Glimmer (#2418): the gated-attention gate, sigmoid(attn_gate . attn_norm_out) over the heads x head_dim attention output. Hidden -> heads * head_dim.
            if (proj == "attn_gate" && baseConfig.MuseGlimmer is not null)
                return w.InputDim == baseConfig.HiddenSize && w.OutputDim == qOut;

            // Qwen3.5 / 3.6 MoE hybrid FFN sites (#2143): shared expert, router, shared-expert gate vector.
            if (baseConfig.Moe is { } moe)
            {
                int sharedInter = moe.SharedExpertIntermediateSize ?? 0;
                switch (proj)
                {
                    case "mlp.shared_expert.gate_proj":
                    case "mlp.shared_expert.up_proj":
                        return sharedInter > 0 && w.InputDim == baseConfig.HiddenSize && w.OutputDim == sharedInter;
                    case "mlp.shared_expert.down_proj":
                        return sharedInter > 0 && w.InputDim == sharedInter && w.OutputDim == baseConfig.HiddenSize;
                    case "mlp.gate":
                        return w.InputDim == baseConfig.HiddenSize && w.OutputDim == moe.NumExperts;
                    case "mlp.shared_expert_gate":
                        return moe.HasSharedExpertGate && w.InputDim == baseConfig.HiddenSize && w.OutputDim == 1;
                }
            }

            // Mamba-3 (#2164): the only adaptable projections are the per-layer in_proj (hidden -> fused d_in_proj) and out_proj (d_inner -> hidden).
            if (baseConfig.Mamba3Config is { } m3)
                return proj switch
                {
                    "in_proj" => w.InputDim == baseConfig.HiddenSize && w.OutputDim == m3.InputProjectionDim,
                    "out_proj" => w.InputDim == m3.DInner && w.OutputDim == baseConfig.HiddenSize,
                    _ => false,
                };
            // Qwen4-Exp gated-residual (hyper-connection) mixers (#2252): {attn,mlp}_hyper_connection.{input_mix_weight_down,input_mix_weight_up,block_inject_weight} per layer and the
            // model-level head mixer (hyper_connection_mixer.{down,up}, stored at the layer -1 sentinel). Names / shapes are Qwen4ExpLoraSites' (Models); the host's own admission decides whether it applies them.
            if (baseConfig.Qwen4Exp is not null && (proj.EndsWith("_hyper_connection.input_mix_weight_down", StringComparison.Ordinal) | proj.EndsWith("_hyper_connection.input_mix_weight_up", StringComparison.Ordinal)
                | proj.EndsWith("_hyper_connection.block_inject_weight", StringComparison.Ordinal) | proj is "hyper_connection_mixer.input_mix_weight_down" or "hyper_connection_mixer.input_mix_weight_up"))
            {
                var q4 = baseConfig.Qwen4Exp!;
                int hcRow = q4.HyperConnectionCount * baseConfig.HiddenSize, hcLow = q4.HyperConnectionLowRank;
                return proj switch
                {
                    _ when proj.EndsWith(".input_mix_weight_down", StringComparison.Ordinal) => w.InputDim == hcRow && w.OutputDim == hcLow,
                    _ when proj.EndsWith(".input_mix_weight_up", StringComparison.Ordinal) => w.InputDim == hcLow && w.OutputDim == hcRow,
                    _ => w.InputDim == hcRow && w.OutputDim == q4.HyperConnectionCount,
                };
            }

            // Validate the projection's input/output dimensions match the
            // base model's per-projection shape.
            switch (proj)
            {
                case "q_proj":
                    if (w.InputDim != baseConfig.HiddenSize || w.OutputDim != qOut) return false;
                    break;
                case "k_proj":
                case "v_proj":
                    if (w.InputDim != baseConfig.HiddenSize || w.OutputDim != kvOut) return false;
                    break;
                case "o_proj":
                    // The attention output feeding o_proj is heads * V head dim: an MLA model's v_head_dim (DeepSeek: 128 against a 192 Q/K head) and a distinct-value-head-dim model's V dim
                    // (MiMo-V2: 128 against 192), not heads * the Q/K head dim. Checking qOut here refused every real MLA o_proj adapter (#2143).
                    int attnOut = baseConfig.MlaConfig is { } oMla ? baseConfig.NumAttentionHeads * oMla.VHeadDim
                        : baseConfig.HasDistinctValueHeadDim ? baseConfig.NumAttentionHeads * baseConfig.GetValueHeadDim() : qOut;
                    if (w.InputDim != attnOut || w.OutputDim != baseConfig.HiddenSize) return false;
                    break;
                case "gate_proj":
                case "up_proj":
                    if (w.InputDim != baseConfig.HiddenSize || w.OutputDim != baseConfig.IntermediateSize) return false;
                    break;
                case "down_proj":
                    if (w.InputDim != baseConfig.IntermediateSize || w.OutputDim != baseConfig.HiddenSize) return false;
                    break;
                case "q_a_proj":
                    if (baseConfig.MlaConfig is not { } qAMla || qAMla.QLoraRank <= 0) return false;
                    if (w.InputDim != baseConfig.HiddenSize || w.OutputDim != qAMla.QLoraRank) return false;
                    break;
                case "q_b_proj":
                    if (baseConfig.MlaConfig is not { } qBMla || qBMla.QLoraRank <= 0) return false;
                    if (w.InputDim != qBMla.QLoraRank ||
                        w.OutputDim != baseConfig.NumAttentionHeads * (qBMla.QkNopeHeadDim + qBMla.QkRopeHeadDim)) return false;
                    break;
                case "kv_a_proj_with_mqa":
                    if (baseConfig.MlaConfig is not { } kvAMla) return false;
                    if (w.InputDim != baseConfig.HiddenSize ||
                        w.OutputDim != kvAMla.KvLoraRank + kvAMla.QkRopeHeadDim) return false;
                    break;
                case "kv_b_proj":
                    if (baseConfig.MlaConfig is not { } kvBMla) return false;
                    if (w.InputDim != kvBMla.KvLoraRank ||
                        w.OutputDim != baseConfig.NumAttentionHeads * (kvBMla.QkNopeHeadDim + kvBMla.VHeadDim)) return false;
                    break;
                default:
                    if (TryValidateMoeRoutingSite(proj, w, baseConfig, out bool routingOk))
                        return routingOk;
                    if (!TryValidatePerExpertMoeProjection(proj, w, baseConfig))
                        return false;
                    break;
            }
        }
        return true;
    }

    /// <summary>
    /// The dense-MoE non-expert sites (#2143): the router <c>mlp.gate</c> (hidden -> numExperts), the shared-expert gate vector <c>mlp.shared_expert_gate</c> (hidden -> 1) and the single shared
    /// expert's <c>mlp.shared_expert.{gate,up,down}_proj</c>. Returns false (not a routing site) for any other name; otherwise <paramref name="ok"/> says whether the factor shape fits the config.
    /// Whether a given model APPLIES the site is that model's own admission decision (<c>RequireAdapterAcceptable</c>): this only checks the shape.
    /// </summary>
    private static bool TryValidateMoeRoutingSite(string proj, LoraLayerWeights w, ModelConfig cfg, out bool ok)
    {
        ok = false;
        switch (proj)
        {
            case "mlp.gate":
                ok = cfg.Moe is { } m && w.InputDim == cfg.HiddenSize && w.OutputDim == m.NumExperts;
                return true;
            case "mlp.shared_expert_gate":
                ok = cfg.Moe is { HasSharedExpertGate: true } && w.InputDim == cfg.HiddenSize && w.OutputDim == 1;
                return true;
            case "mlp.shared_expert.gate_proj" or "mlp.shared_expert.up_proj":
                ok = cfg.Moe is { SharedExpertIntermediateSize: > 0, NumSharedExperts: > 0 } sg && w.InputDim == cfg.HiddenSize && w.OutputDim == sg.SharedExpertIntermediateSize;
                return true;
            case "mlp.shared_expert.down_proj":
                ok = cfg.Moe is { SharedExpertIntermediateSize: > 0, NumSharedExperts: > 0 } sd && w.InputDim == sd.SharedExpertIntermediateSize && w.OutputDim == cfg.HiddenSize;
                return true;
            case "mlp.shared_experts.gate_proj" or "mlp.shared_experts.up_proj":   // #2143: ONE fused site. Width = the config's SharedExpertIntermediateSize when that is already the fused TOTAL (HF / GGUF DeepSeek: one fused MLP) or n * sI when it is per expert (indexed shared experts); the LOADED layer decides which, in each model's admission / kernel shape check
                ok = cfg.Moe is { SharedExpertIntermediateSize: > 0, NumSharedExperts: > 0 } fg && w.InputDim == cfg.HiddenSize && (w.OutputDim == fg.SharedExpertIntermediateSize || w.OutputDim == fg.NumSharedExperts * fg.SharedExpertIntermediateSize);
                return true;
            case "mlp.shared_experts.down_proj":
                ok = cfg.Moe is { SharedExpertIntermediateSize: > 0, NumSharedExperts: > 0 } fd && (w.InputDim == fd.SharedExpertIntermediateSize || w.InputDim == fd.NumSharedExperts * fd.SharedExpertIntermediateSize) && w.OutputDim == cfg.HiddenSize;
                return true;
            default:
                return false;
        }
    }

    private static bool TryValidatePerExpertMoeProjection(
        string proj,
        LoraLayerWeights weights,
        ModelConfig baseConfig)
    {
        const string prefix = "mlp.experts.";
        if (!proj.StartsWith(prefix, StringComparison.Ordinal)) return false;
        if (baseConfig.Moe is not { } moe) return false;

        ReadOnlySpan<char> rest = proj.AsSpan(prefix.Length);
        int dot = rest.IndexOf('.');
        if (dot <= 0) return false;
        if (!int.TryParse(rest[..dot], out int expert) || (uint)expert >= (uint)moe.NumExperts)
            return false;

        string projection = rest[(dot + 1)..].ToString();
        int intermediate = moe.MoeIntermediateSize > 0 ? moe.MoeIntermediateSize : baseConfig.IntermediateSize;
        return projection switch
        {
            "gate_proj" or "up_proj" =>
                weights.InputDim == baseConfig.HiddenSize && weights.OutputDim == intermediate,
            "down_proj" =>
                weights.InputDim == intermediate && weights.OutputDim == baseConfig.HiddenSize,
            _ => false,
        };
    }

    /// <summary>
    /// Allocates a 64-byte-aligned native F32 buffer of <paramref name="elementCount"/>
    /// elements. Caller is responsible for transferring ownership to a
    /// <see cref="LoraAdapter"/> via <see cref="AddLayerWeights"/> (or freeing
    /// it directly with <see cref="NativeMemory.AlignedFree"/>).
    /// </summary>
    public static nint AllocAligned(long elementCount)
    {
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount), elementCount, "Element count must be non-negative.");
        if (elementCount == 0) return 0;
        return (nint)NativeMemory.AlignedAlloc((nuint)(elementCount * sizeof(float)), 64);
    }

    /// <summary>
    /// Allocates a 64-byte-aligned native byte buffer of <paramref name="byteCount"/>
    /// bytes. Used for non-F32 LoRA weights — Q8_0, F16, BF16 — where the
    /// element size is not 4 bytes. Caller transfers ownership to a
    /// <see cref="LoraAdapter"/> via <see cref="AddLayerWeights"/>.
    /// </summary>
    public static nint AllocAlignedBytes(long byteCount)
    {
        if (byteCount < 0)
            throw new ArgumentOutOfRangeException(nameof(byteCount), byteCount, "Byte count must be non-negative.");
        if (byteCount == 0) return 0;
        return (nint)NativeMemory.AlignedAlloc((nuint)byteCount, 64);
    }

    /// <summary>
    /// Q8_0 block size in bytes — 2-byte F16 scale + 32 sbytes. Matches the
    /// GGUF on-disk Q8_0 layout and the
    /// <c>DotLLM.Cpu.Kernels.MatMul</c> kernel format.
    /// </summary>
    public const int Q8_0BlockBytes = QuantFormat.Q8_0BlockBytes;

    /// <summary>Number of F32 elements per Q8_0 block.</summary>
    public const int Q8_0GroupSize = QuantFormat.LegacyGroupSize;

    /// <summary>
    /// Returns the Q8_0 byte size for a row of <paramref name="elements"/>
    /// F32 values. Throws when the row is not a multiple of
    /// <see cref="Q8_0GroupSize"/>.
    /// </summary>
    public static long Q8_0ByteSize(long elements)
    {
        if (elements < 0)
            throw new ArgumentOutOfRangeException(nameof(elements), elements, "Element count must be non-negative.");
        if (elements % Q8_0GroupSize != 0)
            throw new ArgumentException(
                $"Q8_0 requires element count multiple of {Q8_0GroupSize}, got {elements}.",
                nameof(elements));
        return (elements / Q8_0GroupSize) * Q8_0BlockBytes;
    }

    /// <summary>
    /// Phase 4d.6 — set when the runtime has eagerly built the
    /// <see cref="LoraLayerWeights.ATransposedHandle"/> for every layer-proj
    /// pair this adapter targets. Lets callers (e.g.
    /// <c>DotLLM.Cpu.Kernels.LoraStage2.PrewarmAdapter</c>) early-exit on
    /// repeat invocation — important because the prewarm hook lives on the
    /// per-token <c>IModel.Forward(...)</c> path and any per-call work would
    /// dominate decode-batch=1 throughput.
    /// </summary>
    public bool IsStage2FastPathPrewarmed { get; private set; }

    /// <summary>
    /// Sets <see cref="IsStage2FastPathPrewarmed"/> to <c>true</c>. Called
    /// by the runtime after a successful prewarm walk completes.
    /// </summary>
    public void MarkStage2FastPathPrewarmed()
    {
        IsStage2FastPathPrewarmed = true;
    }

    /// <summary>
    /// Phase 4d.6 — installs a transposed-A handle on the cached
    /// <see cref="LoraLayerWeights"/> entry for <paramref name="layerIndex"/> /
    /// <paramref name="projName"/>. Idempotent: if a handle is already
    /// installed the new one is freed and the existing one is returned. The
    /// adapter takes ownership and frees the buffer at <see cref="Dispose"/>.
    /// </summary>
    /// <remarks>
    /// Used by the runtime LoRA dispatch to lazily materialise the
    /// outer-product stage-2 fast path's <c>[rank, outputDim]</c> A layout
    /// without forcing every adapter loader to pre-compute it.
    /// </remarks>
    /// <returns>
    /// The cached transposed-A handle (either the freshly installed one or
    /// the pre-existing one). Returns <c>0</c> when no entry exists for
    /// <c>(layerIndex, projName)</c>.
    /// </returns>
    public nint InstallATransposedHandle(int layerIndex, string projName, nint aTransposed)
    {
        ArgumentException.ThrowIfNullOrEmpty(projName);
        var key = (layerIndex, projName);

        lock (_lock)
        {
            if (Volatile.Read(ref _disposed))
            {
                if (aTransposed != 0) NativeMemory.AlignedFree((void*)aTransposed);   // it would never be freed: the adapter's buffers are gone
                ThrowIfDisposed();
            }
            if (!_layers.TryGetValue(key, out var w)) return 0;
            if (w.ATransposedHandle != 0)
            {
                // Already cached — discard the newly built one. This shouldn't
                // happen if callers check first, but keep the semantics clean.
                if (aTransposed != 0 && aTransposed != w.ATransposedHandle)
                    NativeMemory.AlignedFree((void*)aTransposed);
                return w.ATransposedHandle;
            }

            var updated = w with { ATransposedHandle = aTransposed };
            _layers[key] = updated;
            return aTransposed;
        }
    }

    /// <summary>True once <see cref="Dispose"/> ran: every accessor of the factors then throws <see cref="ObjectDisposedException"/>.</summary>
    public bool IsDisposed => Volatile.Read(ref _disposed);

    private void ThrowIfDisposed()
    {
        if (Volatile.Read(ref _disposed))
            throw new ObjectDisposedException(nameof(LoraAdapter),
                $"LoRA adapter '{Name}' was disposed (unloaded); a forward that still carries it must fail rather than run the base model (#2143).");
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        Volatile.Write(ref _disposed, true);
        lock (_lock)
        {
            foreach (var w in _layers.Values)
            {
                if (w.AHandle != 0) NativeMemory.AlignedFree((void*)w.AHandle);
                if (w.BHandle != 0) NativeMemory.AlignedFree((void*)w.BHandle);
                if (w.ATransposedHandle != 0) NativeMemory.AlignedFree((void*)w.ATransposedHandle);
                if (w.MagnitudeHandle != 0) NativeMemory.AlignedFree((void*)w.MagnitudeHandle);
            }
            _layers.Clear();

            if (_regionLayers is not null)
            {
                foreach (var w in _regionLayers.Values)
                {
                    if (w.AHandle != 0) NativeMemory.AlignedFree((void*)w.AHandle);
                    if (w.BHandle != 0) NativeMemory.AlignedFree((void*)w.BHandle);
                    if (w.ATransposedHandle != 0) NativeMemory.AlignedFree((void*)w.ATransposedHandle);
                    if (w.MagnitudeHandle != 0) NativeMemory.AlignedFree((void*)w.MagnitudeHandle);
                }
                _regionLayers.Clear();
            }
            if (_vision is not null)
            {
                foreach (var w in _vision.Values)
                {
                    if (w.AHandle != 0) NativeMemory.AlignedFree((void*)w.AHandle);
                    if (w.BHandle != 0) NativeMemory.AlignedFree((void*)w.BHandle);
                }
                _vision.Clear();
            }
        }
    }
}
