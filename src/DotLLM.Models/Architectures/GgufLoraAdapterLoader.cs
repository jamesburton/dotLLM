using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Loads a llama.cpp-format LoRA adapter GGUF (<c>general.type = adapter</c>, <c>adapter.type = lora</c>, <c>adapter.lora.alpha</c> (the underscore spelling is a fallback),
/// tensors <c>blk.N.&lt;site&gt;.weight.lora_a</c> / <c>.lora_b</c>) into a runtime <see cref="LoraAdapter"/> (issue #2097). The factors are copied
/// verbatim (no merge into the base weights, no widening): GGUF <c>lora_a</c> is <c>[in, rank]</c> = dotLLM's <c>B</c> (<c>[rank, in]</c> row-major) and
/// <c>lora_b</c> is <c>[rank, out]</c> = dotLLM's <c>A</c> (<c>[out, rank]</c> row-major). The scale is <c>alpha / rank</c> like llama.cpp, with the rank of each tensor
/// (tensors may differ in rank, #2172: llama.cpp reads it from each <c>lora_b</c>; the converter ignores rsLoRA and the PEFT patterns, so nothing of them is in the file).
/// </summary>
public static unsafe class GgufLoraAdapterLoader
{
    /// <summary>True when <paramref name="path"/> is a file (not a PEFT directory).</summary>
    public static bool IsGgufAdapterPath(string path) => File.Exists(path) && path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);

    private static void NarrowToF16(float* src, Half* dst, long n, string path, (int Layer, string Proj) site)
    {
        for (long i = 0; i < n; i++)
        {
            float v = src[i];
            if (Math.Abs(v) > 65504f) throw new InvalidDataException($"LoRA adapter '{path}': layer {site.Layer} '{site.Proj}' has a factor value {v} outside the F16 range.");
            dst[i] = (Half)v;
        }
    }

    /// <summary>Loads a PEFT directory or a GGUF adapter file, whichever <paramref name="path"/> names.</summary>
    public static LoraAdapter LoadAny(string name, string path, ModelConfig? baseConfig)
        => IsGgufAdapterPath(path) ? Load(name, path, baseConfig) : PeftAdapterLoader.LoadFromDirectory(name, path, baseConfig);

    /// <summary>
    /// <see cref="MapSite(string, string?)"/> with the Nemotron-H family (#2143): <c>ssm_in</c> / <c>ssm_out</c> are the Mamba2 projections (<c>in_proj</c> / <c>out_proj</c>, not the Qwen3.5 GDN names),
    /// the router is <c>ffn_gate_inp</c>, the shared expert <c>ffn_{up,down}_shexp</c> and the LatentMoE projections <c>ffn_latent_{down,up}</c>.
    /// </summary>
    internal static string? MapSiteNemotronH(string site) => site switch
    {
        "ssm_in" => "in_proj", "ssm_out" => "out_proj",
        "attn_q" => "q_proj", "attn_k" => "k_proj", "attn_v" => "v_proj", "attn_output" => "o_proj",
        "ffn_up" => "up_proj", "ffn_down" => "down_proj",
        "ffn_gate_inp" => NemotronHLora.Router,
        "ffn_up_shexp" => NemotronHLora.SharedUp, "ffn_down_shexp" => NemotronHLora.SharedDown,
        "ffn_latent_down" => NemotronHLora.LatentDown, "ffn_latent_up" => NemotronHLora.LatentUp,
        _ => null,
    };


    /// <summary>
    /// Maps a llama.cpp LoRA site name to the runtime site, by model family: Inkling 2 (#2143) has its own site names, and <c>attn_gate</c> there is the attention OUTPUT gate (<c>gate_attn</c>), not the Qwen3.5 GDN
    /// <c>in_proj_z</c> the generic map assigns it. llama.cpp names (<c>inkling2.cpp</c>): attn_q/k/v/output, attn_gate, attn_sink_proj, attn_rel, attn_k_conv_proj / attn_v_conv_proj, ffn_gate_inp,
    /// loop_{q,k,v,ffn}_ctrl_{down,gain,forget}.
    /// </summary>
    internal static string? MapSite(string site, string? adapterArchitecture = null)
    {
        if (adapterArchitecture is "inkling2" or "inkling2_loop")
        {
            switch (site)
            {
                case "attn_q": return "q_proj";
                case "attn_k": return "k_proj";
                case "attn_v": return "v_proj";
                case "attn_output": return "o_proj";
                case "attn_gate": return "gate_attn";
                case "attn_sink_proj": return "attn_sink_proj";
                case "attn_rel": return "rel_proj";
                case "attn_k_conv_proj": return "k_conv_proj";
                case "attn_v_conv_proj": return "v_conv_proj";
                case "ffn_gate_inp": return "mlp.gate";
            }
            if (site.Split('_') is ["loop", var kind and ("q" or "k" or "v" or "ffn"), "ctrl", var mat and ("down" or "gain" or "forget")])
                return $"controllers.{kind switch { "q" => "attn", "ffn" => "mlp", _ => kind }}.{mat}_weight";
            return null;
        }
        return MapGeneric(site, adapterArchitecture);
    }

    private static string? MapGeneric(string site, string? adapterArchitecture) => site switch
    {
        // LFM2 / LFM2-MoE / LFM3 (#2167): the short-conv projections, and LFM3's per-head attention gate (distinct from the Qwen3.5 attn_gate = GDN in_proj_z).
        "shortconv.in_proj" => "in_proj",
        "shortconv.out_proj" => "out_proj",
        "attn_gate" when adapterArchitecture is "lfm3" or "muse-glimmer" => "attn_gate",   // muse-glimmer (#2418): the gated-attention gate, not the GDN in_proj_z
        "attn_q" => "q_proj",
        "attn_k" => "k_proj",
        "attn_v" => "v_proj",
        "attn_output" => "o_proj",
        "attn_qkv" => "in_proj_qkv",
        "attn_gate" => "in_proj_z",
        "ssm_alpha" => "in_proj_a",
        "ssm_beta" => "in_proj_b",
        "ssm_out" => "out_proj",
        "ffn_gate" => "gate_proj",
        "ffn_up" => "up_proj",
        "ffn_down" => "down_proj",
        // MoE (llama-arch.cpp tensor names; the LFM2-MoE router and routed experts use the same names, #2210): router, shared-expert gate vector, shared expert, and the STACKED routed experts (expanded per expert at load).
        "ffn_gate_inp" => Qwen3MoeHybridLora.RouterSite,
        "ffn_gate_inp_shexp" => Qwen3MoeHybridLora.SharedGateVectorSite,
        "ffn_gate_shexp" => Qwen3MoeHybridLora.SharedGateProj,
        "ffn_up_shexp" => Qwen3MoeHybridLora.SharedUpProj,
        "ffn_down_shexp" => Qwen3MoeHybridLora.SharedDownProj,
        "ffn_gate_exps" => StackedExperts + "gate_proj",
        "ffn_up_exps" => StackedExperts + "up_proj",
        "ffn_down_exps" => StackedExperts + "down_proj",
        _ => null,
    };

    private const string FusedQkvKey = "Wqkv";
    /// <summary>
    /// Olala (#1984, <see cref="OlalaLoraSites"/>): the runtime site names ARE the GGUF tensor names (<c>ssm_in</c>, <c>attn_q</c>, <c>ffn_gate_inp</c>, ...), so the mapping is the identity for every dense site.
    /// A routed-expert adapter has no GGUF spelling here (the experts are a fused 3-D tensor, <c>ffn_up_exps</c>, and the runtime sites are per expert, <c>ffn_up_exps.{j}</c>): the fused tensor is reported as unsupported.
    /// </summary>
    /// <summary>
    /// Mistral 5 Nano (<c>nemochonk</c>, #2477, <see cref="NemoChonkLoraSites"/>): the runtime site names ARE the GGUF tensor names, so the mapping is the identity for every
    /// dense site (including the dotted <c>indexer.*</c> ones). The routed experts come as llama.cpp's stacked <c>ffn_up_exps</c> / <c>ffn_down_exps</c> pairs
    /// (<c>convert_lora_to_gguf.py</c> stacks the per-expert factors) and are expanded into the per-expert sites <c>ffn_up_exps.{j}</c> / <c>ffn_down_exps.{j}</c>.
    /// </summary>
    internal static string? MapSiteNemoChonk(string site) => site switch
    {
        "ffn_up_exps" => StackedExperts + "up_proj",
        "ffn_down_exps" => StackedExperts + "down_proj",
        _ => NemoChonkLoraSites.DenseSites.Contains(site) ? site : null,
    };

    /// <summary>The per-expert site of expert <paramref name="e"/> of a stacked key (<c>mlp.experts.{e}.{kind}</c>; nemochonk names its expert sites after the GGUF bank).</summary>
    private static string ExpertSite(string stackedKey, int e, bool nemoChonk)
    {
        string kind = stackedKey[StackedExperts.Length..];
        if (!nemoChonk) return $"mlp.experts.{e}.{kind}";
        return kind switch
        {
            "up_proj" => NemoChonkLoraSites.ExpertUpPrefix + e.ToString(System.Globalization.CultureInfo.InvariantCulture),
            "down_proj" => NemoChonkLoraSites.ExpertDownPrefix + e.ToString(System.Globalization.CultureInfo.InvariantCulture),
            _ => throw new NotSupportedException($"nemochonk has no '{kind}' expert projection (its experts are up -> clamped ReLU^2 -> down)."),
        };
    }

    internal static string? MapSiteOlala(string site)
        => site.IndexOf('.', StringComparison.Ordinal) < 0 && OlalaLoraSites.Classify(site) != OlalaLoraSites.SiteKind.None ? site : null;

    /// <summary>Prefix of the pseudo site a stacked <c>ffn_{gate,up,down}_exps</c> tensor is keyed under before it is expanded into <c>mlp.experts.{j}.{kind}</c> entries.</summary>
    private const string StackedExperts = "mlp.experts.*.";

    /// <summary>
    /// Maps an mmproj tensor name (<c>v.blk.3.attn_qkv.weight</c>, <c>mm.0.weight</c>, <c>v.patch_embd.weight</c>, <c>v.patch_embd.weight.1</c>) to a vision LoRA
    /// site (<see cref="VisionLoraSites"/>); false for any other tensor (position embeddings, norms, biases, CLS), which stays a named refusal.
    /// </summary>
    internal static bool TryMapVisionSite(string tensor, out int index, out string site)
    {
        index = 0; site = "";
        if (tensor == "v.patch_embd.weight") { site = VisionLoraSites.PatchEmbd; return true; }
        if (tensor == "v.patch_embd.weight.1") { site = VisionLoraSites.PatchEmbd1; return true; }
        if (tensor.StartsWith("mm.", StringComparison.Ordinal) && tensor.EndsWith(".weight", StringComparison.Ordinal))
        {
            string s = tensor[..^7];
            if (s is VisionLoraSites.Mm0 or VisionLoraSites.Mm1 or VisionLoraSites.Mm2) { site = s; return true; }
            return false;
        }
        if (tensor.StartsWith("v.blk.", StringComparison.Ordinal) && tensor.EndsWith(".weight", StringComparison.Ordinal))
        {
            string rest = tensor[6..^7];
            int dot = rest.IndexOf('.');
            if (dot <= 0 || !int.TryParse(rest.AsSpan(0, dot), out index) || index < 0) return false;
            string s = rest[(dot + 1)..];
            if (!VisionLoraSites.IsBlockSite(s)) return false;
            site = s;
            return true;
        }
        return false;
    }

    /// <summary>Loads the adapter GGUF at <paramref name="path"/>.</summary>
    /// <exception cref="NotSupportedException">The file is not a LoRA adapter, has a tensor that is neither a text site nor a vision-tower / projector linear site (position embeddings, norms, biases).</exception>
    /// <param name="name">Adapter name.</param>
    /// <param name="path">The adapter GGUF.</param>
    /// <param name="baseConfig">The base the adapter will run on: q/k rows are converted to its order (#2200). Shape checks are the model's. On a Mamba-3 base (#2164) llama.cpp's <c>blk.N.ssm_in</c> maps to <c>in_proj</c> (<c>ssm_out</c> already maps to <c>out_proj</c> everywhere); without a Mamba-3 config <c>ssm_in</c> is refused as before.</param>
    /// <param name="narrowF32ToF16">
    /// Store F32 factors as F16 (precision rule 1; the kernels widen per call, F32 accumulate). A value outside the F16 range is refused. Pass false only for a measurement control.
    /// </param>
    public static LoraAdapter Load(string name, string path, ModelConfig? baseConfig = null, bool narrowF32ToF16 = true)
    {
        using var file = GgufFile.Open(path);
        var md = file.Metadata;
        if (md.GetStringOrDefault("general.type", "") != "adapter" || md.GetStringOrDefault("adapter.type", "") != "lora")
            throw new NotSupportedException($"'{path}' is not a LoRA adapter GGUF (general.type = adapter, adapter.type = lora expected).");
        // llama.cpp writes and reads "adapter.lora.alpha" (gguf-py Keys.Adapter.LORA_ALPHA, llama-adapter.cpp); the underscore spelling is accepted as a fallback.
        // A present non-zero value is honoured as is (negative included: scale = alpha / rank). llama.cpp computes `alpha ? scale * alpha / rank : scale`, so an absent key or an alpha of 0 means scale 1.
        // Deliberate difference: llama.cpp ignores the underscore key "adapter.lora_alpha"; we honour it, so a rank-r file that only has that key gets alpha/rank from us and 1 from llama.cpp.
        bool hasAlpha = md.TryGetValue("adapter.lora.alpha", out _) || md.TryGetValue("adapter.lora_alpha", out _);
        float alpha = md.TryGetValue("adapter.lora.alpha", out _) ? md.GetFloat32("adapter.lora.alpha") : md.GetFloat32OrDefault("adapter.lora_alpha", 0f);

        // The adapter file names the architecture it was trained for (llama.cpp writes general.architecture); the server loads adapters with no base config, so this must not depend on one (#2167).
        string adapterArch = md.GetStringOrDefault("general.architecture", "");
        if (adapterArch.Length == 0 && baseConfig is not null) adapterArch = baseConfig.Architecture == DotLLM.Core.Configuration.Architecture.Lfm3 ? "lfm3" : "";
        // Inkling 2 (#2143): a supplied base config wins over the adapter file's own architecture.
        if (baseConfig is not null)
            adapterArch = baseConfig.Architecture == DotLLM.Core.Configuration.Architecture.Inkling2 ? "inkling2" : adapterArch is "inkling2" or "inkling2_loop" ? "" : adapterArch;
        bool nemotronH = baseConfig?.Architecture is DotLLM.Core.Configuration.Architecture.NemotronH or DotLLM.Core.Configuration.Architecture.NemotronHMoe || adapterArch is "nemotron_h" or "nemotron_h_moe";   // #2143: ssm_in / ssm_out are the Mamba2 projections here
        bool nemoChonk = baseConfig?.NemoChonk is not null || (baseConfig is null && adapterArch == "nemochonk");   // #2477
        var pairs = new Dictionary<(int Layer, string Proj), (GgufTensorDescriptor A, GgufTensorDescriptor? B)>();
        GgufTensorDescriptor? embdA = null, embdB = null;   // token_embd: lora_a is TRANSPOSED by the converter ([vocab, rank] row-major), see below
        var visionPairs = new Dictionary<(int Index, string Site), (GgufTensorDescriptor A, GgufTensorDescriptor? B)>();
        var unsupported = new List<string>();
        foreach (var t in file.Tensors)
        {
            string n = t.Name;
            bool isA = n.EndsWith(".lora_a", StringComparison.Ordinal);
            bool isB = n.EndsWith(".lora_b", StringComparison.Ordinal);
            if (!isA && !isB) { unsupported.Add(n); continue; }
            if (n.StartsWith("v.", StringComparison.Ordinal) || n.StartsWith("mm.", StringComparison.Ordinal) || n.StartsWith("vision", StringComparison.Ordinal)
                || n.StartsWith("clip.", StringComparison.Ordinal) || n.StartsWith("visual.", StringComparison.Ordinal))
            {
                // Vision-tower / projector factors (#2170): <mmproj tensor name>.lora_a / .lora_b, named by analogy with the mmproj tensors (llama.cpp has no vision LoRA).
                if (!TryMapVisionSite(n[..^7], out int vIndex, out string vSite)) { unsupported.Add(n); continue; }
                var vkey = (vIndex, vSite);
                visionPairs.TryGetValue(vkey, out var vcur);
                visionPairs[vkey] = isA ? (t, vcur.B) : (vcur.A, t);
                continue;
            }
            string stem = n[..^7];   // drop ".lora_a" / ".lora_b"
            if (!stem.EndsWith(".weight", StringComparison.Ordinal)) { unsupported.Add(n); continue; }
            stem = stem[..^7];
            // Model-level sites (#2173): llama.cpp names the LM head "output" (an ordinary [hidden, rank] / [rank, vocab] pair) and the embedding "token_embd".
            if (stem == "output") { var okey = (LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite); pairs.TryGetValue(okey, out var ocur); pairs[okey] = isA ? (t, ocur.B) : (ocur.A, t); continue; }
            if (stem == "token_embd") { if (isA) embdA = t; else embdB = t; continue; }
            if (!stem.StartsWith("blk.", StringComparison.Ordinal)) { unsupported.Add(n); continue; }
            int dot = stem.IndexOf('.', 4);
            if (dot < 0 || !int.TryParse(stem.AsSpan(4, dot - 4), out int layer)) { unsupported.Add(n); continue; }
            string site = stem[(dot + 1)..];
            // nomic-bert's fused attn_qkv adapter is the encoder's q|k|v (not a Gated-DeltaNet in_proj_qkv): split into the three per-projection entries (#2163).
            string? proj = site == "attn_qkv" && baseConfig is { Architecture: DotLLM.Core.Configuration.Architecture.NomicBert or DotLLM.Core.Configuration.Architecture.NomicBertMoe } ? FusedQkvKey
                : baseConfig?.Mamba3Config is not null && site == "ssm_in" ? "in_proj"   // #2164: Mamba-3's fused in_proj under llama.cpp's mamba naming
                : baseConfig?.Olala is not null ? MapSiteOlala(site)
                : nemoChonk ? MapSiteNemoChonk(site)
                : nemotronH ? MapSiteNemotronH(site) : MapSite(site, adapterArch);
            if (proj is null) { unsupported.Add(n); continue; }
            var key = (layer, proj);
            pairs.TryGetValue(key, out var cur);
            pairs[key] = isA ? (t, cur.B) : (cur.A, t);
        }
        if (unsupported.Count > 0)
            throw new NotSupportedException(
                $"LoRA adapter '{path}' has tensors the runtime cannot apply: {string.Join(", ", unsupported.Take(5))}{(unsupported.Count > 5 ? ", ..." : "")}.");
        if (embdA is null != embdB is null)
            throw new InvalidDataException($"LoRA adapter '{path}': token_embd has only one of lora_a / lora_b.");
        if (pairs.Count == 0 && embdA is null && visionPairs.Count == 0) throw new NotSupportedException($"LoRA adapter '{path}' has no LoRA tensors.");

        int rank = 0;
        foreach (var (key, p) in pairs)
        {
            if (p.A.Name is null || p.B is null)
                throw new InvalidDataException($"LoRA adapter '{path}': layer {key.Layer} '{key.Proj}' has only one of lora_a / lora_b.");
            bool stacked = key.Proj.StartsWith(StackedExperts, StringComparison.Ordinal);
            // A stacked expert tensor is torch.stack of the per-expert PEFT factors (convert_lora_to_gguf.py, dim 0): torch lora_a [E, r, in] / lora_b [E, out, r], i.e. ggml [in, r, E] / [r, out, E].
            if (stacked && (p.A.Shape.Rank != 3 || p.B.Value.Shape.Rank != 3 || p.A.Shape[2] != p.B.Value.Shape[2]))
                throw new InvalidDataException($"LoRA adapter '{path}': layer {key.Layer} '{key.Proj}' is a stacked expert tensor and needs 3-D lora_a [in, rank, experts] / lora_b [rank, out, experts] (got {p.A.Shape} / {p.B.Value.Shape}).");
            if (!stacked && (p.A.Shape.Rank != 2 || p.B.Value.Shape.Rank != 2))
                throw new InvalidDataException($"LoRA adapter '{path}': layer {key.Layer} '{key.Proj}' expects 2-D factors (got {p.A.Shape} / {p.B.Value.Shape}).");
            int r = p.A.Shape[1];
            if (p.B.Value.Shape[0] != r)
                throw new InvalidDataException($"LoRA adapter '{path}': layer {key.Layer} '{key.Proj}' rank mismatch (lora_a {p.A.Shape}, lora_b {p.B.Value.Shape}).");
            // Ranks may differ per tensor (#2172): llama.cpp reads the rank from each lora_b (llama-adapter.h get_scale: `rank = b->ne[0]`), so the scale is alpha / THIS tensor's rank.
            // The adapter-level rank is the maximum; a site of another rank carries its own rank and scale.
            if (r > rank) rank = r;
        }
        foreach (var (vk, vp) in visionPairs)
        {
            string vlabel = $"vision {VisionLoraSites.TensorName(vk.Index, vk.Site)}";
            if (vp.A.Name is null || vp.B is null)
                throw new InvalidDataException($"LoRA adapter '{path}': {vlabel} has only one of lora_a / lora_b.");
            if (vp.A.Shape.Rank != 2 || vp.B.Value.Shape.Rank != 2)
                throw new InvalidDataException($"LoRA adapter '{path}': {vlabel} expects 2-D factors (got {vp.A.Shape} / {vp.B.Value.Shape}).");
            int vr = vp.A.Shape[1];
            if (vp.B.Value.Shape[0] != vr)
                throw new InvalidDataException($"LoRA adapter '{path}': {vlabel} rank mismatch (lora_a {vp.A.Shape}, lora_b {vp.B.Value.Shape}).");
            if (vr > rank) rank = vr;   // per-site rank like every other site (#2172): the adapter rank is the maximum
        }
        // The embedding site (#2173) carries its own rank like every other site (#2172): it counts toward the maximum, and AddTokenEmbedding marks its SiteRank / SiteScale.
        int embRank = 0;
        if (embdA is { } ea)
        {
            // converter: `lora_a = lora_a.T` for token_embd (llm_build_inp_embd gathers rows of it): ggml lora_a [rank, vocab] (torch [vocab, rank]), lora_b [rank, hidden].
            embRank = ea.Shape[0];
            if (embdB!.Value.Shape[0] != embRank)
                throw new InvalidDataException($"LoRA adapter '{path}': token_embd rank mismatch (lora_a {ea.Shape}, lora_b {embdB.Value.Shape}).");
            if (embRank > rank) rank = embRank;
        }
        // No alpha key, or alpha 0 -> scale 1 at every site (llama.cpp: `alpha ? scale * alpha / rank : scale`).
        bool unitScale = !hasAlpha || alpha == 0f;
        float alpha0 = alpha;
        float adapterAlpha = unitScale ? rank : alpha;   // adapter-level Alpha / Rank: the scale of the largest-rank sites
        alpha = adapterAlpha;

        var targets = pairs.Keys.SelectMany(k => k.Proj == FusedQkvKey ? new[] { "q_proj", "k_proj", "v_proj" } : new[] { k.Proj.StartsWith(StackedExperts, StringComparison.Ordinal) ? (nemoChonk ? (k.Proj.EndsWith("up_proj", StringComparison.Ordinal) ? "ffn_up_exps" : "ffn_down_exps") : "mlp.experts." + k.Proj[StackedExperts.Length..]) : k.Proj }).Concat(embdA is null ? [] : [LoraAdapter.EmbedTokensSite]).Distinct().OrderBy(s => s, StringComparer.Ordinal).ToArray();
        var adapter = new LoraAdapter(name, rank, alpha, targets);
        try
        {
            foreach (var (key, p) in pairs.OrderBy(k => k.Key.Layer).ThenBy(k => k.Key.Proj, StringComparer.Ordinal))
            {
                var (aDesc, bDesc) = (p.A, p.B!.Value);
                if (aDesc.QuantizationType != bDesc.QuantizationType)
                    throw new NotSupportedException($"LoRA adapter '{path}': layer {key.Layer} '{key.Proj}' mixes factor types {aDesc.QuantizationType}/{bDesc.QuantizationType}.");
                LoraWeightDType dt = aDesc.QuantizationType switch
                {
                    QuantizationType.F32 => LoraWeightDType.F32,
                    QuantizationType.F16 => LoraWeightDType.F16,
                    QuantizationType.BF16 => LoraWeightDType.BF16,
                    _ => throw new NotSupportedException($"LoRA adapter '{path}': factor type {aDesc.QuantizationType} is not supported (F32, F16 or BF16)."),
                };
                bool narrow = narrowF32ToF16 && dt == LoraWeightDType.F32;
                if (narrow) dt = LoraWeightDType.F16;
                int esz = dt == LoraWeightDType.F32 ? 4 : 2;
                int inDim = aDesc.Shape[0], outDim = bDesc.Shape[1];
                bool stacked = key.Proj.StartsWith(StackedExperts, StringComparison.Ordinal);
                int count = stacked ? aDesc.Shape[2] : 1;
                // This tensor's OWN rank (#2172), never the adapter-level (maximum) rank: a stacked-expert slab, its byte offsets and every per-expert entry are sized and marked from it.
                int siteRank = aDesc.Shape[1];
                long aElemsOne = (long)inDim * siteRank, bElemsOne = (long)outDim * siteRank;
                bool ownRank = siteRank != rank;
                float siteScale = ownRank ? (unitScale ? 1f : alpha0 / siteRank) : float.NaN;
                for (int e = 0; e < count; e++)
                {
                    string proj = stacked ? ExpertSite(key.Proj, e, nemoChonk) : key.Proj;
                    long aBytes = aElemsOne * esz;      // dotLLM B [rank, in]
                    long bBytes = bElemsOne * esz;      // dotLLM A [out, rank]
                    nint bH = (nint)NativeMemory.AlignedAlloc((nuint)aBytes, 64);
                    nint aH = (nint)NativeMemory.AlignedAlloc((nuint)bBytes, 64);
                    try
                    {
                        nint srcA = file.TensorDataPointer(aDesc), srcB = file.TensorDataPointer(bDesc);
                        // expert e is the e-th contiguous slab of the stacked tensor (the source element size is that of the file, F32 unless it was F16/BF16).
                        int srcEsz = dt == LoraWeightDType.F32 || narrow ? 4 : 2;
                        srcA += (nint)(e * aElemsOne * srcEsz);
                        srcB += (nint)(e * bElemsOne * srcEsz);
                        if (narrow)
                        {
                            NarrowToF16((float*)srcA, (Half*)bH, aElemsOne, path, (key.Layer, proj));
                            NarrowToF16((float*)srcB, (Half*)aH, bElemsOne, path, (key.Layer, proj));
                        }
                        else
                        {
                            Buffer.MemoryCopy((void*)srcA, (void*)bH, aBytes, aBytes);
                            Buffer.MemoryCopy((void*)srcB, (void*)aH, bBytes, bBytes);
                        }
                        if (key.Proj == FusedQkvKey)
                        {
                            PeftAdapterLoader.AddFusedQkv(adapter, key.Layer, aH, bH, siteRank, inDim, outDim, dt, ownRank ? siteRank : 0, siteScale);
                            NativeMemory.AlignedFree((void*)aH);
                            NativeMemory.AlignedFree((void*)bH);
                        }
                        else
                            adapter.AddLayerWeights(key.Layer, proj, new LoraLayerWeights(aH, bH, inDim, outDim, dt,
                                SiteRank: ownRank ? siteRank : 0, SiteScale: siteScale));
                    }
                    catch
                    {
                        NativeMemory.AlignedFree((void*)aH);
                        NativeMemory.AlignedFree((void*)bH);
                        throw;
                    }
                }
            }
            foreach (var (vk, vp) in visionPairs.OrderBy(k => k.Key.Index).ThenBy(k => k.Key.Site, StringComparer.Ordinal))
                AddVisionPair(adapter, path, file, vk.Index, vk.Site, vp.A, vp.B!.Value, rank, unitScale, alpha0, narrowF32ToF16);
        }
        catch
        {
            adapter.Dispose();
            throw;
        }
        try
        {
            if (embdA is { } ea2) AddTokenEmbedding(adapter, path, file, ea2, embdB!.Value, embRank, rank, unitScale, alpha0, narrowF32ToF16);
        }
        catch
        {
            adapter.Dispose();
            throw;
        }

        // convert_lora_to_gguf.py permutes q/k lora_b for the architectures whose base it permutes; put the rows in the order of the base we run on
        // (#2200: e.g. a llama adapter GGUF on a safetensors Llama base is inverse-permuted back to Hugging Face order).
        try
        {
            var source = LlamaCppQkRowPermutation.IsPermutingGgufArchitecture(md.GetStringOrDefault("general.architecture", ""))
                ? LoraQkRowOrder.LlamaCppPermuted : LoraQkRowOrder.HuggingFace;
            LlamaCppQkRowPermutation.ConvertToBaseOrder(adapter, source, baseConfig,
                (layer, proj, region) => region == LoraRegion.Any && pairs.TryGetValue((layer, proj), out var p) && p.B is { } b
                    ? b.Shape.ElementCount : null);
        }
        catch
        {
            adapter.Dispose();
            throw;
        }
        return adapter;
    }

    /// <summary>One vision-tower / projector factor pair (#2170) into the adapter, with its own rank and scale like every text site (#2172).</summary>
    private static void AddVisionPair(LoraAdapter adapter, string path, GgufFile file, int index, string site, GgufTensorDescriptor aDesc, GgufTensorDescriptor bDesc,
        int adapterRank, bool unitScale, float alpha0, bool narrowF32ToF16)
    {
        string label = $"vision {VisionLoraSites.TensorName(index, site)}";
        if (aDesc.QuantizationType != bDesc.QuantizationType)
            throw new NotSupportedException($"LoRA adapter '{path}': {label} mixes factor types {aDesc.QuantizationType}/{bDesc.QuantizationType}.");
        LoraWeightDType dt = aDesc.QuantizationType switch
        {
            QuantizationType.F32 => LoraWeightDType.F32,
            QuantizationType.F16 => LoraWeightDType.F16,
            QuantizationType.BF16 => LoraWeightDType.BF16,
            _ => throw new NotSupportedException($"LoRA adapter '{path}': factor type {aDesc.QuantizationType} is not supported (F32, F16 or BF16)."),
        };
        bool narrow = narrowF32ToF16 && dt == LoraWeightDType.F32;
        if (narrow) dt = LoraWeightDType.F16;
        int esz = dt == LoraWeightDType.F32 ? 4 : 2;
        int inDim = aDesc.Shape[0], outDim = bDesc.Shape[1], siteRank = aDesc.Shape[1];
        long aElems = (long)inDim * siteRank, bElems = (long)outDim * siteRank;
        nint bH = (nint)NativeMemory.AlignedAlloc((nuint)(aElems * esz), 64);   // dotLLM B [rank, in]
        nint aH = (nint)NativeMemory.AlignedAlloc((nuint)(bElems * esz), 64);   // dotLLM A [out, rank]
        try
        {
            if (narrow)
            {
                NarrowToF16((float*)file.TensorDataPointer(aDesc), (Half*)bH, aElems, path, (index, site));
                NarrowToF16((float*)file.TensorDataPointer(bDesc), (Half*)aH, bElems, path, (index, site));
            }
            else
            {
                Buffer.MemoryCopy((void*)file.TensorDataPointer(aDesc), (void*)bH, aElems * esz, aElems * esz);
                Buffer.MemoryCopy((void*)file.TensorDataPointer(bDesc), (void*)aH, bElems * esz, bElems * esz);
            }
            bool ownRank = siteRank != adapterRank;
            adapter.AddVisionWeights(index, site, new LoraLayerWeights(aH, bH, inDim, outDim, dt,
                SiteRank: ownRank ? siteRank : 0, SiteScale: ownRank ? (unitScale ? 1f : alpha0 / siteRank) : float.NaN));
        }
        catch
        {
            NativeMemory.AlignedFree((void*)aH);
            NativeMemory.AlignedFree((void*)bH);
            throw;
        }
    }

    /// <summary>
    /// <c>token_embd.weight.lora_a/b</c> into the embedding site: lora_a is [vocab, rank] row-major (the converter transposes the PEFT <c>lora_embedding_A</c> [rank, vocab]); the site
    /// stores B (down) as [rank, vocab] like every other site, so the factor is transposed back here; lora_b is [hidden, rank] verbatim (A, up).
    /// </summary>
    private static void AddTokenEmbedding(LoraAdapter adapter, string path, GgufFile file, GgufTensorDescriptor a, GgufTensorDescriptor b, int rank, int adapterRank, bool unitScale, float alpha0, bool narrowF32ToF16)
    {
        if (a.QuantizationType != b.QuantizationType)
            throw new NotSupportedException($"LoRA adapter '{path}': token_embd mixes factor types {a.QuantizationType}/{b.QuantizationType}.");
        LoraWeightDType dt = a.QuantizationType switch
        {
            QuantizationType.F32 => LoraWeightDType.F32,
            QuantizationType.F16 => LoraWeightDType.F16,
            QuantizationType.BF16 => LoraWeightDType.BF16,
            _ => throw new NotSupportedException($"LoRA adapter '{path}': factor type {a.QuantizationType} is not supported (F32, F16 or BF16)."),
        };
        bool narrow = narrowF32ToF16 && dt == LoraWeightDType.F32;
        if (narrow) dt = LoraWeightDType.F16;
        int esz = dt == LoraWeightDType.F32 ? 4 : 2;
        int vocab = a.Shape[1], hidden = b.Shape[1];
        long bElems = (long)rank * vocab, aElems = (long)hidden * rank;
        nint bH = (nint)NativeMemory.AlignedAlloc((nuint)(bElems * esz), 64);
        nint aH = (nint)NativeMemory.AlignedAlloc((nuint)(aElems * esz), 64);
        try
        {
            byte* src = (byte*)file.TensorDataPointer(a);
            int srcEsz = dt == LoraWeightDType.F32 || narrow ? 4 : 2;
            for (long v = 0; v < vocab; v++)
                for (int k = 0; k < rank; k++)
                {
                    byte* from = src + ((long)v * rank + k) * srcEsz;
                    long to = (long)k * vocab + v;
                    if (narrow)
                    {
                        float f = *(float*)from;
                        if (Math.Abs(f) > 65504f) throw new InvalidDataException($"LoRA adapter '{path}': token_embd has a factor value {f} outside the F16 range.");
                        ((Half*)bH)[to] = (Half)f;
                    }
                    else Buffer.MemoryCopy(from, (byte*)bH + to * esz, esz, esz);
                }
            if (narrow) NarrowToF16((float*)file.TensorDataPointer(b), (Half*)aH, aElems, path, (LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite));
            else Buffer.MemoryCopy((void*)file.TensorDataPointer(b), (void*)aH, aElems * esz, aElems * esz);
            bool ownRank = rank != adapterRank;   // llama.cpp scales alpha / THIS tensor's rank (#2172), as for every other site
            adapter.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, new LoraLayerWeights(aH, bH, vocab, hidden, dt,
                SiteRank: ownRank ? rank : 0, SiteScale: ownRank ? (unitScale ? 1f : alpha0 / rank) : float.NaN));
        }
        catch
        {
            NativeMemory.AlignedFree((void*)aH);
            NativeMemory.AlignedFree((void*)bH);
            throw;
        }
    }
}
