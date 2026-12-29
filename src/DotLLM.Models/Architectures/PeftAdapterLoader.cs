using System.Buffers.Binary;
using System.Text.Json;
using System.Text.RegularExpressions;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.SafeTensors;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Loads a HuggingFace PEFT-format LoRA adapter directory into a
/// <see cref="LoraAdapter"/>. Supports the canonical layout:
/// <c>{root}/adapter_config.json</c> + <c>{root}/adapter_model.safetensors</c>.
/// </summary>
/// <remarks>
/// <para>
/// PEFT tensor naming (per <c>peft</c> ≥ 0.4): each LoRA factor is published
/// as <c>base_model.model.{layer_path}.{proj_name}.lora_A.weight</c> and
/// <c>...lora_B.weight</c>. PEFT also occasionally writes
/// <c>...lora_A.default.weight</c> when there are named adapter sub-trees;
/// the loader normalises both forms.
/// </para>
/// <para>
/// Plain LoRA, rsLoRA and DoRA (<c>use_dora=true</c>, #2171: <c>lora_magnitude_vector</c> per site) are supported, with PEFT's per-module <c>rank_pattern</c> /
/// <c>alpha_pattern</c> (#2172, see <see cref="PeftSiteRules"/>);
/// quantised adapter weights (F16 / BF16 / Q8_0) are decoded to F32 during
/// load (only F32, F16, BF16 implemented this commit — anything else throws).
/// </para>
/// </remarks>
public static unsafe partial class PeftAdapterLoader
{
    private static readonly Regex ProjectionPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?model\.(?:(?<enc>encoder\.language_model)\.|(?<dec>decoder)\.|language_model\.)?layers\.(?<layer>\d+)\.(?<scope>self_attn|mlp)\.(?<proj>q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>
    /// Qwen3.5 / 3.6 hybrid sites that are not plain <c>self_attn</c> / <c>mlp</c> projections (#2143): the Gated-DeltaNet projections
    /// <c>linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}</c>, the shared expert <c>mlp.shared_expert.{gate,up,down}_proj</c>, the router
    /// <c>mlp.gate</c> and the shared-expert gate vector <c>mlp.shared_expert_gate</c>. The captured <c>site</c> is the adapter site name the models use
    /// (<c>linear_attn.</c> stripped, see <see cref="DotLLM.Models.Architectures.Qwen3MoeHybridLora"/>). Anchored on the <c>.lora_</c> suffix so <c>mlp.gate</c> cannot match
    /// <c>mlp.gate_proj</c>. Real example (Qwen3.5-0.8B PEFT adapter): <c>base_model.model.model.language_model.layers.1.linear_attn.out_proj.lora_A.weight</c>.
    /// </summary>
    private static readonly Regex HybridSitePathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?model\.(?:language_model\.)?layers\.(?<layer>\d+)\.(?:linear_attn\.(?<gdn>in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|(?<other>mlp\.shared_expert\.(?:gate|up|down)_proj|mlp\.shared_expert_gate|mlp\.gate))\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>The fused Qwen3-Next projections (<c>in_proj_qkvz</c> / <c>in_proj_ba</c>): no dotLLM architecture consumes them (see <see cref="LoadTensors"/>).</summary>
    private static readonly Regex FusedGdnPathRegex = new(
        @"\.linear_attn\.(?:in_proj_qkvz|in_proj_ba)\.lora_",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>
    /// Nemotron-H / Nemotron-H MoE (<c>nvidia/NVIDIA-Nemotron-*</c>, #2143) LoRA tensors: modules live under <c>backbone.layers.N.mixer</c> (verified against the Nemotron-3-Nano index: <c>mixer.experts.{j}.up_proj</c>,
    /// <c>mixer.gate</c>); the Mamba2 / attention / dense FFN projections keep their names, the router <c>gate</c> is the site <c>mlp.gate</c>, <c>shared_experts.*</c> the shared expert and
    /// <c>fc1_latent_proj</c> / <c>fc2_latent_proj</c> the LatentMoE down / up projections. Every name was verified against the HF modeling code (<c>modeling_nemotron_h.py</c> of
    /// <c>nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB</c>: <c>NemotronHMoE.{experts, gate, shared_experts, fc1_latent_proj, fc2_latent_proj}</c>). The router <c>gate</c> is a
    /// <c>NemotronHTopkRouter</c> holding a raw <c>[experts, hidden]</c> parameter, not an <c>nn.Linear</c>: PEFT adapts it through <c>target_parameters</c>
    /// (<c>backbone.layers.N.mixer.gate.weight</c>), and for a 2-D parameter a ParamWrapper's factors are the ordinary <c>lora_A [r, hidden]</c> / <c>lora_B [experts, r]</c> pair under
    /// <c>mixer.gate.lora_{A,B}.weight</c>, so the same path matches (covered by a test whose adapter_config lists the parameter).
    /// </summary>
    private static readonly Regex NemotronHPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?(?:model\.)?backbone\.layers\.(?<layer>\d+)\.mixer\.(?<mod>in_proj|out_proj|q_proj|k_proj|v_proj|o_proj|up_proj|down_proj|gate|experts\.\d+\.(?:up|down)_proj|shared_experts\.(?:up|down)_proj|fc1_latent_proj|fc2_latent_proj)\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>The runtime site name of a Nemotron-H PEFT module path (the <c>mod</c> group of <see cref="NemotronHPathRegex"/>).</summary>
    internal static string NemotronHSiteName(string mod) => mod switch
    {
        "gate" => NemotronHLora.Router,
        "fc1_latent_proj" => NemotronHLora.LatentDown,
        "fc2_latent_proj" => NemotronHLora.LatentUp,
        "shared_experts.up_proj" => NemotronHLora.SharedUp,
        "shared_experts.down_proj" => NemotronHLora.SharedDown,
        _ => mod.StartsWith("experts.", StringComparison.Ordinal) ? "mlp." + mod : mod,   // in_proj, out_proj (also the Mamba-3 sites, #2164: ib-ssm/mamba3-370M-10BT uses the same backbone.layers.N.mixer.{in_proj,out_proj} paths), q/k/v/o, up/down, experts.j.* -> mlp.experts.j.*
    };

    /// <summary>
    /// Inkling 2 (<c>thinkingmachines/Inkling-2-Mini</c>) LoRA tensors (#2143): the text model lives under <c>model.llm</c> with its own module names. Dense modules map to the runtime site names of
    /// <see cref="Inkling2Lora"/> (<c>wq_du</c> to <c>q_proj</c>, <c>wk_dv</c> to <c>k_proj</c>, <c>wv_dv</c> to <c>v_proj</c>, <c>wo_ud</c> to <c>o_proj</c>, <c>wr_du</c> to <c>rel_proj</c>,
    /// <c>k_sconv.weight_proj</c> / <c>v_sconv.weight_proj</c> to <c>k_conv_proj</c> / <c>v_conv_proj</c>); <c>gate_attn</c>, <c>attn_sink_proj</c> and the router <c>mlp.gate</c> keep their names;
    /// loop controllers keep <c>controllers.{attn,k,v,mlp}.{down,gain,forget}_weight</c>; per-expert modules are <c>mlp.experts.{j}.{gate,up,down}_proj</c>. The fused 3-D expert parameters
    /// (<c>w13_weight</c> / <c>w2_weight</c>) are not a module and are refused by name (their stacked LoRA layout is not documented), never skipped.
    /// </summary>
    private static readonly Regex Inkling2PathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?model\.llm\.layers\.(?<layer>\d+)\.(?<mod>attn\.(?:wq_du|wk_dv|wv_dv|wo_ud|wr_du|gate_attn|attn_sink_proj|k_sconv\.weight_proj|v_sconv\.weight_proj)|mlp\.gate|controllers\.(?:attn|k|v|mlp)\.(?:down|gain|forget)_weight|mlp\.experts\.\d+\.(?:gate|up|down)_proj)\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>The runtime site name of an Inkling 2 PEFT module path (the <c>mod</c> group of <see cref="Inkling2PathRegex"/>).</summary>
    internal static string Inkling2SiteName(string mod) => mod switch
    {
        "attn.wq_du" => "q_proj",
        "attn.wk_dv" => "k_proj",
        "attn.wv_dv" => "v_proj",
        "attn.wo_ud" => "o_proj",
        "attn.wr_du" => "rel_proj",
        "attn.gate_attn" => "gate_attn",
        "attn.attn_sink_proj" => "attn_sink_proj",
        "attn.k_sconv.weight_proj" => "k_conv_proj",
        "attn.v_sconv.weight_proj" => "v_conv_proj",
        _ => mod,   // mlp.gate, controllers.*, mlp.experts.{j}.*
    };

    /// <summary>
    /// Liquid LFM2 / LFM2-MoE / LFM3 module names (#2167), verified against the safetensors tensor index of <c>LiquidAI/LFM3-1.7B</c>
    /// (<c>model.layers.N.conv.{in_proj,out_proj}</c>, <c>self_attn.{q,k,v,o}_proj</c> and the per-head gate <c>self_attn.gate_proj</c>, <c>feed_forward.{w1,w2,w3}</c>;
    /// LFM2 writes the attention output as <c>self_attn.out_proj</c>). Mapped to the runtime site names: <c>conv.in_proj</c> / <c>conv.out_proj</c> to <c>in_proj</c> / <c>out_proj</c>
    /// (the short-conv projections), <c>self_attn.out_proj</c> to <c>o_proj</c>, <c>self_attn.gate_proj</c> to <c>attn_gate</c> (NOT the FFN <c>gate_proj</c>), <c>feed_forward.w1</c> /
    /// <c>w3</c> / <c>w2</c> to the dense FFN <c>gate_proj</c> / <c>up_proj</c> / <c>down_proj</c>. Matched BEFORE <see cref="ProjectionPathRegex"/>, which would read
    /// <c>self_attn.gate_proj</c> as the FFN gate.
    /// </summary>
    private static readonly Regex LfmPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?model\.layers\.(?<layer>\d+)\.(?:conv\.(?<cp>in_proj|out_proj)|self_attn\.(?<ap>out_proj|gate_proj)|feed_forward\.(?:(?<fp>w1|w2|w3)|(?<rt>gate)|experts\.(?<ex>\d+)\.(?<ep>w1|w2|w3)))\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static string MapLfmFfn(string w) => w switch { "w1" => "gate_proj", "w3" => "up_proj", _ => "down_proj" };

    private static string MapLfmProjection(Match m)
        => m.Groups["cp"].Success ? m.Groups["cp"].Value
         : m.Groups["ap"].Success ? (m.Groups["ap"].Value == "out_proj" ? "o_proj" : "attn_gate")
         : m.Groups["rt"].Success ? "mlp.gate"                                                                       // LFM2-MoE router (feed_forward.gate)
         : m.Groups["ex"].Success ? $"mlp.experts.{m.Groups["ex"].Value}.{MapLfmFfn(m.Groups["ep"].Value)}"        // feed_forward.experts.E.w1/w2/w3
         : MapLfmFfn(m.Groups["fp"].Value);

    /// <summary>
    /// DiffusionGemma's <c>decoder.self_conditioning.{gate,up,down}_proj</c> LoRA tensors —
    /// the model-level self-conditioning module (runs once per forward, not inside the
    /// per-layer loop, so it has no real transformer layer index). Matched separately from
    /// <see cref="ProjectionPathRegex"/> because the path has no <c>layers.{i}</c> segment;
    /// routed into the SAME pending-pair machinery as ordinary per-layer entries, keyed under
    /// <see cref="LoraAdapter.SelfConditioningLayerIndex"/> with region
    /// <see cref="LoraRegion.Any"/> (see <see cref="TransformerModel.ApplySelfConditioningLoraDelta"/>
    /// for the application side).
    /// </summary>
    private static readonly Regex SelfConditioningPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?model\.decoder\.self_conditioning\.(?<proj>gate_proj|up_proj|down_proj)\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>
    /// Per-expert MoE LoRA tensor names — the standard HF <c>peft</c> convention for MoE
    /// target_modules inserts an <c>experts.{expertIndex}</c> segment between the module
    /// prefix and the projection name, e.g.
    /// <c>model.layers.{i}.mlp.experts.{j}.gate_proj.lora_A.weight</c> (verified against the
    /// <c>peft</c> MoE-support convention; not confirmed against any real DiffusionGemma
    /// adapter we've sampled locally — none of them target experts). Parsed as a SEPARATE
    /// regex (mirroring <see cref="SelfConditioningPathRegex"/>) rather than folding into
    /// <see cref="ProjectionPathRegex"/>'s <c>proj</c> alternation, since the (layer, expert,
    /// proj) tuple needs its own composed storage key
    /// (<c>"mlp.experts.{expert}.{proj}"</c> — matches the naming <c>LoraAdapter</c>'s
    /// per-expert MoE shape validation and <c>MoeSwiGluMlp.ExpertProjectionName</c> already
    /// use) instead of a bare projection name.
    /// </summary>
    private static readonly Regex MoeExpertPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?model\.(?:(?<enc>encoder\.language_model)\.|(?<dec>decoder)\.|language_model\.)?layers\.(?<layer>\d+)\.mlp\.experts\.(?<expert>\d+)\.(?<proj>gate_proj|up_proj|down_proj)\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>
    /// OVHcloud Olala LoRA tensors (#2166), used only when the base config is Olala: <c>model.layers.N.mixer.{in_proj,in_proj_dyn,c_q,W_A_k,W_A_v,W_B_k,W_B_v,shift_proj_k,shift_proj_v,lambda_proj}</c>,
    /// the block-level <c>mixer_proj</c> and <c>gate_proj</c>, and <c>mlp.{moe_gate,down_proj,up_proj,shared_experts.fc_1,shared_experts.fc_2}</c>, mapped to the GGUF-named sites of <see cref="OlalaLoraSites"/>.
    /// No row permutation is needed for <c>in_proj</c>: the HF module views its output as <c>[heads, 2*headdim+3]</c> (<c>modeling_olala.py</c>, <c>OlalaMamba3Mimo.forward</c>: <c>per_head = zxdtAtrap.view(..., nheads, 2*headdim+3)</c>),
    /// the very per-head interleave the GGUF stores (the converter applies no reorder), so the factors are used as they are. The routed experts are two fused 3-D parameters (<c>mlp.experts.experts</c> /
    /// <c>output_experts</c>) that module-targeted PEFT cannot name: they are not mapped (the loader reports them as unrecognised) and expert adapters are built programmatically.
    /// </summary>
    private static readonly Regex OlalaPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?model\.layers\.(?<layer>\d+)\.(?<mod>mixer\.(?:in_proj|in_proj_dyn|c_q|W_A_k|W_A_v|W_B_k|W_B_v|shift_proj_k|shift_proj_v|lambda_proj)|mixer_proj|gate_proj|mlp\.(?:moe_gate|down_proj|up_proj|shared_experts\.fc_1|shared_experts\.fc_2))\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>The runtime site name of an Olala PEFT module (the <c>mod</c> group of <see cref="OlalaPathRegex"/>).</summary>
    internal static string OlalaSiteName(string mod) => mod switch
    {
        "mixer.in_proj" => OlalaLoraSites.SsmIn, "mixer.in_proj_dyn" => OlalaLoraSites.SsmInDyn, "mixer_proj" => OlalaLoraSites.AttnOutput,
        "mixer.c_q" => OlalaLoraSites.AttnQ, "mixer.W_A_k" => OlalaLoraSites.AttnWaK, "mixer.W_A_v" => OlalaLoraSites.AttnWaV,
        "mixer.W_B_k" => OlalaLoraSites.AttnWbK, "mixer.W_B_v" => OlalaLoraSites.AttnWbV,
        "mixer.shift_proj_k" => OlalaLoraSites.AttnShiftK, "mixer.shift_proj_v" => OlalaLoraSites.AttnShiftV, "mixer.lambda_proj" => OlalaLoraSites.AttnLambda, "gate_proj" => OlalaLoraSites.AttnGate,
        "mlp.moe_gate" => OlalaLoraSites.Router, "mlp.down_proj" => OlalaLoraSites.LatentDown, "mlp.up_proj" => OlalaLoraSites.LatentUp,
        "mlp.shared_experts.fc_1" => OlalaLoraSites.SharedUp, "mlp.shared_experts.fc_2" => OlalaLoraSites.SharedDown,
        _ => throw new ArgumentException($"Not an Olala module: {mod}", nameof(mod)),
    };

    /// <summary>
    /// peft "ParamWrapper" fused-MoE LoRA tensor names — produced by
    /// <c>LoraConfig(target_parameters=[...])</c> targeting raw fused expert
    /// <c>nn.Parameter</c> tensors (e.g. DiffusionGemma's
    /// <c>DiffusionGemmaTextExperts.gate_up_proj</c> <c>[E, 2*inter, hidden]</c> and
    /// <c>down_proj</c> <c>[E, hidden, inter]</c>). The parameter name is ABSENT from
    /// the serialized key; when TWO parameters on the same module are targeted, peft
    /// NESTS ParamWrappers, yielding an inner <c>experts.base_layer.lora_{A,B}</c>
    /// pair and an outer <c>experts.lora_{A,B}</c> pair per layer:
    /// <code>
    /// base_model.model.model.decoder.layers.{i}.experts.base_layer.lora_A.weight
    /// base_model.model.model.decoder.layers.{i}.experts.lora_A.weight
    /// </code>
    /// Which nesting level is which parameter is inferred from SHAPES — A is
    /// <c>[r*E, in]</c>, B is <c>[out, r*E]</c>; <c>in &gt; out</c> ⇒ gate_up_proj,
    /// <c>in &lt; out</c> ⇒ down_proj — cross-checked against adapter_config.json's
    /// <c>target_parameters</c> list when present (verified empirically against a real
    /// DiffusionGemma-26B fused adapter, peft 0.19.1). Each stacked pair is factorized
    /// at load time into the SAME per-expert <c>"mlp.experts.{e}.{proj}"</c> storage
    /// keys <see cref="MoeExpertPathRegex"/> produces, so <see cref="LoraAdapter"/> and
    /// all apply-side code are unchanged. See <c>FactorizeParamWrapperPair</c> for the
    /// stacked layout semantics (A expert-major, B expert-minor, fused gate‖up split).
    /// </summary>
    private static readonly Regex ParamWrapperExpertPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?model\.(?:(?<enc>encoder\.language_model)\.|(?<dec>decoder)\.|language_model\.)?layers\.(?<layer>\d+)\.(?:mlp\.)?experts(?<inner>\.base_layer)?\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>
    /// Encoder (BERT-class) PEFT tensor paths (#2163). HF <c>BertModel</c> / sentence-transformers names
    /// (<c>encoder.layer.{i}.attention.self.{query|key|value}</c>, <c>attention.output.dense</c>, <c>intermediate.dense</c>, <c>output.dense</c>) and the nomic-bert remote-code names
    /// (<c>encoder.layers.{i}.attn.Wqkv</c> (fused q|k|v), <c>attn.out_proj</c>, <c>mlp.fc11</c> (up), <c>mlp.fc12</c> (gate), <c>mlp.fc2</c> (down)), mapped onto the canonical
    /// <c>q_proj</c> / <c>k_proj</c> / <c>v_proj</c> / <c>o_proj</c> / <c>up_proj</c> / <c>gate_proj</c> / <c>down_proj</c> sites. EmbeddingGemma (a Gemma 3 tower) uses the decoder names and needs no mapping.
    /// </summary>
    private static readonly Regex EncoderPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?(?:model\.)?(?:bert\.|roberta\.|xlm_roberta\.|0\.auto_model\.|auto_model\.)?encoder\.layers?\.(?<layer>\d+)\.(?<site>attention\.self\.query|attention\.self\.key|attention\.self\.value|attention\.output\.dense|intermediate\.dense|output\.dense|attn\.Wqkv|attn\.out_proj|mlp\.fc11|mlp\.fc12|mlp\.fc2)\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>The fused nomic-bert <c>attn.Wqkv</c> pending key; split into q / k / v when the pair is stored.</summary>
    private const string FusedQkvKey = "Wqkv";

    private static string MapEncoderSite(string site) => site switch
    {
        "attention.self.query" => "q_proj",
        "attention.self.key" => "k_proj",
        "attention.self.value" => "v_proj",
        "attention.output.dense" or "attn.out_proj" => "o_proj",
        "intermediate.dense" or "mlp.fc11" => "up_proj",
        "mlp.fc12" => "gate_proj",
        "output.dense" or "mlp.fc2" => "down_proj",
        "attn.Wqkv" => FusedQkvKey,
        _ => throw new InvalidOperationException(site),
    };

    /// <summary>
    /// DoRA magnitude-vector tensor suffix. peft 0.22 saves <c>{module}.lora_magnitude_vector</c> (no <c>.weight</c>, no adapter name: the
    /// <c>ParameterDict</c>/<c>DoraLinearLayer.weight</c> is stripped by <c>get_peft_model_state_dict</c>); older or named-adapter dumps carry
    /// <c>.default</c> and/or <c>.weight</c>, so all spellings are accepted.
    /// </summary>
    private static readonly Regex MagnitudeSuffixRegex = new(
        @"\.lora_magnitude_vector(?:\.default)?(?:\.weight)?$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>Resolves a per-site tensor name (dense projection, per-expert MoE projection or DiffusionGemma self-conditioning) to its storage key.</summary>
    private static bool TryResolveSite(string name, out int layer, out string proj, out LoraRegion region)
    {
        // LFM first, as in LoadTensors: ProjectionPathRegex would read LFM3's self_attn.gate_proj (the attention gate) as the FFN gate_proj (#2167).
        var m = LfmPathRegex.Match(name);
        if (m.Success)
        {
            layer = int.Parse(m.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
            proj = MapLfmProjection(m);
            region = LoraRegion.Any;
            return true;
        }
        m = ProjectionPathRegex.Match(name);
        if (m.Success)
        {
            layer = int.Parse(m.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
            proj = m.Groups["proj"].Value;
            region = m.Groups["enc"].Success ? LoraRegion.Encoder : m.Groups["dec"].Success ? LoraRegion.Decoder : LoraRegion.Any;
            return true;
        }
        m = MoeExpertPathRegex.Match(name);
        if (m.Success)
        {
            layer = int.Parse(m.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
            proj = $"mlp.experts.{m.Groups["expert"].Value}.{m.Groups["proj"].Value}";
            region = m.Groups["enc"].Success ? LoraRegion.Encoder : m.Groups["dec"].Success ? LoraRegion.Decoder : LoraRegion.Any;
            return true;
        }
        m = HybridSitePathRegex.Match(name);
        if (m.Success)
        {
            layer = int.Parse(m.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
            proj = m.Groups["gdn"].Success ? m.Groups["gdn"].Value : m.Groups["other"].Value;
            region = LoraRegion.Any;
            return true;
        }
        m = SelfConditioningPathRegex.Match(name);
        if (m.Success)
        {
            layer = LoraAdapter.SelfConditioningLayerIndex;
            proj = m.Groups["proj"].Value;
            region = LoraRegion.Any;
            return true;
        }
        layer = 0; proj = ""; region = LoraRegion.Any;
        return false;
    }

    /// <summary>
    /// Loads a PEFT LoRA adapter from the directory at <paramref name="path"/>.
    /// </summary>
    /// <param name="name">Logical name to register under.</param>
    /// <param name="path">Directory containing PEFT adapter files.</param>
    /// <param name="baseConfig">
    /// Optional base-model <see cref="ModelConfig"/>. When supplied, the loader
    /// validates layer count, hidden size, and per-projection dimensions and
    /// throws <see cref="InvalidDataException"/> at load time on mismatch.
    /// It also decides the q/k row order: for a llama.cpp GGUF of the Llama family the
    /// q_proj / k_proj up-projection rows are permuted the way the converter permuted the
    /// base (#2200, <see cref="LlamaCppQkRowPermutation"/>). Without a config the factors
    /// stay in Hugging Face order, which is only correct for a base in that order, so
    /// pass the config whenever the adapter will run on a GGUF.
    /// </param>
    /// <param name="preserveSourceDType">
    /// When <c>true</c>, F16 / BF16 source tensors are stored verbatim in the
    /// adapter and dequantised on read by the runtime delta kernel (Phase 4d.1).
    /// When <c>false</c> (default — backward compat with Phase 4a), source
    /// tensors are upcast to F32 at load time.
    /// </param>
    /// <returns>A loaded <see cref="LoraAdapter"/> owned by the caller.</returns>
    public static LoraAdapter LoadFromDirectory(string name, string path, ModelConfig? baseConfig = null,
                                                bool preserveSourceDType = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (!Directory.Exists(path))
            throw new DirectoryNotFoundException($"PEFT adapter directory not found: {path}");

        string configPath = Path.Combine(path, "adapter_config.json");
        if (!File.Exists(configPath))
            throw new FileNotFoundException(
                $"PEFT adapter is missing adapter_config.json (looked in '{path}').", configPath);

        string safetensorsPath = Path.Combine(path, "adapter_model.safetensors");
        if (!File.Exists(safetensorsPath))
            throw new FileNotFoundException(
                $"PEFT adapter is missing adapter_model.safetensors (looked in '{path}').", safetensorsPath);

        // ── adapter_config.json ─────────────────────────────────────
        var meta = ParseAdapterConfig(configPath);
        RequireNoFullReplacementModules(name, configPath);   // modules_to_save / trainable_token_indices: full replacement weights, not LoRA (#2173)
        if (meta.UseDora && meta.FanInFanOut)
            throw new NotSupportedException(
                $"PEFT adapter '{name}' has use_dora=true with fan_in_fan_out=true (a transposed Conv1D base layer): the DoRA row-norm axis "
                + "would be the other one. Not supported.");
        if (!string.IsNullOrEmpty(meta.TaskType)
            && !StringComparer.OrdinalIgnoreCase.Equals(meta.TaskType, "CAUSAL_LM")
            && !StringComparer.OrdinalIgnoreCase.Equals(meta.TaskType, "FEATURE_EXTRACTION"))   // FEATURE_EXTRACTION: an embedding-encoder adapter (#2163)
        {
            throw new NotSupportedException(
                $"PEFT adapter '{name}' declares task_type='{meta.TaskType}'. Only CAUSAL_LM and "
                + "FEATURE_EXTRACTION adapters are supported.");
        }

        // Per-module rank and scale (#2172): use_rslora, rank_pattern, alpha_pattern, resolved the way peft does (see PeftSiteRules). The adapter-level rank is the maximum site rank.
        var rules = PeftSiteRules.Parse(configPath, meta.Rank, meta.UseRsLora);
        int adapterRank; float adapterAlpha;
        using (var scan = SafetensorsFile.Open(safetensorsPath))
            (adapterRank, adapterAlpha) = rules.AdapterDefaults(scan.Tensors.Select(t => t.Name));

        var adapter = new LoraAdapter(name, adapterRank, adapterAlpha, meta.TargetModules);
        bool transferred = false;
        try
        {
            using var safetensors = SafetensorsFile.Open(safetensorsPath);
            LoadTensors(safetensors, adapter, adapterRank, meta.TargetParameters, preserveSourceDType, rules, baseConfig, meta.UseDora, olala: baseConfig?.Architecture == DotLLM.Core.Configuration.Architecture.Olala);

            if (baseConfig is not null && !adapter.IsCompatible(baseConfig))
            {
                throw new InvalidDataException(
                    $"PEFT adapter '{name}' is not compatible with the supplied base model "
                    + $"(layers={baseConfig.NumLayers}, hidden={baseConfig.HiddenSize}, "
                    + $"q_out={baseConfig.NumAttentionHeads * baseConfig.HeadDim}, "
                    + $"kv_out={baseConfig.NumKvHeads * baseConfig.HeadDim}, "
                    + $"intermediate={baseConfig.IntermediateSize}). See adapter shapes above.");
            }

            // nemochonk (#2477): the converter reorders SSM wk / wv / w_beta rows update-major; reorder the factors to match the GGUF.
            if (baseConfig?.NemoChonk is not null) NemoChonkToGgufRowOrder(adapter, baseConfig);

            // PEFT factors are in Hugging Face row order; a llama.cpp GGUF of the Llama family stores q/k rows permuted (#2200).
            LlamaCppQkRowPermutation.ConvertToBaseOrder(adapter, LoraQkRowOrder.HuggingFace, baseConfig, PeftUpProjectionElements(safetensors));

            transferred = true;
            return adapter;
        }
        finally
        {
            if (!transferred) adapter.Dispose();
        }
    }

    /// <summary>Element counts of the q/k <c>lora_B</c> tensors as stored in the file (the row-width source for the #2200 permutation).</summary>
    private static LlamaCppQkRowPermutation.UpProjectionElements PeftUpProjectionElements(SafetensorsFile file)
    {
        var counts = new Dictionary<(int, string, LoraRegion), long>();
        foreach (var t in file.Tensors)
        {
            var m = ProjectionPathRegex.Match(t.Name);
            if (!m.Success || m.Groups["which"].Value != "B" || m.Groups["proj"].Value is not ("q_proj" or "k_proj")) continue;
            var region = m.Groups["enc"].Success ? LoraRegion.Encoder : m.Groups["dec"].Success ? LoraRegion.Decoder : LoraRegion.Any;
            counts[(int.Parse(m.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture), m.Groups["proj"].Value, region)] = t.ElementCount;
        }
        return (layer, proj, region) => counts.TryGetValue((layer, proj, region), out long n) ? n : null;
    }

    private static void LoadTensors(SafetensorsFile file, LoraAdapter adapter, int adapterRank,
                                    IReadOnlyList<string> targetParameters, bool preserveSourceDType, PeftSiteRules rules, ModelConfig? baseConfig = null,
                                    bool useDora = false, bool olala = false)
    {
        // DoRA magnitude vectors (PEFT layer.lora_magnitude_vector, saved as "<module>.lora_magnitude_vector[.default][.weight]", shape
        // [out_features]), keyed like the factor pairs. Attached to their site after the pair is built.
        var magnitudes = new Dictionary<(int Layer, string Proj, LoraRegion Region), SafetensorsTensorDescriptor>();
        var nemoLayers = baseConfig?.NemoChonk is not null ? NemoChonkCheckpointLayers(baseConfig) : null;   // #2477: checkpoint layer -> GGUF block
        // Group tensors by (layer, proj, region) so we can validate that A and B
        // arrive in matched pairs. Per PEFT convention the writer typically
        // emits both halves together but we don't assume ordering. DiffusionGemma
        // real adapters carry INDEPENDENT deltas for the same (layer, proj) under
        // decoder.* (canvas) vs encoder.language_model.* (prompt) — region keeps
        // those separate instead of colliding.
        var pending = new Dictionary<(int Layer, string Proj, LoraRegion Region), PendingPair>();
        // Keys that came from linear_attn.* (the Gated-DeltaNet projections). Only these get the value-head permutation: the LFM short-conv conv.out_proj
        // (#2167) shares the site name "out_proj" with the GDN out_proj but is a plain [hidden -> hidden] projection with no value heads.
        var gdnKeys = new HashSet<(int Layer, string Proj, LoraRegion Region)>();
        // ParamWrapper fused-MoE pairs, keyed by (layer, region, nesting level).
        // Each pair holds STACKED factors for one fused expert parameter; they
        // are factorized into per-expert entries after the collection pass.
        var wrapperPending = new Dictionary<(int Layer, LoraRegion Region, bool Inner), PendingPair>();
        var unrecognised = new List<string>();
        var baseTableCopies = new List<SafetensorsTensorDescriptor>();
        // Vision-tower / projector pairs (#2170), keyed by (index, site), plus tensors under the vision tower that no site maps to.
        var visionPending = new Dictionary<(int Index, string Site), PendingPair>();
        var visionRefused = new List<string>();

        foreach (var tensor in file.Tensors)
        {
            // DoRA is not additive and no vision host applies the per-output magnitude: a vision-tower magnitude vector is refused by name (#2171, #2170), never dropped.
            if (MagnitudeSuffixRegex.IsMatch(tensor.Name) && (VisionMagnitudeRegex.IsMatch(tensor.Name) || GlimmerVisionRootRegex.IsMatch(tensor.Name)))
                throw new NotSupportedException(
                    $"PEFT adapter has a DoRA magnitude vector on the vision tower ('{tensor.Name}'): DoRA is not supported on vision-tower / projector sites, which would run as plain LoRA.");
            if (GlimmerVisionPathRegex.Match(tensor.Name) is { Success: true } gm)
            {
                // Muse Glimmer 1.5 (HF modeling_muse_glimmer.py): vision_tower.{patch_embedder.patch_embedding, layers.N.attn.{q,k,v}_proj|proj, layers.N.mlp.fc1|fc2}, vision_adapter.fc1|fc2, vision_projection
                if (!TryMapGlimmerVisionPath(gm.Groups["root"].Value, gm.Groups["path"].Value, out int gIndex, out string gSite)) { visionRefused.Add(tensor.Name); continue; }
                var gk = (gIndex, gSite);
                if (!visionPending.TryGetValue(gk, out var gp)) visionPending[gk] = gp = new PendingPair();
                gp.FoldTemporal = gSite == VisionLoraSites.PatchEmbd;
                if (gm.Groups["which"].Value == "A")
                {
                    if (gp.AAssigned) throw new InvalidDataException($"PEFT adapter has duplicate lora_A entry for vision {VisionLoraSites.TensorName(gIndex, gSite)}.");
                    gp.AAssigned = true; gp.ATensor = tensor;
                }
                else
                {
                    if (gp.BAssigned) throw new InvalidDataException($"PEFT adapter has duplicate lora_B entry for vision {VisionLoraSites.TensorName(gIndex, gSite)}.");
                    gp.BAssigned = true; gp.BTensor = tensor;
                }
                continue;
            }
            if (VisionPathRegex.Match(tensor.Name) is { Success: true } vm)
            {
                if (!TryMapVisionPath(vm.Groups["path"].Value, out int vIndex, out string vSite)) { visionRefused.Add(tensor.Name); continue; }
                var vk = (vIndex, vSite);
                if (!visionPending.TryGetValue(vk, out var vp)) visionPending[vk] = vp = new PendingPair();
                if (vm.Groups["which"].Value == "A")
                {
                    if (vp.AAssigned) throw new InvalidDataException($"PEFT adapter has duplicate lora_A entry for vision {VisionLoraSites.TensorName(vIndex, vSite)}.");
                    vp.AAssigned = true; vp.ATensor = tensor;
                }
                else
                {
                    if (vp.BAssigned) throw new InvalidDataException($"PEFT adapter has duplicate lora_B entry for vision {VisionLoraSites.TensorName(vIndex, vSite)}.");
                    vp.BAssigned = true; vp.BTensor = tensor;
                }
                continue;
            }
            // Embedding / lm_head LoRA (#2173) are model-level sites, applied by the host; a modules_to_save / trainable-token replacement weight is refused by name. They were
            // silently skipped here before (an adapter that changed the embedding ran with the change dropped).
            if (TryClaimModelSiteTensor(adapter.Name, tensor, pending, baseTableCopies)) continue;

            if (nemoLayers is not null && MagnitudeSuffixRegex.Match(tensor.Name) is { Success: true } ncMag
                && TryMapNemoChonk(string.Concat(tensor.Name.AsSpan(0, ncMag.Index), ".lora_A.weight"), nemoLayers, out int ncMagLayer, out string ncMagSite, out _))
            {
                // nemochonk DoRA magnitude (#2477): resolved through the checkpoint-layer remap like its factor pair
                if (!magnitudes.TryAdd((ncMagLayer, ncMagSite, LoraRegion.Any), tensor))
                    throw new InvalidDataException($"PEFT adapter has duplicate lora_magnitude_vector entry for layer={ncMagLayer} proj='{ncMagSite}'.");
                continue;
            }
            if (MagnitudeSuffixRegex.Match(tensor.Name) is { Success: true } siteMagMatch && TryModelSiteOfMagnitude(tensor.Name, siteMagMatch.Index) is { } magSite)
            {
                // DoRA magnitude of the embedding / LM head (#2334): keyed like the site's factor pair
                if (!magnitudes.TryAdd((LoraAdapter.ModelLayerIndex, magSite, LoraRegion.Any), tensor))
                    throw new InvalidDataException($"PEFT adapter has duplicate lora_magnitude_vector entry for '{magSite}'.");
                continue;
            }
            if (MagnitudeSuffixRegex.Match(tensor.Name) is { Success: true } magMatch)
            {
                // DoRA magnitude vector: resolve its site by pretending it is the site's lora_A tensor.
                string probe = string.Concat(tensor.Name.AsSpan(0, magMatch.Index), ".lora_A.weight");
                if (!TryResolveSite(probe, out int mLayer, out string mProj, out LoraRegion mRegion))
                {
                    unrecognised.Add(tensor.Name);
                    continue;
                }
                if (!magnitudes.TryAdd((mLayer, mProj, mRegion), tensor))
                    throw new InvalidDataException(
                        $"PEFT adapter has duplicate lora_magnitude_vector entry for layer={mLayer} proj='{mProj}' region={mRegion}.");
                continue;
            }

            int layer;
            string proj;
            string which; // "A" or "B"
            LoraRegion region;

            int nemoLayer = -1; string nemoSite = "", nemoWhich = "";
            bool nemoOk = nemoLayers is not null && TryMapNemoChonk(tensor.Name, nemoLayers, out nemoLayer, out nemoSite, out nemoWhich);
            var olalaMatch = olala ? OlalaPathRegex.Match(tensor.Name) : System.Text.RegularExpressions.Match.Empty;
            var lfmMatch = olalaMatch.Success ? System.Text.RegularExpressions.Match.Empty : LfmPathRegex.Match(tensor.Name);
            var match = ProjectionPathRegex.Match(tensor.Name);
            if (nemoOk)
            {
                // Mistral 5 Nano (#2477): checkpoint module names, checkpoint layer remapped to the GGUF block (PeftAdapterLoader.NemoChonk.cs)
                layer = nemoLayer; proj = nemoSite; which = nemoWhich; region = LoraRegion.Any;
            }
            else if (olalaMatch.Success)
            {
                // OVHcloud Olala (#2166): HF module names of OlalaForCausalLM (verified against the OVHaiLLM/Olala-v1.0-mini-7A1B safetensors header); checked first because mlp.up_proj / mlp.down_proj are the LATENT projections here.
                layer = int.Parse(olalaMatch.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
                proj = OlalaSiteName(olalaMatch.Groups["mod"].Value);
                which = olalaMatch.Groups["which"].Value;
                region = LoraRegion.Any;
            }
            else if (lfmMatch.Success)
            {
                layer = int.Parse(lfmMatch.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
                proj = MapLfmProjection(lfmMatch);
                which = lfmMatch.Groups["which"].Value;
                region = LoraRegion.Any;
            }
            else if (match.Success)
            {
                layer = int.Parse(match.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
                proj = match.Groups["proj"].Value;
                which = match.Groups["which"].Value;
                region = match.Groups["enc"].Success ? LoraRegion.Encoder
                    : match.Groups["dec"].Success ? LoraRegion.Decoder
                    : LoraRegion.Any;
            }
            else if (NemotronHPathRegex.Match(tensor.Name) is { Success: true } nemMatch)
            {
                layer = int.Parse(nemMatch.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
                proj = NemotronHSiteName(nemMatch.Groups["mod"].Value);
                which = nemMatch.Groups["which"].Value;
                region = LoraRegion.Any;
            }
            else if (Inkling2PathRegex.Match(tensor.Name) is { Success: true } inkMatch)
            {
                layer = int.Parse(inkMatch.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
                proj = Inkling2SiteName(inkMatch.Groups["mod"].Value);
                which = inkMatch.Groups["which"].Value;
                region = LoraRegion.Any;
            }
            else if (tensor.Name.Contains("model.llm.layers.", StringComparison.Ordinal)   // Inkling 2 paths only: other families' fused expert parameters go to their own rules below
                     && (tensor.Name.Contains(".mlp.experts.w13_weight", StringComparison.Ordinal) || tensor.Name.Contains(".mlp.experts.w2_weight", StringComparison.Ordinal)))
            {
                throw new NotSupportedException(
                    $"PEFT tensor '{tensor.Name}' adapts Inkling 2's fused 3-D expert parameter (w13_weight / w2_weight); its stacked LoRA layout is not documented, so the adapter is refused rather than half applied. "
                    + "Train the experts as per-expert modules (mlp.experts.{j}.{gate,up,down}_proj).");
            }
            else if (FusedGdnPathRegex.IsMatch(tensor.Name))
            {
                throw new NotSupportedException(
                    $"PEFT tensor '{tensor.Name}' targets the fused Qwen3-Next projection (in_proj_qkvz / in_proj_ba). dotLLM has no Qwen3-Next architecture: the Qwen3.5 / 3.6 hybrids "
                    + "consume separate in_proj_qkv / in_proj_z / in_proj_a / in_proj_b (llama.cpp does not tile the Qwen3-Next layout either), so this adapter cannot be applied to a model dotLLM loads.");
            }
            else if (HybridSitePathRegex.Match(tensor.Name) is { Success: true } hybridMatch)
            {
                layer = int.Parse(hybridMatch.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
                proj = hybridMatch.Groups["gdn"].Success ? hybridMatch.Groups["gdn"].Value : hybridMatch.Groups["other"].Value;
                which = hybridMatch.Groups["which"].Value;
                region = LoraRegion.Any;
                if (hybridMatch.Groups["gdn"].Success) gdnKeys.Add((layer, proj, region));
            }
            else if (ParamWrapperExpertPathRegex.Match(tensor.Name) is { Success: true } wrapperMatch)
            {
                // peft ParamWrapper fused-MoE pair — stacked factors, no
                // parameter name in the key. Collected separately and
                // factorized per expert after the pass (the stacked shapes
                // [r*E, in] / [out, r*E] don't fit the PendingPair rank
                // validation below).
                int wLayer = int.Parse(wrapperMatch.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
                LoraRegion wRegion = wrapperMatch.Groups["enc"].Success ? LoraRegion.Encoder
                    : wrapperMatch.Groups["dec"].Success ? LoraRegion.Decoder
                    : LoraRegion.Any;
                bool innerWrapper = wrapperMatch.Groups["inner"].Success;

                var wKey = (wLayer, wRegion, innerWrapper);
                if (!wrapperPending.TryGetValue(wKey, out var wPair))
                {
                    wPair = new PendingPair();
                    wrapperPending[wKey] = wPair;
                }

                string wWhich = wrapperMatch.Groups["which"].Value;
                if (wWhich == "A")
                {
                    if (wPair.AAssigned)
                        throw new InvalidDataException(
                            $"PEFT adapter has duplicate ParamWrapper lora_A entry for layer={wLayer} "
                            + $"region={wRegion} inner={innerWrapper}.");
                    wPair.AAssigned = true;
                    wPair.ATensor = tensor;
                }
                else
                {
                    if (wPair.BAssigned)
                        throw new InvalidDataException(
                            $"PEFT adapter has duplicate ParamWrapper lora_B entry for layer={wLayer} "
                            + $"region={wRegion} inner={innerWrapper}.");
                    wPair.BAssigned = true;
                    wPair.BTensor = tensor;
                }
                continue;
            }
            else if (EncoderPathRegex.Match(tensor.Name) is { Success: true } encMatch)
            {
                layer = int.Parse(encMatch.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
                proj = MapEncoderSite(encMatch.Groups["site"].Value);
                which = encMatch.Groups["which"].Value;
                region = LoraRegion.Any;
            }
            else
            {
                var expertMatch = MoeExpertPathRegex.Match(tensor.Name);
                if (expertMatch.Success)
                {
                    // Compose the same "mlp.experts.{expert}.{proj}" storage key that
                    // MoeSwiGluMlp.ExpertProjectionName produces at runtime and that
                    // LoraAdapter.TryValidatePerExpertMoeProjection already validates —
                    // no changes needed on either of those to accept this key shape.
                    layer = int.Parse(expertMatch.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
                    string expert = expertMatch.Groups["expert"].Value;
                    proj = $"mlp.experts.{expert}.{expertMatch.Groups["proj"].Value}";
                    which = expertMatch.Groups["which"].Value;
                    region = expertMatch.Groups["enc"].Success ? LoraRegion.Encoder
                        : expertMatch.Groups["dec"].Success ? LoraRegion.Decoder
                        : LoraRegion.Any;
                }
                else
                {
                    // DiffusionGemma self-conditioning LoRA — model-level module, no real
                    // layer index. Route to the sentinel layer under the same gate_proj/
                    // up_proj/down_proj names as the dense FFN so IsCompatibleEntry's
                    // existing shape validation applies unchanged.
                    var scMatch = SelfConditioningPathRegex.Match(tensor.Name);
                    if (!scMatch.Success)
                    {
                        unrecognised.Add(tensor.Name);
                        continue;
                    }

                    layer = LoraAdapter.SelfConditioningLayerIndex;
                    proj = scMatch.Groups["proj"].Value;
                    which = scMatch.Groups["which"].Value;
                    region = LoraRegion.Any;
                }
            }

            var key = (layer, proj, region);
            if (!pending.TryGetValue(key, out var pair))
            {
                pair = new PendingPair();
                pending[key] = pair;
            }

            if (which == "A")
            {
                if (pair.AAssigned)
                    throw new InvalidDataException(
                        $"PEFT adapter has duplicate lora_A entry for layer={layer} proj='{proj}' region={region}.");
                pair.AAssigned = true;
                pair.ATensor = tensor;
            }
            else
            {
                if (pair.BAssigned)
                    throw new InvalidDataException(
                        $"PEFT adapter has duplicate lora_B entry for layer={layer} proj='{proj}' region={region}.");
                pair.BAssigned = true;
                pair.BTensor = tensor;
            }
        }

        RequireBaseTableCopiesMatch(adapter.Name, baseTableCopies, pending);

        if (visionRefused.Count > 0)
            throw new NotSupportedException(
                "PEFT adapter targets vision-tower modules that have no LoRA site in dotLLM (supported: Muse Glimmer vision_tower.patch_embedder.patch_embedding / layers.{i}.attn.q_proj|k_proj|v_proj|proj / mlp.fc1|fc2, vision_adapter.fc1|fc2, vision_projection; Qwen3-VL visual.patch_embed.proj, visual.blocks.{i}.attn.qkv / attn.proj / mlp.linear_fc1 / mlp.linear_fc2, "
                + "visual.merger.linear_fc1 / linear_fc2; deepstack mergers and the norms are not adaptable). Refused: " + string.Join(", ", visionRefused.Take(5)));

        if (unrecognised.Count > 0)
        {
            throw new InvalidDataException(
                "PEFT adapter contains tensor names that do not match the expected "
                + "{base_model.model.|model.}[decoder.|encoder.language_model.|language_model.]layers.{i}.{self_attn|mlp}.{proj}.lora_{A|B}[.default].weight "
                + "(or linear_attn.{in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj}, mlp.shared_expert.{gate|up|down}_proj, mlp.gate, mlp.shared_expert_gate) "
                + "convention. Unrecognised: " + string.Join(", ", unrecognised));
        }

        if (useDora && visionPending.Count > 0)
            throw new NotSupportedException(
                "PEFT adapter sets use_dora=true and targets vision-tower / projector modules: DoRA is not supported on those sites (they would run as plain LoRA).");
        foreach (var ((vIndex, vSite), vp) in visionPending)
        {
            if (!vp.AAssigned || !vp.BAssigned)
                throw new InvalidDataException($"PEFT adapter has only one of lora_A / lora_B for vision {VisionLoraSites.TensorName(vIndex, vSite)}.");
            // This site's own rank and scale like every text site (#2172): rank_pattern / alpha_pattern / use_rslora resolve per module; the tensors must agree.
            var vres = rules.Resolve(PeftSiteRules.ModuleKey(vp.ATensor.Name));
            var vlw = LoadVisionPair(file, vp, vres.Rank, vIndex, vSite, preserveSourceDType, vp.FoldTemporal);
            float vScale = (float)vres.Scale;
            bool vUniform = vres.Rank == adapterRank && vScale == adapter.Alpha / adapter.Rank;
            adapter.AddVisionWeights(vIndex, vSite, vUniform ? vlw : vlw with { SiteRank = vres.Rank, SiteScale = vScale });
        }

        if (pending.Count == 0 && wrapperPending.Count == 0 && visionPending.Count == 0)
            throw new InvalidDataException(
                "PEFT adapter contains no recognised LoRA factor tensors.");

        foreach (var ((wLayer, wRegion, innerWrapper), wPair) in wrapperPending)
        {
            if (!wPair.AAssigned)
                throw new InvalidDataException(
                    $"PEFT adapter is missing ParamWrapper lora_A for layer={wLayer} region={wRegion} "
                    + $"inner={innerWrapper} (only lora_B was found).");
            if (!wPair.BAssigned)
                throw new InvalidDataException(
                    $"PEFT adapter is missing ParamWrapper lora_B for layer={wLayer} region={wRegion} "
                    + $"inner={innerWrapper} (only lora_A was found).");

            // The fused-expert stack takes the adapter-level rank and scale (#2172): a rank_pattern / alpha_pattern entry that gives the experts a different rank or scale than the
            // adapter's largest-rank site is not representable in the per-expert entries this path produces, so it is refused by name instead of applied with the wrong scale.
            {
                string wKey = PeftSiteRules.ModuleKey(wPair.ATensor.Name).Replace(".base_layer", "", StringComparison.Ordinal);
                var wSite = rules.Resolve(wKey);
                if (wSite.Rank != adapterRank || (float)wSite.Scale != adapter.Alpha / adapter.Rank)
                    throw new NotSupportedException(
                        $"PEFT adapter: the fused-expert (target_parameters) module '{wKey}' resolves to rank {wSite.Rank}, scale {PeftSiteRules.Fmt(wSite.Scale)} through rank_pattern / alpha_pattern / use_rslora, "
                        + $"but the adapter's other sites resolve to rank {adapterRank}, scale {PeftSiteRules.Fmt(adapter.Alpha / adapter.Rank)}. Fused-expert adapters take one rank and scale for the whole adapter.");
            }
            // The two pairs of one module (gate_up_proj [hidden -> 2I] and down_proj [I -> hidden]) identify each other without a config: gate_up.in == down.out and gate_up.out == 2 * down.in.
            bool? gateUpHint = null;
            if (wrapperPending.TryGetValue((wLayer, wRegion, !innerWrapper), out var other) && other.AAssigned && other.BAssigned)
            {
                int inThis = wPair.ATensor.Shape[1], outThis = wPair.BTensor.Shape[0], inOther = other.ATensor.Shape[1], outOther = other.BTensor.Shape[0];
                bool thisIsGateUp = inThis == outOther && outThis == 2 * inOther, otherIsGateUp = inOther == outThis && outOther == 2 * inThis;
                if (thisIsGateUp != otherIsGateUp) gateUpHint = thisIsGateUp;
            }

            FactorizeParamWrapperPair(file, adapter, adapterRank, targetParameters, wLayer, wRegion, wPair, baseConfig, gateUpHint);
        }

        // DoRA consistency: the config flag and the tensors must agree, otherwise the adapter would run as plain LoRA (flag set, tensors
        // missing) or silently drop its magnitudes (tensors present, flag clear).
        if (!useDora && magnitudes.Count > 0)
            throw new InvalidDataException(
                $"PEFT adapter has {magnitudes.Count} lora_magnitude_vector tensor(s) but adapter_config.json does not set use_dora=true "
                + $"(first: '{magnitudes.Values.First().Name}').");
        if (useDora && wrapperPending.Count > 0)
            throw new NotSupportedException(
                "PEFT adapter sets use_dora=true and targets fused-expert parameters (target_parameters / ParamWrapper): peft has no DoRA for "
                + "ParamWrapper, and a DoRA norm over a fused expert tensor is not defined here.");
        if (useDora)
        {
            foreach (var key in pending.Keys)
                if (!magnitudes.ContainsKey(key))
                    throw new InvalidDataException(
                        $"PEFT adapter sets use_dora=true but layer={key.Layer} proj='{key.Proj}' region={key.Region} has no lora_magnitude_vector.");
            foreach (var key in magnitudes.Keys)
                if (!pending.ContainsKey(key))
                    throw new InvalidDataException(
                        $"PEFT adapter has a lora_magnitude_vector for layer={key.Layer} proj='{key.Proj}' region={key.Region} with no lora_A / lora_B.");
        }

        foreach (var ((layer, proj, region), pair) in pending)
        {
            if (!pair.AAssigned)
                throw new InvalidDataException(
                    $"PEFT adapter is missing lora_A for layer={layer} proj='{proj}' region={region} "
                    + "(only lora_B was found).");
            if (!pair.BAssigned)
                throw new InvalidDataException(
                    $"PEFT adapter is missing lora_B for layer={layer} proj='{proj}' region={region} "
                    + "(only lora_A was found).");

            // PEFT layout: A is [r, d_out], B is [r, d_in]. dotLLM uses the
            // weight-as-[output, input] convention, so:
            //   - lora_A.weight shape [r, d_out]  → store as [d_out, r] row-major
            //     (this is our A: [outputDim, rank])
            //   - lora_B.weight shape [d_out, r]  → ALREADY [d_out, r] in PEFT for
            //     base_model.model layer; but per HF PEFT spec lora_B is [d_out, r]
            //     i.e. the up-projection — so PEFT_A is dotLLM_B and PEFT_B is dotLLM_A.
            //
            // Concretely (from peft.tuners.lora.LoraLayer):
            //     y = x . W^T + scaling * x . A^T . B^T
            //   where A shape = (r, in_features), B shape = (out_features, r).
            // So PEFT 'lora_A' = dotLLM B (down, [r, in])
            //    PEFT 'lora_B' = dotLLM A (up,   [out, r])
            int rA = pair.ATensor.Shape[0];   // PEFT A: rows = r
            int aIn = pair.ATensor.Shape[1];  // PEFT A: cols = in_features
            int bOut = pair.BTensor.Shape[0]; // PEFT B: rows = out_features
            int rB = pair.BTensor.Shape[1];   // PEFT B: cols = r

            // This site's own rank and scale (#2172): peft resolves them per module from r / lora_alpha, rank_pattern, alpha_pattern and use_rslora; the tensors must agree.
            var site = rules.Resolve(PeftSiteRules.ModuleKey(pair.ATensor.Name));
            int rank = site.Rank;
            if (rA != rank || rB != rank)
                throw new InvalidDataException(
                    $"PEFT adapter rank mismatch at layer={layer} proj='{proj}' region={region}: "
                    + $"adapter_config resolves this module to r={rank} (r={rules.R}, rank_pattern), lora_A rank dim={rA}, lora_B rank dim={rB}.");
            float siteScale = (float)site.Scale;
            bool uniformSite = rank == adapterRank && siteScale == adapter.Alpha / adapter.Rank;

            // dotLLM expects:
            //   B (down): [inputDim, rank]   row-major  — i.e. "[r, in]" in PEFT terms,
            //                                            but our layout says [outputDim_of_factor, inputDim_of_factor]
            //                                            with outputDim=rank and inputDim=in.
            //   Therefore B (down) has dimensions [rank, in_features] and the loader stores
            //   the PEFT 'lora_A' tensor (which IS [r, in_features] row-major) verbatim.
            //   A (up)   has dimensions [outputDim, rank] and the loader stores the PEFT
            //   'lora_B' tensor (which IS [out_features, r] row-major) verbatim.
            int inputDim = aIn;   // input feature dim of the factor pair
            int outputDim = bOut; // output feature dim of the factor pair

            long bElems = (long)rank * inputDim;
            long aElems = (long)outputDim * rank;

            // Phase 4d.1: when preserveSourceDType is set AND both tensors share
            // a supported quantised dtype (F16 or BF16), keep the bytes verbatim.
            // Otherwise upcast to F32 (the original Phase 4a behaviour).
            LoraWeightDType storeDType = LoraWeightDType.F32;
            if (preserveSourceDType
                && pair.ATensor.DType == pair.BTensor.DType
                && (pair.ATensor.DType == SafetensorsDType.F16 || pair.ATensor.DType == SafetensorsDType.BF16))
            {
                storeDType = pair.ATensor.DType == SafetensorsDType.F16
                    ? LoraWeightDType.F16
                    : LoraWeightDType.BF16;
            }

            nint bHandle;
            nint aHandle;
            if (storeDType == LoraWeightDType.F32)
            {
                bHandle = LoraAdapter.AllocAligned(bElems);
                aHandle = LoraAdapter.AllocAligned(aElems);
                try
                {
                    CopyTensorAsF32(file, pair.ATensor, (float*)bHandle, bElems);
                    CopyTensorAsF32(file, pair.BTensor, (float*)aHandle, aElems);
                }
                catch
                {
                    if (aHandle != 0) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aHandle);
                    if (bHandle != 0) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)bHandle);
                    throw;
                }
            }
            else
            {
                // 2 bytes per element for F16/BF16. Use AlignedAllocBytes so
                // the parent dispose path still uses AlignedFree.
                long bBytes = bElems * 2;
                long aBytes = aElems * 2;
                bHandle = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)bBytes, 64);
                aHandle = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)aBytes, 64);
                try
                {
                    byte* bSrc = (byte*)file.DataBasePointer + pair.ATensor.DataBeginOffset;
                    byte* aSrc = (byte*)file.DataBasePointer + pair.BTensor.DataBeginOffset;
                    Buffer.MemoryCopy(bSrc, (void*)bHandle, bBytes, bBytes);
                    Buffer.MemoryCopy(aSrc, (void*)aHandle, aBytes, aBytes);
                }
                catch
                {
                    if (aHandle != 0) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aHandle);
                    if (bHandle != 0) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)bHandle);
                    throw;
                }
            }

            if (proj == FusedQkvKey)
            {
                try { AddFusedQkv(adapter, layer, aHandle, bHandle, rank, inputDim, outputDim, storeDType, uniformSite ? 0 : rank, uniformSite ? float.NaN : siteScale); }
                finally
                {
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aHandle);
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)bHandle);
                }
                continue;
            }
            if (gdnKeys.Contains((layer, proj, region)) && GdnValueHeadLayout.IsGdnSite(proj))
            {
                // A DoRA magnitude vector m is per output row: for the value-head-permuted sites it would need the same permutation. Refused by name instead of loading it unpermuted.
                if (useDora)
                {
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aHandle);
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)bHandle);
                    throw new NotSupportedException(
                        $"PEFT adapter '{adapter.Name}' is a DoRA adapter with a Gated-DeltaNet site ('{proj}' on layer {layer}): the value-head permutation of the magnitude vector is not implemented, "
                        + "so the adapter is refused rather than loaded with an unpermuted magnitude. Use a plain LoRA adapter for the linear_attn projections.");
                }
                try
                {
                    GdnValueHeadLayout.ToGgufLayout(proj, layer, baseConfig, aHandle, bHandle, inputDim, outputDim, rA, storeDType == LoraWeightDType.F32 ? 4 : 2);
                }
                catch
                {
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aHandle);
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)bHandle);
                    throw;
                }
            }

            nint magHandle = 0;
            if (useDora)
            {
                // m is [out_features]; kept F32 (load-time storage only: it is read once to form g, no forward reads it).
                var mt = magnitudes[(layer, proj, region)];
                magHandle = LoraAdapter.AllocAligned(outputDim);
                try { CopyTensorAsF32(file, mt, (float*)magHandle, outputDim); }
                catch
                {
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)magHandle);
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aHandle);
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)bHandle);
                    throw;
                }
            }

            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(
                AHandle: aHandle,
                BHandle: bHandle,
                InputDim: inputDim,
                OutputDim: outputDim,
                WeightDType: storeDType,
                MagnitudeHandle: magHandle,
                SiteRank: uniformSite ? 0 : rank,
                SiteScale: uniformSite ? float.NaN : siteScale), region);
        }
    }

    /// <summary>
    /// Splits a fused <c>Wqkv</c> factor pair (A <c>[3h, rank]</c>, B <c>[rank, in]</c>) into the per-projection <c>q_proj</c> / <c>k_proj</c> / <c>v_proj</c> entries the encoders apply:
    /// each gets its own copy of B (the adapter owns and frees every handle) and its third of A's rows (contiguous, row-major). Does NOT take ownership of the source handles: the caller frees them.
    /// </summary>
    internal static void AddFusedQkv(LoraAdapter adapter, int layer, nint aHandle, nint bHandle, int rank, int inputDim, int outputDim, LoraWeightDType dtype, int siteRank = 0, float siteScale = float.NaN)
    {
        {
            if (outputDim % 3 != 0)
                throw new InvalidDataException($"Fused Wqkv adapter at layer {layer} has output width {outputDim}, which is not 3 x the hidden size.");
            int third = outputDim / 3;
            int esz = dtype == LoraWeightDType.F32 ? 4 : 2;
            long bBytes = (long)rank * inputDim * esz, aThirdBytes = (long)third * rank * esz;
            string[] names = ["q_proj", "k_proj", "v_proj"];
            for (int i = 0; i < 3; i++)
            {
                nint b = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)bBytes, 64);
                nint a = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)aThirdBytes, 64);
                Buffer.MemoryCopy((void*)bHandle, (void*)b, bBytes, bBytes);
                Buffer.MemoryCopy((byte*)aHandle + i * aThirdBytes, (void*)a, aThirdBytes, aThirdBytes);
                adapter.AddLayerWeights(layer, names[i], new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: inputDim, OutputDim: third, WeightDType: dtype, SiteRank: siteRank, SiteScale: siteScale));   // the fused site's own rank / scale (#2172) go to all three
            }
        }
    }

    /// <summary>
    /// Vision-tower / projector LoRA tensors of a PEFT adapter: HF Qwen3-VL names (<c>model.visual.*</c>, transformers <c>modeling_qwen3_vl.py</c>),
    /// with the usual <c>base_model.model.</c> prefix and optional <c>.default</c> (#2170).
    /// </summary>
    private static readonly Regex VisionPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?(?:model\.)?visual\.(?<path>.+?)\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex GlimmerVisionPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?(?:model\.)?(?<root>vision_tower|vision_adapter|vision_projection)(?:\.(?<path>.+?))?\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex GlimmerVisionRootRegex = new(@"^(?:base_model\.(?:model\.)?)?(?:model\.)?(?:vision_tower|vision_adapter|vision_projection)\b", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex GlimmerBlockRegex = new(@"^layers\.(?<i>\d+)\.(?<m>attn\.q_proj|attn\.k_proj|attn\.v_proj|attn\.proj|mlp\.fc1|mlp\.fc2)$", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>Maps a Muse Glimmer HF module (root + path) to a vision LoRA site; false for modules with no site (norms, position table, rotary).</summary>
    internal static bool TryMapGlimmerVisionPath(string root, string path, out int index, out string site)
    {
        index = 0; site = "";
        switch (root)
        {
            case "vision_projection": if (path.Length != 0) return false; site = VisionLoraSites.Mm2; return true;
            case "vision_adapter":
                if (path == "fc1") { site = VisionLoraSites.Mm0; return true; }
                if (path == "fc2") { site = VisionLoraSites.Mm1; return true; }
                return false;
        }
        if (path == "patch_embedder.patch_embedding") { site = VisionLoraSites.PatchEmbd; return true; }
        var m = GlimmerBlockRegex.Match(path);
        if (!m.Success) return false;
        index = int.Parse(m.Groups["i"].Value, System.Globalization.CultureInfo.InvariantCulture);
        site = m.Groups["m"].Value switch
        {
            "attn.q_proj" => VisionLoraSites.AttnQ,
            "attn.k_proj" => VisionLoraSites.AttnK,
            "attn.v_proj" => VisionLoraSites.AttnV,
            "attn.proj" => VisionLoraSites.AttnOut,
            "mlp.fc1" => VisionLoraSites.FfnUp,
            _ => VisionLoraSites.FfnDown,
        };
        return true;
    }

    private static readonly Regex VisionMagnitudeRegex = new(@"^(?:base_model\.(?:model\.)?)?(?:model\.)?visual\.", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex VisionBlockRegex = new(@"^blocks\.(?<i>\d+)\.(?<m>attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>Maps the module path under <c>visual.</c> to a vision LoRA site; false for modules with no site (deepstack mergers, norms, ...).</summary>
    internal static bool TryMapVisionPath(string path, out int index, out string site)
    {
        index = 0; site = "";
        switch (path)
        {
            case "patch_embed.proj": site = VisionLoraSites.PatchEmbd; return true;
            case "merger.linear_fc1": site = VisionLoraSites.Mm0; return true;
            case "merger.linear_fc2": site = VisionLoraSites.Mm2; return true;
        }
        var m = VisionBlockRegex.Match(path);
        if (!m.Success) return false;
        index = int.Parse(m.Groups["i"].Value, System.Globalization.CultureInfo.InvariantCulture);
        site = m.Groups["m"].Value switch
        {
            "attn.qkv" => VisionLoraSites.AttnQkv,
            "attn.proj" => VisionLoraSites.AttnOut,
            "mlp.linear_fc1" => VisionLoraSites.FfnUp,
            _ => VisionLoraSites.FfnDown,
        };
        return true;
    }

    private static LoraLayerWeights LoadVisionPair(SafetensorsFile file, PendingPair pair, int rank, int index, string site, bool preserveSourceDType, bool foldTemporal = false)
    {
        string label = VisionLoraSites.TensorName(index, site);
        var aT = pair.ATensor; var bT = pair.BTensor;
        if (aT.Shape.Length < 2 || bT.Shape.Length < 2) throw new InvalidDataException($"PEFT vision LoRA {label}: lora tensors must be at least 2-D.");
        if (aT.Shape[0] != rank || bT.Shape[1] != rank)
            throw new InvalidDataException($"PEFT vision LoRA {label} rank mismatch: adapter_config resolves this module to r={rank}, lora_A rank dim={aT.Shape[0]}, lora_B rank dim={bT.Shape[1]}.");
        int outputDim = bT.Shape[0];
        long bElemsOut = (long)outputDim * rank;
        if (bT.ElementCount != bElemsOut) throw new InvalidDataException($"PEFT vision LoRA {label}: lora_B has {bT.ElementCount} elements, expected {bElemsOut} (only 1x1 up-projections are supported for a conv LoRA).");

        if (aT.Shape.Length == 5)
        {
            // Conv3d patch embedding, lora_A [r, C, T, kh, kw]: a still image feeds every temporal slice the same frame, so the T slices fold by summation
            // (delta = B . sum_t A_t) into one [r, C*kh*kw] factor over the im2col row [c][ky][kx].
            if (site != VisionLoraSites.PatchEmbd) throw new InvalidDataException($"PEFT vision LoRA {label}: a conv-shaped lora_A is only valid for the patch embedding.");
            int c = aT.Shape[1], t = aT.Shape[2], kh = aT.Shape[3], kw = aT.Shape[4];
            int inputDim5 = c * kh * kw;
            nint bH5 = LoraAdapter.AllocAligned((long)rank * inputDim5);
            nint aH5 = LoraAdapter.AllocAligned(bElemsOut);
            try
            {
                long total = aT.ElementCount;
                float* tmp = (float*)LoraAdapter.AllocAligned(total);
                try
                {
                    CopyTensorAsF32(file, aT, tmp, total);
                    float* dst = (float*)bH5;
                    new Span<float>(dst, rank * inputDim5).Clear();
                    for (int r = 0; r < rank; r++)
                        for (int ci = 0; ci < c; ci++)
                            for (int ti = 0; ti < t; ti++)
                            {
                                float* src = tmp + ((((long)r * c + ci) * t + ti) * kh * kw);
                                float* d = dst + ((long)r * c + ci) * kh * kw;
                                for (int j = 0; j < kh * kw; j++) d[j] += src[j];
                            }
                }
                finally { System.Runtime.InteropServices.NativeMemory.AlignedFree(tmp); }
                CopyTensorAsF32(file, bT, (float*)aH5, bElemsOut);
            }
            catch
            {
                System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aH5);
                System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)bH5);
                throw;
            }
            return new LoraLayerWeights(aH5, bH5, inputDim5, outputDim, LoraWeightDType.F32);
        }

        if (aT.Shape.Length != 2 || bT.Shape.Length != 2) throw new InvalidDataException($"PEFT vision LoRA {label}: unexpected lora tensor rank ({aT.Shape.Length}-D / {bT.Shape.Length}-D).");
        int inputDim = aT.Shape[1];
        long bElems = (long)rank * inputDim;
        if (foldTemporal)
        {
            // Muse Glimmer patch Linear over [t][c][ky][kx] (HF patchify "temporal, channel"): delta = B . (A_0 + A_1) over the single-frame im2col row [c][ky][kx]
            const int Temporal = 2;
            if (inputDim % Temporal != 0) throw new InvalidDataException($"PEFT vision LoRA {label}: lora_A input dimension {inputDim} is not a multiple of the {Temporal} temporal taps.");
            int half = inputDim / Temporal;
            nint bFold = LoraAdapter.AllocAligned((long)rank * half), aFold = LoraAdapter.AllocAligned(bElemsOut);
            try
            {
                float* tmp = (float*)LoraAdapter.AllocAligned(bElems);
                try
                {
                    CopyTensorAsF32(file, aT, tmp, bElems);
                    float* d = (float*)bFold;
                    for (int r = 0; r < rank; r++)
                        for (int j = 0; j < half; j++) d[(long)r * half + j] = tmp[(long)r * inputDim + j] + tmp[(long)r * inputDim + half + j];
                }
                finally { System.Runtime.InteropServices.NativeMemory.AlignedFree(tmp); }
                CopyTensorAsF32(file, bT, (float*)aFold, bElemsOut);
            }
            catch
            {
                System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aFold);
                System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)bFold);
                throw;
            }
            return new LoraLayerWeights(aFold, bFold, half, outputDim, LoraWeightDType.F32);
        }
        if (preserveSourceDType && aT.DType == bT.DType && aT.DType is SafetensorsDType.F16 or SafetensorsDType.BF16)
        {
            var dt = aT.DType == SafetensorsDType.F16 ? LoraWeightDType.F16 : LoraWeightDType.BF16;
            long bBytes = bElems * 2, aBytes = bElemsOut * 2;
            nint bH = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)bBytes, 64);
            nint aH = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)aBytes, 64);
            Buffer.MemoryCopy((byte*)file.DataBasePointer + aT.DataBeginOffset, (void*)bH, bBytes, bBytes);
            Buffer.MemoryCopy((byte*)file.DataBasePointer + bT.DataBeginOffset, (void*)aH, aBytes, aBytes);
            return new LoraLayerWeights(aH, bH, inputDim, outputDim, dt);
        }
        nint bF = LoraAdapter.AllocAligned(bElems), aF = LoraAdapter.AllocAligned(bElemsOut);
        try
        {
            CopyTensorAsF32(file, aT, (float*)bF, bElems);
            CopyTensorAsF32(file, bT, (float*)aF, bElemsOut);
        }
        catch
        {
            System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aF);
            System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)bF);
            throw;
        }
        return new LoraLayerWeights(aF, bF, inputDim, outputDim, LoraWeightDType.F32);
    }

    private static void CopyTensorAsF32(SafetensorsFile file, SafetensorsTensorDescriptor tensor,
                                        float* dst, long expectedElements)
    {
        long actualElements = tensor.ElementCount;
        if (actualElements != expectedElements)
            throw new InvalidDataException(
                $"PEFT tensor '{tensor.Name}' element-count mismatch: "
                + $"expected {expectedElements}, got {actualElements}.");

        byte* src = (byte*)file.DataBasePointer + tensor.DataBeginOffset;
        switch (tensor.DType)
        {
            case SafetensorsDType.F32:
                {
                    long bytes = expectedElements * sizeof(float);
                    Buffer.MemoryCopy(src, dst, bytes, bytes);
                    break;
                }
            case SafetensorsDType.F16:
                {
                    var srcSpan = new ReadOnlySpan<Half>(src, (int)expectedElements);
                    var dstSpan = new Span<float>(dst, (int)expectedElements);
                    System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(srcSpan, dstSpan);
                    break;
                }
            case SafetensorsDType.BF16:
                {
                    // BF16: top 16 bits of an F32. Upcast = shift left into the
                    // exponent + mantissa of an F32. No SIMD helper in
                    // TensorPrimitives yet, scalar loop is fine for 10–100 MB.
                    for (long i = 0; i < expectedElements; i++)
                    {
                        ushort raw = BinaryPrimitives.ReadUInt16LittleEndian(
                            new ReadOnlySpan<byte>(src + i * 2, 2));
                        uint asF32 = (uint)raw << 16;
                        dst[i] = BitConverter.UInt32BitsToSingle(asF32);
                    }
                    break;
                }
            default:
                throw new NotSupportedException(
                    $"PEFT tensor '{tensor.Name}' has dtype {tensor.DType}; "
                    + "only F32, F16, and BF16 are supported in Phase 4a.");
        }
    }

    /// <summary>
    /// Factorizes one peft ParamWrapper stacked LoRA pair into per-expert
    /// <c>"mlp.experts.{e}.{proj}"</c> entries on <paramref name="adapter"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Stacked layout (matching peft's <c>get_delta_weight</c> einsum
    /// <c>"o r e, e r i -&gt; e o i"</c>):
    /// </para>
    /// <list type="bullet">
    /// <item>A <c>[r*E, in]</c> is EXPERT-MAJOR: <c>A_e = A[e*r : (e+1)*r, :]</c>.</item>
    /// <item>B <c>[out, r*E]</c> is EXPERT-MINOR: column <c>c</c> belongs to rank
    /// <c>c / E</c> of expert <c>c % E</c>, i.e. <c>B_e[:, k] = B[:, k*E + e]</c>.</item>
    /// </list>
    /// <para>
    /// Which fused parameter the pair belongs to is inferred from shapes —
    /// <c>in &gt; out</c> ⇒ <c>gate_up_proj</c>, <c>in &lt; out</c> ⇒ <c>down_proj</c>
    /// — and cross-checked against adapter_config.json's <c>target_parameters</c>
    /// when present. <c>gate_up_proj</c> is fused gate‖up along the output dim:
    /// B_e rows <c>[0, inter)</c> are gate_proj, rows <c>[inter, 2*inter)</c> are
    /// up_proj; A_e is shared by both (duplicated into each per-expert entry so
    /// ownership/dispose stays uniform).
    /// </para>
    /// <para>
    /// The de-interleave is element-wise, so factors are always materialised as
    /// F32 (F16/BF16 sources are upcast; <c>preserveSourceDType</c> does not apply
    /// to ParamWrapper pairs). Per-expert delta semantics are unchanged:
    /// <c>delta_e = B_e @ A_e * alpha/r</c>, applied by the existing runtime path.
    /// </para>
    /// </remarks>
    private static void FactorizeParamWrapperPair(SafetensorsFile file, LoraAdapter adapter, int rank,
                                                  IReadOnlyList<string> targetParameters,
                                                  int layer, LoraRegion region, PendingPair pair, ModelConfig? baseConfig = null, bool? gateUpHint = null)
    {
        if (pair.ATensor.Shape.Length != 2 || pair.BTensor.Shape.Length != 2)
            throw new InvalidDataException(
                $"PEFT ParamWrapper tensors at layer={layer} region={region} must be 2-D "
                + $"(got A rank {pair.ATensor.Shape.Length}, B rank {pair.BTensor.Shape.Length}).");

        int rTimesE = pair.ATensor.Shape[0];  // A: [r*E, in]
        int inDim = pair.ATensor.Shape[1];
        int outDim = pair.BTensor.Shape[0];   // B: [out, r*E]
        if (pair.BTensor.Shape[1] != rTimesE)
            throw new InvalidDataException(
                $"PEFT ParamWrapper pair at layer={layer} region={region} has mismatched stacked rank "
                + $"dims: lora_A rows={rTimesE}, lora_B cols={pair.BTensor.Shape[1]}.");
        if (rTimesE % rank != 0)
            throw new InvalidDataException(
                $"PEFT ParamWrapper pair at layer={layer} region={region}: stacked rank dim {rTimesE} "
                + $"is not a multiple of adapter_config.r={rank}.");
        int numExperts = rTimesE / rank;

        // Which fused parameter this pair is (the serialized key carries no parameter name; #2143):
        //   1. the base config, when given, is authoritative: gate_up_proj is [hidden -> 2*moeIntermediate], down_proj is [moeIntermediate -> hidden]
        //      (exact, so it is right whatever hidden / intermediate ratio the model has);
        //   2. else adapter_config.json target_parameters, when this layer's module declares exactly one of the two parameters;
        //   3. else, for a module whose two pairs are both present, the pair whose in/out match the other pair's (gate_up.in == down.out, gate_up.out == 2 * down.in), else the shape heuristic in > out => gate_up_proj, which is WRONG whenever hidden < 2 * intermediate (gate_up then has out > in and reads as down_proj) - last resort, only for a
        //      pair that declares both parameters and comes with no config.
        string modulePath = ModulePathOf(pair.ATensor.Name);
        bool isGateUp;
        if (baseConfig?.Moe is { } moeCfg)
        {
            int h = baseConfig.HiddenSize, mi = moeCfg.IntermediateSizeForLayer(layer);
            bool guShape = inDim == h && outDim == 2 * mi, dnShape = inDim == mi && outDim == h;
            if (guShape == dnShape)
                throw new InvalidDataException(
                    $"PEFT ParamWrapper pair at layer={layer} region={region} (in={inDim}, out={outDim}) matches "
                    + (guShape ? "both" : "neither")
                    + $" of gate_up_proj ({h} -> {2 * mi}) and down_proj ({mi} -> {h}) of the base model.");
            isGateUp = guShape;
        }
        else
        {
            bool declaresGateUp = DeclaresFused(targetParameters, modulePath, "gate_up_proj"), declaresDown = DeclaresFused(targetParameters, modulePath, "down_proj");
            if (declaresGateUp != declaresDown) isGateUp = declaresGateUp;
            else if (gateUpHint is { } hint) isGateUp = hint;
            else if (inDim > outDim) isGateUp = true;
            else if (inDim < outDim) isGateUp = false;
            else
                throw new NotSupportedException(
                    $"PEFT ParamWrapper pair at layer={layer} region={region} has in_features == out_features "
                    + $"({inDim}); the fused parameter cannot be inferred from shapes.");
        }

        string paramName = isGateUp ? "gate_up_proj" : "down_proj";
        if (targetParameters.Count > 0 && !DeclaresFused(targetParameters, modulePath, paramName))
            throw new InvalidDataException(
                $"PEFT ParamWrapper pair at layer={layer} region={region} was inferred as "
                + $"'{paramName}' (in={inDim}, out={outDim}) but adapter_config.json target_parameters "
                + $"selects no '{modulePath}.{paramName}' (peft matches an entry equal to the parameter path or a dotted suffix of it).");

        int inter = outDim;
        if (isGateUp)
        {
            if (outDim % 2 != 0)
                throw new InvalidDataException(
                    $"PEFT ParamWrapper gate_up_proj pair at layer={layer} region={region} has odd fused "
                    + $"output dim {outDim}; expected 2*intermediate.");
            inter = outDim / 2;
        }

        // Decode both stacked tensors to F32 staging buffers once, then slice /
        // gather per expert. Staging is freed before returning.
        long aStackElems = (long)rTimesE * inDim;
        long bStackElems = (long)outDim * rTimesE;
        float* aStack = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(
            (nuint)(aStackElems * sizeof(float)), 64);
        float* bStack = null;
        try
        {
            bStack = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(
                (nuint)(bStackElems * sizeof(float)), 64);
            CopyTensorAsF32(file, pair.ATensor, aStack, aStackElems);
            CopyTensorAsF32(file, pair.BTensor, bStack, bStackElems);

            for (int e = 0; e < numExperts; e++)
            {
                // dotLLM B factor [rank, in] = A_e (expert-major slice, contiguous).
                float* aExpert = aStack + (long)e * rank * inDim;

                if (isGateUp)
                {
                    AddExpertEntry(adapter, layer, region, e, "gate_proj", rank, inDim, inter,
                        aExpert, bStack, bRowOffset: 0, rTimesE, numExperts);
                    AddExpertEntry(adapter, layer, region, e, "up_proj", rank, inDim, inter,
                        aExpert, bStack, bRowOffset: inter, rTimesE, numExperts);
                }
                else
                {
                    AddExpertEntry(adapter, layer, region, e, "down_proj", rank, inDim, outDim,
                        aExpert, bStack, bRowOffset: 0, rTimesE, numExperts);
                }
            }
        }
        finally
        {
            if (bStack is not null) System.Runtime.InteropServices.NativeMemory.AlignedFree(bStack);
            System.Runtime.InteropServices.NativeMemory.AlignedFree(aStack);
        }
    }

    /// <summary>
    /// The module path peft serialised a ParamWrapper pair under: the tensor name without the <c>base_model.model.</c> wrapper prefix, the <c>.lora_{A,B}[.default].weight</c> suffix and the
    /// <c>.base_layer</c> of the inner wrapper, e.g. <c>model.language_model.layers.0.mlp.experts</c>.
    /// </summary>
    private static string ModulePathOf(string tensorName)
    {
        string n = tensorName;
        int i = n.LastIndexOf(".lora_", StringComparison.Ordinal);
        if (i >= 0) n = n[..i];
        if (n.EndsWith(".base_layer", StringComparison.Ordinal)) n = n[..^".base_layer".Length];
        if (n.StartsWith("base_model.model.", StringComparison.Ordinal)) n = n["base_model.model.".Length..];
        else if (n.StartsWith("base_model.", StringComparison.Ordinal)) n = n["base_model.".Length..];
        return n;
    }

    /// <summary>
    /// True when <paramref name="targetParameters"/> selects <c>{modulePath}.{param}</c> by peft's own rule (<c>tuners_utils.py</c>): the entry equals the full parameter path or the path ends with
    /// <c>"." + entry</c>, so the short forms peft documents (<c>mlp.experts.gate_up_proj</c>) and the DiffusionGemma <c>decoder.layers.0.experts.gate_up_proj</c> both match.
    /// </summary>
    private static bool DeclaresFused(IReadOnlyList<string> targetParameters, string modulePath, string param)
    {
        string full = modulePath + "." + param;
        foreach (var tp in targetParameters)
            if (string.Equals(tp, full, StringComparison.Ordinal) || full.EndsWith("." + tp, StringComparison.Ordinal))
                return true;
        return false;
    }

    /// <summary>
    /// Allocates and fills one per-expert <see cref="LoraLayerWeights"/> entry from
    /// F32 staging copies of a ParamWrapper stacked pair, then registers it under
    /// <c>"mlp.experts.{expert}.{proj}"</c> (the same key shape
    /// <see cref="MoeExpertPathRegex"/> entries use).
    /// </summary>
    /// <param name="adapter">Target adapter (takes buffer ownership).</param>
    /// <param name="layer">Transformer layer index.</param>
    /// <param name="region">Encoder/decoder region tag.</param>
    /// <param name="expert">Expert index <c>e</c>.</param>
    /// <param name="proj">gate_proj / up_proj / down_proj.</param>
    /// <param name="rank">Per-expert LoRA rank r.</param>
    /// <param name="inDim">Input feature dim of the factor pair.</param>
    /// <param name="entryOutDim">Output feature dim of THIS entry (inter for gate/up).</param>
    /// <param name="aExpert">Staged A_e slice, <c>[rank, inDim]</c> row-major.</param>
    /// <param name="bStack">Staged stacked B, <c>[out, r*E]</c> row-major.</param>
    /// <param name="bRowOffset">First stacked-B row of this entry (inter for up_proj).</param>
    /// <param name="rTimesE">Stacked rank dim r*E (stacked B row stride).</param>
    /// <param name="numExperts">Expert count E (expert-minor column stride divisor).</param>
    private static void AddExpertEntry(LoraAdapter adapter, int layer, LoraRegion region, int expert,
                                       string proj, int rank, int inDim, int entryOutDim,
                                       float* aExpert, float* bStack, int bRowOffset,
                                       int rTimesE, int numExperts)
    {
        long bElems = (long)rank * inDim;       // dotLLM B factor: [rank, in]
        long aElems = (long)entryOutDim * rank; // dotLLM A factor: [out, rank]

        nint bHandle = LoraAdapter.AllocAligned(bElems);
        nint aHandle = 0;
        try
        {
            aHandle = LoraAdapter.AllocAligned(aElems);

            // B factor = A_e verbatim (contiguous slice of stacked A).
            Buffer.MemoryCopy(aExpert, (void*)bHandle, bElems * sizeof(float), bElems * sizeof(float));

            // A factor = expert-minor de-interleave of stacked B:
            //   A[o, k] = bStack[(bRowOffset + o) * rTimesE + k*E + expert].
            float* dst = (float*)aHandle;
            for (int o = 0; o < entryOutDim; o++)
            {
                float* srcRow = bStack + (long)(bRowOffset + o) * rTimesE + expert;
                for (int k = 0; k < rank; k++)
                    dst[(long)o * rank + k] = srcRow[(long)k * numExperts];
            }

            adapter.AddLayerWeights(layer, $"mlp.experts.{expert}.{proj}", new LoraLayerWeights(
                AHandle: aHandle,
                BHandle: bHandle,
                InputDim: inDim,
                OutputDim: entryOutDim,
                WeightDType: LoraWeightDType.F32), region);
        }
        catch
        {
            if (aHandle != 0) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)aHandle);
            if (bHandle != 0) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)bHandle);
            throw;
        }
    }

    private static AdapterConfigMeta ParseAdapterConfig(string path)
    {
        using var stream = File.OpenRead(path);
        using var doc = JsonDocument.Parse(stream);
        var root = doc.RootElement;

        if (root.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException(
                $"PEFT adapter_config.json root is not a JSON object (got {root.ValueKind}).");

        int rank = root.TryGetProperty("r", out var rEl) && rEl.ValueKind == JsonValueKind.Number
            ? rEl.GetInt32()
            : throw new InvalidDataException(
                "PEFT adapter_config.json is missing required 'r' (rank) field.");
        if (rank <= 0)
            throw new InvalidDataException(
                $"PEFT adapter_config.json has invalid rank r={rank} (must be positive).");

        // lora_alpha: int or float; PEFT writes int historically.
        float alpha;
        if (root.TryGetProperty("lora_alpha", out var alphaEl))
        {
            alpha = alphaEl.ValueKind switch
            {
                JsonValueKind.Number => (float)alphaEl.GetDouble(),
                _ => throw new InvalidDataException(
                    $"PEFT adapter_config.json 'lora_alpha' must be a number (got {alphaEl.ValueKind}).")
            };
        }
        else
        {
            // PEFT default: alpha = 8 when missing.
            alpha = 8f;
        }

        var targets = new List<string>();
        if (root.TryGetProperty("target_modules", out var tm))
        {
            switch (tm.ValueKind)
            {
                case JsonValueKind.Array:
                    foreach (var entry in tm.EnumerateArray())
                        if (entry.ValueKind == JsonValueKind.String)
                            targets.Add(entry.GetString()!);
                    break;
                case JsonValueKind.String:
                    targets.Add(tm.GetString()!);
                    break;
                case JsonValueKind.Null:
                    break;
                default:
                    throw new InvalidDataException(
                        $"PEFT adapter_config.json 'target_modules' must be an array or string (got {tm.ValueKind}).");
            }
        }

        // target_parameters (peft ≥ 0.17, ParamWrapper): full parameter paths like
        // "decoder.layers.0.experts.gate_up_proj". Used to cross-check the
        // shape-based inner/outer wrapper disambiguation.
        var targetParameters = new List<string>();
        if (root.TryGetProperty("target_parameters", out var tp) && tp.ValueKind == JsonValueKind.Array)
        {
            foreach (var entry in tp.EnumerateArray())
                if (entry.ValueKind == JsonValueKind.String)
                    targetParameters.Add(entry.GetString()!);
        }

        float dropout = 0f;
        if (root.TryGetProperty("lora_dropout", out var drop) && drop.ValueKind == JsonValueKind.Number)
            dropout = (float)drop.GetDouble();

        bool useRslora = root.TryGetProperty("use_rslora", out var rs)
            && rs.ValueKind is JsonValueKind.True;
        bool useDora = root.TryGetProperty("use_dora", out var dora)
            && dora.ValueKind is JsonValueKind.True;

        string? taskType = null;
        if (root.TryGetProperty("task_type", out var task) && task.ValueKind == JsonValueKind.String)
            taskType = task.GetString();

        bool fanInFanOut = root.TryGetProperty("fan_in_fan_out", out var fifo) && fifo.ValueKind is JsonValueKind.True;

        return new AdapterConfigMeta(rank, alpha, targets, targetParameters, dropout, useRslora, useDora, taskType, fanInFanOut);
    }

    private sealed record AdapterConfigMeta(
        int Rank,
        float Alpha,
        IReadOnlyList<string> TargetModules,
        IReadOnlyList<string> TargetParameters,
        float Dropout,
        bool UseRsLora,
        bool UseDora,
        string? TaskType,
        bool FanInFanOut = false);

    private sealed class PendingPair
    {
        public bool AAssigned;
        public bool BAssigned;
        public SafetensorsTensorDescriptor ATensor;
        public SafetensorsTensorDescriptor BTensor;
        /// <summary>Muse Glimmer patch embedding: lora_A is [r, T*C*kh*kw] (temporal outermost); the T slices fold by summation (a still image feeds each the same frame).</summary>
        public bool FoldTemporal;
    }
}
