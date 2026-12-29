using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Shared in-process fixture of the Olala runtime-LoRA suites (CPU, Vulkan; #2166): a real <c>olala</c> GGUF written with <see cref="GgufWriter"/> (so the production loader, config extractor and tensor
/// contract are exercised), four blocks <c>MVMV</c> (two Mamba-3 MIMO and two differential-TPA layers), every dimension distinct and non-square: hidden 14, vocab 16; M: 3 heads x 5, N 8, MIMO rank 3, 2 angle pairs
/// (ssm_in 14 -> 39, ssm_in_dyn 14 -> 50, mixer_proj 15 -> 14); V: 4 signal + 2 noise heads of 6 (c_q 14 -> 36, W_A 14 -> 4, W_B 14 -> 12, shift / lambda 14 -> 2, gate 14 -> 24, mixer_proj 24 -> 14), TPA rank 2,
/// window 4 (shorter than the prompt), soft cap 5; latent MoE: 5 experts (top 2, ff 10, latent 7, routing scale 2.45), shared expert 9. All tensors F32. Includes the merged-weights oracle
/// (<c>W' = W + (alpha / rank) A B</c>, written into the oracle GGUF without touching any hook code).
/// </summary>
internal static unsafe class OlalaLoraFixture
{
    public const int Hidden = 14, Vocab = 16, Layers = 4, Rank = 5;
    public const int Heads = 3, HeadDim = 5, Inner = Heads * HeadDim, State = 8, MimoRank = 3, Angles = 2, PerHead = 2 * HeadDim + 3;
    public const int Signal = 4, Noise = 2, Hd = 6, Tpa = 2, Window = 4;
    public const int Experts = 5, TopK = 2, ExpertFf = 10, Latent = 7, SharedFf = 9;
    public const int InProj = Heads * PerHead, InProjDyn = 2 * State * MimoRank + Angles;
    public const float Alpha = 7f, ExpertScale = 2.45f;
    public const string LayerTypes = "MVMV";
    public static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4];

    public static bool IsSsm(int l) => LayerTypes[l] == 'M';

    /// <summary>(input, output) of a site on a layer, or null when the layer kind has no such site.</summary>
    public static (int In, int Out)? Dims(int l, string proj)
    {
        if (OlalaLoraSites.TryParseExpertSite(proj, out _, out bool up)) return up ? (Latent, ExpertFf) : (ExpertFf, Latent);
        return proj switch
        {
            "attn_output" => IsSsm(l) ? (Inner, Hidden) : (Signal * Hd, Hidden),
            "ffn_gate_inp" => (Hidden, Experts),
            "ffn_latent_down" => (Hidden, Latent),
            "ffn_latent_up" => (Latent, Hidden),
            "ffn_up_shexp" => (Hidden, SharedFf),
            "ffn_down_shexp" => (SharedFf, Hidden),
            "ssm_in" when IsSsm(l) => (Hidden, InProj),
            "ssm_in_dyn" when IsSsm(l) => (Hidden, InProjDyn),
            "attn_q" when !IsSsm(l) => (Hidden, (Signal + Noise) * Hd),
            "attn_wa_k" or "attn_wa_v" when !IsSsm(l) => (Hidden, Noise * Tpa),
            "attn_wb_k" or "attn_wb_v" when !IsSsm(l) => (Hidden, Tpa * Hd),
            "attn_shift_k" or "attn_shift_v" or "attn_lambda" when !IsSsm(l) => (Hidden, Noise),
            "attn_gate" when !IsSsm(l) => (Hidden, Signal * Hd),
            _ => null,
        };
    }

    /// <summary>Every site of a layer.</summary>
    public static IEnumerable<string> SitesOf(int l)
    {
        yield return "attn_output";
        if (IsSsm(l)) { yield return "ssm_in"; yield return "ssm_in_dyn"; }
        else foreach (string s in new[] { "attn_q", "attn_wa_k", "attn_wa_v", "attn_wb_k", "attn_wb_v", "attn_shift_k", "attn_shift_v", "attn_lambda", "attn_gate" }) yield return s;
        yield return "ffn_gate_inp"; yield return "ffn_latent_down"; yield return "ffn_latent_up";
        yield return "ffn_up_shexp"; yield return "ffn_down_shexp";
        for (int e = 0; e < Experts; e++) { yield return $"ffn_up_exps.{e}"; yield return $"ffn_down_exps.{e}"; }
    }

    public static IEnumerable<(int, string)> AllSites() { for (int l = 0; l < Layers; l++) foreach (string s in SitesOf(l)) yield return (l, s); }

    /// <summary>The site groups the suites run alone (each spans both layers of its kind; expert groups span every expert).</summary>
    public static readonly string[] Groups =
    [
        "attn_output", "ssm_in", "ssm_in_dyn", "attn_q", "attn_wa_k", "attn_wa_v", "attn_wb_k", "attn_wb_v", "attn_shift_k", "attn_shift_v", "attn_lambda", "attn_gate",
        "ffn_gate_inp", "ffn_latent_down", "ffn_latent_up", "ffn_up_shexp", "ffn_down_shexp", "ffn_up_exps.*", "ffn_down_exps.*",
    ];

    public static IEnumerable<(int, string)> Group(string g) => AllSites().Where(s => g.EndsWith('*') ? s.Item2.StartsWith(g[..^1], StringComparison.Ordinal) : s.Item2 == g);

    public static uint Seed(int seed, string name, int salt = 0)
    {
        uint h = 2166136261u;
        foreach (char c in name) h = (h ^ c) * 16777619u;
        h = (h ^ (uint)seed) * 16777619u; h = (h ^ (uint)salt) * 16777619u;
        return h & 0x7FFFFFFF;
    }

    /// <param name="perSite">
    /// Per-site rank and scale (#2207): when given, a site's factors are stored at ITS rank (at most <paramref name="rank"/>, the adapter-level maximum) and carry its own scale, as a loaded PEFT
    /// adapter with <c>rank_pattern</c> / <c>alpha_pattern</c> does. A site is never run at the adapter-wide rank or <c>alpha / rank</c>.
    /// </param>
    public static LoraAdapter Adapter(string name, IEnumerable<(int Layer, string Proj)> sites, float alpha = Alpha, int seed = 11, float amp = 0.3f, int rank = Rank, bool narrowToF16 = false,
                                      Func<int, string, (int Rank, float Scale)>? perSite = null)
    {
        var ad = new LoraAdapter(name, rank, alpha, ["x"]);
        foreach (var (l, proj) in sites)
        {
            var (i, o) = Dims(l, proj)!.Value;
            var rng = new Random((int)Seed(seed, proj, l));
            var (sr, ss) = perSite?.Invoke(l, proj) ?? (rank, float.NaN);
            if (sr > rank) throw new ArgumentException($"site rank {sr} exceeds the adapter rank {rank}");
            nint b = LoraAdapter.AllocAligned((long)sr * i), a = LoraAdapter.AllocAligned((long)o * sr);
            float Draw() { float v = ((float)rng.NextDouble() * 2f - 1f) * amp; return narrowToF16 ? (float)(Half)v : v; }
            for (long k = 0; k < (long)sr * i; k++) ((float*)b)[k] = Draw();
            for (long k = 0; k < (long)o * sr; k++) ((float*)a)[k] = Draw();
            ad.AddLayerWeights(l, proj, perSite is null ? new LoraLayerWeights(a, b, i, o) : new LoraLayerWeights(a, b, i, o, SiteRank: sr, SiteScale: ss));
        }
        return ad;
    }

    /// <summary>A deterministic per-site rank in {1, 2, 3, 5, 8} and scale in {0.5, the adapter default, 2, 3.5} (<paramref name="zero"/> forces scale 0 on the sites it selects). Maximum rank 8.</summary>
    public static Func<int, string, (int Rank, float Scale)> MixedRankAndScale(Func<int, string, bool>? zero = null)
        => (l, proj) =>
        {
            uint h = Seed(5, proj, l);
            int[] ranks = [1, 2, 3, 5, 8]; float[] scales = [0.5f, float.NaN, 2f, 3.5f];   // NaN: the adapter default alpha / rank
            return (ranks[h % 5], zero is not null && zero(l, proj) ? 0f : scales[(h / 5) % 4]);
        };

    // ───────────────────────────── the GGUF ─────────────────────────────

    private sealed record T(int[] Dims, float[] Data);

    private static float[] Draw(string name, int count, float amp, float offset = 0f, int seed = 4)
    {
        var rng = new Random((int)Seed(seed, name));
        var d = new float[count];
        for (int i = 0; i < count; i++) d[i] = offset + ((float)rng.NextDouble() * 2f - 1f) * amp;
        return d;
    }

    private static int Count(int[] dims) { int n = 1; foreach (int d in dims) n *= d; return n; }

    private static Dictionary<string, T> Tensors()
    {
        var t = new Dictionary<string, T>();
        void Add(string name, float amp, float offset, params int[] dims) => t[name] = new T(dims, Draw(name, Count(dims), amp, offset));
        Add("token_embd.weight", 0.4f, 0f, Hidden, Vocab);
        Add("output.weight", 0.5f, 0f, Hidden, Vocab);
        for (int l = 0; l < Layers; l++)
        {
            string B(string s) => $"blk.{l}.{s}";
            foreach (string g in new[] { "geo_mixer_scale", "geo_mixer_bias", "geo_mlp_scale", "geo_mlp_bias" }) Add(B(g), 0.2f, 0.5f, 1);
            Add(B("ffn_gate_inp.weight"), 1.5f, 0f, Hidden, Experts);
            Add(B("exp_probs_b"), 0.3f, 0f, Experts);
            Add(B("ffn_latent_down.weight"), 0.5f, 0f, Hidden, Latent);
            Add(B("ffn_latent_up.weight"), 0.5f, 0f, Latent, Hidden);
            Add(B("ffn_up_exps.weight"), 0.6f, 0f, Latent, ExpertFf, Experts);
            Add(B("ffn_down_exps.weight"), 0.5f, 0f, ExpertFf, Latent, Experts);
            Add(B("ffn_up_shexp.weight"), 0.5f, 0f, Hidden, SharedFf);
            Add(B("ffn_down_shexp.weight"), 0.4f, 0f, SharedFf, Hidden);
            if (IsSsm(l))
            {
                Add(B("attn_output.weight"), 0.4f, 0f, Inner, Hidden);
                Add(B("ssm_in.weight"), 0.45f, 0f, Hidden, InProj);
                Add(B("ssm_in_dyn.weight"), 0.45f, 0f, Hidden, InProjDyn);
                Add(B("ssm_b_norm.weight"), 0.05f, 1f, State); Add(B("ssm_c_norm.weight"), 0.05f, 1f, State);
                Add(B("ssm_b_bias"), 0.1f, 0f, State, MimoRank, Heads); Add(B("ssm_c_bias"), 0.1f, 0f, State, MimoRank, Heads);
                Add(B("ssm_dt_bias"), 0.1f, 0f, Heads); Add(B("ssm_d"), 0.1f, 0f, Heads);
                Add(B("ssm_mimo_x"), 0.5f, 0f, HeadDim, MimoRank, Heads); Add(B("ssm_mimo_z"), 0.5f, 0f, HeadDim, MimoRank, Heads); Add(B("ssm_mimo_o"), 0.5f, 0f, HeadDim, MimoRank, Heads);
            }
            else
            {
                Add(B("attn_output.weight"), 0.4f, 0f, Signal * Hd, Hidden);
                Add(B("attn_q.weight"), 0.5f, 0f, Hidden, (Signal + Noise) * Hd);
                Add(B("attn_wa_k.weight"), 0.5f, 0f, Hidden, Noise * Tpa); Add(B("attn_wa_v.weight"), 0.5f, 0f, Hidden, Noise * Tpa);
                Add(B("attn_wb_k.weight"), 0.5f, 0f, Hidden, Tpa * Hd); Add(B("attn_wb_v.weight"), 0.5f, 0f, Hidden, Tpa * Hd);
                Add(B("attn_shift_k.weight"), 0.5f, 0f, Hidden, Noise); Add(B("attn_shift_v.weight"), 0.5f, 0f, Hidden, Noise);
                Add(B("attn_lambda.weight"), 0.5f, 0f, Hidden, Noise);
                Add(B("attn_softmax_scaler"), 0.2f, 1f, Signal + Noise);
                Add(B("attn_q_norm.weight"), 0.05f, 1f, Hd); Add(B("attn_k_norm.weight"), 0.05f, 1f, Hd);
                Add(B("attn_gate.weight"), 0.5f, 0f, Hidden, Signal * Hd);
            }
        }
        return t;
    }

    /// <summary>GGUF tensor name and the output-row offset of a site (experts are stacked: expert j starts at row <c>j * rows-per-expert</c>).</summary>
    private static (string Name, long RowOffset) TensorOf(int l, string proj)
    {
        if (OlalaLoraSites.TryParseExpertSite(proj, out int e, out bool up))
            return up ? ($"blk.{l}.ffn_up_exps.weight", (long)e * ExpertFf) : ($"blk.{l}.ffn_down_exps.weight", (long)e * Latent);
        string n = proj;   // the dense site names ARE the GGUF tensor names (OlalaLoraSites)
        return ($"blk.{l}.{n}.weight", 0);
    }

    /// <summary>Writes the fixture GGUF; when <paramref name="merge"/> is given its deltas are folded into the weights (the oracle).</summary>
    public static void WriteGguf(string path, ILoraAdapter? merge = null, DotLLM.Tests.Unit.Models.Lora.SiteTables? sites = null)
    {
        var tensors = Tensors();
        if (sites is not null)   // vocabulary-sized replacement tables for the model-site suites (#2334); a null head = tied checkpoint
        {
            tensors["token_embd.weight"] = new T([Hidden, sites.Vocab], sites.Emb);
            if (sites.Head is null) tensors.Remove("output.weight"); else tensors["output.weight"] = new T([Hidden, sites.Vocab], sites.Head);
        }
        if (merge is not null)
        {
            foreach (var (l, proj, _, w) in merge.EnumerateWeights()!)
            {
                float s = merge.ScaleFor(in w);   // this site's own rank and scale (#2207)
                int rk = merge.RankFor(in w);
                var (name, rowOff) = TensorOf(l, proj);
                float[] W = tensors[name].Data;
                float* A = (float*)w.AHandle, Bm = (float*)w.BHandle;
                for (int o = 0; o < w.OutputDim; o++)
                    for (int i = 0; i < w.InputDim; i++)
                    {
                        double d = 0;
                        for (int r = 0; r < rk; r++) d += (double)A[o * rk + r] * Bm[r * w.InputDim + i];
                        W[(rowOff + o) * w.InputDim + i] += (float)(s * d);
                    }
            }
        }
        var g = new GgufWriter();
        g.AddString("general.architecture", "olala");
        g.AddUInt32("olala.embedding_length", Hidden); g.AddUInt32("olala.block_count", Layers); g.AddUInt32("olala.vocab_size", (uint)(sites?.Vocab ?? Vocab));
        g.AddUInt32("olala.context_length", 64);
        g.AddUInt32("olala.attention.head_count", Signal + Noise); g.AddUInt32("olala.attention.head_count_kv", Noise); g.AddUInt32("olala.attention.key_length", Hd);
        g.AddFloat32("olala.attention.layer_norm_rms_epsilon", 1e-6f); g.AddUInt32("olala.attention.sliding_window", Window);
        g.AddFloat32("olala.attn_logit_softcapping", 5f); g.AddFloat32("olala.gate_bias", 1.15f);
        g.AddString("olala.layer_types", LayerTypes); g.AddBool("olala.geodesic_update", true);
        g.AddUInt32("olala.ssm.group_count", 1); g.AddUInt32("olala.ssm.inner_size", Inner); g.AddUInt32("olala.ssm.state_size", State);
        g.AddUInt32("olala.mamba_headdim", HeadDim); g.AddUInt32("olala.mamba_mimo_dim", MimoRank); g.AddUInt32("olala.num_rope_angles", Angles);
        g.AddUInt32("olala.num_signal_heads", Signal); g.AddUInt32("olala.num_noise_heads", Noise); g.AddUInt32("olala.tpa_rank", Tpa);
        g.AddUInt32("olala.expert_count", Experts); g.AddUInt32("olala.expert_used_count", TopK); g.AddUInt32("olala.expert_feed_forward_length", ExpertFf);
        g.AddUInt32("olala.expert_shared_feed_forward_length", SharedFf); g.AddFloat32("olala.expert_weights_scale", ExpertScale); g.AddUInt32("olala.moe_latent_size", Latent);
        foreach (var (name, t) in tensors)
        {
            var bytes = new byte[t.Data.Length * 4];
            Buffer.BlockCopy(t.Data, 0, bytes, 0, bytes.Length);
            g.AddTensor(name, t.Dims, (uint)QuantizationType.F32, bytes);
        }
        File.WriteAllBytes(path, g.Build());
    }
}
