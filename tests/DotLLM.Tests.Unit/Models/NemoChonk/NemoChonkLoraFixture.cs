using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Models.NemoChonk;

/// <summary>
/// Hermetic fixture of the nemochonk runtime-LoRA suite (#2477): a real <c>nemochonk</c> GGUF written with <see cref="GgufWriter"/> (production loader, config extractor and
/// tensor contract), all tensors F32, six trunk layers chosen so every site exists on two layers of the same kind (the wrong-layer mutant always finds a same-shape entry):
/// 0 SSM + dense FFN, 1 attention + MoE, 2 SSM + MoE, 3 SSM + dense FFN, 4 attention + MoE, 5 SSM + MoE. Hidden 16, vocab 24; attention 2 heads x 8 with one KV head;
/// SSM 2 heads (state 128, value 64: the extractor's envelope; two heads so the PEFT update reorder is not the identity), 3 Householder updates; indexer 2 heads x 8 with top-k 4 (sparse inside the 9-token prompt); MoE 5 experts
/// top 2, latent 32, expert ff 32, routing scale 2.5 with normalisation; dense ff 12. Includes the merged-weights oracle: <c>W' = W + s A B</c> (DoRA:
/// <c>W' = g (W + s A B)</c>, <c>g = F16(m / ||W + s A B||_row)</c>), written into a second GGUF without touching any hook code.
/// </summary>
internal static unsafe class NemoChonkLoraFixture
{
    public const int Hidden = 16, Vocab = 24, Layers = 6, Rank = 4;
    public const int Heads = 2, HeadDim = 8;
    public const int SsmHeads = 2, State = 128, ValueDim = 64, Updates = 3, Conv = 4;
    public const int IdxHeads = 2, IdxDim = 8, TopK = 4;
    public const int Experts = 5, Used = 2, Latent = 32, ExpertFf = 32, DenseFf = 12;   // latent / expert ff are whole 32-element blocks so the quantized-base variant can store them MXFP4 / Q8_0
    public const float Alpha = 6f;
    public static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 11, 6];

    public static bool IsSsm(int l) => l is not (1 or 4);
    public static bool IsMoe(int l) => l is 1 or 2 or 4 or 5;
    public static bool IsDense(int l) => !IsMoe(l);
    public static int SsmChannels => SsmHeads * (State + Updates * (State + ValueDim));

    /// <summary>(input, output) of a site on a layer, or null when the layer has no such site.</summary>
    public static (int In, int Out)? Dims(int l, string proj)
    {
        bool ssm = IsSsm(l), moe = IsMoe(l);
        if (NemoChonkLoraSites.TryParseExpertSite(proj, out _, out bool up)) return !moe ? null : up ? (Latent, ExpertFf) : (ExpertFf, Latent);
        return proj switch
        {
            "attn_q" => ssm ? (Hidden, SsmHeads * State) : (Hidden, Heads * HeadDim),
            "attn_k" => ssm ? (Hidden, Updates * SsmHeads * State) : (Hidden, HeadDim),
            "attn_v" => ssm ? (Hidden, Updates * SsmHeads * ValueDim) : (Hidden, HeadDim),
            "attn_output" => ssm ? (SsmHeads * ValueDim, Hidden) : (Heads * HeadDim, Hidden),
            "attn_gate" when ssm => (Hidden, SsmHeads * ValueDim),
            "ssm_alpha" when ssm => (Hidden, SsmHeads),
            "ssm_beta" when ssm => (Hidden, Updates * SsmHeads),
            "indexer.attn_q_b" when !ssm => (Hidden, IdxHeads * IdxDim),
            "indexer.attn_k" when !ssm => (Hidden, IdxDim),
            "indexer.proj" when !ssm => (Hidden, IdxHeads),
            "ffn_up" when !moe => (Hidden, DenseFf),
            "ffn_down" when !moe => (DenseFf, Hidden),
            "ffn_gate_inp" when moe => (Hidden, Experts),
            "ffn_latent_down" when moe => (Hidden, Latent),
            "ffn_latent_up" when moe => (Latent, Hidden),
            "ffn_up_shexp" when moe => (Hidden, ExpertFf),
            "ffn_down_shexp" when moe => (ExpertFf, Hidden),
            _ => null,
        };
    }

    /// <summary>Every layer site.</summary>
    public static IEnumerable<(int, string)> AllSites()
    {
        for (int l = 0; l < Layers; l++)
        {
            foreach (string s in NemoChonkLoraSites.DenseSites) if (Dims(l, s) is not null) yield return (l, s);
            if (IsMoe(l)) for (int e = 0; e < Experts; e++) { yield return (l, $"ffn_up_exps.{e}"); yield return (l, $"ffn_down_exps.{e}"); }
        }
    }

    /// <summary>The site groups the suites run alone (each spans every layer that has the site; expert groups span every expert).</summary>
    public static readonly string[] Groups = [.. NemoChonkLoraSites.DenseSites, "ffn_up_exps.*", "ffn_down_exps.*"];

    public static IEnumerable<(int, string)> Group(string g) => AllSites().Where(s => g.EndsWith('*') ? s.Item2.StartsWith(g[..^1], StringComparison.Ordinal) : s.Item2 == g);

    public static uint Seed(int seed, string name, int salt = 0)
    {
        uint h = 2166136261u;
        foreach (char c in name) h = (h ^ c) * 16777619u;
        h = (h ^ (uint)seed) * 16777619u; h = (h ^ (uint)salt) * 16777619u;
        return h & 0x7FFFFFFF;
    }

    /// <summary>
    /// An adapter over <paramref name="sites"/> (layer sites, plus <see cref="LoraAdapter.ModelLayerIndex"/> with <see cref="LoraAdapter.EmbedTokensSite"/> /
    /// <see cref="LoraAdapter.LmHeadSite"/>). With <paramref name="dora"/>, every site carries a magnitude vector of 0.6..1.6 x the merged row norm.
    /// </summary>
    public static LoraAdapter Adapter(string name, IEnumerable<(int Layer, string Proj)> sites, float alpha = Alpha, int seed = 11, float amp = 0.3f, bool dora = false)
    {
        var ad = new LoraAdapter(name, Rank, alpha, ["x"]);
        var tensors = dora ? Tensors() : null;
        foreach (var (l, proj) in sites)
        {
            var (i, o) = SiteDims(l, proj);
            var rng = new Random((int)Seed(seed, proj, l));
            nint b = LoraAdapter.AllocAligned((long)Rank * i), a = LoraAdapter.AllocAligned((long)o * Rank);
            float Draw() => ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long k = 0; k < (long)Rank * i; k++) ((float*)b)[k] = Draw();
            for (long k = 0; k < (long)o * Rank; k++) ((float*)a)[k] = Draw();
            nint m = 0;
            if (dora)
            {
                var w = new LoraLayerWeights(a, b, i, o);
                var merged = MergedRows(tensors!, l, proj, w, alpha / Rank);
                m = LoraAdapter.AllocAligned(o);
                for (int r = 0; r < o; r++)
                {
                    double ss = 0; for (int c = 0; c < i; c++) ss += merged[r][c] * merged[r][c];
                    ((float*)m)[r] = (float)(Math.Sqrt(ss) * (0.6 + rng.NextDouble()));
                }
            }
            ad.AddLayerWeights(l, proj, new LoraLayerWeights(a, b, i, o, MagnitudeHandle: m));
        }
        return ad;
    }

    private static (int In, int Out) SiteDims(int l, string proj)
    {
        if (l == LoraAdapter.ModelLayerIndex)
            return proj == LoraAdapter.EmbedTokensSite ? (Vocab, Hidden) : proj == LoraAdapter.LmHeadSite ? (Hidden, Vocab) : throw new ArgumentException(proj);
        return Dims(l, proj) ?? throw new ArgumentException($"layer {l} has no '{proj}'");
    }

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
        Add("token_embd.weight", 0.5f, 0f, Hidden, Vocab);
        Add("output.weight", 0.5f, 0f, Hidden, Vocab);
        Add("output_norm.weight", 0.1f, 1f, Hidden);
        Add("hc_head_read.weight", 0.2f, 0.6f, 3);
        for (int l = 0; l < Layers; l++)
        {
            string B(string s) => $"blk.{l}.{s}";
            Add(B("attn_norm.weight"), 0.1f, 1f, Hidden);
            Add(B("hc_attn_read.weight"), 0.2f, 0.6f, 3); Add(B("hc_attn_write.weight"), 0.3f, 1f, 3); Add(B("hc_attn_mix.weight"), 0.3f, 0.3f, 3, 3);
            if (IsSsm(l))
            {
                Add(B("attn_q.weight"), 0.4f, 0f, Hidden, SsmHeads * State);
                Add(B("attn_k.weight"), 0.4f, 0f, Hidden, Updates * SsmHeads * State);
                Add(B("attn_v.weight"), 0.4f, 0f, Hidden, Updates * SsmHeads * ValueDim);
                Add(B("attn_output.weight"), 0.4f, 0f, SsmHeads * ValueDim, Hidden);
                Add(B("attn_gate.weight"), 0.5f, 0f, Hidden, SsmHeads * ValueDim);
                Add(B("ssm_alpha.weight"), 0.5f, 0f, Hidden, SsmHeads);
                Add(B("ssm_beta.weight"), 0.5f, 0f, Hidden, Updates * SsmHeads);
                Add(B("ssm_conv1d.weight"), 0.4f, 0f, Conv, SsmChannels);
                Add(B("ssm_a.weight"), 0.3f, -0.8f, SsmHeads);
                Add(B("ssm_dt.bias"), 0.2f, 0f, SsmHeads);
                Add(B("ssm_norm.weight"), 0.1f, 1f, SsmHeads * ValueDim);
            }
            else
            {
                Add(B("attn_q.weight"), 0.5f, 0f, Hidden, Heads * HeadDim);
                Add(B("attn_k.weight"), 0.5f, 0f, Hidden, HeadDim);
                Add(B("attn_v.weight"), 0.5f, 0f, Hidden, HeadDim);
                Add(B("attn_output.weight"), 0.4f, 0f, Heads * HeadDim, Hidden);
                Add(B("indexer.attn_q_b.weight"), 0.6f, 0f, Hidden, IdxHeads * IdxDim);
                Add(B("indexer.attn_k.weight"), 0.6f, 0f, Hidden, IdxDim);
                Add(B("indexer.proj.weight"), 0.6f, 0f, Hidden, IdxHeads);
                Add(B("indexer.q_norm.weight"), 0.1f, 1f, Hidden); Add(B("indexer.q_norm.bias"), 0.1f, 0f, Hidden);
                Add(B("indexer.k_norm.weight"), 0.1f, 1f, IdxDim); Add(B("indexer.k_norm.bias"), 0.1f, 0f, IdxDim);
            }
            Add(B("ffn_norm.weight"), 0.1f, 1f, Hidden);
            Add(B("hc_ffn_read.weight"), 0.2f, 0.6f, 3); Add(B("hc_ffn_write.weight"), 0.3f, 1f, 3); Add(B("hc_ffn_mix.weight"), 0.3f, 0.3f, 3, 3);
            if (IsMoe(l))
            {
                Add(B("hc_moe_read.weight"), 0.2f, 0.6f, 3);
                Add(B("ffn_pre_exp_norm.weight"), 0.1f, 1f, Hidden);
                Add(B("ffn_gate_inp.weight"), 1.2f, 0f, Hidden, Experts);
                Add(B("exp_probs_b.bias"), 0.2f, 0f, Experts);
                Add(B("ffn_latent_down.weight"), 0.5f, 0f, Hidden, Latent);
                Add(B("ffn_latent_up.weight"), 0.5f, 0f, Latent, Hidden);
                Add(B("ffn_routed_norm.weight"), 0.1f, 1f, Latent);
                Add(B("ffn_up_shexp.weight"), 0.5f, 0f, Hidden, ExpertFf);
                Add(B("ffn_down_shexp.weight"), 0.4f, 0f, ExpertFf, Hidden);
                Add(B("ffn_up_exps.weight"), 0.6f, 0f, Latent, ExpertFf, Experts);
                Add(B("ffn_down_exps.weight"), 0.5f, 0f, ExpertFf, Latent, Experts);
            }
            else
            {
                Add(B("ffn_up.weight"), 0.5f, 0f, Hidden, DenseFf);
                Add(B("ffn_down.weight"), 0.4f, 0f, DenseFf, Hidden);
            }
        }
        return t;
    }

    /// <summary>GGUF tensor name and the output-row offset of a site (experts are stacked: expert j starts at row <c>j * rows-per-expert</c>).</summary>
    private static (string Name, long RowOffset) TensorOf(int l, string proj)
    {
        if (l == LoraAdapter.ModelLayerIndex) return (proj == LoraAdapter.EmbedTokensSite ? "token_embd.weight" : "output.weight", 0);
        if (NemoChonkLoraSites.TryParseExpertSite(proj, out int e, out bool up))
            return up ? ($"blk.{l}.ffn_up_exps.weight", (long)e * ExpertFf) : ($"blk.{l}.ffn_down_exps.weight", (long)e * Latent);
        return ($"blk.{l}.{proj}.weight", 0);   // the dense site names ARE the GGUF tensor names
    }

    /// <summary>The merged rows <c>W + s A B</c> of a site, as [out][in] in double.</summary>
    private static double[][] MergedRows(Dictionary<string, T> tensors, int l, string proj, in LoraLayerWeights w, float s)
    {
        var (name, rowOff) = TensorOf(l, proj);
        float[] W = tensors[name].Data;
        bool emb = l == LoraAdapter.ModelLayerIndex && proj == LoraAdapter.EmbedTokensSite;
        float* A = (float*)w.AHandle, Bm = (float*)w.BHandle;
        var rows = new double[w.OutputDim][];
        for (int o = 0; o < w.OutputDim; o++)
        {
            rows[o] = new double[w.InputDim];
            for (int i = 0; i < w.InputDim; i++)
            {
                double d = 0;
                for (int r = 0; r < Rank; r++) d += (double)A[o * Rank + r] * Bm[r * w.InputDim + i];
                // The embedding table is [vocab][hidden] in memory (token rows), the site is input = vocab, output = hidden.
                double baseW = emb ? W[(long)i * Hidden + o] : W[(rowOff + o) * w.InputDim + i];
                rows[o][i] = baseW + s * d;
            }
        }
        return rows;
    }

    /// <summary>The tensors the quantized-base variant stores quantized: the routed expert banks MXFP4 (as in the real model) and two latent-input projections Q8_0.</summary>
    public static QuantizationType? QuantizedType(string name) => name switch
    {
        _ when name.EndsWith(".ffn_up_exps.weight", StringComparison.Ordinal) || name.EndsWith(".ffn_down_exps.weight", StringComparison.Ordinal) => QuantizationType.MXFP4,
        _ when name.EndsWith(".ffn_latent_up.weight", StringComparison.Ordinal) || name.EndsWith(".ffn_down_shexp.weight", StringComparison.Ordinal) => QuantizationType.Q8_0,
        _ => null,
    };

    /// <summary>Valid random blocks: MXFP4 (E8M0 scale near 2^-3, random nibbles) or Q8_0 (F16 scale near 0.004, random int8).</summary>
    private static byte[] RandomBlocks(QuantizationType qt, int elements, Random rng)
    {
        int blocks = elements / 32;
        int bb = qt == QuantizationType.MXFP4 ? 17 : 34;
        var b = new byte[blocks * bb];
        rng.NextBytes(b);
        for (int k = 0; k < blocks; k++)
            if (qt == QuantizationType.MXFP4) b[k * bb] = (byte)(127 - 3 - rng.Next(2));
            else BitConverter.TryWriteBytes(b.AsSpan(k * bb, 2), (Half)(0.003f + 0.002f * (float)rng.NextDouble()));
        return b;
    }

    /// <summary>Writes the fixture GGUF; when <paramref name="merge"/> is given its deltas (and DoRA scales) are folded into the weights (the oracle).</summary>
    /// <param name="quantizedBases">Store the <see cref="QuantizedType"/> tensors as random valid MXFP4 / Q8_0 blocks (no merge: for the DoRA base-addressing test).</param>
    /// <param name="edits">Tensor-table edits for the contract tests (#2476): a name maps to the dims and type to write it with (zero data; an existing name is
    /// replaced, a new one is added), or to null to drop the tensor.</param>
    /// <param name="nextn">Number of nextn (MTP) blocks declared after the trunk (0 or 1): block_count and the per-layer arrays grow, no tensors are added.</param>
    public static void WriteGguf(string path, ILoraAdapter? merge = null, bool quantizedBases = false,
                                 IReadOnlyDictionary<string, (int[] Dims, QuantizationType Type)?>? edits = null, int nextn = 0)
    {
        if (quantizedBases && merge is not null) throw new ArgumentException("The quantized-base variant has no merged oracle.");
        var tensors = Tensors();
        if (merge is not null)
        {
            var updates = new List<(string Name, long RowOff, bool Emb, double[][] Rows)>();
            foreach (var (l, proj, _, w) in merge.EnumerateWeights()!)
            {
                var rows = MergedRows(tensors, l, proj, w, merge.ScaleFor(in w));
                if (w.HasMagnitude)
                    for (int o = 0; o < w.OutputDim; o++)
                    {
                        double ss = 0; foreach (double v in rows[o]) ss += v * v;
                        double gs = (double)(float)(Half)(((float*)w.MagnitudeHandle)[o] / Math.Sqrt(ss));   // the host stores g as F16
                        for (int i = 0; i < w.InputDim; i++) rows[o][i] *= gs;
                    }
                var (name, rowOff) = TensorOf(l, proj);
                updates.Add((name, rowOff, l == LoraAdapter.ModelLayerIndex && proj == LoraAdapter.EmbedTokensSite, rows));
            }
            foreach (var (name, rowOff, emb, rows) in updates)   // applied after every merge is computed from the BASE weights
            {
                float[] W = tensors[name].Data;
                for (int o = 0; o < rows.Length; o++)
                    for (int i = 0; i < rows[o].Length; i++)
                        if (emb) W[(long)i * Hidden + o] = (float)rows[o][i];
                        else W[(rowOff + o) * rows[o].Length + i] = (float)rows[o][i];
            }
        }
        var g = new GgufWriter();
        g.AddString("general.architecture", "nemochonk");
        g.AddUInt32("nemochonk.vocab_size", Vocab);
        g.AddUInt32("nemochonk.context_length", 64);
        g.AddUInt32("nemochonk.embedding_length", Hidden); g.AddUInt32("nemochonk.block_count", (uint)(Layers + nextn));
        if (nextn > 0) g.AddUInt32("nemochonk.nextn_predict_layers", (uint)nextn);
        g.AddUInt32("nemochonk.attention.head_count", Heads);
        g.AddInt32Array("nemochonk.attention.head_count_kv", Enumerable.Range(0, Layers).Select(l => IsSsm(l) ? 0 : 1).Concat(Enumerable.Repeat(1, nextn)).ToArray());
        g.AddUInt32("nemochonk.attention.key_length", HeadDim); g.AddUInt32("nemochonk.attention.value_length", HeadDim);
        g.AddInt32Array("nemochonk.feed_forward_length", Enumerable.Range(0, Layers).Select(l => IsMoe(l) ? 0 : DenseFf).Concat(Enumerable.Repeat(0, nextn)).ToArray());
        g.AddInt32Array("nemochonk.expert_feed_forward_length", Enumerable.Range(0, Layers).Select(l => IsMoe(l) ? ExpertFf : 0).Concat(Enumerable.Repeat(ExpertFf, nextn)).ToArray());
        g.AddFloat32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f); g.AddFloat32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
        g.AddUInt32("nemochonk.ssm.conv_kernel", Conv); g.AddUInt32("nemochonk.ssm.inner_size", SsmHeads * ValueDim); g.AddUInt32("nemochonk.ssm.state_size", State);
        g.AddUInt32("nemochonk.ssm.time_step_rank", SsmHeads); g.AddUInt32("nemochonk.ssm.group_count", SsmHeads);
        g.AddUInt32("nemochonk.hyper_connection.count", 3); g.AddUInt32("nemochonk.expert_gating_func", 2); g.AddUInt32("nemochonk.expert_shared_count", 1);
        g.AddUInt32("nemochonk.attention.indexer.top_k", TopK); g.AddUInt32("nemochonk.attention.indexer.head_count", IdxHeads); g.AddUInt32("nemochonk.attention.indexer.key_length", IdxDim);
        g.AddUInt32("nemochonk.expert_count", Experts); g.AddUInt32("nemochonk.expert_used_count", Used); g.AddUInt32("nemochonk.moe_latent_size", Latent);
        g.AddFloat32("nemochonk.expert_weights_scale", 2.5f); g.AddBool("nemochonk.expert_weights_norm", true);
        g.AddString("nemochonk.router_bias_space", "score");
        foreach (var (name, edit) in edits ?? new Dictionary<string, (int[] Dims, QuantizationType Type)?>())
        {
            if (edit is not { } e) continue;
            int bytesPer = e.Type switch { QuantizationType.F32 => 4, QuantizationType.F16 => 2, _ => throw new ArgumentException($"fixture edits are F32 or F16, not {e.Type}") };
            g.AddTensor(name, e.Dims, (uint)e.Type, new byte[Count(e.Dims) * bytesPer]);
        }
        foreach (var (name, t) in tensors)
        {
            if (edits is not null && edits.ContainsKey(name)) continue;   // replaced or dropped
            if (quantizedBases && QuantizedType(name) is { } qt)
            {
                g.AddTensor(name, t.Dims, (uint)qt, RandomBlocks(qt, t.Data.Length, new Random((int)Seed(9, name))));
                continue;
            }
            var bytes = new byte[t.Data.Length * 4];
            Buffer.BlockCopy(t.Data, 0, bytes, 0, bytes.Length);
            g.AddTensor(name, t.Dims, (uint)QuantizationType.F32, bytes);
        }
        File.WriteAllBytes(path, g.Build());
    }
}
