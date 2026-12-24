using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>Geometry of a random-weight <c>qwen4exp</c> test checkpoint. Defaults are the degenerate-shape-proof HF-tiny geometry.</summary>
/// <remarks>
/// Every ratio the head-broadcast conventions hide behind is deliberately unequal: 2 GDN key heads vs 4 value heads, 4 query heads over
/// 2 KV heads, 3 indexer heads. <see cref="Experts"/> = 512 with a tiny hidden size exercises the 512-expert router (top-10) at test cost.
/// </remarks>
internal sealed record Q4eGeometry
{
    public int Hidden { get; init; } = 64;
    public int Layers { get; init; } = 4;
    public int Heads { get; init; } = 4;
    public int KvHeads { get; init; } = 2;
    public int HeadDim { get; init; } = 32;
    public int RopeDim { get; init; } = 8;
    public int Experts { get; init; } = 8;
    public int TopK { get; init; } = 3;
    public int MoeInter { get; init; } = 32;
    public int SharedInter { get; init; } = 32;
    public int Nk { get; init; } = 2;
    public int Nv { get; init; } = 4;
    public int DState { get; init; } = 16;
    public int HcLowRank { get; init; } = 20;
    public int IdxHeads { get; init; } = 3;
    public int IdxDim { get; init; } = 16;
    public int Block { get; init; } = 4;
    public int Budget { get; init; } = 256;
    public int Vocab { get; init; } = 100;
    public int Context { get; init; } = 512;
    /// <summary>Rows of the n-gram table; the four head ranges are carved out of it.</summary>
    public int TableRows { get; init; } = 64;
    public int Streams => 4;
    public int PleHeadsPerNgram => 2;
    public int PleRowDim => Hidden / (2 * PleHeadsPerNgram);
}

/// <summary>Quantization choices per tensor family (<c>F32</c> = the family stays unquantised).</summary>
internal sealed record Q4eQuant
{
    public QuantizationType ExpertGateUp { get; init; } = QuantizationType.F32;
    public QuantizationType ExpertDown { get; init; } = QuantizationType.F32;
    public QuantizationType Proj { get; init; } = QuantizationType.F32;
    public QuantizationType HcDown { get; init; } = QuantizationType.F32;
    /// <summary>Gated-residual up projections (F32 unless a fixture mirrors the ISTA files' BF16 ones, #823).</summary>
    public QuantizationType HcUp { get; init; } = QuantizationType.F32;
    /// <summary>Gated-residual inject projections (F32 unless a fixture mirrors the real 35B file's Q8_0 <c>down_inject</c>, #2239 V4).</summary>
    public QuantizationType HcInject { get; init; } = QuantizationType.F32;
    /// <summary>GDN alpha / beta projections (F32 unless a fixture mirrors the real 35B file's Q8_0 <c>ssm_beta_alpha</c>, #2239).</summary>
    public QuantizationType GdnAlphaBeta { get; init; } = QuantizationType.F32;
    public QuantizationType Embed { get; init; } = QuantizationType.F32;
    public QuantizationType Table { get; init; } = QuantizationType.F32;
    public QuantizationType Indexer { get; init; } = QuantizationType.F32;

    public static Q4eQuant F32 => new();
    /// <summary>Q8_0 projections / embedding, Q8_0 gate+up and Q5_1 down experts (the real file's fallback-banks), Q4_K hc-down where K allows.</summary>
    public static Q4eQuant Q8Q51 => new()
    {
        ExpertGateUp = QuantizationType.Q8_0, ExpertDown = QuantizationType.Q5_1, Proj = QuantizationType.Q8_0,
        HcDown = QuantizationType.Q4_K, Embed = QuantizationType.Q8_0, Table = QuantizationType.F16, Indexer = QuantizationType.BF16,
    };
    /// <summary>The K-quant resident path: Q4_K gate/up and down (the test quantizer only writes Q4_K; needs hidden and moe_inter multiples of 256).</summary>
    /// <summary>The real UD-Q4_K_XL mix (#849): Q4_K gate/up experts, Q5_1 down experts (Q8_0 projections).</summary>
    public static Q4eQuant RealMixQ51 => new()
    {
        ExpertGateUp = QuantizationType.Q4_K, ExpertDown = QuantizationType.Q5_1, Proj = QuantizationType.Q8_0,
        HcDown = QuantizationType.Q4_K, Embed = QuantizationType.Q8_0, Table = QuantizationType.F16, Indexer = QuantizationType.BF16,
    };
    /// <summary>The real UD-Q4_K_XL layer 2 (#821): Q5_K gate/up experts with a Q8_0 down (it fell off the grouped prefill path).</summary>
    public static Q4eQuant RealMixQ5KQ80 => RealMixQ51 with { ExpertGateUp = QuantizationType.Q5_K, ExpertDown = QuantizationType.Q8_0 };
    /// <summary>The real UD-Q4_K_XL mix's Q8_0-down layers (#849): Q4_K gate/up, Q8_0 down.</summary>
    public static Q4eQuant RealMixQ80 => RealMixQ51 with { ExpertDown = QuantizationType.Q8_0 };
    /// <summary>The real UD-IQ4_XS mix (#823): IQ3_S gate/up experts, IQ4_NL down experts (Q8_0 projections). Expert bytes are random IQ blocks.</summary>
    public static Q4eQuant RealMixIq4Xs => RealMixQ51 with { ExpertGateUp = QuantizationType.IQ3_S, ExpertDown = QuantizationType.IQ4_NL };
    /// <summary>The UD-IQ4_XS layer whose gate/up is IQ4_XS (#823), IQ4_NL down.</summary>
    /// <summary>The real Qwen4-35B-A3B UD-Q4_K_M layers 0-7 (#2239 V1, "class A"): IQ4_XS gate/up experts (random IQ blocks) with a Q5_K down.</summary>
    public static Q4eQuant ClassA => RealMixQ51 with { ExpertGateUp = QuantizationType.IQ4_XS, ExpertDown = QuantizationType.Q5_K };
    /// <summary>The real Qwen4-35B-A3B UD-Q4_K_M layers 32-39 (#2467, "class C"): Q5_K gate/up experts with a Q6_K down.</summary>
    public static Q4eQuant ClassC => RealMixQ51 with { ExpertGateUp = QuantizationType.Q5_K, ExpertDown = QuantizationType.Q6_K };
    /// <summary>#2467: Q6_K gate/up AND down (no real file needs it; covers the Q6_K gate/up arm and, at hidden 256, a one-block 210-byte row).</summary>
    public static Q4eQuant Q6KBanks => RealMixQ51 with { ExpertGateUp = QuantizationType.Q6_K, ExpertDown = QuantizationType.Q6_K };
    /// <summary>Class A experts with the real 35B file's Q8_0 gated-residual down + inject (#2239 V4: the F16-activation GR GEMM path).</summary>
    public static Q4eQuant ClassAGrQ8 => ClassA with { HcDown = QuantizationType.Q8_0, HcInject = QuantizationType.Q8_0 };
    /// <summary>ISTA-style BF16 gated-residual projections with the UD-Q4_K_XL mix otherwise (#823).</summary>
    public static Q4eQuant HcBf16 => RealMixQ51 with { HcDown = QuantizationType.BF16, HcUp = QuantizationType.BF16 };
    public static Q4eQuant RealMixIq4XsGate => RealMixIq4Xs with { ExpertGateUp = QuantizationType.IQ4_XS };
    /// <summary>The ISTA GSQ-RCO mixes (#823): small-IQ gate/up experts with upstream-Q2_0 (or IQ4_NL) down experts.</summary>
    public static Q4eQuant IstaMix(QuantizationType gateUp, QuantizationType down) => RealMixIq4Xs with { ExpertGateUp = gateUp, ExpertDown = down };
    public static Q4eQuant KQuant => new()
    {
        ExpertGateUp = QuantizationType.Q4_K, ExpertDown = QuantizationType.Q4_K, Proj = QuantizationType.Q8_0,
        HcDown = QuantizationType.Q4_K, Embed = QuantizationType.Q8_0, Table = QuantizationType.F16, Indexer = QuantizationType.BF16,
    };
}

/// <summary>
/// Random-weight <c>qwen4exp</c> GGUF writer for GPU-vs-CPU-oracle parity (issue #818). The CPU oracle (<c>Qwen4ExpTransformerModel</c>) is
/// the reference, so no HF dump is needed and the geometry/quant can be anything the contract allows. Weights are scaled so activations
/// stay O(1) through the gated residual and MoE (a degenerate near-constant model would pass any parity test).
/// </summary>
internal static class Qwen4ExpRandomGguf
{
    /// <summary>
    /// Test-only Q5_K encoder (the shipped quantizer writes Q4_K): 8 sub-blocks of 32 with a 6-bit scale and a 6-bit min each, 5-bit values,
    /// ggml layout (d, dmin, 12 packed scale bytes, qh[32], qs[128]); x ~ d*sc*q - dmin*m.
    /// </summary>
    internal static byte[] EncodeQ5K(float[] x)
    {
        const int BlockBytes = 176;
        int nb = x.Length / 256;
        var outp = new byte[nb * BlockBytes];
        var scale = new float[8]; var min = new float[8]; var sc = new byte[8]; var mn = new byte[8];
        for (int b = 0; b < nb; b++)
        {
            var blk = x.AsSpan(b * 256, 256);
            for (int j = 0; j < 8; j++)
            {
                float lo = 0f, hi = float.MinValue;   // min is clamped to <= 0 so a zero maps to q*scale - min >= 0
                for (int i = 0; i < 32; i++) { float v = blk[32 * j + i]; if (v < lo) lo = v; if (v > hi) hi = v; }
                if (hi < 0) hi = 0;
                scale[j] = (hi - lo) / 31f; min[j] = -lo;
            }
            float maxScale = 0, maxMin = 0;
            for (int j = 0; j < 8; j++) { maxScale = MathF.Max(maxScale, scale[j]); maxMin = MathF.Max(maxMin, min[j]); }
            float d = maxScale > 0 ? maxScale / 63f : 0f, dmin = maxMin > 0 ? maxMin / 63f : 0f;
            Half dh = (Half)d, dminh = (Half)dmin;
            d = (float)dh; dmin = (float)dminh;
            for (int j = 0; j < 8; j++)
            {
                sc[j] = (byte)(d > 0 ? Math.Clamp((int)MathF.Round(scale[j] / d), 0, 63) : 0);
                mn[j] = (byte)(dmin > 0 ? Math.Clamp((int)MathF.Round(min[j] / dmin), 0, 63) : 0);
            }
            var o = outp.AsSpan(b * BlockBytes, BlockBytes);
            BitConverter.TryWriteBytes(o[0..2], dh); BitConverter.TryWriteBytes(o[2..4], dminh);
            var q = o.Slice(4, 12);
            for (int j = 0; j < 4; j++) { q[j] = (byte)(sc[j] & 63); q[j + 4] = (byte)(mn[j] & 63); }
            for (int j = 4; j < 8; j++)
            {
                q[j + 4] = (byte)((sc[j] & 0xF) | ((mn[j] & 0xF) << 4));
                q[j - 4] |= (byte)((sc[j] >> 4) << 6);
                q[j] |= (byte)((mn[j] >> 4) << 6);
            }
            var qh = o.Slice(16, 32); var qs = o.Slice(48, 128);
            for (int j = 0; j < 8; j++)
            {
                float step = d * sc[j], off = dmin * mn[j];
                for (int i = 0; i < 32; i++)
                {
                    int v = step > 0 ? Math.Clamp((int)MathF.Round((blk[32 * j + i] + off) / step), 0, 31) : 0;
                    int grp = j >> 1, hiHalf = j & 1;          // 64-element group; low or high 32 of it
                    int qsIdx = 32 * grp + i;
                    if (hiHalf == 0) qs[qsIdx] = (byte)((qs[qsIdx] & 0xF0) | (v & 0xF)); else qs[qsIdx] = (byte)((qs[qsIdx] & 0x0F) | ((v & 0xF) << 4));
                    if ((v & 16) != 0) qh[i] |= (byte)(1 << (2 * grp + hiHalf));
                }
            }
        }
        return outp;
    }

    /// <summary>
    /// A STANDALONE MTP-head file (#820) for the same geometry: only <c>blk.{Layers}.*</c> (a QSA + MoE block with its gated-residual modules)
    /// and the <c>nextn.*</c> tensors, like the released <c>mtp-*.gguf</c>. Pair it with <see cref="Build"/> of the same geometry as the trunk.
    /// </summary>
    public static byte[] BuildMtpOnly(Q4eGeometry g, Q4eQuant q, uint seed = 0xBEEF01u) => Build(g, q, seed, mtpHeadOnly: true);

    /// <param name="editTensor">Optional rewrite of one tensor's F32 values by name before it is encoded (the merged-weights oracle of the LoRA tests, #2161: use it with <see cref="Q4eQuant.F32"/>, where encoding is lossless).</param>
    public static byte[] Build(Q4eGeometry g, Q4eQuant q, uint seed = 0xA11CEu, bool mtpHeadOnly = false, bool edge0Skeleton = false, Func<string, float[], float[]>? editTensor = null)
    {
        const string arch = "qwen4exp";
        var rng = new Random(unchecked((int)seed));
        double Gauss() { double u = 1 - rng.NextDouble(), v = rng.NextDouble(); return Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * v); }
        float[] Randn(long n, float scale, float offset = 0f)
        {
            var a = new float[n];
            for (long i = 0; i < n; i++) a[i] = offset + scale * (float)Gauss();
            return a;
        }

        int H = g.Hidden, S = g.Streams, hcDim = S * H;
        int gdnV = g.Nv * g.DState, gdnK = g.Nk * g.DState, convDim = 2 * gdnK + gdnV;
        int numPleHeads = 2 * g.PleHeadsPerNgram;
        var w = new GgufWriter();
        w.AddString("general.architecture", arch);
        w.AddString("general.name", "random-qwen4exp");
        w.AddUInt32("general.alignment", 32);
        w.AddUInt32($"{arch}.block_count", (uint)g.Layers);
        w.AddUInt32($"{arch}.context_length", (uint)g.Context);
        w.AddUInt32($"{arch}.embedding_length", (uint)H);
        w.AddUInt32($"{arch}.attention.head_count", (uint)g.Heads);
        w.AddUInt32($"{arch}.attention.head_count_kv", (uint)g.KvHeads);
        w.AddInt32Array($"{arch}.rope.dimension_sections", [1, 1, 2, 0]);
        w.AddFloat32($"{arch}.rope.freq_base", 1.0e7f);
        w.AddFloat32($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        w.AddUInt32($"{arch}.expert_count", (uint)g.Experts);
        w.AddUInt32($"{arch}.expert_used_count", (uint)g.TopK);
        w.AddUInt32($"{arch}.attention.key_length", (uint)g.HeadDim);
        w.AddUInt32($"{arch}.attention.value_length", (uint)g.HeadDim);
        w.AddUInt32($"{arch}.expert_feed_forward_length", (uint)g.MoeInter);
        w.AddUInt32($"{arch}.expert_shared_feed_forward_length", (uint)g.SharedInter);
        w.AddUInt32($"{arch}.ssm.conv_kernel", 4);
        w.AddUInt32($"{arch}.ssm.state_size", (uint)g.DState);
        w.AddUInt32($"{arch}.ssm.group_count", (uint)g.Nk);
        w.AddUInt32($"{arch}.ssm.time_step_rank", (uint)g.Nv);
        w.AddUInt32($"{arch}.ssm.inner_size", (uint)gdnV);
        w.AddUInt32($"{arch}.full_attention_interval", 4);
        w.AddUInt32($"{arch}.rope.dimension_count", (uint)g.RopeDim);
        w.AddUInt32($"{arch}.hyper_connection.count", (uint)S);
        w.AddUInt32($"{arch}.hyper_connection.low_rank", (uint)g.HcLowRank);
        w.AddUInt32($"{arch}.attention.indexer.head_count", (uint)g.IdxHeads);
        w.AddUInt32($"{arch}.attention.indexer.key_length", (uint)g.IdxDim);
        w.AddUInt32($"{arch}.attention.indexer.top_k", (uint)g.Budget);
        var ratios = new int[g.Layers];
        for (int i = 0; i < g.Layers; i++) ratios[i] = (i + 1) % 4 == 0 ? g.Block : 0;
        w.AddInt32Array($"{arch}.attention.compress_ratios", ratios);

        // PLE on block 1 (zero-based), four head ranges carved out of TableRows.
        ulong per = (ulong)(g.TableRows / numPleHeads);
        var vocabs = Enumerable.Repeat(per, numPleHeads).ToArray();
        var offsets = Enumerable.Range(0, numPleHeads).Select(i => (ulong)i * per).ToArray();
        w.AddInt32Array($"{arch}.ple.layers", [1]);
        w.AddUInt32($"{arch}.ple.ngram_size", 3);
        w.AddUInt32($"{arch}.ple.heads_per_ngram", (uint)g.PleHeadsPerNgram);
        w.AddUInt32($"{arch}.ple.conv_kernel", 4);
        w.AddUInt32($"{arch}.ple.eos_token_id", 5);
        w.AddUInt32($"{arch}.embedding_length_per_layer_input", (uint)g.PleRowDim);
        w.AddUInt64Array($"{arch}.ple.layer_multipliers", [23703573157769UL, 20109073645365UL, 18446744073709551557UL]);   // the last is above 2^63
        w.AddUInt64Array($"{arch}.ple.head_offsets", offsets);
        w.AddUInt64Array($"{arch}.ple.head_vocab_sizes", vocabs);

        w.AddString("tokenizer.ggml.model", "llama");
        w.AddStringArray("tokenizer.ggml.tokens", Enumerable.Range(0, g.Vocab).Select(i => i == 5 ? "<eos>" : $"tok{i}").ToArray());
        w.AddFloat32Array("tokenizer.ggml.scores", new float[g.Vocab]);
        w.AddInt32Array("tokenizer.ggml.token_type", Enumerable.Repeat(1, g.Vocab).ToArray());
        w.AddUInt32("tokenizer.ggml.bos_token_id", 1);
        w.AddUInt32("tokenizer.ggml.eos_token_id", 5);
        w.AddUInt32("tokenizer.ggml.unknown_token_id", 0);

        void Add(string name, int[] dims, float[] data, QuantizationType qt)
        {
            // Quantised rows need ne0 to be a block multiple; otherwise the family silently stays F32 (the contract allows any type per tensor).
            int block = qt switch { QuantizationType.Q4_K or QuantizationType.Q5_K or QuantizationType.Q6_K or QuantizationType.IQ3_S or QuantizationType.IQ4_XS
                or QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS or QuantizationType.IQ2_S or QuantizationType.IQ3_XXS or QuantizationType.IQ1_M => 256, QuantizationType.Q2_0 => 64, QuantizationType.F32 or QuantizationType.F16 or QuantizationType.BF16 => 1, _ => 32 };
            if (dims[0] % block != 0) qt = QuantizationType.F32;
            if (editTensor is not null) data = editTensor(name, data);
            byte[] bytes;
            if (qt == QuantizationType.F32)
            {
                bytes = new byte[data.Length * 4];
                Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
            }
            else if (qt == QuantizationType.BF16)
            {
                bytes = new byte[data.Length * 2];
                for (int i = 0; i < data.Length; i++)
                {
                    uint bits = BitConverter.SingleToUInt32Bits(data[i]);
                    ushort bf = (ushort)((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
                    bytes[2 * i] = (byte)bf; bytes[2 * i + 1] = (byte)(bf >> 8);
                }
            }
            else if (qt == QuantizationType.F16)
            {
                bytes = new byte[data.Length * 2];
                for (int i = 0; i < data.Length; i++)
                    BitConverter.TryWriteBytes(bytes.AsSpan(2 * i), (Half)data[i]);
            }
            else if (qt == QuantizationType.Q5_K) bytes = EncodeQ5K(data);
            else if (qt == QuantizationType.Q6_K) bytes = DotLLM.Tests.Unit.Vulkan.Q6KFixture.QuantizeRows(data, data.Length / dims[0], dims[0]);   // #2467
            else if (IsRandomIq(qt))
                bytes = EncodeRandomIq(data, dims[0], qt);
            else bytes = Quantize.FromFloat32(data, data.Length, qt);
            w.AddTensor(name, dims, (uint)qt, bytes);
        }
        void Mat(string name, int ne0, int ne1, QuantizationType qt, float gain = 1f)
            => Add(name, [ne0, ne1], Randn((long)ne0 * ne1, gain / MathF.Sqrt(ne0)), qt);
        void Norm(string name, int n) => Add(name, [n], Randn(n, 0.05f, 1f), QuantizationType.F32);

        if (!mtpHeadOnly)
        {
            Mat("token_embd.weight", H, g.Vocab, q.Embed, gain: 1.5f * MathF.Sqrt(H));
            Mat("output.weight", H, g.Vocab, q.Embed, gain: 3f);
            Norm("output_hc_norm.weight", hcDim);
            Mat("output_hc_down.weight", hcDim, g.HcLowRank, q.HcDown);
            Mat("output_hc_up.weight", g.HcLowRank, hcDim, q.HcUp, gain: 2f);
            if (!edge0Skeleton) Add("per_layer_token_embd.weight", [g.PleRowDim, g.TableRows], Randn((long)g.PleRowDim * g.TableRows, 0.5f), q.Table);   // an Edge0 skeleton keeps the table in ple-fp8.gguf
        }

        if (mtpHeadOnly)
        {
            // the released head file carries its own embedding / LM head (unused: mtp_use_dedicated_embeddings = false) and nothing else of the trunk
            Mat("token_embd.weight", H, g.Vocab, q.Embed, gain: 1.5f * MathF.Sqrt(H));
            Mat("output.weight", H, g.Vocab, q.Embed, gain: 3f);
        }

        for (int il = mtpHeadOnly ? g.Layers : 0; il < (mtpHeadOnly ? g.Layers + 1 : g.Layers); il++)
        {
            string b = $"blk.{il}.";
            bool attention = mtpHeadOnly || (il + 1) % 4 == 0;
            foreach (string m in new[] { "hc_attn_", "hc_ffn_" })
            {
                Norm(b + m + "norm.weight", hcDim);
                Mat(b + m + "down.weight", hcDim, g.HcLowRank, q.HcDown);
                Mat(b + m + "up.weight", g.HcLowRank, hcDim, q.HcUp, gain: 2f);
                Mat(b + m + "inject.weight", hcDim, S, q.HcInject);   // same random stream as the former F32-only Add
            }

            if (attention)
            {
                Mat(b + "attn_q.weight", H, 2 * g.Heads * g.HeadDim, q.Proj, gain: 2f);
                Mat(b + "attn_k.weight", H, g.KvHeads * g.HeadDim, q.Proj, gain: 2f);
                Mat(b + "attn_v.weight", H, g.KvHeads * g.HeadDim, q.Proj);
                Mat(b + "attn_output.weight", g.Heads * g.HeadDim, H, q.Proj);
                Norm(b + "attn_q_norm.weight", g.HeadDim);
                Norm(b + "attn_k_norm.weight", g.HeadDim);
                Mat(b + "indexer.q_proj.weight", H, g.IdxHeads * g.IdxDim, q.Indexer);
                Mat(b + "indexer.k_proj.weight", H, g.IdxDim, q.Indexer);
                Norm(b + "indexer.q_norm.weight", g.IdxDim);
                Norm(b + "indexer.k_norm.weight", g.IdxDim);
            }
            else
            {
                Mat(b + "attn_qkv.weight", H, convDim, q.Proj);
                Mat(b + "attn_gate.weight", H, gdnV, q.Proj);
                Add(b + "ssm_conv1d.weight", [4, convDim], Randn(4L * convDim, 0.4f), QuantizationType.F32);
                Add(b + "ssm_dt.bias", [g.Nv], Randn(g.Nv, 0.1f), QuantizationType.F32);
                var a = Randn(g.Nv, 0.25f, -0.7f);
                for (int i = 0; i < a.Length; i++) a[i] = -MathF.Abs(a[i]) - 0.1f;   // decay base must be negative
                Add(b + "ssm_a", [g.Nv], a, QuantizationType.F32);
                Mat(b + "ssm_beta.weight", H, g.Nv, q.GdnAlphaBeta);
                Mat(b + "ssm_alpha.weight", H, g.Nv, q.GdnAlphaBeta);
                Norm(b + "ssm_norm.weight", g.DState);
                Mat(b + "ssm_out.weight", gdnV, H, q.Proj);
            }

            if (il == 1)
            {
                Mat(b + "ple_key.weight", H, hcDim, q.Proj);
                Mat(b + "ple_value.weight", H, H, q.Proj);
                Norm(b + "ple_norm_key.weight", hcDim);
                Norm(b + "ple_norm_query.weight", hcDim);
                Norm(b + "ple_norm_conv.weight", hcDim);
                Add(b + "ple_conv1d.weight", [4, hcDim], Randn(4L * hcDim, 0.4f), QuantizationType.F32);
            }

            // Router weights scaled up so the top-k boundary has margin (discrete routing flips are the usual parity-noise source).
            // An Edge0 skeleton (#2183) has a BF16 router, no routed banks (they are the strata pack) and the sigmoid gate shaped [embd, 1].
            Mat(b + "ffn_gate_inp.weight", H, g.Experts, edge0Skeleton ? QuantizationType.BF16 : QuantizationType.F32, gain: edge0Skeleton ? 16f : 4f);   // Edge0: a wider top-k margin (the routed output is large, so one flipped expert dominates a logit row)
            if (!edge0Skeleton)
            {
                Add(b + "ffn_down_exps.weight", [g.MoeInter, H, g.Experts], Randn((long)g.MoeInter * H * g.Experts, 1f / MathF.Sqrt(g.MoeInter)), q.ExpertDown);
                Add(b + "ffn_gate_exps.weight", [H, g.MoeInter, g.Experts], Randn((long)H * g.MoeInter * g.Experts, 1f / MathF.Sqrt(H)), q.ExpertGateUp);
                Add(b + "ffn_up_exps.weight", [H, g.MoeInter, g.Experts], Randn((long)H * g.MoeInter * g.Experts, 1f / MathF.Sqrt(H)), q.ExpertGateUp);
            }
            Add(b + "ffn_gate_inp_shexp.weight", edge0Skeleton ? [H, 1] : [H], Randn(H, 1f / MathF.Sqrt(H)), QuantizationType.F32);
            Mat(b + "ffn_gate_shexp.weight", H, g.SharedInter, q.Proj);
            Mat(b + "ffn_up_shexp.weight", H, g.SharedInter, q.Proj);
            Mat(b + "ffn_down_shexp.weight", g.SharedInter, H, q.Proj);

            if (mtpHeadOnly)
            {
                Mat(b + "nextn.eh_proj.weight", 2 * H, H, q.Proj, gain: 2f);
                Norm(b + "nextn.enorm.weight", H);
                Norm(b + "nextn.hnorm.weight", hcDim);
                Norm(b + "nextn.hc_head_norm.weight", hcDim);
                Mat(b + "nextn.hc_head_down.weight", hcDim, g.HcLowRank, q.HcDown);
                Mat(b + "nextn.hc_head_up.weight", g.HcLowRank, hcDim, q.HcUp, gain: 2f);
            }
        }
        return w.Build();
    }

    /// <summary>Degenerate-shape-proof tiny geometry with 8 experts (top-3).</summary>
    public static Q4eGeometry Tiny => new();

    /// <summary>
    /// The TurboQuant-on-qwen4exp fixture geometry (#2299): head dim 64 (a TurboQuant-eligible width that stays cheap), 8 query heads over 2 KV heads
    /// (GQA group 4, so a <c>h % G</c> head index is not <c>h / G</c>), 4 distinct K / V heads, and a 32-token QSA budget (8 blocks of 4) so that exactly dense
    /// up to 35 tokens and every row from 35 on is SPARSE: a 100-token prompt has 65 sparse rows. Eight layers, so two of them (3 and 7) are QSA layers.
    /// Pair it with <see cref="BuildMtpOnly"/> of the same geometry for the MTP-head variant. What it must be able to show is pinned by
    /// <c>Qwen4ExpTqFixtureTests</c> by substitution, not asserted here.
    /// </summary>
    public static Q4eGeometry TqQsa => new() { Layers = 8, Heads = 8, KvHeads = 2, HeadDim = 64, RopeDim = 16, Budget = 32, Block = 4, Context = 512 };

    /// <summary>512 experts / top-10 (the released router) on a tiny hidden size.</summary>
    public static Q4eGeometry Experts512 => new() { Experts = 512, TopK = 10 };

    /// <summary>
    /// The released attention geometry: head_dim 256 with 64 rotary dims (so the hd256 flash-coopmat prefill and the split-KV decode kernels are
    /// selected, as on the real file), 4 query heads over 2 KV heads, an indexer wide enough to hold the 64 rotary dims.
    /// </summary>
    public static Q4eGeometry Hd256 => new() { HeadDim = 256, RopeDim = 64, IdxDim = 64 };

    /// <summary>
    /// Hidden size and expert width 256 so Q4_K banks are legal and stay resident (Q4_K indexed MMVQ at T==1, dp4a MMQ at T&gt;1); 16 experts
    /// top-4, 2 key vs 4 value GDN heads, 4 query heads over 2 KV heads. Q4_K down means the grouped coopmat prefill and the fused
    /// single-token MoE decode (both need a Q5_K / Q6_K down bank) are NOT exercised here.
    /// </summary>
    public static Q4eGeometry Inter640 => KQuant256 with { MoeInter = 640 };

    /// <summary>
    /// Random IQ blocks (the test tree has no IQ quantizer): any code / sign / scale byte decodes, so the bytes are random with the leading
    /// fp16 super-scale of every block rescaled so the dequantized rms matches the Gaussian the float data was drawn with (the model stays
    /// well conditioned). CPU oracle and Vulkan read the same bytes, which is all a parity test needs.
    /// </summary>
    private static bool IsRandomIq(QuantizationType qt) => qt is QuantizationType.IQ3_S or QuantizationType.IQ4_XS or QuantizationType.IQ4_NL
        or QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS or QuantizationType.IQ2_S or QuantizationType.IQ3_XXS or QuantizationType.Q2_0 or QuantizationType.IQ1_M;

    private static unsafe byte[] EncodeRandomIq(float[] data, int rowElems, QuantizationType qt)
    {
        long n = data.Length;
        long rowBytes = Dequantize.RowByteSize(rowElems, qt);
        long rows = n / rowElems;
        int blockBytes = QuantFormat.TryGetInfo(qt)!.Value.BlockBytes;
        var rng = new Random(unchecked((int)(n * 31 + (int)qt * 7919 + rowElems)));
        var bytes = new byte[rows * rowBytes];
        rng.NextBytes(bytes);
        double target = 0;
        for (long i = 0; i < n; i++) target += (double)data[i] * data[i];
        target = Math.Sqrt(target / n);
        for (long b = 0; b + blockBytes <= bytes.Length; b += blockBytes)
        {
            DotLLM.Tests.Unit.Vulkan.IqBlockScale.Set(bytes, b, blockBytes, (Half)0.01f);
        }
        // Measure the rms of the first rows at d = 0.01 and rescale every d (fp16) to hit the target.
        long probeRows = Math.Min(rows, 8);
        var probe = new float[rowElems];
        double ss = 0;
        fixed (byte* p = bytes)
            for (long r = 0; r < probeRows; r++)
            {
                Dequantize.ToFloat32((nint)(p + r * rowBytes), rowElems, qt, probe);
                foreach (float v in probe) ss += (double)v * v;
            }
        double rms = Math.Sqrt(ss / (probeRows * rowElems));
        float scale = rms > 0 ? (float)(0.01 * target / rms) : 0.01f;
        for (long b = 0; b + blockBytes <= bytes.Length; b += blockBytes)
        {
            DotLLM.Tests.Unit.Vulkan.IqBlockScale.Set(bytes, b, blockBytes, (Half)scale);
        }
        return bytes;
    }

    /// <summary>Expert width 96 (a multiple of 32 but NOT of 64 or 256): the legacy-quant MMVQ decode applies, the grouped prefill must fall back (#849).</summary>
    public static Q4eGeometry Inter96 => KQuant256 with { MoeInter = 96 };

    /// <summary>The real file's expert count with 640-wide experts (#849): 512 experts, top-10, K-quant-legal hidden.</summary>
    public static Q4eGeometry Real512x640 => KQuant256 with { MoeInter = 640, Experts = 512, TopK = 10 };

    /// <summary>#2239: 512-wide experts (two Q5_K super-blocks per down row) on the K-quant-legal 256 hidden; the 4/16-expert router leaves ~2-10 rows per expert at 40 tokens.</summary>
    public static Q4eGeometry Inter512 => KQuant256 with { MoeInter = 512 };

    /// <summary>
    /// #2467: 768-wide experts, so a Q6_K down row is 3 super-blocks = 630 bytes, NOT a whole number of uints (210 = 2 mod 4): a kernel that strides
    /// expert rows by <c>rowBytes / 4</c> uints lands mid-row from the second row on. The real file's 512 (two blocks, 420 bytes) cannot show that.
    /// </summary>
    public static Q4eGeometry Inter768 => KQuant256 with { MoeInter = 768 };

    public static Q4eGeometry KQuant256 => new()
    {
        Hidden = 256, Heads = 4, KvHeads = 2, HeadDim = 64, RopeDim = 16, Experts = 16, TopK = 4, MoeInter = 256, SharedInter = 256,
        Nk = 2, Nv = 4, DState = 32, HcLowRank = 32, IdxHeads = 3, IdxDim = 32, Vocab = 128,
    };
}
