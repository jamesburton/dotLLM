using System.Buffers.Binary;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Tests.Unit.Models.Gguf;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Tiny two-layer deepseek2 (MLA) GGUF fixtures and adapters for the Vulkan <c>kv_a_proj_with_mqa</c> / <c>kv_b_proj</c> LoRA tests (#2158).
/// Hidden, heads, nope, rope, v and kvLora are pairwise distinct in both shapes (so nope * rank cannot be mistaken for v * rank, nor nope + v for 2 * nope, and a
/// transposed or mis-strided hook cannot pass), and each
/// layer has its own adapter factors, so a wrong-layer hook cannot pass either. The base projections are exact F32 or exactly
/// Q8_0-representable values, so the "adapter merged into the weights" model is the same network as base + runtime adapter.
/// </summary>
internal sealed class MlaKvLoraShape
{
    public required string Name { get; init; }
    public int Hidden { get; init; }
    public int Heads { get; init; }
    public int Nope { get; init; }
    public int Rope { get; init; }
    public int VHead { get; init; }
    public int KvLora { get; init; }
    /// <summary>Magnitude of the kv_a adapter factors: tuned per shape so the delta is comparable to the base row (the kv_a layernorm removes a swamping delta's magnitude, which would hide a scale error).</summary>
    public float KvAMag { get; init; } = 0.3f;
    public float KvBMag { get; init; } = 1.0f;
    /// <summary>Scale of the base attn_q weights: larger makes the attention scores (and so the Q-side kv_b and rope-K deltas) observable in the output.</summary>
    public float QScale { get; init; } = 0.1f;
    public int Inter { get; init; } = 24;
    public int Vocab { get; init; } = 8;
    public int Layers { get; init; } = 2;
    /// <summary>k_b / v_b stored as Q8_0 (the absorbed-MLA layout) when true, F32 (the expanded path) otherwise.</summary>
    public bool Q8KvB { get; init; }

    public int KvAOut => KvLora + Rope;
    public int KvBOut => Heads * (Nope + VHead);

    /// <summary>The expanded (pre-#913) path: every dimension tiny and non-square.</summary>
    public static MlaKvLoraShape Expanded { get; } = new() { Name = "expanded", Hidden = 20, Heads = 3, Nope = 4, Rope = 6, VHead = 8, KvLora = 12 };

    /// <summary>The absorbed path needs kv_lora 512, rope 64, nope / v multiples of 32 and Q8_0 k_b / v_b.</summary>
    public static MlaKvLoraShape Absorbed { get; } = new() { Name = "absorbed", Hidden = 48, Heads = 2, Nope = 96, Rope = 64, VHead = 32, KvLora = 512, Inter = 32, Q8KvB = true, KvAMag = 0.2f, QScale = 0.5f };
}

internal static class MlaKvLoraFixture
{
    public const float ControlFloor = 5e-3f;

    /// <summary>
    /// Deterministic pseudo-random value in [-scale, scale): a hash of (index, seed), NOT a cosine of the index. A cosine ramp over a row-major matrix is a rank-2 matrix, which
    /// confines every activation to a 2-D subspace and makes attention nearly insensitive to the scores, hiding Q-side and rope-K errors.
    /// </summary>
    private static float Gen(long i, int seed, float scale, float center = 0f)
    {
        uint x = unchecked((uint)(i * 2654435761L + seed * 40503L + 12345L) ^ (uint)((i >> 32) * 97L));
        x ^= x >> 15; x *= 0x2c1b3c6du; x ^= x >> 12; x *= 0x297a2d39u; x ^= x >> 15;
        return center + scale * ((x / 4294967296.0f) * 2f - 1f);
    }

    internal static float[] Values(long n, int seed, float scale, float center = 0f)
    {
        var v = new float[n];
        for (long i = 0; i < n; i++) v[i] = Gen(i, seed, scale, center);
        return v;
    }

    /// <summary>Q8_0 block quantise: returns the packed bytes and the exactly-dequantised values (what both CPU and Vulkan then read).</summary>
    private static (byte[] Bytes, float[] Dequant) Q8(float[] v)
    {
        int blocks = v.Length / 32;
        var bytes = new byte[blocks * 34];
        var deq = new float[v.Length];
        for (int b = 0; b < blocks; b++)
        {
            float amax = 0;
            for (int i = 0; i < 32; i++) amax = MathF.Max(amax, MathF.Abs(v[b * 32 + i]));
            Half d = (Half)(amax / 127f);
            float df = (float)d;
            BinaryPrimitives.WriteHalfLittleEndian(bytes.AsSpan(b * 34, 2), d);
            for (int i = 0; i < 32; i++)
            {
                int q = df == 0 ? 0 : (int)MathF.Round(v[b * 32 + i] / df);
                q = Math.Clamp(q, -127, 127);
                bytes[b * 34 + 2 + i] = (byte)(sbyte)q;
                deq[b * 32 + i] = q * df;
            }
        }
        return (bytes, deq);
    }

    private static void AddF32(GgufTestData b, string name, int[] shape, float[] v)
    {
        byte[] bytes = new byte[v.Length * 4];
        for (int i = 0; i < v.Length; i++) BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), v[i]);
        b.AddTensor(name, shape, quantType: 0, bytes);
    }

    /// <summary>Per-layer base k_b [Nope, KvLora, Heads] and v_b [KvLora, VHead, Heads] values (Q8_0-representable when the shape is absorbed).</summary>
    internal static (float[] KB, float[] VB, byte[]? KBytes, byte[]? VBytes) KvB(MlaKvLoraShape s, int layer)
    {
        float[] kb = Values((long)s.Nope * s.KvLora * s.Heads, 100 * (layer + 1) + 9, 0.1f);
        float[] vb = Values((long)s.KvLora * s.VHead * s.Heads, 100 * (layer + 1) + 10, 0.1f);
        if (!s.Q8KvB) return (kb, vb, null, null);
        var (kq, kd) = Q8(kb);
        var (vq, vd) = Q8(vb);
        return (kd, vd, kq, vq);
    }

    /// <summary>Adapter factors of one site: B [rank, in] and A [out, rank].</summary>
    internal sealed record Site(int Layer, string Proj, int In, int Out, float[] B, float[] A);

    public static List<Site> Sites(MlaKvLoraShape s, int rank, bool kvA, bool kvB)
    {
        var l = new List<Site>();
        float magA = s.KvAMag, magB = s.KvBMag;
        for (int layer = 0; layer < s.Layers; layer++)
        {
            if (kvA) l.Add(new Site(layer, "kv_a_proj_with_mqa", s.Hidden, s.KvAOut, Values((long)rank * s.Hidden, 7000 + layer * 13, magA), Values((long)s.KvAOut * rank, 7100 + layer * 13, magA)));
            if (kvB) l.Add(new Site(layer, "kv_b_proj", s.KvLora, s.KvBOut, Values((long)rank * s.KvLora, 7200 + layer * 13, magB), Values((long)s.KvBOut * rank, 7300 + layer * 13, magB)));
        }
        return l;
    }

    public static LoraAdapter Adapter(IReadOnlyList<Site> sites, int rank, float alpha)
    {
        var a = new LoraAdapter("mla-kv-lora", rank, alpha, targetModules: ["kv_a_proj_with_mqa", "kv_b_proj"]);
        foreach (var site in sites)
        {
            nint b = LoraAdapter.AllocAligned(site.B.Length);
            nint aa = LoraAdapter.AllocAligned(site.A.Length);
            unsafe
            {
                site.B.AsSpan().CopyTo(new Span<float>((void*)b, site.B.Length));
                site.A.AsSpan().CopyTo(new Span<float>((void*)aa, site.A.Length));
            }
            a.AddLayerWeights(site.Layer, site.Proj, new LoraLayerWeights(aa, b, site.In, site.Out));
        }
        return a;
    }

    /// <summary>
    /// Writes the GGUF. With <paramref name="merge"/> the adapter delta <c>(alpha / rank) * A * B</c> is added into the F32 kv_a / k_b / v_b weights (k_b / v_b then F32 even for
    /// the absorbed shape), which is the "adapter merged into F32 weights" reference.
    /// </summary>
    public static string Write(MlaKvLoraShape s, (IReadOnlyList<Site> Sites, int Rank, float Alpha)? merge = null)
    {
        var b = new GgufTestData(version: 3);
        b.AddString("general.architecture", "deepseek2");
        b.AddUInt32("deepseek2.embedding_length", (uint)s.Hidden);
        b.AddUInt32("deepseek2.block_count", (uint)s.Layers);
        b.AddUInt32("deepseek2.feed_forward_length", (uint)s.Inter);
        b.AddUInt32("deepseek2.attention.head_count", (uint)s.Heads);
        b.AddUInt32("deepseek2.attention.head_count_kv", 1);
        b.AddUInt32("deepseek2.context_length", 32);
        b.AddFloat32("deepseek2.attention.layer_norm_rms_epsilon", 1e-6f);
        b.AddUInt32("deepseek2.vocab_size", (uint)s.Vocab);
        b.AddFloat32("deepseek2.rope.freq_base", 10000.0f);
        b.AddUInt32("deepseek2.rope.dimension_count", (uint)s.Rope);
        b.AddUInt32("deepseek2.attention.q_lora_rank", 0);
        b.AddUInt32("deepseek2.attention.kv_lora_rank", (uint)s.KvLora);
        b.AddUInt32("deepseek2.attention.key_length", (uint)(s.KvLora + s.Rope));
        b.AddUInt32("deepseek2.attention.value_length", (uint)s.KvLora);
        b.AddUInt32("deepseek2.attention.key_length_mla", (uint)(s.Nope + s.Rope));
        b.AddUInt32("deepseek2.attention.value_length_mla", (uint)s.VHead);
        b.AddUInt32("deepseek2.leading_dense_block_count", (uint)s.Layers);

        AddF32(b, "token_embd.weight", [s.Hidden, s.Vocab], Values((long)s.Hidden * s.Vocab, 1, 0.5f));
        AddF32(b, "output_norm.weight", [s.Hidden], Values(s.Hidden, 2, 0.1f, 1f));
        AddF32(b, "output.weight", [s.Hidden, s.Vocab], Values((long)s.Hidden * s.Vocab, 3, 0.5f));
        for (int l = 0; l < s.Layers; l++)
        {
            string p = $"blk.{l}.";
            int sd = 100 * (l + 1);
            AddF32(b, p + "attn_norm.weight", [s.Hidden], Values(s.Hidden, sd + 4, 0.1f, 1f));
            AddF32(b, p + "ffn_norm.weight", [s.Hidden], Values(s.Hidden, sd + 5, 0.1f, 1f));
            AddF32(b, p + "attn_q.weight", [s.Hidden, s.Heads * (s.Nope + s.Rope)], Values((long)s.Hidden * s.Heads * (s.Nope + s.Rope), sd + 6, s.QScale));
            float[] kva = Values((long)s.Hidden * s.KvAOut, sd + 7, 0.1f);
            AddF32(b, p + "attn_kv_a_norm.weight", [s.KvLora], Values(s.KvLora, sd + 8, 0.1f, 1f));
            var (kb, vb, kq, vq) = KvB(s, l);
            if (merge is { } m)
            {
                float scale = m.Alpha / m.Rank;
                foreach (var site in m.Sites.Where(x => x.Layer == l))
                {
                    if (site.Proj == "kv_a_proj_with_mqa")
                    {
                        // kv_a_mqa tensor [Hidden, KvAOut] is row-major [out][hidden]
                        for (int o = 0; o < site.Out; o++)
                            for (int h = 0; h < site.In; h++)
                            {
                                float acc = 0;
                                for (int r = 0; r < m.Rank; r++) acc += site.A[o * m.Rank + r] * site.B[r * site.In + h];
                                kva[(long)o * site.In + h] += scale * acc;
                            }
                    }
                    else
                    {
                        // kv_b rows (h*(nope+v) + n) <-> k_b[(h*KvLora + j)*Nope + n]; rows (h*(nope+v) + nope + i) <-> v_b[(h*VHead + i)*KvLora + j]
                        for (int row = 0; row < site.Out; row++)
                        {
                            int h = row / (s.Nope + s.VHead), w = row % (s.Nope + s.VHead);
                            for (int j = 0; j < s.KvLora; j++)
                            {
                                float acc = 0;
                                for (int r = 0; r < m.Rank; r++) acc += site.A[row * m.Rank + r] * site.B[r * site.In + j];
                                if (w < s.Nope) kb[((long)h * s.KvLora + j) * s.Nope + w] += scale * acc;
                                else vb[((long)h * s.VHead + (w - s.Nope)) * s.KvLora + j] += scale * acc;
                            }
                        }
                    }
                }
                kq = null; vq = null;   // merged weights are F32
            }
            AddF32(b, p + "attn_kv_a_mqa.weight", [s.Hidden, s.KvAOut], kva);
            if (kq is not null) { b.AddTensor(p + "attn_k_b.weight", [s.Nope, s.KvLora, s.Heads], quantType: 8, kq); b.AddTensor(p + "attn_v_b.weight", [s.KvLora, s.VHead, s.Heads], quantType: 8, vq!); }
            else { AddF32(b, p + "attn_k_b.weight", [s.Nope, s.KvLora, s.Heads], kb); AddF32(b, p + "attn_v_b.weight", [s.KvLora, s.VHead, s.Heads], vb); }
            AddF32(b, p + "attn_output.weight", [s.Heads * s.VHead, s.Hidden], Values((long)s.Heads * s.VHead * s.Hidden, sd + 11, 0.1f));
            AddF32(b, p + "ffn_gate.weight", [s.Hidden, s.Inter], Values((long)s.Hidden * s.Inter, sd + 12, 0.1f));
            AddF32(b, p + "ffn_up.weight", [s.Hidden, s.Inter], Values((long)s.Hidden * s.Inter, sd + 13, 0.1f));
            AddF32(b, p + "ffn_down.weight", [s.Inter, s.Hidden], Values((long)s.Inter * s.Hidden, sd + 14, 0.1f));
        }
        return b.WriteToTempFile();
    }

    /// <summary>The CPU oracle for one token stream: a full recompute of the prefix (no cache) at the prefill and after each of <paramref name="decodeSteps"/> decode tokens, last row each time.</summary>
    public static float[] CpuStream(string path, MlaKvLoraShape s, int[] prefill, int decodeSteps, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        using var gguf = DotLLM.Models.Gguf.GgufFile.Open(path);
        var config = DotLLM.Models.Gguf.GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = DotLLM.Models.Architectures.TransformerModel.LoadFromGguf(gguf, config);
        var seq = new List<int>(prefill);
        var rows = new List<float>();
        for (int step = 0; step <= decodeSteps; step++)
        {
            if (step > 0) seq.Add(((step - 1) * 3 + 2) % s.Vocab);
            int[] t = seq.ToArray();
            using ITensor l = model.Forward(t, Enumerable.Range(0, t.Length).ToArray(), deviceId: -1, kvCache: null, adapter);
            float[] all = Copy(l);
            rows.AddRange(all[((t.Length - 1) * s.Vocab)..]);
        }
        return rows.ToArray();
    }

    /// <summary>A copy of a kv_b A factor with the nope rows (or the v rows) of every head zeroed: the Q-side (or V-side) half of the absorbed chain removed.</summary>
    public static float[] ZeroKvBRows(float[] a, MlaKvLoraShape s, int rank, bool nope)
    {
        var c = (float[])a.Clone();
        for (int h = 0; h < s.Heads; h++)
        {
            int from = h * (s.Nope + s.VHead) + (nope ? 0 : s.Nope), count = nope ? s.Nope : s.VHead;
            Array.Clear(c, from * rank, count * rank);
        }
        return c;
    }

    public static unsafe float[] Copy(ITensor t)
    {
        int n = t.Shape[0] * t.Shape[1];
        float[] a = new float[n];
        new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(a);
        return a;
    }

    public static float MaxAbsDiff(float[] a, float[] b)
    {
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }
}
