using System.Buffers;
using System.Numerics.Tensors;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;

namespace DotLLM.Models.Edge0;

/// <summary>
/// CPU reference forward of one Edge0 latent-MoE layer (the MoE half of a block, shared expert included). Semantics are those of
/// edge0-strata <c>latent_cpu_verify.cpp</c> / the <c>andynoodles/edge0-vllm</c> converter oracle (<c>latent_moe_reference</c>):
/// <code>
/// p = softmax(router · x); top-k by p (ties to the lower index); w = p / sum(p of the top-k)
/// xl_g = (D_g · x) ⊙ (1/s)                       (g = D/U group of an expert; 1/s only for the Q3_K build)
/// h_j  = silu(gate_e · xl_g) ⊙ (up_e · xl_g)       (Q3_K rows, read in place)
/// z_g  = Σ_{j: g_j = g} w_j · down_e · h_j         (IQ4_NL rows, read in place)
/// out  = Σ_g U_g · z_g  +  sigmoid(w_sh · x) · down_sh(silu(gate_sh x) ⊙ up_sh x)
/// </code>
/// Quantized weights are never widened: gate/up/down run through the existing quantized GEMM kernels on the mmap'd pack bytes.
/// </summary>
public static unsafe class Edge0LatentMoe
{
    /// <summary>The shared expert (<c>ffn_{gate,up,down}_shexp</c> + the sigmoid gate <c>ffn_gate_inp_shexp</c>) of a layer, raw GGUF views.</summary>
    /// <param name="Gate">Pointer to the gate projection (<paramref name="Intermediate"/> rows of <c>Hidden</c> inputs).</param>
    /// <param name="Up">Pointer to the up projection.</param>
    /// <param name="Down">Pointer to the down projection (<c>Hidden</c> rows of <paramref name="Intermediate"/> inputs).</param>
    /// <param name="GateUpType">Storage type of gate and up.</param>
    /// <param name="DownType">Storage type of down.</param>
    /// <param name="Intermediate">Shared-expert FFN width (640).</param>
    /// <param name="InputGate">F32 <c>[Hidden]</c> sigmoid-gate weights; <see langword="null"/> = ungated.</param>
    public readonly record struct SharedExpert(nint Gate, nint Up, nint Down, QuantizationType GateUpType, QuantizationType DownType,
        int Intermediate, float[]? InputGate);

    /// <summary>Tokens processed per chunk (bounds the latent scratch; chunking does not change a token's result).</summary>
    private const int ChunkTokens = 64;

    /// <summary>
    /// Runs the MoE half of <paramref name="layer"/> for <paramref name="tokens"/> rows with an F32 router.
    /// </summary>
    /// <param name="pack">The opened pack.</param>
    /// <param name="layer">Layer index.</param>
    /// <param name="router">F32 router matrix <c>[experts][hidden]</c> (<c>ffn_gate_inp</c>).</param>
    /// <param name="topK">Experts per token (10).</param>
    /// <param name="normTopKProb">Renormalise the top-k probabilities (true for Edge0).</param>
    /// <param name="shared">Shared expert, or null to skip it.</param>
    /// <param name="x">Input <c>[tokens][hidden]</c>.</param>
    /// <param name="y">Output <c>[tokens][hidden]</c>, fully overwritten.</param>
    /// <param name="tokens">Row count.</param>
    /// <param name="pool">Optional thread pool.</param>
    /// <param name="adapter">Optional runtime LoRA adapter: routed-expert deltas at the latent width (#2162).</param>
    public static void Forward(Edge0Pack pack, int layer, ReadOnlySpan<float> router, int topK, bool normTopKProb,
        in SharedExpert? shared, ReadOnlySpan<float> x, Span<float> y, int tokens, ComputeThreadPool? pool = null, ILoraAdapter? adapter = null)
    {
        ArgumentNullException.ThrowIfNull(pack);
        if (router.Length < (long)pack.Experts * pack.Hidden) throw new ArgumentException("router too small.", nameof(router));
        ForwardCore(pack, layer, router, 0, topK, normTopKProb, in shared, x, y, tokens, pool, adapter);
    }

    /// <summary>
    /// Runs the MoE half of <paramref name="layer"/> with the router (<c>ffn_gate_inp.weight</c>, BF16 in the skeleton GGUF) read in place:
    /// no F32 copy of the <c>[experts][hidden]</c> matrix is made.
    /// </summary>
    /// <param name="pack">The opened pack.</param>
    /// <param name="layer">Layer index.</param>
    /// <param name="routerBf16">Pointer to the BF16 router matrix <c>[experts][hidden]</c> (a mapped GGUF tensor).</param>
    /// <param name="topK">Experts per token (10).</param>
    /// <param name="normTopKProb">Renormalise the top-k probabilities (true for Edge0).</param>
    /// <param name="shared">Shared expert, or null to skip it.</param>
    /// <param name="x">Input <c>[tokens][hidden]</c>.</param>
    /// <param name="y">Output <c>[tokens][hidden]</c>, fully overwritten.</param>
    /// <param name="tokens">Row count.</param>
    /// <param name="pool">Optional thread pool (router logits, D/U, expert GEMMs).</param>
    /// <param name="adapter">Optional runtime LoRA adapter: routed-expert deltas at the latent width (#2162).</param>
    public static void ForwardBf16Router(Edge0Pack pack, int layer, nint routerBf16, int topK, bool normTopKProb,
        in SharedExpert? shared, ReadOnlySpan<float> x, Span<float> y, int tokens, ComputeThreadPool? pool = null, ILoraAdapter? adapter = null)
    {
        ArgumentNullException.ThrowIfNull(pack);
        if (routerBf16 == 0) throw new ArgumentNullException(nameof(routerBf16));
        ForwardCore(pack, layer, default, routerBf16, topK, normTopKProb, in shared, x, y, tokens, pool, adapter);
    }

    private static void ForwardCore(Edge0Pack pack, int layer, ReadOnlySpan<float> routerF32, nint routerBf16, int topK, bool normTopKProb,
        in SharedExpert? shared, ReadOnlySpan<float> x, Span<float> y, int tokens, ComputeThreadPool? pool, ILoraAdapter? adapter)
    {
        int H = pack.Hidden;
        if (x.Length < (long)tokens * H) throw new ArgumentException("x too small.", nameof(x));
        if (y.Length < (long)tokens * H) throw new ArgumentException("y too small.", nameof(y));
        if (tokens <= 0) return;
        var scratch = new Scratch(pack, topK, Math.Min(ChunkTokens, tokens));
        try
        {
            for (int t0 = 0; t0 < tokens; t0 += ChunkTokens)
            {
                int tc = Math.Min(ChunkTokens, tokens - t0);
                ForwardChunk(pack, layer, routerF32, routerBf16, topK, normTopKProb, ref scratch, x.Slice(t0 * H, tc * H), y.Slice(t0 * H, tc * H), tc, pool, adapter);
                if (shared is { } sh) AddShared(sh, H, x.Slice(t0 * H, tc * H), y.Slice(t0 * H, tc * H), tc, pool, adapter, layer);
            }
        }
        finally { scratch.Dispose(); }
    }

    private static void ForwardChunk(Edge0Pack pack, int layer, ReadOnlySpan<float> routerF32, nint routerBf16, int k, bool norm,
        ref Scratch s, ReadOnlySpan<float> x, Span<float> y, int T, ComputeThreadPool? pool, ILoraAdapter? adapter)
    {
        int H = pack.Hidden, L = pack.Latent, G = pack.Groups, E = pack.Experts, V = T * k;
        Span<int> assignExpert = s.AssignExpert.AsSpan(0, V), cursors = s.Cursors.AsSpan(0, E + 1), bucketTokens = s.BucketTokens.AsSpan(0, V),
            bucketSlots = s.BucketSlots.AsSpan(0, V), unique = s.UniqueBuf.AsSpan(0, s.UniqueLen);
        Span<float> assignWeight = s.AssignWeight.AsSpan(0, V);
        MoeSwiGluMlp.Route(x, routerF32, assignExpert, assignWeight, cursors, bucketTokens, bucketSlots, unique, E, k, H, T, norm,
            pool: pool, gateWeightsBf16: routerBf16, loraAdapter: adapter, loraLayer: layer, routerLora: adapter is not null);   // #2162: router LoRA joins the raw logits before the top-k (an adapter can change the selected experts)

        // Which groups does this chunk touch? Only those D/U are applied.
        ReadOnlySpan<int> labels = pack.Labels(layer);
        Span<int> slotOf = stackalloc int[G];
        slotOf.Fill(-1);
        int used = 0;
        for (int v = 0; v < V; v++)
        {
            int g = labels[assignExpert[v]];
            if (slotOf[g] < 0) slotOf[g] = used++;
        }

        // ── D, then the column scale: xl[g][t] = (D_g x_t) * (1/s), one T x L slab per used group ──
        float[] xlBuf = s.Xl;
        ReadOnlySpan<float> inv = pack.InverseColumnScale(layer);
        for (int g = 0; g < G; g++)
        {
            if (slotOf[g] < 0) continue;
            Span<float> slab = xlBuf.AsSpan(slotOf[g] * T * L, T * L);
            fixed (float* xp = x) fixed (float* op = slab)
                GemmLatentDense(pack.D(layer, g), pack.LatentDenseType, xp, op, L, H, T, pool);
            if (!inv.IsEmpty)
                for (int t = 0; t < T; t++)
                    TensorPrimitives.Multiply(slab.Slice(t * L, L), inv, slab.Slice(t * L, L));
        }

        // ── virtual tokens: one (token, expert) pair per row, k' = 1; hidden' row = that expert's group latent ──
        float[] hidden = s.Hidden, yv = s.Yv;
        int[] vCursors = s.VCursors, vTokens = s.VTokens, vSlots = s.VSlots, vUnique = s.VUniqueBuf;
        Array.Clear(vCursors, 0, E + 1);
        for (int v = 0; v < V; v++)
        {
            int e = assignExpert[v], g = labels[e], t = v / k;
            xlBuf.AsSpan((slotOf[g] * T + t) * L, L).CopyTo(hidden.AsSpan(v * L, L));
            vCursors[e]++;
        }
        int run = 0;
        for (int e = 0; e <= E; e++) { int c = vCursors[e]; vCursors[e] = run; run += c; }
        Span<int> wr = s.Wr.AsSpan(0, E);
        for (int e = 0; e < E; e++) wr[e] = vCursors[e];
        for (int v = 0; v < V; v++) { int pos = wr[assignExpert[v]]++; vTokens[pos] = v; vSlots[pos] = 0; }
        int uc = 0;
        for (int e = 0; e < E; e++) if (vCursors[e + 1] > vCursors[e]) vUnique[uc++] = e;

        long stride = pack.ExpertRecordBytes;
        MoeSwiGluMlp.ExecuteRoutedFromAssignments(
            hidden.AsSpan(0, V * L),
            pack.GateBank(layer), pack.GateUpType, stride, ReadOnlySpan<nint>.Empty,
            pack.UpBank(layer), pack.GateUpType, stride, ReadOnlySpan<nint>.Empty,
            pack.DownBank(layer), pack.DownType, stride, ReadOnlySpan<nint>.Empty,
            assignExpert, assignWeight, vCursors, vTokens, vSlots, vUnique, uc,
            yv.AsSpan(0, V * L),
            E, 1, L, pack.ExpertFf, V,
            ReadOnlySpan<nint>.Empty, ReadOnlySpan<nint>.Empty, ReadOnlySpan<nint>.Empty, 0, ReadOnlySpan<float>.Empty,
            loraAdapter: adapter, loraLayer: layer, threadPool: pool, packedLegacyExperts: true);   // #2162: expert deltas at the latent width (gate / up read the group latent row, down writes the latent row, before the routing weight)

        // ── z[g][t] = Σ_{j in group g} w_j · down_j h_j (the weight was applied by the kernel); out = Σ_g U_g z_g ──
        y.Slice(0, T * H).Clear();
        float[] tmp = s.Tmp, z = s.Z;
        for (int g = 0; g < G; g++)
        {
            if (slotOf[g] < 0) continue;
            Array.Clear(z, 0, T * L);
            for (int t = 0; t < T; t++)
                for (int j = 0; j < k; j++)
                {
                    int v = t * k + j;
                    if (labels[assignExpert[v]] != g) continue;
                    TensorPrimitives.Add(z.AsSpan(t * L, L), yv.AsSpan(v * L, L), z.AsSpan(t * L, L));
                }
            fixed (float* zp = z) fixed (float* tp = tmp)
                GemmLatentDense(pack.U(layer, g), pack.LatentDenseType, zp, tp, H, L, T, pool);
            TensorPrimitives.Add(y.Slice(0, T * H), tmp.AsSpan(0, T * H), y.Slice(0, T * H));
        }
    }

    /// <summary>Largest token count one <see cref="RunRoutedExperts"/> call accepts (the CPU forward's own chunk size).</summary>
    public const int MaxHostChunkTokens = ChunkTokens;

    /// <summary>
    /// Router + top-k on the host for hosts that run D / U elsewhere (the CUDA Edge0 host, #2183): the BF16 router (<c>ffn_gate_inp</c>) is read in place from
    /// the skeleton mapping, exactly the routing <see cref="ForwardBf16Router"/> performs, so both backends select identical experts.
    /// </summary>
    /// <param name="pack">The opened pack (geometry only).</param>
    /// <param name="routerBf16">Pointer to the BF16 router matrix <c>[experts][hidden]</c>.</param>
    /// <param name="topK">Experts per token.</param>
    /// <param name="normTopKProb">Renormalise the top-k probabilities.</param>
    /// <param name="x">Block input <c>[tokens][hidden]</c>.</param>
    /// <param name="assignExpert">Output <c>[tokens * topK]</c>: expert id of each (token, j) pair, token-major.</param>
    /// <param name="assignWeight">Output <c>[tokens * topK]</c>: its routing weight.</param>
    /// <param name="tokens">Row count.</param>
    /// <param name="pool">Optional thread pool.</param>
    /// <param name="adapter">Optional runtime LoRA adapter: its router site (<c>mlp.gate</c>) of <paramref name="layer"/> joins the logits before the top-k (#2162).</param>
    /// <param name="layer">Layer index of the adapter entries.</param>
    public static void RouteTokens(Edge0Pack pack, nint routerBf16, int topK, bool normTopKProb, ReadOnlySpan<float> x,
        Span<int> assignExpert, Span<float> assignWeight, int tokens, ComputeThreadPool? pool = null, ILoraAdapter? adapter = null, int layer = -1)
    {
        ArgumentNullException.ThrowIfNull(pack);
        if (routerBf16 == 0) throw new ArgumentNullException(nameof(routerBf16));
        int E = pack.Experts, H = pack.Hidden, V = tokens * topK;
        if (tokens <= 0) return;
        if (x.Length < (long)tokens * H) throw new ArgumentException("x too small.", nameof(x));
        if (assignExpert.Length < V || assignWeight.Length < V) throw new ArgumentException("assignment buffers too small.");
        int uLen = Math.Min(E, V) + 1;
        int[] cur = ArrayPool<int>.Shared.Rent(E + 1), bt = ArrayPool<int>.Shared.Rent(V), bs = ArrayPool<int>.Shared.Rent(V), uq = ArrayPool<int>.Shared.Rent(uLen);
        try
        {
            MoeSwiGluMlp.Route(x, default, assignExpert.Slice(0, V), assignWeight.Slice(0, V), cur.AsSpan(0, E + 1), bt.AsSpan(0, V), bs.AsSpan(0, V), uq.AsSpan(0, uLen),
                E, topK, H, tokens, normTopKProb, pool: pool, gateWeightsBf16: routerBf16, loraAdapter: adapter, loraLayer: layer, routerLora: adapter is not null);
        }
        finally
        {
            var ip = ArrayPool<int>.Shared;
            ip.Return(cur); ip.Return(bt); ip.Return(bs); ip.Return(uq);
        }
    }

    /// <summary>
    /// The expert half of one layer for hosts that run router, D and U elsewhere (the CUDA Edge0 host, #2183): every (token, expert) pair has its group's latent
    /// row already formed (<c>(D_g x) * (1/s)</c>), and the Q3_K gate/up and IQ4_NL down records are read in place from the pack. Same kernel call as
    /// <see cref="ForwardChunk"/>, the routing weight applied by the kernel.
    /// </summary>
    /// <param name="pack">The opened pack.</param>
    /// <param name="layer">Layer index.</param>
    /// <param name="topK">Experts per token.</param>
    /// <param name="tokens">Row count (<c>1..</c><see cref="MaxHostChunkTokens"/>).</param>
    /// <param name="assignExpert">Expert id of each pair <c>[tokens * topK]</c>, token-major.</param>
    /// <param name="assignWeight">Routing weight of each pair.</param>
    /// <param name="latentRows">Latent input of each pair <c>[tokens * topK][latent]</c> (F32).</param>
    /// <param name="weightedOut">Output <c>[tokens * topK][latent]</c>: <c>w * down(silu(gate xl) * up xl)</c> of each pair, fully overwritten.</param>
    /// <param name="pool">Optional thread pool.</param>
    /// <param name="adapter">Optional runtime LoRA adapter: routed-expert deltas at the latent width (#2162).</param>
    public static void RunRoutedExperts(Edge0Pack pack, int layer, int topK, int tokens, ReadOnlySpan<int> assignExpert, ReadOnlySpan<float> assignWeight,
        ReadOnlySpan<float> latentRows, Span<float> weightedOut, ComputeThreadPool? pool = null, ILoraAdapter? adapter = null)
    {
        ArgumentNullException.ThrowIfNull(pack);
        int E = pack.Experts, L = pack.Latent, V = tokens * topK;
        if (tokens <= 0) return;
        if (tokens > ChunkTokens) throw new ArgumentOutOfRangeException(nameof(tokens), $"at most {ChunkTokens} tokens per call.");
        if (assignExpert.Length < V || assignWeight.Length < V) throw new ArgumentException("assignment buffers too small.");
        if (latentRows.Length < (long)V * L || weightedOut.Length < (long)V * L) throw new ArgumentException("latent buffers too small.");
        int uLen = Math.Min(E, V) + 1;
        int[] vCursorsA = ArrayPool<int>.Shared.Rent(E + 1), vTokensA = ArrayPool<int>.Shared.Rent(V), vSlotsA = ArrayPool<int>.Shared.Rent(V),
            vUniqueA = ArrayPool<int>.Shared.Rent(uLen), wrA = ArrayPool<int>.Shared.Rent(E);
        try
        {
            Span<int> vCursors = vCursorsA.AsSpan(0, E + 1), vTokens = vTokensA.AsSpan(0, V), vSlots = vSlotsA.AsSpan(0, V), wr = wrA.AsSpan(0, E);
            vCursors.Clear();
            for (int v = 0; v < V; v++) vCursors[assignExpert[v]]++;
            int run = 0;
            for (int e = 0; e <= E; e++) { int c = vCursors[e]; vCursors[e] = run; run += c; }
            for (int e = 0; e < E; e++) wr[e] = vCursors[e];
            for (int v = 0; v < V; v++) { int pos = wr[assignExpert[v]]++; vTokens[pos] = v; vSlots[pos] = 0; }
            int uc = 0;
            for (int e = 0; e < E; e++) if (vCursors[e + 1] > vCursors[e]) vUniqueA[uc++] = e;

            long stride = pack.ExpertRecordBytes;
            MoeSwiGluMlp.ExecuteRoutedFromAssignments(
                latentRows.Slice(0, V * L),
                pack.GateBank(layer), pack.GateUpType, stride, ReadOnlySpan<nint>.Empty,
                pack.UpBank(layer), pack.GateUpType, stride, ReadOnlySpan<nint>.Empty,
                pack.DownBank(layer), pack.DownType, stride, ReadOnlySpan<nint>.Empty,
                assignExpert.Slice(0, V), assignWeight.Slice(0, V), vCursors, vTokens, vSlots, vUniqueA.AsSpan(0, uLen), uc,
                weightedOut.Slice(0, V * L),
                E, 1, L, pack.ExpertFf, V,
                ReadOnlySpan<nint>.Empty, ReadOnlySpan<nint>.Empty, ReadOnlySpan<nint>.Empty, 0, ReadOnlySpan<float>.Empty,
                loraAdapter: adapter, loraLayer: layer, threadPool: pool, packedLegacyExperts: true);
        }
        finally
        {
            var ip = ArrayPool<int>.Shared;
            ip.Return(vCursorsA); ip.Return(vTokensA); ip.Return(vSlotsA); ip.Return(vUniqueA); ip.Return(wrA);
        }
    }

    private static void AddShared(in SharedExpert s, int H, ReadOnlySpan<float> x, Span<float> y, int T, ComputeThreadPool? pool, ILoraAdapter? adapter = null, int layer = -1)
    {
        int I = s.Intermediate;
        float[] g = ArrayPool<float>.Shared.Rent(T * I), u = ArrayPool<float>.Shared.Rent(T * I), h = ArrayPool<float>.Shared.Rent(T * I),
            d = ArrayPool<float>.Shared.Rent(T * H), gd = ArrayPool<float>.Shared.Rent(T);
        try
        {
            fixed (float* xp = x) fixed (float* gp = g) fixed (float* up = u) fixed (float* hp = h) fixed (float* dp = d) fixed (float* gdp = gd)
            {
                GemmAny(s.Gate, s.GateUpType, xp, gp, I, H, T, pool);
                GemmAny(s.Up, s.GateUpType, xp, up, I, H, T, pool);
                // #2162: the shared expert's deltas (after the base GEMM, before the SwiGLU / the sigmoid gate), the same sites and order as the stock MoE kernel
                if (adapter is not null)
                {
                    MoeSwiGluMlp.ApplyLoraDelta(adapter, layer, MoeSwiGluMlp.SharedGateSite, xp, gp, T, H, I);
                    MoeSwiGluMlp.ApplyLoraDelta(adapter, layer, MoeSwiGluMlp.SharedUpSite, xp, up, T, H, I);
                }
                for (int t = 0; t < T; t++) FusedOps.SwiGLU(g.AsSpan(t * I, I), u.AsSpan(t * I, I), h.AsSpan(t * I, I));
                GemmAny(s.Down, s.DownType, hp, dp, H, I, T, pool);
                if (adapter is not null)
                {
                    MoeSwiGluMlp.ApplyLoraDelta(adapter, layer, MoeSwiGluMlp.SharedDownSite, hp, dp, T, I, H);
                    gd.AsSpan(0, T).Clear();   // the shared-expert gate vector's delta (hidden -> 1) joins the gate LOGIT, before the sigmoid
                    if (s.InputGate is not null) MoeSwiGluMlp.ApplyLoraDelta(adapter, layer, MoeSwiGluMlp.SharedExpertGateVectorSite, xp, gdp, T, H, 1);
                }
            }
            for (int t = 0; t < T; t++)
            {
                float scale = 1f;
                if (s.InputGate is { } w)
                {
                    float logit = TensorPrimitives.Dot(w.AsSpan(0, H), x.Slice(t * H, H));
                    if (adapter is not null) logit += gd[t];
                    scale = 1f / (1f + MathF.Exp(-logit));
                }
                TensorPrimitives.MultiplyAdd(d.AsSpan(t * H, H), scale, y.Slice(t * H, H), y.Slice(t * H, H));
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(g); ArrayPool<float>.Shared.Return(u); ArrayPool<float>.Shared.Return(h); ArrayPool<float>.Shared.Return(d); ArrayPool<float>.Shared.Return(gd);
        }
    }

    private static void GemmLatentDense(nint w, QuantizationType qt, float* b, float* c, int m, int k, int n, ComputeThreadPool? pool)
        => GemmAny(w, qt, b, c, m, k, n, pool);

    /// <summary>Diagnostic A/B (<c>DOTLLM_EDGE0_F32_ACT=1</c>): D, U and the shared expert dequantise their Q8_0 / Q4_0 weights and dot against the F32 activations instead of
    /// quantising the activations to int8 first. Slower; used to measure how much of a backend's disagreement with the CPU is the CPU's own activation quantisation (#1981).</summary>
    private static readonly bool F32Activations = Environment.GetEnvironmentVariable("DOTLLM_EDGE0_F32_ACT") == "1";

    private static void GemmAny(nint w, QuantizationType qt, float* b, float* c, int m, int k, int n, ComputeThreadPool? pool)
    {
        if (F32Activations) { MatMul.GemmDequantRows((byte*)w, qt, b, c, m, k, n, pool); return; }
        switch (qt)
        {
            case QuantizationType.Q8_0: MatMul.GemmQ8_0((byte*)w, b, c, m, k, n, pool, null); return;
            case QuantizationType.Q4_0: MatMul.GemmLegacyQuant((byte*)w, qt, b, c, m, k, n, pool, null); return;
            default: MatMul.GemmDequantRows((byte*)w, qt, b, c, m, k, n, pool); return;
        }
    }

    /// <summary>
    /// Pooled per-call scratch (one rental per call, sized for the largest chunk and reused by every chunk). A struct of fixed fields, so the
    /// steady state allocates nothing: no helper object and no lists.
    /// </summary>
    private struct Scratch : IDisposable
    {
        public int[] AssignExpert, Cursors, BucketTokens, BucketSlots, UniqueBuf, VCursors, VTokens, VSlots, VUniqueBuf, Wr;
        public float[] AssignWeight, Xl, Hidden, Yv, Tmp, Z;

        /// <summary>Length of the leading prefix of <see cref="UniqueBuf"/> handed to the routing kernel.</summary>
        public int UniqueLen;

        public Scratch(Edge0Pack pack, int k, int maxTokens)
        {
            int E = pack.Experts, L = pack.Latent, H = pack.Hidden, V = maxTokens * k, T = maxTokens;
            UniqueLen = Math.Min(E, V) + 1;
            AssignExpert = RentI(V); Cursors = RentI(E + 1); BucketTokens = RentI(V); BucketSlots = RentI(V);
            UniqueBuf = RentI(UniqueLen);
            VCursors = RentI(E + 1); VTokens = RentI(V); VSlots = RentI(V); VUniqueBuf = RentI(UniqueLen); Wr = RentI(E);
            AssignWeight = RentF(V);
            Xl = RentF(Math.Min(pack.Groups, V) * T * L);
            Hidden = RentF(V * L); Yv = RentF(V * L); Tmp = RentF(T * H); Z = RentF(T * L);
        }

        private static int[] RentI(int n) => ArrayPool<int>.Shared.Rent(Math.Max(n, 1));
        private static float[] RentF(int n) => ArrayPool<float>.Shared.Rent(Math.Max(n, 1));

        public readonly void Dispose()
        {
            var ip = ArrayPool<int>.Shared;
            ip.Return(AssignExpert); ip.Return(Cursors); ip.Return(BucketTokens); ip.Return(BucketSlots); ip.Return(UniqueBuf);
            ip.Return(VCursors); ip.Return(VTokens); ip.Return(VSlots); ip.Return(VUniqueBuf); ip.Return(Wr);
            var fp = ArrayPool<float>.Shared;
            fp.Return(AssignWeight); fp.Return(Xl); fp.Return(Hidden); fp.Return(Yv); fp.Return(Tmp); fp.Return(Z);
        }
    }
}
