using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using DotLLM.Cpu.Threading;

namespace DotLLM.Cpu.Kernels;

/// <summary>
/// CPU kernels specific to Mistral 5 Nano (<c>nemochonk</c>, issue #2466): the gated delta product scan, the causal depthwise conv with SiLU, the lightning
/// indexer top-k selection, multi-query attention over an F16 KV history (dense or over a selected key list) and the clamped relu^2. Semantics follow
/// llama.cpp CPU (<c>ggml-cpu/ops.cpp</c>: <c>gated_delta_net</c>, <c>ssm_conv</c>, <c>lightning_indexer</c>; <c>llama-graph.cpp</c>: <c>build_relu_clamp</c>).
/// </summary>
public static unsafe class NemoChonkOps
{
    /// <summary>Test seam (#2466): deliberately wrong kernel behaviour, so the tests can show they fail against it. Never set in production.</summary>
    [ThreadStatic] private static NemoChonkKernelMutant t_mutant;

    /// <summary>The active kernel mutant on this thread (tests only). Worker threads read the value captured at dispatch.</summary>
    internal static NemoChonkKernelMutant Mutant { get => t_mutant; set => t_mutant = value; }

    // ───────────────────────────── elementwise ─────────────────────────────

    /// <summary><c>v = relu(limit * tanh(v / limit))^2</c> in place (llama.cpp <c>build_relu_clamp</c> then <c>ggml_sqr</c>); <paramref name="limit"/> 0 = plain relu^2.</summary>
    public static void ReluClampSquared(Span<float> v, float limit)
    {
        if (limit > 0f && Mutant != NemoChonkKernelMutant.NoReluClamp)
        {
            TensorPrimitives.Multiply(v, 1f / limit, v);
            TensorPrimitives.Tanh(v, v);
            TensorPrimitives.Multiply(v, limit, v);
        }
        TensorPrimitives.Max(v, 0f, v);
        TensorPrimitives.Multiply(v, v, v);
    }

    /// <summary>LayerNorm with weight and bias (<c>ggml_norm</c>: mean-centred, biased variance, then <c>* w + b</c>).</summary>
    public static void LayerNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> w, ReadOnlySpan<float> b, float eps, Span<float> y)
    {
        int n = x.Length;
        double sum = 0;
        for (int i = 0; i < n; i++) sum += x[i];
        float mean = (float)(sum / n);
        double ss = 0;
        for (int i = 0; i < n; i++) { float d = x[i] - mean; ss += d * d; }
        float inv = 1f / MathF.Sqrt((float)(ss / n) + eps);
        for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * w[i] + b[i];
    }

    /// <summary><c>x / sqrt(sum(x^2) + eps)</c> in place (llama.cpp <c>build_gdn_l2_norm</c>: <c>rms_norm(x, eps / n) / sqrt(n)</c>).</summary>
    public static void L2Normalize(Span<float> x, float eps)
    {
        float ss = TensorPrimitives.SumOfSquares(x);
        TensorPrimitives.Multiply(x, 1f / MathF.Sqrt(ss + eps), x);
    }

    /// <summary><c>log(1 + exp(x))</c> with ggml's large-input pass-through.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Softplus(float x) => x > 20f ? x : MathF.Log(1f + MathF.Exp(x));

    // ───────────────────────────── causal conv ─────────────────────────────

    /// <summary>
    /// Causal depthwise conv over <paramref name="t"/> tokens followed by SiLU (llama.cpp <c>ggml_ssm_conv</c> + <c>ggml_silu</c>):
    /// <c>y[t, c] = silu(sum_i in[t + i, c] * w[c, i])</c> where <c>in</c> is the <c>k - 1</c> carried rows followed by <paramref name="x"/>.
    /// The carried rows are then replaced by the last <c>k - 1</c> rows of <c>in</c>.
    /// </summary>
    /// <param name="state">Carried rows <c>[k - 1][channels]</c>, oldest first; updated.</param>
    /// <param name="x">Inputs <c>[t][channels]</c>.</param>
    /// <param name="w">Kernel <c>[channels][k]</c> (GGUF <c>ssm_conv1d</c>, <c>ne0 = k</c>).</param>
    /// <param name="y">Outputs <c>[t][channels]</c> (must not alias <paramref name="x"/>).</param>
    /// <param name="t">Tokens.</param>
    /// <param name="channels">Channels per token.</param>
    /// <param name="k">Kernel width.</param>
    /// <param name="pool">Optional compute pool (channels are partitioned).</param>
    public static void CausalConvSilu(float* state, float* x, float* w, float* y, int t, int channels, int k, ComputeThreadPool? pool)
    {
        var ctx = new ConvCtx { State = state, X = x, W = w, Y = y, T = t, C = channels, K = k };
        if (pool is not null && pool.ThreadCount > 1 && channels >= 256) pool.Dispatch((nint)(&ctx), &ConvWorker);
        else ConvRange(in ctx, 0, channels);
    }

    private struct ConvCtx { public float* State, X, W, Y; public int T, C, K; }

    private static void ConvWorker(nint p, int idx, int count)
    {
        ref readonly var c = ref Unsafe.AsRef<ConvCtx>((void*)p);
        int per = (c.C + count - 1) / count, s = idx * per, e = Math.Min(c.C, s + per);
        if (s < e) ConvRange(in c, s, e);
    }

    private static void ConvRange(in ConvCtx c, int c0, int c1)
    {
        int T = c.T, C = c.C, K = c.K, keep = K - 1;
        Span<float> win = stackalloc float[16];
        for (int ch = c0; ch < c1; ch++)
        {
            float* wc = c.W + (long)ch * K;
            // Rolling window of the last K inputs for this channel.
            for (int i = 0; i < keep; i++) win[i] = c.State[(long)i * C + ch];
            for (int t = 0; t < T; t++)
            {
                win[keep] = c.X[(long)t * C + ch];
                float acc = 0f;
                for (int i = 0; i < K; i++) acc += win[i] * wc[i];
                c.Y[(long)t * C + ch] = acc / (1f + MathF.Exp(-acc));
                for (int i = 0; i < keep; i++) win[i] = win[i + 1];
            }
            for (int i = 0; i < keep; i++) c.State[(long)i * C + ch] = win[i];
        }
    }

    // ───────────────────────────── gated delta product ─────────────────────────────

    /// <summary>Geometry of a gated-delta-product layer.</summary>
    /// <param name="Heads">Heads (Q/K heads = V heads).</param>
    /// <param name="KeyDim">Key / state width per head (128); also the padded value width the reference kernel scales by.</param>
    /// <param name="ValueDim">Value width per head (64).</param>
    /// <param name="Steps">Householder updates per token (3).</param>
    public readonly record struct GdpGeometry(int Heads, int KeyDim, int ValueDim, int Steps)
    {
        /// <summary>Conv channels per token: <c>[q: H*d][k: r*H*d][v: r*H*v]</c>.</summary>
        public int Channels => Heads * (KeyDim + Steps * (KeyDim + ValueDim));

        /// <summary>State floats: <c>[H][v][d]</c>.</summary>
        public int StateElements => Heads * ValueDim * KeyDim;
    }

    /// <summary>
    /// Gated delta product over <paramref name="t"/> tokens (llama.cpp <c>build_gdp</c> + <c>gated_delta_net</c>). Per token and head, with the conv
    /// output split step-major as <c>q [H][d]</c>, <c>k [r][H][d]</c>, <c>v [r][H][v]</c> and <c>beta [r][H]</c>:
    /// <code>
    ///   q, k_j = l2norm(q), l2norm(k_j)                                 (eps 1e-6)
    ///   for j in 0..r-1:  if j == 0: S *= exp(g)                       (decay on the first update only)
    ///                     S[i] += beta_j * (v_j[i] - S[i] . k_j) * k_j  (row i of S per value channel)
    ///   o[i] = (S[i] . q) / sqrt(d)                                     (read after the last update; V is zero-padded to d in the reference)
    /// </code>
    /// The padded value rows of the reference state stay zero, so the <c>[H][v][d]</c> state here is exact.
    /// </summary>
    /// <param name="g">Geometry.</param>
    /// <param name="conv">Post-conv, post-SiLU channels <c>[t][Channels]</c>; q and k are L2-normalised in place.</param>
    /// <param name="beta">Post-sigmoid betas <c>[t][r * H]</c> (step-major).</param>
    /// <param name="logDecay">Per-token log decay <c>[t][H]</c> (<c>softplus(alpha + dt_bias) * a</c>, <c>a &lt; 0</c>).</param>
    /// <param name="state">Recurrent state <c>[H][v][d]</c>, F32 (existing GDN/SSM policy, #1144); updated in place.</param>
    /// <param name="output">Outputs <c>[t][H * v]</c>.</param>
    /// <param name="t">Tokens.</param>
    /// <param name="pool">Optional compute pool (heads are partitioned).</param>
    public static void GatedDeltaProduct(in GdpGeometry g, float* conv, float* beta, float* logDecay, float* state, float* output, int t, ComputeThreadPool? pool)
    {
        var ctx = new GdpCtx { G = g, Conv = conv, Beta = beta, Decay = logDecay, State = state, Out = output, T = t, Mutant = Mutant };
        if (pool is not null && pool.ThreadCount > 1 && g.Heads > 1) pool.Dispatch((nint)(&ctx), &GdpWorker);
        else for (int h = 0; h < g.Heads; h++) GdpHead(in ctx, h);
    }

    private struct GdpCtx { public GdpGeometry G; public float* Conv, Beta, Decay, State, Out; public int T; public NemoChonkKernelMutant Mutant; }

    private static void GdpWorker(nint p, int idx, int count)
    {
        ref readonly var c = ref Unsafe.AsRef<GdpCtx>((void*)p);
        int H = c.G.Heads, per = (H + count - 1) / count, s = idx * per, e = Math.Min(H, s + per);
        for (int h = s; h < e; h++) GdpHead(in c, h);
    }

    [SkipLocalsInit]
    private static void GdpHead(in GdpCtx c, int h)
    {
        var g = c.G;
        int H = g.Heads, d = g.KeyDim, v = g.ValueDim, r = g.Steps, C = g.Channels;
        var mut = c.Mutant;
        float scale = 1f / MathF.Sqrt(mut == NemoChonkKernelMutant.GdpScaleByValueDim ? v : d);
        float* S = c.State + (long)h * v * d;
        for (int t = 0; t < c.T; t++)
        {
            float* row = c.Conv + (long)t * C;
            var q = new Span<float>(row + (long)h * d, d);
            L2Normalize(q, 1e-6f);
            float decay = MathF.Exp(c.Decay[(long)t * H + h]);
            for (int j = 0; j < r; j++)
            {
                // Step-major layout (the converter's _reorder_updates): k_j of head h at H*d + j*H*d + h*d. The head-major mutant reads h*r + j.
                int kj = mut == NemoChonkKernelMutant.GdpHeadMajorUpdates ? h * r + j : j * H + h;
                float* k = row + (long)H * d + (long)kj * d;
                float* vv = row + (long)H * d * (1 + r) + (long)kj * v;
                float b = c.Beta[(long)t * r * H + kj];
                var kSpan = new Span<float>(k, d);
                L2Normalize(kSpan, 1e-6f);
                bool decayHere = j == 0 || mut == NemoChonkKernelMutant.GdpDecayEveryUpdate;
                for (int i = 0; i < v; i++)
                {
                    var Si = new Span<float>(S + (long)i * d, d);
                    if (decayHere) TensorPrimitives.Multiply(Si, decay, Si);
                    float delta = (vv[i] - TensorPrimitives.Dot(Si, kSpan)) * b;
                    TensorPrimitives.MultiplyAdd(kSpan, delta, Si, Si);
                }
                if (mut == NemoChonkKernelMutant.GdpReadAfterFirstUpdate && j == 0) Read(c, S, q, t, h, scale);
            }
            if (mut != NemoChonkKernelMutant.GdpReadAfterFirstUpdate) Read(c, S, q, t, h, scale);
        }

        static void Read(in GdpCtx c, float* S, Span<float> q, int t, int h, float scale)
        {
            int H = c.G.Heads, d = c.G.KeyDim, v = c.G.ValueDim;
            float* o = c.Out + (long)t * H * v + (long)h * v;
            for (int i = 0; i < v; i++) o[i] = TensorPrimitives.Dot(new ReadOnlySpan<float>(S + (long)i * d, d), q) * scale;
        }
    }

    // ───────────────────────────── lightning indexer ─────────────────────────────

    /// <summary>
    /// Lightning-indexer top-k selection (llama.cpp <c>build_indexer_top_k</c> + <c>ggml_lightning_indexer</c> + <c>ggml_top_k</c>). For row <c>t</c> at position
    /// <c>p = start + t</c>, when more than <paramref name="topK"/> keys are visible (<c>p + 1 &gt; topK</c>) the score of key <c>j &lt;= p</c> is
    /// <c>sum_h relu(q_h . k_j) * w_h</c> and the <paramref name="topK"/> best keys are written ascending to <paramref name="selected"/>
    /// (<c>[t][topK]</c>) with <paramref name="counts"/><c>[t] = topK</c>; otherwise <c>counts[t] = 0</c> (dense: every visible key).
    /// <para>
    /// Tie order (dotLLM's documented choice, NOT llama.cpp parity): every key scoring above the k-th largest score is kept, then keys scoring exactly the
    /// k-th largest are taken in ASCENDING position until <paramref name="topK"/> are selected. llama.cpp has no tie policy to match: its
    /// <c>ggml_compute_forward_top_k_f32</c> uses <c>std::partial_sort</c>, which is unstable, so the order among equal scores is implementation-defined.
    /// Ascending position is deterministic, identical on every host (the Vulkan kernels implement the same rule), and keeps the oldest of the tied keys.
    /// Guarded by <c>NemoChonkIndexerTieOrderTests</c> (CPU) and <c>NemoChonkVulkanKernelTests</c> (Vulkan).
    /// </para>
    /// </summary>
    /// <param name="q">Indexer queries <c>[t][heads * dim]</c>.</param>
    /// <param name="w">Per-head weights <c>[t][heads]</c>, already scaled by <c>1 / sqrt(heads * dim)</c>.</param>
    /// <param name="keys">Indexer keys of every cached position <c>[n][dim]</c> (F16).</param>
    /// <param name="start">Position of row 0.</param>
    /// <param name="t">Rows.</param>
    /// <param name="heads">Indexer heads.</param>
    /// <param name="dim">Indexer key width.</param>
    /// <param name="topK">Keys kept per row.</param>
    /// <param name="selected">Output key lists <c>[t][topK]</c>, ascending.</param>
    /// <param name="counts">Output list lengths (0 = dense).</param>
    /// <param name="pool">Optional compute pool (rows are partitioned).</param>
    public static void IndexerSelect(float* q, float* w, Half* keys, int start, int t, int heads, int dim, int topK,
                                     int* selected, int* counts, ComputeThreadPool? pool)
    {
        var ctx = new IdxCtx { Q = q, W = w, Keys = keys, Start = start, T = t, Heads = heads, Dim = dim, TopK = topK, Sel = selected, Counts = counts, Mutant = Mutant };
        if (pool is not null && pool.ThreadCount > 1 && t > 1) pool.Dispatch((nint)(&ctx), &IdxWorker);
        else for (int r = 0; r < t; r++) IdxRow(in ctx, r, 0);
    }

    private struct IdxCtx
    {
        public float* Q, W; public Half* Keys; public int Start, T, Heads, Dim, TopK; public int* Sel, Counts;
        public NemoChonkKernelMutant Mutant;
    }

    private static void IdxWorker(nint p, int idx, int count)
    {
        ref readonly var c = ref Unsafe.AsRef<IdxCtx>((void*)p);
        // Rows get longer with t: stride the rows so every worker gets a similar mix.
        for (int r = idx; r < c.T; r += count) IdxRow(in c, r, idx);
    }

    [SkipLocalsInit]
    private static void IdxRow(in IdxCtx c, int r, int worker)
    {
        int pos = c.Start + r, visible = pos + 1, k = c.TopK;
        if (c.Mutant == NemoChonkKernelMutant.IndexerTopKHalved) k = Math.Max(1, k / 2);
        if (visible <= k) { c.Counts[r] = 0; return; }
        int dim = c.Dim, heads = c.Heads;
        float[] rented = System.Buffers.ArrayPool<float>.Shared.Rent(visible * 2);
        try
        {
            fixed (float* scores = rented)
            {
                float* qr = c.Q + (long)r * heads * dim;
                float* wr = c.W + (long)r * heads;
                Span<float> kf = stackalloc float[dim];
                for (int j = 0; j < visible; j++)
                {
                    var kh = new ReadOnlySpan<Half>(c.Keys + (long)j * dim, dim);
                    TensorPrimitives.ConvertToSingle(kh, kf);
                    float s = 0f;
                    for (int h = 0; h < heads; h++)
                    {
                        float qk = TensorPrimitives.Dot(new ReadOnlySpan<float>(qr + (long)h * dim, dim), kf);
                        s += MathF.Max(qk, 0f) * wr[h];
                    }
                    scores[j] = s;
                }
                // k-th largest via a sorted copy, then the keys above it, then ties in ascending position until k are taken
                // (our documented choice: llama.cpp's partial_sort leaves the order among equal scores implementation-defined).
                var copy = new Span<float>(scores + visible, visible);
                new ReadOnlySpan<float>(scores, visible).CopyTo(copy);
                copy.Sort();
                float thr = copy[visible - k];
                int* sel = c.Sel + (long)r * c.TopK;
                int n = 0, above = 0;
                for (int j = 0; j < visible; j++) if (scores[j] > thr) above++;
                int tiesAllowed = k - above, tiesSkipped = 0;
                if (c.Mutant == NemoChonkKernelMutant.IndexerTieDescending)
                {
                    int tieAll = 0;
                    for (int j = 0; j < visible; j++) if (scores[j] == thr) tieAll++;
                    tiesSkipped = tieAll - tiesAllowed;   // TEST-ONLY: keep the LAST ties instead of the first
                }
                for (int j = 0; j < visible && n < k; j++)
                {
                    float s = scores[j];
                    if (s > thr) sel[n++] = j;
                    else if (s == thr && tiesSkipped > 0) tiesSkipped--;
                    else if (s == thr && tiesAllowed > 0) { sel[n++] = j; tiesAllowed--; }
                }
                c.Counts[r] = n;
            }
        }
        finally { System.Buffers.ArrayPool<float>.Shared.Return(rented); }
    }

    // ───────────────────────────── multi-query attention ─────────────────────────────

    /// <summary>
    /// Causal multi-query attention over an F16 KV history (one KV head shared by every query head). Row <c>t</c> (position <c>start + t</c>) attends to
    /// every key <c>j &lt;= start + t</c>, or, when <paramref name="counts"/><c>[t] &gt; 0</c>, only to the ascending key list
    /// <paramref name="selected"/><c>[t][0 .. counts[t])</c> (the indexer's top-k). Scores <c>q . k * scale</c>, softmax in F32, F32 output.
    /// Keys and values are widened one row at a time in registers; no wider copy of the history is made.
    /// </summary>
    /// <param name="q">Queries <c>[t][heads * dim]</c>.</param>
    /// <param name="keys">Keys <c>[n][dim]</c> (F16).</param>
    /// <param name="values">Values <c>[n][dim]</c> (F16).</param>
    /// <param name="output">Outputs <c>[t][heads * dim]</c>.</param>
    /// <param name="selected">Per-row key lists <c>[t][stride]</c>, or null for dense.</param>
    /// <param name="counts">Per-row list lengths (0 = dense), or null.</param>
    /// <param name="stride">Row stride of <paramref name="selected"/>.</param>
    /// <param name="start">Position of row 0.</param>
    /// <param name="t">Rows.</param>
    /// <param name="heads">Query heads.</param>
    /// <param name="dim">Head width.</param>
    /// <param name="scale">Score scale.</param>
    /// <param name="pool">Optional compute pool (rows x head groups are partitioned).</param>
    public static void MqaAttention(float* q, Half* keys, Half* values, float* output, int start, int t, int heads, int dim, float scale,
                                    int* selected, int* counts, int stride, ComputeThreadPool? pool)
    {
        int threads = pool?.ThreadCount ?? 1;
        int groups = 1;
        while (groups < heads && t * groups < threads && heads % (groups * 2) == 0) groups *= 2;
        var ctx = new AttnCtx
        {
            Q = q, K = keys, V = values, Out = output, Start = start, T = t, Heads = heads, Dim = dim, Scale = scale,
            Sel = selected, Counts = counts, Stride = stride, Groups = groups,
        };
        if (pool is not null && threads > 1) pool.Dispatch((nint)(&ctx), &AttnWorker);
        else for (int item = 0; item < t * groups; item++) AttnItem(in ctx, item, 0);
    }

    private struct AttnCtx
    {
        public float* Q, Out; public Half* K, V; public int Start, T, Heads, Dim, Stride, Groups; public float Scale;
        public int* Sel, Counts;
    }

    private static void AttnWorker(nint p, int idx, int count)
    {
        ref readonly var c = ref Unsafe.AsRef<AttnCtx>((void*)p);
        int items = c.T * c.Groups;
        for (int item = idx; item < items; item += count) AttnItem(in c, item, idx);
    }

    [SkipLocalsInit]
    private static void AttnItem(in AttnCtx c, int item, int worker)
    {
        int r = item / c.Groups, grp = item % c.Groups;
        int hPer = c.Heads / c.Groups, h0 = grp * hPer, dim = c.Dim;
        int pos = c.Start + r;
        int n = c.Counts is not null && c.Counts[r] > 0 ? c.Counts[r] : pos + 1;
        int* list = c.Counts is not null && c.Counts[r] > 0 ? c.Sel + (long)r * c.Stride : null;
        float[] rented = System.Buffers.ArrayPool<float>.Shared.Rent(n * hPer);
        try
        {
            fixed (float* scores = rented)
            {
                Span<float> row = stackalloc float[dim];
                float* qr = c.Q + (long)r * c.Heads * dim;
                for (int i = 0; i < n; i++)
                {
                    int j = list is null ? i : list[i];
                    TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(c.K + (long)j * dim, dim), row);
                    for (int h = 0; h < hPer; h++)
                        scores[h * n + i] = TensorPrimitives.Dot(new ReadOnlySpan<float>(qr + (long)(h0 + h) * dim, dim), row) * c.Scale;
                }
                for (int h = 0; h < hPer; h++)
                {
                    var s = new Span<float>(scores + (long)h * n, n);
                    float m = TensorPrimitives.Max(s);
                    float sum = 0f;
                    for (int i = 0; i < n; i++) { float e = MathF.Exp(s[i] - m); s[i] = e; sum += e; }
                    TensorPrimitives.Multiply(s, 1f / sum, s);
                    new Span<float>(c.Out + (long)r * c.Heads * dim + (long)(h0 + h) * dim, dim).Clear();
                }
                for (int i = 0; i < n; i++)
                {
                    int j = list is null ? i : list[i];
                    TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(c.V + (long)j * dim, dim), row);
                    for (int h = 0; h < hPer; h++)
                    {
                        var o = new Span<float>(c.Out + (long)r * c.Heads * dim + (long)(h0 + h) * dim, dim);
                        TensorPrimitives.MultiplyAdd(row, scores[h * n + i], o, o);
                    }
                }
            }
        }
        finally { System.Buffers.ArrayPool<float>.Shared.Return(rented); }
    }
}

/// <summary>Deliberately wrong kernel behaviour for the #2466 discriminating tests (see <see cref="NemoChonkOps.Mutant"/>).</summary>
internal enum NemoChonkKernelMutant
{
    /// <summary>Correct behaviour.</summary>
    None,
    /// <summary>K/V/beta of an SSM layer read head-major (<c>h * r + j</c>) instead of step-major (<c>j * H + h</c>).</summary>
    GdpHeadMajorUpdates,
    /// <summary>The decay applied before every Householder update instead of the first only.</summary>
    GdpDecayEveryUpdate,
    /// <summary>The output read after the first update instead of the last.</summary>
    GdpReadAfterFirstUpdate,
    /// <summary>Output scaled by <c>1/sqrt(v)</c> (the unpadded value width) instead of <c>1/sqrt(d)</c>.</summary>
    GdpScaleByValueDim,
    /// <summary>The indexer keeps half the keys it should.</summary>
    IndexerTopKHalved,
    /// <summary>relu^2 without the <c>16 tanh(x/16)</c> soft clamp.</summary>
    NoReluClamp,
    /// <summary>Indexer keys scoring exactly the threshold are taken in descending position (the last ties) instead of ascending (#2464 review D3).</summary>
    IndexerTieDescending,
}
