using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Edge0;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Edge0;

/// <summary>Router, shared-expert and shared-expert-gate sites for the non-expert tests of an Edge0 layer (#2260).</summary>
internal static unsafe class NonExpertLoraFixture
{
    public const int Rank = 6;
    public const float Alpha = 9f;
    public const int SmallRank = 3;
    public const float SmallScale = 0.7f;

    /// <summary>One site: <c>A [out, rank]</c>, <c>B [rank, in]</c>; <see cref="PerSite"/> records its own (smaller) rank and scale on the adapter entry.</summary>
    public sealed record S(int Layer, string Proj, int In, int Out, int Rank, bool PerSite, float[] A, float[] B)
    {
        public float EffectiveScale => PerSite ? SmallScale : Alpha / NonExpertLoraFixture.Rank;
    }

    public static S Make(int layer, string proj, int inDim, int outDim, int seed, float gain, bool perSite = false)
    {
        var rng = new Random(seed);
        int r = perSite ? SmallRank : Rank;
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }
        return new S(layer, proj, inDim, outDim, r, perSite, R(outDim * r, gain), R(r * inDim, gain / MathF.Sqrt(inDim)));
    }

    public static LoraAdapter Build(string name, IEnumerable<S> sites, float alpha = Alpha)
    {
        var list = sites.ToList();
        var ad = new LoraAdapter(name, Rank, alpha, list.Select(s => s.Proj).Distinct().ToList());
        foreach (var s in list)
        {
            nint a = LoraAdapter.AllocAligned(s.A.Length), b = LoraAdapter.AllocAligned(s.B.Length);
            s.A.AsSpan().CopyTo(new Span<float>((void*)a, s.A.Length));
            s.B.AsSpan().CopyTo(new Span<float>((void*)b, s.B.Length));
            ad.AddLayerWeights(s.Layer, s.Proj, s.PerSite
                ? new LoraLayerWeights(a, b, s.In, s.Out, SiteRank: s.Rank, SiteScale: SmallScale)
                : new LoraLayerWeights(a, b, s.In, s.Out));
        }
        return ad;
    }

    /// <summary><c>w[out, in] += scale * A B</c> (float64 accumulate): the merged-weights oracle of one site.</summary>
    public static void Merge(float[] w, S s)
    {
        for (int r = 0; r < s.Out; r++)
            for (int i = 0; i < s.In; i++)
            {
                double acc = 0;
                for (int k = 0; k < s.Rank; k++) acc += (double)s.A[r * s.Rank + k] * s.B[k * s.In + i];
                w[r * s.In + i] += (float)(s.EffectiveScale * acc);
            }
    }
}

/// <summary>
/// #2260: runtime LoRA on the router, shared expert and shared-expert gate of an Edge0 latent-MoE layer on the CPU. Before, an adapter targeting one was refused by name; now the
/// router delta joins the raw logits before the top-k (it can change which experts run), and the shared-expert deltas join gate / up before SwiGLU, down before the sigmoid gate, and
/// the gate vector's delta joins the gate logit. Oracles share no code with the production path: the float64 <see cref="Edge0LatentMoeReference"/> with the adapter MERGED into the
/// dequantized weights, and for each site family a substitution that drops it.
/// </summary>
public sealed unsafe class Edge0NonExpertLoraTests(ITestOutputHelper output)
{
    private const int H = SyntheticEdge0Pack.Hidden, K = SyntheticEdge0Pack.TopK, E = SyntheticEdge0Pack.Experts;

    private static float[] Random(int n, int seed, float scale)
    {
        var r = new Random(seed);
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(r.NextDouble() * 2 - 1) * scale;
        return a;
    }

    private static int[] Bits(float[] a) => a.Select(BitConverter.SingleToInt32Bits).ToArray();

    [Theory]
    [InlineData(false, 1)]
    [InlineData(false, 4)]   // pooled
    [InlineData(true, 1)]    // per-site rank 3 and scale 0.7 (#2172 / #2207)
    public void Router_MatchesTheMergedRouterOracle_AndChangesTheSelectedExperts(bool perSite, int threads)
    {
        using var pool = threads > 1 ? new DotLLM.Cpu.Threading.ComputeThreadPool(threads) : null;
        using var syn = new SyntheticEdge0Pack();
        using var pack = syn.Open();
        const int T = 6;
        var router = Random(E * H, 11, 0.6f);
        var x = Random(T * H, 12, 1f);
        var site = NonExpertLoraFixture.Make(0, "mlp.gate", H, E, seed: 3, gain: 6f, perSite: perSite);
        using var ad = NonExpertLoraFixture.Build("router", [site]);
        var merged = (float[])router.Clone();
        NonExpertLoraFixture.Merge(merged, site);
        var labels = syn.Labels[..E];

        var y = new float[T * H];
        Edge0LatentMoe.Forward(pack, 0, router, K, true, null, x, y, T, pool, ad);
        double worst = 0, nearestBase = double.MaxValue;
        int flipped = 0;
        for (int t = 0; t < T; t++)
        {
            var xt = x[(t * H)..((t + 1) * H)];
            var want = Edge0LatentMoeReference.Routed(pack, 0, merged, K, xt, labels, syn.Scales[0], out var idsM, out _);
            var baseRef = Edge0LatentMoeReference.Routed(pack, 0, router, K, xt, labels, syn.Scales[0], out var idsB, out _);
            var yt = y[(t * H)..((t + 1) * H)];
            worst = Math.Max(worst, ExpertLoraFixture.RelL2(yt, want));
            nearestBase = Math.Min(nearestBase, ExpertLoraFixture.RelL2(yt, baseRef));   // the mutant "router delta skipped"
            if (!idsM.OrderBy(i => i).SequenceEqual(idsB.OrderBy(i => i))) flipped++;
        }
        output.WriteLine($"perSite {perSite} threads {threads}: adapter vs merged-router oracle worst {worst:E2}; nearest skipped-router mutant {nearestBase:E2}; tokens whose expert set changed {flipped}/{T}");
        Assert.True(flipped >= 2, $"the router delta must change the selected experts of at least two tokens (changed {flipped}); a fixture that cannot change the top-k cannot show a misplaced delta");
        Assert.True(worst < 0.03, $"adapter vs merged-router oracle: rel L2 {worst:E3}");
        Assert.True(nearestBase > 4 * worst && nearestBase > 0.1, $"a skipped router delta must be far from the oracle (nearest {nearestBase:E2}, agreement {worst:E2})");
    }

    [Fact]
    public void Router_ZeroScale_IsBitIdenticalToNoAdapter_AndPerSiteScaleDiffersFromUniform()
    {
        using var syn = new SyntheticEdge0Pack();
        using var pack = syn.Open();
        const int T = 4;
        var router = Random(E * H, 11, 0.6f);
        var x = Random(T * H, 12, 1f);
        var site = NonExpertLoraFixture.Make(0, "mlp.gate", H, E, seed: 3, gain: 6f);
        using var zero = NonExpertLoraFixture.Build("zero", [site], alpha: 0f);
        var a = new float[T * H]; var b = new float[T * H];
        Edge0LatentMoe.Forward(pack, 0, router, K, true, null, x, a, T);
        Edge0LatentMoe.Forward(pack, 0, router, K, true, null, x, b, T, null, zero);
        Assert.Equal(Bits(a), Bits(b));
        // control: the same factors at the per-site scale give a different result (the per-site scale is live)
        using var uniform = NonExpertLoraFixture.Build("u", [site]);
        using var perSite = NonExpertLoraFixture.Build("p", [site with { PerSite = true }]);
        var yu = new float[T * H]; var yp = new float[T * H];
        Edge0LatentMoe.Forward(pack, 0, router, K, true, null, x, yu, T, null, uniform);
        Edge0LatentMoe.Forward(pack, 0, router, K, true, null, x, yp, T, null, perSite);
        Assert.NotEqual(Bits(yu), Bits(yp));
    }

    // ── shared expert + shared-expert gate ──

    private const int I = 32;

    private static nint Q8Block(int rows, int cols, int seed, List<nint> owned)
    {
        var r = new Random(seed);
        long bytes = rows * (cols / 32) * 34L;
        nint p = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)bytes, 64);
        owned.Add(p);
        var span = new Span<byte>((void*)p, (int)bytes);
        for (int b = 0; b < bytes / 34; b++)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteHalfLittleEndian(span.Slice(b * 34, 2), (Half)0.02f);
            for (int j = 0; j < 32; j++) span[b * 34 + 2 + j] = (byte)(sbyte)r.Next(-30, 31);
        }
        return p;
    }

    /// <summary>The shared contribution (float64) of one token with the given site merges applied (null entries are dropped: the substitution mutants).</summary>
    private static float[] SharedRef(Edge0LatentMoe.SharedExpert sh, float[] x, IReadOnlyDictionary<string, NonExpertLoraFixture.S> sites, string? drop)
    {
        float[] g = Edge0LatentMoeReference.Dequant(sh.Gate, I * H, sh.GateUpType), u = Edge0LatentMoeReference.Dequant(sh.Up, I * H, sh.GateUpType),
            d = Edge0LatentMoeReference.Dequant(sh.Down, H * I, sh.DownType), gv = (float[])sh.InputGate!.Clone();
        void M(string proj, float[] w) { if (proj != drop && sites.TryGetValue(proj, out var s)) NonExpertLoraFixture.Merge(w, s); }
        M("mlp.shared_expert.gate_proj", g); M("mlp.shared_expert.up_proj", u); M("mlp.shared_expert.down_proj", d); M("mlp.shared_expert_gate", gv);
        var hid = new double[I];
        for (int r = 0; r < I; r++)
        {
            double a = 0, b = 0;
            for (int i = 0; i < H; i++) { a += (double)g[r * H + i] * x[i]; b += (double)u[r * H + i] * x[i]; }
            hid[r] = a / (1 + Math.Exp(-a)) * b;
        }
        double logit = 0;
        for (int i = 0; i < H; i++) logit += (double)gv[i] * x[i];
        double gate = 1 / (1 + Math.Exp(-logit));
        var o = new float[H];
        for (int r = 0; r < H; r++)
        {
            double s = 0;
            for (int i = 0; i < I; i++) s += (double)d[r * I + i] * hid[i];
            o[r] = (float)(gate * s);
        }
        return o;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]   // per-site rank 3 and scale 0.7 on every site
    public void SharedExpertAndItsGate_MatchTheMergedWeightsOracle_AndEachSiteFamilyIsLive(bool perSite)
    {
        using var syn = new SyntheticEdge0Pack();
        using var pack = syn.Open();
        var owned = new List<nint>();
        try
        {
            var sh = new Edge0LatentMoe.SharedExpert(Q8Block(I, H, 1, owned), Q8Block(I, H, 2, owned), Q8Block(H, I, 3, owned),
                QuantizationType.Q8_0, QuantizationType.Q8_0, I, Random(H, 4, 0.5f));
            const int T = 3;
            var router = Random(E * H, 11, 0.6f);
            var x = Random(T * H, 12, 1f);
            var sites = new[]
            {
                NonExpertLoraFixture.Make(0, "mlp.shared_expert.gate_proj", H, I, 21, 4f, perSite),
                NonExpertLoraFixture.Make(0, "mlp.shared_expert.up_proj", H, I, 22, 4f, perSite),
                NonExpertLoraFixture.Make(0, "mlp.shared_expert.down_proj", I, H, 23, 4f, perSite),
                NonExpertLoraFixture.Make(0, "mlp.shared_expert_gate", H, 1, 24, 3f, perSite),
            }.ToDictionary(s => s.Proj);
            using var ad = NonExpertLoraFixture.Build("shared", sites.Values);
            var routed = new float[T * H]; var both = new float[T * H];
            Edge0LatentMoe.Forward(pack, 0, router, K, true, null, x, routed, T);
            Edge0LatentMoe.Forward(pack, 0, router, K, true, sh, x, both, T, null, ad);
            var gotSh = new float[T * H];
            for (int i = 0; i < gotSh.Length; i++) gotSh[i] = both[i] - routed[i];

            double worst = 0;
            var drops = new Dictionary<string, double>();
            foreach (var drop in new[] { "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "mlp.shared_expert_gate" }) drops[drop] = double.MaxValue;
            for (int t = 0; t < T; t++)
            {
                var xt = x[(t * H)..((t + 1) * H)];
                var got = gotSh[(t * H)..((t + 1) * H)];
                worst = Math.Max(worst, ExpertLoraFixture.RelL2(got, SharedRef(sh, xt, sites, null)));
                foreach (var drop in drops.Keys.ToArray())
                    drops[drop] = Math.Min(drops[drop], ExpertLoraFixture.RelL2(got, SharedRef(sh, xt, sites, drop)));   // the production result vs the oracle that omits one family
            }
            output.WriteLine($"perSite {perSite}: shared vs merged oracle worst {worst:E2}; nearest dropped-site mutants " + string.Join(", ", drops.Select(kv => $"{kv.Key.Split('.')[^1]} {kv.Value:E2}")));
            Assert.True(worst < 0.03, $"shared expert + gate vs merged-weights oracle: rel L2 {worst:E3}");
            foreach (var (drop, dist) in drops)
                Assert.True(dist > 4 * worst && dist > 0.05, $"dropping {drop} must be far from the oracle (distance {dist:E2}, agreement {worst:E2})");

            // scale 0 on every site: bit-identical to no adapter
            using var zero = NonExpertLoraFixture.Build("zero", sites.Values, alpha: 0f);
            if (!perSite)
            {
                var z = new float[T * H]; var none = new float[T * H];
                Edge0LatentMoe.Forward(pack, 0, router, K, true, sh, x, z, T, null, zero);
                Edge0LatentMoe.Forward(pack, 0, router, K, true, sh, x, none, T);
                Assert.Equal(Bits(none), Bits(z));
            }
        }
        finally { foreach (nint p in owned) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p); }
    }
}
