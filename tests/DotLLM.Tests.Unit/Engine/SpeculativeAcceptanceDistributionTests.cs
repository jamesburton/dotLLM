using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Samplers;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// T &gt; 0 distribution tests for the two speculative acceptance rules (#2290): the existing token-level exact rule
/// (<see cref="SamplerPipeline.TryAcceptDraft(ReadOnlySpan{float}, int, out int)"/>, point-mass drafts, as the MTP head uses) and block verification
/// (<see cref="BlockVerifier"/>). Each runs thousands of seeded rounds over a synthetic Markov target and requires the emitted stream's joint
/// distribution (first three tokens, which spans several rounds and multi-position acceptance) to match the target chain (chi-square, 99.9%).
/// Seeds are fixed, so the tests are deterministic.
/// </summary>
public sealed class SpeculativeAcceptanceDistributionTests(ITestOutputHelper output)
{
    private const int V = 6;

    /// <summary>Target Markov chain: row = previous token.</summary>
    private static readonly double[][] Target = BuildChain(3.0, 0.0);

    /// <summary>A blurred, sparse-able draft chain with q &gt; p on some tokens and q &lt; p on others (exercises the min(1, .) clamp).</summary>
    private static readonly double[][] DraftChain = BuildChain(1.6, 1.1);

    private static double[][] BuildChain(double scale, double phase)
    {
        var rows = new double[V][];
        for (int a = 0; a < V; a++)
        {
            var r = new double[V];
            double s = 0;
            for (int b = 0; b < V; b++) { r[b] = Math.Exp(scale * Math.Sin(a * 2.3 + b * 1.7 + 0.4 + phase)); s += r[b]; }
            for (int b = 0; b < V; b++) r[b] /= s;
            rows[a] = r;
        }
        return rows;
    }

    private static float[] LogRow(double[] p) => p.Select(x => (float)Math.Log(x)).ToArray();

    private static DraftDistribution Top3(double[] q)
    {
        int[] ids = Enumerable.Range(0, q.Length).OrderByDescending(i => q[i]).Take(3).ToArray();
        double s = ids.Sum(i => q[i]);
        return new DraftDistribution(ids, ids.Select(i => q[i] / s).ToArray());
    }

    private static int Draw(DraftDistribution q, Random rng)
    {
        double r = rng.NextDouble(), c = 0;
        for (int i = 0; i < q.Ids.Length; i++) { c += q.Probs[i]; if (r < c) return q.Ids[i]; }
        return q.Ids[^1];
    }

    private static int DrawDense(double[] p, Random rng)
    {
        double r = rng.NextDouble(), c = 0;
        for (int i = 0; i < p.Length; i++) { c += p[i]; if (r < c) return i; }
        return p.Length - 1;
    }

    // ── chi-square ──

    private (double Chi, double Crit, int Df) ChiSquare(int[] counts, double[] p, int trials)
    {
        double chi = 0; int cells = 0;
        for (int i = 0; i < counts.Length; i++)
        {
            double e = p[i] * trials;
            if (e < 5) continue;
            chi += (counts[i] - e) * (counts[i] - e) / e; cells++;
        }
        int df = cells - 1;
        double z = 3.0902, a = 2.0 / (9.0 * df), crit = df * Math.Pow(1 - a + z * Math.Sqrt(a), 3);
        return (chi, crit, df);
    }

    private void AssertChi(string name, int[] counts, double[] p, int trials)
    {
        var (chi, crit, df) = ChiSquare(counts, p, trials);
        output.WriteLine($"{name}: chi2 = {chi:F1}, critical (99.9%, df {df}) = {crit:F1}, N = {trials}");
        Assert.True(chi < crit, $"{name}: chi-square {chi:F1} exceeds the 99.9% critical value {crit:F1} (df {df})");
    }

    private static double[] JointTarget(int start)
    {
        var p = new double[V * V * V];
        for (int a = 0; a < V; a++) for (int b = 0; b < V; b++) for (int c = 0; c < V; c++)
            p[(a * V + b) * V + c] = Target[start][a] * Target[a][b] * Target[b][c];
        return p;
    }

    // ── token-level rule, real pipeline code ──

    private static SamplerPipeline TokenPipeline(int seed) => new(new InferenceOptions { Temperature = 1.0f, Seed = seed });

    [Theory]
    [InlineData(0)]     // likely draft
    [InlineData(3)]
    [InlineData(5)]     // unlikely draft
    public void TokenLevel_SinglePosition_EmitsTheTargetDistribution(int draftRank)
    {
        const int N = 40000;
        double[] p0 = Target[0];
        int draft = Enumerable.Range(0, V).OrderByDescending(i => p0[i]).ElementAt(draftRank);
        float[] logits = LogRow(p0);
        var pipeline = TokenPipeline(11 + draftRank);
        var counts = new int[V];
        int accepted = 0;
        for (int n = 0; n < N; n++)
        {
            if (pipeline.TryAcceptDraft(logits, draft, out int tok)) accepted++;
            counts[tok]++;
        }
        AssertChi($"token-level single position, draft rank {draftRank}", counts, p0, N);
        // the accept rate is p(draft): pins the rule itself, not just the marginal
        Assert.InRange(accepted / (double)N, p0[draft] - 0.012, p0[draft] + 0.012);
    }

    /// <summary>One token-level round over point-mass drafts <c>d1 = f(prev), d2 = f(d1)</c>; rows come from the Markov target; returns the emitted tokens.</summary>
    private static List<int> TokenRound(SamplerPipeline pipeline, int prev, int k)
    {
        var emitted = new List<int>();
        var drafts = new int[k];
        int x = prev;
        for (int i = 0; i < k; i++) { drafts[i] = (x + 1) % V; x = drafts[i]; }
        int ctx = prev;
        for (int i = 0; i < k; i++)
        {
            if (pipeline.TryAcceptDraft(LogRow(Target[ctx]), drafts[i], out int tok)) { emitted.Add(tok); ctx = tok; }
            else { emitted.Add(tok); return emitted; }
        }
        emitted.Add(pipeline.SamplePrepared(LogRow(Target[ctx])));    // bonus
        return emitted;
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void TokenLevel_MultiPosition_JointOfFirstThreeTokensIsTheTargetChain(int k)
    {
        const int N = 40000;
        var pipeline = TokenPipeline(2024 + k);
        var counts = new int[V * V * V];
        for (int n = 0; n < N; n++)
        {
            var stream = new List<int>();
            int prev = 0;
            while (stream.Count < 3) { var e = TokenRound(pipeline, prev, k); stream.AddRange(e); prev = stream[^1]; }
            counts[(stream[0] * V + stream[1]) * V + stream[2]]++;
        }
        AssertChi($"token-level joint, k={k}", counts, JointTarget(0), N);
    }

    // ── block verification ──

    private static (int[] Drafts, DraftDistribution[]? Dists) Draft(int prev, int k, bool pointMass, Random rng)
    {
        var drafts = new int[k];
        DraftDistribution[]? dists = pointMass ? null : new DraftDistribution[k];
        int x = prev;
        for (int i = 0; i < k; i++)
        {
            if (pointMass) drafts[i] = (x + 1) % V;
            else { dists![i] = Top3(DraftChain[x]); drafts[i] = Draw(dists[i], rng); }
            x = drafts[i];
        }
        return (drafts, dists);
    }

    private static List<int> BlockRound(Random rng, int prev, int k, bool pointMass, out int tau)
    {
        var (drafts, dists) = Draft(prev, k, pointMass, rng);
        var rows = new double[k + 1][];
        rows[0] = Target[prev];
        for (int i = 0; i < k; i++) rows[i + 1] = Target[drafts[i]];
        tau = BlockVerifier.Verify(rows, drafts, dists, rng, out int y);
        var e = drafts.Take(tau).ToList();
        e.Add(y);
        return e;
    }

    [Theory]
    [InlineData(2, true)]
    [InlineData(3, true)]
    [InlineData(2, false)]
    [InlineData(3, false)]
    public void Block_JointOfFirstThreeTokensIsTheTargetChain(int k, bool pointMass)
    {
        const int N = 40000;
        var rng = new Random(77 + k);
        var counts = new int[V * V * V];
        for (int n = 0; n < N; n++)
        {
            var stream = new List<int>();
            int prev = 0;
            while (stream.Count < 3) { stream.AddRange(BlockRound(rng, prev, k, pointMass, out _)); prev = stream[^1]; }
            counts[(stream[0] * V + stream[1]) * V + stream[2]]++;
        }
        AssertChi($"block joint, k={k}, {(pointMass ? "point-mass" : "sparse-q")} drafts", counts, JointTarget(0), N);
    }

    [Fact]
    public void Block_FirstRoundBlockIsTheTargetChainPrefix_PerTau()
    {
        // Within ONE round (no stream stitching): the emitted block of length m = tau + 1 must have the target's probability of that exact sequence,
        // summed over how it was produced. Compare the distribution of the first emitted token and of (first, second | tau >= 1).
        const int N = 60000, k = 3;
        var rng = new Random(5);
        var first = new int[V];
        var pair = new int[V * V];
        int pairs = 0;
        for (int n = 0; n < N; n++)
        {
            var e = BlockRound(rng, 0, k, pointMass: false, out _);
            first[e[0]]++;
            if (e.Count >= 2) { pair[e[0] * V + e[1]]++; pairs++; }
        }
        AssertChi("block first token", first, Target[0], N);
        // Given that a second token exists, (a, b) is NOT target(a) target(b|a) in general (longer blocks are tilted by the draft); only the unconditional
        // first-token law is an invariant. The stream tests above cover the joint.
        Assert.True(pairs > N / 4);
    }

    // ── expected accepted length ──

    /// <summary>Test-local reference of the standard token-level rule for a sparse draft q: accept min(1, p/q), residual max(p - q, 0).</summary>
    private static List<int> TokenRoundSparseQ(Random rng, int prev, int k)
    {
        var (drafts, dists) = Draft(prev, k, false, rng);
        var e = new List<int>();
        int ctx = prev;
        for (int i = 0; i < k; i++)
        {
            double[] p = Target[ctx];
            double qd = dists![i].Of(drafts[i]);
            if (rng.NextDouble() < Math.Min(1.0, p[drafts[i]] / qd)) { e.Add(drafts[i]); ctx = drafts[i]; continue; }
            var res = new double[V]; double t = 0;
            for (int x = 0; x < V; x++) { res[x] = Math.Max(p[x] - dists[i].Of(x), 0); t += res[x]; }
            for (int x = 0; x < V; x++) res[x] /= t;
            e.Add(DrawDense(res, rng));
            return e;
        }
        e.Add(DrawDense(Target[ctx], rng));
        return e;
    }

    [Theory]
    [InlineData(true, 3)]
    [InlineData(false, 3)]
    [InlineData(false, 5)]
    public void Block_AcceptedLengthIsNotBelowTokenLevel_AndGainIsMeasured(bool pointMass, int k)
    {
        const int N = 60000;
        double Mean(Func<Random, int, List<int>> round, int seed)
        {
            var rng = new Random(seed);
            long tokens = 0; int prev = 0;
            for (int n = 0; n < N; n++) { var e = round(rng, prev); tokens += e.Count; prev = e[^1]; }
            return tokens / (double)N;
        }
        double block = Mean((rng, prev) => BlockRound(rng, prev, k, pointMass, out _), 1);
        double token;
        if (pointMass)
        {
            var pipe = TokenPipeline(3);
            long tokens = 0; int prev = 0;
            for (int n = 0; n < N; n++) { var e = TokenRound(pipe, prev, k); tokens += e.Count; prev = e[^1]; }
            token = tokens / (double)N;
        }
        else token = Mean((rng, prev) => TokenRoundSparseQ(rng, prev, k), 2);
        output.WriteLine($"k={k} {(pointMass ? "point-mass" : "sparse-q")}: tokens/round token-level {token:F4}, block {block:F4}, gain {100 * (block / token - 1):F2}%");
        Assert.True(block >= token - 0.01, $"block {block:F4} below token-level {token:F4}");
        if (!pointMass) Assert.True(block > token + 0.02, $"block {block:F4} should beat token-level {token:F4} on this fixture");
    }

    // ── MtpSpeculativeDecoder wiring ──

    private const int WV = 16;

    private static void SoftRow(int t, Span<float> row)
    {
        row.Fill(float.NegativeInfinity);
        row[(t + 1) % WV] = MathF.Log(0.55f);
        row[(t + 2) % WV] = MathF.Log(0.30f);
        row[(t + 3) % WV] = MathF.Log(0.15f);
    }

    private static (int[] Counts, int BlockRounds) RunDecoder(bool? blockVerify, int trials, int k)
    {
        var counts = new int[27];
        int blockRounds = 0;
        for (int trial = 0; trial < trials; trial++)
        {
            var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 1.0f, Seed = 31000 + trial });
            using var model = new MtpSpeculativeDecoderTests.MockMtpModel(t => 0, t => (t + 1) % WV, supportsMtp: true, targetRow: SoftRow);
            var decoder = new MtpSpeculativeDecoder();
            if (blockVerify.HasValue) decoder.BlockVerify = blockVerify.Value;
            var ids = new List<int> { 0 };
            using var kv = new SimpleKvCache(1, 1, 4, 256);
            using var mtp = new CpuMtpState(8, 1, 4, maxSteps: 256);
            int position = 0;
            var buf = new int[k + 1];
            while (ids.Count - 1 < 3)
            {
                var r = decoder.DraftAndVerify(model, kv, mtp, pipeline, ids, null, position, WV, k, buf);
                for (int i = 0; i < r.AcceptedCount; i++) ids.Add(buf[i]);
                position += r.AcceptedCount;
            }
            blockRounds += decoder.BlockRounds;
            int a = (ids[1] - 0 + WV) % WV, b = (ids[2] - ids[1] + WV) % WV, c = (ids[3] - ids[2] + WV) % WV;
            counts[(a - 1) * 9 + (b - 1) * 3 + (c - 1)]++;
        }
        return (counts, blockRounds);
    }

    [Fact]
    public void Decoder_WithBlockVerify_FollowsTheTargetChain_AndIsOffByDefault()
    {
        const int Trials = 20000;
        double[] step = [0.55, 0.30, 0.15];
        var p = new double[27];
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int c = 0; c < 3; c++) p[a * 9 + b * 3 + c] = step[a] * step[b] * step[c];

        var (on, onRounds) = RunDecoder(true, Trials, 3);
        AssertChi("decoder block-verify joint", on, p, Trials);
        Assert.True(onRounds >= Trials, $"block rounds {onRounds}");

        var (off, offRounds) = RunDecoder(null, Trials / 4, 3);     // default: switch unset (the env var is not set in the test run)
        if (Environment.GetEnvironmentVariable("DOTLLM_SPEC_BLOCK_VERIFY") != "1") Assert.Equal(0, offRounds);
    }
}
