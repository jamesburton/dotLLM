using System.Runtime.InteropServices;
using DotLLM.Cpu.Threading;
using DotLLM.Models.Neutrino2;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Neutrino2;

/// <summary>Serialises the tests that flip <see cref="Neutrino2Cpu.UseReference"/> (a process-wide switch).</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class Neutrino2CpuReferenceSwitchCollection
{
    /// <summary>Collection name.</summary>
    public const string Name = "Neutrino2CpuReferenceSwitch";
}

/// <summary>
/// The vectorised Neutrino-2 CPU GEMMs (#2508) against the phase-1 scalar reference GEMMs on the <b>real</b> containers, per decoder
/// and for the whole model. Local only: every test skips when the containers are missing (CI never downloads them). The row decode
/// is bit-exact (<see cref="Neutrino2KernelTests"/>), each output uses the reference's own dot and the EoRA term is summed in the
/// reference's order, so every comparison here is <b>exact</b>: the vectorised path must reproduce the reference path's bits.
/// </summary>
[Collection(Neutrino2CpuReferenceSwitchCollection.Name)]
public sealed unsafe class Neutrino2CpuSimdRealFileTests(ITestOutputHelper output)
{
    private const int H = 2304, Ff = 1152;

    private static (Neutrino2Weights Mac, Neutrino2Weights Srv) Open()
    {
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        Skip.IfNot(m.Found && s.Found, "Neutrino-2 containers not found");
        return (Neutrino2Weights.Open(m.Path!), Neutrino2Weights.Open(s.Path!));
    }

    private static float[] Input(int seed, int n)
    {
        var rng = new Random(seed);
        var x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        return x;
    }

    /// <summary>Runs <paramref name="gemm"/> on the reference path and on the vectorised path; returns (reference, vectorised).</summary>
    private static (float[] Ref, float[] Simd) Both(int outLen, Action<float[]> gemm)
    {
        var want = new float[outLen]; var got = new float[outLen];
        bool saved = Neutrino2Cpu.UseReference;
        try
        {
            Neutrino2Cpu.UseReference = true; gemm(want);
            Neutrino2Cpu.UseReference = false; got.AsSpan().Fill(float.NaN); gemm(got);
        }
        finally { Neutrino2Cpu.UseReference = saved; }
        return (want, got);
    }

    private void AssertIdentical(string what, float[] want, float[] got)
    {
        double scale = 0, max = 0; int differing = 0;
        foreach (float v in want) scale = Math.Max(scale, Math.Abs(v));
        for (int i = 0; i < want.Length; i++)
        {
            max = Math.Max(max, Math.Abs((double)want[i] - got[i]));
            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i])) differing++;
        }
        output.WriteLine($"{what}: {differing} of {want.Length} outputs differ in bits, max |diff| {max:E2} at output scale {scale:F3}");
        Assert.True(scale > 0.01, $"{what}: degenerate reference output");
        Assert.True(differing == 0, $"{what}: {differing} outputs differ from the reference path (max |diff| {max:E3})");
    }

    [SkippableFact]
    public void RealLuts_TakeTheVectorTrellisPath()
    {
        var (mac, srv) = Open();
        using (mac) using (srv)
        {
            Assert.True(Neutrino2Kernels.TrellisLutIsSimdSafe(MemoryMarshal.Cast<byte, sbyte>(srv.Bytes(srv["lut/exp_lut_i8"]))), "exp_lut_i8 holds -128");
            Assert.True(Neutrino2Kernels.TrellisLutIsSimdSafe(MemoryMarshal.Cast<byte, sbyte>(mac.Bytes(mac["vocab_lut_i8"]))), "vocab_lut_i8 holds -128");
        }
    }

    [SkippableTheory]
    [InlineData(5, "gu", 7, 1)]     // rate 4
    [InlineData(5, "gu", 7, 3)]
    [InlineData(11, "dn", 64, 5)]
    [InlineData(20, "gu", 100, 2)]
    public void Experts_Gemm_MatchesReference(int layer, string kind, int expert, int n)
    {
        var (mac, srv) = Open();
        using (mac) using (srv)
        {
            using var pool = new ComputeThreadPool(8);
            using var cpu = new Neutrino2Cpu(pool);
            var ex = new Neutrino2Experts(srv, mac, layer, H, Ff) { Scale = 1f, Cpu = cpu };
            int rows = kind == "gu" ? 2 * Ff : H, cols = kind == "gu" ? H : Ff;
            float[] x = Input(layer * 131 + expert, n * cols);
            var (want, got) = Both(n * rows, y =>
            {
                fixed (float* xp = x, yp = y) { if (kind == "gu") ex.GateUp(expert, xp, yp, n); else ex.Down(expert, xp, yp, n); }
            });
            // same decoded row (zero weights may differ in sign only, which no sum can see) and the same dot
            AssertIdentical($"L{layer} {kind} expert {expert} n {n}", want, got);
        }
    }

    /// <summary>
    /// The one-dispatch expert path must equal expert-by-expert calls exactly: three experts with different, overlapping token sets
    /// (so a wrong bucket offset or a wrong input-row index changes the result), rates 4 and above.
    /// </summary>
    [SkippableTheory]
    [InlineData(5)]
    [InlineData(11)]
    public void ExpertsBatch_EqualsPerExpertCalls_BitForBit(int layer)
    {
        var (mac, srv) = Open();
        using (mac) using (srv)
        {
            using var pool = new ComputeThreadPool(6);
            using var cpu = new Neutrino2Cpu(pool);
            var ex = new Neutrino2Experts(srv, mac, layer, H, Ff) { Scale = 1f, Cpu = cpu };
            const int T = 4, E = 128;
            int[] experts = [7, 64, 100]; int[][] tokens = [[0, 2, 3], [1], [3, 0]];
            var start = new int[E + 1]; var rowOf = new List<int>();
            for (int e = 0, k = 0; e < E; e++)
            {
                start[e] = rowOf.Count;
                if (k < experts.Length && experts[k] == e) rowOf.AddRange(tokens[k++]);
            }
            start[E] = rowOf.Count;
            int total = rowOf.Count;
            float[] x = Input(layer, T * H), act = Input(layer + 1, total * Ff);
            var gu = new float[total * 2 * Ff]; var dn = new float[total * H];
            fixed (float* xp = x, gp = gu, ap = act, dp = dn)
            {
                ex.GateUpBatch(start, rowOf.ToArray(), xp, T, gp);
                ex.DownBatch(start, ap, total, dp);
            }
            for (int k = 0; k < experts.Length; k++)
            {
                int e = experts[k], n = tokens[k].Length, at = start[e];
                var xin = new float[n * H];
                for (int i = 0; i < n; i++) x.AsSpan(tokens[k][i] * H, H).CopyTo(xin.AsSpan(i * H));
                var wantGu = new float[n * 2 * Ff]; var wantDn = new float[n * H];
                fixed (float* xp = xin, gp = wantGu, ap = act, dp = wantDn)
                {
                    ex.GateUp(e, xp, gp, n);
                    ex.Down(e, ap + (long)at * Ff, dp, n);
                }
                Assert.True(wantGu.AsSpan().SequenceEqual(gu.AsSpan(at * 2 * Ff, n * 2 * Ff)), $"gate/up of expert {e} differs from the per-expert call");
                Assert.True(wantDn.AsSpan().SequenceEqual(dn.AsSpan(at * H, n * H)), $"down of expert {e} differs from the per-expert call");
                Assert.Contains(wantGu, v => Math.Abs(v) > 1e-3f);
            }
        }
    }

    [SkippableTheory]
    [InlineData(6, "q", 4, 3072, 2304, 3)]    // nf4 + EoRA
    [InlineData(6, "k", 5, 1024, 2304, 2)]    // nf5
    [InlineData(0, "o", 4, 2304, 3072, 1)]    // 3072-wide input (k = 3 rotation)
    [InlineData(12, "o", 4, 2304, 3072, 2)]   // + EoRA
    public void Nf_Gemm_MatchesReference(int layer, string site, int bits, int outDim, int inDim, int n)
    {
        var (mac, srv) = Open();
        using (mac) using (srv)
        {
            using var pool = new ComputeThreadPool(8);
            using var cpu = new Neutrino2Cpu(pool);
            var rot = R51Space.FromMac(mac, $"L{layer:00}", site == "o" ? "o_in" : "attn_in");
            var lin = new Neutrino2NfLinear(mac, $"L{layer:00}.attn.{site}", bits, outDim, inDim, rot) { Cpu = cpu };
            float[] x = Input(layer * 17 + bits, n * inDim);
            var (want, got) = Both(n * outDim, y => { fixed (float* xp = x, yp = y) lin.Gemm(xp, yp, n); });
            AssertIdentical($"L{layer} {site} nf{bits} n {n}", want, got);
        }
    }

    [SkippableTheory]
    [InlineData("side/layers.3.mlp.gate.weight", 2304, 128)]
    [InlineData("side/layers.9.k_message_gate.down_proj.weight", 4608, 64)]
    [InlineData("side/layers.9.k_message_gate.forget_gate_proj.weight", 64, 2304)]
    public void Q8_Gemm_MatchesReference(string key, int inDim, int outDim)
    {
        var (mac, srv) = Open();
        using (mac) using (srv)
        {
            using var pool = new ComputeThreadPool(8);
            using var cpu = new Neutrino2Cpu(pool);
            var lin = new Neutrino2Q8Linear(srv, key, inDim, outDim) { Cpu = cpu };
            float[] x = Input(inDim + outDim, 3 * inDim);
            var (want, got) = Both(3 * outDim, y => { fixed (float* xp = x, yp = y) lin.Gemm(xp, yp, 3); });
            Assert.True(want.AsSpan().SequenceEqual(got), $"{key}: the vectorised q8 GEMM is not bit-identical to the reference");   // same row, same dot
            Assert.Contains(want, v => Math.Abs(v) > 1e-3f);
        }
    }

    [SkippableFact]
    public void Head_Gemm_MatchesReference_OnEveryTier()
    {
        var (mac, srv) = Open();
        using (mac) using (srv)
        {
            using var pool = new ComputeThreadPool(8);
            using var cpu = new Neutrino2Cpu(pool);
            var v = new Neutrino2Vocab(mac, srv) { Cpu = cpu };
            const int n = 2;
            float[] x = Input(2508, n * v.In);
            var (want, got) = Both(n * v.Out, y => { fixed (float* xp = x, yp = y) v.Gemm(xp, yp, n); });
            // every logit: nf4 / nf3 / trellis / f16 tiers, through the token permutation
            AssertIdentical("LM head, 200,058 logits x 2", want, got);
        }
    }

    /// <summary>
    /// <b>Acceptance gate of #2508</b>: the whole model on the vectorised path against the same model on the phase-1 reference path,
    /// on the fermion greedy prompts (<c>fermion-greedy.json</c>, teacher-forced: one multi-token forward, then single-token steps, so
    /// both the prefill and the decode shapes run). Every position's greedy token must be identical and every logit within
    /// <see cref="LogitBound"/>, which is zero: the vectorised path reproduces the reference path bit for bit (a first version summed the
    /// EoRA term in another order; its 1e-7 differences reached 0.17 on one logit through the discrete expert routing, with greedy
    /// still identical). The reference path costs about 3 s per token here: <c>DOTLLM_N2_SIMD_GATE_PROMPTS</c> (default 2)
    /// bounds the prompts, <c>DOTLLM_N2_SIMD_GATE_TOKENS</c> (default 28) the tokens of each. HEAVY: run alone under the cpu lock.
    /// </summary>
    [SkippableFact]
    public void FullModel_GreedyIsIdentical_AndLogitsWithinBound_AgainstReferencePath()
    {
        string json = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(json), $"{json} not found (scripts/neutrino2/n2_greedy.py)");
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_N2_SIMD_GATE") == "1", "set DOTLLM_N2_SIMD_GATE=1 (several minutes on the scalar reference path; run alone under the cpu lock)");
        int maxPrompts = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_SIMD_GATE_PROMPTS"), out int mp) ? mp : 2;
        int maxTokens = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_SIMD_GATE_TOKENS"), out int mt) ? mt : 28;
        using var m = Neutrino2Oracle.Load(Neutrino2Groups.All);
        int V = m.Vocab;
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(json));
        bool saved = Neutrino2Cpu.UseReference;
        double worst = 0; int positions = 0, prompts = 0;
        try
        {
            foreach (var p in doc.RootElement.EnumerateObject().Take(maxPrompts))
            {
                int[] prompt = p.Value.GetProperty("prompt_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                int[] gen = p.Value.GetProperty("gen_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                int[] seq = [.. prompt, .. gen[..^1]];
                if (seq.Length > maxTokens) seq = seq[..maxTokens];
                int chunk = Math.Max(1, seq.Length - 6);   // one prefill forward, then six decode-shaped steps
                float[] Run(bool reference)
                {
                    Neutrino2Cpu.UseReference = reference;
                    m.Model.ResetSequenceState();
                    var logits = new float[seq.Length * V];
                    for (int at = 0; at < seq.Length;)
                    {
                        int len = at == 0 ? chunk : 1;
                        using var part = m.Model.Forward(seq.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
                        new ReadOnlySpan<float>((void*)part.DataPointer, len * V).CopyTo(logits.AsSpan(at * V));
                        at += len;
                    }
                    return logits;
                }
                float[] got = Run(false), want = Run(true);
                double pw = 0; int agree = 0;
                for (int t = 0; t < seq.Length; t++)
                {
                    int aw = 0, ag = 0;
                    for (int i = 0; i < V; i++)
                    {
                        float a = want[t * V + i], b = got[t * V + i];
                        Assert.True(float.IsFinite(b), $"{p.Name}: non-finite logit at position {t}");
                        pw = Math.Max(pw, Math.Abs((double)a - b));
                        if (a > want[t * V + aw]) aw = i;
                        if (b > got[t * V + ag]) ag = i;
                    }
                    Assert.True(aw == ag, $"{p.Name}: greedy token differs at position {t} ({ag} vs reference {aw})");
                    agree++;
                }
                output.WriteLine($"{p.Name}: {seq.Length} positions ({chunk}-token forward + {seq.Length - chunk} single-token steps), greedy identical {agree}/{seq.Length}, max |logit diff| {pw:E2}");
                worst = Math.Max(worst, pw); positions += seq.Length; prompts++;
            }
        }
        finally { Neutrino2Cpu.UseReference = saved; }
        output.WriteLine($"total: {prompts} prompts, {positions} positions x {V} logits, greedy identical at all, max |logit diff| {worst:E2} (bound {LogitBound:E1})");
        Assert.True(positions >= 20, $"only {positions} positions compared");
        Assert.True(worst <= LogitBound, $"max |logit diff| {worst:E3} > {LogitBound:E1}");
    }

    /// <summary>
    /// The derived trellis table (#2508, <c>DOTLLM_N2_TRELLIS_TABLE</c>) changes no bit of the real model's GEMMs: the experts (gate/up and
    /// down, rate 4-8 layers, 1-5 tokens) and the LM head, table off against table on, as raw bits.
    /// </summary>
    [SkippableFact]
    public void TrellisTable_Gemms_AreBitIdentical_ToTheTableFreePath()
    {
        var (mac, srv) = Open();
        using (mac) using (srv)
        {
            using var pool = new ComputeThreadPool(8);
            using var cpu = new Neutrino2Cpu(pool);
            bool saved = Neutrino2Cpu.TrellisTable;
            try
            {
                foreach (var (layer, kind, expert, n) in new[] { (5, "gu", 7, 1), (5, "gu", 7, 3), (11, "dn", 64, 5), (20, "gu", 100, 2) })
                {
                    var ex = new Neutrino2Experts(srv, mac, layer, H, Ff) { Scale = 1f, Cpu = cpu };
                    int rows = kind == "gu" ? 2 * Ff : H, cols = kind == "gu" ? H : Ff;
                    float[] x = Input(layer * 131 + expert, n * cols);
                    var off = new float[n * rows]; var on = new float[n * rows];
                    Neutrino2Cpu.TrellisTable = false;
                    fixed (float* xp = x, yp = off) { if (kind == "gu") ex.GateUp(expert, xp, yp, n); else ex.Down(expert, xp, yp, n); }
                    Neutrino2Cpu.TrellisTable = true;
                    fixed (float* xp = x, yp = on) { if (kind == "gu") ex.GateUp(expert, xp, yp, n); else ex.Down(expert, xp, yp, n); }
                    AssertIdentical($"table: L{layer} {kind} expert {expert} n {n}", off, on);
                }
                var v = new Neutrino2Vocab(mac, srv) { Cpu = cpu };
                float[] xv = Input(2508, 2 * v.In);
                var voff = new float[2 * v.Out]; var von = new float[2 * v.Out];
                Neutrino2Cpu.TrellisTable = false; fixed (float* xp = xv, yp = voff) v.Gemm(xp, yp, 2);
                Neutrino2Cpu.TrellisTable = true; fixed (float* xp = xv, yp = von) v.Gemm(xp, yp, 2);
                AssertIdentical("table: LM head, 200,058 logits x 2", voff, von);
            }
            finally { Neutrino2Cpu.TrellisTable = saved; }
        }
    }

    /// <summary>
    /// Whole-model identity of the derived trellis table: the logits of the same two prompts and the same positions as
    /// <see cref="FullModel_GreedyIsIdentical_AndLogitsWithinBound_AgainstReferencePath"/>, table on against table off, must agree in
    /// every bit (max abs diff 0). Needs <c>DOTLLM_N2_TRELLIS_TABLE_GATE=1</c>; a few minutes, run alone under the cpu lock.
    /// </summary>
    [SkippableFact]
    public void FullModel_TrellisTable_LogitsAreBitIdentical_ToTheTableFreePath()
    {
        string json = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(json), $"{json} not found (scripts/neutrino2/n2_greedy.py)");
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_N2_TRELLIS_TABLE_GATE") == "1", "set DOTLLM_N2_TRELLIS_TABLE_GATE=1 (run alone under the cpu lock)");
        using var m = Neutrino2Oracle.Load(Neutrino2Groups.All);
        int V = m.Vocab;
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(json));
        bool saved = Neutrino2Cpu.TrellisTable;
        double worst = 0; int positions = 0, differing = 0;
        try
        {
            foreach (var p in doc.RootElement.EnumerateObject().Take(2))
            {
                int[] prompt = p.Value.GetProperty("prompt_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                int[] gen = p.Value.GetProperty("gen_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                int[] seq = [.. prompt, .. gen[..^1]];
                if (seq.Length > 28) seq = seq[..28];
                int chunk = Math.Max(1, seq.Length - 6);
                float[] Run(bool table)
                {
                    Neutrino2Cpu.TrellisTable = table;
                    m.Model.ResetSequenceState();
                    var logits = new float[seq.Length * V];
                    for (int at = 0; at < seq.Length;)
                    {
                        int len = at == 0 ? chunk : 1;
                        using var part = m.Model.Forward(seq.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
                        new ReadOnlySpan<float>((void*)part.DataPointer, len * V).CopyTo(logits.AsSpan(at * V));
                        at += len;
                    }
                    return logits;
                }
                float[] off = Run(false), on = Run(true);
                for (int i = 0; i < off.Length; i++)
                {
                    worst = Math.Max(worst, Math.Abs((double)off[i] - on[i]));
                    if (BitConverter.SingleToInt32Bits(off[i]) != BitConverter.SingleToInt32Bits(on[i])) differing++;
                }
                positions += seq.Length;
            }
        }
        finally { Neutrino2Cpu.TrellisTable = saved; }
        output.WriteLine($"trellis table: {positions} positions x {V} logits, {differing} differ in bits, max |logit diff| {worst:E2}");
        Assert.True(positions >= 20, $"only {positions} positions compared");
        Assert.Equal(0, differing);
        Assert.Equal(0.0, worst);
    }

    /// <summary>
    /// Report-only A/B of the derived trellis table (<c>DOTLLM_N2_CPU_BENCH=1</c>): three interleaved rounds (A B, B A, A B) of
    /// pp512 and tg64 (after a 64-token prefill), two repetitions per arm, table off (A) against on (B), one process, one model.
    /// <c>DOTLLM_N2_CPU_BENCH_THREADS</c> sets the thread count. Run alone under the cpu lock.
    /// </summary>
    [SkippableFact]
    public void Bench_TrellisTable_AB()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_N2_CPU_BENCH") == "1", "set DOTLLM_N2_CPU_BENCH=1 (report-only bench)");
        int threads = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_CPU_BENCH_THREADS"), out int th) ? th : 0;
        using var m = Neutrino2Oracle.Load(Neutrino2Groups.All, new DotLLM.Core.Configuration.ThreadingConfig(threads, threads));
        var model = m.Model;
        int[] ids = Enumerable.Range(0, 512).Select(i => 100 + (i * 37) % 5000).ToArray();
        double Pp(int n)
        {
            model.ResetSequenceState();
            var sw = System.Diagnostics.Stopwatch.StartNew();
            using var t = model.Forward(ids.AsSpan(0, n), Enumerable.Range(0, n).ToArray(), -1);
            return n / sw.Elapsed.TotalSeconds;
        }
        double Tg(int prefill, int n)
        {
            model.ResetSequenceState();
            using (model.Forward(ids.AsSpan(0, prefill), Enumerable.Range(0, prefill).ToArray(), -1)) { }
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < n; i++) { using var t = model.Forward(new[] { 1234 + i }, new[] { prefill + i }, -1); }
            return n / sw.Elapsed.TotalSeconds;
        }
        bool saved = Neutrino2Cpu.TrellisTable;
        try
        {
            output.WriteLine($"threads {(threads == 0 ? Environment.ProcessorCount : threads)}; table {Neutrino2Kernels.TrellisTableBytes / 1024} KiB per distinct LUT");
            foreach (bool table in new[] { false, true }) { Neutrino2Cpu.TrellisTable = table; Pp(64); Tg(16, 4); }   // warm-up both arms (JIT, page cache, table build)
            var order = new[] { new[] { false, true }, new[] { true, false }, new[] { false, true } };
            for (int round = 0; round < 3; round++)
                foreach (bool table in order[round])
                {
                    Neutrino2Cpu.TrellisTable = table;
                    double p1 = Pp(512), p2 = Pp(512), t1 = Tg(64, 64), t2 = Tg(64, 64);
                    output.WriteLine($"round {round + 1} {(table ? "table ON " : "table OFF")}: pp512 {p1:F1} / {p2:F1} tok/s, tg64 {t1:F2} / {t2:F2} tok/s");
                }
        }
        finally { Neutrino2Cpu.TrellisTable = saved; }
    }

    /// <summary>
    /// Report-only before/after bench (<c>DOTLLM_N2_CPU_BENCH=1</c>): fixed token ids, the ids of the Vulkan bench in
    /// <c>Neutrino2VulkanTests</c>. Same process, ABBA over (vectorised, reference, reference, vectorised) on a small shape both can
    /// afford (pp16: one 16-token forward; tg4: 4 single-token forwards after it), then the vectorised path alone at pp512 / tg128
    /// (tg after a 64-token prefill). One warm-up pass per arm is discarded. <c>DOTLLM_N2_CPU_BENCH_THREADS</c> sets the thread count
    /// (default: all processors). Run alone under the cpu lock.
    /// </summary>
    [SkippableFact]
    public void Bench_ReferenceAgainstVectorised()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_N2_CPU_BENCH") == "1", "set DOTLLM_N2_CPU_BENCH=1 (report-only bench)");
        int threads = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_CPU_BENCH_THREADS"), out int th) ? th : 0;
        bool small = Environment.GetEnvironmentVariable("DOTLLM_N2_CPU_BENCH_SMALL") != "0", large = Environment.GetEnvironmentVariable("DOTLLM_N2_CPU_BENCH_LARGE") != "0";
        using var m = Neutrino2Oracle.Load(Neutrino2Groups.All, new DotLLM.Core.Configuration.ThreadingConfig(threads, threads));
        var model = m.Model;
        int[] ids = Enumerable.Range(0, 512).Select(i => 100 + (i * 37) % 5000).ToArray();
        double Pp(int n)
        {
            model.ResetSequenceState();
            var sw = System.Diagnostics.Stopwatch.StartNew();
            using var t = model.Forward(ids.AsSpan(0, n), Enumerable.Range(0, n).ToArray(), -1);
            return n / sw.Elapsed.TotalSeconds;
        }
        double Tg(int prefill, int n)
        {
            model.ResetSequenceState();
            using (model.Forward(ids.AsSpan(0, prefill), Enumerable.Range(0, prefill).ToArray(), -1)) { }
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < n; i++) { using var t = model.Forward(new[] { 1234 + i }, new[] { prefill + i }, -1); }
            return n / sw.Elapsed.TotalSeconds;
        }
        static string R(IEnumerable<double> v, string f) => string.Join(" / ", v.Select(x => x.ToString(f)));
        bool saved = Neutrino2Cpu.UseReference;
        try
        {
            output.WriteLine($"threads {(threads == 0 ? Environment.ProcessorCount : threads)}");
            if (small)
            {
                Neutrino2Cpu.UseReference = false; Pp(16); Tg(16, 4);   // warm-up (JIT, page cache)
                foreach (bool reference in new[] { false, true, true, false })
                {
                    Neutrino2Cpu.UseReference = reference;
                    int reps = reference ? 1 : 3;   // the reference costs about two minutes a repetition
                    var pp = new double[reps]; var tg = new double[reps];
                    for (int r = 0; r < reps; r++)
                    {
                        pp[r] = Pp(16);
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        for (int i = 0; i < 4; i++) { using var t = model.Forward(new[] { 1234 + i }, new[] { 16 + i }, -1); }
                        tg[r] = 4 / sw.Elapsed.TotalSeconds;
                    }
                    output.WriteLine($"{(reference ? "reference " : "vectorised")}: pp16 {R(pp, "F2")} tok/s, tg4 {R(tg, "F2")} tok/s");
                }
            }
            if (large)
            {
                Neutrino2Cpu.UseReference = false;
                Pp(512); Tg(64, 16);
                var pp = new[] { Pp(512), Pp(512), Pp(512) };
                var tg = new[] { Tg(64, 128), Tg(64, 128), Tg(64, 128) };
                output.WriteLine($"vectorised: pp512 {R(pp, "F1")} tok/s, tg128 {R(tg, "F2")} tok/s");
            }
        }
        finally { Neutrino2Cpu.UseReference = saved; }
    }

    /// <summary>Bound on the vectorised path's logits against the reference path's: none. The two paths are bit-identical.</summary>
    internal const double LogitBound = 0;
}
