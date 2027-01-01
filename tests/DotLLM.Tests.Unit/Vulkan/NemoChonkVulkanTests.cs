using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Mistral 5 Nano (<c>nemochonk</c>) Vulkan forward (#2493) against the CPU host on a tiny random-weight PARITY file
/// (<c>NEMOCHONK_TINY_DENSE=parity generate_nemochonk_tiny.py</c>): MXFP4 routed experts (the shipped in-place kernel), a Q8_0 embedding, and F32 dense
/// matrices / output head. The F32 matrices are deliberate: the CPU host's Q8_0 GEMM rounds its activations to Q8_0 (as llama.cpp does), which at this
/// model's large activations moved every quantized-projection output by 1-2% (measured) and swamped the comparison; F32 matrices are exact on the CPU,
/// and the CPU MXFP4 path takes F32 activations, so the F32-activation control arm differs from the CPU host only by reduction order and the F16 default
/// arm adds F16 activation rounding. The production Q8_0 GEMV is the long-standing olala body; the real-model KL test covers it. Every op is visible:
/// indexer top_k 8 (sparse from position 8 of a 64-token prefill), non-diagonal hyper-connection mixes, relu^2 inputs large enough for the clamp to bind.
/// Skipped unless <c>~/.dotllm/test-cache/nemochonk-tiny-parity/nemochonk-tiny-parity.gguf</c> exists (or <c>DOTLLM_NEMOCHONK_TINY_PARITY</c>).
/// </summary>
public sealed class NemoChonkVulkanTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanTests(ITestOutputHelper output) => _output = output;

    internal static string TinyPath => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_PARITY")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-parity", "nemochonk-tiny-parity.gguf");

    internal static string SpvDir()
    {
        string dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
        if (!Directory.Exists(dir) || Directory.GetFiles(dir, "*.spv").Length == 0)
            dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
        return dir;
    }

    internal static void SkipUnlessGpu()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
    }

    private sealed class Fixture : IDisposable
    {
        public required GgufFile File;
        public required VulkanDevice Device;
        public required VulkanNemoChonkTransformerModel Vk;
        public required NemoChonkTransformerModel Cpu;
        public required int[] Ids;
        public int Vocab => Cpu.Config.VocabSize;
        public void Dispose() { Vk.Dispose(); Cpu.Dispose(); Device.Dispose(); File.Dispose(); }
    }

    /// <summary>The production indexer shape: the parity file with top_k 2048 (<c>NEMOCHONK_TINY_DENSE=parity NEMOCHONK_TINY_TOPK=2048</c>).</summary>
    private static string K2048Path => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_PARITY_K2048")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-parity-k2048", "nemochonk-tiny-parity-k2048.gguf");

    private static Fixture Open(NemoChonkVkActivation act, int maxChunk = 512, string? path = null, int nIds = 64)
    {
        SkipUnlessGpu();
        path ??= TinyPath;
        Skip.IfNot(File.Exists(path), $"tiny nemochonk parity file not generated ({path}); see generate_nemochonk_tiny.py");
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, SpvDir(), new NemoChonkVulkanOptions(act, maxChunk, AllowF32Weights: true));
        var cpu = NemoChonkTransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.Auto);
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        string corpusPath = Path.Combine(Path.GetDirectoryName(path)!, "tiny-corpus.txt");
        if (!File.Exists(corpusPath)) corpusPath = Path.Combine(Path.GetDirectoryName(TinyPath)!, "tiny-corpus.txt");
        int[] enc = tok.Encode(File.ReadAllText(corpusPath));
        int skip = enc[0] == 1 ? 1 : 0;
        var ids = new int[nIds];
        ids[0] = 1;   // BOS
        for (int i = 1; i < nIds; i++) ids[i] = enc[skip + (i - 1) % (enc.Length - skip)];   // the corpus repeated when nIds exceeds it
        return new Fixture { File = file, Device = dev, Vk = vk, Cpu = cpu, Ids = ids };
    }

    internal static unsafe float[] Rows(ITensor t, int rows, int vocab)
    {
        var a = new float[rows * vocab];
        new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
        return a;
    }

    /// <summary>KL(softmax(p) || softmax(q)) of one logits row, in double.</summary>
    internal static double Kl(ReadOnlySpan<float> p, ReadOnlySpan<float> q)
    {
        double mp = double.MinValue, mq = double.MinValue;
        for (int i = 0; i < p.Length; i++) { mp = Math.Max(mp, p[i]); mq = Math.Max(mq, q[i]); }
        double sp = 0, sq = 0;
        for (int i = 0; i < p.Length; i++) { sp += Math.Exp(p[i] - mp); sq += Math.Exp(q[i] - mq); }
        double lsp = Math.Log(sp), lsq = Math.Log(sq), kl = 0;
        for (int i = 0; i < p.Length; i++)
        {
            double lp = p[i] - mp - lsp, lq = q[i] - mq - lsq;
            kl += Math.Exp(lp) * (lp - lq);
        }
        return Math.Max(0, kl);
    }

    internal static int Argmax(ReadOnlySpan<float> r) { int b = 0; for (int i = 1; i < r.Length; i++) if (r[i] > r[b]) b = i; return b; }

    internal static (double MaxKl, double MeanKl, double MaxAbs, int Top1Flips) Compare(float[] a, float[] b, int rows, int vocab)
    {
        double max = 0, sum = 0, maxAbs = 0; int flips = 0;
        for (int t = 0; t < rows; t++)
        {
            var r = a.AsSpan(t * vocab, vocab); var g = b.AsSpan(t * vocab, vocab);
            double kl = Kl(r, g);
            max = Math.Max(max, kl); sum += kl;
            for (int i = 0; i < vocab; i++) maxAbs = Math.Max(maxAbs, Math.Abs(r[i] - g[i]));
            if (Argmax(r) != Argmax(g)) flips++;
        }
        return (max, sum / rows, maxAbs, flips);
    }

    private static float[] Prefill(IModel m, int[] ids, int sub)
    {
        int V = m.Config.VocabSize;
        var all = new float[ids.Length * V];
        m.ResetSequenceState();
        for (int at = 0; at < ids.Length; at += sub)
        {
            int len = Math.Min(sub, ids.Length - at);
            using var t = m.Forward(ids.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
            Rows(t, len, V).CopyTo(all, at * V);
        }
        return all;
    }

    /// <summary>
    /// Clean gates, set from measurement (PR #2493, 64-token prefill): the F32 control arm measured max KL 1.5e-8 / mean 2.9e-9 (reduction order only), so it
    /// is gated near that floor and the mutants are judged against it. The F16 default arm measured max 2.3e-2 / mean 8.0e-4 on this deliberately
    /// adversarial model (large activations, indexer top-8 near-ties; BF16 measures max 0.40 / mean 5.8e-2 here).
    /// </summary>
    private static (double MaxKl, double MeanKl) Gate(NemoChonkVkActivation act) => act switch
    {
        NemoChonkVkActivation.F32 => (1e-6, 1e-7),
        _ => (5e-2, 2e-3),
    };

    [SkippableTheory]
    [InlineData(NemoChonkVkActivation.F32)]
    [InlineData(NemoChonkVkActivation.F16)]
    [InlineData(NemoChonkVkActivation.BF16)]
    public void Tiny_Prefill_MatchesCpuHost(NemoChonkVkActivation act)
    {
        using var f = Open(act);
        var a = Prefill(f.Cpu, f.Ids, f.Ids.Length);
        var b = Prefill(f.Vk, f.Ids, f.Ids.Length);
        var s = Compare(a, b, f.Ids.Length, f.Vocab);
        _output.WriteLine($"{act}: max KL {s.MaxKl:E3}, mean KL {s.MeanKl:E3}, max |dlogit| {s.MaxAbs:E3}, top-1 flips {s.Top1Flips}/{f.Ids.Length}");
        if (act == NemoChonkVkActivation.BF16) return;   // measurement arm only (reported, not gated)
        var g = Gate(act);
        Assert.True(s.MaxKl < g.MaxKl && s.MeanKl < g.MeanKl, $"{act}: max KL {s.MaxKl:E3} (gate {g.MaxKl}), mean {s.MeanKl:E3} (gate {g.MeanKl})");
    }

    [SkippableTheory]
    [InlineData(NemoChonkVkActivation.F32)]
    [InlineData(NemoChonkVkActivation.F16)]
    public void Tiny_Decode_TeacherForced_MatchesCpuHost(NemoChonkVkActivation act)
    {
        using var f = Open(act);
        int V = f.Vocab, P = 20;
        var cpu = Prefill(f.Cpu, f.Ids, f.Ids.Length);
        f.Vk.ResetSequenceState();
        double worst = 0, sum = 0; int n = 0;
        using (var p = f.Vk.Forward(f.Ids.AsSpan(0, P), Enumerable.Range(0, P).ToArray(), -1, null, lastTokenLogitsOnly: true))
        {
            double kl = Kl(cpu.AsSpan((P - 1) * V, V), Rows(p, 1, V)); worst = Math.Max(worst, kl); sum += kl; n++;
        }
        for (int t = P; t < f.Ids.Length; t++)
        {
            using var s = f.Vk.Forward([f.Ids[t]], [t], -1, null, lastTokenLogitsOnly: true);
            double kl = Kl(cpu.AsSpan(t * V, V), Rows(s, 1, V)); worst = Math.Max(worst, kl); sum += kl; n++;
        }
        _output.WriteLine($"{act}: decode (prefill {P}, then 1 token at a time through the sparse indexer): max KL {worst:E3}, mean {sum / n:E3}");
        var g = Gate(act);
        Assert.True(worst < g.MaxKl && sum / n < g.MeanKl, $"{act}: decode max KL {worst:E3}, mean {sum / n:E3}");
    }

    /// <summary>Chunked prefill (host chunks of 7 and internal submissions of 5) reproduces single-shot: conv/SSM state, K/V and indexer keys carry over.</summary>
    [SkippableFact]
    public void Tiny_ChunkedPrefill_EqualsSingleShot()
    {
        using var f = Open(NemoChonkVkActivation.F32);
        var a = Prefill(f.Vk, f.Ids, f.Ids.Length);
        var b = Prefill(f.Vk, f.Ids, 7);
        using var g = Open(NemoChonkVkActivation.F32, maxChunk: 5);
        var c = Prefill(g.Vk, g.Ids, g.Ids.Length);
        double ab = 0, ac = 0;
        for (int i = 0; i < a.Length; i++) { ab = Math.Max(ab, Math.Abs(a[i] - b[i])); ac = Math.Max(ac, Math.Abs(a[i] - c[i])); }
        _output.WriteLine($"single-shot vs 7-token calls: max |dlogit| {ab:E3}; vs 5-token internal chunks: {ac:E3}");
        Assert.True(ab < 1e-3 && ac < 1e-3, $"chunked prefill diverges: {ab:E3} / {ac:E3}");
    }

    /// <summary>
    /// Bisection aid and a per-op gate: every named intermediate both hosts trace (embedding, sublayer reads, mixer / FFN outputs, stream 0 after each
    /// block, the head norm) must agree within 1e-2 relative max error on the F32 control arm. Prints the table so the first divergent op is visible.
    /// </summary>
    [SkippableFact]
    public void Tiny_Trace_EveryOpMatchesCpuHost()
    {
        using var f = Open(NemoChonkVkActivation.F32);
        var cpu = new Dictionary<string, float[]>();
        var vk = new Dictionary<string, float[]>();
        f.Cpu.Trace = (name, data, rows, cols) => cpu[name] = data.ToArray();
        f.Vk.Trace = (name, data, rows, cols) => vk[name] = data;
        f.Cpu.ResetSequenceState(); f.Vk.ResetSequenceState();
        int[] pos = Enumerable.Range(0, f.Ids.Length).ToArray();
        using (f.Cpu.Forward(f.Ids, pos, -1)) { }
        using (f.Vk.Forward(f.Ids, pos, -1)) { }
        var bad = new List<string>();
        // Every site the CPU host traces must be traced by the Vulkan host (a dropped site would otherwise pass silently); the Vulkan host also traces
        // streams 1 and 2 and the attention output, which the CPU host does not emit.
        var missing = cpu.Keys.Except(vk.Keys).ToList();
        Assert.True(missing.Count == 0, "Vulkan host does not trace: " + string.Join(", ", missing));
        Assert.True(cpu.Count >= 30, $"only {cpu.Count} CPU trace sites");
        foreach (var (name, c) in cpu)
        {
            var g = vk[name];
            int n = Math.Min(c.Length, g.Length);
            double maxAbs = 0, scale = 1e-6; int at = 0;
            for (int i = 0; i < n; i++) { double d = Math.Abs(c[i] - g[i]); if (d > maxAbs) { maxAbs = d; at = i; } scale = Math.Max(scale, Math.Abs(c[i])); }
            double rel = maxAbs / scale;
            _output.WriteLine($"{name,-16} rel {rel:E2} (max |d| {maxAbs:E2} at {at}, max |cpu| {scale:E2})");
            if (rel > 1e-2) bad.Add(name);
        }
        Assert.True(bad.Count == 0, "divergent: " + string.Join(", ", bad));
    }

    /// <summary>
    /// The production indexer shape, which the top_k 8 file cannot reach: top_k 2048 and a 2400-token prefill (512-token internal chunks), so the
    /// selection is dense up to position 2047, takes the sparse path from 2048 (the radix select and ascending compaction over 2048+ candidates, the
    /// MQA's 2048-entry shared score buffer), and crosses a chunk boundary there. F32 arm against the CPU host on the rows around the boundary and a
    /// stride elsewhere (a full 2400 x 262144 logits copy per host would be 2.5 GB). Also runs the IndexerTopKHalved mutant on this shape.
    /// </summary>
    [SkippableFact]
    public void Tiny_TopK2048_LongPrefill_MatchesCpuHost()
    {
        const int N = 2400;
        using var f = Open(NemoChonkVkActivation.F32, 512, K2048Path, N);
        Assert.Equal(2048, f.Cpu.Config.NemoChonk!.IndexerTopK);
        static bool Keep(int p) => p % 64 == 0 || (p >= 2032 && p < 2112) || p >= N - 16;
        float[][] Run(IModel m)
        {
            int V = m.Config.VocabSize;
            var kept = new List<float[]>();
            m.ResetSequenceState();
            for (int at = 0; at < N; at += 300)   // 300-token calls: not aligned with the 512-token internal chunks or with 2048
            {
                int len = Math.Min(300, N - at);
                using var t = m.Forward(f.Ids.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
                for (int r = 0; r < len; r++)
                    if (Keep(at + r)) kept.Add(Rows(t, len, V).AsSpan(r * V, V).ToArray());
            }
            return kept.ToArray();
        }
        var a = Run(f.Cpu);
        (double Max, double Mean, int Flips, double MeanSparse) Cmp(float[][] b)
        {
            double max = 0, sum = 0, sparse = 0; int flips = 0, ns = 0, k = 0;
            for (int p = 0; p < N; p++)
            {
                if (!Keep(p)) continue;
                double kl = Kl(a[k], b[k]);
                max = Math.Max(max, kl); sum += kl;
                if (p >= 2048) { sparse += kl; ns++; }
                if (Argmax(a[k]) != Argmax(b[k])) flips++;
                k++;
            }
            return (max, sum / a.Length, flips, sparse / ns);
        }
        var clean = Cmp(Run(f.Vk));
        _output.WriteLine($"top_k 2048, {N}-token prefill, {a.Length} rows: max KL {clean.Max:E3}, mean {clean.Mean:E3} (rows >= 2048: {clean.MeanSparse:E3}), top-1 flips {clean.Flips}");
        f.Vk.Mutant = NemoChonkVkMutant.IndexerTopKHalved;
        var mut = Cmp(Run(f.Vk));
        _output.WriteLine($"IndexerTopKHalved: mean KL {mut.Mean:E3} (rows >= 2048: {mut.MeanSparse:E3})");
        var g = Gate(NemoChonkVkActivation.F32);
        Assert.True(clean.Max < g.MaxKl && clean.Mean < g.MeanKl, $"clean: max {clean.Max:E3} mean {clean.Mean:E3}");
        Assert.True(mut.MeanSparse > 10 * g.MeanKl, $"IndexerTopKHalved survived at top_k 2048: {mut.MeanSparse:E3}");
    }

    /// <summary>The tiny parity model with <c>ssm.decay_min = -0.5</c> (<c>NEMOCHONK_TINY_DECAY_MIN=-0.5</c>): the decay clamp binds.</summary>
    private static string DecayPath => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_PARITY_DECAY")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-parity-decay", "nemochonk-tiny-parity-decay.gguf");

    /// <summary>The tiny parity model with Q8_0 expert banks (<c>NEMOCHONK_TINY_PARITY_EXPERTS=q8_0</c>): the Vulkan host's nemochonk_moe_*_q8_0 kernels.</summary>
    private static string Q8ExpertsPath => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_PARITY_Q8E")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-parity-q8e", "nemochonk-tiny-parity-q8e.gguf");

    /// <summary>
    /// Q8_0 routed experts (#2495 review): F32 arm vs the CPU host, whose Q8_0 expert GEMM rounds its activations to Q8_0 (the Vulkan kernel reads them
    /// F32), so the gate is set from measurement, not at the reduction-order floor; the Q8ExpertQuadSwap mutant must push the mean KL 10x past it.
    /// </summary>
    [SkippableFact]
    public void Tiny_Q8_0Experts_MatchCpuHost_AndQuadSwapMutantFails()
    {
        using var f = Open(NemoChonkVkActivation.F32, path: Q8ExpertsPath);
        var a = Prefill(f.Cpu, f.Ids, f.Ids.Length);
        var clean = Compare(a, Prefill(f.Vk, f.Ids, f.Ids.Length), f.Ids.Length, f.Vocab);
        f.Vk.Mutant = NemoChonkVkMutant.Q8ExpertQuadSwap;
        var mut = Compare(a, Prefill(f.Vk, f.Ids, f.Ids.Length), f.Ids.Length, f.Vocab);
        _output.WriteLine($"Q8_0 experts: clean max KL {clean.MaxKl:E3}, mean {clean.MeanKl:E3}, flips {clean.Top1Flips}/{f.Ids.Length}; Q8ExpertQuadSwap mean {mut.MeanKl:E3}");
        Assert.True(clean.MeanKl < Q8ExpertsMeanGate, $"Q8_0 experts: mean KL {clean.MeanKl:E3} >= {Q8ExpertsMeanGate}");
        Assert.True(mut.MeanKl > 10 * Q8ExpertsMeanGate, $"Q8ExpertQuadSwap survived: {mut.MeanKl:E3}");
    }

    /// <summary>Measured gate for <see cref="Tiny_Q8_0Experts_MatchCpuHost_AndQuadSwapMutantFails"/> (set from measurement, PR #2495).</summary>
    private const double Q8ExpertsMeanGate = 2e-4;   // measured mean 2.29e-5 (max 1.07e-4); the mutant measured 7.1e-1

    /// <summary>The F16 overflow guard (#2495 review) fires on a non-finite logit and names the cause; it detects, it does not clamp.</summary>
    [SkippableFact]
    public void NonFiniteLogit_Throws_NamingF16Overflow()
    {
        using var f = Open(NemoChonkVkActivation.F16);
        f.Vk.ResetSequenceState();
        f.Vk.InjectNonFiniteLogit = true;
        var ex = Assert.Throws<InvalidOperationException>(() => f.Vk.Forward(f.Ids.AsSpan(0, 8), Enumerable.Range(0, 8).ToArray(), -1).Dispose());
        Assert.Contains("F16 activation overflow", ex.Message, StringComparison.Ordinal);
        f.Vk.InjectNonFiniteLogit = false;
        f.Vk.ResetSequenceState();
        using var ok = f.Vk.Forward(f.Ids.AsSpan(0, 8), Enumerable.Range(0, 8).ToArray(), -1);   // the guard is silent on a healthy forward
    }

    /// <summary>
    /// The engine's prefill overload (adapter, MTP state, last-row hint) returns ONE logits row (#2495 review: no vocab x chunk F32 rows), equal to the last row
    /// of the all-rows forward; an MTP state is refused rather than dropped.
    /// </summary>
    [SkippableFact]
    public void EngineOverload_LastTokenOnly_ReturnsOneRow_AndRefusesMtp()
    {
        using var f = Open(NemoChonkVkActivation.F32);
        int n = 12, V = f.Vocab;
        f.Vk.ResetSequenceState();
        using var all = f.Vk.Forward(f.Ids.AsSpan(0, n), Enumerable.Range(0, n).ToArray(), -1);
        f.Vk.ResetSequenceState();
        using var last = ((IModel)f.Vk).Forward(f.Ids.AsSpan(0, n), Enumerable.Range(0, n).ToArray(), -1, null, null, null, lastTokenLogitsOnly: true);
        Assert.Equal(1, last.Shape[0]);
        var a = Rows(all, n, V).AsSpan((n - 1) * V, V); var b = Rows(last, 1, V);
        for (int i = 0; i < V; i++) Assert.Equal(a[i], b[i]);
        Assert.Throws<NotSupportedException>(() => ((IModel)f.Vk).Forward(f.Ids.AsSpan(0, 1), [0], -1, null, null, new DummyMtp(), lastTokenLogitsOnly: true));
    }

    private sealed class DummyMtp : IMtpState
    {
        public int CurrentLength => 0;
        public void Rollback(int length) { }
        public ReadOnlySpan<float> CapturedHiddenRows => default;
        public int CapturedRowCount => 0;
        public int HiddenSize => 0;
        public void SeedFromCapturedRow(int rowIndex) { }
        public void Dispose() { }
    }

    public static TheoryData<string> Mutants()
    {
        var d = new TheoryData<string>();
        foreach (var m in Enum.GetValues<NemoChonkVkMutant>()) if (m is not (NemoChonkVkMutant.None or NemoChonkVkMutant.Q8ExpertQuadSwap) && !m.ToString().StartsWith("Grouped", StringComparison.Ordinal)
                && !m.ToString().StartsWith("DenseGemm", StringComparison.Ordinal) && !m.ToString().StartsWith("Mxfp4Dec", StringComparison.Ordinal)
                && !m.ToString().StartsWith("Batch", StringComparison.Ordinal) && !m.ToString().StartsWith("SeqPool", StringComparison.Ordinal)   // batched decode rows (#2571): NemoChonkVulkanSequenceTests
                && !m.ToString().StartsWith("Kq", StringComparison.Ordinal)   // the K-quant / IQ kernels: this file has none of those types (NemoChonkVulkanQuantModelTests / QuantKernelTests, #2525)
                && m != NemoChonkVkMutant.SplitRouterScanFmaReversed)   // a rounding-order mutant: only the bit-identity test can see it (NemoChonkVulkanDecodePathTests); F16-arm paths: covered by their own test classes (Mxfp4Dec*: NemoChonkVulkanDecodeKernelTests)
                d.Add(m.ToString());   // Q8: Tiny_Q8_0Experts_*; Grouped*: the grouped F16 path, NemoChonkVulkanGroupedTests (this file runs the F32 arm)
        return d;
    }

    /// <summary>
    /// CLAUDE.md, Prove the Test Can Fail: every deliberately wrong Vulkan implementation must push the F32-arm prefill KL against the CPU host past
    /// 10x the clean mean gate (and the clean arm must pass first, so the comparison could have agreed).
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_IsDetected(string mutantName)
    {
        var mutant = Enum.Parse<NemoChonkVkMutant>(mutantName);
        // The decay clamp only exists when ssm.decay_min is set: that mutant runs on the clamped variant (NEMOCHONK_TINY_DECAY_MIN=-0.5).
        using var f = Open(NemoChonkVkActivation.F32, path: mutant == NemoChonkVkMutant.DecayClampOff ? DecayPath : TinyPath);
        if (mutantName.StartsWith("SplitRouter", StringComparison.Ordinal))
        {
            // The split-router mutants live on that path (#2517), so both arms take it for every chunk. The F32 scan kernel needs a wave64 device; elsewhere the
            // selection mutant runs over the GEMV's F32 logits and the scan mutants have no path to run on.
            f.Vk.SplitRouterRows = int.MaxValue;
            if (mutant == NemoChonkVkMutant.SplitRouterNeighbourLogit && !f.Vk.SplitRouterTaken(f.Ids.Length)) f.Vk.SplitRouterLogits = NemoChonkSplitLogits.F32Gemv;
            Skip.IfNot(f.Vk.SplitRouterTaken(f.Ids.Length), "the F32 split-router scan kernel needs a wave64 device");
        }
        var a = Prefill(f.Cpu, f.Ids, f.Ids.Length);
        var clean = Compare(a, Prefill(f.Vk, f.Ids, f.Ids.Length), f.Ids.Length, f.Vocab);
        Assert.True(clean.MeanKl < Gate(NemoChonkVkActivation.F32).MeanKl, $"clean arm fails: {clean.MeanKl:E3}");
        f.Vk.Mutant = mutant;
        var s = Compare(a, Prefill(f.Vk, f.Ids, f.Ids.Length), f.Ids.Length, f.Vocab);
        _output.WriteLine($"{mutant}: mean KL {s.MeanKl:E3}, max {s.MaxKl:E3}, top-1 flips {s.Top1Flips}/{f.Ids.Length} (clean mean {clean.MeanKl:E3})");
        Assert.True(s.MeanKl > 10 * Gate(NemoChonkVkActivation.F32).MeanKl, $"{mutant} survived: mean KL {s.MeanKl:E3}");
    }

    /// <summary>
    /// D1 of the #2464 review (#2476): the Vulkan loader enforces the shared <see cref="DotLLM.Models.Architectures.NemoChonkTensorContract"/> before any upload. An
    /// attention layer's <c>attn_k</c> written <c>[H, hd + 32]</c> used to load (the loader took the dims from the file) and the kernels, dispatched with the
    /// configuration's <c>hd</c>, then ran over a buffer of the wrong size. It must throw naming the tensor, as the CPU loader does; an unconsumed bias likewise.
    /// </summary>
    [SkippableTheory]
    [InlineData("blk.1.attn_k.weight", "has shape")]
    [InlineData("blk.0.attn_q.bias", "unexpected tensor blk.0.attn_q.bias")]
    public void MisShapedOrUnconsumedTensor_IsRefusedBeforeUpload(string name, string reason)
    {
        SkipUnlessGpu();
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-nemochonk-vkcontract-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "bad.gguf");
            DotLLM.Tests.Unit.Models.NemoChonk.NemoChonkLoraFixture.WriteGguf(path, edits: new Dictionary<string, (int[] Dims, QuantizationType Type)?>
            {
                [name] = (name.EndsWith(".bias", StringComparison.Ordinal)
                    ? [DotLLM.Tests.Unit.Models.NemoChonk.NemoChonkLoraFixture.Hidden]
                    : [DotLLM.Tests.Unit.Models.NemoChonk.NemoChonkLoraFixture.Hidden, DotLLM.Tests.Unit.Models.NemoChonk.NemoChonkLoraFixture.HeadDim + 32], QuantizationType.F32),
            });
            using var file = GgufFile.Open(path);
            var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
            using var dev = VulkanDevice.Create();
            var ex = Assert.Throws<InvalidDataException>(() =>
                VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, SpvDir(), new NemoChonkVulkanOptions(AllowF32Weights: true)));
            Assert.Contains(name, ex.Message, StringComparison.Ordinal);
            Assert.Contains(reason, ex.Message, StringComparison.Ordinal);
        }
        finally { try { Directory.Delete(dir, recursive: true); } catch (IOException) { } }
    }
}
