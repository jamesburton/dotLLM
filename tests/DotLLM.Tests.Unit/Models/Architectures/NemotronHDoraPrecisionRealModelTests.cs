using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// #2375 precision study (opt-in, real model): the stored per-output DoRA scale <c>g</c> is F16 (2 B per output feature). Measures what that rounding costs on a real checkpoint at the
/// embedding and LM-head sites, against the SAME forward with <c>g</c> read as exact F32 (via <c>ModelSiteLora.GOverrideForMeasurement</c>) and against the alternative of storing
/// <c>g - 1</c> in F16 (<c>g = 1 + F16(g - 1)</c>). Set <c>DOTLLM_NEMOTRON_H_GGUF</c> to a nemotron_h GGUF; excluded from normal runs (RealModel). Run under the <c>cpu-bench</c> lock.
/// </summary>
[Trait("Category", "RealModel")]
public sealed unsafe class NemotronHDoraPrecisionRealModelTests
{
    private readonly ITestOutputHelper _out;
    public NemotronHDoraPrecisionRealModelTests(ITestOutputHelper o) => _out = o;

    [SkippableFact]
    public void F16G_VersusExactG_OnARealNemotronH_EmbeddingAndHead()
    {
        string? path = Environment.GetEnvironmentVariable("DOTLLM_NEMOTRON_H_GGUF");
        Skip.If(string.IsNullOrWhiteSpace(path) || !File.Exists(path), "Set DOTLLM_NEMOTRON_H_GGUF to a nemotron_h GGUF.");
        TestModelSizeCap.SkipIfOver(path);   // #2450
        using var gguf = CheckpointGuard.LoadOrSkip(path!, "Nemotron-H GGUF", () => GgufFile.Open(path!));
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        using var model = NemotronHTransformerModel.LoadFromGguf(gguf, config, DotLLM.Core.Configuration.ThreadingConfig.Auto);
        Assert.True(model.ComputeThreadsForTest > 1, "the model pool is single-threaded: timings and studies would be void");   // the 2-arg overload is SINGLE-THREADED (3.5 tok/s on 32 cores): never time or study with it
        int vocab = config.VocabSize, hidden = config.HiddenSize;

        string text = File.ReadAllText(Path.Combine(FindRepoRoot(), "docs", "LORA.md"));
        var ids = new List<int>(tok.Encode(text));
        Skip.If(ids.Count < 136, "need >= 128 tokens");
        int[] prompt = ids.Take(128).ToArray();
        int[] pos = Enumerable.Range(0, 128).ToArray();

        string only = Environment.GetEnvironmentVariable("DOTLLM_DORA_SCENARIO") ?? "";   // "near" or "trained" runs one scenario (each takes ~10 min on CPU)
        foreach (var (label, lo, hi) in new[] { ("near-1 (0.98..1.02 x norm)", 0.98, 1.02), ("trained-like (0.8..1.25 x norm)", 0.8, 1.25) }.Where(s => only == "" || s.Item1.StartsWith(only, StringComparison.Ordinal)))
        {
            using var ad = Build(model, vocab, hidden, lo, hi);
            using (((IModel)model).Forward(prompt.Take(4).ToArray(), pos.Take(4).ToArray(), -1, null, ad)) { }   // admission + g build
            var store = model.DoraStore;
            nint gEmb = store.Get(ad, LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite);
            nint gHead = store.Get(ad, LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite);
            var t = store.TablesForTest!.Value;
            float[] exEmb = ModelSiteDora.ComputeG(ad, LoraAdapter.EmbedTokensSite, t.Embed, t.EmbedType, vocab, hidden);
            float[] exHead = ModelSiteDora.ComputeG(ad, LoraAdapter.LmHeadSite, t.Head, t.HeadType, vocab, hidden);

            double maxRel(float[] g, Func<float, float> round) => g.Max(v => Math.Abs(round(v) - v) / Math.Abs(v));
            Func<float, float> f16 = v => (float)(Half)v, f16m1 = v => 1f + (float)(Half)(v - 1f);
            Log($"[{label}] g range emb {exEmb.Min():F3}..{exEmb.Max():F3}, head {exHead.Min():F3}..{exHead.Max():F3}; max rel rounding: F16 {Math.Max(maxRel(exEmb, f16), maxRel(exHead, f16)):E2}, 1+F16(g-1) {Math.Max(maxRel(exEmb, f16m1), maxRel(exHead, f16m1)):E2}");

            float[] RunWith(Dictionary<nint, float[]>? ov)
            {
                ModelSiteLora.GOverrideForMeasurement = ov;
                try
                {
                    model.ResetSequenceState();
                    using var r = ((IModel)model).Forward(prompt, pos, -1, null, ad);
                    return new ReadOnlySpan<float>((void*)r.DataPointer, 128 * vocab).ToArray();
                }
                finally { ModelSiteLora.GOverrideForMeasurement = null; }
            }
            var prod = RunWith(null);
            var prod2 = RunWith(null);   // determinism control: the SAME production run twice
            var exact2 = RunWith(new() { [gEmb] = exEmb, [gHead] = exHead });
            var exact = RunWith(new() { [gEmb] = exEmb, [gHead] = exHead });
            var m1 = RunWith(new() { [gEmb] = exEmb.Select(f16m1).ToArray(), [gHead] = exHead.Select(f16m1).ToArray() });
            model.ResetSequenceState();
            using var plainR = ((IModel)model).Forward(prompt, pos, -1, null, null);
            var plain = new ReadOnlySpan<float>((void*)plainR.DataPointer, 128 * vocab).ToArray();

            var (klF16, idF16, mdF16) = Compare(exact, prod, vocab);
            var (klM1, idM1, mdM1) = Compare(exact, m1, vocab);
            var (klPl, idPl, _) = Compare(exact, plain, vocab);
            var (klPM, idPM, mdPM) = Compare(prod, m1, vocab);
            Log($"[{label}] KL(F16 g||1+F16(g-1)) {klPM:E2}, identity {idPM:P2}, max|dlogit| {mdPM:E2}; max |exact - (1+F16(g-1))| emb {exEmb.Select(v => Math.Abs(v - f16m1(v))).Max():E2} head {exHead.Select(v => Math.Abs(v - f16m1(v))).Max():E2}; max |exact - F16| emb {exEmb.Select(v => Math.Abs(v - f16(v))).Max():E2}");
            var (klD, idD, mdD) = Compare(prod, prod2, vocab); var (klE, idE, mdE) = Compare(exact, exact2, vocab);
            Log($"[{label}] determinism control: KL(prod||prod again) {klD:E2}, identity {idD:P2}, max|dlogit| {mdD:E2}; KL(exact||exact again) {klE:E2}, identity {idE:P2}, max|dlogit| {mdE:E2}");
            Log($"[{label}] KL(exact||F16 g) mean {klF16:E2}, greedy identity {idF16:P2}, max|dlogit| {mdF16:E2}");
            Log($"[{label}] KL(exact||1+F16(g-1)) mean {klM1:E2}, greedy identity {idM1:P2}, max|dlogit| {mdM1:E2}");
            Log($"[{label}] control: KL(exact DoRA||no adapter) mean {klPl:E2}, greedy identity {idPl:P2} (the effect the rounding is judged against)");
        }
    }

    private void Log(string s) { _out.WriteLine(s); Console.Error.WriteLine(s); Console.Error.Flush(); }   // stderr: visible while the (long) run is still going

    /// <summary>CPU use (percent of all logical processors) of every OTHER process over <paramref name="seconds"/>; a timing row taken above 10 is void.</summary>
    private static double OtherCpuPercent(double seconds, Action? during = null)
    {
        var self = Environment.ProcessId;
        Dictionary<int, TimeSpan> Snap() { var d = new Dictionary<int, TimeSpan>(); foreach (var p in System.Diagnostics.Process.GetProcesses()) { try { if (p.Id != self) d[p.Id] = p.TotalProcessorTime; } catch { } finally { p.Dispose(); } } return d; }
        var a = Snap(); long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        if (during is null) Thread.Sleep(TimeSpan.FromSeconds(seconds)); else during();
        var b = Snap(); double wall = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds;
        double cpu = 0; foreach (var (id, t) in b) if (a.TryGetValue(id, out var t1)) cpu += (t - t1).TotalSeconds;
        return 100.0 * cpu / (wall * Environment.ProcessorCount);
    }

    [SkippableFact]
    public void Timing_64Tokens_BasePlainLoraDora()
    {
        string? path = Environment.GetEnvironmentVariable("DOTLLM_NEMOTRON_H_GGUF");
        Skip.If(string.IsNullOrWhiteSpace(path) || !File.Exists(path), "Set DOTLLM_NEMOTRON_H_GGUF to a nemotron_h GGUF.");
        TestModelSizeCap.SkipIfOver(path);   // #2450
        using var gguf = CheckpointGuard.LoadOrSkip(path!, "Nemotron-H GGUF", () => GgufFile.Open(path!));
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = NemotronHTransformerModel.LoadFromGguf(gguf, config, DotLLM.Core.Configuration.ThreadingConfig.Auto);
        Assert.True(model.ComputeThreadsForTest > 1, "the model pool is single-threaded: timings and studies would be void");   // the 2-arg overload is SINGLE-THREADED (3.5 tok/s on 32 cores): never time or study with it
        int[] ids = Enumerable.Range(0, 64).Select(i => 100 + i * 7 % 5000).ToArray(), pos = Enumerable.Range(0, 64).ToArray();
        using var dora = Build(model, config.VocabSize, config.HiddenSize, 0.9, 1.1);
        var plain = new LoraAdapter("plain", dora.Rank, dora.Alpha, ["x"]);
        foreach (var site in new[] { LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite })
        { var w = dora.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)!.Value; plain.AddLayerWeights(LoraAdapter.ModelLayerIndex, site, w with { MagnitudeHandle = 0 }); }
        Log($"[timing] threads={Environment.ProcessorCount} (model pool: Auto), {(typeof(NemotronHDoraPrecisionRealModelTests).Assembly.GetCustomAttributes(typeof(System.Diagnostics.DebuggableAttribute), false).Cast<System.Diagnostics.DebuggableAttribute>().Any(d => d.IsJITOptimizerDisabled) ? "Debug" : "Release")} build");
        double idle = OtherCpuPercent(30);
        Log($"[timing] system CPU used by other processes before the run (30 s): {idle:F1} %{(idle > 10 ? "  -> CPU NOT QUIET, results void" : "")}");
        bool baseOnly = Environment.GetEnvironmentVariable("DOTLLM_TIMING_BASE_ONLY") == "1";
        foreach (var (name, ad) in new (string, ILoraAdapter?)[] { ("base", null) }.Concat(baseOnly ? new (string, ILoraAdapter?)[] { ("base (2nd)", null), ("base (3rd)", null) } : new (string, ILoraAdapter?)[] { ("base", null), ("plain LoRA", plain), ("DoRA (first call: g build)", dora), ("DoRA (warm)", dora), ("base (again)", null), ("plain LoRA (warm)", plain) }))
        {
            model.ResetSequenceState();
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            double others = OtherCpuPercent(0, () => { using (((IModel)model).Forward(ids, pos, -1, null, ad)) { } });
            double s = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds;
            Log($"[timing] {name}: {s:F2} s for 64 tokens = {64 / s:F1} tok/s; other processes used {others:F1} % of the CPU during it{(others > 10 ? "  -> VOID" : "")}");
        }
    }

    private static (double Kl, double Identity, double MaxDiff) Compare(float[] refLogits, float[] other, int vocab)
    {
        int rows = refLogits.Length / vocab; double kl = 0, md = 0; int same = 0;
        for (int r = 0; r < rows; r++)
        {
            var a = refLogits.AsSpan(r * vocab, vocab); var b = other.AsSpan(r * vocab, vocab);
            double ma = a.ToArray().Max(), mb = b.ToArray().Max(), za = 0, zb = 0;
            for (int i = 0; i < vocab; i++) { za += Math.Exp(a[i] - ma); zb += Math.Exp(b[i] - mb); }
            double la = Math.Log(za) + ma, lb = Math.Log(zb) + mb, k = 0; int ia = 0, ib = 0;
            for (int i = 0; i < vocab; i++)
            {
                double pa = Math.Exp(a[i] - la);
                if (pa > 0) k += pa * ((a[i] - la) - (b[i] - lb));
                if (a[i] > a[ia]) ia = i; if (b[i] > b[ib]) ib = i;
                md = Math.Max(md, Math.Abs(a[i] - b[i]));
            }
            kl += k; if (ia == ib) same++;
        }
        return (kl / rows, (double)same / rows, md);
    }

    /// <summary>Embedding + LM-head DoRA adapter: rank 8, small factors, magnitude = uniform(lo, hi) x the true norm (norm obtained as 1 / g of a unit-magnitude twin).</summary>
    private static LoraAdapter Build(NemotronHTransformerModel model, int vocab, int hidden, double lo, double hi)
    {
        const int rank = 8; const float s = 2f;
        var rng = new Random(7);
        var twin = new LoraAdapter("twin", rank, rank * s, ["x"]);
        // embedding: B [rank, vocab], A [hidden, rank]; head: B [rank, hidden], A [vocab, rank]
        foreach (var (site, inD, outD) in new[] { (LoraAdapter.EmbedTokensSite, vocab, hidden), (LoraAdapter.LmHeadSite, hidden, vocab) })
        {
            nint b = LoraAdapter.AllocAligned((long)rank * inD), a = LoraAdapter.AllocAligned((long)outD * rank);
            for (long k = 0; k < (long)rank * inD; k++) ((float*)b)[k] = ((float)rng.NextDouble() * 2f - 1f) * 0.02f;
            for (long k = 0; k < (long)outD * rank; k++) ((float*)a)[k] = ((float)rng.NextDouble() * 2f - 1f) * 0.02f;
            nint ones = LoraAdapter.AllocAligned(outD);
            for (int i = 0; i < outD; i++) ((float*)ones)[i] = 1f;
            twin.AddLayerWeights(LoraAdapter.ModelLayerIndex, site, new LoraLayerWeights(a, b, inD, outD, MagnitudeHandle: ones));
        }
        // true norm n = 1 / g(unit magnitude); the real magnitude m = r * n
        var tab = model.DoraStore;
        var ad2 = new LoraAdapter("dora-precision2", rank, rank * s, ["x"]);
        foreach (var site in new[] { LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite })
        {
            var w = twin.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)!.Value;
            var t = tab.TablesForTest!.Value;
            float[] g1 = ModelSiteDora.ComputeG(twin, site, site == LoraAdapter.EmbedTokensSite ? t.Embed : t.Head, site == LoraAdapter.EmbedTokensSite ? t.EmbedType : t.HeadType, vocab, hidden);
            nint m = LoraAdapter.AllocAligned(g1.Length);
            for (int i = 0; i < g1.Length; i++) ((float*)m)[i] = (float)((lo + (hi - lo) * rng.NextDouble()) / g1[i]);
            ad2.AddLayerWeights(LoraAdapter.ModelLayerIndex, site, new LoraLayerWeights(w.AHandle, w.BHandle, w.InputDim, w.OutputDim, MagnitudeHandle: m));
        }
        return ad2;
    }

    private static string FindRepoRoot()
    {
        var d = new DirectoryInfo(AppContext.BaseDirectory);
        while (d is not null && !File.Exists(Path.Combine(d.FullName, "CLAUDE.md"))) d = d.Parent;
        return d?.FullName ?? throw new DirectoryNotFoundException("repo root");
    }
}
