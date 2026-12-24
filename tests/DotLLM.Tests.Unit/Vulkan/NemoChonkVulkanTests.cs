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
/// Mistral 5 Nano (<c>nemochonk</c>) Vulkan forward (#2493) against the CPU host on a tiny random-weight file with the REAL model's type set
/// (<c>NEMOCHONK_TINY_DENSE=q8_0 NEMOCHONK_TINY_EXPERTS=mxfp4 generate_nemochonk_tiny.py</c>: Q8_0 projections / embedding / output, MXFP4 experts, F32
/// router and indexer.proj), so the shipped in-place Q8_0 and MXFP4 kernels are what is compared. Both hosts read the same quantized blocks, so the
/// F32-activation control arm differs from the CPU host only by reduction order; the F16 default arm adds F16 activation rounding. Every op is visible:
/// indexer top_k 8 (sparse from position 8 of a 64-token prefill), non-diagonal hyper-connection mixes, relu^2 inputs large enough for the clamp to bind.
/// Skipped unless <c>~/.dotllm/test-cache/nemochonk-tiny-q8mx/nemochonk-tiny-q8mx.gguf</c> exists (or <c>DOTLLM_NEMOCHONK_TINY_Q8MX</c>).
/// </summary>
public sealed class NemoChonkVulkanTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanTests(ITestOutputHelper output) => _output = output;

    private static string TinyPath => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_Q8MX")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-q8mx", "nemochonk-tiny-q8mx.gguf");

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

    private static Fixture Open(NemoChonkVkActivation act, int maxChunk = 512)
    {
        SkipUnlessGpu();
        Skip.IfNot(File.Exists(TinyPath), $"tiny q8_0/mxfp4 nemochonk not generated ({TinyPath}); see generate_nemochonk_tiny.py");
        var file = GgufFile.Open(TinyPath);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, SpvDir(), new NemoChonkVulkanOptions(act, maxChunk));
        var cpu = NemoChonkTransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.Auto);
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        string corpus = File.ReadAllText(Path.Combine(Path.GetDirectoryName(TinyPath)!, "tiny-corpus.txt"));
        int[] enc = tok.Encode(corpus);
        var ids = new int[64];
        ids[0] = 1;   // BOS
        Array.Copy(enc, enc[0] == 1 ? 1 : 0, ids, 1, 63);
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

    private static (double MaxKl, double MeanKl, double MaxAbs, int Top1Flips) Compare(float[] a, float[] b, int rows, int vocab)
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

    /// <summary>Clean gates, set from measurement (PR #2493): the F32 control arm is the strict one; the F16 default arm carries F16 activation rounding.</summary>
    private static (double MaxKl, double MeanKl) Gate(NemoChonkVkActivation act) => act switch
    {
        NemoChonkVkActivation.F32 => (2e-3, 2e-4),
        _ => (2e-2, 2e-3),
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

    public static TheoryData<string> Mutants()
    {
        var d = new TheoryData<string>();
        foreach (var m in Enum.GetValues<NemoChonkVkMutant>()) if (m != NemoChonkVkMutant.None) d.Add(m.ToString());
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
        using var f = Open(NemoChonkVkActivation.F32);
        var a = Prefill(f.Cpu, f.Ids, f.Ids.Length);
        var clean = Compare(a, Prefill(f.Vk, f.Ids, f.Ids.Length), f.Ids.Length, f.Vocab);
        Assert.True(clean.MeanKl < Gate(NemoChonkVkActivation.F32).MeanKl, $"clean arm fails: {clean.MeanKl:E3}");
        f.Vk.Mutant = mutant;
        var s = Compare(a, Prefill(f.Vk, f.Ids, f.Ids.Length), f.Ids.Length, f.Vocab);
        _output.WriteLine($"{mutant}: mean KL {s.MeanKl:E3}, max {s.MaxKl:E3}, top-1 flips {s.Top1Flips}/{f.Ids.Length} (clean mean {clean.MeanKl:E3})");
        Assert.True(s.MeanKl > 10 * Gate(NemoChonkVkActivation.F32).MeanKl, $"{mutant} survived: mean KL {s.MeanKl:E3}");
    }
}
