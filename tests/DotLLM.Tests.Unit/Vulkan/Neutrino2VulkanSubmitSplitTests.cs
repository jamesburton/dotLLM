using DotLLM.Models.Neutrino2;
using DotLLM.Tests.Unit.Models.Neutrino2;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Issue #2541 on a device: splitting a Neutrino-2 chunk's command buffer moves submission boundaries only, so the logits are bit-identical,
/// and a prompt longer than two chunks runs on a discrete card without losing the device. Every test skips without DOTLLM_GPU_TESTS=1, the
/// model, the containers or a Vulkan device. HEAVY: hold the GPU lock and use the exact class filter.
/// </summary>
public sealed class Neutrino2VulkanSubmitSplitTests
{
    private readonly ITestOutputHelper _out;
    public Neutrino2VulkanSubmitSplitTests(ITestOutputHelper output) => _out = output;

    private static int[] PassageIds(int n)
    {
        string passage = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(passage));
        var all = doc.RootElement.EnumerateObject()
            .SelectMany(p => p.Value.GetProperty("prompt_ids").EnumerateArray().Concat(p.Value.GetProperty("gen_ids").EnumerateArray()))
            .Select(e => e.GetInt32()).ToArray();
        Skip.If(all.Length == 0, "oracle ids missing");
        return Enumerable.Range(0, n).Select(i => all[i % all.Length]).ToArray();
    }

    private static float[] Run(VulkanInkling2TransformerModel m, int[] ids, bool lastOnly, int vocab, out int submissions)
    {
        m.ResetSequenceState();
        using var t = m.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, null, lastOnly);
        submissions = m.LastChunkSubmissions;
        return Neutrino2VulkanTests.Rows(t, lastOnly ? 1 : ids.Length, vocab);
    }

    private static int Differing(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        int d = 0;
        for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) d++;
        return d;
    }

    /// <summary>
    /// 40 rows, all-row logits, one chunk: one submission against a submission every 4 visits, every visit, and the LM head in 16-row groups.
    /// Short enough (about 1 s unsplit on the RTX 3060 at the 22-token rate is NOT guaranteed: run the unsplit arm on an integrated GPU, or on a
    /// discrete one only if a 40-row chunk is known to pass there).
    /// </summary>
    [SkippableFact]
    public void SplitSubmissions_AreBitIdenticalToOneSubmission()
    {
        using var vk = Neutrino2VulkanTests.LoadVk(Neutrino2Groups.All);
        var m = vk.Model;
        int[] ids = PassageIds(40);

        m.SubmitSplit = new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Off);
        float[] one = Run(m, ids, lastOnly: false, vk.Vocab, out int s0);
        Assert.Equal(1, s0);
        Assert.True(one.Distinct().Take(1000).Count() > 100, "degenerate logits cannot show a difference");

        foreach (int k in new[] { 4, 1 })
        {
            m.SubmitSplit = new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.FixedVisits, k);
            float[] split = Run(m, ids, lastOnly: false, vk.Vocab, out int sk);
            _out.WriteLine($"k={k}: {sk} submissions");
            Assert.True(sk > 48 / k, $"k={k} took {sk} submissions: the split did not happen");   // kills the 'never flush' host mutant
            Assert.Equal(0, Differing(one, split));
        }

        m.SubmitSplit = new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Off);
        m.HeadRowsPerSubmissionForTest = 16;
        float[] grouped = Run(m, ids, lastOnly: false, vk.Vocab, out int sg);
        m.HeadRowsPerSubmissionForTest = 0;
        Assert.Equal(3, sg);   // 16 + 16 + 8 rows
        Assert.Equal(0, Differing(one, grouped));

        // Sensitivity of the comparison: a different prompt must differ (the check is not comparing a buffer with itself).
        int[] other = (int[])ids.Clone(); other[^1] = ids[0];
        Assert.NotEqual(0, Differing(one, Run(m, other, lastOnly: false, vk.Vocab, out _)));
    }

    /// <summary>
    /// The issue's failing case: 300 tokens at the default chunk of 128 (128 + 128 + 44) under the default policy of the device. Opt-in
    /// (<c>DOTLLM_N2_LONG_PROMPT=1</c>); meant for a discrete card, where the unsplit host loses the device (4 of 4 on the RTX 3060).
    /// Last-row logits against the CPU reference at the model-level bound of the parity tests.
    /// </summary>
    [SkippableFact]
    public void LongPrompt_300Tokens_RunsUnderTheBudget_AndMatchesCpu()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_N2_LONG_PROMPT") == "1", "set DOTLLM_N2_LONG_PROMPT=1 (long-prompt device test, #2541)");
        Neutrino2VulkanTests.RequireRunnable();
        int[] ids = PassageIds(300);
        int[] pos = Enumerable.Range(0, ids.Length).ToArray();
        float[] cpu; int V;
        using (var oracle = Neutrino2Oracle.Load(Neutrino2Groups.All))
        {
            V = oracle.Vocab;
            using var t = oracle.Model.Forward(ids, pos, -1);
            cpu = Neutrino2VulkanTests.Rows(t, ids.Length, V).AsSpan((ids.Length - 1) * V, V).ToArray();
        }

        using var vk = Neutrino2VulkanTests.LoadVk(Neutrino2Groups.All);
        var m = vk.Model;
        _out.WriteLine($"split mode {m.SubmitSplit.Mode}, budget {m.SubmitSplit.BudgetSeconds} s");
        float[] got = Run(m, ids, lastOnly: true, V, out int submissions);
        _out.WriteLine($"last chunk: {submissions} submissions; longest submission {m.SubmitSplit.LongestObservedSeconds:F3} s over {m.SubmitSplit.Observations}");

        if (m.SubmitSplit.Mode == Inkling2SubmitSplitMode.Budget)
            Assert.True(m.SubmitSplit.LongestObservedSeconds < 1.5, $"a submission took {m.SubmitSplit.LongestObservedSeconds:F3} s: over the 1.5 s at which the RTX 3060 loses the device (#1760)");
        double kl = Kl(cpu, got);
        _out.WriteLine($"last-row KL vs CPU {kl:E3}");
        Assert.True(kl < 8e-3, $"last-row KL vs CPU {kl:E3} >= 8e-3");
        Assert.Equal(Array.IndexOf(cpu, cpu.Max()), Array.IndexOf(got, got.Max()));
    }

    private static double Kl(ReadOnlySpan<float> p, ReadOnlySpan<float> q)
    {
        static double[] LogSoftmax(ReadOnlySpan<float> x)
        {
            double mx = double.NegativeInfinity;
            foreach (float v in x) mx = Math.Max(mx, v);
            double s = 0;
            foreach (float v in x) s += Math.Exp(v - mx);
            double lz = mx + Math.Log(s);
            var r = new double[x.Length];
            for (int i = 0; i < x.Length; i++) r[i] = x[i] - lz;
            return r;
        }
        var lp = LogSoftmax(p); var lq = LogSoftmax(q);
        double kl = 0;
        for (int i = 0; i < lp.Length; i++) kl += Math.Exp(lp[i]) * (lp[i] - lq[i]);
        return kl;
    }
}
