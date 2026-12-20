using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Real-file measurement harness for D6 of #2299 (the Vulkan qwen4exp MTP head's own K/V is F16 by default instead of F32). Skipped unless
/// <c>DOTLLM_QWEN4EXP_REAL_GGUF</c> (shard 1 of the trunk), <c>DOTLLM_QWEN4EXP_REAL_HEAD</c> (the <c>mtp-*.gguf</c> head) and <c>DOTLLM_QWEN4EXP_TEXT</c>
/// (any prose file) are set. One load serves every probe: the real head is hd256 on the flash / coopmat narrow kernels, which the hd64 fixture never exercised.
/// For prefixes of the text it drafts a 3-step chain with the head cache in F32 (the reference arm) and in F16, feeding BOTH arms the same tokens, and reports
/// the draft-logit relL2, KL(F32 || F16) and top-1 agreement. GPU box only: hold the ResourceLock <c>gpu</c>.
/// </summary>
[Trait("Category", "GPU")]
[Trait("Category", "RealFile")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpRealHeadKvTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpRealHeadKvTests(ITestOutputHelper output) => _out = output;

    private void Log(string s)
    {
        _out.WriteLine(s);
        string? path = Environment.GetEnvironmentVariable("DOTLLM_REAL_RESULTS");
        if (!string.IsNullOrEmpty(path)) File.AppendAllText(path, s + Environment.NewLine);
    }

    private static unsafe float[] Rows(DotLLM.Core.Tensors.ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    private static int Argmax(ReadOnlySpan<float> v) { int b = 0; for (int i = 1; i < v.Length; i++) if (v[i] > v[b]) b = i; return b; }

    private static double RelL2(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)a[i] * a[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    /// <summary>KL(softmax(p) || softmax(q)) in nats.</summary>
    private static double Kl(ReadOnlySpan<float> p, ReadOnlySpan<float> q)
    {
        double mp = double.MinValue, mq = double.MinValue;
        for (int i = 0; i < p.Length; i++) { mp = Math.Max(mp, p[i]); mq = Math.Max(mq, q[i]); }
        double sp = 0, sq = 0;
        for (int i = 0; i < p.Length; i++) { sp += Math.Exp(p[i] - mp); sq += Math.Exp(q[i] - mq); }
        double lp = Math.Log(sp), lq = Math.Log(sq), kl = 0;
        for (int i = 0; i < p.Length; i++)
        {
            double lpi = p[i] - mp - lp, lqi = q[i] - mq - lq;
            kl += Math.Exp(lpi) * (lpi - lqi);
        }
        return kl;
    }

    [SkippableFact]
    public void HeadKv_F16_TracksF32_AtHd256_OnTheRealHead()
    {
        string? path = TestModelSizeCap.EnvPath("DOTLLM_QWEN4EXP_REAL_GGUF"), head = Environment.GetEnvironmentVariable("DOTLLM_QWEN4EXP_REAL_HEAD"),
            text = Environment.GetEnvironmentVariable("DOTLLM_QWEN4EXP_TEXT");
        Skip.If(string.IsNullOrEmpty(path) || !File.Exists(path) || string.IsNullOrEmpty(head) || !File.Exists(head) || string.IsNullOrEmpty(text) || !File.Exists(text),
            "DOTLLM_QWEN4EXP_REAL_GGUF / _REAL_HEAD / _TEXT not set");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var gguf = GgufFile.Open(path!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var tokenizer = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        int[] all = tokenizer.Encode(File.ReadAllText(text!));
        using var device = VulkanDevice.Create();
        using var model = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, gguf, cfg, spvDir);
        model.AttachMtpHead(head!);
        Assert.True(model.HasMtpHead);
        bool old = VulkanQwen4ExpTransformerModel.HeadKvF32;
        int[] prefixes = [48, 96, 192, 320, 480];
        Assert.True(all.Length >= prefixes[^1] + 4, $"need {prefixes[^1] + 4} tokens of text, have {all.Length}");
        _out.WriteLine($"head dim {cfg.HeadDim}, kv heads {cfg.NumKvHeads}, text tokens {all.Length}");
        double worstRel = 0, worstKl = 0, sumKl = 0, ctlWorstRel = 0, ctlWorstKl = 0, ctlSumKl = 0; int agree = 0, total = 0;
        try
        {
            for (int rep = 0; rep < 2; rep++)
                foreach (int p in prefixes)
                {
                    float[][] chain = new float[3][];
                    int[] tokens = new int[3];
                    for (int arm = 0; arm < 3; arm++)   // arm 0: F32 reference (fixes the chain's tokens), arm 1: F16, arm 2: F32 AGAIN (the run-to-run noise floor of the F32 head)
                    {
                        VulkanQwen4ExpTransformerModel.HeadKvF32 = arm != 1;
                        model.ResetSequenceState();
                        using var kv = model.CreateKvCache(p + 16);
                        using var st = (VulkanQwen4ExpMtpState)model.CreateMtpState(p + 16)!;
                        Assert.Equal(arm != 1 ? VulkanKvStorage.F32 : VulkanKvStorage.F16, st.Kv.Storage);
                        var ids = all.AsSpan(0, p).ToArray();
                        model.Forward(ids, Enumerable.Range(0, p).ToArray(), -1, kv, null, st).Dispose();
                        var rows = new List<float>();
                        int token = all[p];
                        for (int i = 0; i < 3; i++)
                        {
                            var r = Rows(model.ForwardMtp(st, arm == 0 ? token : tokens[i], p + i));
                            rows.AddRange(r);
                            if (arm == 0) { tokens[i] = token; token = Argmax(r); }
                        }
                        chain[arm] = rows.ToArray();
                    }
                    int V = chain[0].Length / 3;
                    for (int i = 0; i < 3; i++)
                    {
                        var a = chain[0].AsSpan(i * V, V); var b = chain[1].AsSpan(i * V, V);
                        double rel = RelL2(a, b), kl = Kl(a, b);
                        var c = chain[2].AsSpan(i * V, V);
                        double ctlRel = RelL2(a, c), ctlKl = Kl(a, c);
                        ctlWorstRel = Math.Max(ctlWorstRel, ctlRel); ctlWorstKl = Math.Max(ctlWorstKl, ctlKl); ctlSumKl += ctlKl;
                        worstRel = Math.Max(worstRel, rel); worstKl = Math.Max(worstKl, kl); sumKl += kl; total++;
                        if (Argmax(a) == Argmax(b)) agree++;
                        if (rep == 0) Log($"prefix {p} step {i}: relL2 {rel:E2} KL {kl:E2} (F32-vs-F32 control {ctlRel:E2} / {ctlKl:E2}) top1 {(Argmax(a) == Argmax(b) ? "same" : "DIFF")}");
                    }
                }
        }
        finally { VulkanQwen4ExpTransformerModel.HeadKvF32 = old; }
        Log($"D6 real head hd{cfg.HeadDim}: {total} draft rows; top-1 agreement {agree}/{total}; worst relL2 {worstRel:E2}; worst KL {worstKl:E2}; mean KL {sumKl / total:E2}; F32-vs-F32 control: worst relL2 {ctlWorstRel:E2}, worst KL {ctlWorstKl:E2}, mean KL {ctlSumKl / total:E2}");
        Assert.True(agree >= total * 9 / 10, $"top-1 agreement {agree}/{total}");
        Assert.True(worstKl < 0.05, $"worst KL {worstKl:E2}");
    }
}
