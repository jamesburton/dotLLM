using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2082 decode-path quality of the default gate narrowing. Perplexity cannot see decode-path changes (the gates take the BF16 GEMV at n = 1 and the F32
/// GEMM otherwise), so this teacher-forces ~256 corpus tokens one token per step through the decode path, with the gates narrowed (Auto) and not (Off), and
/// compares the next-token distributions: mean / max KL(off || auto), top-1 agreement and each arm's mean NLL against the true next token.
/// Needs the Bonsai 2.5 PQ2_0-mtp file and <c>DOTLLM_DECODE_TOKENS_FILE</c> (whitespace-separated token ids, e.g. from <c>dotllm perplexity --dump-tokens</c>).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanBonsai25GdnGateDecodeQualityTests(ITestOutputHelper output)
{
    private const int Vocab = 248320;

    private static unsafe float[] Row(ITensor t)
    {
        var a = new float[Vocab];
        new ReadOnlySpan<float>((float*)t.DataPointer, Vocab).CopyTo(a);
        return a;
    }

    private static float[][] DecodeAll(string path, GdnGateNarrowing.Mode mode, int[] tokens)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var saved = VulkanQwen3MoeHybridWeights.GdnGateNarrowMode;
        VulkanQwen3MoeHybridWeights.GdnGateNarrowMode = mode;
        try
        {
            using var gguf = GgufFile.Open(path);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            using var device = VulkanDevice.Create();
            using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
            using var gdn = model.CreateGdnStateCache();
            var kv = model.CreateKvCache(tokens.Length + 4);
            try
            {
                var rows = new float[tokens.Length - 1][];
                for (int i = 0; i < rows.Length; i++)
                {
                    using ITensor l = model.Forward([tokens[i]], [i], -1, kv, gdn, mtpState: null);   // one token per step: the decode (n = 1) route
                    rows[i] = Row(l);
                }
                return rows;
            }
            finally { (kv as IDisposable)?.Dispose(); }
        }
        finally { VulkanQwen3MoeHybridWeights.GdnGateNarrowMode = saved; }
    }

    private static double[] LogSoftmax(float[] x)
    {
        double max = double.NegativeInfinity;
        foreach (float v in x) if (v > max) max = v;
        double sum = 0;
        foreach (float v in x) sum += Math.Exp(v - max);
        double lse = max + Math.Log(sum);
        var r = new double[x.Length];
        for (int i = 0; i < x.Length; i++) r[i] = x[i] - lse;
        return r;
    }

    private static int Argmax(float[] x)
    {
        int b = 0;
        for (int i = 1; i < x.Length; i++) if (x[i] > x[b]) b = i;
        return b;
    }

    [SkippableFact]
    public void TeacherForcedDecode_AutoVsOff_KlAndTop1()
    {
        string? path = KnownTestFixtures.TernaryBonsai27B_Q2_0.Path;
        string? tokFile = Environment.GetEnvironmentVariable("DOTLLM_DECODE_TOKENS_FILE");
        Skip.If(path is null, "Bonsai 2.5 27B PQ2_0-mtp GGUF not found.");
        Skip.If(tokFile is null || !File.Exists(tokFile), "DOTLLM_DECODE_TOKENS_FILE not set.");
        int steps = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_DECODE_TOKENS"), out int n) ? n : 256;
        int[] tokens = [.. File.ReadAllText(tokFile!).Split([' ', '\n', '\r', '\t'], StringSplitOptions.RemoveEmptyEntries).Take(steps + 1).Select(int.Parse)];
        Assert.True(tokens.Length == steps + 1, $"need {steps + 1} tokens, got {tokens.Length}");

        var off = DecodeAll(path!, GdnGateNarrowing.Mode.Off, tokens);
        var auto = DecodeAll(path!, GdnGateNarrowing.Mode.Auto, tokens);

        double sumKl = 0, maxKl = 0, nllOff = 0, nllAuto = 0, maxAbs = 0;
        int agree = 0, worstStep = 0;
        for (int i = 0; i < off.Length; i++)
        {
            var lo = LogSoftmax(off[i]);
            var la = LogSoftmax(auto[i]);
            double kl = 0;
            for (int v = 0; v < Vocab; v++)
            {
                double p = Math.Exp(lo[v]);
                if (p > 0) kl += p * (lo[v] - la[v]);
                maxAbs = Math.Max(maxAbs, Math.Abs((double)off[i][v] - auto[i][v]));
            }
            sumKl += kl;
            if (kl > maxKl) { maxKl = kl; worstStep = i; }
            if (Argmax(off[i]) == Argmax(auto[i])) agree++;
            int target = tokens[i + 1];
            nllOff -= lo[target];
            nllAuto -= la[target];
        }
        int m = off.Length;
        output.WriteLine($"decode steps {m}: mean KL {sumKl / m:E3}, max KL {maxKl:E3} (step {worstStep}), top-1 agreement {agree}/{m} ({100.0 * agree / m:F2}%), " +
                         $"max |logit diff| {maxAbs:E3}, mean NLL off {nllOff / m:F5} auto {nllAuto / m:F5} (delta {(nllAuto - nllOff) / m:+0.00000;-0.00000})");
        Assert.True(sumKl / m < 1e-4, $"mean KL {sumKl / m:E3} exceeds 1e-4");
    }
}
