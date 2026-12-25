using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Vulkan.NemoChonkVulkanTests;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Dense-prefill coopmat GEMM of the nemochonk Vulkan host (#2505): at prefill the Q8_0 projections run through the blocked coopmat GEMM (F16 in / out) and
/// the GEMV's fused epilogue follows as an in-place pass. Runs on a tiny file with Q8_0 dense matrices and GEMM-legal widths
/// (<c>NEMOCHONK_TINY_DENSE=parity NEMOCHONK_TINY_GROUPED=1 NEMOCHONK_TINY_DENSE_Q8=1 NEMOCHONK_TINY_TOPK=2048 generate_nemochonk_tiny.py</c>): the production indexer
/// top_k, which never sparsifies at 64 tokens. With the tiny default top_k 8, the indexer's near-ties flip the sparse selection on F16-level differences
/// (measured: the first attention layer's output moved 1.5e-2 rel RMS at 64 tokens, against 1.3e-3 at 8 tokens). The oracle is the GEMV on the same F16
/// arm (the CPU host's Q8_0 GEMM rounds activations to Q8_0, so it is reported, not gated). Skipped unless
/// <c>~/.dotllm/test-cache/nemochonk-tiny-parity-gq8/nemochonk-tiny-parity-gq8.gguf</c> exists (or <c>DOTLLM_NEMOCHONK_TINY_PARITY_GQ8</c>).
/// </summary>
public sealed class NemoChonkVulkanDenseGemmTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanDenseGemmTests(ITestOutputHelper output) => _output = output;

    private static string Gq8Path => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_PARITY_GQ8")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-parity-gq8", "nemochonk-tiny-parity-gq8.gguf");

    private sealed class Fixture : IDisposable
    {
        public required GgufFile File;
        public required VulkanDevice Device;
        public required VulkanNemoChonkTransformerModel Vk;
        public required int[] Ids;
        public int Vocab => Vk.Config.VocabSize;
        public void Dispose() { Vk.Dispose(); Device.Dispose(); File.Dispose(); }
    }

    private static Fixture Open(int nIds = 64)
    {
        SkipUnlessGpu();
        string path = Gq8Path;
        Skip.IfNot(File.Exists(path), $"Q8_0-dense nemochonk parity file not generated ({path}); see generate_nemochonk_tiny.py");
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, SpvDir(), new NemoChonkVulkanOptions(NemoChonkVkActivation.F16, 512, AllowF32Weights: true));
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        int[] enc = tok.Encode(File.ReadAllText(Path.Combine(Path.GetDirectoryName(TinyPath)!, "tiny-corpus.txt")));
        int skip = enc[0] == 1 ? 1 : 0;
        var ids = new int[nIds];
        ids[0] = 1;
        for (int i = 1; i < nIds; i++) ids[i] = enc[skip + (i - 1) % (enc.Length - skip)];
        return new Fixture { File = file, Device = dev, Vk = vk, Ids = ids };
    }

    /// <summary>Prefill with the dense GEMM forced on (threshold 1) or off; asserts which path ran; collects the named traces.</summary>
    private static float[] Run(Fixture f, bool gemm, Dictionary<string, float[]>? traces = null)
    {
        f.Vk.DenseGemmMinTokensOverride = gemm ? 1 : 0;
        if (traces is not null) f.Vk.Trace = (name, data, rows, cols) => traces[name] = data;
        try
        {
            f.Vk.ResetSequenceState();
            using var t = f.Vk.Forward(f.Ids, Enumerable.Range(0, f.Ids.Length).ToArray(), -1);
            int ran = f.Vk.DenseGemmCallsLastForward;
            Assert.True(gemm ? ran > 0 : ran == 0, $"gemm={gemm}: {ran} projections took the GEMM");
            return Rows(t, f.Ids.Length, f.Vocab);
        }
        finally { f.Vk.Trace = null; }
    }

    private static double RelRms(float[] a, float[] r)
    {
        double num = 0, den = 0;
        for (int i = 0; i < r.Length; i++) { double d = a[i] - r[i]; num += d * d; den += (double)r[i] * r[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    // Op sites that see each GEMM role and have no top-k selection upstream: SSM in-projections (gdp_out-0), SSM gate/out (mixer_out-0), dense FFN with the
    // relu^2 epilogue (ffn_out-0), attention projections (mixer_out-2; the fixture's indexer top_k 2048 never sparsifies here).
    private static readonly string[] Sites = ["gdp_out-0", "mixer_out-0", "ffn_out-0", "mixer_out-2"];
    // The first MoE layer's output: the shared expert (relu^2 epilogue) plus the residual add of the routed term, downstream of its router.
    private const string MoeSite = "ffn_out-2";
    private const int MoeLayer = 2;

    // GEMM vs GEMV on the same F16 arm: the GEMM rounds W x to F16 before the epilogue pass (the GEMV applies it in F32 first) and sums K in another order.
    // Measured 5.7e-4 .. 1.3e-3 at every no-top-k site and at the MoE site on tokens whose routing agrees.
    private const double SiteRelRmsGate = 2e-3;
    // Logits: 1.2e-4 mean KL at 8 tokens. At 64 tokens a few tokens route differently in the MoE layers (near-ties, shown by
    // DenseGemm_MatchesGemv_AtEveryRole), and their logits carry it: 2.4e-3 measured, so that length gets 5e-3.
    private const double LogitMeanKlGate = 2e-3, LogitMeanKlGate64 = 5e-3;

    private sealed record Routing(int[] Ids, float[] Weights);

    private static Routing RoutingOf(Dictionary<string, float[]> t) => new(t[$"moe_esel-{MoeLayer}"].Select(v => (int)v).ToArray(), t[$"moe_eselw-{MoeLayer}"]);

    /// <summary>Tokens whose selected expert set differs between the two runs. Each must be a near-tie: exactly one expert swapped, and in both runs the
    /// swapped expert is the lowest-weighted one selected (the selection boundary).</summary>
    private List<int> NearTieFlips(Routing a, Routing b, int T, int K)
    {
        var flips = new List<int>();
        for (int t = 0; t < T; t++)
        {
            var sa = a.Ids.Skip(t * K).Take(K).ToArray(); var sb = b.Ids.Skip(t * K).Take(K).ToArray();
            var onlyA = sa.Except(sb).ToArray(); var onlyB = sb.Except(sa).ToArray();
            if (onlyA.Length == 0) continue;
            flips.Add(t);
            Assert.True(onlyA.Length == 1 && onlyB.Length == 1, $"token {t}: {onlyA.Length} experts swapped, not a single boundary swap");
            float MinW(Routing r) => r.Weights.Skip(t * K).Take(K).Min();
            float wA = a.Weights[t * K + Array.IndexOf(sa, onlyA[0])], wB = b.Weights[t * K + Array.IndexOf(sb, onlyB[0])];
            _output.WriteLine($"  token {t}: expert {onlyA[0]} (w {wA:F4}) <-> {onlyB[0]} (w {wB:F4})");
            Assert.True(wA == MinW(a) && wB == MinW(b), $"token {t}: the swapped expert is not the lowest-weighted selected one (w {wA} / {wB})");
        }
        return flips;
    }

    private static double RelRmsRows(float[] a, float[] r, int cols, ICollection<int> excludeRows)
    {
        double num = 0, den = 0;
        for (int i = 0; i < r.Length; i++)
        {
            if (excludeRows.Contains(i / cols)) continue;
            double d = a[i] - r[i]; num += d * d; den += (double)r[i] * r[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    [SkippableTheory]
    [InlineData(64)]
    [InlineData(16)]  // the default threshold's first length
    [InlineData(8)]   // a partial 128-row tile
    public void DenseGemm_MatchesGemv_AtEveryRole(int n)
    {
        using var f = Open(n);
        var tg = new Dictionary<string, float[]>(); var tv = new Dictionary<string, float[]>();
        var gemv = Run(f, gemm: false, tv);
        var gemm = Run(f, gemm: true, tg);
        int calls = f.Vk.DenseGemmCallsLastForward, H = f.Vk.Config.HiddenSize;
        var c = Compare(gemv, gemm, n, f.Vocab);
        _output.WriteLine($"n={n}: {calls} GEMM projections; logits GEMM vs GEMV max KL {c.MaxKl:E3} mean {c.MeanKl:E3} flips {c.Top1Flips}");
        var flips = NearTieFlips(RoutingOf(tg), RoutingOf(tv), n, f.Vk.Config.NemoChonk!.ExpertUsedCount);
        double moe = RelRmsRows(tg[MoeSite], tv[MoeSite], H, flips), moeAll = RelRms(tg[MoeSite], tv[MoeSite]);
        _output.WriteLine($"  layer-{MoeLayer} routing: {flips.Count} of {n} tokens swap one boundary expert; {MoeSite} rel RMS {moe:E3} on the rest ({moeAll:E3} over all)");
        foreach (var s in Sites) _output.WriteLine($"  {s}: rel RMS {RelRms(tg[s], tv[s]):E3}");
        foreach (var s in Sites) Assert.True(RelRms(tg[s], tv[s]) < SiteRelRmsGate, $"{s}: rel RMS {RelRms(tg[s], tv[s]):E3}");
        Assert.True(moe < SiteRelRmsGate, $"{MoeSite} on agreeing-routing tokens: rel RMS {moe:E3}");
        double kg = n > 16 ? LogitMeanKlGate64 : LogitMeanKlGate;
        Assert.True(c.MeanKl < kg, $"logits: mean KL {c.MeanKl:E3} (gate {kg})");
    }

    /// <summary>The default threshold (16) keeps a 15-token prefill and decode on the GEMV and takes the GEMM from 16 tokens.</summary>
    [SkippableFact]
    public void DefaultThreshold_GemmFrom16Tokens_NotBelow_NotDecode()
    {
        using var f = Open(16);
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_DENSE_GEMM_MIN_T") is not null, "threshold overridden by env");
        Assert.Equal(16, VulkanNemoChonkTransformerModel.DefaultDenseGemmMinTokens);
        f.Vk.DenseGemmMinTokensOverride = null;
        f.Vk.ResetSequenceState();
        using (f.Vk.Forward(f.Ids.AsSpan(0, 15), Enumerable.Range(0, 15).ToArray(), -1)) { }
        Assert.Equal(0, f.Vk.DenseGemmCallsLastForward);
        f.Vk.ResetSequenceState();
        using (f.Vk.Forward(f.Ids, Enumerable.Range(0, 16).ToArray(), -1)) { }
        Assert.True(f.Vk.DenseGemmCallsLastForward > 0);
        using (f.Vk.Forward([f.Ids[1]], [16], -1)) { }
        Assert.Equal(0, f.Vk.DenseGemmCallsLastForward);
    }

    /// <summary>
    /// Small-Out projections: the fixture's ssm_alpha / ssm_beta (Out 2 / 6) fail the GEMM's 8-element store-stride rule, so they keep the GEMV (the
    /// guard counts them: two per SSM layer) and their outputs match the GEMV run. In the real model these widths are multiples of 8 and take the GEMM's
    /// staged store (Out below the 128-row tile), covered by the real-model KL.
    /// </summary>
    [SkippableFact]
    public void SmallOutProjections_KeepGemv_AndMatch()
    {
        using var f = Open(64);
        var tg = new Dictionary<string, float[]>(); var tv = new Dictionary<string, float[]>();
        Run(f, gemm: false, tv);
        Run(f, gemm: true, tg);
        int fallbacks = f.Vk.DenseGemmOutAlignFallbacksLastForward;
        int ssmLayers = tg.Keys.Count(k => k.StartsWith("ssm_beta-", StringComparison.Ordinal));
        _output.WriteLine($"{ssmLayers} SSM layers, {fallbacks} Out % 8 fallbacks");
        Assert.True(ssmLayers > 0);
        Assert.Equal(2 * ssmLayers, fallbacks);
        foreach (var s in new[] { "ssm_beta-0", "ssm_alpha-0" })
        {
            double e = RelRms(tg[s], tv[s]);
            _output.WriteLine($"  {s}: rel RMS {e:E3}");
            Assert.True(e < SiteRelRmsGate, $"{s}: rel RMS {e:E3}");
        }
    }

    /// <summary>Each mutant breaks one piece of the GEMM path; the site it touches moves 10x past the clean gate, at 8 and at 64 tokens.</summary>
    [SkippableTheory]
    [InlineData(nameof(NemoChonkVkMutant.DenseGemmSkipEpilogue), "ffn_out-0", 8)]
    [InlineData(nameof(NemoChonkVkMutant.DenseGemmSkipResidual), MoeSite, 8)]
    [InlineData(nameof(NemoChonkVkMutant.DenseGemmDropLastRow), "gdp_out-0", 8)]
    [InlineData(nameof(NemoChonkVkMutant.NoReluClamp), "ffn_out-0", 8)]
    [InlineData(nameof(NemoChonkVkMutant.DenseGemmSkipEpilogue), "ffn_out-0", 64)]
    [InlineData(nameof(NemoChonkVkMutant.DenseGemmSkipResidual), MoeSite, 64)]
    [InlineData(nameof(NemoChonkVkMutant.DenseGemmDropLastRow), "gdp_out-0", 64)]
    [InlineData(nameof(NemoChonkVkMutant.NoReluClamp), "ffn_out-0", 64)]
    public void DenseGemm_Mutant_IsCaught(string mutantName, string site, int n)
    {
        using var f = Open(n);
        var tv = new Dictionary<string, float[]>(); var tm = new Dictionary<string, float[]>();
        Run(f, gemm: false, tv);
        f.Vk.Mutant = Enum.Parse<NemoChonkVkMutant>(mutantName);
        try { Run(f, gemm: true, tm); } finally { f.Vk.Mutant = NemoChonkVkMutant.None; }
        double e = RelRms(tm[site], tv[site]);
        _output.WriteLine($"{mutantName} n={n}: {site} rel RMS vs GEMV {e:E3}");
        Assert.True(e > 10 * SiteRelRmsGate, $"{mutantName} survived at {site}: rel RMS {e:E3}");
    }
}
