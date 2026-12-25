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

    // Op sites that see each GEMM role: SSM in-projections (gdp_out-0), SSM gate/out (mixer_out-0), dense FFN with the relu^2 epilogue (ffn_out-0), attention
    // projections (mixer_out-2) and the shared expert with relu^2 and the residual add of the routed term (ffn_out-2).
    private static readonly string[] Sites = ["gdp_out-0", "mixer_out-0", "ffn_out-0", "mixer_out-2", "ffn_out-2"];

    // GEMM vs GEMV on the same F16 arm: the GEMM rounds W x to F16 before the epilogue pass (the GEMV applies it in F32 first) and sums K in another order.
    // Measured at the sites with no top-k upstream: 5.7e-4 .. 1.1e-3 at 64 and 8 tokens. Downstream of the MoE router (ffn_out-2, logits) the 64-token gap
    // grows (consistent with top-4-of-32 routing flips on this random fixture's near-ties, not verified per token) (ffn_out-2 5.3e-3 at 64 tokens vs 1.3e-3 at 8; logits mean KL 2.4e-3 vs 1.2e-4), so
    // those two get a looser tier at 64 tokens. The real-model KL test is the production gate.
    private const double SiteRelRmsGate = 2e-3, RoutedSiteRelRmsGate64 = 1e-2, LogitMeanKlGate = 2e-3, LogitMeanKlGate64 = 5e-3;
    private const string RoutedSite = "ffn_out-2";

    [SkippableTheory]
    [InlineData(64)]
    [InlineData(8)]   // a partial 128-row tile
    public void DenseGemm_MatchesGemv_AtEveryRole(int n)
    {
        using var f = Open(n);
        var tg = new Dictionary<string, float[]>(); var tv = new Dictionary<string, float[]>();
        var gemv = Run(f, gemm: false, tv);
        var gemm = Run(f, gemm: true, tg);
        int calls = f.Vk.DenseGemmCallsLastForward;
        var c = Compare(gemv, gemm, n, f.Vocab);
        _output.WriteLine($"n={n}: {calls} GEMM projections; logits GEMM vs GEMV max KL {c.MaxKl:E3} mean {c.MeanKl:E3} flips {c.Top1Flips}");
        foreach (var s in Sites) _output.WriteLine($"  {s}: rel RMS {RelRms(tg[s], tv[s]):E3}");
        foreach (var s in Sites)
        {
            double gate = s == RoutedSite && n > 8 ? RoutedSiteRelRmsGate64 : SiteRelRmsGate;
            Assert.True(RelRms(tg[s], tv[s]) < gate, $"{s}: rel RMS {RelRms(tg[s], tv[s]):E3} (gate {gate})");
        }
        double kg = n > 8 ? LogitMeanKlGate64 : LogitMeanKlGate;
        Assert.True(c.MeanKl < kg, $"logits: mean KL {c.MeanKl:E3} (gate {kg})");
    }

    /// <summary>The default threshold takes the GEMM for a 64-token prefill and keeps decode on the GEMV.</summary>
    [SkippableFact]
    public void DefaultThreshold_GemmForPrefill_NotDecode()
    {
        using var f = Open(64);
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_DENSE_GEMM_MIN_T") is not null, "threshold overridden by env");
        f.Vk.DenseGemmMinTokensOverride = null;
        f.Vk.ResetSequenceState();
        using (f.Vk.Forward(f.Ids, Enumerable.Range(0, f.Ids.Length).ToArray(), -1)) { }
        Assert.True(f.Vk.DenseGemmCallsLastForward > 0);
        using (f.Vk.Forward([f.Ids[1]], [f.Ids.Length], -1)) { }
        Assert.Equal(0, f.Vk.DenseGemmCallsLastForward);
    }

    /// <summary>Each mutant breaks one piece of the GEMM path; the site it touches moves 10x past the clean gate. Run at 8 tokens, where every site's clean
    /// GEMM-vs-GEMV gap is at most 1.3e-3 (no routing near-tie flips).</summary>
    [SkippableTheory]
    [InlineData(nameof(NemoChonkVkMutant.DenseGemmSkipEpilogue), "ffn_out-0")]
    [InlineData(nameof(NemoChonkVkMutant.DenseGemmSkipResidual), "ffn_out-2")]
    [InlineData(nameof(NemoChonkVkMutant.DenseGemmDropLastRow), "gdp_out-0")]
    [InlineData(nameof(NemoChonkVkMutant.NoReluClamp), "ffn_out-0")]
    public void DenseGemm_Mutant_IsCaught(string mutantName, string site)
    {
        using var f = Open(8);
        var tv = new Dictionary<string, float[]>(); var tm = new Dictionary<string, float[]>();
        Run(f, gemm: false, tv);
        f.Vk.Mutant = Enum.Parse<NemoChonkVkMutant>(mutantName);
        try { Run(f, gemm: true, tm); } finally { f.Vk.Mutant = NemoChonkVkMutant.None; }
        double e = RelRms(tm[site], tv[site]);
        _output.WriteLine($"{mutantName}: {site} rel RMS vs GEMV {e:E3}");
        Assert.True(e > 10 * SiteRelRmsGate, $"{mutantName} survived at {site}: rel RMS {e:E3}");
    }
}
