using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Cuda;

/// <summary>
/// Runtime LoRA on the CPU Olala model (#2166) at the dims and weight types of <see cref="SyntheticOlalaGguf"/> (hidden 64, BF16 weights, 5 layers <c>MVMMV</c>, 8 experts / 3 used): the adapter applied at run time
/// must match the same adapter MERGED into the F32 weights of the GGUF (<see cref="OlalaLoraTestSupport.WriteMerged"/>, the instrument the CUDA suite measures against), for every site alone, every site together, and
/// over prefill + decode. No GPU. The finer fixture (non-square distinct dims, mutants) is <c>DotLLM.Tests.Unit.Models.Architectures.OlalaLoraTests</c>.
/// </summary>
[Collection(GpuCollection.Name)]   // CPU-only, but it lives in the Cuda namespace: GpuCollectionGuardTests wants every class there serialized (same as OlalaLoraMergedOracleCpuTests)
public sealed unsafe class OlalaLoraCpuTests
{
    private readonly ITestOutputHelper _out;
    public OlalaLoraCpuTests(ITestOutputHelper output) => _out = output;

    private static readonly int[] Ids = [5, 17, 3, 42, 8, 71, 20, 9, 33, 64, 12, 50];
    private static readonly int[] Dec = [7, 31, 4, 88];
    private const int Vocab = SyntheticOlalaGguf.Vocab;
    private static int Rows => Ids.Length + Dec.Length;

    private static float[] Run(GgufFile f, ModelConfig cfg, ILoraAdapter? adapter)
    {
        using var cpu = Assert.IsType<OlalaTransformerModel>(ModelLoader.CreateCpuModelFromGguf(f, cfg));
        var all = new List<float>();
        using (var t = ((IModel)cpu).Forward(Ids, Enumerable.Range(0, Ids.Length).ToArray(), -1, null, adapter)) all.AddRange(OlalaOracleData.Rows(t, Ids.Length, Vocab));
        for (int j = 0; j < Dec.Length; j++)
            using (var t = ((IModel)cpu).Forward([Dec[j]], [Ids.Length + j], -1, null, adapter)) all.AddRange(OlalaOracleData.Rows(t, 1, Vocab));
        return all.ToArray();
    }

    public static IEnumerable<object[]> Patterns() =>
        new[] { "ssm_in", "ssm_in_dyn", "attn_output", "attn_q", "attn_wa_k", "attn_wb_v", "attn_shift_k", "attn_lambda", "attn_gate", "ffn_gate_inp", "ffn_latent_down", "ffn_latent_up",
                "ffn_up_shexp", "ffn_down_shexp", "ffn_up_exps.*", "ffn_down_exps.*", "*" }.Select(p => new object[] { p });

    [Theory]
    [MemberData(nameof(Patterns))]
    public void Site_MatchesTheMergedWeights_OverPrefillAndDecode(string pattern)
    {
        using var f = GgufFile.Open(OlalaLoraTestSupport.SyntheticPath());
        var cfg = GgufModelConfigExtractor.Extract(f.Metadata);
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 4, alpha: 6f, seed: 21, include: pattern == "*" ? null : OlalaLoraTestSupport.OnlySite(pattern), mag: 0.15f);
        float[] baseRows = Run(f, cfg, null), withAdapter = Run(f, cfg, ad);
        string merged = OlalaLoraTestSupport.WriteMerged(f, cfg, ad);
        try
        {
            using var mf = GgufFile.Open(merged);
            float[] oracle = Run(mf, cfg, null);
            var (klEffect, absEffect) = OlalaLoraTestSupport.Worst(baseRows, withAdapter, Rows, Vocab);
            var (kl, ab) = OlalaLoraTestSupport.Worst(oracle, withAdapter, Rows, Vocab);
            _out.WriteLine($"{pattern}: effect KL {klEffect:E2} |dlogit| {absEffect:E2}; runtime-vs-merged KL {kl:E2} |dlogit| {ab:E2}");
            Assert.True(absEffect > 1e-3, $"{pattern}: the adapter must move the logits");
            Assert.True(ab < 1e-4 && kl < 1e-9, $"{pattern}: runtime LoRA differs from the merged oracle (KL {kl:E2}, |dlogit| {ab:E2})");
        }
        finally { try { File.Delete(merged); } catch (IOException) { } }
    }

    [Fact]
    public void ZeroAlpha_IsBitIdentical()
    {
        using var f = GgufFile.Open(OlalaLoraTestSupport.SyntheticPath());
        var cfg = GgufModelConfigExtractor.Extract(f.Metadata);
        using var zero = OlalaLoraTestSupport.Build(cfg, rank: 4, alpha: 0f, seed: 5);
        Assert.True(OlalaLoraTestSupport.BitIdentical(Run(f, cfg, null), Run(f, cfg, zero)));
    }
}
