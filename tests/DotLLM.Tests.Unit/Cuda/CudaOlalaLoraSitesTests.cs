using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cuda.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Olala LoRA (#1984, epic #2143), the parts that need no GPU: the site contract (<see cref="OlalaLoraSites"/>), adapter admission, <see cref="LoraAdapter.IsCompatible"/>,
/// the stage-1 tmp setting, and the guards that the kernels and the committed PTX carry the LoRA entry points.
/// </summary>
public sealed unsafe class CudaOlalaLoraSitesTests
{
    private static ModelConfig Real7A1B()
    {
        var o = new OlalaConfig
        {
            LayerTypes = "MMMMVMMMMVMMMMVMMMMVMMMMVMMMMVMMMMVM", SsmInner = 3072, StateSize = 128, GroupCount = 1, MambaHeadDim = 64, MimoRank = 4,
            NumRopeAngles = 32, NumSignalHeads = 36, NumNoiseHeads = 12, TpaRank = 4, GateBias = 1.15f, ExpertCount = 256, ExpertUsedCount = 6,
            ExpertFfLength = 768, SharedExpertFfLength = 1536, ExpertWeightsScale = 2.45f, MoeLatentSize = 384,
        };
        return new ModelConfig
        {
            Architecture = Architecture.Olala, VocabSize = 151936, HiddenSize = 1536, IntermediateSize = 0, NumLayers = 36,
            NumAttentionHeads = 48, NumKvHeads = 12, HeadDim = 128, MaxSequenceLength = 100000, Olala = o,
        };
    }

    private static LoraAdapter Adapter(ModelConfig cfg, int rank, params (int Layer, string Site)[] sites)
    {
        var a = new LoraAdapter("t", rank, rank, ["olala"]);
        foreach (var (layer, site) in sites)
        {
            var (i, o) = OlalaLoraSites.SiteShape(cfg, layer, site) ?? (8, 8);   // a wrong-layer-kind site still gets some shape so the validator, not the builder, refuses it
            nint b = LoraAdapter.AllocAligned((long)rank * i), aa = LoraAdapter.AllocAligned((long)o * rank);
            new Span<float>((void*)b, rank * i).Clear(); new Span<float>((void*)aa, o * rank).Clear();
            a.AddLayerWeights(layer, site, new LoraLayerWeights(aa, b, i, o));
        }
        return a;
    }

    [Theory]
    [InlineData(0, OlalaLoraSites.SsmIn, 1536, 6288)]            // 48 heads x (2 * 64 + 3), per-head interleaved z / x / dt / A / trap
    [InlineData(0, OlalaLoraSites.SsmInDyn, 1536, 1056)]         // 2 * R * N + angles = 2 * 4 * 128 + 32
    [InlineData(0, OlalaLoraSites.AttnOutput, 3072, 1536)]       // M: 48 x 64 -> hidden
    [InlineData(4, OlalaLoraSites.AttnOutput, 4608, 1536)]       // V: 36 signal heads x 128 -> hidden
    [InlineData(4, OlalaLoraSites.AttnQ, 1536, 6144)]            // (36 + 12) x 128
    [InlineData(4, OlalaLoraSites.AttnWaK, 1536, 48)]            // 12 kv heads x rank 4
    [InlineData(4, OlalaLoraSites.AttnWaV, 1536, 48)]
    [InlineData(4, OlalaLoraSites.AttnWbK, 1536, 512)]           // rank 4 x 128
    [InlineData(4, OlalaLoraSites.AttnWbV, 1536, 512)]
    [InlineData(4, OlalaLoraSites.AttnShiftK, 1536, 12)]
    [InlineData(4, OlalaLoraSites.AttnShiftV, 1536, 12)]
    [InlineData(4, OlalaLoraSites.AttnLambda, 1536, 12)]
    [InlineData(4, OlalaLoraSites.AttnGate, 1536, 4608)]
    [InlineData(7, OlalaLoraSites.Router, 1536, 256)]
    [InlineData(7, OlalaLoraSites.LatentDown, 1536, 384)]
    [InlineData(7, OlalaLoraSites.LatentUp, 384, 1536)]
    [InlineData(7, OlalaLoraSites.SharedUp, 1536, 1536)]
    [InlineData(7, OlalaLoraSites.SharedDown, 1536, 1536)]
    [InlineData(7, "ffn_up_exps.255", 384, 768)]
    [InlineData(7, "ffn_down_exps.0", 768, 384)]
    public void SiteShape_MatchesTheGgufTensorTable_Of7A1B(int layer, string site, int inDim, int outDim)
    {
        var shape = OlalaLoraSites.SiteShape(Real7A1B(), layer, site);
        Assert.Equal((inDim, outDim), shape);
        Assert.NotEqual(OlalaLoraSites.SiteKind.None, OlalaLoraSites.Classify(site));
    }

    [Theory]
    [InlineData(4, OlalaLoraSites.SsmIn)]                 // V layer has no ssm_in
    [InlineData(4, OlalaLoraSites.SsmInDyn)]
    [InlineData(0, OlalaLoraSites.AttnQ)]                 // M layer has no TPA
    [InlineData(0, OlalaLoraSites.AttnGate)]
    [InlineData(0, OlalaLoraSites.AttnLambda)]
    [InlineData(7, "ffn_up_exps.256")]                    // expert index out of range
    [InlineData(7, "ffn_up_exps.007")]                    // non-canonical index
    [InlineData(7, "ffn_up_exps.-1")]
    [InlineData(7, "ffn_up_exps.")]
    [InlineData(7, "mlp.experts.0.up_proj")]
    [InlineData(7, "ssm_b_norm")]
    [InlineData(7, "token_embd")]
    [InlineData(40, OlalaLoraSites.AttnOutput)]
    public void SiteShape_IsNull_ForSitesTheLayerKindDoesNotHave(int layer, string site)
        => Assert.Null(OlalaLoraSites.SiteShape(Real7A1B(), layer, site));

    [Fact]
    public void Classify_SplitsByLayerKind_AndRefusesNonLinearTargets()
    {
        Assert.Equal(OlalaLoraSites.SiteKind.Ssm, OlalaLoraSites.Classify(OlalaLoraSites.SsmIn));
        Assert.Equal(OlalaLoraSites.SiteKind.Attention, OlalaLoraSites.Classify(OlalaLoraSites.AttnShiftV));
        Assert.Equal(OlalaLoraSites.SiteKind.Any, OlalaLoraSites.Classify(OlalaLoraSites.Router));
        Assert.Equal(OlalaLoraSites.SiteKind.Any, OlalaLoraSites.Classify("ffn_down_exps.12"));
        foreach (string bad in new[] { "ssm_mimo_x", "ssm_b_bias", "attn_q_norm", "attn_softmax_scaler", "geo_mixer_scale", "token_embd", "output", "exp_probs_b", "q_proj", "in_proj" })
            Assert.Equal(OlalaLoraSites.SiteKind.None, OlalaLoraSites.Classify(bad));
    }

    [Fact]
    public void Validate_AcceptsEveryRealSite_AndRefusesTheWholeAdapterWithNamedSites()
    {
        var cfg = Real7A1B();
        using var ok = Adapter(cfg, 4, (0, OlalaLoraSites.SsmIn), (4, OlalaLoraSites.AttnQ), (7, OlalaLoraSites.Router), (7, "ffn_up_exps.5"), (7, "ffn_down_exps.5"), (35, OlalaLoraSites.SharedDown));
        OlalaLoraSites.Validate(ok, "m", cfg);
        Assert.True(ok.IsCompatible(cfg));

        using var wrongKind = Adapter(cfg, 4, (0, OlalaLoraSites.SsmIn), (4, OlalaLoraSites.SsmIn));
        var ex = Assert.Throws<LoraNotSupportedException>(() => OlalaLoraSites.Validate(wrongKind, "m", cfg));
        Assert.Contains("layer 4", ex.Message, StringComparison.Ordinal);
        Assert.Contains("ssm_in", ex.Message, StringComparison.Ordinal);
        Assert.False(wrongKind.IsCompatible(cfg));

        var bad = new LoraAdapter("nl", 2, 2, ["x"]);
        nint b = LoraAdapter.AllocAligned(2L * 128), a = LoraAdapter.AllocAligned(2L * 64);
        bad.AddLayerWeights(0, "ssm_mimo_x", new LoraLayerWeights(a, b, 128, 64));
        using var __ = bad;
        Assert.Contains("ssm_mimo_x", Assert.Throws<LoraNotSupportedException>(() => OlalaLoraSites.Validate(bad, "m", cfg)).Message, StringComparison.Ordinal);

        using var badShape = new LoraAdapter("shape", 2, 2, ["x"]);
        nint b2 = LoraAdapter.AllocAligned(2L * 100), a2 = LoraAdapter.AllocAligned(2L * 6288);
        badShape.AddLayerWeights(0, OlalaLoraSites.SsmIn, new LoraLayerWeights(a2, b2, 100, 6288));
        Assert.Contains("100x6288", Assert.Throws<LoraNotSupportedException>(() => OlalaLoraSites.Validate(badShape, "m", cfg)).Message, StringComparison.Ordinal);
        Assert.False(badShape.IsCompatible(cfg));
    }

    [Fact]
    public void IsCompatible_ForOtherArchitectures_IsUntouchedByTheOlalaBranch()
    {
        // The Olala branch keys on ModelConfig.Olala: a dense config still validates q_proj the generic way.
        var dense = new ModelConfig
        {
            Architecture = Architecture.Llama, VocabSize = 100, HiddenSize = 64, IntermediateSize = 128, NumLayers = 2, NumAttentionHeads = 4, NumKvHeads = 4, HeadDim = 16, MaxSequenceLength = 128,
        };
        using var a = new LoraAdapter("d", 2, 2, ["q_proj"]);
        nint b = LoraAdapter.AllocAligned(2L * 64), aa = LoraAdapter.AllocAligned(2L * 64);
        a.AddLayerWeights(0, "q_proj", new LoraLayerWeights(aa, b, 64, 64));
        Assert.True(a.IsCompatible(dense));
    }

    [Theory]
    [InlineData("ssm_in", "ssm_in")]
    [InlineData("attn_q", "attn_q")]
    [InlineData("attn_gate", "attn_gate")]
    [InlineData("attn_output", "attn_output")]
    [InlineData("ffn_gate_inp", "ffn_gate_inp")]
    [InlineData("ffn_up_shexp", "ffn_up_shexp")]
    [InlineData("ffn_up_exps", null)]            // the fused expert tensor has no per-expert spelling
    [InlineData("ffn_up_exps.3", null)]
    [InlineData("ssm_alpha", null)]              // a Qwen3.5 GDN name, not an Olala site
    [InlineData("attn_k", null)]
    public void GgufAdapterSiteMapping_IsTheIdentityForDenseSites(string site, string? expected)
        => Assert.Equal(expected, DotLLM.Models.Architectures.GgufLoraAdapterLoader.MapSiteOlala(site));

    [Fact]
    public void LoraTmp_DefaultsToBf16_AndRejectsUnknownValues()
    {
        Assert.Equal(1, CudaOlalaTransformerModel.ParseLoraTmpEnv(null));
        Assert.Equal(1, CudaOlalaTransformerModel.ParseLoraTmpEnv(""));
        Assert.Equal(1, CudaOlalaTransformerModel.ParseLoraTmpEnv("BF16"));
        Assert.Equal(0, CudaOlalaTransformerModel.ParseLoraTmpEnv("f32"));
        Assert.Throws<ArgumentException>(() => CudaOlalaTransformerModel.ParseLoraTmpEnv("fp32"));
    }

    [Fact]
    public void Kernels_AndCommittedPtx_CarryTheLoraEntryPoints()
    {
        string root = FindRoot();
        string[] entries = ["olala_lora_b_reduce", "olala_lora_a_apply", "olala_lora_moe_b_reduce", "olala_lora_moe_up_apply", "olala_lora_moe_down_apply"];
        string cu = File.ReadAllText(Path.Combine(root, "native", "kernels", "olala.cu"));
        foreach (string ptxName in new[] { "olala.ptx", "olala_f32act.ptx" })
        {
            string ptx = File.ReadAllText(Path.Combine(root, "native", "ptx", ptxName));
            Assert.Contains(".version 8.7", ptx, StringComparison.Ordinal);
            foreach (string e in entries)
            {
                Assert.Contains($"extern \"C\" __global__ void __launch_bounds__(LORA_BLOCK) {e}(", cu, StringComparison.Ordinal);
                Assert.Contains($".visible .entry {e}(", ptx, StringComparison.Ordinal);
            }
            // olala_route takes the five router-LoRA arguments (a stale PTX would hand the launcher a shorter parameter list)
            int route = ptx.IndexOf(".visible .entry olala_route(", StringComparison.Ordinal);
            Assert.True(route >= 0);
            string head = ptx[route..ptx.IndexOf(')', route)];
            Assert.Contains("olala_route_param_13", head, StringComparison.Ordinal);
            Assert.DoesNotContain("olala_route_param_14", head, StringComparison.Ordinal);
        }
    }

    private static string FindRoot()
    {
        // Walk up from the test binary, not [CallerFilePath]: CI's deterministic build rewrites source paths to "/_/".
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
            if (File.Exists(Path.Combine(dir.FullName, "native", "kernels", "olala.cu"))) return dir.FullName;
        throw new FileNotFoundException("native/kernels/olala.cu");
    }
}
