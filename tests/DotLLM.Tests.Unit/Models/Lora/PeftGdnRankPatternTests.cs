using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// A Gated-DeltaNet site whose rank_pattern / alpha_pattern override differs from the global rank (#2172, with the HF-grouped to GGUF-tiled value-head permutation of #2143).
/// The permutation walks the factor buffers with the site's rank as the row stride, so a stride taken from the adapter-level rank corrupts a site of another rank.
/// Oracle: the same GDN factors loaded as a UNIFORM adapter (global r = 5, lora_alpha = 10, no patterns, so the stride and scale are the global ones and the permutation is the
/// already-verified one) must give the same dense delta as the patterned adapter whose global r is 3 and which carries a lower-rank shared-expert site next to them.
/// </summary>
public sealed unsafe class PeftGdnRankPatternTests : IDisposable
{
    private const int Hidden = 20, NK = 2, NV = 6, DState = 4, SiteRank = 5, GlobalRank = 3, SharedRank = 7, VDim = NV * DState, Qkv = (2 * NK + NV) * DState, SharedInter = 12;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-peft-gdnrp-{Guid.NewGuid():N}");

    public PeftGdnRankPatternTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { } }

    private static ModelConfig Config() => new()
    {
        Architecture = Architecture.Qwen3MoeHybrid, VocabSize = 16, HiddenSize = Hidden, IntermediateSize = 0, NumLayers = 2, NumAttentionHeads = 2, NumKvHeads = 1, HeadDim = 8, MaxSequenceLength = 16,
        RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: 4, Type: RoPEType.NeoX),
        HybridLayout = new HybridLayerLayout { LayerKind = [HybridLayerKind.GatedDeltaNet, HybridLayerKind.Attention], HeadCountKv = [0, 1], FeedForwardLength = [0, 0] },
        GdnConfig = new GatedDeltaNetConfig(FullAttnInterval: 2, NVHead: NV, NKHead: NK, DState: DState, DInner: VDim, DConv: 4),
        Moe = new MoeConfig { NumExperts = 4, NumExpertsPerTok = 2, MoeIntermediateSize = 24, SharedExpertIntermediateSize = SharedInter, HasSharedExpertGate = true },
    };

    private static readonly (string Hf, string Site, int In, int Out)[] Gdn =
    [
        ("linear_attn.in_proj_qkv", "in_proj_qkv", Hidden, Qkv), ("linear_attn.in_proj_z", "in_proj_z", Hidden, VDim),
        ("linear_attn.in_proj_a", "in_proj_a", Hidden, NV), ("linear_attn.in_proj_b", "in_proj_b", Hidden, NV), ("linear_attn.out_proj", "out_proj", VDim, Hidden),
    ];

    private static float[] Fill(int seed, int n) { var r = new System.Random(seed); return Enumerable.Range(0, n).Select(_ => ((float)r.NextDouble() * 2f - 1f) * 0.3f).ToArray(); }

    private string Write(int globalRank, double alpha, object? rankPattern, object? alphaPattern, bool withSharedUp)
    {
        string dir = Path.Combine(_scratch, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new Dictionary<string, object?>
        {
            ["r"] = globalRank, ["lora_alpha"] = alpha, ["target_modules"] = new[] { "q_proj" }, ["task_type"] = "CAUSAL_LM", ["use_rslora"] = false, ["use_dora"] = false,
            ["rank_pattern"] = rankPattern ?? new Dictionary<string, int>(), ["alpha_pattern"] = alphaPattern ?? new Dictionary<string, double>(),
        }));
        var b = new SafetensorsFixtureBuilder();
        const string P = "base_model.model.model.language_model.layers.0.";
        int seed = 5;
        foreach (var (hf, _, inDim, outDim) in Gdn)
        {
            seed++;
            b.AddFloat32($"{P}{hf}.lora_A.weight", [SiteRank, inDim], Fill(seed, SiteRank * inDim));
            b.AddFloat32($"{P}{hf}.lora_B.weight", [outDim, SiteRank], Fill(seed + 100, outDim * SiteRank));
        }
        if (withSharedUp)
        {
            b.AddFloat32($"{P}mlp.shared_expert.up_proj.lora_A.weight", [SharedRank, Hidden], Fill(77, SharedRank * Hidden));
            b.AddFloat32($"{P}mlp.shared_expert.up_proj.lora_B.weight", [SharedInter, SharedRank], Fill(78, SharedInter * SharedRank));
        }
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static float[] Delta(ILoraAdapter a, LoraLayerWeights w)
    {
        int r = a.RankFor(in w); float s = a.ScaleFor(in w);
        float* A = (float*)w.AHandle, B = (float*)w.BHandle;
        var d = new float[w.OutputDim * w.InputDim];
        for (int o = 0; o < w.OutputDim; o++)
            for (int i = 0; i < w.InputDim; i++)
            {
                double acc = 0;
                for (int k = 0; k < r; k++) acc += (double)A[o * r + k] * B[k * w.InputDim + i];
                d[o * w.InputDim + i] = (float)(s * acc);
            }
        return d;
    }

    [Fact]
    public void GdnSite_WithARankPatternOverride_EqualsTheUniformAdapterOfThatRank()
    {
        var cfg = Config();
        // Patterned: global r = 3 / alpha 6, but every linear_attn module is rank 5 / alpha 10 (scale 2); the shared-expert up_proj is rank 7 with the global alpha 6.
        using var patterned = PeftAdapterLoader.LoadFromDirectory("p", Write(GlobalRank, 6, new Dictionary<string, int> { ["linear_attn.*"] = SiteRank, ["shared_expert.up_proj"] = SharedRank }, new Dictionary<string, double> { ["linear_attn.*"] = 10 }, withSharedUp: true), cfg);
        // Reference: the same GDN tensors under a plain global r = 5 / alpha 10.
        using var uniform = PeftAdapterLoader.LoadFromDirectory("u", Write(SiteRank, 10, null, null, withSharedUp: false), cfg);
        // The adapter-level rank is the shared expert's 7, ABOVE the GDN sites' 5: a stride taken from the adapter-level rank would corrupt the GDN sites.
        Assert.Equal(SharedRank, patterned.Rank);
        var up = patterned.GetLayerWeights(0, "mlp.shared_expert.up_proj")!.Value;
        Assert.Equal(SharedRank, ((ILoraAdapter)patterned).RankFor(in up));
        foreach (var (_, site, _, _) in Gdn)
        {
            var p = patterned.GetLayerWeights(0, site)!.Value; var u = uniform.GetLayerWeights(0, site)!.Value;
            Assert.Equal(SiteRank, ((ILoraAdapter)patterned).RankFor(in p));
            float[] dp = Delta(patterned, p), du = Delta(uniform, u);
            float worst = 0; for (int i = 0; i < dp.Length; i++) worst = MathF.Max(worst, MathF.Abs(dp[i] - du[i]));
            Assert.True(worst < 1e-6f, $"{site}: patterned GDN site differs from the uniform-rank adapter by {worst:E2}");
        }
    }
}
