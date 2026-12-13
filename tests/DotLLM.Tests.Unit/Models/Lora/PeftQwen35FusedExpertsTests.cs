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
/// Qwen3.5 / 3.6 MoE fused-expert <c>target_parameters</c> adapters (#2143): the ParamWrapper pair of <c>model.language_model.layers.N.mlp.experts[.base_layer]</c> factorises into
/// per-expert <c>mlp.experts.{e}.{gate,up,down}_proj</c> entries, and which fused parameter a pair is comes from the base config (gate_up_proj = hidden -> 2*I, down_proj = I -> hidden) or the
/// declared target_parameters, NOT from the in &gt; out heuristic. The fixture has hidden 6 &lt; 2 * moe_intermediate 8, where that heuristic reads gate_up_proj (in 6, out 8) as down_proj.
/// </summary>
public sealed unsafe class PeftQwen35FusedExpertsTests : IDisposable
{
    private const int Rank = 2, Experts = 3, Hidden = 6, Inter = 4, RTimesE = Rank * Experts;
    private const string Prefix = "base_model.model.model.language_model.layers.0.mlp.experts";
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-peft-q35fx-{Guid.NewGuid():N}");

    public PeftQwen35FusedExpertsTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { } }

    private static ModelConfig Config(int hidden = Hidden, int inter = Inter) => new()
    {
        Architecture = Architecture.Qwen3MoeHybrid,
        VocabSize = 16,
        HiddenSize = hidden,
        IntermediateSize = 0,
        NumLayers = 1,
        NumAttentionHeads = 2,
        NumKvHeads = 1,
        HeadDim = 4,
        MaxSequenceLength = 16,
        RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: 4, Type: RoPEType.NeoX),
        Moe = new MoeConfig { NumExperts = Experts, NumExpertsPerTok = 1, MoeIntermediateSize = inter },
    };

    private static float[] Ramp(float start, int n) { var v = new float[n]; for (int i = 0; i < n; i++) v[i] = start + i; return v; }

    /// <summary>Writes a fused adapter; the two pairs sit at the nesting levels given by <paramref name="gateUpInner"/>. <paramref name="declared"/> is the target_parameters list (null = none).</summary>
    private string Build(bool gateUpInner, string[]? declared, bool gateUpOnly = false)
    {
        string dir = Path.Combine(_scratch, $"ad-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        var cfg = new Dictionary<string, object?> { ["r"] = Rank, ["lora_alpha"] = 4.0, ["target_modules"] = ".*self_attn.q_proj", ["use_rslora"] = false, ["use_dora"] = false };
        if (declared is not null) cfg["target_parameters"] = declared;
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(cfg));
        string gu = gateUpInner ? $"{Prefix}.base_layer" : Prefix, dn = gateUpInner ? Prefix : $"{Prefix}.base_layer";
        var b = new SafetensorsFixtureBuilder()
            .AddFloat32($"{gu}.lora_A.weight", [RTimesE, Hidden], Ramp(100f, RTimesE * Hidden))
            .AddFloat32($"{gu}.lora_B.weight", [2 * Inter, RTimesE], Ramp(200f, 2 * Inter * RTimesE));
        if (!gateUpOnly)
            b.AddFloat32($"{dn}.lora_A.weight", [RTimesE, Inter], Ramp(300f, RTimesE * Inter))
             .AddFloat32($"{dn}.lora_B.weight", [Hidden, RTimesE], Ramp(400f, Hidden * RTimesE));
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static string[] Both() =>
        ["model.language_model.layers.0.mlp.experts.gate_up_proj", "model.language_model.layers.0.mlp.experts.down_proj"];

    private static void AssertFactorised(LoraAdapter a)
    {
        for (int e = 0; e < Experts; e++)
        {
            var g = a.GetLayerWeights(0, $"mlp.experts.{e}.gate_proj")!.Value;
            var u = a.GetLayerWeights(0, $"mlp.experts.{e}.up_proj")!.Value;
            var d = a.GetLayerWeights(0, $"mlp.experts.{e}.down_proj")!.Value;
            Assert.Equal((Hidden, Inter), (g.InputDim, g.OutputDim));
            Assert.Equal((Hidden, Inter), (u.InputDim, u.OutputDim));
            Assert.Equal((Inter, Hidden), (d.InputDim, d.OutputDim));
            for (int k = 0; k < Rank; k++)
            {
                for (int i = 0; i < Hidden; i++)   // dotLLM B [rank, in] = stacked A rows [e*r + k]
                    Assert.Equal(100f + (e * Rank + k) * Hidden + i, ((float*)g.BHandle)[k * Hidden + i]);
                for (int o = 0; o < Inter; o++)    // dotLLM A [out, rank]: expert-minor columns k*E + e; gate = rows [0, I), up = rows [I, 2I)
                {
                    Assert.Equal(200f + o * RTimesE + k * Experts + e, ((float*)g.AHandle)[o * Rank + k]);
                    Assert.Equal(200f + (Inter + o) * RTimesE + k * Experts + e, ((float*)u.AHandle)[o * Rank + k]);
                }
                for (int i = 0; i < Inter; i++)
                    Assert.Equal(300f + (e * Rank + k) * Inter + i, ((float*)d.BHandle)[k * Inter + i]);
                for (int o = 0; o < Hidden; o++)
                    Assert.Equal(400f + o * RTimesE + k * Experts + e, ((float*)d.AHandle)[o * Rank + k]);
            }
        }
        Assert.Equal(3 * Experts, a.EnumerateWeights()!.Count());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WithBaseConfig_ClassifiedByConfigDims_NotByNestingOrHeuristic(bool gateUpInner)
    {
        // hidden 6 < 2 * inter 8: the in > out heuristic would call gate_up_proj (6 -> 8) a down_proj.
        using var a = PeftAdapterLoader.LoadFromDirectory("t", Build(gateUpInner, Both()), Config());
        AssertFactorised(a);
        Assert.True(a.IsCompatible(Config()));
    }

    [Fact]
    public void WithBaseConfig_NeedsNoTargetParametersList()
    {
        using var a = PeftAdapterLoader.LoadFromDirectory("t", Build(gateUpInner: true, declared: null), Config());
        AssertFactorised(a);
    }

    [Fact]
    public void WithoutConfig_ASingleDeclaredParameterIsExplicit()
    {
        // gate_up_proj only, declared by name: in 6 < out 8 would read as down_proj by shape, the declaration decides.
        string[] declared = ["model.language_model.layers.0.mlp.experts.gate_up_proj"];
        using var a = PeftAdapterLoader.LoadFromDirectory("t", Build(gateUpInner: false, declared, gateUpOnly: true), baseConfig: null);
        for (int e = 0; e < Experts; e++)
        {
            Assert.NotNull(a.GetLayerWeights(0, $"mlp.experts.{e}.gate_proj"));
            Assert.NotNull(a.GetLayerWeights(0, $"mlp.experts.{e}.up_proj"));
            Assert.Null(a.GetLayerWeights(0, $"mlp.experts.{e}.down_proj"));
        }
    }

    /// <summary>peft saves target_parameters as typed and matches by exact name or dotted suffix (tuners_utils.py): the short names its docs use must load.</summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void ShortTargetParameters_AsPeftDocumentsThem_Load(bool withConfig, bool gateUpInner)
    {
        string[] declared = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"];
        using var a = PeftAdapterLoader.LoadFromDirectory("t", Build(gateUpInner, declared), withConfig ? Config() : null);
        // Without a config the two pairs of the module identify each other (gate_up.in == down.out, gate_up.out == 2 * down.in), even where hidden 6 < 2 * inter 8 defeats in > out.
        AssertFactorised(a);
    }

    [Fact]
    public void TargetParameters_ThatSelectOnlyTheOtherParameter_AreRefused()
    {
        // A pair that the config says is gate_up_proj, while the adapter declares only down_proj for this layer: peft would not have produced it.
        string[] declared = ["mlp.experts.down_proj"];
        var e = Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("t", Build(gateUpInner: true, declared, gateUpOnly: true), Config()));
        Assert.Contains("selects no", e.Message, StringComparison.Ordinal);
        // the entry of another layer's module does not select this layer
        Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("t",
            Build(gateUpInner: true, ["model.language_model.layers.7.mlp.experts.gate_up_proj", "model.language_model.layers.7.mlp.experts.down_proj"]), Config()));
    }

    [Fact]
    public void BaseConfigThatMatchesNeitherParameter_IsRefused()
    {
        var e = Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("t", Build(true, Both()), Config(hidden: 7)));
        Assert.Contains("neither", e.Message, StringComparison.Ordinal);
    }
}
