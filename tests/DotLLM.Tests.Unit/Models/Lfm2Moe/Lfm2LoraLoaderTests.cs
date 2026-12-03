using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lfm2Moe;

/// <summary>
/// PEFT and llama.cpp-GGUF name mapping for the Liquid models (#2167). The HF module names are the ones in the safetensors tensor index of <c>LiquidAI/LFM3-1.7B</c>
/// (read from the file header on the Hub, 2026-12-03): <c>model.layers.N.conv.{in_proj,out_proj}</c>, <c>self_attn.{q,k,v,o}_proj</c>, <c>self_attn.gate_proj</c> (the per-head gate, 2048 -> 16),
/// <c>feed_forward.{w1,w2,w3}</c>; LFM2 writes <c>self_attn.out_proj</c> for the attention output.
/// </summary>
public sealed class Lfm2LoraLoaderTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-lfm-loader-" + Guid.NewGuid().ToString("N"));
    public Lfm2LoraLoaderTests() => Directory.CreateDirectory(_dir);
    public void Dispose() { try { Directory.Delete(_dir, true); } catch { } }

    private const int H = 32, F = 64, Heads = 4, HeadDim = 8, KvHeads = 2, R = 3;

    private static ModelConfig Config(Architecture arch) => new()
    {
        Architecture = arch, HiddenSize = H, VocabSize = 48, IntermediateSize = F, NumLayers = 3, NumAttentionHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim,
        MaxSequenceLength = 32, ShortConvCacheLength = 3,
        HybridLayout = new() { LayerKind = [HybridLayerKind.ShortConv, HybridLayerKind.Attention, HybridLayerKind.ShortConv], HeadCountKv = [0, KvHeads, 0], FeedForwardLength = [F, F, F] },
        Moe = arch == Architecture.Lfm2Moe ? new() { NumExperts = 2, NumExpertsPerTok = 2, MoeIntermediateSize = F, MlpOnlyLayers = [0], SigmoidGating = true } : null,
    };

    private string Peft(params (string Module, int In, int Out)[] sites)
    {
        string dir = Path.Combine(_dir, "a-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new { r = R, lora_alpha = 6f, target_modules = sites.Select(s => s.Module.Split('.')[^1]).Distinct().ToArray(), task_type = "CAUSAL_LM", use_rslora = false, use_dora = false }));
        var b = new SafetensorsFixtureBuilder();
        var rng = new Random(7);
        float[] V(int n) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() - .5) * .1f).ToArray();
        foreach (var (module, inDim, outDim) in sites)
        {
            b.AddFloat32($"base_model.model.model.layers.{module}.lora_A.weight", [R, inDim], V(R * inDim));
            b.AddFloat32($"base_model.model.model.layers.{module}.lora_B.weight", [outDim, R], V(outDim * R));
        }
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    [Fact]
    public void Lfm3PeftNamesMapToTheRuntimeSites_AndTheGateIsNotTheFfnGate()
    {
        string dir = Peft(
            ("0.conv.in_proj", H, 3 * H), ("0.conv.out_proj", H, H),
            ("0.feed_forward.w1", H, F), ("0.feed_forward.w3", H, F), ("0.feed_forward.w2", F, H),
            ("1.self_attn.q_proj", H, Heads * HeadDim), ("1.self_attn.k_proj", H, KvHeads * HeadDim), ("1.self_attn.v_proj", H, KvHeads * HeadDim),
            ("1.self_attn.o_proj", Heads * HeadDim, H), ("1.self_attn.gate_proj", H, Heads));
        using var a = PeftAdapterLoader.LoadFromDirectory("lfm3", dir, Config(Architecture.Lfm3));
        foreach (var (layer, proj) in new[] { (0, "in_proj"), (0, "out_proj"), (0, "gate_proj"), (0, "up_proj"), (0, "down_proj"), (1, "q_proj"), (1, "k_proj"), (1, "v_proj"), (1, "o_proj"), (1, "attn_gate") })
            Assert.NotNull(a.GetLayerWeights(layer, proj));
        Assert.Null(a.GetLayerWeights(1, "gate_proj"));   // the attention gate must not be filed as the FFN gate
        var g = a.GetLayerWeights(1, "attn_gate")!.Value;
        Assert.Equal((H, Heads), (g.InputDim, g.OutputDim));
        Assert.Equal(10, a.EnumerateWeights()!.Count);
    }

    [Fact]
    public void Lfm2AttentionOutProjMapsToOProj_AndWrongShapesAreRejectedAtLoad()
    {
        using var a = PeftAdapterLoader.LoadFromDirectory("lfm2", Peft(("1.self_attn.out_proj", Heads * HeadDim, H)), Config(Architecture.Lfm2Moe));
        Assert.NotNull(a.GetLayerWeights(1, "o_proj"));
        Assert.Null(a.GetLayerWeights(1, "out_proj"));   // not the conv out_proj
        // A conv in_proj with the wrong width is incompatible with the base config.
        Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("bad", Peft(("0.conv.in_proj", H, H)), Config(Architecture.Lfm2Moe)));
        // attn_gate exists on LFM3 only.
        Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("bad", Peft(("1.self_attn.gate_proj", H, Heads)), Config(Architecture.Lfm2Moe)));
    }

    private string Gguf(params (string Tensor, int In, int Out)[] sites)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", "lfm3"); w.AddString("general.type", "adapter"); w.AddString("adapter.type", "lora"); w.AddFloat32("adapter.lora.alpha", 6f);
        foreach (var (t, i, o) in sites)
        {
            w.AddTensor($"{t}.lora_a", [i, R], 0, new byte[i * R * 4]);
            w.AddTensor($"{t}.lora_b", [R, o], 0, new byte[R * o * 4]);
        }
        string path = Path.Combine(_dir, $"{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, w.Build());
        return path;
    }

    [Fact]
    public void GgufNamesMapToTheRuntimeSites_AttnGateOnlyOnLfm3()
    {
        string path = Gguf(("blk.0.shortconv.in_proj.weight", H, 3 * H), ("blk.0.shortconv.out_proj.weight", H, H), ("blk.1.attn_output.weight", H, H), ("blk.1.attn_gate.weight", H, Heads), ("blk.0.ffn_down.weight", F, H));
        using var lfm3 = GgufLoraAdapterLoader.Load("g", path, Config(Architecture.Lfm3), narrowF32ToF16: false);
        Assert.NotNull(lfm3.GetLayerWeights(0, "in_proj")); Assert.NotNull(lfm3.GetLayerWeights(0, "out_proj"));
        Assert.NotNull(lfm3.GetLayerWeights(1, "o_proj")); Assert.NotNull(lfm3.GetLayerWeights(0, "down_proj"));
        Assert.NotNull(lfm3.GetLayerWeights(1, "attn_gate"));
        Assert.Null(lfm3.GetLayerWeights(1, "in_proj_z"));   // not the Qwen3.5 GDN gate
        // Without the LFM3 config the same tensor keeps its Qwen3.5 meaning (in_proj_z): the mapping is architecture-aware.
        using var other = GgufLoraAdapterLoader.Load("g", path, null, narrowF32ToF16: false);
        Assert.NotNull(other.GetLayerWeights(1, "in_proj_z")); Assert.Null(other.GetLayerWeights(1, "attn_gate"));
    }
}
