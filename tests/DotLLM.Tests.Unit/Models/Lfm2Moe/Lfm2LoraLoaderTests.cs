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
/// <c>feed_forward.{w1,w2,w3}</c>; LFM2 writes <c>self_attn.out_proj</c> for the attention output. Every module carries DISTINCT factor values and the test asserts which runtime site received
/// which module's factors, so a swapped mapping (w1 / w3, q / k, conv in / out) of equal-shaped sites cannot pass.
/// </summary>
public sealed unsafe class Lfm2LoraLoaderTests : IDisposable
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

    /// <summary>Deterministic, module-unique factor values (so two sites never share a number).</summary>
    private static float[] Values(string key, int n, int salt)
    {
        int seed = 17;
        foreach (char c in key) seed = seed * 31 + c;
        return Enumerable.Range(0, n).Select(i => (seed % 1009 + salt) * 0.001f + i * 1e-3f).ToArray();
    }

    private string Peft(params (string Module, int In, int Out)[] sites)
    {
        string dir = Path.Combine(_dir, "a-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new { r = R, lora_alpha = 6f, target_modules = sites.Select(s => s.Module.Split('.')[^1]).Distinct().ToArray(), task_type = "CAUSAL_LM", use_rslora = false, use_dora = false }));
        var b = new SafetensorsFixtureBuilder();
        foreach (var (module, inDim, outDim) in sites)
        {
            b.AddFloat32($"base_model.model.model.layers.{module}.lora_A.weight", [R, inDim], Values(module, R * inDim, 1));
            b.AddFloat32($"base_model.model.model.layers.{module}.lora_B.weight", [outDim, R], Values(module, outDim * R, 2));
        }
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    /// <summary>The runtime site (layer, proj) holds exactly <paramref name="module"/>'s factors: dotLLM B = PEFT lora_A (salt 1), dotLLM A = PEFT lora_B (salt 2).</summary>
    private static void AssertSiteHolds(LoraAdapter a, int layer, string proj, string module, int inDim, int outDim)
    {
        var w = a.GetLayerWeights(layer, proj);
        Assert.True(w.HasValue, $"{module} did not land on ({layer}, {proj})");
        Assert.Equal((inDim, outDim), (w!.Value.InputDim, w.Value.OutputDim));
        Assert.Equal(Values(module, R * inDim, 1), new ReadOnlySpan<float>((void*)w.Value.BHandle, R * inDim).ToArray());
        Assert.Equal(Values(module, outDim * R, 2), new ReadOnlySpan<float>((void*)w.Value.AHandle, outDim * R).ToArray());
    }

    [Fact]
    public void Lfm3PeftNamesMapToTheRuntimeSites_WithTheirOwnFactors_AndTheGateIsNotTheFfnGate()
    {
        (string Module, int Layer, string Proj, int In, int Out)[] map =
        [
            ("0.conv.in_proj", 0, "in_proj", H, 3 * H), ("0.conv.out_proj", 0, "out_proj", H, H),
            ("0.feed_forward.w1", 0, "gate_proj", H, F), ("0.feed_forward.w3", 0, "up_proj", H, F), ("0.feed_forward.w2", 0, "down_proj", F, H),
            ("1.self_attn.q_proj", 1, "q_proj", H, Heads * HeadDim), ("1.self_attn.k_proj", 1, "k_proj", H, KvHeads * HeadDim), ("1.self_attn.v_proj", 1, "v_proj", H, KvHeads * HeadDim),
            ("1.self_attn.o_proj", 1, "o_proj", Heads * HeadDim, H), ("1.self_attn.gate_proj", 1, "attn_gate", H, Heads),
        ];
        string dir = Peft(map.Select(m => (m.Module, m.In, m.Out)).ToArray());
        using var a = PeftAdapterLoader.LoadFromDirectory("lfm3", dir, Config(Architecture.Lfm3));
        foreach (var m in map) AssertSiteHolds(a, m.Layer, m.Proj, m.Module, m.In, m.Out);
        Assert.Null(a.GetLayerWeights(1, "gate_proj"));   // the attention gate must not be filed as the FFN gate
        Assert.Equal(map.Length, a.EnumerateWeights()!.Count);
    }

    [Fact]
    public void Lfm2AttentionOutProjMapsToOProj_WithItsFactors_AndWrongShapesAreRejectedAtLoad()
    {
        using var a = PeftAdapterLoader.LoadFromDirectory("lfm2", Peft(("1.self_attn.out_proj", Heads * HeadDim, H), ("0.conv.out_proj", H, H)), Config(Architecture.Lfm2Moe));
        AssertSiteHolds(a, 1, "o_proj", "1.self_attn.out_proj", Heads * HeadDim, H);
        AssertSiteHolds(a, 0, "out_proj", "0.conv.out_proj", H, H);   // the conv out_proj and the attention out_proj stay distinct
        Assert.Null(a.GetLayerWeights(1, "out_proj"));
        Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("bad", Peft(("0.conv.in_proj", H, H)), Config(Architecture.Lfm2Moe)));
        Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("bad", Peft(("1.self_attn.gate_proj", H, Heads)), Config(Architecture.Lfm2Moe)));
    }

    [Fact]
    public void Lfm2MoePeftRouterAndExpertNamesMapWithTheirOwnFactors()
    {
        // Names from the safetensors index of LiquidAI/LFM2.5-24B-A2B: feed_forward.gate (router), feed_forward.experts.E.w1/w2/w3 (w1 = gate, w3 = up, w2 = down).
        (string Module, int Layer, string Proj, int In, int Out)[] map =
        [
            ("2.feed_forward.gate", 2, "mlp.gate", H, 2),
            ("2.feed_forward.experts.1.w1", 2, "mlp.experts.1.gate_proj", H, F), ("2.feed_forward.experts.1.w3", 2, "mlp.experts.1.up_proj", H, F), ("2.feed_forward.experts.1.w2", 2, "mlp.experts.1.down_proj", F, H),
            ("2.feed_forward.experts.0.w1", 2, "mlp.experts.0.gate_proj", H, F),
        ];
        using var a = PeftAdapterLoader.LoadFromDirectory("moe", Peft(map.Select(m => (m.Module, m.In, m.Out)).ToArray()), Config(Architecture.Lfm2Moe));
        foreach (var m in map) AssertSiteHolds(a, m.Layer, m.Proj, m.Module, m.In, m.Out);
        Assert.Equal(map.Length, a.EnumerateWeights()!.Count);
        // The router of a dense (non-MoE) layer shape-checks against the config only; the model's admission refuses the layer kind.
        Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("bad", Peft(("2.feed_forward.gate", H, 3)), Config(Architecture.Lfm2Moe)));   // 2 experts, not 3
    }

    private string Gguf(string architecture, params (string Tensor, int In, int Out)[] sites)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", architecture); w.AddString("general.type", "adapter"); w.AddString("adapter.type", "lora"); w.AddFloat32("adapter.lora.alpha", 6f);
        foreach (var (t, i, o) in sites)
        {
            w.AddTensor($"{t}.lora_a", [i, R], 0, F32(Values(t, i * R, 1)));
            w.AddTensor($"{t}.lora_b", [R, o], 0, F32(Values(t, R * o, 2)));
        }
        string path = Path.Combine(_dir, $"{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, w.Build());
        return path;
    }

    private static byte[] F32(float[] v) { var b = new byte[v.Length * 4]; Buffer.BlockCopy(v, 0, b, 0, b.Length); return b; }

    [Fact]
    public void GgufNamesMapToTheRuntimeSites_WithTheirOwnFactors_KeyedOnTheAdaptersArchitecture_NotOnAConfig()
    {
        (string Tensor, int Layer, string Proj, int In, int Out)[] map =
        [
            ("blk.0.shortconv.in_proj.weight", 0, "in_proj", H, 3 * H), ("blk.0.shortconv.out_proj.weight", 0, "out_proj", H, H),
            ("blk.1.attn_q.weight", 1, "q_proj", H, Heads * HeadDim), ("blk.1.attn_k.weight", 1, "k_proj", H, KvHeads * HeadDim), ("blk.1.attn_v.weight", 1, "v_proj", H, KvHeads * HeadDim),
            ("blk.1.attn_output.weight", 1, "o_proj", Heads * HeadDim, H), ("blk.1.attn_gate.weight", 1, "attn_gate", H, Heads),
            ("blk.2.ffn_gate_inp.weight", 2, "mlp.gate", H, 2), ("blk.0.ffn_gate.weight", 0, "gate_proj", H, F), ("blk.0.ffn_up.weight", 0, "up_proj", H, F), ("blk.0.ffn_down.weight", 0, "down_proj", F, H),
        ];
        string path = Gguf("lfm3", map.Select(m => (m.Tensor, m.In, m.Out)).ToArray());
        // The server loads adapters with a null base config: the file's own general.architecture decides what attn_gate means.
        using var lfm3 = GgufLoraAdapterLoader.Load("g", path, null, narrowF32ToF16: false);
        foreach (var m in map)
        {
            var w = lfm3.GetLayerWeights(m.Layer, m.Proj);
            Assert.True(w.HasValue, $"{m.Tensor} did not land on ({m.Layer}, {m.Proj})");
            Assert.Equal(Values(m.Tensor, R * m.In, 1), new ReadOnlySpan<float>((void*)w!.Value.BHandle, R * m.In).ToArray());
            Assert.Equal(Values(m.Tensor, m.Out * R, 2), new ReadOnlySpan<float>((void*)w.Value.AHandle, m.Out * R).ToArray());
        }
        Assert.Null(lfm3.GetLayerWeights(1, "in_proj_z"));   // not the Qwen3.5 GDN gate
        // A Qwen3.5-family adapter keeps the old meaning of attn_gate (the GDN z projection).
        using var qwen = GgufLoraAdapterLoader.Load("g", Gguf("qwen35", ("blk.1.attn_gate.weight", H, Heads)), null, narrowF32ToF16: false);
        Assert.NotNull(qwen.GetLayerWeights(1, "in_proj_z")); Assert.Null(qwen.GetLayerWeights(1, "attn_gate"));
    }
}
