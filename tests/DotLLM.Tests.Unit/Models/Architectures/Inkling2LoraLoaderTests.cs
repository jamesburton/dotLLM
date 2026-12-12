using System.Text;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Name mapping of the PEFT and GGUF adapter loaders for Inkling 2 (#2143): the HF module names (<c>wq_du</c>, <c>wk_dv</c>, ...) and llama.cpp tensor names map to the runtime site names of
/// <see cref="Inkling2Lora"/>, every loaded adapter passes the model's admission, and GGUF <c>attn_gate</c> (the Inkling attention output gate) does not collide with the Qwen3.5 GDN <c>in_proj_z</c>.
/// </summary>
public sealed class Inkling2LoraLoaderTests : IDisposable
{
    private readonly List<string> _paths = [];
    public void Dispose() { foreach (string p in _paths) { try { if (Directory.Exists(p)) Directory.Delete(p, true); else File.Delete(p); } catch (IOException) { } } }

    private string Temp(string suffix)
    {
        string p = Path.Combine(Path.GetTempPath(), $"dotllm-ink2ldr-{Environment.ProcessId}-{Guid.NewGuid():N}{suffix}");
        _paths.Add(p);
        return p;
    }

    private static float[] Data(string name, int n)
    {
        var rng = new Random((int)Inkling2LoraFixture.StableSeed(3, name));
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = ((float)rng.NextDouble() - 0.5f) * 0.2f;
        return a;
    }

    private string WritePeft(IEnumerable<(string Name, int Out, int In)> mods, int rank)
    {
        string dir = Temp("");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), $"{{\"r\":{rank},\"lora_alpha\":{rank + 2},\"peft_type\":\"LORA\",\"target_modules\":[\"x\"]}}");
        var header = new Dictionary<string, object>();
        var blobs = new List<byte[]>();
        long at = 0;
        foreach (var (name, o, i) in mods)
        {
            foreach (var (which, shape) in new[] { ("A", new[] { rank, i }), ("B", new[] { o, rank }) })
            {
                string key = $"{name}.lora_{which}.weight";
                byte[] bytes = new byte[shape[0] * shape[1] * 4];
                Buffer.BlockCopy(Data(key, shape[0] * shape[1]), 0, bytes, 0, bytes.Length);
                header[key] = new { dtype = "F32", shape, data_offsets = new[] { at, at + bytes.Length } };
                blobs.Add(bytes); at += bytes.Length;
            }
        }
        byte[] json = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(header));
        using var fs = File.Create(Path.Combine(dir, "adapter_model.safetensors"));
        fs.Write(BitConverter.GetBytes((long)json.Length));
        fs.Write(json);
        foreach (var b in blobs) fs.Write(b);
        return dir;
    }

    [Fact]
    public void Peft_HfModuleNames_MapToRuntimeSites_AndAdmit()
    {
        const int H = Inkling2LoraFixture.Hidden;
        string p = "base_model.model.model.llm.layers.";
        var mods = new (string, int, int)[]
        {
            (p + "3.attn.wq_du", Inkling2LoraFixture.QW, H), (p + "3.attn.wk_dv", Inkling2LoraFixture.KvW, H), (p + "3.attn.wv_dv", Inkling2LoraFixture.KvW, H),
            (p + "3.attn.wo_ud", H, Inkling2LoraFixture.QW), (p + "3.attn.wr_du", Inkling2LoraFixture.RelLen * Inkling2LoraFixture.NumHeads, H),
            (p + "3.attn.gate_attn", Inkling2LoraFixture.QW, H), (p + "3.attn.attn_sink_proj", Inkling2LoraFixture.NumHeads, H),
            (p + "3.attn.k_sconv.weight_proj", Inkling2LoraFixture.Taps, H), (p + "3.attn.v_sconv.weight_proj", Inkling2LoraFixture.Taps, H),
            (p + "3.mlp.gate", Inkling2LoraFixture.Experts, H),
            (p + "3.mlp.experts.2.gate_proj", Inkling2LoraFixture.ExpertFf, H), (p + "3.mlp.experts.2.up_proj", Inkling2LoraFixture.ExpertFf, H), (p + "3.mlp.experts.2.down_proj", H, Inkling2LoraFixture.ExpertFf),
            (p + "3.controllers.attn.down_weight", Inkling2LoraFixture.GateRank, 2 * H), (p + "3.controllers.mlp.gain_weight", H, Inkling2LoraFixture.GateRank),
            (p + "3.controllers.k.forget_weight", H, Inkling2LoraFixture.GateRank),
        };
        using var ad = PeftAdapterLoader.LoadFromDirectory("ink", WritePeft(mods, 4));
        var sites = ad.EnumerateWeights()!.Select(e => (e.Layer, e.Proj)).OrderBy(x => x.Proj, StringComparer.Ordinal).ToArray();
        string[] expected = ["q_proj", "k_proj", "v_proj", "o_proj", "rel_proj", "gate_attn", "attn_sink_proj", "k_conv_proj", "v_conv_proj", "mlp.gate",
            "mlp.experts.2.gate_proj", "mlp.experts.2.up_proj", "mlp.experts.2.down_proj", "controllers.attn.down_weight", "controllers.mlp.gain_weight", "controllers.k.forget_weight"];
        Assert.Equal(expected.OrderBy(x => x, StringComparer.Ordinal).ToArray(), sites.Select(s => s.Proj).ToArray());
        Assert.All(sites, s => Assert.Equal(3, s.Layer));

        // The loaded adapter is admitted whole by the CPU model's contract (layer 3 is a global core layer: it has the conv projections and the controllers).
        using var fx = new Inkling2LoraFixture();
        var file = GgufFile.Open(fx.WriteGguf(q8: false));
        try { Inkling2Lora.Validate(ad, GgufModelConfigExtractor.Extract(file.Metadata), "test"); }
        finally { file.Dispose(); }
    }

    [Fact]
    public void Peft_FusedExpertParameters_AreRefusedByName_NeverSkipped()
    {
        string p = "base_model.model.model.llm.layers.1.mlp.experts.";
        var dir = WritePeft([(p + "w13_weight", 8, 8)], 4);
        var ex = Assert.Throws<NotSupportedException>(() => PeftAdapterLoader.LoadFromDirectory("fused", dir));
        Assert.Contains("w13_weight", ex.Message);
    }

    private string WriteGgufAdapter(string site, int layer, int inDim, int outDim, int rank, string arch = "inkling2_loop")
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", arch); w.AddString("general.type", "adapter"); w.AddString("adapter.type", "lora"); w.AddFloat32("adapter.lora.alpha", rank + 2);
        string n = $"blk.{layer}.{site}.weight";
        w.AddTensor(n + ".lora_a", [inDim, rank], (uint)QuantizationType.F32, ToBytes(Data(n + "a", inDim * rank)));
        w.AddTensor(n + ".lora_b", [rank, outDim], (uint)QuantizationType.F32, ToBytes(Data(n + "b", rank * outDim)));
        string path = Temp(".gguf");
        File.WriteAllBytes(path, w.Build());
        return path;
    }

    private static byte[] ToBytes(float[] f) { var b = new byte[f.Length * 4]; Buffer.BlockCopy(f, 0, b, 0, b.Length); return b; }

    [Theory]
    [InlineData("attn_gate", "gate_attn", Inkling2LoraFixture.Hidden, Inkling2LoraFixture.QW)]
    [InlineData("attn_q", "q_proj", Inkling2LoraFixture.Hidden, Inkling2LoraFixture.QW)]
    [InlineData("attn_output", "o_proj", Inkling2LoraFixture.QW, Inkling2LoraFixture.Hidden)]
    [InlineData("attn_rel", "rel_proj", Inkling2LoraFixture.Hidden, Inkling2LoraFixture.RelLen * Inkling2LoraFixture.NumHeads)]
    [InlineData("attn_sink_proj", "attn_sink_proj", Inkling2LoraFixture.Hidden, Inkling2LoraFixture.NumHeads)]
    [InlineData("ffn_gate_inp", "mlp.gate", Inkling2LoraFixture.Hidden, Inkling2LoraFixture.Experts)]
    [InlineData("loop_q_ctrl_down", "controllers.attn.down_weight", 2 * Inkling2LoraFixture.Hidden, Inkling2LoraFixture.GateRank)]
    [InlineData("loop_ffn_ctrl_gain", "controllers.mlp.gain_weight", Inkling2LoraFixture.GateRank, Inkling2LoraFixture.Hidden)]
    public void Gguf_LlamaCppNames_MapToRuntimeSites_WithTheInkling2Config(string ggufSite, string expected, int inDim, int outDim)
    {
        using var fx = new Inkling2LoraFixture();
        var file = GgufFile.Open(fx.WriteGguf(q8: false));
        ModelConfig cfg;
        try { cfg = GgufModelConfigExtractor.Extract(file.Metadata); } finally { file.Dispose(); }
        using var ad = GgufLoraAdapterLoader.Load("g", WriteGgufAdapter(ggufSite, 3, inDim, outDim, 4), cfg);
        var e = Assert.Single(ad.EnumerateWeights()!);
        Assert.Equal((3, expected), (e.Layer, e.Proj));
        Inkling2Lora.Validate(ad, cfg, "test");
    }

    [Fact]
    public void Gguf_AttnGate_IsTheInklingGate_WithoutABaseConfig_ByTheAdaptersOwnArchitecture_AndStaysTheQwenGdnZForOtherArchitectures()
    {
        // The server loads adapters with no base config: the adapter GGUF's general.architecture (inkling2_loop) selects the Inkling map.
        string path = WriteGgufAdapter("attn_gate", 3, Inkling2LoraFixture.Hidden, Inkling2LoraFixture.QW, 4);
        using (var noConfig = GgufLoraAdapterLoader.Load("n", path, baseConfig: null))
            Assert.Equal("gate_attn", Assert.Single(noConfig.EnumerateWeights()!).Proj);
        foreach (string site in new[] { "attn_rel", "attn_sink_proj", "attn_k_conv_proj", "ffn_gate_inp", "loop_q_ctrl_down" })
        {
            using var a = GgufLoraAdapterLoader.Load("n", WriteGgufAdapter(site, 3, 8, 8, 2), baseConfig: null);   // the Inkling-only names load without a base config
            Assert.Single(a.EnumerateWeights()!);
        }
        string qwen = WriteGgufAdapter("attn_gate", 3, Inkling2LoraFixture.Hidden, Inkling2LoraFixture.QW, 4, arch: "qwen35");
        using var generic = GgufLoraAdapterLoader.Load("q", qwen, baseConfig: null);
        Assert.Equal("in_proj_z", Assert.Single(generic.EnumerateWeights()!).Proj);   // the Qwen3.5 mapping is unchanged
        using var fx = new Inkling2LoraFixture();
        var file = GgufFile.Open(fx.WriteGguf(q8: false));
        ModelConfig cfg;
        try { cfg = GgufModelConfigExtractor.Extract(file.Metadata); } finally { file.Dispose(); }
        using var ink = GgufLoraAdapterLoader.Load("i", path, cfg);
        Assert.Equal("gate_attn", Assert.Single(ink.EnumerateWeights()!).Proj);
    }
}
