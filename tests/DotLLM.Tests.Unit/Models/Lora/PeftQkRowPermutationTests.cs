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
/// The PEFT loader puts q/k <c>lora_B</c> rows into llama.cpp's converted order for a Llama-family GGUF base, and leaves every other base alone (#2200).
/// The end-to-end evidence is <see cref="PeftRopePermuteRealOracleTests"/> (env-gated, real transformers + peft + llama.cpp converter); these run everywhere.
/// The expected order is written as numpy's <c>w.reshape(n_head, 2, hd // 2, -1).swapaxes(1, 2)</c> (llama.cpp <c>LlamaModel.permute</c>), with 4 query
/// heads and 2 KV heads so that permuting k with the query head count (a GQA mistake) gives a different, failing order.
/// </summary>
public sealed unsafe class PeftQkRowPermutationTests : IDisposable
{
    private const int Hidden = 64, Heads = 4, KvHeads = 2, HeadDim = 16, Rank = 3;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-peft-qkperm-{Guid.NewGuid():N}");

    public PeftQkRowPermutationTests() => Directory.CreateDirectory(_scratch);

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    private static ModelConfig Config(Architecture arch, RoPEType rope) => new()
    {
        Architecture = arch,
        VocabSize = 32,
        HiddenSize = Hidden,
        IntermediateSize = 96,
        NumLayers = 1,
        NumAttentionHeads = Heads,
        NumKvHeads = KvHeads,
        HeadDim = HeadDim,
        MaxSequenceLength = 128,
        RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: HeadDim, Type: rope),
    };

    /// <summary>lora_B values that name their own (row, rank) position, so any row move is visible.</summary>
    private static float[] Tagged(int rows)
    {
        var v = new float[rows * Rank];
        for (int r = 0; r < rows; r++)
            for (int k = 0; k < Rank; k++)
                v[r * Rank + k] = r * 4 + k;   // exact in F16 (integers below 2048)
        return v;
    }

    private string WriteAdapter(bool f16)
    {
        string dir = Path.Combine(_scratch, $"a-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new
        {
            r = Rank, lora_alpha = 6, target_modules = new[] { "q_proj", "k_proj", "v_proj", "o_proj" }, lora_dropout = 0.0, bias = "none", task_type = "CAUSAL_LM",
        }));
        var b = new SafetensorsFixtureBuilder();
        var sites = new (string Name, int Out, int In)[] { ("q_proj", Heads * HeadDim, Hidden), ("k_proj", KvHeads * HeadDim, Hidden), ("v_proj", KvHeads * HeadDim, Hidden), ("o_proj", Hidden, Heads * HeadDim) };
        for (int s = 0; s < sites.Length; s++)
        {
            string p = $"base_model.model.model.layers.0.self_attn.{sites[s].Name}";
            var a = new float[Rank * sites[s].In];
            for (int i = 0; i < a.Length; i++) a[i] = i * 0.25f;
            float[] bv = Tagged(sites[s].Out);
            if (f16)
            {
                b.AddRaw($"{p}.lora_A.weight", "F16", [Rank, sites[s].In], ToF16(a));
                b.AddRaw($"{p}.lora_B.weight", "F16", [sites[s].Out, Rank], ToF16(bv));
            }
            else
            {
                b.AddFloat32($"{p}.lora_A.weight", [Rank, sites[s].In], a);
                b.AddFloat32($"{p}.lora_B.weight", [sites[s].Out, Rank], bv);
            }
        }
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static byte[] ToF16(float[] v)
    {
        var bytes = new byte[v.Length * 2];
        for (int i = 0; i < v.Length; i++) BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), (Half)v[i]);
        return bytes;
    }

    /// <summary>The adapter's stored up-projection (dotLLM A, [out, rank]) for one site, as floats.</summary>
    private static float[] Up(LoraAdapter adapter, string proj)
    {
        var w = adapter.GetLayerWeights(0, proj)!.Value;
        var r = new float[w.OutputDim * Rank];
        for (int i = 0; i < r.Length; i++)
            r[i] = w.ResolvedAWeightDType == LoraWeightDType.F16 ? (float)((Half*)w.AHandle)[i] : ((float*)w.AHandle)[i];
        return r;
    }

    /// <summary>numpy: <c>w.reshape(n, 2, hd // 2, rank).swapaxes(1, 2).reshape(w.shape)</c>.</summary>
    private static float[] LlamaCppPermute(float[] w, int n)
    {
        int rows = w.Length / Rank, hd = rows / n, half = hd / 2;
        var dst = new float[w.Length];
        int o = 0;
        for (int h = 0; h < n; h++)          // new axis order (h, i, c)
            for (int i = 0; i < half; i++)
                for (int c = 0; c < 2; c++)
                    for (int k = 0; k < Rank; k++)
                        dst[o++] = w[(((h * 2) + c) * half + i) * Rank + k];   // old index [h, c, i, k]
        return dst;
    }

    [Theory]
    [InlineData(Architecture.Llama, false)]
    [InlineData(Architecture.Llama, true)]
    [InlineData(Architecture.Mistral, false)]
    [InlineData(Architecture.Mixtral, false)]
    [InlineData(Architecture.Granite, false)]
    [InlineData(Architecture.GraniteMoe, false)]
    [InlineData(Architecture.SmolLM3, false)]
    public void GgufLlamaFamilyBase_PermutesQkUpRows_LikeTheConverter(Architecture arch, bool f16)
    {
        using var adapter = PeftAdapterLoader.LoadFromDirectory("t", WriteAdapter(f16), Config(arch, RoPEType.Norm), preserveSourceDType: f16);
        Assert.Equal(LlamaCppPermute(Tagged(Heads * HeadDim), Heads), Up(adapter, "q_proj"));
        Assert.Equal(LlamaCppPermute(Tagged(KvHeads * HeadDim), KvHeads), Up(adapter, "k_proj"));
        Assert.Equal(Tagged(KvHeads * HeadDim), Up(adapter, "v_proj"));
        Assert.Equal(Tagged(Hidden), Up(adapter, "o_proj"));
    }

    [Theory]
    [InlineData(Architecture.Llama, RoPEType.NeoX)]       // a safetensors (HF-order) Llama base
    [InlineData(Architecture.Qwen, RoPEType.NeoX)]
    [InlineData(Architecture.DeepSeekV2, RoPEType.Norm)]   // NORM, but the converter does not permute (HF already interleaves the rope dims)
    [InlineData(Architecture.MiMoV2, RoPEType.Norm)]
    public void OtherBases_KeepHfRowOrder(Architecture arch, RoPEType rope)
    {
        using var adapter = PeftAdapterLoader.LoadFromDirectory("t", WriteAdapter(f16: false), Config(arch, rope));
        Assert.Equal(Tagged(Heads * HeadDim), Up(adapter, "q_proj"));
        Assert.Equal(Tagged(KvHeads * HeadDim), Up(adapter, "k_proj"));
    }

    /// <summary>
    /// The server's <c>POST /v1/lora/load</c> registry reads the state's CURRENT config at each load. The registry outlives model swaps (the swap copies
    /// <c>Config</c> into the long-lived state and disposes the new state's registry), so a server started bare, or swapped from a Qwen to a Llama GGUF,
    /// must still permute: a config captured when the registry was built would be null or stale.
    /// </summary>
    [Fact]
    public void ServerLoraRegistry_UsesTheCurrentModelConfig_AcrossSwaps()
    {
        using var state = DotLLM.Server.ServerStartup.CreateBareState(new DotLLM.Server.ServerOptions { Model = "none" });
        var registry = state.LoraRegistry!;

        state.Config = Config(Architecture.Qwen, RoPEType.NeoX);   // a Qwen GGUF is loaded
        registry.Load("qwen", WriteAdapter(f16: false));
        Assert.Equal(Tagged(Heads * HeadDim), Up(LoraAdapter.AsConcrete(registry.Get("qwen"))!, "q_proj"));

        state.Config = Config(Architecture.Llama, RoPEType.Norm);   // swapped to a Llama GGUF (ModelManagementEndpoint and ServerState.InstallLoadedModelLocked set Config)
        Assert.Same(registry, state.LoraRegistry);
        registry.Load("llama", WriteAdapter(f16: false));
        var adapter = LoraAdapter.AsConcrete(registry.Get("llama"))!;
        Assert.Equal(LlamaCppPermute(Tagged(Heads * HeadDim), Heads), Up(adapter, "q_proj"));
        Assert.Equal(LlamaCppPermute(Tagged(KvHeads * HeadDim), KvHeads), Up(adapter, "k_proj"));
    }

    [Fact]
    public void NoBaseConfig_KeepsHfRowOrder()
    {
        using var adapter = PeftAdapterLoader.LoadFromDirectory("t", WriteAdapter(f16: false));
        Assert.Equal(Tagged(Heads * HeadDim), Up(adapter, "q_proj"));
        Assert.Equal(Tagged(KvHeads * HeadDim), Up(adapter, "k_proj"));
    }
}
