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

    private string WriteAdapter(bool f16, bool dora = false)
    {
        string dir = Path.Combine(_scratch, $"a-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new
        {
            r = Rank, lora_alpha = 6, target_modules = new[] { "q_proj", "k_proj", "v_proj", "o_proj" }, lora_dropout = 0.0, bias = "none", task_type = "CAUSAL_LM",
            use_dora = dora,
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
            if (dora)   // m[o] = o + 1: names its own row (peft 0.22 saves "<module>.lora_magnitude_vector")
                b.AddFloat32($"{p}.lora_magnitude_vector", [sites[s].Out], Enumerable.Range(1, sites[s].Out).Select(i => (float)i).ToArray());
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
    private static float[] LlamaCppPermute(float[] w, int n, int width = Rank)
    {
        int rows = w.Length / width, hd = rows / n, half = hd / 2;
        var dst = new float[w.Length];
        int o = 0;
        for (int h = 0; h < n; h++)          // new axis order (h, i, c)
            for (int i = 0; i < half; i++)
                for (int c = 0; c < 2; c++)
                    for (int k = 0; k < width; k++)
                        dst[o++] = w[(((h * 2) + c) * half + i) * width + k];   // old index [h, c, i, k]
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
    [InlineData(Architecture.MiMoV2, RoPEType.Norm)]   // synthetic: real mimo2 GGUFs get NeoX (BuildMimo2Config); this pins that the arch list, not the RoPE type alone, decides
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
        Assert.Equal(LoraQkRowOrder.HuggingFace, adapter.QkRowOrder);   // stated, so admission can still refuse it on a permuted base
    }

    private static float[] Magnitude(LoraAdapter adapter, string proj)
    {
        var w = adapter.GetLayerWeights(0, proj)!.Value;
        return new ReadOnlySpan<float>((float*)w.MagnitudeHandle, w.OutputDim).ToArray();
    }

    /// <summary>DoRA (#2194): the magnitude vector m[out] is per row, so it gets the same permutation as the q/k up-projection rows (v/o untouched).</summary>
    [Fact]
    public void Dora_MagnitudeVectorFollowsTheQkRows()
    {
        float[] Rows(int n) => Enumerable.Range(1, n).Select(i => (float)i).ToArray();
        using (var permuted = PeftAdapterLoader.LoadFromDirectory("t", WriteAdapter(f16: false, dora: true), Config(Architecture.Llama, RoPEType.Norm)))
        {
            Assert.True(permuted.HasDora);
            Assert.Equal(LlamaCppPermute(Rows(Heads * HeadDim), Heads, width: 1), Magnitude(permuted, "q_proj"));
            Assert.Equal(LlamaCppPermute(Rows(KvHeads * HeadDim), KvHeads, width: 1), Magnitude(permuted, "k_proj"));
            Assert.Equal(Rows(KvHeads * HeadDim), Magnitude(permuted, "v_proj"));
            Assert.Equal(LlamaCppPermute(Tagged(Heads * HeadDim), Heads), Up(permuted, "q_proj"));
        }
        using var hf = PeftAdapterLoader.LoadFromDirectory("t", WriteAdapter(f16: false, dora: true), Config(Architecture.Llama, RoPEType.NeoX));
        Assert.Equal(Rows(Heads * HeadDim), Magnitude(hf, "q_proj"));
    }

    /// <summary>An adapter GGUF of a permuting architecture is in llama.cpp order; on an HF-order (safetensors) base it is inverse-permuted back.</summary>
    [Fact]
    public void PermutedSource_OnAnHfOrderBase_IsInversePermuted()
    {
        using var adapter = PeftAdapterLoader.LoadFromDirectory("t", WriteAdapter(f16: false), Config(Architecture.Llama, RoPEType.Norm));   // now permuted
        Assert.Equal(LoraQkRowOrder.LlamaCppPermuted, adapter.QkRowOrder);
        LlamaCppQkRowPermutation.ConvertToBaseOrder(adapter, LoraQkRowOrder.LlamaCppPermuted, Config(Architecture.Llama, RoPEType.NeoX),
            (_, proj, _) => (proj == "q_proj" ? Heads : KvHeads) * HeadDim * (long)Rank);
        Assert.Equal(LoraQkRowOrder.HuggingFace, adapter.QkRowOrder);
        Assert.Equal(Tagged(Heads * HeadDim), Up(adapter, "q_proj"));
        Assert.Equal(Tagged(KvHeads * HeadDim), Up(adapter, "k_proj"));
    }

    /// <summary>
    /// The row width comes from the source tensor, and must agree with the adapter's per-site rank: a disagreement (e.g. an adapter-wide maximum rank
    /// with per-site ranks, #2207) stops the load instead of reading or writing past the buffer.
    /// </summary>
    [Fact]
    public void RowWidthDisagreeingWithTheSiteRank_FailsLoudly()
    {
        using var adapter = PeftAdapterLoader.LoadFromDirectory("t", WriteAdapter(f16: false));
        var ex = Assert.Throws<InvalidOperationException>(() => LlamaCppQkRowPermutation.ConvertToBaseOrder(
            adapter, LoraQkRowOrder.HuggingFace, Config(Architecture.Llama, RoPEType.Norm),
            (_, proj, _) => (proj == "q_proj" ? Heads : KvHeads) * HeadDim * (long)(Rank + 1)));
        Assert.Contains("unknown width", ex.Message);
        Assert.Equal(Tagged(Heads * HeadDim), Up(adapter, "q_proj"));   // untouched
    }

    /// <summary>A minimal model for admission: only <see cref="IModel.Config"/> and <see cref="IModel.SupportsRuntimeLora"/> matter.</summary>
    private sealed class AdmissionModel(ModelConfig config) : IModel
    {
        public ModelConfig Config { get; } = config;
        public bool SupportsRuntimeLora => true;
        public long ComputeMemoryBytes => 0;
        public DotLLM.Core.Tensors.ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => throw new NotSupportedException();
        public DotLLM.Core.Tensors.ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, DotLLM.Core.Attention.IKvCache? kvCache) => throw new NotSupportedException();
        public void Dispose() { }
    }

    /// <summary>
    /// Admission (engine, server, CLI) refuses an adapter whose stated q/k order differs from the model's: the server windows where the config the loader
    /// saw is not the config of the model that runs it (mid-swap: loaded against the outgoing model; same-shape swap Mistral safetensors to GGUF and back).
    /// </summary>
    [Theory]
    [InlineData(Architecture.Qwen, RoPEType.NeoX, Architecture.Llama, RoPEType.Norm)]       // loaded mid-swap against the outgoing Qwen, run on a Llama GGUF
    [InlineData(Architecture.Mistral, RoPEType.NeoX, Architecture.Mistral, RoPEType.Norm)]  // Mistral-7B safetensors -> the same model's GGUF
    [InlineData(Architecture.Mistral, RoPEType.Norm, Architecture.Mistral, RoPEType.NeoX)]  // and back
    public void Admission_RefusesAnAdapterLoadedForTheOtherRowOrder(Architecture loadArch, RoPEType loadRope, Architecture runArch, RoPEType runRope)
    {
        using var adapter = PeftAdapterLoader.LoadFromDirectory("t", WriteAdapter(f16: false), Config(loadArch, loadRope));
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(new AdmissionModel(Config(runArch, runRope)), adapter));
        Assert.Contains("q_proj / k_proj rows", ex.Message);
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(new AdmissionModel(Config(runArch, runRope)), new ScaledLoraAdapter(adapter, 0.5f)));
        LoraAdmission.EnsureSupported(new AdmissionModel(Config(loadArch, loadRope)), adapter);   // the model it was loaded for accepts it
    }

    /// <summary>An adapter with no q/k site has no row order to get wrong: any base accepts it.</summary>
    [Fact]
    public void Admission_IgnoresAnAdapterWithoutQkSites()
    {
        string dir = Path.Combine(_scratch, "vo");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new { r = Rank, lora_alpha = 6, target_modules = new[] { "v_proj" }, task_type = "CAUSAL_LM" }));
        new SafetensorsFixtureBuilder()
            .AddFloat32("base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight", [Rank, Hidden], new float[Rank * Hidden])
            .AddFloat32("base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight", [KvHeads * HeadDim, Rank], new float[KvHeads * HeadDim * Rank])
            .WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        using var adapter = PeftAdapterLoader.LoadFromDirectory("t", dir, Config(Architecture.Qwen, RoPEType.NeoX));
        Assert.Equal(LoraQkRowOrder.Unspecified, adapter.QkRowOrder);
        LoraAdmission.EnsureSupported(new AdmissionModel(Config(Architecture.Llama, RoPEType.Norm)), adapter);
    }

    [Fact]
    public void Stack_OfAdaptersInDifferentRowOrders_IsRefused()
    {
        using var hf = PeftAdapterLoader.LoadFromDirectory("hf", WriteAdapter(f16: false), Config(Architecture.Llama, RoPEType.NeoX));
        using var perm = PeftAdapterLoader.LoadFromDirectory("perm", WriteAdapter(f16: false), Config(Architecture.Llama, RoPEType.Norm));
        Assert.Throws<LoraNotSupportedException>(() => LoraComposer.Compose([(hf, 1f), (perm, 1f)], Config(Architecture.Llama, RoPEType.Norm)));
        using var same = LoraComposer.Compose([(perm, 1f), (perm, 0.5f)], Config(Architecture.Llama, RoPEType.Norm));
        Assert.Equal(LoraQkRowOrder.LlamaCppPermuted, same.QkRowOrder);
    }

    /// <summary>Server window: a bare start (no model yet) refuses a PEFT directory instead of storing it in a guessed row order.</summary>
    [Fact]
    public void Server_BareStart_RefusesAPeftDirectory()
    {
        using var state = DotLLM.Server.ServerStartup.CreateBareState(new DotLLM.Server.ServerOptions { Model = "none" });
        var ex = Assert.Throws<LoraNotSupportedException>(() => state.LoraRegistry!.Load("t", WriteAdapter(f16: false)));
        Assert.Contains("no model is active", ex.Message);
        Assert.Empty(state.LoraRegistry!.List());
    }

    /// <summary>Server window: after the idle-unload sweep (the real method, which clears Config but keeps the path for a lazy reload) a PEFT load is refused.</summary>
    [Fact]
    public void Server_AfterIdleUnload_RefusesAPeftDirectory()
    {
        using var state = DotLLM.Server.ServerStartup.CreateBareState(new DotLLM.Server.ServerOptions { Model = "none" });
        state.Config = Config(Architecture.Llama, RoPEType.Norm);
        state.LoraRegistry!.Load("before", WriteAdapter(f16: false));   // a model is active: accepted, permuted
        Assert.Equal(LoraQkRowOrder.LlamaCppPermuted, LoraAdapter.AsConcrete(state.LoraRegistry.Get("before"))!.QkRowOrder);
        typeof(DotLLM.Server.ServerState).GetMethod("DisposeActiveLiveFieldsKeepPathAndOptions",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.Invoke(state, null);
        Assert.Null(state.Config);
        Assert.Throws<LoraNotSupportedException>(() => state.LoraRegistry.Load("after", WriteAdapter(f16: false)));
    }
}
