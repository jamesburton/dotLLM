using System.Reflection;

using System.Runtime.CompilerServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Engine;
using DotLLM.Models.Architectures;
using DotLLM.Server;
using DotLLM.Server.Endpoints;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// Issue #2108: no model may silently ignore a LoRA adapter. The old <see cref="IModel"/> default for the
/// adapter-aware <c>Forward</c> forwarded to the adapter-less overload, so any model that did not override it
/// ran the BASE model and returned plausible text from the wrong weights.
/// </summary>
/// <remarks>
/// The enumeration is by reflection over every shipped assembly, so a model added later is covered with no edit
/// here. Models are NOT constructed (no GPU, no weights): <see cref="RuntimeHelpers.GetUninitializedObject"/>
/// yields an instance whose refusal path (which must run before any state is touched) can be called directly.
/// </remarks>
[Collection(DotLLM.Tests.Unit.Server.ChunkCache.ChunkCacheServerCollection.Name)]
public sealed class LoraNeverSilentlyDroppedTests
{
    private readonly ITestOutputHelper _output;
    public LoraNeverSilentlyDroppedTests(ITestOutputHelper output) => _output = output;

    /// <summary>The audit result: every concrete model that APPLIES a runtime adapter. Everything else must refuse.</summary>
    private static readonly string[] Appliers =
    [
        "CudaQwen3HybridDenseTransformerModel",
        "CudaQwen3MoeHybridTransformerModel",
        "CudaTransformerModel",
        "HybridTransformerModel",
        "Lfm2MoeTransformerModel",
        "Qwen3HybridDenseTransformerModel",
        "Qwen3MoeHybridTransformerModel",
        "Qwen4ExpTransformerModel",
        "TransformerModel",
        "VulkanQwen3HybridDenseTransformerModel",
        "VulkanTransformerModel",
    ];

    /// <summary>Every shipped <c>DotLLM.*</c> assembly in the test output directory, not a hand-kept list: a model in a future assembly cannot be skipped.</summary>
    private static IEnumerable<Assembly> ShippedAssemblies()
    {
        foreach (string path in Directory.EnumerateFiles(AppContext.BaseDirectory, "DotLLM.*.dll").OrderBy(p => p, StringComparer.Ordinal))
        {
            string name = Path.GetFileNameWithoutExtension(path);
            if (name.StartsWith("DotLLM.Tests", StringComparison.Ordinal)) continue;
            Assembly? asm = null;
            try { asm = Assembly.LoadFrom(path); } catch (BadImageFormatException) { /* a native or non-managed DotLLM.*.dll */ }
            if (asm is not null) yield return asm;
        }
    }

    private static IEnumerable<Type> ConcreteModels()
    {
        var types = new List<Type>();
        foreach (var asm in ShippedAssemblies())
        {
            Type[] all;
            try { all = asm.GetTypes(); }
            catch (ReflectionTypeLoadException ex) { all = ex.Types.Where(t => t is not null).ToArray()!; }
            types.AddRange(all.Where(t => t is { IsClass: true, IsAbstract: false } && typeof(IModel).IsAssignableFrom(t)));
        }
        return types.Distinct().OrderBy(t => t.FullName, StringComparer.Ordinal);
    }

    public static IEnumerable<object[]> AllModels() => ConcreteModels().Select(t => new object[] { t });

    private static IModel Uninitialized(Type t)
    {
        object o = RuntimeHelpers.GetUninitializedObject(t);
        GC.SuppressFinalize(o);   // a finalizer over never-initialised native handles must not run
        return (IModel)o;
    }

    private static readonly DotLLM.Core.Lora.LoraAdapter Adapter = new("a", rank: 4, alpha: 8f, targetModules: ["q_proj"]);

    /// <summary>True when <paramref name="t"/> supplies its own implementation of an <see cref="IModel"/> member (not the default interface body).</summary>
    private static bool Overrides(Type t, string name, Func<MethodInfo, bool> match)
    {
        var map = t.GetInterfaceMap(typeof(IModel));
        for (int i = 0; i < map.InterfaceMethods.Length; i++)
        {
            if (map.InterfaceMethods[i].Name != name || !match(map.InterfaceMethods[i])) continue;
            var target = map.TargetMethods[i];
            return target is not null && !target.IsAbstract && target.DeclaringType != typeof(IModel);
        }
        return false;
    }

    private static bool IsAdapterForward(MethodInfo m)
    {
        var p = m.GetParameters();
        return p.Length == 5 && p[4].ParameterType == typeof(ILoraAdapter);
    }

    private static void AssertRefuses(string what, Action call)
    {
        var ex = Record.Exception(call);
        Assert.True(ex is NotSupportedException,
            $"{what}: expected NotSupportedException (the adapter must be refused, never ignored) but got {(ex is null ? "no exception: the adapter was SILENTLY DROPPED" : ex.GetType().Name + ": " + ex.Message)}");
    }

    private static readonly int[] Tok = [1, 2, 3];
    private static readonly int[] Pos = [0, 1, 2];

    [Fact]
    public void Enumeration_FindsTheShippedModels()
    {
        // A vacuous reflection scan would pass everything: pin that it sees the models the audit names.
        var names = ConcreteModels().Select(t => t.Name).ToHashSet();
        foreach (string expected in Appliers.Concat(["Mamba3TransformerModel", "NemotronHTransformerModel", "OlalaTransformerModel", "Lfm3TransformerModel",
                     "CudaPipelineTransformerModel", "VulkanPipelineTransformerModel", "HybridVulkanCudaTransformerModel",
                     "VulkanQwen3MoeHybridTransformerModel", "CudaQwen3MoeHybridTransformerModel", "Inkling2TransformerModel", "BertEncoderModel"]))
            Assert.Contains(expected, names);
        Assert.True(names.Count >= 30, $"only {names.Count} models enumerated from {string.Join(", ", ShippedAssemblies().Select(a => a.GetName().Name))}");
        _output.WriteLine($"{names.Count} concrete IModel types in {string.Join(", ", ShippedAssemblies().Select(a => a.GetName().Name))}");
    }

    [Fact]
    public void TheApplierSet_IsExactlyTheDocumentedOne()
    {
        // Flipping SupportsRuntimeLora on a model is a decision that must also update docs/LORA.md and docs/SUPPORTED_MODELS.md.
        var declared = ConcreteModels().Where(t => Uninitialized(t).SupportsRuntimeLora).Select(t => t.Name).OrderBy(n => n, StringComparer.Ordinal).ToArray();
        Assert.Equal(Appliers.OrderBy(n => n, StringComparer.Ordinal).ToArray(), declared);
    }

    [Theory]
    [MemberData(nameof(AllModels))]
    public void EveryModel_EitherAppliesTheAdapter_OrRefusesIt(Type modelType)
    {
        var model = Uninitialized(modelType);
        bool overridesForward = Overrides(modelType, nameof(IModel.Forward), IsAdapterForward);

        if (model.SupportsRuntimeLora)
        {
            // Claims to apply: must carry its own adapter-aware Forward (the default refuses).
            Assert.True(overridesForward, $"{modelType.Name} reports SupportsRuntimeLora but does not override the adapter-aware Forward.");
            return;
        }

        // Does not apply: every route that carries an adapter must refuse BEFORE any work.
        var adapter = Adapter;
        AssertRefuses($"{modelType.Name}.Forward(adapter)", () => model.Forward(Tok, Pos, 0, null, adapter).Dispose());
        AssertRefuses($"{modelType.Name}.Forward(adapter, mask)", () => model.Forward(Tok, Pos, 0, null, adapter, AttentionMaskSpec.Causal).Dispose());
        AssertRefuses($"{modelType.Name}.Forward(adapter, mtp)", () => model.Forward(Tok, Pos, 0, null, adapter, (IMtpState?)null).Dispose());
        AssertRefuses($"{modelType.Name}.Forward(adapter, mtp, lastOnly:false)", () => model.Forward(Tok, Pos, 0, null, adapter, null, false).Dispose());
        AssertRefuses($"{modelType.Name}.Forward(adapter, mtp, lastOnly:true)", () => model.Forward(Tok, Pos, 0, null, adapter, null, true).Dispose());
        var req = new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = null!, Adapter = adapter };
        AssertRefuses($"{modelType.Name}.ForwardBatch(adapter)", () => { foreach (var t in model.ForwardBatch([req], 0)) t.Dispose(); });
    }

    /// <summary>
    /// The qwen35moe models (CPU and CUDA) apply routed-expert LoRA only; an adapter with any other target is refused WHOLE before any compute, naming every
    /// unsupported site and the tracking issue (#2121), through every adapter-carrying overload.
    /// </summary>
    [Theory]
    [InlineData(typeof(Qwen3MoeHybridTransformerModel))]
    [InlineData(typeof(DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel))]
    public void Qwen35Moe_RefusesAnAdapterWithNonExpertSites_NamingThemAndTheTracker(Type modelType)
    {
        var model = Uninitialized(modelType);
        var adapter = new DotLLM.Core.Lora.LoraAdapter("mixed", rank: 1, alpha: 1f, targetModules: ["q_proj"]);
        nint a = DotLLM.Core.Lora.LoraAdapter.AllocAligned(4), b = DotLLM.Core.Lora.LoraAdapter.AllocAligned(4);
        adapter.AddLayerWeights(0, "mlp.experts.0.gate_proj", new LoraLayerWeights(a, b, 4, 4));
        adapter.AddLayerWeights(1, "q_proj", new LoraLayerWeights(a, b, 4, 4));
        adapter.AddLayerWeights(2, "mlp.shared_expert.down_proj", new LoraLayerWeights(a, b, 4, 4));
        foreach (var call in new Func<ITensor>[]
        {
            () => model.Forward(Tok, Pos, 0, null, adapter),
            () => model.Forward(Tok, Pos, 0, null, adapter, null, true),
        })
        {
            var ex = Assert.Throws<NotSupportedException>(() => call());
            Assert.Contains("layer 1 'q_proj'", ex.Message);
            Assert.Contains("layer 2 'mlp.shared_expert.down_proj'", ex.Message);
            Assert.DoesNotContain("mlp.experts.0.gate_proj'", ex.Message);   // the supported site is not blamed
            Assert.Contains("#2121", ex.Message);
        }
    }

    [Fact]
    public void TheDefault_RefusesAdapter_AndPassesNullThrough()
    {
        IModel m = new DefaultOnlyModel();
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.Forward(Tok, Pos, 0, null, Adapter));
        Assert.Contains(nameof(DefaultOnlyModel), ex.Message);
        Assert.Contains("silently ignore", ex.Message);
        // The 6- and 7-argument defaults route through it.
        Assert.Throws<LoraNotSupportedException>(() => m.Forward(Tok, Pos, 0, null, Adapter, (IMtpState?)null));
        Assert.Throws<LoraNotSupportedException>(() => m.Forward(Tok, Pos, 0, null, Adapter, null, true));
        Assert.Throws<LoraNotSupportedException>(() => m.Forward(Tok, Pos, 0, null, Adapter, AttentionMaskSpec.Causal));
        Assert.Throws<LoraNotSupportedException>(() => m.ForwardBatch([new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = null!, Adapter = Adapter }], 0));
        Assert.False(m.SupportsRuntimeLora);

        // A null adapter is the base path, byte-for-byte.
        m.Forward(Tok, Pos, 0, null, (ILoraAdapter?)null).Dispose();
        Assert.Equal(1, ((DefaultOnlyModel)m).BaseCalls);
    }

    [Fact]
    public void Admission_RefusesAnAdapterOnAModelThatCannotApplyIt_AndNeverARequestWithout()
    {
        IModel m = new DefaultOnlyModel();
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(m, Adapter));
        Assert.Contains(nameof(DefaultOnlyModel), ex.Message);
        LoraAdmission.EnsureSupported(m, null);     // no adapter: always admitted
        LoraAdmission.EnsureSupported(null, Adapter);
        LoraAdmission.EnsureSupported(new ApplyingModel(), Adapter);
    }

    [Fact]
    public void Server_Resolve_RefusesWithTheStableCode_WhenTheLoadedModelCannotApplyAdapters()
    {
        using var registry = new LoraAdapterRegistry((n, p) => new DotLLM.Core.Lora.LoraAdapter(n, 4, 8f, ["q_proj"]));
        registry.Load("x", "p");
        var state = new ServerState { Options = new ServerOptions { Model = "t" }, LoraRegistry = registry, Model = new DefaultOnlyModel() };
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraEndpoints.Resolve("x", state));
        Assert.Equal("lora_not_supported", LoraNotSupportedException.ErrorCode);
        Assert.DoesNotContain("   at ", ex.Message);

        state.Model = new ApplyingModel();
        Assert.NotNull(LoraEndpoints.Resolve("x", state));
        Assert.Null(LoraEndpoints.Resolve(null, state));
        state.Model = new DefaultOnlyModel();
        Assert.Null(LoraEndpoints.Resolve(null, state));   // a request without an adapter is unaffected
    }

    [Fact]
    public void Generator_RefusesBeforeAnyForward_WhenTheModelCannotApplyTheAdapter()
    {
        var model = new DefaultOnlyModel();
        var gen = new TextGenerator(model, new StubTokenizer());
        Assert.Throws<LoraNotSupportedException>(() => gen.Generate("hi", new InferenceOptions { MaxTokens = 2 }, adapter: Adapter));
        Assert.Equal(0, model.BaseCalls);   // refused before the prefill: no half-advanced state
    }

    /// <summary>
    /// On the wire (#2108): a request naming a loaded adapter against a model that cannot apply it is a 400 with the stable code
    /// <c>lora_not_supported</c> on every route that takes <c>lora_adapter</c> and carries no stack trace; the same request
    /// against a model that applies adapters is admitted, and a request without an adapter is unaffected.
    /// </summary>
    [Fact]
    public async Task Http_AdapterOnAModelThatCannotApplyIt_Is400WithCode_OnEveryRoute()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-lora-2108-" + Guid.NewGuid().ToString("N")[..12]);
        try
        {
            string gguf = DotLLM.Tests.Unit.Server.ChunkCache.ChunkCacheTestServer.WriteModel(Path.Combine(dir, "tiny.gguf"));
            await using var server = await DotLLM.Tests.Unit.Server.ChunkCache.ChunkCacheTestServer.StartAsync(
                gguf, DotLLM.Server.ChunkCache.ChunkCacheOptions.Create(true, null), paged: false);
            var registry = new LoraAdapterRegistry((n, _) => new DotLLM.Core.Lora.LoraAdapter(n, rank: 4, alpha: 8f, targetModules: ["q_proj"]));
            registry.Load("style", "synthetic");
            server.State.LoraRegistry = registry;

            var real = server.State.Model;
            try
            {
                server.State.Model = new DefaultOnlyModel();   // stands for any model that does not apply adapters
                foreach (var (route, body) in new[]
                {
                    ("/v1/chat/completions", """{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"lora_adapter":"style"}"""),
                    ("/v1/chat/completions", """{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"stream":true,"lora_adapter":"style"}"""),
                    ("/v1/completions", """{"prompt":"hi","max_tokens":2,"lora_adapter":"style"}"""),
                })
                {
                    var (status, text) = await server.PostAsync(route, body);
                    Assert.Equal(400, status);
                    var err = System.Text.Json.Nodes.JsonNode.Parse(text)!["error"]!;
                    Assert.Equal("lora_not_supported", err["code"]!.GetValue<string>());
                    Assert.Equal("lora_adapter", err["param"]!.GetValue<string>());
                    Assert.Contains("silently ignore", err["message"]!.GetValue<string>());
                    Assert.DoesNotContain(" at DotLLM.", text);   // a message, not a stack trace
                }
            }
            finally { server.State.Model = real; }

            // control: the loaded (applying) model admits the same request, so the 400 above is the gate and not the route.
            var (okStatus, _) = await server.PostAsync("/v1/chat/completions", """{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"lora_adapter":"style"}""");
            Assert.Equal(200, okStatus);
        }
        finally { try { Directory.Delete(dir, true); } catch { } }
    }

    /// <summary>Overrides nothing adapter-related: exercises the interface defaults.</summary>
    private sealed unsafe class DefaultOnlyModel : IModel
    {
        public int BaseCalls;
        public ModelConfig Config { get; } = new() { Architecture = DotLLM.Core.Configuration.Architecture.Llama, VocabSize = 8, HiddenSize = 8, NumLayers = 1, IntermediateSize = 8, NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 8, MaxSequenceLength = 8 };
        public long ComputeMemoryBytes => 0;
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => Forward(tokenIds, positions, deviceId, null);
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        {
            BaseCalls++;
            nint ptr = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(8 * sizeof(float), 64);
            System.Runtime.InteropServices.NativeMemory.Clear((void*)ptr, 8 * sizeof(float));
            return new UnmanagedTensor(new TensorShape(1, 8), DType.Float32, 0, ptr);
        }
        public void Dispose() { }
    }

    private sealed class StubTokenizer : DotLLM.Tokenizers.ITokenizer
    {
        public int VocabSize => 8;
        public int BosTokenId => 1;
        public int EosTokenId => 7;
        public int[] Encode(string text) => [2, 3, 4];
        public string Decode(ReadOnlySpan<int> tokenIds) => string.Join(",", tokenIds.ToArray());
        public string Decode(ReadOnlySpan<int> tokenIds, bool stripBosSpace) => Decode(tokenIds);
        public string DecodeToken(int tokenId) => tokenId.ToString(System.Globalization.CultureInfo.InvariantCulture);
        public int CountTokens(string text) => 3;
    }

    private sealed class ApplyingModel : IModel
    {
        public ModelConfig Config { get; } = new() { Architecture = DotLLM.Core.Configuration.Architecture.Llama, VocabSize = 8, HiddenSize = 8, NumLayers = 1, IntermediateSize = 8, NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 8, MaxSequenceLength = 8 };
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => true;
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache) => throw new NotSupportedException();
        public void Dispose() { }
    }
}
