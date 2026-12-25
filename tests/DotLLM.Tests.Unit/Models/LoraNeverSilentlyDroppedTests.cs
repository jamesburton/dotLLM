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
        "CudaInkling2TransformerModel",
        "CudaMamba3TransformerModel",
        "BertEncoderModel",                        // #2163: embedding forwards apply the adapter (the logits Forward has no LM head and throws)
        "CudaOlalaTransformerModel",
        "CudaLfm2MoeTransformerModel",
        "CudaNemotronHTransformerModel",
        "CudaLfm3TransformerModel",
        "CudaQwen3HybridDenseTransformerModel",
        "CudaQwen3MoeHybridTransformerModel",
        "CudaTransformerModel",
        "HybridTransformerModel",
        "HybridQwen3HybridDenseTransformerModel",
        "CudaPipelineTransformerModel",
        "VulkanPipelineTransformerModel",
        "HybridVulkanCudaTransformerModel",
        "Inkling2TransformerModel",
        "Lfm2MoeTransformerModel",
        "Mamba3TransformerModel",
        "NemoChonkTransformerModel",               // #2477
        "NemotronHTransformerModel",
        "Lfm3TransformerModel",
        "VulkanLfm3TransformerModel",
        "VulkanLfm2MoeTransformerModel",
        "OlalaTransformerModel",
        "Qwen3HybridDenseTransformerModel",
        "Qwen3MoeHybridTransformerModel",
        "Qwen4ExpTransformerModel",
        "TransformerModel",
        "VulkanMamba3TransformerModel",
        "VulkanBertEncoderModel",
        "VulkanGemmaEmbeddingModel",
        "VulkanNemoChonkTransformerModel",         // #2496
        "VulkanNemotronHTransformerModel",
        "VulkanInkling2TransformerModel",
        "VulkanOlalaTransformerModel",
        "VulkanQwen3HybridDenseTransformerModel",
        "VulkanQwen3MoeHybridTransformerModel",
        "VulkanQwen4ExpTransformerModel",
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

    /// <summary>
    /// #2215: every Vulkan LoRA host (a <c>DotLLM.Vulkan</c> model that claims <see cref="IModel.SupportsRuntimeLora"/>) declares its admitted site names and its uploader
    /// contract, and every admitted name is staged or declared handled elsewhere, never skipped by the uploader. A new Vulkan host without the declaration fails here.
    /// </summary>
    [Fact]
    public void EveryVulkanLoraHost_DeclaresItsSiteContract_AndNoAdmittedSiteIsSkipped()
    {
        // Enumeration relies on SupportsRuntimeLora answering on an UNINITIALISED instance (RuntimeHelpers.GetUninitializedObject: no constructor ran, fields are default).
        // Hosts answer the class-level capability there (VulkanTransformerModel: Config is null -> true). A getter that throws on default fields is treated as CLAIMING
        // (#2219), so a host cannot fall out of this check by crashing in it.
        static bool Claims(Type t) { try { return Uninitialized(t).SupportsRuntimeLora; } catch (Exception) { return true; } }
        var hosts = ConcreteModels().Where(t => t.Assembly == typeof(VulkanLoraAdapter).Assembly && Claims(t)).ToList();
        Assert.True(hosts.Count >= 3, $"only {hosts.Count} Vulkan LoRA hosts enumerated");
        var failures = new List<string>();
        foreach (var t in hosts)
        {
            try
            {
                var bad = DotLLM.Tests.Unit.Models.Lora.VulkanLoraSiteContractTests.Violations(t);
                if (bad.Count > 0) failures.Add($"{t.Name}: {string.Join(", ", bad)}");
                _output.WriteLine($"{t.Name}: site contract OK");
            }
            catch (Exception ex) when (ex is Xunit.Sdk.XunitException) { failures.Add(ex.Message); }
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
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
    /// The qwen35moe models (CPU and CUDA) apply routed-expert, GDN, attention and shared-expert LoRA (#2121); an adapter with any target that has no hook (a bare dense FFN name,
    /// an unknown projection; the router and shared-expert gate vector have hooks since #2131) is refused WHOLE before any compute, naming every such site, through every adapter-carrying overload.
    /// </summary>
    [Theory]
    [InlineData(typeof(Qwen3MoeHybridTransformerModel))]
    [InlineData(typeof(DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel))]
    [InlineData(typeof(DotLLM.Vulkan.VulkanQwen3MoeHybridTransformerModel))]
    public void Qwen35Moe_RefusesAnAdapterWithUnhookedSites_NamingThem(Type modelType)
    {
        var model = Uninitialized(modelType);
        var adapter = new DotLLM.Core.Lora.LoraAdapter("mixed", rank: 1, alpha: 1f, targetModules: ["q_proj"]);
        nint a = DotLLM.Core.Lora.LoraAdapter.AllocAligned(4), b = DotLLM.Core.Lora.LoraAdapter.AllocAligned(4);
        adapter.AddLayerWeights(0, "mlp.experts.0.gate_proj", new LoraLayerWeights(a, b, 4, 4));
        adapter.AddLayerWeights(0, "q_proj", new LoraLayerWeights(a, b, 4, 4));   // hooked: not blamed
        adapter.AddLayerWeights(1, "mlp.gate", new LoraLayerWeights(a, b, 4, 4));   // hooked (#2131): not blamed
        adapter.AddLayerWeights(2, "mlp.shared_expert_gate", new LoraLayerWeights(a, b, 4, 4));   // hooked (#2131): not blamed
        adapter.AddLayerWeights(2, "ssm_alpha_proj", new LoraLayerWeights(a, b, 4, 4));
        adapter.AddLayerWeights(3, "gate_proj", new LoraLayerWeights(a, b, 4, 4));
        foreach (var call in new Func<ITensor>[]
        {
            () => model.Forward(Tok, Pos, 0, null, adapter),
            () => model.Forward(Tok, Pos, 0, null, adapter, null, true),
        })
        {
            var ex = Assert.Throws<LoraNotSupportedException>(() => call());
            Assert.Contains("layer 2 'ssm_alpha_proj'", ex.Message);
            Assert.Contains("layer 3 'gate_proj'", ex.Message);
            Assert.DoesNotContain("'mlp.gate'", ex.Message);   // the routing sites have a hook
            Assert.DoesNotContain("'mlp.shared_expert_gate'", ex.Message);
            Assert.DoesNotContain("mlp.experts.0.gate_proj'", ex.Message);   // the supported sites are not blamed
            Assert.DoesNotContain("layer 0 'q_proj'", ex.Message);
        }
    }

    /// <summary>
    /// qwen4exp (#2252): the shared expert, router, shared-expert gate and gated-residual mixer sites are ADMITTED by the one contract all three hosts run (the CPU model's validator, called first
    /// by the CUDA host's <c>RequireAdapterAcceptable</c> and by the Vulkan host's), so they are applied, not refused; every other target is still refused WHOLE, naming it, and the model-level head
    /// mixer is admitted at its sentinel layer only. The per-site apply evidence (the hook ran, the result equals the merged-weights model) is in <c>Qwen4ExpLoraTests</c> (CPU),
    /// <c>CudaQwen4ExpLoraTests</c> and <c>VulkanQwen4ExpLoraTests</c>, each with a drop mutant per site; this pins the admission side so a site cannot be admitted without a test row.
    /// </summary>
    [Fact]
    public void Qwen4Exp_AdmitsEveryNewSite_OnTheSharedContract_AndStillRefusesTheRest()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-drop-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var fx = DotLLM.Tests.Unit.Models.Qwen4Exp.Qwen4ExpReferenceFixture.Load("tiny_model.json");
            string path = Path.Combine(dir, "m.gguf");
            File.WriteAllBytes(path, DotLLM.Tests.Unit.Models.Qwen4Exp.Qwen4ExpTinyGguf.Build(fx));
            var (m, g, cfg) = DotLLM.Models.ModelLoader.LoadFromGguf(path);
            try
            {
                DotLLM.Core.Lora.LoraAdapter One(int layer, string proj, int i, int o)
                {
                    var ad = new DotLLM.Core.Lora.LoraAdapter("t", rank: 2, alpha: 2f, targetModules: [proj]);
                    nint a = DotLLM.Core.Lora.LoraAdapter.AllocAligned(o * 2), b = DotLLM.Core.Lora.LoraAdapter.AllocAligned(2 * i);
                    ad.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, i, o));
                    return ad;
                }
                foreach (string kind in DotLLM.Tests.Unit.Models.Qwen4Exp.Qwen4ExpLoraTests.NewKinds)
                {
                    var (i, o) = Qwen4ExpLoraSites.Shape(cfg, kind)!.Value;
                    int layer = kind.StartsWith("hyper_connection_mixer.", StringComparison.Ordinal) ? Qwen4ExpLoraSites.HeadLayer : 1;
                    Qwen4ExpLoraContext.RequireAcceptable(One(layer, kind, i, o), cfg);   // admitted: a refusal here would be a fault
                }
                // still refused whole, naming the site
                foreach (string bad in new[] { "indexer.q_proj", "lm_head", "gate_proj", "hyper_connection_mixer.block_inject_weight", "attn_hyper_connection.input_mix_weight_gate" })
                {
                    var ex = Assert.Throws<LoraNotSupportedException>(() => Qwen4ExpLoraContext.RequireAcceptable(One(1, bad, cfg.HiddenSize, 8), cfg));
                    Assert.Contains(bad, ex.Message);
                }
                // the head mixer exists only at the model-level layer
                var (hi, ho) = Qwen4ExpLoraSites.Shape(cfg, "hyper_connection_mixer.input_mix_weight_up")!.Value;
                Assert.Throws<LoraNotSupportedException>(() => Qwen4ExpLoraContext.RequireAcceptable(One(1, "hyper_connection_mixer.input_mix_weight_up", hi, ho), cfg));
            }
            finally { g.Dispose(); m.Dispose(); }
        }
        finally { try { Directory.Delete(dir, true); } catch (IOException) { } }
    }

    // ───────── per-site / per-config refusals of the shared GPU dense hosts (no GPU: uninitialised instances with the few fields the decision reads) ─────────

    private static void SetField(object o, string name, object? value)
    {
        for (var t = o.GetType(); t is not null; t = t.BaseType)
            if (t.GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public) is { } f) { f.SetValue(o, value); return; }
        throw new MissingFieldException(o.GetType().Name, name);
    }

    private static DotLLM.Cuda.CudaTransformerModel UninitCuda(bool mla = false, int? moeLayer = null, bool f32DenseForward = false)
    {
        var model = (DotLLM.Cuda.CudaTransformerModel)Uninitialized(typeof(DotLLM.Cuda.CudaTransformerModel));
        var wType = typeof(DotLLM.Cuda.CudaTransformerModel).GetField("_weights", BindingFlags.Instance | BindingFlags.NonPublic)!.FieldType;
        object w = RuntimeHelpers.GetUninitializedObject(wType);
        GC.SuppressFinalize(w);
        if (mla)
        {
            var p = wType.GetProperty("MlaLayers")!;
            SetField(w, "<MlaLayers>k__BackingField", Array.CreateInstance(p.PropertyType.GetElementType()!, 2));
        }
        if (moeLayer is { } ml)
        {
            var p = wType.GetProperty("MoeLayers")!;
            var elem = p.PropertyType.GetElementType()!;   // CudaMoeLayerWeights? : all null = dense layers
            var arr = Array.CreateInstance(elem, 2);
            arr.SetValue(RuntimeHelpers.GetUninitializedObject(elem), ml);
            SetField(w, "<MoeLayers>k__BackingField", arr);
        }
        if (f32DenseForward)
        {
            // Two layers whose seven projections are all 4 (input) x 4 (output), so SiteAdapter's 4x4 factors match; Layers is a struct array.
            var lType = wType.GetProperty("Layers")!.PropertyType.GetElementType()!;
            var arr = Array.CreateInstance(lType, 2);
            for (int i = 0; i < 2; i++)
            {
                object l = Activator.CreateInstance(lType)!;
                foreach (var f in lType.GetFields().Where(f => f.FieldType == typeof(int))) f.SetValue(l, 4);
                arr.SetValue(l, i);
            }
            SetField(w, "<Layers>k__BackingField", arr);
        }
        SetField(model, "_weights", w);
        SetField(model, "_isGemmaFamily", f32DenseForward);
        return model;
    }

    /// <summary>A CUDA Gemma 4 forward (no GPU): layer 0 sliding, layer 1 global V-less, layer 2 a shared-KV layer; the per-site admission reads only <c>_weights.Gemma4Layers</c> and the config.</summary>
    private static DotLLM.Cuda.CudaTransformerModel UninitCudaGemma4()
    {
        var model = (DotLLM.Cuda.CudaTransformerModel)Uninitialized(typeof(DotLLM.Cuda.CudaTransformerModel));
        var wType = typeof(DotLLM.Cuda.CudaTransformerModel).GetField("_weights", BindingFlags.Instance | BindingFlags.NonPublic)!.FieldType;
        object w = RuntimeHelpers.GetUninitializedObject(wType);
        GC.SuppressFinalize(w);
        var p = wType.GetProperty("Gemma4Layers")!;
        var elem = p.PropertyType.GetElementType()!;
        var arr = Array.CreateInstance(elem, 3);
        for (int i = 0; i < 3; i++)
        {
            object l = RuntimeHelpers.GetUninitializedObject(elem);
            elem.GetField("VFromK")!.SetValue(l, i == 1);
            arr.SetValue(l, i);
        }
        SetField(w, "<Gemma4Layers>k__BackingField", arr);
        SetField(model, "_weights", w);
        SetField(model, "_isGemma4", true);
        SetField(model, "<Config>k__BackingField", new ModelConfig
        {
            Architecture = DotLLM.Core.Configuration.Architecture.Gemma4, VocabSize = 8, HiddenSize = 8, NumLayers = 3, IntermediateSize = 8, NumAttentionHeads = 1, NumKvHeads = 1,
            HeadDim = 8, MaxSequenceLength = 8, NumSharedKvLayers = 1,
        });
        return model;
    }

    /// <summary>CUDA Gemma 4 / DiffusionGemma (#2159): q/k/v/o and the dense gate/up/down are hooked; an expert, a region-scoped or self-conditioning entry, a v_proj on a V-less layer and k/v on a shared-KV layer are refused by name.</summary>
    [Fact]
    public void CudaGemma4_AppliesTheHookedSites_AndRefusesTheRestByName()
    {
        var m = UninitCudaGemma4();
        Assert.True(m.SupportsRuntimeLora);
        var bad = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(SiteAdapter(
            (0, "q_proj"), (0, "v_proj"), (1, "k_proj"), (1, "v_proj"), (2, "k_proj"), (2, "v_proj"), (0, "mlp.experts.3.gate_proj"), (1, "mlp.gate"))));
        Assert.Contains("layer 1 'v_proj'", bad.Message);
        Assert.Contains("layer 2 'k_proj'", bad.Message);
        Assert.Contains("layer 2 'v_proj'", bad.Message);
        Assert.Contains("layer 0 'mlp.experts.3.gate_proj'", bad.Message);
        Assert.Contains("layer 1 'mlp.gate'", bad.Message);
        Assert.DoesNotContain("layer 0 'q_proj'", bad.Message);
        Assert.DoesNotContain("layer 0 'v_proj'", bad.Message);
        Assert.DoesNotContain("layer 1 'k_proj'", bad.Message);
        var sc = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(SiteAdapter((DotLLM.Core.Lora.LoraAdapter.SelfConditioningLayerIndex, "gate_proj"))));
        Assert.Contains("self-conditioning", sc.Message);
        var region = new DotLLM.Core.Lora.LoraAdapter("region", rank: 1, alpha: 1f, targetModules: ["q_proj"]);
        nint f = DotLLM.Core.Lora.LoraAdapter.AllocAligned(4);
        region.AddLayerWeights(0, "q_proj", new LoraLayerWeights(f, f, 4, 4), LoraRegion.Encoder);
        var rex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(region));
        Assert.Contains("region-scoped", rex.Message);
    }

    /// <summary>DoRA (#2171) on the CUDA Gemma 4 path: a DoRA adapter is refused by name before the per-site check, never run as plain LoRA.</summary>
    [Fact]
    public void CudaGemma4_RefusesADoraAdapter_ByName()
    {
        var m = UninitCudaGemma4();
        var a = new DotLLM.Core.Lora.LoraAdapter("dora", rank: 1, alpha: 1f, targetModules: ["q_proj"]);
        nint f = DotLLM.Core.Lora.LoraAdapter.AllocAligned(4);
        a.AddLayerWeights(0, "q_proj", new LoraLayerWeights(f, f, 4, 4, MagnitudeHandle: f));
        Assert.True(a.HasDora);
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(a));
        Assert.Contains("DoRA", ex.Message);
        Assert.Contains("CudaTransformerModel", ex.Message);
    }

    private static SequenceForwardRequest[] TwoRequests(ILoraAdapter? second)
        => [new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = null!, Adapter = null },
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = null!, Adapter = second }];

    private static DotLLM.Core.Lora.LoraAdapter DoraAdapter()
    {
        var a = new DotLLM.Core.Lora.LoraAdapter("dora", rank: 1, alpha: 1f, targetModules: ["q_proj"]);
        nint f = DotLLM.Core.Lora.LoraAdapter.AllocAligned(4);
        a.AddLayerWeights(0, "q_proj", new LoraLayerWeights(f, f, 4, 4, MagnitudeHandle: f));
        return a;
    }

    /// <summary>
    /// A refused adapter on request 1 must be refused BEFORE request 0 runs (it would advance request 0's KV cache first otherwise). The uninitialised models cannot run a forward at all, so
    /// the refusal surfacing as <see cref="LoraNotSupportedException"/> (not a null dereference from starting to run request 0) shows the admission precedes any work; CUDA Gemma 4 and the Vulkan dense host (#2159).
    /// </summary>
    [Fact]
    public void ForwardBatch_AdmitsEveryRequestsAdapter_BeforeAnyRequestRuns()
    {
        var cuda = UninitCudaGemma4();
        Assert.Throws<LoraNotSupportedException>(() => cuda.ForwardBatch(TwoRequests(SiteAdapter((0, "mlp.experts.1.down_proj"))), 0));
        Assert.Throws<LoraNotSupportedException>(() => cuda.ForwardBatch(TwoRequests(DoraAdapter()), 0));
        // The dense Vulkan host applies layer-site DoRA since #2375 (its admission needs a loaded model; covered by MuseGlimmerVulkanLoraTests), so only the CUDA host still refuses DoRA here.
    }

    private static DotLLM.Core.Lora.LoraAdapter SiteAdapter(params (int Layer, string Proj)[] sites)
    {
        var a = new DotLLM.Core.Lora.LoraAdapter("sites", rank: 1, alpha: 1f, targetModules: ["x"]);
        nint f = DotLLM.Core.Lora.LoraAdapter.AllocAligned(4);
        foreach (var (layer, proj) in sites) a.AddLayerWeights(layer, proj, new LoraLayerWeights(f, f, 4, 4));
        return a;
    }

    /// <summary>
    /// CUDA dense host (#2108 review B1): refusal is per SITE. An attention-only adapter on a MoE model is applied (it was before #2108 and must stay); only the entries
    /// with no hook (routed-expert MoE FFN, MLA attention, unknown projection names) are refused, naming them.
    /// </summary>
    [Fact]
    public void CudaDenseHost_RefusesPerSite_AndStillAppliesAttentionOnlyAdaptersOnMoeModels()
    {
        var moe = UninitCuda(moeLayer: 1);
        Assert.True(moe.SupportsRuntimeLora);
        moe.RequireAdapterAcceptable(SiteAdapter((0, "q_proj"), (1, "k_proj"), (0, "gate_proj"), (1, "o_proj")));   // attention anywhere + the dense layer's FFN: accepted
        var ex = Assert.Throws<LoraNotSupportedException>(() =>
            moe.RequireAdapterAcceptable(SiteAdapter((0, "q_proj"), (1, "gate_proj"), (1, "mlp.experts.0.gate_proj"))));
        Assert.Contains("layer 1 'gate_proj'", ex.Message);
        Assert.Contains("layer 1 'mlp.experts.0.gate_proj'", ex.Message);
        Assert.DoesNotContain("layer 0 'q_proj'", ex.Message);

        var mla = UninitCuda(mla: true);
        mla.RequireAdapterAcceptable(SiteAdapter((0, "gate_proj")));   // MLA models' dense FFN is adapted
        var mlaEx = Assert.Throws<LoraNotSupportedException>(() => mla.RequireAdapterAcceptable(SiteAdapter((0, "k_proj"), (0, "gate_proj"))));   // MLA has no separate k / v projection (#2143: q / o / kv_a / kv_b are applied, per-site shape-checked in CudaTransformerMlaLoraTests)
        Assert.Contains("layer 0 'k_proj'", mlaEx.Message);
        Assert.DoesNotContain("layer 0 'gate_proj'", mlaEx.Message);
    }

    /// <summary>
    /// The F32 dense forward (Gemma family, non-foldable Granite, OLMo 2, SmolLM3) applies q/k/v/o and gate/up/down (#2160): the model reports support and accepts those sites on every layer;
    /// a projection with no hook, a layer outside the model, a region-scoped entry and a factor of the wrong shape are each refused by name.
    /// </summary>
    [Fact]
    public void CudaDenseHost_F32DenseForward_AppliesTheSevenSites_AndRefusesTheRest()
    {
        var m = UninitCuda(f32DenseForward: true);
        Assert.True(m.SupportsRuntimeLora);
        m.RequireAdapterAcceptable(SiteAdapter((0, "q_proj"), (1, "k_proj"), (0, "v_proj"), (1, "o_proj"), (0, "gate_proj"), (1, "up_proj"), (0, "down_proj")));
        LoraAdmission.EnsureSupported(m, SiteAdapter((1, "down_proj")));

        var ex = Assert.Throws<LoraNotSupportedException>(() => UninitCuda(f32DenseForward: true)
            .RequireAdapterAcceptable(SiteAdapter((0, "q_proj"), (2, "k_proj"), (1, "mlp.experts.0.gate_proj"))));
        Assert.Contains("layer 2 'k_proj'", ex.Message);
        Assert.Contains("layer 1 'mlp.experts.0.gate_proj'", ex.Message);
        Assert.DoesNotContain("layer 0 'q_proj'", ex.Message);

        var wrongShape = new DotLLM.Core.Lora.LoraAdapter("shape", rank: 1, alpha: 1f, targetModules: ["x"]);
        nint f = DotLLM.Core.Lora.LoraAdapter.AllocAligned(8);
        wrongShape.AddLayerWeights(0, "q_proj", new LoraLayerWeights(f, f, 4, 8));
        var shapeEx = Assert.Throws<LoraNotSupportedException>(() => UninitCuda(f32DenseForward: true).RequireAdapterAcceptable(wrongShape));
        Assert.Contains("layer 0 'q_proj'", shapeEx.Message);
        Assert.Contains("differs from the base projection", shapeEx.Message);
    }

    /// <summary>Vulkan dense host: every layout applies, the Gemma 4 backbone (Gemma 4, DiffusionGemma) included since #2159 (its recorders carry q/k/v/o and dense gate/up/down hooks; routed experts, region-scoped entries and the self-conditioning module are refused per site, see <c>VulkanGemma4LoraTests</c>).</summary>
    [Theory]
    [InlineData(DotLLM.Core.Configuration.Architecture.Gemma4, true)]
    [InlineData(DotLLM.Core.Configuration.Architecture.DiffusionGemma, true)]
    [InlineData(DotLLM.Core.Configuration.Architecture.Gemma3, true)]
    [InlineData(DotLLM.Core.Configuration.Architecture.Llama, true)]
    public void VulkanDenseHost_AppliesEveryLayout(DotLLM.Core.Configuration.Architecture arch, bool applies)
    {
        var m = (DotLLM.Vulkan.VulkanTransformerModel)Uninitialized(typeof(DotLLM.Vulkan.VulkanTransformerModel));
        SetField(m, "<Config>k__BackingField", new ModelConfig { Architecture = arch, VocabSize = 8, HiddenSize = 8, NumLayers = 1, IntermediateSize = 8, NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 8, MaxSequenceLength = 8 });
        Assert.Equal(applies, m.SupportsRuntimeLora);
        if (applies) { ((IModel)m).RequireAdapterAcceptable(Adapter); return; }
        Assert.Throws<LoraNotSupportedException>(() => ((IModel)m).RequireAdapterAcceptable(Adapter));
        Assert.Throws<LoraNotSupportedException>(() => m.Forward(Tok, Pos, 0, null, Adapter));
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(m, Adapter));
    }

    // ───────── Vulkan dense host: per-site admission and the batch route (#2108 delta review) ─────────

    private const int VkH = 8, VkI = 12;

    private static object Boxed(Type t, params (string Field, object Value)[] fields)
    {
        object o = RuntimeHelpers.GetUninitializedObject(t);
        foreach (var (f, v) in fields) t.GetField(f, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.SetValue(o, v);
        return o;
    }

    /// <summary>An uninitialised Vulkan dense host whose layer table carries just the layout facts the site check reads (no GPU).</summary>
    private static DotLLM.Vulkan.VulkanTransformerModel VulkanWithLayers(bool absorbed, params (string Kind, int Arg)[] layers)
    {
        var model = (DotLLM.Vulkan.VulkanTransformerModel)Uninitialized(typeof(DotLLM.Vulkan.VulkanTransformerModel));
        var wType = typeof(DotLLM.Vulkan.VulkanTransformerModel).GetField("_weights", BindingFlags.Instance | BindingFlags.NonPublic)!.FieldType;
        var lbArrType = wType.GetField("_layers", BindingFlags.Instance | BindingFlags.NonPublic)!.FieldType;
        var lbType = lbArrType.GetElementType()!;
        var mlaType = Nullable.GetUnderlyingType(lbType.GetField("Mla")!.FieldType)!;
        var moeType = Nullable.GetUnderlyingType(lbType.GetField("Moe")!.FieldType)!;
        var arr = Array.CreateInstance(lbType, layers.Length);
        for (int i = 0; i < layers.Length; i++)
        {
            object lb = arr.GetValue(i)!;
            if (layers[i].Kind == "moe")
                lbType.GetField("Moe")!.SetValue(lb, Boxed(moeType, ("NumExperts", layers[i].Arg), ("HiddenSize", VkH), ("IntermediateSize", VkI)));
            else if (layers[i].Kind == "mla")
                lbType.GetField("Mla")!.SetValue(lb, Boxed(mlaType, ("QLoraRank", layers[i].Arg)));
            arr.SetValue(lb, i);
        }
        object w = RuntimeHelpers.GetUninitializedObject(wType);
        GC.SuppressFinalize(w);
        SetField(w, "_layers", arr);
        SetField(model, "_weights", w);
        SetField(model, "_mlaAbsorbed", absorbed);
        var kType = typeof(DotLLM.Vulkan.VulkanTransformerModel).GetField("_moeIndexedLoraDelta", BindingFlags.Instance | BindingFlags.NonPublic)!.FieldType;
        SetField(model, "_moeIndexedLoraDelta", RuntimeHelpers.GetUninitializedObject(kType));
        var headType = typeof(DotLLM.Vulkan.VulkanTransformerModel).GetField("_mlaLoraHead", BindingFlags.Instance | BindingFlags.NonPublic)!.FieldType;
        SetField(model, "_mlaLoraHead", RuntimeHelpers.GetUninitializedObject(headType));
        SetField(model, "<Config>k__BackingField", new ModelConfig
        {
            Architecture = DotLLM.Core.Configuration.Architecture.Llama, VocabSize = 8, HiddenSize = VkH, NumLayers = layers.Length, IntermediateSize = VkH,
            NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = VkH, MaxSequenceLength = 8,
            Moe = new MoeConfig { NumExperts = 2, NumExpertsPerTok = 1, MoeIntermediateSize = VkI },
            MlaConfig = new MlaConfig { KvLoraRank = 6, QLoraRank = 4, QkNopeHeadDim = 4, QkRopeHeadDim = 4, VHeadDim = 4 },
        });
        return model;
    }

    private static DotLLM.Core.Lora.LoraAdapter VkAdapter(params (int Layer, string Proj, int In, int Out)[] sites)
    {
        var a = new DotLLM.Core.Lora.LoraAdapter("vk", rank: 1, alpha: 1f, targetModules: ["x"]);
        nint f = DotLLM.Core.Lora.LoraAdapter.AllocAligned(64);
        foreach (var (layer, proj, i, o) in sites) a.AddLayerWeights(layer, proj, new LoraLayerWeights(f, f, i, o));
        return a;
    }

    /// <summary>Vulkan MoE layers: routed experts are adapted (with the right shapes), the dense FFN names and any shared-expert target have no site and are refused by name.</summary>
    [Fact]
    public void VulkanDenseHost_MoeLayer_AcceptsExpertsOnly_AndRefusesSharedExpertAndDenseFfnNames()
    {
        var m = VulkanWithLayers(absorbed: false, ("dense", 0), ("moe", 2));
        m.RequireAdapterAcceptable(VkAdapter((0, "q_proj", VkH, VkH), (0, "gate_proj", VkH, VkH), (1, "o_proj", 4, VkH),
            (1, "mlp.experts.1.gate_proj", VkH, VkI), (1, "mlp.experts.0.down_proj", VkI, VkH)));
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(VkAdapter(
            (0, "q_proj", VkH, VkH),
            (1, "gate_proj", VkH, VkH),                      // dense name on a MoE layer
            (1, "mlp.shared_expert.gate_proj", VkH, VkI),    // shared expert: skipped at upload before, refused now
            (1, "mlp.experts.5.up_proj", VkH, VkI),          // expert index outside the layer
            (1, "mlp.experts.0.down_proj", VkH, VkI))));     // swapped in/out dims
        Assert.Contains("layer 1 'gate_proj'", ex.Message);
        Assert.Contains("layer 1 'mlp.shared_expert.gate_proj'", ex.Message);
        Assert.Contains("layer 1 'mlp.experts.5.up_proj'", ex.Message);
        Assert.Contains("layer 1 'mlp.experts.0.down_proj'", ex.Message);
        Assert.DoesNotContain("layer 0 'q_proj'", ex.Message);
    }

    /// <summary>
    /// Vulkan MLA layers (#2158): q_a / q_b / o, <c>kv_a_proj_with_mqa</c> (expanded split path and absorbed fused path) and <c>kv_b_proj</c> (expanded, and absorbed through
    /// the absorbed product's inputs / outputs) are applied; a name with no site (q_proj on a factorised-Q layer, k_proj) is still refused by name, and so is a factor shape
    /// that differs from the base projection, all at ADMISSION.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void VulkanDenseHost_MlaLayer_AppliesKvAAndKvB_RefusesSitelessNamesAndWrongShapes_AtAdmission(bool absorbed)
    {
        var m = VulkanWithLayers(absorbed, ("mla", 4));
        m.RequireAdapterAcceptable(VkAdapter((0, "q_a_proj", VkH, 4), (0, "q_b_proj", 4, VkH), (0, "o_proj", 4, VkH),
            (0, "kv_a_proj_with_mqa", VkH, 10), (0, "kv_b_proj", 6, VkH)));
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(VkAdapter(
            (0, "kv_a_proj_with_mqa", VkH, 9), (0, "q_proj", VkH, VkH), (0, "k_proj", VkH, VkH), (0, "kv_b_proj", 5, VkH))));
        Assert.Contains("layer 0 'kv_a_proj_with_mqa'", ex.Message);
        Assert.Contains("layer 0 'q_proj'", ex.Message);
        Assert.Contains("layer 0 'k_proj'", ex.Message);
        Assert.Contains("layer 0 'kv_b_proj'", ex.Message);   // a wrong kv_b shape is refused on the expanded and the absorbed path alike (#2158)
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(m, VkAdapter((0, "kv_a_proj_with_mqa", VkH, 9))));
        // A build without the head kernel refuses the sites that need it instead of dropping them.
        SetField(m, "_mlaLoraHead", null);
        if (absorbed) m.RequireAdapterAcceptable(VkAdapter((0, "kv_a_proj_with_mqa", VkH, 10)));   // the fused absorbed kv_a uses the generic delta kernel
        else Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(VkAdapter((0, "kv_a_proj_with_mqa", VkH, 10))));
        if (absorbed) Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(VkAdapter((0, "kv_b_proj", 6, VkH))));
    }

    /// <summary>
    /// #2221: the absorbed MLA kv_b chains read <c>DOTLLM_LORA_TMP</c> (BF16 / F32 intermediate). An invalid value fails at ADMISSION with the shared parser's
    /// <see cref="ArgumentException"/> (not mid-forward, not per layer), is parsed once, and a host that does not take the absorbed path is unaffected.
    /// </summary>
    [Fact]
    public void VulkanDenseHost_AbsorbedMla_InvalidLoraTmpEnv_FailsAtAdmission()
    {
        const string Var = "DOTLLM_LORA_TMP";
        string? prev = Environment.GetEnvironmentVariable(Var);
        try
        {
            var absorbed = VulkanWithLayers(absorbed: true, ("mla", 4));
            var expanded = VulkanWithLayers(absorbed: false, ("mla", 4));
            Environment.SetEnvironmentVariable(Var, "fp32");
            DotLLM.Vulkan.VulkanTransformerModel.ResetMlaLoraTmpEnvCache();
            var ex = Assert.Throws<ArgumentException>(() => absorbed.RequireAdapterAcceptable(VkAdapter((0, "kv_b_proj", 6, VkH))));
            Assert.Contains(Var, ex.Message);
            expanded.RequireAdapterAcceptable(VkAdapter((0, "kv_b_proj", 6, VkH)));   // the expanded path never reads the variable
            Environment.SetEnvironmentVariable(Var, "f32");
            DotLLM.Vulkan.VulkanTransformerModel.ResetMlaLoraTmpEnvCache();
            absorbed.RequireAdapterAcceptable(VkAdapter((0, "kv_b_proj", 6, VkH)));
            Environment.SetEnvironmentVariable(Var, "fp32");   // parsed once: the cached valid value stands until reset
            absorbed.RequireAdapterAcceptable(VkAdapter((0, "kv_b_proj", 6, VkH)));
        }
        finally
        {
            Environment.SetEnvironmentVariable(Var, prev);
            DotLLM.Vulkan.VulkanTransformerModel.ResetMlaLoraTmpEnvCache();
        }
    }

    /// <summary>An adapter that cannot list its sites cannot be checked against MLA / MoE layers, so it is refused rather than risk dropping entries.</summary>
    [Fact]
    public void VulkanDenseHost_NonEnumerableAdapter_IsRefusedOnMoeLayers()
    {
        var m = VulkanWithLayers(false, ("moe", 2));
        Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(new NonEnumerableAdapter()));
    }

    private sealed class NonEnumerableAdapter : ILoraAdapter
    {
        public string Name => "opaque";
        public int Rank => 1;
        public float Alpha => 1f;
        public IReadOnlyList<string> TargetModules => ["q_proj"];
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => null;
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public void Dispose() { }
    }

    /// <summary>
    /// The Vulkan fused-batch predicate (#2108 delta review): a request carrying an adapter is NEVER eligible for the fused batch (its layer loop has no LoRA sites), while
    /// the same request without one is (control: the predicate is not simply always false). Fails if the <c>adapter is null</c> clause is removed.
    /// </summary>
    [Fact]
    public void VulkanBatch_AnAdapterRequestIsNeverFusedEligible()
    {
        var cache = (DotLLM.Vulkan.VulkanKvCache)RuntimeHelpers.GetUninitializedObject(typeof(DotLLM.Vulkan.VulkanKvCache));
        Assert.True(DotLLM.Vulkan.VulkanTransformerModel.IsFusedBatchEligible(false, null, cache, f16ScatterAvailable: false), "control: a plain F32-cache request is eligible");
        Assert.False(DotLLM.Vulkan.VulkanTransformerModel.IsFusedBatchEligible(false, Adapter, cache, f16ScatterAvailable: false));
        Assert.False(DotLLM.Vulkan.VulkanTransformerModel.IsFusedBatchEligible(true, null, cache, f16ScatterAvailable: false), "control: a model that blocks fusion is never eligible");
    }

    /// <summary>
    /// The per-sequence fallback route of <c>VulkanTransformerModel.ForwardBatch</c> carries each request's own adapter: the helper every route goes through reads
    /// <c>SequenceForwardRequest.Adapter</c>, and <c>ForwardBatch</c> reaches that helper. Fails if the fallback passes <c>null</c> instead of <c>r.Adapter</c>.
    /// </summary>
    [Fact]
    public void VulkanBatch_FallbackRoutePassesTheRequestAdapter()
    {
        var t = typeof(DotLLM.Vulkan.VulkanTransformerModel);
        var helper = t.GetMethod("ForwardRequest", BindingFlags.Instance | BindingFlags.NonPublic)!;
        Assert.True(ReachesRequestAdapter(helper, t), "ForwardRequest never reads SequenceForwardRequest.Adapter");
        Assert.True(CallsMethod(t.GetMethod(nameof(IModel.ForwardBatch), [typeof(IReadOnlyList<SequenceForwardRequest>), typeof(int)])!, helper, t),
            "ForwardBatch does not route its fallback through ForwardRequest");
    }

    private static bool CallsMethod(MethodBase from, MethodBase target, Type owner)
    {
        byte[] il = from.GetMethodBody()!.GetILAsByteArray()!;
        for (int i = 0; i + 4 < il.Length; i++)
        {
            if (il[i] is not (0x28 or 0x6F)) continue;
            try { if (from.Module.ResolveMethod(BitConverter.ToInt32(il, i + 1)) is { } c && c.MetadataToken == target.MetadataToken && c.Module == target.Module) return true; }
            catch (Exception) { /* not a method token */ }
        }
        return false;
    }

    // ───────── appliers' other routes must carry the adapter ─────────

    private static readonly byte[] NoIl = [];

    private static bool ReachesRequestAdapter(MethodBase root, Type owner)
    {
        var target = typeof(SequenceForwardRequest).GetProperty(nameof(SequenceForwardRequest.Adapter))!.GetMethod!;
        var seen = new HashSet<MethodBase>();
        var work = new Stack<(MethodBase M, int Depth)>();
        work.Push((root, 0));
        while (work.Count > 0)
        {
            var (m, depth) = work.Pop();
            if (!seen.Add(m)) continue;
            byte[] il = m.GetMethodBody()?.GetILAsByteArray() ?? NoIl;
            Type[]? typeArgs = m.DeclaringType is { IsGenericType: true } dt ? dt.GetGenericArguments() : null;
            for (int i = 0; i + 4 < il.Length; i++)
            {
                bool call = il[i] is 0x28 or 0x6F;                                       // call, callvirt
                bool ldftn = il[i] == 0xFE && i + 5 < il.Length && il[i + 1] == 0x06;    // ldftn (a lambda handed to a helper)
                if (!call && !ldftn) continue;
                int token = BitConverter.ToInt32(il, call ? i + 1 : i + 2);
                MethodBase? callee;
                try { callee = m.Module.ResolveMethod(token, typeArgs, m is MethodInfo mi && mi.IsGenericMethod ? mi.GetGenericArguments() : null); }
                catch (Exception) { continue; }
                if (callee is null) continue;
                if (callee.MetadataToken == target.MetadataToken && callee.Module == target.Module) return true;
                // follow calls into the same class (partial files, private helpers, closures) a few levels deep
                bool sameOwner = callee.DeclaringType is { } cd && (cd == owner || cd.DeclaringType == owner);
                if (sameOwner && depth < 4) work.Push((callee, depth + 1));
            }
        }
        return false;
    }

    /// <summary>
    /// Every applier that supplies its own <c>ForwardBatch</c> must read each request's adapter (and so pass it on, or refuse it): a ForwardBatch that drops
    /// <c>r.Adapter</c> answers a batched request from the base model with no error, and the per-model overload checks above cannot see it.
    /// </summary>
    [Fact]
    public void Appliers_OwnForwardBatch_ReadsTheRequestAdapter()
    {
        var checkedTypes = new List<string>();
        foreach (var t in ConcreteModels().Where(t => Appliers.Contains(t.Name)))
        {
            if (!Overrides(t, nameof(IModel.ForwardBatch), _ => true)) continue;   // the interface default loops Forward(.., r.Adapter)
            var fb = t.GetMethod(nameof(IModel.ForwardBatch), [typeof(IReadOnlyList<SequenceForwardRequest>), typeof(int)])!;
            Assert.True(ReachesRequestAdapter(fb, t), $"{t.Name}.ForwardBatch never reads SequenceForwardRequest.Adapter: an adapter on a batched request would be dropped.");
            checkedTypes.Add(t.Name);
        }
        _output.WriteLine("checked: " + string.Join(", ", checkedTypes));
        Assert.True(checkedTypes.Count >= 5, $"only {checkedTypes.Count} appliers declare their own ForwardBatch; the scan looks vacuous");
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
        using (var lease = LoraEndpoints.Resolve("x", state)) Assert.NotNull(lease);   // #2143: a lease, released here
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
