using System.Reflection;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// The per-adapter window cache of the split hosts (#2143): admission on a request thread must never change what a forward running under another adapter sees, the
/// admission verdict is cached per adapter (no adapter walk per decode token), views resolve to their root for release, per-layer shapes are checked at the stage's
/// GLOBAL layer, and the view wrappers forward every <see cref="ILoraAdapter"/> member.
/// </summary>
public sealed class LoraLayerWindowsTests
{
    /// <summary>An adapter with no entries whose enumeration can be held on a gate (to stop a "forward" deterministically inside a stage) and is counted.</summary>
    private sealed class GatedAdapter(string name) : ILoraAdapter
    {
        public ManualResetEventSlim? Gate;
        public readonly ManualResetEventSlim Entered = new();
        public int Enumerations;
        public string Name => name;
        public int Rank => 4;
        public float Alpha => 8f;
        private static readonly string[] s_targets = ["q_proj"];
        public IReadOnlyList<string> TargetModules => s_targets;
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => null;
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights()
        {
            Interlocked.Increment(ref Enumerations);
            if (Gate is { } g)
            {
                Entered.Set();
                if (!g.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException("gate never opened");
            }
            return [];
        }
        public void Dispose() { }
    }

    /// <summary>
    /// A forward under adapter A is held INSIDE a stage (its window's enumeration blocks on a gate) while a request thread admits adapter B. When A's forward resumes it
    /// must read A's very window instances (a device stages factors by window identity, so a new instance means a re-upload, and on the Qwen3.5 head a graph recapture),
    /// all wrapping A, and A must still be admitted. The old single-slot field cache handed A fresh windows (and, interleaved, a torn pair with one of B's).
    /// </summary>
    [Fact]
    public async Task AdmittingAnotherAdapterMidForward_LeavesTheRunningAdaptersWindowsAndVerdictUnchanged()
    {
        var set = new LoraLayerWindows(0, 2, 4);
        var a = new GatedAdapter("a");
        var b = new GatedAdapter("b");
        set.Admit(a, _ => { });
        var before = set.Get(a).ToArray();

        a.Gate = new ManualResetEventSlim(false);
        var forward = Task.Run(() =>
        {
            var first = set.Get(a);                 // stage 0 picks its window
            _ = first[1].EnumerateWeights();        // stage 1 works with its window: held here on the gate
            return (First: first.ToArray(), Next: set.Get(a).ToArray(), Admitted: set.IsAdmitted(a));   // next stage / next decode token
        });
        Assert.True(a.Entered.Wait(TimeSpan.FromSeconds(30)), "the forward never reached the stage");

        set.Admit(b, ws => { foreach (var w in ws) _ = w.EnumerateWeights(); });   // a request thread admits another adapter mid-forward
        a.Gate.Set();
        var (first, next, admitted) = await forward;

        for (int i = 0; i < before.Length; i++)
        {
            Assert.Same(before[i], first[i]);
            Assert.Same(before[i], next[i]);
            Assert.Same(a, next[i].Inner);
            Assert.Same(b, set.Get(b)[i].Inner);
        }
        Assert.True(admitted, "admitting B must not drop A's verdict (A would be re-walked on its next token)");
        Assert.True(set.IsAdmitted(b));
    }

    /// <summary>The verdict is cached: the second admission of the same adapter walks nothing (the decode hot path); a refusal is not cached.</summary>
    [Fact]
    public void Admit_CachesAPass_NotARefusal()
    {
        var set = new LoraLayerWindows(0, 1, 3);
        var a = new GatedAdapter("a");
        int validations = 0;
        set.Admit(a, _ => validations++);
        int enumerations = a.Enumerations;
        Assert.True(enumerations > 0);
        set.Admit(a, _ => validations++);
        Assert.Equal(1, validations);
        Assert.Equal(enumerations, a.Enumerations);

        var r = new GatedAdapter("r");
        int refusals = 0;
        void Refuse(IReadOnlyList<LayerWindowLoraAdapter> _) { refusals++; throw new LoraNotSupportedException("no"); }
        Assert.Throws<LoraNotSupportedException>(() => set.Admit(r, Refuse));
        Assert.Throws<LoraNotSupportedException>(() => set.Admit(r, Refuse));
        Assert.Equal(2, refusals);
        Assert.False(set.IsAdmitted(r));
    }

    /// <summary>
    /// A device whose window holds no entry of the adapter gets null (it runs its base path and stages nothing): an empty window would size the Vulkan LoRA scratch for
    /// zero-width sites and fail untyped. Only after admission.
    /// </summary>
    [Fact]
    public void Applied_IsNullForADeviceWithNoEntry_AndRequiresAdmission()
    {
        var set = new LoraLayerWindows(0, 2, 4);
        using var lastOnly = new LoraAdapter("last", 2, 4f, ["k_proj"]);
        AddK(lastOnly, 3, 64);
        Assert.Throws<InvalidOperationException>(() => set.Applied(lastOnly));
        set.Admit(lastOnly, _ => { });
        var applied = set.Applied(lastOnly);
        Assert.Null(applied[0]);
        Assert.Same(set.Get(lastOnly)[1], applied[1]);
        Assert.Same(applied, set.Applied(lastOnly));   // computed once at admission, not per token
    }

    /// <summary>Windows cover the bounds, re-indexed from 0.</summary>
    [Fact]
    public void Get_GivesOneWindowPerDevice_OverItsBounds()
    {
        var w = new LoraLayerWindows(0, 3, 5, 8).Get(new GatedAdapter("a"));
        Assert.Equal(3, w.Count);
        Assert.Equal((0, 3), (w[0].First, w[0].Count));
        Assert.Equal((3, 2), (w[1].First, w[1].Count));
        Assert.Equal((5, 3), (w[2].First, w[2].Count));
    }

    /// <summary>Release is matched on the root, through any stack of views; staging stays per view (a scaled view bakes its own scale).</summary>
    [Fact]
    public void Root_UnwrapsWindowsAndScaledViews()
    {
        var a = new GatedAdapter("a");
        var scaled = new ScaledLoraAdapter(a, 0.5f);
        var window = new LayerWindowLoraAdapter(scaled, 1, 2);
        var windowOfWindow = new LayerWindowLoraAdapter(window, 0, 1);
        Assert.Same(a, LoraAdapterIdentity.Root(a));
        Assert.Same(a, LoraAdapterIdentity.Root(scaled));
        Assert.Same(a, LoraAdapterIdentity.Root(window));
        Assert.Same(a, LoraAdapterIdentity.Root(windowOfWindow));
        Assert.NotEqual(a.Alpha, window.Alpha);   // why staging is per view: the window over the scaled view carries the scaled alpha
    }

    // ── IsCompatibleAt: per-layer shapes at the stage's GLOBAL layer (item 7) ──

    private static ModelConfig StageConfig(int windowLayers) => new()
    {
        Architecture = Architecture.Llama,
        VocabSize = 32,
        HiddenSize = 64,
        IntermediateSize = 128,
        NumLayers = windowLayers,                           // a pipeline stage's config: NumLayers is the WINDOW size ...
        NumAttentionHeads = 4,
        NumKvHeads = 4,
        HeadDim = 16,                                       // sliding: kv out 4 x 16 = 64
        GlobalHeadDim = 32,
        NumGlobalKvHeads = 1,                               // full attention: kv out 1 x 32 = 32
        SlidingWindowSize = 8,
        PerLayerSlidingWindow = [8, null, 8, null],         // ... while the per-layer table is the WHOLE model's (layer 1 and 3 full attention)
        MaxSequenceLength = 128,
    };

    private static unsafe void AddK(LoraAdapter adapter, int layer, int outDim)
        => adapter.AddLayerWeights(layer, "k_proj", new LoraLayerWeights(LoraAdapter.AllocAligned((long)outDim * 2), LoraAdapter.AllocAligned(2L * 64), 64, outDim));

    /// <summary>
    /// Stage 1 of a 4-layer model split at 1 owns global layers 1..3 (local 0..2). Local 0 is global layer 1, a full-attention layer (k out 32), which the whole-model
    /// table read at index 0 would call sliding (k out 64). A correct adapter must pass and a wrong-shaped one fail; reading the local index does the opposite.
    /// </summary>
    [Fact]
    public void IsCompatibleAt_ChecksEachEntryAtTheStagesGlobalLayer()
    {
        var cfg = StageConfig(windowLayers: 3);
        using var good = new LoraAdapter("good", 2, 4f, ["k_proj"]);
        AddK(good, 1, 32);   // global 1: full attention
        AddK(good, 2, 64);   // global 2: sliding
        using var wrong = new LoraAdapter("wrong", 2, 4f, ["k_proj"]);
        AddK(wrong, 1, 64);  // shaped like a sliding layer at a full-attention layer
        var goodWindow = new LayerWindowLoraAdapter(good, 1, 3);
        var wrongWindow = new LayerWindowLoraAdapter(wrong, 1, 3);

        Assert.True(LayerWindowLoraAdapter.IsCompatibleAt(goodWindow, cfg, firstLayer: 1));
        Assert.False(LayerWindowLoraAdapter.IsCompatibleAt(wrongWindow, cfg, firstLayer: 1));
        // The hazard this replaces: the window-local index against the whole-model table inverts both verdicts.
        Assert.False(goodWindow.IsCompatible(cfg));
        Assert.True(wrongWindow.IsCompatible(cfg));
        // Out of the stage's window.
        using var past = new LoraAdapter("past", 2, 4f, ["k_proj"]);
        AddK(past, 3, 32);
        Assert.False(LayerWindowLoraAdapter.IsCompatibleAt(past, cfg, firstLayer: 1));   // local 3 is past a 3-layer stage
    }

    // ── View wrappers forward every ILoraAdapter member (item 9) ──

    /// <summary>
    /// A view that inherits a default interface member silently drops whatever the wrapped adapter says through it (DoRA, per-site rank / scale, row order, vision
    /// sites ...). Every member of <see cref="ILoraAdapter"/>, present and future, must be implemented by the view itself.
    /// </summary>
    [Theory]
    [InlineData(typeof(LayerWindowLoraAdapter))]
    [InlineData(typeof(ScaledLoraAdapter))]
    public void ViewWrapper_ImplementsEveryILoraAdapterMember_ItselfNotByDefault(Type wrapper)
    {
        var map = wrapper.GetInterfaceMap(typeof(ILoraAdapter));
        var inherited = map.InterfaceMethods
            .Where((_, i) => map.TargetMethods[i].DeclaringType != wrapper)
            .Select(m => m.Name)
            .ToArray();
        Assert.True(inherited.Length == 0,
            $"{wrapper.Name} does not forward ILoraAdapter member(s) {string.Join(", ", inherited)}: add an explicit forwarding implementation, or the view drops them.");
        Assert.True(typeof(ILoraAdapter).GetMethods().Length > 0);
    }

    /// <summary>The forwarded values are the wrapped adapter's (a declared member could still forward the wrong thing).</summary>
    [Fact]
    public void LayerWindow_ForwardsTheWrappedAdaptersValues()
    {
        var a = new GatedAdapter("a");
        var w = new LayerWindowLoraAdapter(a, 1, 2);
        Assert.Equal(a.Name, w.Name);
        Assert.Equal(a.Rank, w.Rank);
        Assert.Equal(a.Alpha, w.Alpha);
        Assert.Same(a.TargetModules, w.TargetModules);
        Assert.Equal(((ILoraAdapter)a).HasDora, w.HasDora);
    }

    // ── The split hosts keep no mutable adapter state (item 1) ──

    /// <summary>
    /// The split hosts cannot be constructed without a GPU, so their shape is pinned instead: no host may hold a WRITABLE instance field of an adapter (or window) type.
    /// Such a field is what admission on a request thread used to overwrite under a running forward.
    /// </summary>
    [Theory]
    [InlineData("DotLLM.Cuda.CudaPipelineTransformerModel, DotLLM.Cuda")]
    [InlineData("DotLLM.Cuda.CudaPipelineStage, DotLLM.Cuda")]
    [InlineData("DotLLM.Cuda.HybridVulkanCudaTransformerModel, DotLLM.Cuda")]
    [InlineData("DotLLM.Cuda.Architectures.HybridQwen3HybridDenseTransformerModel, DotLLM.Cuda")]
    [InlineData("DotLLM.Vulkan.VulkanPipelineTransformerModel, DotLLM.Vulkan")]
    public void SplitHost_HoldsNoWritableAdapterField(string typeName)
    {
        var type = Type.GetType(typeName, throwOnError: true)!;
        var writable = type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            .Where(f => !f.IsInitOnly && (typeof(ILoraAdapter).IsAssignableFrom(f.FieldType)
                || (f.FieldType.IsArray && typeof(ILoraAdapter).IsAssignableFrom(f.FieldType.GetElementType()))
                || (f.FieldType.IsGenericType && f.FieldType.GetGenericArguments().Any(t => typeof(ILoraAdapter).IsAssignableFrom(t)))))
            .Select(f => f.Name)
            .ToArray();
        Assert.True(writable.Length == 0, $"{type.Name} holds writable adapter field(s) {string.Join(", ", writable)}; cache per adapter in LoraLayerWindows instead.");
    }

    /// <summary>
    /// Releasing an adapter reaches the split host (#2143): a registry Unload posts the ROOT of every admitted adapter (here admitted through a scaled view) to the window
    /// set, which hands it to the host's release once; an adapter never admitted there posts nothing. A set that watched the view would never hear of it (the registry
    /// releases the root), and the device copies of an unloaded adapter would live until the model is unloaded.
    /// </summary>
    [Fact]
    public void RegistryUnload_ReachesTheSplitHostsRelease_ByRoot()
    {
        var loaded = new Dictionary<string, GatedAdapter>();
        using var registry = new LoraAdapterRegistry((name, _) => loaded[name] = new GatedAdapter(name));
        registry.Load("a", "unused");
        registry.Load("b", "unused");
        var windows = new LoraLayerWindows(0, 2, 4);
        windows.Admit(new ScaledLoraAdapter(loaded["a"], 0.5f), _ => { });
        Assert.False(windows.HasReleased);

        registry.Unload("b");   // never admitted on this set
        Assert.False(windows.HasReleased);
        registry.Unload("a");
        Assert.True(windows.HasReleased);
        var released = new List<ILoraAdapter>();
        windows.DrainReleased(released.Add);
        Assert.Same(loaded["a"], Assert.Single(released));
        Assert.False(windows.HasReleased);
    }}
