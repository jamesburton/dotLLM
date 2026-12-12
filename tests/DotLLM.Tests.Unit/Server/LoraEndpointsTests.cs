using System.Text.Json;
using DotLLM.Core.Lora;
using DotLLM.Server;
using DotLLM.Server.Endpoints;
using DotLLM.Server.Models;
using Xunit;

namespace DotLLM.Tests.Unit.Server;

/// <summary>
/// Tests for the LoRA admin / request-resolution surface introduced in
/// Phase 4c. Covers (a) the additive <c>lora_adapter</c> request-DTO
/// field is backwards-compatible at the deserializer level, (b)
/// <see cref="LoraEndpoints.Resolve"/> returns null on no-name and
/// throws with a useful list on bad-name, (c) registry round-trip via
/// the in-memory factory.
/// </summary>
public sealed class LoraEndpointsTests
{
    private static LoraAdapter NewSyntheticAdapter(string name) =>
        new(name, rank: 4, alpha: 8f, targetModules: ["q_proj"]);

    private static ServerState NewState(ILoraAdapterRegistry? registry, bool allowAdmin = false) =>
        new()
        {
            Options = new ServerOptions { Model = "test", AllowLoraAdminApi = allowAdmin },
            LoraRegistry = registry,
        };

    // ── DTO deserialization: backwards-compat ───────────────────────────

    [Fact]
    public void ChatCompletionRequest_NoLoraAdapter_DeserializesAsNull()
    {
        const string json = """
        {"messages":[{"role":"user","content":"hi"}],"max_tokens":4}
        """;
        var req = JsonSerializer.Deserialize(json, ServerJsonContext.Default.ChatCompletionRequest);
        Assert.NotNull(req);
        Assert.Null(req!.LoraAdapter);
    }

    [Fact]
    public void ChatCompletionRequest_WithLoraAdapter_DeserializesField()
    {
        const string json = """
        {"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"lora_adapter":"my-adapter"}
        """;
        var req = JsonSerializer.Deserialize(json, ServerJsonContext.Default.ChatCompletionRequest);
        Assert.NotNull(req);
        Assert.Equal("my-adapter", req!.LoraAdapter);
    }

    [Fact]
    public void CompletionRequest_NoLoraAdapter_DeserializesAsNull()
    {
        const string json = """
        {"prompt":"hello","max_tokens":4}
        """;
        var req = JsonSerializer.Deserialize(json, ServerJsonContext.Default.CompletionRequest);
        Assert.NotNull(req);
        Assert.Null(req!.LoraAdapter);
    }

    [Fact]
    public void CompletionRequest_WithLoraAdapter_DeserializesField()
    {
        const string json = """
        {"prompt":"hello","lora_adapter":"adapter-2"}
        """;
        var req = JsonSerializer.Deserialize(json, ServerJsonContext.Default.CompletionRequest);
        Assert.NotNull(req);
        Assert.Equal("adapter-2", req!.LoraAdapter);
    }

    // ── Resolve(): null/empty/missing/found ─────────────────────────────

    [Fact]
    public void Resolve_NullName_ReturnsNullAdapter()
    {
        using var registry = new LoraAdapterRegistry((n, p) => NewSyntheticAdapter(n));
        var state = NewState(registry);
        var result = LoraEndpoints.Resolve(null, state);
        Assert.Null(result);
    }

    [Fact]
    public void Resolve_EmptyName_ReturnsNullAdapter()
    {
        using var registry = new LoraAdapterRegistry((n, p) => NewSyntheticAdapter(n));
        var state = NewState(registry);
        var result = LoraEndpoints.Resolve("", state);
        Assert.Null(result);
    }

    [Fact]
    public void Resolve_UnknownName_ThrowsWithAvailableList()
    {
        using var registry = new LoraAdapterRegistry((n, p) => NewSyntheticAdapter(n));
        registry.Load("alpha", "p");
        registry.Load("beta", "p");

        var state = NewState(registry);
        var ex = Assert.Throws<LoraAdapterNotFoundException>(
            () => { LoraEndpoints.Resolve("does-not-exist", state); });
        Assert.Contains("does-not-exist", ex.Message, StringComparison.Ordinal);
        // Available adapters are listed for diagnostic purposes
        Assert.Contains("alpha", ex.Message, StringComparison.Ordinal);
        Assert.Contains("beta", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Resolve_UnknownName_NoneLoaded_ReportsNoneLoaded()
    {
        using var registry = new LoraAdapterRegistry((n, p) => NewSyntheticAdapter(n));
        var state = NewState(registry);
        var ex = Assert.Throws<LoraAdapterNotFoundException>(
            () => { LoraEndpoints.Resolve("missing", state); });
        Assert.Contains("none loaded", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Resolve_KnownName_ReturnsAdapter()
    {
        using var registry = new LoraAdapterRegistry((n, p) => NewSyntheticAdapter(n));
        registry.Load("present", "p");
        var state = NewState(registry);
        using var lease = LoraEndpoints.Resolve("present", state);
        Assert.NotNull(lease);
        Assert.Equal("present", lease!.Adapter.Name);
        Assert.Equal(1, registry.LeaseCount("present"));   // the request holds it until it disposes the lease
    }

    // ── Adapter lifetime: leases (#2143) ────────────────────────────────

    /// <summary>A LoRA adapter that counts its disposals and, like <see cref="LoraAdapter"/>, throws once disposed.</summary>
    private sealed class CountingAdapter(string name) : ILoraAdapter
    {
        private readonly LoraAdapter _inner = new(name, rank: 4, alpha: 8f, targetModules: ["q_proj"]);
        public int Disposals;
        public string Name => _inner.Name;
        public int Rank => _inner.Rank;
        public float Alpha => _inner.Alpha;
        public IReadOnlyList<string> TargetModules => _inner.TargetModules;
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => _inner.GetLayerWeights(layerIndex, projName, region);
        public bool IsCompatible(DotLLM.Core.Models.ModelConfig baseConfig) => true;
        public void Dispose() { Interlocked.Increment(ref Disposals); _inner.Dispose(); }
    }

    [Fact]
    public void Unload_WithALeaseHeld_DefersTheDisposal_UntilTheLastLeaseIsReleased_ExactlyOnce()
    {
        var adapter = new CountingAdapter("a");
        using var registry = new LoraAdapterRegistry((_, _) => adapter);
        registry.Load("a", "p");
        var first = registry.Acquire("a")!;
        var second = registry.Acquire("a")!;

        registry.Unload("a");
        Assert.Equal(0, adapter.Disposals);                         // two requests still run with it
        Assert.Null(registry.Get("a"));                             // the name is gone at once
        Assert.Null(registry.Acquire("a"));                         // a request after the unload gets no lease ...
        Assert.Throws<LoraAdapterNotFoundException>(() => LoraEndpoints.Resolve("a", NewState(registry)));   // ... and the route answers 400 not-found
        Assert.Null(first.Adapter.GetLayerWeights(0, "q_proj"));   // the held adapter is intact (no throw)

        first.Dispose();
        first.Dispose();                                            // idempotent: must not release the second lease's hold
        Assert.Equal(0, adapter.Disposals);
        second.Dispose();
        Assert.Equal(1, adapter.Disposals);                         // the last lease disposed it
        registry.Dispose();
        Assert.Equal(1, adapter.Disposals);                         // exactly once
        Assert.Throws<ObjectDisposedException>(() => adapter.GetLayerWeights(0, "q_proj"));   // and a stray reference fails loudly, never "no weights"
    }

    [Fact]
    public void Unload_WithoutALease_DisposesAtOnce_AndRegistryDispose_DefersLeasedAdapters()
    {
        var a = new CountingAdapter("a");
        var b = new CountingAdapter("b");
        var registry = new LoraAdapterRegistry((n, _) => n == "a" ? a : b);
        registry.Load("a", "p");
        registry.Load("b", "p");

        registry.Unload("a");
        Assert.Equal(1, a.Disposals);                                // nothing held it

        var lease = registry.Acquire("b")!;
        registry.Dispose();                                          // shutdown / model swap while a request runs on b
        Assert.Equal(0, b.Disposals);
        lease.Dispose();
        Assert.Equal(1, b.Disposals);
    }

    [Fact]
    public void Resolve_OnAModelThatCannotApplyAdapters_LeavesNoLeaseHeld()
    {
        var adapter = new CountingAdapter("x");
        using var registry = new LoraAdapterRegistry((_, _) => adapter);
        registry.Load("x", "p");
        var state = NewState(registry);
        state.Model = new NoLoraModel();
        Assert.Throws<LoraNotSupportedException>(() => LoraEndpoints.Resolve("x", state));
        Assert.Equal(0, registry.LeaseCount("x"));
        registry.Unload("x");
        Assert.Equal(1, adapter.Disposals);                          // no leaked lease kept it alive
    }

    private sealed class NoLoraModel : DotLLM.Core.Models.IModel
    {
        public DotLLM.Core.Models.ModelConfig Config => new()
        {
            VocabSize = 8, NumLayers = 1, NumAttentionHeads = 1, NumKvHeads = 1, HiddenSize = 4, IntermediateSize = 8, HeadDim = 4,
            MaxSequenceLength = 16, Architecture = DotLLM.Core.Configuration.Architecture.Llama,
        };
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => false;
        public DotLLM.Core.Tensors.ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public DotLLM.Core.Tensors.ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, DotLLM.Core.Attention.IKvCache? kv) => throw new NotSupportedException();
        public void Dispose() { }
    }

    /// <summary>
    /// The adapter is admitted against the model the request was ADMITTED for (the view), not whichever is live by then (#2135): live state here has no model (it would accept
    /// anything), the admitted view's model cannot apply adapters, so the request is refused with lora_not_supported, never run as that model's base.
    /// </summary>
    [Fact]
    public void Resolve_WithAnAdmittedView_AdmitsAgainstTheAdmittedModel_NotTheLiveOne()
    {
        using var registry = new LoraAdapterRegistry((n, p) => NewSyntheticAdapter(n));
        registry.Load("present", "p");
        var state = NewState(registry);   // no live model
        using (var live = LoraEndpoints.Resolve("present", state)) Assert.NotNull(live);
        var view = new ServerState.ModelView("admitted", null, null, null, new NoLoraModel(), null, state.Options, null);
        Assert.Throws<DotLLM.Core.Lora.LoraNotSupportedException>(() => LoraEndpoints.Resolve("present", state, view));
        Assert.Equal(0, registry.LeaseCount("present"));   // the refusal left no lease held
    }

    [Fact]
    public void Resolve_NoRegistry_ThrowsForNonNullName()
    {
        var state = NewState(registry: null);
        Assert.Throws<LoraAdapterNotFoundException>(
            () => { LoraEndpoints.Resolve("anything", state); });
    }

    // ── Registry round-trip semantics ───────────────────────────────────

    [Fact]
    public void Registry_LoadListUnload_RoundTrip()
    {
        using var registry = new LoraAdapterRegistry((n, p) => NewSyntheticAdapter(n));
        Assert.Empty(registry.List());

        registry.Load("a", "p");
        registry.Load("b", "p");
        var listed = registry.List();
        Assert.Contains("a", listed);
        Assert.Contains("b", listed);
        Assert.Equal(2, listed.Count);

        registry.Unload("a");
        listed = registry.List();
        Assert.DoesNotContain("a", listed);
        Assert.Contains("b", listed);
    }

    [Fact]
    public void Registry_DuplicateLoad_Throws()
    {
        using var registry = new LoraAdapterRegistry((n, p) => NewSyntheticAdapter(n));
        registry.Load("dup", "p");
        Assert.Throws<InvalidOperationException>(() => registry.Load("dup", "p"));
    }

    // ── Admin gating ────────────────────────────────────────────────────

    [Fact]
    public void AdminFlag_DefaultsToFalse()
    {
        var opts = new ServerOptions { Model = "x" };
        Assert.False(opts.AllowLoraAdminApi);
    }

    [Fact]
    public void AdminFlag_HonoursOptInTrue()
    {
        var opts = new ServerOptions { Model = "x", AllowLoraAdminApi = true };
        Assert.True(opts.AllowLoraAdminApi);
    }
}
