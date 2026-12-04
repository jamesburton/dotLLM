using System.Text;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Server.ChunkCache;
using DotLLM.Tests.Unit.Server.ChunkCache;
using Microsoft.AspNetCore.Builder;
using Xunit;

namespace DotLLM.Tests.Unit.Server;

/// <summary>
/// #2143 on the wire: a request that names a registry adapter holds a lease for as long as it runs, so <c>DELETE /v1/lora/{name}</c> while it is in flight
/// removes the name at once (a new request gets 400 not-found) but disposes the adapter only when that request releases its lease: after a normal end, a
/// streamed end, a client disconnect, or an exception. Determinism: the adapter is a gate inside the model's forward (the CPU model calls
/// <see cref="ILoraAdapter.GetLayerWeights"/> per adapted site), so "in flight" is a state the test waits for, never a sleep.
/// </summary>
[Collection(ChunkCacheServerCollection.Name)]
public sealed class LoraLeaseHttpTests : IAsyncLifetime
{
    private static readonly TimeSpan Wait = TimeSpan.FromMinutes(2);   // a hang guard, not a timing assumption: every wait below is for an event
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-lora-lease-" + Guid.NewGuid().ToString("N")[..12]);
    private ChunkCacheTestServer _server = null!;
    private readonly List<GatedAdapter> _gated = [];
    private readonly ManualResetEventSlim _aborted = new(false);   // set when the server observes any request's client going away   // every gate is opened before the server stops, so a failed assertion never leaves a request blocked

    public async Task InitializeAsync()
    {
        string gguf = ChunkCacheTestServer.WriteModel(Path.Combine(_dir, "tiny.gguf"));
        _server = await ChunkCacheTestServer.StartAsync(gguf, ChunkCacheOptions.Disabled, paged: false,
            customize: o => o with { AllowLoraAdminApi = true },
            // Lets the disconnect test wait until the SERVER has seen the client go (RequestAborted), instead of racing it.
            configure: app => app.Use(async (ctx, next) =>
            {
                using var _ = ctx.RequestAborted.Register(() => _aborted.Set());
                await next(ctx);
            }));
    }

    public async Task DisposeAsync()
    {
        foreach (var g in _gated) g.Gate.Set();
        await _server.DisposeAsync();
        try { Directory.Delete(_dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>An adapter (no factors, so the output is the base model's) whose first <see cref="GetLayerWeights"/> after <see cref="Arm"/> blocks on a gate.</summary>
    private sealed class GatedAdapter(string name) : ILoraAdapter
    {
        private readonly LoraAdapter _inner = new(name, rank: 4, alpha: 8f, targetModules: ["q_proj"]);
        private int _armed;
        public readonly ManualResetEventSlim Entered = new(false);
        public readonly ManualResetEventSlim Gate = new(false);
        public volatile bool FailWhenReleased;
        public int Disposals;
        /// <summary>Reads of the factors after the adapter was disposed: a request whose lease was released before its last forward ran into one.</summary>
        public int UsedAfterDisposal;
        public void Arm() { Entered.Reset(); Gate.Reset(); Volatile.Write(ref _armed, 1); }
        public string Name => _inner.Name;
        public int Rank => _inner.Rank;
        public float Alpha => _inner.Alpha;
        public IReadOnlyList<string> TargetModules => _inner.TargetModules;
        public bool IsCompatible(ModelConfig baseConfig) => _inner.IsCompatible(baseConfig);
        public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights() => _inner.EnumerateWeights();
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any)
        {
            if (Interlocked.Exchange(ref _armed, 0) == 1)
            {
                Entered.Set();
                if (!Gate.Wait(Wait)) throw new TimeoutException("the test never opened the gate");
                if (FailWhenReleased) throw new InvalidOperationException("injected forward failure");
            }
            try { return _inner.GetLayerWeights(layerIndex, projName, region); }   // throws once disposed: the request must never get here after a disposal
            catch (ObjectDisposedException) { Interlocked.Increment(ref UsedAfterDisposal); throw; }
        }
        public void Dispose() { Interlocked.Increment(ref Disposals); _inner.Dispose(); }
    }

    private (LoraAdapterRegistry Registry, GatedAdapter Adapter) Register(string name)
    {
        var adapter = new GatedAdapter(name);
        _gated.Add(adapter);
        var registry = new LoraAdapterRegistry((_, _) => adapter);
        registry.Load(name, "synthetic");
        _server.State.LoraRegistry = registry;
        return (registry, adapter);
    }

    private static string Chat(string adapter, bool stream, int maxTokens = 4)
        => $$"""{"messages":[{"role":"user","content":"hi"}],"max_tokens":{{maxTokens}},"stream":{{(stream ? "true" : "false")}},"lora_adapter":"{{adapter}}"}""";

    private Task<(int Status, string Body)> Post(string path, string body) => _server.PostAsync(path, body);

    private static void Eventually(Func<bool> condition, string what) => Assert.True(SpinWait.SpinUntil(condition, Wait), what);

    [Theory]
    [InlineData("/v1/chat/completions", false)]
    [InlineData("/v1/chat/completions", true)]
    [InlineData("/v1/completions", false)]
    [InlineData("/v1/completions", true)]
    public async Task Unload_WhileARequestIsInFlight_RefusesNewRequests_AndDisposesOnlyAfterTheRequestEnds(string route, bool stream)
    {
        var (registry, adapter) = Register("a");
        string body = route.Contains("chat", StringComparison.Ordinal)
            ? Chat("a", stream)
            : $$"""{"prompt":"hi","max_tokens":4,"stream":{{(stream ? "true" : "false")}},"lora_adapter":"a"}""";

        adapter.Arm();
        var inFlight = Post(route, body);
        Assert.True(adapter.Entered.Wait(Wait), "the request never reached the model's forward");
        Assert.Equal(1, registry.LeaseCount("a"));                                   // the request holds its lease

        using (var del = await _server.Http.DeleteAsync("/v1/lora/a")) Assert.Equal(200, (int)del.StatusCode);
        Assert.Equal(0, adapter.Disposals);                                          // deferred: the request still runs with it
        var (refused, refusedBody) = await Post(route, body);                        // a request after the unload ...
        Assert.Equal(400, refused);                                                  // ... is refused (not found), never served as the base model
        Assert.Contains("is not loaded", refusedBody);

        adapter.Gate.Set();
        var (status, text) = await inFlight;
        Assert.True(status == 200, $"the in-flight request must complete with its adapter, got {status}: {text}");
        Eventually(() => Volatile.Read(ref adapter.Disposals) == 1, "the adapter was not disposed after the last lease was released");
        Assert.Equal(0, adapter.UsedAfterDisposal);                                  // a streamed 200 sends its headers early: this is what shows no forward lost it
        registry.Dispose();
        Assert.Equal(1, adapter.Disposals);                                          // exactly once
    }

    [Fact]
    public async Task AForwardThatThrows_ReleasesItsLease()
    {
        var (registry, adapter) = Register("a");
        adapter.FailWhenReleased = true;
        adapter.Arm();
        var inFlight = Post("/v1/chat/completions", Chat("a", stream: false));
        Assert.True(adapter.Entered.Wait(Wait));
        Assert.Equal(1, registry.LeaseCount("a"));
        adapter.Gate.Set();
        var (status, _) = await inFlight;
        Assert.NotEqual(200, status);
        Eventually(() => registry.LeaseCount("a") == 0, "a failed request kept its lease");
        registry.Unload("a");
        Assert.Equal(1, adapter.Disposals);                                          // nothing held it any more: disposed at once
        Assert.Equal(0, adapter.UsedAfterDisposal);
    }

    [Fact]
    public async Task AClientThatDisconnectsMidStream_ReleasesItsLease()
    {
        var (registry, adapter) = Register("a");
        adapter.Arm();
        using var cts = new CancellationTokenSource();
        using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
        {
            Content = new StringContent(Chat("a", stream: true, maxTokens: 64), Encoding.UTF8, "application/json"),
        };
        var send = _server.Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cts.Token);
        Assert.True(adapter.Entered.Wait(Wait));
        Assert.Equal(1, registry.LeaseCount("a"));

        registry.Unload("a");                                                        // unloaded while the request is in its forward ...
        _aborted.Reset();
        cts.Cancel();                                                                // ... and then the client goes away
        try { using var _ = await send; } catch (OperationCanceledException) { } catch (HttpRequestException) { }
        Assert.True(_aborted.Wait(Wait), "the server never observed the disconnect");   // RequestAborted has fired: a lease tied to it would be gone now
        Assert.Equal(0, adapter.Disposals);                                          // the request is still in its forward: its lease holds
        adapter.Gate.Set();
        Eventually(() => Volatile.Read(ref adapter.Disposals) == 1, "a disconnected request never released its lease");
        Assert.Equal(0, adapter.UsedAfterDisposal);                                  // released only after its last forward, not on the cancel
    }
}
