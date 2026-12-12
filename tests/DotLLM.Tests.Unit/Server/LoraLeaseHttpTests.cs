using System.Text;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Engine.Scheduler;
using DotLLM.Server.ChunkCache;
using DotLLM.Tests.Unit.Server.ChunkCache;
using Microsoft.AspNetCore.Builder;
using Xunit;

namespace DotLLM.Tests.Unit.Server;

/// <summary>#2143 lease tests on the generator path (single-slot prefix cache: no scheduler; every request runs under the request gate).</summary>
[Collection(ChunkCacheServerCollection.Name)]
public sealed class LoraLeaseHttpTests : LoraLeaseHttpTestsBase
{
    /// <inheritdoc/>
    protected override bool Scheduled => false;
}

/// <summary>
/// The same lease tests on a server that binds the continuous-batch scheduler (paged KV): the request runs on the scheduler's thread, and the handler can
/// return (a cancelled stream) while that thread is still inside the sequence's forward. The scheduler's own lease must keep the adapter alive until it
/// retires the sequence.
/// </summary>
[Collection(ChunkCacheServerCollection.Name)]
public sealed class LoraLeaseSchedulerHttpTests : LoraLeaseHttpTestsBase
{
    /// <inheritdoc/>
    protected override bool Scheduled => true;
}

/// <summary>
/// #2143 on the wire: a request that names a registry adapter holds a lease for as long as it runs, so <c>DELETE /v1/lora/{name}</c> while it is in flight
/// removes the name at once (a new request gets 400 not-found) but disposes the adapter only when that request releases its lease: after a normal end, a
/// streamed end, a client disconnect, or an exception. Determinism: the adapter is a gate inside the model's forward (the CPU model calls
/// <see cref="ILoraAdapter.GetLayerWeights"/> per adapted site), so "in flight" is a state the test waits for, never a sleep.
/// </summary>
public abstract class LoraLeaseHttpTestsBase : IAsyncLifetime
{
    private static readonly TimeSpan Wait = TimeSpan.FromMinutes(2);   // a hang guard, not a timing assumption: every wait below is for an event
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-lora-lease-" + Guid.NewGuid().ToString("N")[..12]);
    private ChunkCacheTestServer _server = null!;
    private readonly List<GatedAdapter> _gated = [];   // every gate is opened before the server stops, so a failed assertion never leaves a request blocked
    private readonly ManualResetEventSlim _aborted = new(false);   // set when the server observes any request's client going away
    private readonly ManualResetEventSlim _handlerReturned = new(false);   // set when a request's pipeline (its handler, so its own lease) has returned
    private long _submittedBefore;

    /// <summary>True: a paged server whose scheduler runs every request; false: the generator path.</summary>
    protected abstract bool Scheduled { get; }

    /// <summary>The in-flight request's leases: the handler's, plus the scheduler's own on the scheduled path.</summary>
    private int LeasesInFlight => Scheduled ? 2 : 1;

    public async Task InitializeAsync()
    {
        string gguf = ChunkCacheTestServer.WriteModel(Path.Combine(_dir, "tiny.gguf"));
        _server = await ChunkCacheTestServer.StartAsync(gguf, ChunkCacheOptions.Disabled, paged: Scheduled,
            customize: o => o with { AllowLoraAdminApi = true },
            // Lets the disconnect test wait until the SERVER has seen the client go (RequestAborted), and until the handler has returned, instead of racing them.
            configure: app => app.Use(async (ctx, next) =>
            {
                using var _ = ctx.RequestAborted.Register(() => _aborted.Set());
                try { await next(ctx); }
                finally { _handlerReturned.Set(); }
            }));
        Assert.Equal(Scheduled, _server.State.Scheduler is not null);
        _submittedBefore = Submitted;
    }

    public async Task DisposeAsync()
    {
        foreach (var g in _gated) g.Gate.Set();
        await _server.DisposeAsync();
        try { Directory.Delete(_dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private long Submitted => _server.State.Scheduler?.Inner is ContinuousBatchScheduler s ? s.TotalSubmitted : 0;

    /// <summary>The request really took the path this class is about (a scheduled request that fell back to the generator would make the scheduler tests vacuous).</summary>
    private void AssertPathTaken()
    {
        if (Scheduled) Assert.True(Submitted > _submittedBefore, "the request did not go through the scheduler");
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

    private static string Body(string route, string adapter, bool stream, int maxTokens = 4) => route.Contains("chat", StringComparison.Ordinal)
        ? Chat(adapter, stream, maxTokens)
        : $$"""{"prompt":"hi","max_tokens":{{maxTokens}},"stream":{{(stream ? "true" : "false")}},"lora_adapter":"{{adapter}}"}""";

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
        string body = Body(route, "a", stream);

        adapter.Arm();
        var inFlight = Post(route, body);
        Assert.True(adapter.Entered.Wait(Wait), "the request never reached the model's forward");
        Assert.Equal(LeasesInFlight, registry.LeaseCount("a"));                      // the request holds its lease (and the scheduler its own)
        AssertPathTaken();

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
        Assert.Equal(LeasesInFlight, registry.LeaseCount("a"));
        AssertPathTaken();
        adapter.Gate.Set();
        var (status, _) = await inFlight;
        Assert.NotEqual(200, status);
        Eventually(() => registry.LeaseCount("a") == 0, "a failed request kept its lease");
        registry.Unload("a");
        Assert.Equal(1, adapter.Disposals);                                          // nothing held it any more: disposed at once
        Assert.Equal(0, adapter.UsedAfterDisposal);
    }

    /// <summary>
    /// The adapter is unloaded while the request is inside its forward, then the client disconnects. On the scheduled path the cancellation completes the
    /// request's task at once and the handler returns (releasing its own lease) while the scheduler thread is still inside the forward: the test waits for
    /// exactly that state, and the adapter must still be alive (the scheduler's lease). On the generator path the handler cannot return before the forward.
    /// </summary>
    [Theory]
    [InlineData("/v1/chat/completions")]
    [InlineData("/v1/completions")]
    public async Task AClientThatDisconnectsMidStream_ReleasesItsLease_OnlyAfterTheForward(string route)
    {
        var (registry, adapter) = Register("a");
        adapter.Arm();
        using var cts = new CancellationTokenSource();
        using var request = new HttpRequestMessage(HttpMethod.Post, route)
        {
            Content = new StringContent(Body(route, "a", stream: true, maxTokens: 64), Encoding.UTF8, "application/json"),
        };
        var send = _server.Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cts.Token);
        Assert.True(adapter.Entered.Wait(Wait));
        Assert.Equal(LeasesInFlight, registry.LeaseCount("a"));
        AssertPathTaken();

        registry.Unload("a");                                                        // unloaded while the request is in its forward ...
        _aborted.Reset();
        _handlerReturned.Reset();
        cts.Cancel();                                                                // ... and then the client goes away
        try { using var _ = await send; } catch (OperationCanceledException) { } catch (HttpRequestException) { }
        Assert.True(_aborted.Wait(Wait), "the server never observed the disconnect");   // RequestAborted has fired: a lease tied to it would be gone now
        if (Scheduled)
            Assert.True(_handlerReturned.Wait(Wait), "the scheduled handler did not return on the disconnect");   // the handler's lease is released now
        Assert.Equal(0, adapter.Disposals);                                          // the request is still in its forward: a lease holds
        adapter.Gate.Set();
        Eventually(() => Volatile.Read(ref adapter.Disposals) == 1, "a disconnected request never released its lease");
        Assert.Equal(0, adapter.UsedAfterDisposal);                                  // released only after its last forward, not on the cancel
    }
}
