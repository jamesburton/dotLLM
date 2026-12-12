using System.Globalization;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Scheduler;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.Engine.Scheduler;

/// <summary>
/// The scheduler's adapter lease (#2143). A scheduled request's task can complete (cancellation callback) while the scheduler thread is still inside
/// that sequence's forward, so the caller's lease cannot be what keeps the adapter alive: the scheduler takes its OWN lease at Submit
/// (<see cref="LoraAdapterLease.Share"/>) and releases it on its own thread when it retires the sequence. Each retirement path releases it exactly once;
/// preemption and a prefill/decode handoff keep it. Counts come from the registry (every lease, shared or acquired, is one count), and the stub model
/// records any forward that ran with a disposed adapter. Gates, no timing.
/// </summary>
public sealed class ContinuousBatchSchedulerAdapterLeaseTests : IDisposable
{
    private const int Vocab = 16, Layers = 1, KvHeads = 1, HeadDim = 4, BlockSize = 4, MaxSeq = 64, Emit = 5;
    private const string Name = "a";
    private readonly List<TrackingAdapter> _adapters = [];
    private readonly LoraAdapterRegistry _registry;
    private static readonly Func<ModelConfig, int, IKvCache> Kvf = (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg), size);

    public ContinuousBatchSchedulerAdapterLeaseTests()
    {
        _registry = new LoraAdapterRegistry((n, _) => { var a = new TrackingAdapter(n); _adapters.Add(a); return a; });
        _registry.Load(Name, "p");
    }

    public void Dispose() => _registry.Dispose();

    private TrackingAdapter Adapter => _adapters.Single();

    private static InferenceRequest Request(LoraAdapterLease? lease, int maxTokens = 3, RequestPriority priority = RequestPriority.Normal) => new()
    {
        TokenIds = [1, 2, 3, 4],
        Options = new InferenceOptions { Temperature = 0f, MaxTokens = maxTokens },
        AdapterLease = lease,
        Priority = priority,
    };

    private static void Drive(IBatchScheduler s)
    {
        for (int i = 0; i < 1000 && !s.IsIdle; i++) s.Step();
        Assert.True(s.IsIdle);
    }

    /// <summary>Completion: the scheduler holds its own lease while the request runs and releases it once.</summary>
    [Fact]
    public async Task Completion_ReleasesTheSchedulersLease_ExactlyOnce()
    {
        var model = new LeaseStub();
        using var scheduler = new ContinuousBatchScheduler(model, new StubTokenizer(), Kvf, new ContinuousBatchSchedulerOptions());
        var callerLease = _registry.Acquire(Name)!;
        var h = scheduler.Submit(Request(callerLease));
        Assert.Equal(2, _registry.LeaseCount(Name));                     // the caller's and the scheduler's

        Drive(scheduler);
        var r = await h.Completion;

        Assert.Equal(3, r.GeneratedTokenCount);
        Assert.True(model.AdapterForwards >= 3, "the adapter rode the forwards");
        Assert.Equal(1, _registry.LeaseCount(Name));                      // exactly once: the caller's is still counted
        callerLease.Dispose();
        _registry.Unload(Name);
        Assert.Equal(1, Adapter.Disposals);
        Assert.Equal(0, model.UsedAfterDisposal);
    }

    /// <summary>
    /// The review's hazard: the caller cancels (a client disconnect) while the scheduler thread is inside that sequence's forward; the cancellation callback
    /// completes the task, the caller releases its lease and the adapter is unloaded. The adapter must survive until the forward ends; the sweep on the
    /// scheduler thread then releases the last lease and disposes it. No forward ran with a disposed adapter.
    /// </summary>
    [Fact]
    public async Task CancelDuringAForward_UnloadAndCallerRelease_DoNotDisposeTheAdapter_UntilTheSchedulerRetiresTheSequence()
    {
        var model = new LeaseStub { GateOnForward = 1 };   // the first decode forward
        using var scheduler = new ContinuousBatchScheduler(model, new StubTokenizer(), Kvf, new ContinuousBatchSchedulerOptions());
        using var cts = new CancellationTokenSource();
        var callerLease = _registry.Acquire(Name)!;
        var h = scheduler.Submit(Request(callerLease, maxTokens: 8), cts.Token);

        var loop = Task.Run(() => { scheduler.Step(); });   // prefill (forward 0), then decode (forward 1: gated)
        Assert.True(model.Entered.Wait(TimeSpan.FromSeconds(30)), "the decode forward was not reached");

        cts.Cancel();                                                     // the callback completes the task now, mid-forward
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => h.Completion);
        callerLease.Dispose();                                            // the handler's using ends
        _registry.Unload(Name);                                           // DELETE /v1/lora/a
        Assert.Equal(0, Adapter.Disposals);                               // the scheduler's lease still holds it

        model.Release.Set();
        await loop;
        Assert.Equal(0, Adapter.Disposals);                               // nothing released inside the step that ran the forward
        scheduler.Step();                                                 // the sweep retires it, on this (the scheduler's) thread
        Assert.Equal(1, Adapter.Disposals);
        Assert.Equal(0, model.UsedAfterDisposal);
        Assert.True(scheduler.IsIdle);
    }

    /// <summary>
    /// A cancel that lands during the PREFILL forward: the step's own thread then moves the sequence to decoding over the callback's state write. The sweep
    /// still retires it at the next step (no further forward runs with its adapter) and releases its lease.
    /// </summary>
    [Fact]
    public async Task CancelDuringThePrefill_IsRetiredAtTheNextSweep_WithoutAnotherForward()
    {
        var model = new LeaseStub { GateOnForward = 0 };
        using var scheduler = new ContinuousBatchScheduler(model, new StubTokenizer(), Kvf,
            new ContinuousBatchSchedulerOptions());
        using var cts = new CancellationTokenSource();
        using var callerLease = _registry.Acquire(Name)!;
        var h = scheduler.Submit(Request(callerLease, maxTokens: 8), cts.Token);

        var loop = Task.Run(() => scheduler.StepPrefill());
        Assert.True(model.Entered.Wait(TimeSpan.FromSeconds(30)));
        cts.Cancel();
        model.Release.Set();
        await loop;
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => h.Completion);
        Assert.Equal(2, _registry.LeaseCount(Name));                      // not released in the callback, nor by the prefill step

        scheduler.Step();
        Assert.Equal(1, model.AdapterForwards);                           // only the prefill: no decode ran for a cancelled request
        Assert.Equal(1, _registry.LeaseCount(Name));
        Assert.True(scheduler.IsIdle);
    }

    /// <summary>Cancelled while queued: dropped at admission, its lease released there.</summary>
    [Fact]
    public async Task CancelWhileQueued_ReleasesTheLease_AtAdmission()
    {
        var model = new LeaseStub();
        using var scheduler = new ContinuousBatchScheduler(model, new StubTokenizer(), Kvf, new ContinuousBatchSchedulerOptions());
        using var cts = new CancellationTokenSource();
        using var callerLease = _registry.Acquire(Name)!;
        var h = scheduler.Submit(Request(callerLease), cts.Token);
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => h.Completion);
        Assert.Equal(2, _registry.LeaseCount(Name));

        scheduler.Step();
        Assert.Equal(1, _registry.LeaseCount(Name));
        Assert.Equal(0, model.AdapterForwards);
    }

    /// <summary>A forward that throws (prefill or decode) fails the request and releases the lease once.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public async Task AFailingForward_ReleasesTheLease_ExactlyOnce(int failingForward)
    {
        var model = new LeaseStub { ThrowOnForward = failingForward };
        using var scheduler = new ContinuousBatchScheduler(model, new StubTokenizer(), Kvf, new ContinuousBatchSchedulerOptions());
        using var callerLease = _registry.Acquire(Name)!;
        var h = scheduler.Submit(Request(callerLease));
        Drive(scheduler);
        await Assert.ThrowsAsync<InvalidOperationException>(() => h.Completion);
        Assert.Equal(1, _registry.LeaseCount(Name));
    }

    /// <summary>
    /// A refusal at Submit (an adapter the batched forward cannot carry; a disposed scheduler) releases the lease Submit took; a caller lease that was already
    /// released cannot be shared (no lease on a possibly disposed adapter).
    /// </summary>
    [Fact]
    public void ARefusalAtSubmit_ReleasesTheLeaseItTook()
    {
        var model = new LeaseStub { RefuseBatched = true };
        var scheduler = new ContinuousBatchScheduler(model, new StubTokenizer(), Kvf, new ContinuousBatchSchedulerOptions());
        var callerLease = _registry.Acquire(Name)!;
        Assert.Throws<LoraNotSupportedException>(() => scheduler.Submit(Request(callerLease)));
        Assert.Equal(1, _registry.LeaseCount(Name));

        scheduler.Dispose();
        Assert.Throws<ObjectDisposedException>(() => scheduler.Submit(Request(callerLease)));
        Assert.Equal(1, _registry.LeaseCount(Name));

        callerLease.Dispose();
        Assert.Throws<ObjectDisposedException>(() => new ContinuousBatchScheduler(new LeaseStub(), new StubTokenizer(), Kvf).Submit(Request(callerLease)));
        Assert.Equal(0, _registry.LeaseCount(Name));
    }

    /// <summary>Disposing the scheduler (after its loop stopped) releases the lease of every active and every queued sequence, once.</summary>
    [Fact]
    public async Task Dispose_ReleasesTheLeasesOfActiveAndQueuedSequences()
    {
        var model = new LeaseStub();
        var scheduler = new ContinuousBatchScheduler(model, new StubTokenizer(), Kvf, new ContinuousBatchSchedulerOptions { MaxActiveSequences = 1 });
        using var callerLease = _registry.Acquire(Name)!;
        var active = scheduler.Submit(Request(callerLease, maxTokens: 8));
        var queued = scheduler.Submit(Request(callerLease, maxTokens: 8));
        scheduler.Step();
        Assert.Equal(1, scheduler.ActiveCount);
        Assert.Equal(1, scheduler.QueueDepth);
        Assert.Equal(3, _registry.LeaseCount(Name));

        scheduler.Dispose();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => active.Completion);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => queued.Completion);
        Assert.Equal(1, _registry.LeaseCount(Name));
    }

    /// <summary>A preempted sequence keeps its lease (it resumes by recompute with the same adapter) and releases it when it finally completes.</summary>
    [Fact]
    public async Task Preemption_KeepsTheLease_UntilTheResumedSequenceCompletes()
    {
        using var paged = new PagedKvCacheFactory(Layers, KvHeads, HeadDim, BlockSize, maxTotalTokens: 3 * BlockSize);
        var model = new LeaseStub();
        using var scheduler = new ContinuousBatchScheduler(model, new StubTokenizer(), (_, maxSeq) => paged.Create(maxSeq),
            new ContinuousBatchSchedulerOptions { MaxActiveSequences = 4, ReserveBlocksPerSequence = 3, EnablePreemption = true }, pagedPool: paged.Pool);
        using var callerLease = _registry.Acquire(Name)!;
        var low = scheduler.Submit(Request(callerLease, maxTokens: 6, priority: RequestPriority.Low));
        scheduler.Step();
        var high = scheduler.Submit(Request(null, maxTokens: 6, priority: RequestPriority.High));
        scheduler.Step();
        Assert.Equal(1L, scheduler.GetMetrics().PreemptionCount);
        Assert.Equal(SequenceState.Queued, low.State);
        Assert.Equal(2, _registry.LeaseCount(Name));                      // kept across the preemption

        Drive(scheduler);
        await high.Completion;
        Assert.Equal(6, (await low.Completion).GeneratedTokenCount);
        Assert.Equal(1, _registry.LeaseCount(Name));
        Assert.Equal(0, model.UsedAfterDisposal);
    }

    /// <summary>A prefill/decode handoff moves the lease with the sequence: held while the decode replica runs it, released once when it completes there.</summary>
    [Fact]
    public async Task DisaggregatedHandoff_MovesTheLease_WithTheSequence()
    {
        var prefill = new LeaseStub();
        var decode = new LeaseStub();
        using var scheduler = new DisaggregatedScheduler(prefill, decode, new StubTokenizer(), Kvf);
        using var callerLease = _registry.Acquire(Name)!;
        var h = scheduler.Submit(Request(callerLease, maxTokens: 4));

        scheduler.Step();                                                 // prefill, handoff, first decode
        Assert.Equal(1, scheduler.Decode.ActiveCount);
        Assert.Equal(2, _registry.LeaseCount(Name));
        Drive(scheduler);
        await h.Completion;
        Assert.True(prefill.AdapterForwards >= 1 && decode.AdapterForwards >= 1);
        Assert.Equal(1, _registry.LeaseCount(Name));
    }

    /// <summary>Share works after the name was unloaded (re-acquiring by name would not), counts in the registry, and fails on a released lease.</summary>
    [Fact]
    public void Share_AfterUnload_HoldsTheAdapter_AndAReleasedLeaseCannotShare()
    {
        var lease = _registry.Acquire(Name)!;
        _registry.Unload(Name);
        Assert.Null(_registry.Acquire(Name));
        var shared = lease.Share();
        lease.Dispose();
        Assert.Equal(0, Adapter.Disposals);
        Assert.Throws<ObjectDisposedException>(() => lease.Share());
        var again = shared.Share();
        shared.Dispose();
        Assert.Equal(0, Adapter.Disposals);
        again.Dispose();
        again.Dispose();
        Assert.Equal(1, Adapter.Disposals);

        // A lease not issued by a registry (an adapter the caller owns) shares through its own count.
        int released = 0;
        var own = new LoraAdapterLease(new TrackingAdapter("x"), () => released++);
        var s1 = own.Share();
        own.Dispose(); own.Dispose();
        Assert.Equal(0, released);
        s1.Dispose();
        Assert.Equal(1, released);
        Assert.Throws<ObjectDisposedException>(() => s1.Share());
    }

    // ── stubs ──

    /// <summary>An adapter that counts its disposals (the registry must dispose it once).</summary>
    private sealed class TrackingAdapter(string name) : ILoraAdapter
    {
        private int _disposals;
        public int Disposals => Volatile.Read(ref _disposals);
        public bool IsDisposed => Disposals > 0;
        public string Name => name;
        public int Rank => 1;
        public float Alpha => 1f;
        public IReadOnlyList<string> TargetModules => ["q_proj"];
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => null;
        public void Dispose() => Interlocked.Increment(ref _disposals);
    }

    /// <summary>
    /// A dense model whose every forward emits <see cref="Emit"/>, writes the KV rows (paged blocks are consumed), records whether its adapter was already
    /// disposed when the forward ended, and can block inside forward <see cref="GateOnForward"/> or throw on forward <see cref="ThrowOnForward"/>.
    /// </summary>
    private sealed unsafe class LeaseStub : IModel
    {
        private int _forwards;
        public int GateOnForward { get; init; } = -1;
        public int ThrowOnForward { get; init; } = -1;
        public bool RefuseBatched { get; init; }
        public ManualResetEventSlim Entered { get; } = new();
        public ManualResetEventSlim Release { get; } = new();
        public int UsedAfterDisposal;
        public int AdapterForwards;

        public ModelConfig Config => new()
        {
            VocabSize = Vocab, NumLayers = Layers, NumAttentionHeads = KvHeads, NumKvHeads = KvHeads, HiddenSize = HeadDim * KvHeads,
            IntermediateSize = HeadDim * 4, HeadDim = HeadDim, MaxSequenceLength = MaxSeq, Architecture = DotLLM.Core.Configuration.Architecture.Llama,
        };
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => true;

        public void RequireBatchedAdapterAcceptable(ILoraAdapter adapter)
        {
            if (RefuseBatched) throw new LoraNotSupportedException(GetType(), "test: the batched forward refuses adapters");
        }

        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => Core(t, p, null, null);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) => Core(t, p, kv, null);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? adapter) => Core(t, p, kv, adapter);

        private ITensor Core(ReadOnlySpan<int> tokens, ReadOnlySpan<int> positions, IKvCache? kv, ILoraAdapter? adapter)
        {
            int n = Interlocked.Increment(ref _forwards) - 1;
            if (adapter is not null) Interlocked.Increment(ref AdapterForwards);
            if (n == GateOnForward)
            {
                Entered.Set();
                if (!Release.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException("test gate never opened");
            }
            // The forward reads the adapter's factors throughout; a disposal before it ends is a use-after-free.
            if (adapter is TrackingAdapter ta && ta.IsDisposed) Interlocked.Increment(ref UsedAfterDisposal);
            if (n == ThrowOnForward) throw new InvalidOperationException("test: forward failed");

            int rows = tokens.Length;
            if (kv is not null)
            {
                int stride = KvHeads * HeadDim;
                long bytes = (long)rows * stride * sizeof(float);
                nint k = (nint)NativeMemory.AlignedAlloc((nuint)bytes, 64), v = (nint)NativeMemory.AlignedAlloc((nuint)bytes, 64);
                NativeMemory.Clear((void*)k, (nuint)bytes); NativeMemory.Clear((void*)v, (nuint)bytes);
                try
                {
                    for (int layer = 0; layer < Layers; layer++)
                        kv.Update(new TensorRef(rows, stride, DType.Float32, -1, k), new TensorRef(rows, stride, DType.Float32, -1, v), positions, layer);
                }
                finally { NativeMemory.AlignedFree((void*)k); NativeMemory.AlignedFree((void*)v); }
            }
            var logits = UnmanagedTensor.Allocate(new TensorShape(rows, Vocab), DType.Float32, -1);
            float* dst = (float*)logits.DataPointer;
            for (int i = 0; i < rows * Vocab; i++) dst[i] = -10f;
            for (int r = 0; r < rows; r++) dst[r * Vocab + Emit] = 10f;
            return logits;
        }

        public void Dispose() { }
    }

    private sealed class StubTokenizer : ITokenizer
    {
        public int VocabSize => Vocab;
        public int BosTokenId => 1;
        public int EosTokenId => -1;   // never stops on EOS: every request runs to its max_tokens
        public int[] Encode(string text) => [];
        public string Decode(ReadOnlySpan<int> ids) => string.Join(",", ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool stripBosSpace) => Decode(ids);
        public string DecodeToken(int id) => id.ToString(CultureInfo.InvariantCulture);
        public int CountTokens(string text) => 0;
    }
}
