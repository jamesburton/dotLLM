using System.Buffers;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Channels;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Constraints;
using DotLLM.Core.Diagnostics;
using DotLLM.Core.Models;
using DotLLM.Core.Sampling;
using DotLLM.Core.Tensors;
using DotLLM.Engine.Constraints;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.PromptCache;
using DotLLM.Engine.Samplers;
using DotLLM.Engine.Samplers.StopConditions;
using DotLLM.Telemetry;
using DotLLM.Tokenizers;

namespace DotLLM.Engine.Scheduler;

/// <summary>
/// Continuous-batching scheduler — MVP implementation.
/// </summary>
/// <remarks>
/// <para>This MVP performs <em>iteration-level</em> scheduling: every <see cref="Step"/> processes
/// admissions and one decode token across all active sequences. The KV-cache pool is shared
/// across sequences (via a caller-supplied factory such as <see cref="PagedKvCacheFactory"/>),
/// so sequences can be admitted as soon as blocks become free. Prefill and decode forwards fuse
/// across sequences into one <see cref="IModel.ForwardBatch"/> when the model supports it (Step 59),
/// and a request can stream its tokens as they are sampled (#1266) via
/// <see cref="ContinuousBatchSchedulerService.StreamAsync"/>.</para>
///
/// <para><b>What this MVP does NOT do</b> (deferred to follow-on roadmap steps):</para>
/// <list type="bullet">
///   <item>Chunked prefill. A long prompt is prefilled in a single forward pass during admission.
///   See <see cref="ContinuousBatchSchedulerOptions.MaxPrefillTokensPerStep"/> for the partial
///   admission cap that mitigates head-of-line blocking at admission time only.</item>
///   <item>Host-memory KV swap. When <see cref="ContinuousBatchSchedulerOptions.EnablePreemption"/>
///   is set, the scheduler preempts lower-priority active sequences under block pressure and
///   <em>recomputes</em> their KV-cache on resume (Step 59). CPU-offload of KV blocks (faster resume,
///   uses host RAM) is the remaining swap strategy.</item>
/// </list>
///
/// <para>Thread-safety: <see cref="Submit(InferenceRequest, CancellationToken)"/> may be called from any thread (queue is
/// <see cref="ConcurrentQueue{T}"/>). <see cref="Step"/> must be driven by a single thread —
/// typically the server's run-loop task.</para>
/// </remarks>
public sealed class ContinuousBatchScheduler : IBatchScheduler, IDisposable
{
    private readonly IModel _model;
    private readonly ITokenizer _tokenizer;
    private readonly Func<ModelConfig, int, IKvCache> _kvCacheFactory;
    private readonly ContinuousBatchSchedulerOptions _options;
    private readonly KvBlockPool? _pagedPool;
    private readonly PrefixTrieManager? _prefixCache;
    // True when the model carries per-sequence recurrent state the scheduler allocates and threads
    // (Mamba-3 / Qwen3-MoE-Hybrid GDN). Such models dispatch ALL forwards (even single-sequence) via
    // ForwardBatch — the only IModel entrypoint that carries the per-seq state — which both enables
    // batched recurrent decode/prefill and fixes cross-sequence corruption from a shared default state.
    private readonly bool _supportsThreadedState;

    /// <summary>Tokens of one prompt chunk when the host opted into scheduler-chunked prefill (#2575); 0 = a prompt prefills whole in one step.</summary>
    private readonly int _prefillChunk;

    /// <summary>Test hook: the resolved scheduler prefill chunk (0 = whole-prompt prefill).</summary>
    internal int PrefillChunkTokens => _prefillChunk;

    /// <summary>Test hook: the largest number of prompt tokens any single step forwarded (chunked or not).</summary>
    internal int MaxStepPrefillTokens { get; private set; }
    private long _cachedPromptTokens;
    private long _prefilledPromptTokens;

    // Priority-ordered queue. Element key is (-(int)Priority, submissionOrder), so the min-heap
    // pops the highest RequestPriority first (Critical < High < Normal < Low by enum value, negated)
    // and FIFO-orders among the same priority via submissionOrder ascending. PriorityQueue is not
    // thread-safe; Submit/Step both serialise mutations through _queueLock — the lock is uncontended
    // in the steady-state single-Step-loop pattern, and Submit happens once per request.
    private readonly PriorityQueue<SchedulerRequest, (int PriorityRank, long FairTag, long Order)> _pendingQueue = new();
    private readonly Lock _queueLock = new();
    private readonly List<SchedulerRequest> _active = new();

    // Start-time fair-queuing (SFQ) state, all guarded by _queueLock. _keyFinishTag holds each fairness
    // key's running cumulative cost (finish tag); _virtualTime is the virtual clock advanced to the
    // start tag of the most-recently-admitted request. Only used when _options.EnableFairness. See
    // ContinuousBatchSchedulerOptions.EnableFairness for the algorithm.
    private readonly Dictionary<string, long> _keyFinishTag = new();
    private long _virtualTime;
    private const string AnonymousFairnessKey = "\0anonymous";

    // Per-API-key cumulative generated-token accounting (observability). Updated once per completed
    // request that carries an ApiKey, under _keyTokensLock; snapshot via GetPerKeyTokenUsage(). Also
    // emitted to the EngineTelemetry.TokensByKey counter (zero-overhead when no listener).
    private readonly Dictionary<string, long> _keyTokensServed = new();
    private readonly Lock _keyTokensLock = new();

    // Reusable scratch for batched decode (Step 59). Cleared/refilled each Step; persisted as
    // fields to avoid per-iteration allocation on the decode hot path. _decodeReady holds the
    // active decoders that passed the capacity gate; _decodeBatch is the ForwardBatch request
    // list; _decodeTokens/_decodePositions back each request's 1-element TokenIds/Positions.
    private readonly List<SchedulerRequest> _decodeReady = new();
    private readonly List<SequenceForwardRequest> _decodeBatch = new();
    private int[] _decodeTokens = Array.Empty<int>();
    private int[] _decodePositions = Array.Empty<int>();

    // Reusable scratch for batched prefill (Step 59, follow-up to batched decode). The admission
    // loop prepares each newly-admitted (non-resuming) sequence — KV-cache alloc + prefix seeding +
    // forward-token range — WITHOUT forwarding, collecting them in _prefillReady; after the loop a
    // single fused ForwardBatch runs over all of them when the model is stateless and ≥2 are pending.
    // _prefillBatch is the ForwardBatch request list; _prefillPositions packs every pending prefill's
    // contiguous position range (forwardStart .. forwardStart+forwardLen-1) so each request can hand
    // ForwardBatch a stable slice without per-sequence allocation.
    private readonly List<PendingPrefill> _prefillReady = new();

    // Recurrent prefix reuse (scheduler-level counterpart of TextGenerator's single-slot cache). Entries are independent
    // snapshots (KV prefix copy + recurrent state copy), so any number of concurrent sequences can restore from one.
    // Touched only from Step (single thread). Most-recently-used first.
    private readonly List<RecurrentPrefixEntry> _recurrentPrefixes = new();
    private int[]? _recurrentPrefixLastPrompt;
    private int? _recurrentPrefixLastSuffixBoundary;

    /// <summary>Recurrent prefix snapshots currently held. Read only from the thread that drives <see cref="Step"/>.</summary>
    internal int RecurrentPrefixEntryCount => _recurrentPrefixes.Count;   // _recurrentPrefixLastPrompt's generation-prompt boundary (issue #1093)

    // Slot recycling for the recurrent-prefix path: a hybrid model's per-sequence state + KV are device allocations that cost
    // ~25 ms per request on Vulkan (more than the prefill they enable reuse of). Released slots are kept (dirty) and handed
    // to the next admission; a restore overwrites the state, a miss re-zeroes it. Touched only from Step.
    private const int SlotPoolCapacity = 8;
    private const int KvSizeGranularity = 128;
    private readonly Stack<IRecurrentSequenceState> _statePool = new();
    private readonly List<IKvCache> _kvPool = new();

    private bool RecyclesSlots =>
        _prefixCache is null && _options.RecurrentPrefixCacheEntries > 0 && _supportsThreadedState && _model.SupportsSequencePrefixSnapshot;

    /// <summary>Shortest shared prefix worth a snapshot; matches <c>TextGenerator.RecurrentPrefixMinTokens</c>.</summary>
    public const int RecurrentPrefixMinTokens = 16;

    private sealed class RecurrentPrefixEntry(int[] tokens, IDisposable snapshot, long useClock) : IDisposable
    {
        public int[] Tokens { get; } = tokens;
        public IDisposable Snapshot { get; } = snapshot;
        /// <summary>The scheduler's token clock at the entry's capture or last hit (<see cref="PrefixRetention"/>, #1654).</summary>
        public long LastUseClock { get; set; } = useClock;
        public void Dispose() => Snapshot.Dispose();
    }
    private long _recurrentPrefixTokenClock;   // prompt tokens admitted through ResolveRecurrentPrefix: the own-length clock (#1654)
    private readonly List<SequenceForwardRequest> _prefillBatch = new();
    private int[] _prefillPositions = Array.Empty<int>();

    private long _submissionCounter;
    // Number of preemptions performed (Step 59 advanced scheduling). Incremented when a lower-priority
    // active sequence is evicted under block pressure to admit a higher-priority request; the victim is
    // re-queued and resumes via recompute (see TryPreemptForPressure). Surfaced via GetMetrics().
    private long _preemptionCount;
    private bool _disposed;

    /// <summary>Number of sequences ever submitted to this scheduler.</summary>
    public long TotalSubmitted => Interlocked.Read(ref _submissionCounter);

    /// <inheritdoc/>
    public int ActiveCount => _active.Count;

    /// <inheritdoc/>
    public int QueueDepth
    {
        get { lock (_queueLock) { return _pendingQueue.Count; } }
    }

    /// <inheritdoc/>
    public bool IsIdle
    {
        get { lock (_queueLock) { return _active.Count == 0 && _pendingQueue.Count == 0; } }
    }

    /// <summary>
    /// Creates a new continuous-batch scheduler.
    /// </summary>
    /// <param name="model">The transformer model to run. Forward is invoked once per active
    /// sequence per <see cref="Step"/>.</param>
    /// <param name="tokenizer">Tokenizer for decoding generated tokens into the final response text.</param>
    /// <param name="kvCacheFactory">Factory returning a fresh per-sequence KV-cache. For paged
    /// caching, pass <see cref="PagedKvCacheFactory.Create(int)"/> wrapped in a delegate.</param>
    /// <param name="options">Optional scheduler options.</param>
    /// <param name="pagedPool">Optional reference to the underlying paged-block pool. When provided,
    /// admission uses pool free-block count for capacity gating in addition to
    /// <see cref="ContinuousBatchSchedulerOptions.MaxActiveSequences"/>.</param>
    /// <param name="prefixCache">Optional cross-request prefix cache. When provided, admission
    /// seeds new KV-caches from the trie and routes completions back to it (Step 37).</param>
    public ContinuousBatchScheduler(
        IModel model,
        ITokenizer tokenizer,
        Func<ModelConfig, int, IKvCache> kvCacheFactory,
        ContinuousBatchSchedulerOptions? options = null,
        KvBlockPool? pagedPool = null,
        PrefixTrieManager? prefixCache = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(kvCacheFactory);
        _model = model;
        _tokenizer = tokenizer;
        _kvCacheFactory = kvCacheFactory;
        _options = options ?? new ContinuousBatchSchedulerOptions();
        _pagedPool = pagedPool;
        _prefixCache = prefixCache;
        _supportsThreadedState = model.SupportsThreadedSequenceState;
        // DOTLLM_SCHED_CHUNKED_PREFILL: 0 makes the scheduler prefill a long prompt in one step again on a host that opted into chunked prefill (IModel.SupportsSchedulerChunkedPrefill; nemochonk Vulkan): a running decode stream is then held for the whole prompt. Default on.
        _prefillChunk = _supportsThreadedState && model.SupportsSchedulerChunkedPrefill && model.PreferredPrefillChunkTokens > 0
            && Environment.GetEnvironmentVariable("DOTLLM_SCHED_CHUNKED_PREFILL") != "0"
            ? AlignPrefillChunk(_options.MaxPrefillTokensPerStep, model.PreferredPrefillChunkTokens)
            : 0;
    }

    /// <summary>
    /// The scheduler prefill chunk for a host whose own forward splits a prompt every <paramref name="hostChunk"/> tokens (#2575): a multiple of it (at least one), so the
    /// scheduler's chunk boundaries are the host's split points and a chunked prompt runs exactly the forwards the whole-prompt prefill does (a chunk that straddled a host split
    /// would make the kernel choice, which depends on the forward's row count, differ from the whole-prompt run). A requested cap below or between multiples rounds DOWN, to at least one host chunk.
    /// </summary>
    internal static int AlignPrefillChunk(int requested, int hostChunk)
    {
        if (requested <= 0) return hostChunk;
        int aligned = Math.Max(hostChunk, requested / hostChunk * hostChunk);
        if (aligned != requested)
            Console.Error.WriteLine($"[dotllm] prefill chunk {requested} tokens adjusted to {aligned}: this model splits a prompt every {hostChunk} tokens and the scheduler chunks on those boundaries so chunked prefill equals whole-prompt prefill bit for bit.");
        return aligned;
    }

    private bool _loggedPrefillBound;

    /// <summary>True when a pending prefill is longer than the model's hard per-forward limit (<see cref="IModel.MaxPrefillForwardTokens"/>, #1892).</summary>
    private bool PrefillOverBound()
    {
        int cap = _model.MaxPrefillForwardTokens;
        if (cap <= 0) return false;
        for (int i = 0; i < _prefillReady.Count; i++)
            if (_prefillReady[i].ForwardLen > cap) return true;
        return false;
    }

    /// <summary>
    /// One sequence's prompt-suffix forward, split at <see cref="IModel.MaxPrefillForwardTokens"/> when the model has one (#1892), so a
    /// prompt longer than the bound is never handed to the model whole. Only the last pass's logits are returned (the caller samples its
    /// final row); earlier passes' are disposed.
    /// </summary>
    private ITensor ForwardPrefillBounded(SchedulerRequest seq, int start, int len, int posOff)
    {
        int cap = _model.MaxPrefillForwardTokens;
        if (cap <= 0 || len <= cap)
            return seq.Request.Adapter is { } a0
                ? _model.Forward(seq.PromptTokenIds.AsSpan(start, len), _prefillPositions.AsSpan(posOff, len), deviceId: -1, seq.KvCache, a0, null, true)
                : _model.Forward(seq.PromptTokenIds.AsSpan(start, len), _prefillPositions.AsSpan(posOff, len),
                    deviceId: -1, seq.KvCache, lastTokenLogitsOnly: true);
        if (!_loggedPrefillBound)
        {
            _loggedPrefillBound = true;
            Console.Error.WriteLine($"[dotllm] a {len}-token prompt is above the {cap} rows one forward may take on this model's KV cache " +
                $"(the Vulkan TurboQuant dispatch grid bounds it); the scheduler prefills in passes of {cap}" +
                (_options.MaxPrefillTokensPerStep > cap ? $" (--prefill-chunk-size {_options.MaxPrefillTokensPerStep} is an admission cap, not a pass size)." : "."));
        }
        ITensor? logits = null;
        try
        {
            for (int o = 0; o < len; o += cap)
            {
                int n = Math.Min(cap, len - o);
                logits?.Dispose();
                logits = null;
                logits = seq.Request.Adapter is { } a1
                    ? _model.Forward(seq.PromptTokenIds.AsSpan(start + o, n), _prefillPositions.AsSpan(posOff + o, n), deviceId: -1, seq.KvCache, a1, null, true)
                    : _model.Forward(seq.PromptTokenIds.AsSpan(start + o, n), _prefillPositions.AsSpan(posOff + o, n),
                        deviceId: -1, seq.KvCache, lastTokenLogitsOnly: true);
            }
            return logits!;
        }
        catch
        {
            logits?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Whether a forward over <paramref name="count"/> sequences should be dispatched as a single
    /// <see cref="IModel.ForwardBatch"/> rather than per-sequence <c>IModel.Forward</c>:
    /// recurrent threaded-state models always batch (count ≥ 1 — only <c>ForwardBatch</c> carries the
    /// per-seq state); dense models fuse only at ≥2; recurrent hosts without threadable state never batch.
    /// </summary>
    private bool ShouldBatch(int count) =>
        _supportsThreadedState ? count >= 1 : (!_model.RequiresPerSequenceState && count >= 2);

    /// <summary>Maximum sequences that may be active at once — <see cref="ContinuousBatchSchedulerOptions.MaxActiveSequences"/>,
    /// further clamped by <see cref="ContinuousBatchSchedulerOptions.MaxRecurrentSequences"/> for a
    /// threaded-state recurrent model (bounds aggregate per-seq recurrent-state memory). A recurrent model WITHOUT threadable state
    /// (<see cref="IModel.RequiresPerSequenceState"/> but not <see cref="IModel.SupportsThreadedSequenceState"/>, e.g. the CPU nemochonk and
    /// Olala hosts) keeps one model-owned state, so a second active sequence's prefill would overwrite the first's: clamp to one.</summary>
    private int EffectiveMaxActive =>
        !_supportsThreadedState && _model.RequiresPerSequenceState
            ? 1
            : _supportsThreadedState && _options.MaxRecurrentSequences > 0
                ? Math.Min(_options.MaxActiveSequences, _options.MaxRecurrentSequences)
                : _options.MaxActiveSequences;

    /// <summary>Cumulative prompt tokens served from the prefix cache (no prefill needed).</summary>
    public long CachedPromptTokens => Interlocked.Read(ref _cachedPromptTokens);

    /// <summary>Cumulative prompt tokens that required prefill compute.</summary>
    public long PrefilledPromptTokens => Interlocked.Read(ref _prefilledPromptTokens);

    /// <inheritdoc/>
    public ISchedulerRequest Submit(InferenceRequest request, CancellationToken cancellationToken = default)
        => Submit(request, cancellationToken, stream: null);

    /// <summary>
    /// <see cref="Submit(InferenceRequest, CancellationToken)"/>, optionally streaming each generated
    /// token to <paramref name="stream"/> as it is sampled (#1266).
    /// </summary>
    /// <param name="request">The request to schedule.</param>
    /// <param name="cancellationToken">Cancels the request; also ends the stream.</param>
    /// <param name="stream">Receives the tokens; completed (without an exception) when the request
    /// ends for any reason, the outcome being on <see cref="ISchedulerRequest.Completion"/>. Must not
    /// apply backpressure: the step loop only ever calls <c>TryWrite</c>. Null = completion only.</param>
    /// <returns>The scheduled request.</returns>
    internal ISchedulerRequest Submit(InferenceRequest request, CancellationToken cancellationToken, ChannelWriter<GenerationToken>? stream)
    {
        ArgumentNullException.ThrowIfNull(request);

        // #2143: the scheduler's OWN lease on the request's adapter, taken first (while the caller's lease is held, as the caller must) so
        // every refusal below releases it, and released only by this scheduler, on its thread, when it retires the sequence.
        DotLLM.Core.Lora.LoraAdapterLease? lease = null;
        if (request.AdapterLease is { } callerLease)
        {
            if (request.Adapter is not null && !ReferenceEquals(request.Adapter, callerLease.Adapter))
                throw new ArgumentException("InferenceRequest.Adapter must be null or the adapter of InferenceRequest.AdapterLease.", nameof(request));
            lease = callerLease.Share();
            if (request.Adapter is null) request = request with { Adapter = callerLease.Adapter };
        }
        try
        {
            return SubmitCore(request, cancellationToken, stream, lease);
        }
        catch
        {
            lease?.Dispose();   // refused: nothing was queued, so nothing else will release it
            throw;
        }
    }

    private SchedulerRequest SubmitCore(InferenceRequest request, CancellationToken cancellationToken, ChannelWriter<GenerationToken>? stream,
        DotLLM.Core.Lora.LoraAdapterLease? lease)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(ContinuousBatchScheduler));

        // Validate prompt non-empty (mirrors TextGenerator guard but throws here — scheduler
        // callers are server endpoints that have already validated input).
        var promptIds = request.TokenIds;
        if (promptIds is null || promptIds.Length == 0)
            throw new ArgumentException("Request prompt must contain at least one token.", nameof(request));

        // #2143: an adapter this model cannot apply WHOLE is refused here, before the request is queued (never run as the base model).
        DotLLM.Core.Lora.LoraAdmission.EnsureSupported(_model, request.Adapter);
        if (request.Adapter is { } batchedAdapter) _model.RequireBatchedAdapterAcceptable(batchedAdapter);   // the batched forward must carry it too: never admitted and then thrown inside a shared batch

        var options = request.Options;
        int maxTokens = Math.Max(1, options.MaxTokens);

        // Sampler pipeline (per-sequence — pipelines hold RNG state, so we can't share).
        var pipeline = new SamplerPipeline(options, _tokenizer);

        // Build stop conditions. Mirrors TextGenerator: explicit list if set, else EOS + MaxTokens + stop strings.
        IReadOnlyList<IStopCondition> stops;
        if (options.StopConditions is not null)
        {
            stops = options.StopConditions;
        }
        else
        {
            var list = new List<IStopCondition>(capacity: 2 + options.StopSequences.Count)
            {
                EndOfGenerationTokens.CreateStopCondition(_tokenizer, options),
                new MaxTokensStopCondition(maxTokens),
            };
            if (RepeatGuardStopCondition.Create(options.RepeatGuardLimit) is { } repeatGuard)
                list.Add(repeatGuard); // #1291
            list.AddRange(StopStringCondition.CreateAll(options));
            stops = list;
        }

        // Decoding constraint for structured output (JSON / schema / regex / grammar).
        IDecodingConstraint? constraint = options.ResponseFormat switch
        {
            ResponseFormat.JsonObject => new JsonConstraint(_tokenizer),
            ResponseFormat.JsonSchema js => new JsonSchemaConstraint(_tokenizer, js.Schema),
            ResponseFormat.Regex rx => new RegexConstraint(_tokenizer, rx.Pattern),
            ResponseFormat.Grammar gr => new GrammarConstraint(_tokenizer, gr.GbnfGrammar),
            _ => null,
        };

        var tcs = new TaskCompletionSource<InferenceResponse>(
            TaskCreationOptions.RunContinuationsAsynchronously);

        var seq = new SchedulerRequest(
            request,
            new InferenceOptionsLike(maxTokens, options.Logprobs, options.TopLogprobs),
            promptLength: promptIds.Length,
            maxTokens: maxTokens,
            samplerPipeline: pipeline,
            stopConditions: stops,
            constraint: constraint,
            submissionOrder: Interlocked.Increment(ref _submissionCounter),
            tcs: tcs)
        {
            // Submitted on the request's flow: keep its log scope for the timing line the run loop writes (#1288).
            LogContext = RequestTimingLog.CaptureContext(),
            Progress = RequestProgress.Current,   // (#1822) on the request's flow, like LogContext
        };

        // Stop strings match on decoded text, so give this sequence a detokenizer to produce one
        // (#459). Only when a stop string is actually registered — token-level conditions (EOS,
        // max-tokens) need no text, and most requests carry nothing else.
        // A streaming request always needs one: its text is emitted from the detokenizer's deltas.
        int stopTailSize = StopSuffixTrimmer.TailWindowSize(stops);
        if (stopTailSize > 0)
        {
            seq.StopTailSize = stopTailSize;
            seq.StopScratch = new char[stopTailSize];
        }
        if (stopTailSize > 0 || stream is not null)
            seq.Detokenizer = new IncrementalDetokenizer(_tokenizer, initialCapacity: Math.Max(64, maxTokens * 4));

        if (stream is not null)
        {
            var streamText = new StringBuilder();
            seq.StreamWriter = stream;
            seq.StreamText = streamText;
            seq.TextEmitter = new StopAwareTextEmitter(text => streamText.Append(text), stops);
        }

        if (cancellationToken.CanBeCanceled)
        {
            seq.CancellationRegistration = cancellationToken.Register(static state =>
            {
                var s = (SchedulerRequest)state!;
                // We cannot safely free the KV-cache here — the scheduler thread may be in the
                // middle of decoding this sequence. Mark for cancellation; Step() will collect it.
                // Nor release the adapter lease (#2143): the sweep does, on the scheduler thread, after the last forward.
                s.CancelRequested = true;
                s.State = SequenceState.Cancelled;
                s.Cancel();
            }, seq);
        }

        // Priority key: most-negative RequestPriority pops first (Critical=3 → -3, Low=0 → 0); within a
        // tier, order by the SFQ start tag (0 for everyone when fairness is off ⇒ pure FIFO), then by
        // submissionOrder as the final FIFO tie-break. Fairness state is computed under _queueLock.
        lock (_queueLock)
        {
            // Dispose sets _disposed before it drains the queue under this lock: a request enqueued after that drain would never be retired.
            if (_disposed)
            {
                seq.CancellationRegistration.Dispose();
                throw new ObjectDisposedException(nameof(ContinuousBatchScheduler));
            }
            if (_options.EnableFairness)
                seq.FairnessTag = ComputeFairnessStartTag(request.ApiKey, cost: promptIds.Length + maxTokens);
            if (lease is not null) seq.TakeAdapterLease(lease);
            _pendingQueue.Enqueue(seq, (-(int)request.Priority, seq.FairnessTag, seq.SubmissionOrder));
        }
        return seq;
    }

    /// <summary>
    /// Computes a request's start-time-fair-queuing start tag and charges its key's running finish tag.
    /// Must be called under <see cref="_queueLock"/>. An idle key starts at the current virtual clock
    /// (recent-usage forgiveness); a backlogged key's tags grow by the <em>weighted</em> cost each request.
    /// When a <see cref="ContinuousBatchSchedulerOptions.FairnessWeightProvider"/> is configured, the raw
    /// <paramref name="cost"/> is divided by the key's weight <c>w</c> (so a higher-weight key's tags grow
    /// more slowly ⇒ a larger admission share). Weight 1.0 (the default / no provider) keeps the charge at
    /// <c>max(1, cost)</c>, byte-identical to the unweighted SFQ behaviour.
    /// </summary>
    private long ComputeFairnessStartTag(string? apiKey, long cost)
    {
        string key = apiKey ?? AnonymousFairnessKey;
        long start = _keyFinishTag.TryGetValue(key, out long finish) ? Math.Max(_virtualTime, finish) : _virtualTime;

        long charged = Math.Max(1, cost);
        // Per-key fairness weight: charge cost/w. Never weighted for the anonymous (null-key) bucket.
        if (apiKey is not null && _options.FairnessWeightProvider is { } provider)
        {
            double weight = provider(apiKey);
            if (double.IsFinite(weight) && weight > 0.0 && weight != 1.0)
                charged = Math.Max(1, (long)Math.Round(charged / weight, MidpointRounding.AwayFromZero));
        }
        _keyFinishTag[key] = start + charged;

        // Opportunistic prune: drop keys that have fully caught up to the virtual clock (idle/served),
        // bounding the map for long-running multi-tenant servers. Only when it has grown past a cap.
        if (_keyFinishTag.Count > 1024)
        {
            var stale = new List<string>();
            foreach (var kv in _keyFinishTag)
                if (kv.Value <= _virtualTime && kv.Key != key) stale.Add(kv.Key);
            foreach (var k in stale) _keyFinishTag.Remove(k);
        }
        return start;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// One full iteration = the prefill phase then the decode phase, run in sequence (so a sequence
    /// admitted this iteration also decodes once this iteration, as before). The two phases are also
    /// exposed individually as <see cref="StepPrefill"/> / <see cref="StepDecode"/> — the
    /// prefill/decode-disaggregation seam: a disaggregated/multi-worker driver can run them on
    /// separate thread pools (or model replicas, with KV transfer between), while this in-process
    /// single-GPU driver runs both here because the model forward is single-threaded.
    /// </remarks>
    public bool Step()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(ContinuousBatchScheduler));

        bool didWork = SweepCancelled();
        long p0 = SchedulerStepProfile.Now();
        didWork |= AdmitAndPrefillPhase();
        SchedulerStepProfile.AddPrefillPhase(SchedulerStepProfile.Now() - p0);
        didWork |= DecodePhase();
        return didWork;
    }

    /// <summary>
    /// The <b>prefill</b> half of <see cref="Step"/>: sweeps cancellations, then admits queued requests
    /// from the prefill queue (subject to capacity / block pressure) and runs their deferred prompt
    /// prefill. Exposed for prefill/decode disaggregation — a prefill worker drives this; the in-process
    /// driver calls <see cref="Step"/> which runs prefill then decode.
    /// </summary>
    /// <returns><see langword="true"/> if any admission/prefill/sweep work was performed.</returns>
    public bool StepPrefill()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(ContinuousBatchScheduler));
        bool didWork = SweepCancelled();
        didWork |= AdmitAndPrefillPhase();
        return didWork;
    }

    /// <summary>
    /// The <b>decode</b> half of <see cref="Step"/>: sweeps cancellations, then advances one decode
    /// token for every actively-decoding sequence (the decode set is the implicit decode queue).
    /// Exposed for prefill/decode disaggregation — a decode worker drives this.
    /// </summary>
    /// <returns><see langword="true"/> if any decode/sweep work was performed.</returns>
    public bool StepDecode()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(ContinuousBatchScheduler));
        bool didWork = SweepCancelled();
        didWork |= DecodePhase();
        return didWork;
    }

    /// <summary>Sweeps caller-cancelled active sequences (cancellation may have flipped state),
    /// releasing their KV-cache. Idempotent — safe to run at the start of either phase.</summary>
    private bool SweepCancelled()
    {
        bool didWork = false;
        for (int i = _active.Count - 1; i >= 0; i--)
        {
            var s = _active[i];
            if (s.State == SequenceState.Cancelled || s.CancelRequested)
            {
                s.State = SequenceState.Cancelled;
                RetireSequence(s);
                _active.RemoveAt(i);
                didWork = true;
            }
        }
        return didWork;
    }

    /// <summary>
    /// Admits queued requests (priority-ordered, capacity/block-pressure gated) and runs their deferred
    /// prompt prefill. Newly-admitted sequences are PREPARED (KV-cache alloc + prefix seeding + forward
    /// range + per-seq recurrent state) but their prefill forward is DEFERRED to <see cref="PrefillReadySequences"/>,
    /// where all sequences admitted this call fuse into one <see cref="IModel.ForwardBatch"/> when batchable.
    /// Resuming (preempted) sequences recompute inline. Queue draining is priority-ordered: highest
    /// <see cref="RequestPriority"/> first, FIFO within tier (see <c>_pendingQueue</c> key shape).
    /// </summary>
    private bool AdmitAndPrefillPhase()
    {
        bool didWork = false;
        _prefillReady.Clear();
        int admittedThisStep = 0;
        int prefillTokensThisStep = 0;
        // Blocks tentatively reserved for prepared-but-not-yet-forwarded prefills this step. Each
        // prepared prefill's blocks are not consumed from the pool until its deferred forward runs,
        // so the per-iteration block gate must subtract this running reservation from FreeBlocks to
        // keep its tight-pressure behaviour (≤1 admit/step when pool-constrained) intact.
        int reservedBlocksThisStep = 0;
        int maxActive = EffectiveMaxActive;
        int chunkBudget = _prefillChunk;   // chunked prefill (#2575): the budget of NEW prompts admitted this step; a carried chunk of a partially-prefilled prompt runs in addition (below), so it cannot starve them
        PendingPrefill carried = default;
        bool haveCarried = false;
        bool midPrefill = false;
        if (_prefillChunk > 0)
        {
            // ONE carried chunk per step: the partially-prefilled sequence that has waited longest (_active order; a chunk moves it to the back), so several long prompts alternate and each
            // makes progress every few steps. It is appended AFTER the new prompts below, so a host that packs short prompts into one forward sees them first and the long chunk runs beside them.
            // Each chunk is a full chunk (or the remainder), so boundaries depend only on the prompt, never on what else is in flight: the numerics stay what a solo run gives.
            for (int i = 0; i < _active.Count; i++)
            {
                var s = _active[i];
                if (s.State != SequenceState.Prefilling || s.CancelRequested) continue;
                midPrefill = true;
                if (haveCarried) continue;
                int remaining = s.PromptLength - s.PrefillNext;
                int len = Math.Min(_prefillChunk, remaining);
                carried = new PendingPrefill(s, s.PrefillNext, len, More: remaining > len, Carried: true);
                haveCarried = true;
                didWork = true;
            }
        }
        while (_active.Count + _prefillReady.Count < maxActive)
        {
            SchedulerRequest? head;
            lock (_queueLock)
            {
                if (!_pendingQueue.TryPeek(out head, out _)) break;
            }

            // Cancelled while queued — drop without admission.
            if (head.State == SequenceState.Cancelled || head.CancelRequested)
            {
                lock (_queueLock) { _pendingQueue.TryDequeue(out _, out _); }
                RetireSequence(head);   // #2143: retired here, on the scheduler thread (a preempted one may still hold recurrent state; its lease goes too)
                continue;
            }

            // Chunked prefill: a new prompt's first chunk must fit what is left of this step's budget (the first prompt of a step always runs). A prompt longer than a chunk
            // waits while another long prompt is mid-prefill (one carried chunk per step, so a step is never more than two chunks).
            if (_prefillChunk > 0 && _prefillReady.Count > 0 && Math.Min(_prefillChunk, head.PromptLength) > chunkBudget)
                break;
            if (_prefillChunk > 0 && midPrefill && head.PromptLength > _prefillChunk)
                break;

            // Bound prefill cost per step. Once we've started admitting, finishing the head is fine
            // unless this step has already done meaningful prefill work.
            if (_options.MaxPrefillTokensPerStep > 0 &&
                admittedThisStep > 0 &&
                prefillTokensThisStep + head.PromptLength > _options.MaxPrefillTokensPerStep)
            {
                break;
            }

            // Block-pool gating: refuse admission if the paged pool can't fit the worst-case
            // footprint, accounting for blocks already reserved by this step's pending prefills.
            // Try to relieve pressure by evicting zero-refcount trie blocks first, then — when
            // preemption is enabled — by evicting lower-priority active sequences.
            if (_pagedPool is not null && _options.ReserveBlocksPerSequence > 0)
            {
                int needed = reservedBlocksThisStep + _options.ReserveBlocksPerSequence;
                if (_pagedPool.FreeBlocks < needed)
                {
                    int short_ = needed - _pagedPool.FreeBlocks;
                    if (_prefixCache is not null)
                        _prefixCache.TryEvict(short_);

                    if (_pagedPool.FreeBlocks < needed)
                    {
                        // Preempt the lowest-priority active sequence(s) strictly below this request's
                        // priority to free blocks. Victims are re-queued and resume via recompute.
                        if (_options.EnablePreemption &&
                            TryPreemptForPressure(head, needed))
                        {
                            // Freed enough — re-evaluate the (possibly mutated) queue head and capacity.
                            continue;
                        }
                        break;
                    }
                }
            }

            SchedulerRequest? seq;
            lock (_queueLock)
            {
                if (!_pendingQueue.TryDequeue(out seq, out _)) break;
                // Admitting a request advances the SFQ virtual clock to its start tag, so subsequently
                // submitted requests from idle keys are forgiven up to here (no-op when fairness is off).
                if (_options.EnableFairness && seq.FairnessTag > _virtualTime)
                    _virtualTime = seq.FairnessTag;
            }

            try
            {
                if (seq.IsResuming)
                {
                    // Re-admitted after preemption: rebuild KV from prompt + generated tokens.
                    // No first-token sample (output already has tokens); goes straight to Decoding.
                    // Recompute is inline (not batched) — preemption is an off-by-default edge path.
                    AdmitAndResume(seq);
                    _active.Add(seq);
                    didWork = true;
                }
                else
                {
                    // Prepare only; the forward is fused in step 2b.
                    var pending = PreparePrefill(seq);
                    if (_prefillChunk > 0 && pending.ForwardLen > _prefillChunk)
                        pending = pending with { ForwardLen = _prefillChunk, More = true };
                    if (_prefillChunk > 0) chunkBudget -= pending.ForwardLen;
                    _prefillReady.Add(pending);
                    reservedBlocksThisStep += _options.ReserveBlocksPerSequence;
                }
                admittedThisStep++;
                prefillTokensThisStep += seq.PromptLength;
            }
            catch (OperationCanceledException)
            {
                seq.State = SequenceState.Cancelled;
                RetireSequence(seq);
                seq.Cancel();
            }
            catch (Exception ex)
            {
                seq.State = SequenceState.Completed;
                RetireSequence(seq);
                seq.Fail(ex);
            }
        }

        if (haveCarried) _prefillReady.Add(carried);

        // Run the deferred prefill forwards prepared above — fused via ForwardBatch when batchable,
        // else per-sequence. Samples each first token, checks stop conditions, and routes each
        // sequence to active / completion.
        if (_prefillReady.Count > 0)
        {
            PrefillReadySequences();
            didWork = true;
        }

        return didWork;
    }

    /// <summary>
    /// Advances one decode token for each actively-decoding sequence (the decode set is the implicit
    /// decode queue). When batchable (<see cref="ShouldBatch"/>) the ready decoders fuse into a single
    /// <see cref="IModel.ForwardBatch"/>; otherwise each decodes per-sequence. Capacity-gated sequences
    /// finish here without a forward.
    /// </summary>
    private bool DecodePhase()
    {
        bool didWork = false;
        _decodeReady.Clear();
        for (int i = _active.Count - 1; i >= 0; i--)
        {
            var seq = _active[i];
            if (seq.State != SequenceState.Decoding) continue;

            if (!TryStartDecode(seq, out _))
            {
                // Length / max-tokens cap: finish without a forward.
                seq.State = SequenceState.Completed;
                CompleteSequence(seq);
                _active.RemoveAt(i);
                didWork = true;
                continue;
            }
            _decodeReady.Add(seq);
        }

        int readyCount = _decodeReady.Count;
        if (readyCount > 0)
            didWork = true;

        if (ShouldBatch(readyCount))
        {
            long d0 = SchedulerStepProfile.Now();
            _profForward = 0;
            _profGumbel = false;
            DecodeBatched(readyCount);
            if (SchedulerStepProfile.Enabled)
            {
                long d = SchedulerStepProfile.Now() - d0;
                SchedulerStepProfile.AddDecode(d, _profForward, d - _profForward, readyCount, _profGumbel);
            }
        }
        else
        {
            // Single dense decoder, or a recurrent host without threadable state (Nemotron-H) whose
            // ForwardBatch can't batch without per-seq state. Decode each sequence independently via
            // the per-seq Forward (model-owned default state).
            for (int j = 0; j < readyCount; j++)
                DecodeSingleAndFinish(_decodeReady[j]);
        }

        return didWork;
    }

    // ── Prefill/decode disaggregation handoff (Step 59) ──
    // These move a sequence between two scheduler instances that share a KV pool: a prefill-worker
    // scheduler (driven by StepPrefill) hands its post-prefill sequences to a decode-worker scheduler
    // (driven by StepDecode). The migrated SchedulerRequest carries its own KV-cache, generated tokens,
    // sampler/constraint/stop state, and completion source, so decode resumes seamlessly. Each method
    // mutates only its own scheduler's _active and must be called on that scheduler's single driver
    // thread; the cross-thread transfer between them is the caller's (DisaggregatedScheduler) concern.

    /// <summary>
    /// Removes every sequence that has finished prefill and is ready to decode (state
    /// <see cref="SequenceState.Decoding"/>) from this scheduler's active set and appends them to
    /// <paramref name="into"/>, for handoff to a decode-worker scheduler. Used by
    /// <see cref="DisaggregatedScheduler"/>; a prefill-worker calls this after each
    /// <see cref="StepPrefill"/>.
    /// </summary>
    internal void ExtractDecodable(List<SchedulerRequest> into)
    {
        for (int i = _active.Count - 1; i >= 0; i--)
        {
            var s = _active[i];
            if (s.State == SequenceState.Decoding)
            {
                into.Add(s);
                _active.RemoveAt(i);
            }
        }
    }

    /// <summary>
    /// Admits a pre-prefilled sequence (handed off from a prefill-worker scheduler via
    /// <see cref="ExtractDecodable"/>) into this scheduler's active set so it decodes here. The
    /// sequence keeps its existing KV-cache (built by the prefill replica over the shared pool). A
    /// sequence cancelled in-flight (state already <see cref="SequenceState.Cancelled"/>) is admitted
    /// too and swept on the next <see cref="StepDecode"/>.
    /// </summary>
    internal void InjectDecodable(SchedulerRequest seq)
    {
        Debug.Assert(seq.State is SequenceState.Decoding or SequenceState.Cancelled);
        _active.Add(seq);
    }

    /// <summary>
    /// <see cref="IModel.ForwardBatch"/> over a batch whose requests may carry different adapters (#2143). A batch with one adapter (or none) goes through unchanged;
    /// a mixed batch is partitioned by adapter with <see cref="MultiAdapterBatcher"/> (the base group first), each group runs as its own homogeneous batch, and the
    /// results come back in the caller's order. A host whose fused batch cannot stack different adapters thus still fuses every group.
    /// </summary>
    internal IReadOnlyList<ITensor> ForwardBatchByAdapter(List<SequenceForwardRequest> batch)
        => ForwardBatchByAdapter(batch, null)!;

    /// <summary>
    /// As above, but with <paramref name="errors"/> (one slot per request, cleared here) a group whose forward throws fails ONLY that group's requests: their slots in the result
    /// are null and their error slot holds the exception, while the other groups' results are returned. Without it the first failure propagates and the caller fails the whole batch.
    /// A homogeneous batch is one group, so a failure there still fails every request (they all share the same adapter).
    /// </summary>
    internal IReadOnlyList<ITensor?>? ForwardBatchByAdapter(List<SequenceForwardRequest> batch, Exception?[]? errors)
    {
        if (errors is not null) Array.Clear(errors, 0, Math.Min(errors.Length, batch.Count));
        var first = batch[0].Adapter;
        bool mixed = false;
        for (int i = 1; i < batch.Count && !mixed; i++)
            mixed = !ReferenceEquals(batch[i].Adapter, first);
        if (!mixed) return errors is null ? _model.ForwardBatch(batch, deviceId: -1)! : _model.ForwardBatchIsolated(batch, deviceId: -1, errors);

        var indexed = new (int Index, SequenceForwardRequest Req)[batch.Count];
        for (int i = 0; i < batch.Count; i++) indexed[i] = (i, batch[i]);
        var groups = MultiAdapterBatcher.Group(indexed, x => x.Req.Adapter);
        var results = new ITensor?[batch.Count];
        try
        {
            foreach (var g in groups)
            {
                var sub = new List<SequenceForwardRequest>(g.Requests.Count);
                foreach (var x in g.Requests) sub.Add(x.Req);
                IReadOnlyList<ITensor?> res;
                var subErrors = errors is null ? null : new Exception?[sub.Count];
                try { res = subErrors is null ? _model.ForwardBatch(sub, deviceId: -1)! : _model.ForwardBatchIsolated(sub, deviceId: -1, subErrors); }
                catch (Exception ex) when (errors is not null)
                {
                    // Failure isolation: this adapter's group fails, the others (base included) keep their results.
                    foreach (var x in g.Requests) errors[x.Index] = ex;
                    continue;
                }
                for (int j = 0; j < g.Requests.Count; j++)
                {
                    results[g.Requests[j].Index] = res[j];
                    if (subErrors is not null && subErrors[j] is { } rowError) errors![g.Requests[j].Index] = rowError;
                }
            }
        }
        catch
        {
            foreach (var r in results) r?.Dispose();   // do not leak the groups that completed
            throw;
        }
        return results;
    }

    private long _profForward;
    private bool _profGumbel;

    /// <summary>Fuses the <paramref name="readyCount"/> ready decoders in <see cref="_decodeReady"/>
    /// into one <see cref="IModel.ForwardBatch"/> call, then samples / stops each independently.</summary>
    private void DecodeBatched(int readyCount)
    {
        if (_decodeTokens.Length < readyCount)
        {
            _decodeTokens = new int[readyCount];
            _decodePositions = new int[readyCount];
        }
        _decodeBatch.Clear();
        for (int j = 0; j < readyCount; j++)
        {
            var seq = _decodeReady[j];
            _decodeTokens[j] = seq.GeneratedTokens[^1];
            _decodePositions[j] = seq.Position - 1;
            _decodeBatch.Add(new SequenceForwardRequest
            {
                TokenIds = _decodeTokens.AsMemory(j, 1),
                Positions = _decodePositions.AsMemory(j, 1),
                KvCache = seq.KvCache!,
                Adapter = seq.Request.Adapter,
                MambaState = seq.RecurrentState as IMambaState,
                GdnState = seq.RecurrentState as IGdnState,
                SsmState = seq.RecurrentState as ISsmState,
                LastTokenLogitsOnly = true,   // only the last row is read (or none): skip the full-row LM head (#1267)
            });
        }

        // #1434: when every ready sequence draws a pure-temperature Gumbel-max sample the model draws all rows on the device and only
        // one token id per sequence crosses back (no vocabulary-row readback, no host noise generation). Any other shape (top-k / top-p /
        // min-p, penalties, a constraint mask, a non-Gumbel pipeline) needs the logits on the host, so the whole batch keeps the logits path.
        if (TryDeviceGumbelDecode(readyCount))
            return;

        IReadOnlyList<ITensor?> results;
        long fwdStart = Stopwatch.GetTimestamp();
        if (_batchErrors.Length < readyCount) _batchErrors = new Exception?[readyCount];
        try
        {
            results = ForwardBatchByAdapter(_decodeBatch, _batchErrors)!;
        }
        catch (OperationCanceledException)
        {
            FailReadyDecoders(readyCount, ex: null);
            return;
        }
        catch (Exception ex)
        {
            FailReadyDecoders(readyCount, ex);
            return;
        }
        long fwdEnd = Stopwatch.GetTimestamp();
        _profForward = fwdEnd - fwdStart;
        long perSeqTicks = (fwdEnd - fwdStart) / readyCount;

        for (int j = 0; j < readyCount; j++)
        {
            var seq = _decodeReady[j];
            if (_batchErrors[j] is { } groupError)
            {
                // Only this adapter group failed (ForwardBatchByAdapter isolates it): fail these sequences, the rest of the batch proceeds.
                FailOneSequence(seq, groupError, removeFromActive: true);
                continue;
            }
            ITensor logits = results[j]!;
            seq.DecodeTicks += perSeqTicks;
            try
            {
                bool finished = ProcessDecodeLogits(seq, logits);
                if (finished)
                {
                    seq.State = SequenceState.Completed;
                    CompleteSequence(seq);
                    _active.Remove(seq);
                }
            }
            catch (OperationCanceledException)
            {
                seq.State = SequenceState.Cancelled;
                RetireSequence(seq);
                seq.Cancel();
                _active.Remove(seq);
            }
            catch (Exception ex)
            {
                seq.State = SequenceState.Completed;
                RetireSequence(seq);
                seq.Fail(ex);
                _active.Remove(seq);
            }
            finally
            {
                logits.Dispose();
            }
        }
    }

    /// <summary>Draw eligible batched decode rows on the device when the model can (default on; <c>DOTLLM_DEVICE_GUMBEL=0</c> disables; tests flip it in-process).</summary>
    internal bool UseDeviceGumbel { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_DEVICE_GUMBEL") != "0";

    private GumbelDraw[] _gumbelDraws = [];
    private int[] _gumbelIds = [];

    /// <summary>Count of decode steps whose rows were drawn on the device (<see cref="IModel.ForwardBatchGumbelSampled"/>); a test hook proving the path ran.</summary>
    internal long DeviceGumbelDecodeSteps { get; private set; }

    /// <summary>
    /// Runs the batched decode through <see cref="IModel.ForwardBatchGumbelSampled"/> when the model supports it and every ready sequence
    /// is eligible (<see cref="SamplerPipeline.DeviceGumbelSpec"/> set, no constraint). Returns false, with nothing consumed,
    /// when it does not apply. <see cref="_decodeBatch"/> is already filled by the caller.
    /// </summary>
    private bool TryDeviceGumbelDecode(int readyCount)
    {
        if (!_model.SupportsDeviceGumbelBatch) return false;
        if (!UseDeviceGumbel) return false;
        for (int j = 0; j < readyCount; j++)
        {
            var seq = _decodeReady[j];
            if (seq.Request.Adapter is not null) return false;   // the device-sampled batch forward carries no adapter (#2143)
            if (seq.Constraint is not null || seq.SamplerPipeline.DeviceGumbelSpec is not { } spec) return false;
            if (!spec.Filter.IsNone && !_model.SupportsDeviceGumbelFilter) return false;
        }

        if (_gumbelDraws.Length < readyCount)
        {
            _gumbelDraws = new GumbelDraw[readyCount];
            _gumbelIds = new int[readyCount];
        }
        for (int j = 0; j < readyCount; j++)
        {
            var seq = _decodeReady[j];
            var spec = seq.SamplerPipeline.DeviceGumbelSpec!.Value;
            _gumbelDraws[j] = new GumbelDraw(seq.SamplerPipeline.GumbelSeed, seq.GeneratedTokens.Count,
                spec.InvTemperature, spec.Filter.TopK, spec.Filter.MinP);
        }

        long fwdStart = Stopwatch.GetTimestamp();
        try
        {
            _model.ForwardBatchGumbelSampled(_decodeBatch, deviceId: -1, _gumbelDraws.AsSpan(0, readyCount), _gumbelIds.AsSpan(0, readyCount));
        }
        catch (OperationCanceledException)
        {
            FailReadyDecoders(readyCount, ex: null);
            return true;
        }
        catch (Exception ex)
        {
            FailReadyDecoders(readyCount, ex);
            return true;
        }
        long perSeqTicks = (Stopwatch.GetTimestamp() - fwdStart) / readyCount;
        _profForward = Stopwatch.GetTimestamp() - fwdStart;
        _profGumbel = true;
        DeviceGumbelDecodeSteps++;

        for (int j = 0; j < readyCount; j++)
        {
            var seq = _decodeReady[j];
            seq.DecodeTicks += perSeqTicks;
            try
            {
                if (CommitSampledToken(seq, _gumbelIds[j]))
                {
                    seq.State = SequenceState.Completed;
                    CompleteSequence(seq);
                    _active.Remove(seq);
                }
            }
            catch (OperationCanceledException)
            {
                seq.State = SequenceState.Cancelled;
                RetireSequence(seq);
                seq.Cancel();
                _active.Remove(seq);
            }
            catch (Exception ex)
            {
                seq.State = SequenceState.Completed;
                RetireSequence(seq);
                seq.Fail(ex);
                _active.Remove(seq);
            }
        }
        return true;
    }

    /// <summary>Fails every ready decoder when the batched forward itself threw (a batch-scoped
    /// model error — e.g. device-lost / OOM — cannot be isolated to one sequence).</summary>
    private Exception?[] _batchErrors = [];

    /// <summary>Releases one sequence's KV and ends it as cancelled (a cancellation) or failed (anything else).</summary>
    private void FailOneSequence(SchedulerRequest seq, Exception ex, bool removeFromActive)
    {
        RetireSequence(seq);
        if (ex is OperationCanceledException)
        {
            seq.State = SequenceState.Cancelled;
            seq.Cancel();
        }
        else
        {
            seq.State = SequenceState.Completed;
            seq.Fail(ex);
        }
        if (removeFromActive) _active.Remove(seq);
    }

    private void FailReadyDecoders(int readyCount, Exception? ex)
    {
        for (int j = 0; j < readyCount; j++)
        {
            var seq = _decodeReady[j];
            RetireSequence(seq);
            if (ex is null)
            {
                seq.State = SequenceState.Cancelled;
                seq.Cancel();
            }
            else
            {
                seq.State = SequenceState.Completed;
                seq.Fail(ex);
            }
            _active.Remove(seq);
        }
    }

    /// <summary>Per-sequence decode for one ready sequence, with the same finish / cancel / error
    /// handling as the batched path.</summary>
    private void DecodeSingleAndFinish(SchedulerRequest seq)
    {
        try
        {
            bool finished = DecodeOneStep(seq);
            if (finished)
            {
                seq.State = SequenceState.Completed;
                CompleteSequence(seq);
                _active.Remove(seq);
            }
        }
        catch (OperationCanceledException)
        {
            seq.State = SequenceState.Cancelled;
            RetireSequence(seq);
            seq.Cancel();
            _active.Remove(seq);
        }
        catch (Exception ex)
        {
            seq.State = SequenceState.Completed;
            RetireSequence(seq);
            seq.Fail(ex);
            _active.Remove(seq);
        }
    }

    /// <inheritdoc/>
    public SchedulerMetrics GetMetrics()
    {
        int queueDepth;
        lock (_queueLock) { queueDepth = _pendingQueue.Count; }
        return new(
            ActiveSequences: _active.Count,
            QueueDepth: queueDepth,
            PreemptionCount: Interlocked.Read(ref _preemptionCount));
    }

    // ── Admission & prefill ──

    /// <summary>One prepared-but-not-yet-forwarded prefill: the sequence plus the contiguous range
    /// of its prompt to forward (<paramref name="ForwardStart"/> .. <c>+ForwardLen-1</c>). For a
    /// normal prefill the range is the uncached suffix; on a 100% prefix-cache hit it is the single
    /// last prompt token (re-forwarded to obtain its logits). Positions equal token indices.</summary>
    /// <param name="Seq">The sequence.</param>
    /// <param name="ForwardStart">First prompt index of this forward.</param>
    /// <param name="ForwardLen">Prompt tokens of this forward.</param>
    /// <param name="More">Chunked prefill (#2575): more prompt follows this chunk, so no first token is sampled from it.</param>
    /// <param name="Carried">Chunked prefill: the sequence is already in the active set (it ran an earlier chunk).</param>
    private readonly record struct PendingPrefill(SchedulerRequest Seq, int ForwardStart, int ForwardLen, bool More = false, bool Carried = false);

    /// <summary>
    /// Prepares a freshly-admitted sequence for prefill WITHOUT forwarding: allocates (or
    /// prefix-seeds) its KV-cache, accounts prompt tokens, sets <see cref="SequenceState.Prefilling"/>,
    /// and computes the contiguous prompt range its deferred forward will run over. The forward and
    /// first-token sample happen later in <see cref="PrefillReadySequences"/> so multiple admits in
    /// one Step can fuse into a single <see cref="IModel.ForwardBatch"/>.
    /// </summary>
    private PendingPrefill PreparePrefill(SchedulerRequest seq)
    {
        Debug.Assert(seq.State == SequenceState.Queued);

        int promptLen = seq.PromptLength;
        int cacheSize = Math.Min(promptLen + seq.MaxTokens, _model.Config.MaxSequenceLength);
        var promptIds = seq.PromptTokenIds;

        // Prefix-cache-aware admission: when the manager can seed a prefix, only the
        // suffix is run through the model. Falls back to the configured factory when
        // the cache is disabled, missed, or no manager is wired.
        int cachedTokens = 0;
        // An adapter sequence never reads or writes the prefix cache: it is keyed by tokens only, so adapter-conditioned KV would be served to a
        // request without the adapter (and base KV to one with it). It gets a plain, uncached KV-cache and is never marked IsPrefixCached (#2143).
        if (_prefixCache is not null && seq.Request.Adapter is null)
        {
            var admission = _prefixCache.Admit(promptIds, cacheSize);
            seq.KvCache = admission.Cache;
            seq.IsPrefixCached = true;
            cachedTokens = admission.CachedTokens;
        }
        else if (RecyclesSlots)
        {
            seq.KvCache = AcquireKvCache(cacheSize);
        }
        else
        {
            seq.KvCache = _kvCacheFactory(_model.Config, cacheSize);
        }

        seq.PrefixCachedTokens = cachedTokens;
        Interlocked.Add(ref _cachedPromptTokens, cachedTokens);
        Interlocked.Add(ref _prefilledPromptTokens, promptLen - cachedTokens);

        // Recurrent hosts: allocate this sequence's own SSM/GDN state so its prefill (and later decode)
        // runs against an isolated container — both the batched-throughput enabler and the fix for
        // concurrent sequences otherwise sharing the model-owned default state.
        if (_supportsThreadedState)
        {
            if (RecyclesSlots && _statePool.TryPop(out var pooled))
            {
                seq.RecurrentState = pooled;
                seq.RecurrentStateDirty = true;
            }
            else
            {
                seq.RecurrentState = _model.CreateSequenceState();
                seq.RecurrentStateDirty = false;
            }
        }

        seq.State = SequenceState.Prefilling;

        int prefillStart = cachedTokens;
        if (_prefixCache is null && seq.RecurrentState is not null && _options.RecurrentPrefixCacheEntries > 0
            && _model.SupportsSequencePrefixSnapshot && seq.Request.Adapter is null)   // recurrent snapshots are adapter-conditioned state filed under token keys: never taken or restored under an adapter
        {
            int restored = ResolveRecurrentPrefix(seq, promptIds);
            if (restored > 0)
            {
                // Restored rows are skipped work, exactly like a trie hit: account them as cached, not prefilled.
                seq.PrefixCachedTokens = restored;
                Interlocked.Add(ref _cachedPromptTokens, restored);
                Interlocked.Add(ref _prefilledPromptTokens, -restored);
            }

            // A miss, or a hit that moved its snapshot forward, may have run rows past the restored prefix; those rows are
            // already in the KV + state.
            prefillStart = seq.KvCache!.CurrentLength;
        }
        int prefillLen = promptLen - prefillStart;

        // 100% cache hit (prefillLen == 0): re-forward the last prompt token to obtain its logits.
        return prefillLen > 0
            ? new PendingPrefill(seq, prefillStart, prefillLen)
            : new PendingPrefill(seq, promptLen - 1, 1);
    }

    private IKvCache AcquireKvCache(int cacheSize)
    {
        int rounded = Math.Min(_model.Config.MaxSequenceLength, (cacheSize + KvSizeGranularity - 1) / KvSizeGranularity * KvSizeGranularity);
        rounded = Math.Max(rounded, cacheSize);
        for (int i = 0; i < _kvPool.Count; i++)
        {
            if (_kvPool[i].MaxLength >= cacheSize)
            {
                var kv = _kvPool[i];
                _kvPool.RemoveAt(i);
                kv.Rollback(0);
                return kv;
            }
        }
        return _kvCacheFactory(_model.Config, rounded);
    }

    /// <summary>The longest snapshot <paramref name="promptIds"/> starts with, leaving at least one suffix token, of at most <paramref name="maxTokens"/> tokens.</summary>
    /// <param name="promptIds">The sequence's prompt.</param>
    /// <param name="maxTokens">The longest snapshot the sequence's KV can hold.</param>
    /// <returns>The entry, or null when none matches.</returns>
    private RecurrentPrefixEntry? LongestRecurrentPrefix(int[] promptIds, int maxTokens)
    {
        RecurrentPrefixEntry? best = null;
        foreach (var e in _recurrentPrefixes)
        {
            if (e.Tokens.Length < promptIds.Length
                && e.Tokens.Length <= maxTokens
                && (best is null || e.Tokens.Length > best.Tokens.Length)
                && promptIds.AsSpan(0, e.Tokens.Length).SequenceEqual(e.Tokens))
                best = e;
        }
        return best;
    }

    /// <summary>
    /// Recurrent prefix reuse for one newly admitted sequence. HIT: restore the longest snapshotted prefix that the prompt
    /// starts with (and that leaves at least one suffix token to produce logits) and return its length. MISS: when the prompt
    /// shares at least <see cref="RecurrentPrefixMinTokens"/> tokens with the previous admitted prompt, synchronously prefill
    /// just that shared prefix (the same total work, split in two forwards), snapshot it, and return 0 — the KV cache then
    /// already holds the prefix and the caller continues from <c>KvCache.CurrentLength</c>.
    /// </summary>
    /// <remarks>
    /// With a generation-prompt hint (<see cref="InferenceOptions.GenerationPromptSuffix"/>, issue #1093) the boundary of a
    /// chat turn is just before its generation prompt: on a new conversation, on a turn that continues the previous prompt,
    /// and on a hit, which then moves its snapshot forward to that boundary (the same synchronous prefill + snapshot), so
    /// the next turn reuses this whole turn even when it re-renders the generation prompt differently.
    /// </remarks>
    private int ResolveRecurrentPrefix(SchedulerRequest seq, int[] promptIds)
    {
        int promptLen = promptIds.Length;
        var kv = seq.KvCache!;
        _recurrentPrefixTokenClock += promptLen;
        RecurrentPrefixEntry? best = LongestRecurrentPrefix(promptIds, int.MaxValue);

        // Issue #1093: a KV smaller than the request (a factory that handed out less than asked) grows to exactly the request
        // before the hit is given up. Refused, a long prompt fails with the context error rather than re-prefilling; a short
        // one falls back to the longest snapshot the KV holds, or a miss, as before.
        int needed = Math.Min(_model.Config.MaxSequenceLength, promptLen + seq.MaxTokens);
        if (best is not null && kv.MaxLength < needed && !kv.TryGrowTo(needed) && best.Tokens.Length > kv.MaxLength)
        {
            TextGenerator.ThrowIfRecurrentRefillTooLong(promptLen, needed, kv.MaxLength);
            best = LongestRecurrentPrefix(promptIds, kv.MaxLength);
        }

        int shared = _recurrentPrefixLastPrompt is null
            ? 0
            : promptIds.AsSpan().CommonPrefixLength(_recurrentPrefixLastPrompt);
        int? previousSuffixBoundary = _recurrentPrefixLastSuffixBoundary;
        int? suffixBoundary = RecurrentSnapshotBoundary.FromGenerationSuffix(promptIds, _tokenizer, seq.Request.Options.GenerationPromptSuffix);
        _recurrentPrefixLastPrompt = promptIds;
        _recurrentPrefixLastSuffixBoundary = suffixBoundary;

        // A prompt that shares nothing usable with the previous one starts a conversation; one that shares everything before
        // the previous prompt's generation prompt continues it. Either way its next turn will share this one up to its own
        // generation prompt. Otherwise (a classifier's next question) the shared prefix is the boundary, as without a hint.
        int? continuation = shared < RecurrentPrefixMinTokens
            ? suffixBoundary
            : RecurrentSnapshotBoundary.ForContinuation(suffixBoundary, shared, previousSuffixBoundary);
        int boundary = RecurrentSnapshotBoundary.Choose(Math.Min(shared, promptLen - 1), continuation, promptLen);

        int start = 0;
        if (best is not null)
        {
            _model.RestoreSequencePrefix(best.Snapshot, seq.KvCache!, seq.RecurrentState);
            seq.RecurrentStateDirty = false;   // fully overwritten by the snapshot
            _recurrentPrefixes.Remove(best);
            _recurrentPrefixes.Insert(0, best);   // MRU
            best.LastUseClock = _recurrentPrefixTokenClock;
            start = best.Tokens.Length;

            // Without a hint a hit keeps its snapshot. With one, a hit that continues the conversation moves it forward.
            if (continuation is null || boundary < start + RecurrentPrefixMinTokens || boundary > seq.KvCache!.MaxLength)
                return start;
        }
        else
        {
            // Miss: the state must start from zero (a pooled slot still holds its previous sequence).
            if (seq.RecurrentStateDirty)
            {
                seq.RecurrentState!.Reset();
                seq.RecurrentStateDirty = false;
            }

            if (boundary < RecurrentPrefixMinTokens || boundary > seq.KvCache!.MaxLength) return 0;
        }

        var request = new SequenceForwardRequest
        {
            TokenIds = promptIds.AsMemory(start, boundary - start),
            Positions = Enumerable.Range(start, boundary - start).ToArray().AsMemory(),
            KvCache = seq.KvCache!,
            Adapter = seq.Request.Adapter,
            MambaState = seq.RecurrentState as IMambaState,
            GdnState = seq.RecurrentState as IGdnState,
            SsmState = seq.RecurrentState as ISsmState,
            LastTokenLogitsOnly = true,   // only the last row is read (or none): skip the full-row LM head (#1267)
        };
        var results = _model.ForwardBatch(new[] { request }, deviceId: -1);
        foreach (var r in results) r.Dispose();

        var snapshot = _model.SnapshotSequencePrefix(seq.KvCache!, seq.RecurrentState, boundary);
        if (snapshot is not null)
        {
            _recurrentPrefixes.Insert(0, new RecurrentPrefixEntry(promptIds.AsSpan(0, boundary).ToArray(), snapshot, _recurrentPrefixTokenClock));

            // A hit that moved its snapshot forward supersedes the entry it extended (the conversation's next turn hits the
            // longer one), so release it rather than let one conversation fill the cache with nested copies of its own history.
            // The restore copied it into this sequence's own KV and state, so nothing else holds it.
            if (best is not null)
            {
                _recurrentPrefixes.Remove(best);
                best.Dispose();
            }

            // The list is MRU-ordered, so the LRU is last; the agent-aware policy picks the entry oldest relative to its own
            // length instead, so a long conversation outlives the short side requests that followed it (#1654).
            while (_recurrentPrefixes.Count > _options.RecurrentPrefixCacheEntries)
            {
                int victim = _options.RecurrentPrefixPolicy == PrefixCachePolicy.Agent
                    ? PrefixRetention.SelectVictim(_recurrentPrefixes, e => e.LastUseClock, e => e.Tokens.Length,
                        _recurrentPrefixTokenClock, PrefixCachePolicy.Agent)
                    : _recurrentPrefixes.Count - 1;
                _recurrentPrefixes[victim].Dispose();
                _recurrentPrefixes.RemoveAt(victim);
            }
        }
        return start;   // the rows past it are in the KV; the caller continues from its length
    }

    /// <summary>
    /// Runs the deferred prompt-prefill forwards for every sequence in <see cref="_prefillReady"/>:
    /// fused via <see cref="IModel.ForwardBatch"/> when the model is stateless and ≥2 are pending,
    /// else per-sequence. Each sequence's first token is sampled from its last-position logits, stop
    /// conditions are checked, and the sequence is routed to the active set or completed.
    /// </summary>
    private void PrefillReadySequences()
    {
        int count = _prefillReady.Count;

        // Pack contiguous position ranges for every pending prefill into the shared scratch.
        int totalTokens = 0;
        for (int i = 0; i < count; i++) totalTokens += _prefillReady[i].ForwardLen;
        if (totalTokens > MaxStepPrefillTokens) MaxStepPrefillTokens = totalTokens;
        if (_prefillPositions.Length < totalTokens)
            _prefillPositions = new int[totalTokens];

        // Live progress for this step's prefill (#1288), tagged with the first submitter; null (free) when logging is off.
        // A prompt prefills in one step here, so the pulse mostly shows elapsed time until the forward returns.
        using var pulse = count > 0 ? RequestTimingLog.BeginPrefill(totalTokens, _prefillReady[0].Seq.LogContext, singlePass: count == 1) : null;

        _prefillBatch.Clear();
        int off = 0;
        for (int i = 0; i < count; i++)
        {
            var p = _prefillReady[i];
            p.Seq.Progress?.BeginPrefill(p.Seq.PromptLength, p.ForwardStart);   // (#1822)
            for (int t = 0; t < p.ForwardLen; t++)
                _prefillPositions[off + t] = p.ForwardStart + t;
            _prefillBatch.Add(new SequenceForwardRequest
            {
                TokenIds = p.Seq.PromptTokenIds.AsMemory(p.ForwardStart, p.ForwardLen),
                Positions = _prefillPositions.AsMemory(off, p.ForwardLen),
                KvCache = p.Seq.KvCache!,
                Adapter = p.Seq.Request.Adapter,
                MambaState = p.Seq.RecurrentState as IMambaState,
                GdnState = p.Seq.RecurrentState as IGdnState,
                SsmState = p.Seq.RecurrentState as ISsmState,
                LastTokenLogitsOnly = true,   // only the last row is read (or none): skip the full-row LM head (#1267)
            });
            off += p.ForwardLen;
        }

        // #1892: a model that bounds one forward's rows (Vulkan in-place TurboQuant) takes an over-long prompt in bounded passes, so the
        // fused batch (which would hand it the whole suffix) is skipped for it. A threaded-state host keeps its batch: only ForwardBatch carries
        // its per-sequence state, no such host has a limit today, and sending it down the stateless per-sequence path would lose that state.
        if (ShouldBatch(count) && !(PrefillOverBound() && !_supportsThreadedState))
        {
            IReadOnlyList<ITensor?> results;
            long fwdStart = Stopwatch.GetTimestamp();
            if (_batchErrors.Length < count) _batchErrors = new Exception?[count];
            try
            {
                results = ForwardBatchByAdapter(_prefillBatch, _batchErrors)!;
            }
            catch (OperationCanceledException)
            {
                FailReadyPrefills(ex: null);
                return;
            }
            catch (Exception ex)
            {
                FailReadyPrefills(ex);
                return;
            }
            long perSeqTicks = (Stopwatch.GetTimestamp() - fwdStart) / count;
            pulse?.Advance(totalTokens);

            for (int i = 0; i < count; i++)
            {
                var pend = _prefillReady[i];
                var seq = pend.Seq;
                if (_batchErrors[i] is { } groupError)
                {
                    FailOneSequence(seq, groupError, removeFromActive: true);   // only this adapter group failed (in _active only when a chunked prefill carried it)
                    continue;
                }
                ITensor logits = results[i]!;
                seq.PrefillTicks += perSeqTicks;
                try
                {
                    // A per-sequence failure (sampler / constraint) must not abort the rest of the
                    // batch — the sequence is not yet in _active, so just release its KV and fail it.
                    AfterPrefillChunk(pend, logits);
                }
                catch (OperationCanceledException)
                {
                    seq.State = SequenceState.Cancelled;
                    RetireSequence(seq);
                    seq.Cancel();
                    _active.Remove(seq);
                }
                catch (Exception ex)
                {
                    seq.State = SequenceState.Completed;
                    RetireSequence(seq);
                    seq.Fail(ex);
                    _active.Remove(seq);
                }
                finally
                {
                    logits.Dispose();
                }
            }
        }
        else
        {
            // Single prefill, or a recurrent model whose ForwardBatch needs per-seq state the
            // scheduler doesn't thread: forward each sequence independently. Positions are already
            // packed contiguously in _prefillPositions in _prefillReady order (offset tracked below).
            int posOff = 0;
            for (int i = 0; i < count; i++)
            {
                var p = _prefillReady[i];
                var seq = p.Seq;
                long fwdStart = Stopwatch.GetTimestamp();
                ITensor logits;
                // (#1822) Per-layer progress from a CPU forward into this sequence's counters (the batched path above reports per step).
                var tracker = PrefillTracker.Create(pulse: null, seq.Progress);
                tracker?.BeginChunk(p.ForwardLen);
                var previousTarget = tracker is null ? null : ForwardProgress.Swap(tracker);
                try
                {
                    // Issue #493: FinishPrefill below samples row Shape[0]-1 only, and a
                    // PendingPrefill always covers the prompt suffix through its final token
                    // (MaxPrefillTokensPerStep gates ADMISSION of a whole prompt, it does not
                    // split one across steps), so the last-row hint is safe on every path here.
                    logits = ForwardPrefillBounded(seq, p.ForwardStart, p.ForwardLen, posOff);
                }
                catch (OperationCanceledException)
                {
                    seq.State = SequenceState.Cancelled;
                    RetireSequence(seq);
                    seq.Cancel();
                    _active.Remove(seq);
                    posOff += p.ForwardLen;
                    continue;
                }
                catch (Exception ex)
                {
                    seq.State = SequenceState.Completed;
                    RetireSequence(seq);
                    seq.Fail(ex);
                    _active.Remove(seq);
                    posOff += p.ForwardLen;
                    continue;
                }
                finally
                {
                    if (tracker is not null) ForwardProgress.Swap(previousTarget);
                }
                seq.PrefillTicks += Stopwatch.GetTimestamp() - fwdStart;
                pulse?.Advance(p.ForwardLen);
                try
                {
                    AfterPrefillChunk(p, logits);
                }
                catch (OperationCanceledException)
                {
                    seq.State = SequenceState.Cancelled;
                    RetireSequence(seq);
                    seq.Cancel();
                    _active.Remove(seq);
                }
                catch (Exception ex)
                {
                    seq.State = SequenceState.Completed;
                    RetireSequence(seq);
                    seq.Fail(ex);
                    _active.Remove(seq);
                }
                finally { logits.Dispose(); }
                posOff += p.ForwardLen;
            }
        }
    }

    /// <summary>
    /// After one prefill forward: a chunk with more prompt to come only advances the sequence's cursor (and puts it in the active set on its first chunk, so the
    /// cancel sweep, the capacity count and the idle test see it); the final chunk samples the first token. A carried sequence leaves the active set first because
    /// <see cref="FinishPrefill"/> (re-)adds it as decoding. (#2575)
    /// </summary>
    private void AfterPrefillChunk(PendingPrefill p, ITensor logits)
    {
        var seq = p.Seq;
        if (p.More)
        {
            seq.PrefillNext = p.ForwardStart + p.ForwardLen;
            if (p.Carried) _active.Remove(seq);   // to the back of the active set: the next step carries whichever long prompt has waited longest
            _active.Add(seq);
            return;
        }
        if (p.Carried) _active.Remove(seq);
        FinishPrefill(seq, logits);
    }

    /// <summary>
    /// Post-forward processing for one prefilled sequence: samples the first token from its
    /// last-position logits (<c>[N,vocab]</c> CPU or <c>[1,vocab]</c> GPU — both read row
    /// <c>Shape[0]-1</c>), advances any constraint, appends it, checks stop conditions, and
    /// transitions the sequence to <see cref="SequenceState.Decoding"/> (added to the active set) or
    /// <see cref="SequenceState.Completed"/> (response finished). Throws are propagated to the
    /// caller, which fails just this sequence.
    /// </summary>
    private void FinishPrefill(SchedulerRequest seq, ITensor logits)
    {
        seq.Progress?.BeginDecode(seq.GeneratedTokens);   // (#1822) prefill done; status reads the generated count from here on
        int vocabSize = _model.Config.VocabSize;
        unsafe
        {
            float* logitPtr = (float*)logits.DataPointer;
            int logitRows = logits.Shape[0];
            var logitSpan = new Span<float>(logitPtr + (long)(logitRows - 1) * vocabSize, vocabSize);

            if (seq.Constraint is not null)
                TokenMaskApplier.Apply(logitSpan, seq.Constraint.GetAllowedTokens());

            long sStart = Stopwatch.GetTimestamp();
            int firstToken = seq.SamplerPipeline.Sample(logitSpan, seq.GeneratedTokens);
            seq.SamplerTicks += Stopwatch.GetTimestamp() - sStart;

            seq.Constraint?.Advance(firstToken);
            seq.GeneratedTokens.Add(firstToken);
        }

        // Check stop conditions on the first generated token. If satisfied, the sequence completes
        // without entering the decoding phase.
        if (CheckStopAfterAppend(seq, out var result))
        {
            seq.FinishReason = result == StopResult.StopInclude ? FinishReason.Length : FinishReason.Stop;
            seq.State = SequenceState.Completed;
            CompleteSequence(seq);
            return;
        }

        // Out of room already (max_tokens == 1, or a full KV): finish now, so the token just
        // sampled is streamed as the final one rather than followed by an empty terminal token.
        if (AtCapacity(seq))
        {
            seq.FinishReason = FinishReason.Length;
            seq.State = SequenceState.Completed;
            CompleteSequence(seq);
            return;
        }

        EmitStreamToken(seq);
        seq.State = SequenceState.Decoding;
        _active.Add(seq);
    }

    /// <summary>Fails every ready prefill when the batched prefill forward itself threw (a
    /// batch-scoped model error — e.g. device-lost / OOM — cannot be isolated to one sequence).</summary>
    private void FailReadyPrefills(Exception? ex)
    {
        for (int i = 0; i < _prefillReady.Count; i++)
        {
            var seq = _prefillReady[i].Seq;
            RetireSequence(seq);
            _active.Remove(seq);
            if (ex is null)
            {
                seq.State = SequenceState.Cancelled;
                seq.Cancel();
            }
            else
            {
                seq.State = SequenceState.Completed;
                seq.Fail(ex);
            }
        }
    }

    /// <summary>
    /// Re-admits a preempted sequence by recomputing its KV-cache (swap strategy (i)).
    /// Re-forwards the retained prompt + already-generated tokens (excluding the most recent one,
    /// which the decode loop re-forwards) to rebuild KV, then transitions straight to
    /// <see cref="SequenceState.Decoding"/>. No token is sampled here — the generated output is
    /// preserved exactly, so resume is observationally identical to never having been preempted.
    /// </summary>
    private void AdmitAndResume(SchedulerRequest seq)
    {
        Debug.Assert(seq.State == SequenceState.Queued);
        Debug.Assert(seq.IsResuming);

        int promptLen = seq.PromptLength;
        int genCount = seq.GeneratedTokens.Count;
        Debug.Assert(genCount >= 1, "A preempted sequence has always sampled its first token.");

        // KV must cover positions [0, promptLen + genCount - 2]; the last generated token is
        // re-forwarded by DecodeOneStep. rebuildLen >= promptLen >= 1.
        int rebuildLen = promptLen + genCount - 1;
        int cacheSize = Math.Min(promptLen + seq.MaxTokens, _model.Config.MaxSequenceLength);

        // Always a fresh, non-prefix-cached cache: the recompute rebuilds every block from scratch.
        seq.KvCache = _kvCacheFactory(_model.Config, cacheSize);
        seq.IsPrefixCached = false;
        seq.PrefixCachedTokens = 0;

        // Recurrent host: the recompute must also rebuild the SSM/GDN state from scratch — allocate a
        // fresh container (the preempt freed the old one) so the re-forward repopulates it.
        if (_supportsThreadedState)
            seq.RecurrentState = _model.CreateSequenceState();

        seq.State = SequenceState.Prefilling;

        int[] ctx = ArrayPool<int>.Shared.Rent(rebuildLen);
        int[] positionsArray = ArrayPool<int>.Shared.Rent(rebuildLen);
        try
        {
            Array.Copy(seq.PromptTokenIds, ctx, promptLen);
            for (int i = 0; i < genCount - 1; i++)
                ctx[promptLen + i] = seq.GeneratedTokens[i];

            var positions = positionsArray.AsSpan(0, rebuildLen);
            for (int i = 0; i < rebuildLen; i++)
                positions[i] = i;

            long ts0 = Stopwatch.GetTimestamp();
            // Logits are discarded — the next token comes from the decode loop re-forwarding the
            // retained last generated token. We forward only to repopulate the KV-cache (and, for a
            // recurrent host, the per-seq state). Threaded-state models must route through ForwardBatch
            // (the only entrypoint that carries the state); others use the plain Forward.
            if (_supportsThreadedState)
            {
                var req = new SequenceForwardRequest
                {
                    TokenIds = ctx.AsMemory(0, rebuildLen),
                    Positions = positionsArray.AsMemory(0, rebuildLen),
                    KvCache = seq.KvCache!,
                    Adapter = seq.Request.Adapter,
                    MambaState = seq.RecurrentState as IMambaState,
                    GdnState = seq.RecurrentState as IGdnState,
                    SsmState = seq.RecurrentState as ISsmState,
                    LastTokenLogitsOnly = true,   // only the last row is read (or none): skip the full-row LM head (#1267)
                };
                var res = _model.ForwardBatch(new[] { req }, deviceId: -1);
                res[0].Dispose();
            }
            else
            {
                // Logits discarded — this forward only rebuilds the recurrent/KV state (issue #493).
                using ITensor _ = seq.Request.Adapter is { } ra
                    ? _model.Forward(ctx.AsSpan(0, rebuildLen), positions, -1, seq.KvCache, ra, null, true)
                    : _model.Forward(ctx.AsSpan(0, rebuildLen), positions, deviceId: -1,
                        seq.KvCache, lastTokenLogitsOnly: true);
            }
            seq.PrefillTicks += Stopwatch.GetTimestamp() - ts0;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(ctx);
            ArrayPool<int>.Shared.Return(positionsArray);
        }

        seq.IsResuming = false;
        seq.State = SequenceState.Decoding;
    }

    // ── Preemption (Step 59) ──

    /// <summary>
    /// Frees blocks under pressure by preempting active sequences whose priority is strictly below
    /// <paramref name="incoming"/>. Preempts greedily until the pool holds at least
    /// <paramref name="neededFreeBlocks"/> free blocks or no eligible victim remains.
    /// </summary>
    /// <returns><see langword="true"/> if the pool now has at least <paramref name="neededFreeBlocks"/>
    /// free blocks.</returns>
    private bool TryPreemptForPressure(SchedulerRequest incoming, int neededFreeBlocks)
    {
        Debug.Assert(_pagedPool is not null);
        while (_pagedPool!.FreeBlocks < neededFreeBlocks)
        {
            int victimIdx = SelectVictim(incoming);
            if (victimIdx < 0) return false;
            PreemptSequence(_active[victimIdx]);
            _active.RemoveAt(victimIdx);
        }
        return true;
    }

    /// <summary>
    /// Selects the preemption victim: the lowest-priority active <see cref="SequenceState.Decoding"/>
    /// sequence strictly below <paramref name="incoming"/>'s priority. Among equal-priority candidates
    /// the most-recently-submitted (largest <see cref="SchedulerRequest.SubmissionOrder"/>) is chosen so
    /// older sequences keep running — anti-starvation within a tier. Returns -1 when none qualify.
    /// </summary>
    private int SelectVictim(SchedulerRequest incoming)
    {
        int incomingPriority = (int)incoming.Request.Priority;
        int victimIdx = -1;
        int victimPriority = int.MaxValue;
        long victimOrder = long.MinValue;

        for (int i = 0; i < _active.Count; i++)
        {
            var s = _active[i];
            if (s.State != SequenceState.Decoding) continue;

            int p = (int)s.Request.Priority;
            if (p >= incomingPriority) continue; // never preempt a same-or-higher tier (incl. Critical)

            if (p < victimPriority || (p == victimPriority && s.SubmissionOrder > victimOrder))
            {
                victimPriority = p;
                victimOrder = s.SubmissionOrder;
                victimIdx = i;
            }
        }
        return victimIdx;
    }

    /// <summary>
    /// Preempts a single active sequence: frees its KV-cache (without recording a trie completion —
    /// the sequence is not finished), retains its generated tokens, and re-queues it at its original
    /// priority and submission order so it resumes in place via <see cref="AdmitAndResume"/>.
    /// </summary>
    private void PreemptSequence(SchedulerRequest seq)
    {
        FreeKvCacheOnly(seq);
        seq.State = SequenceState.Queued;
        seq.IsResuming = true;
        seq.IsPrefixCached = false;
        seq.PrefixCachedTokens = 0;
        Interlocked.Increment(ref _preemptionCount);

        // Re-queue with the ORIGINAL key (priority + fairness start tag + submission order) so a
        // repeatedly-preempted request keeps its place ahead of newer same-tier requests (anti-starvation).
        lock (_queueLock)
        {
            _pendingQueue.Enqueue(seq, (-(int)seq.Request.Priority, seq.FairnessTag, seq.SubmissionOrder));
        }
    }

    /// <summary>
    /// Disposes a sequence's KV-cache and frees its blocks, <em>without</em> routing a completion
    /// back to the prefix trie (used for preemption, where the sequence is not finished).
    /// </summary>
    private void FreeKvCacheOnly(SchedulerRequest seq)
    {
        // Recurrent state is freed alongside the KV — a resumed sequence recomputes both from scratch.
        DisposeRecurrentState(seq);
        var cache = seq.KvCache;
        if (cache is null) return;
        seq.KvCache = null;
        try { cache.Dispose(); }
        catch
        {
            // Disposal failures must not derail the scheduler loop.
        }
    }

    /// <summary>Disposes and clears a sequence's per-seq recurrent state, if any. Safe to call
    /// repeatedly and on dense sequences (no-op when the state is already null).</summary>
    private void DisposeRecurrentState(SchedulerRequest seq)
    {
        var state = seq.RecurrentState;
        if (state is null) return;
        seq.RecurrentState = null;
        if (RecyclesSlots && !_disposed && _statePool.Count < SlotPoolCapacity)
        {
            _statePool.Push(state);
            return;
        }
        try { state.Dispose(); }
        catch
        {
            // Disposal failures must not derail the scheduler loop.
        }
    }

    // ── Decode ──

    /// <summary>
    /// Pre-forward capacity gate for one decoding sequence. Returns <c>false</c> (and sets
    /// <see cref="FinishReason.Length"/>) when the sequence has hit the KV-cache size or its
    /// max-tokens cap and should finish without another forward; otherwise returns <c>true</c>
    /// with <paramref name="nextPos"/> = the position of the last appended token (whose successor
    /// the next forward generates).
    /// </summary>
    private static bool TryStartDecode(SchedulerRequest seq, out int nextPos)
    {
        Debug.Assert(seq.State == SequenceState.Decoding);
        // Position is appended at PromptLength + GeneratedCount - 1; the next forward consumes that
        // token at that position. nextPos == seq.Position - 1.
        nextPos = seq.Position - 1;
        if (AtCapacity(seq))
        {
            seq.FinishReason = FinishReason.Length;
            return false;
        }
        return true;
    }

    /// <summary>True when no further token fits: the KV-cache is full or max-tokens is reached.</summary>
    /// <param name="seq">An admitted sequence (it holds a KV-cache).</param>
    /// <returns>Whether the sequence must finish with <see cref="FinishReason.Length"/>.</returns>
    private static bool AtCapacity(SchedulerRequest seq)
        => seq.Position - 1 >= seq.KvCache!.MaxLength || seq.GeneratedCount >= seq.MaxTokens;

    /// <summary>
    /// Decodes one token for a single sequence (the non-batched path). Runs the capacity gate, one
    /// <c>IModel.Forward</c>, then <see cref="ProcessDecodeLogits"/>. Returns whether the
    /// sequence finished.
    /// </summary>
    private bool DecodeOneStep(SchedulerRequest seq)
    {
        if (!TryStartDecode(seq, out int nextPos))
            return true;

        int lastToken = seq.GeneratedTokens[^1];
        Span<int> tokenSpan = stackalloc int[1] { lastToken };
        Span<int> posSpan = stackalloc int[1] { nextPos };

        long fwdStart = Stopwatch.GetTimestamp();
        using ITensor logits = seq.Request.Adapter is { } da
            ? _model.Forward(tokenSpan, posSpan, -1, seq.KvCache, da)
            : _model.Forward(tokenSpan, posSpan, deviceId: -1, seq.KvCache);
        seq.DecodeTicks += Stopwatch.GetTimestamp() - fwdStart;
        return ProcessDecodeLogits(seq, logits);
    }

    /// <summary>
    /// Per-sequence post-forward processing shared by the single and batched decode paths:
    /// apply the constraint token-mask, sample the next token, advance the constraint, append it,
    /// and check stop conditions. <paramref name="logits"/> is this sequence's decode-token logits
    /// (<c>[1, vocab]</c>). Returns whether the sequence finished.
    /// </summary>
    private bool ProcessDecodeLogits(SchedulerRequest seq, ITensor logits)
    {
        int vocabSize = _model.Config.VocabSize;
        int nextTokenId;
        unsafe
        {
            var logitSpan = new Span<float>((void*)logits.DataPointer, vocabSize);
            if (seq.Constraint is not null)
                TokenMaskApplier.Apply(logitSpan, seq.Constraint.GetAllowedTokens());

            long sStart = Stopwatch.GetTimestamp();
            nextTokenId = seq.SamplerPipeline.Sample(logitSpan, seq.GeneratedTokens);
            long sEnd = Stopwatch.GetTimestamp();
            seq.SamplerTicks += sEnd - sStart;
            SchedulerStepProfile.AddSampler(sEnd - sStart);
        }

        return CommitSampledToken(seq, nextTokenId);
    }

    /// <summary>
    /// Appends a sampled token (host- or device-drawn): advances the constraint, records the token, checks stop conditions and capacity,
    /// and streams it. Returns whether the sequence finished.
    /// </summary>
    private bool CommitSampledToken(SchedulerRequest seq, int nextTokenId)
    {
        seq.Constraint?.Advance(nextTokenId);
        seq.GeneratedTokens.Add(nextTokenId);

        if (CheckStopAfterAppend(seq, out var result))
        {
            seq.FinishReason = result == StopResult.StopInclude ? FinishReason.Length : FinishReason.Stop;
            return true;
        }

        // See FinishPrefill: the next decode would only finish on the capacity gate.
        if (AtCapacity(seq))
        {
            seq.FinishReason = FinishReason.Length;
            return true;
        }

        EmitStreamToken(seq);
        return false;
    }

    /// <summary>Streams the token just appended (non-terminal). Text that may still be the start
    /// of a stop string, or an incomplete UTF-8 character, is held back for a later token.</summary>
    /// <param name="seq">The streaming (or not: then a no-op) sequence.</param>
    private static void EmitStreamToken(SchedulerRequest seq)
    {
        if (seq.StreamWriter is not { } writer) return;
        seq.TextEmitter!.Append(seq.Detokenizer!.TakeDelta(flushIncomplete: false));
        writer.TryWrite(new GenerationToken(seq.LastSampledToken, seq.TakeStreamText(), null));
    }

    /// <summary>Streams the final token: flushes held-back text (minus a matched stop string, or
    /// minus the dropped stop token's text) with the finish reason, timings and token count.</summary>
    /// <param name="seq">The finished sequence; a no-op when it does not stream.</param>
    /// <param name="response">The response being resolved.</param>
    private static void EmitFinalStreamToken(SchedulerRequest seq, InferenceResponse response)
    {
        if (seq.StreamWriter is not { } writer) return;
        var detok = seq.Detokenizer!;
        var emitter = seq.TextEmitter!;
        if (seq.MatchedStopSequence is not null)
        {
            emitter.FlushTrimmingStopSuffix(detok.TakeDelta(flushIncomplete: true));
        }
        else
        {
            // A token-level stop (EOS) removed the last token from GeneratedTokens after the
            // detokenizer saw it; its text must not reach the stream.
            bool lastTokenDropped = seq.FinishReason == FinishReason.Stop;
            emitter.Append(lastTokenDropped ? detok.TakeWithheld() : detok.TakeDelta(flushIncomplete: true));
            emitter.Flush();
        }
        writer.TryWrite(new GenerationToken(
            seq.LastSampledToken, seq.TakeStreamText(), response.FinishReason, response.Timings,
            GeneratedTokenCount: response.GeneratedTokenCount));
    }

    // ── Helpers ──

    /// <summary>
    /// Runs stop conditions over the latest appended token. If the result is <see cref="StopResult.Stop"/>,
    /// removes the trailing token from the output (matching TextGenerator semantics).
    /// </summary>
    private static bool CheckStopAfterAppend(SchedulerRequest seq, out StopResult result)
    {
        result = StopResult.Continue;
        int last = seq.GeneratedTokens[^1];
        seq.LastSampledToken = last;

        // Decoded tail for stop-string conditions (#459). Empty when this request registered none,
        // in which case no condition reads it: EOS and max-tokens work on tokenId / count alone.
        ReadOnlySpan<char> tail = ReadOnlySpan<char>.Empty;
        if (seq.Detokenizer is { } detok)
        {
            detok.Append(last);
            tail = detok.GetTailView(seq.StopTailSize, seq.StopScratch);
        }

        for (int i = 0; i < seq.StopConditions.Count; i++)
        {
            var r = seq.StopConditions[i].ShouldStop(last, seq.GeneratedTokens, tail);
            if (r != StopResult.Continue)
            {
                result = r;
                if (r == StopResult.Stop)
                {
                    // A stop STRING may match only a suffix of the last token — dropping the whole
                    // token would eat real output ("ld<|im_end|>" losing "ld"). Keep it and trim the
                    // matched suffix off the decoded text in CompleteSequence. Token-level stops
                    // (EOS) keep the original exclude-the-token semantics.
                    string? matched = StopSuffixTrimmer.MatchedSuffix(tail, seq.StopConditions);
                    if (matched is not null)
                        seq.MatchedStopSequence = matched;
                    else
                        seq.GeneratedTokens.RemoveAt(seq.GeneratedTokens.Count - 1);
                }
                return true;
            }
        }
        return false;
    }

    private void CompleteSequence(SchedulerRequest seq)
    {
        Debug.Assert(seq.State == SequenceState.Completed);

        // Build response.
        string text = seq.GeneratedTokens.Count > 0
            ? _tokenizer.Decode(CollectionsMarshal.AsSpan(seq.GeneratedTokens), stripBosSpace: false)
            : string.Empty;

        // The stop string itself is not part of the output (#459). Trimmed at the character
        // boundary so a token whose text only ends with the stop string keeps its prefix.
        if (seq.MatchedStopSequence is not null)
            text = StopSuffixTrimmer.TrimMatchedSuffix(text, seq.StopConditions);

        long kvBytes = seq.KvCache is not null ? TextGenerator.GetKvCacheBytes(seq.KvCache) : 0;

        var timings = BuildTimings(
            seq.PromptLength,
            seq.GeneratedTokens.Count,
            seq.PrefillTicks,
            seq.DecodeTicks,
            seq.SamplerTicks,
            kvBytes) with { CachedTokenCount = seq.PrefixCachedTokens };
        RequestTimingLog.Report(timings, seq.LogContext);

        var response = new InferenceResponse
        {
            GeneratedTokenIds = seq.GeneratedTokens.ToArray(),
            Text = text,
            FinishReason = seq.FinishReason,
            PromptTokenCount = seq.PromptLength,
            GeneratedTokenCount = seq.GeneratedTokens.Count,
            Timings = timings,
            MatchedStopSequence = seq.MatchedStopSequence,
        };

        RecordPerKeyTokens(seq.Request.ApiKey, seq.GeneratedTokens.Count);
        // (#1344) Same per-request series the TextGenerator path emits, so /metrics is not empty under the scheduler.
        if (EngineTelemetry.Requests.Enabled || EngineTelemetry.PrefillTokens.Enabled || EngineTelemetry.DecodeTokens.Enabled)
            EngineTelemetry.RecordCompletion(_model.Config.Architecture.ToString(), seq.PromptLength, seq.PrefixCachedTokens,
            seq.GeneratedTokens.Count, timings.PrefillTimeMs, timings.DecodeTimeMs,
            timings.PrefillTimeMs + timings.DecodeTimeMs, seq.FinishReason.ToString());

        EmitFinalStreamToken(seq, response);
        RetireSequence(seq);
        seq.CancellationRegistration.Dispose();
        seq.Complete(response);
    }

    /// <summary>
    /// Attributes a completed request's generated tokens to its fairness key (per-key token
    /// observability). No-op when the request carries no <see cref="InferenceRequest.ApiKey"/> or
    /// generated nothing. Updates the in-process snapshot map and emits the
    /// <see cref="EngineTelemetry.TokensByKey"/> counter (zero-overhead when no listener).
    /// </summary>
    private void RecordPerKeyTokens(string? apiKey, int generatedCount)
    {
        if (apiKey is null || generatedCount <= 0) return;

        lock (_keyTokensLock)
        {
            _keyTokensServed[apiKey] = _keyTokensServed.GetValueOrDefault(apiKey) + generatedCount;
            // Bound the map for long-running multi-tenant servers; the telemetry counter is the
            // durable record, this map is only a cheap live snapshot.
            if (_keyTokensServed.Count > 4096)
                _keyTokensServed.Clear();
        }

        if (EngineTelemetry.TokensByKey.Enabled)
            EngineTelemetry.TokensByKey.Add(generatedCount, new KeyValuePair<string, object?>("key", apiKey));
    }

    /// <summary>
    /// Returns a snapshot of cumulative generated tokens per API key since startup (requests carrying
    /// an <see cref="InferenceRequest.ApiKey"/> only). Intended for admin/observability surfaces; the
    /// authoritative time-series is the <c>dotllm.engine.tokens.by_key</c> meter counter.
    /// </summary>
    public IReadOnlyDictionary<string, long> GetPerKeyTokenUsage()
    {
        lock (_keyTokensLock)
        {
            return new Dictionary<string, long>(_keyTokensServed);
        }
    }

    private static InferenceTimings BuildTimings(
        int promptLen, int generatedCount,
        long prefillTicks, long decodeTicks, long samplerTicks, long kvBytes)
    {
        double tickFreq = Stopwatch.Frequency;
        int decodeSteps = generatedCount > 1 ? generatedCount - 1 : 0;
        return new InferenceTimings
        {
            PrefillTimeMs = prefillTicks / tickFreq * 1000.0,
            DecodeTimeMs = decodeTicks / tickFreq * 1000.0,
            SamplingTimeMs = samplerTicks / tickFreq * 1000.0,
            PrefillTokenCount = promptLen,
            DecodeTokenCount = decodeSteps,
            KvCacheBytes = kvBytes,
        };
    }

    /// <summary>
    /// Retires a sequence that leaves this scheduler for good (completed, failed, cancelled, or the scheduler disposed): frees its KV-cache and
    /// recurrent state, then releases its adapter lease (#2143). Always on the scheduler's thread, after the sequence's last forward. Not used
    /// for preemption (the sequence keeps its lease and resumes) or a prefill/decode handoff (the lease moves with the sequence).
    /// </summary>
    private void RetireSequence(SchedulerRequest seq)
    {
        try { ReleaseKvCache(seq); }
        finally { seq.ReleaseAdapterLease(); }
    }

    private void ReleaseKvCache(SchedulerRequest seq)
    {
        // Free the per-seq recurrent state alongside the KV (before the cache-null early-out, so a
        // sequence that somehow holds state without a cache still releases it).
        DisposeRecurrentState(seq);

        var cache = seq.KvCache;
        if (cache is null) return;
        seq.KvCache = null;

        // Push back into the prefix trie before disposal so freshly-computed blocks
        // can be reused by future requests.
        if (seq.IsPrefixCached && _prefixCache is not null && cache is PagedKvCache paged)
        {
            try
            {
                // Build the full token sequence (prompt + generated) covered by the cache.
                int promptLen = seq.PromptLength;
                int genCount = seq.GeneratedTokens.Count;
                int totalLen = promptLen + genCount;
                var full = ArrayPool<int>.Shared.Rent(totalLen);
                try
                {
                    Array.Copy(seq.PromptTokenIds, full, promptLen);
                    for (int i = 0; i < genCount; i++)
                        full[promptLen + i] = seq.GeneratedTokens[i];
                    _prefixCache.RecordCompletion(paged, full.AsSpan(0, totalLen));
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(full);
                }
            }
            catch
            {
                // Telemetry-only failure; never block the scheduler loop.
            }
        }

        if (RecyclesSlots && !_disposed && _kvPool.Count < SlotPoolCapacity && !seq.IsPrefixCached)
        {
            _kvPool.Add(cache);
            return;
        }

        try { cache.Dispose(); }
        catch
        {
            // Disposal failures must not derail the scheduler loop. Future: telemetry hook.
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        // Cancel everything in flight.
        foreach (var active in _active)
        {
            RetireSequence(active);
            active.Cancel();
            active.CancellationRegistration.Dispose();
        }
        _active.Clear();
        foreach (var e in _recurrentPrefixes) e.Dispose();
        _recurrentPrefixes.Clear();
        while (_statePool.TryPop(out var st)) st.Dispose();
        foreach (var kv in _kvPool) kv.Dispose();
        _kvPool.Clear();

        lock (_queueLock)
        {
            while (_pendingQueue.TryDequeue(out var pending, out _))
            {
                pending.ReleaseAdapterLease();   // #2143: queued, so no forward is running with it
                pending.Cancel();
                pending.CancellationRegistration.Dispose();
            }
        }
    }
}
