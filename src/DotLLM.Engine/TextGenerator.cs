using System.Buffers;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Constraints;
using DotLLM.Core.Lora;
using DotLLM.Core.Diagnostics;
using DotLLM.Core.Models;
using DotLLM.Core.Sampling;
using DotLLM.Core.Tensors;
using DotLLM.Engine.Constraints;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.PromptCache;
using DotLLM.Engine.Samplers;
using DotLLM.Engine.Speculation;
using DotLLM.Engine.Samplers.StopConditions;
using DotLLM.Engine.Strategies;
using DotLLM.Telemetry;
using DotLLM.Tokenizers;

namespace DotLLM.Engine;

/// <summary>
/// Autoregressive text generator: encodes a prompt, runs prefill + decode loop
/// with sampling and stop conditions, and returns the generated text.
/// </summary>
public sealed partial class TextGenerator
{
    private readonly IModel _model;
    private readonly ITokenizer _tokenizer;
    private readonly Func<ModelConfig, int, Core.Attention.IKvCache>? _kvCacheFactory;
    private readonly PrefixCache? _prefixCache;
    private readonly int _prefixCacheHeadroomTokens;   // extra rows a cache bound for the prefix cache is sized with (#1591)
    private readonly PrefixTrieManager? _prefixTrieManager;
    private readonly IModel? _draftModel;
    private readonly PromptLookupOptions? _promptLookup;
    private readonly bool _hybridStandalone;   // #2294: the sources were asked for explicitly, so they may speculate with no MTP round / prompt lookup
    private readonly HybridDraftOptions? _hybridDrafts;   // #2290: grammar-forced + suffix-automaton drafts, mixed with the MTP head per round
    private readonly Func<ModelConfig, int, Core.Attention.IKvCache>? _draftKvCacheFactory;
    private readonly int _speculativeCandidates;
    private bool _warnedDraftUnsupported;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, bool> _reportedSpeculationBlockers = new();
    private readonly int _mtpCandidates;   // MTP depth: the model's preferred K when the caller kept the library default
    private readonly bool _mtpEnabled;
    private readonly HybridPrefillDecodeStrategy? _hybridStrategy;
    private readonly int _prefillChunkSize;
    private readonly MtpAdaptiveGate? _mtpGate;
    private readonly MtpAdaptiveGate? _mtpGateSampled;   // sampled requests accept fewer drafts and pay the sampler per verify row: own arms and cost model

    // Single-slot prefix cache for recurrent (GDN/SSM) models: tokens + the KV cache holding them + the recurrent state
    // checkpointed right after them. See ResolveRecurrentPrefix.
    private readonly bool _recurrentPrefixEnabled;
    private RecurrentPrefixEntry? _recurrentPrefix;
    // The previous request's prompt. Written by whichever recurrent path is active: the single-slot path (shared-prefix and
    // extension boundaries) or the tiered path (exact-extension check, issue #1093). Only one of them runs per generator.
    private int[]? _recurrentPrefixLastPrompt;
    private int? _recurrentPrefixLastSuffixBoundary;   // _recurrentPrefixLastPrompt's generation-prompt boundary (issue #1093)

    // Recurrent prefix partitions keyed on adapter identity (#2143). The single-slot fields above (entry, last prompt, boundary) and the token clock belong to the
    // ACTIVE partition: the base model's, or that of the one adapter (by reference) the last adapter request ran with. A request selects its partition before it
    // resolves its prefix, so a base request can never restore adapter-conditioned state and an adapter request never restores base state or another adapter's.
    //
    // What survives a switch depends on the storage (#2143 review):
    // - Single slot, EXCLUSIVE KV storage (CPU, Vulkan, the CUDA paged caches): the partition being left is parked with its entry, so a base conversation survives an
    //   adapter request and resumes after it. The parked entry is a second resident KV (2 x layers x kvHeads x headDim x its MaxLength x the KV element size, plus its
    //   checkpoints: one recurrent state each). It is not charged to any budget up front; instead it yields: when the active request's KV allocation or growth is
    //   refused (DeviceMemoryAdmissionException / TryGrowTo false), the parked entry is dropped and the allocation retried (AllocateKvCache, EnsureRecurrentPrefixKvCapacity).
    // - Single slot, SHARED KV storage (the CUDA Qwen3.5/3.6 hybrids: one model-owned slot behind every handle): an entry never outlives a request that writes the slot.
    //   The partition being left loses its entry when it is parked (SelectRecurrentPartition), and every fresh KV allocation drops any retained shared-storage entry
    //   (AllocateKvCache), which also covers sessions, image requests and the agent policy's protected cold runs. So on shared storage the base entry does NOT survive an
    //   adapter request (or the reverse); it did not before #2143 either, when any adapter request cleared these caches.
    // - Tiered cache (MaxEntries > 1 or a host/disk budget): ONE RecurrentPrefixSnapshotCache whose entries carry their partition. Its snapshots are independent copies
    //   (no pointer into the request's KV), so both partitions' entries survive a switch; the entry count, host and disk budgets and device headroom are shared, never doubled.
    //
    // At most one adapter partition is kept besides the base one: a request under a different adapter drops it (its single-slot entry and its tiered entries).
    private sealed class RecurrentPartition
    {
        public RecurrentPrefixEntry? Entry;
        public int[]? LastPrompt;
        public int? LastSuffixBoundary;
        public long TokenClock;
    }

    private ILoraAdapter? _activePartitionAdapter;       // null: the base partition is active
    private ILoraAdapter? _parkedPartitionAdapter;       // the parked partition's adapter (null when the parked one is the base partition)
    private RecurrentPartition? _parked;                 // the inactive partition, if any

    private RecurrentPartition CaptureActivePartition()
        => new() { Entry = _recurrentPrefix, LastPrompt = _recurrentPrefixLastPrompt, LastSuffixBoundary = _recurrentPrefixLastSuffixBoundary, TokenClock = _recurrentTokenClock };

    private void LoadActivePartition(RecurrentPartition p)
    {
        _recurrentPrefix = p.Entry; _recurrentPrefixLastPrompt = p.LastPrompt;
        _recurrentPrefixLastSuffixBoundary = p.LastSuffixBoundary; _recurrentTokenClock = p.TokenClock;
    }

    /// <summary>Makes the partition of <paramref name="adapter"/> (null = base) the active one. Called under the generation gate, before the request resolves its prefix.</summary>
    private void SelectRecurrentPartition(ILoraAdapter? adapter)
    {
        if (!_recurrentPrefixEnabled) return;
        if (!_partitionAdaptersReleased.IsEmpty) DropReleasedAdapterPartitions();
        if (adapter is not null) _partitionAdaptersReleased.Watch(adapter);   // its partition goes when the registry disposes it (#2143)
        if (ReferenceEquals(adapter, _activePartitionAdapter)) return;
        var previous = CaptureActivePartition();
        var previousAdapter = _activePartitionAdapter;
        // A parked single-slot entry on shared storage would point into the rows the other partition's requests are about to overwrite: drop it, never park it.
        DropEntryIfSharedStorage(previous);
        RecurrentPartition next;
        if (_parked is not null && ReferenceEquals(_parkedPartitionAdapter, adapter))
        {
            next = _parked;                       // swap with the parked partition
            _parked = previous; _parkedPartitionAdapter = previousAdapter;
        }
        else
        {
            // The parked partition is a different adapter's (or none): it is dropped. The base partition is never dropped: park it when it is the one being left.
            if (previousAdapter is null)
            {
                if (_parked is not null) DropPartition(_parked, _parkedPartitionAdapter);
                _parked = previous; _parkedPartitionAdapter = null;
            }
            else
            {
                DropPartition(previous, previousAdapter);   // leaving an adapter partition for a new adapter: the base one stays parked
            }
            next = new RecurrentPartition();
        }
        LoadActivePartition(next);
        _activePartitionAdapter = adapter;
    }

    // Adapters whose last registry lease was released (LoraAdapterLifetime): their partitions are dropped under the generation gate, at the next request.
    private readonly LoraReleaseInbox _partitionAdaptersReleased = new();

    /// <summary>Drops the single-slot entry and tiered entries of every adapter the registry has released since the last request (#2143).</summary>
    private void DropReleasedAdapterPartitions()
    {
        while (_partitionAdaptersReleased.TryTake(out var released))
        {
            _tieredSnapshots?.RemovePartition(released);
            if (ReferenceEquals(released, _activePartitionAdapter))
            {
                var active = CaptureActivePartition();
                DropPartition(active, adapter: null);   // its tiered entries went above
                LoadActivePartition(new RecurrentPartition());
            }
            else if (_parked is not null && ReferenceEquals(released, _parkedPartitionAdapter))
            {
                DropPartition(_parked, adapter: null);
                _parked = null;
                _parkedPartitionAdapter = null;
            }
        }
    }

    /// <summary>Disposes a partition's single-slot entry and, for an adapter partition, its tiered entries.</summary>
    private void DropPartition(RecurrentPartition partition, ILoraAdapter? adapter)
    {
        partition.Entry?.Dispose();
        partition.Entry = null;
        if (adapter is not null) _tieredSnapshots?.RemovePartition(adapter);
    }

    private static void DropEntryIfSharedStorage(RecurrentPartition partition)
    {
        if (partition.Entry is { } entry && !entry.Kv.HasExclusiveStorage)
        {
            partition.Entry = null;
            entry.Dispose();
        }
    }

    /// <summary>
    /// Drops every retained single-slot entry (active and parked) whose KV has no exclusive storage. Called before any fresh KV is allocated: on shared storage the new
    /// KV is a handle onto the same model-owned slot, so its forwards overwrite the rows those entries would restore (#2143 review; before, only a miss on the active
    /// partition dropped its own entry, so a parked entry, a session, an image request or a protected cold run left a stale one behind).
    /// </summary>
    private void DropSharedStorageRecurrentEntries()
    {
        if (_recurrentPrefix is { } active && !active.Kv.HasExclusiveStorage)
        {
            _recurrentPrefix = null;
            active.Dispose();
        }
        if (_parked is not null) DropEntryIfSharedStorage(_parked);
    }

    /// <summary>Drops the parked partition's single-slot entry so its KV's memory goes to the active request (see the partition comment above). False when there was none.</summary>
    private bool DropParkedEntryForAdmission()
    {
        if (_parked?.Entry is not { } entry) return false;
        _parked.Entry = null;
        entry.Dispose();
        return true;
    }

    /// <summary>The tiered cache's partition key of the active partition (#2143).</summary>
    private object? ActiveTieredPartition => _activePartitionAdapter;

    // True from ResolveKvCache until the request reaches a normal end (StoreInPrefixCache). Still set in the request's finally
    // means it failed or was abandoned, so the snapshot is dropped (PR #1026 re-review).
    private bool _recurrentPrefixRequestPending;

    /// <summary>Shortest shared prefix worth snapshotting (tokens).</summary>
    public const int RecurrentPrefixMinTokens = 16;

    /// <summary>Extra KV positions allocated beyond the request when a prefix snapshot is taken, so a slightly longer later prompt can still reuse it.</summary>
    private const int RecurrentPrefixKvHeadroom = 256;

    /// <summary>Most positions a recurrent-prefix KV growth adds beyond the request (PR #1026 review: the CUDA hybrid's storage never shrinks).</summary>
    private const int RecurrentPrefixMaxGrowthHeadroom = 2048;

    /// <summary>
    /// Longest prompt (tokens) for which a recurrent-prefix hit whose KV cannot grow, even to the exact size, may still fall
    /// back to a miss that re-prefills the whole prompt (issue #1093). At or above it the request fails with
    /// <see cref="DeviceMemoryAdmissionException"/> (HTTP 400 <c>context_length_exceeded</c>) instead.
    /// </summary>
    /// <remarks>
    /// Why 4096: a miss is still worth trying for a short prompt, because it frees before it allocates (a copying growth holds
    /// the old and the new storage at once), so it can fit where the growth did not. And re-prefilling 4k tokens costs about
    /// 30 s at the slowest measured long-context rate (Bonsai-2 on an RTX 3060, 110-150 tok/s), which is less than one turn of
    /// a long session already spends on its own new content (about 8k tokens). Past that the cost grows with the prompt and
    /// stops being a fallback: at 112k it was a silent 15-minute turn (916 s). Compared against the prompt length, the tokens a
    /// miss would re-prefill.
    /// </remarks>
    internal const int RecurrentPrefixRefillMissMaxTokens = 4096;

    // The head state that decoded the request which took the snapshot, when it decoded with MTP: its rows [0, Tokens.Length)
    // are the prefix's, so a hit resumes it at MtpMark and drafts without re-absorbing the prefix (issue #1088).
    private IMtpState? _resumedMtp;

    // Whether this model's MTP head states can be marked and resumed (IMtpState.MarkPrefix), learned from the first state made;
    // null until then. A plain turn never feeds a head that no hit could resume (PR #1091 review).
    private bool? _mtpStatesResumable;

    // Mid-history step checkpoints (issue #1286): every this many prefill tokens, 0 = off. Zero when the tiered cache is active
    // or the model cannot size its checkpoints (no byte budget could hold).
    private readonly int _stepTokens;
    private readonly int _maxStepCheckpoints;
    private readonly long _stepBudgetBytes;
    private readonly long _checkpointBytes;

    // The step interval of the running request's prefill: _stepTokens on the single-slot recurrent path, else 0.
    private int _requestStepTokens;

    // Agent-aware policy (issue #1654). _recurrentPolicy applies to the recurrent paths; the dense PrefixCache carries its own.
    // _extraCheckpoints: the single slot also checkpoints at the request's save point and at the end of its reply.
    private readonly PrefixCachePolicy _recurrentPolicy;
    private readonly bool _extraCheckpoints;
    private long _recurrentTokenClock;        // prompt tokens the single slot has been asked about: the own-length clock
    private long _legacyPrefixProtected;      // single-slot requests that ran cold to protect an unexpired conversation
    private IReadOnlyList<DotLLM.Core.Vision.ImageSpan>? _requestImages;   // image spans of the running request (#2035); null when it has none. Such a request reuses and stores no prefix
    private int _requestSavePoint = -1;       // the running request's save point (start of its last user message), or -1
    /// <summary>
    /// The adapter a request runs with: its own, else <see cref="DefaultAdapter"/>. On a generator that has a default, a DIFFERENT non-null adapter is refused: it
    /// can only be an adapter resolved against another model (a request that raced a model swap), and running it would stack or replace the variant's own.
    /// </summary>
    private ILoraAdapter? EffectiveAdapter(ILoraAdapter? adapter)
    {
        var d = DefaultAdapter;
        if (adapter is null && d is null && _defaultAdapterReleased) throw VariantReleased();   // #2143: never the base model in the variant's place
        if (d is not null && adapter is not null && !ReferenceEquals(adapter, d))
            throw new InvalidOperationException("This model is served with its own LoRA adapter (a base + adapter variant); a different adapter cannot be applied to it.");
        return adapter ?? d;
    }

    private bool _requestHadAdapter;          // the running request carries a LoRA adapter: it may not leave a recurrent checkpoint a base-model request could restore
    private bool _lastLookupProtected;        // the most recent request was a protected miss (telemetry)

    /// <summary>A recurrent-state checkpoint at <paramref name="Position"/> tokens of its entry's history.</summary>
    /// <param name="Position">Tokens the state has consumed.</param>
    /// <param name="State">The model's <see cref="IModel.CheckpointRecurrentState"/> object.</param>
    /// <param name="Step">True for a retained step (bounded by count and bytes); false for the current snapshot boundary.</param>
    private readonly record struct RecurrentCheckpoint(int Position, object? State, bool Step);

    /// <summary>
    /// One token history, the KV cache holding its rows, and recurrent-state checkpoints along it. The KV rows are per token, so
    /// every checkpoint shares them: resuming from one rolls the KV back to its position (issue #1286).
    /// </summary>
    private sealed class RecurrentPrefixEntry(Core.Attention.IKvCache kv)
    {
        /// <summary>The history whose KV rows the entry holds, up to its deepest checkpoint.</summary>
        public int[] Tokens = [];
        public readonly Core.Attention.IKvCache Kv = kv;

        /// <summary>Checkpoints in ascending position, all at most <c>Tokens.Length</c>.</summary>
        public readonly List<RecurrentCheckpoint> Points = [];

        /// <summary>The MTP head state whose rows <c>[0, MtpPosition)</c> hold the prefix, or null (the request decoded plain).</summary>
        public IMtpState? Mtp;

        /// <summary>The <see cref="IMtpState.MarkPrefix"/> mark of <see cref="Mtp"/> at <see cref="MtpPosition"/>.</summary>
        public object? MtpMark;

        /// <summary>The checkpoint position <see cref="MtpMark"/> belongs to.</summary>
        public int MtpPosition;

        /// <summary>The generator's token clock when the entry was last checkpointed or resumed (<see cref="PrefixRetention"/>, #1654).</summary>
        public long LastUseClock;

        /// <summary>The start of the last user message of the request whose history this is, or -1 (#1654).</summary>
        public int SavePoint = -1;

        /// <summary>Retained step checkpoints.</summary>
        public int StepCount => Points.Count(p => p.Step);

        /// <summary>
        /// The deepest checkpoint <paramref name="prompt"/> can resume from: at or before where it diverges from <see cref="Tokens"/>,
        /// leaving at least one prompt token to run for the logits. -1 when none.
        /// </summary>
        public int FindResume(ReadOnlySpan<int> prompt)
        {
            int usable = Math.Min(prompt.CommonPrefixLength(Tokens), prompt.Length - 1);
            for (int i = Points.Count - 1; i >= 0; i--)
                if (Points[i].Position <= usable) return i;
            return -1;
        }

        /// <summary>Drops every checkpoint past <paramref name="position"/>: the request resuming there overwrites those rows.</summary>
        public void TruncateTo(int position)
        {
            while (Points.Count > 0 && Points[^1].Position > position)
            {
                (Points[^1].State as IDisposable)?.Dispose();
                Points.RemoveAt(Points.Count - 1);
            }
            if (Tokens.Length > position) Tokens = Tokens[..position];
            if (SavePoint > position) SavePoint = -1;   // the message it marked is gone with the rows
            if (MtpPosition > position && Mtp is not null)
            {
                // Its mark's checkpoint is gone, so nothing can resume the head any more.
                Mtp.Dispose();
                Mtp = null;
                MtpMark = null;
            }
        }

        /// <summary>Disposes and removes the checkpoint at <paramref name="index"/>.</summary>
        public void RemoveAt(int index)
        {
            (Points[index].State as IDisposable)?.Dispose();
            Points.RemoveAt(index);
        }

        public void Dispose() => Release(keepKv: null, keepMtp: null);

        /// <summary>
        /// Releases the checkpoints, and the KV cache and head state unless a newer entry or the running request took them over.
        /// </summary>
        /// <param name="keepKv">A KV cache that stays in use: not disposed when it is this entry's.</param>
        /// <param name="keepMtp">A head state that stays in use: not disposed when it is this entry's.</param>
        public void Release(Core.Attention.IKvCache? keepKv, IMtpState? keepMtp)
        {
            for (int i = Points.Count - 1; i >= 0; i--) RemoveAt(i);
            if (Mtp is not null && !ReferenceEquals(Mtp, keepMtp)) Mtp.Dispose();
            if (!ReferenceEquals(Kv, keepKv)) Kv.Dispose();
        }
    }

    /// <summary>
    /// Default draft tokens per speculative round (K), for MTP self-speculation and for a
    /// separate draft model. Issue #466: Bonsai 2 27B MTP peaks at K=3 on both CPU and Vulkan
    /// (Vulkan tok/s at K=2/3/4: 22.46/23.95/21.86). K=5 also held ~750 MiB of the #473
    /// per-row recurrent snapshots, against ~450 MiB at K=3. The CLI and server defaults
    /// reference this constant.
    /// </summary>
    public const int DefaultSpeculativeCandidates = 3;

    /// <summary>
    /// Creates a new text generator.
    /// </summary>
    /// <param name="model">The model to use for forward passes.</param>
    /// <param name="tokenizer">The tokenizer for encoding/decoding text.</param>
    /// <param name="kvCacheFactory">Optional factory for creating a KV-cache. When null, uses <see cref="SimpleKvCache"/>.
    /// Parameters: (config, maxSeqLen).</param>
    /// <param name="prefixCache">Optional prefix cache for reusing KV-cache state across calls.
    /// When provided, the KV-cache is kept alive between calls and only new suffix tokens are prefilled.</param>
    /// <param name="draftModel">Optional draft model for speculative decoding.</param>
    /// <param name="draftKvCacheFactory">Optional factory for creating the draft model's KV-cache.</param>
    /// <param name="speculativeCandidates">Number of draft tokens per speculative step (K). Default 5.
    /// Shared with MTP self-speculative decoding's own K (<paramref name="mtpEnabled"/>) — both are the
    /// same "candidates per round" concept, just drafted by a second model vs. the target's own head.</param>
    /// <param name="mtpEnabled">
    /// Enables Multi-Token Prediction (MTP) self-speculative decoding (issue #253) when
    /// <paramref name="model"/> reports <see cref="IModel.SupportsMtp"/> — the model's own
    /// lightweight extra head drafts candidates from its own hidden state, no second model needed.
    /// Defaults to <see langword="true"/>: MTP is auto-detected purely from the loaded checkpoint
    /// (mirrors this project's other GGUF-content-driven auto-behavior, e.g. hybrid-architecture
    /// dispatch) and is a no-op for every model that doesn't carry an MTP head, so the default is
    /// safe for all existing callers. Ignored (falls through to the standard or two-model
    /// speculative loop) whenever <paramref name="draftModel"/> is also supplied — the two are
    /// mutually exclusive per sequence; an explicit draft model takes priority. Only engages when
    /// decoding is effectively greedy and logprobs aren't requested, same gate as the two-model
    /// path (see <see cref="IsEffectivelyGreedy"/>).</param>
    /// <param name="hybridStrategy">Optional CPU-prefill / GPU-decode hybrid strategy. When set
    /// and the prompt length is below the strategy's crossover threshold, prefill runs on the
    /// strategy's CPU model and the KV state is handed off to <paramref name="model"/> (the
    /// decode model) before the decode loop. When the prompt exceeds the threshold, or when
    /// the strategy is null, the existing single-backend path runs unchanged.</param>
    /// <param name="prefixTrieManager">Optional cross-request prefix trie manager (Step 37).
    /// Takes precedence over <paramref name="prefixCache"/> when supplied — multiple sessions
    /// share KV blocks via the trie.</param>
    /// <param name="recurrentPrefixCache">When true and the model is recurrent with checkpoint support (Gated DeltaNet hybrids),
    /// the longest prefix a request shares with the previous one is snapshotted (KV + recurrent state) so later requests that
    /// start with it prefill only their suffix. Single slot; see <see cref="ClearRecurrentPrefixCache"/>.</param>
    /// <param name="mtpAdaptive">When true (and <paramref name="mtpEnabled"/>), MTP self-speculation engages only when
    /// measured faster than plain decode for this model and the request is long enough to benefit (see
    /// <see cref="MtpAdaptiveGate"/>). Default false: MTP engages whenever enabled and supported, as before.</param>
    /// <param name="prefillChunkSize">Maximum prompt tokens per prefill forward pass (llama.cpp
    /// <c>-ub</c> / micro-batch analog). When &gt; 0 the prompt is prefilled in chunks of at most
    /// this many tokens (bounding peak activation memory per forward); 0 (default) runs the whole
    /// uncached suffix in a single forward pass — behavior unchanged. Ignored on the hybrid
    /// CPU-prefill/GPU-decode path, whose <see cref="HybridPrefillDecodeStrategy.RunPrefill"/>
    /// processes the full prompt itself.</param>
    /// <param name="recurrentPrefixCacheOptions">Optional independent recurrent snapshot count and pinned host memory budget.</param>
    /// <param name="promptLookup">Enables prompt-lookup (n-gram) speculative decoding (issue #1293) with these settings: drafts are
    /// copied from earlier context and verified by <paramref name="model"/>, so greedy output is unchanged. Engages only when no
    /// draft model and no MTP round runs, decoding is effectively greedy and logprobs are not requested. Null (default) = off.</param>
    /// <param name="hybridDrafts">Grammar-forced and suffix-automaton draft sources (issue #2290); null (default) = the suffix source ON inside every speculative round (#2294;
    /// <c>DOTLLM_SPEC_SAM=0</c> turns it off) and the forced source as <c>DOTLLM_SPEC_FORCED</c> says. An explicit object or a source named in the environment may also speculate on its own. They run inside the MTP round (replacing the head's draft when they have one) or, with no MTP round, in a
    /// greedy verify loop like prompt lookup; both verify every draft with the target, adapter included.</param>
    /// <param name="prefixCacheHeadroomTokens">Extra positions a KV-cache that will be handed to <paramref name="prefixCache"/> is allocated
    /// with, so the next (longer) turn of the same conversation still fits it and reuses its prefix instead of missing on size
    /// (issue #1591). Device caches cannot grow in place, so this is the only slack; 0 (default) allocates exactly prompt + max tokens.</param>
    public TextGenerator(IModel model, ITokenizer tokenizer,
                          Func<ModelConfig, int, Core.Attention.IKvCache>? kvCacheFactory = null,
                          PrefixCache? prefixCache = null,
                          IModel? draftModel = null,
                          Func<ModelConfig, int, Core.Attention.IKvCache>? draftKvCacheFactory = null,
                          int? speculativeCandidates = null,
                          bool mtpEnabled = true,
                          HybridPrefillDecodeStrategy? hybridStrategy = null,
                          PrefixTrieManager? prefixTrieManager = null,
                          int prefillChunkSize = 0,
                          bool mtpAdaptive = false,
                          bool recurrentPrefixCache = false,
                          RecurrentPrefixCacheOptions? recurrentPrefixCacheOptions = null,
                          PromptLookupOptions? promptLookup = null,
                          int prefixCacheHeadroomTokens = 0,
                          HybridDraftOptions? hybridDrafts = null)
    {
        // #2294: the suffix source is ON by default inside any speculative round; DOTLLM_SPEC_SAM=0 (or an explicit Suffix: false) turns it off.
        // Standalone (a greedy verify loop with no MTP round / prompt lookup) stays opt-in: an explicit options object or a source asked for by name.
        _hybridDrafts = hybridDrafts ?? HybridDraftOptions.Default();
        if (_hybridDrafts is { Forced: false, Suffix: false }) _hybridDrafts = null;   // both sources off: nothing to arbitrate
        _hybridStandalone = _hybridDrafts is not null && (hybridDrafts is not null || HybridDraftOptions.ExplicitlyRequested());
        ArgumentOutOfRangeException.ThrowIfNegative(prefixCacheHeadroomTokens);
        _prefixCacheHeadroomTokens = prefixCacheHeadroomTokens;
        promptLookup?.Validate();
        _promptLookup = promptLookup;
        _model = model;
        _tokenizer = tokenizer;
        _kvCacheFactory = kvCacheFactory;
        _prefixCache = prefixCache;
        _prefixTrieManager = prefixTrieManager;
        _draftModel = draftModel;
        _draftKvCacheFactory = draftKvCacheFactory;
        // null = the caller did not pick K: the library default, and for MTP the model's preferred K. An explicit value (even 3) always wins.
        _speculativeCandidates = speculativeCandidates ?? DefaultSpeculativeCandidates;
        _mtpCandidates = speculativeCandidates is null && model.MtpPreferredDraftTokens > 0
            ? Math.Min(model.MtpPreferredDraftTokens, MtpCostModel.MaxK) : _speculativeCandidates;
        // Diagnostic (#2239): forces the MTP K regardless of flags.
        if (int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_MTP_K"), out int envK) && envK >= 1)
            _mtpCandidates = Math.Min(envK, MtpCostModel.MaxK);
        // An explicit K widens a block drafter whose default is narrower (#2430): done before the cap below.
        if ((speculativeCandidates is not null || envK >= 1) && model is DotLLM.Core.Models.IMtpDraftWidth widthModel && model.SupportsMtp)
            widthModel.SetMtpDraftWidth(_mtpCandidates);
        if (model.SupportsMtp && _mtpCandidates > model.MtpMaxDraftTokens)
        {
            Console.Error.WriteLine($"[mtp] K={_mtpCandidates} exceeds the {model.MtpMaxDraftTokens} drafts this model's drafter produces per round; using K={model.MtpMaxDraftTokens}.");
            _mtpCandidates = model.MtpMaxDraftTokens;
        }
        _mtpEnabled = mtpEnabled;
        _hybridStrategy = hybridStrategy;
        _prefillChunkSize = prefillChunkSize;
        _recurrentPrefixEnabled = recurrentPrefixCache && draftModel is null
            && model.RequiresPerSequenceState && model.SupportsRecurrentStateCheckpoint;
        var snapshots = recurrentPrefixCacheOptions ?? new RecurrentPrefixCacheOptions();
        ArgumentOutOfRangeException.ThrowIfLessThan(snapshots.MaxEntries, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(snapshots.HostBudgetBytes);
        if (_recurrentPrefixEnabled && model is IRecurrentPrefixSnapshotProvider provider && (snapshots.MaxEntries > 1 || snapshots.HostBudgetBytes > 0 || snapshots.DiskBudgetBytes > 0))
            _tieredSnapshots = new RecurrentPrefixSnapshotCache(provider, snapshots);   // one cache for every adapter partition: one budget (#2143)
        ArgumentOutOfRangeException.ThrowIfNegative(snapshots.StepTokens);
        ArgumentOutOfRangeException.ThrowIfLessThan(snapshots.MaxStepCheckpoints, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(snapshots.StepBudgetBytes);
        // The tiered cache's snapshots copy KV rows too, so periodic ones there would copy the history over and over: steps
        // live on the single-slot path only, where every checkpoint shares one KV.
        _checkpointBytes = model.RecurrentStateCheckpointBytes;
        if (_recurrentPrefixEnabled && _tieredSnapshots is null)
        {
            // Steps need a known checkpoint size (their byte budget); the policy's save-point and end-of-reply checkpoints
            // (issue #1654) are bounded by count alone, so they only need the count.
            if (_checkpointBytes > 0) _stepTokens = snapshots.StepTokens;
            _maxStepCheckpoints = snapshots.MaxStepCheckpoints;
            _stepBudgetBytes = snapshots.StepBudgetBytes;
            _extraCheckpoints = snapshots.Policy == PrefixCachePolicy.Agent;
        }
        _recurrentPolicy = _recurrentPrefixEnabled ? snapshots.Policy : PrefixCachePolicy.Lru;
        _mtpGate = mtpAdaptive && MtpAdaptiveGate.EnabledByEnvironment ? new MtpAdaptiveGate(model.MtpGatePriorBytes) : null;
        _mtpGateSampled = _mtpGate is null ? null : new MtpAdaptiveGate(model.MtpGatePriorBytes);

        if (hybridStrategy is not null
            && !ReferenceEquals(hybridStrategy.DecodeModel, model))
        {
            throw new ArgumentException(
                "When a HybridPrefillDecodeStrategy is supplied, its DecodeModel must be the same "
                + "instance as the TextGenerator's primary model (which runs the decode loop).",
                nameof(hybridStrategy));
        }
    }

    /// <summary>
    /// Configured prefill chunk size (llama.cpp <c>-ub</c> analog). 0 = single-pass prefill.
    /// </summary>
    public int PrefillChunkSize => _prefillChunkSize;

    /// <summary>
    /// Chunk size the prompt prefill actually uses: the configured <see cref="PrefillChunkSize"/>, else the model's
    /// <see cref="IModel.PreferredPrefillChunkTokens"/> (0 = one forward pass), never above the model's hard
    /// <see cref="IModel.MaxPrefillForwardTokens"/> (#1892: a configured size above it is clamped, with one log line; 0 becomes it).
    /// </summary>
    internal int EffectivePrefillChunkSize
    {
        get
        {
            int chunk = PrefillChunkBound.Resolve(_prefillChunkSize, _model.PreferredPrefillChunkTokens, _model.MaxPrefillForwardTokens, out bool clamped);
            if (clamped && !_loggedPrefillClamp)
            {
                _loggedPrefillClamp = true;
                Console.Error.WriteLine(PrefillChunkBound.ClampMessage(_prefillChunkSize, chunk));
            }
            return chunk;
        }
    }

    private bool _loggedPrefillClamp;

    /// <summary>
    /// Generates text from the given prompt using the specified options.
    /// </summary>
    /// <param name="prompt">Input text prompt.</param>
    /// <param name="options">Inference options controlling sampling and stopping. Null uses defaults.</param>
    /// <param name="onTokenGenerated">
    /// Optional callback invoked after each token is generated, receiving the token ID.
    /// <para>
    /// <b>This is the pre-trim, token-level stream.</b> It is a progress hook, not an output
    /// stream: the token that triggers a stop condition is never passed to it, and a token
    /// whose text is only <em>partly</em> emitted (e.g. it decodes to
    /// <c>"ld&lt;|im_end|&gt;"</c> for stop string <c>"&lt;|im_end|&gt;"</c>) cannot be
    /// expressed by an <see cref="Action{T}"/> over token IDs at all. Handing the ID over
    /// would leak the stop string into the consumer's text, which
    /// <see cref="StopStringCondition"/> exists to prevent.
    /// </para>
    /// <para>
    /// Consequence: re-rendering these IDs can produce a strict prefix of
    /// <see cref="InferenceResponse.Text"/>. Keep using this callback for things that are
    /// genuinely about token identity (logprob correlation, speculative-decoding
    /// instrumentation). For driving output text, use <paramref name="onTextGenerated"/>,
    /// which reproduces <see cref="InferenceResponse.Text"/> exactly.
    /// </para>
    /// </param>
    /// <param name="adapter">Optional LoRA adapter to apply during the forward passes (Phase 4c).</param>
    /// <param name="onTextGenerated">
    /// Optional <b>text-level</b> streaming callback (issue #424). Receives the decoded text
    /// fragments of the output, in order; concatenating every fragment reproduces
    /// <see cref="InferenceResponse.Text"/> exactly, including a final token whose
    /// stop-string suffix was trimmed at a character boundary, and never including a stop
    /// string. Fragments do not correspond one-to-one with tokens: text that could still turn
    /// out to be the start of a stop string is withheld until it is known to be output, so a
    /// single call may carry several tokens' worth of characters, or none.
    /// <para>
    /// The span is only valid for the duration of the call — copy it if you need to retain it.
    /// </para>
    /// </param>
    /// <param name="cancellationToken">
    /// Cancels generation cooperatively: between prefill chunks (see <see cref="IModel.PreferredPrefillChunkTokens"/>)
    /// and between decode steps. Throws <see cref="OperationCanceledException"/>.
    /// </param>
    /// <returns>The inference response with generated text, metadata, and timings.</returns>
    private InferenceResponse GenerateCore(string prompt, InferenceOptions? options = null,
        Action<int>? onTokenGenerated = null,
        ILoraAdapter? adapter = null,
        Action<ReadOnlySpan<char>>? onTextGenerated = null,
        CancellationToken cancellationToken = default)
    {
        options ??= new InferenceOptions();
        adapter = EffectiveAdapter(adapter);   // a model served as "base + adapter" (#2111) applies it on EVERY path through this generator
        LoraAdmission.EnsureSupported(_model, adapter);   // #2108: refuse before any prefill, never run the base model and drop the adapter

        int[] promptIds = _tokenizer.Encode(prompt);
        promptIds = ExpandImagePlaceholders(promptIds, options, adapter);
        adapter = TextGraphAdapter(adapter);   // a vision-only adapter (#2170) has nothing to apply to the text graph
        int promptLen = promptIds.Length;
        int maxTokens = options.MaxTokens;
        int vocabSize = _model.Config.VocabSize;

        // Guard: empty prompt — use BOS token as seed
        if (promptLen == 0)
        {
            promptIds = [_tokenizer.BosTokenId];
            promptLen = 1;
        }

        // Guard: MaxTokens=0 — return immediately, no generation
        if (maxTokens <= 0)
        {
            return new InferenceResponse
            {
                GeneratedTokenIds = [],
                Text = string.Empty,
                FinishReason = FinishReason.Length,
                PromptTokenCount = promptLen,
                GeneratedTokenCount = 0
            };
        }

        var telemetry = new TelemetryRecorder(_model.Config, options);

        // Build sampling pipeline
        var pipeline = new SamplerPipeline(options, _tokenizer);

        // Logprobs capture setup
        bool captureLogprobs = options.Logprobs;
        int topLogprobs = Math.Clamp(options.TopLogprobs, 0, 20);
        List<TokenLogprobInfo>? logprobsList = captureLogprobs ? new List<TokenLogprobInfo>(maxTokens) : null;

        // Build decoding constraint for structured output
        IDecodingConstraint? constraint = CreateResponseConstraint(options.ResponseFormat);

        // Build stop conditions — use explicit list if provided, otherwise default set
        List<IStopCondition> stopConditions;
        if (options.StopConditions is not null)
        {
            stopConditions = new List<IStopCondition>(options.StopConditions);
        }
        else
        {
            stopConditions = new List<IStopCondition>
            {
                EndOfGenerationTokens.CreateStopCondition(_tokenizer, options),
                new MaxTokensStopCondition(maxTokens)
            };
            if (RepeatGuardStopCondition.Create(options.RepeatGuardLimit) is { } repeatGuard)
                stopConditions.Add(repeatGuard); // #1291
            // StopStringCondition excludes the triggering token. Partial-token
            // suffix trimming would require text-level stop metadata alongside
            // token-level finish semantics.
            stopConditions.AddRange(StopStringCondition.CreateAll(options));
        }

        // Resolve KV-cache: reuse from prefix cache or allocate fresh
        var (kvCache, cachedTokenCount, ownsKvCache) = ResolveKvCache(promptIds, promptLen, maxTokens, out int snapshotAt, options.GenerationPromptSuffix, adapter, options.SavePointPrefix);
        RecordPrefixLookup(cachedTokenCount);
        _recurrentPrefixRequestPending = _recurrentPrefixEnabled;

        // Hybrid mode is enabled when a strategy is wired up, the prompt is short enough,
        // and we have a clean cache (no prefix-cache reuse, no speculative draft model, no MTP).
        // MTP needs the whole sequence absorbed into its head from position 0 (issue #469). A
        // prefix-cache hit skips the cached prefix's forward, so it decodes with MTP only when the
        // snapshot kept the head state that absorbed that prefix (issue #1088).
        bool greedyPinned = IsGreedyGatePinned(pipeline.IsStochastic);   // #2479: greedy requests take a timing-free MTP decision
        _model.SetRequestDeterminism(!pipeline.IsStochastic && DotLLM.Core.Configuration.DeterministicMode.PinsGreedyMtpGate);   // #2270: a greedy request uses the constants-only CUDA expert split; a sampled one keeps the timed one
        var mtpGate = greedyPinned ? null : GateFor(pipeline.IsStochastic, adapter)?.ForContext(promptLen);
        var resumedMtp = TakeResumedMtpState();
        // The prefix-hit condition goes first: a context-gated drafter (IContextGatedMtp) attaches inside ShouldUseMtp, and a hit without a resumed head cannot speculate anyway.
        bool useMtp = (cachedTokenCount == 0 || resumedMtp is not null) && ShouldUseMtp(captureLogprobs, (int)Math.Min((long)promptLen + maxTokens, int.MaxValue), adapter)
            && (greedyPinned ? MtpAdaptiveGate.PinnedShouldUseMtp(_model.MtpGatePriorBytes, maxTokens) : mtpGate?.ShouldUseMtp(maxTokens) ?? true);
        TraceGate(mtpGate, pipeline.IsStochastic, useMtp, captureLogprobs, cachedTokenCount);
        if (useMtp)
            _model.TrySetAllRowLogitsLimit(Math.Max(_mtpCandidates, HybridWindow) + 1);
        bool useHybrid = _hybridStrategy is not null
            && _hybridStrategy.ShouldRunHybrid(promptLen)
            && _requestImages is null   // #2447: the split prefill takes token ids only, so it would answer from the placeholder rows
            && cachedTokenCount == 0
            && _draftModel is null
            && !useMtp;

        // Stop-check scratch buffer: rented up-front and returned in the outer finally to preserve
        // the zero-GC-pressure guarantee on the inference hot path.
        int stopTailSize = ComputeStopTailSize(stopConditions);
        char[] stopScratch = ArrayPool<char>.Shared.Rent(stopTailSize);
        DotLLM.Core.Models.IMtpState? mtpState = AcquireRequestMtpState(useMtp, snapshotAt, cachedTokenCount, resumedMtp, useHybrid, mtpGate, kvCache, greedyPinned);

        try
        {
            var generatedIds = new List<int>(maxTokens);
            var finishReason = FinishReason.Length;
            long prefillTicks = 0;
            long decodeTicks = 0;
            long samplerTicks = 0;
            int cacheSize = kvCache.MaxLength;

            // Incremental detokenizer keeps stop-check cost O(1) amortized per token
            // instead of decoding the entire generated sequence each step (O(n²)).
            var detok = new IncrementalDetokenizer(_tokenizer, initialCapacity: Math.Max(64, maxTokens * 4));

            // Text-level streaming (issue #424). Inert unless onTextGenerated is supplied, so the
            // id-only path keeps its allocation profile. Sits alongside the id callback rather than
            // replacing it: only this one can express a final token whose stop-string suffix was
            // trimmed at a character boundary.
            var textEmitter = new StopAwareTextEmitter(onTextGenerated, stopConditions);

            // Emits the freshly decoded text of a token that stays in the output. A UTF-8 character
            // still split across tokens is held back until it completes (#1263).
            void EmitText()
            {
                if (textEmitter.IsActive)
                    textEmitter.Append(detok.TakeDelta(flushIncomplete: false));
            }

            // Terminal emission for endings that keep every generated token (length limit, KV-cache
            // exhaustion, a terminal constraint): releases a dangling incomplete character, then
            // anything withheld as a possible stop-string prefix. Idempotent once both are drained.
            void FlushText()
            {
                if (textEmitter.IsActive)
                    textEmitter.Append(detok.TakeDelta(flushIncomplete: true));
                textEmitter.Flush();
            }

            // Terminal emission. The three endings differ in what the last token contributes:
            //  • Stop + stop-string match — the token stays in the id list but only its prefix is
            //    output, so append its text and trim the matched suffix off. This is precisely the
            //    case the id-level callback cannot express (issue #424).
            //  • Stop without a stop-string match (EOS and friends) — the token is dropped from the
            //    id list, so its text is never emitted; only previously withheld text is released
            //    (including an incomplete character held back before the dropped token, #1263).
            //  • StopInclude — the token is part of the output in full.
            void EmitTextForStop(StopResult result, bool isStopStringMatch)
            {
                if (!textEmitter.IsActive)
                    return;

                if (result == StopResult.Stop && !isStopStringMatch)
                {
                    textEmitter.Append(detok.TakeWithheld());
                    textEmitter.Flush();
                    return;
                }

                if (result == StopResult.Stop)
                {
                    textEmitter.FlushTrimmingStopSuffix(detok.TakeDelta(flushIncomplete: true));
                }
                else
                {
                    textEmitter.Append(detok.TakeDelta(flushIncomplete: true));
                    textEmitter.Flush();
                }
            }

            // Local helper: snapshot log-softmax before sampling (which modifies logits in-place),
            // sample a token, then build logprob info.
            (int tokenId, TokenLogprobInfo? logprob) SampleWithLogprobs(Span<float> logitSpan)
            {
                float[]? lsBuf = captureLogprobs ? LogprobsCapture.ComputeLogSoftmax(logitSpan) : null;
                int tokenId = pipeline.Sample(logitSpan, generatedIds);
                TokenLogprobInfo? info = null;
                if (lsBuf != null)
                {
                    info = LogprobsCapture.BuildInfo(lsBuf.AsSpan(0, vocabSize), vocabSize, tokenId, topLogprobs, _tokenizer);
                    ArrayPool<float>.Shared.Return(lsBuf);
                }
                return (tokenId, info);
            }

            // Prefill: run only new suffix tokens through the model
            int prefillStart = cachedTokenCount;
            int prefillLen = promptLen - prefillStart;

            int firstTokenId;
            // (#1822) Live counters for /v1/status: null (free) unless the server installed them on this request's flow.
            var requestProgress = RequestProgress.Current;
            requestProgress?.BeginPrefill(promptLen, prefillStart);
            long ts0 = EngineClock.GetTimestamp();

            using (var prefillSpan = telemetry.StartPrefill())
            {
                if (useHybrid)
                {
                    // ── Hybrid prefill: CPU model populates a SimpleKvCache, then we hand
                    //    off into the decode-side cache (kvCache) and sample the first
                    //    token from the CPU-produced logits. The decode loop below sees a
                    //    fully populated decode KV cache exactly as if pure-GPU prefill ran.
                    var handoff = _hybridStrategy!.RunPrefill(promptIds.AsSpan(0, promptLen), cacheSize);
                    try
                    {
                        _hybridStrategy.Handoff(handoff.HostCache, kvCache);
                        prefillTicks = handoff.PrefillTicks;

                        using var sampleSpan = telemetry.StartSample();
                        long samplerStart = EngineClock.GetTimestamp();
                        var logitSpan = handoff.LastLogits.AsSpan(0, vocabSize);
                        if (constraint != null)
                            TokenMaskApplier.Apply(logitSpan, constraint.GetAllowedTokens());
                        var (tid, lp) = SampleWithLogprobs(logitSpan);
                        firstTokenId = tid;
                        if (lp.HasValue) logprobsList!.Add(lp.Value);
                        samplerTicks += EngineClock.GetTimestamp() - samplerStart;
                    }
                    finally
                    {
                        handoff.HostCache.Dispose();
                    }
                }
                else if (prefillLen > 0)
                {
                    // Prefill suffix tokens — chunked when a prefill chunk size is configured
                    // (llama.cpp -ub analog); otherwise a single forward pass, as before.
                    using (ITensor prefillLogits = ForwardPrefill(promptIds, prefillStart, prefillLen, kvCache, adapter, mtpState,
                        snapshotAt, (position, isBoundary) => { if (TakeRecurrentCheckpoint(promptIds, position, isBoundary, kvCache, mtpState)) ownsKvCache = false; },
                        _requestStepTokens, cancellationToken, extraCheckpointAt: _extraCheckpoints ? _requestSavePoint : -1))
                    {
                        long ts1 = EngineClock.GetTimestamp();
                        prefillTicks = ts1 - ts0;

                        unsafe
                        {
                            using var sampleSpan = telemetry.StartSample();
                            long samplerStart = EngineClock.GetTimestamp();
                            // GPU/hybrid models return [1, vocabSize] (last token only);
                            // CPU model returns [seqLen, vocabSize]. Use actual shape to index.
                            float* logitPtr = (float*)prefillLogits.DataPointer;
                            int logitRows = prefillLogits.Shape[0];
                            var logitSpan = new Span<float>(logitPtr + (long)(logitRows - 1) * vocabSize, vocabSize);
                            if (constraint != null)
                                TokenMaskApplier.Apply(logitSpan, constraint.GetAllowedTokens());
                            var (tid, lp) = SampleWithLogprobs(logitSpan);
                            firstTokenId = tid;
                            if (lp.HasValue) logprobsList!.Add(lp.Value);
                            samplerTicks += EngineClock.GetTimestamp() - samplerStart;
                        }
                    }
                }
                else if (promptLen > 0)
                {
                    // 100% cache hit — re-forward last prompt token to get logits
                    using (ITensor logits = _model.Forward([promptIds[^1]], [promptLen - 1], deviceId: -1, kvCache, adapter))
                    {
                        long ts1 = EngineClock.GetTimestamp();
                        prefillTicks = ts1 - ts0;

                        unsafe
                        {
                            using var sampleSpan = telemetry.StartSample();
                            long samplerStart = EngineClock.GetTimestamp();
                            var logitSpan = new Span<float>((void*)logits.DataPointer, vocabSize);
                            if (constraint != null)
                                TokenMaskApplier.Apply(logitSpan, constraint.GetAllowedTokens());
                            var (tid, lp) = SampleWithLogprobs(logitSpan);
                            firstTokenId = tid;
                            if (lp.HasValue) logprobsList!.Add(lp.Value);
                            samplerTicks += EngineClock.GetTimestamp() - samplerStart;
                        }
                    }
                }
                else
                {
                    // Unreachable: empty prompt guard ensures promptLen >= 1
                    throw new InvalidOperationException("Prompt is empty after guard.");
                }

                if (prefillSpan is { IsAllDataRequested: true })
                {
                    prefillSpan.SetTag(TelemetryTags.PrefillTokenCount, prefillLen);
                    prefillSpan.SetTag(TelemetryTags.PrefillDurationMs, prefillTicks * 1000.0 / Stopwatch.Frequency);
                }
            }

            telemetry.RecordFirstToken();
            constraint?.Advance(firstTokenId);

            // Check stop conditions for first token
            generatedIds.Add(firstTokenId);
            requestProgress?.BeginDecode(generatedIds);   // (#1822) status reads the list's count from here on
            detok.Append(firstTokenId);

            ReadOnlySpan<char> firstTail = detok.GetTailView(stopTailSize, stopScratch);
            var stopResult = CheckStopConditions(stopConditions, firstTokenId, generatedIds, firstTail);
            if (stopResult != StopResult.Continue)
            {
                bool isStopStringMatch = HasStopStringSuffix(firstTail, stopConditions);
                if (stopResult == StopResult.Stop)
                {
                    if (!isStopStringMatch)
                        generatedIds.RemoveAt(generatedIds.Count - 1);
                    // Stop-string match: keep the last token in the id list; BuildResponse
                    // will trim the matched stop-string suffix at the character boundary.
                }
                else
                    onTokenGenerated?.Invoke(firstTokenId);

                EmitTextForStop(stopResult, isStopStringMatch);

                finishReason = stopResult == StopResult.StopInclude ? FinishReason.Length : FinishReason.Stop;
                StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                telemetry.Complete(promptLen, cachedTokenCount, generatedIds.Count,
                    prefillTicks * 1000.0 / Stopwatch.Frequency,
                    decodeTicks * 1000.0 / Stopwatch.Frequency,
                    finishReason);
                return BuildResponse(promptLen, generatedIds, finishReason,
                    prefillTicks, decodeTicks, samplerTicks, GetKvCacheBytes(kvCache), cachedTokenCount,
                    logprobs: logprobsList?.ToArray(),
                    stopConditionsForSuffixTrim: stopConditions);
            }

            onTokenGenerated?.Invoke(firstTokenId);
            EmitText();

            // A complete constraint that only permits EOS (e.g. a one-letter answer) has nothing left to say:
            // stop now instead of spending a forward pass to sample the forced EOS (~23 ms on Tev1-4B/Vulkan).
            if (ConstraintIsTerminal(constraint))
            {
                FlushText();
                StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                telemetry.Complete(promptLen, cachedTokenCount, generatedIds.Count,
                    prefillTicks * 1000.0 / Stopwatch.Frequency,
                    decodeTicks * 1000.0 / Stopwatch.Frequency,
                    FinishReason.Stop);
                return BuildResponse(promptLen, generatedIds, FinishReason.Stop,
                    prefillTicks, decodeTicks, samplerTicks, GetKvCacheBytes(kvCache), cachedTokenCount,
                    logprobs: logprobsList?.ToArray(),
                    stopConditionsForSuffixTrim: stopConditions);
            }

            int specDrafted = 0, specAccepted = 0, specSteps = 0;
            bool useDraftSpec = UseDraftSpec(captureLogprobs, options, kvCache, adapter);
            bool useLookupSpec = UsePromptLookup(useDraftSpec, useMtp, captureLogprobs, options, kvCache, adapter);
            int mtpFallbackStep = 0;                // > 0: the MTP rounds measured slower than plain decode; plain decode resumes at this step (#900)
            long mtpTicks = 0; int mtpTokens = 0;   // MTP-segment wall ticks / committed tokens, for the adaptive gate

            // Decode loop (speculative decode disabled when logprobs requested — no per-position logit access;
            // also disabled when sampling isn't effectively greedy, since non-greedy acceptance is not yet
            // distributionally correct under the sampler pipeline — see Wave 8 / issue #121).
            if (useDraftSpec || useLookupSpec)
            {
                // ── Speculative decode loop ──
                var specDecoder = new SpeculativeDecoder(
                    greedy: true, seed: options.Seed);
                Core.Attention.IKvCache? draftKvCache = useDraftSpec ? AllocateDraftKvCache(cacheSize) : null;
                // #2290: the suffix automaton supersedes the n-gram index; a forced-only planner keeps the index for the rounds it has no forced run for.
                HybridDraftPlanner? planner = useLookupSpec && _hybridStandalone ? CreateHybridPlanner(promptIds, generatedIds) : null;
                PromptLookupDrafter? lookup = useLookupSpec && _promptLookup is not null && planner?.Options.Suffix != true
                    ? CreatePromptLookupDrafter(promptIds, generatedIds, cacheSize) : null;
                int specK = Math.Min(planner is null && lookup is null ? _speculativeCandidates : LookupWindow(planner, lookup), _model.MaxAllRowLogitsLength - 1);
                int[] specBuffer = ArrayPool<int>.Shared.Rent(specK + 1);
                int[] plannedBuffer = planner is null ? [] : ArrayPool<int>.Shared.Rent(specK + 1);
                try
                {
                    // Prefill draft model with prompt
                    if (draftKvCache is not null)
                        PrefillDraftModel(promptIds, draftKvCache);

                    int step = 1;
                    while (step < maxTokens)
                    {
                        cancellationToken.ThrowIfCancellationRequested();

                        int pos = promptLen + step - 1;
                        if (pos >= cacheSize) break;

                        int remaining = maxTokens - step;
                        int k = Math.Min(specK, remaining);

                        int planN = 0; DraftSource planSrc = DraftSource.None;
                        if (planner is not null)
                            planN = planner.Plan(constraint, Math.Min(k, HybridWindow), plannedBuffer, out planSrc);

                        var result = planner is not null && (planN > 0 || lookup is null)
                            ? specDecoder.PlannedAndVerify(_model, kvCache, plannedBuffer.AsSpan(0, planN), generatedIds[^1], constraint, pos, vocabSize, specBuffer, adapter)
                            : lookup is not null
                            ? specDecoder.LookupAndVerify(_model, kvCache, lookup, generatedIds[^1], constraint, pos, vocabSize, Math.Min(k, _promptLookup!.DraftTokens), specBuffer, adapter)
                            : specDecoder.DraftAndVerify(
                                _model, _draftModel!, kvCache, draftKvCache!,
                                pipeline, generatedIds, constraint,
                                pos, vocabSize, _draftModel!.Config.VocabSize, k, specBuffer, adapter);

                        if (result.AcceptedCount == 0) break;

                        if (planner is not null && planSrc != DraftSource.None)   // a round with no forced / suffix draft says nothing about them (and must not trace)
                        {
                            planner.Record(planSrc, result.DraftedCount, Math.Max(result.AcceptedCount - 1, 0));
                            if (MtpAdaptiveGate.TraceEnabled && (planner.ForcedRounds + planner.SuffixRounds) % 16 == 0) Console.Error.WriteLine(planner.Describe());
                        }
                        decodeTicks += result.DraftTicks + result.VerifyTicks;
                        specDrafted += result.DraftedCount;
                        specSteps++;

                        // Constraint is already advanced inside DraftAndVerify — do NOT advance again here.
                        // Only count tokens that actually make it into output (stop conditions may discard some).
                        bool shouldBreak = false;
                        for (int i = 0; i < result.AcceptedCount && step < maxTokens; i++)   // a full round plus its bonus can overshoot max_tokens by one
                        {
                            int tokenId = specBuffer[i];
                            generatedIds.Add(tokenId);
                            lookup?.Append(tokenId);
                            planner?.Append(tokenId);
                            detok.Append(tokenId);

                            ReadOnlySpan<char> specTail = detok.GetTailView(stopTailSize, stopScratch);
                            stopResult = CheckStopConditions(stopConditions, tokenId, generatedIds, specTail);
                            if (stopResult != StopResult.Continue)
                            {
                                bool isStopStringMatch = HasStopStringSuffix(specTail, stopConditions);
                                if (stopResult == StopResult.Stop)
                                {
                                    if (!isStopStringMatch)
                                        generatedIds.RemoveAt(generatedIds.Count - 1);
                                    // Stop-string match: keep the last token; trim suffix in BuildResponse.
                                }
                                else
                                {
                                    if (i < result.AcceptedCount - 1) specAccepted++;   // drafts only: the round's last token is the target's own
                                    onTokenGenerated?.Invoke(tokenId);
                                }

                                EmitTextForStop(stopResult, isStopStringMatch);

                                finishReason = stopResult == StopResult.StopInclude ? FinishReason.Length : FinishReason.Stop;
                                shouldBreak = true;
                                break;
                            }

                            if (i < result.AcceptedCount - 1) specAccepted++;   // drafts only: the round's last token is the target's own
                            onTokenGenerated?.Invoke(tokenId);
                            EmitText();
                            step++;
                        }

                        if (shouldBreak) break;
                    }
                }
                finally
                {
                    draftKvCache?.Dispose();
                    lookup?.Dispose();
                    if (planner is not null) ArrayPool<int>.Shared.Return(plannedBuffer);
                    ArrayPool<int>.Shared.Return(specBuffer);
                }
            }
            else if (useMtp)
            {
                // ── MTP self-speculative decode loop (issue #253): the target model's own
                //    lightweight head drafts candidates from its own hidden state — no second
                //    model, no second full-model KV-cache, just the model's own IMtpState. ──
                var mtpDecoder = new MtpSpeculativeDecoder();
                HybridDraftPlanner? hybrid = CreateHybridPlanner(promptIds, generatedIds);
                int extWindow = HybridWindow;
                int[] extBuffer = hybrid is null ? [] : ArrayPool<int>.Shared.Rent(extWindow);
                int[] specBuffer = ArrayPool<int>.Shared.Rent(Math.Max(_mtpCandidates, extWindow) + 1);
                var mtpCtl = mtpGate is { } mtpG ? new MtpRoundController(mtpG.CostModel, _mtpCandidates, calibratePlain: mtpG.NeedsPlainReference(maxTokens - 1), gate: mtpG, keepContextWhenClosed: mtpState!.KeepsContextWhilePlain) : null;
                mtpDecoder.DraftContinuation = mtpCtl is not null ? mtpCtl : greedyPinned ? MtpFixedDraftRule.FromEnvironment() : null;   // #2239 M2: confidence-gated draft length (a no-op unless the model reports draft confidence); pinned greedy takes the clock-free rule so its text still repeats
                MtpWarmUp.EnsureWarm(_model, kvCache, mtpState!, Math.Min(_mtpCandidates, _model.MtpMaxDraftTokens));   // block drafters: first-use pipelines before the timed rounds (#2430)
                try
                {
                    int step = 1;
                    while (step < maxTokens)
                    {
                        cancellationToken.ThrowIfCancellationRequested();

                        int pos = promptLen + step - 1;
                        if (pos >= cacheSize) break;

                        // The measured MTP round cost per token is above plain decode's: finish this request on the plain loop below.
                        if (mtpCtl is { KeepsContextWhenClosed: true }) mtpCtl.UpdateClosedState(mtpGate!.PlainMsPerToken);   // block drafters: pause and re-probe in place (#2430)
                        else if (mtpCtl is not null && mtpCtl.ShouldFallBack(mtpGate!.PlainMsPerToken)) { mtpFallbackStep = step; mtpCtl.RecordFallback(); break; }

                        int remaining = maxTokens - step;
                        int k = mtpCtl?.NextK(remaining) ?? Math.Min(_mtpCandidates, remaining);

                        // #2290: a constraint-forced run or a suffix-automaton continuation replaces the head's draft for this round.
                        int extN = 0; DraftSource extSrc = DraftSource.None;
                        if (hybrid is not null && k > 0)
                            extN = hybrid.Plan(constraint, Math.Min(extWindow, remaining), extBuffer, out extSrc);

                        var result = mtpDecoder.DraftAndVerify(
                            _model, kvCache, mtpState!,
                            pipeline, generatedIds, constraint,
                            pos, vocabSize, extN > 0 ? extN : k, specBuffer, allowZeroDraft: true, adapter: adapter, externalDrafts: extBuffer.AsSpan(0, extN));

                        if (result.AcceptedCount == 0) break;

                        // Whole-round wall time (draft + verify + restore/absorb): the draft + verify sum omits the post-verify state restore.
                        decodeTicks += result.RoundTicks;
                        // Zero-draft calibration rounds are plain decode steps: they stay out of the MTP segment, so the end-of-request record
                        // hands them to the gate as the plain sample.
                        // Rounds drafted by the forced / suffix sources stay out of the head's gate and K statistics: they say nothing about the head.
                        if (extN > 0)
                        {
                            hybrid!.Record(extSrc, result.DraftedCount, Math.Max(result.AcceptedCount - 1, 0));
                            if (MtpAdaptiveGate.TraceEnabled && (hybrid.ForcedRounds + hybrid.SuffixRounds) % 16 == 0) Console.Error.WriteLine(hybrid.Describe());
                        }
                        else
                        {
                            if (result.DraftedCount > 0)
                            {
                                mtpTicks += result.RoundTicks;
                                mtpTokens += result.AcceptedCount;
                            }
                            mtpCtl?.Record(result.DraftedCount, result.AcceptedCount, result.RoundTicks * 1000.0 / Stopwatch.Frequency, result.DraftTicks * 1000.0 / Stopwatch.Frequency, result.VerifyTicks * 1000.0 / Stopwatch.Frequency);
                        }
                        specDrafted += result.DraftedCount;
                        specSteps++;

                        // Constraint is already advanced inside DraftAndVerify — do NOT advance again here.
                        bool shouldBreak = false;
                        for (int i = 0; i < result.AcceptedCount; i++)
                        {
                            int tokenId = specBuffer[i];
                            generatedIds.Add(tokenId);
                            hybrid?.Append(tokenId);
                            detok.Append(tokenId);

                            // The MTP loop postdates #296, so it never received that PR's
                            // keep-the-token treatment; apply it here too, otherwise this path
                            // alone still drops the whole partially-output final token.
                            ReadOnlySpan<char> mtpTail = detok.GetTailView(stopTailSize, stopScratch);
                            stopResult = CheckStopConditions(stopConditions, tokenId, generatedIds, mtpTail);
                            if (stopResult != StopResult.Continue)
                            {
                                bool isStopStringMatch = HasStopStringSuffix(mtpTail, stopConditions);
                                if (stopResult == StopResult.Stop)
                                {
                                    if (!isStopStringMatch)
                                        generatedIds.RemoveAt(generatedIds.Count - 1);
                                    // Stop-string match: keep the last token; trim suffix in BuildResponse.
                                }
                                else
                                {
                                    if (i < result.AcceptedCount - 1) specAccepted++;   // drafts only: the round's last token is the target's own (#1243)
                                    onTokenGenerated?.Invoke(tokenId);
                                }

                                EmitTextForStop(stopResult, isStopStringMatch);

                                finishReason = stopResult == StopResult.StopInclude ? FinishReason.Length : FinishReason.Stop;
                                shouldBreak = true;
                                break;
                            }

                            if (i < result.AcceptedCount - 1) specAccepted++;   // drafts only (#1243)
                            onTokenGenerated?.Invoke(tokenId);
                            EmitText();
                            step++;
                        }

                        if (shouldBreak) break;
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(specBuffer);
                    if (hybrid is not null) ArrayPool<int>.Shared.Return(extBuffer);
                }
            }

            // Plain decode: the default, and the tail of a request whose MTP rounds fell back (mtpFallbackStep).
            if (!useDraftSpec && !useLookupSpec && (!useMtp || mtpFallbackStep > 0))
            {
                // ── Standard decode loop: one token at a time ──
                for (int step = mtpFallbackStep > 0 ? mtpFallbackStep : 1; step < maxTokens; step++)
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    int pos = promptLen + step - 1;
                    if (pos >= cacheSize)
                        break;

                    using var decodeStepSpan = telemetry.StartDecodeStep(step);

                    int lastToken = generatedIds[^1];
                    int nextTokenId;

                    long fwdStart = EngineClock.GetTimestamp();
                    using (ITensor logits = _model.Forward([lastToken], [pos], deviceId: -1, kvCache, adapter))
                    {
                        decodeTicks += EngineClock.GetTimestamp() - fwdStart;

                        unsafe
                        {
                            using var sampleSpan = telemetry.StartSample();
                            long samplerStart = EngineClock.GetTimestamp();
                            var logitSpan = new Span<float>((void*)logits.DataPointer, vocabSize);
                            if (constraint != null)
                                TokenMaskApplier.Apply(logitSpan, constraint.GetAllowedTokens());
                            var (tid, lp) = SampleWithLogprobs(logitSpan);
                            nextTokenId = tid;
                            if (lp.HasValue) logprobsList!.Add(lp.Value);
                            samplerTicks += EngineClock.GetTimestamp() - samplerStart;
                        }
                    }

                    constraint?.Advance(nextTokenId);

                    generatedIds.Add(nextTokenId);
                    detok.Append(nextTokenId);

                    ReadOnlySpan<char> decTail = detok.GetTailView(stopTailSize, stopScratch);
                    stopResult = CheckStopConditions(stopConditions, nextTokenId, generatedIds, decTail);
                    if (stopResult != StopResult.Continue)
                    {
                        bool isStopStringMatch = HasStopStringSuffix(decTail, stopConditions);
                        if (stopResult == StopResult.Stop)
                        {
                            if (!isStopStringMatch)
                                generatedIds.RemoveAt(generatedIds.Count - 1);
                            // Stop-string match: keep the last token; trim suffix in BuildResponse.
                        }
                        else
                            onTokenGenerated?.Invoke(nextTokenId);

                        EmitTextForStop(stopResult, isStopStringMatch);

                        finishReason = stopResult == StopResult.StopInclude ? FinishReason.Length : FinishReason.Stop;
                        break;
                    }

                    onTokenGenerated?.Invoke(nextTokenId);
                    EmitText();

                    if (ConstraintIsTerminal(constraint))
                    {
                        finishReason = FinishReason.Stop;
                        break;
                    }
                }
            }

            // Releases text still withheld because it could have begun a stop string, for every
            // ending that did not go through EmitTextForStop (length limit, KV-cache exhaustion,
            // a speculative round accepting nothing), plus any incomplete character held back.
            // Idempotent once the buffers are empty.
            FlushText();

            StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
            telemetry.Complete(promptLen, cachedTokenCount, generatedIds.Count,
                prefillTicks * 1000.0 / Stopwatch.Frequency,
                decodeTicks * 1000.0 / Stopwatch.Frequency,
                finishReason);
            RecordMtpGate(mtpGate, useMtp, generatedIds.Count, mtpTicks, mtpTokens, decodeTicks, samplerTicks, fellBack: mtpFallbackStep > 0);
            return BuildResponse(promptLen, generatedIds, finishReason,
                prefillTicks, decodeTicks, samplerTicks, GetKvCacheBytes(kvCache), cachedTokenCount,
                specDrafted, specAccepted, specSteps, logprobsList?.ToArray(),
                stopConditionsForSuffixTrim: stopConditions);
        }
        finally
        {
            DropRecurrentPrefixIfRequestFailed();
            ArrayPool<char>.Shared.Return(stopScratch);
            ReleaseRequestMtpState(mtpState);
            if (ownsKvCache)
            {
                // A request that fails before RecordCompletion must still give back its trie admission (issue #1589).
                if (kvCache is KvCache.PagedKvCache abandoned) _prefixTrieManager?.Abandon(abandoned);
                kvCache.Dispose();
            }
            telemetry.RequestSpan?.Dispose();
        }
    }

    /// <summary>
    /// Streams generated tokens as an async enumerable, yielding each token with incremental text,
    /// finish reason, and timings on the final token.
    /// </summary>
    /// <param name="prompt">Input text prompt.</param>
    /// <param name="options">Inference options controlling sampling and stopping. Null uses defaults.</param>
    /// <param name="cancellationToken">Token to cancel generation cooperatively between decode steps.</param>
    /// <param name="adapter">Optional LoRA adapter to apply during the forward passes (Phase 4c).</param>
    /// <returns>An async enumerable of <see cref="GenerationToken"/> values.</returns>
    private async IAsyncEnumerable<GenerationToken> GenerateStreamingTokensCoreAsync(
        string prompt,
        InferenceOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default,
        ILoraAdapter? adapter = null)
    {
        options ??= new InferenceOptions();
        adapter = EffectiveAdapter(adapter);   // see GenerateCore
        LoraAdmission.EnsureSupported(_model, adapter);   // #2108: refuse before any prefill, never run the base model and drop the adapter

        int[] promptIds = _tokenizer.Encode(prompt);
        promptIds = ExpandImagePlaceholders(promptIds, options, adapter);
        adapter = TextGraphAdapter(adapter);   // a vision-only adapter (#2170) has nothing to apply to the text graph
        int promptLen = promptIds.Length;
        int maxTokens = options.MaxTokens;
        int vocabSize = _model.Config.VocabSize;

        // Guard: empty prompt — use BOS token as seed
        if (promptLen == 0)
        {
            promptIds = [_tokenizer.BosTokenId];
            promptLen = 1;
        }

        // Guard: MaxTokens=0 — yield nothing
        if (maxTokens <= 0)
            yield break;

        cancellationToken.ThrowIfCancellationRequested();

        var telemetry = new TelemetryRecorder(_model.Config, options);

        // Build sampling pipeline
        var pipeline = new SamplerPipeline(options, _tokenizer);

        // Logprobs capture setup
        bool captureLogprobs = options.Logprobs;
        int topLogprobs = Math.Clamp(options.TopLogprobs, 0, 20);

        // Build decoding constraint for structured output
        IDecodingConstraint? constraint = CreateResponseConstraint(options.ResponseFormat);

        // Build stop conditions
        List<IStopCondition> stopConditions;
        if (options.StopConditions is not null)
        {
            stopConditions = new List<IStopCondition>(options.StopConditions);
        }
        else
        {
            stopConditions = new List<IStopCondition>
            {
                EndOfGenerationTokens.CreateStopCondition(_tokenizer, options),
                new MaxTokensStopCondition(maxTokens)
            };
            if (RepeatGuardStopCondition.Create(options.RepeatGuardLimit) is { } repeatGuard)
                stopConditions.Add(repeatGuard); // #1291
            stopConditions.AddRange(StopStringCondition.CreateAll(options));
        }

        // Resolve KV-cache: reuse from prefix cache or allocate fresh
        var (kvCache, cachedTokenCount, ownsKvCache) = ResolveKvCache(promptIds, promptLen, maxTokens, out int snapshotAt, options.GenerationPromptSuffix, adapter, options.SavePointPrefix);
        RecordPrefixLookup(cachedTokenCount);
        _recurrentPrefixRequestPending = _recurrentPrefixEnabled;
        long kvBytes = GetKvCacheBytes(kvCache);

        // Hybrid mode: same gating as the non-streaming path, MTP on a prefix hit included (issue #1088).
        bool greedyPinned = IsGreedyGatePinned(pipeline.IsStochastic);   // #2479: greedy requests take a timing-free MTP decision
        _model.SetRequestDeterminism(!pipeline.IsStochastic && DotLLM.Core.Configuration.DeterministicMode.PinsGreedyMtpGate);   // #2270: a greedy request uses the constants-only CUDA expert split; a sampled one keeps the timed one
        var mtpGate = greedyPinned ? null : GateFor(pipeline.IsStochastic, adapter)?.ForContext(promptLen);
        var resumedMtp = TakeResumedMtpState();
        // The prefix-hit condition goes first: a context-gated drafter (IContextGatedMtp) attaches inside ShouldUseMtp, and a hit without a resumed head cannot speculate anyway.
        bool useMtp = (cachedTokenCount == 0 || resumedMtp is not null) && ShouldUseMtp(captureLogprobs, (int)Math.Min((long)promptLen + maxTokens, int.MaxValue), adapter)
            && (greedyPinned ? MtpAdaptiveGate.PinnedShouldUseMtp(_model.MtpGatePriorBytes, maxTokens) : mtpGate?.ShouldUseMtp(maxTokens) ?? true);
        TraceGate(mtpGate, pipeline.IsStochastic, useMtp, captureLogprobs, cachedTokenCount);
        if (useMtp)
            _model.TrySetAllRowLogitsLimit(Math.Max(_mtpCandidates, HybridWindow) + 1);
        bool useHybrid = _hybridStrategy is not null
            && _hybridStrategy.ShouldRunHybrid(promptLen)
            && _requestImages is null   // #2447: the split prefill takes token ids only, so it would answer from the placeholder rows
            && cachedTokenCount == 0
            && _draftModel is null
            && !useMtp;

        // Stop-check scratch buffer: rented up-front and returned in the outer finally. try/finally
        // is preserved across yield points by the async-iterator state machine, so Return runs on
        // normal completion, exception, or consumer-side cancellation (Dispose of the enumerator).
        int stopTailSize = ComputeStopTailSize(stopConditions);
        char[] stopScratch = ArrayPool<char>.Shared.Rent(stopTailSize);
        DotLLM.Core.Models.IMtpState? mtpState = AcquireRequestMtpState(useMtp, snapshotAt, cachedTokenCount, resumedMtp, useHybrid, mtpGate, kvCache, greedyPinned);
        var generatedIds = new List<int>(maxTokens);
        long prefillTicks = 0;
        long decodeTicks = 0;
        long mtpTicks = 0; int mtpTokens = 0;   // MTP-segment wall ticks / committed tokens, for the adaptive gate (read in the finally)
        int mtpFallbackStep = 0;                // > 0: the MTP rounds measured slower than plain decode; plain decode resumes at this step (#900)
        long samplerTicks = 0;

        try
        {
            int cacheSize = kvCache.MaxLength;

            // Incremental detokenizer: O(1) amortized per token for stop-check + streaming delta,
            // instead of decoding the full generated sequence at every step.
            var detok = new IncrementalDetokenizer(_tokenizer, initialCapacity: Math.Max(64, maxTokens * 4));

            // Local helper: snapshot log-softmax before sampling (which modifies logits in-place),
            // sample a token, then build logprob info.
            (int tokenId, TokenLogprobInfo? logprob) SampleWithLogprobs(Span<float> logitSpan)
            {
                float[]? lsBuf = captureLogprobs ? LogprobsCapture.ComputeLogSoftmax(logitSpan) : null;
                int tokenId = pipeline.Sample(logitSpan, generatedIds);
                TokenLogprobInfo? info = null;
                if (lsBuf != null)
                {
                    info = LogprobsCapture.BuildInfo(lsBuf.AsSpan(0, vocabSize), vocabSize, tokenId, topLogprobs, _tokenizer);
                    ArrayPool<float>.Shared.Return(lsBuf);
                }
                return (tokenId, info);
            }

            // Prefill: run only new suffix tokens through the model
            int prefillStart = cachedTokenCount;
            int prefillLen = promptLen - prefillStart;

            int firstTokenId;
            TokenLogprobInfo? firstLogprobInfo = null;
            // (#1822) Live counters for /v1/status: null (free) unless the server installed them on this request's flow.
            var requestProgress = RequestProgress.Current;
            requestProgress?.BeginPrefill(promptLen, prefillStart);
            long ts0 = EngineClock.GetTimestamp();

            using (var prefillSpan = telemetry.StartPrefill())
            {
                if (useHybrid)
                {
                    // ── Hybrid prefill: CPU populates a SimpleKvCache, hand off to kvCache.
                    var handoff = _hybridStrategy!.RunPrefill(promptIds.AsSpan(0, promptLen), cacheSize);
                    try
                    {
                        _hybridStrategy.Handoff(handoff.HostCache, kvCache);
                        prefillTicks = handoff.PrefillTicks;

                        using var sampleSpan = telemetry.StartSample();
                        long samplerStart = EngineClock.GetTimestamp();
                        var logitSpan = handoff.LastLogits.AsSpan(0, vocabSize);
                        if (constraint != null)
                            TokenMaskApplier.Apply(logitSpan, constraint.GetAllowedTokens());
                        (firstTokenId, firstLogprobInfo) = SampleWithLogprobs(logitSpan);
                        samplerTicks += EngineClock.GetTimestamp() - samplerStart;
                    }
                    finally
                    {
                        handoff.HostCache.Dispose();
                    }
                }
                else if (prefillLen > 0)
                {
                    // Prefill suffix tokens — chunked when a prefill chunk size is configured
                    // (llama.cpp -ub analog); otherwise a single forward pass, as before.
                    using (ITensor prefillLogits = ForwardPrefill(promptIds, prefillStart, prefillLen, kvCache, adapter, mtpState,
                        snapshotAt, (position, isBoundary) => { if (TakeRecurrentCheckpoint(promptIds, position, isBoundary, kvCache, mtpState)) ownsKvCache = false; },
                        _requestStepTokens, cancellationToken, extraCheckpointAt: _extraCheckpoints ? _requestSavePoint : -1))
                    {
                        long ts1 = EngineClock.GetTimestamp();
                        prefillTicks = ts1 - ts0;

                        unsafe
                        {
                            using var sampleSpan = telemetry.StartSample();
                            long samplerStart = EngineClock.GetTimestamp();
                            // GPU/hybrid models return [1, vocabSize] (last token only);
                            // CPU model returns [seqLen, vocabSize]. Use actual shape to index.
                            float* logitPtr = (float*)prefillLogits.DataPointer;
                            int logitRows = prefillLogits.Shape[0];
                            var logitSpan = new Span<float>(logitPtr + (long)(logitRows - 1) * vocabSize, vocabSize);
                            if (constraint != null)
                                TokenMaskApplier.Apply(logitSpan, constraint.GetAllowedTokens());
                            (firstTokenId, firstLogprobInfo) = SampleWithLogprobs(logitSpan);
                            samplerTicks += EngineClock.GetTimestamp() - samplerStart;
                        }
                    }
                }
                else if (promptLen > 0)
                {
                    // 100% cache hit — re-forward last prompt token to get logits
                    using (ITensor logits = _model.Forward([promptIds[^1]], [promptLen - 1], deviceId: -1, kvCache, adapter))
                    {
                        long ts1 = EngineClock.GetTimestamp();
                        prefillTicks = ts1 - ts0;

                        unsafe
                        {
                            using var sampleSpan = telemetry.StartSample();
                            long samplerStart = EngineClock.GetTimestamp();
                            var logitSpan = new Span<float>((void*)logits.DataPointer, vocabSize);
                            if (constraint != null)
                                TokenMaskApplier.Apply(logitSpan, constraint.GetAllowedTokens());
                            (firstTokenId, firstLogprobInfo) = SampleWithLogprobs(logitSpan);
                            samplerTicks += EngineClock.GetTimestamp() - samplerStart;
                        }
                    }
                }
                else
                {
                    // Unreachable: empty prompt guard ensures promptLen >= 1
                    throw new InvalidOperationException("Prompt is empty after guard.");
                }

                if (prefillSpan is { IsAllDataRequested: true })
                {
                    prefillSpan.SetTag(TelemetryTags.PrefillTokenCount, prefillLen);
                    prefillSpan.SetTag(TelemetryTags.PrefillDurationMs, prefillTicks * 1000.0 / Stopwatch.Frequency);
                }
            }

            telemetry.RecordFirstToken();
            constraint?.Advance(firstTokenId);

            // Check stop conditions for first token
            generatedIds.Add(firstTokenId);
            requestProgress?.BeginDecode(generatedIds);   // (#1822) status reads the list's count from here on
            detok.Append(firstTokenId);

            var stopResult = CheckStopConditions(stopConditions, firstTokenId, generatedIds,
                detok.GetTailView(stopTailSize, stopScratch));
            if (stopResult != StopResult.Continue)
            {
                var fr = stopResult == StopResult.StopInclude ? FinishReason.Length : FinishReason.Stop;

                if (stopResult == StopResult.Stop)
                {
                    generatedIds.RemoveAt(generatedIds.Count - 1);
                    StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                    var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount);
                    yield return new GenerationToken(firstTokenId, detok.TakeWithheld(), fr, timings, firstLogprobInfo, GeneratedTokenCount: generatedIds.Count);
                }
                else
                {
                    StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                    var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount);
                    string text = detok.TakeDelta(flushIncomplete: true);
                    yield return new GenerationToken(firstTokenId, text, fr, timings, firstLogprobInfo, GeneratedTokenCount: generatedIds.Count);
                }
                yield break;
            }

            // Yield first token — check if it's also the last (maxTokens == 1)
            {
                bool firstIsLast = maxTokens <= 1;
                string text = detok.TakeDelta(flushIncomplete: firstIsLast);
                if (firstIsLast)
                {
                    StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                    var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount);
                    yield return new GenerationToken(firstTokenId, text, FinishReason.Length, timings, firstLogprobInfo, GeneratedTokenCount: generatedIds.Count);
                    yield break;
                }
                yield return new GenerationToken(firstTokenId, text, null, Logprobs: firstLogprobInfo);
            }

            int specDrafted = 0, specAccepted = 0, specSteps = 0;
            bool useDraftSpec = UseDraftSpec(captureLogprobs, options, kvCache, adapter);
            bool useLookupSpec = UsePromptLookup(useDraftSpec, useMtp, captureLogprobs, options, kvCache, adapter);

            // Speculative decode disabled when logprobs requested — no per-position logit access.
            // Also disabled when sampling isn't effectively greedy (see Wave 8 / issue #121).
            if (useDraftSpec || useLookupSpec)
            {
                // ── Speculative decode loop ──
                var specDecoder = new SpeculativeDecoder(
                    greedy: true, seed: options.Seed);
                Core.Attention.IKvCache? draftKvCache = useDraftSpec ? AllocateDraftKvCache(cacheSize) : null;
                // #2290: the suffix automaton supersedes the n-gram index; a forced-only planner keeps the index for the rounds it has no forced run for.
                HybridDraftPlanner? planner = useLookupSpec && _hybridStandalone ? CreateHybridPlanner(promptIds, generatedIds) : null;
                PromptLookupDrafter? lookup = useLookupSpec && _promptLookup is not null && planner?.Options.Suffix != true
                    ? CreatePromptLookupDrafter(promptIds, generatedIds, cacheSize) : null;
                int specK = Math.Min(planner is null && lookup is null ? _speculativeCandidates : LookupWindow(planner, lookup), _model.MaxAllRowLogitsLength - 1);
                int[] specBuffer = ArrayPool<int>.Shared.Rent(specK + 1);
                int[] plannedBuffer = planner is null ? [] : ArrayPool<int>.Shared.Rent(specK + 1);
                try
                {
                    if (draftKvCache is not null)
                        PrefillDraftModel(promptIds, draftKvCache);

                    int step = 1;
                    while (step < maxTokens)
                    {
                        cancellationToken.ThrowIfCancellationRequested();

                        int pos = promptLen + step - 1;
                        if (pos >= cacheSize) break;

                        int remaining = maxTokens - step;
                        int kk = Math.Min(specK, remaining);

                        int planN = 0; DraftSource planSrc = DraftSource.None;
                        if (planner is not null)
                            planN = planner.Plan(constraint, Math.Min(kk, HybridWindow), plannedBuffer, out planSrc);

                        var result = planner is not null && (planN > 0 || lookup is null)
                            ? specDecoder.PlannedAndVerify(_model, kvCache, plannedBuffer.AsSpan(0, planN), generatedIds[^1], constraint, pos, vocabSize, specBuffer, adapter)
                            : lookup is not null
                            ? specDecoder.LookupAndVerify(_model, kvCache, lookup, generatedIds[^1], constraint, pos, vocabSize, Math.Min(kk, _promptLookup!.DraftTokens), specBuffer, adapter)
                            : specDecoder.DraftAndVerify(
                                _model, _draftModel!, kvCache, draftKvCache!,
                                pipeline, generatedIds, constraint,
                                pos, vocabSize, _draftModel!.Config.VocabSize, kk, specBuffer, adapter);

                        if (result.AcceptedCount == 0) break;

                        if (planner is not null && planSrc != DraftSource.None)   // a round with no forced / suffix draft says nothing about them (and must not trace)
                        {
                            planner.Record(planSrc, result.DraftedCount, Math.Max(result.AcceptedCount - 1, 0));
                            if (MtpAdaptiveGate.TraceEnabled && (planner.ForcedRounds + planner.SuffixRounds) % 16 == 0) Console.Error.WriteLine(planner.Describe());
                        }
                        decodeTicks += result.DraftTicks + result.VerifyTicks;
                        specDrafted += result.DraftedCount;
                        specSteps++;

                        // Constraint is already advanced inside DraftAndVerify — do NOT advance again here.
                        // Only count tokens that actually make it into output.
                        bool shouldBreak = false;
                        for (int i = 0; i < result.AcceptedCount; i++)
                        {
                            int tokenId = specBuffer[i];
                            generatedIds.Add(tokenId);
                            lookup?.Append(tokenId);
                            planner?.Append(tokenId);
                            detok.Append(tokenId);

                            stopResult = CheckStopConditions(stopConditions, tokenId, generatedIds,
                                detok.GetTailView(stopTailSize, stopScratch));
                            if (stopResult != StopResult.Continue)
                            {
                                var fr = stopResult == StopResult.StopInclude ? FinishReason.Length : FinishReason.Stop;
                                if (stopResult == StopResult.Stop)
                                {
                                    generatedIds.RemoveAt(generatedIds.Count - 1);
                                    StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                                    var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount, specDrafted, specAccepted, specSteps);
                                    yield return new GenerationToken(tokenId, detok.TakeWithheld(), fr, timings, GeneratedTokenCount: generatedIds.Count);
                                }
                                else
                                {
                                    if (i < result.AcceptedCount - 1) specAccepted++;   // drafts only: the round's last token is the target's own
                                    StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                                    var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount, specDrafted, specAccepted, specSteps);
                                    string text = detok.TakeDelta(flushIncomplete: true);
                                    yield return new GenerationToken(tokenId, text, fr, timings, GeneratedTokenCount: generatedIds.Count);
                                }
                                shouldBreak = true;
                                yield break;
                            }

                            if (i < result.AcceptedCount - 1) specAccepted++;   // drafts only: the round's last token is the target's own

                            // Yield each accepted token
                            {
                                bool isLastStep = (step + 1 >= maxTokens) || (promptLen + step >= cacheSize);
                                string text = detok.TakeDelta(flushIncomplete: isLastStep && i == result.AcceptedCount - 1);
                                if (isLastStep && i == result.AcceptedCount - 1)
                                {
                                    StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                                    var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount, specDrafted, specAccepted, specSteps);
                                    yield return new GenerationToken(tokenId, text, FinishReason.Length, timings, GeneratedTokenCount: generatedIds.Count);
                                    shouldBreak = true;
                                    break;
                                }
                                yield return new GenerationToken(tokenId, text, null);
                            }

                            step++;
                        }

                        if (shouldBreak) yield break;
                    }
                }
                finally
                {
                    draftKvCache?.Dispose();
                    lookup?.Dispose();
                    if (planner is not null) ArrayPool<int>.Shared.Return(plannedBuffer);
                    ArrayPool<int>.Shared.Return(specBuffer);
                }
            }
            else if (useMtp)
            {
                // ── MTP self-speculative decode loop (issue #253) — streaming variant. ──
                var mtpDecoder = new MtpSpeculativeDecoder();
                HybridDraftPlanner? hybrid = CreateHybridPlanner(promptIds, generatedIds);
                int extWindow = HybridWindow;
                int[] extBuffer = hybrid is null ? [] : ArrayPool<int>.Shared.Rent(extWindow);
                int[] specBuffer = ArrayPool<int>.Shared.Rent(Math.Max(_mtpCandidates, extWindow) + 1);
                var mtpCtl = mtpGate is { } mtpG ? new MtpRoundController(mtpG.CostModel, _mtpCandidates, calibratePlain: mtpG.NeedsPlainReference(maxTokens - 1), gate: mtpG, keepContextWhenClosed: mtpState!.KeepsContextWhilePlain) : null;
                mtpDecoder.DraftContinuation = mtpCtl is not null ? mtpCtl : greedyPinned ? MtpFixedDraftRule.FromEnvironment() : null;   // #2239 M2: confidence-gated draft length (a no-op unless the model reports draft confidence); pinned greedy takes the clock-free rule so its text still repeats
                MtpWarmUp.EnsureWarm(_model, kvCache, mtpState!, Math.Min(_mtpCandidates, _model.MtpMaxDraftTokens));   // block drafters: first-use pipelines before the timed rounds (#2430)
                try
                {
                    int step = 1;
                    while (step < maxTokens)
                    {
                        cancellationToken.ThrowIfCancellationRequested();

                        int pos = promptLen + step - 1;
                        if (pos >= cacheSize) break;

                        // See the non-streaming loop: fall back to plain decode when MTP measures slower.
                        if (mtpCtl is { KeepsContextWhenClosed: true }) mtpCtl.UpdateClosedState(mtpGate!.PlainMsPerToken);   // block drafters: pause and re-probe in place (#2430)
                        else if (mtpCtl is not null && mtpCtl.ShouldFallBack(mtpGate!.PlainMsPerToken)) { mtpFallbackStep = step; mtpCtl.RecordFallback(); break; }

                        int remaining = maxTokens - step;
                        int kk = mtpCtl?.NextK(remaining) ?? Math.Min(_mtpCandidates, remaining);

                        // #2290: a constraint-forced run or a suffix-automaton continuation replaces the head's draft for this round.
                        int extN = 0; DraftSource extSrc = DraftSource.None;
                        if (hybrid is not null && kk > 0)
                            extN = hybrid.Plan(constraint, Math.Min(extWindow, remaining), extBuffer, out extSrc);

                        var result = mtpDecoder.DraftAndVerify(
                            _model, kvCache, mtpState!,
                            pipeline, generatedIds, constraint,
                            pos, vocabSize, extN > 0 ? extN : kk, specBuffer, allowZeroDraft: true, adapter: adapter, externalDrafts: extBuffer.AsSpan(0, extN));

                        if (result.AcceptedCount == 0) break;

                        decodeTicks += result.RoundTicks;
                        // Zero-draft calibration rounds are plain decode steps: they stay out of the MTP segment, so the end-of-request record
                        // hands them to the gate as the plain sample.
                        // Rounds drafted by the forced / suffix sources stay out of the head's gate and K statistics: they say nothing about the head.
                        if (extN > 0)
                        {
                            hybrid!.Record(extSrc, result.DraftedCount, Math.Max(result.AcceptedCount - 1, 0));
                            if (MtpAdaptiveGate.TraceEnabled && (hybrid.ForcedRounds + hybrid.SuffixRounds) % 16 == 0) Console.Error.WriteLine(hybrid.Describe());
                        }
                        else
                        {
                            if (result.DraftedCount > 0)
                            {
                                mtpTicks += result.RoundTicks;
                                mtpTokens += result.AcceptedCount;
                            }
                            mtpCtl?.Record(result.DraftedCount, result.AcceptedCount, result.RoundTicks * 1000.0 / Stopwatch.Frequency, result.DraftTicks * 1000.0 / Stopwatch.Frequency, result.VerifyTicks * 1000.0 / Stopwatch.Frequency);
                        }
                        specDrafted += result.DraftedCount;
                        specSteps++;

                        // Constraint is already advanced inside DraftAndVerify — do NOT advance again here.
                        bool shouldBreak = false;
                        for (int i = 0; i < result.AcceptedCount; i++)
                        {
                            int tokenId = specBuffer[i];
                            generatedIds.Add(tokenId);
                            hybrid?.Append(tokenId);
                            detok.Append(tokenId);

                            stopResult = CheckStopConditions(stopConditions, tokenId, generatedIds,
                                detok.GetTailView(stopTailSize, stopScratch));
                            if (stopResult != StopResult.Continue)
                            {
                                var fr = stopResult == StopResult.StopInclude ? FinishReason.Length : FinishReason.Stop;
                                if (stopResult == StopResult.Stop)
                                {
                                    generatedIds.RemoveAt(generatedIds.Count - 1);
                                    StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                                    var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount, specDrafted, specAccepted, specSteps);
                                    yield return new GenerationToken(tokenId, detok.TakeWithheld(), fr, timings, GeneratedTokenCount: generatedIds.Count);
                                }
                                else
                                {
                                    if (i < result.AcceptedCount - 1) specAccepted++;   // drafts only (#1243)
                                    StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                                    var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount, specDrafted, specAccepted, specSteps);
                                    string text = detok.TakeDelta(flushIncomplete: true);
                                    yield return new GenerationToken(tokenId, text, fr, timings, GeneratedTokenCount: generatedIds.Count);
                                }
                                shouldBreak = true;
                                yield break;
                            }

                            if (i < result.AcceptedCount - 1) specAccepted++;   // drafts only (#1243)

                            // Yield each accepted token
                            {
                                bool isLastStep = (step + 1 >= maxTokens) || (promptLen + step >= cacheSize);
                                string text = detok.TakeDelta(flushIncomplete: isLastStep && i == result.AcceptedCount - 1);
                                if (isLastStep && i == result.AcceptedCount - 1)
                                {
                                    StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                                    var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount, specDrafted, specAccepted, specSteps);
                                    yield return new GenerationToken(tokenId, text, FinishReason.Length, timings, GeneratedTokenCount: generatedIds.Count);
                                    shouldBreak = true;
                                    break;
                                }
                                yield return new GenerationToken(tokenId, text, null);
                            }

                            step++;
                        }

                        if (shouldBreak) yield break;
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(specBuffer);
                    if (hybrid is not null) ArrayPool<int>.Shared.Return(extBuffer);
                }
            }

            // Plain decode: the default, and the tail of a request whose MTP rounds fell back (mtpFallbackStep).
            if (!useDraftSpec && !useLookupSpec && (!useMtp || mtpFallbackStep > 0))
            {
                // ── Standard decode loop: one token at a time ──
                for (int step = mtpFallbackStep > 0 ? mtpFallbackStep : 1; step < maxTokens; step++)
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    int pos = promptLen + step - 1;
                    if (pos >= cacheSize)
                        break;

                    Activity? decodeStepSpan = telemetry.StartDecodeStep(step);

                    int lastToken = generatedIds[^1];
                    int nextTokenId;
                    TokenLogprobInfo? tokenLogprob;

                    long fwdStart = EngineClock.GetTimestamp();
                    using (ITensor logits = _model.Forward([lastToken], [pos], deviceId: -1, kvCache, adapter))
                    {
                        decodeTicks += EngineClock.GetTimestamp() - fwdStart;

                        unsafe
                        {
                            using var sampleSpan = telemetry.StartSample();
                            long samplerStart = EngineClock.GetTimestamp();
                            var logitSpan = new Span<float>((void*)logits.DataPointer, vocabSize);
                            if (constraint != null)
                                TokenMaskApplier.Apply(logitSpan, constraint.GetAllowedTokens());
                            (nextTokenId, tokenLogprob) = SampleWithLogprobs(logitSpan);
                            samplerTicks += EngineClock.GetTimestamp() - samplerStart;
                        }
                    }

                    decodeStepSpan?.Dispose();
                    constraint?.Advance(nextTokenId);

                    generatedIds.Add(nextTokenId);
                    detok.Append(nextTokenId);

                    stopResult = CheckStopConditions(stopConditions, nextTokenId, generatedIds,
                        detok.GetTailView(stopTailSize, stopScratch));
                    if (stopResult != StopResult.Continue)
                    {
                        var fr = stopResult == StopResult.StopInclude ? FinishReason.Length : FinishReason.Stop;

                        if (stopResult == StopResult.Stop)
                        {
                            generatedIds.RemoveAt(generatedIds.Count - 1);
                            StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                            var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount, specDrafted, specAccepted, specSteps);
                            yield return new GenerationToken(nextTokenId, detok.TakeWithheld(), fr, timings, tokenLogprob, GeneratedTokenCount: generatedIds.Count);
                        }
                        else
                        {
                            StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                            var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount, specDrafted, specAccepted, specSteps);
                            string text = detok.TakeDelta(flushIncomplete: true);
                            yield return new GenerationToken(nextTokenId, text, fr, timings, tokenLogprob, GeneratedTokenCount: generatedIds.Count);
                        }
                        yield break;
                    }

                    // Yield token — attach finish reason if this is the last iteration
                    {
                        bool isLastStep = (step + 1 >= maxTokens) || (promptLen + step >= cacheSize);
                        string text = detok.TakeDelta(flushIncomplete: isLastStep);
                        if (isLastStep)
                        {
                            StoreInPrefixCache(kvCache, promptIds, generatedIds, ref ownsKvCache);
                            var timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvBytes, cachedTokenCount, specDrafted, specAccepted, specSteps);
                            yield return new GenerationToken(nextTokenId, text, FinishReason.Length, timings, tokenLogprob, GeneratedTokenCount: generatedIds.Count);
                            yield break;
                        }
                        yield return new GenerationToken(nextTokenId, text, null, Logprobs: tokenLogprob);
                    }
                }
            }
        }
        finally
        {
            telemetry.Complete(promptLen, cachedTokenCount, generatedIds.Count,
                prefillTicks * 1000.0 / Stopwatch.Frequency,
                decodeTicks * 1000.0 / Stopwatch.Frequency,
                FinishReason.Length);
            RecordMtpGate(mtpGate, useMtp, generatedIds.Count, mtpTicks, mtpTokens, decodeTicks, samplerTicks, fellBack: mtpFallbackStep > 0);
            DropRecurrentPrefixIfRequestFailed();
            ArrayPool<char>.Shared.Return(stopScratch);
            ReleaseRequestMtpState(mtpState);
            if (ownsKvCache)
            {
                // A request that fails before RecordCompletion must still give back its trie admission (issue #1589).
                if (kvCache is KvCache.PagedKvCache abandoned) _prefixTrieManager?.Abandon(abandoned);
                kvCache.Dispose();
            }
        }
    }

    /// <summary>
    /// Streams generated text as an async enumerable, yielding incremental text fragments.
    /// This is a convenience wrapper over <see cref="GenerateStreamingTokensAsync"/>.
    /// </summary>
    /// <param name="prompt">Input text prompt.</param>
    /// <param name="options">Inference options controlling sampling and stopping. Null uses defaults.</param>
    /// <param name="cancellationToken">Token to cancel generation cooperatively between decode steps.</param>
    /// <param name="adapter">Optional LoRA adapter to apply during the forward passes (Phase 4c).</param>
    /// <returns>An async enumerable of incremental text strings.</returns>
    public async IAsyncEnumerable<string> GenerateStreamingAsync(
        string prompt,
        InferenceOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default,
        ILoraAdapter? adapter = null)
    {
        await foreach (var token in GenerateStreamingTokensAsync(prompt, options, cancellationToken, adapter))
            yield return token.Text;
    }

    /// <summary>
    /// Resolves the KV-cache to use: either from the prefix cache (on hit) or freshly allocated.
    /// Returns the cache, number of cached tokens, and whether the caller owns (should dispose) the cache.
    /// </summary>
    private (Core.Attention.IKvCache KvCache, int CachedTokenCount, bool OwnsKvCache) ResolveKvCache(
        int[] promptIds, int promptLen, int maxTokens, out int snapshotAt, string? generationPromptSuffix,
        ILoraAdapter? adapter = null, string? savePointPrefix = null)
    {
        snapshotAt = -1;
        _resumedMtp = null;
        _requestStepTokens = 0;
        _requestSavePoint = -1;
        _lastLookupProtected = false;
        LastPrefixCacheTier = null; LastPrefixRestoreMilliseconds = 0;
        SelectRecurrentPartition(adapter);   // recurrent prefix state is keyed on adapter identity (#2143)
        _requestHadAdapter = adapter is not null;
        // A request carrying images (#2035) reuses no prefix: the cached tokens' ids are identical for different images (same placeholder), so a
        // token-keyed hit would serve another image's KV. It starts from fresh state and stores nothing (StoreInPrefixCache).
        if (_requestImages is not null)
        {
            if (_model.RequiresPerSequenceState) _model.ResetSequenceState();
            return (AllocateKvCache(Math.Min(promptLen + maxTokens, _model.Config.MaxSequenceLength)), 0, true);
        }
        // The conversation's save point (issue #1654), used by the agent-aware policy only: a recurrent model checkpoints there,
        // and a stored entry remembers it as the line below which a later request still belongs to the same conversation.
        if (_recurrentPolicy == PrefixCachePolicy.Agent || _prefixCache?.Policy == PrefixCachePolicy.Agent)
            _requestSavePoint = RecurrentSnapshotBoundary.FromSavePointPrefix(promptIds, _tokenizer, savePointPrefix, RecurrentPrefixMinTokens);
        // Under an adapter the save-point and end-of-reply checkpoints go to that adapter's own partition (SelectRecurrentPartition), never to the base one.
        // A recurrent (Gated DeltaNet / SSM) model carries per-sequence state that has no position
        // addressing: reusing only the KV half of a cached prefix would leave that state at the END of
        // the previous request. So recurrent models never take a KV-only prefix hit, and every
        // generation starts from zeroed state (the model-owned state is otherwise inherited from
        // whichever request ran last — silently wrong logits, measured on Tev1-0.8B: the same prompt
        // scored logprob -0.111 alone and -0.234 after an unrelated request).
        bool recurrent = _model.RequiresPerSequenceState;
        if (recurrent)
        {
            if (_recurrentPrefixEnabled && _tieredSnapshots is not null)
                return ResolveTieredRecurrentPrefix(promptIds, promptLen, maxTokens, generationPromptSuffix, out snapshotAt);
            if (_recurrentPrefixEnabled)
                return ResolveRecurrentPrefix(promptIds, promptLen, maxTokens, generationPromptSuffix, out snapshotAt);
            _model.ResetSequenceState();
        }

        // Cross-request prefix trie (Step 37) takes priority — multiple sessions share blocks.
        // An adapter request neither looks up nor stores in the dense prefix caches: they are keyed by tokens only, so adapter-conditioned KV would be served to
        // a request without the adapter (and base KV to one with it).
        if (_prefixTrieManager != null && !recurrent && adapter is null)
        {
            int cacheSize = Math.Min(promptLen + maxTokens, _model.Config.MaxSequenceLength);
            var admission = _prefixTrieManager.Admit(promptIds, cacheSize);
            return (admission.Cache, admission.CachedTokens, true);
        }

        if (_prefixCache != null && !recurrent && adapter is null)
        {
            var (entry, matchedTokens) = _prefixCache.FindMatch(promptIds, out var protectedEntry, out int protectedShared);

            if (entry != null && matchedTokens > 0)
            {
                // Only rows the cache actually holds can be reused (issue #1702). The stored sequence ends with the last sampled
                // token, which a request that stopped on its length limit never forwarded, so a prompt that continues that reply
                // matches one row nobody wrote for it — a stale row of whatever request used this cache before (measured on
                // Qwen2.5-0.5B: first-token logprob -1.137 resumed vs -1.551 cold). SetCurrentLength does not check this: it can
                // also extend a cache. A full-prompt hit after the clamp is still served by the re-forward of the last token.
                matchedTokens = Math.Min(matchedTokens, entry.KvCache.CurrentLength);
                if (matchedTokens <= 0)
                    goto cacheMiss;

                // Cache hit — reuse existing KV-cache, truncate to matched prefix
                switch (entry.KvCache)
                {
                    // A compact sliding-window cache (#1169) can only cut back while it still holds the rows the
                    // next query needs; past that the hit is a miss.
                    case SimpleKvCache simpleCache when simpleCache.CanTruncateTo(matchedTokens):
                        simpleCache.SetCurrentLength(matchedTokens);
                        break;
                    case KvCache.PagedKvCache pagedCache:
                        pagedCache.SetCurrentLength(matchedTokens);
                        break;
                    // A device cache that owns its storage and keeps its rows between requests (the Vulkan single-request path, #1591).
                    // Only rows the cache actually holds can be reused: the stored sequence ends with the last sampled token, which was
                    // never forwarded, so a prompt that matches it all would otherwise claim a row nobody wrote. One token stays for the
                    // prefill, which yields the first sampled token's logits.
                    case Core.Attention.IPrefixReusableKvCache reusable when reusable.HasExclusiveStorage:
                        matchedTokens = Math.Min(matchedTokens, Math.Min(reusable.CurrentLength, promptLen - 1));
                        if (matchedTokens <= 0 || !reusable.CanTruncateTo(matchedTokens))
                            goto cacheMiss;
                        reusable.Rollback(matchedTokens);
                        break;
                    default:
                        // Unsupported cache type for prefix reuse — fall through to allocate fresh
                        goto cacheMiss;
                }

                // Verify the cache is large enough for the new prompt + generation.
                // Reusing a cache that can only fit the prompt but not the requested generation
                // causes silent truncation once pos >= MaxLength in the decode loop.
                // A cache too small for this request grows (issue #1781): an agent turn that adds a large tool result outgrows any
                // fixed headroom, and the miss would re-prefill the whole conversation. The cut above already holds the cache at the
                // match, so a growth copies only the reused rows. Capped at the context window, as a miss's allocation is.
                int requiredSize = Math.Min(promptLen + maxTokens, _model.Config.MaxSequenceLength);
                if (EnsureLivePrefixKvCapacityEvicting(entry, requiredSize, matchedTokens, ref protectedEntry))
                {
                    // Prefill is about to overwrite rows matchedTokens.. of this cache. Narrow the entry to the rows that
                    // stay valid BEFORE any write, so a failed or cancelled request cannot leave it advertising a token
                    // sequence whose tail rows now hold other tokens' K/V (issue #1589).
                    _prefixCache.Narrow(entry, matchedTokens);
                    return (entry.KvCache, matchedTokens, false);
                }

                // Cache too small and it could not grow: fall through to allocate fresh. A device cache's growth is refused when it
                // does not fit in free device memory, so keeping the entry resident while the miss allocates a whole new cache next to
                // it would push the card into the very spill the refusal avoided (#1594 review). Drop it first. A host cache keeps
                // the matched rows (narrowed) for a later, shorter request.
                if (entry.KvCache is Core.Attention.IPrefixReusableKvCache)
                {
                    if (ReferenceEquals(protectedEntry, entry)) protectedEntry = null;
                    _prefixCache.Remove(entry);
                }
                else
                    _prefixCache.Narrow(entry, matchedTokens);
            }
            cacheMiss:

            // Cache miss or incompatible — allocate with room for the next, longer prompt of the same conversation
            // (a cache is only reused while it can hold the whole next request).
            int cacheSize = Math.Min(promptLen + maxTokens + _prefixCacheHeadroomTokens, _model.Config.MaxSequenceLength);
            var kvCache = AllocateKvCacheEvicting(cacheSize, ref protectedEntry);
            int seeded = SeedFromProtectedEntry(kvCache, protectedEntry, protectedShared, promptLen);
            return (kvCache, seeded, true); // owned by the request until StoreInPrefixCache hands it to the prefix cache (issue #1589: disposed if the request fails first)
        }

        // No prefix cache — allocate normally, caller owns
        {
            int cacheSize = Math.Min(promptLen + maxTokens, _model.Config.MaxSequenceLength);
            var kvCache = AllocateKvCache(cacheSize);
            return (kvCache, 0, true);
        }
    }

    /// <summary>
    /// Allocates a fresh KV-cache on a prefix-cache miss (issue #1848). A device cache is admitted against free device memory by its
    /// backend and refused with <see cref="DeviceMemoryAdmissionException"/> when it does not fit; the retained prefix entries
    /// beside it are then the memory to reclaim, so they are evicted one at a time (the policy's victim first, the protected entry
    /// the miss would seed from last) and the allocation retried. Only when nothing is left to evict does the refusal reach the
    /// caller (HTTP 400 <c>context_length_exceeded</c> on the server). Without this the context fit would have to charge every
    /// retained entry a full window.
    /// </summary>
    /// <param name="cacheSize">Positions the cache needs.</param>
    /// <param name="protectedEntry">The protected entry the miss seeds from; nulled when it had to be evicted.</param>
    /// <returns>The cache.</returns>
    private Core.Attention.IKvCache AllocateKvCacheEvicting(int cacheSize, ref PrefixCacheEntry? protectedEntry)
    {
        while (true)
        {
            try
            {
                return AllocateKvCache(cacheSize);
            }
            // Only when evicting can help: a refusal whose numbers say the retained entries' device memory would not make it fit
            // anyway (an oversized request, e.g. --ctx-size above the fit) goes straight to the caller and keeps every entry. A
            // refusal without numbers (a backend that only has a message) still evicts, since that cannot be ruled out.
            catch (DeviceMemoryAdmissionException ex) when (_prefixCache is { EntryCount: > 0 }
                && ex.CouldFitAfterReleasing(_prefixCache.DeviceBytesHeld))
            {
                var evicted = _prefixCache.EvictForAdmission(keep: protectedEntry);
                if (ReferenceEquals(evicted, protectedEntry)) protectedEntry = null;
            }
        }
    }

    /// <summary>
    /// Allocates a fresh KV-cache using the factory or default SimpleKvCache.
    /// </summary>
    private Core.Attention.IKvCache AllocateKvCache(int cacheSize)
    {
        DropSharedStorageRecurrentEntries();   // a fresh KV on shared storage overwrites the rows those entries point into (#2143 review)
        while (true)
        {
            try
            {
                return AllocateKvCacheCore(cacheSize);
            }
            // A parked partition's entry is a second resident KV that nothing admitted up front: it yields to the active request (#2143 review).
            catch (DeviceMemoryAdmissionException)
            {
                if (!DropParkedEntryForAdmission()) throw;
            }
        }
    }

    private Core.Attention.IKvCache AllocateKvCacheCore(int cacheSize)
    {
        return _kvCacheFactory != null
            ? _kvCacheFactory(_model.Config, cacheSize)
            // KvGeometry.FromConfig is byte-identical to the scalar
            // (NumLayers, NumKvHeads, HeadDim) form for every uniform model and
            // supplies distinct per-layer strides for Gemma-4 (sliding vs global).
            : new SimpleKvCache(
                Core.Attention.KvGeometry.FromConfig(_model.Config, _model.SupportsCompactSlidingKv),
                cacheSize);
    }

    /// <summary>
    /// Stores the KV-cache in the prefix cache after generation completes.
    /// Transfers ownership so the cache is not disposed by the caller.
    /// </summary>
    private void StoreInPrefixCache(Core.Attention.IKvCache kvCache, int[] promptIds,
        List<int> generatedIds, ref bool ownsKvCache)
    {
        // Every normal end of a request passes through here (before its terminal token is yielded): the request succeeded.
        _recurrentPrefixRequestPending = false;
        if (_requestImages is not null) return;   // image requests are never retained (see ResolveKvCache)

        // Recurrent models never reuse a KV-only prefix (see ResolveKvCache): nothing to store. The agent-aware single slot does
        // checkpoint the state at the end of the reply, so the next turn skips the reply too (issue #1654); under an adapter that is the adapter's own partition.
        if (_model.RequiresPerSequenceState)
        {
            if (_extraCheckpoints) TakeEndOfReplyCheckpoint(kvCache, promptIds, generatedIds);
            return;
        }
        if (_requestHadAdapter) return;           // the dense prefix caches are keyed by tokens only: adapter-conditioned KV is never filed in them (see ResolveKvCache)

        // Cross-request trie (Step 37): record completion so freshly-computed
        // blocks become available to future sequences, then let Dispose run.
        if (_prefixTrieManager != null && kvCache is KvCache.PagedKvCache paged)
        {
            int total = promptIds.Length + generatedIds.Count;
            var full = ArrayPool<int>.Shared.Rent(total);
            try
            {
                Array.Copy(promptIds, full, promptIds.Length);
                CollectionsMarshal.AsSpan(generatedIds).CopyTo(full.AsSpan(promptIds.Length));
                _prefixTrieManager.RecordCompletion(paged, full.AsSpan(0, total));
            }
            finally
            {
                ArrayPool<int>.Shared.Return(full);
            }
            // ownsKvCache stays unchanged — caller disposes the cache, the trie has
            // already promoted the new blocks to "trie-owned".
            return;
        }

        if (_prefixCache == null)
            return;

        // A cache ResolveKvCache would never adopt again (a quantized host cache, a Vulkan TurboQuant / MLA / pipeline cache, a view
        // over model-owned storage) is not worth retaining: it would sit in the entry list holding device memory until evicted.
        if (kvCache is not (SimpleKvCache or KvCache.PagedKvCache)
            && !(kvCache is Core.Attention.IPrefixReusableKvCache { HasExclusiveStorage: true }))
            return;

        // Build full token sequence: prompt + generated
        var fullSequence = new int[promptIds.Length + generatedIds.Count];
        Array.Copy(promptIds, fullSequence, promptIds.Length);
        CollectionsMarshal.AsSpan(generatedIds).CopyTo(fullSequence.AsSpan(promptIds.Length));

        _prefixCache.Store(fullSequence, kvCache, savePoint: _requestSavePoint);
        ownsKvCache = false;
    }

    /// <summary>
    /// Records the outcome of this request's prefix lookup on the <see cref="EngineTelemetry.PrefixCacheLookups"/> counter
    /// (issue #1505 / #1654): <c>result</c> is <c>hit</c>, <c>miss</c> or <c>protected</c> (the agent-aware policy made it miss
    /// to keep another conversation's entry), <c>tier</c> is where the hit came from (<c>vram</c>, <c>host</c>, <c>disk</c> for
    /// recurrent snapshots; <c>trie</c> or <c>live</c> for attention KV) or <c>none</c>. One branch when no listener is on.
    /// </summary>
    private void RecordPrefixLookup(int cachedTokenCount)
    {
        if (!EngineTelemetry.PrefixCacheLookups.Enabled) return;
        string result = cachedTokenCount > 0 ? "hit" : _lastLookupProtected ? "protected" : "miss";
        string tier = LastPrefixCacheTier ?? (cachedTokenCount > 0 ? (_prefixTrieManager is not null && !_model.RequiresPerSequenceState ? "trie" : "live") : "none");
        EngineTelemetry.PrefixCacheLookups.Add(1,
            new KeyValuePair<string, object?>(TelemetryTags.Model, _model.Config.Architecture.ToString()),
            new KeyValuePair<string, object?>("result", result),
            new KeyValuePair<string, object?>("tier", tier));
    }

    internal static StopResult CheckStopConditions(
        List<IStopCondition> conditions, int tokenId,
        IReadOnlyList<int> generatedTokens, ReadOnlySpan<char> decodedTail)
    {
        for (int i = 0; i < conditions.Count; i++)
        {
            var result = conditions[i].ShouldStop(tokenId, generatedTokens, decodedTail);
            if (result != StopResult.Continue)
                return result;
        }
        return StopResult.Continue;
    }

    /// <summary>
    /// True when some registered <see cref="StopStringCondition"/>'s stop string is a
    /// suffix of <paramref name="decodedTail"/>. Determines whether the last token is
    /// kept in <c>generatedIds</c> (true — its text carries a partial overlap with the
    /// stop string and must be character-trimmed in <c>BuildResponse</c>) or removed
    /// (false — EOS / similar single-token termination where the token's text is
    /// conceptually the terminator itself).
    /// </summary>
    /// <remarks>
    /// Deliberately independent of <em>which</em> condition <see cref="CheckStopConditions"/>
    /// matched first: that would make the outcome depend on the order conditions were
    /// registered, so an EOS condition placed ahead of a stop-string condition matching
    /// the same tail would drop the whole last token and resurrect the over-trim bug.
    /// The suffix test here uses exactly the predicate <see cref="StopStringCondition"/>
    /// itself uses (ordinal <c>EndsWith</c> on the same tail window).
    /// </remarks>
    internal static bool HasStopStringSuffix(ReadOnlySpan<char> decodedTail, List<IStopCondition> conditions)
        => StopSuffixTrimmer.MatchedSuffixLength(decodedTail, conditions) > 0;

    // Tail window passed to stop conditions. Must cover the longest stop string currently
    // registered; a safety cushion absorbs future stop strings added via custom conditions.
    internal static int ComputeStopTailSize(List<IStopCondition> conditions)
        => Math.Max(64, StopSuffixTrimmer.TailWindowSize(conditions));

    // Speculative decoding's greedy acceptance path matches the target pipeline only when the pipeline
    // itself is effectively argmax. Temperature <= 0 forces argmax selection; repetition penalty can
    // shift which token is argmax, so it must also be neutral. Top-k/p/min-p prune low-probability
    // tokens and never mask the argmax, so they don't need to be checked. Wave 8 / issue #121 lifts
    // this restriction by making q/p pipeline-aware.
    private static bool IsEffectivelyGreedy(DotLLM.Core.Configuration.InferenceOptions options)
        => options.Temperature <= 0f && options.RepetitionPenalty == 1.0f
           && !options.IgnoreEos && options.MinTokens <= 0;   // #1345: the mask changes the argmax; a raw-argmax verify would not see it

    // An adapter request on a model whose MTP/DFlash verify forwards do not claim the adapter decodes plain (#2143): said once, only when MTP would otherwise run.
    private bool MtpBlockedByAdapter()
    {
        if (SpeculationSupport.MtpAdapterBlocker(_model) is not { } reason) return false;
        if ((_model.SupportsMtp || _model is IContextGatedMtp { HasMtpDrafter: true }) && _reportedSpeculationBlockers.TryAdd($"mtp: {reason}", true))
            Console.Error.WriteLine($"[spec] MTP ignored under a LoRA adapter: {reason}; decoding without speculation.");
        return true;
    }

    // Where rollback or an adapter-carrying verify cannot be honoured (SpeculationSupport.RequestBlocker), decode plain: said once per distinct reason (#2030, #2143).
    private bool SpeculationBlocked(string source, Core.Attention.IKvCache kvCache, ILoraAdapter? adapter)
    {
        if (SpeculationSupport.RequestBlocker(_model, kvCache, adapter is not null) is not { } reason)
            return false;
        ReportSpeculationBlocked(source, reason);
        return true;
    }

    private void ReportSpeculationBlocked(string source, string reason, string outcome = "decoding without speculation")
    {
        if (_reportedSpeculationBlockers.TryAdd($"{source}: {reason}", true))
            Console.Error.WriteLine($"[spec] {source} ignored: {reason}; {outcome}.");
    }

    // Draft-model speculation is greedy-only and, like prompt lookup, needs a verify forward that returns every row's logits:
    // widened here where the backend allows it. A last-row-only target (the dense CUDA host) decodes without the draft (#2030).
    private bool UseDraftSpec(bool captureLogprobs, DotLLM.Core.Configuration.InferenceOptions options,
        Core.Attention.IKvCache kvCache, ILoraAdapter? adapter)
    {
        if (_draftModel is null || captureLogprobs || !IsEffectivelyGreedy(options))
            return false;
        if (_requestImages is not null)   // #2447: prompt lookup may still draft for this request (it reads token text only)
        {
            ReportSpeculationBlocked("draft model", "it would see placeholder tokens instead of the image", "decoding without the draft model");
            return false;
        }
        if (SpeculationBlocked("draft model", kvCache, adapter))
            return false;
        _model.TrySetAllRowLogitsLimit(_speculativeCandidates + 1);
        if (_model.MaxAllRowLogitsLength > 1)
            return true;
        if (!_warnedDraftUnsupported)
        {
            _warnedDraftUnsupported = true;
            Console.Error.WriteLine($"[spec] draft model ignored: {_model.GetType().Name} returns only the last row of logits; " +
                "decoding without speculation.");
        }
        return false;
    }

    // Prompt lookup (#1293) is the fallback draft source: a draft model or an MTP round takes priority. It shares the draft-model
    // path's greedy gate, since its drafts carry no probabilities for sampled acceptance. It also needs a verify forward that
    // returns every row's logits: widened here where the backend allows it, off where it never can (last-row-only backends).
    private bool UsePromptLookup(bool useDraftSpec, bool useMtp, bool captureLogprobs, DotLLM.Core.Configuration.InferenceOptions options,
        Core.Attention.IKvCache kvCache, ILoraAdapter? adapter)
    {
        if ((_promptLookup is null && !_hybridStandalone) || useDraftSpec || useMtp || captureLogprobs || !IsEffectivelyGreedy(options)
            || SpeculationBlocked(_hybridStandalone ? "forced/suffix drafting" : "prompt lookup", kvCache, adapter))
            return false;
        _model.TrySetAllRowLogitsLimit(Math.Max(HybridWindow, _promptLookup?.DraftTokens ?? 0) + 1);
        return _model.MaxAllRowLogitsLength > 1;
    }

    /// <summary>Most drafts per round the forced / suffix sources propose: the configured window, else the MTP depth K.</summary>
    private int HybridWindow
        => _hybridDrafts is null ? 0 : Math.Clamp(_hybridDrafts.WindowTokens > 0 ? _hybridDrafts.WindowTokens : Math.Max(_mtpCandidates, 1), 1, HybridDraftOptions.MaxWindow);

    /// <summary>Most drafts per round of the greedy verify loop when the forced / suffix planner and / or the n-gram index draft for it (issue #2290).</summary>
    private int LookupWindow(HybridDraftPlanner? planner, PromptLookupDrafter? lookup)
        => Math.Max(planner is null ? 0 : HybridWindow, lookup is null ? 0 : _promptLookup!.DraftTokens);

    /// <summary>Builds the request's forced / suffix draft planner (issue #2290), or null when neither source is on.</summary>
    private HybridDraftPlanner? CreateHybridPlanner(int[] promptIds, List<int> generatedIds)
    {
        if (_hybridDrafts is null) return null;
        var stops = new List<int> { _tokenizer.EosTokenId };
        foreach (int id in _tokenizer.ExtraEndOfGenerationTokenIds) stops.Add(id);
        return LastDraftPlanner = new HybridDraftPlanner(_hybridDrafts, promptIds, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(generatedIds), stops.ToArray(), DraftBreakToken(promptIds));
    }

    /// <summary>The forced / suffix planner of the most recent request that built one (its counters outlive the request), or null. Diagnostics and tests.</summary>
    public HybridDraftPlanner? LastDraftPlanner { get; private set; }

    /// <summary>Builds the request's n-gram index.</summary>
    /// <param name="promptIds">Prompt tokens.</param>
    /// <param name="generatedIds">Tokens generated so far.</param>
    /// <param name="cacheSize">KV-cache size: the most tokens the index will hold.</param>
    /// <returns>The drafter; the caller disposes it.</returns>
    private PromptLookupDrafter CreatePromptLookupDrafter(int[] promptIds, List<int> generatedIds, int cacheSize)
        => new(_promptLookup!, promptIds, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(generatedIds), cacheSize, DraftBreakToken(promptIds));

    /// <summary>
    /// The image placeholder id of the running request, or -1 (#2447). The draft sources read token text, and a placeholder's text says nothing about its
    /// image: no match runs through one and none is drafted. Every image row lies inside the prompt and a verify forward starts at the first generated
    /// token, so with the id barred from the drafts a verify never holds an image row.
    /// </summary>
    private int DraftBreakToken(int[] promptIds) => _requestImages is { Count: > 0 } spans ? promptIds[spans[0].Start] : -1;

    /// <summary>
    /// Gates MTP self-speculative decoding (issue #253) for one <c>Generate</c>/
    /// <c>GenerateStreamingTokensAsync</c> call: enabled, the model actually carries an MTP head,
    /// no explicit two-model draft is configured (mutually exclusive — an explicit draft model
    /// always wins), no logprobs requested (no per-position logit access in the draft loop), and
    /// decoding is effectively greedy (same distributional-correctness gate as the two-model path,
    /// see <see cref="IsEffectivelyGreedy"/>).
    /// </summary>
    /// <summary>
    /// Creates the MTP state for one request, sized to the KV-cache: the head's cache is indexed by
    /// sequence position, so it must reach as far as the trunk's (issue #469).
    /// </summary>
    private DotLLM.Core.Models.IMtpState CreateMtpState(Core.Attention.IKvCache kvCache)
        => _model.CreateMtpState(kvCache.MaxLength,
               kvCache is Core.Attention.IQuantizedKvCache { } quantized ? quantized.KeyDType : null)
           ?? throw new InvalidOperationException(
               $"{_model.GetType().Name}.SupportsMtp is true but CreateMtpState() returned null.");

    /// <summary>
    /// Recurrent-model prefix reuse. HIT: the new prompt starts with the snapshotted prefix, so restore the recurrent
    /// state, roll the KV back to the prefix and prefill only the suffix. MISS: reset, allocate a KV with headroom, and
    /// (when the prompt shares at least <see cref="RecurrentPrefixMinTokens"/> tokens with the previous one) ask the
    /// prefill to snapshot at that boundary. The shared prefix of two consecutive requests is, for a classifier, the
    /// fixed system prompt, so the cost is one extra checkpoint and the saving is that prefix's prefill on every later request.
    /// </summary>
    /// <remarks>
    /// <para>Agent loops (issue #1025), where each prompt extends the previous one by an assistant turn and tool results:</para>
    /// <list type="bullet">
    /// <item>A hit whose KV is too small for this request grows it (<see cref="Core.Attention.IKvCache.TryGrowTo"/>, rows
    /// kept). It used to miss: the KV had 256 positions of headroom and an agent step adds more, so every step re-prefilled
    /// the whole conversation. A refused growth is retried at the exact size; when that is refused too, a long prompt fails with
    /// <see cref="DeviceMemoryAdmissionException"/> rather than re-prefilling (<see cref="RecurrentPrefixRefillMissMaxTokens"/>, issue #1093).</item>
    /// <item>A hit also moves the snapshot forward, so the next step does not re-prefill everything since the first snapshot.
    /// When the prompt extends the whole previous one (an agent loop) the snapshot goes at its own end and the next step
    /// prefills only its new turn (issue #1080); otherwise at what it shares with the previous prompt.</item>
    /// <item>A miss on a KV without exclusive storage (<see cref="Core.Attention.IKvCache.HasExclusiveStorage"/>) drops the
    /// snapshot. This request's forwards overwrite those rows, and a later hit would attend over them.</item>
    /// </list>
    /// </remarks>
    private (Core.Attention.IKvCache KvCache, int CachedTokenCount, bool OwnsKvCache) ResolveRecurrentPrefix(
        int[] promptIds, int promptLen, int maxTokens, string? generationPromptSuffix, out int snapshotAt)
    {
        snapshotAt = -1;
        int needed = promptLen + maxTokens;
        int[]? previous = _recurrentPrefixLastPrompt;
        int? previousSuffixBoundary = _recurrentPrefixLastSuffixBoundary;
        int shared = previous is null ? 0 : promptIds.AsSpan().CommonPrefixLength(previous);
        int? suffixBoundary = RecurrentSnapshotBoundary.FromGenerationSuffix(promptIds, _tokenizer, generationPromptSuffix);

        // Leave at least one suffix token to run (it produces the logits), so an exact repeat of the previous prompt
        // snapshots one token short of its end. A prompt that extends the whole previous one is an agent loop, whose next
        // prompt will extend this one: snapshot at this prompt's end, so the next turn prefills only what it adds. Snapshotting
        // at the shared prefix made every agent hit reuse the prompt from two turns back (issue #1080).
        // A chat turn that continues the previous one but re-renders its generation prompt differently (issue #1093) does
        // not extend it: snapshot just before this prompt's generation prompt, which the next turn will share.
        bool extendsPrevious = previous is not null && shared == previous.Length;
        int boundary = RecurrentSnapshotBoundary.Choose(
            extendsPrevious ? promptLen - 1 : Math.Min(shared, promptLen - 1),
            RecurrentSnapshotBoundary.ForContinuation(suffixBoundary, shared, previousSuffixBoundary),
            promptLen);

        // The deepest checkpoint at or before where the prompt diverges from the entry's history, leaving a token to run for the
        // logits. Without step checkpoints there is one, at the snapshot boundary (issue #1286).
        _requestStepTokens = _stepTokens;
        var entry = _recurrentPrefix;

        // Issue #1654 (agent-aware policy): a request that would destroy the slot's conversation (one that shares only part of
        // its history and is not that conversation: a subagent or an unrelated side request) runs cold, without a snapshot and
        // without touching the entry or the boundary bookkeeping, until the entry has expired under the own-length rule. Before
        // this any such request replaced the entry (or truncated it on a mid-history resume), and the conversation's next turn
        // re-prefilled everything.
        _recurrentTokenClock += promptLen;
        if (entry is not null && _recurrentPolicy == PrefixCachePolicy.Agent
            && PrefixRetention.Protects(_recurrentPolicy, _recurrentTokenClock, entry.LastUseClock, entry.Tokens.Length,
                promptIds.AsSpan().CommonPrefixLength(entry.Tokens), entry.SavePoint))
        {
            _legacyPrefixMisses++;
            _legacyPrefixProtected++;
            _lastLookupProtected = true;
            _requestStepTokens = 0;
            _requestSavePoint = -1;
            _model.ResetSequenceState();
            return (AllocateKvCache(Math.Min(_model.Config.MaxSequenceLength, needed)), 0, true);
        }

        int resumeIndex = entry?.FindResume(promptIds) ?? -1;
        bool hit = resumeIndex >= 0;
        if (entry is not null && hit && !EnsureRecurrentPrefixKvCapacity(entry.Kv, needed))
        {
            // Issue #1093: the growth was refused even at the exact size. A long prompt fails here, before anything changed, so
            // the snapshot (whose KV did not grow) stays for a request that fits; a short one misses as before.
            ThrowIfRecurrentRefillTooLong(promptLen, Math.Min(_model.Config.MaxSequenceLength, needed), entry.Kv.MaxLength);
            hit = false;
        }

        // Recorded only once the request is going ahead, so a refused one leaves the next request's boundaries unchanged.
        _recurrentPrefixLastPrompt = promptIds;
        _recurrentPrefixLastSuffixBoundary = suffixBoundary;

        if (entry is not null && hit)
        {
            long restoreStart = EngineClock.GetTimestamp();
            int resumeAt = entry.Points[resumeIndex].Position;
            // This request overwrites the rows past the resume point, so the checkpoints past it are invalid.
            entry.TruncateTo(resumeAt);
            entry.Kv.Rollback(resumeAt);
            _model.RestoreRecurrentState(entry.Points[^1].State);
            // The head rolls back with the trunk. TryGrowTo may have grown the KV above, so the head's ceiling follows it.
            // Only the boundary the head was marked at can resume it; a mid-history resume decodes plain.
            if (entry.Mtp is { } mtp && entry.MtpMark is { } mark && entry.MtpPosition == resumeAt
                && mtp.TryResumeAt(mark, entry.Kv.MaxLength))
                _resumedMtp = mtp;
            LastPrefixCacheTier = "vram";
            LastPrefixRestoreMilliseconds = Stopwatch.GetElapsedTime(restoreStart).TotalMilliseconds;
            _legacyPrefixHits++;
            entry.LastUseClock = _recurrentTokenClock;
            if (boundary >= resumeAt + RecurrentPrefixMinTokens)
                snapshotAt = boundary;
            return (entry.Kv, resumeAt, false);
        }

        _legacyPrefixMisses++;
        _model.ResetSequenceState();
        if (entry is not null && !entry.Kv.HasExclusiveStorage)
        {
            _recurrentPrefix = null;
            entry.Dispose();
        }

        // Issue #1088: with no snapshot held there is nothing to evict. A prompt that shares nothing usable with the previous
        // one starts a conversation (the first request, or a new client), so snapshot its own end, betting that the next
        // prompt extends it: an agent's second turn then hits instead of re-prefilling its first. A prompt that does share a
        // prefix keeps that boundary (the classifier case above). With a generation-prompt hint the bet is the start of the
        // generation prompt instead (issue #1093): the next turn shares that much whether or not it re-renders the rest.
        if (_recurrentPrefix is null && shared < RecurrentPrefixMinTokens)
            boundary = suffixBoundary ?? promptLen - 1;

        bool snapshot = boundary >= RecurrentPrefixMinTokens;
        if (!snapshot) _requestSavePoint = -1;   // no entry will hold this request's KV, so nothing to checkpoint along it
        int cacheSize = Math.Min(_model.Config.MaxSequenceLength, needed + (snapshot ? RecurrentPrefixKvHeadroom : 0));
        var kv = AllocateKvCache(cacheSize);
        if (snapshot)
            snapshotAt = boundary;
        return (kv, 0, true);
    }

    /// <summary>
    /// True when a live prefix-cache hit's <paramref name="kv"/> holds <paramref name="needed"/> positions, growing it when needed
    /// (issue #1781): first to <paramref name="needed"/> plus the prefix-cache headroom, so the conversation's next turn fits too, then
    /// to exactly <paramref name="needed"/>. A cache that cannot grow (the <see cref="Core.Attention.IKvCache.TryGrowTo"/> default) or
    /// whose growth is refused (a device cache with no room in free device memory) returns false and the refusal is logged; the
    /// caller then misses, the behaviour before #1781.
    /// </summary>
    private bool EnsureLivePrefixKvCapacity(Core.Attention.IKvCache kv, int needed, int matchedTokens, bool logRefusal = true)
    {
        // Within MaxLength every cache answers true at once, except one whose storage is allocated as rows are written: a GPU
        // paged cache checks that its pool still has the blocks, which other retained entries may hold now (#1843).
        if (kv.MaxLength >= needed && kv.TryGrowTo(needed)) return true;
        int target = (int)Math.Min(_model.Config.MaxSequenceLength, (long)needed + _prefixCacheHeadroomTokens);
        if (kv.TryGrowTo(target) || (target > needed && kv.TryGrowTo(needed)))
            return true;
        if (!logRefusal) return false;
        Console.Error.WriteLine(
            $"[prefix-cache] could not grow the cached KV ({kv.GetType().Name}) from {kv.MaxLength} to {needed} positions; " +
            $"re-prefilling its {matchedTokens} matching tokens (issue #1781).");
        return false;
    }

    /// <summary>
    /// <see cref="EnsureLivePrefixKvCapacity"/> for a hit's own entry (issue #1843): when a device cache's growth is refused, the
    /// other retained entries are what holds the device memory (or, for a GPU paged cache, the pool blocks) it needs, so they are
    /// evicted one at a time (the policy's victim first, the protected entry last) and the growth retried before the hit is
    /// given up. Without this a long agent turn whose retained neighbours filled the pool re-prefilled its whole conversation.
    /// A device cache is one implementing <see cref="Core.Attention.IDeviceResidentKvCache"/> (the CUDA caches,
    /// <c>VulkanKvCache</c> and <c>VulkanQuantizedKvCache</c>). Anything else, or a refusal with nothing else left to evict, falls back
    /// to the plain check.
    /// </summary>
    private bool EnsureLivePrefixKvCapacityEvicting(PrefixCacheEntry entry, int needed, int matchedTokens, ref PrefixCacheEntry? protectedEntry)
    {
        var kv = entry.KvCache;
        while (kv is Core.Attention.IDeviceResidentKvCache && _prefixCache is { EntryCount: > 1 })
        {
            if (EnsureLivePrefixKvCapacity(kv, needed, matchedTokens, logRefusal: false)) return true;
            // EvictForAdmission spares `keep` while any other entry is left, and EntryCount > 1 guarantees one is.
            var evicted = _prefixCache.EvictForAdmission(keep: entry);
            if (evicted is null || ReferenceEquals(evicted, entry)) return false;
            if (ReferenceEquals(evicted, protectedEntry)) protectedEntry = null;
        }
        return EnsureLivePrefixKvCapacity(kv, needed, matchedTokens);
    }

    /// <summary>
    /// Least shared rows worth seeding a fresh cache from a protected entry (issue #1780). Below it the miss just prefills: a few
    /// hundred tokens prefill in well under a second, while the seed costs a copy per layer. Internal so tests can lower it.
    /// </summary>
    internal int ProtectedSeedMinTokens { get; set; } = DefaultProtectedSeedMinTokens;

    /// <summary>Default <see cref="ProtectedSeedMinTokens"/>.</summary>
    internal const int DefaultProtectedSeedMinTokens = 256;

    /// <summary>
    /// Rows of a fresh miss cache taken from another cache's shared prefix before the prefill: the one seam where a live-KV miss starts
    /// from rows it did not compute (issue #1780). Today the source is the agent policy's protected entry: a same-conversation request
    /// that diverged before the entry's save point (an inserted or edited earlier message) shares a long prefix with it, but a hit would
    /// truncate the entry its conversation still needs. Copying the shared rows (<see cref="Core.Attention.IKvPrefixSeedable"/>, same
    /// element format, no widening) keeps the entry intact AND reuses the prefix. Returns the rows seeded, 0 when nothing was (no
    /// protected entry, too short a share, an incompatible cache): the request then prefills everything, as before.
    /// </summary>
    private int SeedFromProtectedEntry(Core.Attention.IKvCache kvCache, PrefixCacheEntry? protectedEntry, int shared, int promptLen)
    {
        if (protectedEntry is null || kvCache is not Core.Attention.IKvPrefixSeedable seedable) return 0;
        var source = protectedEntry.KvCache;
        if (!source.HasExclusiveStorage) return 0;
        // Only rows the entry holds (#1702), and one prompt token stays for the prefill that yields the first logits.
        int rows = Math.Min(shared, Math.Min(source.CurrentLength, promptLen - 1));
        if (rows < ProtectedSeedMinTokens || rows <= 0) return 0;
        // The miss allocation already holds the whole prompt; any capacity need still goes through the one growth path (#1781).
        if (!EnsureLivePrefixKvCapacity(kvCache, rows, rows)) return 0;
        if (!seedable.TrySeedPrefixFrom(source, rows)) return 0;
        LastPrefixCacheTier = "seed";
        return rows;
    }

    /// <summary>
    /// True when <paramref name="kv"/> holds <paramref name="needed"/> positions, growing it when needed. The headroom is an
    /// eighth of the request, at least <see cref="RecurrentPrefixKvHeadroom"/> and at most <see cref="RecurrentPrefixMaxGrowthHeadroom"/>,
    /// so a growing agent conversation does not reallocate on every step. It is capped because model-owned storage (the CUDA hybrid)
    /// never shrinks. Capped at the context window too, as is <paramref name="needed"/>: past the window the request decodes
    /// until the window is full, as a miss sized to the window would. A cache may refuse the headroom (no room in free VRAM);
    /// the growth is then retried at exactly the needed size (issue #1093: at 112k the headroom was refused, the hit missed and
    /// re-prefilled everything, though the exact size fitted). False only when that is refused too.
    /// </summary>
    private bool EnsureRecurrentPrefixKvCapacity(Core.Attention.IKvCache kv, int needed)
    {
        int maxSeq = _model.Config.MaxSequenceLength;
        int exact = Math.Min(maxSeq, needed);
        if (kv.MaxLength >= exact) return true;
        int headroom = Math.Clamp(needed / 8, RecurrentPrefixKvHeadroom, RecurrentPrefixMaxGrowthHeadroom);
        int target = (int)Math.Min(maxSeq, (long)needed + headroom);
        if (kv.TryGrowTo(target) || (target > exact && kv.TryGrowTo(exact))) return true;
        // The parked partition's entry yields its memory to the active request's growth before the growth is given up (#2143 review).
        return DropParkedEntryForAdmission() && (kv.TryGrowTo(target) || (target > exact && kv.TryGrowTo(exact)));
    }

    /// <summary>
    /// Fails a request whose recurrent-prefix KV could not grow to <paramref name="needed"/> positions when the fallback, a miss
    /// that re-prefills the whole prompt, would be long (<see cref="RecurrentPrefixRefillMissMaxTokens"/>). Returns normally for
    /// a short prompt, whose caller then misses. Shared by the single-slot path and the continuous-batch scheduler.
    /// </summary>
    /// <param name="promptLen">The request's prompt length: what a miss would re-prefill.</param>
    /// <param name="needed">The positions the request needs (prompt + max_tokens, capped at the window).</param>
    /// <param name="kvMaxLength">The positions the KV holds, which it could not grow past.</param>
    /// <exception cref="DeviceMemoryAdmissionException">The prompt is at least <see cref="RecurrentPrefixRefillMissMaxTokens"/> tokens.</exception>
    internal static void ThrowIfRecurrentRefillTooLong(int promptLen, int needed, int kvMaxLength)
    {
        if (promptLen < RecurrentPrefixRefillMissMaxTokens) return;
        throw new DeviceMemoryAdmissionException(
            $"The KV cache could not grow to the {needed} positions this request needs (prompt + max_tokens); it holds {kvMaxLength}. " +
            $"Re-prefilling the {promptLen}-token prompt instead would be slow, so the request is refused: shorten the prompt or " +
            "max_tokens, or free device memory.");
    }

    /// <summary>
    /// Snapshots the recurrent state at <paramref name="position"/>, which the prefill has just reached. At the boundary, when the request
    /// carries the MTP head (it decodes with MTP, or <see cref="TracksMtpHead"/>), the head has absorbed exactly
    /// <c>[0, boundary)</c> too, so the entry keeps that head state and a mark of it (issue #1088). The head's rows below the mark stay valid for the same reason the trunk's KV rows do: every
    /// later write of this request, and of a hit that resumes it, is at or beyond the boundary. The tiered cache copies
    /// only the trunk, so its hits decode plain.
    /// </summary>
    /// <remarks>
    /// <para>Issue #1286: a step checkpoint (<paramref name="isBoundary"/> false) is the same capture at a multiple of the step
    /// interval. Checkpoints along one history share its KV, so a step is only the recurrent state's bytes. When steps are on, the
    /// boundary a hit moves past is kept as a step too (a retried turn resumes there, #1090); the steps are bounded by count and
    /// bytes, shallowest dropped first. A step the device cannot admit is skipped.</para>
    /// </remarks>
    /// <param name="promptIds">The request's prompt.</param>
    /// <param name="position">Prompt tokens the state has consumed.</param>
    /// <param name="isBoundary">True for the request's snapshot boundary, false for a step checkpoint.</param>
    /// <param name="kvCache">The request's KV cache.</param>
    /// <param name="mtpState">The request's MTP head state, or null.</param>
    /// <returns>True when the single-slot entry now holds <paramref name="kvCache"/>, so the request must not dispose it.</returns>
    private bool TakeRecurrentCheckpoint(int[] promptIds, int position, bool isBoundary, Core.Attention.IKvCache kvCache, IMtpState? mtpState)
    {
        if (_tieredSnapshots is not null)
        {
            if (isBoundary) _tieredSnapshots.TryCapture(promptIds, kvCache, position, ActiveTieredPartition);
            return false;
        }

        var entry = ReferenceEquals(_recurrentPrefix?.Kv, kvCache) ? _recurrentPrefix : null;
        if (!isBoundary && (_stepBudgetBytes > 0 && _checkpointBytes > _stepBudgetBytes
            || entry is not null && entry.Points.Count > 0 && entry.Points[^1].Position >= position))
            return entry is not null;

        object? checkpoint;
        try { checkpoint = _model.CheckpointRecurrentState(); }
        catch (DeviceMemoryAdmissionException) when (!isBoundary) { return entry is not null; }

        if (entry is null)
        {
            // A new history (a miss) replaces the old entry. A hit hands the same KV (and, decoding with MTP, the same head
            // state) on, and the request still runs on both: release only what nothing uses any more.
            var old = _recurrentPrefix;
            entry = _recurrentPrefix = new RecurrentPrefixEntry(kvCache);
            old?.Release(keepKv: kvCache, keepMtp: mtpState);
        }

        entry.LastUseClock = _recurrentTokenClock;
        if (isBoundary)
        {
            // Without steps the entry keeps exactly one checkpoint, as before #1286; with them (or with the policy's save-point
            // and end-of-reply checkpoints, #1654) the old boundary becomes a step.
            for (int i = entry.Points.Count - 1; i >= 0; i--)
            {
                if (_stepTokens == 0 && !_extraCheckpoints) entry.RemoveAt(i);
                else if (!entry.Points[i].Step) entry.Points[i] = entry.Points[i] with { Step = true };
            }
            // The history is now this request's: its last user message is the line below which a later request is still
            // this conversation (PrefixRetention.SameConversation).
            entry.SavePoint = _requestSavePoint <= position ? _requestSavePoint : -1;
            object? mtpMark = mtpState is not null && mtpState.CurrentLength == position ? mtpState.MarkPrefix() : null;
            if (entry.Mtp is not null && !ReferenceEquals(entry.Mtp, mtpState)) entry.Mtp.Dispose();
            entry.Mtp = mtpMark is null ? null : mtpState;
            entry.MtpMark = mtpMark;
            entry.MtpPosition = position;
        }

        entry.Points.Add(new RecurrentCheckpoint(position, checkpoint, Step: !isBoundary));
        if (entry.Tokens.Length < position) entry.Tokens = promptIds.AsSpan(0, position).ToArray();

        // Newest (deepest) steps are kept: the shallowest go first when over the count or byte budget.
        while (entry.StepCount > _maxStepCheckpoints
               || _stepBudgetBytes > 0 && entry.StepCount * _checkpointBytes > _stepBudgetBytes)
            entry.RemoveAt(entry.Points.FindIndex(p => p.Step));
        return true;
    }

    /// <summary>
    /// Issue #1654: after a request on the single slot's KV finishes, checkpoints the recurrent state at the end of its reply
    /// (the rows the KV holds: the prompt and every generated token that was forwarded), as a step checkpoint of the entry. The
    /// next turn's prompt repeats the reply, so it resumes after it instead of re-prefilling it. The checkpoint is skipped when
    /// the entry keeps a resumable MTP head (a resume past the head's mark would decode plain, which the next turn should not
    /// pay for a reply's worth of prefill), when the reply is shorter than <see cref="RecurrentPrefixMinTokens"/>, or when the
    /// request ran on another KV (a protected cold run, or no snapshot was taken).
    /// </summary>
    private void TakeEndOfReplyCheckpoint(Core.Attention.IKvCache kvCache, int[] promptIds, List<int> generatedIds)
    {
        var entry = _recurrentPrefix;
        if (entry is null || !ReferenceEquals(entry.Kv, kvCache) || entry.Points.Count == 0 || entry.Mtp is not null) return;
        int position = kvCache.CurrentLength;
        int total = promptIds.Length + generatedIds.Count;
        if (position > total || position < promptIds.Length || position - entry.Points[^1].Position < RecurrentPrefixMinTokens) return;
        var full = new int[position];
        Array.Copy(promptIds, full, promptIds.Length);
        CollectionsMarshal.AsSpan(generatedIds)[..(position - promptIds.Length)].CopyTo(full.AsSpan(promptIds.Length));
        TakeRecurrentCheckpoint(full, position, isBoundary: false, kvCache, mtpState: null);
    }

    /// <summary>
    /// True when a request that decodes plain should still carry the MTP head through its prefill (issue #1088): it takes a
    /// single-slot prefix snapshot, and a later hit on that snapshot can decode with MTP only if the head absorbed the prefix
    /// too. Without this, an adaptive gate that sends the first turn of an agent session to plain decode never sees MTP again,
    /// because every later turn hits. A hit can carry the head only when it resumed one: the head cannot start absorbing
    /// mid-sequence.
    /// </summary>
    /// <remarks>
    /// The feed is not free: it adds the head's absorb to this request's prefill, so to its time to first token (about 0.2 ms
    /// per token, 3% of the trunk prefill, for Bonsai-2 27B on an RTX 3060; PR #1091 review). So a plain turn feeds the head only
    /// when the adaptive gate forecasts MTP for a coming request (<see cref="MtpAdaptiveGate.LikelyUsesMtpNext"/>). Once plain
    /// decode measures faster, the session's later hits skip the feed and stay plain, as they did before #1088; the next miss
    /// starts a fresh head. Its KV is already counted by the context fit when MTP is on. A backend whose head states cannot
    /// resume (<see cref="IMtpState.MarkPrefix"/> returns null, the Vulkan states today) never feeds one.
    /// </remarks>
    /// <param name="snapshotAt">The prefill position at which this request snapshots, or -1.</param>
    /// <param name="cachedTokenCount">Prompt tokens served from the prefix cache.</param>
    /// <param name="resumedMtp">The head a prefix hit resumed, or null.</param>
    /// <param name="useHybrid">Whether this request runs the hybrid prefill strategy.</param>
    /// <param name="gate">The adaptive gate for this request's sampling kind, or null when MTP is not adaptive.</param>
    /// <param name="greedyPinned">True when the request is greedy and the gate is pinned (#2479): the head is carried when the timing-free size prior says MTP.</param>
    /// <returns>True when the head should ride along this plain request's prefill.</returns>
    private bool TracksMtpHead(int snapshotAt, int cachedTokenCount, IMtpState? resumedMtp, bool useHybrid, MtpAdaptiveGate? gate, bool greedyPinned = false)
        => snapshotAt >= 0 && _tieredSnapshots is null && !useHybrid
           && _mtpEnabled && _draftModel is null && _model.SupportsMtp && _mtpStatesResumable != false
           && (cachedTokenCount == 0 || resumedMtp is not null)
           && (greedyPinned ? _model.MtpGatePriorBytes >= MtpAdaptiveGate.MtpPriorMinModelBytes : gate?.LikelyUsesMtpNext() ?? true);

    /// <summary>
    /// The MTP head state a request runs with: the one a prefix hit resumed, else a new one, when the request decodes with MTP
    /// or carries the head for its snapshot (<see cref="TracksMtpHead"/>); otherwise null. The first state made tells whether
    /// this model's states can resume. A head made only for the snapshot is dropped at once when they cannot.
    /// </summary>
    /// <param name="useMtp">Whether the request decodes with MTP.</param>
    /// <param name="snapshotAt">The prefill position at which this request snapshots, or -1.</param>
    /// <param name="cachedTokenCount">Prompt tokens served from the prefix cache.</param>
    /// <param name="resumedMtp">The head a prefix hit resumed, or null.</param>
    /// <param name="useHybrid">Whether this request runs the hybrid prefill strategy.</param>
    /// <param name="gate">The adaptive gate for this request's sampling kind, or null.</param>
    /// <param name="greedyPinned">True when the request is greedy and the gate is pinned (#2479): the head is carried when the timing-free size prior says MTP.</param>
    /// <param name="kvCache">The request's trunk KV cache, which sizes a new head.</param>
    /// <returns>The head state, or null when the request runs without one.</returns>
    private IMtpState? AcquireRequestMtpState(bool useMtp, int snapshotAt, int cachedTokenCount, IMtpState? resumedMtp,
        bool useHybrid, MtpAdaptiveGate? gate, Core.Attention.IKvCache kvCache, bool greedyPinned = false)
    {
        if (!useMtp && !TracksMtpHead(snapshotAt, cachedTokenCount, resumedMtp, useHybrid, gate, greedyPinned))
            return null;
        if (resumedMtp is not null)
            return resumedMtp;
        var state = CreateMtpState(kvCache);
        _mtpStatesResumable ??= state.MarkPrefix() is not null;
        if (useMtp || _mtpStatesResumable == true)
            return state;
        state.Dispose();
        return null;
    }

    /// <summary>Hands the head state a prefix hit resumed to the request that resolved it (once), or null.</summary>
    private IMtpState? TakeResumedMtpState()
    {
        var mtp = _resumedMtp;
        _resumedMtp = null;
        return mtp;
    }

    /// <summary>Disposes a request's MTP state unless the recurrent prefix snapshot kept it for the next hit.</summary>
    private void ReleaseRequestMtpState(IMtpState? mtpState)
    {
        if (mtpState is not null && !ReferenceEquals(_recurrentPrefix?.Mtp, mtpState))
            mtpState.Dispose();
    }

    /// <summary>
    /// Drops the recurrent prefix snapshot when the request that used or produced it did not finish normally: a throw (for
    /// example an OOM growing the KV after the free-VRAM admission had passed) or an abandoned stream. A grow-hit has already
    /// raised the handle's MaxLength, so keeping the snapshot would make the next same-prefix request skip the admission and
    /// retry the same failing allocation on every agent step (PR #1026 re-review).
    /// </summary>
    private void DropRecurrentPrefixIfRequestFailed()
    {
        if (!_recurrentPrefixRequestPending) return;
        _recurrentPrefixRequestPending = false;
        ClearRecurrentPrefixCacheCore();
    }

    /// <summary>Releases the recurrent prefix snapshot (its KV cache and state checkpoint). Call when the model is unloaded.</summary>
    public void ClearRecurrentPrefixCache()
    {
        _generationGate.Wait();
        try { ClearRecurrentPrefixCacheCore(); }
        finally { _generationGate.Release(); }
    }

    private void ClearRecurrentPrefixCacheCore()
    {
        _parked?.Entry?.Dispose();
        _parked = null;
        _parkedPartitionAdapter = null;
        _tieredSnapshots?.Clear();
        var entry = _recurrentPrefix;
        _recurrentPrefix = null;
        _recurrentPrefixLastPrompt = null;
        _recurrentPrefixLastSuffixBoundary = null;
        entry?.Dispose();
    }

    /// <summary>The adaptive MTP gate, or null when <c>mtpAdaptive</c> was not requested (or disabled by environment).</summary>
    public MtpAdaptiveGate? MtpGate => _mtpGate;

    /// <summary>The adaptive MTP gate of sampled requests (own arms and cost model), or null under the same conditions as <see cref="MtpGate"/>.</summary>
    public MtpAdaptiveGate? MtpGateSampled => _mtpGateSampled;

    /// <summary>
    /// The one factory mapping a <see cref="ResponseFormat"/> to its decoding constraint (null for none / Text), shared by
    /// <c>Generate</c>, <c>GenerateStreaming</c> and <see cref="GenerationSession"/> so the formats cannot drift.
    /// </summary>
    internal IDecodingConstraint? CreateResponseConstraint(ResponseFormat? format) => format switch
    {
        ResponseFormat.JsonObject => new JsonConstraint(_tokenizer),
        ResponseFormat.JsonSchema js => new JsonSchemaConstraint(_tokenizer, js.Schema),
        ResponseFormat.Regex rx => RegexConstraint.Create(_tokenizer, rx.Pattern),
        ResponseFormat.Grammar gr => new GrammarConstraint(_tokenizer, gr.GbnfGrammar),
        _ => null
    };

    /// <summary>
    /// True when <paramref name="constraint"/> is satisfied and permits no token except end-of-generation tokens (EOS and the other EOG ids), i.e. the next forward pass
    /// could only sample an EOG token. Cheap (a popcount over the cached mask) and only evaluated once the constraint reports
    /// completion.
    /// </summary>
    internal bool ConstraintIsTerminal(DotLLM.Core.Constraints.IDecodingConstraint? constraint)
    {
        if (constraint is null || !constraint.IsComplete())
            return false;

        var mask = constraint.GetAllowedTokens();
        int allowed = 0;
        foreach (long word in mask.AsSpan())
            allowed += System.Numerics.BitOperations.PopCount((ulong)word);

        // Every end-of-generation id (EOS, end-of-turn, ...) is a stop, not content: discount each allowed one.
        int vocab = _model.Config.VocabSize;
        foreach (int eog in EndOfGenerationTokens.Resolve(_tokenizer))
            if (eog >= 0 && eog < vocab && mask.IsAllowed(eog))
                allowed--;
        return allowed <= 0;
    }

    /// <summary>Clears the adaptive MTP gates' measurements (greedy and sampled); the warm-up calls this so its tiny cold requests do not set the first verdict.</summary>
    public void ResetMtpGate()
    {
        _mtpGate?.Reset();
        _mtpGateSampled?.Reset();
        foreach (var entry in _adapterMtpGates)
            foreach (var gate in entry.Value) gate.Reset();
    }

    private void TraceGate(MtpAdaptiveGate? gate, bool sampled, bool useMtp, bool captureLogprobs, int cachedTokenCount)
    {
        if (!MtpAdaptiveGate.TraceEnabled || !_model.SupportsMtp) return;
        Console.Error.WriteLine($"[mtp] {(sampled ? "sampled" : "greedy")} request: {(useMtp ? "MTP" : "plain")} (enabled={_mtpEnabled}, logprobs={captureLogprobs}, cachedTokens={cachedTokenCount}, K={_mtpCandidates}); {gate?.Describe() ?? "no gate"}");
    }

    private MtpAdaptiveGate? GateFor(bool sampled) => sampled ? _mtpGateSampled : _mtpGate;

    /// <summary>
    /// #2479: a greedy request on a generator with the adaptive gate decides MTP without the clock (<see cref="MtpAdaptiveGate.PinnedShouldUseMtp"/>: fixed
    /// draft length, no calibration round, no mid-request fall-back), so the same prompt gives the same text run to run. The gate follows wall-clock timings,
    /// and multi-row verify is not bit-identical to 1-row decode (#909), so a different accept pattern changed the text (Intel Arc: 3 distinct texts in 3 runs).
    /// Sampled requests keep the adaptive gate. <c>DOTLLM_DETERMINISTIC=0</c> turns the pin off; <c>=1</c> removes the gate for every request (no gate is built).
    /// </summary>
    internal bool IsGreedyGatePinned(bool sampled) => !sampled && _mtpGate is not null && DotLLM.Core.Configuration.DeterministicMode.PinsGreedyMtpGate;

    // #2143: an adapter changes acceptance (the MTP head drafts for the base model), so each adapter has its own greedy / sampled gates: a low-acceptance
    // adapter must not turn MTP off for base requests, nor a base verdict for the adapter. Keyed on the adapter instance (the server and the CLI build
    // one per loaded adapter / variant, never per request) and held weakly, so an unloaded adapter's gates go with it.
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<ILoraAdapter, MtpAdaptiveGate[]> _adapterMtpGates = new();

    private MtpAdaptiveGate? GateFor(bool sampled, ILoraAdapter? adapter)
    {
        if (adapter is null || _mtpGate is null) return GateFor(sampled);
        long prior = _model.MtpGatePriorBytes;
        var gates = _adapterMtpGates.GetValue(adapter, _ => [new MtpAdaptiveGate(prior), new MtpAdaptiveGate(prior)]);
        return gates[sampled ? 1 : 0];
    }

    /// <summary>The adaptive MTP gate that owns <paramref name="adapter"/>'s greedy measurements (the base gate for null), or null without a gate (#2143).</summary>
    /// <param name="adapter">The request's LoRA adapter, or null for the base model.</param>
    public MtpAdaptiveGate? MtpGateFor(ILoraAdapter? adapter) => GateFor(sampled: false, adapter);

    /// <summary>
    /// Feeds one finished request to the adaptive gate. A plain request contributes one plain sample (forward + sampler); an MTP request contributes
    /// an MTP sample from its round wall time (the rounds already contain their sampling) and, when it fell back to plain decode mid-request, a plain
    /// sample from the tail.
    /// </summary>
    private static void RecordMtpGate(MtpAdaptiveGate? gate, bool usedMtp, int generated, long mtpTicks, int mtpTokens, long decodeTicks, long samplerTicks, bool fellBack = false)
    {
        if (gate is null) return;
        if (MtpAdaptiveGate.TraceEnabled)
            Console.Error.WriteLine($"[mtp] record: used={(usedMtp ? "MTP" : "plain")} generated={generated} mtpTokens={mtpTokens} mtpMs={mtpTicks * 1000.0 / Stopwatch.Frequency:F0} decodeMs={decodeTicks * 1000.0 / Stopwatch.Frequency:F0} samplerMs={samplerTicks * 1000.0 / Stopwatch.Frequency:F0}");
        if (!usedMtp)
        {
            gate.Record(false, generated, (decodeTicks + samplerTicks) * 1000.0 / Stopwatch.Frequency);
            return;
        }
        // A fall-back already recorded the loss through the controller (RecordFallback); its short segment would be dropped or double-counted here.
        if (!fellBack)
            gate.RecordSegment(true, mtpTokens, mtpTicks * 1000.0 / Stopwatch.Frequency);
        int plainTokens = generated - 1 - mtpTokens;
        if (plainTokens > 0)
            gate.RecordSegment(false, plainTokens, (decodeTicks - mtpTicks + samplerTicks) * 1000.0 / Stopwatch.Frequency);
    }

    // Sampled requests speculate too (#900): the decoder does exact speculative sampling against the prepared distribution. Logprob capture still
    // opts out (no per-position logits to read back).
    private bool ShouldUseMtp(bool captureLogprobs, int contextTokens, ILoraAdapter? adapter = null)
        => _mtpEnabled && _draftModel is null && !captureLogprobs
           && (adapter is null || !MtpBlockedByAdapter())   // under an adapter the verify forwards must carry it (#2143), else a speculated step verifies against the BASE model
           && _requestImages is null   // the image prefill carries no MTP state (IImageInputModel.ForwardWithImages), so MTP would draft from a stale head
           && (_model is IContextGatedMtp gated ? gated.PrepareMtpFor(contextTokens) : _model.SupportsMtp);   // last: a context-gated drafter (Vulkan DSpark) attaches here, above its threshold only

    /// <summary>
    /// The adapter the TEXT graph runs with: null for a vision-only adapter (vision-tower / projector sites and no text site, #2170), which acts entirely through the
    /// image embeddings its encode produced (checked in <see cref="ExpandImagePlaceholders"/>). Running the text model with it would only hand a model an adapter with
    /// nothing to apply, and would needlessly keep prefix caches and speculation off.
    /// </summary>
    private static ILoraAdapter? TextGraphAdapter(ILoraAdapter? adapter)
        => adapter is not null && adapter.EnumerateWeights() is { Count: 0 } && DotLLM.Core.Lora.VisionLoraSites.HasVision(adapter) ? null : adapter;

    /// <summary>
    /// Expands the chat template's image placeholders (issue #2035): each of <see cref="InferenceOptions.Images"/> consumes one occurrence of
    /// <see cref="InferenceOptions.ImagePlaceholderTokenId"/> in the encoded prompt and widens it to the image's token count; the resulting
    /// <see cref="_requestImages"/> spans are what the prefill feeds to <see cref="DotLLM.Core.Vision.IImageInputModel"/>.
    /// </summary>
    private int[] ExpandImagePlaceholders(int[] promptIds, InferenceOptions options, ILoraAdapter? adapter)
    {
        _requestImages = null;
        if (options.Images is not { Count: > 0 } images)
        {
            // A vision-only adapter on a request with no image has nothing to act on: the base model answers. Correct, but never silent (#2187 review).
            if (DotLLM.Core.Lora.VisionLoraSites.IsVisionOnly(adapter)) DotLLM.Models.Vision.VisionLoraFallback.WarnTextOnly(adapter!.Name);
            return promptIds;
        }
        if (_model is not DotLLM.Core.Vision.IImageInputModel imageInputModel)
            throw new NotSupportedException($"The loaded model ({_model.Config.Architecture}) does not accept image input.");
        // A model that does not apply the adapter on the image prefill would silently answer from the BASE model (user review of #2037): refuse up front (#2097).
        if (TextGraphAdapter(adapter) is not null && !imageInputModel.SupportsImageLora)
            throw new NotSupportedException($"Image input cannot be combined with a LoRA adapter on the {_model.Config.Architecture} model: its image prefill does not apply the adapter.");
        imageInputModel.EnsureImagesSupported();
        // Vision-tower LoRA (#2170): image embeddings are a function of the adapter. Rows computed under another adapter (or the base tower) must never be
        // prefilled for this request; this is the check a cache of embeddings relies on.
        string? visionIdentity = DotLLM.Core.Lora.VisionLoraSites.IdentityOf(adapter);
        foreach (var image in images)
            if (!string.Equals(image.VisionAdapterIdentity, visionIdentity, StringComparison.Ordinal))
                throw new InvalidOperationException(image.VisionAdapterIdentity is null
                    ? "Image embeddings were encoded by the base vision tower but the request carries a LoRA adapter with vision-tower sites: re-encode under the adapter."
                    : visionIdentity is null
                        ? "Image embeddings were encoded under a vision-tower LoRA adapter but the request carries none (or a text-only one): re-encode."
                        : "Image embeddings were encoded under a different vision-tower LoRA adapter than the request's: re-encode.");
        if (options.ImagePlaceholderTokenId is not { } placeholder)
            throw new ArgumentException("InferenceOptions.Images requires ImagePlaceholderTokenId.", nameof(options));
        var (expanded, starts) = DotLLM.Core.Vision.ImagePlaceholders.Expand(promptIds, placeholder, images.Select(i => i.Tokens).ToArray(), options.ImageStartTokenId, options.ImageEndTokenId);
        var spans = new List<DotLLM.Core.Vision.ImageSpan>(images.Count);
        for (int i = 0; i < images.Count; i++) spans.Add(new DotLLM.Core.Vision.ImageSpan(starts[i], images[i]));
        _requestImages = spans;
        return expanded;
    }

    /// <summary>
    /// Runs the prompt-suffix prefill forward pass(es) against <paramref name="kvCache"/>.
    /// When <see cref="_prefillChunkSize"/> is 0 the whole suffix runs in a single forward pass
    /// (behavior unchanged); otherwise the suffix is split into chunks of at most that many tokens
    /// (llama.cpp <c>-ub</c> analog — bounds peak activation memory per forward pass). Returns the
    /// logits tensor of the <b>last</b> chunk only (the caller samples from its final row); earlier
    /// chunks' logits are disposed here.
    /// Every chunk opts in to <c>lastTokenLogitsOnly</c> (issue #493) — only row
    /// <c>Shape[0] - 1</c> of the final chunk is ever read, so the caller must index the last row
    /// by shape and never assume one row per input token.
    /// <para>With no chunk size configured, the model's own <see cref="IModel.PreferredPrefillChunkTokens"/>
    /// applies (issue #1025). The engine then splits exactly where the model would split internally, so the
    /// result is unchanged, and <paramref name="cancellationToken"/> is checked before every chunk. Without
    /// that, a cancelled request (client gone, shutdown) ran a long prefill to completion.</para>
    /// </summary>
    private ITensor ForwardPrefill(int[] promptIds, int prefillStart, int prefillLen,
        Core.Attention.IKvCache kvCache, ILoraAdapter? adapter, DotLLM.Core.Models.IMtpState? mtpState = null,
        int snapshotAt = -1, Action<int, bool>? onCheckpoint = null, int stepTokens = 0,
        CancellationToken cancellationToken = default, int extraCheckpointAt = -1)
    {
        int configured = EffectivePrefillChunkSize;
        int chunkSize = configured > 0 ? Math.Min(configured, prefillLen) : prefillLen;
        int[] positionsArray = ArrayPool<int>.Shared.Rent(chunkSize);
        ITensor? logits = null;
        PrefillPulse? pulse = RequestTimingLog.BeginPrefill(prefillLen, singlePass: chunkSize >= prefillLen); // null (free) unless timing logs are on (#1288)
        // (#1822) One tracker feeds the log pulse and /v1/status from the same count: per chunk, and per layer inside a CPU forward
        // (ForwardProgress), so a single-forward CPU prefill no longer reads 0/N until it ends. Null (no allocation) when both are off.
        var tracker = PrefillTracker.Create(pulse, RequestProgress.Current);
        var previousTarget = tracker is null ? null : ForwardProgress.Swap(tracker);
        int end = prefillStart + prefillLen;
        try
        {
            int offset = 0;
            while (offset < prefillLen)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int len = Math.Min(chunkSize, prefillLen - offset);
                // A recurrent-prefix snapshot needs a forward boundary exactly at snapshotAt, and a step checkpoint (#1286) at
                // every multiple of the step inside the prefill.
                int absolute = prefillStart + offset;
                if (snapshotAt > absolute && snapshotAt < end)
                    len = Math.Min(len, snapshotAt - absolute);
                int nextStep = stepTokens > 0 ? (absolute / stepTokens + 1) * stepTokens : int.MaxValue;
                if (nextStep < end)
                    len = Math.Min(len, nextStep - absolute);
                // The conversation's save point (issue #1654) is one more step checkpoint, at an arbitrary position.
                if (extraCheckpointAt > absolute && extraCheckpointAt < end)
                    len = Math.Min(len, extraCheckpointAt - absolute);
                Span<int> positions = positionsArray.AsSpan(0, len);
                for (int i = 0; i < len; i++)
                    positions[i] = prefillStart + offset + i;

                logits?.Dispose();
                tracker?.BeginChunk(len);
                // Issue #493: this driver samples row Shape[0]-1 of the LAST chunk and nothing
                // else — every earlier chunk's logits are disposed unread, and within the last
                // chunk only the final row is read. So opt in to last-row-only logits. Models that
                // ignore the hint keep returning [len, vocab] and both call sites index
                // Shape[0]-1, so the behaviour is unchanged for them.
                logits = _requestImages is not null && _model is DotLLM.Core.Vision.IImageInputModel imageModel
                    ? imageModel.ForwardWithImages(promptIds.AsSpan(prefillStart + offset, len), positions, -1, _requestImages, kvCache, lastTokenLogitsOnly: true, adapter)
                    : _model.Forward(promptIds.AsSpan(prefillStart + offset, len), positions,
                        deviceId: -1, kvCache, adapter, mtpState, lastTokenLogitsOnly: true);
                offset += len;

                // Forward returned host logits, so the device has finished this chunk: count completed work, not queued.
                tracker?.EndChunk();
                int reached = prefillStart + offset;
                if (onCheckpoint is not null
                    && (reached == snapshotAt || stepTokens > 0 && reached < end && reached % stepTokens == 0
                        || reached == extraCheckpointAt && reached < end))
                    onCheckpoint(reached, reached == snapshotAt);
            }
            return logits!;
        }
        catch
        {
            logits?.Dispose();
            throw;
        }
        finally
        {
            if (tracker is not null) ForwardProgress.Swap(previousTarget);
            pulse?.Dispose();
            ArrayPool<int>.Shared.Return(positionsArray);
        }
    }

    /// <summary>
    /// Prefills the draft model with the full prompt. Honors <see cref="_prefillChunkSize"/>
    /// the same way the target-model prefill does.
    /// </summary>
    private void PrefillDraftModel(int[] promptIds, Core.Attention.IKvCache draftKvCache)
    {
        int promptLen = promptIds.Length;
        int chunkSize = _prefillChunkSize > 0 ? Math.Min(_prefillChunkSize, promptLen) : promptLen;
        int[] positions = ArrayPool<int>.Shared.Rent(chunkSize);
        try
        {
            int offset = 0;
            while (offset < promptLen)
            {
                int len = Math.Min(chunkSize, promptLen - offset);
                for (int i = 0; i < len; i++)
                    positions[i] = offset + i;

                // The draft prefill discards its logits entirely — it runs only to populate the
                // draft KV-cache — so the last-row hint is always safe here (issue #493).
                using ITensor _ = _draftModel!.Forward(promptIds.AsSpan(offset, len),
                    positions.AsSpan(0, len), deviceId: -1, draftKvCache, lastTokenLogitsOnly: true);
                offset += len;
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(positions);
        }
    }

    /// <summary>
    /// Allocates a KV-cache for the draft model.
    /// </summary>
    private Core.Attention.IKvCache AllocateDraftKvCache(int cacheSize)
    {
        if (_draftKvCacheFactory != null)
            return _draftKvCacheFactory(_draftModel!.Config, cacheSize);

        return new SimpleKvCache(
            Core.Attention.KvGeometry.FromConfig(_draftModel!.Config, _draftModel.SupportsCompactSlidingKv),
            cacheSize);
    }

    private InferenceResponse BuildResponse(int promptLen, List<int> generatedIds,
        FinishReason finishReason, long prefillTicks, long decodeTicks, long samplerTicks,
        long kvCacheBytes = 0, int cachedTokenCount = 0,
        int specDrafted = 0, int specAccepted = 0, int specSteps = 0,
        TokenLogprobInfo[]? logprobs = null,
        List<IStopCondition>? stopConditionsForSuffixTrim = null)
    {
        string text = generatedIds.Count > 0
            ? _tokenizer.Decode(CollectionsMarshal.AsSpan(generatedIds), stripBosSpace: false)
            : string.Empty;

        // Character-level stop-string suffix trim. When generation stopped because a
        // StopStringCondition matched, the last token is kept in `generatedIds` so the
        // user can see how many tokens were actually emitted, but its decoded text may
        // contain a partial overlap with the stop string (e.g. last token decodes to
        // "ld<|im_end|>", stop string "<|im_end|>"). Trim at the char boundary so the
        // returned text preserves the "ld" prefix and excludes the matched suffix.
        string? matchedStop = null;
        if (stopConditionsForSuffixTrim is not null && finishReason == FinishReason.Stop)
        {
            // Capture WHICH stop string matched before trimming it away — afterwards the text no
            // longer carries the evidence, and the Anthropic stop_sequence mapping needs it (#459).
            matchedStop = StopSuffixTrimmer.MatchedSuffix(text.AsSpan(), stopConditionsForSuffixTrim);
            text = StopSuffixTrimmer.TrimMatchedSuffix(text, stopConditionsForSuffixTrim);
        }

        return new InferenceResponse
        {
            GeneratedTokenIds = generatedIds.ToArray(),
            Text = text,
            FinishReason = finishReason,
            PromptTokenCount = promptLen,
            GeneratedTokenCount = generatedIds.Count,
            Timings = BuildTimings(promptLen, generatedIds.Count, prefillTicks, decodeTicks, samplerTicks, kvCacheBytes, cachedTokenCount, specDrafted, specAccepted, specSteps),
            Logprobs = logprobs,
            MatchedStopSequence = matchedStop,
        };
    }

    private InferenceTimings BuildTimings(int promptLen, int generatedCount,
        long prefillTicks, long decodeTicks, long samplerTicks, long kvCacheBytes = 0,
        int cachedTokenCount = 0, int specDrafted = 0, int specAccepted = 0, int specSteps = 0)
    {
        double tickFreq = Stopwatch.Frequency;
        int decodeSteps = generatedCount > 1 ? generatedCount - 1 : 0;

        var timings = new InferenceTimings
        {
            PrefillTimeMs = prefillTicks / tickFreq * 1000.0,
            DecodeTimeMs = decodeTicks / tickFreq * 1000.0,
            SamplingTimeMs = samplerTicks / tickFreq * 1000.0,
            PrefillTokenCount = promptLen,
            DecodeTokenCount = decodeSteps,
            KvCacheBytes = kvCacheBytes,
            CachedTokenCount = cachedTokenCount,
            CacheTier = LastPrefixCacheTier,
            CacheRestoreMilliseconds = LastPrefixRestoreMilliseconds,
            SpeculativeDraftTokens = specDrafted,
            SpeculativeAcceptedTokens = specAccepted,
            SpeculativeSteps = specSteps,
        };

        // Built exactly once per finished request, so this is the per-request timing line (#1288).
        RequestTimingLog.Report(timings);
        return timings;
    }

    /// <summary>
    /// Extracts allocated bytes from a KV-cache, regardless of concrete type.
    /// </summary>
    internal static long GetKvCacheBytes(Core.Attention.IKvCache kvCache) => kvCache switch
    {
        KvCache.SimpleKvCache simple => simple.AllocatedBytes,
        KvCache.QuantizedKvCache quantized => quantized.AllocatedBytes,
        KvCache.PagedKvCache paged => paged.AllocatedBytes,
        // Device caches report what they actually allocated (rings, compaction scratch, guard words), so the printed figure is the real
        // one and not a full-length estimate (#2440).
        Core.Attention.IDeviceResidentKvCache device => device.DeviceBytes,
        _ => 0
    };
}
