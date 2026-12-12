using System.Runtime.CompilerServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Engine.PromptCache;

namespace DotLLM.Engine;

public sealed partial class TextGenerator
{
    private readonly SemaphoreSlim _generationGate = new(1, 1);
    private RecurrentPrefixSnapshotCache? _tieredSnapshots;
    private long _legacyPrefixHits, _legacyPrefixMisses;

    /// <summary>Current recurrent prefix cache occupancy and counters.</summary>
    public RecurrentPrefixCacheStatistics RecurrentPrefixStatistics => _tieredSnapshots?.Statistics
        ?? new() { Enabled = _recurrentPrefixEnabled, Entries = _recurrentPrefix is null ? 0 : 1, MaxEntries = 1, Hits = _legacyPrefixHits, VramHits = _legacyPrefixHits, Misses = _legacyPrefixMisses,
            StepCheckpoints = _recurrentPrefix?.StepCount ?? 0, StepCheckpointBytes = (_recurrentPrefix?.StepCount ?? 0) * _checkpointBytes,
            Policy = _recurrentPolicy.ToString(), ProtectedMisses = _legacyPrefixProtected };

    /// <summary>Requests the agent-aware policy ran cold to protect an unexpired conversation's entry (single slot and dense cache, #1654).</summary>
    public long PrefixProtectedMisses => _legacyPrefixProtected + (_prefixCache?.ProtectedMisses ?? 0);

    /// <summary>Bytes one mid-history step checkpoint holds (issue #1286), or 0 when steps are off.</summary>
    public long RecurrentStepCheckpointBytes => _stepTokens > 0 ? _checkpointBytes : 0;

    /// <summary>
    /// The LoRA adapter this generator applies to every request that does not name one (#2111): a model served as a "base + adapter" variant.
    /// It is bound to the generator because the generator is bound to one loaded model and owns that model's prefix and recurrent caches, so the
    /// adapter and its caches live and die together and a request for the stock model (another generator) can never see it. With an adapter
    /// MTP and DFlash engage only on a model that claims <see cref="IModel.SupportsMtpWithAdapter"/> (#2143: the verify forwards then carry the
    /// adapter; elsewhere the request decodes plain), recurrent prefix checkpoints go to the adapter's own partition (#2143), and
    /// a session opened with <see cref="CreateSession(Core.Configuration.InferenceOptions, CacheProvenanceTag, Func{CacheProvenanceTag}?, int, long, ILoraAdapter?, PromptLookupOptions?)"/>
    /// applies it too (its provenance tag must cover it).
    /// </summary>
    /// <remarks>
    /// Leased like a registry adapter (#2143): the generator holds the owning lease, every request (and session) through it takes a share for its whole run,
    /// and <see cref="ReleaseDefaultAdapter"/> drops the generator's hold, so the adapter is disposed after the last request that runs with it, never under it.
    /// </remarks>
    public DotLLM.Core.Lora.ILoraAdapter? DefaultAdapter
    {
        get => _defaultAdapter;
        set
        {
            _defaultAdapter = value;
            _defaultAdapterReleased = false;
            // The previous owning lease (if any) is dropped, not released: setting the property never disposed the adapter it replaced.
            _defaultAdapterLease = value is null ? null : new LoraAdapterLease(value, () => DisposeVariantAdapter(value));
        }
    }

    private DotLLM.Core.Lora.ILoraAdapter? _defaultAdapter;
    private LoraAdapterLease? _defaultAdapterLease;
    private volatile bool _defaultAdapterReleased;

    // The last hold on a variant's adapter went: tell the holders of state keyed on it (the model's staged copy, the prefix partitions), then free the
    // adapter it views (a scaled adapter shares the wrapped one's factors and owns nothing).
    private static void DisposeVariantAdapter(DotLLM.Core.Lora.ILoraAdapter adapter)
    {
        var inner = LoraAdapterLifetime.Unwrap(adapter);
        try { LoraAdapterLifetime.NotifyReleased(inner); }
        finally { inner.Dispose(); }
    }

    /// <summary>
    /// Releases the generator's hold on <see cref="DefaultAdapter"/> and clears it (#2143): the adapter (the wrapped adapter of a scaled one) is disposed now, or
    /// when the last request or session still running with it ends. Called when the model it belongs to is unloaded. Idempotent.
    /// </summary>
    public void ReleaseDefaultAdapter()
    {
        // Order matters: a request that finds no owning lease must already see the released flag (it refuses), and one that took a share before the swap
        // runs with the adapter its share names (never re-reading DefaultAdapter), so the dispose below can only be the last hold or a no-op.
        if (_defaultAdapter is not null) _defaultAdapterReleased = true;
        _defaultAdapter = null;
        var lease = Interlocked.Exchange(ref _defaultAdapterLease, null);
        lease?.Dispose();
    }

    /// <summary>
    /// A share of the variant's adapter for one request or session (#2143), or null when this generator has none. A generator whose variant adapter was
    /// released refuses (the variant is gone): a request is never answered from the base model in its place.
    /// </summary>
    private LoraAdapterLease? HoldDefaultAdapter()
    {
        var owner = Volatile.Read(ref _defaultAdapterLease);
        if (owner is null)
        {
            if (_defaultAdapterReleased) throw VariantReleased();
            return null;
        }
        try { return owner.Share(); }
        catch (ObjectDisposedException) { throw VariantReleased(); }
    }

    private static ObjectDisposedException VariantReleased() =>
        new(nameof(TextGenerator), "This model's LoRA adapter variant was unloaded with the model; the request was not run (it would have answered from the base model).");
    /// <summary>Tier used for the most recent request's prefix hit.</summary>
    public string? LastPrefixCacheTier { get; private set; }
    /// <summary>Milliseconds spent restoring the most recent request's prefix.</summary>
    public double LastPrefixRestoreMilliseconds { get; private set; }

    /// <summary>Generates a response, serializing model-owned state against other calls on this generator.</summary>
    public InferenceResponse Generate(string prompt, InferenceOptions? options = null,
        Action<int>? onTokenGenerated = null, ILoraAdapter? adapter = null,
        Action<ReadOnlySpan<char>>? onTextGenerated = null, CancellationToken cancellationToken = default)
    {
        _generationGate.Wait(cancellationToken);
        LastPrefixCacheTier = null; LastPrefixRestoreMilliseconds = 0;
        try
        {
            using var variantHold = HoldDefaultAdapter();   // #2143: the variant's adapter outlives an unload racing this request
            adapter ??= variantHold?.Adapter;               // run with the adapter the hold names, never a re-read of DefaultAdapter
            ThrowIfRecurrentSessionOpen();   // #1919
            return UseCloverBlockDiffusion()
                ? GenerateCloverBlock(prompt, options, onTokenGenerated, adapter, onTextGenerated, cancellationToken)
                : GenerateCore(prompt, options, onTokenGenerated, adapter, onTextGenerated, cancellationToken);
        }
        finally { _generationGate.Release(); }
    }

    /// <summary>Streams a response while exclusively owning the model's live recurrent and KV state.</summary>
    public async IAsyncEnumerable<GenerationToken> GenerateStreamingTokensAsync(string prompt, InferenceOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default, ILoraAdapter? adapter = null)
    {
        await _generationGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        LastPrefixCacheTier = null; LastPrefixRestoreMilliseconds = 0;
        try
        {
            using var variantHold = HoldDefaultAdapter();   // #2143: held until the stream ends (or is abandoned)
            adapter ??= variantHold?.Adapter;               // run with the adapter the hold names, never a re-read of DefaultAdapter
            ThrowIfRecurrentSessionOpen();   // #1919
            var stream = UseCloverBlockDiffusion()
                ? GenerateCloverBlockStreamingAsync(prompt, options, cancellationToken, adapter)   // Clover block diffusion (#1828), opt-in
                : GenerateStreamingTokensCoreAsync(prompt, options, cancellationToken, adapter);
            await foreach (var token in stream.ConfigureAwait(false))
                yield return token;
        }
        finally { _generationGate.Release(); }
    }

    private (Core.Attention.IKvCache KvCache, int CachedTokenCount, bool OwnsKvCache) ResolveTieredRecurrentPrefix(
        int[] promptIds, int promptLen, int maxTokens, string? generationPromptSuffix, out int snapshotAt)
    {
        int[]? previous = _recurrentPrefixLastPrompt;
        int needed = Math.Min(_model.Config.MaxSequenceLength, checked(promptLen + maxTokens));
        var kv = AllocateKvCache(needed);
        int cached;
        string? tier;
        double milliseconds;
        try
        {
            // This path never grows a KV: it restores into a fresh one. When the device refuses that KV's storage
            // (DeviceMemoryAdmissionException) the restore rethrows rather than missing, because a cold prefill needs the same
            // storage; the request then fails with the context error (issue #1093), not a full re-prefill into the same refusal.
            cached = _tieredSnapshots!.TryRestore(promptIds, kv, out tier, out milliseconds, ActiveTieredPartition);
        }
        catch
        {
            kv.Dispose();
            throw;
        }
        _recurrentPrefixLastPrompt = promptIds;
        LastPrefixCacheTier = tier; LastPrefixRestoreMilliseconds = milliseconds;
        if (cached == 0)
        {
            _model.ResetSequenceState();
            if (kv.CurrentLength > 0) kv.Rollback(0);
        }
        // The snapshot bets that the next prompt extends this one, so it goes one token short of the end. With a
        // generation-prompt hint (issue #1093) it goes just before the generation prompt instead, which the next turn shares
        // even when it re-renders the rest; an exact extension of the previous prompt (an agent loop) keeps the later end.
        int? suffixBoundary = RecurrentSnapshotBoundary.FromGenerationSuffix(promptIds, _tokenizer, generationPromptSuffix);
        bool extendsPrevious = previous is not null && promptLen >= previous.Length
            && promptIds.AsSpan(0, previous.Length).SequenceEqual(previous);
        int boundary = RecurrentSnapshotBoundary.Choose(
            suffixBoundary is null || extendsPrevious ? promptLen - 1 : -1, suffixBoundary, promptLen);
        snapshotAt = boundary >= RecurrentPrefixMinTokens && (cached == 0 || boundary >= cached + RecurrentPrefixMinTokens) ? boundary : -1;
        return (kv, cached, true);
    }
}


