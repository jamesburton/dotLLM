using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Constraints;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine.Constraints;
using DotLLM.Tokenizers;

namespace DotLLM.Engine;

public sealed partial class TextGenerator
{
    // A recurrent model's state lives in the model instance, so the owner is tracked per model, across generators.
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<IModel, object> s_recurrentOwners = new();

    /// <summary>
    /// Opens a resumable single-sequence <see cref="GenerationSession"/> (issue #1919): prefill once, generate until a boundary,
    /// append observation tokens, roll back, all without re-prefilling the committed prefix.
    /// </summary>
    /// <param name="options">Sampling options (temperature, seed, penalties) and the per-segment <see cref="InferenceOptions.MaxTokens"/>.
    /// <see cref="InferenceOptions.ResponseFormat"/> (when not Text) builds the session's initial constraint exactly as <c>Generate</c> does
    /// (JSON object, schema, regex, grammar); <see cref="GenerationSession.SetConstraint"/> replaces it later.
    /// <see cref="InferenceOptions.RepeatGuardLimit"/> follows the plain generator
    /// (the limit-th identical sampled token in a row ends the segment, token kept, <see cref="FinishReason.Length"/>); the run survives pauses and
    /// rollback restores it, but an observation append or prefill ends it (intended: those tokens are supplied, not sampled).</param>
    /// <param name="provenanceTag">Identity of the weights, tokenizer, precision, modifiers and knowledge the session's cached state belongs to.</param>
    /// <param name="currentProvenance">Live view of the provenance the orchestrator is running under (adapters, LoRA, knowledge snapshot).
    /// Every session operation compares it with <paramref name="provenanceTag"/> and throws <see cref="InvalidOperationException"/> naming the
    /// differing fields, so cached KV / recurrent state is never reused under a changed identity. Null = no automatic check.</param>
    /// <param name="maxContextTokens">KV capacity in tokens. 0 (default) = start at <see cref="DefaultInitialContextTokens"/> (capped at the model maximum) and
    /// grow on demand with <c>IKvCache.TryGrowTo</c> up to the model's maximum sequence length; a positive value is a fixed capacity allocated now (use it
    /// for a cache that cannot grow). Must not exceed the model's maximum sequence length.</param>
    /// <param name="checkpointBudgetBytes">Bytes of recurrent-state checkpoints a recurrent session may hold for rollback (plus the logits copies); 0 =
    /// <see cref="GenerationSession.DefaultCheckpointBudgetBytes"/> (1 GiB). <b>On a GPU these are device memory (VRAM)</b>, not host RAM.</param>
    /// <remarks>
    /// A recurrent (GDN) model keeps its state in the model instance, so only one session may be live per such model and
    /// <c>Generate*</c> on this generator throws while it is open. Dispose the session to release the KV-cache and detach.
    /// </remarks>
    /// <param name="adapter">Optional runtime LoRA adapter every forward of the session applies (#2143), admitted against the model before anything is allocated. A model served as
    /// "base + adapter" (#2111) applies its own adapter to a session that names none. The adapter is fixed for the session's lifetime. The caller keeps it alive
    /// until the session is disposed; an adapter from an <see cref="DotLLM.Core.Lora.ILoraAdapterRegistry"/> must be passed as a lease instead (the other overload).
    /// <paramref name="provenanceTag"/> must cover it: its <see cref="CacheProvenanceTag.LoraDigest"/> must be the adapter's content digest
    /// (<see cref="CacheProvenanceTag.WithLora"/>), or empty when the session applies none.</param>
    /// <param name="promptLookup">Prompt-lookup (n-gram) speculation for <see cref="GenerationSession.GenerateUntilBoundaryAsync"/> (#2317). Null (default) inherits the generator's
    /// configured <c>promptLookup</c>, used only where the session can run it and otherwise ignored (decoding plain); an explicit value the session cannot honour throws
    /// <see cref="NotSupportedException"/> instead. Lookup is greedy-only: <see cref="InferenceOptions.Temperature"/> above 0 (or any stateful sampler feature: penalties, DRY, logit bias, custom processors, thinking budget) decodes
    /// single-token, explicit or not. Never supported (explicit throws): a model with per-sequence recurrent state, a target that returns only the last logit row, a
    /// <see cref="SpeculationSupport.RequestBlocker"/> case. Output is the plain greedy session's token for token, up to batch-versus-single forward numerics: a multi-row verify forward and a one-token decode can differ in the last ULPs, so a near-tie can flip a token (see #2085).</param>
    /// <exception cref="ArgumentException">The tag's <see cref="CacheProvenanceTag.LoraDigest"/> is not the digest of the adapter the session applies.</exception>
    /// <exception cref="NotSupportedException">An explicit <paramref name="promptLookup"/> the session cannot run (see above).</exception>
    public GenerationSession CreateSession(InferenceOptions options, CacheProvenanceTag provenanceTag,
        Func<CacheProvenanceTag>? currentProvenance = null, int maxContextTokens = 0, long checkpointBudgetBytes = 0,
        DotLLM.Core.Lora.ILoraAdapter? adapter = null, PromptLookupOptions? promptLookup = null)
        => CreateSessionCore(options, provenanceTag, currentProvenance, maxContextTokens, checkpointBudgetBytes, adapter, adapterLease: null, promptLookup);

    /// <summary>
    /// <see cref="CreateSession(InferenceOptions, CacheProvenanceTag, Func{CacheProvenanceTag}?, int, long, DotLLM.Core.Lora.ILoraAdapter?, PromptLookupOptions?)"/> under a registry adapter
    /// held by <paramref name="adapterLease"/> (#2143). On success the session owns the lease and releases it when it is disposed (after its last forward), so an
    /// unload during the session defers the adapter's disposal until then; when this throws, the caller still owns the lease.
    /// </summary>
    /// <param name="options">See the other overload.</param>
    /// <param name="provenanceTag">See the other overload; must cover the leased adapter.</param>
    /// <param name="adapterLease">The lease on the adapter every forward of the session applies.</param>
    /// <param name="currentProvenance">See the other overload.</param>
    /// <param name="maxContextTokens">See the other overload.</param>
    /// <param name="checkpointBudgetBytes">See the other overload.</param>
    /// <param name="promptLookup">See the other overload.</param>
    public GenerationSession CreateSession(InferenceOptions options, CacheProvenanceTag provenanceTag, DotLLM.Core.Lora.LoraAdapterLease adapterLease,
        Func<CacheProvenanceTag>? currentProvenance = null, int maxContextTokens = 0, long checkpointBudgetBytes = 0, PromptLookupOptions? promptLookup = null)
    {
        ArgumentNullException.ThrowIfNull(adapterLease);
        if (adapterLease.IsReleased) throw new ObjectDisposedException(nameof(DotLLM.Core.Lora.LoraAdapterLease), "The adapter lease was already released.");
        return CreateSessionCore(options, provenanceTag, currentProvenance, maxContextTokens, checkpointBudgetBytes, adapterLease.Adapter, adapterLease, promptLookup);
    }

    private GenerationSession CreateSessionCore(InferenceOptions options, CacheProvenanceTag provenanceTag,
        Func<CacheProvenanceTag>? currentProvenance, int maxContextTokens, long checkpointBudgetBytes,
        DotLLM.Core.Lora.ILoraAdapter? adapter, DotLLM.Core.Lora.LoraAdapterLease? adapterLease, PromptLookupOptions? promptLookup)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(provenanceTag);
        // #2143: a session of a "base + adapter" variant holds a share of the variant's adapter for its lifetime (it owns it once created).
        var variantHold = adapterLease is null && (adapter is null || ReferenceEquals(adapter, DefaultAdapter)) ? HoldDefaultAdapter() : null;
        try
        {
            if (variantHold is not null) { adapter = variantHold.Adapter; adapterLease = variantHold; }
            return CreateSessionChecked(options, provenanceTag, currentProvenance, maxContextTokens, checkpointBudgetBytes, adapter, adapterLease, promptLookup);
        }
        catch
        {
            variantHold?.Dispose();   // not created: the caller's own lease stays with the caller, the variant hold is ours to release
            throw;
        }
    }

    private GenerationSession CreateSessionChecked(InferenceOptions options, CacheProvenanceTag provenanceTag,
        Func<CacheProvenanceTag>? currentProvenance, int maxContextTokens, long checkpointBudgetBytes,
        DotLLM.Core.Lora.ILoraAdapter? adapter, DotLLM.Core.Lora.LoraAdapterLease? adapterLease, PromptLookupOptions? promptLookup)
    {
        promptLookup?.Validate();
        adapter = EffectiveAdapter(adapter);   // a "base + adapter" variant (#2111) applies its adapter to its sessions too
        DotLLM.Core.Lora.LoraAdmission.EnsureSupported(_model, adapter);   // refuse before any state is allocated, never run the base model and drop the adapter
        // #2143: the tag is the identity the session's state is built under, so it must name the adapter that state is conditioned on (the effective one: a
        // variant's default counts), never the base model's identity for adapter-conditioned state or the reverse.
        string expectedLora = adapter is null ? "" : DotLLM.Core.Identity.ModifierSetDigest.OfLora(adapter);
        if (!string.Equals(provenanceTag.LoraDigest, expectedLora, StringComparison.Ordinal))
            throw new ArgumentException(adapter is null
                    ? "The provenance tag names a LoRA adapter (LoraDigest), but the session applies none."
                    : $"The provenance tag does not cover the session's LoRA adapter '{adapter.Name}': its LoraDigest must be the adapter's content digest (CacheProvenanceTag.WithLora).",
                nameof(provenanceTag));
        ArgumentOutOfRangeException.ThrowIfNegative(maxContextTokens);
        ArgumentOutOfRangeException.ThrowIfNegative(checkpointBudgetBytes);
        int modelMax = _model.Config.MaxSequenceLength;
        if (maxContextTokens > modelMax)
            throw new ArgumentOutOfRangeException(nameof(maxContextTokens), maxContextTokens, $"Exceeds the model's maximum sequence length of {modelMax}.");
        ThrowIfOptionsUnsupported(options);
        // Hold the generation gate across check + owner registration + state reset so a concurrent Generate cannot slip in between (#1931 review M-1).
        if (!_generationGate.Wait(0))
            throw new InvalidOperationException("A Generate call is running on this generator; open the session when it has finished.");
        try
        {
            return CreateSessionLocked(options, provenanceTag, currentProvenance, maxContextTokens, modelMax, checkpointBudgetBytes, adapter, adapterLease, promptLookup);
        }
        finally { _generationGate.Release(); }
    }

    /// <summary>
    /// The prompt-lookup options a new session runs (#2317), or null for plain single-token decoding. Greedy gate: like every speculative path a session verifies
    /// by argmax, so anything but an effectively greedy sampler decodes plain. An explicit request the session cannot honour throws; the inherited generator default
    /// quietly degrades (the host did not ask for it per session).
    /// </summary>
    private PromptLookupOptions? ResolveSessionLookup(InferenceOptions options, PromptLookupOptions? explicitLookup, IKvCache kv, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        PromptLookupOptions? lookup = explicitLookup ?? _promptLookup;
        bool greedy = IsSessionGreedy(options);
        if (lookup is null || (!greedy && explicitLookup is null)) return null;   // an explicit request is checked even when it will decode plain: fail closed regardless of the sampler
        string? blocker = _model.RequiresPerSequenceState
            ? $"{_model.GetType().Name} keeps per-sequence recurrent state, and a session cannot undo a rejected draft row by row on it"
            : SpeculationSupport.RequestBlocker(_model, kv, adapter is not null);
        if (blocker is null)
        {
            _model.TrySetAllRowLogitsLimit(lookup.DraftTokens + 1);
            if (_model.MaxAllRowLogitsLength < 2)
                blocker = $"{_model.GetType().Name} returns only the last row of logits, so drafts cannot be verified";
        }
        if (blocker is null) return greedy ? lookup : null;
        if (explicitLookup is not null)
            throw new NotSupportedException($"Prompt lookup on a session: {blocker}. Open the session without promptLookup to decode without speculation.");
        if (_reportedSpeculationBlockers.TryAdd($"session prompt lookup: {blocker}", true))
            Console.Error.WriteLine($"[spec] session prompt lookup ignored: {blocker}; decoding without speculation.");
        return null;
    }

    /// <summary>
    /// True when a session samples by a pure argmax over per-position logits with no sampler state, so a verified draft is exactly the token plain decoding would pick (#2317).
    /// Unlike <see cref="IsEffectivelyGreedy"/>, IgnoreEos / MinTokens are fine here: the session verifies every row through its own <see cref="DotLLM.Engine.Samplers.SamplerPipeline"/>
    /// (stateless EOS suppression sees the same history prefix plain decoding would). Anything stateful or order-dependent (thinking budget, custom processors, penalties,
    /// DRY, logit bias, explicit sampler steps) decodes single-token.
    /// </summary>
    private static bool IsSessionGreedy(InferenceOptions o)
        => o.Temperature <= 0f && o.SamplerSteps is null && o.LogitProcessors is null && o.ThinkingBudget is null
           && o.RepetitionPenalty == 1.0f && o.FrequencyPenalty == 0f && o.PresencePenalty == 0f && o.DryMultiplier <= 0f
           && o.LogitBias is not { Count: > 0 };

    /// <summary>KV capacity a default session starts with (and grows from).</summary>
    public const int DefaultInitialContextTokens = 4096;

    /// <summary>
    /// Test hook (issue #1919): when positive, a default session (<c>maxContextTokens</c> 0) starts at this many tokens instead of
    /// <see cref="DefaultInitialContextTokens"/> and still grows to the model maximum. Lets a test with a small context window reach the
    /// growth path that a real model reaches at 4096.
    /// </summary>
    internal int InitialContextTokensForTest { get; set; }

    /// <summary>
    /// Fields of <see cref="InferenceOptions"/> a session cannot honour are refused rather than silently ignored (see docs/GENERATION_SESSION.md for the table).
    /// </summary>
    private static void ThrowIfOptionsUnsupported(InferenceOptions options)
    {
        if (options.StopConditions is not null)
            throw new NotSupportedException("options.StopConditions is not supported on a session; pass the stop condition to GenerateUntilBoundaryAsync per segment.");
        if (options.Logprobs || options.TopLogprobs > 0)
            throw new NotSupportedException("options.Logprobs / TopLogprobs are not supported on a session; read the raw logits with CopyNextLogits.");
    }

    private GenerationSession CreateSessionLocked(InferenceOptions options, CacheProvenanceTag provenanceTag,
        Func<CacheProvenanceTag>? currentProvenance, int maxContextTokens, int modelMax, long checkpointBudgetBytes, DotLLM.Core.Lora.ILoraAdapter? adapter,
        DotLLM.Core.Lora.LoraAdapterLease? adapterLease, PromptLookupOptions? explicitLookup)
    {
        bool recurrent = _model.RequiresPerSequenceState;
        if (recurrent && !s_recurrentOwners.TryAdd(_model, this))
            throw new InvalidOperationException(
                "A GenerationSession is already open on this recurrent model; its state is model-owned, so only one session may be live.");

        IKvCache? kv = null;
        try
        {
            int size = maxContextTokens > 0 ? maxContextTokens : Math.Min(InitialContextTokensForTest > 0 ? InitialContextTokensForTest : DefaultInitialContextTokens, modelMax);
            int ceiling = maxContextTokens > 0 ? maxContextTokens : modelMax;
            kv = AllocateKvCache(size);
            PromptLookupOptions? lookup = ResolveSessionLookup(options, explicitLookup, kv, adapter);
            if (recurrent) _model.ResetSequenceState();   // a previous request left model-owned state behind
            IDecodingConstraint? initial = CreateResponseConstraint(options.ResponseFormat);
            return new GenerationSession(this, options, provenanceTag, currentProvenance, kv, ceiling,
                checkpointBudgetBytes > 0 ? checkpointBudgetBytes : GenerationSession.DefaultCheckpointBudgetBytes, initial, adapter, adapterLease, lookup);
        }
        catch
        {
            kv?.Dispose();
            if (recurrent) s_recurrentOwners.Remove(_model);
            throw;
        }
    }

    internal IModel SessionModel => _model;
    internal ITokenizer SessionTokenizer => _tokenizer;

    internal ITensor SessionForwardPrefill(int[] tokens, int start, int length, IKvCache kv, CancellationToken cancellationToken, DotLLM.Core.Lora.ILoraAdapter? adapter = null)
    {
        _requestImages = null;   // sessions carry no images (#2035)
        return ForwardPrefill(tokens, start, length, kv, adapter: adapter, cancellationToken: cancellationToken);
    }

    internal void ReleaseSession()
    {
        if (_model.RequiresPerSequenceState) s_recurrentOwners.Remove(_model);
    }

    private void ThrowIfRecurrentSessionOpen()
    {
        if (_model.RequiresPerSequenceState && s_recurrentOwners.TryGetValue(_model, out _))
            throw new InvalidOperationException(
                "A GenerationSession is open on this recurrent model and owns its state; dispose it before calling Generate on this generator.");
    }
}
