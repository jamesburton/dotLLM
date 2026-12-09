using System.Buffers;
using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Constraints;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine.Constraints;
using DotLLM.Engine.Samplers;

namespace DotLLM.Engine;

/// <summary>
/// Implements speculative decoding with draft-verify-accept.
/// Draft model proposes K tokens autoregressively; target model verifies all K tokens
/// in a single batched forward pass.
/// </summary>
/// <remarks>
/// <para>
/// Currently supports <b>greedy</b> acceptance only (<c>greedy: true</c>). In greedy mode the
/// accepted sequence is identical to what argmax-decoding the target model would produce,
/// provided the downstream sampler is also effectively greedy (temperature 0 and no
/// repetition penalty — see the gate in <c>TextGenerator</c>).
/// </para>
/// <para>
/// Probabilistic (modified rejection sampling) acceptance is <b>not yet distributionally
/// correct</b> under the full <see cref="SamplerPipeline"/>: the probabilities <c>q</c> and
/// <c>p</c> used in acceptance must be drawn from the same post-transform distribution the
/// pipeline actually samples from (temperature / top-k / top-p / min-p / repetition penalty),
/// not raw softmax over constraint-masked logits. Tracked in Wave 8 (issue #121). The
/// constructor rejects <c>greedy: false</c> until that work lands.
/// </para>
/// <para>
/// Supports draft models with slightly different vocab sizes (up to 128 token difference,
/// matching llama.cpp's tolerance). Probability comparison uses the shared vocab range;
/// tokens beyond the draft's vocab can only be produced by the target (as corrected/bonus tokens).
/// Zero-allocation on the hot path: all buffers are caller-owned or pool-rented, no per-call arrays.
/// </para>
/// </remarks>
public sealed class SpeculativeDecoder : ISpeculativeDecoder
{
    private readonly Random _rng;
    private readonly bool _greedy;

    /// <summary>
    /// Creates a new speculative decoder.
    /// </summary>
    /// <param name="greedy">Must be <c>true</c>. Probabilistic acceptance is not yet
    /// distributionally correct under the sampler pipeline; see Wave 8 (issue #121).</param>
    /// <param name="seed">Random seed for rejection sampling. Null = non-deterministic.</param>
    /// <exception cref="NotSupportedException">Thrown when <paramref name="greedy"/> is <c>false</c>.</exception>
    public SpeculativeDecoder(bool greedy, int? seed = null)
    {
        if (!greedy)
        {
            throw new NotSupportedException(
                "Probabilistic speculative decoding is not yet distributionally correct " +
                "under the sampler pipeline (temperature / top-k / top-p / min-p / repetition penalty). " +
                "Use greedy mode. See Wave 8 (issue #121) for the planned fix.");
        }
        _greedy = greedy;
        _rng = seed.HasValue ? new Random(seed.Value) : new Random();
    }

    /// <inheritdoc/>
    public SpeculativeResult DraftAndVerify(
        IModel targetModel,
        IModel draftModel,
        IKvCache kvCacheTarget,
        IKvCache kvCacheDraft,
        SamplerPipeline pipeline,
        List<int> generatedIds,
        IDecodingConstraint? constraint,
        int position,
        int targetVocabSize,
        int draftVocabSize,
        int numCandidates,
        Span<int> outputBuffer)
        => DraftAndVerify(targetModel, draftModel, kvCacheTarget, kvCacheDraft, pipeline, generatedIds, constraint, position,
            targetVocabSize, draftVocabSize, numCandidates, outputBuffer, adapter: null);

    /// <summary>
    /// <see cref="DraftAndVerify(IModel, IModel, IKvCache, IKvCache, SamplerPipeline, List{int}, IDecodingConstraint?, int, int, int, int, Span{int})"/>
    /// with a LoRA adapter on the TARGET (#2143): the verify forward and the recurrent replay run the adapter-applied target, so accepted tokens are
    /// exactly what plain decode of that target would produce. The draft model stays the base model; a worse draft costs acceptance, never correctness.
    /// </summary>
    /// <param name="targetModel">The model that verifies the drafts.</param>
    /// <param name="draftModel">The model that proposes the drafts.</param>
    /// <param name="kvCacheTarget">KV-cache for the target.</param>
    /// <param name="kvCacheDraft">KV-cache for the draft model.</param>
    /// <param name="pipeline">Sampling pipeline.</param>
    /// <param name="generatedIds">Previously generated tokens.</param>
    /// <param name="constraint">Optional decoding constraint.</param>
    /// <param name="position">Current sequence position.</param>
    /// <param name="targetVocabSize">Target vocabulary size.</param>
    /// <param name="draftVocabSize">Draft vocabulary size.</param>
    /// <param name="numCandidates">Number of drafts (K).</param>
    /// <param name="outputBuffer">Caller-owned buffer for the accepted tokens.</param>
    /// <param name="adapter">The request's LoRA adapter for the target, or null.</param>
    /// <returns>The round's result.</returns>
    public SpeculativeResult DraftAndVerify(
        IModel targetModel,
        IModel draftModel,
        IKvCache kvCacheTarget,
        IKvCache kvCacheDraft,
        SamplerPipeline pipeline,
        List<int> generatedIds,
        IDecodingConstraint? constraint,
        int position,
        int targetVocabSize,
        int draftVocabSize,
        int numCandidates,
        Span<int> outputBuffer,
        DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        RequireAdapterVerify(targetModel, adapter);
        // Clamp K to remaining cache capacity
        int maxPos = Math.Min(kvCacheTarget.MaxLength, kvCacheDraft.MaxLength);
        int k = Math.Min(numCandidates, maxPos - position - 1);
        if (k <= 0)
            return default;

        // Shared vocab range for probability comparison
        int sharedVocab = Math.Min(targetVocabSize, draftVocabSize);

        int lastToken = generatedIds[^1];

        // Flat buffer for draft probabilities: k rows × sharedVocab columns
        int[] draftTokens = ArrayPool<int>.Shared.Rent(k);
        float[] draftProbsFlat = ArrayPool<float>.Shared.Rent(k * sharedVocab);

        // Clone constraint for draft phase
        IDecodingConstraint? draftConstraint = constraint?.Clone();

        long draftTicks = 0;

        try
        {
            // ── Draft Phase ──
            // Guard generatedIds against exceptions during draft forwards
            int originalGenCount = generatedIds.Count;
            int draftToken = lastToken;
            try
            {
                for (int i = 0; i < k; i++)
                {
                    int pos = position + i;

                    long fwdStart = Stopwatch.GetTimestamp();
                    using ITensor draftLogits = draftModel.Forward([draftToken], [pos], deviceId: -1, kvCacheDraft);
                    draftTicks += Stopwatch.GetTimestamp() - fwdStart;

                    unsafe
                    {
                        var logitSpan = new Span<float>((void*)draftLogits.DataPointer, draftVocabSize);

                        if (draftConstraint != null)
                            TokenMaskApplier.Apply(logitSpan, draftConstraint.GetAllowedTokens());

                        // Store draft probabilities in flat buffer (shared range only)
                        var probSlice = draftProbsFlat.AsSpan(i * sharedVocab, sharedVocab);
                        TensorPrimitives.SoftMax(logitSpan.Slice(0, sharedVocab), probSlice);

                        draftToken = pipeline.Sample(logitSpan, generatedIds);
                    }

                    draftTokens[i] = draftToken;
                    draftConstraint?.Advance(draftToken);

                    // Temporarily add to generatedIds for repetition penalty context
                    generatedIds.Add(draftToken);
                }
            }
            finally
            {
                // Restore generatedIds even if Forward threw mid-loop
                if (generatedIds.Count > originalGenCount)
                    generatedIds.RemoveRange(originalGenCount, generatedIds.Count - originalGenCount);
            }

            SpeculativeResult result = Verify(targetModel, kvCacheTarget, kvCacheDraft, constraint, lastToken, position,
                maxPos, targetVocabSize, sharedVocab, draftTokens.AsSpan(0, k), draftProbsFlat, draftTicks, outputBuffer, adapter);

            // The draft phase forwards each token to predict the next one, so the last draft is never forwarded. When all K
            // are accepted and a bonus token follows, that draft is part of the history: forward it now, or the next round
            // writes past a never-written row of the draft KV-cache and its drafts are garbage from then on (#2064).
            if (result.AcceptedCount == k + 1)
            {
                long catchUpStart = Stopwatch.GetTimestamp();
                using ITensor _ = draftModel.Forward([draftTokens[k - 1]], [position + k], deviceId: -1, kvCacheDraft);
                result = result with { DraftTicks = result.DraftTicks + (Stopwatch.GetTimestamp() - catchUpStart) };
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(draftTokens);
            ArrayPool<float>.Shared.Return(draftProbsFlat);
        }
    }

    // #2143: a target that does not claim adapter-carrying verify forwards would verify against the BASE model; refuse instead of running it.
    private static void RequireAdapterVerify(IModel targetModel, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        if (adapter is not null && SpeculationSupport.AdapterBlocker(targetModel) is { } blocker)
            throw new DotLLM.Core.Lora.LoraNotSupportedException($"Speculative decoding under LoRA adapter '{adapter.Name}': {blocker}. Decode without speculation.");
    }

    /// <summary>
    /// Prompt-lookup speculation (issue #1293): drafts up to <paramref name="numCandidates"/> tokens with
    /// <paramref name="drafter"/> (no draft model) and verifies them with the target exactly as
    /// the draft-model round does. A lookup miss drafts nothing and degenerates to one plain decode step.
    /// </summary>
    /// <param name="targetModel">The model that verifies the drafts.</param>
    /// <param name="kvCacheTarget">KV-cache for the target model.</param>
    /// <param name="drafter">N-gram index over prompt + generated tokens; the caller appends accepted tokens.</param>
    /// <param name="lastToken">The last generated token, not yet forwarded through the target.</param>
    /// <param name="constraint">Optional decoding constraint, advanced over the accepted tokens.</param>
    /// <param name="position">Position of <paramref name="lastToken"/>.</param>
    /// <param name="targetVocabSize">Vocabulary size of the target model.</param>
    /// <param name="numCandidates">Maximum drafts (K).</param>
    /// <param name="outputBuffer">Caller-owned buffer for the accepted tokens (at least K+1 elements).</param>
    /// <param name="adapter">The request's LoRA adapter for the target (#2143), or null.</param>
    /// <returns>Accepted count and timings; accepted tokens are in <paramref name="outputBuffer"/>.</returns>
    public SpeculativeResult LookupAndVerify(
        IModel targetModel,
        IKvCache kvCacheTarget,
        PromptLookupDrafter drafter,
        int lastToken,
        IDecodingConstraint? constraint,
        int position,
        int targetVocabSize,
        int numCandidates,
        Span<int> outputBuffer,
        DotLLM.Core.Lora.ILoraAdapter? adapter = null)
    {
        RequireAdapterVerify(targetModel, adapter);
        int maxPos = kvCacheTarget.MaxLength;
        if (maxPos - position < 1)
            return default;
        int k = Math.Clamp(numCandidates, 0, maxPos - position - 1);

        long draftStart = Stopwatch.GetTimestamp();
        Span<int> drafts = k <= 64 ? stackalloc int[k] : new int[k];
        k = drafter.Draft(drafts);
        long draftTicks = Stopwatch.GetTimestamp() - draftStart;

        // No draft model: drafts carry no probabilities, which only greedy acceptance (the only mode) needs anyway.
        return Verify(targetModel, kvCacheTarget, kvCacheDraft: null, constraint, lastToken, position, maxPos,
            targetVocabSize, targetVocabSize, drafts.Slice(0, k), draftProbs: default, draftTicks, outputBuffer, adapter);
    }

    /// <summary>
    /// One round over drafts the caller already chose (issue #2290: a constraint-forced run or a suffix-automaton continuation, from
    /// <see cref="Speculation.HybridDraftPlanner"/>), for a target with no MTP head: the same verify + accept + rollback as
    /// <see cref="LookupAndVerify"/>. With no drafts it is a plain one-token decode step.
    /// </summary>
    /// <param name="targetModel">The model that verifies the drafts.</param>
    /// <param name="kvCacheTarget">KV-cache for the target model.</param>
    /// <param name="drafts">The drafts; may be empty.</param>
    /// <param name="lastToken">The last generated token, forwarded as row 0.</param>
    /// <param name="constraint">Optional decoding constraint, advanced over the accepted tokens.</param>
    /// <param name="position">Position of <paramref name="lastToken"/>.</param>
    /// <param name="targetVocabSize">Vocabulary size of the target model.</param>
    /// <param name="outputBuffer">Caller-owned buffer for the accepted tokens (at least drafts + 1).</param>
    /// <param name="adapter">The request's LoRA adapter for the target (#2143), or null.</param>
    /// <returns>Accepted count and timings; accepted tokens are in <paramref name="outputBuffer"/>.</returns>
    public SpeculativeResult PlannedAndVerify(
        IModel targetModel,
        IKvCache kvCacheTarget,
        ReadOnlySpan<int> drafts,
        int lastToken,
        IDecodingConstraint? constraint,
        int position,
        int targetVocabSize,
        Span<int> outputBuffer,
        DotLLM.Core.Lora.ILoraAdapter? adapter = null)
    {
        RequireAdapterVerify(targetModel, adapter);
        int maxPos = kvCacheTarget.MaxLength;
        if (maxPos - position < 1)
            return default;
        int k = Math.Clamp(drafts.Length, 0, maxPos - position - 1);
        return Verify(targetModel, kvCacheTarget, kvCacheDraft: null, constraint, lastToken, position, maxPos,
            targetVocabSize, targetVocabSize, drafts.Slice(0, k), draftProbs: default, draftTicks: 0, outputBuffer, adapter);
    }

    /// <summary>
    /// Verify + accept phase shared by every draft source: one batched target forward over
    /// <c>[lastToken, drafts...]</c>, then greedy (or rejection-sampled) acceptance and cache rollback.
    /// </summary>
    /// <param name="targetModel">The model that verifies the drafts.</param>
    /// <param name="kvCacheTarget">KV-cache for the target model.</param>
    /// <param name="kvCacheDraft">The draft model's KV-cache, rolled back alongside; null when the drafts came from no model.</param>
    /// <param name="constraint">Optional decoding constraint, advanced over the accepted tokens.</param>
    /// <param name="lastToken">The last generated token, forwarded as row 0.</param>
    /// <param name="position">Position of <paramref name="lastToken"/>.</param>
    /// <param name="maxPos">Usable cache length.</param>
    /// <param name="targetVocabSize">Vocabulary size of the target model.</param>
    /// <param name="sharedVocab">Vocabulary range the drafts may come from; a draft at or beyond it is rejected.</param>
    /// <param name="drafts">The drafted tokens.</param>
    /// <param name="draftProbs">Draft probabilities (rows of <paramref name="sharedVocab"/>); read only by non-greedy acceptance.</param>
    /// <param name="draftTicks">Ticks spent drafting, reported in the result.</param>
    /// <param name="outputBuffer">Caller-owned buffer for the accepted tokens.</param>
    /// <param name="adapter">The request's LoRA adapter for the target (#2143), or null.</param>
    /// <returns>The round's result.</returns>
    private SpeculativeResult Verify(
        IModel targetModel,
        IKvCache kvCacheTarget,
        IKvCache? kvCacheDraft,
        IDecodingConstraint? constraint,
        int lastToken,
        int position,
        int maxPos,
        int targetVocabSize,
        int sharedVocab,
        ReadOnlySpan<int> drafts,
        ReadOnlySpan<float> draftProbs,
        long draftTicks,
        Span<int> outputBuffer,
        DotLLM.Core.Lora.ILoraAdapter? adapter = null)
    {
        int k = drafts.Length;
        long verifyTicks;

        // ── Verify Phase (single batched forward pass) ──
        int verifyLen = k + 1;

        // Stackalloc for small buffers (K is typically 3-10)
        Span<int> verifyTokens = verifyLen <= 16 ? stackalloc int[verifyLen] : new int[verifyLen];
        Span<int> verifyPositions = verifyLen <= 16 ? stackalloc int[verifyLen] : new int[verifyLen];

        verifyTokens[0] = lastToken;
        verifyPositions[0] = position;
        for (int i = 0; i < k; i++)
        {
            verifyTokens[i + 1] = drafts[i];
            verifyPositions[i + 1] = position + i + 1;
        }

        int actualVerifyLen = Math.Min(verifyLen, maxPos - position);
        if (actualVerifyLen < 1)
            return default;

        // Issue #2030: acceptance reads one logit row per forwarded token. Refuse a last-row-only target before the forward,
        // while its cache and recurrent state are still untouched.
        // Opt in first (#2315): a host that returns one row by default widens on request; one that cannot keeps its limit and is refused.
        if (actualVerifyLen > 1) targetModel.TrySetAllRowLogitsLimit(actualVerifyLen);
        if (targetModel.MaxAllRowLogitsLength < actualVerifyLen)
            throw OneRowTarget(targetModel, actualVerifyLen,
                $"declares MaxAllRowLogitsLength = {targetModel.MaxAllRowLogitsLength}");

        // Issue #287: the verify forward below advances the target model's recurrent (GDN)
        // trunk state — if it has one — for EVERY token in the batch, before we know which of
        // them will end up accepted. Position-indexed KV-cache tolerates this fine (rolled back
        // below); recurrent state cannot be addressed away the same way. Checkpoint it now so a
        // partial rejection can restore + replay exactly the genuinely-accepted prefix.
        // No drafts (a prompt-lookup miss) means no rejection is possible: skip the checkpoint copy.
        object? gdnCheckpoint = k > 0 && targetModel.SupportsRecurrentStateCheckpoint
            ? targetModel.CheckpointRecurrentState()
            : null;

        // The checkpoint is caller-disposed (the GPU hosts pool it, and an undisposed one holds device memory until a finalizer): release it however
        // the round ends, after RollbackCaches has restored from it. #2143: the CUDA runner found it leaking; MtpSpeculativeDecoder already disposes its own.
        try
        {
            long verifyStart = Stopwatch.GetTimestamp();
            // lastTokenLogitsOnly: false is explicit (#2315): a host honouring the hint must not prune the rows acceptance reads.
            using ITensor targetLogits = targetModel.Forward(
                verifyTokens.Slice(0, actualVerifyLen),
                verifyPositions.Slice(0, actualVerifyLen),
                deviceId: -1, kvCacheTarget, adapter, mtpState: null, lastTokenLogitsOnly: false);
            verifyTicks = Stopwatch.GetTimestamp() - verifyStart;

            // A target can return fewer rows than it declares; reading them anyway runs past the tensor (#2030).
            // Fail closed (#2315): the forward already advanced the caches (and any recurrent state), so undo it before refusing.
            if (targetLogits.Shape.ElementCount < (long)actualVerifyLen * targetVocabSize)
            {
                UndoVerifyForward(targetModel, kvCacheTarget, kvCacheDraft, position, gdnCheckpoint);
                throw OneRowTarget(targetModel, actualVerifyLen, $"returned logits of shape {targetLogits.Shape}");
            }

            // ── Accept/Reject Phase ──
            int acceptedCount = 0;

            unsafe
            {
                nint basePtr = targetLogits.DataPointer;

                for (int i = 0; i < Math.Min(k, actualVerifyLen); i++)
                {
                    int draftTok = drafts[i];
                    var targetLogitSpan = new Span<float>(
                        (void*)(basePtr + (long)i * targetVocabSize * sizeof(float)), targetVocabSize);

                    if (constraint != null)
                        TokenMaskApplier.Apply(targetLogitSpan, constraint.GetAllowedTokens());

                    // If draft token is beyond shared range, auto-reject
                    if (draftTok >= sharedVocab)
                    {
                        int corrected = _greedy
                            ? TensorPrimitives.IndexOfMax(targetLogitSpan)
                            : SampleFromLogits(targetLogitSpan);
                        outputBuffer[acceptedCount++] = corrected;
                        constraint?.Advance(corrected);
                        RollbackCaches(targetModel, kvCacheTarget, kvCacheDraft, lastToken, position, acceptedCount, k,
                            outputBuffer, gdnCheckpoint, rejected: true, adapter);
                        return new SpeculativeResult(acceptedCount, draftTicks, verifyTicks, k);
                    }

                    if (_greedy)
                    {
                        int targetArgmax = TensorPrimitives.IndexOfMax(targetLogitSpan);
                        if (draftTok == targetArgmax)
                        {
                            outputBuffer[acceptedCount++] = draftTok;
                            constraint?.Advance(draftTok);
                        }
                        else
                        {
                            outputBuffer[acceptedCount++] = targetArgmax;
                            constraint?.Advance(targetArgmax);
                            RollbackCaches(targetModel, kvCacheTarget, kvCacheDraft, lastToken, position, acceptedCount, k,
                                outputBuffer, gdnCheckpoint, rejected: true, adapter);
                            return new SpeculativeResult(acceptedCount, draftTicks, verifyTicks, k);
                        }
                    }
                    else
                    {
                        var draftProbSlice = draftProbs.Slice(i * sharedVocab, sharedVocab);
                        float[] targetProbs = ArrayPool<float>.Shared.Rent(targetVocabSize);
                        try
                        {
                            TensorPrimitives.SoftMax(targetLogitSpan, targetProbs.AsSpan(0, targetVocabSize));

                            float p = targetProbs[draftTok];
                            float q = draftProbSlice[draftTok];
                            float acceptanceProb = q > 0 ? Math.Min(1.0f, p / q) : 0f;

                            if ((float)_rng.NextDouble() < acceptanceProb)
                            {
                                outputBuffer[acceptedCount++] = draftTok;
                                constraint?.Advance(draftTok);
                            }
                            else
                            {
                                int corrected = SampleCorrected(
                                    targetProbs.AsSpan(0, targetVocabSize),
                                    draftProbSlice,
                                    targetVocabSize, sharedVocab);
                                outputBuffer[acceptedCount++] = corrected;
                                constraint?.Advance(corrected);
                                RollbackCaches(targetModel, kvCacheTarget, kvCacheDraft, lastToken, position, acceptedCount, k,
                                    outputBuffer, gdnCheckpoint, rejected: true, adapter);
                                return new SpeculativeResult(acceptedCount, draftTicks, verifyTicks, k);
                            }
                        }
                        finally
                        {
                            ArrayPool<float>.Shared.Return(targetProbs);
                        }
                    }
                }

                // All K accepted — sample bonus token from full target vocab
                if (actualVerifyLen > k)
                {
                    var bonusLogitSpan = new Span<float>(
                        (void*)(basePtr + (long)k * targetVocabSize * sizeof(float)), targetVocabSize);

                    if (constraint != null)
                        TokenMaskApplier.Apply(bonusLogitSpan, constraint.GetAllowedTokens());

                    int bonusToken = _greedy
                        ? TensorPrimitives.IndexOfMax(bonusLogitSpan)
                        : SampleFromLogits(bonusLogitSpan);

                    outputBuffer[acceptedCount++] = bonusToken;
                    // The bonus token is emitted, so the constraint must move past it: without this a fully accepted round left the constraint one
                    // token behind (#2290: a forced run is always fully accepted, which made it visible).
                    constraint?.Advance(bonusToken);
                }
            }

            // All K drafted tokens were accepted (plus, optionally, a sampled-only bonus token that
            // was never forwarded through the trunk) — the target's recurrent state already
            // reflects exactly the accepted history, so no GDN restore is needed here.
            RollbackCaches(targetModel, kvCacheTarget, kvCacheDraft, lastToken, position, acceptedCount, k,
                outputBuffer, gdnCheckpoint, rejected: false, adapter);
            return new SpeculativeResult(acceptedCount, draftTicks, verifyTicks, k);
        }
        finally
        {
            (gdnCheckpoint as IDisposable)?.Dispose();
        }
    }

    /// <summary>
    /// Restores the caches to the state before the verify forward, without replaying anything: nothing was accepted.
    /// </summary>
    private static void UndoVerifyForward(IModel targetModel, IKvCache target, IKvCache? draft, int position, object? gdnCheckpoint)
    {
        if (position <= target.CurrentLength) target.Rollback(position);
        if (draft is not null && position <= draft.CurrentLength) draft.Rollback(position);
        if (gdnCheckpoint is not null) targetModel.RestoreRecurrentState(gdnCheckpoint);
    }

    private static NotSupportedException OneRowTarget(IModel targetModel, int rows, string why)
        => new($"Speculative verification needs a logit row for each of {rows} tokens, but " +
               $"{targetModel.GetType().Name} {why}. Decode this model without speculation.");

    /// <summary>
    /// Samples from the corrected distribution: normalize(max(0, p[i] - q[i])).
    /// Handles different vocab sizes: draft probs cover sharedVocab, target probs cover full targetVocab.
    /// For tokens beyond sharedVocab, q[i] = 0 so corrected[i] = p[i] (target probability passes through).
    /// </summary>
    private int SampleCorrected(ReadOnlySpan<float> targetProbs, ReadOnlySpan<float> draftProbs,
        int targetVocabSize, int sharedVocab)
    {
        float[] corrected = ArrayPool<float>.Shared.Rent(targetVocabSize);
        try
        {
            float sum = 0;
            for (int i = 0; i < sharedVocab; i++)
            {
                corrected[i] = Math.Max(0, targetProbs[i] - draftProbs[i]);
                sum += corrected[i];
            }
            for (int i = sharedVocab; i < targetVocabSize; i++)
            {
                corrected[i] = Math.Max(0, targetProbs[i]);
                sum += corrected[i];
            }

            if (sum <= 0)
                return SampleFromProbs(targetProbs, targetVocabSize);

            float invSum = 1.0f / sum;
            double r = _rng.NextDouble();
            double cumulative = 0.0;

            for (int i = 0; i < targetVocabSize; i++)
            {
                cumulative += corrected[i] * invSum;
                if (r < cumulative)
                    return i;
            }

            return targetVocabSize - 1;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(corrected);
        }
    }

    private int SampleFromProbs(ReadOnlySpan<float> probs, int vocabSize)
    {
        double r = _rng.NextDouble();
        double cumulative = 0.0;

        for (int i = 0; i < vocabSize; i++)
        {
            cumulative += probs[i];
            if (r < cumulative)
                return i;
        }

        return vocabSize - 1;
    }

    private int SampleFromLogits(Span<float> logits)
    {
        int vocabSize = logits.Length;
        float[]? rented = null;
        Span<float> probs = vocabSize <= 4096
            ? stackalloc float[vocabSize]
            : (rented = ArrayPool<float>.Shared.Rent(vocabSize)).AsSpan(0, vocabSize);

        try
        {
            TensorPrimitives.SoftMax(logits, probs);

            double r = _rng.NextDouble();
            double cumulative = 0.0;

            for (int i = 0; i < vocabSize; i++)
            {
                cumulative += probs[i];
                if (r < cumulative)
                    return i;
            }

            return vocabSize - 1;
        }
        finally
        {
            if (rented is not null)
                ArrayPool<float>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Rolls the (position-indexed) target/draft KV-caches back to the accepted boundary, and —
    /// issue #287 — restores the target model's recurrent (GDN) trunk state from
    /// <paramref name="gdnCheckpoint"/> and replays exactly the genuinely-accepted prefix when
    /// <paramref name="rejected"/> is <see langword="true"/>. No-op for models that don't report
    /// <see cref="IModel.SupportsRecurrentStateCheckpoint"/> (<paramref name="gdnCheckpoint"/> is
    /// null for them) and for the all-accepted round (nothing to undo — the recurrent state
    /// already reflects exactly the accepted history).
    /// </summary>
    /// <remarks>
    /// Unlike <see cref="MtpSpeculativeDecoder"/> (whose "catchup" forward of <c>lastToken</c>
    /// happens BEFORE its checkpoint, so only the draft tokens need replaying), this decoder's
    /// verify batch forwards <c>lastToken</c> itself as row 0 (<c>verifyTokens[0]</c>) — the
    /// checkpoint taken immediately before that batched call therefore predates
    /// <c>lastToken</c>'s own trunk processing too. The replay below must re-forward
    /// <paramref name="lastToken"/> FIRST, then the genuinely-accepted draft-token prefix, to
    /// reconstruct the correct post-<c>lastToken</c> state.
    /// </remarks>
    /// <param name="targetModel">The target model — supplies <see cref="IKvCache"/>-independent
    /// recurrent-state checkpoint/restore when it reports <see cref="IModel.SupportsRecurrentStateCheckpoint"/>.</param>
    /// <param name="target">Target model's KV-cache.</param>
    /// <param name="draft">Draft model's KV-cache; null when the drafts came from no model (prompt lookup).</param>
    /// <param name="lastToken">
    /// The token this round's verify batch fed as row 0 (<c>generatedIds[^1]</c> at the start of
    /// this round) — always occupies <paramref name="position"/> and, per this decoder's design,
    /// was never forwarded through the trunk before this round's verify batch.
    /// </param>
    /// <param name="position">Sequence position this round started drafting from (also
    /// <paramref name="lastToken"/>'s own position).</param>
    /// <param name="acceptedCount">
    /// Tokens written to <paramref name="outputBuffer"/> this round. When <paramref name="rejected"/>
    /// is true, the LAST of these is always a corrected/bonus substitute that was never itself fed
    /// through the trunk as an input — so exactly <c>acceptedCount - 1</c> of the leading entries
    /// are the draft tokens genuinely forwarded AND accepted, which (together with
    /// <paramref name="lastToken"/>) is what gets replayed.
    /// </param>
    /// <param name="k">Number of tokens drafted this round.</param>
    /// <param name="outputBuffer">This round's accepted/corrected output tokens, in order.</param>
    /// <param name="gdnCheckpoint">
    /// Recurrent-state snapshot captured before the verify forward, or null when the target model
    /// doesn't support checkpointing.
    /// </param>
    /// <param name="rejected">True when this round ended in a rejection (vs. all K accepted).</param>
    /// <param name="adapter">The request's LoRA adapter for the target (#2143); the recurrent replay runs it.</param>
    private static void RollbackCaches(
        IModel targetModel, IKvCache target, IKvCache? draft, int lastToken, int position, int acceptedCount, int k,
        ReadOnlySpan<int> outputBuffer, object? gdnCheckpoint, bool rejected, DotLLM.Core.Lora.ILoraAdapter? adapter = null)
    {
        int acceptedEnd = position + acceptedCount;
        if (acceptedEnd <= target.CurrentLength)
            target.Rollback(acceptedEnd);

        if (draft is not null)
        {
            int draftEnd = Math.Min(acceptedEnd, draft.CurrentLength);
            if (draftEnd <= draft.CurrentLength)
                draft.Rollback(draftEnd);
        }

        if (!rejected || gdnCheckpoint is null)
            return;

        targetModel.RestoreRecurrentState(gdnCheckpoint);

        // acceptedCount - 1 genuinely-accepted draft tokens, PLUS lastToken itself (see remarks —
        // the checkpoint predates lastToken's own processing for this decoder specifically).
        int acceptedDraftCount = acceptedCount - 1;
        int replayCount = 1 + Math.Max(0, acceptedDraftCount);
        Span<int> replayTokens = replayCount <= 16 ? stackalloc int[replayCount] : new int[replayCount];
        Span<int> replayPositions = replayCount <= 16 ? stackalloc int[replayCount] : new int[replayCount];

        replayTokens[0] = lastToken;
        replayPositions[0] = position;
        for (int i = 0; i < acceptedDraftCount; i++)
        {
            replayTokens[i + 1] = outputBuffer[i];
            replayPositions[i + 1] = position + i + 1;
        }

        using ITensor _ = targetModel.Forward(replayTokens, replayPositions, deviceId: -1, target, adapter);
    }
}
