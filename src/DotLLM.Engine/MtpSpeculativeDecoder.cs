using System.Buffers;
using System.Diagnostics;
using System.Numerics.Tensors;
using DotLLM.Core.Attention;
using DotLLM.Core.Constraints;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine.Constraints;
using DotLLM.Engine.Samplers;

namespace DotLLM.Engine;

/// <summary>
/// Implements Multi-Token Prediction (MTP) self-speculative decoding (issue #253): the same
/// draft-verify-accept shape as <see cref="SpeculativeDecoder"/>, but the "draft" phase calls the
/// target model's own <see cref="IModel.ForwardMtp"/> (its lightweight extra head) instead of a
/// second model's <see cref="IModel.Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>.
/// </summary>
/// <remarks>
/// <para>
/// <b>Greedy and sampled.</b> The draft is always the head's argmax (a point mass), so exact speculative sampling is cheap: a draft <c>d</c> at a
/// verify row with prepared distribution <c>p</c> (processors, temperature, top-k/p/min-p applied by the <see cref="SamplerPipeline"/>) is accepted with
/// probability <c>p(d)</c>, and a rejected position is resampled from <c>p</c> with <c>d</c> removed and renormalised; the all-accepted bonus row is
/// sampled from its <c>p</c>. Every emitted token is then distributed exactly as the target alone would sample it (for <c>x != d</c>:
/// <c>(1 - p(d)) * p(x) / (1 - p(d)) = p(x)</c>). With a greedy pipeline this degenerates to accept-iff-argmax and the accepted sequence is identical
/// to argmax-decoding the target without MTP; <c>MtpSpeculativeDecoderTests</c> checks both token-for-token and distributionally.
/// A sampled run is NOT bit-reproducible against the same seed with MTP off (different random draws), only equal in distribution.
/// </para>
/// <para>
/// <b>One trunk forward per round, matching llama.cpp's <c>draft-mtp</c> (issue #469).</b> The
/// head is trained to predict <c>x_{p+1}</c> from the pair <c>(h_{p-1}, embed(x_p))</c>: the
/// hidden state that PREDICTED <c>x_p</c>, plus <c>x_p</c> itself. So a round needs no forward of
/// <c>lastToken</c> before drafting — its partner <c>h_{position-1}</c> is the last committed row of
/// the previous verify batch (or of the prefill), which <see cref="IMtpState.SeedFromCapturedRow"/>
/// leaves in the state. The round then drafts <c>d1..dK</c>, and verifies <c>[lastToken, d1..dK]</c>
/// in a single forward of K+1 rows: row <c>i</c> checks draft <c>i+1</c>, the first mismatch is
/// replaced by the target's own token, and row K supplies the bonus when every draft holds.
/// </para>
/// <para>
/// An earlier version paired <c>(h_p, embed(x_p))</c> — citing <c>graph_mtp</c>, which does no
/// shifting; llama.cpp's caller does. That made draft 1 re-predict a token the trunk had already
/// produced, and forced a separate single-token forward of <c>lastToken</c> every round: two trunk
/// forwards per round, which is why MTP never beat plain decode. Teacher-forced on Bonsai 2 27B,
/// the useful draft was right 50% of the time under the old convention and 74% under this one.
/// </para>
/// <para>
/// <b>The head's own KV-cache holds the whole sequence.</b> Every trunk forward that carries the
/// <see cref="IMtpState"/> also absorbs its tokens into the head, so the head attends over the full
/// history rather than only this round's drafts. Draft steps write speculative rows after the
/// committed prefix; they are rolled back before the verify forward absorbs the real ones.
/// </para>
/// <para>
/// <b>Recurrent trunks (issue #287).</b> A Gated DeltaNet/Mamba state is a sequential recurrence
/// with no positions to roll back, so the verify forward is bracketed by a recurrent-state
/// checkpoint; on a rejection the state is restored and the committed prefix replayed (without the
/// MTP state — the head already absorbed those rows). A model that reports
/// <see cref="IModel.SupportsRecurrentRowSnapshots"/> instead records its state after every verify
/// row and rolls back to row <c>accepted</c> directly, like llama.cpp's <c>n_rs_seq</c> (issue
/// #473): no checkpoint copy before the verify and no replay forward after a rejection.
/// </para>
/// </remarks>
public sealed class MtpSpeculativeDecoder : IMtpSpeculativeDecoder
{
    /// <summary>Env switch: <c>DOTLLM_SPEC_BLOCK_VERIFY=1</c> judges each sampled round's draft block jointly (<see cref="BlockVerifier"/>, #2290) instead of token by token. Off by default.</summary>
    internal const string BlockVerifyEnvVar = "DOTLLM_SPEC_BLOCK_VERIFY";

    /// <summary>
    /// Use block verification (Sun et al., arXiv 2403.10444) for sampled (non-Gumbel, T &gt; 0) rounds with no constraint and host-side verify rows;
    /// every other round keeps the token-level rule. Default off; <c>DOTLLM_SPEC_BLOCK_VERIFY=1</c> or setting this property (object initialiser) turns it on.
    /// </summary>
    internal bool BlockVerify { get; set; } = Environment.GetEnvironmentVariable(BlockVerifyEnvVar) == "1";

    /// <summary>Rounds verified by the block rule.</summary>
    internal int BlockRounds { get; private set; }

    /// <summary>Env switch that forces checkpoint + replay even on snapshot-capable models.</summary>
    internal const string DisableRowSnapshotsEnvVar = "DOTLLM_MTP_GDN_SNAPSHOTS";

    /// <summary>
    /// Use per-row recurrent snapshots when the model supports them (issue #473). Defaults to on
    /// unless <c>DOTLLM_MTP_GDN_SNAPSHOTS=0</c>; tests and the A/B harness flip it in-process.
    /// </summary>
    internal bool UseRecurrentRowSnapshots { get; set; } =
        Environment.GetEnvironmentVariable(DisableRowSnapshotsEnvVar) != "0";

    /// <summary>Cap K at <see cref="IModel.MtpMaxDraftTokens"/> (always on; the mutant tests turn it off to show that a K above a block drafter's width fails).</summary>
    internal bool ApplyDraftCap { get; set; } = true;

    /// <summary>Env switch that forces full-logits draft steps even on models with a native draft argmax.</summary>
    internal const string DisableDraftArgMaxEnvVar = "DOTLLM_MTP_DRAFT_ARGMAX";

    /// <summary>
    /// Take the draft token from <see cref="IModel.ForwardMtpArgMax(IMtpState, int, int)"/> when the draft is unconstrained
    /// and the model reports <see cref="IModel.SupportsMtpArgMax"/> (issue #486) — one int from the
    /// device instead of a full-vocabulary logits row per draft step. Defaults to on unless
    /// <c>DOTLLM_MTP_DRAFT_ARGMAX=0</c>; tests flip it in-process. A constrained draft always takes
    /// full logits, because the mask must be applied before the argmax.
    /// </summary>
    internal bool UseDraftArgMax { get; set; } =
        Environment.GetEnvironmentVariable(DisableDraftArgMaxEnvVar) != "0";

    /// <summary>Env switch: <c>DOTLLM_MTP_CONF_GATE=0</c> turns the confidence-gated draft length off (#2239 M2).</summary>
    internal const string DisableConfidenceGateEnvVar = "DOTLLM_MTP_CONF_GATE";

    /// <summary>
    /// Consult <see cref="DraftContinuation"/> after each head draft step and stop drafting early when it says the next draft is not worth its cost (#2239 M2).
    /// Only for an unconstrained greedy head draft on a model with <see cref="IModel.SupportsMtpDraftConfidence"/> (the confidence comes from the device,
    /// not a host copy of the logits row); external (SAM / constraint-forced) drafts are never gated. Defaults to on unless <c>DOTLLM_MTP_CONF_GATE=0</c>.
    /// </summary>
    internal bool UseDraftConfidenceGate { get; set; } =
        Environment.GetEnvironmentVariable(DisableConfidenceGateEnvVar) != "0";

    /// <summary>The continuation policy consulted by the confidence gate (normally the request's <see cref="MtpRoundController"/>); null = never truncate.</summary>
    public IMtpDraftContinuation? DraftContinuation { get; set; }

    /// <summary>Rounds the confidence gate cut short of the K they were given.</summary>
    public int GatedTruncations { get; private set; }

    /// <summary>Env switch: <c>DOTLLM_DEVICE_GUMBEL=0</c> keeps the verify rows' Gumbel draw on the host (logits read back) even when the model can draw on the device.</summary>
    internal const string DisableDeviceGumbelEnvVar = "DOTLLM_DEVICE_GUMBEL";

    /// <summary>
    /// Draw the verify rows' Gumbel-max samples on the device (<c>IModel.ForwardGumbelSampled</c>, #1382) instead of reading every
    /// row's logits back: only when the pipeline's prepared distribution is a pure temperature scale
    /// (<see cref="SamplerPipeline.DeviceGumbelInvTemperature"/>), there is no decoding constraint, and the model supports it. Defaults to on unless
    /// <c>DOTLLM_DEVICE_GUMBEL=0</c>; tests and the A/B harness flip it in-process. Needs <c>DOTLLM_GUMBEL_SAMPLING=1</c> to matter at all.
    /// </summary>
    internal bool UseDeviceGumbel { get; set; } =
        Environment.GetEnvironmentVariable(DisableDeviceGumbelEnvVar) != "0";

    /// <summary>Env switch: <c>DOTLLM_DEVICE_GREEDY_VERIFY=0</c> reads every greedy verify row's logits back and takes the argmax on the host.</summary>
    internal const string DisableDeviceGreedyEnvVar = "DOTLLM_DEVICE_GREEDY_VERIFY";

    /// <summary>
    /// Take a plain-greedy round's verify tokens from <see cref="IModel.ForwardGreedyArgMax(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?, bool, Span{int})"/> (#2239 V3b): the device reduces each row to its argmax
    /// (the <c>IndexOfMax</c> contract) and only K+1 ids come back instead of K+1 vocabulary rows. Only when the pipeline is greedy with no processors and
    /// there is no constraint, so the emitted tokens are the ones the host argmax would pick. Defaults to on unless <c>DOTLLM_DEVICE_GREEDY_VERIFY=0</c>.
    /// </summary>
    internal bool UseDeviceGreedyVerify { get; set; } =
        Environment.GetEnvironmentVariable(DisableDeviceGreedyEnvVar) != "0";

    /// <summary>Verify forwards whose greedy rows were reduced on the device.</summary>
    internal int DeviceGreedyRounds { get; private set; }

    /// <summary>Verify forwards whose rows were drawn on the device.</summary>
    internal int DeviceGumbelRounds { get; private set; }

    /// <summary>Draft steps whose token came from <see cref="IModel.ForwardMtpArgMax(IMtpState, int, int)"/>.</summary>
    internal int DraftArgMaxSteps { get; private set; }

    /// <summary>Rounds whose rejection was rolled back by a row snapshot instead of a replay.</summary>
    internal int ReplaysAvoided { get; private set; }

    /// <summary>Replay forwards issued after a rejection (checkpoint path).</summary>
    internal int Replays { get; private set; }

    private long _splitPre, _splitAccept, _splitPost;

    /// <summary>
    /// Diagnostic (#2239 V3b): cumulative wall ms of the round phases outside draft and verify: <c>Pre</c> = head rollback + recurrent checkpoint before the
    /// verify, <c>Accept</c> = the host accept/reject loop over the verify rows, <c>Post</c> = KV/head rollbacks, seed and the recurrent restore or replay.
    /// </summary>
    public (double PreMs, double AcceptMs, double PostMs) RoundSplitMs
    {
        get { double f = 1000.0 / Stopwatch.Frequency; return (_splitPre * f, _splitAccept * f, _splitPost * f); }
    }

    private int _traceRounds, _traceTokens;
    private long _traceDraft, _traceVerify, _traceRound;

    /// <summary><c>DOTLLM_MTP_TRACE=1</c> (#1220): every 16 rounds, the mean draft / verify / whole-round wall time and tokens per round.</summary>
    /// <summary>Diagnostics hook (#2290): every verify round's token ids, positions and the full logits rows the host returned (the history is the generated ids before the round). Rounds that reduce on the device (greedy / Gumbel fast paths) return no logits and do not call it: set <c>DOTLLM_DEVICE_GREEDY_VERIFY=0</c>. Null in production; not thread-safe.</summary>
    public delegate void VerifyRowsObserver(IReadOnlyList<int> generatedIds, ReadOnlySpan<int> verifyTokens, ReadOnlySpan<int> verifyPositions, ReadOnlySpan<float> logitsRows, int vocabSize);

    /// <summary>The observer of <see cref="VerifyRowsObserver"/>; null in production.</summary>
    public static VerifyRowsObserver? VerifyObserver { get; set; }

    private void TraceRound(long draftTicks, long verifyTicks, long roundTicks, int tokens)
    {
        _traceRounds++; _traceTokens += tokens; _traceDraft += draftTicks; _traceVerify += verifyTicks; _traceRound += roundTicks;
        if (_traceRounds % 16 != 0) return;
        double f = 1000.0 / Stopwatch.Frequency / _traceRounds;
        Console.Error.WriteLine($"[mtp] rounds={_traceRounds} tokens/round={(double)_traceTokens / _traceRounds:F2} draft_ms={_traceDraft * f:F1} " +
                                $"verify_ms={_traceVerify * f:F1} round_ms={_traceRound * f:F1}");
    }

    /// <summary>
    /// Diagnostics only (#2291 phase 3 gate measurement): called with the head's raw logits of each round's first draft step. Setting it forces the logits (host) draft path
    /// instead of the device argmax. Null (production) costs one null check per round.
    /// </summary>
    public Action<ReadOnlySpan<float>>? FirstDraftLogitsHook { get; set; }

    /// <summary>
    /// Creates a new MTP self-speculative decoder.
    /// </summary>
    /// <param name="greedy">Kept for source compatibility. The decoder follows the <see cref="SamplerPipeline"/> it is given: a greedy pipeline
    /// accepts a draft iff it is the target's argmax (output identical to plain greedy decode); a stochastic one accepts with probability
    /// <c>p(draft)</c> and resamples a rejected position from the residual, so the output is distributed exactly as plain sampling (#900).</param>
    public MtpSpeculativeDecoder(bool greedy = true)
    {
        _ = greedy;
    }

    /// <inheritdoc/>
    public SpeculativeResult DraftAndVerify(
        IModel targetModel,
        IKvCache kvCacheTarget,
        IMtpState mtpState,
        SamplerPipeline pipeline,
        List<int> generatedIds,
        IDecodingConstraint? constraint,
        int position,
        int vocabSize,
        int numCandidates,
        Span<int> outputBuffer)
        => DraftAndVerify(targetModel, kvCacheTarget, mtpState, pipeline, generatedIds, constraint, position, vocabSize, numCandidates, outputBuffer,
                          allowZeroDraft: false);

    /// <summary>
    /// The same round with an explicit switch for the calibration round (#820): with <paramref name="allowZeroDraft"/> a <paramref name="numCandidates"/>
    /// of 0 drafts nothing, verifies the last token alone and commits one token - a plain decode step that keeps the MTP state in sync, whose wall time is
    /// the request's plain-decode reference. Without it 0 candidates return an empty result, as before.
    /// </summary>
    public SpeculativeResult DraftAndVerify(
        IModel targetModel,
        IKvCache kvCacheTarget,
        IMtpState mtpState,
        SamplerPipeline pipeline,
        List<int> generatedIds,
        IDecodingConstraint? constraint,
        int position,
        int vocabSize,
        int numCandidates,
        Span<int> outputBuffer,
        bool allowZeroDraft,
        DotLLM.Core.Lora.ILoraAdapter? adapter = null,
        ReadOnlySpan<int> externalDrafts = default)
    {
        if (!targetModel.SupportsMtp)
            throw new ArgumentException(
                $"{targetModel.GetType().Name} does not support MTP (SupportsMtp=false). " +
                "Check SupportsMtp before constructing an MtpSpeculativeDecoder round.",
                nameof(targetModel));
        // #2143: a model that does not claim adapter-carrying MTP/DFlash verify forwards would verify against the BASE model, or drop the hidden rows.
        if (adapter is not null && SpeculationSupport.MtpAdapterBlocker(targetModel) is { } adapterBlocker)
            throw new DotLLM.Core.Lora.LoraNotSupportedException($"MTP/DFlash speculation under LoRA adapter '{adapter.Name}': {adapterBlocker}. Decode without MTP.");

        // The verify forward writes positions position..position+k, so k is bounded by the target
        // KV-cache (the MTP state is sized for the whole sequence by the caller).
        int maxPos = kvCacheTarget.MaxLength;
        // #2290: externalDrafts (a constraint-forced run, or a suffix-automaton continuation) replace the head's draft. They are verified exactly like
        // head drafts, in the same forward, so the head still absorbs every verify row and the round's accept/rollback is unchanged.
        // The drafter's width cap applies to them too: the verify still absorbs its rows into the MTP state, whose capture buffer (CUDA qwen4exp) or block
        // (DFlash / DSpark) is sized for that width.
        bool external = !externalDrafts.IsEmpty;
        int draftCap = ApplyDraftCap ? targetModel.MtpMaxDraftTokens : int.MaxValue;
        int k = Math.Min(Math.Min(external ? externalDrafts.Length : numCandidates, draftCap), maxPos - position - 1);   // a block drafter has no draft past its width
        if (k < 0 || (k == 0 && !(allowZeroDraft && numCandidates == 0)))
            return default;

        int lastToken = generatedIds[^1];

        long roundStart = EngineClock.GetTimestamp();
        long draftTicks = 0;
        long verifyTicks = 0;

        IDecodingConstraint? draftConstraint = external ? null : constraint?.Clone();
        int[] draftTokens = ArrayPool<int>.Shared.Rent(Math.Max(k, 1));
        object? gdnCheckpoint = null;

        try
        {
            // ── Draft: the head's pending hidden is h_{position-1}, carried from the previous
            //    round's last accepted verify row (or the prefill's last row), and the first step
            //    pairs it with lastToken at `position` — llama.cpp's (pending_h, id_last). Each
            //    later step pairs the head's own output with the token it just drafted. ──
            int originalGenCount = generatedIds.Count;
            int draftToken = lastToken;
            // Issue #486: an unconstrained greedy draft needs only the argmax, which a GPU model can
            // reduce on the device. The decoder is greedy-only, so the constraint is the only gate.
            bool draftArgMax = draftConstraint is null && UseDraftArgMax && FirstDraftLogitsHook is null && targetModel.SupportsMtpArgMax;
            IMtpDraftContinuation? gate = draftArgMax && !external && UseDraftConfidenceGate && targetModel.SupportsMtpDraftConfidence ? DraftContinuation : null;
            if (external)
                externalDrafts.Slice(0, k).CopyTo(draftTokens);
            try
            {
                for (int i = 0; i < (external ? 0 : k); i++)
                {
                    long fwdStart = EngineClock.GetTimestamp();
                    float topProb = float.NaN;
                    if (draftArgMax)
                    {
                        draftToken = gate is not null
                            ? targetModel.ForwardMtpArgMax(mtpState, draftToken, position + i, out topProb)
                            : targetModel.ForwardMtpArgMax(mtpState, draftToken, position + i);
                        draftTicks += EngineClock.GetTimestamp() - fwdStart;
                        DraftArgMaxSteps++;
                    }
                    else
                    {
                        using ITensor draftLogits = targetModel.ForwardMtp(mtpState, draftToken, position + i);
                        draftTicks += EngineClock.GetTimestamp() - fwdStart;

                        unsafe
                        {
                            var logitSpan = new Span<float>((void*)draftLogits.DataPointer, vocabSize);
                            if (i == 0) FirstDraftLogitsHook?.Invoke(logitSpan);
                            if (draftConstraint != null)
                                TokenMaskApplier.Apply(logitSpan, draftConstraint.GetAllowedTokens());
                            draftToken = TensorPrimitives.IndexOfMax((ReadOnlySpan<float>)logitSpan);
                        }
                    }

                    draftTokens[i] = draftToken;
                    draftConstraint?.Advance(draftToken);
                    generatedIds.Add(draftToken);

                    // #2239 M2: the draft just made is kept; the NEXT one is skipped when its expected extra tokens do not repay its extra round time.
                    if (gate is not null && i + 1 < k && !gate.ContinueDrafting(i, topProb, k))
                    {
                        k = i + 1;
                        GatedTruncations++;
                        break;
                    }
                }
            }
            finally
            {
                if (generatedIds.Count > originalGenCount)
                    generatedIds.RemoveRange(originalGenCount, generatedIds.Count - originalGenCount);
            }

            // The draft steps wrote speculative rows into the head's KV-cache from `position`
            // onward; the verify forward below absorbs the real ones in their place.
            long tPre = Stopwatch.GetTimestamp();   // diagnostic split: wall clock, not EngineClock (tests drive that one)
            mtpState.Rollback(position);

            // Issue #287: the verify forward advances a recurrent (GDN) trunk for every row before
            // accept/reject is known, and a sequential recurrence has no positions to roll back.
            // Either record the state after every row (#473) or checkpoint first so a partial
            // rejection can restore and replay the accepted prefix.
            // Under an adapter the fast paths (row snapshots, device argmax, device Gumbel) need the model's adapter-carrying overloads (#2291); a model that does not claim
            // them verifies through the adapter-aware forward and rolls back through the checkpoint / replay below.
            bool fastWithAdapter = adapter is null || targetModel.SupportsVerifyFastPathsWithAdapter;
            bool rowSnapshots = fastWithAdapter && UseRecurrentRowSnapshots && targetModel.SupportsRecurrentRowSnapshots;
            gdnCheckpoint = !rowSnapshots && targetModel.SupportsRecurrentStateCheckpoint
                ? targetModel.CheckpointRecurrentState()
                : null;
            if (!rowSnapshots && gdnCheckpoint is null && targetModel.RequiresPerSequenceState && targetModel.SupportsRecurrentStateCheckpoint == false)
                throw new NotSupportedException(
                    $"{targetModel.GetType().Name} has a recurrent trunk but offers neither per-row snapshots nor a state checkpoint " +
                    $"(DOTLLM_MTP_GDN_SNAPSHOTS=0?): a rejected draft would leave the recurrent state advanced past the committed text.");

            // ── Verify: ONE trunk forward over [lastToken, d1..dk] at position..position+k.
            //    Row i predicts the token after position+i, so it checks draft i+1; row k is the
            //    bonus when every draft is accepted. Passing mtpState absorbs the batch into the
            //    head (pairing each token with the previous row), exactly like the prefill. ──
            int verifyLen = k + 1;
            Span<int> verifyTokens = verifyLen <= 16 ? stackalloc int[verifyLen] : new int[verifyLen];
            Span<int> verifyPositions = verifyLen <= 16 ? stackalloc int[verifyLen] : new int[verifyLen];
            verifyTokens[0] = lastToken;
            verifyPositions[0] = position;
            for (int i = 0; i < k; i++)
            {
                verifyTokens[i + 1] = draftTokens[i];
                verifyPositions[i + 1] = position + i + 1;
            }

            // #1382: a Gumbel pipeline whose prepared distribution is just the temperature scale lets the device draw every row's sample
            // from the LM-head logits in place; only the ids come back. Row r's token index is generatedIds.Count + r (each emitted token joins
            // the history before the next row, and a row is only reached when the drafts before it held).
            Span<int> deviceSamples = stackalloc int[verifyLen <= 32 ? verifyLen : 0];   // device Gumbel draws or device greedy argmaxes
            bool deviceGumbel = fastWithAdapter && UseDeviceGumbel && constraint is null && verifyLen <= 32
                && pipeline.DeviceGumbelSpec is { } gumbelSpec
                && (gumbelSpec.Filter.IsNone || targetModel.SupportsDeviceGumbelFilter)
                && targetModel.SupportsDeviceGumbelSampling && verifyLen <= targetModel.DeviceGumbelMaxRows;

            // #2239 V3b: a plain greedy round needs only each row's argmax; a model that reduces on the device returns K+1 ids instead of K+1 vocabulary rows.
            bool deviceGreedy = fastWithAdapter && !deviceGumbel && UseDeviceGreedyVerify && constraint is null && !pipeline.IsStochastic && !pipeline.HasProcessors
                && verifyLen <= 32 && targetModel.SupportsDeviceGreedyVerify;

            long verifyStart = EngineClock.GetTimestamp();
            long verifyStartW = Stopwatch.GetTimestamp();
            _splitPre += verifyStartW - tPre;
            using ITensor? targetLogits = deviceGumbel || deviceGreedy
                ? null
                : rowSnapshots
                    ? targetModel.ForwardWithRecurrentSnapshots(
                        verifyTokens, verifyPositions, deviceId: -1, kvCacheTarget, adapter, mtpState)
                    : targetModel.Forward(
                        verifyTokens, verifyPositions, deviceId: -1, kvCacheTarget, adapter, mtpState);
            if (VerifyObserver is { } observer && targetLogits is not null)
                unsafe { observer(generatedIds, verifyTokens, verifyPositions, new ReadOnlySpan<float>((void*)targetLogits.DataPointer, targetLogits.Shape[0] * vocabSize), vocabSize); }
            if (deviceGumbel)
            {
                targetModel.ForwardGumbelSampled(verifyTokens, verifyPositions, deviceId: -1, kvCacheTarget, adapter, mtpState, rowSnapshots,
                    pipeline.GumbelSeed, generatedIds.Count, pipeline.DeviceGumbelSpec!.Value.InvTemperature, pipeline.DeviceGumbelSpec.Value.Filter, deviceSamples);
                DeviceGumbelRounds++;
            }
            else if (deviceGreedy)
            {
                targetModel.ForwardGreedyArgMax(verifyTokens, verifyPositions, deviceId: -1, kvCacheTarget, adapter, mtpState, rowSnapshots, deviceSamples);
                DeviceGreedyRounds++;
            }
            verifyTicks += EngineClock.GetTimestamp() - verifyStart;
            long verifyEnd = Stopwatch.GetTimestamp();

            int accepted = 0;       // drafts accepted
            int acceptedCount = 0;  // tokens written to outputBuffer (accepted drafts + correction/bonus)
            // Penalty processors read the generated history: every emitted token joins it for the next row (a row is only reached when the
            // drafts before it were accepted, so the history is exactly the sequence plain decoding would have had). Removed again below.
            int historyBase = generatedIds.Count;
            bool stochastic = pipeline.IsStochastic;
            unsafe
            {
                nint basePtr = targetLogits?.DataPointer ?? 0;
                try
                {
                    bool blockRound = BlockVerify && stochastic && constraint == null && !deviceGumbel && !deviceGreedy
                        && !pipeline.UsesGumbel && k > 0;
                    if (blockRound)
                    {
                        // Block verification: every row's prepared distribution (history = generated + the drafts before it), then one joint decision.
                        var rows = new double[k + 1][];
                        for (int row = 0; row <= k; row++)
                        {
                            var rowLogits = new Span<float>((void*)(basePtr + (long)row * vocabSize * sizeof(float)), vocabSize);
                            pipeline.PrepareDistribution(rowLogits, generatedIds);
                            rows[row] = new double[vocabSize];
                            BlockVerifier.SoftmaxDouble(rowLogits, rows[row]);
                            if (row < k) generatedIds.Add(draftTokens[row]);
                        }
                        int tau = BlockVerifier.Verify(rows, draftTokens.AsSpan(0, k), null, pipeline.Rng, out int correction);
                        for (int i = 0; i < tau; i++) outputBuffer[acceptedCount++] = draftTokens[i];
                        outputBuffer[acceptedCount++] = correction;
                        accepted = tau;
                        BlockRounds++;
                    }
                    else
                    for (int row = 0; row <= k; row++)
                    {
                        int emitted;
                        bool draftHeld;
                        if (deviceGumbel || deviceGreedy)
                        {
                            emitted = deviceSamples[row];
                            draftHeld = row < k && draftTokens[row] == emitted;
                            outputBuffer[acceptedCount++] = emitted;
                            generatedIds.Add(emitted);
                            if (!draftHeld) break;
                            accepted++;
                            continue;
                        }

                        var rowLogits = new Span<float>(
                            (void*)(basePtr + (long)row * vocabSize * sizeof(float)), vocabSize);
                        if (constraint != null)
                            TokenMaskApplier.Apply(rowLogits, constraint.GetAllowedTokens());

                        if (!stochastic && !pipeline.HasProcessors)
                        {
                            // Plain greedy: the target's own argmax (the path every earlier version took, bit for bit).
                            emitted = TensorPrimitives.IndexOfMax((ReadOnlySpan<float>)rowLogits);
                            draftHeld = row < k && draftTokens[row] == emitted;
                        }
                        else
                        {
                            pipeline.PrepareDistribution(rowLogits, generatedIds);
                            if (row == k)
                            {
                                emitted = pipeline.SamplePrepared(rowLogits, generatedIds.Count);   // every draft held: the bonus token
                                draftHeld = false;
                            }
                            else
                            {
                                draftHeld = pipeline.TryAcceptDraft(rowLogits, draftTokens[row], out emitted, generatedIds.Count);
                            }
                        }

                        outputBuffer[acceptedCount++] = emitted;
                        constraint?.Advance(emitted);
                        generatedIds.Add(emitted);

                        if (!draftHeld)
                            break;      // correction (or bonus): the target's own token ends the round
                        accepted++;
                    }
                }
                finally
                {
                    if (generatedIds.Count > historyBase)
                        generatedIds.RemoveRange(historyBase, generatedIds.Count - historyBase);
                }
            }

            long tPost = Stopwatch.GetTimestamp();
            _splitAccept += tPost - verifyEnd;
            // Tokens [lastToken, d1..d_accepted] at position..position+accepted are now committed.
            int committedEnd = position + accepted + 1;
            if (committedEnd <= kvCacheTarget.CurrentLength)
                kvCacheTarget.Rollback(committedEnd);
            if (committedEnd <= mtpState.CurrentLength)
                mtpState.Rollback(committedEnd);
            // The next round pairs its first token (the correction/bonus just emitted) with the
            // hidden state of the last committed position: verify row `accepted`.
            mtpState.SeedFromCapturedRow(accepted);

            if (accepted < k && rowSnapshots)
            {
                // The state after verify row `accepted` is exactly what replaying rows 0..accepted
                // would produce; the attention KV was already rolled back above.
                targetModel.RestoreRecurrentStateToRow(accepted);
                ReplaysAvoided++;
            }
            else if (accepted < k && gdnCheckpoint is not null)
            {
                Replays++;
                // The recurrent trunk advanced through rejected rows. Restore it and replay the
                // committed prefix — WITHOUT mtpState, the head already absorbed those rows.
                targetModel.RestoreRecurrentState(gdnCheckpoint);
                kvCacheTarget.Rollback(position);
                using ITensor _ = targetModel.Forward(
                    verifyTokens.Slice(0, accepted + 1), verifyPositions.Slice(0, accepted + 1),
                    deviceId: -1, kvCacheTarget, adapter, mtpState: null);
            }

            _splitPost += Stopwatch.GetTimestamp() - tPost;
            long roundTicks = EngineClock.GetTimestamp() - roundStart;
            if (MtpAdaptiveGate.TraceEnabled)
                TraceRound(draftTicks, verifyTicks, roundTicks, acceptedCount);
            return new SpeculativeResult(acceptedCount, draftTicks, verifyTicks, k, roundTicks);
        }
        finally
        {
            (gdnCheckpoint as IDisposable)?.Dispose();
            ArrayPool<int>.Shared.Return(draftTokens);
        }
    }
}
