using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;

namespace DotLLM.Core.Models;

/// <summary>
/// A loaded, ready-to-run transformer model.
/// </summary>
public interface IModel : IDisposable
{
    /// <summary>Model configuration.</summary>
    ModelConfig Config { get; }

    /// <summary>Total bytes allocated for inference compute scratch buffers.</summary>
    long ComputeMemoryBytes { get; }

    /// <summary>
    /// The size the adaptive MTP gate (<c>MtpAdaptiveGate</c>) uses as its prior for which arm to try first: from
    /// <c>MtpAdaptiveGate.MtpPriorMinModelBytes</c> up, MTP is tried before plain decode. Defaults to <see cref="ComputeMemoryBytes"/>,
    /// which is right for backends that hold their weights in that figure and wrong for a CPU model whose weights are memory-mapped
    /// and so absent from it (a 100 GiB-class model must not look tiny). A prior only: measured speed replaces it after one sample per arm.
    /// </summary>
    long MtpGatePriorBytes => ComputeMemoryBytes;

    /// <summary>
    /// The MTP draft depth K this model runs best at, or 0 for "no preference". <c>TextGenerator</c> uses it instead of its library default
    /// (<c>DefaultSpeculativeCandidates</c> = 3) when the caller did not pick a different K. The CPU qwen4exp returns 4 (verify rows cost ~11 ms each
    /// against a ~4 ms draft step, #900); the Vulkan one returns 2: with the small-row verify kernels a 3-row verify is ~31 ms and a 5-row ~38 ms, and draft
    /// positions 3-4 accept only 0.3 / 0.15, so fixed K=2 ran at 1.30x plain and K=4 at 0.99x (#2239).
    /// </summary>
    int MtpPreferredDraftTokens => 0;

    /// <summary>
    /// The most drafts per round this model's drafter can produce (<see cref="int.MaxValue"/> = no limit). A block drafter (DFlash, DSpark) builds its whole block
    /// in one pass for a fixed width (<c>DOTLLM_DFLASH_DRAFT</c> / <c>DOTLLM_DSPARK_DRAFT</c>, at most its block size minus one), so a caller K above it has no
    /// draft to serve: <c>TextGenerator</c> and <c>MtpSpeculativeDecoder</c> cap K here (and say so once) instead of failing mid-request.
    /// </summary>
    int MtpMaxDraftTokens => int.MaxValue;

    /// <summary>
    /// Total bytes of committed memory holding repacked (layout-transformed) copies of the model
    /// weights, or 0 when the backend does not repack. This is memory in addition to the
    /// memory-mapped weight file, not a subset of it.
    /// </summary>
    long RepackedWeightBytes => 0;

    /// <summary>
    /// Runs a forward pass through the model.
    /// </summary>
    /// <param name="tokenIds">Input token IDs for this batch.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <returns>Logits tensor of shape [batch, vocab_size].</returns>
    ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId);

    /// <summary>
    /// Runs a forward pass with optional KV-cache for efficient autoregressive decoding.
    /// </summary>
    /// <param name="tokenIds">Input token IDs for this step.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="kvCache">Optional KV-cache. When null, behaves identically to the uncached forward pass.</param>
    /// <returns>Logits tensor of shape [1, vocab_size] for the last token.</returns>
    ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache);

    /// <summary>
    /// Runs a forward pass with optional KV-cache, with an explicit hint about whether the caller
    /// only needs the last input position's logits.
    /// </summary>
    /// <remarks>
    /// <para>Some callers (e.g. <c>BenchRunner</c>'s untimed prefill / <c>--depth</c> context
    /// extension) submit many tokens in one call purely to advance the KV-cache/hidden state, and
    /// only ever read the LAST position's logits (via argmax) — never the intermediate positions'.
    /// Others (e.g. speculative-decoding verification, which submits the last-accepted token plus
    /// K draft tokens in one call and inspects EVERY position's logits to accept/reject each draft)
    /// genuinely need every position. The model cannot tell these two cases apart from
    /// <paramref name="tokenIds"/>/<paramref name="kvCache"/> alone, so callers that only want the
    /// last row must say so explicitly via <paramref name="lastTokenLogitsOnly"/>.</para>
    /// <para>The default implementation ignores the hint and forwards to
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>, so every
    /// existing implementor keeps its current behavior unless it explicitly overrides this
    /// overload to act on the hint (currently the CUDA <c>Qwen3HybridDense</c> / <c>Qwen3MoeHybrid</c>
    /// models, whose LM-head Logits scratch buffer scales with <c>seqLen × vocab_size</c> and can be
    /// large enough at high <c>seqLen</c> to matter for VRAM headroom — see issue #185).</para>
    /// </remarks>
    /// <param name="tokenIds">Input token IDs for this step.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="kvCache">Optional KV-cache. When null, behaves identically to the uncached forward pass.</param>
    /// <param name="lastTokenLogitsOnly">
    /// When true AND <paramref name="tokenIds"/> has more than one token, implementations MAY
    /// return logits for only the last position (shape [1, vocab_size]) instead of every position.
    /// Ignored (always full per-position logits) when false — the safe default for any caller that
    /// hasn't been audited to only ever read the last row. Has no effect when
    /// <paramref name="tokenIds"/>.Length is already 1.
    /// </param>
    /// <returns>
    /// Logits tensor of shape [1, vocab_size] when <paramref name="lastTokenLogitsOnly"/> is honored,
    /// otherwise [seq, vocab_size] for all input positions (same as the non-hinted overload).
    /// </returns>
    ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                    IKvCache? kvCache, bool lastTokenLogitsOnly)
        => Forward(tokenIds, positions, deviceId, kvCache);

    /// <summary>
    /// Runs a forward pass with optional KV-cache and an optional LoRA adapter.
    /// When <paramref name="adapter"/> is non-null and supplies <c>(layer, proj)</c>
    /// factor pairs that match the current model's projection sites, the runtime
    /// adds the LoRA delta <c>alpha × (x · B) · A</c> to each adapted projection.
    /// </summary>
    /// <param name="tokenIds">Input token IDs for this step.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="kvCache">Optional KV-cache. When null, behaves identically to the uncached forward pass.</param>
    /// <param name="adapter">
    /// Optional LoRA adapter. When null, behaves byte-equivalently to the
    /// adapter-less <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>
    /// overload (the default implementation forwards to it when null, and throws
    /// <see cref="NotSupportedException"/> when non-null: a model never silently drops an adapter).
    /// </param>
    /// <returns>Logits tensor of shape [seq, vocab_size] for all input positions.</returns>
    ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                    IKvCache? kvCache, ILoraAdapter? adapter)
        => adapter is null
            ? Forward(tokenIds, positions, deviceId, kvCache)
            : throw new LoraNotSupportedException(GetType());

    /// <summary>
    /// True when this model instance applies a runtime LoRA adapter passed to the adapter-aware
    /// <c>Forward</c> (#2108). The default is <see langword="false"/>, matching the default
    /// <c>Forward</c>, which throws <see cref="LoraNotSupportedException"/> on a non-null adapter: no
    /// model silently ignores an adapter. A model that overrides the adapter-aware <c>Forward</c> to
    /// apply the adapter also overrides this to <see langword="true"/>; engine, server and CLI use it
    /// to refuse an adapter request up front (HTTP 400 <c>lora_not_supported</c>) instead of failing
    /// mid-prefill.
    /// </summary>
    bool SupportsRuntimeLora => false;

    /// <summary>
    /// Adapter-level admission, called by <see cref="LoraAdmission.EnsureSupported"/> after <see cref="SupportsRuntimeLora"/> and before any prefill: a model that
    /// applies adapters only at some sites (or only some shapes) throws <see cref="LoraNotSupportedException"/> here for an adapter it cannot apply WHOLE, instead of
    /// skipping the unsupported entries or failing mid-generation. The default accepts every adapter. Implementations cache the result per adapter instance.
    /// </summary>
    /// <param name="adapter">The adapter requested for a forward.</param>
    void RequireAdapterAcceptable(ILoraAdapter adapter) => LoraDora.RequireSupported(this, adapter);

    /// <summary>
    /// True when this model applies DoRA adapters (<see cref="ILoraAdapter.HasDora"/>: a per-output magnitude scale on top of the LoRA delta, #2171).
    /// The default is <see langword="false"/>: a DoRA adapter is refused by name rather than run as plain LoRA. Only the dense CPU <c>TransformerModel</c> declares it today.
    /// </summary>
    bool SupportsDoraLora => false;

    /// <summary>
    /// The scheduler's question at <c>Submit</c> (#2143): can this model's BATCHED forward (<see cref="ForwardBatch"/>) carry <paramref name="adapter"/>? A model whose batched
    /// path is narrower than its single-request path (a batch that refuses an adapter the single forward applies) throws <see cref="LoraNotSupportedException"/> here, so the
    /// request is refused up front instead of being admitted and then throwing inside a batch it shares with other requests. The default is the single-request answer.
    /// </summary>
    /// <param name="adapter">The adapter requested for a scheduled sequence.</param>
    void RequireBatchedAdapterAcceptable(ILoraAdapter adapter) => RequireAdapterAcceptable(adapter);

    /// <summary>
    /// Frees device state this model staged for LoRA adapters the registry has released since (#2143, <see cref="LoraAdapterLifetime"/>). A model also does
    /// this at its next forward; the server calls it under the model's gate when an adapter goes, so an idle model does not keep a deleted adapter's memory.
    /// Call it only where a forward could run (the model's own thread or gate), never concurrently with one. The default does nothing (nothing staged).
    /// </summary>
    void DrainReleasedLoraAdapters() { }

    /// <summary>
    /// Runs a forward pass with an explicit attention-mask mode (causal / bidirectional / hybrid).
    /// </summary>
    /// <remarks>
    /// <para>The default implementation forwards to
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, ILoraAdapter?)"/>
    /// when <paramref name="maskSpec"/> is the causal default, so EVERY existing implementor keeps the
    /// byte-identical autoregressive behaviour with no code change. Implementations that do not support
    /// non-causal masking throw <see cref="NotSupportedException"/> for the non-causal modes via this
    /// default — only backends that implement bidirectional / hybrid attention (currently the CPU
    /// <c>TransformerModel</c>) override this method.</para>
    /// </remarks>
    /// <param name="tokenIds">Input token IDs for this step.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="kvCache">Optional KV-cache. When null, behaves identically to the uncached forward pass.</param>
    /// <param name="adapter">Optional LoRA adapter. When null, behaves like the adapter-less overload.</param>
    /// <param name="maskSpec">Attention-mask mode. Defaults to <see cref="AttentionMaskSpec.Causal"/>.</param>
    /// <returns>Logits tensor of shape [seq, vocab_size] for all input positions.</returns>
    ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                    IKvCache? kvCache, ILoraAdapter? adapter, AttentionMaskSpec maskSpec)
    {
        if (!maskSpec.IsCausal)
            throw new NotSupportedException(
                $"{GetType().Name} does not support non-causal attention (mask mode {maskSpec.Mode}). " +
                "Only the CPU TransformerModel currently implements bidirectional / hybrid attention.");
        return Forward(tokenIds, positions, deviceId, kvCache, adapter);
    }

    /// <summary>
    /// Supplies the DiffusionGemma self-conditioning (SC) state consumed by the NEXT
    /// <c>Forward</c> over a <see cref="AttentionMaskSpec.Hybrid(int)"/> canvas: the
    /// PREVIOUS denoise step's canvas-region logits (post-softcap) plus the SC gate.
    /// </summary>
    /// <remarks>
    /// <para>On a diffusion-gemma model with <c>scUse &gt; 0</c> and a non-empty
    /// <paramref name="prevCanvasLogits"/>, the next forward replaces the canvas region's
    /// plain <c>rms_noscale(scaled_embed)</c> with <c>rms_noscale(scaled_embed + sc_sig)</c>,
    /// where <c>sc_sig</c> is a gated GeGLU MLP over a soft token-embedding of the previous
    /// logits (the trained self-conditioning denoiser feedback). On step 0 of a canvas the
    /// generator passes <c>scUse = 0</c> (and may pass an empty span), reproducing the
    /// zero-SC first-step behaviour byte-for-byte.</para>
    /// <para>The default implementation is a no-op — only the CPU <c>TransformerModel</c>
    /// implements diffusion self-conditioning. Single-threaded per generation (the model's
    /// forward state is instance-scoped), matching the existing mask/adapter state contract.</para>
    /// </remarks>
    /// <param name="prevCanvasLogits">Previous step's canvas-region logits, row-major
    /// <c>[canvasLen, vocabSize]</c> (post-softcap). Empty when <paramref name="scUse"/> is 0.</param>
    /// <param name="canvasLen">Number of canvas rows in <paramref name="prevCanvasLogits"/>.</param>
    /// <param name="scUse">Self-conditioning gate: 0 on the first denoise step (zero-SC), 1 thereafter.</param>
    void SetDiffusionSelfCond(ReadOnlySpan<float> prevCanvasLogits, int canvasLen, float scUse) { }

    /// <summary>
    /// True when this model implements the DiffusionGemma prompt-KV (PKV) prefill/decode
    /// cache — the throughput optimisation that captures the prompt's per-layer K/V once
    /// (<c>DiffusionPrefillPromptKv</c>) and reuses them on every denoise step
    /// (<c>DiffusionDecodeWithPromptKv</c>) instead of recomputing the prompt prefix.
    /// Default false: callers fall back to the cacheless unified <c>[prompt | canvas]</c> forward.
    /// </summary>
    bool SupportsDiffusionPromptKv => false;

    /// <summary>
    /// PKV <b>prefill</b>: runs a prompt-only causal forward (over the <paramref name="promptTokens"/>)
    /// and captures each transformer layer's post-norm/post-rope prompt <c>K</c> and weight-less-normed
    /// prompt <c>V</c> into <paramref name="store"/> for reuse by <c>DiffusionDecodeWithPromptKv</c>.
    /// </summary>
    /// <remarks>
    /// <para>The captured K/V are byte-equivalent to the prompt rows the cacheless unified forward would
    /// compute (the prompt embedding is fixed across denoise steps, and K/V projections do not depend on
    /// the attention mask). On V-less global layers <c>V</c> is the raw <c>K</c> projection, exactly as
    /// the unified path. The default implementation throws — only models reporting
    /// <see cref="SupportsDiffusionPromptKv"/> implement it.</para>
    /// </remarks>
    /// <param name="promptTokens">Prompt token ids (the causal prefix to cache).</param>
    /// <param name="positions">Position indices for the prompt tokens (typically <c>0..P-1</c>).</param>
    /// <param name="store">Destination prompt-KV store; resized and filled for the current prompt.</param>
    void DiffusionPrefillPromptKv(
        ReadOnlySpan<int> promptTokens, ReadOnlySpan<int> positions, DiffusionPromptKvStore store)
        => throw new NotSupportedException(
            $"{GetType().Name} does not support DiffusionGemma prompt-KV prefill.");

    /// <summary>
    /// PKV <b>decode</b>: runs a canvas-only forward (over the <paramref name="canvasTokens"/>, length C)
    /// that, for each layer, computes fresh canvas Q/K/V and attends over the concatenation
    /// <c>[cached prompt K/V | fresh canvas K/V]</c> under a rectangular bidirectional mask
    /// (a canvas query attends all prompt keys + all canvas keys, clipped by the per-layer sliding
    /// window). The canvas region embedding (weight-less rms + self-conditioning) and the canvas
    /// <c>layer_output_scale</c> apply to all C rows exactly as the unified forward.
    /// </summary>
    /// <remarks>
    /// <para>Produces canvas logits byte-equivalent to the cacheless unified forward's canvas rows — a
    /// pure optimisation. The canvas RoPE positions are <c>promptLen + 0 .. promptLen + C - 1</c>
    /// (supplied via <paramref name="positions"/>). Self-conditioning is supplied beforehand via
    /// <see cref="SetDiffusionSelfCond"/>, identical to the unified path. The default implementation
    /// throws — only models reporting <see cref="SupportsDiffusionPromptKv"/> implement it.</para>
    /// </remarks>
    /// <param name="canvasTokens">Canvas token ids for this step (length C).</param>
    /// <param name="positions">Canvas RoPE positions (<c>promptLen .. promptLen+C-1</c>).</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="store">Prompt-KV store filled by a prior <c>DiffusionPrefillPromptKv</c>.</param>
    /// <returns>Logits tensor of shape <c>[C, vocabSize]</c> for the canvas positions.</returns>
    ITensor DiffusionDecodeWithPromptKv(
        ReadOnlySpan<int> canvasTokens, ReadOnlySpan<int> positions, int deviceId,
        DiffusionPromptKvStore store)
        => throw new NotSupportedException(
            $"{GetType().Name} does not support DiffusionGemma prompt-KV decode.");

    /// <summary>
    /// Adapter-aware PKV <b>prefill</b>: the plain prefill with a runtime LoRA adapter applied to the prompt rows, so the
    /// captured K/V are the adapter-applied ones the unified forward would compute (#2143). A <see langword="null"/>
    /// adapter is the plain overload. The default refuses a non-null adapter
    /// (<see cref="DotLLM.Core.Lora.LoraNotSupportedException"/>), never ignoring it. A store filled under one adapter must
    /// only be decoded with the same adapter (the store is per generation, never shared).
    /// </summary>
    /// <param name="promptTokens">Prompt token ids (the causal prefix to cache).</param>
    /// <param name="positions">Position indices for the prompt tokens.</param>
    /// <param name="store">Destination prompt-KV store.</param>
    /// <param name="adapter">LoRA adapter to apply, or <see langword="null"/> for the base model.</param>
    void DiffusionPrefillPromptKv(
        ReadOnlySpan<int> promptTokens, ReadOnlySpan<int> positions, DiffusionPromptKvStore store,
        DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        if (adapter is not null)
            throw new DotLLM.Core.Lora.LoraNotSupportedException(GetType(), "Its diffusion prompt-KV prefill does not apply an adapter.");
        DiffusionPrefillPromptKv(promptTokens, positions, store);
    }

    /// <summary>
    /// Adapter-aware PKV <b>decode</b>: the plain canvas-only decode with a runtime LoRA adapter applied to the canvas
    /// rows (#2143). Must be the adapter the store was prefilled with. The default refuses a non-null adapter.
    /// </summary>
    /// <param name="canvasTokens">Canvas token ids for this step.</param>
    /// <param name="positions">Canvas RoPE positions.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="store">Prompt-KV store filled by the adapter-aware prefill.</param>
    /// <param name="adapter">LoRA adapter to apply, or <see langword="null"/> for the base model.</param>
    /// <returns>Logits tensor of shape <c>[C, vocabSize]</c>.</returns>
    ITensor DiffusionDecodeWithPromptKv(
        ReadOnlySpan<int> canvasTokens, ReadOnlySpan<int> positions, int deviceId,
        DiffusionPromptKvStore store, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        if (adapter is not null)
            throw new DotLLM.Core.Lora.LoraNotSupportedException(GetType(), "Its diffusion prompt-KV decode does not apply an adapter.");
        return DiffusionDecodeWithPromptKv(canvasTokens, positions, deviceId, store);
    }

    /// <summary>
    /// True when this model's per-sequence forward carries recurrent state (SSM / linear-attention)
    /// that the caller must supply per request, beyond the KV-cache. Default <c>false</c>.
    /// </summary>
    /// <remarks>
    /// Recurrent architectures (Mamba-3, Qwen3-MoE-Hybrid GDN, Nemotron-H) require a per-sequence
    /// <see cref="SequenceForwardRequest.MambaState"/> / <see cref="SequenceForwardRequest.GdnState"/>
    /// on every request when <see cref="ForwardBatch"/> is called with 2+ entries (a null state
    /// throws or corrupts cross-sequence recurrence). The continuous-batch scheduler allocates and
    /// threads that state per sequence for models reporting <see cref="SupportsThreadedSequenceState"/>,
    /// and then batches them via <see cref="ForwardBatch"/>. Otherwise it gates batching on this flag:
    /// <c>false</c> ⇒ a stateless (dense KV-only) model whose forwards can be safely fused;
    /// <c>true</c> (without threadable state) ⇒ keep the per-sequence loop on the model-owned state.
    /// </remarks>
    bool RequiresPerSequenceState => false;

    /// <summary>
    /// <see langword="true"/> when every cached-attention read in this model honours <see cref="IWindowedKvCache"/>,
    /// so its caches may keep only the recent rows of sliding-window layers (see
    /// <see cref="KvGeometry.FromConfig(ModelConfig, bool)"/>). Default <see langword="false"/>: the model reads
    /// cached rows by absolute position.
    /// </summary>
    bool SupportsCompactSlidingKv => false;

    /// <summary>
    /// Re-zeroes any <em>model-owned</em> recurrent state, so the next <c>Forward</c> that does not
    /// carry a caller-threaded state container starts a genuinely fresh sequence.
    /// </summary>
    /// <remarks>
    /// <para><b>Why this exists.</b> The uncached
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int)"/> overload takes no state
    /// container, so a recurrent architecture falls back to a model-owned default state (the
    /// <c>_gdnCache</c> / <c>_ssmCache</c> instance). That state persists across calls, which is
    /// correct for prefill-then-decode of one sequence and <b>silently wrong</b> for a caller that
    /// treats each forward as an independent sequence. Perplexity scoring is exactly such a caller —
    /// every window is an independent sequence, and it cannot use <see cref="ForwardBatch"/> (whose
    /// <see cref="SequenceForwardRequest.KvCache"/> is required and non-nullable) to thread state
    /// itself. Without this hook the throwaway probe forward and every preceding window leaked into
    /// the scored window's state and corrupted the reported number with no error (issue #261).</para>
    /// <para><b>Automatic reset at position 0 (#1786, #2531).</b> Position 0 is the start of a sequence: the
    /// recurrent state that precedes it is by definition the zero state. So a forward on the MODEL-OWNED state
    /// whose first position is 0 resets that state itself before reading it, <b>with or without a KV cache</b>
    /// (a fresh cache, a rewound one, or none). The rule keys on the position alone, never on the cache's
    /// identity or length, so on a host whose cache accepts a rewrite at 0, re-forwarding position 0
    /// restarts the sequence (the KV rows are overwritten and the recurrent state re-zeroed together).
    /// What never resets:
    /// <list type="bullet">
    /// <item><description>a forward that starts above position 0 (continuation, and the forward that follows
    /// <see cref="RestoreRecurrentState"/> or a prefix-snapshot restore);</description></item>
    /// <item><description>a forward that carries a caller-threaded state container (the caller owns its
    /// lifetime and resets it);</description></item>
    /// <item><description>a layer-window forward (a window above layer 0 also starts at position 0 and must
    /// keep what its predecessor wrote; those callers reset explicitly).</description></item>
    /// </list>
    /// Consequently no caller may forward at position 0 and expect model-owned recurrent state to survive:
    /// a checkpoint taken before position 0 is the zero state, and restoring one and replaying from 0 (the
    /// MTP decoder's rejected-round replay at slot 0) is unaffected by the reset.</para>
    /// <para><b>Who resets explicitly, and who relies on the automatic reset.</b> <c>TextGenerator</c> and
    /// <c>GenerationSession</c> call this method at a sequence start, before the restore-or-prefill decision;
    /// for them the automatic reset is a backstop, as it is for direct <c>Forward</c> callers (tests, probes,
    /// benchmarks), which is where #2531 bit. <c>ContinuousBatchScheduler</c> never calls this method: on a
    /// host with <see cref="SupportsThreadedSequenceState"/> it gives each sequence its own container and
    /// resets that (<see cref="IRecurrentSequenceState.Reset"/>); on a recurrent host without threaded state
    /// (served one sequence at a time) the position-0 automatic reset is the <b>only</b> thing that separates
    /// one scheduler sequence from the next, so it is load-bearing there, not a backstop. Before #2531 such
    /// hosts reset only on an uncached forward, and a scheduler sequence (always cached) inherited the
    /// previous sequence's recurrent state.</para>
    /// <para><b>Ordering.</b> A host validates the forward's arguments before the automatic reset, so a forward
    /// refused for its arguments leaves the model-owned state as it was. Refusals that depend on device
    /// resources (scratch or KV growth, logits-buffer admission) may come after the reset on some hosts: a
    /// position-0 forward refused that way may leave the model-owned state zeroed, which is the state the
    /// retry at position 0 starts from anyway.</para>
    /// <para><b>Why the default throws for recurrent models.</b> A silent no-op default would let a
    /// future recurrent architecture inherit exactly the bug this method fixes, and the failure mode
    /// is a plausible-looking wrong number rather than an exception. So the default is a no-op only
    /// for stateless architectures; a model that declares <see cref="RequiresPerSequenceState"/>
    /// must override this method — even if only to document that its uncached forward allocates a
    /// scratch state per call and therefore has nothing to reset.</para>
    /// <para>Idempotent, and safe to call on a stateless model (does nothing). Does not touch
    /// caller-threaded state containers — those are reset via
    /// <see cref="IRecurrentSequenceState.Reset"/> by whoever owns them.</para>
    /// </remarks>
    /// <exception cref="NotSupportedException">
    /// The model declares <see cref="RequiresPerSequenceState"/> but has not overridden this method.
    /// </exception>
    void ResetSequenceState()
    {
        if (RequiresPerSequenceState)
            throw new NotSupportedException(
                $"{GetType().Name} declares {nameof(RequiresPerSequenceState)} but does not implement " +
                $"{nameof(ResetSequenceState)}(). A recurrent model must re-zero its model-owned " +
                "recurrent state (or explicitly document that it owns none), otherwise callers that " +
                "score independent sequences through the uncached Forward — e.g. perplexity — silently " +
                "leak state across sequences. See issue #261.");
    }

    /// <summary>
    /// True when this model can have its per-sequence recurrent state <em>threaded by the caller</em>:
    /// the caller allocates one container per sequence via <see cref="CreateSequenceState"/> and supplies
    /// it on every <see cref="ForwardBatch"/> request (via <see cref="SequenceForwardRequest.MambaState"/> /
    /// <see cref="SequenceForwardRequest.GdnState"/>). Default <c>false</c>.
    /// </summary>
    /// <remarks>
    /// <para>For a recurrent model (<see cref="RequiresPerSequenceState"/> = <c>true</c>) this is what lets
    /// the continuous-batch scheduler fuse its decode/prefill via <see cref="ForwardBatch"/> instead of the
    /// per-sequence loop: when <c>true</c>, the scheduler allocates and threads a state per sequence and
    /// dispatches everything through <see cref="ForwardBatch"/> (the only entrypoint that carries the state),
    /// which also fixes the latent cross-sequence corruption of running &gt;1 concurrent recurrent sequence
    /// against a shared model-owned default state. When <c>false</c> on a recurrent model (e.g. Nemotron-H,
    /// whose SSM state has no <see cref="IRecurrentSequenceState"/> container yet), the scheduler keeps the
    /// per-sequence forward loop. A non-recurrent (dense) model leaves this <c>false</c> and ignores it.</para>
    /// </remarks>
    bool SupportsThreadedSequenceState => false;

    /// <summary>
    /// Allocates a fresh, zero-initialised per-sequence recurrent-state container for this model, or
    /// <see langword="null"/> when the model carries no caller-threadable recurrent state.
    /// </summary>
    /// <remarks>
    /// Returns non-null exactly when <see cref="SupportsThreadedSequenceState"/> is <c>true</c> — a
    /// recurrent host returns its concrete <see cref="IMambaState"/> / <see cref="IGdnState"/> sized for
    /// the model's recurrent layers. The caller owns the returned container's lifetime (dispose when the
    /// sequence finishes) and supplies it on that sequence's <see cref="ForwardBatch"/> requests. The
    /// default implementation returns <see langword="null"/>.
    /// </remarks>
    IRecurrentSequenceState? CreateSequenceState() => null;

    /// <summary>
    /// True when this model's MODEL-OWNED recurrent state (the state an explicit-state-less
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/> call implicitly
    /// threads and advances — see <see cref="ResetSequenceState"/>) can be checkpointed and
    /// restored via <see cref="CheckpointRecurrentState"/> / <see cref="RestoreRecurrentState"/>.
    /// </summary>
    /// <remarks>
    /// <para><b>Why this exists (issue #287).</b> Speculative decoding (<c>SpeculativeDecoder</c> /
    /// <c>MtpSpeculativeDecoder</c>) verifies K drafted tokens via a single batched
    /// <c>Forward</c> call BEFORE knowing which of them will be accepted. For position-indexed
    /// attention KV-cache, a rejected token's cache entries are simply unreachable once
    /// <see cref="IKvCache"/> is rolled back to the accepted boundary. But a recurrent trunk layer
    /// (Gated DeltaNet, Mamba) has no position addressing — every input token mutates the running
    /// state in place, in call order, regardless of the position label attached to it. Once the
    /// batched verify <c>Forward</c> has run, a rejected token's contribution to that state has
    /// already happened and cannot be addressed away the way stale KV-cache entries can.</para>
    /// <para>A model that reports <see langword="true"/> here lets the speculative decoders
    /// checkpoint state immediately before a batched verify call and, if any drafted token in that
    /// batch is rejected, restore the checkpoint and re-forward only the tokens that turned out to
    /// be genuinely accepted — bringing the recurrent state to exactly the state it would be in had
    /// the rejected tokens never been drafted.</para>
    /// <para>Default <see langword="false"/>: models that declare <see cref="RequiresPerSequenceState"/>
    /// but have not implemented this pair (e.g. <c>Qwen3MoeHybridTransformerModel</c>,
    /// <c>Mamba3TransformerModel</c> as of this writing — neither currently has a real speculative-
    /// decoding call path, since MTP self-speculation requires <see cref="SupportsMtp"/> and today
    /// only the GDN-bearing <c>Qwen3HybridDenseTransformerModel</c> family implements that) keep
    /// today's documented behavior unchanged rather than silently corrupting an un-audited model or
    /// throwing where nothing previously threw. Implementing this pair for those architectures if
    /// they ever gain a speculative-decoding call path is a follow-up, not a blocker.</para>
    /// </remarks>
    bool SupportsRecurrentStateCheckpoint => false;

    /// <summary>
    /// Captures an opaque snapshot of this model's current model-owned recurrent state (see
    /// <see cref="SupportsRecurrentStateCheckpoint"/>). Returns <see langword="null"/> when
    /// <see cref="SupportsRecurrentStateCheckpoint"/> is <see langword="false"/>.
    /// </summary>
    /// <remarks>
    /// The returned object is owned by the caller until passed to
    /// <see cref="RestoreRecurrentState"/> (or discarded, when the round it was captured for turns
    /// out not to need a rollback). Implementations that allocate for the snapshot (e.g. cloning a
    /// GDN state buffer) do so fresh per call.
    /// </remarks>
    object? CheckpointRecurrentState() => null;

    /// <summary>
    /// Bytes one <see cref="CheckpointRecurrentState"/> snapshot holds, in the state's own dtype, or 0 when unknown. A caller that
    /// retains several checkpoints (the mid-history prompt-cache steps, issue #1286) needs it to honour a byte budget, and
    /// does not retain them when it is unknown.
    /// </summary>
    long RecurrentStateCheckpointBytes => 0;

    /// <summary>
    /// True when <see cref="SnapshotSequencePrefix"/> / <see cref="RestoreSequencePrefix"/> are implemented: a PER-SEQUENCE
    /// (threaded-state) prefix, i.e. the first N tokens' KV rows plus that sequence's recurrent state, can be captured
    /// into an independent snapshot and later restored into a DIFFERENT sequence's KV cache + state container. This is what a
    /// batching scheduler needs for recurrent prefix reuse (unlike <see cref="CheckpointRecurrentState"/>, which only
    /// targets the single model-owned state).
    /// </summary>
    bool SupportsSequencePrefixSnapshot => false;

    /// <summary>
    /// Captures the first <paramref name="prefixLen"/> positions of <paramref name="kvCache"/> and the recurrent
    /// <paramref name="state"/> as it stands NOW (the caller guarantees the state has consumed exactly those
    /// <paramref name="prefixLen"/> tokens). The snapshot is independent of both inputs and owned by the caller.
    /// </summary>
    IDisposable? SnapshotSequencePrefix(IKvCache kvCache, IRecurrentSequenceState? state, int prefixLen) => null;

    /// <summary>
    /// Restores a snapshot from <see cref="SnapshotSequencePrefix"/> into a (typically fresh) sequence's KV cache and state
    /// container, leaving the KV cache at the snapshot's length so only the suffix needs prefilling.
    /// </summary>
    void RestoreSequencePrefix(IDisposable snapshot, IKvCache kvCache, IRecurrentSequenceState? state) { }

    /// <summary>
    /// Restores model-owned recurrent state from a snapshot previously returned by
    /// <see cref="CheckpointRecurrentState"/>, undoing every <c>Forward</c> call issued against
    /// this model's model-owned state since that snapshot was captured.
    /// </summary>
    /// <remarks>
    /// No-op when <see cref="SupportsRecurrentStateCheckpoint"/> is <see langword="false"/> or
    /// <paramref name="checkpoint"/> is <see langword="null"/>. Implementations should throw
    /// <see cref="ArgumentException"/> if <paramref name="checkpoint"/> is non-null but not the
    /// concrete snapshot type this model itself produces.
    /// </remarks>
    void RestoreRecurrentState(object? checkpoint) { }

    /// <summary>
    /// True when <see cref="ForwardWithRecurrentSnapshots(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?)"/> and
    /// <see cref="RestoreRecurrentStateToRow"/> are implemented: the model can record its
    /// model-owned recurrent state after every row of a multi-token forward and later roll back to
    /// any one of those rows without recomputing (issue #473).
    /// </summary>
    /// <remarks>
    /// The alternative to <see cref="CheckpointRecurrentState"/> + replay for speculative verify:
    /// llama.cpp's per-token recurrent snapshots (<c>n_rs_seq</c>). A partial rejection then costs
    /// a state copy instead of a second trunk forward over the accepted prefix. Default
    /// <see langword="false"/>; callers fall back to checkpoint + replay.
    /// </remarks>
    bool SupportsRecurrentRowSnapshots => false;

    /// <summary>
    /// Runs <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, ILoraAdapter?, IMtpState?)"/>
    /// on the model-owned recurrent state and additionally records that state as it stood after
    /// each row <c>0 .. tokenIds.Length - 2</c> (the state after the last row is the live state).
    /// Returns logits identical to the plain forward.
    /// </summary>
    /// <remarks>
    /// The recorded snapshots are model-owned scratch, valid until the next forward of any kind.
    /// Restore one with <see cref="RestoreRecurrentStateToRow"/>.
    /// </remarks>
    /// <exception cref="NotSupportedException"><see cref="SupportsRecurrentRowSnapshots"/> is <see langword="false"/>.</exception>
    ITensor ForwardWithRecurrentSnapshots(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                                          IKvCache? kvCache, IMtpState? mtpState)
        => throw new NotSupportedException(
            $"{GetType().Name} does not record per-row recurrent snapshots (SupportsRecurrentRowSnapshots=false).");

    /// <summary>
    /// True when the adapter-carrying overloads of the speculative verify fast paths are implemented wherever the base capability holds:
    /// <see cref="ForwardWithRecurrentSnapshots(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, ILoraAdapter?, IMtpState?)"/> (with
    /// <see cref="SupportsRecurrentRowSnapshots"/>), <c>ForwardGreedyArgMax</c> (with <see cref="SupportsDeviceGreedyVerify"/>) and <c>ForwardGumbelSampled</c> (with
    /// <see cref="SupportsDeviceGumbelSampling"/>), each running the adapter-applied trunk exactly as <c>Forward(..., adapter, mtpState)</c> does (#2291). When false, a
    /// request under an adapter verifies through the plain adapter forward and rolls back by checkpoint + replay. Default <see langword="false"/>.
    /// </summary>
    bool SupportsVerifyFastPathsWithAdapter => false;

    /// <summary>
    /// <see cref="ForwardWithRecurrentSnapshots(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?)"/> under a LoRA adapter (#2291): the recorded
    /// snapshots are the adapter-applied trunk's. A <see langword="null"/> adapter is the base overload.
    /// </summary>
    /// <exception cref="NotSupportedException"><paramref name="adapter"/> is non-null and <see cref="SupportsVerifyFastPathsWithAdapter"/> is false.</exception>
    ITensor ForwardWithRecurrentSnapshots(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                                          IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
        => adapter is null
            ? ForwardWithRecurrentSnapshots(tokenIds, positions, deviceId, kvCache, mtpState)
            : throw new NotSupportedException($"{GetType().Name} does not run the recurrent-snapshot verify forward under a LoRA adapter (SupportsVerifyFastPathsWithAdapter=false).");

    /// <summary>
    /// Sets the model-owned recurrent state to what it was right after row <paramref name="row"/>
    /// of the most recent <see cref="ForwardWithRecurrentSnapshots(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?)"/> call — exactly the state a
    /// forward of only rows <c>0..row</c> would have left.
    /// </summary>
    /// <param name="row">
    /// A row index in <c>[0, seqLen - 1)</c> of that call. <c>seqLen - 1</c> (the live state) is
    /// accepted as a no-op.
    /// </param>
    /// <exception cref="NotSupportedException"><see cref="SupportsRecurrentRowSnapshots"/> is <see langword="false"/>.</exception>
    /// <exception cref="InvalidOperationException">No snapshots are available (none recorded, or a later forward invalidated them).</exception>
    void RestoreRecurrentStateToRow(int row)
        => throw new NotSupportedException(
            $"{GetType().Name} does not record per-row recurrent snapshots (SupportsRecurrentRowSnapshots=false).");

    /// <summary>
    /// Runs a fused forward pass across multiple in-flight sequences.
    /// </summary>
    /// <remarks>
    /// <para>The continuous-batch scheduler calls this once per iteration when 2+ sequences are
    /// active, instead of looping <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, ILoraAdapter?)"/>
    /// per sequence. Each <paramref name="requests"/> entry carries its own tokens, positions,
    /// and KV-cache — sequences are independent at the attention level (no cross-sequence
    /// attention).</para>
    /// <para>The default implementation simply loops over <c>Forward</c> per request and returns
    /// the results in input order. Implementations can override to fuse the per-sequence GEMVs
    /// into batched GEMMs and avoid the per-iteration kernel-dispatch overhead — this is the
    /// principal continuous-batching throughput win.</para>
    /// <para>The returned tensors follow the same shape contract as <c>Forward</c>: each entry
    /// is <c>[N_i, vocab_size]</c> where <c>N_i</c> matches that request's token count (CPU
    /// model) or <c>[1, vocab_size]</c> for the last token only (GPU/hybrid, or any model honouring
    /// <see cref="SequenceForwardRequest.LastTokenLogitsOnly"/>). The caller is responsible for
    /// disposing each returned tensor.</para>
    /// </remarks>
    /// <param name="requests">One entry per active sequence. Order is preserved in the result.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <returns>Logits tensors, one per request, in the same order.</returns>
    IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();

        var results = new ITensor[requests.Count];
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            results[i] = r.LastTokenLogitsOnly
                ? Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.Adapter, mtpState: null, lastTokenLogitsOnly: true)
                : Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.Adapter);
        }
        return results;
    }

    /// <summary>
    /// <see cref="ForwardBatch"/> with per-request failure isolation (#2571): a request that fails (its cache refuses to grow, its logits overflow, a bad position) has a
    /// <see langword="null"/> result and its exception in <paramref name="errors"/>[i], while the other requests complete normally. <paramref name="errors"/> needs one slot per
    /// request and is cleared first. The default runs <see cref="ForwardBatch"/>, where one failure fails the whole call (every slot stays null and the exception propagates).
    /// </summary>
    IReadOnlyList<ITensor?> ForwardBatchIsolated(IReadOnlyList<SequenceForwardRequest> requests, int deviceId, Exception?[] errors)
    {
        ArgumentNullException.ThrowIfNull(errors);
        Array.Clear(errors, 0, Math.Min(errors.Length, requests.Count));
        return ForwardBatch(requests, deviceId);
    }

    /// <summary>
    /// True when this model's checkpoint carries a Multi-Token Prediction (MTP / "NextN") head
    /// (<see cref="ModelConfig.NextnPredictLayers"/> &gt; 0 <em>and</em> the loader found the
    /// <c>nextn.*</c> tensors) — see issue #253. Default <see langword="false"/>: every model
    /// that doesn't override this is completely unaffected by the MTP members below, which all
    /// either no-op or throw.
    /// </summary>
    bool SupportsMtp => false;

    /// <summary>
    /// Why this model must not verify drafted tokens (draft models and prompt lookup), or <see langword="null"/> (the default)
    /// when it may. A model that can return every verify row can still refuse, for example when those rows differ enough from
    /// one-token decode that greedy output would change (#2085). The reason is shown to the user.
    /// </summary>
    string? SpeculationBlocker => null;

    /// <summary>
    /// True when this model's <c>Forward(..., adapter, mtpState)</c> applies the adapter AND captures the MTP / DFlash hidden rows in the same
    /// pass (#2143), so a speculated step verifies against the adapter-applied target and the greedy output equals plain decode under that adapter.
    /// The drafter (MTP head or DFlash) is not adapted: it consumes the adapter-applied trunk's hidden state and may mis-predict more, which costs
    /// acceptance, never correctness. Default <see langword="false"/>: a model that does not claim it decodes plain under an adapter.
    /// </summary>
    bool SupportsMtpWithAdapter => false;

    /// <summary>
    /// True when this model's multi-row <c>Forward(..., adapter)</c> applies the adapter to every returned logit row and to the recurrent replay
    /// after a rejection, so draft-model and prompt-lookup speculation verify against the adapter-applied target (#2143) and greedy output equals plain
    /// decode under that adapter. Set only where a greedy-identity test under an adapter that changes the output covers it. Default
    /// <see langword="false"/>: the engine decodes such a request plain and logs why (never verifying against the base model).
    /// </summary>
    bool SupportsSpeculativeVerifyWithAdapter => false;

    /// <summary>
    /// Longest <c>tokenIds</c> length for which <c>Forward</c> returns a logit row per input
    /// position rather than the last position's row alone. <see cref="int.MaxValue"/> (the default)
    /// means the documented <c>[seq, vocab]</c> contract always holds.
    /// </summary>
    /// <remarks>
    /// <para>This exists because a GPU backend can face a genuine conflict between the contract and
    /// tractability: running a 248320-row LM head over a 2048-token prefill both dominates prefill
    /// time and materialises a multi-gigabyte tensor no caller reads, so some backends compute the
    /// head for the last row only. That is a deviation, and callers that index logits row-by-row
    /// need to know its extent rather than discover it by reading past the end of the buffer.</para>
    /// <para><b>Probe with a short sequence and you will be told the wrong thing.</b> A model that
    /// returns all rows up to some bound looks fully conformant to a two-token probe and is not, so
    /// any caller deciding between an "all rows in one pass" and a "row at a time" strategy must
    /// consult this in addition to measuring — see <c>BackendPerplexityModel.Probe</c>.</para>
    /// </remarks>
    int MaxAllRowLogitsLength => int.MaxValue;

    /// <summary>
    /// Asks the model to return a logit row per input position for batches of up to
    /// <paramref name="maxSeqLen"/> tokens, at the cost of running the LM head over every row.
    /// Returns <see langword="true"/> when the model now honours that
    /// (<see cref="MaxAllRowLogitsLength"/> &gt;= <paramref name="maxSeqLen"/>).
    /// </summary>
    /// <remarks>
    /// Opt-in and off by default: perplexity scoring needs <c>[seq, vocab]</c> logits for a whole
    /// window, whereas normal prefill reads only the last row and must not pay a multi-hundred-MB
    /// LM head (#564). Models that cannot or need not widen return <see langword="false"/>.
    /// </remarks>
    bool TrySetAllRowLogitsLimit(int maxSeqLen) => false;

    /// <summary>
    /// Tile size, in tokens, that this model already splits a long last-row-only prefill into internally, or 0 when
    /// it runs a prefill as one pass. An engine with no chunk size configured prefills in chunks of this size
    /// (issue #1025). It splits exactly where the model would, so the logits do not change, and it can observe
    /// cancellation between chunks instead of waiting for the whole prompt.
    /// </summary>
    int PreferredPrefillChunkTokens => 0;

    /// <summary>
    /// True when the continuous-batch scheduler may split a long prompt's prefill into <see cref="PreferredPrefillChunkTokens"/>-token chunks and run
    /// ONE chunk per scheduler step, so the decode steps of running sequences interleave between chunks instead of waiting for the whole prompt (#2575).
    /// Only valid for a host whose chunked prefill is bit-identical to the whole-prompt one (the chunks are where the model already splits) and that threads
    /// per-sequence state through <c>ForwardBatch</c>. Default false: the scheduler prefills a prompt whole.
    /// </summary>
    bool SupportsSchedulerChunkedPrefill => false;

    /// <summary>
    /// The most prompt tokens one forward pass may take on the KV cache this model is set up to make, or 0 for no limit (#1892).
    /// A HARD limit, unlike <see cref="PreferredPrefillChunkTokens"/>: a longer pass is refused by the model (Vulkan in-place
    /// TurboQuant bounds the rows by the dispatch grid). Every engine path that prefills (the generator, the scheduler) splits
    /// at this bound, whatever chunk size was configured, and 0 (one pass) becomes this bound.
    /// </summary>
    int MaxPrefillForwardTokens => 0;

    /// <summary>
    /// Whether this model runs TurboQuant KV in place for <paramref name="kv"/> (#1892): codes and norms are the only copy of the
    /// history and every attention arm the host can dispatch reads them in code space. True only when <b>every</b> arm has its
    /// TurboQuant twin loaded, the geometry qualifies (<c>TurboQuantInPlaceSupport.Eligible</c>) and the request is both-side MSE
    /// TurboQuant. False is a refusal, never a fallback: the caller must not build any other cache for a TurboQuant request.
    /// Hosts that do not implement it (hybrids and recurrent models, pipelines, MLA: #1900; Qwen4Exp implements it since #2299) keep the default.
    /// </summary>
    /// <param name="kv">The KV request.</param>
    /// <returns>Whether the in-place TurboQuant cache can serve it on this host.</returns>
    bool SupportsInPlaceTurboQuant(DotLLM.Core.Configuration.KvCacheConfig kv) => false;

    /// <summary>
    /// Whether this model's MTP head runs TurboQuant KV in place for <paramref name="kv"/> (#2299, slices #1901): the head's cache holds codes and norms
    /// with the trunk's codec configuration and its attention reads them in code space. The MTP rule of the TurboQuant support check asks the
    /// host instead of refusing every head: a host that does not implement it keeps this default and keeps refusing.
    /// </summary>
    /// <param name="kv">The KV request.</param>
    /// <returns>Whether the MTP head can serve it in place.</returns>
    bool SupportsInPlaceTurboQuantMtp(DotLLM.Core.Configuration.KvCacheConfig kv) => false;

    /// <summary>
    /// Whether this host owns its KV storage and never uses the engine's paged KV pool (#2299). The paged-pool rule of the TurboQuant support
    /// check is about a pool such a host does not have, so it is skipped for a host that runs the request in place. Default false.
    /// </summary>
    bool NeverUsesPagedKv => false;

    /// <summary>
    /// Allocates a fresh <see cref="IMtpState"/> — the MTP head's own tiny KV-cache plus pending
    /// hidden-state handoff — or <see langword="null"/> when <see cref="SupportsMtp"/> is
    /// <see langword="false"/>. The caller owns the returned state's lifetime (one per in-flight
    /// sequence using MTP self-speculative decoding).
    /// </summary>
    IMtpState? CreateMtpState() => null;

    /// <summary>
    /// Allocates an <see cref="IMtpState"/> whose MTP KV-cache covers
    /// <paramref name="maxSequenceLength"/> positions. The head's cache is indexed by sequence
    /// position and absorbs every trunk batch (issue #469), so it must be as long as the sequence
    /// — prompt, generated tokens and the draft steps beyond them. Defaults to
    /// <see cref="CreateMtpState()"/> for models that do not size it.
    /// </summary>
    /// <param name="maxSequenceLength">Longest sequence, in positions, the state must hold.</param>
    IMtpState? CreateMtpState(int maxSequenceLength) => CreateMtpState();

    /// <summary>
    /// As <see cref="CreateMtpState(int)"/>, told the trunk KV-cache's quantized element type so the head's own KV follows it
    /// (issue #1141, port of #1095). <paramref name="trunkKvType"/> is <see langword="null"/> or F32 for an unquantized trunk
    /// (the head then stores F16, never wider). Models whose head KV format is fixed ignore it.
    /// </summary>
    /// <param name="maxSequenceLength">Longest sequence, in positions, the state must hold.</param>
    /// <param name="trunkKvType">The trunk cache's key element type, or <see langword="null"/> when unknown / unquantized.</param>
    IMtpState? CreateMtpState(int maxSequenceLength, DotLLM.Core.Configuration.KvCacheDType? trunkKvType)
        => CreateMtpState(maxSequenceLength);

    /// <summary>
    /// Runs a forward pass and, when <paramref name="mtpState"/> is non-null, feeds the batch to the
    /// MTP head: captures the trunk's post-final-norm hidden state (one row per input position) and
    /// absorbs every token into the head's KV-cache, pairing token <c>x_p</c> with the hidden state
    /// of position <c>p - 1</c> — llama.cpp's <c>draft-mtp</c> <c>process()</c> (issue #469).
    /// </summary>
    /// <remarks>
    /// <para>The default implementation ignores <paramref name="mtpState"/> and forwards to
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, ILoraAdapter?)"/> —
    /// exactly the "capability off" behavior every model already has today, so passing a non-null
    /// state to a model with <see cref="SupportsMtp"/> false is a silent no-op rather than an
    /// error (callers are expected to check <see cref="SupportsMtp"/> before ever constructing an
    /// <see cref="IMtpState"/> in the first place). Models that override
    /// <see cref="SupportsMtp"/> to <see langword="true"/> must override this overload too, and
    /// return logits byte-identical to the <paramref name="mtpState"/>-null call — capturing and
    /// absorbing are side effects on the MTP state only.</para>
    /// <para>Every trunk forward of an MTP sequence, prefill included, must pass the state: the
    /// head's KV-cache is indexed by position and <paramref name="positions"/> must continue it.
    /// A forward that must not advance the head (replaying already-absorbed tokens after a
    /// recurrent-state restore) passes <see langword="null"/>.</para>
    /// </remarks>
    /// <param name="tokenIds">Input token IDs for this step.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="kvCache">Optional KV-cache. When null, behaves identically to the uncached forward pass.</param>
    /// <param name="adapter">Optional LoRA adapter. When null, behaves like the adapter-less overload.</param>
    /// <param name="mtpState">
    /// When non-null on an MTP-supporting model, receives the captured post-final-norm hidden state
    /// rows for every position in <paramref name="tokenIds"/> and absorbs the batch. Ignored otherwise.
    /// </param>
    /// <returns>Logits tensor of shape [seq, vocab_size] for all input positions — identical to the non-MTP overload.</returns>
    ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                    IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
        => Forward(tokenIds, positions, deviceId, kvCache, adapter);

    /// <summary>
    /// The full forward overload: KV-cache, LoRA adapter, MTP state <b>and</b> the
    /// <paramref name="lastTokenLogitsOnly"/> hint in one call. This is what a prefill driver that
    /// only samples the final position wants (issue #493): <c>TextGenerator.ForwardPrefill</c> reads
    /// row <c>Shape[0] - 1</c> and nothing else, so on a large vocabulary the intermediate rows are
    /// pure waste (248,320 x 4096 x 4 B ~= 4.0 GB on Bonsai 2 at a 4096-token prompt).
    /// </summary>
    /// <remarks>
    /// <para>The default implementation routes to the plain hint-aware overload
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, bool)"/> when there
    /// is neither an adapter nor an MTP state — so EVERY model that already honours the hint keeps
    /// honouring it with no code change, and every model that ignores the hint keeps returning full
    /// per-position logits. With an adapter or an MTP state present it routes to the
    /// adapter/MTP-aware overload and the hint is dropped (the safe direction: more rows, never
    /// fewer), unless the implementation overrides this method — the CUDA hybrid models do.</para>
    /// <para>Because a model MAY return <c>[1, vocab]</c> here, callers must index the last row as
    /// <c>Shape[0] - 1</c> and must never assume <c>Shape[0] == tokenIds.Length</c>.</para>
    /// </remarks>
    /// <param name="tokenIds">Input token IDs for this step.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="kvCache">Optional KV-cache. When null, behaves identically to the uncached forward pass.</param>
    /// <param name="adapter">Optional LoRA adapter. When null, behaves like the adapter-less overload.</param>
    /// <param name="mtpState">Optional MTP state — see the overload above for the capture/absorb contract.</param>
    /// <param name="lastTokenLogitsOnly">
    /// When true, implementations MAY return only the last position's logits (<c>[1, vocab_size]</c>).
    /// The MTP capture/absorb side effects are unaffected: a model honouring the hint must still
    /// capture every position's post-final-norm row.
    /// </param>
    /// <returns>
    /// Logits of shape <c>[1, vocab_size]</c> when the hint is honoured, otherwise <c>[seq, vocab_size]</c>.
    /// </returns>
    ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                    IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState,
                    bool lastTokenLogitsOnly)
        => adapter is null && mtpState is null
            ? Forward(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly)
            : Forward(tokenIds, positions, deviceId, kvCache, adapter, mtpState);

    /// <summary>
    /// Runs one MTP head autoregressive draft step: embeds <paramref name="tokenId"/>, combines it
    /// with <paramref name="state"/>'s current pending hidden vector through the MTP block's own
    /// <c>enorm</c>/<c>hnorm</c>/<c>eh_proj</c> plus a single decoder block and shared LM head, and
    /// returns logits over the full vocabulary. Advances <paramref name="state"/>'s own KV-cache by
    /// one step and updates its pending hidden vector with the MTP block's own post-head-norm output,
    /// ready for the <em>next</em> <see cref="ForwardMtp"/> call — the MTP head drafts K tokens by
    /// calling this K times in a row without re-invoking the trunk (matching llama.cpp's MTP draft
    /// loop in <c>common_speculative_state_draft_mtp::draft()</c>).
    /// </summary>
    /// <param name="state">
    /// The sequence's <see cref="IMtpState"/>, previously seeded via a <c>Forward</c> call
    /// with a non-null <c>mtpState</c> and <see cref="IMtpState.SeedFromCapturedRow"/>.
    /// </param>
    /// <param name="tokenId">The token whose embedding feeds this MTP step (the previous step's accepted/drafted token).</param>
    /// <param name="position">
    /// Sequence position of <paramref name="tokenId"/>, which is also its KV-cache slot. Must not
    /// exceed the head's current length; a smaller value discards the speculative steps beyond it.
    /// </param>
    /// <returns>Logits tensor of shape [1, vocab_size] for the drafted position.</returns>
    /// <exception cref="NotSupportedException"><see cref="SupportsMtp"/> is <see langword="false"/>.</exception>
    ITensor ForwardMtp(IMtpState state, int tokenId, int position)
        => throw new NotSupportedException(
            $"{GetType().Name} does not support MTP self-speculative decoding (SupportsMtp=false). " +
            "Check SupportsMtp before creating an IMtpState or calling ForwardMtp. See issue #253.");

    /// <summary>
    /// True when <see cref="ForwardMtpArgMax(IMtpState, int, int)"/> is implemented natively — typically a GPU backend
    /// that reduces the draft logits on the device and returns one token id instead of copying the
    /// whole vocabulary row to the host (issue #486). Default <see langword="false"/>: callers use
    /// <see cref="ForwardMtp"/> and take the argmax themselves.
    /// </summary>
    bool SupportsMtpArgMax => false;

    /// <summary>
    /// Told by the generator at the start of every request whether the request is greedy under a deterministic profile (temperature 0 and
    /// <see cref="DotLLM.Core.Configuration.DeterministicMode.PinsGreedyMtpGate"/>), so a host whose speed-for-repeatability trade-offs can be taken per request does
    /// (#2270: the CUDA CPU-expert split uses its constants for such a request and keeps its timed frozen split for a sampled one). Default: no per-request choice.
    /// </summary>
    /// <param name="greedyDeterministic">True for a greedy request whose output is expected to repeat run to run and process to process.</param>
    void SetRequestDeterminism(bool greedyDeterministic) { }

    /// <summary>
    /// Runs exactly the draft step <see cref="ForwardMtp"/> runs — same state updates — but returns
    /// only the argmax of its logits: the index of the largest value, the <b>lowest</b> such index on
    /// a tie, the first NaN if any value is NaN, and <c>+0</c> ranked above <c>-0</c> — the contract of
    /// <c>System.Numerics.Tensors.TensorPrimitives.IndexOfMax</c> over
    /// the <see cref="ForwardMtp"/> row. Only for an <b>unconstrained greedy</b> draft: a caller that
    /// must mask or sample the logits needs <see cref="ForwardMtp"/>.
    /// </summary>
    /// <param name="state">As for <see cref="ForwardMtp"/>.</param>
    /// <param name="tokenId">As for <see cref="ForwardMtp"/>.</param>
    /// <param name="position">As for <see cref="ForwardMtp"/>.</param>
    /// <returns>The drafted token id.</returns>
    /// <exception cref="NotSupportedException"><see cref="SupportsMtpArgMax"/> is <see langword="false"/>.</exception>
    int ForwardMtpArgMax(IMtpState state, int tokenId, int position)
        => throw new NotSupportedException(
            $"{GetType().Name} has no native MTP draft argmax (SupportsMtpArgMax=false); use ForwardMtp.");

    /// <summary>
    /// True when <see cref="ForwardMtpArgMax(IMtpState, int, int, out float)"/> is implemented: the draft step also reports the softmax probability of
    /// its argmax token without a host copy of the vocabulary row (#2239 M2: a GPU model computes it on the device; reading the row back costs more than
    /// the gate it feeds earns). Implies <see cref="SupportsMtpArgMax"/>. Default <see langword="false"/>.
    /// </summary>
    bool SupportsMtpDraftConfidence => false;

    /// <summary>
    /// As <see cref="ForwardMtpArgMax(IMtpState, int, int)"/> (same token, same state effects), and <paramref name="topProb"/> receives the softmax
    /// probability of the returned token over the full vocabulary row: <c>1 / sum_i exp(l_i - l_max)</c>, accumulated in F32. It is NaN when the model
    /// could not compute it for this step (callers treat that as "unknown" and do not gate on it).
    /// </summary>
    /// <exception cref="NotSupportedException"><see cref="SupportsMtpDraftConfidence"/> is <see langword="false"/>.</exception>
    int ForwardMtpArgMax(IMtpState state, int tokenId, int position, out float topProb)
        => throw new NotSupportedException(
            $"{GetType().Name} has no MTP draft confidence (SupportsMtpDraftConfidence=false); use ForwardMtpArgMax without it.");

    /// <summary>
    /// True when <see cref="ForwardGreedyArgMax(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?, bool, Span{int})"/> is implemented: a verify forward that reduces every row's logits to its argmax on the device and
    /// returns only the ids (#2239 V3b). Default <see langword="false"/>.
    /// </summary>
    bool SupportsDeviceGreedyVerify => false;

    /// <summary>
    /// A verify forward (<see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, ILoraAdapter?, IMtpState?)"/>, or
    /// <see cref="ForwardWithRecurrentSnapshots(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?)"/> when <paramref name="recurrentRowSnapshots"/>) whose per-row logits are not returned: row <c>r</c>'s
    /// argmax is written to <paramref name="argMaxIds"/>[r] under the <c>TensorPrimitives.IndexOfMax</c> contract (lowest index on a tie, the first NaN,
    /// +0 above -0) over the row the plain forward would have returned. Every side effect of the plain forward is identical. Only for an unconstrained
    /// greedy pipeline with no logit processors.
    /// </summary>
    /// <param name="tokenIds">Verify tokens, one per row.</param>
    /// <param name="positions">Their positions.</param>
    /// <param name="deviceId">As for <c>Forward</c>.</param>
    /// <param name="kvCache">As for <c>Forward</c>.</param>
    /// <param name="mtpState">As for <c>Forward</c>.</param>
    /// <param name="recurrentRowSnapshots">Run as <see cref="ForwardWithRecurrentSnapshots(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?)"/>.</param>
    /// <param name="argMaxIds">Receives one token id per row.</param>
    /// <exception cref="NotSupportedException"><see cref="SupportsDeviceGreedyVerify"/> is false.</exception>
    void ForwardGreedyArgMax(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
                             IMtpState? mtpState, bool recurrentRowSnapshots, Span<int> argMaxIds)
        => throw new NotSupportedException($"{GetType().Name} has no device greedy verify (SupportsDeviceGreedyVerify=false).");

    /// <summary>
    /// <see cref="ForwardGreedyArgMax(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?, bool, Span{int})"/> under a LoRA adapter (#2291): the rows' argmax
    /// is taken over the adapter-applied logits. A <see langword="null"/> adapter is the base overload.
    /// </summary>
    /// <exception cref="NotSupportedException"><paramref name="adapter"/> is non-null and <see cref="SupportsVerifyFastPathsWithAdapter"/> is false.</exception>
    void ForwardGreedyArgMax(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter,
                             IMtpState? mtpState, bool recurrentRowSnapshots, Span<int> argMaxIds)
    {
        if (adapter is not null)
            throw new NotSupportedException($"{GetType().Name} has no device greedy verify under a LoRA adapter (SupportsVerifyFastPathsWithAdapter=false).");
        ForwardGreedyArgMax(tokenIds, positions, deviceId, kvCache, mtpState, recurrentRowSnapshots, argMaxIds);
    }

    /// <summary>
    /// True when <c>ForwardGumbelSampled</c> is implemented: the model draws the position-seeded Gumbel-max sample
    /// (<c>argmax(logits * invTemperature + Gumbel(seed, n, i))</c>, see <c>GumbelNoise</c>) of every verify row on the device, reading the
    /// LM-head logits in place, and returns only the sampled token ids (#1382). Default <see langword="false"/>.
    /// </summary>
    bool SupportsDeviceGumbelSampling => false;

    /// <summary>
    /// True when the device draw also honours a <see cref="GumbelFilter"/> (top-k / min-p) and <see cref="GumbelDraw.TopK"/> /
    /// <see cref="GumbelDraw.MinP"/> in <see cref="ForwardBatchGumbelSampled"/> (#1435). Default <see langword="false"/>.
    /// </summary>
    bool SupportsDeviceGumbelFilter => false;

    /// <summary>The largest row count one <c>ForwardGumbelSampled</c> call covers (0 when unsupported).</summary>
    int DeviceGumbelMaxRows => 0;

    /// <summary>
    /// A verify forward (<see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, ILoraAdapter?, IMtpState?)"/>, or
    /// <see cref="ForwardWithRecurrentSnapshots(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?)"/> when <paramref name="recurrentRowSnapshots"/>) whose per-row logits are not returned:
    /// row <c>r</c>'s sample is written to <paramref name="sampledIds"/>[r] and equals <c>GumbelNoise.Sample(logits_r * invTemperature, seed,
    /// firstTokenIndex + r)</c> bit for bit. Every side effect of the plain forward (KV, recurrent state, MTP capture, DFlash taps) is identical.
    /// </summary>
    /// <param name="tokenIds">Verify tokens, one per row.</param>
    /// <param name="positions">Their positions.</param>
    /// <param name="deviceId">As for <c>Forward</c>.</param>
    /// <param name="kvCache">As for <c>Forward</c>.</param>
    /// <param name="mtpState">As for <c>Forward</c>.</param>
    /// <param name="recurrentRowSnapshots">Run as <see cref="ForwardWithRecurrentSnapshots(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?)"/> (record per-row recurrent snapshots).</param>
    /// <param name="seed">The request's Gumbel noise seed.</param>
    /// <param name="firstTokenIndex">Generation index of row 0's token; row r uses <c>firstTokenIndex + r</c>.</param>
    /// <param name="invTemperature">The F32 <c>1f / temperature</c> the temperature step multiplies by (1 when T = 1).</param>
    /// <param name="sampledIds">Receives one token id per row.</param>
    /// <exception cref="NotSupportedException"><see cref="SupportsDeviceGumbelSampling"/> is false or the rows exceed <see cref="DeviceGumbelMaxRows"/>.</exception>
    void ForwardGumbelSampled(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
                              IMtpState? mtpState, bool recurrentRowSnapshots, ulong seed, int firstTokenIndex, float invTemperature,
                              Span<int> sampledIds)
        => throw new NotSupportedException($"{GetType().Name} has no device Gumbel sampling (SupportsDeviceGumbelSampling=false).");

    /// <summary>
    /// <see cref="ForwardGumbelSampled(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IMtpState?, bool, ulong, int, float, Span{int})"/>
    /// whose rows are restricted by <paramref name="filter"/> (top-k then min-p on the scaled logits) before the draw (#1435). A
    /// <see cref="GumbelFilter.IsNone"/> filter is the unfiltered overload; otherwise the model must report <see cref="SupportsDeviceGumbelFilter"/>.
    /// </summary>
    void ForwardGumbelSampled(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
                              IMtpState? mtpState, bool recurrentRowSnapshots, ulong seed, int firstTokenIndex, float invTemperature,
                              GumbelFilter filter, Span<int> sampledIds)
    {
        if (!filter.IsNone)
            throw new NotSupportedException($"{GetType().Name} cannot filter a device Gumbel draw (SupportsDeviceGumbelFilter=false).");
        ForwardGumbelSampled(tokenIds, positions, deviceId, kvCache, mtpState, recurrentRowSnapshots, seed, firstTokenIndex, invTemperature, sampledIds);
    }

    /// <summary>
    /// The filtered <c>ForwardGumbelSampled</c> under a LoRA adapter (#2291): every row's draw is over the adapter-applied logits. A <see langword="null"/> adapter is
    /// the base overload.
    /// </summary>
    /// <exception cref="NotSupportedException"><paramref name="adapter"/> is non-null and <see cref="SupportsVerifyFastPathsWithAdapter"/> is false.</exception>
    void ForwardGumbelSampled(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter,
                              IMtpState? mtpState, bool recurrentRowSnapshots, ulong seed, int firstTokenIndex, float invTemperature,
                              GumbelFilter filter, Span<int> sampledIds)
    {
        if (adapter is not null)
            throw new NotSupportedException($"{GetType().Name} has no device Gumbel sampling under a LoRA adapter (SupportsVerifyFastPathsWithAdapter=false).");
        ForwardGumbelSampled(tokenIds, positions, deviceId, kvCache, mtpState, recurrentRowSnapshots, seed, firstTokenIndex, invTemperature, filter, sampledIds);
    }

    /// <summary>
    /// True when <see cref="ForwardBatchGumbelSampled"/> is implemented: a batched decode (one token per request, per-sequence state as for
    /// <see cref="ForwardBatch"/>) whose rows are drawn on the device with a per-row seed / token index / temperature, so the continuous-batch
    /// scheduler reads back one token id per sequence instead of a vocabulary row (#1434). Default <see langword="false"/>.
    /// </summary>
    bool SupportsDeviceGumbelBatch => false;

    /// <summary>
    /// <see cref="ForwardBatch"/> over single-token decode requests that returns sampled ids instead of logits: request <c>i</c>'s id is
    /// <c>GumbelNoise.Sample(logits_i * draws[i].InvTemperature, draws[i].Seed, draws[i].TokenIndex)</c> bit for bit. All side effects of
    /// <see cref="ForwardBatch"/> (KV, recurrent state) are identical.
    /// </summary>
    /// <param name="requests">One decode request per sequence (exactly one token each).</param>
    /// <param name="deviceId">As for <see cref="ForwardBatch"/>.</param>
    /// <param name="draws">One draw description per request.</param>
    /// <param name="sampledIds">Receives one token id per request.</param>
    /// <exception cref="NotSupportedException"><see cref="SupportsDeviceGumbelBatch"/> is false.</exception>
    void ForwardBatchGumbelSampled(IReadOnlyList<SequenceForwardRequest> requests, int deviceId,
                                   ReadOnlySpan<GumbelDraw> draws, Span<int> sampledIds)
        => throw new NotSupportedException($"{GetType().Name} has no batched device Gumbel sampling (SupportsDeviceGumbelBatch=false).");
}

/// <summary>One row's position-seeded Gumbel-max draw parameters (see <c>GumbelNoise</c>): seed, generation index, and the F32 <c>1f / temperature</c>.</summary>
/// <param name="Seed">The request's Gumbel noise seed.</param>
/// <param name="TokenIndex">Generation index of the token being drawn.</param>
/// <param name="InvTemperature">The F32 reciprocal of the temperature the pipeline's temperature step multiplies by (1 for T = 1).</param>
/// <param name="TopK">Top-k filter applied to the scaled logits before the draw (0 = off). Requires <see cref="IModel.SupportsDeviceGumbelFilter"/>.</param>
/// <param name="MinP">Min-p filter (0 = off). Requires <see cref="IModel.SupportsDeviceGumbelFilter"/>.</param>
public readonly record struct GumbelDraw(ulong Seed, int TokenIndex, float InvTemperature, int TopK = 0, float MinP = 0f);

/// <summary>Top-k / min-p restriction of a device Gumbel draw (#1435), with the host <c>TopKSampler</c> (index-order ties) / <c>MinPSampler</c> semantics. Default = none.</summary>
/// <param name="TopK">Top-k (0 = off).</param>
/// <param name="MinP">Min-p (0 = off).</param>
public readonly record struct GumbelFilter(int TopK = 0, float MinP = 0f)
{
    /// <summary>True when neither top-k nor min-p applies.</summary>
    public bool IsNone => TopK <= 0 && MinP <= 0f;
}
