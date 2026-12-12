# GenerationSession — dotLLM

## Purpose

`GenerationSession` (`DotLLM.Engine`, issue #1919) is a resumable, single-sequence generation: one prefill, then any number of
*generate until a boundary*, *append observation tokens*, *probe*, and *roll back*, without re-prefilling the committed prefix.
It exists for orchestrators that pause a model mid-reply, feed it external observations (tool or expert output) and resume.

```csharp
var gen = new TextGenerator(model, tokenizer, kvCacheFactory);
await using var s = gen.CreateSession(options, new CacheProvenanceTag(modelDigest, tokRev, precision, modsDigest, snapshotId),
                                      currentProvenance: () => liveTag);
await s.PrefillAsync(promptIds);
var seg = await s.GenerateUntilBoundaryAsync(stopCondition);     // seg.TokenIds, seg.Text, seg.FinishReason, Start/EndPosition
await s.AppendObservationTokensAsync(observationIds);            // full-layer prefill, never sampled or constrained
int top = s.NextTokenArgMax();                                    // raw model logits probe
s.CopyNextLogits(buffer);
s.SetConstraint(new JsonSchemaConstraint(tokenizer, schema));     // mask sampled tokens from now on; null detaches
if (s.CanRollbackTo(k)) s.RollbackTo(k);
```

## Invariants

- After every pause, **KV length == `CurrentPosition`** and the **next-token logits are valid**. A boundary token (`StopInclude`, the
  per-segment `MaxTokens` limit, a stop-string match) is committed *and* forwarded, costing one extra forward at the segment end.
  An end-of-generation or `Stop` token is not committed (same as `TextGenerator`).
- **Sampler history is session-wide**: the repetition / frequency / DRY processors and the Gumbel generation index see every committed
  token (prompt, generated and observation tokens, as the model saw them), not just the current segment. Two segments of N sample what one
  segment of 2N does. This differs from `TextGenerator.Generate`, whose history is the generated tokens only.
- One operation at a time (a concurrent call throws `InvalidOperationException`). Operations complete synchronously; cancellation is
  checked per token and per prefill chunk. A failed or cancelled forward is undone to where it started when the cache and model can; otherwise
  the session is faulted and only `RollbackTo(0)` or disposal remain.
- **Constraints** (#1921): `ActiveConstraint` / `SetConstraint(IDecodingConstraint?)` swap the decoding constraint at a pause without touching KV or recurrent state; `options.ResponseFormat` initialises it. See "Mid-Session Constraint Swapping" in [CONSTRAINED_DECODING.md](CONSTRAINED_DECODING.md). A complete constraint that permits only end-of-generation tokens ends a segment with `FinishReason.ConstraintComplete`. `RollbackTo(k)` resets the constraint and re-advances it over the tokens the session sampled in `[attachPos, k)` (observation tokens excluded), so a paused mid-document span survives rollback exactly; the session never disposes a constraint (caller owns it).
- **Faulted sessions recover with `RollbackTo(0)`** (and `CanRollbackTo(0)`), which resets KV and recurrent state completely and clears the fault; every other operation throws until then, or disposal.
- **A forward that restored itself is not a fault.** An exception implementing `DotLLM.Core.Models.IForwardStateRestored` ("thrown after the model restored KV and recurrent state to their values at forward entry") is rethrown with the session intact: no `Recover`, no fault. Mid-segment, the tokens committed before it stay committed (`CurrentPosition`) and `GenerateUntilBoundaryAsync` continues from there. In an attention rollback re-forward the KV cut is part of the rollback and cannot be undone, so the session sits cleanly one token short (KV length == position, no next-token logits): append that token again or roll back further.

## `InferenceOptions` audit

| Field | On a session |
|---|---|
| Temperature, TopK, TopP, MinP, TopNSigma, Repetition/Frequency/Presence penalties, LogitBias, DRY*, Seed, GumbelSampling, SamplerSteps, LogitProcessors, IgnoreEos, MinTokens, ThinkingBudget | honoured (the shared `SamplerPipeline`; history is session-wide) |
| MaxTokens | honoured, per segment |
| StopSequences, ReasoningStopGate, StopSequencesUngated | honoured per segment (a match keeps its token, trims the text, `FinishReason.Stop`); stop strings cannot span a pause |
| ResponseFormat | honoured: builds the initial constraint (same factory as `Generate`); `SetConstraint` swaps it later |
| RepeatGuardLimit | honoured with the plain-generator semantics (#1291): null = `RepeatGuardStopCondition.DefaultLimit` (256), 0 disables, otherwise the limit-th identical SAMPLED token in a row ends the segment (token kept, `FinishReason.Length`). The run is session state: it survives pauses; an observation append (or prefill) ENDS it, **by design (James 2026-11-24: "an observation append ending the repeat-guard run is the intended behaviour")** (those tokens are externally supplied, not sampled, so the run is not carried across them even though the sampler history, being all committed tokens, includes them); `RollbackTo(k)` restores exactly the run that stood at position k (recorded per position). The guard sees every sampled token, including the one a segment's own stop condition ends on |
| StopConditions, Logprobs, TopLogprobs | rejected with `NotSupportedException` at `CreateSession` (use the per-call stop condition, `CopyNextLogits`) |
| GenerationPromptSuffix, SavePointPrefix, Threading | ignored (prefix-cache and threading knobs; a session bypasses the generator's prefix caches) |

## Capacity

`maxContextTokens = 0` (default) starts the KV-cache at 4096 tokens (`TextGenerator.DefaultInitialContextTokens`, capped at the model maximum) and grows it with `IKvCache.TryGrowTo` (x2, up to the model's `MaxSequenceLength`) when a prefill, append or generated token needs the room; admission against free device memory is done by each cache's `TryGrowTo` (see the table below). If growth is refused (the cache cannot grow, device admission, ceiling): an append throws `InvalidOperationException`, a segment ends with `FinishReason.Length`, and a warning is traced. A positive `maxContextTokens` is a fixed capacity allocated at once; above the model maximum it throws `ArgumentOutOfRangeException`.

Growth per cache (`Growth_PastTheInitialCapacity_Works` runs every family on every backend, starting at 64 tokens and crossing it, and requires results bit-identical to a run with the whole window allocated up front):

| Backend | Cache | Growth |
|---|---|---|
| CPU | `SimpleKvCache` | `TryGrowTo` allocates the new buffers before freeing the old, so the transient peak is old + new. **Not admitted against free host memory** (an out-of-memory error propagates rather than being refused). Documented, not changed |
| Vulkan | `VulkanKvCache`, hybrid dense (`VulkanNemotronHKvCache`, lazy) | grows to the context window; a lazy cache allocates on demand and maps a device OOM to `DeviceMemoryAdmissionException` |
| Vulkan | MoE hybrid (`VulkanNemotronHKvCache`, eager) | grows to the context window (#1919 NEW-1: `growthLimit` was not passed, so a default session was silently capped at 4096). `TryGrowTo` first admits the growth against free resident capacity (capacity minus this process's live bytes minus other processes' GPU memory, beside `DOTLLM_CUDA_VRAM_RESERVE_MB`) and prints the numbers when it refuses; the model drops its descriptor caches when the buffer epoch moves |
| CUDA | `CudaHybridKvCacheHandle` (hybrid dense) | `canGrowTo` admits against free VRAM; storage grows keeping rows |
| CUDA | `CudaHybridKvCacheHandle` (MoE hybrid) | #1919 NEW-1: now supplies `canGrowTo` (new storage must fit in free VRAM beside the old, plus the reserve) and `EnsureF16KvCache` keeps the live rows on growth (it used to free and reset to length 0) |

## Provenance

`CacheProvenanceTag(ModelDigest, TokenizerRevision, Precision, ActiveModifiersDigest, KnowledgeSnapshotId)` is the identity the cached KV and
recurrent state were built under (`ActiveModifiersDigest.Compute` hashes overlays/adapters/LoRAs order-stably). When a `currentProvenance`
provider is given, *every* operation (including `RollbackTo`, `CanRollbackTo` and the probes) compares it with the creation tag and throws
`InvalidOperationException` naming exactly the differing fields; `ValidateProvenance(tag)` does the same explicitly. Stale state is never reused.

The tag's `LoraDigest` (#2143, empty by default) is the one field the engine checks itself: a session whose forwards apply a LoRA adapter (`CreateSession(...,
adapter)`, the lease overload, or a "base + adapter" variant's own adapter) must be opened with `tag.WithLora(adapter)` (the adapter's content digest,
`ModifierSetDigest.OfLora`), and a base session with an empty one; anything else is an `ArgumentException` before any state is allocated. A session opened with
`CreateSession(options, tag, LoraAdapterLease)` owns the lease and releases it last when it is disposed, so unloading the adapter from the registry mid-session
defers its disposal until then (see [LORA.md](LORA.md#design-decisions)).

## Rollback

| Model kind | `RollbackTo(k)` | Cost |
|---|---|---|
| Attention-only (Llama etc.) | any `0 <= k <= CurrentPosition`; `kv.Rollback(k-1)`, token k-1 re-forwarded for logits | one decode row |
| Recurrent (GDN hybrid) | only `0`, the current position, or a **recorded boundary** (`RollbackBoundaries`); state, KV and logits restored | no forward |
| Recurrent, no checkpoint support | only `0` or the current position | n/a |

Recurrent state is model-owned and has no position addressing, so at every pause the session stores a boundary record: position,
`CheckpointRecurrentState()` object, and a copy of the next-token logits. At most 16 boundaries (and a 1 GiB host/checkpoint budget) are kept,
oldest evicted. Unsupported rollbacks throw `NotSupportedException` and change nothing; a position outside `[0, CurrentPosition]` throws
`ArgumentOutOfRangeException`.

### KV-cache gating

The session cuts a KV-cache only if it declares an exact length cut: `SimpleKvCache`, `IPrefixReusableKvCache.CanTruncateTo`, or
`IKvLengthRollback.CanTruncateTo` (a length-only cache whose rows below the new length stay valid). Any other cache makes `RollbackTo`
refuse with `NotSupportedException` naming the cache type. Matrix (`GenerationSessionKvRollbackMatrixTests` pins it by type):

| Backend | Cache | Rollback | Notes |
|---|---|---|---|
| CPU | `SimpleKvCache` | yes | refuses where a compact sliding window already dropped rows |
| CPU | `QuantizedKvCache` | yes | windowed instance refuses cuts past its evicted region |
| CPU | `PagedKvCache`, `TurboQuantKvCache` | refused | no exact-cut declaration |
| CUDA | `CudaKvCache`, `CudaPagedKvCache` | yes | full history |
| CUDA | `CudaQuantizedKvCache` | yes | windowed + evicted rows: refuses (`CanTruncate`) |
| CUDA | `CudaHybridKvCacheHandle` (Qwen3 hybrid dense / MoE hybrid, Lfm2Moe) | yes (`IKvLengthRollback`) | length-only; the owning model shrinks its F16 cursor to the handle length on the next forward (`HybridKvLengthBookkeeping.SyncToCommitted`) |
| CUDA | `CudaNemotronHKvCache` | yes (`IKvLengthRollback`) | length-only bookkeeping |
| CUDA | `CudaTurboQuantKvCache`, pipeline / split / hybrid-device caches | refused | |
| Vulkan | `VulkanKvCache`, `VulkanQuantizedKvCache` | yes | |
| Vulkan | `VulkanNemotronHKvCache` (Qwen3 hybrid dense / MoE hybrid) | yes (`IKvLengthRollback`) | lowers the visible length; later writes overwrite |
| Vulkan | `VulkanTurboQuantKvCache`, `VulkanPipelineKvCache` | refused | |

## One session per recurrent model

Recurrent state is model-owned, so a second `CreateSession` on the same model (from any generator), or `TextGenerator.Generate*` on the
generator, throws while a session is open. Attention-only models have no such limit. `CreateSession` resets the model's recurrent state.

## Ownership and disposal

The session owns its KV-cache (allocated through the generator's `kvCacheFactory`) and every boundary checkpoint. `DisposeAsync` (idempotent)
disposes the KV-cache and all checkpoints, resets the model's recurrent state and detaches from the generator, after which a new session may open.
Checkpoints are pooled by the model (one spare) and released with it.

`DisposeAsync` is serialised with the one-operation guard: a dispose from another thread during an in-flight operation refuses new operations at once and performs the release when that operation ends (the returned task completes immediately), so no forward ever runs on freed buffers. The generator is detached even if a release step throws.

### Checkpoint budget and failures

`CreateSession(..., checkpointBudgetBytes)` bounds the recurrent-state checkpoints (plus a logits copy per boundary) a session holds; default 1 GiB, at most 16 boundaries. **On a GPU these are device memory (VRAM), not host RAM.** A checkpoint that fails (for example device admission) never throws after the segment committed: the oldest boundary is freed and the checkpoint retried once, otherwise the boundary is skipped (that position is not a rollback target, `SkippedBoundaries`) and a warning is traced.

## Prompt lookup in a session (#2317)

`CreateSession(..., promptLookup: PromptLookupOptions)` turns on greedy n-gram speculation inside `GenerateUntilBoundaryAsync`. Null inherits the `TextGenerator`'s configured `promptLookup`.

- **Explicit vs inherited.** An explicit request the session cannot run throws `NotSupportedException` at `CreateSession` (before any state is allocated); the inherited generator default is silently ignored there (said once on stderr) and the session decodes single-token. Greedy gate: `Temperature > 0`, or any stateful sampler feature (penalties, DRY, logit bias, custom processors, explicit sampler steps, thinking budget), decodes single-token, explicit or not. `IgnoreEos` / `MinTokens` are fine (stateless, and verified through the session's own `SamplerPipeline`).
- **Fail closed.** Refused: a model with per-sequence recurrent state (`RequiresPerSequenceState`; a rejected draft cannot be undone row by row), a `SpeculationSupport.RequestBlocker` case (quantized KV with an FP16 window, a declared `SpeculationBlocker` such as dense CUDA's #2085, a LoRA adapter on a target that does not claim `SupportsSpeculativeVerifyWithAdapter`), and a backend with `MaxAllRowLogitsLength < 2` after `TrySetAllRowLogitsLimit`. A backend that claims rows but returns fewer than `(drafts + 1) * vocab` elements has the verify forward undone (KV cut back to the pause) and the call throws; the session stays at its pause.
- **Round.** After the sampled token `t0` passes the stop conditions, the index proposes up to `DraftTokens` drafts; one forward over `[t0, drafts...]` returns a row per token. Row `i` is masked with the constraint **as it stands after batch token `i`**, sampled by the session's pipeline over the history prefix plain decoding would have had, and compared with draft `i+1`. Each accepted draft then goes through exactly the bookkeeping a sampled token gets (stop conditions, repeat guard, `IDecodingConstraint.Advance`). The constraint is never advanced over a draft before it is accepted (it has no rollback). Output is the plain greedy session's token for token, **up to batch-versus-single forward numerics**: the multi-row verify forward and the one-token decode can differ in the last ULPs, so a near-tie can flip a token (see #2085; the tests tolerate this only for the pending logits, and their fixtures have no near-ties).
- **Terminal constraint.** After t0 and after each accepted draft the round checks `ConstraintIsTerminal` exactly as the plain loop does before every sample, so a satisfied constraint ends the segment `ConstraintComplete` even when the next draft is an EOS-like token.
- **Growth.** A KV growth refusal below the ceiling is latched for the rest of the speculation (reset by a rollback), not retried every round.
- **Pending logits.** The row after the last committed token becomes the next-token logits at `CurrentPosition`; the KV is cut to `CurrentPosition`. An EOS-like stop token that was accepted as a draft is not committed, and the row that predicted it stays pending, as in plain decoding.
- **Index.** Mirrors the committed history (prompt, sampled and observation tokens alike) and is rebuilt after any rollback or failed round, so drafts never come from discarded tokens.
- `LookupRounds` / `LookupDraftedTokens` / `LookupAcceptedTokens` count what ran. Tests: `GenerationSessionPromptLookupTests` (CPU), `PromptLookup_*` in `GenerationSessionBackendSuite` (every backend; the model's own output never repeats, so an oracle draft source with planted errors drives accept and reject). Vulkan and CUDA (ZLUDA, with `DOTLLM_CUDA_SPECULATION=1`) run them; dense CUDA refuses by default (#2085).

## Known limits

- **Sampler RNG is not rewound by a rollback** (M-2): seeded stochastic sampling uses a sequential `Random`, so a continuation after `RollbackTo` differs from the original run and from a fresh session. Only `GumbelSampling` is position-seeded; use it for sessions that roll back.
- **The segment detokenizer is new per segment** (M-4): a UTF-8 character split across a pause decodes as U+FFFD in both segments' `Text`, and stop strings cannot span segments. `TokenIds` are authoritative.
- **Model-attached modifiers are not rolled back** (M-8): a stateful `IResidualModifier` (for example one counting consecutive triggers) keeps its state across `RollbackTo`.
- **A forgotten dispose** (M-3) keeps a recurrent model locked to the session until the model is collected; `CreateSession` then throws naming the cause. Always dispose.
- **Provenance is caller-asserted** (M-5): the tag is compared, never derived from the model. Prefix-cache provenance stays with #1915; a session bypasses the generator's prefix caches.
- `StopResult.StopInclude` reports `FinishReason.Length` (mirrors `TextGenerator`; see `GenerationSegmentResult`).

## Backend status

| Backend | Families | Status |
|---|---|---|
| CPU | Llama, Qwen3 hybrid dense, Qwen3 MoE hybrid | all session tests run and pass |
| Vulkan | same three | `GenerationSessionVulkanTests` run and pass on the Strix Halo box (incl. a device-memory leak check across sessions) |
| CUDA | same three | `GenerationSessionCudaTests` **run 2026-11-24 on the framework RTX 3060** at the merged head: the session suites (`GenerationSessionCudaTests` plus the tap and guard tests) ran 120 tests, **111 passed, 8 skipped, 1 failed**; the one failure and the rollback confounds (`UnsetHook_IsInert`, path-matched control) were fixed afterwards (see the PR #1931 comments). The CUDA mutants died: MoE restore skipped, the 0-ULP arm on all three families, hook-not-called. The Growth test (NEW-1) is written and compiles; its CUDA run is pending. `CudaQwen3MoeHybridTransformerModel` gained `CheckpointRecurrentState` / `RestoreRecurrentState` / `RecurrentStateCheckpointBytes` for this (#1919); before, the session refused every rollback on that model |

The same assertions (`GenerationSessionBackendSuite`) run on every backend. The logit tolerance versus a fresh prefill is **derived, not fixed** (James 2026-11-22, consistent with #1928), and its control does **not** run through the code under test: it is raw `IModel.Forward` on a fresh cache from the generator's KV factory. Arms, against one batched prefill of the same tokens: (1) a genuine **1-ULP arm**, one instrument on every backend (`ResidualUlpArm`): every element of the LAST token's residual row moves one ULP away from zero in the residual's storage dtype (F32; F16 on the CUDA dense model) after layer 0, through each backend's PostLayer seam (`IResidualModifierHost` on CPU; `IVulkanResidualModifierHost` on all three Vulkan models; `ICudaResidualModifierHost` on the three CUDA models, where a set modifier bypasses the decode graphs; the unset cost is a null check per layer). The Vulkan perturber is a bit-pattern +1 shader (`residual_ulp_nudge_f32`), the CUDA one syncs and edits the row from the host. Token 0 is not used: its nudge is absorbed on Vulkan. The arm must move at least one logit BITWISE on every backend and family, or the control is inert; (2) the prefill-vs-decode path split (prefill of half, the rest one row at a time). **The bound is k = 2 x the 1-ULP arm's max abs diff ONLY** (James 2026-11-24; the control is one realisation of the noise, the compared pair another), on every backend, with no floor: bit-exact when the arm is exactly 0. Arm (2), the prefill-vs-decode split, is a **reported diagnostic** (printed as `[session-control] ... prefill-vs-decode(diagnostic, not in bound)=` and appended to `DOTLLM_SESSION_CONTROL_LOG`), not part of the bound; a control above 1e-1 fails the run as a broken instrument. Exactness of an attention rollback is asserted separately against a path-matched oracle (prefill k-1 tokens then append one) at k=2 x the same 1-ULP arm, no floor (the 5e-4 CPU floor of 2026-11-23 is removed), and a recurrent rollback must restore the logits captured at the boundary bit-exactly and decode one further token like the oracle within the derived bound.
