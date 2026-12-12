using DotLLM.Core.Configuration;
using DotLLM.Core.Constraints;

namespace DotLLM.Engine;

/// <summary>
/// An inference request submitted to the scheduler.
/// </summary>
public record InferenceRequest
{
    /// <summary>Input token IDs (prompt).</summary>
    public required int[] TokenIds { get; init; }

    /// <summary>Inference options (temperature, top-K, etc.).</summary>
    public InferenceOptions Options { get; init; } = new();

    /// <summary>Optional decoding constraint for structured output.</summary>
    public IDecodingConstraint? Constraint { get; init; }

    /// <summary>Request priority for scheduling.</summary>
    public RequestPriority Priority { get; init; } = RequestPriority.Normal;

    /// <summary>Optional LoRA adapter ID to use for this request.</summary>
    public string? AdapterId { get; init; }

    /// <summary>
    /// The resolved LoRA adapter this request runs with (#2143), or <see langword="null"/> for the base model. The scheduler admits it against the model before the
    /// request is queued, carries it on every forward of this sequence (prefill, decode, preemption recompute), groups a mixed batch by adapter, and keeps the sequence
    /// out of every prefix cache (the caches are keyed by tokens only).
    /// </summary>
    public DotLLM.Core.Lora.ILoraAdapter? Adapter { get; init; }

    /// <summary>
    /// The caller's lease on <see cref="Adapter"/> (#2143), or <see langword="null"/> when the caller owns the adapter outright (the CLI, a test).
    /// The caller keeps owning it and must hold it while it calls <c>Submit</c>; the scheduler takes its OWN lease from it there
    /// (<see cref="DotLLM.Core.Lora.LoraAdapterLease.Share"/>) and releases that one on its own thread when it retires the sequence (completion,
    /// every failure path, a cancellation sweep, its disposal, or a refusal at <c>Submit</c>), never from the caller's cancellation callback:
    /// a cancelled request's task can complete while its sequence is still inside a forward. Preemption keeps it; a prefill/decode handoff
    /// moves it with the sequence. When set, <see cref="Adapter"/> must be null (it then defaults to the lease's adapter) or the same object.
    /// </summary>
    public DotLLM.Core.Lora.LoraAdapterLease? AdapterLease { get; init; }

    /// <summary>
    /// Optional fairness identity (typically the resolved API key) used for per-key admission fairness
    /// when <see cref="DotLLM.Engine.Scheduler.ContinuousBatchSchedulerOptions.EnableFairness"/> is set.
    /// <see langword="null"/> shares a single "anonymous" fairness bucket. Ignored when fairness is off.
    /// </summary>
    public string? ApiKey { get; init; }
}
