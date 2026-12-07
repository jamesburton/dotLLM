using DotLLM.Core.Attention;
using DotLLM.Core.Models;

namespace DotLLM.Engine;

/// <summary>
/// When draft-model and prompt-lookup speculation cannot keep greedy output equal to plain decode (#2030). A rejected draft is
/// undone by cutting the KV-cache length (plus a recurrent checkpoint where the model has one). A LoRA adapter blocks only a target that does not claim
/// <see cref="IModel.SupportsSpeculativeVerifyWithAdapter"/> (#2143): on one that does, the verify and replay forwards run the adapter-applied target, so
/// accepted tokens equal plain decode of that target, and the draft model stays the base model (worse drafts cost acceptance, never correctness).
/// Anything the rollback does not cover must decode without speculation.
/// </summary>
public static class SpeculationSupport
{
    /// <summary>Why this target can never speculate, or null.</summary>
    /// <param name="target">The model that verifies drafts.</param>
    /// <returns>The reason, or null.</returns>
    public static string? TargetBlocker(IModel target)
    {
        ArgumentNullException.ThrowIfNull(target);
        if (target.SpeculationBlocker is { } declared) return declared;
        return target.RequiresPerSequenceState && !target.SupportsRecurrentStateCheckpoint
            ? $"{target.GetType().Name} keeps sequence state it cannot checkpoint, so a rejected draft could not be undone"
            : null;
    }

    /// <summary>Why this request cannot speculate, or null.</summary>
    /// <param name="target">The model that verifies drafts.</param>
    /// <param name="kvCache">The request's target KV-cache.</param>
    /// <param name="hasAdapter">True when the request carries a LoRA adapter.</param>
    /// <returns>The reason, or null.</returns>
    public static string? RequestBlocker(IModel target, IKvCache kvCache, bool hasAdapter)
    {
        if (TargetBlocker(target) is { } blocker) return blocker;
        if (hasAdapter && AdapterBlocker(target) is { } adapterBlocker) return adapterBlocker;
        // Rows pushed out of the FP16 window are quantized in place; cutting the length does not bring them back.
        return kvCache is IQuantizedKvCache { WindowCapacity: > 0 }
            ? "a quantized KV-cache with an FP16 window cannot be rolled back once rows have left the window"
            : null;
    }

    /// <summary>Why draft-model / prompt-lookup speculation cannot run under a LoRA adapter on this target, or null (#2143).</summary>
    /// <param name="target">The model that verifies drafts.</param>
    /// <returns>The reason, or null.</returns>
    public static string? AdapterBlocker(IModel target)
    {
        ArgumentNullException.ThrowIfNull(target);
        return target.SupportsSpeculativeVerifyWithAdapter
            ? null
            : $"{target.GetType().Name} does not declare that its speculative verify forwards apply a LoRA adapter (IModel.SupportsSpeculativeVerifyWithAdapter)";
    }

    /// <summary>Why MTP / DFlash self-speculation cannot run under a LoRA adapter on this target, or null (#2143).</summary>
    /// <param name="target">The model that verifies drafts.</param>
    /// <returns>The reason, or null.</returns>
    public static string? MtpAdapterBlocker(IModel target)
    {
        ArgumentNullException.ThrowIfNull(target);
        return target.SupportsMtpWithAdapter
            ? null
            : $"{target.GetType().Name} does not declare that its MTP/DFlash verify forwards apply a LoRA adapter (IModel.SupportsMtpWithAdapter)";
    }
}
