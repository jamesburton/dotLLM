using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// Thrown when a LoRA adapter is handed to a model that does not apply one (#2108). The alternative
/// was to run the base model and silently ignore the adapter, which returns plausible text from the
/// wrong model. Engine, server and CLI map this to a clear error (HTTP 400, code
/// <see cref="ErrorCode"/>) instead of a stack trace.
/// </summary>
public sealed class LoraNotSupportedException : NotSupportedException
{
    /// <summary>Stable machine-readable error code surfaced on the wire (<c>error.code</c>).</summary>
    public const string ErrorCode = "lora_not_supported";

    /// <summary>Creates the refusal with a complete message (an adapter the model accepts in principle but cannot apply as given).</summary>
    /// <param name="message">The full message; it names what is unsupported.</param>
    public LoraNotSupportedException(string message) : base(message)
    {
    }

    /// <summary>Creates the refusal for <paramref name="modelType"/>.</summary>
    /// <param name="modelType">The concrete model type that refuses the adapter.</param>
    /// <param name="detail">Optional extra context (the reason this configuration cannot apply it).</param>
    public LoraNotSupportedException(Type modelType, string? detail = null)
        : base($"{modelType.Name} does not support LoRA adapters; it would run the base model and silently ignore the adapter. "
               + (detail is null ? "" : detail.TrimEnd() + " ")
               + "Remove --lora / lora_adapter, or use a model that supports runtime LoRA (see the LoRA support matrix in docs/LORA.md).")
    {
    }
}

/// <summary>Up-front LoRA admission shared by the engine, the server and the CLI (#2108).</summary>
public static class LoraAdmission
{
    /// <summary>
    /// Throws <see cref="LoraNotSupportedException"/> when <paramref name="adapter"/> is non-null and
    /// <paramref name="model"/> does not report <see cref="IModel.SupportsRuntimeLora"/>. A null adapter
    /// always passes. This runs BEFORE any prefill, so a refusal never leaves a half-advanced KV cache.
    /// </summary>
    /// <param name="model">The model that will run the request.</param>
    /// <param name="adapter">The requested adapter, or null for the base model.</param>
    public static void EnsureSupported(IModel? model, ILoraAdapter? adapter)
    {
        if (adapter is null || model is null) return;
        if (!model.SupportsRuntimeLora) throw new LoraNotSupportedException(model.GetType());
        LoraQkRowOrders.RequireMatches(model.Config, adapter);   // q/k rows in the base's order, or the delta lands on the wrong rows (#2200)
        LoraDora.RequireSupported(model, adapter);   // DoRA is not additive: a model that does not apply the per-output scale refuses it (#2171)
        model.RequireAdapterAcceptable(adapter);   // per-adapter sites / shapes: an adapter the model cannot apply WHOLE is refused here, before prefill
    }
}

/// <summary>
/// Thrown when a recurrent state or KV cache that holds one adapter's (or the base model's) history is continued under another (#2167, #2199). Sequence state is never shared across adapters;
/// the server maps this to a client error (HTTP 400, code <see cref="ErrorCode"/>), not a 500.
/// </summary>
public sealed class LoraStateConflictException : InvalidOperationException
{
    /// <summary>Stable machine-readable error code surfaced on the wire (<c>error.code</c>).</summary>
    public const string ErrorCode = "lora_state_conflict";

    /// <summary>Creates the conflict with a complete message.</summary>
    /// <param name="message">What owns the state and what tried to continue it.</param>
    public LoraStateConflictException(string message) : base(message)
    {
    }
}
