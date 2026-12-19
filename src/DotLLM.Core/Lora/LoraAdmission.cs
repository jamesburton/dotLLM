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
    /// Every entry of <paramref name="adapter"/> for whole-adapter validation (#2401). Admission validates the adapter the caller loaded; a validator that is handed something it
    /// cannot see in full must refuse, never pass quietly. Two silent-pass shapes existed: a validator that returned early for any adapter that was not a concrete
    /// <see cref="LoraAdapter"/> (qwen4exp, #2384), and hosts that wrapped the adapter in a narrowing view (<see cref="LayerWindowLoraAdapter"/> drops every entry outside its
    /// window, so an out-of-range layer was never seen; a DoRA-free view hides DoRA). Seeing through a narrowing view is impossible (the dropped entries are gone), so the
    /// structural choice is to refuse such a view and an adapter that cannot enumerate, naming the host, and to have every host pass the real adapter. Faithful views
    /// (<see cref="ScaledLoraAdapter"/>) enumerate every entry and are accepted.
    /// </summary>
    /// <param name="adapter">The adapter being admitted.</param>
    /// <param name="host">Host / model name for the refusal.</param>
    /// <returns>All entries (layer, projection, region, weights).</returns>
    /// <exception cref="LoraNotSupportedException"><paramref name="adapter"/> (or a view in its chain) hides entries or properties from admission, or cannot enumerate.</exception>
    public static IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)> RequireEnumerable(ILoraAdapter adapter, string host)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        RequireWhole(adapter, host);
        return adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}': {host} needs an enumerable adapter so every target can be validated before compute.");
    }

    /// <summary>Refuses a narrowing view anywhere in <paramref name="adapter"/>'s view chain (see <see cref="ILoraAdapterView.NarrowsAdmission"/>).</summary>
    /// <param name="adapter">The adapter being admitted.</param>
    /// <param name="host">Host / model name for the refusal.</param>
    /// <exception cref="LoraNotSupportedException">A view in the chain narrows what admission can see.</exception>
    public static void RequireWhole(ILoraAdapter adapter, string host)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        for (var a = adapter; a is ILoraAdapterView view; a = view.Inner)
            if (view.NarrowsAdmission)
                throw new LoraNotSupportedException(
                    $"LoRA adapter '{adapter.Name}': {host} was asked to validate through a {view.GetType().Name}, which hides entries or properties from admission "
                    + "(an out-of-range layer or a DoRA magnitude would pass unseen). Admission validates the adapter as loaded; pass the real adapter.");
    }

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
        if (VisionLoraSites.IsVisionOnly(adapter))
        {
            // Nothing for the text graph to apply (the engine runs it without the adapter): any image-input model serves it, applying text adapters or not.
            // The INSTANCE must take images as configured (EnsureImagesSupported), not just implement the interface: a generic dense host implements it for every architecture,
            // and an adapter admitted there would silently do nothing (#2439 review).
            var (vi, vs, _) = adapter.EnumerateVisionWeights()[0];
            string site = VisionLoraSites.TensorName(vi, vs);
            if (model is not DotLLM.Core.Vision.IImageInputModel imageModel)
                throw new LoraNotSupportedException(
                    $"LoRA adapter '{adapter.Name}' targets the vision tower / projector ({site}, ...) but {model.GetType().Name} takes no image input.");
            try { imageModel.EnsureImagesSupported(); }
            catch (NotSupportedException ex)
            {
                throw new LoraNotSupportedException(
                    $"LoRA adapter '{adapter.Name}' targets the vision tower / projector ({site}, ...) but this {model.GetType().Name} cannot take image input as configured: {ex.Message}");
            }
            return;
        }
        if (!model.SupportsRuntimeLora) throw new LoraNotSupportedException(model.GetType());
        LoraQkRowOrders.RequireMatches(model.Config, adapter);   // q/k rows in the base's order, or the delta lands on the wrong rows (#2200)
        LoraDora.RequireSupported(model, adapter);   // DoRA is not additive: a model that does not apply the per-output scale refuses it (#2171)
        // Vision-tower / projector factors (#2170) can only be applied by a model that takes images and applies adapters on the image path; any other model
        // would answer from the base tower, so it is refused naming the first site.
        if (VisionLoraSites.HasVision(adapter) && model is not DotLLM.Core.Vision.IImageInputModel { SupportsImageLora: true })
        {
            var (index, site, _) = adapter.EnumerateVisionWeights()[0];
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' targets the vision tower / projector ({VisionLoraSites.TensorName(index, site)}, ...) but {model.GetType().Name} has no image input that applies an adapter.");
        }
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
