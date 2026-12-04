using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// DoRA (weight-decomposed LoRA, PEFT <c>use_dora=true</c>) admission (#2171, part of #2143).
/// </summary>
/// <remarks>
/// DoRA's effective weight is <c>W' = m * (W0 + s*B*A) / ||W0 + s*B*A||</c> (norm per output row), so at runtime
/// <c>y = g (.) (W0 x + s B A x) + b</c> with <c>g = m / ||W0 + s*B*A||</c>. It is NOT additive: a host that adds the LoRA
/// delta and stops would silently run the wrong model. Until a host applies the per-output scale <c>g</c> it refuses a
/// DoRA adapter by name through <see cref="RequireNone"/> (the no-silent-drop rule of #2108); only the dense CPU
/// <c>TransformerModel</c> declares <see cref="IModel.SupportsDoraLora"/>.
/// </remarks>
public static class LoraDora
{
    /// <summary>
    /// Throws <see cref="LoraNotSupportedException"/>, naming DoRA and <paramref name="host"/>, when
    /// <paramref name="adapter"/> carries DoRA magnitude vectors. Call from every host, uploader or composer that does not apply them.
    /// </summary>
    /// <param name="adapter">The adapter being admitted.</param>
    /// <param name="host">Human-readable name of the component that cannot apply DoRA.</param>
    public static void RequireNone(ILoraAdapter adapter, string host)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        if (adapter.HasDora)
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' is a DoRA adapter (use_dora=true, per-output magnitude vectors) and {host} does not apply DoRA yet: "
                + "it would run the adapter as plain LoRA and silently return the wrong model. DoRA runs on the dense CPU TransformerModel "
                + "(attention and dense FFN sites); GPU, MoE, MLA and hybrid hosts are tracked under #2143. Use a plain LoRA adapter or merge the DoRA adapter offline.");
    }

    /// <summary>The model-level form of <see cref="RequireNone"/>: refuses a DoRA adapter unless <paramref name="model"/> declares <see cref="IModel.SupportsDoraLora"/>.</summary>
    /// <param name="model">The model that would run the adapter.</param>
    /// <param name="adapter">The adapter.</param>
    public static void RequireSupported(IModel model, ILoraAdapter adapter)
    {
        if (!model.SupportsDoraLora) RequireNone(adapter, model.GetType().Name);
    }
}
