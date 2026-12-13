namespace DotLLM.Core.Lora;

/// <summary>
/// Pins a recurrent sequence state (SSM / token-shift / angle buffers) to the LoRA adapter, or the base model, that advanced it (#2143). Recurrent state computed
/// under one adapter is conditioned on it: continuing it under a different adapter, or under none, would silently produce text from a blend of two models. A state is
/// bound at its first advance and unbound by <see cref="Reset"/>; <see cref="Bind"/> on a bound state with a different adapter throws. Identity is the adapter's concrete
/// instance plus its effective <c>alpha</c> (so a <see cref="ScaledLoraAdapter"/> re-wrapped per request around the same adapter with the same weight is the same identity,
/// while a different blend weight is not).
/// </summary>
public sealed class RecurrentAdapterBinding
{
    private bool _bound;
    private ILoraAdapter? _inner;
    private float _alpha;

    /// <summary>True once the state has advanced since the last <see cref="Reset"/>.</summary>
    public bool IsBound => _bound;

    /// <summary>Records <paramref name="adapter"/> (null = the base model) as the owner of the state, or throws when the state is already owned by something else.</summary>
    /// <param name="adapter">The adapter of the forward about to advance the state, or null.</param>
    /// <param name="stateName">Name for the message.</param>
    /// <exception cref="InvalidOperationException">The state was advanced under a different adapter (or the base model).</exception>
    public void Bind(ILoraAdapter? adapter, string stateName)
    {
        var (inner, alpha) = Identity(adapter);
        if (!_bound)
        {
            _bound = true; _inner = inner; _alpha = alpha;
            return;
        }
        RequireSame(_inner, _alpha, inner, alpha, stateName);
    }

    /// <summary>The check <see cref="Bind"/> makes, without recording anything: throws when <paramref name="adapter"/> could not continue this state.</summary>
    /// <param name="adapter">The adapter (null = the base model).</param>
    /// <param name="stateName">Name for the message.</param>
    /// <exception cref="InvalidOperationException">The state was advanced under a different adapter (or the base model).</exception>
    public void RequireCanBind(ILoraAdapter? adapter, string stateName)
    {
        if (!_bound) return;
        var (inner, alpha) = Identity(adapter);
        RequireSame(_inner, _alpha, inner, alpha, stateName);
    }

    /// <summary>
    /// Whole-batch admission (#2164 review): checks, before ANY request of a batch runs, that every state of the batch can be bound to its request's adapter, including a
    /// state that appears twice (the first request would bind it, so the second must agree). Records nothing: a refusal leaves every state as it was.
    /// </summary>
    /// <param name="uses">Per request: the state's binding (null for an ephemeral state), the adapter that will advance it (null = the base model, including a zero-scale
    /// adapter that runs the base forward), and a name for the message.</param>
    /// <exception cref="InvalidOperationException">Some state cannot be continued by its request.</exception>
    public static void RequireBatch(IEnumerable<(RecurrentAdapterBinding? Binding, ILoraAdapter? Adapter, string StateName)> uses)
    {
        var pending = new Dictionary<RecurrentAdapterBinding, (ILoraAdapter? Inner, float Alpha)>(ReferenceEqualityComparer.Instance);
        foreach (var (binding, adapter, name) in uses)
        {
            if (binding is null) continue;
            var id = Identity(adapter);
            if (pending.TryGetValue(binding, out var first)) RequireSame(first.Inner, first.Alpha, id.Inner, id.Alpha, name);
            else { binding.RequireCanBind(adapter, name); pending[binding] = id; }
        }
    }

    private static (ILoraAdapter? Inner, float Alpha) Identity(ILoraAdapter? adapter)
    {
        ILoraAdapter? inner = adapter;
        while (inner is ScaledLoraAdapter scaled) inner = scaled.Inner;
        return (inner, adapter?.Alpha ?? 0f);
    }

    private static void RequireSame(ILoraAdapter? boundInner, float boundAlpha, ILoraAdapter? inner, float alpha, string stateName)
    {
        if (ReferenceEquals(boundInner, inner) && boundAlpha == alpha) return;
        throw new InvalidOperationException(
            $"{stateName} was advanced under {Describe(boundInner)} and cannot be continued under {Describe(inner)}: recurrent state computed under one LoRA adapter must never be reused by another adapter or by the base model. "
            + "Reset the state (a new sequence) or use a per-sequence state.");
    }

    /// <summary>
    /// Makes this binding a copy of <paramref name="source"/>: a state whose contents are copied from another (a clone, a checkpoint restore) inherits the owner of those
    /// contents, so a clone of an adapter-advanced state can never be continued by the base model or another adapter.
    /// </summary>
    /// <param name="source">The binding of the state the contents came from.</param>
    public void CopyFrom(RecurrentAdapterBinding source)
    {
        ArgumentNullException.ThrowIfNull(source);
        _bound = source._bound; _inner = source._inner; _alpha = source._alpha;
    }

    /// <summary>The identity the state is bound to, for tests: (bound, unwrapped adapter or null for the base model, effective alpha).</summary>
    public (bool Bound, ILoraAdapter? Adapter, float Alpha) Owner => (_bound, _inner, _alpha);

    /// <summary>Unbinds the state (a new sequence starts).</summary>
    public void Reset() { _bound = false; _inner = null; _alpha = 0f; }

    private static string Describe(ILoraAdapter? a) => a is null ? "the base model" : $"LoRA '{a.Name}'";
}
