using System.Runtime.CompilerServices;

namespace DotLLM.Core.Lora;

/// <summary>
/// Records which adapter (or none) produced the contents of a sequence-scoped holder: a recurrent state or a KV cache (#2199, epic #2143). Both are adapter-dependent
/// (the short-conv history is the adapter-projected B*X of the preceding tokens, the cached K/V come from adapted q/k/v), so a holder that already carries history must not
/// be continued under another adapter or under the base model. Held weakly by reference; a holder that was never bound is unowned (the first bind claims it).
/// </summary>
public static class LoraOwnership
{
    private sealed class Box { public object? Owner; }
    private static readonly ConditionalWeakTable<object, Box> s_owners = new();

    /// <summary>
    /// Binds <paramref name="holder"/> to <paramref name="adapter"/> (null = base). When it is already bound to a different owner: continuing it
    /// (<paramref name="continuing"/> and <paramref name="hasHistory"/>) throws <see cref="LoraStateConflictException"/>; otherwise the old history is stale and the call returns true
    /// (a recurrent state must be reset by the caller; a KV cache is simply overwritten from position 0).
    /// </summary>
    /// <param name="holder">The state or cache.</param>
    /// <param name="adapter">The adapter of the forward about to run, or null.</param>
    /// <param name="continuing">The forward continues a sequence (position greater than 0).</param>
    /// <param name="hasHistory">The holder currently holds history (a KV cache with a non-zero length; a state is always taken to).</param>
    /// <param name="what">Holder description for the message.</param>
    /// <returns>True when the holder held another owner's stale history and the forward restarts the sequence.</returns>
    public static bool Bind(object holder, object? adapter, bool continuing, bool hasHistory, string what)
    {
        ArgumentNullException.ThrowIfNull(holder);
        var box = s_owners.GetValue(holder, static _ => new Box { Owner = Unbound });
        object? owner = box.Owner;
        bool stale = !ReferenceEquals(owner, Unbound) && !ReferenceEquals(owner, adapter);
        if (stale && continuing && hasHistory) throw Conflict(owner, adapter, what);
        box.Owner = adapter;
        return stale;
    }

    /// <summary>
    /// The identity a forward under <paramref name="adapter"/> binds a sequence state to: the adapter, or <c>null</c> (the base model) when it is null, has no entries, or every site is at scale 0 (those forwards run
    /// the exact base kernels, so the state they advance is the base model's).
    /// </summary>
    public static ILoraAdapter? LiveOrNull(ILoraAdapter? adapter)
    {
        if (adapter is null || adapter.EnumerateWeights() is not { } entries) return null;
        foreach (var (_, _, _, w) in entries)
            if (adapter.ScaleFor(in w) != 0f) return adapter;
        return null;
    }

    /// <summary>
    /// The check <see cref="Bind"/> makes, without recording anything (a whole batch is admitted before any request runs, so a refusal leaves every holder as it was):
    /// throws <see cref="LoraStateConflictException"/> when <paramref name="holder"/> carries another owner's history that the forward would continue.
    /// </summary>
    /// <param name="holder">The state or cache.</param>
    /// <param name="adapter">The adapter of the forward about to run, or null.</param>
    /// <param name="continuing">The forward continues a sequence (position greater than 0).</param>
    /// <param name="hasHistory">The holder currently holds history.</param>
    /// <param name="what">Holder description for the message.</param>
    public static void RequireCanBind(object holder, object? adapter, bool continuing, bool hasHistory, string what)
    {
        ArgumentNullException.ThrowIfNull(holder);
        if (!continuing || !hasHistory || !s_owners.TryGetValue(holder, out var box)) return;
        object? owner = box.Owner;
        if (!ReferenceEquals(owner, Unbound) && !ReferenceEquals(owner, adapter)) throw Conflict(owner, adapter, what);
    }

    private static LoraStateConflictException Conflict(object? owner, object? adapter, string what)
        => new($"The {what} belongs to {(owner is null ? "the base model" : "another LoRA adapter")} and cannot be continued under {(adapter is null ? "the base model" : "this LoRA adapter")}: "
            + "sequence state is never shared across adapters. Start a new sequence (position 0) or use a fresh state.");

    /// <summary>Forgets the owner of <paramref name="holder"/> (it was reset or emptied).</summary>
    public static void Clear(object holder) => s_owners.Remove(holder);

    /// <summary>Copies the owner of <paramref name="source"/> onto <paramref name="destination"/> (clone, checkpoint restore, prefix snapshot restore).</summary>
    public static void Copy(object source, object destination)
    {
        if (ReferenceEquals(source, destination)) return;
        if (s_owners.TryGetValue(source, out var box)) s_owners.AddOrUpdate(destination, new Box { Owner = box.Owner });
        else s_owners.Remove(destination);
    }

    /// <summary>Test seam: whether <paramref name="holder"/> is bound, and to what.</summary>
    public static (bool Bound, object? Owner) Get(object holder)
        => s_owners.TryGetValue(holder, out var box) && !ReferenceEquals(box.Owner, Unbound) ? (true, box.Owner) : (false, null);

    private static readonly object Unbound = new();
}
