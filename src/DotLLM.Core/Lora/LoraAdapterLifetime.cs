using System.Collections.Concurrent;
using System.Runtime.CompilerServices;

namespace DotLLM.Core.Lora;

/// <summary>
/// An adapter that is a view of another one and shares its factors (a blend weight, a per-device layer window): disposing the inner adapter frees what
/// this view reads. State keyed on a view must go when the INNER adapter is released (#2143), which <see cref="LoraAdapterLifetime"/> sees through
/// <see cref="LoraAdapterLifetime.Unwrap"/>.
/// </summary>
public interface ILoraAdapterView : ILoraAdapter
{
    /// <summary>The adapter whose factors this view reads.</summary>
    ILoraAdapter Inner { get; }

    /// <summary>
    /// True when this view hides entries or properties that an admission validator must see (a layer window drops the entries outside it, a DoRA-free view reports no DoRA).
    /// <see cref="LoraAdmission"/> refuses such a view (#2401). A view that enumerates every entry faithfully (a blend weight) leaves this false.
    /// </summary>
    bool NarrowsAdmission => false;
}

/// <summary>
/// Tells whoever keeps state keyed on an adapter (a backend's staged device factors, a generator's recurrent prefix partition) that the adapter
/// is being disposed (#2143). <see cref="LoraAdapterRegistry"/> calls <see cref="NotifyReleased"/> once, just before it disposes an adapter
/// whose last lease was released. A holder registers an <see cref="LoraReleaseInbox"/> per adapter it keys state on and drains the inbox on
/// its own thread (a model at its next forward, a generator under its gate): the notification itself runs on whichever thread released the
/// last lease, where touching device memory or a cache would race a forward running on another adapter.
/// </summary>
/// <remarks>
/// A holder may key its state on a VIEW of the released adapter (<see cref="ScaledLoraAdapter"/>, a layer window, any <see cref="ILoraAdapterView"/>):
/// <see cref="Watch"/> registers it under the adapter the view unwraps to (the registry's instance), and <see cref="NotifyReleased"/> posts the object
/// the holder watched, so the holder's own reference comparisons find it.
/// </remarks>
public static class LoraAdapterLifetime
{
    // Keyed on the unwrapped adapter. The adapter keeps its watcher entries alive (they are tiny); an inbox does not keep its owner (a model) alive.
    private static readonly ConditionalWeakTable<ILoraAdapter, List<(WeakReference<LoraReleaseInbox> Inbox, ILoraAdapter Watched)>> s_watchers = new();

    /// <summary>
    /// Raised by <see cref="NotifyReleased"/> after the inboxes were posted, on the releasing thread (#2143). A host that owns models (the server) uses it
    /// to schedule <see cref="Models.IModel.DrainReleasedLoraAdapters"/> under the model's own gate, so an idle model frees a released adapter's device
    /// copy without waiting for its next forward. Handlers must not block and must not touch a model here.
    /// </summary>
    public static event Action<ILoraAdapter>? Released;

    /// <summary>The adapter whose factors <paramref name="adapter"/> reads: itself, or the innermost adapter behind its <see cref="ILoraAdapterView"/> wrappers.</summary>
    /// <param name="adapter">An adapter or a view of one.</param>
    /// <returns>The innermost adapter.</returns>
    public static ILoraAdapter Unwrap(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        while (adapter is ILoraAdapterView view) adapter = view.Inner;
        return adapter;
    }

    /// <summary>True when <paramref name="a"/> and <paramref name="b"/> read the same adapter's factors (either may be a view).</summary>
    /// <param name="a">An adapter, a view, or null.</param>
    /// <param name="b">An adapter, a view, or null.</param>
    /// <returns>False when either is null.</returns>
    public static bool SameAdapter(ILoraAdapter? a, ILoraAdapter? b) =>
        a is not null && b is not null && ReferenceEquals(Unwrap(a), Unwrap(b));

    /// <summary>
    /// Registers <paramref name="inbox"/> to receive <paramref name="adapter"/> (the object passed here, a view or not) when the adapter it unwraps to is
    /// released. Idempotent per pair.
    /// </summary>
    /// <param name="adapter">The adapter, or a view of it.</param>
    /// <param name="inbox">The inbox.</param>
    public static void Watch(ILoraAdapter adapter, LoraReleaseInbox inbox)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        ArgumentNullException.ThrowIfNull(inbox);
        var list = s_watchers.GetValue(Unwrap(adapter), static _ => []);
        lock (list)
        {
            list.RemoveAll(w => !w.Inbox.TryGetTarget(out _));
            foreach (var w in list)
                if (w.Inbox.TryGetTarget(out var existing) && ReferenceEquals(existing, inbox) && ReferenceEquals(w.Watched, adapter)) return;
            list.Add((new WeakReference<LoraReleaseInbox>(inbox), adapter));
        }
    }

    /// <summary>
    /// Posts, to every live inbox watching <paramref name="adapter"/> or a view of it, the object that inbox watched, then forgets them. Call once, before
    /// the adapter is disposed.
    /// </summary>
    /// <param name="adapter">The adapter being released (a view is unwrapped first).</param>
    public static void NotifyReleased(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        var key = Unwrap(adapter);
        if (!s_watchers.TryGetValue(key, out var list)) return;
        (LoraReleaseInbox Inbox, ILoraAdapter Watched)[] targets;
        lock (list)
        {
            targets = list.Select(w => w.Inbox.TryGetTarget(out var t) ? (t, w.Watched) : default).Where(x => x.Item1 is not null).ToArray()!;
            list.Clear();
        }
        s_watchers.Remove(key);
        foreach (var (inbox, watched) in targets) inbox.Post(watched);
        if (targets.Length > 0) Released?.Invoke(key);
    }
}

/// <summary>
/// The adapters released since the owner last drained (<see cref="LoraAdapterLifetime"/>). Thread-safe; <see cref="IsEmpty"/> is a cheap check
/// for a forward's hot path. Each entry is the object the owner watched (a view, if it watched one).
/// </summary>
public sealed class LoraReleaseInbox
{
    private readonly ConcurrentQueue<ILoraAdapter> _released = new();

    /// <summary>Starts watching <paramref name="adapter"/> (idempotent); a view is released with the adapter it wraps.</summary>
    /// <param name="adapter">The adapter (or view) the owner now keys state on.</param>
    public void Watch(ILoraAdapter adapter) => LoraAdapterLifetime.Watch(adapter, this);

    /// <summary>True when nothing was released since the last drain.</summary>
    public bool IsEmpty => _released.IsEmpty;

    /// <summary>Takes the next released adapter, if any.</summary>
    /// <param name="adapter">The released adapter (the object that was watched).</param>
    /// <returns>False when the inbox is empty.</returns>
    public bool TryTake(out ILoraAdapter adapter) => _released.TryDequeue(out adapter!);

    internal void Post(ILoraAdapter adapter) => _released.Enqueue(adapter);
}
