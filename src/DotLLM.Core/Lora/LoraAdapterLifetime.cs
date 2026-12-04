using System.Collections.Concurrent;
using System.Runtime.CompilerServices;

namespace DotLLM.Core.Lora;

/// <summary>
/// Tells whoever keeps state keyed on an adapter (a backend's staged device factors, a generator's recurrent prefix partition) that the adapter
/// is being disposed (#2143). <see cref="LoraAdapterRegistry"/> calls <see cref="NotifyReleased"/> once, just before it disposes an adapter
/// whose last lease was released. A holder registers an <see cref="LoraReleaseInbox"/> per adapter it keys state on and drains the inbox on
/// its own thread (a model at its next forward, a generator under its gate): the notification itself runs on whichever thread released the
/// last lease, where touching device memory or a cache would race a forward running on another adapter.
/// </summary>
public static class LoraAdapterLifetime
{
    // The adapter keeps its inboxes alive (they are tiny); an inbox does not keep its owner (a model) alive.
    private static readonly ConditionalWeakTable<ILoraAdapter, List<WeakReference<LoraReleaseInbox>>> s_watchers = new();

    /// <summary>Registers <paramref name="inbox"/> to receive <paramref name="adapter"/> when it is released. Idempotent per pair.</summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="inbox">The inbox.</param>
    public static void Watch(ILoraAdapter adapter, LoraReleaseInbox inbox)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        ArgumentNullException.ThrowIfNull(inbox);
        var list = s_watchers.GetValue(adapter, static _ => []);
        lock (list)
        {
            list.RemoveAll(w => !w.TryGetTarget(out _));
            foreach (var w in list)
                if (w.TryGetTarget(out var existing) && ReferenceEquals(existing, inbox)) return;
            list.Add(new WeakReference<LoraReleaseInbox>(inbox));
        }
    }

    /// <summary>Posts <paramref name="adapter"/> to every live inbox watching it, then forgets them. Call once, before the adapter is disposed.</summary>
    /// <param name="adapter">The adapter being released.</param>
    public static void NotifyReleased(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        if (!s_watchers.TryGetValue(adapter, out var list)) return;
        LoraReleaseInbox[] targets;
        lock (list)
        {
            targets = list.Select(w => w.TryGetTarget(out var t) ? t : null).OfType<LoraReleaseInbox>().ToArray();
            list.Clear();
        }
        s_watchers.Remove(adapter);
        foreach (var t in targets) t.Post(adapter);
    }
}

/// <summary>
/// The adapters released since the owner last drained (<see cref="LoraAdapterLifetime"/>). Thread-safe; <see cref="IsEmpty"/> is a cheap check
/// for a forward's hot path.
/// </summary>
public sealed class LoraReleaseInbox
{
    private readonly ConcurrentQueue<ILoraAdapter> _released = new();

    /// <summary>Starts watching <paramref name="adapter"/> (idempotent).</summary>
    /// <param name="adapter">The adapter the owner now keys state on.</param>
    public void Watch(ILoraAdapter adapter) => LoraAdapterLifetime.Watch(adapter, this);

    /// <summary>True when nothing was released since the last drain.</summary>
    public bool IsEmpty => _released.IsEmpty;

    /// <summary>Takes the next released adapter, if any.</summary>
    /// <param name="adapter">The released adapter.</param>
    /// <returns>False when the inbox is empty.</returns>
    public bool TryTake(out ILoraAdapter adapter) => _released.TryDequeue(out adapter!);

    internal void Post(ILoraAdapter adapter) => _released.Enqueue(adapter);
}
