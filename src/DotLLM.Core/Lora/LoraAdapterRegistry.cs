using System.Collections.Concurrent;

namespace DotLLM.Core.Lora;

/// <summary>
/// Default <see cref="ILoraAdapterRegistry"/> implementation. Keeps loaded
/// adapters in a <see cref="ConcurrentDictionary{TKey, TValue}"/> so reads
/// (per-request adapter lookup) are lock-free; loads/unloads serialise
/// through a process-wide lock since they involve disk I/O and disposal.
/// </summary>
/// <remarks>
/// <para>
/// The registry takes a <see cref="Func{T, TResult}"/> factory rather than
/// hard-binding to the PEFT loader so DotLLM.Core stays free of any
/// SafeTensors dependency — DotLLM.Models supplies the production factory
/// (see <c>PeftAdapterLoader.LoadFromDirectory</c>) and tests may inject
/// synthetic loaders.
/// </para>
/// <para>
/// Lifetime (#2143): <see cref="Acquire"/> hands out a <see cref="LoraAdapterLease"/>. <see cref="Unload"/> (and <see cref="Dispose"/>) remove
/// the name at once, so no new lease can be taken, but dispose the adapter only when its last lease is released, exactly once, after
/// <see cref="LoraAdapterLifetime.NotifyReleased"/> told the models and generators that staged it.
/// </para>
/// </remarks>
public sealed class LoraAdapterRegistry : ILoraAdapterRegistry
{
    /// <summary>One loaded adapter and its lease count. Guarded by <see cref="_leaseLock"/>.</summary>
    private sealed class Slot(ILoraAdapter adapter)
    {
        public readonly ILoraAdapter Adapter = adapter;
        public int Leases;
        public bool Unloaded;
        public bool Disposed;
    }

    private readonly ConcurrentDictionary<string, Slot> _adapters = new(StringComparer.Ordinal);
    private readonly object _writeLock = new();
    // Separate from _writeLock so a lease never waits behind a Load's disk I/O; Unload takes both (write, then lease) so a removal and the
    // Acquire that races it are ordered: an Acquire either finds the slot before it is marked unloaded (and holds a lease), or not at all.
    private readonly object _leaseLock = new();
    private readonly Func<string, string, ILoraAdapter> _loaderFactory;
    private bool _disposed;

    /// <summary>
    /// Creates a registry that uses <paramref name="loaderFactory"/> to
    /// materialise adapters from disk. The factory receives
    /// <c>(name, path)</c> and must return an owned <see cref="ILoraAdapter"/>
    /// — the registry takes responsibility for disposing it.
    /// </summary>
    public LoraAdapterRegistry(Func<string, string, ILoraAdapter> loaderFactory)
    {
        ArgumentNullException.ThrowIfNull(loaderFactory);
        _loaderFactory = loaderFactory;
    }

    /// <inheritdoc/>
    public void Load(string name, string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentException.ThrowIfNullOrEmpty(path);

        lock (_writeLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_adapters.ContainsKey(name))
                throw new InvalidOperationException($"LoRA adapter '{name}' is already loaded.");

            var adapter = _loaderFactory(name, path);
            if (adapter is null)
                throw new InvalidOperationException(
                    $"LoRA adapter loader returned null for '{name}' at '{path}'.");

            // Verify name consistency — defensive: the factory could mint a
            // different name. Prefer the registry's view since that is the
            // key callers will use.
            if (!StringComparer.Ordinal.Equals(adapter.Name, name))
            {
                adapter.Dispose();
                throw new InvalidOperationException(
                    $"LoRA adapter loader returned name '{adapter.Name}' but '{name}' was requested.");
            }

            if (!_adapters.TryAdd(name, new Slot(adapter)))
            {
                adapter.Dispose();
                throw new InvalidOperationException($"LoRA adapter '{name}' is already loaded (race).");
            }
        }
    }

    /// <inheritdoc/>
    public void Unload(string name)
    {
        if (string.IsNullOrEmpty(name)) return;
        Slot? release = null;
        lock (_writeLock)
        {
            if (_disposed) return;
            lock (_leaseLock)
            {
                if (_adapters.TryRemove(name, out var slot) && MarkUnloaded(slot))
                    release = slot;
            }
        }
        if (release is not null) DisposeAdapter(release.Adapter);
    }

    /// <inheritdoc/>
    public ILoraAdapter? Get(string name)
    {
        if (string.IsNullOrEmpty(name)) return null;
        return _adapters.TryGetValue(name, out var slot) ? slot.Adapter : null;
    }

    /// <inheritdoc/>
    public LoraAdapterLease? Acquire(string name)
    {
        if (string.IsNullOrEmpty(name)) return null;
        lock (_leaseLock)
        {
            if (!_adapters.TryGetValue(name, out var slot) || slot.Unloaded) return null;
            slot.Leases++;
            return NewLease(slot);
        }
    }

    // Every lease, shared or acquired, is one count on the slot: LeaseCount reports them all, and the last one released disposes the adapter.
    private LoraAdapterLease NewLease(Slot slot) => new(slot.Adapter, () => Release(slot), () => Share(slot));

    /// <summary><see cref="LoraAdapterLease.Share"/>: one more count on <paramref name="slot"/>, under the lease lock, even after the name was unloaded.</summary>
    private LoraAdapterLease Share(Slot slot)
    {
        lock (_leaseLock)
        {
            // Only reachable through a lease that was held when Share was called; Disposed means every lease raced to release first.
            if (slot.Disposed) throw new ObjectDisposedException(slot.Adapter.Name, "The adapter was already disposed: its last lease was released.");
            slot.Leases++;
        }
        return NewLease(slot);
    }

    /// <summary>Leases currently held on the adapter loaded as <paramref name="name"/> (0 when it is not loaded). Diagnostics and tests.</summary>
    public int LeaseCount(string name)
    {
        lock (_leaseLock) return _adapters.TryGetValue(name, out var slot) ? slot.Leases : 0;
    }

    private void Release(Slot slot)
    {
        bool dispose;
        lock (_leaseLock)
        {
            slot.Leases--;
            dispose = slot.Unloaded && slot.Leases == 0 && !slot.Disposed;
            if (dispose) slot.Disposed = true;
        }
        if (dispose) DisposeAdapter(slot.Adapter);
    }

    /// <summary>Marks <paramref name="slot"/> unloaded; true when nothing holds it any more and the caller must dispose it (now, outside the lock).</summary>
    private static bool MarkUnloaded(Slot slot)
    {
        slot.Unloaded = true;
        if (slot.Leases > 0 || slot.Disposed) return false;
        slot.Disposed = true;
        return true;
    }

    private static void DisposeAdapter(ILoraAdapter adapter)
    {
        try { LoraAdapterLifetime.NotifyReleased(adapter); }
        finally { adapter.Dispose(); }
    }

    /// <inheritdoc/>
    public IReadOnlyList<string> List()
    {
        // ConcurrentDictionary.Keys allocates a snapshot — perfect for the
        // stable-snapshot contract.
        var keys = new List<string>(_adapters.Keys);
        return keys;
    }

    /// <inheritdoc/>
    /// <remarks>Every adapter is unloaded: the unleased ones are disposed now, a leased one when its last lease is released.</remarks>
    public void Dispose()
    {
        List<Slot> release = [];
        lock (_writeLock)
        {
            if (_disposed) return;
            _disposed = true;
            lock (_leaseLock)
            {
                foreach (var slot in _adapters.Values)
                    if (MarkUnloaded(slot)) release.Add(slot);
                _adapters.Clear();
            }
        }
        foreach (var slot in release) DisposeAdapter(slot.Adapter);
    }
}
