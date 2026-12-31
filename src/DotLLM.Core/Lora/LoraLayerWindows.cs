using System.Runtime.CompilerServices;

namespace DotLLM.Core.Lora;

/// <summary>Identity of an adapter behind its views (#2143).</summary>
public static class LoraAdapterIdentity
{
    /// <summary>
    /// The adapter behind every <see cref="LayerWindowLoraAdapter"/> and <see cref="ScaledLoraAdapter"/> view of <paramref name="adapter"/>: the object a registry owns,
    /// loads and releases. Device copies are STAGED per view (a view can change the scale or the layer indices), but are RELEASED by root, so a released adapter frees
    /// the copies of every view of it.
    /// </summary>
    /// <param name="adapter">An adapter or a view of one.</param>
    /// <returns>The innermost adapter.</returns>
    public static ILoraAdapter Root(ILoraAdapter adapter) => LoraAdapterLifetime.Unwrap(adapter);   // both views are ILoraAdapterView
}

/// <summary>
/// The per-device layer windows of adapters on a model split across devices (#2143), cached per adapter in a <see cref="ConditionalWeakTable{TKey, TValue}"/>.
/// </summary>
/// <remarks>
/// <para>
/// Thread-safe and immutable per adapter: the windows of an adapter are created once and never replaced, so admitting adapter B on a request thread can neither hand
/// a forward running under adapter A one of B's windows nor make A's next forward re-stage its factors (a device stages by window identity). Entries live as long as
/// the adapter does.
/// </para>
/// <para>
/// Also caches the host's admission verdict per adapter (<see cref="Admit"/>), so a decode step admits with one table lookup instead of re-walking the adapter.
/// Admission never touches forward state: it validates, and records only that the adapter passed.
/// </para>
/// </remarks>
public sealed class LoraLayerWindows
{
    private readonly int[] _bounds;
    private readonly ConditionalWeakTable<ILoraAdapter, Entry> _table = new();
    private readonly LoraReleaseInbox _released = new();   // roots of admitted adapters their registry has released (LoraAdapterLifetime)

    private sealed class Entry(LayerWindowLoraAdapter[] windows)
    {
        public readonly LayerWindowLoraAdapter[] Windows = windows;
        public LayerWindowLoraAdapter?[]? Applied;   // set once, before Admitted
        public volatile bool Admitted;
    }

    /// <summary>Creates the window set of a model split at <paramref name="bounds"/>.</summary>
    /// <param name="bounds">Device boundaries, ascending, starting at 0 and ending at the model's layer count: <c>(0, split, numLayers)</c> for two devices.</param>
    public LoraLayerWindows(params int[] bounds)
    {
        ArgumentNullException.ThrowIfNull(bounds);
        if (bounds.Length < 2 || bounds[0] != 0)
            throw new ArgumentException("Bounds must start at 0 and name at least one window.", nameof(bounds));
        for (int i = 1; i < bounds.Length; i++)
            if (bounds[i] < bounds[i - 1]) throw new ArgumentException("Bounds must be ascending.", nameof(bounds));
        _bounds = (int[])bounds.Clone();
    }

    /// <summary>The whole model's layer count.</summary>
    public int NumLayers => _bounds[^1];

    /// <summary>Number of windows (devices).</summary>
    public int Count => _bounds.Length - 1;

    private Entry EntryOf(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        return _table.GetValue(adapter, a =>
        {
            var w = new LayerWindowLoraAdapter[_bounds.Length - 1];
            for (int i = 0; i < w.Length; i++) w[i] = new LayerWindowLoraAdapter(a, _bounds[i], _bounds[i + 1] - _bounds[i], ownsEmbedding: i == 0, ownsHead: i == w.Length - 1);   // the first device embeds, the last runs the head (#2332-#2334)
            return new Entry(w);
        });
    }

    /// <summary>The windows of <paramref name="adapter"/>, one per device; the same instances on every call for the adapter's lifetime.</summary>
    /// <param name="adapter">The full adapter (global layer indices).</param>
    /// <returns>Window <c>i</c> covers layers <c>[bounds[i], bounds[i + 1])</c>, re-indexed from 0.</returns>
    public IReadOnlyList<LayerWindowLoraAdapter> Get(ILoraAdapter adapter) => EntryOf(adapter).Windows;

    /// <summary>True when <paramref name="adapter"/> already passed <see cref="Admit"/> on this set.</summary>
    /// <param name="adapter">The full adapter.</param>
    /// <returns>True when admitted.</returns>
    public bool IsAdmitted(ILoraAdapter adapter) => _table.TryGetValue(adapter, out var e) && e.Admitted;

    /// <summary>
    /// Admits <paramref name="adapter"/> once: refuses an entry outside the model (<see cref="LayerWindowLoraAdapter.RequireWithinModel"/>; a window would silently drop
    /// it), then runs <paramref name="validateWindows"/> over the windows. Only a pass is cached; a refusal is re-checked (and re-thrown) next time.
    /// </summary>
    /// <param name="adapter">The full adapter.</param>
    /// <param name="validateWindows">The host's per-device validation (read-only: it must not stage or select anything).</param>
    /// <exception cref="LoraNotSupportedException">The adapter cannot be applied.</exception>
    public void Admit(ILoraAdapter adapter, Action<IReadOnlyList<LayerWindowLoraAdapter>> validateWindows)
    {
        ArgumentNullException.ThrowIfNull(validateWindows);
        var e = EntryOf(adapter);
        if (e.Admitted) return;
        LayerWindowLoraAdapter.RequireWithinModel(adapter, NumLayers);
        validateWindows(e.Windows);
        var applied = new LayerWindowLoraAdapter?[e.Windows.Length];
        for (int i = 0; i < applied.Length; i++)
            applied[i] = e.Windows[i].EnumerateWeights() is { Count: > 0 } ? e.Windows[i] : null;
        e.Applied = applied;
        e.Admitted = true;
        _released.Watch(LoraAdapterIdentity.Root(adapter));   // once per adapter (admission is cached): the registry releases the root, never a view
    }

    /// <summary>True when an admitted adapter was released (<see cref="LoraAdapterLifetime.NotifyReleased"/>) since the last <see cref="DrainReleased"/>; a cheap hot-path check.</summary>
    public bool HasReleased => !_released.IsEmpty;

    /// <summary>
    /// Hands every adapter released since the last call (a root: release the device copies of it and of every view of it, by <see cref="LoraAdapterIdentity.Root"/>) to
    /// <paramref name="release"/>, the host's own release, which must only queue the free for the device's forward thread.
    /// </summary>
    /// <param name="release">The host's release hook.</param>
    public void DrainReleased(Action<ILoraAdapter> release)
    {
        ArgumentNullException.ThrowIfNull(release);
        while (_released.TryTake(out var root)) release(root);
    }

    /// <summary>
    /// The windows a forward applies, one per device: null where the adapter has no entry on that device's layers (an adapter touching only some layers), so that device
    /// runs its base path and stages nothing (an empty window would size scratch for zero-width sites). Requires <see cref="Admit"/>.
    /// </summary>
    /// <param name="adapter">An admitted adapter.</param>
    /// <returns>Per device, its window or null.</returns>
    /// <exception cref="InvalidOperationException">The adapter was not admitted on this set.</exception>
    public IReadOnlyList<LayerWindowLoraAdapter?> Applied(ILoraAdapter adapter)
        => _table.TryGetValue(adapter, out var e) && e.Admitted ? e.Applied!
            : throw new InvalidOperationException($"LoRA adapter '{adapter.Name}' was not admitted before the forward (#2143).");
}
