namespace DotLLM.Core.Lora;

/// <summary>
/// The runtime scale of an adapter as every backend computes it (#2131). A zero scale makes the delta exactly zero, and adding a zero delta is not a no-op in floating point
/// (<c>-0 + 0 = +0</c>), so a host that has an adapter-aware forward runs its base forward instead: a weight-0 adapter is bit-identical to no adapter.
/// </summary>
public static class LoraScale
{
    /// <summary>The adapter-wide <c>alpha / rank</c> of <paramref name="adapter"/> (a site's own scale is <see cref="LoraAdapterMath.SiteScale"/>).</summary>
    /// <param name="adapter">The adapter.</param>
    /// <returns>The scale.</returns>
    public static float Of(ILoraAdapter adapter) => adapter.Alpha / adapter.Rank;

    /// <summary>
    /// True when the base forward is the bit-identical answer for <paramref name="adapter"/>: a plain LoRA adapter whose EVERY site's effective scale
    /// (<see cref="LoraAdapterMath.SiteScale"/>) is exactly zero (e.g. <c>--lora path=0</c>).
    /// <list type="bullet">
    ///   <item>Per site, not adapter-wide: a PEFT adapter with <c>lora_alpha: 0</c> and a non-zero <c>alpha_pattern</c> entry is NOT zero (it would otherwise be silently dropped).</item>
    ///   <item>Never true for a DoRA adapter (<see cref="ILoraAdapter.HasDora"/>): with the delta zeroed it still rescales every output row by <c>m / ||W0||</c>, so a host that cannot apply DoRA must still
    ///   refuse it (<see cref="LoraDora.RequireNone"/>) instead of running the base.</item>
    ///   <item>Never true for an adapter that cannot enumerate its sites: the per-site scales cannot be checked, so it takes the adapter path (a zero delta, never a drop).</item>
    /// </list>
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <returns>Whether the base forward is the bit-identical answer.</returns>
    /// <remarks>
    /// Hosts ask once per forward, and enumerating an adapter's sites allocates, so the answer is cached per adapter instance (weakly, so the cache never keeps an adapter alive),
    /// keyed also by <see cref="LoraAdapterMath.ScaleKey"/> so a change of scale is seen.
    /// </remarks>
    public static bool IsZero(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        int key = LoraAdapterMath.ScaleKey(adapter);
        if (s_cache.TryGetValue(adapter, out var hit) && hit.Key == key) return hit.Zero;
        bool zero = IsZero(adapter, static (a, w) => LoraAdapterMath.SiteScale(a, w));
        s_cache.AddOrUpdate(adapter, new Entry(key, zero));
        return zero;
    }

    private sealed record Entry(int Key, bool Zero);
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<ILoraAdapter, Entry> s_cache = new();

    /// <summary>As <see cref="IsZero(ILoraAdapter)"/> with an explicit per-site scale (the seam a test uses to give one site a scale the adapter-wide value does not show).</summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="siteScale">The effective scale of one site.</param>
    /// <returns>Whether every site's scale is zero.</returns>
    public static bool IsZero(ILoraAdapter adapter, Func<ILoraAdapter, LoraLayerWeights, float> siteScale)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        ArgumentNullException.ThrowIfNull(siteScale);
        if (adapter.HasDora) return false;
        if (adapter.EnumerateWeights() is not { } entries) return false;
        foreach (var (_, _, _, w) in entries)
            if (siteScale(adapter, w) != 0f) return false;
        return true;   // every site is zero (an adapter with no sites at all adds nothing either)
    }
}
