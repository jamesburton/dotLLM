using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// A view of the layers <c>[first, first + count)</c> of another adapter, re-indexed so the window's first layer is layer 0 (#2143). A model that is split across
/// devices (a GPU head plus a CPU tail whose layer indices are slice-local) hands each half the window it owns, so the same adapter is applied on whichever device
/// runs each layer without copying the factors. The factors stay owned by the wrapped adapter: <see cref="Dispose"/> is a no-op.
/// </summary>
/// <param name="inner">The full adapter (global layer indices).</param>
/// <param name="first">First global layer of the window.</param>
/// <param name="count">Number of layers in the window.</param>
public sealed class LayerWindowLoraAdapter(ILoraAdapter inner, int first, int count) : ILoraAdapter
{
    /// <summary>The wrapped full adapter.</summary>
    public ILoraAdapter Inner => inner;

    /// <summary>First global layer of the window.</summary>
    public int First => first;

    /// <summary>Number of layers in the window.</summary>
    public int Count => count;

    /// <summary>
    /// Refuses an adapter that targets a layer the whole model does not have. A window silently FILTERS such entries out (they belong to no window), so a split model
    /// must call this on the full adapter before it windows it, or the entry would be dropped instead of refused.
    /// </summary>
    /// <param name="adapter">The full adapter (global layer indices).</param>
    /// <param name="numLayers">The whole model's layer count.</param>
    /// <exception cref="LoraNotSupportedException">An entry names a layer outside <c>[0, numLayers)</c>.</exception>
    public static void RequireWithinModel(ILoraAdapter adapter, int numLayers)
    {
        var entries = adapter.EnumerateWeights();
        if (entries is null) return;
        foreach (var (layer, proj, _, _) in entries)
            if (layer >= numLayers || (layer < 0 && layer != LoraAdapter.SelfConditioningLayerIndex))
                throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}': entry (layer {layer}, '{proj}') is outside the model's {numLayers} layers.");
    }

    /// <inheritdoc/>
    public string Name => inner.Name;
    /// <inheritdoc/>
    public bool HasDora => inner.HasDora;   // a window must never hide DoRA from the per-host refusal (#2171)
    /// <inheritdoc/>
    public int Rank => inner.Rank;
    /// <inheritdoc/>
    public float Alpha => inner.Alpha;
    /// <inheritdoc/>
    public IReadOnlyList<string> TargetModules => inner.TargetModules;

    /// <inheritdoc/>
    public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any)
        => (uint)layerIndex < (uint)count ? inner.GetLayerWeights(layerIndex + first, projName, region) : null;

    /// <inheritdoc/>
    /// <remarks>Checks the window's entries (window-local layer indices) against <paramref name="baseConfig"/>, which a split model gives as the config of the slice it runs.</remarks>
    public bool IsCompatible(ModelConfig baseConfig)
    {
        var entries = EnumerateWeights();
        if (entries is null) return inner.IsCompatible(baseConfig);
        foreach (var (layer, proj, _, w) in entries)
            if (!LoraAdapter.IsCompatibleEntry(layer, proj, w, baseConfig)) return false;
        return true;
    }

    /// <inheritdoc/>
    public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights()
    {
        var all = inner.EnumerateWeights();
        if (all is null) return null;
        var list = new List<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>();
        foreach (var (layer, proj, region, w) in all)
            if (layer >= first && layer < first + count) list.Add((layer - first, proj, region, w));
        return list;
    }

    /// <inheritdoc/>
    public void Dispose() { }
}
