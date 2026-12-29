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
/// <param name="ownsEmbedding">
/// The window's device runs the token embedding, so the MODEL-level <see cref="LoraAdapter.EmbedTokensSite"/> is visible through it (it belongs to no layer, so the layer window
/// would otherwise hide it; #2332-#2334). Default false.
/// </param>
/// <param name="ownsHead">The window's device runs the LM head, so <see cref="LoraAdapter.LmHeadSite"/> is visible through it. Default false.</param>
public sealed class LayerWindowLoraAdapter(ILoraAdapter inner, int first, int count, bool ownsEmbedding = false, bool ownsHead = false) : ILoraAdapterView
{
    /// <summary>The wrapped full adapter.</summary>
    public ILoraAdapter Inner => inner;

    /// <inheritdoc/>
    public bool NarrowsAdmission => true;   // entries outside the window are dropped (#2401)

    /// <summary>First global layer of the window.</summary>
    public int First => first;

    /// <summary>Number of layers in the window.</summary>
    public int Count => count;

    /// <summary>
    /// Refuses an adapter that targets a layer the whole model does not have. A window silently FILTERS such entries out (they belong to no window), so a split model
    /// must call this on the full adapter before it windows it, or the entry would be dropped instead of refused. The diffusion self-conditioning entry
    /// (<see cref="LoraAdapter.SelfConditioningLayerIndex"/>) belongs to no window either and no split host has a site for it, so it is refused by name too.
    /// </summary>
    /// <param name="adapter">The full adapter (global layer indices).</param>
    /// <param name="numLayers">The whole model's layer count.</param>
    /// <exception cref="LoraNotSupportedException">
    /// An entry names a layer outside <c>[0, numLayers)</c> or is the self-conditioning entry, or the adapter cannot enumerate its entries (a window could not see them).
    /// </exception>
    public static void RequireWithinModel(ILoraAdapter adapter, int numLayers)
    {
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' cannot enumerate its sites; a split model must see every entry to give each device its layers.");
        foreach (var (layer, proj, _, _) in entries)
        {
            if (layer == LoraAdapter.SelfConditioningLayerIndex)
                throw new LoraNotSupportedException(
                    $"LoRA adapter '{adapter.Name}': the diffusion self-conditioning entry ('{proj}') has no site on a model split across devices; refused rather than dropped.");
            if (layer == LoraAdapter.ModelLayerIndex) continue;   // the embedding / LM-head sites belong to the first / last stage (checked by LoraModelSites.Require)
            if (layer >= numLayers || layer < 0)
                throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}': entry (layer {layer}, '{proj}') is outside the model's {numLayers} layers.");
        }
    }

    /// <summary>
    /// Shape compatibility of an adapter with WINDOW-LOCAL layer indices against the config of a pipeline stage whose <see cref="ModelConfig.NumLayers"/> is the window
    /// size but whose per-layer tables (<see cref="ModelConfig.PerLayerSlidingWindow"/>, the hybrid layout) are the WHOLE model's, read by the stage at
    /// <c>firstLayer + local</c>. <c>adapter.IsCompatible(stageConfig)</c> would read the local index against the whole-model tables: on a model whose layers differ
    /// in KV heads or head width it refuses a valid adapter or accepts a wrong-shaped one.
    /// </summary>
    /// <param name="adapter">The adapter (window-local layer indices).</param>
    /// <param name="stageConfig">The stage's config.</param>
    /// <param name="firstLayer">The stage's first global layer.</param>
    /// <returns>True when every entry fits the stage.</returns>
    public static bool IsCompatibleAt(ILoraAdapter adapter, ModelConfig stageConfig, int firstLayer)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        ArgumentNullException.ThrowIfNull(stageConfig);
        if (firstLayer == 0) return adapter.IsCompatible(stageConfig);
        var entries = adapter.EnumerateWeights();
        if (entries is null) return false;   // a local index cannot be translated if it cannot be seen
        foreach (var (layer, proj, _, w) in entries)
        {
            // The model-level sites (#2333) belong to no layer: shape-checked against the stage's vocab / hidden, never against a layer bound (-2 as an unsigned index is out of any range).
            if (layer == LoraAdapter.ModelLayerIndex) { if (!LoraAdapter.IsCompatibleEntry(layer, proj, w, stageConfig, checkLayerBound: false)) return false; continue; }
            if ((uint)layer >= (uint)stageConfig.NumLayers) return false;   // includes the self-conditioning sentinel: a later stage has none
            if (!LoraAdapter.IsCompatibleEntry(firstLayer + layer, proj, w, stageConfig, checkLayerBound: false)) return false;
        }
        return true;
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
    public int RankFor(in LoraLayerWeights w) => inner.RankFor(in w);   // per-site rank / scale (#2172) must survive the window
    /// <inheritdoc/>
    public float ScaleFor(in LoraLayerWeights w) => inner.ScaleFor(in w);
    /// <inheritdoc/>
    public IReadOnlyList<string> TargetModules => inner.TargetModules;

    /// <inheritdoc/>
    public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any)
        => layerIndex == LoraAdapter.ModelLayerIndex
            ? (projName == LoraAdapter.EmbedTokensSite ? ownsEmbedding : projName == LoraAdapter.LmHeadSite && ownsHead) ? inner.GetLayerWeights(layerIndex, projName, region) : null
            : (uint)layerIndex < (uint)count ? inner.GetLayerWeights(layerIndex + first, projName, region) : null;

    /// <inheritdoc/>
    /// <remarks>
    /// Checks the window's entries at their window-local indices against <paramref name="baseConfig"/>: right for a slice config whose per-layer tables are sliced
    /// too. A pipeline stage whose config keeps the whole model's per-layer tables uses <see cref="IsCompatibleAt"/>.
    /// </remarks>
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
        {
            if (layer == LoraAdapter.ModelLayerIndex)
            {
                if (proj == LoraAdapter.EmbedTokensSite ? ownsEmbedding : proj == LoraAdapter.LmHeadSite && ownsHead) list.Add((layer, proj, region, w));
            }
            else if (layer >= first && layer < first + count) list.Add((layer - first, proj, region, w));
        }
        return list;
    }

    /// <inheritdoc/>
    public LoraLayerWeights? GetVisionWeights(int index, string site) => inner.GetVisionWeights(index, site);   // vision sites are not per text layer: a window must not hide them (#2170)

    /// <inheritdoc/>
    public IReadOnlyList<(int Index, string Site, LoraLayerWeights Weights)> EnumerateVisionWeights() => inner.EnumerateVisionWeights();

    /// <inheritdoc/>
    public void Dispose() { }
}
