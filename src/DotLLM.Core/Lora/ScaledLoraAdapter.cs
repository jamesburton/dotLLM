using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// A view of another adapter with its blend weight folded into <see cref="Alpha"/> (scale <c>weight * alpha / rank</c>), used for a single <c>--lora path=weight</c>.
/// Shares the factors and does not own them: <see cref="Dispose"/> is a no-op (the wrapped adapter is disposed by its loader's owner).
/// </summary>
public sealed class ScaledLoraAdapter(ILoraAdapter inner, float weight) : ILoraAdapterView
{
    /// <summary>The wrapped adapter (its caches, e.g. the stage-2 transposed-A, are shared).</summary>
    public ILoraAdapter Inner => inner;

    /// <inheritdoc/>
    public string Name => inner.Name + "@" + weight.ToString(System.Globalization.CultureInfo.InvariantCulture);
    /// <inheritdoc/>
    public int Rank => inner.Rank;
    /// <inheritdoc/>
    public float Alpha => inner.Alpha * weight;
    /// <inheritdoc/>
    public int RankFor(in LoraLayerWeights w) => inner.RankFor(in w);
    /// <inheritdoc/>
    public float ScaleFor(in LoraLayerWeights w) => inner.ScaleFor(in w) * weight;
    /// <inheritdoc/>
    public IReadOnlyList<string> TargetModules => inner.TargetModules;
    /// <inheritdoc/>
    public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => inner.GetLayerWeights(layerIndex, projName, region);
    /// <inheritdoc/>
    public bool IsCompatible(ModelConfig baseConfig) => inner.IsCompatible(baseConfig);
    /// <inheritdoc/>
    public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights() => inner.EnumerateWeights();
    /// <inheritdoc/>
    public LoraLayerWeights? GetVisionWeights(int index, string site) => inner.GetVisionWeights(index, site);
    /// <inheritdoc/>
    public IReadOnlyList<(int Index, string Site, LoraLayerWeights Weights)> EnumerateVisionWeights() => inner.EnumerateVisionWeights();
    /// <inheritdoc/>
    public bool HasDora => inner.HasDora;
    /// <inheritdoc/>
    public void Dispose() { }
}
