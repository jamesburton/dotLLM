using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Lora;

namespace DotLLM.Cuda;

/// <summary>
/// A view of an adapter that reports <see cref="HasDora"/> = false, for the shared per-layer validators (<c>Lfm2Lora</c>, <c>Lfm3LoraSites</c>, <c>OlalaLoraSites</c>, ...) that refuse DoRA adapter-wide. Used by a CUDA host
/// ONLY after its own <see cref="LoraDora.RequireNoLayerSiteDora"/> has proved that no layer-level entry carries a magnitude, so the only magnitudes left are the two model-level ones the host applies
/// itself (#2333); the layer validators never see those entries.
/// </summary>
/// <param name="inner">The adapter (or window of it).</param>
internal sealed class CudaDoraFreeLayerView(ILoraAdapter inner) : ILoraAdapterView
{
    /// <inheritdoc/>
    public ILoraAdapter Inner => inner;
    public bool NarrowsAdmission => true;   // reports no DoRA: an admission validator must never be handed it (#2401)
    /// <inheritdoc/>
    public void Dispose() { }   // a view owns nothing
    /// <inheritdoc/>
    public string Name => inner.Name;
    /// <inheritdoc/>
    public bool HasDora => false;
    /// <inheritdoc/>
    public int Rank => inner.Rank;
    /// <inheritdoc/>
    public float Alpha => inner.Alpha;
    /// <inheritdoc/>
    public int RankFor(in LoraLayerWeights w) => inner.RankFor(in w);
    /// <inheritdoc/>
    public float ScaleFor(in LoraLayerWeights w) => inner.ScaleFor(in w);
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
}
