using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Models.Architectures;

/// <summary>Deliberately wrong LoRA implementations used to prove the oracle tests can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only.</summary>
internal enum Mamba3LoraMutant
{
    None,
    /// <summary>The site named by <see cref="Mamba3TransformerModel.LoraMutantSite"/> (or every site when null) is skipped.</summary>
    SkipSite,
    /// <summary>The adapter of another layer (<c>(layer + 1) % layers</c>) is consulted.</summary>
    WrongLayer,
    /// <summary>The adapter's <c>alpha / rank</c> scale is dropped (the delta is added with scale 1).</summary>
    UnscaledDelta,
}

/// <summary>
/// Runtime LoRA on the CPU Mamba-3 model (#2164): the site contract is <see cref="Mamba3Lora"/>. The delta is added after the base projection, never merged.
/// Recurrent state is the caller's <see cref="Mamba3State"/> (or an ephemeral one): the adapter is never part of it, so a state advanced under one adapter is only
/// ever continued by the request that owns it, and the engine files no recurrent prefix checkpoint for an adapter request.
/// </summary>
public sealed unsafe partial class Mamba3TransformerModel
{
    private ILoraAdapter? _lora;
    private ILoraAdapter? _loraValidated;

    internal Mamba3LoraMutant LoraMutant { get; set; }
    internal string? LoraMutantSite { get; set; }

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        LoraDora.RequireNone(adapter, nameof(Mamba3TransformerModel));   // DoRA is not additive: refused by name, first, before any field is read (#2171)
        if (ReferenceEquals(adapter, _loraValidated)) return;
        Mamba3Lora.Validate(adapter, nameof(Mamba3TransformerModel), Config.NumLayers, LoraSiteShape);
        _loraValidated = adapter;
    }

    private (int In, int Out) LoraSiteShape(string proj)
        => proj == "in_proj" ? (Config.HiddenSize, _m3.InputProjectionDim) : (_m3.DInner, Config.HiddenSize);

    /// <summary>LoRA-aware forward (#2164): the adapter is admitted whole before any state change; the state is an ephemeral fresh one (a new sequence).</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => adapter is null ? Forward(tokenIds, positions, deviceId, kvCache) : ForwardWithAdapter(tokenIds, positions, deviceId, mambaState: null, adapter);

    /// <summary>
    /// Forward over an optional caller-owned recurrent state with an optional adapter. The adapter is admitted before any state is touched; a state advanced here
    /// belongs to the adapter that advanced it and must only be continued under the same adapter (the engine never shares one across requests).
    /// </summary>
    public ITensor ForwardWithAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IMambaState? mambaState, ILoraAdapter? adapter)
    {
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache: null, mambaState);
        RequireAdapterAcceptable(adapter);
        var prev = _lora;
        _lora = adapter;
        try { return Forward(tokenIds, positions, deviceId, kvCache: null, mambaState); }
        finally { _lora = prev; }
    }

    /// <summary>The block hook for <paramref name="layer"/>, or null without an active adapter (the zero-cost path).</summary>
    private Mamba3LoraSite? LoraHook(int layer)
    {
        var ad = _lora;
        if (ad is null) return null;
        return (site, x, y, n, inDim, outDim) =>
        {
            int key = layer;
            switch (LoraMutant)
            {
                case Mamba3LoraMutant.SkipSite when LoraMutantSite is null || LoraMutantSite == site: return;
                case Mamba3LoraMutant.WrongLayer: key = (layer + 1) % Config.NumLayers; break;
            }
            ILoraAdapter use = LoraMutant == Mamba3LoraMutant.UnscaledDelta ? new ScaledLoraAdapter(ad, ad.Rank / ad.Alpha) : ad;
            fixed (float* xp = x) fixed (float* yp = y)
                LoraProjection.Apply(use, key, site, xp, yp, n, inDim, outDim, threadPool: null);
        };
    }
}
