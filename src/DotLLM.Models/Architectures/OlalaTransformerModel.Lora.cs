using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Models.Architectures;

/// <summary>Deliberately wrong LoRA implementations used to prove the oracle tests can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only.</summary>
internal enum OlalaLoraMutant
{
    None,
    /// <summary>The site(s) named by <see cref="OlalaTransformerModel.LoraMutantSite"/> are skipped (a trailing <c>*</c> matches a prefix).</summary>
    SkipSite,
    /// <summary>The adapter of the other block of the same kind (<c>(layer + 2) % layers</c> on the MVMV fixture) is consulted.</summary>
    WrongLayer,
    /// <summary>The routed-expert down delta is added WITHOUT the routing weight (it joins after the weight scale instead of before).</summary>
    ExpertDeltaUnweighted,
    /// <summary>The routed-expert up delta joins after ReLU squared instead of before it.</summary>
    UpDeltaAfterActivation,
}

/// <summary>
/// Runtime LoRA on the CPU Olala model (#2166): the site contract is <see cref="OlalaLoraSites"/> (shared with the CUDA host, #1984). The delta is added after the base projection, never merged; the recurrent (SSM, angle, trapezoid, token-shift)
/// state of a sequence is bound to the adapter that advanced it (<see cref="RecurrentAdapterBinding"/>), so it can never be continued by another adapter or by the base model. The model's per-call state
/// is instance-scoped, so the active adapter is an instance field set for the duration of one forward.
/// </summary>
public sealed unsafe partial class OlalaTransformerModel
{
    private ILoraAdapter? _lora;
    private ILoraAdapter? _loraValidated;
    private (string[] Up, string[] Down)? _loraExperts;

    internal OlalaLoraMutant LoraMutant { get; set; }
    internal string? LoraMutantSite { get; set; }

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        OlalaLoraSites.Validate(adapter, nameof(OlalaTransformerModel), Config, ModelSiteSupport.Both);
        _loraValidated = adapter;
    }

    /// <summary>LoRA-aware forward on the model-owned sequence state (#2166): the adapter is admitted whole before any state change, then applied at every site of every block.</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => adapter is null
            ? Forward(tokenIds, positions, deviceId, kvCache)
            : ForwardWithStateAndAdapter(tokenIds, positions, deviceId, _defaultState, adapter);

    /// <summary>Forward on an explicit sequence state with an optional adapter. A state advanced under one adapter (or none) refuses another until it is reset.</summary>
    public ITensor ForwardWithStateAndAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, OlalaSequenceState state, ILoraAdapter? adapter, bool lastTokenLogitsOnly = false)
    {
        if (adapter is null) return ForwardWithState(tokenIds, positions, deviceId, state, lastTokenLogitsOnly);
        RequireAdapterAcceptable(adapter);
        var prev = _lora;
        _lora = adapter;
        try { return ForwardWithState(tokenIds, positions, deviceId, state, lastTokenLogitsOnly); }
        finally { _lora = prev; }
    }

    private int LoraKey(int layer, string site)
    {
        switch (LoraMutant)
        {
            case OlalaLoraMutant.SkipSite when LoraSiteMatches(site, LoraMutantSite): return -1;
            case OlalaLoraMutant.WrongLayer: return (layer + 2) % _blocks.Length;   // the other block of the same kind (the fixture pairs 0/2 and 1/3)
            default: return layer;
        }
    }

    private static bool LoraSiteMatches(string proj, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? proj.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : proj == pattern);

    /// <summary>The base projection followed by the active adapter's delta for (<paramref name="layer"/>, <paramref name="site"/>) when it targets the site.</summary>
    private void GemmSite(MatRef w, string site, int layer, ReadOnlySpan<float> x, Span<float> y, int n)
    {
        GemmSpan(w, x, y, n);
        if (_lora is not { } ad) return;
        int key = LoraKey(layer, site);
        if (key < 0) return;
        fixed (float* xp = x) fixed (float* yp = y)
            LoraProjection.Apply(ad, key, site, xp, yp, n, w.In, w.Out, _pool);
    }

    /// <summary>The routed expert's delta of one projection (<paramref name="up"/>: <c>x[n, inDim] -> y[n, outDim]</c>).</summary>
    private void ExpertLora(int layer, int expert, bool up, float* x, float* y, int n, int inDim, int outDim)
    {
        if (_lora is not { } ad) return;
        var names = _loraExperts ??= OlalaLoraSites.ExpertSiteNames(_o.ExpertCount);
        string site = up ? names.Up[expert] : names.Down[expert];
        int key = LoraKey(layer, site);
        if (key < 0) return;
        LoraProjection.Apply(ad, key, site, x, y, n, inDim, outDim, _pool);
    }
}
