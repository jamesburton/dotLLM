using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Models.Architectures;

/// <summary>Deliberately wrong LoRA implementations used to prove the oracle tests can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only.</summary>
internal enum NemotronHLoraMutant
{
    None,
    /// <summary>The site(s) named by <see cref="NemotronHTransformerModel.LoraMutantSite"/> are skipped (a trailing <c>*</c> matches a prefix).</summary>
    SkipSite,
    /// <summary>The adapter of another layer (<c>(layer + 1) % layers</c>) is consulted.</summary>
    WrongLayer,
    /// <summary>The ssm_in / ssm_out delta is added BEFORE the per-tensor output scale, so the scale multiplies it too.</summary>
    SsmDeltaBeforeScale,
}

/// <summary>
/// Runtime LoRA on the CPU Nemotron-H / Nemotron-H MoE model (#2143): the site contract is <see cref="NemotronHLora"/>. The delta is added after the base projection and after its output scale, never
/// merged; the grouped (prefill) and per-token MoE bodies and the CUDA cold leg's shared expert compute all take the same hooks. The model's per-call state is instance-scoped (like the SSM state),
/// so the active adapter is an instance field set for the duration of one forward.
/// </summary>
public sealed unsafe partial class NemotronHTransformerModel
{
    private ILoraAdapter? _lora;
    private ILoraAdapter? _loraValidated;
    private int _loraLayer;
    private (string[] Up, string[] Down)? _loraExperts;

    internal NemotronHLoraMutant LoraMutant { get; set; }

    /// <summary>Test seam: drop one of the two state-ownership guards (#2143).</summary>
    internal NemotronHLora.OwnerMutant LoraOwnerMutant { get; set; }
    internal string? LoraMutantSite { get; set; }

    /// <summary>Test tap on every routing decision: (layer, token, sigmoid probabilities, selection bias, selected experts). Null (the default) costs one null check per token.</summary>
    internal delegate void RoutingTapHandler(int layer, int token, ReadOnlySpan<float> probs, ReadOnlySpan<float> selectionBias, ReadOnlySpan<int> selected);

    /// <summary>See <see cref="RoutingTapHandler"/>; tests use it to assert router margins and expert coverage of a fixture (#2143).</summary>
    internal RoutingTapHandler? RoutingTap { get; set; }

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        LoraDora.RequireNone(adapter, nameof(NemotronHTransformerModel));   // #2171: first, so even an unbuilt host refuses DoRA by name
        if (ReferenceEquals(adapter, _loraValidated)) return;
        NemotronHLora.Validate(adapter, nameof(NemotronHTransformerModel), _layers.Length, LoraSiteShape, ModelSiteSupport.Both, Config.VocabSize, Config.HiddenSize);
        _loraValidated = adapter;
    }

    private (int In, int Out)? LoraSiteShape(int layer, string proj)
    {
        var lw = _layers[layer];
        if (NemotronHLora.TryParseExpertSite(proj, out int e, out string kind))
        {
            if (lw.Moe is not { } m || e >= m.NumExperts) return null;
            int ed = m.HasLatent ? m.LatentSize : Config.HiddenSize;
            return kind == "up_proj" ? (ed, m.MoeIntermediateSize) : (m.MoeIntermediateSize, ed);
        }
        int h = Config.HiddenSize;
        switch (proj)
        {
            case "in_proj": return lw.Ssm is { } s ? (s.InInputDim, s.InOutputDim) : null;
            case "out_proj": return lw.Ssm is { } s2 ? (s2.OutInputDim, s2.OutOutputDim) : null;
            case "q_proj": return lw.Attention is { } a ? (a.QInputDim, a.QOutputDim) : null;
            case "k_proj": return lw.Attention is { } a2 ? (a2.KInputDim, a2.KOutputDim) : null;
            case "v_proj": return lw.Attention is { } a3 ? (a3.VInputDim, a3.VOutputDim) : null;
            case "o_proj": return lw.Attention is { } a4 ? (a4.OInputDim, a4.OOutputDim) : null;
            case "up_proj": return lw.Ffn is { } f ? (f.UpInputDim, f.UpOutputDim) : null;
            case "down_proj": return lw.Ffn is { } f2 ? (f2.DownInputDim, f2.DownOutputDim) : null;
            case NemotronHLora.Router: return lw.Moe is { } m1 ? (h, m1.NumExperts) : null;
            case NemotronHLora.LatentDown: return lw.Moe is { HasLatent: true } m2 ? (h, m2.LatentSize) : null;
            case NemotronHLora.LatentUp: return lw.Moe is { HasLatent: true } m3 ? (m3.LatentSize, h) : null;
            case NemotronHLora.SharedUp: return lw.Moe is { } m4 ? (h, m4.SharedIntermediateSize) : null;
            case NemotronHLora.SharedDown: return lw.Moe is { } m5 ? (m5.SharedIntermediateSize, h) : null;
            default: return null;
        }
    }

    /// <summary>LoRA-aware forward (#2143): the adapter is admitted whole before any state change, then applied at every site of every layer.</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
    {
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache);
        var prev = BeginLora(adapter);
        try { return ForwardWithTaps(tokenIds, positions, deviceId, kvCache, taps: null); }
        finally { _lora = prev; }
    }

    /// <summary>Admits <paramref name="adapter"/> and makes it the active one; returns the previous active adapter to restore.</summary>
    private ILoraAdapter? BeginLora(ILoraAdapter adapter)
    {
        RequireAdapterAcceptable(adapter);
        var prev = _lora;
        _lora = DotLLM.Core.Lora.LoraScale.IsZero(adapter) ? null : adapter;   // a zero-scale adapter is the base forward, bit for bit
        return prev;
    }

    /// <summary>Adds the active adapter's delta for (<see cref="_loraLayer"/>, <paramref name="proj"/>) to <paramref name="y"/> (<c>[n, outDim]</c>) when it targets the site.</summary>
    private void Lora(string proj, float* x, float* y, int n, int inDim, int outDim)
    {
        var ad = _lora;
        if (ad is null) return;
        int layer = LoraKey(proj);
        if (layer < 0) return;
        LoraProjection.Apply(ad, layer, proj, x, y, n, inDim, outDim, _threadPool);
    }

    private int LoraKey(string proj)
    {
        switch (LoraMutant)
        {
            case NemotronHLoraMutant.SkipSite when LoraSiteMatches(proj, LoraMutantSite): return -1;
            case NemotronHLoraMutant.WrongLayer: return (_loraLayer + 1) % _layers.Length;
            default: return _loraLayer;
        }
    }

    private static bool LoraSiteMatches(string proj, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? proj.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : proj == pattern);

    /// <summary>The (layer, site) a routed-expert compute applies through, or <see langword="default"/> without an adapter.</summary>
    private NemotronHMoeLora MoeLora(int expert)
    {
        if (_lora is null) return default;
        int nExperts = _layers[_loraLayer].Moe!.NumExperts;
        if (_loraExperts is not { } names || names.Up.Length < nExperts) _loraExperts = names = NemotronHLora.ExpertSiteNames(nExperts);   // per-layer expert counts vary (Bolt)
        int up = LoraKey(names.Up[expert]), down = LoraKey(names.Down[expert]);
        return new NemotronHMoeLora(_lora, up, down, names.Up[expert], names.Down[expert]);
    }
}

/// <summary>The adapter hooks of one routed-expert compute: layers (negative = skipped) and site names of its up and down projections.</summary>
internal readonly record struct NemotronHMoeLora(ILoraAdapter? Adapter, int UpLayer, int DownLayer, string? UpSite, string? DownSite);
