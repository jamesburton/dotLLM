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
    /// <summary>DoRA (#2375): <c>g</c> scales the LoRA delta only (<c>base + g*delta</c>) instead of base plus delta.</summary>
    DoraDeltaOnly,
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
    public bool SupportsDoraLora => true;   // #2375: every adapted site, routed experts and the two model sites included

    private DoraScaleCache? _doraCache;
    private DoraScaleCache Dora => LazyInitializer.EnsureInitialized(ref _doraCache, CreateDoraCache)!;   // one cache even for concurrent first admissions

    private DoraScaleCache CreateDoraCache()
    {
        var c = new DoraScaleCache(_threadPool);
        c.SetModelTables(_tokenEmbedWeight, _tokenEmbedQuantType, _outputWeight, _outputQuantType, Config.VocabSize, Config.HiddenSize);
        return c;
    }

    /// <summary>Test seam: the DoRA store (mutants, stored g).</summary>
    internal DoraScaleCache DoraStore => Dora;

    /// <summary>Test seam: layer count and expert count of a layer (0 for a non-MoE layer).</summary>
    internal int LayerCountForTest => _layers.Length;
    /// <summary>Threads of this model's compute pool (1 when none): timing and study tests assert it is above 1 (the 2-argument loader is single-threaded).</summary>
    internal int ComputeThreadsForTest => _threadPool?.ThreadCount ?? 1;
    internal int ExpertCountForTest(int layer) => _layers[layer].Moe?.NumExperts ?? 0;

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        NemotronHLora.Validate(adapter, nameof(NemotronHTransformerModel), _layers.Length, LoraSiteShape, ModelSiteSupport.BothWithDora, Config.VocabSize, Config.HiddenSize, appliesDora: true);
        Dora.Ensure(adapter, nameof(NemotronHTransformerModel), ResolveDoraBase);   // #2375: g once per (adapter, scale), from the base weights read in place
        _loraValidated = adapter;
    }

    internal (int In, int Out)? LoraSiteShape(int layer, string proj)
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
        nint g = ad.HasDora ? Dora.Get(ad, layer, proj) : 0;   // DoRA (#2375): 0 for a plain site; a magnitude site without a built g throws
        if (g == 0) { LoraProjection.Apply(ad, layer, proj, x, y, n, inDim, outDim, _threadPool); return; }
        if (LoraMutant == NemotronHLoraMutant.DoraDeltaOnly)
        {
            // wrong on purpose: y = base + g * delta
            var baseRows = new float[(long)n * outDim];
            new ReadOnlySpan<float>(y, baseRows.Length).CopyTo(baseRows);
            LoraProjection.Apply(ad, layer, proj, x, y, n, inDim, outDim, _threadPool, allowDora: true);
            var gv = new float[outDim];
            System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>((Half*)g, outDim), gv);
            for (int t = 0; t < n; t++)
                for (int j = 0; j < outDim; j++) { long i = (long)t * outDim + j; y[i] = baseRows[i] + gv[j] * (y[i] - baseRows[i]); }
            return;
        }
        LoraProjection.Apply(ad, layer, proj, x, y, n, inDim, outDim, _threadPool, allowDora: true);
        DoraScaleCache.Epilogue(g, default, y, n, outDim);   // g scales base + delta (no linear projection of Nemotron-H has a bias)
    }

    /// <summary>The base projection of an adapted site, for the DoRA norm pass: weight pointer, type, shape and the per-tensor output scale the forward applies (<c>ssm_in.scale</c> / <c>ssm_out.scale</c>).</summary>
    internal DoraBaseSite? ResolveDoraBase(int layer, string proj)
    {
        if ((uint)layer >= (uint)_layers.Length) return null;
        var lw = _layers[layer];
        int h = Config.HiddenSize;
        if (NemotronHLora.TryParseExpertSite(proj, out int e, out string kind))
        {
            if (lw.Moe is not { } m || e >= m.NumExperts) return null;
            int ed = NemotronHMoeExpertCompute.ExpertDim(m, h);
            return kind == "up_proj"
                ? new DoraBaseSite(NemotronHMoeExpertCompute.UpPointer(m, e), m.UpExpsQuantType, m.MoeIntermediateSize, ed)
                : new DoraBaseSite(NemotronHMoeExpertCompute.DownPointer(m, e), m.DownExpsQuantType, ed, m.MoeIntermediateSize);
        }
        switch (proj)
        {
            case "in_proj": return lw.Ssm is { } s ? new DoraBaseSite(s.InWeight, s.InQuantType, s.InOutputDim, s.InInputDim, s.InScale) : null;
            case "out_proj": return lw.Ssm is { } s2 ? new DoraBaseSite(s2.OutWeight, s2.OutQuantType, s2.OutOutputDim, s2.OutInputDim, s2.OutScale) : null;
            case "q_proj": return lw.Attention is { } a ? new DoraBaseSite(a.QWeight, a.QQuantType, a.QOutputDim, a.QInputDim) : null;
            case "k_proj": return lw.Attention is { } a2 ? new DoraBaseSite(a2.KWeight, a2.KQuantType, a2.KOutputDim, a2.KInputDim) : null;
            case "v_proj": return lw.Attention is { } a3 ? new DoraBaseSite(a3.VWeight, a3.VQuantType, a3.VOutputDim, a3.VInputDim) : null;
            case "o_proj": return lw.Attention is { } a4 ? new DoraBaseSite(a4.OWeight, a4.OQuantType, a4.OOutputDim, a4.OInputDim) : null;
            case "up_proj": return lw.Ffn is { } f ? new DoraBaseSite(f.UpWeight, f.UpQuantType, f.UpOutputDim, f.UpInputDim) : null;
            case "down_proj": return lw.Ffn is { } f2 ? new DoraBaseSite(f2.DownWeight, f2.DownQuantType, f2.DownOutputDim, f2.DownInputDim) : null;
            case NemotronHLora.Router: return lw.Moe is { } m1 ? new DoraBaseSite(m1.GateInpWeight, m1.GateInpQuantType, m1.NumExperts, h) : null;
            case NemotronHLora.LatentDown: return lw.Moe is { HasLatent: true } m2 ? new DoraBaseSite(m2.LatentDownWeight, m2.LatentDownQuantType, m2.LatentSize, h) : null;
            case NemotronHLora.LatentUp: return lw.Moe is { HasLatent: true } m3 ? new DoraBaseSite(m3.LatentUpWeight, m3.LatentUpQuantType, h, m3.LatentSize) : null;
            case NemotronHLora.SharedUp: return lw.Moe is { } m4 ? new DoraBaseSite(m4.UpShexpWeight, m4.UpShexpQuantType, m4.SharedIntermediateSize, h) : null;
            case NemotronHLora.SharedDown: return lw.Moe is { } m5 ? new DoraBaseSite(m5.DownShexpWeight, m5.DownShexpQuantType, h, m5.SharedIntermediateSize) : null;
            default: return null;
        }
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
        nint upG = up >= 0 && _lora.HasDora ? Dora.Get(_lora, up, names.Up[expert]) : 0, downG = down >= 0 && _lora.HasDora ? Dora.Get(_lora, down, names.Down[expert]) : 0;
        return new NemotronHMoeLora(_lora, up, down, names.Up[expert], names.Down[expert], upG, downG);
    }
}

/// <summary>The adapter hooks of one routed-expert compute: layers (negative = skipped) and site names of its up and down projections, plus their DoRA F16 <c>g</c> (0 = plain LoRA site, #2375).</summary>
internal readonly record struct NemotronHMoeLora(ILoraAdapter? Adapter, int UpLayer, int DownLayer, string? UpSite, string? DownSite, nint UpG = 0, nint DownG = 0);
