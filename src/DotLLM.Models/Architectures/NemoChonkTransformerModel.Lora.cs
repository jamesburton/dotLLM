using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;

namespace DotLLM.Models.Architectures;

/// <summary>Deliberately wrong LoRA implementations used to prove the oracle tests can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only.</summary>
internal enum NemoChonkLoraMutant
{
    /// <summary>Correct behaviour.</summary>
    None,
    /// <summary>The site(s) named by <see cref="NemoChonkTransformerModel.LoraMutantSite"/> are skipped (a trailing <c>*</c> matches a prefix).</summary>
    SkipSite,
    /// <summary>The adapter of another layer of the same kind (the next one, cyclically) is consulted.</summary>
    WrongLayer,
    /// <summary>The routed-expert down delta is added WITHOUT the routing weight.</summary>
    ExpertDeltaUnweighted,
    /// <summary>The routed-expert up delta joins after the clamped ReLU^2 instead of before it.</summary>
    UpDeltaAfterActivation,
    /// <summary>The router delta joins the probabilities after the sigmoid instead of the logits before it.</summary>
    RouterDeltaAfterSigmoid,
    /// <summary>DoRA: <c>g</c> scales the LoRA delta only (<c>base + g*delta</c>) instead of base plus delta.</summary>
    DoraDeltaOnly,
}

/// <summary>
/// Runtime LoRA and DoRA on the CPU nemochonk host (#2477, epic #2464 phase 5). The site contract is <see cref="NemoChonkLoraSites"/>. The delta is added after the base GEMM
/// (read in place, never merged), before whatever consumes the projection; DoRA's per-output <c>g</c> is built once per (adapter, scale) at admission from the base weights
/// read in place (<see cref="DoraScaleCache"/>, the shared #2375 store) and applied as <c>y = g (base + delta)</c> (no nemochonk projection has a bias). The recurrent state
/// of a sequence is bound to the adapter that advanced it (<see cref="RecurrentAdapterBinding"/>). The active adapter is an instance field set for the duration of one
/// forward; it stays active across the host's internal 512-token prefill slices.
/// </summary>
public sealed unsafe partial class NemoChonkTransformerModel
{
    private ILoraAdapter? _lora;
    private ILoraAdapter? _loraValidated;
    private (string[] Up, string[] Down)? _loraExperts;
    private int[]? _sameKindNext;

    internal NemoChonkLoraMutant LoraMutant { get; set; }
    internal string? LoraMutantSite { get; set; }

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public bool SupportsDoraLora => true;

    private DoraScaleCache? _doraCache;
    private DoraScaleCache Dora => LazyInitializer.EnsureInitialized(ref _doraCache, CreateDoraCache)!;

    private DoraScaleCache CreateDoraCache()
    {
        var c = new DoraScaleCache(_pool, allowMxfp4: true);   // the routed experts are MXFP4 (expert slab addressing: NemoChonkLoraTests.Dora_QuantizedBases_*)
        c.SetModelTables(_tokenEmbed, _tokenEmbedQt, _output.Ptr, _output.Qt, Config.VocabSize, Config.HiddenSize);
        return c;
    }

    /// <summary>Test seam: the DoRA store.</summary>
    internal DoraScaleCache DoraStore => Dora;

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        NemoChonkLoraSites.Validate(adapter, nameof(NemoChonkTransformerModel), Config, ModelSiteSupport.BothWithDora);
        Dora.Ensure(adapter, nameof(NemoChonkTransformerModel), ResolveDoraBase);
        _loraValidated = adapter;
    }

    /// <summary>LoRA-aware forward on the model-owned sequence state: the adapter is admitted whole before any state change, then applied at every site.</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardWithStateAndAdapter(tokenIds, positions, deviceId, _defaultState, adapter);

    /// <summary>Adapter + MTP overload: an MTP state is refused (no nextn block loaded, phase 3) rather than dropped by the interface default.</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
        => Forward(tokenIds, positions, deviceId, kvCache, adapter, mtpState, lastTokenLogitsOnly: false);

    /// <summary>The full overload (adapter + last-row hint); nemochonk has no MTP head loaded (phase 3), so an MTP state is refused rather than ignored.</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
    {
        if (mtpState is not null) throw new NotSupportedException("nemochonk does not load its MTP (nextn) block yet (epic #2464 phase 3).");
        return ForwardWithStateAndAdapter(tokenIds, positions, deviceId, _defaultState, adapter, lastTokenLogitsOnly);
    }

    /// <summary>Forward on an explicit sequence state with an optional adapter. A state advanced under one adapter (or none) refuses another until it is reset.</summary>
    public ITensor ForwardWithStateAndAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, NemoChonkSequenceState state, ILoraAdapter? adapter, bool lastTokenLogitsOnly = false)
    {
        if (adapter is null) return ForwardCore(tokenIds, positions, deviceId, state, lastTokenLogitsOnly);
        RequireAdapterAcceptable(adapter);
        var prev = _lora;
        _lora = adapter;
        try { return ForwardCore(tokenIds, positions, deviceId, state, lastTokenLogitsOnly); }
        finally { _lora = prev; }
    }

    /// <summary>The adapter key for (<paramref name="layer"/>, <paramref name="site"/>): the layer itself, or a mutant's deliberate mistake; negative = skip.</summary>
    private int LoraKey(int layer, string site)
    {
        switch (LoraMutant)
        {
            case NemoChonkLoraMutant.SkipSite when LoraSiteMatches(site, LoraMutantSite): return -1;
            case NemoChonkLoraMutant.WrongLayer: return SameKindNext(layer);
            default: return layer;
        }
    }

    /// <summary>The next layer with the same mixer and FFN kind (cyclic), so a wrong-layer adapter entry always has a matching shape.</summary>
    private int SameKindNext(int layer)
    {
        if (_sameKindNext is null)
        {
            var next = new int[_blocks.Length];
            for (int i = 0; i < next.Length; i++)
            {
                next[i] = i;
                for (int j = 1; j < next.Length; j++)
                {
                    var a = _blocks[i]; var b = _blocks[(i + j) % next.Length];
                    if (a.IsSsm == b.IsSsm && a.HasFfn == b.HasFfn && a.IsMoe == b.IsMoe) { next[i] = (i + j) % next.Length; break; }
                }
            }
            _sameKindNext = next;
        }
        return _sameKindNext[layer];
    }

    private static bool LoraSiteMatches(string proj, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? proj.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : proj == pattern);

    /// <summary>The base projection followed by the active adapter's delta (and DoRA epilogue) for (<paramref name="layer"/>, <paramref name="site"/>).</summary>
    private void GemmSite(MatRef w, string site, int layer, ReadOnlySpan<float> x, Span<float> y, int n)
    {
        Gemm(w, x, y, n);
        if (_lora is null) return;
        fixed (float* xp = x) fixed (float* yp = y)
            LayerLora(layer, site, xp, yp, n, w.In, w.Out);
    }

    /// <summary>Adds the active adapter's delta for (<paramref name="layer"/>, <paramref name="site"/>) to <paramref name="y"/> (<c>[n, outDim]</c>), then DoRA's <c>g</c> when the site has one.</summary>
    private void LayerLora(int layer, string site, float* x, float* y, int n, int inDim, int outDim)
    {
        var ad = _lora;
        if (ad is null) return;
        int key = LoraKey(layer, site);
        if (key < 0) return;
        nint g = ad.HasDora ? Dora.Get(ad, key, site) : 0;   // 0 for a plain site; a magnitude site without a built g throws
        if (g == 0) { LoraProjection.Apply(ad, key, site, x, y, n, inDim, outDim, _pool); return; }
        if (LoraMutant == NemoChonkLoraMutant.DoraDeltaOnly)
        {
            var baseRows = new float[(long)n * outDim];
            new ReadOnlySpan<float>(y, baseRows.Length).CopyTo(baseRows);
            LoraProjection.Apply(ad, key, site, x, y, n, inDim, outDim, _pool, allowDora: true);
            var gv = new float[outDim];
            System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>((Half*)g, outDim), gv);
            for (int t = 0; t < n; t++)
                for (int j = 0; j < outDim; j++) { long i = (long)t * outDim + j; y[i] = baseRows[i] + gv[j] * (y[i] - baseRows[i]); }
            return;
        }
        LoraProjection.Apply(ad, key, site, x, y, n, inDim, outDim, _pool, allowDora: true);
        DoraScaleCache.Epilogue(g, default, y, n, outDim);
    }

    /// <summary>The routed expert's delta of one projection (<paramref name="up"/>: <c>x[n, inDim] -> y[n, outDim]</c>).</summary>
    private void ExpertLora(int layer, int expert, bool up, float* x, float* y, int n, int inDim, int outDim)
    {
        if (_lora is null) return;
        var names = _loraExperts ??= NemoChonkLoraSites.ExpertSiteNames(_n.ExpertCount);
        LayerLora(layer, up ? names.Up[expert] : names.Down[expert], x, y, n, inDim, outDim);
    }

    /// <summary>Embedding LoRA (#2334): the delta (and DoRA g) joins the token row before it is copied into the three hyper-connection streams.</summary>
    private void EmbeddingLora(ILoraAdapter adapter, int token, Span<float> row)
    {
        if (LoraModelSites.Embedding(adapter) is not { } ew) return;
        if (LoraMutant == NemoChonkLoraMutant.SkipSite && LoraSiteMatches(LoraAdapter.EmbedTokensSite, LoraMutantSite)) return;
        ModelSiteLora.AddEmbeddingRow(adapter, in ew, token, row, Dora.Get(adapter, LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite));
    }

    /// <summary>LM-head LoRA (#2334): the post-head-norm rows <paramref name="first"/>.. of <paramref name="normed"/>, added to the raw logits in <paramref name="logits"/>.</summary>
    private void HeadLora(float[] normed, int first, int rows, float* logits)
    {
        if (_lora is not { } ad) return;
        if (LoraMutant == NemoChonkLoraMutant.SkipSite && LoraSiteMatches(LoraAdapter.LmHeadSite, LoraMutantSite)) return;
        fixed (float* hp = normed)
            ModelSiteLora.ApplyHead(ad, hp + (long)first * _hidden, logits, rows, _hidden, _vocab, _pool, Dora.Get(ad, LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite));
    }

    /// <summary>The base projection of an adapted site, for the DoRA norm pass (weights read in place).</summary>
    internal DoraBaseSite? ResolveDoraBase(int layer, string proj)
    {
        if ((uint)layer >= (uint)_blocks.Length) return null;
        var b = _blocks[layer];
        if (NemoChonkLoraSites.TryParseExpertSite(proj, out int e, out bool up))
        {
            if (!b.IsMoe || e >= _n.ExpertCount) return null;
            int lat = _n.MoeLatentSize, ff = b.ExpertFf;
            return up
                ? new DoraBaseSite(b.UpExps + (nint)(e * b.UpExpertBytes), b.UpQt, ff, lat)
                : new DoraBaseSite(b.DownExps + (nint)(e * b.DownExpertBytes), b.DownQt, lat, ff);
        }
        MatRef m = proj switch
        {
            NemoChonkLoraSites.AttnQ => b.Q,
            NemoChonkLoraSites.AttnK => b.K,
            NemoChonkLoraSites.AttnV => b.V,
            NemoChonkLoraSites.AttnOutput => b.Out,
            NemoChonkLoraSites.AttnGate => b.Gate,
            NemoChonkLoraSites.SsmAlpha => b.Alpha,
            NemoChonkLoraSites.SsmBeta => b.Beta,
            NemoChonkLoraSites.IndexerQ => b.IdxQ,
            NemoChonkLoraSites.IndexerK => b.IdxK,
            NemoChonkLoraSites.IndexerProj => b.IdxProj,
            NemoChonkLoraSites.FfnUp => b.Up,
            NemoChonkLoraSites.FfnDown => b.Down,
            NemoChonkLoraSites.Router => b.Router,
            NemoChonkLoraSites.LatentDown => b.LatentDown,
            NemoChonkLoraSites.LatentUp => b.LatentUp,
            NemoChonkLoraSites.SharedUp => b.SharedUp,
            NemoChonkLoraSites.SharedDown => b.SharedDown,
            _ => default,
        };
        return m.Ptr == 0 ? null : new DoraBaseSite(m.Ptr, m.Qt, m.Out, m.In);
    }
}
