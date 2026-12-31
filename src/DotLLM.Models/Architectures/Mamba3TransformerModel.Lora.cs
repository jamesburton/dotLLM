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

    /// <summary>
    /// Test seam (#2164): compute each site delta as the GPU fused kernels do with a BF16 stage-1 tmp (the CUDA / Vulkan product default since #2142): <c>tmp = x B</c> in
    /// F32, rounded to BF16 (round to nearest even), then <c>y += scale * A tmp</c> in F32. A CPU prediction of the BF16-tmp error, so GPU bounds rest on a number. Needs F32 factors.
    /// </summary>
    internal bool LoraEmulateBf16Tmp { get; set; }

    private static float Bf16Rne(float v)
    {
        if (float.IsNaN(v)) return v;
        uint u = BitConverter.SingleToUInt32Bits(v);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(u & 0xFFFF0000u);
    }

    private static void ApplyBf16TmpDelta(ILoraAdapter ad, int layer, string site, float* x, float* y, int n, int inDim, int outDim)
    {
        if (ad.GetLayerWeights(layer, site) is not { } w) return;
        if (w.WeightDType != LoraWeightDType.F32 || w.ResolvedAWeightDType != LoraWeightDType.F32)
            throw new NotSupportedException("The BF16-tmp emulation reads F32 factors only.");
        int rank = ad.RankFor(in w);   // this site's own rank and scale (#2172)
        float scale = ad.ScaleFor(in w);
        float* B = (float*)w.BHandle, A = (float*)w.AHandle;
        var tmp = new float[rank];
        for (int t = 0; t < n; t++)
        {
            for (int r = 0; r < rank; r++)
            {
                float s = 0;
                for (int k = 0; k < inDim; k++) s += B[(long)r * inDim + k] * x[(long)t * inDim + k];
                tmp[r] = Bf16Rne(s);
            }
            for (int m = 0; m < outDim; m++)
            {
                float d = 0;
                for (int r = 0; r < rank; r++) d += A[(long)m * rank + r] * tmp[r];
                y[(long)t * outDim + m] += scale * d;
            }
        }
    }

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        LoraDora.RequireNone(adapter, nameof(Mamba3TransformerModel));   // DoRA is not additive: refused by name, first, before any field is read (#2171)
        if (ReferenceEquals(adapter, _loraValidated)) return;
        Mamba3Lora.Validate(adapter, nameof(Mamba3TransformerModel), Config.NumLayers, LoraSiteShape, ModelSiteSupport.Both, Config.VocabSize, Config.HiddenSize);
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
        // #2164 review: a zero scale makes every delta zero, and adding it would still turn -0 into +0; the base forward is the bit-identical answer (and binds the state to the base model).
        if (LoraScale.IsZero(adapter)) return Forward(tokenIds, positions, deviceId, kvCache: null, mambaState);
        var prev = _lora;
        _lora = adapter;
        try { return Forward(tokenIds, positions, deviceId, kvCache: null, mambaState); }
        finally { _lora = prev; }
    }

    /// <summary>
    /// Whole-batch admission (#2164 review), before ANY request runs: every adapter is admitted, every state is a <see cref="Mamba3State"/>, and every state can be bound to its
    /// request's effective adapter (a zero-scale adapter runs the base forward). A refusal leaves every state untouched.
    /// </summary>
    internal void AdmitBatch(IReadOnlyList<SequenceForwardRequest> requests)
    {
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            if (r.MambaState is not null and not Mamba3State)
                throw new ArgumentException($"Mamba3TransformerModel requires a Mamba3State; request[{i}] has {r.MambaState.GetType().Name}.", nameof(requests));
            if (r.Adapter is { } a) RequireAdapterAcceptable(a);
        }
        RecurrentAdapterBinding.RequireBatch(requests.Select((r, i) => ((r.MambaState as Mamba3State)?.AdapterBinding,
            r.Adapter is { } a && !LoraScale.IsZero(a) ? a : null, $"request[{i}]'s {nameof(Mamba3State)}")));
    }

    // One delegate per layer, built once (#2164 review: the hook used to allocate a closure per layer per forward on the hot path); it reads the active adapter when called.
    private Mamba3LoraSite[]? _loraHooks;

    /// <summary>The block hook for <paramref name="layer"/>, or null without an active adapter (the zero-cost path).</summary>
    private Mamba3LoraSite? LoraHook(int layer)
    {
        if (_lora is null) return null;
        var hooks = _loraHooks ??= Enumerable.Range(0, Config.NumLayers).Select(l => (Mamba3LoraSite)((site, x, y, n, inDim, outDim) => ApplyLoraSite(l, site, x, y, n, inDim, outDim))).ToArray();
        return hooks[layer];
    }

    private void ApplyLoraSite(int layer, string site, ReadOnlySpan<float> x, Span<float> y, int n, int inDim, int outDim)
    {
        var ad = _lora;
        if (ad is null) return;
        {
            int key = layer;
            switch (LoraMutant)
            {
                case Mamba3LoraMutant.SkipSite when LoraMutantSite is null || LoraMutantSite == site: return;
                case Mamba3LoraMutant.WrongLayer: key = (layer + 1) % Config.NumLayers; break;
            }
            // A site at scale 0 keeps the base projection's output untouched (a zero delta would still turn -0 into +0): per-site, never the adapter-wide scale (#2207).
            if (ad.GetLayerWeights(key, site) is { } sw && ad.ScaleFor(in sw) == 0f) return;
            ILoraAdapter use = LoraMutant == Mamba3LoraMutant.UnscaledDelta ? new ScaledLoraAdapter(ad, ad.Rank / ad.Alpha) : ad;
            fixed (float* xp = x) fixed (float* yp = y)
            {
                if (LoraEmulateBf16Tmp) ApplyBf16TmpDelta(use, key, site, xp, yp, n, inDim, outDim);
                else LoraProjection.Apply(use, key, site, xp, yp, n, inDim, outDim, threadPool: null);
            }
        }
    }
}
