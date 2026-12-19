using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Runtime LoRA for the dense Qwen3.5+ hybrid (Bonsai 2 / 2.5), issue #2097. The delta <c>y += (alpha / rank) (x B) A</c> is added in place after the
/// base GEMM of every adapted projection - GDN <c>in_proj_qkv / in_proj_z / in_proj_a / in_proj_b / out_proj</c>, full-attention <c>q_proj</c> (the fused
/// <c>[q | gate]</c>) <c>/ k_proj / v_proj / o_proj</c> and the dense FFN <c>gate_proj / up_proj / down_proj</c> - and never merged into the weights, so the
/// packed ternary / Q2_0 base stays packed (precision rule 2). <c>x</c> is the activation BEFORE any Hadamard rotation (an adapter is expressed in the
/// unfolded basis). Image-embedding rows and the text rows after them go through the same layers, so they carry the delta too, exactly as llama.cpp applies a
/// context adapter to every row of the text graph (the mmproj encoder runs in its own graph with no adapter). The adapter is consulted for the duration of
/// one forward only (<see cref="_lora"/>); the model is single-threaded per instance, like every other forward state here.
/// </summary>
public sealed unsafe partial class Qwen3HybridDenseTransformerModel
{
    private ILoraAdapter? _lora;
    private ILoraAdapter? _loraValidated;

    /// <summary>Test seam (mutants): which LoRA application the forward gets wrong. None in production.</summary>
    internal enum LoraMutant { None, SkipImageRows, SkipTextRows, ApplyTwice }

    internal LoraMutant LoraMut { get; set; }

    /// <summary>
    /// Measurement seam (#2110): 0 = the normal CPU delta; otherwise a scalar delta whose stage-1 <c>tmp</c> is reduced in a chosen order:
    /// 1 sequential F32, 2 sequential F32 then rounded to BF16 (RNE), 3 the CUDA fused kernel's order (<see cref="LoraTmpEmuBlock"/> strided FMA partials, warp shuffle tree,
    /// warp sums added in order), 4 exact (double accumulation, rounded to F32), 5 reverse sequential F32, 6 like 3 without FMA.
    /// </summary>
    internal int LoraTmpEmulation { get; set; }

    /// <summary>Emulate only on layers below this index (the GPU head of a GPU/CPU split: the CUDA delta runs there, the CPU tail runs the plain CPU delta); all layers by default.</summary>
    internal int LoraTmpEmuLayerCount { get; set; } = int.MaxValue;

    /// <summary>Block size of the emulated CUDA reduction (mode 3 / 6): 32, 64, 128 (the kernel's) or 256.</summary>
    internal int LoraTmpEmuBlock { get; set; } = 128;

    /// <summary>Per projection: max and mean relative error of the emulated F32 tmp against the exact double sum, and the mean |sum|/sum|terms| (cancellation).</summary>
    internal Dictionary<string, (double MaxRel, double SumRel, double SumCancel, long N)> LoraTmpEmuStats { get; } = new();

    private readonly Dictionary<(nint, nint), (float[] B, float[] A)> _loraEmuCache = new();

    private static float Bf16Rne(float v)
    {
        if (float.IsNaN(v)) return v;
        uint u = BitConverter.SingleToUInt32Bits(v);
        if ((u & 0x7F800000u) == 0x7F800000u) return v;
        u += 0x7FFFu + ((u >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(u & 0xFFFF0000u);
    }

    private static float LoraW(nint h, LoraWeightDType dt, long i) => dt switch
    {
        LoraWeightDType.F16 => (float)((Half*)h)[i],
        LoraWeightDType.BF16 => BitConverter.UInt32BitsToSingle((uint)((ushort*)h)[i] << 16),
        _ => ((float*)h)[i],
    };

    private float EmuReduce(float* x, float[] b, long bOff, int n, int mode, out double exact, out double absSum)
    {
        double d = 0, ad = 0;
        for (int i = 0; i < n; i++) { double pr = (double)b[bOff + i] * x[i]; d += pr; ad += Math.Abs(pr); }
        exact = d; absSum = ad;
        switch (mode)
        {
            case 4: return (float)d;
            case 5: { float a = 0; for (int i = n - 1; i >= 0; i--) a += x[i] * b[bOff + i]; return a; }
            case 3:
            case 6:
            {
                int B = LoraTmpEmuBlock;
                bool fma = mode == 3;
                var part = new float[B];
                for (int tid = 0; tid < B; tid++)
                {
                    float a = 0;
                    for (int k = tid; k < n; k += B) a = fma ? MathF.FusedMultiplyAdd(b[bOff + k], x[k], a) : a + b[bOff + k] * x[k];
                    part[tid] = a;
                }
                float sum = 0;
                var v = new float[32];
                var nv = new float[32];
                for (int w = 0; w < B / 32; w++)
                {
                    for (int l = 0; l < 32; l++) v[l] = part[w * 32 + l];
                    for (int o = 16; o > 0; o >>= 1)
                    {
                        for (int l = 0; l < 32; l++) nv[l] = v[l] + (l + o < 32 ? v[l + o] : v[l]);
                        (v, nv) = (nv, v);
                    }
                    sum += v[0];
                }
                return sum;
            }
            default: { float a = 0; for (int i = 0; i < n; i++) a += x[i] * b[bOff + i]; return mode == 2 ? Bf16Rne(a) : a; }
        }
    }

    private void ApplyLoraTmpEmulated(float* x, LoraLayerWeights w, float* y, int seqLen, int inDim, int outDim, int rank, float scale, string proj)
    {
        int mode = LoraTmpEmulation;
        if (!_loraEmuCache.TryGetValue((w.BHandle, w.AHandle), out var wf))
        {
            var bf = new float[(long)rank * inDim]; for (long i = 0; i < bf.Length; i++) bf[i] = LoraW(w.BHandle, w.WeightDType, i);
            var af = new float[(long)outDim * rank]; for (long i = 0; i < af.Length; i++) af[i] = LoraW(w.AHandle, w.ResolvedAWeightDType, i);
            _loraEmuCache[(w.BHandle, w.AHandle)] = wf = (bf, af);
        }
        var tmp = new float[rank];
        bool fmaA = mode is 3;
        for (int t = 0; t < seqLen; t++)
        {
            for (int r = 0; r < rank; r++)
            {
                tmp[r] = EmuReduce(x + (long)t * inDim, wf.B, (long)r * inDim, inDim, mode, out double exact, out double absSum);
                double rel = exact == 0 ? 0 : Math.Abs(tmp[r] - exact) / Math.Abs(exact);
                LoraTmpEmuStats.TryGetValue(proj, out var st);
                LoraTmpEmuStats[proj] = (Math.Max(st.MaxRel, rel), st.SumRel + rel, st.SumCancel + (absSum == 0 ? 1 : Math.Abs(exact) / absSum), st.N + 1);
            }
            for (int o = 0; o < outDim; o++)
            {
                float d = 0;
                for (int r = 0; r < rank; r++) d = fmaA ? MathF.FusedMultiplyAdd(wf.A[(long)o * rank + r], tmp[r], d) : d + wf.A[(long)o * rank + r] * tmp[r];
                y[(long)t * outDim + o] = fmaA ? MathF.FusedMultiplyAdd(scale, d, y[(long)t * outDim + o]) : y[(long)t * outDim + o] + scale * d;
            }
        }
    }

    /// <summary>Test seam: called with (layer, proj, y, seqLen, outDim, afterDelta) around every applied delta, to observe the projection output without and with it.</summary>
    internal Action<int, string, nint, int, int, bool>? LoraSiteTap { get; set; }

    /// <summary>Rows of the current forward that are image embeddings (set by <c>PrepareVision</c> only while a mutant is armed).</summary>
    private bool[]? _loraImageRowMask;

    private ITensor ForwardLora(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
                                ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly, IGdnState? gdnState = null)
    {
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache, gdnState, mtpState, lastTokenLogitsOnly);
        ValidateLoraAdapter(adapter);
        // #2131: a zero-scale adapter is exactly a no-adapter request on every host (bit-identical base forward, every state passed through: the request's GDN state, the MTP state's
        // hidden-row capture), so the GPU hosts' zero-scale shortcut and this reference agree, MTP included.
        if (LoraScale.IsZero(adapter)) return Forward(tokenIds, positions, deviceId, kvCache, gdnState, mtpState, lastTokenLogitsOnly);
        _lora = adapter;   // consulted by the projections for the duration of this call only (not reentrant, like every forward state here)
        try { return Forward(tokenIds, positions, deviceId, kvCache, gdnState, mtpState, lastTokenLogitsOnly); }
        finally { _lora = null; }
    }

    /// <inheritdoc/>
    /// <remarks>Admission surface: the forward's own validation, reported as a refusal before any request runs (#2143).</remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        try { ValidateLoraAdapter(adapter); }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException and not LoraNotSupportedException)
        { throw new LoraNotSupportedException(ex.Message); }
    }

    /// <summary>The F16 per-vocab-row DoRA g of the LM head for a window adapter (host memory owned by the supplier), set by the split host (#2333). Null on a standalone model, which refuses DoRA.</summary>
    internal Func<ILoraAdapter, nint>? HeadDoraGProvider { get; set; }

    /// <summary>The tail's LM-head base table (host pointer, stored type) and its Hadamard rotator when the head is folded, for the split host's DoRA norms (#2333).</summary>
    internal (nint Ptr, DotLLM.Core.Configuration.QuantizationType Qt, HadamardActivationRotator? Rotator) HeadTableForDora => (_outputWeight, _outputQuantType, _hadamard);

    private nint _headDoraG;   // the current forward's head g (0 = plain LoRA)

    private void ValidateLoraAdapter(ILoraAdapter adapter, bool tailHeadDora = false)
    {
        if (!tailHeadDora && ReferenceEquals(adapter, _loraValidated)) return;
        if (tailHeadDora)   // the split tail applies DoRA at the LM head only (its window carries no embedding site); a layer-site magnitude stays refused by name (#2375)
            DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(Qwen3HybridDenseTransformerModel), new ModelSiteSupport(true, true, Dora: true));
        else
            DotLLM.Core.Lora.LoraDora.RequireNone(adapter, nameof(Qwen3HybridDenseTransformerModel));   // #2171
        var entries = adapter.EnumerateWeights()
            ?? throw new NotSupportedException($"LoRA adapter '{adapter.Name}' cannot enumerate its sites; the Qwen3.5 hybrid validates every site before compute.");
        var kinds = _layout.LayerKind;
        // The embedding gather and the LM-head delta (#2334): model-level sites, applied by EmbedTokens / the head (not by a layer); admitted through the shared check.
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(Qwen3HybridDenseTransformerModel), Config.VocabSize, Config.HiddenSize, tailHeadDora ? new ModelSiteSupport(true, true, Dora: true) : ModelSiteSupport.Both);
        foreach (var (layer, proj, region, w) in entries)
        {
            if (LoraModelSites.IsModelSiteEntry(layer)) continue;
            if (region != LoraRegion.Any)
                throw new NotSupportedException($"LoRA adapter '{adapter.Name}': region-scoped entries ('{proj}', {region}) are not supported by the Qwen3.5 hybrid.");
            if ((uint)layer >= (uint)_layers.Length)
                throw new ArgumentException($"LoRA adapter '{adapter.Name}' targets layer {layer}; the model has {_layers.Length} layers.");
            var lw = _layers[layer];
            bool gdn = kinds[layer] == HybridLayerKind.GatedDeltaNet;
            // A site whose layer block is absent (a kind table out of step with the layers) falls through to the typed refusal below, never a null dereference.
            (int inDim, int outDim) = proj switch
            {
                "in_proj_qkv" when gdn && lw.Gdn is not null => (lw.Gdn.QkvInputDim, lw.Gdn.QkvOutputDim),
                "in_proj_z" when gdn && lw.Gdn is not null => (lw.Gdn.GateInputDim, lw.Gdn.GateOutputDim),
                "in_proj_a" when gdn && lw.Gdn is not null => (lw.Gdn.AlphaInputDim, lw.Gdn.AlphaOutputDim),
                "in_proj_b" when gdn && lw.Gdn is not null => (lw.Gdn.BetaInputDim, lw.Gdn.BetaOutputDim),
                "out_proj" when gdn && lw.Gdn is not null => (lw.Gdn.OutInputDim, lw.Gdn.OutOutputDim),
                "q_proj" when !gdn && lw.FullAttn is not null => (lw.FullAttn.QInputDim, lw.FullAttn.QOutputDim),
                "k_proj" when !gdn && lw.FullAttn is not null => (lw.FullAttn.KInputDim, lw.FullAttn.KOutputDim),
                "v_proj" when !gdn && lw.FullAttn is not null => (lw.FullAttn.VInputDim, lw.FullAttn.VOutputDim),
                "o_proj" when !gdn && lw.FullAttn is not null => (lw.FullAttn.OInputDim, lw.FullAttn.OOutputDim),
                "gate_proj" => (lw.GateInputDim, lw.GateOutputDim),
                "up_proj" => (lw.UpInputDim, lw.UpOutputDim),
                "down_proj" => (lw.DownInputDim, lw.DownOutputDim),
                _ => throw new NotSupportedException(
                    $"LoRA adapter '{adapter.Name}': '{proj}' is not an adaptable site on layer {layer} ({(gdn ? "Gated DeltaNet" : "full attention")}) of the Qwen3.5 hybrid."),
            };
            if (w.InputDim != inDim || w.OutputDim != outDim)
                throw new ArgumentException(
                    $"LoRA adapter '{adapter.Name}' layer {layer} '{proj}' is {w.InputDim}x{w.OutputDim}; the base projection is {inDim}x{outDim}.");
        }
        if (!tailHeadDora) _loraValidated = adapter;
    }

    /// <summary>Adds the adapter's delta for <paramref name="proj"/> of <paramref name="layer"/> to <paramref name="y"/> when the current forward carries an adapter that targets it.</summary>
    private void ApplyLora(int layer, string proj, float* x, float* y, int seqLen, int inDim, int outDim)
    {
        var a = _lora;
        if (a is null) return;
        if (a.GetLayerWeights(layer, proj) is not { } w) return;
        float scale = a.ScaleFor(in w);
        int rank = a.RankFor(in w);   // this site's own rank (#2172)
        LoraSiteTap?.Invoke(layer, proj, (nint)y, seqLen, outDim, false);
        if (LoraTmpEmulation != 0 && layer < LoraTmpEmuLayerCount) { ApplyLoraTmpEmulated(x, w, y, seqLen, inDim, outDim, rank, scale, proj); LoraSiteTap?.Invoke(layer, proj, (nint)y, seqLen, outDim, true); return; }
        int passes = LoraMut == LoraMutant.ApplyTwice ? 2 : 1;
        for (int p = 0; p < passes; p++)
        {
            if (LoraMut is LoraMutant.SkipImageRows or LoraMutant.SkipTextRows)
            {
                // Mutant seam: apply the delta to only the rows the mutant keeps (contiguous runs).
                var mask = _loraImageRowMask;   // null = no image rows in this call (every row is text, e.g. decode after an image)
                bool keepImage = LoraMut == LoraMutant.SkipTextRows;
                int t = 0;
                while (t < seqLen)
                {
                    bool keep = (mask is not null && mask[t]) == keepImage;
                    int e = t + 1;
                    while (e < seqLen && ((mask is not null && mask[e]) == keepImage) == keep) e++;
                    if (keep)
                        LoraDelta.Apply(x + (long)t * inDim, (void*)w.BHandle, (void*)w.AHandle, y + (long)t * outDim, e - t, inDim, outDim, rank, scale,
                                        w.WeightDType, w.ResolvedAWeightDType);
                    t = e;
                }
                continue;
            }
            LoraDelta.Apply(x, (void*)w.BHandle, (void*)w.AHandle, y, seqLen, inDim, outDim, rank, scale, w.WeightDType, w.ResolvedAWeightDType);
        }
        LoraSiteTap?.Invoke(layer, proj, (nint)y, seqLen, outDim, true);
    }

    private void FillLoraImageRowMask(ReadOnlySpan<int> positions, IReadOnlyList<ImageSpan> images)
    {
        if (_loraImageRowMask is null || _loraImageRowMask.Length < positions.Length) _loraImageRowMask = new bool[positions.Length];
        for (int r = 0; r < positions.Length; r++)
        {
            bool img = false;
            for (int i = 0; i < images.Count && !img; i++) img = positions[r] >= images[i].Start && positions[r] < images[i].End;
            _loraImageRowMask[r] = img;
        }
    }
}
