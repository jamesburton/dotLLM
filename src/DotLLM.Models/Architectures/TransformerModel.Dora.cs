using System.Buffers;
using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Models.Architectures;

/// <summary>
/// DoRA (weight-decomposed LoRA, PEFT <c>use_dora=true</c>) on the dense CPU host (#2171, part of #2143).
/// </summary>
/// <remarks>
/// <para>
/// PEFT: <c>y = base(x) + (g - 1) * (base(x) - b) + g * s * lora(x)</c>, i.e. <c>y = g (.) (W0 x + s B A x) + b</c> with
/// <c>g = m / ||W0 + s*B*A||</c> per output row (<c>peft/tuners/lora/dora.py</c> lines 85-91 and 132-166). The bias is NOT scaled.
/// The delta is added exactly as for plain LoRA; one per-output scale follows it: <c>y = g * y + (1 - g) * b</c>, applied in place on the site's
/// output (which already holds <c>W0 x + b + s B A x</c>), so no activation buffer is added.
/// </para>
/// <para>
/// <c>g</c> is formed ONCE per (adapter, model, effective scale) the first time the adapter is admitted, by <see cref="DoraScale"/> streaming the base
/// weight row by row through the kernels' own dequantizers (never a weight copy), and stored F16 (2 bytes per output feature per site).
/// </para>
/// </remarks>
public sealed unsafe partial class TransformerModel
{
    /// <summary>The per-site <c>g</c> vectors of one (adapter, scale) on this model, F16 in native memory.</summary>
    private sealed class DoraScaleSet : IDisposable
    {
        public readonly Dictionary<(int Layer, string Proj), nint> G = [];
        public long StoredBytes;
        public double BuildMilliseconds;
        public long ElementsStreamed;

        public void Dispose()
        {
            foreach (var p in G.Values) NativeMemory.AlignedFree((void*)p);
            G.Clear();
            GC.SuppressFinalize(this);
        }

        ~DoraScaleSet()
        {
            foreach (var p in G.Values) NativeMemory.AlignedFree((void*)p);
        }
    }

    private sealed class DoraEntry
    {
        public readonly Dictionary<int, DoraScaleSet> ByScaleBits = [];
    }

    private readonly ConditionalWeakTable<LoraAdapter, DoraEntry> _doraScales = new();
    private readonly object _doraLock = new();

    /// <inheritdoc/>
    public bool SupportsDoraLora => true;

    /// <summary>
    /// Wall-clock milliseconds, stored bytes and streamed weight elements of the most recent DoRA norm pass on this model (0 when none ran). Diagnostic.
    /// </summary>
    public (double Milliseconds, long StoredBytes, long WeightElements) LastDoraNormPass { get; private set; }

    private static readonly string[] DoraDenseSites = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "attn_gate"];

    /// <summary>
    /// Refuses (by name, never a silent drop) every DoRA adapter shape this host cannot apply exactly: MoE / MLA / diffusion models, entries that are not one
    /// of the seven dense projections, region-tagged entries, and base types whose logical weight needs a per-tensor scale a row decode does not carry.
    /// </summary>
    private void RequireDoraAcceptable(ILoraAdapter adapter)
    {
        if (Config.MlaConfig is not null || Config.Moe is not null || Config.DiffusionConfig is not null)
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' is a DoRA adapter; {nameof(TransformerModel)} applies DoRA on dense attention and dense FFN only. "
                + "This model is MoE / MLA / diffusion: its expert, latent-attention and region sites have no per-output scale hook yet (#2143).");
        if (adapter.EnumerateWeights() is not { } entries)
            throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' is a DoRA adapter that cannot enumerate its tensors; it cannot be admitted.");
        List<string>? bad = null;
        foreach (var (layer, proj, region, w) in entries)
        {
            if (!w.HasMagnitude) { (bad ??= []).Add($"layer {layer} '{proj}' has no magnitude vector"); continue; }
            if (LoraModelSites.IsModelSiteEntry(layer))
            {
                // the embedding / LM-head sites (#2334): g from ModelSiteDora over the base table, which must be row-decodable
                bool emb = proj == LoraAdapter.EmbedTokensSite;
                var tqt = emb ? _weights.TokenEmbedQuantType : _weights.OutputQuantType;
                nint tp = emb ? _weights.TokenEmbedWeight : _weights.OutputWeight;
                if (tp == 0 || !ModelSiteDora.IsRowDecodable(tqt)) (bad ??= []).Add($"'{proj}' (base table type {tqt})");
                continue;
            }
            if (region != LoraRegion.Any || layer < 0 || Array.IndexOf(DoraDenseSites, proj) < 0)
            {
                (bad ??= []).Add($"layer {layer} '{proj}' region {region}");
                continue;
            }
            if (!TryGetDoraBaseSite(layer, proj, out nint wPtr, out var qt, out _, out _, out _) || wPtr == 0 || !DoraRowDecodable(qt))
                (bad ??= []).Add($"layer {layer} '{proj}' (base weight type {qt})");
        }
        if (bad is not null)
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' is a DoRA adapter and {nameof(TransformerModel)} cannot apply it at: {string.Join("; ", bad.Take(8))}"
                + $"{(bad.Count > 8 ? $"; and {bad.Count - 8} more" : "")}. DoRA runs on dense q/k/v/o and gate/up/down sites over row-decodable base weights "
                + "(F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q2_K..Q6_K/IQ4_NL/IQ4_XS; other types, e.g. I2_S / NVFP4 with a per-tensor scale outside the row, are refused); the adapter is refused rather than partly applied.");
    }

    /// <summary>
    /// Allow-list of base types whose logical weight is exactly what <see cref="Dequantize.ToFloat32"/> decodes from a ROW pointer (verified by the norm-pass kernel
    /// test). Anything else (I2_S / NVFP4 per-tensor scale outside the row, factorized / LittleBit / ternary-packed formats whose row stride is not defined) is refused at
    /// admission rather than failing inside the first forward.
    /// </summary>
    private static bool DoraRowDecodable(QuantizationType qt) => qt is
        QuantizationType.F32 or QuantizationType.F16 or QuantizationType.BF16 or QuantizationType.Q8_0 or QuantizationType.Q4_0 or QuantizationType.Q4_1
        or QuantizationType.Q5_0 or QuantizationType.Q5_1 or QuantizationType.Q2_K or QuantizationType.Q3_K or QuantizationType.Q4_K or QuantizationType.Q5_K
        or QuantizationType.Q6_K or QuantizationType.IQ4_NL or QuantizationType.IQ4_XS;

    /// <summary>Resolves the base weight of a dense site: pointer, storage type, [outputDim, inputDim] and bias (null when none).</summary>
    private bool TryGetDoraBaseSite(int layer, string proj, out nint weight, out QuantizationType qt, out int outputDim, out int inputDim, out float[]? bias)
    {
        weight = 0; qt = QuantizationType.F32; outputDim = inputDim = 0; bias = null;
        if ((uint)layer >= (uint)_weights.Layers.Length) return false;
        ref readonly var lw = ref _weights.Layers[layer];
        switch (proj)
        {
            case "q_proj": weight = lw.QWeight; qt = lw.QQuantType; outputDim = lw.QOutputDim; inputDim = lw.QInputDim; bias = lw.QBias; return true;
            case "k_proj": weight = lw.KWeight; qt = lw.KQuantType; outputDim = lw.KOutputDim; inputDim = lw.KInputDim; bias = lw.KBias; return true;
            case "v_proj": weight = lw.VWeight; qt = lw.VQuantType; outputDim = lw.VOutputDim; inputDim = lw.VInputDim; bias = lw.VBias; return true;
            case "o_proj": weight = lw.OWeight; qt = lw.OQuantType; outputDim = lw.OOutputDim; inputDim = lw.OInputDim; bias = lw.OBias; return true;
            case "gate_proj": weight = lw.GateWeight; qt = lw.GateQuantType; outputDim = lw.GateOutputDim; inputDim = lw.GateInputDim; bias = lw.GateBias; return true;
            case "up_proj": weight = lw.UpWeight; qt = lw.UpQuantType; outputDim = lw.UpOutputDim; inputDim = lw.UpInputDim; bias = lw.UpBias; return true;
            case "down_proj": weight = lw.DownWeight; qt = lw.DownQuantType; outputDim = lw.DownOutputDim; inputDim = lw.DownInputDim; bias = lw.DownBias; return true;
            case "attn_gate": weight = lw.AttnGateWeight; qt = lw.AttnGateQuantType; outputDim = lw.AttnGateOutputDim; inputDim = lw.AttnGateInputDim; bias = null; return true;   // muse-glimmer gated attention (#2375): the DoRA scale joins the pre-sigmoid logits like the delta
            default: return false;
        }
    }

    /// <summary>Builds (once per adapter and effective scale) and caches the DoRA <c>g</c> vectors for <paramref name="adapter"/>.</summary>
    private void EnsureDoraScales(ILoraAdapter adapter)
    {
        if (!adapter.HasDora) return;
        var concrete = LoraAdapter.AsConcrete(adapter)
            ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' is a DoRA adapter of an unknown implementation ({adapter.GetType().Name}); only the loaded {nameof(LoraAdapter)} (optionally scaled) can be admitted.");
        int scaleBits = LoraAdapterMath.ScaleKey(adapter);
        lock (_doraLock)   // every read of ByScaleBits is under the lock: admission can run on a server thread while another request forwards
        {
            var entry = _doraScales.GetOrCreateValue(concrete);
            if (entry.ByScaleBits.ContainsKey(scaleBits)) return;
            var set = BuildDoraScales(adapter);
            entry.ByScaleBits[scaleBits] = set;
            Console.Error.WriteLine($"[dora] '{adapter.Name}': row-norm pass {set.BuildMilliseconds:F0} ms over {set.ElementsStreamed:N0} weight elements, {set.StoredBytes:N0} B of F16 g");
        }
    }

    private DoraScaleSet BuildDoraScales(ILoraAdapter adapter)
    {
        var set = new DoraScaleSet();
        long t0 = Stopwatch.GetTimestamp();
        float* norms = null;
        int normsCap = 0;
        try
        {
            foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
            {
                if (!w.HasMagnitude) continue;
                if (LoraModelSites.IsModelSiteEntry(layer))
                {
                    // embedding / LM head (#2334): one streaming pass over the base table through ModelSiteDora; g stored F16 like every other site
                    bool emb = proj == LoraAdapter.EmbedTokensSite;
                    nint table = emb ? _weights.TokenEmbedWeight : _weights.OutputWeight;
                    var tqt = emb ? _weights.TokenEmbedQuantType : _weights.OutputQuantType;
                    float[] gs = ModelSiteDora.ComputeG(in w, proj, table, tqt, Config.VocabSize, Config.HiddenSize, LoraAdapterMath.SiteRank(adapter, in w), LoraAdapterMath.SiteScale(adapter, in w), _threadPool);
                    var gh = (Half*)NativeMemory.AlignedAlloc((nuint)(gs.Length * sizeof(ushort)), 64);
                    set.G[(layer, proj)] = (nint)gh;
                    for (int i = 0; i < gs.Length; i++) gh[i] = (Half)gs[i];
                    set.StoredBytes += (long)gs.Length * sizeof(ushort);
                    set.ElementsStreamed += (long)Config.VocabSize * Config.HiddenSize;
                    continue;
                }
                if (!TryGetDoraBaseSite(layer, proj, out nint wPtr, out var qt, out int outDim, out int inDim, out _) || wPtr == 0)
                    throw new LoraNotSupportedException($"DoRA: no base weight for layer {layer} '{proj}'.");
                if (w.OutputDim != outDim || w.InputDim != inDim)
                    throw new InvalidOperationException($"DoRA adapter '{adapter.Name}' layer {layer} '{proj}' shape {w.InputDim}x{w.OutputDim} does not match the base projection {inDim}x{outDim}.");

                if (normsCap < outDim)
                {
                    if (norms != null) NativeMemory.AlignedFree(norms);
                    norms = (float*)NativeMemory.AlignedAlloc((nuint)(outDim * sizeof(float)), 64);
                    normsCap = outDim;
                }
                DoraScale.ComputeRowNorms((byte*)wPtr, qt, outDim, inDim, (void*)w.AHandle, w.ResolvedAWeightDType, (void*)w.BHandle, w.WeightDType,
                                          LoraAdapterMath.SiteRank(adapter, in w), LoraAdapterMath.SiteScale(adapter, in w), norms, _threadPool);

                var g = (Half*)NativeMemory.AlignedAlloc((nuint)(outDim * sizeof(ushort)), 64);
                set.G[(layer, proj)] = (nint)g;     // owned by the set from here on (freed even if a row below throws)
                float* m = (float*)w.MagnitudeHandle;
                for (int o = 0; o < outDim; o++)
                {
                    float n = norms[o];
                    float gv = m[o] / n;
                    if (!(n > 0f) || !float.IsFinite(gv) || MathF.Abs(gv) > (float)Half.MaxValue)
                        throw new InvalidDataException(
                            $"DoRA adapter '{adapter.Name}' layer {layer} '{proj}' row {o}: ||W0 + s*B*A|| = {n}, magnitude = {m[o]}, g = {gv} is not representable "
                            + "(a zero-norm row, or a scale beyond F16 range).");
                    g[o] = (Half)gv;
                }
                set.StoredBytes += (long)outDim * sizeof(ushort);
                set.ElementsStreamed += (long)outDim * inDim;
            }
        }
        catch
        {
            set.Dispose();
            throw;
        }
        finally
        {
            if (norms != null) NativeMemory.AlignedFree(norms);
        }
        set.BuildMilliseconds = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        LastDoraNormPass = (set.BuildMilliseconds, set.StoredBytes, set.ElementsStreamed);
        return set;
    }

    /// <summary>
    /// DoRA epilogue of <see cref="ApplyLoraDelta"/>: <c>y = g * y + (1 - g) * b</c> per token row, where <c>y</c> already holds <c>W0 x + b + s B A x</c>.
    /// No-op for plain LoRA.
    /// </summary>
    private void ApplyDoraScale(int layer, string projName, float* y, int seqLen, int outputDim)
    {
        var adapter = _currentAdapter;
        if (adapter is null || !adapter.HasDora) return;
        var concrete = LoraAdapter.AsConcrete(adapter)!;
        if (adapter.GetLayerWeights(layer, projName) is null) return;   // the adapter does not target this site: nothing to scale
        DoraScaleSet? set = null;
        nint gPtr = 0;
        lock (_doraLock)
        {
            if (_doraScales.TryGetValue(concrete, out var entry) && entry.ByScaleBits.TryGetValue(LoraAdapterMath.ScaleKey(adapter), out set))
                set.G.TryGetValue((layer, projName), out gPtr);
        }
        if (gPtr == 0)
            throw new InvalidOperationException(
                $"DoRA adapter '{adapter.Name}' targets layer {layer} '{projName}' but no g vector was built for it: the delta would run without its magnitude scale (admission skipped or the norm pass missed the site).");

        TryGetDoraBaseSite(layer, projName, out _, out _, out _, out _, out float[]? bias);
        float[] gBuf = ArrayPool<float>.Shared.Rent(outputDim);
        float[]? cbBuf = bias is null ? null : ArrayPool<float>.Shared.Rent(outputDim);
        try
        {
            var g = gBuf.AsSpan(0, outputDim);
            TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>((Half*)gPtr, outputDim), g);
            Span<float> cb = default;
            if (bias is not null)
            {
                cb = cbBuf.AsSpan(0, outputDim);
                for (int j = 0; j < outputDim; j++) cb[j] = (1f - g[j]) * bias[j];
            }
            for (int t = 0; t < seqLen; t++)
            {
                var row = new Span<float>(y + (long)t * outputDim, outputDim);
                if (bias is null) TensorPrimitives.Multiply(row, g, row);
                else TensorPrimitives.MultiplyAdd(row, g, cb, row);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(gBuf);
            if (cbBuf is not null) ArrayPool<float>.Shared.Return(cbBuf);
        }
    }

    /// <summary>
    /// The F16 DoRA <c>g</c> of the adapter's embedding / LM-head site (built at admission), or 0 when the adapter is plain LoRA at that site. A DoRA site whose g is missing throws
    /// (it would run as plain LoRA).
    /// </summary>
    private nint ModelSiteDoraG(ILoraAdapter? adapter, string site)
    {
        if (adapter is null || !adapter.HasDora) return 0;
        if (adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, site) is not { HasMagnitude: true }) return 0;
        var concrete = LoraAdapter.AsConcrete(adapter)!;
        lock (_doraLock)
        {
            if (_doraScales.TryGetValue(concrete, out var entry) && entry.ByScaleBits.TryGetValue(LoraAdapterMath.ScaleKey(adapter), out var set)
                && set.G.TryGetValue((LoraAdapter.ModelLayerIndex, site), out nint g)) return g;
        }
        throw new InvalidOperationException($"DoRA adapter '{adapter.Name}' has a magnitude on '{site}' but no g vector was built for it: the site would run as plain LoRA (admission skipped).");
    }

    /// <summary>The stored F16 <c>g</c> of one site (built at admission), or null when none exists. Test/diagnostic seam (bit-exact comparison of two models).</summary>
    internal Half[]? DoraScalesOf(ILoraAdapter adapter, int layer, string proj)
    {
        var concrete = LoraAdapter.AsConcrete(adapter);
        if (concrete is null) return null;
        lock (_doraLock)
        {
            if (!_doraScales.TryGetValue(concrete, out var entry) || !entry.ByScaleBits.TryGetValue(LoraAdapterMath.ScaleKey(adapter), out var set)
                || !set.G.TryGetValue((layer, proj), out nint g)) return null;
            if (!TryGetDoraBaseSite(layer, proj, out _, out _, out int outDim, out _, out _)) return null;
            return new ReadOnlySpan<Half>((Half*)g, outDim).ToArray();
        }
    }

    private void DisposeDoraScales()
    {
        foreach (var (_, entry) in _doraScales)
            foreach (var set in entry.ByScaleBits.Values) set.Dispose();
    }
}
