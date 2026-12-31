using System.Buffers;
using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;

namespace DotLLM.Models.Architectures;

/// <summary>The base projection a DoRA site adapts: where its weight lives and what the host multiplies by.</summary>
/// <param name="Weight">Host pointer to the weight, row-major <c>OutputDim</c> rows of <c>InputDim</c> elements in <paramref name="QuantType"/> (read in place, never copied).</param>
/// <param name="QuantType">Storage type; must be row-decodable (<see cref="DoraScaleCache.RowDecodable"/>).</param>
/// <param name="OutputDim">Output features (rows).</param>
/// <param name="InputDim">Input features (row length).</param>
/// <param name="BaseScale">Per-tensor multiplier the host applies to the base projection output (Nemotron-H <c>ssm_in.scale</c>, Inkling 2 per-expert <c>.scale</c>), 1 otherwise.</param>
/// <param name="Reader">When set, the base is NOT a plain row-addressable tensor (Neutrino-2 nf / trellis / q8_g64 projections, #2516): the rows are decoded one at a time through this reader, in the
/// UNROTATED input basis and including any low-rank correction the host's forward adds, so <c>readRow(o) . x</c> is the base output <c>o</c>. <paramref name="Weight"/> and <paramref name="QuantType"/> are then ignored.
/// It must be safe to call from several threads.</param>
internal readonly record struct DoraBaseSite(nint Weight, QuantizationType QuantType, int OutputDim, int InputDim, float BaseScale = 1f, ModelSiteDora.RowReader? Reader = null);

/// <summary>
/// Shared DoRA scale store for the CPU hosts other than the dense <see cref="TransformerModel"/> (#2375, part of #2143). One instance per host.
/// </summary>
/// <remarks>
/// <para>
/// For every adapter site that carries a magnitude vector <c>m</c> it forms <c>g = m / ||BaseScale * W0 + s*B*A||</c> (row norm over the INPUT features, peft
/// <c>get_weight_norm</c>) ONCE per (adapter instance, effective scale) at admission, streaming the base weight row by row through <see cref="DoraScale"/> (no weight
/// copy), and stores it F16 (2 bytes per output feature; F16 was measured against BF16 and 8-bit in docs/LORA.md, DoRA section). The set is keyed by the adapter
/// INSTANCE first, so an adapter switch can never read another adapter's <c>g</c>; it is freed with the adapter's table entry or with the host.
/// </para>
/// <para>
/// The host names its sites (layer, name) and resolves each to a <see cref="DoraBaseSite"/>; the embedding / LM-head sites (layer <see cref="LoraAdapter.ModelLayerIndex"/>)
/// go through <see cref="ModelSiteDora"/> over the tables given to <see cref="SetModelTables"/>. A site whose base is not row-decodable, or that the host cannot resolve, is
/// REFUSED at admission (<see cref="LoraNotSupportedException"/> naming it), never run as plain LoRA.
/// </para>
/// </remarks>
internal sealed unsafe class DoraScaleCache : IDisposable
{
    internal sealed class ScaleSet : IDisposable
    {
        public readonly Dictionary<(int Layer, string Site), nint> G = [];
        public readonly List<(string Tensor, DoraGRule.Stats Stats)> ZeroRows = [];
        public long StoredBytes;
        public long ElementsStreamed;
        public double BuildMilliseconds;
        public void Dispose()
        {
            foreach (var p in G.Values) NativeMemory.AlignedFree((void*)p);
            G.Clear();
            GC.SuppressFinalize(this);
        }
        ~ScaleSet() { foreach (var p in G.Values) NativeMemory.AlignedFree((void*)p); }
    }

    private sealed class Entry { public readonly Dictionary<int, ScaleSet> ByScaleBits = []; }

    private readonly ConditionalWeakTable<LoraAdapter, Entry> _entries = new();
    private readonly object _lock = new();        // lookups and publishing only: never held across a norm pass, so serving other adapters is never blocked
    private const int GElementBytes = sizeof(ushort);
    private const string GFormat = "F16";
    private static void StoreG(nint g, int i, float v) => ((Half*)g)[i] = (Half)v;

    private readonly object _buildLock = new();   // one norm pass at a time
    private readonly ComputeThreadPool? _pool;
    private (nint Embed, QuantizationType EmbedType, nint Head, QuantizationType HeadType, int Vocab, int Hidden)? _tables;
    internal (nint Embed, QuantizationType EmbedType, nint Head, QuantizationType HeadType, int Vocab, int Hidden)? TablesForTest => _tables;

    /// <summary>Test seam: a deliberately wrong implementation the mutant tests prove the oracles can fail against.</summary>
    internal enum DoraMutant { None, IgnoreMagnitude, DeltaOnlyNorm, WrongAxis, StaleAcrossAdapters, DropBaseScale, WrongScale }

    /// <summary>The active mutant (None in production).</summary>
    internal DoraMutant Mutant { get; set; }

    /// <summary>The zero-norm-row report of the most recent norm pass that found any (null otherwise). Diagnostic and test seam.</summary>
    internal string? LastZeroRowReport { get; private set; }

    /// <summary>Measurement seam: threads of the norm pass pool (0 = half the logical processors).</summary>
    internal static int NormPassThreadsOverride;

    private ScaleSet? _staleSet;   // StaleAcrossAdapters mutant: the first set ever built, served for every adapter

    /// <summary>Creates a store whose norm passes run on <paramref name="pool"/> (null = serial).</summary>
    public DoraScaleCache(ComputeThreadPool? pool, bool allowMxfp4 = false, bool allowNvfp4 = false) { _pool = pool; _allowMxfp4 = allowMxfp4; _allowNvfp4 = allowNvfp4; }

    private readonly bool _allowMxfp4, _allowNvfp4;

    /// <summary>Gives the store the embedding / LM-head tables the model-site <c>g</c> is computed from (a tied head passes the embedding table twice).</summary>
    public void SetModelTables(nint embed, QuantizationType embedType, nint head, QuantizationType headType, int vocab, int hidden)
        => _tables = (embed, embedType, head, headType, vocab, hidden);

    /// <summary>The wall-clock of the most recent norm pass, its stored bytes and streamed weight elements (diagnostic).</summary>
    public (double Milliseconds, long StoredBytes, long WeightElements) LastPass { get; private set; }

    /// <summary>Base types whose logical weight is exactly what <see cref="Dequantize.ToFloat32"/> decodes from a ROW pointer.</summary>
    public static bool RowDecodable(QuantizationType qt) => qt is
        QuantizationType.F32 or QuantizationType.F16 or QuantizationType.BF16 or QuantizationType.Q8_0 or QuantizationType.Q4_0 or QuantizationType.Q4_1
        or QuantizationType.Q5_0 or QuantizationType.Q5_1 or QuantizationType.Q2_K or QuantizationType.Q3_K or QuantizationType.Q4_K or QuantizationType.Q5_K
        or QuantizationType.Q6_K or QuantizationType.IQ4_NL or QuantizationType.IQ4_XS;

    /// <summary>
    /// <see cref="RowDecodable"/>, plus MXFP4 for a host that opted in (<c>allowMxfp4</c>; #2477, nemochonk's routed experts). MXFP4 rows decode exactly through
    /// <see cref="Dequantize.ToFloat32"/> (32-element blocks with their own E8M0 scale, no per-tensor scale), but a host must still prove its own MXFP4 base addressing
    /// (expert slab offsets) before admitting it, so the default stays off.
    /// </summary>
    /// <remarks>
    /// NVFP4 (64-element blocks, UE4M3 sub-block scales) decodes exactly per row too, and its per-tensor <c>X.scale</c> is NOT in the row: a host that opts in (<c>allowNvfp4</c>; Nemotron-H, #2375)
    /// must carry that scale as the site's <see cref="DoraBaseSite.BaseScale"/>, which the norm pass folds in (<c>||K W0 + s B A||</c>).
    /// </remarks>
    public bool Admits(QuantizationType qt) => RowDecodable(qt) || (_allowMxfp4 && qt == QuantizationType.MXFP4) || (_allowNvfp4 && qt == QuantizationType.NVFP4);

    /// <summary>
    /// Admission: checks every magnitude site of <paramref name="adapter"/> resolves to a row-decodable base of the adapter's shape, then builds (once per adapter and
    /// effective scale) its <c>g</c> vectors. No-op for a plain LoRA adapter. Throws <see cref="LoraNotSupportedException"/> naming the offending sites; nothing is half-built.
    /// </summary>
    /// <param name="adapter">The adapter being admitted.</param>
    /// <param name="host">Host name for messages.</param>
    /// <param name="resolve">Maps (layer, site) to the base projection, or null when the host has no such projection.</param>
    /// <param name="layerSitesOnly">Skip the embed_tokens / lm_head entries (the host computes those two g vectors itself).</param>
    /// <param name="allowPlainSites">An entry WITHOUT a magnitude is a plain LoRA site (no g, the host's delta path is unchanged) instead of a refusal; the hosts that mix plain and DoRA sites (Inkling 2, #2516) pass true.</param>
    public void Ensure(ILoraAdapter adapter, string host, Func<int, string, DoraBaseSite?> resolve, bool layerSitesOnly = false, bool allowPlainSites = false)
    {
        if (!adapter.HasDora) return;
        var concrete = LoraAdapter.AsConcrete(adapter)
            ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' is a DoRA adapter of an unknown implementation ({adapter.GetType().Name}); only the loaded {nameof(LoraAdapter)} (optionally scaled) can be admitted by {host}.");
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' is a DoRA adapter that cannot enumerate its tensors; {host} cannot admit it.");
        if (layerSitesOnly) entries = entries.Where(e => !LoraModelSites.IsModelSiteEntry(e.Layer)).ToList();   // the host builds the embed_tokens / lm_head g itself
        if (allowPlainSites) entries = entries.Where(e => e.Weights.HasMagnitude).ToList();   // a plain LoRA entry carries no g
        int key = LoraAdapterMath.ScaleKey(adapter);
        lock (_buildLock)
        {
            lock (_lock) { if (_entries.GetOrCreateValue(concrete).ByScaleBits.ContainsKey(key)) return; }
            List<string>? bad = null;
            foreach (var (layer, proj, region, w) in entries)
            {
                if (!w.HasMagnitude) { (bad ??= []).Add($"layer {layer} '{proj}' has no magnitude vector"); continue; }
                if (region != LoraRegion.Any) { (bad ??= []).Add($"layer {layer} '{proj}' region {region}"); continue; }
                if (LoraModelSites.IsModelSiteEntry(layer))
                {
                    bool emb = proj == LoraAdapter.EmbedTokensSite;
                    if (_tables is not { } t || (emb ? t.Embed : t.Head) == 0 || !ModelSiteDora.IsRowDecodable(emb ? t.EmbedType : t.HeadType))
                        (bad ??= []).Add($"'{proj}' (base table not row-decodable or not resident)");
                    continue;
                }
                if (resolve(layer, proj) is not { } b) { (bad ??= []).Add($"layer {layer} '{proj}' (no base projection)"); continue; }
                if (b.Reader is null && (b.Weight == 0 || !Admits(b.QuantType))) { (bad ??= []).Add($"layer {layer} '{proj}' (base weight type {b.QuantType})"); continue; }
                if (w.OutputDim != b.OutputDim || w.InputDim != b.InputDim)
                    (bad ??= []).Add($"layer {layer} '{proj}' (adapter {w.InputDim}x{w.OutputDim} vs base {b.InputDim}x{b.OutputDim})");
            }
            if (bad is not null)
                throw new LoraNotSupportedException(
                    $"LoRA adapter '{adapter.Name}' is a DoRA adapter and {host} cannot apply it at: {string.Join("; ", bad.Take(8))}{(bad.Count > 8 ? $"; and {bad.Count - 8} more" : "")}. "
                    + "DoRA runs over row-decodable base weights (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q2_K..Q6_K/IQ4_NL/IQ4_XS, MXFP4 / NVFP4 where the host opted in); other types (I2_S, NVFP4 on a host that does not carry its per-tensor scale, "
                    + "factorized / packed layouts) are refused rather than partly applied.");

            var set = Build(adapter, entries, resolve, host);
            lock (_lock) { _entries.GetOrCreateValue(concrete).ByScaleBits[key] = set; _staleSet ??= set; }
            LastPass = (set.BuildMilliseconds, set.StoredBytes, set.ElementsStreamed);
            LastZeroRowReport = DoraGRule.Report(adapter.Name, host, set.ZeroRows);
            if (LastZeroRowReport is { } zr) Console.Error.WriteLine(zr);
            Console.Error.WriteLine($"[dora] '{adapter.Name}' on {host}: row-norm pass {set.BuildMilliseconds:F0} ms over {set.ElementsStreamed:N0} weight elements, {set.StoredBytes:N0} B of {GFormat} g");
        }
    }

    private ScaleSet Build(ILoraAdapter adapter, IEnumerable<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights W)> entries, Func<int, string, DoraBaseSite?> resolve, string host)
    {
        var set = new ScaleSet();
        long t0 = Stopwatch.GetTimestamp();
        // The norm pass runs on its OWN pool (half the cores): the model's pool serves forwards and must never be entered from an admission thread.
        using var pool = new ComputeThreadPool(Math.Max(2, NormPassThreadsOverride > 0 ? NormPassThreadsOverride : Environment.ProcessorCount / 2));
        int totalSites = 0, doneSites = 0; long lastLog = t0;
        foreach (var (_, _, _, w0) in entries) if (w0.HasMagnitude) totalSites++;
        float* norms = null;
        int normsCap = 0;
        try
        {
            foreach (var (layer, proj, _, w) in entries)
            {
                if (!w.HasMagnitude) continue;
                if (doneSites++ > 0 && Stopwatch.GetElapsedTime(lastLog).TotalSeconds >= 5)
                {
                    lastLog = Stopwatch.GetTimestamp();
                    Console.Error.WriteLine($"[dora] '{adapter.Name}' on {host}: norm pass {100.0 * doneSites / totalSites:F0}% ({doneSites}/{totalSites} sites, {Stopwatch.GetElapsedTime(t0).TotalSeconds:F0} s)");
                }
                int rank = LoraAdapterMath.SiteRank(adapter, in w);
                float scale = LoraAdapterMath.SiteScale(adapter, in w);
                if (LoraModelSites.IsModelSiteEntry(layer))
                {
                    var t = _tables!.Value;
                    bool emb = proj == LoraAdapter.EmbedTokensSite;
                    float[] gs = ModelSiteDora.ComputeG(in w, proj, emb ? t.Embed : t.Head, emb ? t.EmbedType : t.HeadType, t.Vocab, t.Hidden, rank, scale, pool);
                    nint gh = (nint)NativeMemory.AlignedAlloc((nuint)(gs.Length * GElementBytes), 64);
                    set.G[(layer, proj)] = gh;
                    for (int i = 0; i < gs.Length; i++) StoreG(gh, i, gs[i]);
                    set.StoredBytes += (long)gs.Length * GElementBytes;
                    set.ElementsStreamed += (long)t.Vocab * t.Hidden;
                    continue;
                }
                var b = resolve(layer, proj)!.Value;
                int outDim = b.OutputDim, inDim = b.InputDim;
                if (normsCap < outDim)
                {
                    if (norms != null) NativeMemory.AlignedFree(norms);
                    norms = (float*)NativeMemory.AlignedAlloc((nuint)(outDim * sizeof(float)), 64);
                    normsCap = outDim;
                }
                // Mutants: the delta omitted from the norm (norm of W0 only), or the norm over the OUTPUT axis (column norms; only well-defined on the square sites a test uses).
                float normScale = Mutant == DoraMutant.DeltaOnlyNorm ? 0f : Mutant == DoraMutant.WrongScale ? scale * 2f : scale;   // WrongScale mutant: the norm uses another s than the delta does
                float baseScale = Mutant == DoraMutant.DropBaseScale ? 1f : b.BaseScale;   // DropBaseScale mutant: K left out of ||K W0 + s B A||
                if (b.Reader is { } reader)
                    ModelSiteDora.RowNorms(in w, reader, outDim, inDim, rank, normScale, baseScale, new Span<float>(norms, outDim));   // decoded rows (Neutrino-2): same maths as the pointer pass
                else
                    DoraScale.ComputeRowNorms((byte*)b.Weight, b.QuantType, outDim, inDim, (void*)w.AHandle, w.ResolvedAWeightDType, (void*)w.BHandle, w.WeightDType,
                                              rank, normScale, norms, pool, baseScale);
                if (Mutant == DoraMutant.WrongAxis) ColumnNorms(b, w, rank, normScale, norms);   // overwrites norms[0..min(out, in)) with the column norms

                nint g = (nint)NativeMemory.AlignedAlloc((nuint)(outDim * GElementBytes), 64);
                set.G[(layer, proj)] = g;   // owned by the set from here on (freed even if a row below throws)
                float[]? ones = null;
                if (Mutant == DoraMutant.IgnoreMagnitude) { ones = new float[outDim]; Array.Fill(ones, 1f); }
                var gTmp = new float[outDim];
                var st = DoraGRule.Resolve($"adapter '{adapter.Name}' layer {layer} '{proj}'", new ReadOnlySpan<float>(norms, outDim),
                    ones ?? new ReadOnlySpan<float>((float*)w.MagnitudeHandle, outDim), gTmp);   // shared rule: zero-norm rows (#2375)
                if (st.ZeroRows > 0) set.ZeroRows.Add(($"layer {layer} '{proj}'", st));
                for (int o = 0; o < outDim; o++) StoreG(g, o, gTmp[o]);
                set.StoredBytes += (long)outDim * GElementBytes;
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
        return set;
    }

    /// <summary>Mutant helper only: for each output o below min(out, in), the norm over the OUTPUT axis (column o of K*W0 + s*B*A) instead of the row norm: the wrong axis.</summary>
    private static void ColumnNorms(DoraBaseSite b, in LoraLayerWeights w, int rank, float scale, float* norms)
    {
        int outDim = b.OutputDim, inDim = b.InputDim, n = Math.Min(outDim, inDim);
        var acc = new double[n];
        float[] row = new float[inDim];
        for (int o = 0; o < outDim; o++)
        {
            if (b.Reader is { } rd) rd(o, row.AsSpan(0, inDim));
            else Dequantize.ToFloat32(b.Weight + (nint)(o * Dequantize.RowByteSize(inDim, b.QuantType)), inDim, b.QuantType, row);
            for (int i = 0; i < n; i++)
            {
                double v = row[i] * (double)b.BaseScale;
                for (int r = 0; r < rank; r++)
                    v += scale * ModelSiteLora.ReadFactor(w.AHandle, w.ResolvedAWeightDType, (long)o * rank + r) * ModelSiteLora.ReadFactor(w.BHandle, w.WeightDType, (long)r * inDim + i);
                acc[i] += v * v;
            }
        }
        for (int i = 0; i < n; i++) norms[i] = (float)Math.Sqrt(acc[i]);
    }

    /// <summary>
    /// The F16 <c>g</c> of (<paramref name="layer"/>, <paramref name="site"/>) for <paramref name="adapter"/> at its effective scale, or 0 when the adapter does not
    /// carry a magnitude there (plain LoRA site or no entry). A magnitude site whose <c>g</c> was never built throws: it would run as plain LoRA.
    /// </summary>
    public nint Get(ILoraAdapter? adapter, int layer, string site)
    {
        if (adapter is null || !adapter.HasDora) return 0;
        if (adapter.GetLayerWeights(layer, site) is not { HasMagnitude: true }) return 0;
        var concrete = LoraAdapter.AsConcrete(adapter)!;
        ScaleSet? set = null;
        lock (_lock)
        {
            if (Mutant == DoraMutant.StaleAcrossAdapters) set = _staleSet;
            else if (_entries.TryGetValue(concrete, out var entry)) entry.ByScaleBits.TryGetValue(LoraAdapterMath.ScaleKey(adapter), out set);
        }
        if (set is not null && set.G.TryGetValue((layer, site), out nint g)) return g;
        throw new InvalidOperationException(
            $"DoRA adapter '{adapter.Name}' has a magnitude on layer {layer} '{site}' but no g vector was built for it: the site would run as plain LoRA (admission skipped).");
    }

    /// <summary>The stored F16 <c>g</c> of one site, or null. Test seam.</summary>
    internal Half[]? Snapshot(ILoraAdapter adapter, int layer, string site, int outDim)
    {
        var concrete = LoraAdapter.AsConcrete(adapter);
        if (concrete is null) return null;
        lock (_lock)
        {
            if (!_entries.TryGetValue(concrete, out var entry) || !entry.ByScaleBits.TryGetValue(LoraAdapterMath.ScaleKey(adapter), out var set)
                || !set.G.TryGetValue((layer, site), out nint g)) return null;
            return new ReadOnlySpan<Half>((Half*)g, outDim).ToArray();
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_lock)
        {
            foreach (var (_, entry) in _entries)
                foreach (var set in entry.ByScaleBits.Values) set.Dispose();
        }
    }

    /// <summary>
    /// The DoRA epilogue <c>y = g * y + (1 - g) * b</c> per row of <paramref name="y"/> (<c>[rows, outDim]</c>, already holding <c>base + bias + delta</c>); <paramref name="bias"/> null means no bias
    /// (<c>y *= g</c>). The scale multiplies base PLUS delta, never the delta alone.
    /// </summary>
    public static void Epilogue(nint gPtr, ReadOnlySpan<float> bias, float* y, int rows, int outDim)
    {
        float[] gBuf = ArrayPool<float>.Shared.Rent(outDim);
        try
        {
            var g = gBuf.AsSpan(0, outDim);
            TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>((Half*)gPtr, outDim), g);
            if (bias.IsEmpty)
            {
                for (int t = 0; t < rows; t++)
                {
                    var row = new Span<float>(y + (long)t * outDim, outDim);
                    TensorPrimitives.Multiply(row, g, row);
                }
                return;
            }
            float[] cbBuf = ArrayPool<float>.Shared.Rent(outDim);
            try
            {
                var cb = cbBuf.AsSpan(0, outDim);
                for (int j = 0; j < outDim; j++) cb[j] = (1f - g[j]) * bias[j];
                for (int t = 0; t < rows; t++)
                {
                    var row = new Span<float>(y + (long)t * outDim, outDim);
                    TensorPrimitives.MultiplyAdd(row, g, cb, row);
                }
            }
            finally { ArrayPool<float>.Shared.Return(cbBuf); }
        }
        finally { ArrayPool<float>.Shared.Return(gBuf); }
    }
}
