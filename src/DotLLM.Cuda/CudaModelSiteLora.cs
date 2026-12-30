using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// CUDA application of the two MODEL-level LoRA sites (embedding and LM head; #2173 / #2332 / #2344), shared by every CUDA host. The factors are the F16 device buffers of a
/// <see cref="CudaLoraWeightsF16"/> (which enumerates the adapter, so its <c>(LoraAdapter.ModelLayerIndex, site)</c> entries are staged like any other); this class owns the stage-1 scratch
/// and the two apply paths, so a host adds a call at its embedding and a call after its head GEMM and nothing else.
/// <list type="bullet">
/// <item><description><b>Embedding</b>: <c>lora_embed_gather_f16</c> copies the F16 down factor's column of each token EXACTLY into an F32 tmp (never the BF16 default: it would round an exact
/// value), then the stage-2 apply kernel of the LoRA delta family adds <c>scale * A tmp</c> to the hidden rows (F32 stream: <c>lora_delta_a_apply_f16</c>; F16 stream: <c>lora_delta_a_apply_f16act</c>),
/// before any embedding scale. No vocab-wide buffer exists at any point.</description></item>
/// <item><description><b>Head</b>: the ordinary fused low-rank kernel on the final-normed rows, <c>logits += scale * A (B h)</c>, on the RAW head output, before any divisor or soft-cap.</description></item>
/// </list>
/// A site whose own scale is 0 launches nothing, so the output is bit-identical to the base run. Any rank; each site at its own rank and scale.
/// </summary>
internal sealed unsafe class CudaModelSiteLora : IDisposable
{
    /// <summary>Test seam: a deliberately wrong delta. <see cref="None"/> in production.</summary>
    internal enum Mutant
    {
        None,
        /// <summary>The embedding delta is not applied.</summary>
        DropEmbedding,
        /// <summary>The head delta is not applied.</summary>
        DropHead,
        /// <summary>The embedding gathers the column of token + 1.</summary>
        EmbeddingWrongToken,
        /// <summary>The embedding reads the down factor row-major (<c>B[token, r]</c>) instead of column <c>B[:, token]</c>.</summary>
        EmbeddingRowMajor,
        /// <summary>Both sites ignore their scale (apply with 1).</summary>
        ScaleIgnored,
        /// <summary>The head reads its up factor with the wrong stride (rank - 1).</summary>
        HeadWrongARank,
        /// <summary>Both deltas are added twice.</summary>
        ApplyTwice,
        /// <summary>The embedding reads its up factor <c>A [hidden, rank]</c> with the wrong stride (rank - 1).</summary>
        EmbeddingWrongARank,
        /// <summary>The embedding delta joins AFTER the embedding scale (Gemma's sqrt(hidden)) instead of before it. Inert on a host without one.</summary>
        EmbeddingAfterScale,
        /// <summary>DoRA: the per-feature scale g is not applied (the site runs as plain LoRA).</summary>
        DropDoraScale,
        /// <summary>DoRA: g is read shifted by one feature.</summary>
        DoraShiftedG,
        /// <summary>DoRA: g is read in reverse feature order (a wrong axis order).</summary>
        DoraReversedG,
        /// <summary>DoRA on a Hadamard-latent table: g is computed from the STORED (rotated) rows instead of the original basis the adapter lives in.</summary>
        DoraRotatedBasisG,
    }

    /// <summary>The F16 DoRA <c>g</c> of one model site: a host copy (for the host-side row / head paths) and a device copy (for the GPU paths).</summary>
    internal sealed class DoraG : IDisposable
    {
        /// <summary>Features: hidden (embedding) or vocab (head).</summary>
        public int Count { get; }
        /// <summary>Host F16 vector (64-byte aligned native memory).</summary>
        public nint Host { get; private set; }
        /// <summary>Device F16 vector.</summary>
        public nint Device { get; private set; }
        internal DoraG(float[] g)
        {
            Count = g.Length;
            Host = (nint)NativeMemory.AlignedAlloc((nuint)(g.Length * sizeof(ushort)), 64);
            var h = (Half*)Host;
            for (int i = 0; i < g.Length; i++) h[i] = (Half)g[i];
            try
            {
                CudaAdmission.EnsureFits($"DoRA model-site g vector ({g.Length} features)", (long)g.Length * sizeof(ushort), remedies: "Free GPU memory");
                CudaDriverApi.cuMemAlloc_v2(out nint d, (nuint)((long)g.Length * sizeof(ushort))).ThrowOnError();
                Device = d;
                CudaDriverApi.cuMemcpyHtoD_v2(d, Host, (nuint)((long)g.Length * sizeof(ushort))).ThrowOnError();
            }
            catch { Dispose(); throw; }
        }
        /// <inheritdoc/>
        public void Dispose()
        {
            if (Host != 0) { NativeMemory.AlignedFree((void*)Host); Host = 0; }
            if (Device != 0) { CudaDriverApi.cuMemFree_v2(Device); Device = 0; }
        }
    }

    /// <summary>
    /// A base table for the DoRA norms: its pointer, its storage type, and whether the pointer is a DEVICE address (the table lives only in VRAM: it is copied to a transient host buffer at
    /// admission, freed right after, and the cost is recorded in <see cref="LastDoraBounceBytes"/>).
    /// </summary>
    /// <param name="Ptr">Table pointer (host, or device when <paramref name="OnDevice"/>).</param>
    /// <param name="Qt">Storage type.</param>
    /// <param name="OnDevice">Whether <paramref name="Ptr"/> is a device address.</param>
    /// <param name="ToPrimal">For a Hadamard-latent table: restores a batch of decoded rows to the adapter's (original) basis in place. The norms of <c>W + s dW</c> are then taken in that basis, streaming each row once (no merged or rotated table is ever built).</param>
    internal readonly record struct DoraTable(nint Ptr, QuantizationType Qt, bool OnDevice = false, RowBasis? ToPrimal = null);

    /// <summary>Restores <paramref name="count"/> decoded rows of width <paramref name="width"/> to the original basis in place.</summary>
    internal unsafe delegate void RowBasis(float* rows, int count, int width);

    /// <summary>Bytes of the transient device-to-host copy the last <see cref="EnsureDora"/> made (0 when every table was already host-readable). Test / diagnostic observable.</summary>
    internal long LastDoraBounceBytes { get; private set; }

    /// <summary>The DoRA base-table provider of a host whose CPU model keeps host-readable tables (pointer + type), read lazily at admission.</summary>
    /// <param name="embed">The embedding table.</param>
    /// <param name="head">The head table (the embedding table again for a tied checkpoint).</param>
    internal static Func<string, DoraTable?> TablesFromHostTables(Func<(nint Ptr, QuantizationType Qt)> embed, Func<(nint Ptr, QuantizationType Qt)> head) => site =>
    {
        var (p, q) = site == LoraAdapter.EmbedTokensSite ? embed() : head();
        return p != 0 ? new DoraTable(p, q) : null;
    };

    /// <summary>The DoRA base-table provider of a host that retains its CPU <see cref="DotLLM.Models.Architectures.TransformerWeights"/> (host-readable tables).</summary>
    /// <param name="cpu">The retained CPU weights.</param>
    internal static Func<string, DoraTable?> TablesFromCpu(DotLLM.Models.Architectures.TransformerWeights cpu) => site =>
        site == LoraAdapter.EmbedTokensSite
            ? (cpu.TokenEmbedWeight != 0 ? new DoraTable(cpu.TokenEmbedWeight, cpu.TokenEmbedQuantType) : null)
            : (cpu.OutputWeight != 0 ? new DoraTable(cpu.OutputWeight, cpu.OutputQuantType) : null);

    /// <summary>
    /// The DoRA base-table provider of a host that keeps its tables on the device (and perhaps the CPU weights): host-readable CPU tables win, else the device tables the forward itself reads
    /// (the F16 table, or the raw quantized one).
    /// </summary>
    /// <param name="w">The host's device weights.</param>
    /// <param name="cpu">The host's retained CPU weights, or null.</param>
    internal static Func<string, DoraTable?> TablesFromWeights(CudaWeights w, DotLLM.Models.Architectures.TransformerWeights? cpu) => site =>
    {
        if (site == LoraAdapter.EmbedTokensSite)
        {
            if (cpu is not null && cpu.TokenEmbedWeight != 0) return new DoraTable(cpu.TokenEmbedWeight, cpu.TokenEmbedQuantType);
            if (w.TokenEmbedHost != 0) return new DoraTable(w.TokenEmbedHost, QuantizationType.F32);
            return w.TokenEmbedDevice != 0 ? new DoraTable(w.TokenEmbedDevice, w.TokenEmbedQuantType, OnDevice: true) : null;
        }
        if (cpu is not null && cpu.OutputWeight != 0) return new DoraTable(cpu.OutputWeight, cpu.OutputQuantType);
        if (w.OutputWeight != 0) return new DoraTable(w.OutputWeight, QuantizationType.F16, OnDevice: true);
        return w.OutputWeightQuant != 0 ? new DoraTable(w.OutputWeightQuant, w.OutputQuantType, OnDevice: true) : null;
    };

    /// <summary>
    /// The host's base tables for the DoRA norms (<c>g = m / ||W0 + s dW||</c> reads the base table once at admission): <c>embed_tokens</c> and <c>lm_head</c> name the site; null / a zero
    /// pointer means this host cannot supply it and a DoRA magnitude on that site is refused by name.
    /// </summary>
    internal Func<string, DoraTable?>? DoraTables { get; set; }

    private readonly List<(ILoraAdapter Adapter, DoraG? Emb, DoraG? Head)> _dora = [];

    /// <summary>
    /// The DoRA base-table provider of a GGUF-loaded host: <c>token_embd.weight</c> for the embedding site, <c>output.weight</c> (else the tied <c>token_embd.weight</c>) for the head, read in
    /// place from the memory-mapped file the host keeps alive. Null when the host kept no <paramref name="gguf"/> (a DoRA magnitude is then refused by name).
    /// </summary>
    /// <param name="gguf">The host's GGUF file, or null.</param>
    internal static Func<string, DoraTable?>? TablesFromGguf(DotLLM.Models.Gguf.GgufFile? gguf)
    {
        if (gguf is null) return null;
        return site =>
        {
            var t = gguf.TensorsByName;
            string name = site == LoraAdapter.LmHeadSite && t.ContainsKey("output.weight") ? "output.weight" : "token_embd.weight";
            if (!t.TryGetValue(name, out var d)) return null;
            return new DoraTable(new DotLLM.Models.Gguf.GgufDataBase(gguf).Of(in d), d.QuantizationType);
        };
    }

    private readonly CudaKernels _kernels;
    private nint _tmp;
    private long _tmpBytes;
    private const int CacheSize = 4;   // staged adapters kept (two adapters alternating in a batch do not re-stage on every switch)
    private readonly List<(ILoraAdapter Adapter, CudaLoraWeightsF16? Weights)> _cache = [];   // most recent last; Weights null = the adapter has no model-level site

    /// <summary>The active mutant.</summary>
    internal Mutant Mutation { get => _mutation != Mutant.None ? _mutation : TestOverride; set => _mutation = value; }
    private Mutant _mutation;

    /// <summary>Test seam: a mutant every instance applies (hosts create their applier lazily, so a test cannot reach it before the first adapter forward). <see cref="Mutant.None"/> in production; tests run serially (CUDA collection).</summary>
    internal static Mutant TestOverride { get; set; }

    /// <summary>Delta launches issued (test observable: a scale-0 or absent site must not count).</summary>
    internal long Launches { get; private set; }

    /// <summary>Creates the scratch owner for one host.</summary>
    /// <param name="kernels">The host's kernels.</param>
    public CudaModelSiteLora(CudaKernels kernels) { _kernels = kernels; }

    /// <summary>True for the two model-level site names.</summary>
    /// <param name="proj">Projection name.</param>
    public static bool IsModelSite(string proj) => proj is LoraAdapter.EmbedTokensSite or LoraAdapter.LmHeadSite;

    /// <summary>Stages only the two model-level sites of <paramref name="adapter"/> as F16 factors (null when the adapter carries neither).</summary>
    /// <param name="adapter">The adapter.</param>
    public static CudaLoraWeightsF16? StageSites(ILoraAdapter adapter)
        => LoraModelSites.HasAny(adapter) ? CudaLoraWeightsF16.Stage(adapter, IsModelSite) : null;

    /// <summary>Device bytes <see cref="StageSites"/> allocates.</summary>
    /// <param name="adapter">The adapter.</param>
    public static long PlannedSiteBytes(ILoraAdapter adapter) => LoraModelSites.HasAny(adapter) ? CudaLoraWeightsF16.PlannedBytes(adapter, IsModelSite) : 0;

    /// <summary>
    /// Stages (or finds) the model-level sites of <paramref name="adapter"/> and sizes the scratch for <paramref name="rows"/> rows, all before the forward enqueues anything. A no-op
    /// for an adapter without model-level sites. Throws (admission) with the previously staged adapters still live.
    /// </summary>
    /// <param name="adapter">The adapter of the forward about to run.</param>
    /// <param name="rows">Row count of the forward.</param>
    public void Stage(ILoraAdapter adapter, int rows)
    {
        int at = _cache.FindIndex(e => ReferenceEquals(e.Adapter, adapter));
        if (at < 0)
        {
            var w = StageSites(adapter);
            _cache.Add((adapter, w));
            if (_cache.Count > CacheSize) { _cache[0].Weights?.Dispose(); _cache.RemoveAt(0); }
        }
        else if (at != _cache.Count - 1)
        {
            var hit = _cache[at]; _cache.RemoveAt(at); _cache.Add(hit);
        }
        if (_cache[^1].Weights is not null) EnsureScratch(adapter, rows);
    }

    /// <summary>The staged model-site factors of <paramref name="adapter"/> (null when it has none or was not staged).</summary>
    /// <param name="adapter">The adapter of the forward in flight (null yields null).</param>
    public CudaLoraWeightsF16? Lookup(ILoraAdapter? adapter)
    {
        if (adapter is null) return null;
        for (int i = _cache.Count - 1; i >= 0; i--)
            if (ReferenceEquals(_cache[i].Adapter, adapter)) return _cache[i].Weights;
        return null;
    }

    /// <summary>Device bytes of the staged factors of every cached adapter.</summary>
    public long DeviceBytes { get { long b = 0; foreach (var (_, w) in _cache) b += w?.DeviceBytes ?? 0; return b; } }

    /// <summary>Frees the staged factors of an adapter the registry released (call on the model's own thread).</summary>
    /// <param name="released">The released adapter (or a view of it).</param>
    public void Release(ILoraAdapter released)
    {
        for (int i = _cache.Count - 1; i >= 0; i--)
            if (LoraAdapterLifetime.SameAdapter(_cache[i].Adapter, released)) { _cache[i].Weights?.Dispose(); _cache.RemoveAt(i); }
        for (int i = _dora.Count - 1; i >= 0; i--)
            if (LoraAdapterLifetime.SameAdapter(_dora[i].Adapter, released)) { _dora[i].Emb?.Dispose(); _dora[i].Head?.Dispose(); _dora.RemoveAt(i); }
    }

    /// <summary>True when the kernels a model-site LoRA needs are loaded; throws a stale-PTX message otherwise.</summary>
    /// <param name="host">Host name for the message.</param>
    /// <param name="f16Activations">The host's head runs on F16 activations (needs the F16-activation kernels too).</param>
    public void RequireKernels(string host, bool f16Activations)
    {
        if (!_kernels.HasLoraEmbedGather || !_kernels.HasLoraDeltaF16 || (f16Activations && !_kernels.HasLoraDeltaF16Act))
            throw new NotSupportedException($"{host}: embedding / LM-head LoRA needs lora_embed_gather.ptx, lora_delta_f16.ptx and lora_delta_f16act.ptx in the PTX directory (stale build); rebuild native/ptx.");
    }

    /// <summary>
    /// Sizes the F32 stage-1 scratch for <paramref name="rows"/> rows at the widest model-site rank of <paramref name="adapter"/>, admitted against free device memory. Call it while staging,
    /// before the forward enqueues anything, so a refusal never lands between two launches.
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="rows">Rows of the largest embedding / head call.</param>
    public void EnsureScratch(ILoraAdapter adapter, int rows)
    {
        EnsureDora(adapter);
        int maxRank = 0;
        foreach (var site in new[] { LoraModelSites.Embedding(adapter), LoraModelSites.Head(adapter) })
            if (site is { } w) maxRank = Math.Max(maxRank, adapter.RankFor(in w));
        if (maxRank == 0) return;
        long need = Math.Max((long)Math.Max(rows, 1) * maxRank * sizeof(float), 4);
        if (_tmp != 0 && _tmpBytes >= need) return;
        CudaAdmission.EnsureFits($"model-site LoRA stage-1 scratch ({rows} rows x rank {maxRank})", need, releasedBytes: _tmpBytes,
            remedies: "Use a lower-rank adapter or a shorter prompt chunk, or free GPU memory");
        if (_tmp != 0) { CudaDriverApi.cuMemFree_v2(_tmp); _tmp = 0; _tmpBytes = 0; }
        CudaDriverApi.cuMemAlloc_v2(out _tmp, (nuint)need).ThrowOnError();
        _tmpBytes = need;
    }

    /// <summary>
    /// DoRA at the model sites (#2333): builds, once per adapter object, the F16 <c>g</c> of each site that carries a magnitude vector, from the host's base table
    /// (<see cref="ModelSiteDora.ComputeG(in LoraLayerWeights, string, nint, QuantizationType, int, int, int, float, DotLLM.Cpu.Threading.ComputeThreadPool?)"/>). Call before the forward enqueues anything:
    /// a table type a row decode cannot read, a zero norm or a <c>g</c> beyond F16 range refuse here, by name. A no-op for a plain-LoRA adapter.
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <exception cref="LoraNotSupportedException">The host has no base table for a DoRA site, or the table type is not row-decodable.</exception>
    public void EnsureDora(ILoraAdapter adapter)
    {
        if (!adapter.HasDora) return;
        int at = _dora.FindIndex(e => ReferenceEquals(e.Adapter, adapter));
        if (at >= 0) { var hit = _dora[at]; _dora.RemoveAt(at); _dora.Add(hit); return; }
        DoraG? emb = null, head = null;
        LastDoraBounceBytes = 0;
        try
        {
            foreach (var site in new[] { LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite })
            {
                if (adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, site) is not { HasMagnitude: true } w) continue;
                bool isEmb = site == LoraAdapter.EmbedTokensSite;
                var table = DoraTables?.Invoke(site);
                if (table is not { Ptr: not 0 } t)
                    throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}': DoRA at the '{site}' site needs the host base table to compute g = m / ||W + s dW||, and this host has none readable on the host (refused rather than run as plain LoRA).");
                int vocab = isEmb ? w.InputDim : w.OutputDim, hidden = isEmb ? w.OutputDim : w.InputDim;
                float[] g;
                if (!t.OnDevice) g = ComputeGOf(in w, site, t.Ptr, t.Qt, vocab, hidden, adapter.RankFor(in w), adapter.ScaleFor(in w), Mutation == Mutant.DoraRotatedBasisG ? null : t.ToPrimal);
                else
                {
                    // the table lives only in VRAM: one transient host copy of its stored bytes (no expansion), freed right after the norms are read
                    if (!ModelSiteDora.IsRowDecodable(t.Qt))
                        throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}': DoRA at '{site}': the base table is stored as {t.Qt}, which a row decode does not read exactly; refused rather than run as plain LoRA.");
                    long bytes = (long)vocab * Dequantize.RowByteSize(hidden, t.Qt);
                    void* host = NativeMemory.AlignedAlloc((nuint)bytes, 64);
                    try
                    {
                        CudaDriverApi.cuMemcpyDtoH_v2((nint)host, t.Ptr, (nuint)bytes).ThrowOnError();
                        LastDoraBounceBytes += bytes;
                        g = ComputeGOf(in w, site, (nint)host, t.Qt, vocab, hidden, adapter.RankFor(in w), adapter.ScaleFor(in w), Mutation == Mutant.DoraRotatedBasisG ? null : t.ToPrimal);
                    }
                    finally { NativeMemory.AlignedFree(host); }
                }
                var dg = new DoraG(g);
                if (isEmb) emb = dg; else head = dg;
            }
        }
        catch { emb?.Dispose(); head?.Dispose(); throw; }
        if (emb is null && head is null) return;
        _dora.Add((adapter, emb, head));
        if (_dora.Count > CacheSize) { _dora[0].Emb?.Dispose(); _dora[0].Head?.Dispose(); _dora.RemoveAt(0); }
    }

    /// <summary>The shared CPU reference for a table in the adapter's basis; the streaming in-basis pass for a Hadamard-latent one.</summary>
    private static float[] ComputeGOf(in LoraLayerWeights w, string site, nint table, QuantizationType qt, int vocab, int hidden, int rank, float scale, RowBasis? toPrimal)
        => toPrimal is null ? ModelSiteDora.ComputeG(in w, site, table, qt, vocab, hidden, rank, scale) : ComputeGInPrimalBasis(in w, site, table, qt, vocab, hidden, rank, scale, toPrimal);

    /// <summary>
    /// <c>g</c> for a Hadamard-latent table (Bonsai): the table stores rotated rows but the adapter (and peft's norm) lives in the ORIGINAL basis, where the norms are NOT those of the stored rows
    /// (the vocabulary-axis norm of the embedding mixes columns; <c>dW</c> is not rotated). Each stored row is decoded, restored to the original basis, and folded into the per-column
    /// (embedding: sum over the vocabulary) or per-row (head: sum over the hidden axis) norm of <c>W + s dW</c> in one pass; no rotated or merged table is materialised. F64 accumulation across rows.
    /// </summary>
    private static float[] ComputeGInPrimalBasis(in LoraLayerWeights w, string site, nint table, QuantizationType qt, int vocab, int hidden, int rank, float scale, RowBasis toPrimal)
    {
        if (!w.HasMagnitude) throw new LoraNotSupportedException($"DoRA: the '{site}' site has no magnitude vector.");
        if (!ModelSiteDora.IsRowDecodable(qt))
            throw new LoraNotSupportedException($"DoRA: the '{site}' base table is stored as {qt}, which a row decode does not read exactly; refused rather than run as plain LoRA.");
        bool embedding = site == LoraAdapter.EmbedTokensSite;
        long rowBytes = Dequantize.RowByteSize(hidden, qt);
        int features = embedding ? hidden : vocab;
        var aDt = w.ResolvedAWeightDType; var bDt = w.WeightDType; nint aH = w.AHandle, bH = w.BHandle;
        int chunk = Math.Max(1, vocab / (Environment.ProcessorCount * 4)), chunks = (vocab + chunk - 1) / chunk;
        var partials = embedding ? new double[chunks][] : null;
        var norms = new double[features];
        Parallel.For(0, chunks, c =>
        {
            double[]? acc = embedding ? new double[hidden] : null;
            float[] row = new float[hidden];
            int hi = Math.Min(vocab, (c + 1) * chunk);
            fixed (float* r = row)
                for (int t = c * chunk; t < hi; t++)
                {
                    Dequantize.ToFloat32(table + (nint)(t * rowBytes), hidden, qt, row.AsSpan());
                    toPrimal(r, 1, hidden);
                    if (embedding)
                    {
                        for (int o = 0; o < hidden; o++)
                        {
                            float d = 0;   // dW[t, o] = sum_k A[o, k] * B[k, t]
                            for (int k = 0; k < rank; k++) d += ModelSiteLora.ReadFactor(aH, aDt, (long)o * rank + k) * ModelSiteLora.ReadFactor(bH, bDt, (long)k * vocab + t);
                            double v = row[o] + scale * d;
                            acc![o] += v * v;
                        }
                    }
                    else
                    {
                        double s = 0;   // dW[v, o] = sum_k A[v, k] * B[k, o]
                        for (int o = 0; o < hidden; o++)
                        {
                            float d = 0;
                            for (int k = 0; k < rank; k++) d += ModelSiteLora.ReadFactor(aH, aDt, (long)t * rank + k) * ModelSiteLora.ReadFactor(bH, bDt, (long)k * hidden + o);
                            double v = row[o] + scale * d;
                            s += v * v;
                        }
                        norms[t] = s;
                    }
                }
            if (embedding) partials![c] = acc!;
        });
        if (embedding)
            for (int o = 0; o < hidden; o++) { double s = 0; for (int c = 0; c < chunks; c++) s += partials![c][o]; norms[o] = s; }
        var g = new float[features];
        var nf = new float[features];
        for (int i = 0; i < features; i++) nf[i] = (float)Math.Sqrt(norms[i]);
        var st = DotLLM.Models.Architectures.DoraGRule.Resolve($"'{site}' feature", nf, new ReadOnlySpan<float>((float*)w.MagnitudeHandle, features), g);   // shared zero-norm rule (#2375)
        if (DotLLM.Models.Architectures.DoraGRule.Report(site, "CUDA model site", st.ZeroRows > 0 ? [(site, st)] : []) is { } zr) Console.Error.WriteLine(zr);
        return g;
    }

    /// <summary>
    /// The DoRA <c>g</c> of <paramref name="source"/>'s <paramref name="site"/>, or null for a plain-LoRA site. A site that carries a magnitude but has no g (admission skipped) throws: it would run as plain LoRA.
    /// </summary>
    /// <param name="source">The adapter the staged factors came from (<see cref="CudaLoraWeightsF16.Source"/>).</param>
    /// <param name="site">The model-site name.</param>
    internal DoraG? DoraOf(ILoraAdapter? source, string site)
    {
        if (source is null || !source.HasDora) return null;
        if (source.GetLayerWeights(LoraAdapter.ModelLayerIndex, site) is not { HasMagnitude: true }) return null;
        for (int i = _dora.Count - 1; i >= 0; i--)
            if (ReferenceEquals(_dora[i].Adapter, source) || LoraAdapterLifetime.SameAdapter(_dora[i].Adapter, source))
                return (site == LoraAdapter.EmbedTokensSite ? _dora[i].Emb : _dora[i].Head)
                    ?? throw new InvalidOperationException($"DoRA adapter '{source.Name}' has a magnitude on '{site}' but no g vector: the site would run as plain LoRA.");
        throw new InvalidOperationException($"DoRA adapter '{source.Name}' has a magnitude on '{site}' but no g vector was built (EnsureDora was not called before the forward): the site would run as plain LoRA.");
    }

    /// <summary>Host F16 <c>g</c> of the embedding site of <paramref name="adapter"/> for the host-side row paths (<see cref="ModelSiteLora.AddEmbeddingRows"/>), 0 for plain LoRA.</summary>
    /// <param name="adapter">The adapter.</param>
    internal nint HostEmbeddingG(ILoraAdapter? adapter) => HostG(DoraOf(adapter, LoraAdapter.EmbedTokensSite));

    /// <summary>Host F16 <c>g</c> of the head site of <paramref name="adapter"/> for the host-side head path (<see cref="ModelSiteLora.ApplyHead"/>), 0 for plain LoRA.</summary>
    /// <param name="adapter">The adapter.</param>
    internal nint HostHeadG(ILoraAdapter? adapter) => HostG(DoraOf(adapter, LoraAdapter.LmHeadSite));

    private nint _mutatedHostG;

    /// <summary>The host g, or (test mutants only) a deliberately wrong copy: shifted one feature, reversed. Production returns the cached vector untouched.</summary>
    private nint HostG(DoraG? g)
    {
        if (g is null) return 0;
        var mutant = Mutation;
        if (mutant is not (Mutant.DoraShiftedG or Mutant.DoraReversedG)) return g.Host;   // a dropped g on the host paths is the CPU seam's SiteMutant.DropDoraScale (a null g is refused loudly there)
        if (_mutatedHostG != 0) NativeMemory.AlignedFree((void*)_mutatedHostG);
        int n = g.Count;
        _mutatedHostG = (nint)NativeMemory.AlignedAlloc((nuint)(n * sizeof(ushort)), 64);
        var src = (ushort*)g.Host; var dst = (ushort*)_mutatedHostG;
        for (int i = 0; i < n; i++) dst[i] = src[mutant == Mutant.DoraShiftedG ? (i + 1) % n : n - 1 - i];
        return _mutatedHostG;
    }

    private void ApplyDora(DoraG? g, nint x, int rows, bool f16, nint stream)
    {
        if (g is null || Mutation == Mutant.DropDoraScale) return;
        int m = Mutation switch { Mutant.DoraShiftedG => 1, Mutant.DoraReversedG => 2, _ => 0 };
        _kernels.LaunchLoraScaleCols(x, g.Device, rows, g.Count, f16, stream, m);
    }

    /// <summary>The <see cref="Mutant.EmbeddingAfterScale"/> mutant is active: a host that scales its embedding rows applies the delta after the scale instead of before it.</summary>
    internal bool EmbeddingAfterScaleMutant => Mutation == Mutant.EmbeddingAfterScale;

    /// <summary>
    /// Adds the embedding delta to the freshly gathered hidden rows: <c>hidden[t] += scale * A * B[:, token_t]</c>. A no-op without an embedding site or at scale 0.
    /// </summary>
    /// <param name="w">The staged model-site factors.</param>
    /// <param name="tokenIdsDevice">Device int32 token ids of the rows (the buffer the base embedding gather reads).</param>
    /// <param name="hidden">Device hidden rows <c>[rows, hidden]</c> holding the base embeddings.</param>
    /// <param name="hiddenIsF16">The hidden stream is F16 (else F32).</param>
    /// <param name="rows">Row count.</param>
    /// <param name="stream">Stream.</param>
    public void ApplyEmbedding(CudaLoraWeightsF16? w, nint tokenIdsDevice, nint hidden, bool hiddenIsF16, int rows, nint stream)
    {
        if (w is null || Mutation == Mutant.DropEmbedding) return;
        if (!w.TryGet(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, out nint a, out nint b, out int vocab, out int hiddenDim, out int rank, out float scale)) return;
        var dora = DoraOf(w.Source, LoraAdapter.EmbedTokensSite);   // DoRA: g (.) (row + delta), before any embedding scale; at scale 0 the delta is zero but g still applies
        if (scale == 0f) { ApplyDora(dora, hidden, rows, hiddenIsF16, stream); return; }   // plain LoRA: bit-identical to the base lookup
        if (Mutation == Mutant.ScaleIgnored) scale = 1f;
        int gatherMutant = Mutation switch { Mutant.EmbeddingWrongToken => 1, Mutant.EmbeddingRowMajor => 2, _ => 0 };
        int rankA = Mutation == Mutant.EmbeddingWrongARank ? Math.Max(1, rank - 1) : rank;   // rankA != rank only under that mutant
        int passes = Mutation == Mutant.ApplyTwice ? 2 : 1;
        if (_tmpBytes < (long)rows * rank * sizeof(float))
            throw new InvalidOperationException("Model-site LoRA scratch was not sized (EnsureScratch) before the forward.");
        for (int p = 0; p < passes; p++)
        {
            _kernels.LaunchLoraEmbedGather(tokenIdsDevice, b, _tmp, vocab, rank, rows, stream, gatherMutant);
            if (hiddenIsF16) _kernels.LaunchLoraDeltaF16ActApply(_tmp, a, hidden, rows, hiddenDim, rankA, scale, stream, CudaKernels.LoraTmpMode.F32);
            else _kernels.LaunchLoraAApplyF16(_tmp, a, hidden, rows, hiddenDim, rankA, scale, stream);
            Launches++;
        }
        ApplyDora(dora, hidden, rows, hiddenIsF16, stream);
    }

    /// <summary>
    /// Adds the LM-head delta to the raw logits: <c>logits += scale * A (B x)</c> over the final-normed rows <paramref name="x"/>. Call it before any divisor / soft-cap.
    /// A no-op without a head site or at scale 0. Both operands share one dtype (F32 or F16).
    /// </summary>
    /// <param name="w">The staged model-site factors.</param>
    /// <param name="x">Final-normed rows <c>[rows, hidden]</c>.</param>
    /// <param name="logits">Raw logits <c>[rows, vocab]</c>, updated in place.</param>
    /// <param name="f16">x and logits are F16 (else F32).</param>
    /// <param name="rows">Row count.</param>
    /// <param name="stream">Stream.</param>
    public void ApplyHead(CudaLoraWeightsF16? w, nint x, nint logits, bool f16, int rows, nint stream)
    {
        if (w is null || Mutation == Mutant.DropHead) return;
        if (!w.TryGet(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        var dora = DoraOf(w.Source, LoraAdapter.LmHeadSite);   // DoRA: g (.) (W h + delta) on the raw logits; at scale 0 the delta is zero but g still applies
        if (scale == 0f) { ApplyDora(dora, logits, rows, f16, stream); return; }
        if (Mutation == Mutant.ScaleIgnored) scale = 1f;
        int rankA = Mutation == Mutant.HeadWrongARank ? Math.Max(1, rank - 1) : rank;
        int passes = Mutation == Mutant.ApplyTwice ? 2 : 1;
        if (_tmpBytes < (long)rows * rank * sizeof(float))
            throw new InvalidOperationException("Model-site LoRA scratch was not sized (EnsureScratch) before the forward.");
        for (int p = 0; p < passes; p++)
        {
            if (f16)
            {
                _kernels.LaunchLoraDeltaF16ActReduce(x, b, _tmp, rows, inDim, rank, stream, CudaKernels.LoraTmpMode.F32, factorsBf16: false);
                _kernels.LaunchLoraDeltaF16ActApply(_tmp, a, logits, rows, outDim, rankA, scale, stream, CudaKernels.LoraTmpMode.F32, factorsBf16: false);   // rankA != rank only under the HeadWrongARank mutant
            }
            else _kernels.LaunchLoraDeltaF16(x, b, a, _tmp, logits, rows, inDim, outDim, rank, scale, stream, rankA, tmpBf16: false);
            Launches++;
        }
        ApplyDora(dora, logits, rows, f16, stream);
    }

    /// <summary>
    /// The LM-head delta for a host whose final-normed rows are F16 but whose logits are F32 (Inkling 2, #2165): <c>logits += scale * A (B x)</c>, stage 1 over the F16 rows into the F32 tmp, stage 2 into the
    /// F32 logits. Call it on the RAW head output, before any soft-cap. A no-op without a head site or at scale 0 (DoRA g, when the site carries a magnitude, still applies: #2516).
    /// </summary>
    /// <param name="w">The staged model-site factors.</param>
    /// <param name="x">Final-normed F16 rows <c>[rows, hidden]</c>.</param>
    /// <param name="logits">Raw F32 logits <c>[rows, vocab]</c>, updated in place.</param>
    /// <param name="rows">Row count.</param>
    /// <param name="stream">Stream.</param>
    public void ApplyHeadF16RowsF32Logits(CudaLoraWeightsF16? w, nint x, nint logits, int rows, nint stream)
    {
        if (w is null || Mutation == Mutant.DropHead) return;
        if (!w.TryGet(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        var dora = DoraOf(w.Source, LoraAdapter.LmHeadSite);   // DoRA (#2516): g (.) (W h + delta) on the raw F32 logits; at scale 0 the delta is zero but g still applies
        if (scale == 0f) { ApplyDora(dora, logits, rows, false, stream); return; }
        if (Mutation == Mutant.ScaleIgnored) scale = 1f;
        int rankA = Mutation == Mutant.HeadWrongARank ? Math.Max(1, rank - 1) : rank;   // rankA != rank only under that mutant
        int passes = Mutation == Mutant.ApplyTwice ? 2 : 1;
        if (_tmpBytes < (long)rows * rank * sizeof(float))
            throw new InvalidOperationException("Model-site LoRA scratch was not sized (EnsureScratch) before the forward.");
        for (int p = 0; p < passes; p++)
        {
            _kernels.LaunchLoraDeltaF16ActReduce(x, b, _tmp, rows, inDim, rank, stream, CudaKernels.LoraTmpMode.F32, factorsBf16: false);
            _kernels.LaunchLoraAApplyF16(_tmp, a, logits, rows, outDim, rankA, scale, stream);   // F32 y: the same stage 2 the F32 embedding path uses
            Launches++;
        }
        ApplyDora(dora, logits, rows, false, stream);
    }

    /// <summary>True when <paramref name="adapter"/> has a built DoRA g for the model site <paramref name="site"/> (a scale-0 DoRA site still rescales, so a host must not skip it).</summary>
    internal bool HasDoraG(ILoraAdapter? adapter, string site) => adapter is { HasDora: true } && DoraOf(adapter, site) is not null;

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var (_, e, h) in _dora) { e?.Dispose(); h?.Dispose(); }
        _dora.Clear();
        if (_mutatedHostG != 0) { NativeMemory.AlignedFree((void*)_mutatedHostG); _mutatedHostG = 0; }
        foreach (var (_, w) in _cache) w?.Dispose();
        _cache.Clear();
        if (_tmp != 0) { CudaDriverApi.cuMemFree_v2(_tmp); _tmp = 0; _tmpBytes = 0; }
    }
}
