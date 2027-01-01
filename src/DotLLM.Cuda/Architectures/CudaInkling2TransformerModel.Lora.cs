using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// An Inkling 2 runtime-LoRA adapter staged on the device (#2165, #2143): the factors of every site as resident F16 (<see cref="CudaLoraWeightsF16"/>: no F32 widen, scale <c>alpha / rank</c> applied in the kernel,
/// F32 accumulation, any rank) plus, per layer and expert projection kind (gate, up, down), the two device pointer tables <c>[experts]</c> the indexed expert kernels read (<c>0</c> = expert not adapted).
/// </summary>
internal sealed unsafe class CudaInkling2LoraAdapter : IDisposable
{
    private readonly List<nint> _tables = [];
    private readonly List<nint> _padded = [];   // zero-padded factor copies of mixed-rank expert groups
    private bool _disposed;

    /// <summary>The F16 factors of every site.</summary>
    public CudaLoraWeightsF16 Weights { get; }

    /// <summary>The adapter this staging was made from.</summary>
    public ILoraAdapter Source => Weights.Source;

    /// <summary>Largest rank over the live sites (the stage-1 scratch is sized by it); each site applies its OWN rank and scale (#2172 / #2207).</summary>
    public int MaxRank { get; private set; }

    /// <summary>(layer, kind) expert groups whose experts differ in rank or scale and were staged as zero-padded copies (test seam).</summary>
    public int PaddedGroups { get; private set; }

    /// <summary>True when at least one site has a non-zero scale; false keeps the exact base kernels everywhere.</summary>
    public bool AnyLive { get; private set; }

    /// <summary>Per (layer, expert kind) rank of the adapted experts of that group (all adapted experts of a group share one rank and scale; mixed ones are refused at staging).</summary>
    public int[,] RankTab { get; }

    /// <inheritdoc cref="RankTab"/>
    public float[,] ScaleTab { get; }

    /// <summary>Expert pointer tables, <c>[layer, kind]</c> (kind 0 gate, 1 up, 2 down): device address of an <c>[experts]</c> array of F16 factor addresses, or 0 when the layer has no adapted expert of that kind.</summary>
    public nint[,] ATab { get; }

    /// <inheritdoc cref="ATab"/>
    public nint[,] BTab { get; }

    /// <summary>Resident device bytes (factors + tables + g).</summary>
    public long DeviceBytes { get; private set; }

    /// <summary>Layer-site DoRA (#2516): device address of the F16 <c>g</c> table of every dense site that carries a magnitude.</summary>
    public Dictionary<(int Layer, string Site), nint> DenseG { get; } = new();

    /// <summary>Layer-site DoRA (#2516): per (layer, expert kind) the device address of an <c>[experts]</c> array of the experts' g table addresses (0 = none: no expert of that group carries a magnitude).</summary>
    public nint[,] GTab { get; }

    private readonly List<nint> _gAllocs = [];

    private CudaInkling2LoraAdapter(CudaLoraWeightsF16 weights, int layers) { Weights = weights; GTab = new nint[layers, 3]; ATab = new nint[layers, 3]; BTab = new nint[layers, 3]; RankTab = new int[layers, 3]; ScaleTab = new float[layers, 3]; DeviceBytes = weights.DeviceBytes; }

    /// <summary>Device bytes <see cref="Stage"/> will need for <paramref name="adapter"/> (factors at F16 + the expert tables), for the admission check that runs before any upload.</summary>
    public static long EstimateBytes(ILoraAdapter adapter, int layers, int experts)
    {
        long bytes = 0;
        foreach (var (_, _, _, w) in adapter.EnumerateWeights()!) { int r = adapter.RankFor(in w); bytes += ((long)r * w.InputDim + (long)w.OutputDim * r) * sizeof(ushort) + (w.HasMagnitude ? (long)w.OutputDim * sizeof(ushort) : 0); }
        return bytes + (long)layers * 3 * 3 * experts * sizeof(ulong);
    }

    /// <summary>Stages every site of <paramref name="adapter"/> (already admitted by <c>Inkling2Lora.Validate</c>) on the current device.</summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="layers">Physical layers of the model.</param>
    /// <param name="experts">Routed experts per layer.</param>
    /// <param name="gOf">Layer-site DoRA (#2516): the host-formed F16 <c>g</c> (<c>outDim</c> halves) of (physical layer, projection) for every entry that carries a magnitude.</param>
    public static CudaInkling2LoraAdapter Stage(ILoraAdapter adapter, int layers, int experts, Func<int, string, nint>? gOf = null)
    {
        var weights = CudaLoraWeightsF16.Stage(adapter, appliesDora: true);
        var staged = new CudaInkling2LoraAdapter(weights, layers);
        try
        {
            string[] kinds = ["gate_proj", "up_proj", "down_proj"];
            var names = Inkling2Lora.ExpertSiteNames(experts);
            string[][] perKind = [names.Gate, names.Up, names.Down];
            var a = new ulong[experts]; var b = new ulong[experts];
            foreach (var (_, _, _, w) in adapter.EnumerateWeights()!)
                if (adapter.ScaleFor(in w) != 0f || w.HasMagnitude) { staged.AnyLive = true; staged.MaxRank = Math.Max(staged.MaxRank, adapter.RankFor(in w)); }
            for (int layer = 0; layer < layers; layer++)
                for (int k = 0; k < 3; k++)
                {
                    var live = new List<(int E, nint A, nint B, int Rank, float Scale, int In, int Out)>();
                    for (int e = 0; e < experts; e++)
                        if (weights.TryGet(layer, perKind[k][e], out nint aDev, out nint bDev, out int inD, out int outD, out int siteRank, out float siteScale) && siteScale != 0f)
                            live.Add((e, aDev, bDev, siteRank, siteScale, inD, outD));
                    Array.Clear(a); Array.Clear(b);
                    if (live.Count == 0) continue;
                    bool mixed = live.Any(x => x.Rank != live[0].Rank || x.Scale != live[0].Scale);
                    int groupRank = live.Max(x => x.Rank);
                    if (!mixed) foreach (var x in live) { a[x.E] = (ulong)x.A; b[x.E] = (ulong)x.B; }
                    else
                    {
                        // One indexed launch takes one rank and scale, so the experts of a group that differ get zero-padded copies (scale folded into A, group scale 1): exact, at the cost of one padded pair per live expert.
                        long extra = live.Sum(x => ((long)groupRank * x.In + (long)x.Out * groupRank) * sizeof(ushort));
                        CudaAdmission.EnsureFits($"Inkling 2 LoRA '{adapter.Name}' layer {layer} {kinds[k]} mixed-rank experts (padded to rank {groupRank})", extra, remedies: "Give the experts of a layer and projection one rank and scale, or use a lower rank.");
                        foreach (var x in live)
                        {
                            var w = adapter.GetLayerWeights(layer, perKind[k][x.E], LoraRegion.Any) ?? throw new InvalidOperationException($"LoRA site '{perKind[k][x.E]}' vanished during staging.");
                            var (pa, pb) = CudaLoraWeightsF16.UploadPadded(in w, x.Rank, x.Scale, groupRank, staged._padded);
                            a[x.E] = (ulong)pa; b[x.E] = (ulong)pb;
                            staged.DeviceBytes += ((long)groupRank * x.In + (long)x.Out * groupRank) * sizeof(ushort);
                        }
                        staged.PaddedGroups++;
                    }
                    staged.RankTab[layer, k] = groupRank; staged.ScaleTab[layer, k] = mixed ? 1f : live[0].Scale;
                    staged.ATab[layer, k] = staged.UploadTable(a);
                    staged.BTab[layer, k] = staged.UploadTable(b);
                }
            if (adapter.HasDora) staged.StageDora(adapter, layers, experts, gOf);
        }
        catch { staged.Dispose(); throw; }
        return staged;
    }

    /// <summary>Uploads the F16 g table of every layer-site magnitude (dense sites by name, routed experts into per-(layer, kind) pointer arrays). A scale-0 DoRA adapter still rescales, so it is live.</summary>
    private void StageDora(ILoraAdapter adapter, int layers, int experts, Func<int, string, nint>? gOf)
    {
        if (gOf is null) throw new InvalidOperationException("the adapter carries DoRA magnitudes but no g provider was given to the CUDA Inkling 2 staging.");
        var perGroup = new Dictionary<(int, int), ulong[]>();
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
        {
            if (!w.HasMagnitude || LoraModelSites.IsModelSiteEntry(layer)) continue;
            nint host = gOf(layer, proj);
            if (host == 0) throw new InvalidOperationException($"layer {layer} '{proj}': the adapter carries a magnitude but the host built no g for it.");
            long bytes = (long)w.OutputDim * sizeof(ushort);
            CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)bytes).ThrowOnError();
            _gAllocs.Add(dev);
            CudaDriverApi.cuMemcpyHtoD_v2(dev, host, (nuint)bytes).ThrowOnError();
            DeviceBytes += bytes;
            AnyLive = true;
            if (Inkling2Lora.TryParseExpertSite(proj, out int e, out string kind))
            {
                int k = kind switch { "gate_proj" => 0, "up_proj" => 1, _ => 2 };
                if (!perGroup.TryGetValue((layer, k), out var arr)) perGroup[(layer, k)] = arr = new ulong[experts];
                arr[e] = (ulong)dev;
            }
            else DenseG[(layer, proj)] = dev;
        }
        foreach (var ((layer, k), arr) in perGroup) GTab[layer, k] = UploadTable(arr);
    }

    private nint UploadTable(ulong[] table)
    {
        long bytes = (long)table.Length * sizeof(ulong);
        CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)bytes).ThrowOnError();
        _tables.Add(dev);
        fixed (ulong* p = table) CudaDriverApi.cuMemcpyHtoD_v2(dev, (nint)p, (nuint)bytes).ThrowOnError();
        DeviceBytes += bytes;
        return dev;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (nint t in _gAllocs) CudaDriverApi.cuMemFree_v2(t);
        _gAllocs.Clear();
        foreach (nint t in _tables) CudaDriverApi.cuMemFree_v2(t);
        foreach (nint t in _padded) CudaDriverApi.cuMemFree_v2(t);
        _padded.Clear();
        _tables.Clear();
        Weights.Dispose();
    }
}

/// <summary>
/// Runtime LoRA on the CUDA Inkling 2 model (#2165, #2143): the mirror of the CPU reference and the Vulkan model, the same site contract (<see cref="Inkling2Lora"/>): every projection is an adapter site (the dense
/// projections, the router, the routed experts gate / up / down and the loop controllers). Factors are resident F16 (<see cref="CudaInkling2LoraAdapter"/>), widened in registers, F32 accumulation; <b>no rank cap and
/// no site-count cap</b>. A dense delta is the fused low-rank kernel of <c>native/kernels/lora_delta_f16.cu</c> (two stream-ordered launches through a stage-1 tmp that is BF16 by default, F32 with
/// <c>DOTLLM_LORA_TMP=f32</c>; any other value is an error): <c>y += (alpha / rank) A (B x)</c> with one rounding to F16, right after the base projection. The routed experts use the indexed form of the same kernels:
/// row p (a (token, slot) pair) picks the factors of its expert from the per-layer pointer table, an expert the adapter does not target contributes exactly zero, and the deltas join INSIDE the fused MoE kernels
/// where the merged weight would act: the router delta before the sigmoid / selection bias / top-k; the gate / up deltas after the per-expert scale and before SITU; the down delta after the scale and before the routing
/// weight. The layer key is the PHYSICAL layer, so a looped core layer is adapted on every pass; the loop controllers are adapted only where they run (passes after the first). A null adapter, an adapter whose
/// <c>alpha / rank</c> is 0 and an adapter without entries run the exact base kernels (no LoRA variant, no launch).
/// </summary>
public sealed unsafe partial class CudaInkling2TransformerModel
{
    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <summary>False: the image prefill is not implemented on CUDA at all yet (#2176); it never silently drops an adapter.</summary>
    public bool SupportsImageLora => false;

    private ILoraAdapter? _loraValidated;
    private CudaInkling2LoraAdapter? _loraCached;
    private CudaInkling2LoraAdapter? _lora;       // the adapter of the forward in flight (null = base kernels)
    private nint _loraTmp, _rDelta, _guDelta, _dDelta, _nullTab;
    private long _loraTmpBytes, _rDeltaBytes, _guDeltaBytes, _dDeltaBytes;

    /// <summary>Test seam: the projection name skipped by <see cref="CudaInkling2Mutant.LoraSkipSite"/> (a trailing <c>*</c> matches a prefix).</summary>
    internal string? LoraMutantSite { get; set; }

    /// <summary>Test seam: stage-1 tmp storage (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c> (BF16 by default).</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    /// <summary>Test mutant: the BF16 stage-1 tmp is truncated instead of rounded to nearest even.</summary>
    internal bool LoraTruncateTmpMutant { get; set; }

    private static bool? s_tmpBf16Env;

    private bool TmpBf16 => LoraTmpBf16Override ?? (s_tmpBf16Env ??= ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));

    /// <summary>Parses <c>DOTLLM_LORA_TMP</c>: unset / empty / <c>bf16</c> = BF16 (the default, precision rule 1, #2142), <c>f32</c> = F32; any other value throws.</summary>
    internal static bool ParseLoraTmpEnv(string? v) => string.IsNullOrWhiteSpace(v) || v.Equals("bf16", StringComparison.OrdinalIgnoreCase) ? true
        : v.Equals("f32", StringComparison.OrdinalIgnoreCase) ? false
        : throw new ArgumentException($"DOTLLM_LORA_TMP='{v}' is not one of f32, bf16.");

    /// <summary>Delta stage launches issued (proof hook: the LoRA kernels ran), dense and expert-indexed.</summary>
    internal long LoraDenseLaunches { get; private set; }

    /// <summary>Indexed (routed-expert) delta stage launches issued.</summary>
    internal long LoraExpertLaunches { get; private set; }

    /// <summary>Device bytes of the adapter last staged.</summary>
    internal long LastLoraDeviceBytes => _loraCached?.DeviceBytes ?? 0;

    /// <inheritdoc/>
    /// <remarks>Whole-adapter admission before any device work (<see cref="Inkling2Lora.Validate"/>); there is no rank or site-count limit.</remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated) && (!adapter.HasDora || _doraKeyValidated == LoraAdapterMath.ScaleKey(adapter))) return;
        // #2165: the embedding and LM-head sites apply (ModelSites.cs); model-site DoRA is refused by name, as on the CPU host. #2516: layer-site DoRA applies (g epilogues / MoE kernel g tables).
        Inkling2Lora.Validate(adapter, Config, nameof(CudaInkling2TransformerModel), ModelSiteSupport.BothWithDora, appliesDora: true);
        PrepareLayerDora(adapter);
        _loraValidated = adapter;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, adapter);

    /// <inheritdoc/>
    /// <remarks>An MTP state means a speculative decoder (the DSpark drafter, #2177) which this model does not host: refused by name, never ignored.</remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
    {
        if (mtpState is not null) throw new NotSupportedException(DrafterRefusal);
        return ForwardCore(tokenIds, positions, deviceId, lastTokenLogitsOnly, adapter);
    }

    /// <summary>
    /// Makes <paramref name="adapter"/> the active adapter of the next forward: admits it whole, stages it (cached for the last adapter used) and sizes the delta scratch. A null adapter, an adapter whose scale
    /// <c>alpha / rank</c> is 0 and an adapter with no entries leave <c>_lora</c> null, i.e. the forward runs the exact base kernels.
    /// </summary>
    private void BeginLora(ILoraAdapter? adapter)
    {
        _lora = null;
        if (adapter is null) return;
        RequireAdapterAcceptable(adapter);
        if (adapter.EnumerateWeights() is not { } entries || !entries.Any()) return;
        if (!_k.HasLora) throw new NotSupportedException("CUDA Inkling 2 LoRA: lora_delta_f16.ptx lacks the F16-activation entry points (stale PTX directory); rebuild native/ptx (native/build_ptx.bat).");
        if (!ReferenceEquals(_loraCached?.Source, adapter))
        {
            // A forward is synchronous (the stream is drained before it returns), so nothing in flight still reads the previous adapter's buffers.
            _stream.Synchronize();
            _loraCached?.Dispose();
            _loraCached = null;
            CudaAdmission.EnsureFits($"Inkling 2 LoRA adapter '{adapter.Name}' (rank {adapter.Rank}, per-site ranks and scales honoured)", CudaInkling2LoraAdapter.EstimateBytes(adapter, _nPhys, _experts),
                remedies: "Use a lower-rank adapter or fewer adapted sites.");
            _loraCached = CudaInkling2LoraAdapter.Stage(adapter, _nPhys, _experts, adapter.HasDora ? (layer, proj) => DoraHost.DoraStore.Get(adapter, layer, proj) : null);
        }
        var st = _loraCached!;
        int rank = Math.Max(1, st.MaxRank);
        long pairs = (long)_chunk * Math.Max(1, _topk);
        EnsureLoraScratch(ref _loraTmp, ref _loraTmpBytes, Math.Max(pairs, _chunk) * rank * sizeof(float), "LoRA stage-1 tmp");
        EnsureLoraScratch(ref _rDelta, ref _rDeltaBytes, (long)_chunk * _experts * sizeof(ushort) + 4, "LoRA router delta");
        EnsureLoraScratch(ref _guDelta, ref _guDeltaBytes, pairs * 2 * _ff * sizeof(ushort) + 4, "LoRA gate/up delta");
        EnsureLoraScratch(ref _dDelta, ref _dDeltaBytes, pairs * _H * sizeof(ushort) + 4, "LoRA down delta");
        if (_nullTab == 0)
        {
            nint z = Alloc((long)_experts * sizeof(ulong));
            CudaDriverApi.cuMemsetD8_v2(z, 0, (nuint)((long)_experts * sizeof(ulong))).ThrowOnError();
            _nullTab = z;
        }
        _lora = st.AnyLive ? st : null;   // every site at scale 0: the exact base kernels run
        if (_lora is not null) PrepareModelSites(adapter);   // embedding / LM-head scratch, admitted before anything is enqueued
    }

    /// <summary>A site's own scale, with the mutants that drop it (1) or swap it for a wrong one.</summary>
    private float SiteScale(float siteScale) => Mutant switch
    {
        CudaInkling2Mutant.LoraDropScale => 1f,
        CudaInkling2Mutant.LoraGlobalScale => _lora!.Weights.Scale,
        _ => siteScale,
    };

    /// <summary>Test seam: expert groups of the staged adapter that needed zero-padded copies (experts of one layer and projection with different ranks or scales).</summary>
    internal int LoraPaddedGroups => _loraCached?.PaddedGroups ?? 0;

    private void EndLora() => _lora = null;

    private void EnsureLoraScratch(ref nint p, ref long have, long need, string what)
    {
        if (p != 0 && have >= need) return;
        CudaAdmission.EnsureFits($"Inkling 2 {what} ({need / 1048576.0:F1} MiB)", need, releasedBytes: have);
        if (p != 0) { _stream.Synchronize(); CudaDriverApi.cuMemFree_v2(p); _allocs.Remove(p); _scratchBytes -= have; }
        p = Alloc(need); have = need; _scratchBytes += need;
    }

    private nint LoraRouterScratch() => _rDelta;
    private nint LoraGuScratch() => _guDelta;
    private nint LoraDownScratch() => _dDelta;

    private void DisposeLora()
    {
        _doraHost?.Dispose();
        _doraHost = null;
        _lora = null;
        _loraCached?.Dispose();
        _loraCached = null;
        _loraValidated = null;
    }

    // ───────────────────────────── site lookup ─────────────────────────────

    private static bool SiteMatches(string site, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? site.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : site == pattern);

    /// <summary>The layer the adapter is consulted at for this visit, or -1 when the (mutated) site is skipped. Production: always the physical layer (<paramref name="slotIx"/> is only the cache slot of this visit).</summary>
    private int LoraLayerKey(int slotIx, int ip, string site)
    {
        switch (Mutant)
        {
            case CudaInkling2Mutant.LoraSkipSite: return SiteMatches(site, LoraMutantSite) ? -1 : ip;
            case CudaInkling2Mutant.LoraSlotKeyed: return slotIx;
            case CudaInkling2Mutant.LoraWrongLayer: return (ip + 2) % _nPhys;
            case CudaInkling2Mutant.LoraPass0Only: return slotIx >= _nPhys ? -1 : ip;
            default: return ip;
        }
    }

    /// <summary>True when the active adapter has the dense site <paramref name="site"/> on this visit's layer.</summary>
    private bool LoraHasDense(int slotIx, int ip, string site)
    {
        if (_lora is null) return false;
        int layer = LoraLayerKey(slotIx, ip, site);
        return layer >= 0 && layer < _nPhys && _lora.Weights.TryGet(layer, site, out _, out _, out _, out _, out _, out float s) && s != 0f;
    }

    // ───────────────────────────── layer-site DoRA (#2516) ─────────────────────────────

    /// <inheritdoc/>
    /// <remarks>Layer-site (#2516) and model-site DoRA are applied by this host.</remarks>
    public bool SupportsDoraLora => true;

    private Inkling2TransformerModel? _doraHost;
    private int _doraKeyValidated = int.MinValue;

    /// <summary>Test seam (#2516): the number of g epilogues, expert g expansions and router g scalings enqueued.</summary>
    internal long DoraEpilogueLaunches { get; private set; }
    internal long DoraExpertExpansions { get; private set; }
    internal long DoraRouterScalings { get; private set; }

    /// <summary>
    /// The CPU reference model over the same GGUF (weight views are the same mapping; KV is lazy): its norm pass forms g = m / ||K W0 + s B A|| from the quantized weights read in place
    /// (<see cref="Inkling2TransformerModel.EnsureLayerDora"/>), so nothing wider than the stored weights is kept anywhere; g is uploaded F16.
    /// </summary>
    internal Inkling2TransformerModel DoraHost => _doraHost ??= _gguf is null
        ? Inkling2TransformerModel.LoadNeutrino2(_nu2!.Mac, _nu2.Srv, Config, DotLLM.Core.Configuration.ThreadingConfig.Auto, Inkling2Options.FromEnvironment(), ownsContainers: false)   // #2510: the same containers, owned by this model
        : Inkling2TransformerModel.LoadFromGguf(_gguf, Config, DotLLM.Core.Configuration.ThreadingConfig.Auto, Inkling2Options.FromEnvironment());

    private void PrepareLayerDora(ILoraAdapter adapter)
    {
        bool any = false;
        if (adapter.HasDora)
            foreach (var (layer, _, _, w) in adapter.EnumerateWeights()!)
                if (w.HasMagnitude && !LoraModelSites.IsModelSiteEntry(layer)) { any = true; break; }
        if (any)
        {
            DoraHost.EnsureLayerDora(adapter);
            // The expert g scratch is sized at admission, before anything is enqueued: a refusal never lands mid-forward.
            EnsureLoraScratch(ref _doraGUp, ref _doraGUpBytes, (long)_chunk * _topk * 2 * _ff * sizeof(ushort) + 4, "DoRA g table (gate-up)");
            EnsureLoraScratch(ref _doraGDown, ref _doraGDownBytes, (long)_chunk * _topk * _H * sizeof(ushort) + 4, "DoRA g table (down)");
        }
        _doraKeyValidated = LoraAdapterMath.ScaleKey(adapter);   // validated once per (adapter, scale): also for a model-site-only DoRA adapter
    }

    private bool DoraOn => _lora is not null && Mutant != CudaInkling2Mutant.DoraDropG;
    private int DoraShift => Mutant == CudaInkling2Mutant.DoraShiftedG ? 1 : 0;

    /// <summary>The device address of the g table of a dense site on this visit's layer, or 0 (no magnitude, a mutant drops g, or no adapter).</summary>
    private nint DoraDenseG(int slotIx, int ip, string site)
    {
        if (!DoraOn) return 0;
        int layer = LoraLayerKey(slotIx, ip, site);
        return layer >= 0 && layer < _nPhys && _lora!.DenseG.TryGetValue((layer, site), out nint g) ? g : 0;
    }

    /// <summary>The expert g table of (this visit's layer, kind), or 0.</summary>
    private nint DoraExpertTab(int slotIx, int ip, string kind)
    {
        if (!DoraOn) return 0;
        int layer = LoraLayerKey(slotIx, ip, "mlp.experts.*." + kind);
        if (layer < 0 || layer >= _nPhys) return 0;
        return _lora!.GTab[layer, kind switch { "gate_proj" => 0, "up_proj" => 1, _ => 2 }];
    }

    private nint _doraGUp, _doraGDown;
    private long _doraGUpBytes, _doraGDownBytes;

    /// <summary>
    /// The F16 g table of the routed experts of the <paramref name="rows"/> (token, slot) rows: <c>[rows, 2 * dim]</c> (gate columns first) for gate-up, <c>[rows, dim]</c> for down; 1.0 where the expert carries
    /// no magnitude. Returns 0 (no g in the kernel) when no expert of the groups does.
    /// </summary>
    private nint DoraExpertG(nint gateTab, nint upTab, int rows, int dim, bool down)
    {
        if (gateTab == 0 && upTab == 0) return 0;
        int stride = down ? dim : 2 * dim;
        long need = (long)rows * stride * sizeof(ushort) + 4;
        ref nint buf = ref (down ? ref _doraGDown : ref _doraGUp);
        ref long have = ref (down ? ref _doraGDownBytes : ref _doraGUpBytes);
        if (buf == 0 || have < need) throw new InvalidOperationException("the DoRA expert g scratch was not sized at admission");
        nint s = _stream.Handle;
        if (down) _k.DoraExpand(upTab, _sel, buf, rows, dim, stride, 0, DoraShift, s);
        else { _k.DoraExpand(gateTab, _sel, buf, rows, dim, stride, 0, DoraShift, s); _k.DoraExpand(upTab, _sel, buf, rows, dim, stride, dim, DoraShift, s); }
        DoraExpertExpansions++;
        return buf;
    }

    /// <summary>
    /// Dense site: <c>y[t, :] += (alpha / rank) A (B x[t, :])</c> for the <paramref name="rows"/> rows of <paramref name="x"/> ([rows, inDim], F16). No-op when there is no adapter or it has no entry for
    /// (<paramref name="ip"/>, <paramref name="site"/>).
    /// </summary>
    private void LoraDense(int slotIx, int ip, string site, nint x, nint y, int rows, int inDim, int outDim)
    {
        if (_lora is null) return;
        int layer = LoraLayerKey(slotIx, ip, site);
        if (layer < 0 || layer >= _nPhys || !_lora.Weights.TryGet(layer, site, out nint a, out nint b, out int inD, out int outD, out int siteRank, out float siteScale)) return;
        if (inD != inDim || outD != outDim)
            throw new InvalidOperationException($"LoRA site '{site}' of layer {layer}: factor shape {inD}x{outD} differs from the base projection {inDim}x{outDim} (admission should have refused it).");
        if (siteScale != 0f)
        {
            float scale = SiteScale(siteScale);
            _k.LoraDense(x, b, a, _loraTmp, y, rows, inDim, outDim, siteRank, scale, TmpBf16, _stream.Handle, LoraTruncateTmpMutant);
            LoraDenseLaunches += 2;
        }
        // Layer-site DoRA (#2516): y = g (.) (K W0 x + s B A x). A scale-0 site still rescales by m / ||K W0||, so g applies even when there is no delta. The router's g lives inside the route kernel.
        if (site != Inkling2Lora.Router && DoraDenseG(slotIx, ip, site) is var g and not 0)
        {
            _k.DoraEpilogue(y, g, rows, outDim, DoraShift, _stream.Handle);
            DoraEpilogueLaunches++;
        }
    }

    /// <summary>The expert pointer tables of (this visit's layer, projection <paramref name="kind"/>); false when the adapter adapts no expert of that kind on the layer (or a mutant skips it).</summary>
    private bool LoraExpertGroup(int slotIx, int ip, string kind, out nint aTab, out nint bTab, out int rank, out float scale)
    {
        aTab = bTab = 0; rank = 1; scale = 0f;
        if (_lora is null) return false;
        int layer = LoraLayerKey(slotIx, ip, "mlp.experts.*." + kind);
        if (layer < 0 || layer >= _nPhys) return false;
        int k = kind switch { "gate_proj" => 0, "up_proj" => 1, _ => 2 };
        aTab = _lora.ATab[layer, k]; bTab = _lora.BTab[layer, k]; rank = Math.Max(1, _lora.RankTab[layer, k]); scale = SiteScale(_lora.ScaleTab[layer, k]);
        return aTab != 0;
    }

    /// <summary>
    /// Expert group: for each of the <paramref name="rows"/> (token, slot) rows the routed expert (<c>_sel</c>) picks its factors; <c>y[row, yOff + m] = (alpha / rank) A_e (B_e x[row / xDiv])</c>, exactly zero for an
    /// expert the adapter does not target (a null table zero-fills the half of a fused row whose projection the adapter does not adapt).
    /// </summary>
    private void LoraExpert(nint bTab, nint aTab, int rank, float scale, nint x, nint y, int rows, int inDim, int outDim, int xDiv, int yStride, int yOff)
    {
        _k.LoraIndexed(x, _sel, bTab, aTab, _loraTmp, y, rows, inDim, outDim, rank, scale, xDiv, yStride, yOff, TmpBf16, _stream.Handle, LoraTruncateTmpMutant);
        LoraExpertLaunches += 2;
    }
}
