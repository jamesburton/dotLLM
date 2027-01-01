using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Kernels;
using S = DotLLM.Core.Lora.NemoChonkLoraSites;

namespace DotLLM.Vulkan;

/// <summary>Deliberately wrong LoRA / DoRA forms of <see cref="VulkanNemoChonkTransformerModel"/> that prove the tests can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only.</summary>
internal enum NemoChonkVkLoraMutant
{
    /// <summary>The real implementation.</summary>
    None,
    /// <summary>The site(s) named by <see cref="VulkanNemoChonkTransformerModel.LoraMutantSite"/> are skipped (a trailing <c>*</c> matches a prefix; <c>embed_tokens</c> / <c>lm_head</c> name the model sites).</summary>
    SkipSite,
    /// <summary>The factors (and g) of the next layer of the same kind are applied.</summary>
    WrongLayer,
    /// <summary>The router delta reaches only the routing weights: the top-k is chosen on the base scores.</summary>
    RouterDeltaAfterTopK,
    /// <summary>The dense, shared and routed up deltas join after the clamped ReLU^2 instead of before it.</summary>
    UpDeltaAfterActivation,
    /// <summary>The routed down delta is added without its routing weight (plain LoRA path).</summary>
    DownDeltaUnweighted,
    /// <summary>DoRA: g scales the delta only (<c>base + g delta</c>) instead of <c>g (base + delta)</c>.</summary>
    DoraDeltaOnly,
    /// <summary>DoRA routed down: one expert's g (the token's first slot's) applied after the weighted combine, instead of each expert's own g before its routing weight.</summary>
    DoraGAfterCombine,
    /// <summary>DoRA shared down: the routed term is fused into the base GEMV before g, so g scales it too (<c>g (W x + routed + delta)</c>).</summary>
    DoraSharedRoutedBeforeG,
}

/// <summary>
/// Runtime LoRA and DoRA on the Vulkan nemochonk forward (#2496, epic #2464), on the CPU host's site contract <see cref="NemoChonkLoraSites"/>: every linear projection of both
/// layer kinds (including the lightning indexer's three), the router, the latent projections, the shared and the routed experts, the embedding and the LM head. The adapter
/// is a side path: the Q8_0 / MXFP4 / F32 base weights are read in place by their usual kernels and never merged or widened.
/// </summary>
/// <remarks>
/// <para><b>Delta.</b> Two dispatches after the base projection: <c>nemochonk_lora_b</c> (<c>tmp = B x</c>, the olala stage-1 body) and <c>nemochonk_lora_a</c> (<c>y = epi(G(y, A tmp))</c> in place).
/// Factors are resident F16 by default (<c>DOTLLM_VK_LORA_FACTORS</c>) with the site's <c>alpha / rank</c> folded into <c>B</c>; tmp is BF16 by default (<c>DOTLLM_LORA_TMP=f32</c>), never F16.</para>
/// <para><b>Fused sites.</b> A site whose kernel consumes its projection switches to a delta-aware variant only when adapted: <c>ffn_up</c> / <c>ffn_up_shexp</c> run their GEMV without the
/// clamped ReLU^2 and stage 2 applies it after the delta; the routed up runs <c>nemochonk_moe_up_preact</c> and the expert-indexed stage 2 applies it to every (token, slot) row; the router
/// runs <c>nemochonk_moe_route_lora</c>, which adds the delta to the F32 logit before the sigmoid, the score bias and the top-k (the logit is never stored).</para>
/// <para><b>DoRA</b> (every site, as the CPU host): <c>y = g (W x + s B A x)</c> with <c>g = m / ||W + s B A||</c> per output row, built once per (adapter, scale) at admission by the shared
/// <see cref="DoraScaleCache"/> from the base weights read in place in the mmap (MXFP4 expert slabs addressed per expert), and resident as F16 (2 bytes per output feature). g is applied in
/// stage 2 before the epilogue (the router: inside the route kernel before the sigmoid). The routed down has a DoRA form of its own: g scales each expert's (base + delta) BEFORE the routing
/// weight, so the base runs as unweighted per-(token, slot) rows (<c>nemochonk_moe_down_rows</c>), stage 2 adds delta and g per row, and <c>nemochonk_moe_combine</c> sums them weighted.
/// The shared down's DoRA cannot use the base GEMV's fused residual add (g must not scale the routed term), so it adds the routed output afterwards (<c>nemochonk_add</c>).</para>
/// <para><b>State.</b> The recurrent state and K/V history are bound to the adapter that advanced them (<see cref="RecurrentAdapterBinding"/>). A site whose own scale is 0 and that has no
/// magnitude keeps the base kernels (bit-identical to no adapter); a DoRA site at scale 0 still applies g.</para>
/// </remarks>
public sealed unsafe partial class VulkanNemoChonkTransformerModel
{
    private ILoraAdapter? _loraValidated;
    private VulkanLoraAdapter? _loraStaged;
    private bool _loraOn;
    private VulkanDevice.Buffer? _loraTmp, _loraOnes, _loraRows;
    private long _loraTmpBytes;
    private int _loraMaxRank;
    private bool _loraModelSites;
    private HashSet<(int Layer, string Site)> _loraSkipDense = new();   // own scale 0 and no magnitude: the base kernel
    private HashSet<(int Layer, string Kind)> _loraSkipExperts = new();
    private Dictionary<(int Layer, string Site), VulkanDevice.Buffer> _gDense = new();
    private Dictionary<(int Layer, string Kind, int Chunk), VulkanDevice.Buffer> _gExperts = new();

    /// <summary>Test-only fault injection: the g upload throws after this many buffers (proves a failed restage never leaves DoRA running without its g).</summary>
    internal int? GUploadFaultAfter { get; set; }
    private readonly RecurrentAdapterBinding _binding = new();
    private DoraScaleCache? _dora;
    private int[]? _sameKindNext;

    /// <summary>
    /// This host's uploader contract: dense sites staged one pair each, the routed experts (<c>ffn_{up,down}_exps.{j}</c>, the same spelling as Olala's) packed per (layer, up / down),
    /// DoRA magnitudes admitted on every site (the host computes and applies g).
    /// </summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanNemoChonkTransformerModel), PackExperts: true,
        ExpertNaming: VulkanLoraAdapter.ExpertSiteNaming.Olala, ModelSiteDora: true, LayerSiteDora: true);

    /// <summary>The site names this host's admission accepts (#2215; routed experts as the <c>.0</c> sample of <c>ffn_{up,down}_exps.{j}</c>): every <see cref="NemoChonkLoraSites"/> site.</summary>
    internal static readonly string[] VulkanLoraSiteNames = [.. NemoChonkLoraSites.DenseSites, NemoChonkLoraSites.ExpertUpPrefix + "0", NemoChonkLoraSites.ExpertDownPrefix + "0"];

    /// <summary>True when <paramref name="proj"/> is a nemochonk LoRA site (any expert index).</summary>
    internal static bool IsVulkanLoraSiteName(string proj) => NemoChonkLoraSites.IsSite(proj);

    /// <summary>Test seam (mutants), default none.</summary>
    internal NemoChonkVkLoraMutant LoraMutant { get; set; }

    /// <summary>Site name (or prefix ending in <c>*</c>) skipped by <see cref="NemoChonkVkLoraMutant.SkipSite"/>.</summary>
    internal string? LoraMutantSite { get; set; }

    /// <summary>Test seam: the factor storage format of the next upload (null = <c>DOTLLM_VK_LORA_FACTORS</c>, F16 by default).</summary>
    internal VulkanLoraAdapter.FactorFormat? FactorFormatOverride { get; set; }

    /// <summary>Test seam: stage-1 tmp F32 (true) or BF16 (false); null follows <c>DOTLLM_LORA_TMP</c> (BF16 by default).</summary>
    internal bool? LoraTmpF32Override { get; set; }

    /// <summary>Proof hooks: delta dispatches recorded since construction (dense stages, router, expert stages, embedding, head).</summary>
    internal long LoraDenseDispatches { get; private set; }
    internal long LoraRouterDispatches { get; private set; }
    internal long LoraExpertDispatches { get; private set; }
    internal long LoraEmbeddingDispatches { get; private set; }
    internal long LoraHeadDispatches { get; private set; }

    /// <summary>Device bytes of the staged adapter's factors plus its resident F16 g vectors.</summary>
    internal long LoraDeviceBytes => (_loraStaged?.DeviceBytes ?? 0) + _gDense.Values.Sum(b => b.Size) + _gExperts.Values.Sum(b => b.Size);

    private static bool? s_loraTmpF32Env;
    private bool LoraTmpF32 => LoraTmpF32Override ?? (s_loraTmpF32Env ??= VulkanOlalaTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public bool SupportsDoraLora => true;

    private DoraScaleCache Dora => _dora ??= CreateDora();

    /// <summary>Test seam: the DoRA store (the merged-weight oracle folds these exact F16 g values in).</summary>
    internal DoraScaleCache DoraStore => Dora;

    private DoraScaleCache CreateDora()
    {
        var c = new DoraScaleCache(pool: null, allowMxfp4: true);   // MXFP4 expert slabs addressed per expert, as the CPU host proved (NemoChonkLoraTests.Dora_QuantizedBases_*)
        var emb = _gguf.TensorsByName["token_embd.weight"];
        var head = _gguf.TensorsByName.TryGetValue("output.weight", out var o) ? o : emb;
        c.SetModelTables(_gguf.TensorDataPointer(emb), emb.QuantizationType, _gguf.TensorDataPointer(head), head.QuantizationType, _vocab, _hidden);
        return c;
    }

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        if (ReferenceEquals(adapter, _loraValidated)) return;
        NemoChonkLoraSites.Validate(adapter, nameof(VulkanNemoChonkTransformerModel), Config, ModelSiteSupport.BothWithDora);
        Dora.Ensure(adapter, nameof(VulkanNemoChonkTransformerModel), ResolveDoraBase);   // refuses (naming the site) a magnitude whose base cannot be resolved; nothing half-built
        _loraValidated = adapter;
    }

    /// <summary>The base projection of a site in the GGUF mmap (read in place) for the DoRA norm pass; routed experts are their slab of the fused bank.</summary>
    internal DoraBaseSite? ResolveDoraBase(int layer, string proj)
    {
        if ((uint)layer >= (uint)_layers.Length) return null;
        var l = _layers[layer];
        string Name(string site) => $"blk.{layer}.{site}.weight";
        if (NemoChonkLoraSites.TryParseExpertSite(proj, out int e, out bool up))
        {
            if (!l.IsMoe || e >= _E) return null;
            var d = _gguf.TensorsByName[Name(up ? "ffn_up_exps" : "ffn_down_exps")];
            var m = up ? l.UpExps! : l.DownExps!;
            int rows = m.Out;   // a bank's Mat describes ONE expert's matrix (rows per expert); the experts follow back to back
            long expertBytes = Dequantize.RowByteSize(m.In, m.Qt) * (long)rows;
            return new DoraBaseSite(_gguf.TensorDataPointer(d) + (nint)(e * expertBytes), m.Qt, rows, m.In);
        }
        if (NemoChonkLoraSites.SiteShape(Config, layer, proj) is not { } shape) return null;
        if (!_gguf.TensorsByName.TryGetValue(Name(proj), out var t)) return null;
        return new DoraBaseSite(_gguf.TensorDataPointer(t), t.QuantizationType, shape.Out, shape.In);
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, adapter);

    /// <summary>Adapter + MTP overload: an MTP state is refused (no nextn block loaded on Vulkan, epic #2464 phase 3) rather than dropped by the interface default.</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
        => Forward(tokenIds, positions, deviceId, kvCache, adapter, mtpState, lastTokenLogitsOnly: false);

    /// <summary>The engine's full overload: the last-row hint is honoured (one logits row on prefill); an MTP state is refused rather than dropped.</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
    {
        if (mtpState is not null) throw new NotSupportedException("nemochonk does not load its MTP (nextn) block on Vulkan yet (epic #2464 phase 3).");
        return ForwardCore(tokenIds, positions, deviceId, lastTokenLogitsOnly, adapter);
    }

    // ───────────────────────────── staging ─────────────────────────────

    private void StageAdapter(ILoraAdapter adapter)
    {
        var fmt = FactorFormatOverride ?? VulkanLoraAdapter.FormatFromEnvironment();
        if (_loraStaged is { } cur && ReferenceEquals(cur.Source, adapter) && cur.Format == fmt) return;
        var fresh = VulkanLoraAdapter.UploadAs(_device, adapter, fmt, LoraSiteContract);
        int expected = 0, expertEntries = 0;
        foreach (var (_, proj, _, _) in adapter.EnumerateWeights()!)
            if (NemoChonkLoraSites.TryParseExpertSite(proj, out _, out _)) expertEntries++; else expected++;
        int packedSlots = 0;
        for (int l = 0; l < _layers.Length; l++)
            foreach (string kind in new[] { "up", "down" })
                if (fresh.GetExperts(l, kind) is { } chunks) foreach (var pe in chunks) packedSlots += pe.Slots;
        if (fresh.SiteCount != expected || packedSlots != expertEntries)
        {
            fresh.Dispose();
            throw new InvalidOperationException($"LoRA '{adapter.Name}': {fresh.SiteCount} of {expected} dense sites and {packedSlots} of {expertEntries} expert sites reached the device; refusing to run a partial adapter.");
        }
        int maxRank = 1;
        var skipDense = new HashSet<(int, string)>();
        var groupLive = new Dictionary<(int, string), bool>();
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
        {
            maxRank = Math.Max(maxRank, adapter.RankFor(in w));
            bool inert = adapter.ScaleFor(in w) == 0f && !w.HasMagnitude;   // a DoRA site at scale 0 still applies g
            if (NemoChonkLoraSites.TryParseExpertSite(proj, out _, out bool up))
            {
                var gk = (layer, up ? "up" : "down");
                groupLive[gk] = groupLive.GetValueOrDefault(gk) || !inert;
            }
            else if (inert) skipDense.Add((layer, proj));
        }
        // Build the new g set aside and swap it in only on success: a failed restage must leave the previous adapter's factors AND g intact (or nothing staged), never the
        // previous factors with a missing g, which would run DoRA as plain LoRA.
        var gDense = new Dictionary<(int, string), VulkanDevice.Buffer>();
        var gExperts = new Dictionary<(int, string, int), VulkanDevice.Buffer>();
        try { UploadG(adapter, fresh, gDense, gExperts); }
        catch
        {
            fresh.Dispose();
            foreach (var b in gDense.Values) b.Dispose();
            foreach (var b in gExperts.Values) b.Dispose();
            throw;
        }
        DisposeG();
        _gDense = gDense;
        _gExperts = gExperts;
        var old = _loraStaged;
        _loraStaged = fresh;
        _loraMaxRank = maxRank;
        _loraSkipDense = skipDense;
        _loraSkipExperts = new HashSet<(int, string)>(groupLive.Where(kv => !kv.Value).Select(kv => kv.Key));
        _loraModelSites = LoraModelSites.HasAny(adapter);
        old?.Dispose();
        foreach (var k in _kernels.Values) k.InvalidateDescriptorCache();   // the new adapter's buffers are new; destroyed handles must not be reused from a cached set
    }

    /// <summary>Uploads DoRA's F16 g: one vector per dense / model site, one [slots, out] table per packed expert chunk (1.0 for a plain-LoRA expert in a DoRA group).</summary>
    private void UploadG(ILoraAdapter adapter, VulkanLoraAdapter staged, Dictionary<(int, string), VulkanDevice.Buffer> gDense,
                         Dictionary<(int, string, int), VulkanDevice.Buffer> gExperts)
    {
        if (!adapter.HasDora) return;
        int uploads = 0;
        VulkanDevice.Buffer Upload(ReadOnlySpan<ushort> halves)
        {
            if (GUploadFaultAfter is { } n && uploads >= n) throw new InvalidOperationException($"injected g upload fault after {n} buffers");
            uploads++;
            return UploadHalves(halves);
        }
        var expertG = new Dictionary<(int Layer, string Kind), Dictionary<int, nint>>();
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
        {
            if (!w.HasMagnitude) continue;
            nint g = Dora.Get(adapter, layer, proj);
            if (g == 0) throw new InvalidOperationException($"LoRA '{adapter.Name}' layer {layer} '{proj}' carries a DoRA magnitude but no g was built.");
            if (NemoChonkLoraSites.TryParseExpertSite(proj, out int e, out bool up))
            {
                var gk = (layer, up ? "up" : "down");
                if (!expertG.TryGetValue(gk, out var m)) expertG[gk] = m = new();
                m[e] = g;
                continue;
            }
            gDense[(layer, proj)] = Upload(new ReadOnlySpan<ushort>((void*)g, w.OutputDim));
        }
        foreach (var ((layer, kind), byExpert) in expertG)
        {
            var chunks = staged.GetExperts(layer, kind)!;
            for (int c = 0; c < chunks.Length; c++)
            {
                var pe = chunks[c];
                var table = new ushort[(long)pe.Slots * pe.OutputDim];
                Array.Fill(table, (ushort)0x3C00);   // F16 1.0: g(y + d) = y + d for a plain expert of a DoRA group
                for (int e = 0; e < pe.HostSlotOf!.Length; e++)
                {
                    int slot = pe.HostSlotOf[e];
                    if (slot < 0 || !byExpert.TryGetValue(e, out nint g)) continue;
                    new ReadOnlySpan<ushort>((void*)g, pe.OutputDim).CopyTo(table.AsSpan(slot * pe.OutputDim, pe.OutputDim));
                }
                gExperts[(layer, kind, c)] = Upload(table);
            }
        }
    }

    private VulkanDevice.Buffer UploadHalves(ReadOnlySpan<ushort> halves)
    {
        var bytes = MemoryMarshal.AsBytes(halves);
        long n = Math.Max(16, (bytes.Length + 3) / 4 * 4);
        var buf = _device.AllocateDeviceLocal(n);
        var padded = new byte[n];
        bytes.CopyTo(padded);
        using (var staging = _device.Allocate(n)) _device.UploadToDeviceLocal(padded, staging, buf);
        return buf;
    }

    private void BeginLora(ILoraAdapter? adapter)
    {
        _loraOn = false;
        if (adapter is null || (LoraScale.IsZero(adapter) && !adapter.HasDora)) return;   // every site inert: no delta is recorded, every fused kernel stays
        StageAdapter(adapter);
        int rows = _chunk * Math.Max(1, _K);
        long words = LoraTmpF32 || _loraModelSites ? _loraMaxRank : (_loraMaxRank + 1) / 2;   // the model sites' tmp is F32 (sized for it whenever the adapter has one)
        long need = Math.Max(16, (long)rows * words * 4);
        if (_loraTmp is null || _loraTmpBytes < need)
        {
            _loraTmp?.Dispose();
            _loraTmp = _device.AllocateDeviceLocal(need);
            _loraTmpBytes = need;
        }
        _loraOn = true;
    }

    private int LoraFmt => _loraStaged!.Format switch
    {
        VulkanLoraAdapter.FactorFormat.F16 => 0,
        VulkanLoraAdapter.FactorFormat.BF16 => 1,
        _ => 2,
    };

    private static bool SiteMatches(string site, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? site.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : site == pattern);

    /// <summary>The adapter layer a site reads: its own, or (mutant) the next layer of the same mixer / FFN kind, so the wrong factors always fit.</summary>
    private int LoraLayerKey(int layer)
    {
        if (LoraMutant != NemoChonkVkLoraMutant.WrongLayer) return layer;
        if (_sameKindNext is null)
        {
            var next = new int[_layers.Length];
            for (int i = 0; i < next.Length; i++)
            {
                next[i] = i;
                for (int j = 1; j < next.Length; j++)
                {
                    var a = _layers[i]; var b = _layers[(i + j) % next.Length];
                    if (a.IsSsm == b.IsSsm && a.HasFfn == b.HasFfn && a.IsMoe == b.IsMoe) { next[i] = (i + j) % next.Length; break; }
                }
            }
            _sameKindNext = next;
        }
        return _sameKindNext[layer];
    }

    private bool TryLoraSite(int layer, string site, int inDim, int outDim, out VulkanLoraAdapter.LayerBuffers lb, out VulkanDevice.Buffer? g)
    {
        lb = default; g = null;
        if (!_loraOn) return false;
        if (LoraMutant == NemoChonkVkLoraMutant.SkipSite && SiteMatches(site, LoraMutantSite)) return false;
        int key = LoraLayerKey(layer);
        if (_loraSkipDense.Contains((key, site))) return false;
        if (_loraStaged!.Get(key, site) is not { } b) return false;
        if (b.InputDim != inDim || b.OutputDim != outDim) return false;
        lb = b;
        g = _gDense.GetValueOrDefault((key, site));
        return true;
    }

    private bool TryLoraExperts(int layer, bool up, out int key, out VulkanLoraAdapter.PackedExperts[] chunks)
    {
        chunks = []; key = layer;
        if (!_loraOn) return false;
        string kind = up ? "up" : "down";
        if (LoraMutant == NemoChonkVkLoraMutant.SkipSite && SiteMatches((up ? S.ExpertUpPrefix : S.ExpertDownPrefix) + "0", LoraMutantSite)) return false;
        key = LoraLayerKey(layer);
        if (_loraSkipExperts.Contains((key, kind))) return false;
        if (_loraStaged!.GetExperts(key, kind) is not { } staged) return false;
        chunks = staged;
        return true;
    }

    private uint GMode(VulkanDevice.Buffer? g) => g is null ? 0u : LoraMutant == NemoChonkVkLoraMutant.DoraDeltaOnly ? 2u : 1u;

    private static uint RankGroups(int rank) => (uint)((rank + 7) / 8);

    /// <summary>Stage 1, <c>tmp[rows, rank] = B x</c>; mode 0 dense, 1 routed up input (x row = p / topk), 2 routed down input (x row = p).</summary>
    private void LoraStage1(VulkanDevice.Buffer x, VulkanDevice.Buffer b, int rank, int rows, int inDim, int mode, VulkanDevice.Buffer? sel = null, VulkanDevice.Buffer? slotOf = null,
                            int numExperts = 0, bool forceTmpF32 = false, long xOff = 0)
    {
        uint tmpF32 = LoraTmpF32 || forceTmpF32 ? 1u : 0u;
        var k = Kernel("nemochonk_lora_b", 5, 7, tmpF32, (uint)mode);
        Run(k, 1u << 2, [(uint)inDim, (uint)rank, (uint)rows, (uint)_K, (uint)numExperts, (uint)LoraFmt, (uint)xOff], RankGroups(rank), (uint)rows, 1,
            x, b, _loraTmp!, sel ?? _dummy, slotOf ?? _dummy);
    }

    /// <summary>Stage 2, <c>y = epi(G(y, A tmp))</c> in place; mode 0 dense, 1 routed rows, 2 routed routing-weighted per token; epi 0 / 3 (clamped ReLU^2).</summary>
    private void LoraStage2(VulkanDevice.Buffer a, VulkanDevice.Buffer y, int rank, int rows, int outDim, int mode, int epi, VulkanDevice.Buffer? g,
                            VulkanDevice.Buffer? sel = null, VulkanDevice.Buffer? slotOf = null, VulkanDevice.Buffer? selW = null, int numExperts = 0, bool forceTmpF32 = false, bool yIsF32 = false,
                            bool routedDownRows = false)
    {
        uint gMode = routedDownRows && g is not null && LoraMutant == NemoChonkVkLoraMutant.DoraGAfterCombine ? 3u : GMode(g);
        uint tmpF32 = LoraTmpF32 || forceTmpF32 ? 1u : 0u;
        var k = yIsF32 ? KernelExact("nemochonk_lora_a_f32", 7, 7, tmpF32, (uint)mode, (uint)epi) : Kernel("nemochonk_lora_a", 7, 7, tmpF32, (uint)mode, (uint)epi);
        Run(k, 1u << 2, [(uint)outDim, (uint)rank, (uint)rows, (uint)_K, (uint)numExperts, (uint)LoraFmt, gMode], (uint)((outDim + 63) / 64), (uint)rows, 1,
            _loraTmp!, a, y, sel ?? _dummy, slotOf ?? _dummy, selW ?? _dummy, g ?? _dummy);
    }

    /// <summary>A kernel by its full spv name (no activation-arm suffix): the head's stage 2 writes the F32 logits whatever the arm.</summary>
    private OlalaKernel KernelExact(string name, int buffers, int pushWords, params uint[] spec)
    {
        string key = name + "|exact|" + string.Join(",", spec);
        if (!_kernels.TryGetValue(key, out var k))
            _kernels[key] = k = new OlalaKernel(_device, _spvDir, name, buffers, pushWords, spec);
        return k;
    }

    // ───────────────────────────── sites ─────────────────────────────

    /// <summary>Adds the delta (and g) of (layer, site) to <paramref name="y"/> when the adapter targets it; false when it does not.</summary>
    private bool LoraDense(Layer l, string site, Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int T, int epi = 0)
    {
        if (!TryLoraSite(l.Index, site, w.In, w.Out, out var lb, out var g)) return false;
        LoraStage1(x, lb.B, lb.Rank, T, w.In, 0);
        LoraStage2(lb.A, y, lb.Rank, T, w.Out, 0, epi, g);
        LoraDenseDispatches += 2;
        return true;
    }

    /// <summary>A projection followed by the clamped ReLU^2 (<c>ffn_up</c>, <c>ffn_up_shexp</c>): adapted, the GEMV runs without it and stage 2 applies it after delta and g.</summary>
    private void GemvReluSite(Layer l, string site, Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int T)
    {
        if (!TryLoraSite(l.Index, site, w.In, w.Out, out _, out _)) { Gemv(w, x, y, T, epi: 3); return; }
        bool after = LoraMutant == NemoChonkVkLoraMutant.UpDeltaAfterActivation;
        Gemv(w, x, y, T, epi: after ? 3 : 0);
        LoraDense(l, site, w, x, y, T, epi: after ? 0 : ReluEpi);
    }

    /// <summary>Stage 2's epilogue code for the clamped ReLU^2 <c>relu(16 tanh(x / 16))^2</c>.</summary>
    private const int ReluEpi = 3;

    /// <summary>The shared down: plain LoRA joins after the fused residual add (linear); DoRA scales the shared output only, so the routed term is added afterwards.</summary>
    private void RecordSharedDown(Layer l, int T)
    {
        var w = l.SharedDown!;
        if (!TryLoraSite(l.Index, S.SharedDown, w.In, w.Out, out _, out var g) || g is null || LoraMutant == NemoChonkVkLoraMutant.DoraSharedRoutedBeforeG)
        {
            Gemv(w, _sh, _mix, T, epi: 2, aux: _routed);
            LoraDense(l, S.SharedDown, w, _sh, _mix, T);
            return;
        }
        Gemv(w, _sh, _mix, T);
        LoraDense(l, S.SharedDown, w, _sh, _mix, T);
        uint n = (uint)(T * w.Out);
        uint groups = (n + 255u) / 256u;
        var add = Kernel("nemochonk_add", 2, 1);
        Run(add, 1u << 1, [n], Math.Min(groups, 65535u), (groups + 65534u) / 65535u, 1, _routed, _mix);
    }

    /// <summary>The router with its delta inside the route kernel (before the sigmoid, the score bias and the top-k); false when the router is not adapted.</summary>
    private bool RecordRouterWithLora(Layer l, VulkanDevice.Buffer expBias, int T)
    {
        if (!TryLoraSite(l.Index, S.Router, _hidden, _E, out var router, out var g)) return false;
        LoraStage1(_moeIn, router.B, router.Rank, T, _hidden, 0);
        LoraRouterDispatches++;
        uint tmpF32 = LoraTmpF32 ? 1u : 0u;
        var k = Kernel("nemochonk_moe_route_lora", 8, 8, tmpF32, 0u);
        Run(k, (1u << 3) | (1u << 4),
            [(uint)_hidden, (uint)_E, (uint)_K, F(_n.ExpertWeightsScale), (uint)router.Rank, (uint)LoraFmt, LoraMutant == NemoChonkVkLoraMutant.RouterDeltaAfterTopK ? 1u : 0u, GMode(g)],
            (uint)T, 1, 1, l.RouterW!, _moeIn, expBias, _esel, _eselW, _loraTmp!, router.A, g ?? _dummy);
        return true;
    }

    /// <summary>The routed up with its per-expert delta and g before the clamped ReLU^2 (applied to every (token, slot) row by the last chunk's stage 2).</summary>
    private bool RecordExpertUpWithLora(Layer l, string wt, uint[] spec, int ffe, int T)
    {
        if (!TryLoraExperts(l.Index, up: true, out int key, out var chunks)) return false;
        int rows = T * _K;
        bool after = LoraMutant == NemoChonkVkLoraMutant.UpDeltaAfterActivation;
        if (after)
        {
            var up = ExpertKernel("nemochonk_moe_up_", l.UpExps!, 4, 4);
            Run(up, 1u << 2, [(uint)ffe, (uint)_lat, (uint)_K, 0u], (uint)ffe, (uint)rows, 1, WithGrid(l.UpExps!, l.UpExps!.Buf, _x0, _eh, _esel));
        }
        else
        {
            var pre = ExpertKernel("nemochonk_moe_up_preact_", l.UpExps!, 4, 3);
            Run(pre, 1u << 2, [(uint)ffe, (uint)_lat, (uint)_K], (uint)ffe, (uint)rows, 1, WithGrid(l.UpExps!, l.UpExps!.Buf, _x0, _eh, _esel));
        }
        for (int c = 0; c < chunks.Length; c++)
        {
            var pe = chunks[c];
            LoraStage1(_x0, pe.B, pe.Rank, rows, _lat, 1, _esel, pe.SlotOf, pe.NumExperts);
            LoraStage2(pe.A, _eh, pe.Rank, rows, ffe, 1, after || c < chunks.Length - 1 ? 0 : ReluEpi, _gExperts.GetValueOrDefault((key, "up", c)), _esel, pe.SlotOf, null, pe.NumExperts);
            LoraExpertDispatches += 2;
        }
        return true;
    }

    /// <summary>
    /// The routed down. Plain LoRA: the fused weighted base, then per (token, slot) <c>B h</c> and the routing-weighted sum of <c>A tmp</c>. DoRA: unweighted base rows, delta and g per row,
    /// then the weighted combine (g scales each expert's base + delta before its routing weight, as the CPU host).
    /// </summary>
    private bool RecordExpertDownWithLora(Layer l, string wt, uint[] spec, int ffe, int T)
    {
        if (!TryLoraExperts(l.Index, up: false, out int key, out var chunks)) return false;
        int rows = T * _K;
        bool dora = Enumerable.Range(0, chunks.Length).Any(c => _gExperts.ContainsKey((key, "down", c)));
        if (!dora)
        {
            var down = ExpertKernel("nemochonk_moe_down_", l.DownExps!, 5, 3);
            Run(down, 1u << 2, [(uint)_lat, (uint)ffe, (uint)_K], (uint)_lat, (uint)T, 1, WithGrid(l.DownExps!, l.DownExps!.Buf, _eh, _rlat, _esel, _eselW));
            var w = LoraMutant == NemoChonkVkLoraMutant.DownDeltaUnweighted ? OnesSelW() : _eselW;
            foreach (var pe in chunks)
            {
                LoraStage1(_eh, pe.B, pe.Rank, rows, ffe, 2, _esel, pe.SlotOf, pe.NumExperts);
                LoraStage2(pe.A, _rlat, pe.Rank, T, _lat, 2, 0, null, _esel, pe.SlotOf, w, pe.NumExperts);
                LoraExpertDispatches += 2;
            }
            return true;
        }
        _loraRows ??= Own(_device.AllocateDeviceLocal(Math.Max(16, (long)_chunk * _K * _lat * _actBytes)));
        var dr = ExpertKernel("nemochonk_moe_down_rows_", l.DownExps!, 5, 3);
        Run(dr, 1u << 2, [(uint)_lat, (uint)ffe, (uint)_K], (uint)_lat, (uint)rows, 1, WithGrid(l.DownExps!, l.DownExps!.Buf, _eh, _loraRows, _esel, _eselW));
        for (int c = 0; c < chunks.Length; c++)
        {
            var pe = chunks[c];
            LoraStage1(_eh, pe.B, pe.Rank, rows, ffe, 2, _esel, pe.SlotOf, pe.NumExperts);
            LoraStage2(pe.A, _loraRows, pe.Rank, rows, _lat, 1, 0, _gExperts.GetValueOrDefault((key, "down", c)), _esel, pe.SlotOf, null, pe.NumExperts, routedDownRows: true);
            LoraExpertDispatches += 2;
        }
        var comb = Kernel("nemochonk_moe_combine", 3, 2);
        Run(comb, 1u << 2, [(uint)_lat, (uint)_K], (uint)((_lat + 63) / 64), (uint)T, 1, _loraRows, _eselW, _rlat);
        return true;
    }

    /// <summary>Routing weights of 1 for the <see cref="NemoChonkVkLoraMutant.DownDeltaUnweighted"/> mutant.</summary>
    private VulkanDevice.Buffer OnesSelW()
    {
        if (_loraOnes is not null) return _loraOnes;
        int n = _chunk * _K;
        var bytes = new byte[Math.Max(16, ((n * _actBytes) + 3) / 4 * 4)];
        for (int i = 0; i < n; i++)
        {
            if (_actBytes == 4) BitConverter.TryWriteBytes(bytes.AsSpan(i * 4, 4), 1f);
            else BitConverter.TryWriteBytes(bytes.AsSpan(i * 2, 2), _opt.Activation == NemoChonkVkActivation.BF16 ? (ushort)0x3F80 : (ushort)0x3C00);
        }
        _loraOnes = _device.AllocateDeviceLocal(bytes.Length);
        using (var staging = _device.Allocate(bytes.Length)) _device.UploadToDeviceLocal(bytes, staging, _loraOnes);
        return _loraOnes;
    }

    /// <summary>The model sites' factors when live (null when absent, skipped by a mutant, or inert).</summary>
    private VulkanLoraAdapter.LayerBuffers? ModelSite(string site, int inDim, int outDim, out VulkanDevice.Buffer? g)
    {
        g = null;
        if (!_loraOn) return null;
        if (LoraMutant == NemoChonkVkLoraMutant.SkipSite && SiteMatches(site, LoraMutantSite)) return null;
        if (_loraSkipDense.Contains((LoraAdapter.ModelLayerIndex, site))) return null;
        if (_loraStaged!.Get(LoraAdapter.ModelLayerIndex, site) is not { } w) return null;
        if (w.InputDim != inDim || w.OutputDim != outDim)
            throw new InvalidOperationException($"LoRA adapter '{_loraStaged.Source.Name}' {site} factors {w.InputDim}x{w.OutputDim} do not match the base {inDim}x{outDim}.");
        g = _gDense.GetValueOrDefault((LoraAdapter.ModelLayerIndex, site));
        return w;
    }

    /// <summary>The embedding site: <c>row = g (E[id] + A B[:, id])</c> before the copy into the three hyper-connection streams, one dispatch; false when the site is not live.</summary>
    private bool RecordEmbeddingWithLora(ReadOnlySpan<int> ids)
    {
        if (ModelSite(LoraAdapter.EmbedTokensSite, _vocab, _hidden, out var g) is not { } w) return false;
        var k = Kernel(_embed.Qt == QuantizationType.Q8_0 ? "nemochonk_embed_lora" : "nemochonk_embed_lora_" + WtName(_embed.Qt), 7, 8);
        Run(k, 1u << 2, [(uint)_hidden, (uint)ids.Length, (uint)_vocab, (uint)w.Rank, (uint)LoraFmt, (uint)_vocab, F(1f), GMode(g)], (uint)ids.Length, 1, 1,
            _embed.Buf, _ids, _st, w.A, w.B, _ids, g ?? _dummy);
        LoraEmbeddingDispatches++;
        return true;
    }

    /// <summary>The LM-head site: <c>logits = g (W h + A B h)</c> on the F32 logits rows (h = the post-head-norm rows from <paramref name="xOff"/>), F32 tmp.</summary>
    private void RecordHeadLora(VulkanDevice.Buffer logits, int rows, long xOff)
    {
        if (ModelSite(LoraAdapter.LmHeadSite, _hidden, _vocab, out var g) is not { } w) return;
        LoraStage1(_cur, w.B, w.Rank, rows, _hidden, 0, forceTmpF32: true, xOff: xOff);
        LoraStage2(w.A, logits, w.Rank, rows, _vocab, 0, 0, g, forceTmpF32: true, yIsF32: true);
        LoraHeadDispatches++;
    }

    private void DisposeG()
    {
        foreach (var b in _gDense.Values) b.Dispose();
        _gDense.Clear();
        foreach (var b in _gExperts.Values) b.Dispose();
        _gExperts.Clear();
    }

    private void DisposeLora()
    {
        _loraStaged?.Dispose(); _loraStaged = null;
        _loraTmp?.Dispose(); _loraTmp = null;
        _loraOnes?.Dispose(); _loraOnes = null;
        DisposeG();
        _dora?.Dispose(); _dora = null;
    }
}
