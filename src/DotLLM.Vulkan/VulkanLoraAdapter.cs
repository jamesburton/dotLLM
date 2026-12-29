using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Device-resident wrapper around an <see cref="ILoraAdapter"/>: uploads each
/// per-(layer, projection) <c>(B, A)</c> factor pair to Vulkan device memory
/// once and caches the resulting <see cref="VulkanDevice.Buffer"/> handles
/// for subsequent forwards.
/// </summary>
/// <remarks>
/// <para>
/// Mirrors the CPU <see cref="LoraAdapter"/> lifecycle: created lazily the
/// first time an adapter is used with a <see cref="VulkanTransformerModel"/>,
/// cached on the model so subsequent forwards with the same adapter pay no
/// upload cost, and disposed with the model.
/// </para>
/// <para>
/// On upload the runtime scaling factor <c>scale = adapter.Alpha / adapter.Rank</c>
/// is folded into the <c>B</c> (down-projection) weight: every element is
/// pre-multiplied by <c>scale</c> so the second matmul of the LoRA delta
/// produces the already-scaled contribution. This avoids needing a new
/// "scaled add" shader to land the delta back into the projection output —
/// the existing <see cref="Kernels.AddKernel"/> can do an unscaled add of
/// <c>y + delta</c> into a scratch buffer and a copy lands the result back
/// in <c>y</c>.
/// </para>
/// <para>
/// Convention (matches <see cref="LoraLayerWeights"/>):
/// <list type="bullet">
///   <item><c>B</c> on host = <c>[rank, inputDim]</c> row-major F32 (down-projection).</item>
///   <item><c>A</c> on host = <c>[outputDim, rank]</c> row-major F32 (up-projection).</item>
/// </list>
/// On device both buffers are F32 row-major with the same shape — scaling
/// is folded into <c>B</c> only. Quantised LoRA weights (F16 / BF16 / Q8_0)
/// are deferred to Phase 4d.
/// </para>
/// </remarks>
internal sealed class VulkanLoraAdapter : IDisposable
{
    /// <summary>
    /// Device storage of the A/B factors (issue #2097, precision rule 1): 16-bit by default, widened in registers by the <c>*_w16</c> delta shaders with F32
    /// accumulate. <see cref="F32"/> is kept as the measurement control (<c>DOTLLM_VK_LORA_FACTORS=f32</c> or the test seam).
    /// </summary>
    public enum FactorFormat { F32 = -1, F16 = 0, BF16 = 1 }

    /// <summary>
    /// The factor format a model that has the 16-bit shaders (the Qwen3.5 hybrid) asks for: <c>DOTLLM_VK_LORA_FACTORS</c> = f32 | f16 | bf16, default F16; an unknown value throws.
    /// The parameterless <see cref="Upload(VulkanDevice, ILoraAdapter)"/> / <c>GetOrAdd(adapter)</c> stay F32: every other model uses the F32 delta kernels.
    /// </summary>
    internal static FactorFormat FormatFromEnvironment()
    {
        string? v = Environment.GetEnvironmentVariable("DOTLLM_VK_LORA_FACTORS");
        return v?.Trim().ToLowerInvariant() switch
        {
            null or "" or "f16" => FactorFormat.F16,
            "f32" => FactorFormat.F32,
            "bf16" => FactorFormat.BF16,
            _ => throw new ArgumentException($"DOTLLM_VK_LORA_FACTORS='{v}' is not one of f32, f16, bf16."),
        };
    }

    /// <summary>Test seam (mutant): upload with the <c>alpha / rank</c> scale dropped (applied as 1). Production never sets it.</summary>
    internal static bool TestDropScale { get; set; }

    /// <summary>Test seam (mutant, #2207): stage sites at scale 0 even when the contract says <see cref="SiteContract.SkipZeroScale"/>, i.e. the pre-fix uploader. Never set in production.</summary>
    internal static bool TestStageZeroScale { get; set; }

    /// <summary>Storage format of this adapter's device factors.</summary>
    public FactorFormat Format { get; private set; }

    /// <summary>Total device bytes of all factor buffers.</summary>
    public long DeviceBytes { get; private set; }

    /// <summary>Device bytes actually allocated for all factor buffers (<c>VkMemoryRequirements.size</c>, which can exceed <see cref="DeviceBytes"/>): what the device's live-byte accounting adds.</summary>
    public long DeviceAllocatedBytes { get; private set; }

    /// <summary>Per-(layer, projection) device buffers + dimensions.</summary>
    public readonly record struct LayerBuffers(
        VulkanDevice.Buffer B,
        VulkanDevice.Buffer A,
        int InputDim,
        int OutputDim,
        int Rank);

    private readonly Dictionary<(int Layer, string Proj), LayerBuffers> _layers;
    private bool _disposed;

    /// <summary>Source adapter — kept for diagnostics + identity equality.</summary>
    public ILoraAdapter Source { get; }

    /// <summary>LoRA rank — used to size shared scratch buffers.</summary>
    public int Rank { get; }

    /// <summary>Pre-folded scale = Alpha / Rank.</summary>
    public float Scale { get; }

    /// <summary>Largest output-dim across every uploaded entry; sized scratch users read this.</summary>
    public int MaxOutputDim { get; }

    private VulkanLoraAdapter(
        ILoraAdapter source, int rank, float scale, int maxOutputDim,
        Dictionary<(int Layer, string Proj), LayerBuffers> layers)
    {
        Source = source;
        Rank = rank;
        Scale = scale;
        MaxOutputDim = maxOutputDim;
        _layers = layers;
    }

    /// <summary>
    /// Uploads every <c>(layer, proj)</c> entry from <paramref name="adapter"/>
    /// to <paramref name="device"/> as a pair of F32 row-major buffers, with
    /// <c>alpha / rank</c> pre-folded into the <c>B</c> weight.
    /// </summary>
    public static VulkanLoraAdapter Upload(VulkanDevice device, ILoraAdapter adapter) => UploadAs(device, adapter, FactorFormat.F32);

    /// <summary>What the uploader does with one adapter entry (#2215): never a silent skip.</summary>
    public enum SiteDisposition
    {
        /// <summary>Staged as its own device factor pair (looked up by <see cref="Get"/>).</summary>
        Upload,
        /// <summary>A routed-expert site staged into the packed per-(layer, projection) buffers (<see cref="GetExperts"/>); only when the host asks for packing.</summary>
        PackedExperts,
    }

    /// <summary>
    /// The site contract a Vulkan LoRA host hands the uploader (#2215). Every entry the adapter enumerates is uploaded, or packed (routed experts, when
    /// <paramref name="PackExperts"/>); a region-scoped entry throws <see cref="LoraNotSupportedException"/> naming the site and <paramref name="Host"/>. There is no
    /// name allow-list: the host's admission decides which sites it applies, and whatever it admitted is staged, so a site cannot be admitted and then dropped by the uploader.
    /// Plain values only (#2219): the cache keys an upload on (adapter, format, <paramref name="PackExperts"/>), so a contract built per call can never miss the cache and
    /// re-upload. A "handled elsewhere" declaration (a site applied on a CPU-placed layer) is added when a host first needs one, as a value, not a delegate.
    /// </summary>
    /// <param name="Host">The calling host, named in refusals (not part of the cache key).</param>
    /// <param name="PackExperts">Stage routed-expert sites (<c>mlp.experts.{j}.*</c>) packed per (layer, projection) instead of one pair per expert.</param>
    /// <param name="HostAppliedModelSites">The host applies the embed_tokens / lm_head entries (layer -2) from the adapter's host factors, so they are not staged on the device (#2333: the embedding encoders sum rows on the host).</param>
    /// <param name="OnlyModelSites">Stage ONLY the embed_tokens / lm_head entries (layer -2); the layer sites belong to the host's own uploader (Inkling 2, #2333).</param>
    /// <param name="ModelSiteDora">The host applies DoRA at the embed_tokens / lm_head sites (#2333 phase 2): a magnitude on those two entries is admitted (the host computes <c>g</c> itself); a magnitude on any LAYER site is still refused.</param>
    /// <param name="LayerSiteDora">The host applies DoRA at its layer sites (#2375): a magnitude on a layer entry is admitted (the host computes <c>g</c> and records the per-output epilogue itself); such a site is staged even at scale 0, because g still applies.</param>
    /// <param name="ExpertNaming">How this host's routed-expert sites are spelled (a plain enum value, so the contract stays a value-equal cache key).</param>
    /// <param name="SharedSplit">Shared experts of the host model (#2143): above 1, a fused DeepSeek-style <c>mlp.shared_experts.*</c> site is staged as n per-expert entries <c>"{site}#k"</c> (a plain value, so the contract stays value-equal).</param>
    /// <param name="SkipZeroScale">Stage no site whose own effective scale (<see cref="ILoraAdapter.ScaleFor"/>) is exactly 0 (#2207): a zero delta adds nothing but turns -0 into +0, and a staged site would also bypass the host's fused / grouped base kernels, so a site at scale 0 keeps the base kernel (a plain value, part of the cache key).</param>
    public sealed record SiteContract(string Host, bool PackExperts = false, ExpertSiteNaming ExpertNaming = ExpertSiteNaming.Mlp, int SharedSplit = 0, bool SkipZeroScale = false, bool HostAppliedModelSites = false, bool OnlyModelSites = false, bool ModelSiteDora = false, bool LayerSiteDora = false);

    /// <summary>The spelling of routed-expert sites: <see cref="Mlp"/> is <c>mlp.experts.{j}.{kind}</c>; <see cref="Olala"/> is <c>ffn_up_exps.{j}</c> / <c>ffn_down_exps.{j}</c> (#2166), grouped as kind <c>up</c> / <c>down</c>.</summary>
    public enum ExpertSiteNaming
    {
        /// <summary><c>mlp.experts.{j}.{gate,up,down}_proj</c> (every host except Olala).</summary>
        Mlp,
        /// <summary>OVHcloud Olala: <c>ffn_up_exps.{j}</c> / <c>ffn_down_exps.{j}</c>, kind <c>up</c> / <c>down</c>.</summary>
        Olala,
    }

    internal static bool IsExpertSite(string proj, ExpertSiteNaming naming)
        => naming == ExpertSiteNaming.Olala ? OlalaLoraSites.TryParseExpertSite(proj, out _, out _) : proj.StartsWith("mlp.experts.", StringComparison.Ordinal);

    /// <summary>The disposition of one adapter entry under <paramref name="contract"/> (pure: what <see cref="UploadAs(VulkanDevice, ILoraAdapter, FactorFormat, SiteContract)"/> does with it).</summary>
    /// <exception cref="LoraNotSupportedException">A region-scoped entry (no Vulkan host applies one).</exception>
    public static SiteDisposition DispositionOf(string proj, LoraRegion region, SiteContract contract)
    {
        ArgumentNullException.ThrowIfNull(contract);
        if (region != LoraRegion.Any)
            throw new LoraNotSupportedException($"LoRA site '{proj}' is region-scoped ({region}); {contract.Host} on Vulkan has no region-scoped apply path, so the adapter is refused rather than the entry dropped.");
        if (contract.PackExperts && IsExpertSite(proj, contract.ExpertNaming)) return SiteDisposition.PackedExperts;
        return SiteDisposition.Upload;
    }

    /// <summary>Uploads with an explicit factor storage format (contract: <paramref name="packExperts"/>).</summary>
    public static VulkanLoraAdapter UploadAs(VulkanDevice device, ILoraAdapter adapter, FactorFormat format, bool packExperts = false)
        => UploadAs(device, adapter, format, new SiteContract(nameof(VulkanLoraAdapter), packExperts));

    /// <summary>Uploads with an explicit factor storage format under the calling host's <paramref name="contract"/> (#2215).</summary>
    /// <remarks>
    /// #2143: with no rank cap an adapter (or a stack of them) can be large, so the whole upload is admitted against free device memory BEFORE anything is allocated
    /// (<see cref="VulkanLoraAdmission"/>, a typed <see cref="DeviceMemoryAdmissionException"/>), and every factor is streamed through one bounded staging buffer
    /// (<see cref="VulkanStagingBuffer"/>, dequantised / narrowed row by row straight into the mapped staging memory): no whole-factor managed array, F32 or byte.
    /// The <paramref name="contract"/> decides every entry's disposition (<see cref="DispositionOf"/>) while the sites are collected, before any device work.
    /// </remarks>
    /// <exception cref="DeviceMemoryAdmissionException">The factors do not fit in free device memory.</exception>
    /// <exception cref="LoraNotSupportedException">A region-scoped entry, or one packed expert slot exceeds the device's <c>maxStorageBufferRange</c>.</exception>
    public static unsafe VulkanLoraAdapter UploadAs(VulkanDevice device, ILoraAdapter adapter, FactorFormat format, SiteContract contract)
    {
        ArgumentNullException.ThrowIfNull(contract);
        bool packExperts = contract.PackExperts;
        int sharedSplit = contract.SharedSplit;
        ArgumentNullException.ThrowIfNull(adapter);
        if (!contract.LayerSiteDora) DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(VulkanLoraAdapter), contract.ModelSiteDora ? new DotLLM.Core.Lora.ModelSiteSupport(true, true, Dora: true) : null);   // #2171: the lora_delta_*_w16 kernels have no per-output scale yet
        ArgumentNullException.ThrowIfNull(device);
        if (adapter.Rank <= 0)
            throw new ArgumentException("LoRA adapter rank must be positive.", nameof(adapter));

        int rank = adapter.Rank;
        float scale = TestDropScale ? 1f : adapter.Alpha / adapter.Rank;   // TestDropScale: test seam (mutant), never set in production
        ulong maxRange = PackedRange(device);

        // Sites first (no device work), so the whole upload can be admitted before any allocation.
        var sites = CollectSites(adapter, contract);   // #2215: every entry staged, packed or declared by the host; a region-scoped one throws here
        var groups = packExperts ? CollectExpertGroups(adapter, contract.ExpertNaming, contract.SkipZeroScale) : new();
        var (totalBytes, largest) = PlanBytes(sites, groups, adapter, format, maxRange, contract.SharedSplit);
        VulkanLoraAdmission.EnsureFits(device, $"LoRA adapter '{adapter.Name}' (rank {rank}, {format} factors)", totalBytes);

        var layers = new Dictionary<(int, string), LayerBuffers>();
        var packed = new Dictionary<(int, string), PackedExperts[]>();
        int maxOutputDim = 0;
        try
        {
            if (sites.Count > 0 || groups.Count > 0)
            {
                using var staging = VulkanStagingBuffer.Create(device, Math.Max(largest, 4096));
                foreach (var (layer, proj, w) in sites)
                {
                    int siteRank = adapter.RankFor(in w);   // this site's own rank and scale (#2172)
                    float siteScale = TestDropScale ? 1f : adapter.ScaleFor(in w);
                    if (sharedSplit > 1 && proj.StartsWith("mlp.shared_experts.", StringComparison.Ordinal))
                    {
                        // #2143: DeepSeek-style fused shared-expert site (n experts concatenated); one entry per expert, "<site>#k".
                        foreach (var (name, part) in UploadSharedSplit(device, staging, w, proj, siteRank, siteScale, format, sharedSplit))
                        {
                            layers[(layer, name)] = part;
                            if (part.OutputDim > maxOutputDim) maxOutputDim = part.OutputDim;
                        }
                        continue;
                    }
                    var lb = UploadOne(device, staging, w, siteRank, siteScale, format);
                    layers[(layer, proj)] = lb;
                    if (layer != LoraAdapter.ModelLayerIndex && lb.OutputDim > maxOutputDim) maxOutputDim = lb.OutputDim;   // model sites (vocab-wide) never size the shared per-layer delta scratch (#2333): VulkanModelSiteLora owns theirs
                }
                foreach (var ((layer, kind), list) in groups)
                    packed[(layer, kind)] = PackGroup(device, staging, layer, kind, list, adapter, format, maxRange);
                staging.WaitAll();
            }
        }
        catch
        {
            foreach (var lb in layers.Values) { lb.B.Dispose(); lb.A.Dispose(); }
            foreach (var chunks in packed.Values) foreach (var pe in chunks) pe.Dispose();
            throw;
        }

        var made = new VulkanLoraAdapter(adapter, rank, scale, maxOutputDim, layers) { Format = format, _packed = packed };
        foreach (var lb in layers.Values) made.DeviceBytes += lb.B.Size + lb.A.Size;
        foreach (var chunks in packed.Values) foreach (var pe in chunks) made.DeviceBytes += pe.B.Size + pe.A.Size + pe.SlotOf.Size;
        foreach (var lb in layers.Values) made.DeviceAllocatedBytes += lb.B.AllocatedBytes + lb.A.AllocatedBytes;
        foreach (var chunks in packed.Values) foreach (var pe in chunks) made.DeviceAllocatedBytes += pe.B.AllocatedBytes + pe.A.AllocatedBytes + pe.SlotOf.AllocatedBytes;
        return made;
    }

    /// <summary>
    /// Device bytes <see cref="UploadAs(VulkanDevice, ILoraAdapter, FactorFormat, SiteContract)"/> would allocate for <paramref name="adapter"/> under <paramref name="contract"/> (factors plus slot tables), without any device work: what a batch admits up front for
    /// every adapter it has not uploaded yet, before any request of the batch runs (#2131 review).
    /// </summary>
    internal static long PlannedDeviceBytes(ILoraAdapter adapter, FactorFormat format, SiteContract contract, ulong maxRange)
        => PlanBytes(CollectSites(adapter, contract), contract.PackExperts ? CollectExpertGroups(adapter, contract.ExpertNaming, contract.SkipZeroScale) : new(), adapter, format, EffectiveMaxRange(maxRange), contract.SharedSplit).Total;

    /// <summary><see cref="PlannedDeviceBytes(ILoraAdapter, FactorFormat, SiteContract, ulong)"/> under the default contract (<paramref name="packExperts"/>).</summary>
    internal static long PlannedDeviceBytes(ILoraAdapter adapter, FactorFormat format, bool packExperts, ulong maxRange)
        => PlannedDeviceBytes(adapter, format, new SiteContract(nameof(VulkanLoraAdapter), packExperts), maxRange);

    private static (long Total, long Largest) PlanBytes(List<(int Layer, string Proj, LoraLayerWeights W)> sites,
        Dictionary<(int Layer, string Kind), List<(int Expert, LoraLayerWeights W)>> groups, ILoraAdapter adapter, FactorFormat format, ulong maxRange, int sharedSplit = 0)
    {
        long totalBytes = 0, largest = 0;
        foreach (var (_, proj, w) in sites)
        {
            if (sharedSplit > 1 && proj.StartsWith("mlp.shared_experts.", StringComparison.Ordinal))
            {
                // #2143: n per-expert entries ("{proj}#k"), each a full pair of the slice; the shared half is staged once per expert.
                int sr = adapter.RankFor(in w);
                bool dn = proj.EndsWith("down_proj", StringComparison.Ordinal);
                int sI = (dn ? w.InputDim : w.OutputDim) / sharedSplit;
                long bs = FactorBytes((long)sr * (dn ? sI : w.InputDim), format), as_ = FactorBytes((long)(dn ? w.OutputDim : sI) * sr, format);
                totalBytes += sharedSplit * (bs + as_);
                largest = Math.Max(largest, Math.Max(bs, as_));
                continue;
            }
            int rank = adapter.RankFor(in w);   // per site (#2172)
            long b = FactorBytes((long)rank * w.InputDim, format), a = FactorBytes((long)w.OutputDim * rank, format);
            totalBytes += b + a;
            largest = Math.Max(largest, Math.Max(b, a));
        }
        foreach (var ((layer, kind), list) in groups)
        {
            var (inDim, outDim, numExperts) = GroupShape(layer, kind, list);
            int rank = list.Max(e => adapter.RankFor(in e.W));   // a packed group takes its maximum site rank (#2172)
            int perBuffer = SlotsPerPackedBuffer(rank, inDim, outDim, format, maxRange, layer, kind);
            for (int first = 0; first < list.Count; first += perBuffer)
            {
                int slots = Math.Min(perBuffer, list.Count - first);
                long b = FactorBytes((long)slots * rank * inDim, format), a = FactorBytes((long)slots * outDim * rank, format);
                totalBytes += b + a + (long)numExperts * sizeof(int);
            }
            largest = Math.Max(largest, Math.Max((long)rank * inDim, (long)outDim * rank) * (format == FactorFormat.F32 ? sizeof(float) : sizeof(ushort)));
        }
        return (totalBytes, largest);
    }

    /// <summary>
    /// Every per-site (non-packed) entry, in upload order: enumerated when the adapter can list its sites, else the canonical-name scan. Each enumerated entry's fate is
    /// <see cref="DispositionOf"/> under <paramref name="contract"/> (#2215): staged here, packed (see <see cref="CollectExpertGroups"/>) or declared handled elsewhere by the host.
    /// </summary>
    /// <exception cref="LoraNotSupportedException">A region-scoped entry.</exception>
    private static List<(int Layer, string Proj, LoraLayerWeights W)> CollectSites(ILoraAdapter adapter, SiteContract contract)
    {
        var sites = new List<(int, string, LoraLayerWeights)>();
        // Any adapter that can list its sites (the concrete LoraAdapter, a ScaledLoraAdapter view, ...) is walked exactly, no scan cap, no name list: a name scan would silently
        // drop every site it does not know (the Qwen3.5 GDN projections, MLA, per-expert) - #2097 review N1.
        if (adapter.EnumerateWeights() is { } entries)
        {
            foreach (var (layer, proj, region, w) in entries)
            {
                // #2215: no name allow-list (it silently dropped every admitted site it did not know: Mamba-3 in_proj on #2182). Each entry is staged, packed or declared.
                if (contract.OnlyModelSites && !LoraModelSites.IsModelSiteEntry(layer)) continue;   // #2333: the host stages its layer sites itself
                if (contract.HostAppliedModelSites && LoraModelSites.IsModelSiteEntry(layer)) continue;   // #2333: applied on the host, never staged
                if (DispositionOf(proj, region, contract) != SiteDisposition.Upload) continue;   // packed (one buffer pair per (layer, projection)), or applied elsewhere by the host's own declaration
                if (contract.SkipZeroScale && !TestStageZeroScale && !w.HasMagnitude && adapter.ScaleFor(in w) == 0f) continue;   // a site at scale 0 (a DoRA site is kept: g still applies) keeps the base kernel (#2207)
                sites.Add((layer, proj, w));
            }
            return sites;
        }
        // Walk the canonical projection names per layer; stop two layers past the last populated one (covers adapters of only the last few layers).
        string[] canonicalNames = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
        int consecutiveEmpty = 0;
        bool everPopulated = false;
        for (int layer = 0; layer < 4096; layer++)
        {
            bool any = false;
            foreach (var name in canonicalNames)
            {
                if (adapter.GetLayerWeights(layer, name) is not { } w) continue;
                sites.Add((layer, name, w));
                any = true;
            }
            if (any) { consecutiveEmpty = 0; everPopulated = true; }
            else if (everPopulated && ++consecutiveEmpty >= 2) break;
        }
        return sites;
    }

    /// <summary>Device bytes of a factor of <paramref name="elements"/> in <paramref name="format"/> (16-bit formats pad to a whole 32-bit word).</summary>
    internal static long FactorBytes(long elements, FactorFormat format)
        => format == FactorFormat.F32 ? elements * sizeof(float) : ((elements + 1) / 2) * 4;

    private static readonly AsyncLocal<ulong?> s_packedRangeOverride = new();

    /// <summary>Test seam: a smaller storage-buffer range for the packed expert buffers of the current async flow, so a test can force a group to split (#2143).</summary>
    internal static ulong? PackedRangeOverride
    {
        get => s_packedRangeOverride.Value;
        set => s_packedRangeOverride.Value = value;
    }

    /// <summary>The range packed expert buffers must fit: <see cref="PackedRangeOverride"/>, else the device's <c>maxStorageBufferRange</c> (via <see cref="EffectiveMaxRange"/>).</summary>
    internal static ulong PackedRange(VulkanDevice? device) => PackedRangeOverride ?? EffectiveMaxRange(device?.MaxStorageBufferRange ?? 0);   // no device (an admission-only test model): the 32-bit ceiling

    /// <summary>The device's <c>maxStorageBufferRange</c>, or the 32-bit shader-offset ceiling when it cannot be read.</summary>
    internal static ulong EffectiveMaxRange(ulong reported) => reported == 0 ? uint.MaxValue : Math.Min(reported, uint.MaxValue);

    /// <summary>
    /// Expert slots one packed buffer may hold (#2143): the largest count whose B and A buffers both stay within <paramref name="maxRange"/> (every kernel binds a storage buffer whole,
    /// and the shaders' offsets are 32-bit). A group with more adapted experts is split across several buffer pairs, each with its own slot table (experts outside it are -1), so
    /// every routed row is still touched by exactly one dispatch. Pure.
    /// </summary>
    /// <exception cref="LoraNotSupportedException">Not even one expert's factor fits a storage buffer.</exception>
    internal static int SlotsPerPackedBuffer(int rank, int inDim, int outDim, FactorFormat format, ulong maxRange, int layer = -1, string kind = "")
    {
        long perSlot = Math.Max((long)rank * inDim, (long)outDim * rank) * (format == FactorFormat.F32 ? sizeof(float) : sizeof(ushort));
        long usable = (long)Math.Min(maxRange, (ulong)long.MaxValue) - 4;   // the 16-bit formats pad the buffer to a whole word
        if (perSlot > usable)
            throw new LoraNotSupportedException(
                $"LoRA expert factors at layer {layer} '{kind}' (rank {rank}, {inDim}x{outDim}) take {perSlot} bytes per expert, more than the device's maxStorageBufferRange ({maxRange} bytes) " +
                "lets one compute shader bind; the adapter is refused rather than failing mid-forward.");
        return (int)Math.Min(int.MaxValue, usable / perSlot);
    }

    /// <summary>
    /// The packed factor buffers one adapter needs: one per (layer, projection) group unless a group is split by <see cref="SlotsPerPackedBuffer"/>. Each takes one descriptor set in the
    /// packed kernel's cache, so a host's admission counts these, not groups. Pure over the adapter's metadata.
    /// </summary>
    internal static int CountPackedBuffers(ILoraAdapter adapter, FactorFormat format, ulong maxRange)
    {
        int count = 0;
        foreach (var ((layer, kind), list) in CollectExpertGroups(adapter))
        {
            var (inDim, outDim, _) = GroupShape(layer, kind, list);
            int per = SlotsPerPackedBuffer(list.Max(e => adapter.RankFor(in e.W)), inDim, outDim, format, EffectiveMaxRange(maxRange), layer, kind);
            count += (list.Count + per - 1) / per;
        }
        return count;
    }

    /// <summary>
    /// One device-resident factor pair per (layer, projection kind) holding adapted experts' factors back to back (<c>B</c> [slot, rank, in], <c>A</c> [slot, out, rank], <c>alpha / rank</c> folded into <c>B</c>) plus
    /// <c>slotOf[expert]</c> (-1 = not in this buffer). One descriptor set and one dispatch per buffer; a (layer, projection) has one buffer unless its experts exceed the device's
    /// <c>maxStorageBufferRange</c> (#2143), and the packed size is the adapted experts only.
    /// </summary>
    /// <remarks><paramref name="HostSlotOf"/> is the host copy of <paramref name="SlotOf"/> (test mutants build a permuted table from it; #2166).</remarks>
    public readonly record struct PackedExperts(VulkanDevice.Buffer B, VulkanDevice.Buffer A, VulkanDevice.Buffer SlotOf, int InputDim, int OutputDim, int Rank, int NumExperts, int Slots,
                                                int[]? HostSlotOf = null) : IDisposable
    {
        /// <inheritdoc/>
        public void Dispose() { B?.Dispose(); A?.Dispose(); SlotOf?.Dispose(); }   // null only in the device-free read-tracking test double
    }

    private Dictionary<(int Layer, string Kind), PackedExperts[]> _packed = new();

    /// <summary>
    /// Packed expert factors of <paramref name="layer"/>'s <paramref name="kind"/> (<c>gate_proj</c> / <c>up_proj</c> / <c>down_proj</c>): usually one buffer, several when the group exceeds
    /// <c>maxStorageBufferRange</c> (dispatch each), or null when the adapter targets none (needs <c>packExperts</c>).
    /// </summary>
    public PackedExperts[]? GetExperts(int layer, string kind)
    {
        if (_reads is not null) CountRead((layer, PackedKeyPrefix + kind));   // one count per (layer, kind) group lookup: the caller dispatches every chunk of the array it gets back
        return _packed.TryGetValue((layer, kind), out var p) ? p : null;
    }

    // ── Read tracking (#2219): a test seam with one null check of production cost ──────────────────────────────────────────────────────────────────────────────

    /// <summary>The pseudo site name a packed expert group is reported under by <see cref="StagedKeys"/> / <see cref="UnreadKeys"/>.</summary>
    internal const string PackedKeyPrefix = "mlp.experts.*.";

    /// <summary>Test seam: when set on the uploading thread, called with every freshly uploaded adapter (so a test can reach the instance a host's private cache holds).</summary>
    [ThreadStatic] internal static Action<VulkanLoraAdapter>? OnUploadedForTest;

    private Dictionary<(int Layer, string Proj), int>? _reads;

    /// <summary>Test seam: starts (or restarts) counting <see cref="Get"/> / <see cref="GetExperts"/> lookups per key. Off by default: production pays one null check per lookup.</summary>
    internal void TrackReads() => _reads = new();

    private void CountRead((int, string) key) { _reads!.TryGetValue(key, out int n); _reads[key] = n + 1; }

    /// <summary>
    /// Every staged key: own-pair sites by name, packed expert groups as <c>mlp.experts.*.{kind}</c>. After <see cref="Dispose"/> (a host disposes its cache with the
    /// model, before a test can look) this is the snapshot taken at disposal when read tracking was on; the first GPU run of #2219 read the cleared live maps instead
    /// and saw nothing staged.
    /// </summary>
    internal IEnumerable<(int Layer, string Proj)> StagedKeys
        => _stagedAtDispose ?? _layers.Keys.Concat(_packed.Keys.Select(k => (k.Layer, PackedKeyPrefix + k.Kind)));

    private List<(int Layer, string Proj)>? _stagedAtDispose;

    /// <summary>Device-free test double for the read-tracking seam: an adapter "staging" <paramref name="sites"/> and packed <paramref name="packedKinds"/> with no buffers.</summary>
    internal static VulkanLoraAdapter ForReadTrackingTest(ILoraAdapter source, IEnumerable<(int Layer, string Proj)> sites, IEnumerable<(int Layer, string Kind)> packedKinds)
    {
        var layers = sites.ToDictionary(k => k, _ => default(LayerBuffers));
        var made = new VulkanLoraAdapter(source, source.Rank, 1f, 0, layers);
        foreach (var k in packedKinds) made._packed[k] = [default];   // one buffer-less chunk (#2140 packs a group as an array)
        return made;
    }

    /// <summary>Staged keys no lookup has read since <see cref="TrackReads"/>: an admitted, uploaded site the forward never applied (#2219). Requires <see cref="TrackReads"/>.</summary>
    internal List<(int Layer, string Proj)> UnreadKeys()
        => _reads is null ? throw new InvalidOperationException("TrackReads was not called.") : StagedKeys.Where(k => !_reads.ContainsKey(k)).OrderBy(k => k.Layer).ThenBy(k => k.Proj, StringComparer.Ordinal).ToList();

    /// <summary>Lookups per key since <see cref="TrackReads"/> (test reporting).</summary>
    internal IReadOnlyDictionary<(int Layer, string Proj), int> Reads => _reads ?? new Dictionary<(int, string), int>();

    /// <summary>Number of packed expert buffers (descriptor-set accounting, one per buffer).</summary>
    public int PackedGroupCount => _packed.Values.Sum(p => p.Length);

    private HashSet<int>? _expertLayers, _moeLayers;

    private void BuildLayerSets()
    {
        var experts = new HashSet<int>();
        var moe = new HashSet<int>();
        foreach (var (layer, proj) in _layers.Keys)
        {
            bool e = proj.StartsWith("mlp.experts.", StringComparison.Ordinal);
            if (e) experts.Add(layer);
            if (e || proj is "mlp.shared_expert_gate" || proj.StartsWith("mlp.shared_expert", StringComparison.Ordinal)) moe.Add(layer);
        }
        foreach (var (layer, _) in _packed.Keys) { experts.Add(layer); moe.Add(layer); }
        _moeLayers = moe;
        _expertLayers = experts;
    }

    /// <summary>Whether the adapter targets routed experts of <paramref name="layer"/> (the grouped MoE arms, which cannot take the indexed delta, are bypassed for such a layer only).</summary>
    public bool HasExpertSites(int layer) { if (_expertLayers is null) BuildLayerSets(); return _expertLayers!.Contains(layer); }

    /// <summary>Whether the adapter targets a shared-expert, gate-vector or routed-expert site of <paramref name="layer"/> (NOT the router: its delta rides inside the fused single-token layer).</summary>
    public bool HasMoeSites(int layer) { if (_moeLayers is null) BuildLayerSets(); return _moeLayers!.Contains(layer); }

    /// <summary>Number of per-site (non-packed) entries; each takes one descriptor set per delta stage.</summary>
    public int SiteCount => _layers.Count;

    /// <summary>Routed-expert entries grouped by (layer, projection kind), each list in enumeration order (slot order).</summary>
    private static Dictionary<(int Layer, string Kind), List<(int Expert, LoraLayerWeights W)>> CollectExpertGroups(ILoraAdapter adapter, ExpertSiteNaming naming = ExpertSiteNaming.Mlp, bool skipZeroScale = false)
    {
        var groups = new Dictionary<(int Layer, string Kind), List<(int Expert, LoraLayerWeights W)>>();
        foreach (var (layer, proj, region, w) in adapter.EnumerateWeights() ?? [])
        {
            if (skipZeroScale && !TestStageZeroScale && adapter.ScaleFor(in w) == 0f) continue;   // this site keeps the base kernel (#2207)
            if (naming == ExpertSiteNaming.Olala)
            {
                if (region != LoraRegion.Any || !OlalaLoraSites.TryParseExpertSite(proj, out int oe, out bool oup)) continue;
                string okind = oup ? "up" : "down";
                if (!groups.TryGetValue((layer, okind), out var olist)) groups[(layer, okind)] = olist = new();
                if (olist.Any(e => e.Expert == oe)) throw new ArgumentException($"LoRA layer {layer}: duplicate expert {oe} for '{okind}'.");
                olist.Add((oe, w));
                continue;
            }
            if (region != LoraRegion.Any || !proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) continue;
            var parts = proj.Split('.');   // mlp.experts.{e}.{kind}
            if (parts.Length != 4 || !int.TryParse(parts[2], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int expert)
                || expert.ToString(System.Globalization.CultureInfo.InvariantCulture) != parts[2])
                throw new ArgumentException($"LoRA expert site '{proj}' is not mlp.experts.{{j}}.{{gate,up,down}}_proj (canonical decimal index).");
            if (!groups.TryGetValue((layer, parts[3]), out var list)) groups[(layer, parts[3])] = list = new();
            if (list.Any(e => e.Expert == expert)) throw new ArgumentException($"LoRA layer {layer}: duplicate expert {expert} for '{parts[3]}'.");   // a duplicate would silently overwrite its slot
            list.Add((expert, w));
        }
        return groups;
    }

    private static (int InDim, int OutDim, int NumExperts) GroupShape(int layer, string kind, List<(int Expert, LoraLayerWeights W)> list)
    {
        int inDim = list[0].W.InputDim, outDim = list[0].W.OutputDim;
        if (list.Any(e => e.W.InputDim != inDim || e.W.OutputDim != outDim))
            throw new ArgumentException($"LoRA layer {layer} '{kind}' experts do not share one shape.");
        return (inDim, outDim, list.Max(e => e.Expert) + 1);
    }

    /// <summary>Uploads one (layer, projection) group as one or more packed buffers of at most <see cref="SlotsPerPackedBuffer"/> experts, streamed slot by slot through <paramref name="staging"/>.</summary>
    private static PackedExperts[] PackGroup(VulkanDevice device, VulkanStagingBuffer staging, int layer, string kind, List<(int Expert, LoraLayerWeights W)> list,
        ILoraAdapter adapter, FactorFormat format, ulong maxRange)
    {
        var (inDim, outDim, numExperts) = GroupShape(layer, kind, list);
        // One packed [slot, rank, in] / [slot, out, rank] layout needs one rank per group: the group's maximum site rank (#2172). A slot whose own rank is smaller is
        // zero-padded INSIDE this private device layout (extra B rows and A columns of zero add exactly nothing), so experts of different ranks still pack.
        int rank = list.Max(e => adapter.RankFor(in e.W));
        int perBuffer = SlotsPerPackedBuffer(rank, inDim, outDim, format, maxRange, layer, kind);
        long bPer = (long)rank * inDim, aPer = (long)outDim * rank;
        var made = new List<PackedExperts>();
        try
        {
            for (int first = 0; first < list.Count; first += perBuffer)
            {
                int slots = Math.Min(perBuffer, list.Count - first);
                var slotOf = new int[numExperts];   // numExperts ints: the routing table, not factor data
                Array.Fill(slotOf, -1);
                VulkanDevice.Buffer? b = null, a = null, s = null;
                try
                {
                    b = device.AllocateDeviceLocal(FactorBytes(slots * bPer, format));
                    a = device.AllocateDeviceLocal(FactorBytes(slots * aPer, format));
                    for (int slot = 0; slot < slots; slot++)
                    {
                        var (expert, w) = list[first + slot];
                        slotOf[expert] = slot;
                        int siteRank = adapter.RankFor(in w);
                        float siteScale = TestDropScale ? 1f : adapter.ScaleFor(in w);
                        StreamFactor(staging, b, slot * bPer, w.BHandle, w.WeightDType, siteRank, inDim, siteScale, format, dstRows: rank, zero: siteScale == 0f);                      // rows beyond siteRank stay zero
                        StreamFactor(staging, a, slot * aPer, w.AHandle, w.ResolvedAWeightDType, outDim, siteRank, 1.0f, format, dstRowElems: rank, zero: siteScale == 0f);            // columns beyond siteRank stay zero
                    }
                    s = device.AllocateDeviceLocal(slotOf.Length * (long)sizeof(int));
                    staging.UploadFloats(System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(slotOf.AsSpan()), s);   // raw 32-bit copy of the int table
                }
                catch { b?.Dispose(); a?.Dispose(); s?.Dispose(); throw; }
                made.Add(new PackedExperts(b, a, s, inDim, outDim, rank, numExperts, slots, slotOf));
            }
        }
        catch
        {
            foreach (var pe in made) pe.Dispose();
            throw;
        }
        return made.ToArray();
    }

    /// <summary>
    /// Streams one factor (<paramref name="rows"/> x <paramref name="rowElems"/>, host <paramref name="dtype"/>) into <paramref name="dst"/> at element <paramref name="dstElemOffset"/> in
    /// <paramref name="format"/>, row by row: each row is dequantised (and scaled) into a row-sized scratch and narrowed straight into the mapped staging memory. Bounded host memory
    /// (one row of floats plus the staging slots) whatever the rank.
    /// </summary>
    private static unsafe void StreamFactor(VulkanStagingBuffer staging, VulkanDevice.Buffer dst, long dstElemOffset, nint src, LoraWeightDType dtype, int rows, int rowElems,
        float scale, FactorFormat format, int dstRows = -1, int dstRowElems = -1, bool zero = false)
    {
        if (dstRows < 0) dstRows = rows;
        if (dstRowElems < 0) dstRowElems = rowElems;
        int eb = format == FactorFormat.F32 ? sizeof(float) : sizeof(ushort);
        long srcRowBytes = dtype switch
        {
            LoraWeightDType.F32 => (long)rowElems * sizeof(float),
            LoraWeightDType.F16 or LoraWeightDType.BF16 => (long)rowElems * sizeof(ushort),
            LoraWeightDType.Q8_0 => (long)(rowElems / 32) * LoraAdapter.Q8_0BlockBytes,
            _ => throw new NotSupportedException($"LoRA weight dtype {dtype} is not supported by VulkanLoraAdapter upload."),
        };
        float[] row = ArrayPool<float>.Shared.Rent(dstRowElems);
        try
        {
            // dstRows x dstRowElems are written; source rows / columns beyond the source extent are zero (per-site rank padding, #2172).
            staging.UploadRows(dstRows, (long)dstRowElems * eb, dst, dstElemOffset * eb, (chunk, firstRow, count) =>
            {
                for (int i = 0; i < count; i++)
                {
                    var r = row.AsSpan(0, dstRowElems);
                    long g = firstRow + i;
                    if (g >= rows || zero) r.Clear();   // a site at scale 0 stages zeros and never reads its source: 0 * NaN would leak a non-finite factor into the output (#2422)
                    else
                    {
                        DequantAndScale((void*)(src + (nint)(g * srcRowBytes)), dtype, rowElems, 1, scale, r[..rowElems]);
                        r[rowElems..].Clear();
                    }
                    NarrowInto(r, format, (byte*)chunk + (long)i * dstRowElems * eb);
                }
            });
        }
        finally { ArrayPool<float>.Shared.Return(row); }
    }

    /// <summary>Test seam: the bytes <see cref="NarrowInto"/> stages for <paramref name="src"/> in the 16-bit format <paramref name="f"/>, padded to whole 32-bit words (#2159: host bytes vs the held emulator).</summary>
    internal static unsafe byte[] Narrow(ReadOnlySpan<float> src, FactorFormat f)
    {
        if (f == FactorFormat.F32) throw new ArgumentException("Narrow is for the 16-bit formats.", nameof(f));
        var bytes = new byte[((src.Length + 1) / 2) * 4];
        fixed (byte* p = bytes) NarrowInto(src, f, p);
        return bytes;
    }

    /// <summary>Writes <paramref name="src"/> in <paramref name="f"/> (F32 copy, F16 with a range check, BF16 round-to-nearest-even) at <paramref name="dst"/>.</summary>
    private static unsafe void NarrowInto(ReadOnlySpan<float> src, FactorFormat f, byte* dst)
    {
        if (f == FactorFormat.F32) { src.CopyTo(new Span<float>(dst, src.Length)); return; }
        var d = new Span<ushort>(dst, src.Length);
        for (int i = 0; i < src.Length; i++)
        {
            if (f == FactorFormat.F16)
            {
                float v = src[i];
                if (Math.Abs(v) > 65504f) throw new ArgumentException($"LoRA factor value {v} does not fit F16; use bf16 or f32 (DOTLLM_VK_LORA_FACTORS).");
                d[i] = BitConverter.HalfToUInt16Bits((Half)v);
            }
            else
            {
                uint u = BitConverter.SingleToUInt32Bits(src[i]);
                u += 0x7FFFu + ((u >> 16) & 1u);   // round to nearest even
                d[i] = (ushort)(u >> 16);
            }
        }
    }

    private static LayerBuffers UploadOne(VulkanDevice device, VulkanStagingBuffer staging, LoraLayerWeights w, int rank, float scale, FactorFormat format)
    {
        // B [rank, in] with alpha / rank folded in (host dequant of F16 / BF16 / Q8_0 sources, once per adapter); A [out, rank] verbatim (Q8_0 is invalid for A: its contracted axis is the rank).
        var bBuf = device.AllocateDeviceLocal(FactorBytes((long)rank * w.InputDim, format));
        VulkanDevice.Buffer? aBuf = null;
        try
        {
            StreamFactor(staging, bBuf, 0, w.BHandle, w.WeightDType, rank, w.InputDim, scale, format, zero: scale == 0f);
            aBuf = device.AllocateDeviceLocal(FactorBytes((long)w.OutputDim * rank, format));
            StreamFactor(staging, aBuf, 0, w.AHandle, w.ResolvedAWeightDType, w.OutputDim, rank, 1.0f, format, zero: scale == 0f);
        }
        catch
        {
            bBuf.Dispose();
            aBuf?.Dispose();
            throw;
        }
        return new LayerBuffers(bBuf, aBuf, w.InputDim, w.OutputDim, rank);
    }

    /// <summary>
    /// Splits a fused shared-expert site (<c>mlp.shared_experts.{gate,up,down}_proj</c>, HF's one MLP of width n * sharedIntermediate) into <paramref name="n"/> per-expert entries named
    /// <c>"{proj}#{k}"</c>: expert k owns output rows [k*sI, (k+1)*sI) of gate / up (A rows) and input columns [k*sI, (k+1)*sI) of down (B columns). <c>alpha / rank</c> is folded into B.
    /// Streamed through <paramref name="staging"/> like every other factor (no whole-factor managed array): the shared half of the pair (B of gate / up, A of down) is uploaded once per expert.
    /// </summary>
    private static List<(string Name, LayerBuffers Buffers)> UploadSharedSplit(VulkanDevice device, VulkanStagingBuffer staging, LoraLayerWeights w, string proj, int rank, float scale, FactorFormat format, int n)
    {
        bool down = proj.EndsWith("down_proj", StringComparison.Ordinal);
        int fused = down ? w.InputDim : w.OutputDim;
        if (fused % n != 0) throw new ArgumentException($"LoRA site '{proj}': fused width {fused} is not a multiple of the {n} shared experts.");
        int sI = fused / n;
        int inDim = down ? sI : w.InputDim, outDim = down ? w.OutputDim : sI;
        var parts = new List<(string, LayerBuffers)>(n);
        try
        {
            for (int k = 0; k < n; k++)
            {
                VulkanDevice.Buffer bBuf = device.AllocateDeviceLocal(FactorBytes((long)rank * inDim, format));
                VulkanDevice.Buffer? aBuf = null;
                try
                {
                    // B [rank, inDim], scale folded in: all of it for gate / up, the k-th column slice for down.
                    StreamFactorSlice(staging, bBuf, w.BHandle, w.WeightDType, rank, w.InputDim, 0, down ? k * sI : 0, inDim, scale, format);
                    // A [outDim, rank] verbatim: the k-th row slice for gate / up, all of it for down.
                    aBuf = device.AllocateDeviceLocal(FactorBytes((long)outDim * rank, format));
                    StreamFactorSlice(staging, aBuf, w.AHandle, w.ResolvedAWeightDType, w.OutputDim, rank, down ? 0 : k * sI, 0, rank, 1.0f, format, outDim);
                }
                catch { bBuf.Dispose(); aBuf?.Dispose(); throw; }
                parts.Add(($"{proj}#{k}", new LayerBuffers(bBuf, aBuf, inDim, outDim, rank)));
            }
            staging.WaitAll();
        }
        catch { foreach (var (_, p) in parts) { p.B.Dispose(); p.A.Dispose(); } throw; }
        return parts;
    }

    /// <summary>
    /// <see cref="StreamFactor"/> for a rectangular slice of the source: <paramref name="dstRows"/> rows starting at source row <paramref name="rowStart"/> (default: all
    /// <paramref name="srcRows"/>), columns [<paramref name="colStart"/>, <paramref name="colStart"/> + <paramref name="colCount"/>) of each <paramref name="srcRowElems"/>-wide source row.
    /// A whole source row is dequantised into a row-sized scratch (Q8_0 blocks need it) and the slice narrowed straight into the mapped staging memory.
    /// </summary>
    private static unsafe void StreamFactorSlice(VulkanStagingBuffer staging, VulkanDevice.Buffer dst, nint src, LoraWeightDType dtype, int srcRows, int srcRowElems, int rowStart, int colStart, int colCount,
        float scale, FactorFormat format, int dstRows = -1)
    {
        if (dstRows < 0) dstRows = srcRows;
        if (rowStart < 0 || rowStart + dstRows > srcRows || colStart < 0 || colStart + colCount > srcRowElems)
            throw new ArgumentOutOfRangeException(nameof(rowStart), $"LoRA factor slice rows [{rowStart}, {rowStart + dstRows}) x cols [{colStart}, {colStart + colCount}) is outside the {srcRows} x {srcRowElems} source.");
        int eb = format == FactorFormat.F32 ? sizeof(float) : sizeof(ushort);
        long srcRowBytes = dtype switch
        {
            LoraWeightDType.F32 => (long)srcRowElems * sizeof(float),
            LoraWeightDType.F16 or LoraWeightDType.BF16 => (long)srcRowElems * sizeof(ushort),
            LoraWeightDType.Q8_0 => (long)(srcRowElems / 32) * LoraAdapter.Q8_0BlockBytes,
            _ => throw new NotSupportedException($"LoRA weight dtype {dtype} is not supported by VulkanLoraAdapter upload."),
        };
        float[] row = ArrayPool<float>.Shared.Rent(srcRowElems);
        try
        {
            staging.UploadRows(dstRows, (long)colCount * eb, dst, 0, (chunk, firstRow, count) =>
            {
                for (int i = 0; i < count; i++)
                {
                    long g = rowStart + firstRow + i;
                    DequantAndScale((void*)(src + (nint)(g * srcRowBytes)), dtype, srcRowElems, 1, scale, row.AsSpan(0, srcRowElems));
                    NarrowInto(row.AsSpan(colStart, colCount), format, (byte*)chunk + (long)i * colCount * eb);
                }
            });
        }
        finally { ArrayPool<float>.Shared.Return(row); }
    }

    /// <summary>
    /// Host-side dequant of a LoRA factor buffer into F32, multiplying every
    /// element by <paramref name="scale"/>. F32 is a straight copy + scale;
    /// F16 / BF16 use the standard <see cref="TensorPrimitives"/> / scalar
    /// paths; Q8_0 routes through <see cref="LoraDelta.DequantizeRowToF32"/>
    /// row-by-row (Q8_0 is row-blocked so a contiguous range of rows is a
    /// contiguous range of bytes).
    /// </summary>
    /// <remarks>
    /// Adapter upload is one-shot per adapter (cached in
    /// <see cref="VulkanLoraAdapterCache"/>) so we deliberately don't
    /// SIMD-tune this path — clarity wins over throughput. The Q8_0 case is
    /// the only one that exists post-Phase-4d.5 / Gap 1; F16 / BF16 / F32
    /// paths existed pre-Phase-4d.5 but were silently routed through a
    /// "read as F32" path that would have produced junk values for any
    /// non-F32 adapter. This method makes those paths correct as well.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static unsafe void DequantAndScale(
        void* src, LoraWeightDType dtype, int elementsPerRow, int rows, float scale, Span<float> dst)
    {
        long count = (long)rows * elementsPerRow;
        if (dst.Length < count)
            throw new ArgumentException(
                $"Dequant destination span too small: {dst.Length} < {count}.", nameof(dst));

        switch (dtype)
        {
            case LoraWeightDType.F32:
                {
                    var srcSpan = new ReadOnlySpan<float>(src, (int)count);
                    if (scale == 1.0f)
                    {
                        srcSpan.CopyTo(dst);
                    }
                    else
                    {
                        TensorPrimitives.Multiply(srcSpan, scale, dst);
                    }
                    break;
                }
            case LoraWeightDType.F16:
                {
                    var srcSpan = new ReadOnlySpan<Half>(src, (int)count);
                    TensorPrimitives.ConvertToSingle(srcSpan, dst);
                    if (scale != 1.0f)
                    {
                        TensorPrimitives.Multiply((ReadOnlySpan<float>)dst, scale, dst);
                    }
                    break;
                }
            case LoraWeightDType.BF16:
                {
                    byte* p = (byte*)src;
                    for (long i = 0; i < count; i++)
                    {
                        ushort raw = BinaryPrimitives.ReadUInt16LittleEndian(
                            new ReadOnlySpan<byte>(p + i * 2, 2));
                        uint asF32 = (uint)raw << 16;
                        dst[(int)i] = BitConverter.UInt32BitsToSingle(asF32) * scale;
                    }
                    break;
                }
            case LoraWeightDType.Q8_0:
                {
                    if (elementsPerRow % 32 != 0)
                        throw new ArgumentException(
                            $"Q8_0 LoRA factor requires elementsPerRow multiple of 32, got {elementsPerRow}.",
                            nameof(elementsPerRow));
                    byte* srcQ8 = (byte*)src;
                    int rowBytes = (elementsPerRow / 32) * LoraAdapter.Q8_0BlockBytes;
                    fixed (float* dstPtr = dst)
                    {
                        for (int r = 0; r < rows; r++)
                        {
                            LoraDelta.DequantizeRowToF32(
                                srcQ8 + (long)r * rowBytes,
                                dstPtr + (long)r * elementsPerRow,
                                elementsPerRow);
                        }
                    }
                    // Fold scale once over the dequantised rows.
                    if (scale != 1.0f)
                    {
                        TensorPrimitives.Multiply((ReadOnlySpan<float>)dst[..(int)count], scale, dst[..(int)count]);
                    }
                    break;
                }
            default:
                throw new NotSupportedException(
                    $"LoRA weight dtype {dtype} is not supported by VulkanLoraAdapter upload.");
        }
    }

    /// <summary>
    /// True when the adapter staged factors for (<paramref name="layerIndex"/>, <paramref name="projName"/>), WITHOUT counting a read (#2219): for path selection only (a
    /// fused path that cannot take a delta). The apply itself must go through <see cref="Get"/>, which the read-tracking test counts, so a probe can never stand in for an apply.
    /// </summary>
    public bool Has(int layerIndex, string projName) => _layers.ContainsKey((layerIndex, projName));

    /// <summary>
    /// Looks up the device buffers for <paramref name="layerIndex"/> /
    /// <paramref name="projName"/>. Returns <c>null</c> when the adapter
    /// does not target that site (no LoRA delta to apply).
    /// </summary>
    public LayerBuffers? Get(int layerIndex, string projName)
    {
        if (_reads is not null) CountRead((layerIndex, projName));
        return _layers.TryGetValue((layerIndex, projName), out var lb) ? lb : null;
    }

    /// <summary>Largest per-site rank over every uploaded layer entry (model sites excluded: they size their own scratch), 0 when there is none.</summary>
    public int MaxLayerSiteRank { get { int m = 0; foreach (var (key, lb) in _layers) if (key.Layer != LoraAdapter.ModelLayerIndex && lb.Rank > m) m = lb.Rank; return m; } }

    /// <summary>Largest per-site rank over the embed_tokens / lm_head entries (#2333), 0 when there is none.</summary>
    public int MaxModelSiteRank { get { int m = 0; foreach (var (key, lb) in _layers) if (key.Layer == LoraAdapter.ModelLayerIndex && lb.Rank > m) m = lb.Rank; return m; } }

    /// <summary>Largest output dim over every uploaded entry except <paramref name="projName"/> (0 when there is none).</summary>
    public int MaxOutputDimExcept(string projName)
    {
        int m = 0;
        foreach (var (key, lb) in _layers) if (key.Proj != projName && key.Layer != LoraAdapter.ModelLayerIndex && lb.OutputDim > m) m = lb.OutputDim;   // model sites excluded (#2333)
        return m;
    }

    /// <summary>True when any layer carries an uploaded entry for <paramref name="projName"/>.</summary>
    public bool Has(string projName)
    {
        foreach (var key in _layers.Keys) if (key.Proj == projName) return true;
        return false;
    }

    /// <summary>Iterates every uploaded entry — diagnostics-only.</summary>
    public IReadOnlyDictionary<(int Layer, string Proj), LayerBuffers> Layers => _layers;

    /// <inheritdoc/>
    /// <summary>DoRA (#2375): the F16 per-output <c>g</c> of each layer site that carries a magnitude, uploaded by the owning host once per staged adapter (a layer site cannot take its g from the factors alone: it is a norm of the base weight).</summary>
    internal Dictionary<(int Layer, string Proj), VulkanDevice.Buffer> DoraG { get; } = new();

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_reads is not null) _stagedAtDispose = StagedKeys.ToList();   // #2219 test seam: keep what was staged for the post-forward check
        foreach (var lb in _layers.Values)
        {
            lb.B?.Dispose();   // null only in the device-free read-tracking test double
            lb.A?.Dispose();
        }
        _layers.Clear();
        foreach (var chunks in _packed.Values) foreach (var pe in chunks) pe.Dispose();
        _packed.Clear();
        foreach (var gb in DoraG.Values) gb.Dispose();
        DoraG.Clear();
    }
}

/// <summary>
/// Per-model device-side LoRA cache. Maps an <see cref="ILoraAdapter"/> to
/// its uploaded <see cref="VulkanLoraAdapter"/>, so the same forward-time
/// adapter is uploaded once and reused on every subsequent call.
/// </summary>
/// <remarks>
/// Caching is by reference identity on <see cref="ILoraAdapter"/> — same
/// instance, same upload. An adapter the registry releases is dropped by the
/// owning model at its next forward (<see cref="Remove"/>, #2143); a disposed
/// adapter that is passed again throws (its factors are gone).
/// </remarks>
internal sealed class VulkanLoraAdapterCache : IDisposable
{
    private readonly VulkanDevice _device;
    // Keyed on plain values only (#2219): the contract with its Host (a message label) blanked by KeyOf, so the legacy packExperts overloads and a host's own contract resolve
    // to ONE upload of an adapter, and any future contract field that changes what is staged is part of the key automatically. Every key in _entries is a KeyOf key
    // (GetOrAdd, Contains); Touch / EvictOne reuse keys read back from the dictionary.
    private readonly ConcurrentDictionary<(ILoraAdapter, VulkanLoraAdapter.FactorFormat, VulkanLoraAdapter.SiteContract), (VulkanLoraAdapter Upload, long LastUse)> _entries = new();

    /// <summary>The staging-relevant part of a contract: everything but the host label (#2219).</summary>
    internal static VulkanLoraAdapter.SiteContract KeyOf(VulkanLoraAdapter.SiteContract contract) => contract with { Host = "" };
    private readonly object _uploadLock = new();
    private long _clock;
    private bool _disposed;

    public VulkanLoraAdapterCache(VulkanDevice device)
    {
        ArgumentNullException.ThrowIfNull(device);
        _device = device;
    }

    /// <summary>
    /// Bumped whenever an upload is added or evicted (#2131 review). A host compares it, not <see cref="Count"/>, to decide whether its kernels' descriptor caches may hold a
    /// set naming a freed buffer: an eviction followed by an upload leaves the count unchanged.
    /// </summary>
    public long Epoch { get; private set; }

    /// <summary>Uploads evicted to make room (test seam).</summary>
    internal int Evictions { get; private set; }

    /// <summary>Resolves an upload for <paramref name="adapter"/>, uploading on first use.</summary>
    public VulkanLoraAdapter GetOrAdd(ILoraAdapter adapter) => GetOrAdd(adapter, VulkanLoraAdapter.FactorFormat.F32);

    /// <summary>Whether <paramref name="adapter"/> is already uploaded in <paramref name="format"/> under <paramref name="contract"/> (a batch admits only the uploads it still needs).</summary>
    public bool Contains(ILoraAdapter adapter, VulkanLoraAdapter.FactorFormat format, VulkanLoraAdapter.SiteContract contract) => _entries.ContainsKey((adapter, format, KeyOf(contract)));

    /// <summary>Device bytes of the cached uploads whose adapter is not in <paramref name="keep"/>: what eviction could free for them.</summary>
    public long EvictableBytes(IReadOnlySet<ILoraAdapter> keep)
    {
        long b = 0;
        foreach (var (k, v) in _entries) if (!keep.Contains(k.Item1)) b += v.Upload.DeviceBytes;
        return b;
    }

    /// <summary>Resolves an upload of <paramref name="adapter"/> in <paramref name="format"/> under the default contract (<paramref name="packExperts"/>), uploading on first use.</summary>
    public VulkanLoraAdapter GetOrAdd(ILoraAdapter adapter, VulkanLoraAdapter.FactorFormat format, bool packExperts = false, IReadOnlySet<ILoraAdapter>? keep = null)
        => GetOrAdd(adapter, format, new VulkanLoraAdapter.SiteContract(nameof(VulkanLoraAdapterCache), packExperts), keep);

    /// <summary>
    /// Resolves an upload of <paramref name="adapter"/> in <paramref name="format"/> under the host's site <paramref name="contract"/> (#2215), uploading on first use. When the new
    /// upload does not fit in free device memory, the least recently used uploads are evicted (freed) first, never one of <paramref name="keep"/> (the adapters of the batch being
    /// run); only when nothing evictable is left does the upload's admission refuse it. Safe because a host calls this at its forward entry, between forwards: every host's forward
    /// waits for its submission before returning (the logits are downloaded), so no command buffer in flight names an evicted buffer, and the host drops its descriptor caches when
    /// <see cref="Epoch"/> moves. Leases of a released adapter (#2175) are the complementary path: they free an upload when its adapter is released; this frees one only under memory pressure.
    /// </summary>
    public VulkanLoraAdapter GetOrAdd(ILoraAdapter adapter, VulkanLoraAdapter.FactorFormat format, VulkanLoraAdapter.SiteContract contract, IReadOnlySet<ILoraAdapter>? keep = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(contract);
        var key = (adapter, format, KeyOf(contract));
        if (_entries.TryGetValue(key, out var existing)) { Touch(key, existing.Upload); return existing.Upload; }

        // Serialise uploads — the upload path uses a transient ArrayPool
        // scratch + per-buffer Allocate that we'd rather not race on.
        lock (_uploadLock)
        {
            if (_entries.TryGetValue(key, out existing)) { Touch(key, existing.Upload); return existing.Upload; }
            long need = VulkanLoraAdapter.PlannedDeviceBytes(adapter, format, contract, VulkanLoraAdapter.PackedRange(_device));
            while (!VulkanLoraAdmission.Fits(_device, need) && EvictOne(adapter, keep)) { }
            var fresh = VulkanLoraAdapter.UploadAs(_device, adapter, format, contract);   // admits again (and refuses with the standard message when nothing more could be freed)
            VulkanLoraAdapter.OnUploadedForTest?.Invoke(fresh);   // #2219 test seam (null in production)
            if (!_entries.TryAdd(key, (fresh, Interlocked.Increment(ref _clock))))
            {
                fresh.Dispose();
                return _entries[key].Upload;
            }
            Epoch++;
            return fresh;
        }
    }

    /// <summary>
    /// Disposes and drops every upload whose adapter is <paramref name="root"/> or a view of it (<see cref="LoraAdapterIdentity.Root"/>: a pipeline stage's
    /// <see cref="LayerWindowLoraAdapter"/>, a <see cref="ScaledLoraAdapter"/>), in every format / packing (#2143). A by-reference removal would miss the views, so a split
    /// model would keep every released adapter's uploads until it is unloaded. Call on the owning model's forward thread, then invalidate its descriptor caches.
    /// </summary>
    /// <param name="root">The released adapter.</param>
    /// <returns>The number of uploads dropped.</returns>
    public int RemoveRoot(ILoraAdapter root)
    {
        int removed = 0;
        lock (_uploadLock)
        {
            foreach (var key in _entries.Keys.Where(k => ReferenceEquals(LoraAdapterIdentity.Root(k.Item1), root)).ToArray())
                if (_entries.TryRemove(key, out var upload)) { upload.Upload.Dispose(); removed++; }
        }
        if (removed > 0) Epoch++;   // cached descriptor sets may name the freed buffers
        return removed;
    }

    private void Touch((ILoraAdapter, VulkanLoraAdapter.FactorFormat, VulkanLoraAdapter.SiteContract) key, VulkanLoraAdapter upload)
        => _entries[key] = (upload, Interlocked.Increment(ref _clock));

    /// <summary>Frees the least recently used upload that is neither <paramref name="incoming"/> nor in <paramref name="keep"/>; false when there is none.</summary>
    private bool EvictOne(ILoraAdapter incoming, IReadOnlySet<ILoraAdapter>? keep)
    {
        (ILoraAdapter, VulkanLoraAdapter.FactorFormat, VulkanLoraAdapter.SiteContract)? victim = null;
        long oldest = long.MaxValue;
        foreach (var (k, v) in _entries)
        {
            if (ReferenceEquals(k.Item1, incoming) || (keep?.Contains(k.Item1) ?? false)) continue;
            if (v.LastUse < oldest) { oldest = v.LastUse; victim = k; }
        }
        if (victim is not { } key || !_entries.TryRemove(key, out var removed)) return false;
        removed.Upload.Dispose();
        Evictions++;
        Epoch++;
        return true;
    }

    /// <summary>Number of cached entries — diagnostics-only.</summary>
    public int Count => _entries.Count;

    /// <summary>
    /// Disposes and drops every upload of <paramref name="adapter"/> (each format / packing), #2143: called by the owning model, on its own thread at the
    /// start of a forward, for an adapter the registry released. Nothing in flight can bind them then (the adapter's last request ended, and its forwards
    /// waited for their submissions). The caller must invalidate the descriptor caches that may hold these buffers' handles (a freed handle can be recycled).
    /// </summary>
    /// <returns>The number of uploads dropped.</returns>
    public int Remove(ILoraAdapter adapter) => RemoveRoot(DotLLM.Core.Lora.LoraAdapterLifetime.Unwrap(adapter));

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var v in _entries.Values) v.Upload.Dispose();
        _entries.Clear();
    }
}
