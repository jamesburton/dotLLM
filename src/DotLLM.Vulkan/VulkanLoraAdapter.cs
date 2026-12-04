using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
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

    /// <summary>Storage format of this adapter's device factors.</summary>
    public FactorFormat Format { get; private set; }

    /// <summary>Total device bytes of all factor buffers.</summary>
    public long DeviceBytes { get; private set; }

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
    public sealed record SiteContract(string Host, bool PackExperts = false);

    /// <summary>The disposition of one adapter entry under <paramref name="contract"/> (pure: what <see cref="UploadAs(VulkanDevice, ILoraAdapter, FactorFormat, SiteContract)"/> does with it).</summary>
    /// <exception cref="LoraNotSupportedException">A region-scoped entry (no Vulkan host applies one).</exception>
    public static SiteDisposition DispositionOf(string proj, LoraRegion region, SiteContract contract)
    {
        ArgumentNullException.ThrowIfNull(contract);
        if (region != LoraRegion.Any)
            throw new LoraNotSupportedException($"LoRA site '{proj}' is region-scoped ({region}); {contract.Host} on Vulkan has no region-scoped apply path, so the adapter is refused rather than the entry dropped.");
        if (contract.PackExperts && proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) return SiteDisposition.PackedExperts;
        return SiteDisposition.Upload;
    }

    /// <summary>Uploads with an explicit factor storage format (contract: <paramref name="packExperts"/>).</summary>
    public static VulkanLoraAdapter UploadAs(VulkanDevice device, ILoraAdapter adapter, FactorFormat format, bool packExperts = false)
        => UploadAs(device, adapter, format, new SiteContract(nameof(VulkanLoraAdapter), packExperts));

    /// <summary>Uploads with an explicit factor storage format under the calling host's <paramref name="contract"/> (#2215).</summary>
    public static unsafe VulkanLoraAdapter UploadAs(VulkanDevice device, ILoraAdapter adapter, FactorFormat format, SiteContract contract)
    {
        ArgumentNullException.ThrowIfNull(contract);
        bool packExperts = contract.PackExperts;
        ArgumentNullException.ThrowIfNull(adapter);
        DotLLM.Core.Lora.LoraDora.RequireNone(adapter, nameof(VulkanLoraAdapter));   // #2171: the lora_delta_*_w16 kernels have no per-output scale yet
        ArgumentNullException.ThrowIfNull(device);
        if (adapter.Rank <= 0)
            throw new ArgumentException("LoRA adapter rank must be positive.", nameof(adapter));

        int rank = adapter.Rank;
        float scale = adapter.Alpha / adapter.Rank;

        var layers = new Dictionary<(int, string), LayerBuffers>();
        var packed = new Dictionary<(int, string), PackedExperts>();
        int maxOutputDim = 0;

        try
        {
            // Probe the adapter for every (layer, proj) entry.
            // ILoraAdapter does not expose its dictionary directly, so we
            // walk the canonical projection names per layer up to a
            // generous cap. For the concrete LoraAdapter the cost is one
            // dictionary probe per (layer, name) — cheap. We stop scanning
            // when we've gone two layers past the last populated layer
            // (covers TinyLlama where only the last few layers are
            // adapted, plus typical full-coverage adapters).
            string[] canonicalNames = ["q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj"];

            // Any adapter that can list its sites (the concrete LoraAdapter, a ScaledLoraAdapter view, ...) is walked exactly, no scan cap, no name list: a name scan would silently
            // drop every site it does not know (the Qwen3.5 GDN projections, MLA, per-expert) - #2097 review N1.
            if (adapter.EnumerateWeights() is { } entries)
            {
                foreach (var (layer, proj, region, w) in entries)
                {
                    // #2215: no name allow-list (it silently dropped every admitted site it did not know: Mamba-3 in_proj on #2182). Each entry is staged, packed or declared.
                    if (DispositionOf(proj, region, contract) != SiteDisposition.Upload) continue;   // packed below, or applied elsewhere by the host's own declaration

                    var lb = UploadOne(device, w, rank, scale, format);
                    layers[(layer, proj)] = lb;
                    if (lb.OutputDim > maxOutputDim) maxOutputDim = lb.OutputDim;
                }
            }
            else
            {
                int consecutiveEmpty = 0;
                bool everPopulated = false;
                for (int layer = 0; layer < 4096; layer++)
                {
                    bool any = false;
                    foreach (var name in canonicalNames)
                    {
                        var w = adapter.GetLayerWeights(layer, name);
                        if (w is null) continue;

                        var lb = UploadOne(device, w.Value, rank, scale, format);
                        layers[(layer, name)] = lb;
                        if (lb.OutputDim > maxOutputDim) maxOutputDim = lb.OutputDim;
                        any = true;
                    }
                    if (any) { consecutiveEmpty = 0; everPopulated = true; }
                    else if (everPopulated)
                    {
                        consecutiveEmpty++;
                        if (consecutiveEmpty >= 2) break;
                    }
                }
            }
        }
        catch
        {
            foreach (var lb in layers.Values)
            {
                lb.B.Dispose();
                lb.A.Dispose();
            }
            throw;
        }

        if (packExperts)
        {
            try { PackExperts(device, adapter, rank, scale, format, packed); }
            catch
            {
                foreach (var lb in layers.Values) { lb.B.Dispose(); lb.A.Dispose(); }
                foreach (var pe in packed.Values) pe.Dispose();
                throw;
            }
        }

        var made = new VulkanLoraAdapter(adapter, rank, scale, maxOutputDim, layers) { Format = format, _packed = packed };
        foreach (var lb in layers.Values) made.DeviceBytes += lb.B.Size + lb.A.Size;
        foreach (var pe in packed.Values) made.DeviceBytes += pe.B.Size + pe.A.Size + pe.SlotOf.Size;
        return made;
    }

    /// <summary>
    /// One device-resident factor pair per (layer, projection kind) holding every adapted expert's factors back to back (<c>B</c> [slot, rank, in], <c>A</c> [slot, out, rank], <c>alpha / rank</c> folded into <c>B</c>) plus
    /// <c>slotOf[expert]</c> (-1 = not adapted). One descriptor set and one dispatch per (layer, projection) however many experts the adapter targets; the packed size is the adapted experts only.
    /// </summary>
    public readonly record struct PackedExperts(VulkanDevice.Buffer B, VulkanDevice.Buffer A, VulkanDevice.Buffer SlotOf, int InputDim, int OutputDim, int Rank, int NumExperts, int Slots) : IDisposable
    {
        /// <inheritdoc/>
        public void Dispose() { B?.Dispose(); A?.Dispose(); SlotOf?.Dispose(); }   // null only in the device-free read-tracking test double
    }

    private Dictionary<(int Layer, string Kind), PackedExperts> _packed = new();

    /// <summary>Packed expert factors of <paramref name="layer"/>'s <paramref name="kind"/> (<c>gate_proj</c> / <c>up_proj</c> / <c>down_proj</c>), or null when the adapter targets none (needs <c>packExperts</c>).</summary>
    public PackedExperts? GetExperts(int layer, string kind)
    {
        if (_reads is not null) CountRead((layer, PackedKeyPrefix + kind));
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
        foreach (var k in packedKinds) made._packed[k] = default;
        return made;
    }

    /// <summary>Staged keys no lookup has read since <see cref="TrackReads"/>: an admitted, uploaded site the forward never applied (#2219). Requires <see cref="TrackReads"/>.</summary>
    internal List<(int Layer, string Proj)> UnreadKeys()
        => _reads is null ? throw new InvalidOperationException("TrackReads was not called.") : StagedKeys.Where(k => !_reads.ContainsKey(k)).OrderBy(k => k.Layer).ThenBy(k => k.Proj, StringComparer.Ordinal).ToList();

    /// <summary>Lookups per key since <see cref="TrackReads"/> (test reporting).</summary>
    internal IReadOnlyDictionary<(int Layer, string Proj), int> Reads => _reads ?? new Dictionary<(int, string), int>();

    /// <summary>Number of packed (layer, projection) expert groups (descriptor-set accounting, one per group).</summary>
    public int PackedGroupCount => _packed.Count;

    /// <summary>Number of per-site (non-packed) entries; each takes one descriptor set per delta stage.</summary>
    public int SiteCount => _layers.Count;

    private static unsafe void PackExperts(VulkanDevice device, ILoraAdapter adapter, int rank, float scale, FactorFormat format, Dictionary<(int, string), PackedExperts> packed)
    {
        var groups = new Dictionary<(int Layer, string Kind), List<(int Expert, LoraLayerWeights W)>>();
        foreach (var (layer, proj, region, w) in adapter.EnumerateWeights() ?? [])
        {
            if (region != LoraRegion.Any || !proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) continue;
            var parts = proj.Split('.');   // mlp.experts.{e}.{kind}
            if (parts.Length != 4 || !int.TryParse(parts[2], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int expert)
                || expert.ToString(System.Globalization.CultureInfo.InvariantCulture) != parts[2])
                throw new ArgumentException($"LoRA expert site '{proj}' is not mlp.experts.{{j}}.{{gate,up,down}}_proj (canonical decimal index).");
            if (!groups.TryGetValue((layer, parts[3]), out var list)) groups[(layer, parts[3])] = list = new();
            if (list.Any(e => e.Expert == expert)) throw new ArgumentException($"LoRA layer {layer}: duplicate expert {expert} for '{parts[3]}'.");   // a duplicate would silently overwrite its slot
            list.Add((expert, w));
        }
        foreach (var ((layer, kind), list) in groups)
        {
            int inDim = list[0].W.InputDim, outDim = list[0].W.OutputDim, numExperts = list.Max(e => e.Expert) + 1;
            if (list.Any(e => e.W.InputDim != inDim || e.W.OutputDim != outDim))
                throw new ArgumentException($"LoRA layer {layer} '{kind}' experts do not share one shape.");
            long bPer = (long)rank * inDim, aPer = (long)outDim * rank;
            var pool = ArrayPool<float>.Shared;
            float[] bAll = pool.Rent(checked((int)(bPer * list.Count)));
            float[] aAll = pool.Rent(checked((int)(aPer * list.Count)));
            var slotOf = new int[numExperts];
            Array.Fill(slotOf, -1);
            for (int slot = 0; slot < list.Count; slot++)
            {
                var (expert, w) = list[slot];
                slotOf[expert] = slot;
                DequantAndScale((void*)w.BHandle, w.WeightDType, inDim, rank, scale, bAll.AsSpan((int)(slot * bPer), (int)bPer));
                var aSpan = aAll.AsSpan((int)(slot * aPer), (int)aPer);
                if (w.ResolvedAWeightDType == LoraWeightDType.F32) new ReadOnlySpan<float>((void*)w.AHandle, (int)aPer).CopyTo(aSpan);
                else DequantAndScale((void*)w.AHandle, w.ResolvedAWeightDType, rank, outDim, 1.0f, aSpan);
            }
            VulkanDevice.Buffer? b = null, a = null, s = null;
            int bLen = (int)(bPer * list.Count), aLen = (int)(aPer * list.Count);
            try
            {
                if (format == FactorFormat.F32)
                {
                    b = device.AllocateDeviceLocal(bLen * (long)sizeof(float)); UploadF32ToDeviceLocal(device, bAll.AsSpan(0, bLen), b);
                    a = device.AllocateDeviceLocal(aLen * (long)sizeof(float)); UploadF32ToDeviceLocal(device, aAll.AsSpan(0, aLen), a);
                }
                else
                {
                    var bBytes = Narrow(bAll.AsSpan(0, bLen), format); b = device.AllocateDeviceLocal(bBytes.Length); UploadBytes(device, bBytes, b);
                    var aBytes = Narrow(aAll.AsSpan(0, aLen), format); a = device.AllocateDeviceLocal(aBytes.Length); UploadBytes(device, aBytes, a);
                }
                s = device.AllocateDeviceLocal(slotOf.Length * (long)sizeof(int));
                using (var staging = device.Allocate(slotOf.Length * (long)sizeof(int)))
                    device.UploadToDeviceLocal(System.Runtime.InteropServices.MemoryMarshal.AsBytes(slotOf.AsSpan()), staging, s);
            }
            catch { b?.Dispose(); a?.Dispose(); s?.Dispose(); throw; }
            finally { pool.Return(bAll); pool.Return(aAll); }
            packed[(layer, kind)] = new PackedExperts(b, a, s, inDim, outDim, rank, numExperts, list.Count);
        }
    }

    /// <summary>Narrows F32 to the 16-bit storage format (round-to-nearest-even for BF16) and pads to a whole number of 32-bit words.</summary>
    private static byte[] Narrow(ReadOnlySpan<float> src, FactorFormat f)
    {
        var bytes = new byte[((src.Length + 1) / 2) * 4];
        var dst = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(new Span<byte>(bytes));
        for (int i = 0; i < src.Length; i++)
        {
            if (f == FactorFormat.F16)
            {
                float v = src[i];
                if (Math.Abs(v) > 65504f) throw new ArgumentException($"LoRA factor value {v} does not fit F16; use bf16 or f32 (DOTLLM_VK_LORA_FACTORS).");
                dst[i] = BitConverter.HalfToUInt16Bits((Half)v);
            }
            else
            {
                uint u = BitConverter.SingleToUInt32Bits(src[i]);
                u += 0x7FFFu + ((u >> 16) & 1u);   // round to nearest even
                dst[i] = (ushort)(u >> 16);
            }
        }
        return bytes;
    }

    private static void UploadBytes(VulkanDevice device, byte[] bytes, VulkanDevice.Buffer dst)
    {
        using var staging = device.Allocate(bytes.Length);
        device.UploadToDeviceLocal(bytes, staging, dst);
    }

    private static unsafe LayerBuffers UploadOne(
        VulkanDevice device, LoraLayerWeights w, int rank, float scale, FactorFormat format)
    {
        long bElems = (long)rank * w.InputDim;
        long aElems = (long)w.OutputDim * rank;
        long elemBytes = format == FactorFormat.F32 ? sizeof(float) : sizeof(ushort);
        long bBytes = format == FactorFormat.F32 ? bElems * elemBytes : ((bElems + 1) / 2) * 4;
        long aBytes = format == FactorFormat.F32 ? aElems * elemBytes : ((aElems + 1) / 2) * 4;

        var bBuf = device.AllocateDeviceLocal(bBytes);
        VulkanDevice.Buffer? aBuf = null;
        try
        {
            // Stage B into an F32 scratch with scale pre-folded. When the
            // source dtype is non-F32 (F16 / BF16 / Q8_0 — Phase 4d.1 +
            // Phase 4d.5 / Gap 1) we dequantise on the host once at upload
            // time so the existing fused F32 device-side kernel runs
            // unchanged. Adapter upload is one-shot per adapter (cached in
            // VulkanLoraAdapterCache), so a per-element multiply or per-block
            // Q8_0 dequant here has zero impact on inference throughput.
            var pool = ArrayPool<float>.Shared;
            float[] scratch = pool.Rent((int)bElems);
            try
            {
                var dst = new Span<float>(scratch, 0, (int)bElems);
                DequantAndScale(
                    src: (void*)w.BHandle,
                    dtype: w.WeightDType,
                    elementsPerRow: w.InputDim,
                    rows: rank,
                    scale: scale,
                    dst: dst);
                if (format == FactorFormat.F32) UploadF32ToDeviceLocal(device, new ReadOnlySpan<float>(scratch, 0, (int)bElems), bBuf);
                else UploadBytes(device, Narrow(new ReadOnlySpan<float>(scratch, 0, (int)bElems), format), bBuf);
            }
            finally
            {
                pool.Return(scratch);
            }

            aBuf = device.AllocateDeviceLocal(aBytes);
            // A: convert to F32 in a scratch and upload. Scale is folded
            // into B only, so A goes verbatim (Q8_0 is invalid for A per
            // the LoraWeightDType contract — A's contracted axis is rank,
            // below the Q8_0 block size of 32 — so we only handle
            // F32 / F16 / BF16 here).
            var aDType = w.ResolvedAWeightDType;
            if (aDType == LoraWeightDType.F32)
            {
                var aSrc = new ReadOnlySpan<float>((void*)w.AHandle, (int)aElems);
                if (format == FactorFormat.F32) UploadF32ToDeviceLocal(device, aSrc, aBuf);
                else UploadBytes(device, Narrow(aSrc, format), aBuf);
            }
            else
            {
                float[] aScratch = pool.Rent((int)aElems);
                try
                {
                    var dst = new Span<float>(aScratch, 0, (int)aElems);
                    DequantAndScale(
                        src: (void*)w.AHandle,
                        dtype: aDType,
                        elementsPerRow: rank, // A has shape [outputDim, rank]; row layout doesn't matter for the unscaled F32/F16/BF16 dequant
                        rows: w.OutputDim,
                        scale: 1.0f,
                        dst: dst);
                    if (format == FactorFormat.F32) UploadF32ToDeviceLocal(device, new ReadOnlySpan<float>(aScratch, 0, (int)aElems), aBuf);
                    else UploadBytes(device, Narrow(new ReadOnlySpan<float>(aScratch, 0, (int)aElems), format), aBuf);
                }
                finally
                {
                    pool.Return(aScratch);
                }
            }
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
    private static unsafe void DequantAndScale(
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
    /// Uploads <paramref name="src"/> to a device-local buffer. Routes via a
    /// host-coherent staging buffer + <c>vkCmdCopyBuffer</c> because
    /// device-local memory is not host-mappable on dGPUs.
    /// </summary>
    private static unsafe void UploadF32ToDeviceLocal(
        VulkanDevice device, ReadOnlySpan<float> src, VulkanDevice.Buffer dst)
    {
        long bytes = (long)src.Length * sizeof(float);
        // Staging buffer is host-visible; one allocation per UploadOne is
        // acceptable for adapter upload (one-time per adapter) and keeps
        // the API simple. UploadToDeviceLocal copies src bytes into the
        // mapped staging buffer then issues a vkCmdCopyBuffer to dst.
        using var staging = device.Allocate(bytes);
        var srcBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(src);
        device.UploadToDeviceLocal(srcBytes, staging, dst);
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

    /// <summary>Iterates every uploaded entry — diagnostics-only.</summary>
    public IReadOnlyDictionary<(int Layer, string Proj), LayerBuffers> Layers => _layers;

    /// <inheritdoc/>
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
        foreach (var pe in _packed.Values) pe.Dispose();
        _packed.Clear();
    }
}

/// <summary>
/// Per-model device-side LoRA cache. Maps an <see cref="ILoraAdapter"/> to
/// its uploaded <see cref="VulkanLoraAdapter"/>, so the same forward-time
/// adapter is uploaded once and reused on every subsequent call.
/// </summary>
/// <remarks>
/// Caching is by reference identity on <see cref="ILoraAdapter"/> — same
/// instance, same upload. If the host disposes the source adapter without
/// removing it from the cache, the next forward against that adapter will
/// throw at the lookup; the constraint is documented at the model level.
/// </remarks>
internal sealed class VulkanLoraAdapterCache : IDisposable
{
    private readonly VulkanDevice _device;
    // Keyed on plain values only (#2219): the contract with its Host (a message label) blanked by KeyOf, so the legacy packExperts overloads and a host's own contract resolve
    // to ONE upload of an adapter, and any future contract field that changes what is staged is part of the key automatically.
    private readonly ConcurrentDictionary<(ILoraAdapter, VulkanLoraAdapter.FactorFormat, VulkanLoraAdapter.SiteContract), VulkanLoraAdapter> _entries = new();

    /// <summary>The staging-relevant part of a contract: everything but the host label (#2219).</summary>
    internal static VulkanLoraAdapter.SiteContract KeyOf(VulkanLoraAdapter.SiteContract contract) => contract with { Host = "" };
    private readonly object _uploadLock = new();
    private bool _disposed;

    public VulkanLoraAdapterCache(VulkanDevice device)
    {
        ArgumentNullException.ThrowIfNull(device);
        _device = device;
    }

    /// <summary>Resolves an upload for <paramref name="adapter"/>, uploading on first use.</summary>
    public VulkanLoraAdapter GetOrAdd(ILoraAdapter adapter) => GetOrAdd(adapter, VulkanLoraAdapter.FactorFormat.F32);

    /// <summary>Resolves an upload of <paramref name="adapter"/> in <paramref name="format"/>, uploading on first use.</summary>
    public VulkanLoraAdapter GetOrAdd(ILoraAdapter adapter, VulkanLoraAdapter.FactorFormat format, bool packExperts = false)
        => GetOrAdd(adapter, format, new VulkanLoraAdapter.SiteContract(nameof(VulkanLoraAdapterCache), packExperts));

    /// <summary>Resolves an upload of <paramref name="adapter"/> in <paramref name="format"/> under the host's site <paramref name="contract"/> (#2215), uploading on first use.</summary>
    public VulkanLoraAdapter GetOrAdd(ILoraAdapter adapter, VulkanLoraAdapter.FactorFormat format, VulkanLoraAdapter.SiteContract contract)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(contract);
        var key = (adapter, format, KeyOf(contract));
        if (_entries.TryGetValue(key, out var existing)) return existing;

        // Serialise uploads — the upload path uses a transient ArrayPool
        // scratch + per-buffer Allocate that we'd rather not race on.
        lock (_uploadLock)
        {
            if (_entries.TryGetValue(key, out existing)) return existing;
            var fresh = VulkanLoraAdapter.UploadAs(_device, adapter, format, contract);
            VulkanLoraAdapter.OnUploadedForTest?.Invoke(fresh);   // #2219 test seam (null in production)
            if (!_entries.TryAdd(key, fresh))
            {
                fresh.Dispose();
                return _entries[key];
            }
            return fresh;
        }
    }

    /// <summary>Number of cached entries — diagnostics-only.</summary>
    public int Count => _entries.Count;

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var v in _entries.Values) v.Dispose();
        _entries.Clear();
    }
}
