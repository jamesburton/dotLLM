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
        /// <summary>Declared by the calling host as applied elsewhere (e.g. on a CPU-placed layer): deliberately not staged.</summary>
        HandledElsewhere,
    }

    /// <summary>
    /// The site contract a Vulkan LoRA host hands the uploader (#2215). Every entry the adapter enumerates is uploaded, packed (routed experts, when
    /// <paramref name="PackExperts"/>), or declared by the host as handled elsewhere (<paramref name="HandledElsewhere"/>); a region-scoped entry throws
    /// <see cref="LoraNotSupportedException"/> naming the site and <paramref name="Host"/>. There is no name allow-list: the host's admission decides which sites it
    /// applies, and whatever it admitted is staged, so a site cannot be admitted and then dropped by the uploader.
    /// </summary>
    /// <param name="Host">The calling host, named in refusals.</param>
    /// <param name="PackExperts">Stage routed-expert sites (<c>mlp.experts.{j}.*</c>) packed per (layer, projection) instead of one pair per expert.</param>
    /// <param name="HandledElsewhere">Site names the host applies without device factors; null when there are none.</param>
    /// <param name="SharedSplit">Shared experts of the host model (#2143): above 1, a fused DeepSeek-style <c>mlp.shared_experts.*</c> site is staged as n per-expert entries <c>"{site}#k"</c>.</param>
    public sealed record SiteContract(string Host, bool PackExperts = false, Func<string, bool>? HandledElsewhere = null, int SharedSplit = 0);

    /// <summary>The disposition of one adapter entry under <paramref name="contract"/> (pure: what <see cref="UploadAs(VulkanDevice, ILoraAdapter, FactorFormat, SiteContract)"/> does with it).</summary>
    /// <exception cref="LoraNotSupportedException">A region-scoped entry (no Vulkan host applies one).</exception>
    public static SiteDisposition DispositionOf(string proj, LoraRegion region, SiteContract contract)
    {
        ArgumentNullException.ThrowIfNull(contract);
        if (region != LoraRegion.Any)
            throw new LoraNotSupportedException($"LoRA site '{proj}' is region-scoped ({region}); {contract.Host} on Vulkan has no region-scoped apply path, so the adapter is refused rather than the entry dropped.");
        if (contract.PackExperts && proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) return SiteDisposition.PackedExperts;
        if (contract.HandledElsewhere?.Invoke(proj) == true) return SiteDisposition.HandledElsewhere;
        return SiteDisposition.Upload;
    }

    /// <summary>Uploads with an explicit factor storage format (contract: <paramref name="packExperts"/>, nothing handled elsewhere).</summary>
    public static VulkanLoraAdapter UploadAs(VulkanDevice device, ILoraAdapter adapter, FactorFormat format, bool packExperts = false)
        => UploadAs(device, adapter, format, new SiteContract(nameof(VulkanLoraAdapter), packExperts));

    /// <summary>Uploads with an explicit factor storage format under the calling host's <paramref name="contract"/> (#2215).</summary>
    public static unsafe VulkanLoraAdapter UploadAs(VulkanDevice device, ILoraAdapter adapter, FactorFormat format, SiteContract contract)
    {
        ArgumentNullException.ThrowIfNull(contract);
        bool packExperts = contract.PackExperts;
        int sharedSplit = contract.SharedSplit;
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

                    if (sharedSplit > 1 && proj.StartsWith("mlp.shared_experts.", StringComparison.Ordinal))
                    {
                        // #2143: DeepSeek-style fused shared-expert site (n experts concatenated); one entry per expert, "<site>#k".
                        foreach (var (name, part) in UploadSharedSplit(device, w, proj, rank, scale, format, sharedSplit))
                        {
                            layers[(layer, name)] = part;
                            if (part.OutputDim > maxOutputDim) maxOutputDim = part.OutputDim;
                        }
                        continue;
                    }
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
        foreach (var lb in layers.Values) made.DeviceAllocatedBytes += lb.B.AllocatedBytes + lb.A.AllocatedBytes;
        foreach (var pe in packed.Values) made.DeviceAllocatedBytes += pe.B.AllocatedBytes + pe.A.AllocatedBytes + pe.SlotOf.AllocatedBytes;
        return made;
    }

    /// <summary>
    /// One device-resident factor pair per (layer, projection kind) holding every adapted expert's factors back to back (<c>B</c> [slot, rank, in], <c>A</c> [slot, out, rank], <c>alpha / rank</c> folded into <c>B</c>) plus
    /// <c>slotOf[expert]</c> (-1 = not adapted). One descriptor set and one dispatch per (layer, projection) however many experts the adapter targets; the packed size is the adapted experts only.
    /// </summary>
    public readonly record struct PackedExperts(VulkanDevice.Buffer B, VulkanDevice.Buffer A, VulkanDevice.Buffer SlotOf, int InputDim, int OutputDim, int Rank, int NumExperts, int Slots) : IDisposable
    {
        /// <inheritdoc/>
        public void Dispose() { B.Dispose(); A.Dispose(); SlotOf.Dispose(); }
    }

    private Dictionary<(int Layer, string Kind), PackedExperts> _packed = new();

    /// <summary>Packed expert factors of <paramref name="layer"/>'s <paramref name="kind"/> (<c>gate_proj</c> / <c>up_proj</c> / <c>down_proj</c>), or null when the adapter targets none (needs <c>packExperts</c>).</summary>
    public PackedExperts? GetExperts(int layer, string kind) => _packed.TryGetValue((layer, kind), out var p) ? p : null;

    /// <summary>Number of packed (layer, projection) expert groups (descriptor-set accounting, one per group).</summary>
    public int PackedGroupCount => _packed.Count;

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

    /// <summary>
    /// Splits a fused shared-expert site (<c>mlp.shared_experts.{gate,up,down}_proj</c>, HF's one MLP of width n * sharedIntermediate) into <paramref name="n"/> per-expert entries named
    /// <c>"{proj}#{k}"</c>: expert k owns output rows [k*sI, (k+1)*sI) of gate / up (A rows) and input columns [k*sI, (k+1)*sI) of down (B columns). <c>alpha / rank</c> is folded into B.
    /// </summary>
    private static unsafe List<(string Name, LayerBuffers Buffers)> UploadSharedSplit(VulkanDevice device, LoraLayerWeights w, string proj, int rank, float scale, FactorFormat format, int n)
    {
        bool down = proj.EndsWith("down_proj", StringComparison.Ordinal);
        int fused = down ? w.InputDim : w.OutputDim;
        if (fused % n != 0) throw new ArgumentException($"LoRA site '{proj}': fused width {fused} is not a multiple of the {n} shared experts.");
        int sI = fused / n;
        var b = new float[(long)rank * w.InputDim];
        var a = new float[(long)w.OutputDim * rank];
        DequantAndScale((void*)w.BHandle, w.WeightDType, w.InputDim, rank, scale, b);
        DequantAndScale((void*)w.AHandle, w.ResolvedAWeightDType, rank, w.OutputDim, 1.0f, a);
        var parts = new List<(string, LayerBuffers)>(n);
        try
        {
            for (int k = 0; k < n; k++)
            {
                float[] bk, ak;
                int inDim = down ? sI : w.InputDim, outDim = down ? w.OutputDim : sI;
                if (down)
                {
                    bk = new float[(long)rank * sI];
                    for (int r = 0; r < rank; r++) Array.Copy(b, (long)r * w.InputDim + (long)k * sI, bk, (long)r * sI, sI);
                    ak = a;
                }
                else
                {
                    bk = b;
                    ak = new float[(long)sI * rank];
                    Array.Copy(a, (long)k * sI * rank, ak, 0, (long)sI * rank);
                }
                parts.Add(($"{proj}#{k}", UploadF32Pair(device, bk, ak, inDim, outDim, rank, format)));
            }
        }
        catch { foreach (var (_, p) in parts) { p.B.Dispose(); p.A.Dispose(); } throw; }
        return parts;
    }

    private static LayerBuffers UploadF32Pair(VulkanDevice device, float[] b, float[] a, int inDim, int outDim, int rank, FactorFormat format)
    {
        VulkanDevice.Buffer? bBuf = null, aBuf = null;
        try
        {
            if (format == FactorFormat.F32)
            {
                bBuf = device.AllocateDeviceLocal(b.Length * (long)sizeof(float)); UploadF32ToDeviceLocal(device, b, bBuf);
                aBuf = device.AllocateDeviceLocal(a.Length * (long)sizeof(float)); UploadF32ToDeviceLocal(device, a, aBuf);
            }
            else
            {
                var bb = Narrow(b, format); bBuf = device.AllocateDeviceLocal(bb.Length); UploadBytes(device, bb, bBuf);
                var ab = Narrow(a, format); aBuf = device.AllocateDeviceLocal(ab.Length); UploadBytes(device, ab, aBuf);
            }
        }
        catch { bBuf?.Dispose(); aBuf?.Dispose(); throw; }
        return new LayerBuffers(bBuf, aBuf, inDim, outDim, rank);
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
    /// Looks up the device buffers for <paramref name="layerIndex"/> /
    /// <paramref name="projName"/>. Returns <c>null</c> when the adapter
    /// does not target that site (no LoRA delta to apply).
    /// </summary>
    public LayerBuffers? Get(int layerIndex, string projName)
    {
        return _layers.TryGetValue((layerIndex, projName), out var lb) ? lb : null;
    }

    /// <summary>Largest output dim over every uploaded entry except <paramref name="projName"/> (0 when there is none).</summary>
    public int MaxOutputDimExcept(string projName)
    {
        int m = 0;
        foreach (var (key, lb) in _layers) if (key.Proj != projName && lb.OutputDim > m) m = lb.OutputDim;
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
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var lb in _layers.Values)
        {
            lb.B.Dispose();
            lb.A.Dispose();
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
    private readonly ConcurrentDictionary<(ILoraAdapter, VulkanLoraAdapter.FactorFormat, VulkanLoraAdapter.SiteContract), VulkanLoraAdapter> _entries = new();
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
        var key = (adapter, format, contract);
        if (_entries.TryGetValue(key, out var existing)) return existing;

        // Serialise uploads — the upload path uses a transient ArrayPool
        // scratch + per-buffer Allocate that we'd rather not race on.
        lock (_uploadLock)
        {
            if (_entries.TryGetValue(key, out existing)) return existing;
            var fresh = VulkanLoraAdapter.UploadAs(_device, adapter, format, contract);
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
