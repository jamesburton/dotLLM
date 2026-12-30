using System.Buffers;
using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;

namespace DotLLM.Vulkan;

/// <summary>
/// Device-resident factors of one runtime LoRA adapter for the Vulkan Inkling 2 model (#2143), packed PER LAYER so a layer needs a handful of descriptor sets however many sites and experts the
/// adapter targets (no site-count cap): one slab of every unit's <c>B</c> ([rank, in], <c>alpha / rank</c> folded in before narrowing), one slab of every unit's <c>A</c> ([out, rank]), a unit table
/// (two words per unit: its element offset in the B slab and in the A slab) and the expert-to-unit tables of the layer's expert groups (<c>-1</c> = that expert is not adapted). A "unit" is one
/// (layer, projection) pair, or one adapted expert of a (layer, gate / up / down) group. Factor storage is F16 (default), BF16 or F32 (the measurement control), widened in registers by
/// the <c>inkling2_lora_*</c> shaders with F32 accumulate; there is no rank limit.
/// </summary>
internal sealed unsafe class VulkanInkling2LoraAdapter : IDisposable
{
    /// <summary>Everything of one layer.</summary>
    public sealed class LayerSlab : IDisposable
    {
        /// <summary>B factors of every unit of the layer.</summary>
        public required VulkanDevice.Buffer B { get; init; }
        /// <summary>A factors of every unit of the layer.</summary>
        public required VulkanDevice.Buffer A { get; init; }
        /// <summary>Two words per unit: element offset in <see cref="B"/>, element offset in <see cref="A"/>.</summary>
        public required VulkanDevice.Buffer Units { get; init; }
        /// <summary>Expert-to-unit tables of the layer's expert groups, back to back (<see cref="Groups"/> gives each group's offset).</summary>
        public required VulkanDevice.Buffer Tab { get; init; }
        /// <summary>Unit index of every dense site (projection name to unit).</summary>
        public required Dictionary<string, int> Dense { get; init; }
        /// <summary>Offset of every expert group's table in <see cref="Tab"/> (<c>gate_proj</c> / <c>up_proj</c> / <c>down_proj</c>).</summary>
        public required Dictionary<string, int> Groups { get; init; }
        /// <summary>Layer-site DoRA (#2516): the F16 <c>g</c> tables of every unit that carries a magnitude, back to back (null: no unit of this layer is DoRA).</summary>
        public VulkanDevice.Buffer? G { get; init; }
        /// <summary>One word per unit: the element (half) offset of that unit's table in <see cref="G"/>, or <see cref="NoG"/> (null with <see cref="G"/>).</summary>
        public VulkanDevice.Buffer? GUnits { get; init; }
        /// <summary>Host copy of <see cref="GUnits"/> (null with <see cref="G"/>).</summary>
        public uint[]? GOffsets { get; init; }

        /// <inheritdoc/>
        public void Dispose() { B.Dispose(); A.Dispose(); Units.Dispose(); Tab.Dispose(); G?.Dispose(); GUnits?.Dispose(); }
    }

    /// <summary>The <see cref="LayerSlab.GOffsets"/> value of a unit without a magnitude.</summary>
    public const uint NoG = 0xFFFFFFFFu;

    /// <summary>The source adapter.</summary>
    public ILoraAdapter Source { get; }
    /// <summary>LoRA rank (uniform over the adapter).</summary>
    public int Rank { get; }
    /// <summary>Factor storage format.</summary>
    public VulkanLoraAdapter.FactorFormat Format { get; }
    /// <summary>The shader <c>fmt</c> code of <see cref="Format"/>: 0 = half, 1 = bfloat16, 2 = float.</summary>
    public uint FormatCode => Format == VulkanLoraAdapter.FactorFormat.F32 ? 2u : (uint)Format;
    /// <summary>Per physical layer, or null when the adapter has no entry there.</summary>
    public LayerSlab?[] Layers { get; }
    /// <summary>Total device bytes.</summary>
    public long DeviceBytes { get; private set; }

    private VulkanInkling2LoraAdapter(ILoraAdapter source, int rank, VulkanLoraAdapter.FactorFormat format, LayerSlab?[] layers)
    { Source = source; Rank = rank; Format = format; Layers = layers; }

    /// <summary>Test seam: a smaller storage-buffer range for the per-layer slabs of the current async flow, so a test can force the over-limit refusal.</summary>
    internal static ulong? SlabRangeOverride
    {
        get => s_slabRangeOverride.Value;
        set => s_slabRangeOverride.Value = value;
    }

    private static readonly AsyncLocal<ulong?> s_slabRangeOverride = new();

    /// <summary>The range a per-layer slab must fit: <see cref="SlabRangeOverride"/>, else the device's <c>maxStorageBufferRange</c>, capped at the shaders' 32-bit offsets (no device: that cap).</summary>
    internal static ulong SlabRange(VulkanDevice? device)
    {
        if (SlabRangeOverride is { } o) return o;
        ulong reported = device?.MaxStorageBufferRange ?? 0;
        return reported == 0 ? uint.MaxValue : Math.Min(reported, uint.MaxValue);
    }

    /// <summary>Device bytes of <paramref name="elements"/> factor elements in <paramref name="format"/> (16-bit formats pad to a whole 32-bit word).</summary>
    internal static long FactorBytes(long elements, VulkanLoraAdapter.FactorFormat format)
        => format == VulkanLoraAdapter.FactorFormat.F32 ? elements * sizeof(float) : ((elements + 1) / 2) * 4;

    private static List<(string Proj, LoraLayerWeights W)>?[] ByLayer(ILoraAdapter adapter, int numLayers)
    {
        var entries = adapter.EnumerateWeights() ?? throw new LoraNotSupportedException("Vulkan Inkling 2 needs an enumerable LoRA adapter.");
        var byLayer = new List<(string Proj, LoraLayerWeights W)>?[numLayers];
        foreach (var (layer, proj, region, w) in entries)
        {
            if (LoraModelSites.IsModelSiteEntry(layer)) continue;   // #2333: embed_tokens / lm_head are staged by VulkanLoraAdapter (OnlyModelSites) and applied by the model
            // #2215: every entry is staged here (a per-layer unit, dense or expert-indexed); none is skipped by name. A region-scoped entry is refused by DispositionOf.
            if (VulkanLoraAdapter.DispositionOf(proj, region, VulkanInkling2TransformerModel.LoraSiteContract) != VulkanLoraAdapter.SiteDisposition.Upload)
                throw new LoraNotSupportedException($"LoRA '{adapter.Name}': layer {layer} '{proj}' would not be staged by the Vulkan Inkling 2 uploader.");
            (byLayer[layer] ??= []).Add((proj, w));
        }
        foreach (var list in byLayer) list?.Sort((a, b) => string.CompareOrdinal(a.Proj, b.Proj));   // a deterministic unit order
        return byLayer;
    }

    /// <summary>
    /// Admission of everything the upload could otherwise only discover mid-forward (#2143), as <see cref="LoraNotSupportedException"/> naming the cause: DoRA, a factor dtype the
    /// uploader cannot read, a layer slab larger than the storage-buffer range (<paramref name="maxRange"/>; every kernel binds a slab whole and its offsets are 32-bit), and, for F16
    /// storage, a factor value (B after the <c>alpha / rank</c> fold) outside the F16 range. Streams the factors in bounded chunks; allocates nothing on the device.
    /// </summary>
    public static void Admit(ILoraAdapter adapter, VulkanLoraAdapter.FactorFormat format, int numLayers, ulong maxRange)
    {
        // Per-site rank and scale (PEFT rank_pattern / alpha_pattern, #2172): every site is stored padded to the adapter's widest rank (zero B rows, zero A columns: the product is unchanged) with its OWN scale
        // folded into B, so the kernels keep one rank and no per-site scale. Layer-site DoRA (#2516): the magnitudes become device g tables at upload; model-site magnitudes are applied by the host (#2333).
        int rank = MaxSiteRank(adapter, numLayers);
        var byLayer = ByLayer(adapter, numLayers);
        long usable = (long)Math.Min(maxRange, (ulong)long.MaxValue) - 4;
        var chunk = ArrayPool<float>.Shared.Rent(ChunkElems);
        try
        {
            for (int l = 0; l < numLayers; l++)
            {
                if (byLayer[l] is not { } list) continue;
                long bElems = 0, aElems = 0;
                foreach (var (proj, w) in list)
                {
                    foreach (var dt in new[] { w.WeightDType, w.ResolvedAWeightDType })
                        if (dt is not (LoraWeightDType.F32 or LoraWeightDType.F16 or LoraWeightDType.BF16 or LoraWeightDType.Q8_0))
                            throw new LoraNotSupportedException($"LoRA '{adapter.Name}': layer {l} '{proj}' has {dt} factors, which the Vulkan Inkling 2 uploader cannot read.");
                    bElems += (long)rank * w.InputDim; aElems += (long)w.OutputDim * rank;
                }
                long bBytes = FactorBytes(bElems, format), aBytes = FactorBytes(aElems, format);
                if (Math.Max(bBytes, aBytes) > usable)
                    throw new LoraNotSupportedException(
                        $"LoRA '{adapter.Name}': the factors of layer {l} need a {Math.Max(bBytes, aBytes)}-byte {format} buffer, over this device's storage-buffer range ({maxRange} bytes); "
                        + "the Vulkan Inkling 2 LoRA binds one buffer per layer. Use a lower rank, fewer sites, or a 16-bit factor format.");
                if (format != VulkanLoraAdapter.FactorFormat.F16) continue;
                foreach (var (proj, w) in list)
                {
                    int sr = adapter.RankFor(in w);
                    RequireF16Range(adapter, l, proj, "B", (void*)w.BHandle, w.WeightDType, (long)sr * w.InputDim, adapter.ScaleFor(in w), chunk);
                    RequireF16Range(adapter, l, proj, "A", (void*)w.AHandle, w.ResolvedAWeightDType, (long)w.OutputDim * sr, 1f, chunk);
                }
            }
        }
        finally { ArrayPool<float>.Shared.Return(chunk); }
    }

    private static void RequireF16Range(ILoraAdapter adapter, int layer, string proj, string which, void* src, LoraWeightDType dt, long count, float scale, float[] chunk)
    {
        for (long at = 0; at < count; at += ChunkElems)
        {
            int n = (int)Math.Min(ChunkElems, count - at);
            ReadFactor(src, dt, at, n, scale, chunk.AsSpan(0, n));
            foreach (float v in chunk.AsSpan(0, n))
                if (!float.IsFinite(v) || Math.Abs(v) > 65504f)
                    throw new LoraNotSupportedException(
                        $"LoRA '{adapter.Name}': layer {layer} '{proj}' {which} factor value {v} (after the alpha / rank fold) does not fit the F16 factor storage; set DOTLLM_VK_LORA_FACTORS=bf16 or f32.");
        }
    }

    /// <summary>Uploads <paramref name="adapter"/> (admitted by <see cref="Admit"/>: every entry is a site of this model with the right shape and fits the device), streaming each slab through one bounded staging buffer.</summary>
    /// <param name="device">The device.</param>
    /// <param name="adapter">The adapter.</param>
    /// <param name="format">Factor storage.</param>
    /// <param name="numLayers">Physical layers of the model.</param>
    /// <param name="experts">Routed experts per layer.</param>
    /// <param name="gOf">Layer-site DoRA (#2516): the F16 <c>g</c> (<c>outDim</c> halves, host memory) of (physical layer, projection) for every entry that carries a magnitude. Required when the adapter has one.</param>
    public static VulkanInkling2LoraAdapter Upload(VulkanDevice device, ILoraAdapter adapter, VulkanLoraAdapter.FactorFormat format, int numLayers, int experts, Func<int, string, nint>? gOf = null)
    {
        Admit(adapter, format, numLayers, SlabRange(device));
        int rank = MaxSiteRank(adapter, numLayers);
        var byLayer = ByLayer(adapter, numLayers);
        var layers = new LayerSlab?[numLayers];
        long bytes = 0;
        try
        {
            for (int l = 0; l < numLayers; l++)
            {
                if (byLayer[l] is not { } list) continue;
                var slab = BuildLayer(device, adapter, list, rank, format, experts, l, gOf);
                layers[l] = slab;
                bytes += slab.B.Size + slab.A.Size + slab.Units.Size + slab.Tab.Size + (slab.G?.Size ?? 0) + (slab.GUnits?.Size ?? 0);
            }
        }
        catch { foreach (var s in layers) s?.Dispose(); throw; }
        return new VulkanInkling2LoraAdapter(adapter, rank, format, layers) { DeviceBytes = bytes };
    }

    /// <summary>Test seam (mutant of the per-site scale): fold the adapter-wide <c>Alpha / Rank</c> into every site instead of its own scale. False in production.</summary>
    internal static bool TestAdapterWideScale { get; set; }

    /// <summary>The widest per-site rank of the layer-site entries (the adapter's <c>Rank</c> when it has none).</summary>
    private static int MaxSiteRank(ILoraAdapter adapter, int numLayers)
    {
        int r = 0;
        foreach (var list in ByLayer(adapter, numLayers)) if (list is not null) foreach (var (_, w) in list) r = Math.Max(r, adapter.RankFor(in w));
        return r > 0 ? r : adapter.Rank;
    }

    /// <summary>Elements per streamed chunk (a multiple of the Q8_0 block, 32): 1 Mi elements, 4 MiB of F32 scratch, at most 4 MiB of staging.</summary>
    private const int ChunkElems = 1 << 20;

    private static LayerSlab BuildLayer(VulkanDevice device, ILoraAdapter adapter, List<(string Proj, LoraLayerWeights W)> list, int rank, VulkanLoraAdapter.FactorFormat format, int experts, int layer, Func<int, string, nint>? gOf)
    {
        long bElems = 0, aElems = 0;
        foreach (var (_, w) in list) { bElems += (long)rank * w.InputDim; aElems += (long)w.OutputDim * rank; }
        var units = new uint[2 * list.Count];
        var dense = new Dictionary<string, int>();
        var groups = new Dictionary<string, int>();
        var tab = new List<int>();
        VulkanDevice.Buffer? b = null, a = null, un = null, tb = null, gb = null, gu = null;
        try
        {
            b = device.AllocateDeviceLocal(Math.Max(16, FactorBytes(bElems, format)));
            a = device.AllocateDeviceLocal(Math.Max(16, FactorBytes(aElems, format)));
            using (var bw = new SlabWriter(device, b, format))
            using (var aw = new SlabWriter(device, a, format))
            {
                long bAt = 0, aAt = 0;
                for (int u = 0; u < list.Count; u++)
                {
                    var (proj, w) = list[u];
                    units[2 * u] = checked((uint)bAt); units[2 * u + 1] = checked((uint)aAt);
                    int sr = adapter.RankFor(in w);
                    float siteScale = TestAdapterWideScale ? adapter.Alpha / adapter.Rank : adapter.ScaleFor(in w);   // TestAdapterWideScale: test seam (mutant), never set in production
                    bw.Append((void*)w.BHandle, w.WeightDType, (long)sr * w.InputDim, siteScale, 0, 0, (long)(rank - sr) * w.InputDim);   // B [rank, in]: the padding rows are zero
                    aw.Append((void*)w.AHandle, w.ResolvedAWeightDType, (long)w.OutputDim * sr, 1f, sr, rank - sr, 0);                      // A [out, rank]: each row gains rank - sr zero columns
                    bAt += (long)rank * w.InputDim; aAt += (long)w.OutputDim * rank;
                    if (Inkling2Lora.TryParseExpertSite(proj, out int e, out string kind))
                    {
                        if (!groups.TryGetValue(kind, out int off))
                        {
                            groups[kind] = off = tab.Count;
                            for (int i = 0; i < experts; i++) tab.Add(-1);
                        }
                        tab[off + e] = u;
                    }
                    else dense[proj] = u;
                }
            }
            un = UploadWords(device, MemoryMarshal.AsBytes(units.AsSpan()));
            tb = UploadWords(device, MemoryMarshal.AsBytes(tab.Count == 0 ? new int[1] { -1 }.AsSpan() : CollectionsMarshal.AsSpan(tab)));
            uint[]? goff = null;
            if (list.Any(e => e.W.HasMagnitude))
            {
                // Layer-site DoRA (#2516): the g tables, F16, back to back; the host built them from the quantized weights read in place (no wider copy of any weight is kept).
                if (gOf is null) throw new InvalidOperationException($"layer {layer}: the adapter carries DoRA magnitudes but no g provider was given to the uploader.");
                goff = new uint[list.Count];
                Array.Fill(goff, NoG);
                long total = 0;
                foreach (var (_, w) in list) if (w.HasMagnitude) total += w.OutputDim;
                var gbytes = new byte[Math.Max(16, (total * 2 + 3) & ~3L)];
                long at = 0;
                for (int u = 0; u < list.Count; u++)
                {
                    var (proj, w) = list[u];
                    if (!w.HasMagnitude) continue;
                    nint g = gOf(layer, proj);
                    if (g == 0) throw new InvalidOperationException($"layer {layer} '{proj}': the adapter carries a magnitude but the host built no g for it.");
                    goff[u] = checked((uint)at);
                    new ReadOnlySpan<byte>((void*)g, w.OutputDim * 2).CopyTo(gbytes.AsSpan((int)(at * 2)));
                    at += w.OutputDim;
                }
                gb = UploadWords(device, gbytes);
                gu = UploadWords(device, MemoryMarshal.AsBytes(goff.AsSpan()));
            }
            return new LayerSlab { B = b, A = a, Units = un, Tab = tb, Dense = dense, Groups = groups, G = gb, GUnits = gu, GOffsets = goff };
        }
        catch { b?.Dispose(); a?.Dispose(); un?.Dispose(); tb?.Dispose(); gb?.Dispose(); gu?.Dispose(); throw; }
    }

    /// <summary>Streams factor elements, converted to the storage format, into a device-local slab through one bounded staging buffer (no full-slab host copy).</summary>
    private sealed class SlabWriter : IDisposable
    {
        private readonly VulkanDevice _device;
        private readonly VulkanDevice.Buffer _dst, _staging;
        private readonly VulkanLoraAdapter.FactorFormat _format;
        private readonly byte[] _bytes;
        private readonly float[] _scratch;
        private int _fill;            // bytes pending in _bytes
        private ulong _flushedBytes;  // bytes already in _dst
        private int ElemSize => _format == VulkanLoraAdapter.FactorFormat.F32 ? 4 : 2;

        public SlabWriter(VulkanDevice device, VulkanDevice.Buffer dst, VulkanLoraAdapter.FactorFormat format)
        {
            _device = device; _dst = dst; _format = format;
            _bytes = ArrayPool<byte>.Shared.Rent(ChunkElems * 4);
            _scratch = ArrayPool<float>.Shared.Rent(ChunkElems);
            _staging = device.Allocate(Math.Min(ChunkElems * 4L, Math.Max(16, dst.Size)));
        }

        /// <summary>
        /// Appends <paramref name="count"/> source elements (times <paramref name="scale"/>). With <paramref name="cols"/> &gt; 0, <paramref name="padCols"/> zeros follow every <paramref name="cols"/> elements
        /// (row padding of an [rows, cols] factor); <paramref name="tailZeros"/> zeros follow the whole run (padding rows of a [rank, in] factor).
        /// </summary>
        public void Append(void* src, LoraWeightDType dt, long count, float scale, int cols = 0, int padCols = 0, long tailZeros = 0)
        {
            for (long at = 0; at < count; at += ChunkElems)
            {
                int n = (int)Math.Min(ChunkElems, count - at);
                ReadFactor(src, dt, at, n, scale, _scratch.AsSpan(0, n));
                for (int i = 0; i < n; i++)
                {
                    PutValue(_scratch[i]);
                    if (padCols > 0 && (at + i + 1) % cols == 0) PutZeros(padCols);
                }
            }
            if (tailZeros > 0) PutZeros(tailZeros);
        }

        private void PutValue(float v)
        {
            if (_fill + ElemSize > Math.Min(_bytes.Length, _staging.Size)) Flush();
            switch (_format)
            {
                case VulkanLoraAdapter.FactorFormat.F32:
                    BitConverter.TryWriteBytes(_bytes.AsSpan(_fill, 4), v); break;
                case VulkanLoraAdapter.FactorFormat.F16:
                    if (!float.IsFinite(v) || Math.Abs(v) > 65504f)
                        throw new LoraNotSupportedException($"LoRA factor value {v} does not fit F16 (admission should have refused it); set DOTLLM_VK_LORA_FACTORS=bf16 or f32.");
                    BitConverter.TryWriteBytes(_bytes.AsSpan(_fill, 2), BitConverter.HalfToUInt16Bits((Half)v)); break;
                default:
                    uint u = BitConverter.SingleToUInt32Bits(v);
                    u += 0x7FFFu + ((u >> 16) & 1u);   // round to nearest even
                    BitConverter.TryWriteBytes(_bytes.AsSpan(_fill, 2), (ushort)(u >> 16)); break;
            }
            _fill += ElemSize;
        }

        /// <summary>Zero elements (all-zero bits in every storage format): the rank padding.</summary>
        private void PutZeros(long count)
        {
            while (count > 0)
            {
                if (_fill + ElemSize > Math.Min(_bytes.Length, _staging.Size)) Flush();
                int room = (Math.Min(_bytes.Length, (int)Math.Min(_staging.Size, int.MaxValue)) - _fill) / ElemSize;
                int k = (int)Math.Min(count, room);
                _bytes.AsSpan(_fill, k * ElemSize).Clear();
                _fill += k * ElemSize; count -= k;
            }
        }

        private void Flush()
        {
            if (_fill == 0) return;
            _device.UploadToDeviceLocalAt(_bytes.AsSpan(0, _fill), _staging, _dst, _flushedBytes);
            _flushedBytes += (ulong)_fill;
            _fill = 0;
        }

        public void Dispose()
        {
            try { Flush(); }
            finally
            {
                _staging.Dispose();
                ArrayPool<byte>.Shared.Return(_bytes);
                ArrayPool<float>.Shared.Return(_scratch);
            }
        }
    }

    /// <summary>Reads elements <c>[start, start + count)</c> of a factor of any adapter dtype into F32, times <paramref name="scale"/> (<paramref name="start"/> a multiple of 32 for Q8_0).</summary>
    private static void ReadFactor(void* src, LoraWeightDType dt, long start, int count, float scale, Span<float> dst)
    {
        switch (dt)
        {
            case LoraWeightDType.F32:
                new ReadOnlySpan<float>((float*)src + start, count).CopyTo(dst);
                break;
            case LoraWeightDType.F16:
                for (int i = 0; i < count; i++) dst[i] = (float)((Half*)src)[start + i];
                break;
            case LoraWeightDType.BF16:
                for (int i = 0; i < count; i++) dst[i] = BitConverter.UInt32BitsToSingle((uint)((ushort*)src)[start + i] << 16);
                break;
            case LoraWeightDType.Q8_0:
                if (start % 32 != 0) throw new InvalidOperationException("Q8_0 factor chunks must start on a block.");
                Dequantize.ToFloat32((nint)((byte*)src + start / 32 * 34), count, QuantizationType.Q8_0, dst.Slice(0, count));
                break;
            default: throw new LoraNotSupportedException($"LoRA factor dtype {dt} is not supported on Vulkan.");
        }
        if (scale != 1f) for (int i = 0; i < count; i++) dst[i] *= scale;
    }

    private static VulkanDevice.Buffer UploadWords(VulkanDevice device, ReadOnlySpan<byte> bytes)
    {
        long size = Math.Max(16, (bytes.Length + 3L) & ~3L);
        var dst = device.AllocateDeviceLocal(size);
        try
        {
            byte[] padded = new byte[size];
            bytes.CopyTo(padded);
            using var staging = device.Allocate(size);
            device.UploadToDeviceLocal(padded, staging, dst);
            return dst;
        }
        catch { dst.Dispose(); throw; }
    }
    /// <inheritdoc/>
    public void Dispose() { foreach (var s in Layers) s?.Dispose(); }
}
