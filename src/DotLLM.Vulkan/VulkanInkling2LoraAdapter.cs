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

        /// <inheritdoc/>
        public void Dispose() { B.Dispose(); A.Dispose(); Units.Dispose(); Tab.Dispose(); }
    }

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

    /// <summary>Uploads <paramref name="adapter"/> (already admitted: every entry is a site of this model with the right shape).</summary>
    /// <param name="device">The device.</param>
    /// <param name="adapter">The adapter.</param>
    /// <param name="format">Factor storage.</param>
    /// <param name="numLayers">Physical layers of the model.</param>
    /// <param name="experts">Routed experts per layer.</param>
    public static VulkanInkling2LoraAdapter Upload(VulkanDevice device, ILoraAdapter adapter, VulkanLoraAdapter.FactorFormat format, int numLayers, int experts)
    {
        LoraDora.RequireNone(adapter, "the Vulkan Inkling 2 LoRA uploader");
        int rank = adapter.Rank;
        float scale = adapter.Alpha / rank;
        var entries = adapter.EnumerateWeights() ?? throw new LoraNotSupportedException("Vulkan Inkling 2 needs an enumerable LoRA adapter.");
        var byLayer = new List<(string Proj, LoraLayerWeights W)>?[numLayers];
        foreach (var (layer, proj, _, w) in entries) (byLayer[layer] ??= []).Add((proj, w));

        var layers = new LayerSlab?[numLayers];
        long bytes = 0;
        try
        {
            for (int l = 0; l < numLayers; l++)
            {
                if (byLayer[l] is not { } list) continue;
                list.Sort((a, b) => string.CompareOrdinal(a.Proj, b.Proj));   // a deterministic unit order
                var slab = BuildLayer(device, list, rank, scale, format, experts);
                layers[l] = slab;
                bytes += slab.B.Size + slab.A.Size + slab.Units.Size + slab.Tab.Size;
            }
        }
        catch { foreach (var s in layers) s?.Dispose(); throw; }
        return new VulkanInkling2LoraAdapter(adapter, rank, format, layers) { DeviceBytes = bytes };
    }

    private static LayerSlab BuildLayer(VulkanDevice device, List<(string Proj, LoraLayerWeights W)> list, int rank, float scale, VulkanLoraAdapter.FactorFormat format, int experts)
    {
        long bElems = 0, aElems = 0;
        foreach (var (_, w) in list) { bElems += (long)rank * w.InputDim; aElems += (long)w.OutputDim * rank; }
        var pool = ArrayPool<float>.Shared;
        float[] bAll = pool.Rent(checked((int)bElems)), aAll = pool.Rent(checked((int)aElems));
        var units = new uint[2 * list.Count];
        var dense = new Dictionary<string, int>();
        var groups = new Dictionary<string, int>();
        var tab = new List<int>();
        try
        {
            long bAt = 0, aAt = 0;
            for (int u = 0; u < list.Count; u++)
            {
                var (proj, w) = list[u];
                units[2 * u] = checked((uint)bAt); units[2 * u + 1] = checked((uint)aAt);
                ReadFactor((void*)w.BHandle, w.WeightDType, rank * w.InputDim, scale, bAll.AsSpan((int)bAt, rank * w.InputDim));
                ReadFactor((void*)w.AHandle, w.ResolvedAWeightDType, w.OutputDim * rank, 1f, aAll.AsSpan((int)aAt, w.OutputDim * rank));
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

            var b = UploadFactors(device, bAll.AsSpan(0, (int)bElems), format);
            VulkanDevice.Buffer? a = null, un = null, tb = null;
            try
            {
                a = UploadFactors(device, aAll.AsSpan(0, (int)aElems), format);
                un = UploadWords(device, MemoryMarshal.AsBytes(units.AsSpan()));
                tb = UploadWords(device, MemoryMarshal.AsBytes(tab.Count == 0 ? new int[1] { -1 }.AsSpan() : System.Runtime.InteropServices.CollectionsMarshal.AsSpan(tab)));
            }
            catch { b.Dispose(); a?.Dispose(); un?.Dispose(); tb?.Dispose(); throw; }
            return new LayerSlab { B = b, A = a, Units = un, Tab = tb, Dense = dense, Groups = groups };
        }
        finally { pool.Return(bAll); pool.Return(aAll); }
    }

    /// <summary>Reads <paramref name="count"/> factor elements of any adapter dtype into F32, times <paramref name="scale"/>.</summary>
    private static void ReadFactor(void* src, LoraWeightDType dt, int count, float scale, Span<float> dst)
    {
        switch (dt)
        {
            case LoraWeightDType.F32:
                new ReadOnlySpan<float>(src, count).CopyTo(dst);
                break;
            case LoraWeightDType.F16:
                for (int i = 0; i < count; i++) dst[i] = (float)((Half*)src)[i];
                break;
            case LoraWeightDType.BF16:
                for (int i = 0; i < count; i++) dst[i] = BitConverter.UInt32BitsToSingle((uint)((ushort*)src)[i] << 16);
                break;
            case LoraWeightDType.Q8_0:
                Dequantize.ToFloat32((nint)src, count, QuantizationType.Q8_0, dst.Slice(0, count));
                break;
            default: throw new NotSupportedException($"LoRA factor dtype {dt} is not supported on Vulkan.");
        }
        if (scale != 1f) for (int i = 0; i < count; i++) dst[i] *= scale;
    }

    private static VulkanDevice.Buffer UploadFactors(VulkanDevice device, ReadOnlySpan<float> data, VulkanLoraAdapter.FactorFormat format)
    {
        if (format == VulkanLoraAdapter.FactorFormat.F32) return UploadWords(device, MemoryMarshal.AsBytes(data));
        var bytes = new byte[((data.Length + 1) / 2) * 4];
        var dst = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
        for (int i = 0; i < data.Length; i++)
        {
            if (format == VulkanLoraAdapter.FactorFormat.F16)
            {
                float v = data[i];
                if (!float.IsFinite(v) || Math.Abs(v) > 65504f) throw new ArgumentException($"LoRA factor value {v} does not fit F16; use bf16 or f32 (DOTLLM_VK_LORA_FACTORS).");
                dst[i] = BitConverter.HalfToUInt16Bits((Half)v);
            }
            else
            {
                uint u = BitConverter.SingleToUInt32Bits(data[i]);
                u += 0x7FFFu + ((u >> 16) & 1u);   // round to nearest even
                dst[i] = (ushort)(u >> 16);
            }
        }
        return UploadWords(device, bytes);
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
