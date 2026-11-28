using System.Buffers.Binary;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Interleaved M-RoPE (<c>rope_mrope_f32.comp</c>, issue #2073): the NeoX rotation of <see cref="RopeF32Kernel"/> with a per-row position on three axes
/// (t, y, x) and a per-pair axis table (<c>MropePositions.AxisPerPair</c>). With three equal axes it is bit-identical to <see cref="RopeF32Kernel"/> NeoX.
/// </summary>
public sealed class MropeF32Kernel : IDisposable
{
    private const int WorkgroupSize = 256;
    private const int PushConstantBytes = 8 * sizeof(uint) + sizeof(float);

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    private MropeF32Kernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device; _module = module; _pipeline = pipeline; _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 4);
    }

    /// <summary>Whether <c>rope_mrope_f32.spv</c> is present in <paramref name="spvDir"/>.</summary>
    public static bool IsAvailable(string spvDir) => File.Exists(Path.Combine(spvDir, "rope_mrope_f32.spv"));

    /// <summary>Loads <c>rope_mrope_f32.spv</c> and creates the pipeline.</summary>
    public static MropeF32Kernel Create(VulkanDevice device, string spvDir)
    {
        string path = Path.Combine(spvDir, "rope_mrope_f32.spv");
        if (!File.Exists(path))
            throw new FileNotFoundException($"Vulkan SPIR-V not found: {path}. Build the DotLLM.Vulkan project (glslc compiles native/vulkan/shaders/rope_mrope_f32.comp).");
        var module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[4];
            for (int i = 0; i < 4; i++) bindings[i] = new VkDescriptorBinding((uint)i);
            pipeline = module.CreateComputePipeline("main", bindings, PushConstantBytes);
        }
        catch { module.Dispose(); throw; }
        return new MropeF32Kernel(device, module, pipeline, KernelSupport.CreateDescriptorPool(device, buffersPerSet: 4));
    }

    /// <summary>Drops every cached descriptor set; call when a buffer it names was re-allocated.</summary>
    internal void InvalidateDescriptorCache() => _descriptorCache.Reset();

    /// <summary>Applies M-RoPE (NeoX pairing, standard partial-rotary offset <c>ropeDim/2</c>) to Q and K in place, synchronously.</summary>
    public void Launch(VulkanDevice.Buffer q, VulkanDevice.Buffer k, VulkanDevice.Buffer positions3, VulkanDevice.Buffer axisPerPair,
        int seqLen, int numHeads, int numKvHeads, int headDim, int ropeDim, float theta)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, q, k, positions3, axisPerPair, seqLen, numHeads, numKvHeads, headDim, ropeDim, theta);
        ctx.SubmitAndWait();
    }

    /// <summary>Records M-RoPE into <paramref name="cmdBuf"/> without submitting.</summary>
    /// <param name="cmdBuf">Command buffer being recorded.</param>
    /// <param name="q">Q rows <c>[seqLen, numHeads * headDim]</c> (F32).</param>
    /// <param name="k">K rows <c>[seqLen, numKvHeads * headDim]</c> (F32).</param>
    /// <param name="positions3">Three int32 per row: t, y, x.</param>
    /// <param name="axisPerPair">One uint32 per rotary pair: 0 = t, 1 = y, 2 = x, otherwise position 0.</param>
    /// <param name="seqLen">Rows.</param>
    /// <param name="numHeads">Q heads.</param>
    /// <param name="numKvHeads">K heads.</param>
    /// <param name="headDim">Head width.</param>
    /// <param name="ropeDim">Rotated dims per head.</param>
    /// <param name="theta">RoPE base.</param>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer q, VulkanDevice.Buffer k, VulkanDevice.Buffer positions3, VulkanDevice.Buffer axisPerPair,
        int seqLen, int numHeads, int numKvHeads, int headDim, int ropeDim, float theta)
    {
        if (seqLen <= 0 || numHeads <= 0 || numKvHeads <= 0 || headDim <= 0) throw new ArgumentOutOfRangeException(nameof(seqLen));
        if (ropeDim <= 0 || (ropeDim & 1) != 0 || ropeDim > headDim) throw new ArgumentException($"ropeDim {ropeDim} must be positive, even and <= headDim {headDim}.", nameof(ropeDim));
        if (q.Size < (long)seqLen * numHeads * headDim * sizeof(float)) throw new ArgumentException("Q buffer too small.", nameof(q));
        if (k.Size < (long)seqLen * numKvHeads * headDim * sizeof(float)) throw new ArgumentException("K buffer too small.", nameof(k));
        if (positions3.Size < (long)seqLen * 3 * sizeof(int)) throw new ArgumentException("Positions buffer too small (3 ints per row).", nameof(positions3));
        int half = ropeDim / 2;
        if (axisPerPair.Size < (long)half * sizeof(uint)) throw new ArgumentException("Axis table too small.", nameof(axisPerPair));

        long maxPairs = Math.Max((long)seqLen * numHeads * half, (long)seqLen * numKvHeads * half);
        Span<nint> buffers = stackalloc nint[4] { q.Handle, k.Handle, positions3.Handle, axisPerPair.Handle };
        nint set = _descriptorCache.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);

        Span<byte> pc = stackalloc byte[PushConstantBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(pc[0..], (uint)seqLen);
        BinaryPrimitives.WriteUInt32LittleEndian(pc[4..], (uint)numHeads);
        BinaryPrimitives.WriteUInt32LittleEndian(pc[8..], (uint)numKvHeads);
        BinaryPrimitives.WriteUInt32LittleEndian(pc[12..], (uint)headDim);
        BinaryPrimitives.WriteUInt32LittleEndian(pc[16..], (uint)ropeDim);
        BinaryPrimitives.WriteUInt32LittleEndian(pc[20..], 1u);                 // ropeType: NeoX
        BinaryPrimitives.WriteSingleLittleEndian(pc[24..], theta);
        BinaryPrimitives.WriteUInt32LittleEndian(pc[28..], (uint)ropeDim);      // freqDim
        BinaryPrimitives.WriteUInt32LittleEndian(pc[32..], (uint)half);         // neoxPairOffset
        fixed (byte* p = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)p);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)((maxPairs + WorkgroupSize - 1) / WorkgroupSize), 1, 1);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_descriptorPool != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _descriptorPool, 0);
        _pipeline.Dispose();
        _module.Dispose();
    }
}
