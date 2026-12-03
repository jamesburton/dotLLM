using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Packed indexed per-expert LoRA delta for routed MoE expanded rows (#2121). All of a layer's adapted experts of one projection are packed into ONE factor pair plus a
/// <c>slotOf[expert]</c> table, so a (layer, projection) costs one descriptor set and one dispatch however many experts the adapter targets (a per-expert buffer pair made 768 sets per
/// layer on a 256-expert model and overflowed the descriptor cache on the second layer). The shader picks the expert from <c>indices[row]</c>; rows routed to an expert the adapter does not
/// target are untouched. Factors are F16 / BF16 (the default, widened in registers) or F32 (the measurement control), F32 accumulate; one workgroup per (64 output columns, row), the
/// rank-sized <c>B x</c> reduction lives in shared memory (F32, never stored). Rank is bounded by <see cref="MaxRank"/>.
/// </summary>
public sealed class MoeIndexedLoraDeltaW16Kernel : IDisposable
{
    /// <summary>Largest supported rank (the shader's shared tmp).</summary>
    public const int MaxRank = 32;
    private const int WorkgroupX = 64;
    // outputDim, inputDim, rank, rows, numExperts, fmt (all u32)
    private const int PushConstantBytes = 6 * sizeof(uint);
    private const int Buffers = 6;

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    private MoeIndexedLoraDeltaW16Kernel(
        VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: Buffers);
    }

    /// <summary>Loads <c>moe_indexed_lora_delta_w16.spv</c> from <paramref name="spvDir"/>.</summary>
    public static MoeIndexedLoraDeltaW16Kernel Create(VulkanDevice device, string spvDir)
    {
        string path = Path.Combine(spvDir, "moe_indexed_lora_delta_w16.spv");
        if (!File.Exists(path))
            throw new FileNotFoundException(
                $"Vulkan SPIR-V not found: {path}. Run native/vulkan/build.sh (or build.ps1) after installing the Vulkan SDK.");

        VulkanModule module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[Buffers];
            for (uint i = 0; i < Buffers; i++) bindings[(int)i] = new VkDescriptorBinding(i);
            pipeline = module.CreateComputePipeline(
                entryPoint: "main",
                bindings: bindings,
                pushConstantBytes: PushConstantBytes);
        }
        catch
        {
            module.Dispose();
            throw;
        }

        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: Buffers);
        return new MoeIndexedLoraDeltaW16Kernel(device, module, pipeline, pool);
    }

    /// <summary>Drops every cached descriptor set; call when scratch buffers or the active adapter changed.</summary>
    internal void InvalidateDescriptorCache() => _descriptorCache.Reset();

    /// <summary>Sets currently cached (test / admission seam).</summary>
    internal int CachedSets => _descriptorCache.Count;

    /// <summary>Synchronous launch — wraps <see cref="Record"/>; used by unit tests.</summary>
    public void Launch(
        VulkanDevice.Buffer x, VulkanDevice.Buffer indices, VulkanDevice.Buffer slotOf,
        VulkanDevice.Buffer bWeight, VulkanDevice.Buffer aWeight, VulkanDevice.Buffer y,
        int rows, int inputDim, int outputDim, int rank, int numExperts, int fmt)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, x, indices, slotOf, bWeight, aWeight, y, rows, inputDim, outputDim, rank, numExperts, fmt);
        ctx.SubmitAndWait();
    }

    /// <summary>Records the packed LoRA delta dispatch. <paramref name="fmt"/>: 0 = F16, 1 = BF16, 2 = F32 factors.</summary>
    public unsafe void Record(
        nint cmdBuf,
        VulkanDevice.Buffer x, VulkanDevice.Buffer indices, VulkanDevice.Buffer slotOf,
        VulkanDevice.Buffer bWeight, VulkanDevice.Buffer aWeight, VulkanDevice.Buffer y,
        int rows, int inputDim, int outputDim, int rank, int numExperts, int fmt)
    {
        if (rank > MaxRank) throw new ArgumentOutOfRangeException(nameof(rank), $"rank {rank} exceeds {MaxRank}.");
        if (fmt is not (0 or 1 or 2)) throw new ArgumentOutOfRangeException(nameof(fmt));
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
        if (inputDim <= 0) throw new ArgumentOutOfRangeException(nameof(inputDim));
        if (outputDim <= 0) throw new ArgumentOutOfRangeException(nameof(outputDim));
        if (rank <= 0) throw new ArgumentOutOfRangeException(nameof(rank));
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));

        long xBytes = (long)rows * inputDim * sizeof(float);
        long idxBytes = (long)rows * sizeof(int);
        if (x.Size < xBytes) throw new ArgumentException("x buffer too small.", nameof(x));
        if (indices.Size < idxBytes) throw new ArgumentException("indices buffer too small.", nameof(indices));
        if (slotOf.Size < (long)numExperts * sizeof(int)) throw new ArgumentException("slot table too small.", nameof(slotOf));
        if (y.Size < (long)rows * outputDim * sizeof(float)) throw new ArgumentException("y buffer too small.", nameof(y));

        Span<nint> buffers = stackalloc nint[Buffers]
        {
            x.Handle, indices.Handle, slotOf.Handle, bWeight.Handle, aWeight.Handle, y.Handle,
        };
        nint descriptorSet = _descriptorCache.GetOrCreate(buffers);

        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(
            cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout,
            0, 1, descriptorSet, 0, 0);

        Span<byte> pcBytes = stackalloc byte[PushConstantBytes];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes, (uint)outputDim);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes[4..], (uint)inputDim);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes[8..], (uint)rank);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes[12..], (uint)rows);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes[16..], (uint)numExperts);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes[20..], (uint)fmt);
        fixed (byte* pcPtr = pcBytes)
        {
            VulkanApi.vkCmdPushConstants(
                cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute,
                0, PushConstantBytes, (nint)pcPtr);
        }

        uint groupX = (uint)((outputDim + WorkgroupX - 1) / WorkgroupX);
        VulkanApi.vkCmdDispatch(cmdBuf, groupX, (uint)rows, 1);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_descriptorPool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _descriptorPool, 0);
        _pipeline.Dispose();
        _module.Dispose();
    }
}
