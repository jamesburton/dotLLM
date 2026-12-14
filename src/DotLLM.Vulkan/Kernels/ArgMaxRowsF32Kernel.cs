using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Device greedy argmax of logit rows (<c>argmax_rows_f32.comp</c>, #2239 V3b): <c>ids[idOffset + r]</c> = the first index of row <c>r</c>'s maximum
/// (the first NaN when the row holds one), the same answer as <c>TensorPrimitives.IndexOfMax</c> on the host row. One workgroup per row.
/// With a <c>confOffset</c> the shader also writes <c>ids[confOffset + r]</c> = the float bits of that token's softmax probability (#2239 M2).
/// </summary>
public sealed class ArgMaxRowsF32Kernel : IDisposable
{
    private const int PushConstantBytes = 4 * sizeof(uint);

    /// <summary>SPIR-V file name.</summary>
    public const string SpvFileName = "argmax_rows_f32.spv";

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    private ArgMaxRowsF32Kernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 2);
    }

    /// <summary>True when the SPIR-V is present in <paramref name="spvDir"/>.</summary>
    public static bool IsAvailable(string? spvDir) => spvDir is not null && File.Exists(Path.Combine(spvDir, SpvFileName));

    /// <summary>Creates the kernel, or returns null when the SPIR-V is missing.</summary>
    public static ArgMaxRowsF32Kernel? TryCreate(VulkanDevice device, string? spvDir)
    {
        if (!IsAvailable(spvDir)) return null;
        VulkanModule module = VulkanModule.LoadFromFile(device, Path.Combine(spvDir!, SpvFileName));
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[2];
            bindings[0] = new VkDescriptorBinding(0);
            bindings[1] = new VkDescriptorBinding(1);
            pipeline = module.CreateComputePipeline(entryPoint: "main", bindings: bindings, pushConstantBytes: PushConstantBytes);
        }
        catch
        {
            module.Dispose();
            throw;
        }
        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 2);
        return new ArgMaxRowsF32Kernel(device, module, pipeline, pool);
    }

    /// <summary>Drops cached descriptor sets (call after any buffer they name was freed).</summary>
    internal void InvalidateDescriptorCache() => _descriptorCache.Reset();

    /// <summary>Dispatches recorded so far (test hook).</summary>
    internal long RecordCount { get; private set; }

    /// <summary>Records the argmax of <paramref name="rows"/> rows of <paramref name="logits"/> (row stride <paramref name="rowStride"/>) into <paramref name="ids"/>; <paramref name="confOffset"/> &gt;= 0 also writes each row's top-1 softmax probability (float bits) at <c>ids[confOffset + row]</c>.</summary>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer logits, VulkanDevice.Buffer ids, int rows, int vocab, int rowStride, int idOffset = 0, int confOffset = -1)
    {
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
        if (vocab <= 0 || rowStride < vocab) throw new ArgumentOutOfRangeException(nameof(rowStride));
        if (logits.Size < ((long)(rows - 1) * rowStride + vocab) * sizeof(float)) throw new ArgumentException("Logits buffer too small.", nameof(logits));
        if (ids.Size < (long)(idOffset + rows) * sizeof(uint)) throw new ArgumentException("Id buffer too small.", nameof(ids));
        if (confOffset >= 0 && ids.Size < (long)(confOffset + rows) * sizeof(uint)) throw new ArgumentException("Id buffer too small for the confidence slots.", nameof(ids));

        Span<nint> buffers = stackalloc nint[2] { logits.Handle, ids.Handle };
        nint descriptorSet = _descriptorCache.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, descriptorSet, 0, 0);
        Span<uint> pc = stackalloc uint[4] { (uint)vocab, (uint)rowStride, (uint)idOffset, confOffset >= 0 ? (uint)confOffset : 0xFFFFFFFFu };
        fixed (uint* pcPtr = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)pcPtr);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)rows, 1, 1);
        RecordCount++;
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
