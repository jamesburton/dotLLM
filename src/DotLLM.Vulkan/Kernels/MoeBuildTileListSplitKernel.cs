using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// #2239 prefill-B: builds TWO grouped-MoE work lists from the group offsets (<c>moe_build_tile_list_split.comp</c>): experts owning at most
/// <see cref="SmallMax"/> rows get one 16-row tile (list A, from <c>numExperts + 1</c>), the others 32-row tiles (list B, from
/// <see cref="ListBBase"/>). Four indirect argument triples: gate/up A, down A, gate/up B, down B (<see cref="MoeBuildTileListKernel.ArgsStrideBytes"/> apart).
/// Fits the buffer sized by <see cref="MoeBuildTileListKernel.OffsetsBufferUints"/>.
/// </summary>
public sealed class MoeBuildTileListSplitKernel : IDisposable
{
    /// <summary>SPIR-V file name.</summary>
    public const string SpvFileName = "moe_build_tile_list_split.spv";

    /// <summary>Largest per-expert row count that takes the 16-row list.</summary>
    public const int SmallMax = 16;

    /// <summary>Tile height of the second list.</summary>
    public const int BigRows = 32;

    /// <summary>Bytes of the four argument triples.</summary>
    public const int ArgsBytes = 4 * MoeBuildTileListKernel.ArgsStrideBytes;

    private const int PushConstantBytes = 5 * sizeof(uint);

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    private MoeBuildTileListSplitKernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 2);
    }

    /// <summary>First uint of list B for <paramref name="numExperts"/> experts.</summary>
    public static int ListBBase(int numExperts) => 3 * numExperts + 1;

    /// <summary>Loads the SPIR-V; null when absent.</summary>
    public static MoeBuildTileListSplitKernel? TryCreate(VulkanDevice device, string spvDir)
    {
        string path = Path.Combine(spvDir, SpvFileName);
        if (!File.Exists(path)) return null;
        var module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[2];
            bindings[0] = new VkDescriptorBinding(0);
            bindings[1] = new VkDescriptorBinding(1);
            pipeline = module.CreateComputePipeline("main", bindings, PushConstantBytes);
        }
        catch
        {
            module.Dispose();
            throw;
        }
        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 2);
        return new MoeBuildTileListSplitKernel(device, module, pipeline, pool);
    }

    internal void InvalidateDescriptorCache() => _descriptorCache.Reset();

    /// <summary>Records the build (one workgroup). A <see cref="KernelSupport.ComputeToIndirectAndComputeBarrier"/> must separate it from the consumers.</summary>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer offsetsAndTiles, VulkanDevice.Buffer args, int numExperts, int mTiles0, int mTiles1)
    {
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));
        if (args.Size < ArgsBytes) throw new ArgumentException("args buffer too small.", nameof(args));
        Span<nint> buffers = stackalloc nint[2] { offsetsAndTiles.Handle, args.Handle };
        nint set = _descriptorCache.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);
        Span<uint> pc = stackalloc uint[5] { (uint)numExperts, (uint)mTiles0, (uint)mTiles1, SmallMax, BigRows };
        fixed (uint* p = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)p);
        VulkanApi.vkCmdDispatch(cmdBuf, 1, 1, 1);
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
