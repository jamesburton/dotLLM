using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// DoRA epilogue at the routed-expert sites (#2375): <c>y[n, c] *= g[indices[n]][c]</c> over the F32 expanded rows <c>[rows, cols]</c> that already hold the expert
/// projection plus its packed LoRA delta (expert projections carry no bias). <c>g</c> is one F16 table <c>[numExperts, cols]</c>. Records into the caller's command buffer; the caller owns the barriers.
/// </summary>
public sealed class LoraDoraEpilogueExpertsKernel : IDisposable
{
    private const int WorkgroupSize = 256;
    private const int PushConstantBytes = 5 * sizeof(uint);

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _pool;
    private readonly DescriptorSetCache _cache;
    private bool _disposed;

    /// <summary>Test seam (mutant): read g one feature off.</summary>
    internal static bool TestShiftG;

    /// <summary>Test seam (mutant): read the table row of expert <c>(e + offset) % numExperts</c> (a wrong-expert / wrong-stride lookup); 0 in production.</summary>
    internal static int TestExpertOffset;

    private LoraDoraEpilogueExpertsKernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device; _module = module; _pipeline = pipeline; _pool = pool;
        _cache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 3);
    }

    /// <summary>Loads <c>lora_dora_epilogue_experts.spv</c> from <paramref name="spvDir"/>.</summary>
    public static LoraDoraEpilogueExpertsKernel Create(VulkanDevice device, string spvDir)
    {
        string path = Path.Combine(spvDir, "lora_dora_epilogue_experts.spv");
        if (!File.Exists(path))
            throw new FileNotFoundException($"Vulkan SPIR-V not found: {path}. Compile native/vulkan/shaders/lora_dora_epilogue_experts.comp (glslc) into native/vulkan/spv.");
        VulkanModule module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> b = stackalloc VkDescriptorBinding[3];
            b[0] = new VkDescriptorBinding(0); b[1] = new VkDescriptorBinding(1); b[2] = new VkDescriptorBinding(2);
            pipeline = module.CreateComputePipeline("main", b, PushConstantBytes);
        }
        catch { module.Dispose(); throw; }
        return new LoraDoraEpilogueExpertsKernel(device, module, pipeline, KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3));
    }

    /// <summary>Drops every cached descriptor set (a bound buffer was reallocated).</summary>
    internal void InvalidateDescriptorCache() => _cache.Reset();

    /// <summary>Synchronous launch for tests.</summary>
    public void Launch(VulkanDevice.Buffer g, VulkanDevice.Buffer y, VulkanDevice.Buffer indices, int rows, int cols, int numExperts)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, g, y, indices, rows, cols, numExperts);
        ctx.SubmitAndWait();
    }

    /// <summary>Records the in-place epilogue over <paramref name="rows"/> expanded rows; <paramref name="indices"/> holds each row's expert id.</summary>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer g, VulkanDevice.Buffer y, VulkanDevice.Buffer indices, int rows, int cols, int numExperts)
    {
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
        if (cols <= 0) throw new ArgumentOutOfRangeException(nameof(cols));
        if (y.Size < (long)rows * cols * sizeof(float)) throw new ArgumentException("y buffer too small.", nameof(y));
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));
        if (g.Size < ((long)numExperts * cols + 1 & ~1L) * sizeof(ushort)) throw new ArgumentException("g buffer too small.", nameof(g));
        if (indices.Size < (long)rows * sizeof(int)) throw new ArgumentException("indices buffer too small.", nameof(indices));
        Span<nint> bufs = stackalloc nint[3] { g.Handle, y.Handle, indices.Handle };
        nint set = _cache.GetOrCreate(bufs);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);
        Span<uint> pc = stackalloc uint[5] { (uint)rows, (uint)cols, (uint)numExperts, TestShiftG ? 1u : 0u, (uint)TestExpertOffset };
        fixed (uint* p = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)p);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)(((long)rows * cols + WorkgroupSize - 1) / WorkgroupSize), 1, 1);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_pool != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _pool, 0);
        _pipeline.Dispose();
        _module.Dispose();
    }
}
