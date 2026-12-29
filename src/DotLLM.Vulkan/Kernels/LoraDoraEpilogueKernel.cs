using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// DoRA epilogue at a layer site (#2375): <c>y[r, c] = g[c] * y[r, c] + (1 - g[c]) * bias[c]</c> over an F32 <c>[rows, cols]</c> output that already holds
/// <c>W0 x + bias + s B A x</c>. <c>g</c> is an F16 per-output vector (two per word). Records into the caller's command buffer; the caller owns the barriers.
/// </summary>
public sealed class LoraDoraEpilogueKernel : IDisposable
{
    private const int WorkgroupSize = 256;
    private const int PushConstantBytes = 4 * sizeof(uint);

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _pool;
    private readonly DescriptorSetCache _cache;
    private bool _disposed;

    /// <summary>Test seam (mutant): read g one feature off.</summary>
    internal static bool TestShiftG;

    private LoraDoraEpilogueKernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device; _module = module; _pipeline = pipeline; _pool = pool;
        _cache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 3);
    }

    /// <summary>Loads <c>lora_dora_epilogue.spv</c> from <paramref name="spvDir"/>.</summary>
    public static LoraDoraEpilogueKernel Create(VulkanDevice device, string spvDir)
    {
        string path = Path.Combine(spvDir, "lora_dora_epilogue.spv");
        if (!File.Exists(path))
            throw new FileNotFoundException($"Vulkan SPIR-V not found: {path}. Compile native/vulkan/shaders/lora_dora_epilogue.comp (glslc) into native/vulkan/spv.");
        VulkanModule module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> b = stackalloc VkDescriptorBinding[3];
            b[0] = new VkDescriptorBinding(0); b[1] = new VkDescriptorBinding(1); b[2] = new VkDescriptorBinding(2);
            pipeline = module.CreateComputePipeline("main", b, PushConstantBytes);
        }
        catch { module.Dispose(); throw; }
        return new LoraDoraEpilogueKernel(device, module, pipeline, KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3));
    }

    /// <summary>Drops every cached descriptor set (a bound buffer was reallocated).</summary>
    internal void InvalidateDescriptorCache() => _cache.Reset();

    /// <summary>Synchronous launch for tests.</summary>
    public void Launch(VulkanDevice.Buffer g, VulkanDevice.Buffer y, VulkanDevice.Buffer? bias, int rows, int cols)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, g, y, bias, rows, cols);
        ctx.SubmitAndWait();
    }

    /// <summary>Records the in-place epilogue. <paramref name="bias"/> null means no bias (<c>y *= g</c>).</summary>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer g, VulkanDevice.Buffer y, VulkanDevice.Buffer? bias, int rows, int cols)
    {
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
        if (cols <= 0) throw new ArgumentOutOfRangeException(nameof(cols));
        if (y.Size < (long)rows * cols * sizeof(float)) throw new ArgumentException("y buffer too small.", nameof(y));
        if (g.Size < (long)((cols + 1) & ~1) * sizeof(ushort)) throw new ArgumentException("g buffer too small.", nameof(g));
        if (bias is not null && bias.Size < (long)cols * sizeof(float)) throw new ArgumentException("bias buffer too small.", nameof(bias));
        Span<nint> bufs = stackalloc nint[3] { g.Handle, y.Handle, (bias ?? g).Handle };   // the bias slot is never read without a bias
        nint set = _cache.GetOrCreate(bufs);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);
        Span<uint> pc = stackalloc uint[4] { (uint)rows, (uint)cols, bias is null ? 0u : 1u, TestShiftG ? 1u : 0u };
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
