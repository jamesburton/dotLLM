using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Device-side lossless F32 to BF16 narrowing of a GDN gate that DirectStorage loaded into a transient device buffer (#2082). The kernel writes the BF16
/// pairs and ORs the dropped low halves into a flag word; zero means the F32 values were all exactly BF16.
/// </summary>
internal sealed class GdnGateNarrowF32Kernel : IDisposable
{
    private const int WorkgroupSize = 256;
    private const int PushConstantBytes = sizeof(uint);

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<VulkanDevice, GdnGateNarrowF32Kernel> s_byDevice = new();
    private static readonly object s_lock = new();

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    private GdnGateNarrowF32Kernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 3);
    }

    /// <summary>The kernel of <paramref name="device"/> (created on first use from the resolved SPIR-V directory); null when the SPIR-V is absent.</summary>
    internal static GdnGateNarrowF32Kernel? For(VulkanDevice device)
    {
        lock (s_lock)
        {
            if (s_byDevice.TryGetValue(device, out var k)) return k;
            string path = Path.Combine(VulkanModelLoader.ResolveSpvDir(), "gdn_gate_narrow_f32_bf16.spv");
            if (!File.Exists(path)) return null;
            var created = Create(device, path);
            s_byDevice.Add(device, created);
            return created;
        }
    }

    /// <summary>Disposes the device's kernel (called from the device's own disposal, before its handle goes away).</summary>
    internal static void Forget(VulkanDevice device)
    {
        lock (s_lock)
        {
            if (!s_byDevice.TryGetValue(device, out var k)) return;
            s_byDevice.Remove(device);
            k.Dispose();
        }
    }

    internal static GdnGateNarrowF32Kernel Create(VulkanDevice device, string spvPath)
    {
        VulkanModule module = VulkanModule.LoadFromFile(device, spvPath);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[3];
            bindings[0] = new VkDescriptorBinding(0);
            bindings[1] = new VkDescriptorBinding(1);
            bindings[2] = new VkDescriptorBinding(2);
            pipeline = module.CreateComputePipeline(entryPoint: "main", bindings: bindings, pushConstantBytes: PushConstantBytes);
        }
        catch
        {
            module.Dispose();
            throw;
        }
        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3);
        return new GdnGateNarrowF32Kernel(device, module, pipeline, pool);
    }

    /// <summary>
    /// Narrows <paramref name="count"/> (even) F32 values of <paramref name="src"/> into a new device-local BF16 buffer. Returns null, with nothing
    /// kept, when any value is not exactly BF16 (<paramref name="src"/> is untouched either way).
    /// </summary>
    internal unsafe VulkanDevice.Buffer? TryNarrow(VulkanDevice.Buffer src, long count, Func<long, VulkanDevice.Buffer>? allocate = null)
    {
        if (count <= 0 || (count & 1) != 0) throw new ArgumentOutOfRangeException(nameof(count));
        if (src.Size < count * sizeof(float)) throw new ArgumentException("src buffer too small.", nameof(src));
        long words = count / 2;
        var dst = allocate?.Invoke(words * sizeof(uint)) ?? _device.AllocateDeviceLocal(words * sizeof(uint));
        VulkanDevice.Buffer? flag = null;
        bool keep = false;
        try
        {
            flag = _device.AllocateHostReadback(sizeof(uint));
            _device.Upload(new byte[sizeof(uint)], flag);
            _descriptorCache.Reset();   // the three buffers are fresh handles; never reuse a set keyed on a recycled one
            using var ctx = _device.CreateSubmitContext();
            ctx.Begin();
            nint cmdBuf = ctx.CommandBuffer;
            Span<nint> buffers = stackalloc nint[3] { src.Handle, dst.Handle, flag.Handle };
            nint set = _descriptorCache.GetOrCreate(buffers);
            VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
            VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);
            uint pushWords = checked((uint)words);
            VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, sizeof(uint), (nint)(&pushWords));
            VulkanApi.vkCmdDispatch(cmdBuf, (uint)((words + WorkgroupSize - 1) / WorkgroupSize), 1, 1);
            KernelSupport.ComputeToHostBarrier(cmdBuf);
            ctx.SubmitAndWait();

            var raw = new float[1];
            _device.Download(flag, raw);
            keep = BitConverter.SingleToUInt32Bits(raw[0]) == 0;
            return keep ? dst : null;
        }
        finally
        {
            flag?.Dispose();
            if (!keep) dst.Dispose();
        }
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
