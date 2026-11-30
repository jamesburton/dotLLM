using System.Buffers.Binary;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Image-row injection (<c>embed_inject_f16_f32.comp</c>, issue #2073): replaces rows of the F32 hidden stream by F16 rows of a compact staging buffer
/// (selector <c>0xFFFFFFFF</c> = keep), widening in registers at the write.
/// </summary>
public sealed class EmbedInjectF16Kernel : IDisposable
{
    /// <summary>Selector value that leaves a hidden row untouched.</summary>
    public const uint KeepRow = 0xFFFFFFFFu;

    private const int WorkgroupSize = 256;
    private const int PushConstantBytes = 2 * sizeof(uint);

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    private EmbedInjectF16Kernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device; _module = module; _pipeline = pipeline; _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 3);
    }

    /// <summary>Whether <c>embed_inject_f16_f32.spv</c> is present in <paramref name="spvDir"/>.</summary>
    public static bool IsAvailable(string spvDir) => File.Exists(Path.Combine(spvDir, "embed_inject_f16_f32.spv"));

    /// <summary>Loads <c>embed_inject_f16_f32.spv</c> and creates the pipeline.</summary>
    public static EmbedInjectF16Kernel Create(VulkanDevice device, string spvDir)
    {
        string path = Path.Combine(spvDir, "embed_inject_f16_f32.spv");
        if (!File.Exists(path))
            throw new FileNotFoundException($"Vulkan SPIR-V not found: {path}. Build the DotLLM.Vulkan project (glslc compiles native/vulkan/shaders/embed_inject_f16_f32.comp).");
        var module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[3];
            for (int i = 0; i < 3; i++) bindings[i] = new VkDescriptorBinding((uint)i);
            pipeline = module.CreateComputePipeline("main", bindings, PushConstantBytes);
        }
        catch { module.Dispose(); throw; }
        return new EmbedInjectF16Kernel(device, module, pipeline, KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3));
    }

    /// <summary>Drops every cached descriptor set; call when a buffer it names was re-allocated.</summary>
    internal void InvalidateDescriptorCache() => _descriptorCache.Reset();

    /// <summary>Records the injection into <paramref name="cmdBuf"/>.</summary>
    /// <param name="cmdBuf">Command buffer being recorded.</param>
    /// <param name="hidden">F32 hidden stream <c>[nRows, hiddenSize]</c>.</param>
    /// <param name="rowsF16">Compact F16 rows <c>[nCompact, hiddenSize]</c>.</param>
    /// <param name="selector">One uint32 per hidden row: the compact row index, or <see cref="KeepRow"/>.</param>
    /// <param name="nRows">Hidden rows.</param>
    /// <param name="hiddenSize">Row width (even).</param>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer hidden, VulkanDevice.Buffer rowsF16, VulkanDevice.Buffer selector, int nRows, int hiddenSize)
    {
        if (nRows <= 0) throw new ArgumentOutOfRangeException(nameof(nRows));
        if (hiddenSize <= 0 || (hiddenSize & 1) != 0) throw new ArgumentException("hiddenSize must be positive and even.", nameof(hiddenSize));
        if (hidden.Size < (long)nRows * hiddenSize * sizeof(float)) throw new ArgumentException("Hidden buffer too small.", nameof(hidden));
        if (selector.Size < (long)nRows * sizeof(uint)) throw new ArgumentException("Selector buffer too small.", nameof(selector));

        Span<nint> buffers = stackalloc nint[3] { hidden.Handle, rowsF16.Handle, selector.Handle };
        nint set = _descriptorCache.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);
        Span<byte> pc = stackalloc byte[PushConstantBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(pc[0..], (uint)nRows);
        BinaryPrimitives.WriteUInt32LittleEndian(pc[4..], (uint)hiddenSize);
        fixed (byte* p = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)p);
        long threads = (long)nRows * (hiddenSize / 2);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)((threads + WorkgroupSize - 1) / WorkgroupSize), 1, 1);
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
