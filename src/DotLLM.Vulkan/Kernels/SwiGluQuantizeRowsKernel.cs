using DotLLM.Core.Configuration;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Fused gated activation + row-wise Q8_1 quantization for the generic-MoE decode arm (#912): <c>xq/xds = Q8_1(act(gate, up))</c> in one dispatch,
/// where <c>act</c> is SwiGLU or the gpt-oss clamped SwiGLU, replacing the activation → barrier → <see cref="QuantizeQ8_1RowsKernel"/> pair in
/// front of the routed-expert down projection. Rows are contiguous runs of 32-blocks (row length a multiple of 32) so the whole
/// <c>[rows * K]</c> activation is processed as one flat run, one thread per block. Bit-identical to the standalone pair (the F32 activation is
/// simply not materialised; LoRA, which reads it, never takes the MMVQ arm).
/// </summary>
public sealed class SwiGluQuantizeRowsKernel : IDisposable
{
    /// <summary>Elements per Q8_1 block.</summary>
    public const int GroupSize = QuantFormat.LegacyGroupSize;

    private const int BuffersPerSet = 4;
    private const int PushConstantBytes = 4 * sizeof(uint); // blocks, mode, alpha, limit
    private const int ThreadsPerGroup = 64;

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private readonly VulkanModule? _coalModule;
    private readonly ComputePipeline? _coalPipeline;
    private readonly nint _coalPool;
    private readonly DescriptorSetCache? _coalCache;
    private bool _disposed;

    /// <summary>
    /// #2239 V4: record the coalesced twin (<c>swiglu_quantize_q8_1_rows_coal.spv</c>, eight lanes per 32-block, vec4 loads) instead of the
    /// one-thread-per-block kernel. Bit-identical output. On by default; <c>DOTLLM_VK_SWIGLU_Q8_COAL=0</c> (or setting this) restores the original.
    /// </summary>
    public static bool Coalesced { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_SWIGLU_Q8_COAL") != "0";

    /// <summary>Whether the coalesced twin was loaded (its SPIR-V present and the device has clustered subgroup ops).</summary>
    public bool HasCoalesced => _coalPipeline is not null;

    private SwiGluQuantizeRowsKernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool,
        VulkanModule? coalModule, ComputePipeline? coalPipeline)
    {
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: BuffersPerSet);
        _coalModule = coalModule;
        _coalPipeline = coalPipeline;
        if (coalPipeline is not null)
        {
            _coalPool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: (uint)BuffersPerSet);
            _coalCache = new DescriptorSetCache(device, _coalPool, coalPipeline, buffersPerSet: BuffersPerSet);
        }
    }

    /// <summary>Loads <c>swiglu_quantize_q8_1_rows.spv</c>; <c>null</c> when the SPIR-V is missing.</summary>
    public static SwiGluQuantizeRowsKernel? TryCreate(VulkanDevice device, string spvDir)
    {
        string path = Path.Combine(spvDir, "swiglu_quantize_q8_1_rows.spv");
        if (!File.Exists(path))
            return null;
        var module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[BuffersPerSet];
            for (int i = 0; i < BuffersPerSet; i++)
                bindings[i] = new VkDescriptorBinding((uint)i);
            pipeline = module.CreateComputePipeline(entryPoint: "main", bindings: bindings, pushConstantBytes: PushConstantBytes);
        }
        catch
        {
            module.Dispose();
            throw;
        }
        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: (uint)BuffersPerSet);
        VulkanModule? coalModule = null;
        ComputePipeline? coalPipeline = null;
        string coalPath = Path.Combine(spvDir, "swiglu_quantize_q8_1_rows_coal.spv");
        // The coalesced twin needs 8-lane clustered subgroup ops inside one subgroup: a subgroup of >= 8 lanes AND the CLUSTERED operation bit
        // (the size alone does not imply it: that bit is optional per vendor).
        if (File.Exists(coalPath) && device.SubgroupSize >= 8 && device.HasClusteredSubgroupOps)
        {
            coalModule = VulkanModule.LoadFromFile(device, coalPath);
            try
            {
                Span<VkDescriptorBinding> b = stackalloc VkDescriptorBinding[BuffersPerSet];
                for (int i = 0; i < BuffersPerSet; i++) b[i] = new VkDescriptorBinding((uint)i);
                coalPipeline = coalModule.CreateComputePipeline(entryPoint: "main", bindings: b, pushConstantBytes: PushConstantBytes);
            }
            catch
            {
                coalModule.Dispose();
                coalModule = null;
                coalPipeline = null;
            }
        }
        return new SwiGluQuantizeRowsKernel(device, module, pipeline, pool, coalModule, coalPipeline);
    }

    /// <summary>Drops every cached descriptor set; call when scratch buffers have been re-allocated.</summary>
    internal void InvalidateDescriptorCache()
    {
        _descriptorCache.Reset();
        _coalCache?.Reset();
    }

    /// <summary>
    /// Records <c>Q8_1(act(gate, up))</c> over <paramref name="n"/> elements (<paramref name="n"/> a multiple of 32; the quantization rows are the
    /// consecutive 32-blocks, so any row length that divides into 32-blocks gives the same bytes as the per-row quantizer).
    /// </summary>
    /// <param name="cmdBuf">Open command buffer.</param>
    /// <param name="gate">F32 gate, <c>[n]</c>.</param>
    /// <param name="up">F32 up, <c>[n]</c>.</param>
    /// <param name="xq">Packed int8 out, <c>n/4</c> uints.</param>
    /// <param name="xds">(scale, sum) out, <c>n/32</c> vec2.</param>
    /// <param name="n">Element count.</param>
    /// <param name="oai"><c>true</c> = gpt-oss clamped SwiGLU (alpha 1.702, limit 7), <c>false</c> = plain SwiGLU.</param>
    public void Record(nint cmdBuf, VulkanDevice.Buffer gate, VulkanDevice.Buffer up, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds, int n, bool oai)
        => Record(cmdBuf, gate, up, xq, xds, n, oai, Coalesced);

    /// <summary>Same as <see cref="Record(nint, VulkanDevice.Buffer, VulkanDevice.Buffer, VulkanDevice.Buffer, VulkanDevice.Buffer, int, bool)"/> with the variant chosen explicitly (tests / A/B).</summary>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer gate, VulkanDevice.Buffer up, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds, int n, bool oai, bool coalesced)
    {
        if (n <= 0 || (n % GroupSize) != 0) throw new ArgumentException($"n must be a positive multiple of {GroupSize}, got {n}", nameof(n));
        long bytes = (long)n * sizeof(float);
        if (gate.Size < bytes) throw new ArgumentException("Gate buffer too small.", nameof(gate));
        if (up.Size < bytes) throw new ArgumentException("Up buffer too small.", nameof(up));
        if (xq.Size < QuantizeQ8_1RowsKernel.PackedBytes(1, n)) throw new ArgumentException("Packed output buffer too small.", nameof(xq));
        if (xds.Size < QuantizeQ8_1RowsKernel.ScaleBytes(1, n)) throw new ArgumentException("Scale output buffer too small.", nameof(xds));

        bool coal = coalesced && _coalPipeline is not null && CoalescedFits(n, _device.MaxComputeWorkGroupCountX);
        var pipe = coal ? _coalPipeline! : _pipeline;
        Span<nint> buffers = stackalloc nint[BuffersPerSet] { gate.Handle, up.Handle, xq.Handle, xds.Handle };
        nint descriptorSet = coal ? _coalCache!.GetOrCreate(buffers) : _descriptorCache.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, pipe.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, pipe.Layout, 0, 1, descriptorSet, 0, 0);

        int blocks = n / GroupSize;
        Span<uint> pc = stackalloc uint[4]
        {
            (uint)blocks, oai ? 1u : 0u,
            BitConverter.SingleToUInt32Bits(VulkanGptOssKernels.SwiGluOaiAlpha), BitConverter.SingleToUInt32Bits(VulkanGptOssKernels.SwiGluOaiLimit),
        };
        fixed (uint* pcPtr = pc)
        {
            VulkanApi.vkCmdPushConstants(cmdBuf, pipe.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)pcPtr);
        }
        long groups = Workgroups(n, coal);
        if (groups > _device.MaxComputeWorkGroupCountX)
            throw new NotSupportedException($"swiglu_quantize_q8_1_rows over {n} elements needs {groups} workgroups; the device allows {_device.MaxComputeWorkGroupCountX} per dispatch.");
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)groups, 1, 1);
    }

    /// <summary>Workgroups (X) of one dispatch over <paramref name="n"/> elements: the coalesced twin runs 8 lanes per 32-block (n/256), the one-thread kernel one lane per block (n/2048).</summary>
    internal static long Workgroups(long n, bool coalesced)
    {
        long threads = n / GroupSize * (coalesced ? 8 : 1);
        return (threads + ThreadsPerGroup - 1) / ThreadsPerGroup;
    }

    /// <summary>
    /// Whether the coalesced twin's dispatch over <paramref name="n"/> elements fits <paramref name="maxGroupsX"/> (<c>maxComputeWorkGroupCount[0]</c>,
    /// spec minimum 65535: ~16.7M elements, e.g. 4096 rows of the 512 x top-8 grouped-prefill caller). Above it the one-thread kernel (8x fewer groups) is recorded.
    /// </summary>
    internal static bool CoalescedFits(long n, uint maxGroupsX) => Workgroups(n, coalesced: true) <= maxGroupsX;

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_descriptorPool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _descriptorPool, 0);
        if (_coalPool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _coalPool, 0);
        _pipeline.Dispose();
        _module.Dispose();
        _coalPipeline?.Dispose();
        _coalModule?.Dispose();
    }
}
