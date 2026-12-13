using DotLLM.Core.Configuration;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Q8_0 decode GEMV on an F32 activation over two weight tensors that share K, one dispatch, two outputs (#2239 D2): rows <c>[0, m0)</c> read
/// <c>weights0</c> into <c>y0</c>, rows <c>[m0, m0 + m1)</c> read <c>weights1</c> into <c>y1</c>. The qwen4exp gated-residual read at one row uses it
/// for the low-rank down (256 rows) and the write-gain inject (4 rows) together, the m = 260 GEMV llama.cpp runs on its merged
/// <c>hc_*_down_inject</c> tensor, with no Q8_1 quantise of the activation. Wave32-pinned only.
/// </summary>
public sealed class MatMulQ8_0F32InPairKernel : IDisposable
{
    private const int BuffersPerSet = 5;
    private const int PushConstantBytes = 4 * sizeof(uint);   // M0, M1, K, blocksPerRow

    private readonly int _rows;
    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    private MatMulQ8_0F32InPairKernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool, int rows)
    {
        _rows = rows;
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: BuffersPerSet);
    }

    /// <summary>
    /// Loads <c>matmul_q8_0_f32in_pair.spv</c>. Null when the SPV is missing or the wave32 pin is unavailable (the shader indexes subgroups as
    /// <c>tid / 32</c>). <paramref name="rows"/> * <paramref name="ksplit"/> must be 4.
    /// </summary>
    public static MatMulQ8_0F32InPairKernel? TryCreate(VulkanDevice device, string spvDir, int rows = 1, int ksplit = 4)
    {
        if (rows < 1 || ksplit < 1 || rows * ksplit != 4) throw new ArgumentOutOfRangeException(nameof(rows), "the shader's workgroup is 4 subgroups: rows * ksplit must be 4");
        string path = Path.Combine(spvDir, "matmul_q8_0_f32in_pair.spv");
        if (!File.Exists(path)) return null;

        uint requiredSubgroupSize = Wave32SubgroupControl.RequiredSubgroupSizeFor(device);
        if (requiredSubgroupSize != 32) return null;

        var module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[BuffersPerSet];
            for (int i = 0; i < BuffersPerSet; i++) bindings[i] = new VkDescriptorBinding((uint)i);
            pipeline = module.CreateComputePipeline(
                entryPoint: "main",
                bindings: bindings,
                pushConstantBytes: PushConstantBytes,
                requiredSubgroupSize: requiredSubgroupSize,
                specConstants: new[] { (uint)rows, (uint)ksplit });
        }
        catch
        {
            module.Dispose();
            throw;
        }

        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: BuffersPerSet);
        return new MatMulQ8_0F32InPairKernel(device, module, pipeline, pool, rows);
    }

    /// <summary>Drops every cached descriptor set; call when scratch buffers have been re-allocated.</summary>
    internal void InvalidateDescriptorCache() => _descriptorCache.Reset();

    /// <summary>Synchronous launch - wraps <see cref="Record"/>; used by unit tests.</summary>
    public void Launch(VulkanDevice.Buffer weights0, VulkanDevice.Buffer weights1, VulkanDevice.Buffer x, VulkanDevice.Buffer y0, VulkanDevice.Buffer y1,
        int m0, int m1, int k)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, weights0, weights1, x, y0, y1, m0, m1, k);
        ctx.SubmitAndWait();
    }

    /// <summary>Records the paired GEMV into <paramref name="cmdBuf"/>.</summary>
    /// <param name="cmdBuf">Open Vulkan command buffer.</param>
    /// <param name="weights0">Raw Q8_0 blob of <paramref name="m0"/> rows.</param>
    /// <param name="weights1">Raw Q8_0 blob of <paramref name="m1"/> rows.</param>
    /// <param name="x">F32 activation <c>[k]</c>.</param>
    /// <param name="y0">F32 output <c>[m0]</c>.</param>
    /// <param name="y1">F32 output <c>[m1]</c>.</param>
    /// <param name="m0">Rows of the first tensor.</param>
    /// <param name="m1">Rows of the second tensor.</param>
    /// <param name="k">Input dim (a multiple of 32).</param>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer weights0, VulkanDevice.Buffer weights1, VulkanDevice.Buffer x,
        VulkanDevice.Buffer y0, VulkanDevice.Buffer y1, int m0, int m1, int k)
    {
        if (m0 <= 0) throw new ArgumentOutOfRangeException(nameof(m0));
        if (m1 < 0) throw new ArgumentOutOfRangeException(nameof(m1));   // #2239 r2 K1: m1 = 0 = a single-tensor F32-in GEMV (binding 1 / 4 alias binding 0 / 3, never read)
        if (k <= 0 || (k % QuantFormat.LegacyGroupSize) != 0) throw new ArgumentException($"k must be a multiple of {QuantFormat.LegacyGroupSize}, got {k}", nameof(k));

        int blocksPerRow = k / QuantFormat.LegacyGroupSize;
        long rowBytes = (long)blocksPerRow * QuantFormat.Q8_0BlockBytes;
        if (weights0.Size < m0 * rowBytes) throw new ArgumentException("weights0 buffer too small.", nameof(weights0));
        if (weights1.Size < m1 * rowBytes) throw new ArgumentException("weights1 buffer too small.", nameof(weights1));
        if (x.Size < (long)k * sizeof(float)) throw new ArgumentException("activation buffer too small.", nameof(x));
        if (y0.Size < (long)m0 * sizeof(float)) throw new ArgumentException("y0 buffer too small.", nameof(y0));
        if (y1.Size < (long)m1 * sizeof(float)) throw new ArgumentException("y1 buffer too small.", nameof(y1));

        Span<nint> buffers = stackalloc nint[BuffersPerSet] { weights0.Handle, weights1.Handle, x.Handle, y0.Handle, y1.Handle };
        nint descriptorSet = _descriptorCache.GetOrCreate(buffers);

        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, descriptorSet, 0, 0);

        Span<uint> pc = stackalloc uint[4] { (uint)m0, (uint)m1, (uint)k, (uint)blocksPerRow };
        fixed (uint* pcPtr = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)pcPtr);

        VulkanApi.vkCmdDispatch(cmdBuf, (uint)((m0 + m1 + _rows - 1) / _rows), 1, 1);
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
