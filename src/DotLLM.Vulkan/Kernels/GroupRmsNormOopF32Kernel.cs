using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Out-of-place twin of <see cref="GroupRmsNormF32Kernel"/> (#885): <c>output = groupRms(data) * weight</c>, <c>data</c> left intact.
/// Splits each token's <c>[dInner]</c> row into <c>nGroup</c> contiguous
/// groups of <c>groupDim</c> (where <c>dInner = nGroup * groupDim</c>),
/// applies RMSNorm independently per group, and scales by the matching
/// per-group slice of the norm weight:
/// <code>
///   for g in 0..nGroup:
///       base    = t * dInner + g * groupDim
///       sumSq   = sum_{i=0..groupDim} data[base+i]^2
///       rinv    = 1 / sqrt(sumSq / groupDim + eps)
///       data[base+i] = data[base+i] * rinv * weight[g*groupDim + i]
/// </code>
/// </summary>
/// <remarks>
/// <para>
/// Mirrors the CPU reference loop at step 11 (<c>9. Group RMSNorm</c>) of
/// <c>NemotronHTransformerModel.ForwardSsmBody</c>. The data buffer is
/// updated in place; the weight buffer is read-only.
/// </para>
/// <para>
/// Dispatch is one workgroup per <c>(token, group)</c> pair —
/// <c>groupCount = (nGroup, seqLen, 1)</c>. Each workgroup runs a
/// shared-memory tree reduction to compute its own sum-of-squares (the same
/// pattern as <see cref="RmsNormF32Kernel"/>), then every thread normalises
/// its share of the <c>groupDim</c> elements. The per-group weight offset
/// (<c>g * groupDim</c>) is applied inside the shader.
/// </para>
/// </remarks>
public sealed class GroupRmsNormOopF32Kernel : IDisposable
{
    private const int WorkgroupSize = 256;
    // seqLen, nGroup, groupDim, eps
    private const int PushConstantBytes = 3 * sizeof(uint) + sizeof(float);
    private const int BufferCount = 3;

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private VulkanModule? _hModule;
    private ComputePipeline? _hPipeline;
    private nint _hPool;
    private DescriptorSetCache? _hCache;
    private bool _disposed;

    private GroupRmsNormOopF32Kernel(
        VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: BufferCount);
    }

    /// <summary>Whether the F16 side-output twin (<c>group_rmsnorm_oop_f32_h.spv</c>, #2239 V4) is loaded.</summary>
    public bool HasF16Output => _hPipeline is not null;

    private void TryLoadF16Twin(string spvDir)
    {
        string path = Path.Combine(spvDir, "group_rmsnorm_oop_f32_h.spv");
        if (!File.Exists(path)) return;
        var module = VulkanModule.LoadFromFile(_device, path);
        try
        {
            Span<VkDescriptorBinding> b = stackalloc VkDescriptorBinding[4];
            for (int i = 0; i < 4; i++) b[i] = new VkDescriptorBinding((uint)i);
            _hPipeline = module.CreateComputePipeline(entryPoint: "main", bindings: b, pushConstantBytes: PushConstantBytes);
            _hModule = module;
            _hPool = KernelSupport.CreateDescriptorPool(_device, buffersPerSet: 4);
            _hCache = new DescriptorSetCache(_device, _hPool, _hPipeline, buffersPerSet: 4);
        }
        catch
        {
            module.Dispose();
            _hPipeline = null;
        }
    }

    /// <summary>
    /// #2239 V4: <see cref="Record"/> plus an F16 copy of the output (<paramref name="outputH"/>[i] = (half)<paramref name="output"/>[i], round to nearest even),
    /// for a consumer that rounds its input to F16 anyway (the F16-activation coopmat GEMM). <paramref name="output"/> is bit-identical to <see cref="Record"/>'s.
    /// </summary>
    public unsafe void RecordWithF16(
        nint cmdBuf,
        VulkanDevice.Buffer data, VulkanDevice.Buffer weight, VulkanDevice.Buffer output, VulkanDevice.Buffer outputH,
        int seqLen, int nGroup, int groupDim, float eps)
    {
        if (_hPipeline is null) throw new InvalidOperationException("group_rmsnorm_oop_f32_h.spv is not loaded.");
        if (seqLen <= 0 || nGroup <= 0 || groupDim <= 0) throw new ArgumentOutOfRangeException(nameof(seqLen));
        if ((groupDim & 1) != 0) throw new ArgumentException("groupDim must be even (two F16 outputs per 32-bit word).", nameof(groupDim));
        long dInner = (long)nGroup * groupDim;
        long dataBytes = (long)seqLen * dInner * sizeof(float);
        if (data.Size < dataBytes) throw new ArgumentException("data buffer too small.", nameof(data));
        if (weight.Size < dInner * sizeof(float)) throw new ArgumentException("weight buffer too small.", nameof(weight));
        if (output.Size < dataBytes) throw new ArgumentException("output buffer too small.", nameof(output));
        if (outputH.Size < dataBytes / 2) throw new ArgumentException("F16 output buffer too small.", nameof(outputH));
        Span<nint> buffers = stackalloc nint[4] { data.Handle, weight.Handle, output.Handle, outputH.Handle };
        nint set = _hCache!.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _hPipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _hPipeline.Layout, 0, 1, set, 0, 0);
        Span<uint> pc = stackalloc uint[4] { (uint)seqLen, (uint)nGroup, (uint)groupDim, BitConverter.SingleToUInt32Bits(eps) };
        fixed (uint* p = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, _hPipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)p);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)nGroup, (uint)seqLen, 1);
    }

    /// <summary>Loads <c>group_rmsnorm_oop_f32.spv</c> from <paramref name="spvDir"/>.</summary>
    public static GroupRmsNormOopF32Kernel Create(VulkanDevice device, string spvDir)
    {
        string path = Path.Combine(spvDir, "group_rmsnorm_oop_f32.spv");
        if (!File.Exists(path))
            throw new FileNotFoundException(
                $"Vulkan SPIR-V not found: {path}. Run native/vulkan/build.sh (or build.ps1) after installing the Vulkan SDK.");

        VulkanModule module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[BufferCount];
            bindings[0] = new VkDescriptorBinding(0);
            bindings[1] = new VkDescriptorBinding(1);
            bindings[2] = new VkDescriptorBinding(2);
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

        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: BufferCount);
        var kernel = new GroupRmsNormOopF32Kernel(device, module, pipeline, pool);
        kernel.TryLoadF16Twin(spvDir);
        return kernel;
    }

    /// <summary>Drops every cached descriptor set; call when scratch buffers have been re-allocated.</summary>
    internal void InvalidateDescriptorCache()
    {
        _descriptorCache.Reset();
        _hCache?.Reset();
    }

    /// <summary>Synchronous launch — wraps <see cref="Record"/>; used by unit tests.</summary>
    public void Launch(
        VulkanDevice.Buffer data, VulkanDevice.Buffer weight, VulkanDevice.Buffer output,
        int seqLen, int nGroup, int groupDim, float eps)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, data, weight, output, seqLen, nGroup, groupDim, eps);
        ctx.SubmitAndWait();
    }

    /// <summary>
    /// Records the out-of-place group-RMSNorm dispatch (<paramref name="output"/> = norm(<paramref name="data"/>); data untouched) into <paramref name="cmdBuf"/>.
    /// </summary>
    /// <param name="cmdBuf">Open Vulkan command buffer.</param>
    /// <param name="data">
    /// FP32 read-write buffer of shape <c>[seqLen, nGroup * groupDim]</c>
    /// row-major. Updated in place.
    /// </param>
    /// <param name="weight">
    /// FP32 read-only per-group norm weight of length
    /// <c>nGroup * groupDim</c>. Group <c>g</c>'s slice is
    /// <c>[g * groupDim, (g + 1) * groupDim)</c>.
    /// </param>
    /// <param name="output">FP32 destination, same shape as <paramref name="data"/>; must not alias it.</param>
    /// <param name="seqLen">Number of tokens (rows). 0 is a no-op.</param>
    /// <param name="nGroup">Number of groups per row.</param>
    /// <param name="groupDim">Group width — number of features normalised together.</param>
    /// <param name="eps">Epsilon under the square root (typical: 1e-5 or 1e-6).</param>
    public unsafe void Record(
        nint cmdBuf,
        VulkanDevice.Buffer data, VulkanDevice.Buffer weight, VulkanDevice.Buffer output,
        int seqLen, int nGroup, int groupDim, float eps)
    {
        if (seqLen < 0) throw new ArgumentOutOfRangeException(nameof(seqLen));
        if (nGroup <= 0) throw new ArgumentOutOfRangeException(nameof(nGroup));
        if (groupDim <= 0) throw new ArgumentOutOfRangeException(nameof(groupDim));
        if (seqLen == 0) return; // no-op

        long dInner = (long)nGroup * groupDim;
        long dataBytes = (long)seqLen * dInner * sizeof(float);
        long weightBytes = dInner * sizeof(float);
        if (data.Size < dataBytes) throw new ArgumentException("data buffer too small.", nameof(data));
        if (weight.Size < weightBytes) throw new ArgumentException("weight buffer too small.", nameof(weight));

        if (output.Size < dataBytes) throw new ArgumentException("output buffer too small.", nameof(output));
        Span<nint> buffers = stackalloc nint[BufferCount] { data.Handle, weight.Handle, output.Handle };
        nint descriptorSet = _descriptorCache.GetOrCreate(buffers);

        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(
            cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout,
            0, 1, descriptorSet, 0, 0);

        Span<byte> pcBytes = stackalloc byte[PushConstantBytes];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes,        (uint)seqLen);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes[4..],   (uint)nGroup);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes[8..],   (uint)groupDim);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(pcBytes[12..],  eps);
        fixed (byte* pcPtr = pcBytes)
        {
            VulkanApi.vkCmdPushConstants(
                cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute,
                0, PushConstantBytes, (nint)pcPtr);
        }

        // One workgroup per (group, token) — both axes are independent.
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)nGroup, (uint)seqLen, 1);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_descriptorPool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _descriptorPool, 0);
        if (_hPool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _hPool, 0);
        _pipeline.Dispose();
        _module.Dispose();
        _hPipeline?.Dispose();
        _hModule?.Dispose();
    }
}
