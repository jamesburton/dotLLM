using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Full FP32 RMS Normalization: <c>output = (input / rms(input)) * weight</c>
/// with <c>rms = sqrt(mean(x^2) + eps)</c>. Processes a batch of rows in a
/// single launch — one workgroup per row.
/// </summary>
/// <remarks>
/// Mirrors the CUDA kernel <c>rmsnorm_f32</c> in
/// <c>native/kernels/rmsnorm_f32.cu</c> and matches the algorithm used by the
/// CPU path (sum-of-squares, divide by length, add epsilon under the sqrt).
/// </remarks>
public sealed class RmsNormF32Kernel : IDisposable
{
    private const int WorkgroupSize = 256;
    private const int PushConstantBytes = sizeof(uint) + sizeof(float); // n, eps

    // Env-var override: force the shared-memory path even when the driver
    // advertises VK_SUBGROUP_FEATURE_ARITHMETIC_BIT. Primarily a test hook —
    // lets the same binary exercise both code paths on a capable GPU.
    internal const string ForceSharedReduceEnvVar = "DOTLLM_VULKAN_FORCE_SHARED_REDUCE";

    private readonly VulkanDevice _device;
    private readonly VulkanModule _sharedModule;
    private readonly ComputePipeline _sharedPipeline;
    private readonly VulkanModule? _subgroupModule;
    private readonly ComputePipeline? _subgroupPipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private readonly bool _useSubgroup;
    private bool _disposed;
    private VulkanModule? _f16Module;
    private ComputePipeline? _f16Pipeline;
    private nint _f16Pool;
    private DescriptorSetCache? _f16Cache;
    private VulkanModule? _addModule;
    private ComputePipeline? _addPipeline;
    private nint _addPool;
    private DescriptorSetCache? _addCache;

    /// <summary>
    /// True when this kernel dispatches the <c>rmsnorm_f32_sg.spv</c>
    /// subgroup-arithmetic variant; false when it uses the shared-memory
    /// reference. Exposed for tests and telemetry.
    /// </summary>
    public bool UsesSubgroupReduce => _useSubgroup;

    private RmsNormF32Kernel(
        VulkanDevice device,
        VulkanModule sharedModule, ComputePipeline sharedPipeline,
        VulkanModule? subgroupModule, ComputePipeline? subgroupPipeline,
        nint pool, bool useSubgroup)
    {
        _device = device;
        _sharedModule = sharedModule;
        _sharedPipeline = sharedPipeline;
        _subgroupModule = subgroupModule;
        _subgroupPipeline = subgroupPipeline;
        _descriptorPool = pool;
        _useSubgroup = useSubgroup;
        // Cache keyed on the active pipeline's descriptor-set layout. Since
        // _useSubgroup is fixed at construction, one cache per kernel is enough.
        ComputePipeline active = (useSubgroup && subgroupPipeline != null) ? subgroupPipeline : sharedPipeline;
        _descriptorCache = new DescriptorSetCache(device, pool, active, buffersPerSet: 3);
    }

    /// <summary>
    /// Loads <c>rmsnorm_f32.spv</c> (always) and <c>rmsnorm_f32_sg.spv</c>
    /// (when the device advertises subgroup arithmetic) from the given
    /// directory and creates the pipelines.
    /// </summary>
    /// <remarks>
    /// Selects the subgroup variant at runtime when <see cref="VulkanDevice.HasSubgroupArithmetic"/>
    /// is <c>true</c> and the env var <c>DOTLLM_VULKAN_FORCE_SHARED_REDUCE</c>
    /// is not set to <c>1</c>. The subgroup SPV is optional: if it is missing
    /// from the directory we fall back silently to the shared-memory path.
    /// </remarks>
    public static RmsNormF32Kernel Create(VulkanDevice device, string spvDir)
    {
        string sharedPath = Path.Combine(spvDir, "rmsnorm_f32.spv");
        if (!File.Exists(sharedPath))
            throw new FileNotFoundException(
                $"Vulkan SPIR-V not found: {sharedPath}. Run native/vulkan/build.sh (or build.ps1) after installing the Vulkan SDK.");

        VulkanModule sharedModule = VulkanModule.LoadFromFile(device, sharedPath);
        ComputePipeline sharedPipeline;
        try
        {
            sharedPipeline = CreatePipeline(sharedModule);
        }
        catch
        {
            sharedModule.Dispose();
            throw;
        }

        // Subgroup variant: optional. Build only when the device supports it
        // AND the operator hasn't forced the shared path via env var.
        VulkanModule? subgroupModule = null;
        ComputePipeline? subgroupPipeline = null;
        bool useSubgroup = device.HasSubgroupArithmetic && !IsForceSharedReduce();
        if (useSubgroup)
        {
            string subgroupPath = Path.Combine(spvDir, "rmsnorm_f32_sg.spv");
            if (File.Exists(subgroupPath))
            {
                try
                {
                    subgroupModule = VulkanModule.LoadFromFile(device, subgroupPath);
                    subgroupPipeline = CreatePipeline(subgroupModule);
                }
                catch
                {
                    subgroupModule?.Dispose();
                    subgroupModule = null;
                    subgroupPipeline = null;
                    useSubgroup = false;
                }
            }
            else
            {
                // SPV not shipped — silently fall back; older builds stay working.
                useSubgroup = false;
            }
        }

        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3);
        var kernel = new RmsNormF32Kernel(
            device, sharedModule, sharedPipeline,
            subgroupModule, subgroupPipeline, pool, useSubgroup);
        kernel.TryCreateF16Out(device, spvDir);
        kernel.TryCreateResidualAdd(device, spvDir);
        return kernel;
    }

    /// <summary>
    /// True when the fused norm + residual pass (<see cref="RecordResidualAdd"/>) is available (#2425). Created only alongside the subgroup
    /// variant, whose arithmetic it repeats exactly, so it is bit-identical to <see cref="Record"/> followed by the residual add.
    /// </summary>
    internal bool HasResidualAdd => _addPipeline is not null;

    private void TryCreateResidualAdd(VulkanDevice device, string spvDir)
    {
        if (!_useSubgroup || Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DISABLE_RMSNORM_ADD") == "1") return;
        string path = Path.Combine(spvDir, "rmsnorm_add_f32.spv");
        if (!File.Exists(path)) return;
        var module = VulkanModule.LoadFromFile(device, path);
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[4];
            for (int i = 0; i < 4; i++) bindings[i] = new VkDescriptorBinding((uint)i);
            _addPipeline = module.CreateComputePipeline("main", bindings, PushConstantBytes);
            _addPool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 4);
            _addCache = new DescriptorSetCache(device, _addPool, _addPipeline, buffersPerSet: 4);
            _addModule = module;
        }
        catch
        {
            module.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Sandwich-norm tail in one pass (#2425): <c>output = residual + rmsnorm(input) * weight</c>, bit-identical to <see cref="Record"/>
    /// into a scratch followed by the residual add. <paramref name="output"/> must not alias <paramref name="input"/>.
    /// </summary>
    internal unsafe void RecordResidualAdd(
        nint cmdBuf, VulkanDevice.Buffer input, VulkanDevice.Buffer weight, VulkanDevice.Buffer residual, VulkanDevice.Buffer output,
        int rowCount, int n, float eps)
    {
        if (_addPipeline is null) throw new InvalidOperationException("Fused RMSNorm + residual is unavailable.");
        if (rowCount <= 0) throw new ArgumentOutOfRangeException(nameof(rowCount));
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));
        if (input.Handle == output.Handle) throw new ArgumentException("output must not alias input.", nameof(output));
        long bytes = (long)n * sizeof(float) * rowCount;
        if (input.Size < bytes) throw new ArgumentException("Input buffer too small.", nameof(input));
        if (residual.Size < bytes) throw new ArgumentException("Residual buffer too small.", nameof(residual));
        if (output.Size < bytes) throw new ArgumentException("Output buffer too small.", nameof(output));
        if (weight.Size < (long)n * sizeof(float)) throw new ArgumentException("Weight buffer too small.", nameof(weight));

        Span<nint> buffers = stackalloc nint[4] { input.Handle, weight.Handle, residual.Handle, output.Handle };
        nint set = _addCache!.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _addPipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _addPipeline.Layout, 0, 1, set, 0, 0);
        Span<byte> pcBytes = stackalloc byte[PushConstantBytes];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes, (uint)n);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(pcBytes[4..], eps);
        fixed (byte* pcPtr = pcBytes)
            VulkanApi.vkCmdPushConstants(cmdBuf, _addPipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)pcPtr);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)rowCount, 1, 1);
    }

    /// <summary>True when the F16-output variant (<see cref="RecordF16Out"/>) is available (#2425: subgroup arithmetic, SPIR-V present, not disabled by <c>DOTLLM_VK_F16_ACT=0</c>).</summary>
    internal bool HasF16Out => _f16Pipeline is not null;

    private void TryCreateF16Out(VulkanDevice device, string spvDir)
    {
        if (Environment.GetEnvironmentVariable(CoopmatF16Gemm.EnvVar) == "0" || !device.HasSubgroupArithmetic) return;
        string path = Path.Combine(spvDir, "rmsnorm_f16out_f32.spv");
        if (!File.Exists(path)) return;
        var module = VulkanModule.LoadFromFile(device, path);
        try
        {
            _f16Pipeline = CreatePipeline(module);
            _f16Pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3);
            _f16Cache = new DescriptorSetCache(device, _f16Pool, _f16Pipeline, buffersPerSet: 3);
            _f16Module = module;
        }
        catch
        {
            module.Dispose();
            throw;
        }
    }

    /// <summary>
    /// RMSNorm with an F16 result (#2425): same F32 reduction and scale as <see cref="Record"/>, each output rounded once to F16 (RNE),
    /// written as packed halves (<c>rowCount * n * 2</c> bytes). Feeds <see cref="CoopmatF16Gemm"/>.
    /// </summary>
    internal unsafe void RecordF16Out(
        nint cmdBuf, VulkanDevice.Buffer input, VulkanDevice.Buffer weight, VulkanDevice.Buffer outputF16, int rowCount, int n, float eps)
    {
        if (_f16Pipeline is null) throw new InvalidOperationException("F16-output RMSNorm is unavailable.");
        if (rowCount <= 0) throw new ArgumentOutOfRangeException(nameof(rowCount));
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));
        long rowBytes = (long)n * sizeof(float);
        if (input.Size < rowBytes * rowCount) throw new ArgumentException("Input buffer too small.", nameof(input));
        if (weight.Size < rowBytes) throw new ArgumentException("Weight buffer too small.", nameof(weight));
        if (outputF16.Size < (long)n * sizeof(ushort) * rowCount) throw new ArgumentException("Output buffer too small.", nameof(outputF16));

        Span<nint> buffers = stackalloc nint[3] { input.Handle, weight.Handle, outputF16.Handle };
        nint set = _f16Cache!.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _f16Pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _f16Pipeline.Layout, 0, 1, set, 0, 0);
        Span<byte> pcBytes = stackalloc byte[PushConstantBytes];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes, (uint)n);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(pcBytes[4..], eps);
        fixed (byte* pcPtr = pcBytes)
            VulkanApi.vkCmdPushConstants(cmdBuf, _f16Pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)pcPtr);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)rowCount, 1, 1);
    }

    internal static bool IsForceSharedReduce() =>
        Environment.GetEnvironmentVariable(ForceSharedReduceEnvVar) == "1";

    private static ComputePipeline CreatePipeline(VulkanModule module)
    {
        Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[3];
        bindings[0] = new VkDescriptorBinding(0);
        bindings[1] = new VkDescriptorBinding(1);
        bindings[2] = new VkDescriptorBinding(2);
        return module.CreateComputePipeline(
            entryPoint: "main",
            bindings: bindings,
            pushConstantBytes: PushConstantBytes);
    }

    /// <summary>Drops every cached descriptor set; call when scratch buffers have been re-allocated.</summary>
    internal void InvalidateDescriptorCache()
    {
        _descriptorCache.Reset();
        _f16Cache?.Reset();
        _addCache?.Reset();
    }

    /// <summary>
    /// Dispatches RMS norm over <paramref name="rowCount"/> rows of length
    /// <paramref name="n"/>. Synchronous — returns after <c>vkQueueWaitIdle</c>.
    /// </summary>
    /// <param name="input">FP32 input buffer, <c>[rowCount, n]</c> row-major.</param>
    /// <param name="weight">FP32 per-feature scale, <c>[n]</c>.</param>
    /// <param name="output">FP32 output buffer, <c>[rowCount, n]</c> row-major.</param>
    /// <param name="rowCount">Number of rows to normalize.</param>
    /// <param name="n">Row length (number of features).</param>
    /// <param name="eps">Epsilon under the square root. Typical: 1e-5 or 1e-6.</param>
    public void Launch(
        VulkanDevice.Buffer input, VulkanDevice.Buffer weight, VulkanDevice.Buffer output,
        int rowCount, int n, float eps)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, input, weight, output, rowCount, n, eps);
        ctx.SubmitAndWait();
    }

    /// <summary>Records RMSNorm into <paramref name="cmdBuf"/> without submitting.</summary>
    public unsafe void Record(
        nint cmdBuf,
        VulkanDevice.Buffer input, VulkanDevice.Buffer weight, VulkanDevice.Buffer output,
        int rowCount, int n, float eps)
    {
        if (rowCount <= 0) throw new ArgumentOutOfRangeException(nameof(rowCount));
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));

        long rowBytes = (long)n * sizeof(float);
        if (input.Size < rowBytes * rowCount) throw new ArgumentException("Input buffer too small.", nameof(input));
        if (weight.Size < rowBytes) throw new ArgumentException("Weight buffer too small.", nameof(weight));
        if (output.Size < rowBytes * rowCount) throw new ArgumentException("Output buffer too small.", nameof(output));

        ComputePipeline pipeline = (_useSubgroup && _subgroupPipeline != null) ? _subgroupPipeline : _sharedPipeline;

        Span<nint> buffers = stackalloc nint[3] { input.Handle, weight.Handle, output.Handle };
        nint descriptorSet = _descriptorCache.GetOrCreate(buffers);

        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(
            cmdBuf, VkPipelineBindPoint.Compute, pipeline.Layout,
            0, 1, descriptorSet, 0, 0);

        // Push constants: uint n, float eps (8 bytes total).
        Span<byte> pcBytes = stackalloc byte[PushConstantBytes];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pcBytes, (uint)n);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(pcBytes[4..], eps);
        fixed (byte* pcPtr = pcBytes)
        {
            VulkanApi.vkCmdPushConstants(
                cmdBuf, pipeline.Layout, VkShaderStageFlags.Compute,
                0, PushConstantBytes, (nint)pcPtr);
        }

        // One workgroup per row.
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)rowCount, 1, 1);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_descriptorPool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _descriptorPool, 0);
        if (_f16Pool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _f16Pool, 0);
        _f16Pipeline?.Dispose();
        _f16Module?.Dispose();
        if (_addPool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _addPool, 0);
        _addPipeline?.Dispose();
        _addModule?.Dispose();
        _subgroupPipeline?.Dispose();
        _subgroupModule?.Dispose();
        _sharedPipeline.Dispose();
        _sharedModule.Dispose();
    }
}
