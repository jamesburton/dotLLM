using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Issue #2094 — small-n (2..<see cref="MaxColumns"/>) PTQ1_0 GEMV for speculative-verify batches.
/// </summary>
/// <remarks>
/// <para>
/// Before this kernel every 2..8 row PTQ1_0 matmul (an MTP or DFlash verify) took the untiled
/// correctness-first GEMM, which measured 443-553 ms for a 4-row verify against ~137 ms for one plain
/// token on Bonsai 2.5 27B (Strix 8060S), so MTP lost 0.76-0.86x and the gate declined it. This kernel
/// reads each packed ternary byte once and applies its trits to every activation column; the weights stay
/// packed in device memory (rule 2: nothing is expanded).
/// </para>
/// <para>
/// Each column reproduces <see cref="MatMulPTQ1_0GemvF32Kernel"/>'s arithmetic (same lane map, same
/// accumulation order, same tree reduce), so a verify row is bit-identical to the plain decode step it
/// replaces. <c>x</c> is <c>[columns, k]</c> and <c>y</c> is <c>[columns, m]</c>, row-major.
/// </para>
/// </remarks>
public sealed class MatMulPTQ1_0GemvMultiF32Kernel : IDisposable
{
    /// <summary>Fewest columns served here; one column is <see cref="MatMulPTQ1_0GemvF32Kernel"/>.</summary>
    public const int MinColumns = 2;

    /// <summary>Most columns served here; wider batches take the GEMM.</summary>
    public const int MaxColumns = 8;

    private const int PushConstantBytes = 4 * sizeof(uint);
    private const int GroupSize = MatMulPTQ1_0GemvF32Kernel.PTQ1_0GroupSize;
    private const int GroupBytes = MatMulPTQ1_0GemvF32Kernel.PTQ1_0GroupBytes;

    private readonly VulkanDevice _device;
    private readonly Variant[] _variants;
    private bool _disposed;

    private sealed class Variant : IDisposable
    {
        public required VulkanDevice Device { get; init; }
        public required VulkanModule Module { get; init; }
        public required ComputePipeline Pipeline { get; init; }
        public required nint Pool { get; init; }
        public required DescriptorSetCache Cache { get; init; }

        public void Dispose()
        {
            if (Pool != 0) VulkanApi.vkDestroyDescriptorPool(Device.Handle, Pool, 0);
            Pipeline.Dispose();
            Module.Dispose();
        }
    }

    private MatMulPTQ1_0GemvMultiF32Kernel(VulkanDevice device, Variant[] variants)
    {
        _device = device;
        _variants = variants;
    }

    /// <summary>Which PTQ1_0 kernel a projection of <c>n</c> rows takes.</summary>
    public enum Route
    {
        /// <summary>One row: the decode GEMV.</summary>
        Gemv,
        /// <summary>2..8 rows: this multi-column GEMV.</summary>
        Multi,
        /// <summary>Anything else: the prefill GEMM.</summary>
        Gemm,
    }

    /// <summary>
    /// The PTQ1_0 dispatch policy shared by every host: 1 row is the decode GEMV, 2..8 the multi-column GEMV (when <paramref name="smallRowEnabled"/>
    /// and <paramref name="k"/> is group-aligned), everything else the prefill GEMM.
    /// </summary>
    public static Route Select(int n, int k, bool smallRowEnabled)
        => n == 1 ? Route.Gemv : smallRowEnabled && Accepts(n, k) ? Route.Multi : Route.Gemm;

    /// <summary>Whether a <paramref name="n"/>-column batch of inner dimension <paramref name="k"/> is served by this kernel.</summary>
    public static bool Accepts(int n, int k) => n >= MinColumns && n <= MaxColumns && k > 0 && (k % GroupSize) == 0;

    /// <summary>Loads <c>matmul_ptq1_0_f32_gemv_multicol_{2..8}.spv</c> from <paramref name="spvDir"/>.</summary>
    public static MatMulPTQ1_0GemvMultiF32Kernel Create(VulkanDevice device, string spvDir)
    {
        var variants = new List<Variant>(MaxColumns - MinColumns + 1);
        try
        {
            for (int c = MinColumns; c <= MaxColumns; c++)
                variants.Add(CreateVariant(device, spvDir, $"matmul_ptq1_0_f32_gemv_multicol_{c}.spv"));
        }
        catch
        {
            foreach (var v in variants) v.Dispose();
            throw;
        }
        return new MatMulPTQ1_0GemvMultiF32Kernel(device, variants.ToArray());
    }

    private static Variant CreateVariant(VulkanDevice device, string spvDir, string file)
    {
        string path = Path.Combine(spvDir, file);
        if (!File.Exists(path))
            throw new FileNotFoundException(
                $"Vulkan SPIR-V not found: {path}. Run native/vulkan/build.sh (or build.ps1) after installing the Vulkan SDK.");

        var module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[3];
            bindings[0] = new VkDescriptorBinding(0);
            bindings[1] = new VkDescriptorBinding(1);
            bindings[2] = new VkDescriptorBinding(2);
            pipeline = module.CreateComputePipeline("main", bindings, PushConstantBytes);
        }
        catch
        {
            module.Dispose();
            throw;
        }

        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3);
        return new Variant
        {
            Device = device, Module = module, Pipeline = pipeline, Pool = pool,
            Cache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 3),
        };
    }

    internal void InvalidateDescriptorCache()
    {
        foreach (var v in _variants) v.Cache.Reset();
    }

    /// <summary>Dispatches synchronously (tests and benches).</summary>
    public void Launch(VulkanDevice.Buffer weightsPTQ1_0, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int m, int k, int n)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, weightsPTQ1_0, x, y, m, k, n);
        ctx.SubmitAndWait();
    }

    /// <summary>Records <c>y[n, m] = x[n, k] @ W_ptq1_0[m, k]^T</c> for <paramref name="n"/> in 2..8 into <paramref name="cmdBuf"/>.</summary>
    public unsafe void Record(
        nint cmdBuf,
        VulkanDevice.Buffer weightsPTQ1_0, VulkanDevice.Buffer x, VulkanDevice.Buffer y,
        int m, int k, int n)
    {
        if (n < MinColumns || n > MaxColumns) throw new ArgumentOutOfRangeException(nameof(n));
        if (m <= 0) throw new ArgumentOutOfRangeException(nameof(m));
        if (k <= 0 || (k % GroupSize) != 0)
            throw new ArgumentException($"k must be a positive multiple of {GroupSize}, got {k}", nameof(k));

        int blocksPerRow = k / GroupSize;
        long rowBytes = (long)blocksPerRow * GroupBytes;
        if (weightsPTQ1_0.Size < (long)m * rowBytes)
            throw new ArgumentException("Weights buffer too small.", nameof(weightsPTQ1_0));
        if (x.Size < (long)n * k * sizeof(float))
            throw new ArgumentException("Input buffer too small.", nameof(x));
        if (y.Size < (long)n * m * sizeof(float))
            throw new ArgumentException("Output buffer too small.", nameof(y));

        Variant variant = _variants[n - MinColumns];
        Span<nint> buffers = stackalloc nint[3] { weightsPTQ1_0.Handle, x.Handle, y.Handle };
        nint descriptorSet = variant.Cache.GetOrCreate(buffers);

        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, variant.Pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, variant.Pipeline.Layout, 0, 1, descriptorSet, 0, 0);

        Span<uint> pc = stackalloc uint[4] { (uint)m, (uint)k, (uint)blocksPerRow, (uint)((rowBytes + 3) / 4) };
        fixed (uint* pcPtr = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, variant.Pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)pcPtr);

        VulkanApi.vkCmdDispatch(cmdBuf, (uint)m, 1, 1);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var v in _variants) v.Dispose();
    }
}
