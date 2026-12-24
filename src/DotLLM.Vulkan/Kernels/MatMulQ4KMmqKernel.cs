using DotLLM.Vulkan.Interop;
using DotLLM.Core.Configuration;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Q4_K MMQ prefill-path batched GEMM: <c>C[N, M] = B[N, K] @ W_q4k[M, K]^T</c>
/// via integer dp4a. The activation <c>B</c> must already be quantized to Q8_1
/// row-wise (<see cref="QuantizeQ8_1RowsKernel"/>); this kernel decodes the Q4_K
/// nibbles to int8 in shared memory, runs <c>dotPacked4x8AccSatEXT</c> per 32-element
/// sub-block, scales by <c>d·scale·d_x</c>, and subtracts the asymmetric Q4_K min
/// term <c>dmin·min·s_x</c> using the Q8_1 row block-sum.
/// </summary>
/// <remarks>
/// <para>
/// The compute-bound seqLen&gt;1 analogue of <see cref="MatMulQ4KMmvqKernel"/> (decode)
/// and <see cref="MatMulQ8_0MmqKernel"/> (Q8_0 prefill). Replaces the dequant→FP GEMM
/// (<see cref="MatMulQ4KGemmF32Kernel"/>) on the seqLen&gt;1 path on devices that
/// advertise <see cref="VulkanDevice.HasIntegerDotProduct"/> — Q4_K is the most common
/// quant and previously had no int8 prefill path (and no coopmat path), so prefill went
/// through a full F32 weight expansion.
/// </para>
/// <para>
/// Result is NOT bit-exact vs the F32-in GEMM (the activation is int8-quantized first).
/// Validated against the CPU F32 oracle with an argmax-exact + tolerance parity test.
/// </para>
/// <para>
/// Dispatch: 2-D grid, workgroup <c>(16, 16, 1)</c> — one 16×16 output cell of <c>C</c>
/// per workgroup. The 16-row weight tile is nibble-decoded into shared int8 once per
/// 256-element super-block and reused across 16 tokens; the 16-token activation tile is
/// reused across 16 weight rows.
/// </para>
/// </remarks>
public sealed class MatMulQ4KMmqKernel : IDisposable
{
    /// <summary>Q4_K super-block: fp16 d + fp16 dmin + 12 scale bytes + 128 qs bytes.</summary>
    public const int Q4KBlockBytes = QuantFormat.Q4_KBlockBytes;

    /// <summary>Elements per Q4_K super-block.</summary>
    public const int Q4KGroupSize = QuantFormat.KQuantGroupSize;

    // issue #139: 64×64 output tile per workgroup (16×16 threads × 4×4 register
    // tile each) — must match TILE_M/TILE_N in the shader. The #2480 l128 form
    // (128 threads × 2×16 each) keeps the same 64×64 tile (BM/BN), so one grid serves both.
    private const int TileM = 64;
    private const int TileN = 64;
    private const int PushConstantBytes = 5 * sizeof(uint); // M, K, N, blocksPerRow, rowUints

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    private MatMulQ4KMmqKernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 4);
    }

    /// <summary>
    /// Loads <c>matmul_q4_k_mmq.spv</c> from <paramref name="spvDir"/> and builds the
    /// pipeline. Returns <c>null</c> when the SPV is missing OR when the device does not
    /// advertise integer-dot-product support — the router falls back to
    /// <see cref="MatMulQ4KGemmF32Kernel"/>.
    /// </summary>
    public static MatMulQ4KMmqKernel? TryCreate(VulkanDevice device, string spvDir)
    {
        // Diagnostic seam: run any shader with this kernel's bindings, push constants and 64x64 grid (probe arms, mutants).
        if (Environment.GetEnvironmentVariable(ShaderOverrideEnvVar) is { Length: > 0 } forced)
            return TryCreate(device, spvDir, forced);
        bool l128 = ResolveL128(Environment.GetEnvironmentVariable(L128EnvVar), device.VendorId);
        if (l128 && TryCreate(device, spvDir, L128ShaderName) is { } kernel)
            return kernel;
        return TryCreate(device, spvDir, ShippingShaderName);
    }

    /// <summary>The 256-thread, byte-expanded form (#139/#545); the default off Intel.</summary>
    internal const string ShippingShaderName = "matmul_q4_k_mmq";

    /// <summary>
    /// The llama.cpp-layout form (#2480): 128 threads x 32 outputs, packed nibbles, one fp16x2 scale pair per block, 4 blocks per
    /// barrier pair, rolled loops. On the Arc it compiles at SIMD8 with ~0.5 KB scratch (the shipping form: 1.1 KB; the same layout
    /// literal-unrolled: ~10 KB) and runs the Glimmer GEMMs 1.9-2.9x faster than <see cref="ShippingShaderName"/>.
    /// </summary>
    internal const string L128ShaderName = "matmul_q4_k_mmq_l128";

    /// <summary>
    /// #2480: selects <c>matmul_q4_k_mmq_l128.spv</c> over <c>matmul_q4_k_mmq.spv</c> for the dp4a Q4_K prefill GEMM.
    /// <c>1</c> = on, <c>0</c> = off, unset/anything else = the vendor default (ON for Intel, off elsewhere).
    /// </summary>
    public const string L128EnvVar = "DOTLLM_VULKAN_Q4K_MMQ_L128";

    /// <summary>Diagnostic: the exact shader base name to load (overrides <see cref="L128EnvVar"/>); for A/B arms and mutant runs.</summary>
    public const string ShaderOverrideEnvVar = "DOTLLM_VULKAN_Q4K_MMQ_SHADER";

    /// <summary>Intel PCI vendor id.</summary>
    internal const uint IntelVendorId = 0x8086;

    /// <summary>Pure policy behind <see cref="L128EnvVar"/> (raw env value + PCI vendor id): env wins in both directions, else Intel only.</summary>
    internal static bool ResolveL128(string? envValue, uint vendorId) =>
        envValue switch
        {
            "1" => true,
            "0" => false,
            _ => vendorId == IntelVendorId,
        };

    /// <summary>The shader this instance runs, for the load log and for benches.</summary>
    public string ShaderName { get; private init; } = ShippingShaderName;

    /// <summary>The compiled pipeline, for <see cref="VulkanDevice.GetPipelineExecutableStatistics"/> (diagnostics only).</summary>
    internal nint PipelineHandle => _pipeline.Pipeline;

    /// <summary>
    /// Issue #545 measurement hook: loads <c>{shaderBaseName}.spv</c> instead of the
    /// production module, so a bench can hold the shipping kernel and a baseline
    /// open in ONE process and A/B them same-session. Production callers never
    /// pass this.
    /// </summary>
    internal static MatMulQ4KMmqKernel? TryCreate(VulkanDevice device, string spvDir, string shaderBaseName, uint requiredSubgroupSize = 0)
    {
        if (!device.HasIntegerDotProduct)
            return null;

        string path = Path.Combine(spvDir, shaderBaseName + ".spv");
        if (!File.Exists(path))
            return null;

        var module = VulkanModule.LoadFromFile(device, path);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[4];
            bindings[0] = new VkDescriptorBinding(0);
            bindings[1] = new VkDescriptorBinding(1);
            bindings[2] = new VkDescriptorBinding(2);
            bindings[3] = new VkDescriptorBinding(3);
            pipeline = module.CreateComputePipeline(
                entryPoint: "main",
                bindings: bindings,
                pushConstantBytes: PushConstantBytes,
                requiredSubgroupSize: requiredSubgroupSize);
        }
        catch
        {
            module.Dispose();
            throw;
        }

        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 4);
        return new MatMulQ4KMmqKernel(device, module, pipeline, pool) { ShaderName = shaderBaseName };
    }

    /// <summary>Drops every cached descriptor set; call when scratch buffers have been re-allocated.</summary>
    internal void InvalidateDescriptorCache() => _descriptorCache.Reset();

    /// <summary>
    /// Dispatches the MMQ GEMM synchronously (wraps <see cref="Record"/> with a one-shot
    /// submit + fence wait). Use <see cref="Record"/> directly on the forward-pass command
    /// buffer in production.
    /// </summary>
    public void Launch(
        VulkanDevice.Buffer weightsQ4K, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds,
        VulkanDevice.Buffer outputC,
        int m, int k, int n)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, weightsQ4K, xq, xds, outputC, m, k, n);
        ctx.SubmitAndWait();
    }

    /// <summary>Records the MMQ Q4_K GEMM into <paramref name="cmdBuf"/> without submitting.</summary>
    /// <param name="cmdBuf">Open Vulkan command buffer to append commands to.</param>
    /// <param name="weightsQ4K">Raw Q4_K blob of <c>M * (K / 256) * 144</c> bytes, rows contiguous.</param>
    /// <param name="xq">Packed-int8 quantized activations (<see cref="QuantizeQ8_1RowsKernel"/>), <c>N * K/4</c> uints.</param>
    /// <param name="xds">Per-block (scale, sum) of the quantized activations, <c>N * K/32</c> vec2.</param>
    /// <param name="outputC">FP32 output <c>[N, M]</c> row-major.</param>
    /// <param name="m">Output dimension (number of weight rows).</param>
    /// <param name="k">Contraction dimension (must be a multiple of 256).</param>
    /// <param name="n">Batch size (number of input tokens).</param>
    public unsafe void Record(
        nint cmdBuf,
        VulkanDevice.Buffer weightsQ4K, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds,
        VulkanDevice.Buffer outputC,
        int m, int k, int n)
    {
        if (m <= 0) throw new ArgumentOutOfRangeException(nameof(m));
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));
        if ((k % Q4KGroupSize) != 0)
            throw new ArgumentException($"k must be a multiple of {Q4KGroupSize}, got {k}", nameof(k));

        int blocksPerRow = k / Q4KGroupSize;
        long rowBytes = (long)blocksPerRow * Q4KBlockBytes;
        int rowUints = (int)((rowBytes + 3) / 4);

        long weightsMin = (long)m * rowBytes;
        if (weightsQ4K.Size < weightsMin)
            throw new ArgumentException(
                $"Weights buffer too small: need >= {weightsMin} bytes, got {weightsQ4K.Size}.", nameof(weightsQ4K));
        if (xq.Size < QuantizeQ8_1RowsKernel.PackedBytes(n, k))
            throw new ArgumentException("Packed activation buffer too small.", nameof(xq));
        if (xds.Size < QuantizeQ8_1RowsKernel.ScaleBytes(n, k))
            throw new ArgumentException("Activation scale buffer too small.", nameof(xds));
        if (outputC.Size < (long)n * m * sizeof(float))
            throw new ArgumentException("Output buffer too small.", nameof(outputC));

        Span<nint> buffers = stackalloc nint[4] { weightsQ4K.Handle, xq.Handle, xds.Handle, outputC.Handle };
        nint descriptorSet = _descriptorCache.GetOrCreate(buffers);

        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(
            cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout,
            0, 1, descriptorSet, 0, 0);

        Span<uint> pc = stackalloc uint[5]
        {
            (uint)m, (uint)k, (uint)n, (uint)blocksPerRow, (uint)rowUints,
        };
        fixed (uint* pcPtr = pc)
        {
            VulkanApi.vkCmdPushConstants(
                cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute,
                0, PushConstantBytes, (nint)pcPtr);
        }

        uint groupsX = (uint)((m + TileM - 1) / TileM);
        uint groupsY = (uint)((n + TileN - 1) / TileN);
        VulkanApi.vkCmdDispatch(cmdBuf, groupsX, groupsY, 1);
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
