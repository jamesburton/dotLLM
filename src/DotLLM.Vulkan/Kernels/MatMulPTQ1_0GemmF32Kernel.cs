using DotLLM.Vulkan.Interop;
using DotLLM.Core.Configuration;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// PTQ1_0 (PrismML Bonsai dense-trit ternary, GGUF type 143) prefill-path GEMM:
/// <c>C[t, m] = Σ_g scale(m,g) · Σ_{e∈g} trit(m,g,e) · B[t, 128·g + e]</c>.
/// <c>B</c> is <c>[N, K]</c> token-major, <c>C</c> is <c>[N, M]</c> token-major.
/// </summary>
/// <remarks>
/// <b>Two arms (#2096).</b> n &gt;= <see cref="TiledMinTokens"/> on a coopmat + wave64 device runs
/// <c>matmul_ptq1_0_f32_gemm_coopmat128.comp</c> (128x128 tile, BK=32, packed blocks decoded in LDS, no expansion). The text below
/// describes the untiled arm that remains for small slices and for devices without cooperative matrix.
///
/// <b>Untiled arm: correctness-first.</b> The shader is the GEMV body with a second dispatch
/// dimension: one workgroup per (row, token) pair, so it re-reads the whole weight row once per
/// token and moves N× the weight traffic a blocked kernel would. PQ2_0's prefill path has a
/// register-block variant and two coopmat variants selected per device; PTQ1_0 has none of that.
///
/// <para>This exists so that the keep-packed upload arm has a matching dispatch arm at <i>every</i>
/// sequence length. An upload arm without a dispatch arm is not a missing optimization, it is a
/// throw at inference time — and because both hybrid models share the weights class, it is a throw
/// for the model nobody was testing. That is precisely how PQ2_0 broke. Prefill throughput through
/// this kernel will be poor; that is a known, deliberate state, and a tiled PTQ1_0 GEMM sharing the
/// same decode is the obvious follow-on.</para>
///
/// <para>Weight layout is documented on <see cref="MatMulPTQ1_0GemvF32Kernel"/> — 28-byte groups,
/// <c>qs[24] + qh[2] + fp16 scale</c>, scale LAST.</para>
/// </remarks>
public sealed class MatMulPTQ1_0GemmF32Kernel : IDisposable
{
    /// <summary>PTQ1_0 group: qs[24] + qh[2] + 2 bytes fp16 scale — the scale comes last.</summary>
    public const int PTQ1_0GroupBytes = QuantFormat.PTQ1_0BlockBytes;

    /// <summary>Elements per PTQ1_0 group.</summary>
    public const int PTQ1_0GroupSize = QuantFormat.TernaryGroupSize;

    private const int PushConstantBytes = 5 * sizeof(uint); // M, K, N, blocksPerRow, tokenBase
    private const int TiledPushConstantBytes = 6 * sizeof(uint); // + tokenEnd
    private const int TileM = 128, TileN = 128;

    /// <summary>
    /// Smallest token slice routed to the 128x128 coopmat kernel (#2096). Below it the 128-row N tile is mostly padding and the
    /// untiled one-workgroup-per-(row, token) kernel is cheaper; <c>DOTLLM_VK_PTQ1_TILED_MIN_N</c> overrides.
    /// </summary>
    internal static int TiledMinTokens { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_PTQ1_TILED_MIN_N"), out int minN) && minN >= 1 ? minN : 9;

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private readonly VulkanModule? _tiledModule;
    private readonly ComputePipeline? _tiledPipeline;
    private readonly nint _tiledPool;
    private readonly DescriptorSetCache? _tiledCache;
    private bool _disposed;

    /// <summary>True when the 128x128 cooperative-matrix pipeline was created (coopmat + native wave64 + SPIR-V present, not disabled).</summary>
    public bool HasTiledPipeline => _tiledPipeline is not null;

    /// <summary>Test hook: true when the last <see cref="Record"/> dispatched the tiled kernel.</summary>
    internal bool LastRecordWasTiled { get; private set; }

    private MatMulPTQ1_0GemmF32Kernel(
        VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool,
        VulkanModule? tiledModule, ComputePipeline? tiledPipeline, nint tiledPool)
    {
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 3);
        _tiledModule = tiledModule;
        _tiledPipeline = tiledPipeline;
        _tiledPool = tiledPool;
        if (tiledPipeline is not null)
            _tiledCache = new DescriptorSetCache(device, tiledPool, tiledPipeline, buffersPerSet: 3);
    }

    /// <summary>Loads <c>matmul_ptq1_0_f32_gemm.spv</c> from the given directory and creates the pipeline.</summary>
    public static MatMulPTQ1_0GemmF32Kernel Create(VulkanDevice device, string spvDir)
    {
        string path = Path.Combine(spvDir, "matmul_ptq1_0_f32_gemm.spv");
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

        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3);

        // #2096: tiled 128x128 coopmat arm. Needs VK_KHR_cooperative_matrix and a native 64-wide subgroup (the shader indexes a 2x2
        // grid of NSG=4 wave64 subgroups by gl_SubgroupID; on a wave32 device the 256-thread group holds 8 subgroups and ids 4..7
        // would read/write out of bounds -- the same gate the PQ2_0 ladder variants carry). DOTLLM_VK_PTQ1_GEMM_LEGACY=1 disables it.
        VulkanModule? tiledModule = null;
        ComputePipeline? tiledPipeline = null;
        nint tiledPool = 0;
        string tiledPath = Path.Combine(spvDir, "matmul_ptq1_0_f32_gemm_coopmat128.spv");
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_PTQ1_GEMM_LEGACY") != "1"
            && device.HasCooperativeMatrix && device.SubgroupSize == 64 && File.Exists(tiledPath))
        {
            tiledModule = VulkanModule.LoadFromFile(device, tiledPath);
            try
            {
                Span<VkDescriptorBinding> tb = stackalloc VkDescriptorBinding[3];
                tb[0] = new VkDescriptorBinding(0);
                tb[1] = new VkDescriptorBinding(1);
                tb[2] = new VkDescriptorBinding(2);
                tiledPipeline = tiledModule.CreateComputePipeline(
                    entryPoint: "main", bindings: tb, pushConstantBytes: TiledPushConstantBytes);
                tiledPool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3);
            }
            catch
            {
                tiledPipeline?.Dispose();
                tiledModule.Dispose();
                tiledModule = null;
                tiledPipeline = null;
            }
        }

        var kernel = new MatMulPTQ1_0GemmF32Kernel(device, module, pipeline, pool, tiledModule, tiledPipeline, tiledPool);
        kernel.PreWarm();
        return kernel;
    }

    /// <summary>
    /// #2096: runs each pipeline once on a one-tile problem at load, so any lazy driver-side pipeline compile happens here and not inside
    /// the first prefill submission (a 2.1 s cold first submission preceded the iGPU device loss). Best effort: a failure is ignored.
    /// </summary>
    private void PreWarm()
    {
        try
        {
            const int m = 128, k = 128, n = 128;
            using var w = _device.Allocate((long)m * (k / PTQ1_0GroupSize) * PTQ1_0GroupBytes);
            using var b = _device.Allocate((long)n * k * sizeof(float));
            using var c = _device.Allocate((long)n * m * sizeof(float));
            Launch(w, b, c, m, k, n, forceUntiled: true);
            if (_tiledPipeline is not null) Launch(w, b, c, m, k, n);
        }
        catch (VulkanException)
        {
            // Pre-warm only; the real dispatch reports any genuine failure.
        }
    }

    internal void InvalidateDescriptorCache() { _descriptorCache.Reset(); _tiledCache?.Reset(); }

    /// <summary>Dispatches the GEMM synchronously.</summary>
    public void Launch(
        VulkanDevice.Buffer weightsPTQ1_0, VulkanDevice.Buffer inputB, VulkanDevice.Buffer outputC,
        int m, int k, int n, bool forceUntiled = false)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, weightsPTQ1_0, inputB, outputC, m, k, n, forceUntiled: forceUntiled);
        ctx.SubmitAndWait();
    }

    /// <summary>Records the PTQ1_0 GEMM into <paramref name="cmdBuf"/> without submitting.</summary>
    public unsafe void Record(
        nint cmdBuf,
        VulkanDevice.Buffer weightsPTQ1_0, VulkanDevice.Buffer inputB, VulkanDevice.Buffer outputC,
        int m, int k, int n, int tokenBase = 0, int tokenCount = -1, bool forceUntiled = false)
    {
        if (tokenCount < 0) tokenCount = n - tokenBase;
        if (tokenBase < 0 || tokenCount <= 0 || tokenBase + tokenCount > n)
            throw new ArgumentOutOfRangeException(nameof(tokenBase), $"token slice [{tokenBase}, {tokenBase + tokenCount}) is outside n = {n}");
        if (m <= 0) throw new ArgumentOutOfRangeException(nameof(m));
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));
        if ((k % PTQ1_0GroupSize) != 0)
            throw new ArgumentException($"k must be a multiple of {PTQ1_0GroupSize}, got {k}", nameof(k));

        int blocksPerRow = k / PTQ1_0GroupSize;
        long rowBytes = (long)blocksPerRow * PTQ1_0GroupBytes;

        long weightsMin = (long)m * rowBytes;
        if (weightsPTQ1_0.Size < weightsMin)
            throw new ArgumentException(
                $"Weights buffer too small: need >= {weightsMin} bytes (m·(k/128)·28), got {weightsPTQ1_0.Size}.",
                nameof(weightsPTQ1_0));
        if (inputB.Size < (long)n * k * sizeof(float))
            throw new ArgumentException("Input buffer too small.", nameof(inputB));
        if (outputC.Size < (long)n * m * sizeof(float))
            throw new ArgumentException("Output buffer too small.", nameof(outputC));

        Span<nint> buffers = stackalloc nint[3] { weightsPTQ1_0.Handle, inputB.Handle, outputC.Handle };

        bool tiled = _tiledPipeline is not null && !forceUntiled && tokenCount >= TiledMinTokens;
        LastRecordWasTiled = tiled;
        ComputePipeline pipe = tiled ? _tiledPipeline! : _pipeline;
        nint descriptorSet = (tiled ? _tiledCache! : _descriptorCache).GetOrCreate(buffers);

        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, pipe.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(
            cmdBuf, VkPipelineBindPoint.Compute, pipe.Layout,
            0, 1, descriptorSet, 0, 0);

        if (tiled)
        {
            Span<uint> tpc = stackalloc uint[6]
            {
                (uint)m, (uint)k, (uint)n, (uint)blocksPerRow, (uint)tokenBase, (uint)(tokenBase + tokenCount),
            };
            fixed (uint* pcPtr = tpc)
            {
                VulkanApi.vkCmdPushConstants(
                    cmdBuf, pipe.Layout, VkShaderStageFlags.Compute,
                    0, TiledPushConstantBytes, (nint)pcPtr);
            }
            VulkanApi.vkCmdDispatch(cmdBuf, (uint)((m + TileM - 1) / TileM), (uint)((tokenCount + TileN - 1) / TileN), 1);
            return;
        }

        Span<uint> pc = stackalloc uint[5]
        {
            (uint)m,
            (uint)k,
            (uint)n,
            (uint)blocksPerRow,
            (uint)tokenBase,
        };
        fixed (uint* pcPtr = pc)
        {
            VulkanApi.vkCmdPushConstants(
                cmdBuf, pipe.Layout, VkShaderStageFlags.Compute,
                0, PushConstantBytes, (nint)pcPtr);
        }

        VulkanApi.vkCmdDispatch(cmdBuf, (uint)m, (uint)tokenCount, 1);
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
        if (_tiledPool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _tiledPool, 0);
        _tiledPipeline?.Dispose();
        _tiledModule?.Dispose();
    }
}
