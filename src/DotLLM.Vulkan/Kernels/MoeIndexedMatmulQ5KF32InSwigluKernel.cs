using DotLLM.Core.Configuration;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// MoE INDEXED Q5_K decode down GEMV on an F32 activation (#2239 D1):
/// <c>y[n, m] = w[n] * sum_k dequant_q5k(bank[indices[n], m, k]) * (silu(gate[n, k]) * up[n, k])</c>.
/// </summary>
/// <remarks>
/// llama.cpp skips the Q8_1 activation quantise on AMD for K &lt; 2048 and reads the activation as F32; at the expert intermediate of
/// Qwen4-35B-A3B (K = 512) quantise + dp4a MMVQ costs more than it saves. This kernel reads the Q5_K bank in place, takes the SwiGLU of the two F32
/// expert-intermediate buffers in its activation read (no SwiGLU dispatch, no Q8_1 scratch, no stored silu row) and multiplies the router weight
/// into its epilogue (the combine pass then adds the slot rows unweighted, see <see cref="MoeScatterGatedAddDecodeF32Kernel"/>).
/// Decode rows only (<c>N = topK</c>); one wave32 per workgroup, <see cref="RowsPerGroup"/> output rows each.
/// </remarks>
public sealed class MoeIndexedMatmulQ5KF32InSwigluKernel : IDisposable
{
    /// <summary>Q5_K super-block bytes.</summary>
    public const int BlockBytes = QuantFormat.Q5_KBlockBytes;

    /// <summary>Elements per Q5_K super-block.</summary>
    public const int GroupSize = QuantFormat.KQuantGroupSize;

    private const int BuffersPerSet = 6;
    private const int PushConstantBytes = 5 * sizeof(uint);   // M, K, N, numExperts, blocksPerRow

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    /// <summary>Output rows each workgroup produces; the dispatched M must be a multiple of it.</summary>
    public int RowsPerGroup { get; }

    private MoeIndexedMatmulQ5KF32InSwigluKernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool, int rowsPerGroup)
    {
        RowsPerGroup = rowsPerGroup;
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: BuffersPerSet);
    }

    /// <summary>
    /// Loads <c>moe_indexed_matmul_q5_k_f32in_swiglu.spv</c> with <paramref name="rowsPerGroup"/> rows per workgroup. Null when the SPV is missing or the device's subgroups hold fewer than 32 lanes.
    /// The shader reduces with subgroup ops over a 32-thread workgroup, so it takes the wave32 pin where the device offers it.
    /// </summary>
    public static MoeIndexedMatmulQ5KF32InSwigluKernel? TryCreate(VulkanDevice device, string spvDir, int rowsPerGroup = 4)
    {
        if (rowsPerGroup < 1) throw new ArgumentOutOfRangeException(nameof(rowsPerGroup));
        string path = Path.Combine(spvDir, "moe_indexed_matmul_q5_k_f32in_swiglu.spv");
        if (!File.Exists(path)) return null;

        uint requiredSubgroupSize = Wave32SubgroupControl.RequiredSubgroupSizeFor(device);
        // The 32-thread workgroup reduces with one subgroupAdd, so the subgroup must hold all 32 lanes: pinned to wave32, or a device default of >= 32
        // (a wave64 default still reduces the 32 live lanes). Below that the sum would be partial: return null and the caller keeps the quantize + MMVQ path.
        if (requiredSubgroupSize != 32 && device.SubgroupSize < 32) return null;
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
                specConstants: new[] { (uint)rowsPerGroup });
        }
        catch
        {
            module.Dispose();
            throw;
        }

        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: BuffersPerSet);
        return new MoeIndexedMatmulQ5KF32InSwigluKernel(device, module, pipeline, pool, rowsPerGroup);
    }

    /// <summary>Drops every cached descriptor set; call when scratch buffers have been re-allocated.</summary>
    internal void InvalidateDescriptorCache() => _descriptorCache.Reset();

    /// <summary>Synchronous launch - wraps <see cref="Record"/>; used by unit tests and the microbench.</summary>
    public void Launch(VulkanDevice.Buffer bank, VulkanDevice.Buffer gate, VulkanDevice.Buffer up, VulkanDevice.Buffer indices,
        VulkanDevice.Buffer weights, VulkanDevice.Buffer y, int m, int k, int n, int numExperts)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, bank, gate, up, indices, weights, y, m, k, n, numExperts);
        ctx.SubmitAndWait();
    }

    /// <summary>Records the dispatch into <paramref name="cmdBuf"/>.</summary>
    /// <param name="cmdBuf">Open Vulkan command buffer.</param>
    /// <param name="bank">Raw Q5_K bank of <c>numExperts * M * (K/256) * 176</c> bytes.</param>
    /// <param name="gate">F32 gate rows <c>[n * K]</c>.</param>
    /// <param name="up">F32 up rows <c>[n * K]</c>.</param>
    /// <param name="indices">int32 expert id per row <c>[n]</c>.</param>
    /// <param name="weights">F32 router weight per row <c>[n]</c>, multiplied into the output.</param>
    /// <param name="y">F32 output rows <c>[n * M]</c> (already routing-weighted).</param>
    /// <param name="m">Per-expert output dim (a multiple of <see cref="RowsPerGroup"/>).</param>
    /// <param name="k">Input dim (a multiple of 256).</param>
    /// <param name="n">Expanded rows (topK for a decode row).</param>
    /// <param name="numExperts">Bank's first axis size (bounds check).</param>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer bank, VulkanDevice.Buffer gate, VulkanDevice.Buffer up, VulkanDevice.Buffer indices,
        VulkanDevice.Buffer weights, VulkanDevice.Buffer y, int m, int k, int n, int numExperts)
    {
        if (m <= 0 || (m % RowsPerGroup) != 0) throw new ArgumentException($"m must be a positive multiple of {RowsPerGroup}, got {m}", nameof(m));
        if (k <= 0 || (k % GroupSize) != 0) throw new ArgumentException($"k must be a multiple of {GroupSize}, got {k}", nameof(k));
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n));
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));

        int blocksPerRow = k / GroupSize;
        long bankBytes = (long)numExperts * m * blocksPerRow * BlockBytes;
        long xBytes = (long)n * k * sizeof(float);
        if (bank.Size < bankBytes) throw new ArgumentException("bank buffer too small.", nameof(bank));
        if (gate.Size < xBytes) throw new ArgumentException("gate buffer too small.", nameof(gate));
        if (up.Size < xBytes) throw new ArgumentException("up buffer too small.", nameof(up));
        if (indices.Size < (long)n * sizeof(int)) throw new ArgumentException("indices buffer too small.", nameof(indices));
        if (weights.Size < (long)n * sizeof(float)) throw new ArgumentException("weights buffer too small.", nameof(weights));
        if (y.Size < (long)n * m * sizeof(float)) throw new ArgumentException("y buffer too small.", nameof(y));

        Span<nint> buffers = stackalloc nint[BuffersPerSet] { bank.Handle, gate.Handle, up.Handle, indices.Handle, weights.Handle, y.Handle };
        nint descriptorSet = _descriptorCache.GetOrCreate(buffers);

        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, descriptorSet, 0, 0);

        Span<uint> pc = stackalloc uint[5] { (uint)m, (uint)k, (uint)n, (uint)numExperts, (uint)blocksPerRow };
        fixed (uint* pcPtr = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)pcPtr);

        VulkanApi.vkCmdDispatch(cmdBuf, (uint)(m / RowsPerGroup), (uint)n, 1);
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
