using DotLLM.Core.Configuration;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Token-grouped MoE INDEXED Q5_K down on an F32 activation with SwiGLU fused into the read (#2239 D4), for 2..8-row (MTP verify) steps:
/// <c>y[n, m] = sum_k dequant_q5k(bank[indices[n], m, k]) * (silu(gate[n, k]) * up[n, k])</c> (NOT routing-weighted).
/// </summary>
/// <remarks>
/// The one-row <see cref="MoeIndexedMatmulQ5KF32InSwigluKernel"/> (D1) arithmetic with the grouping of <see cref="MoeIndexedMatmulTokenGroupedKernel"/>: the
/// workgroup of the first expanded row selecting an expert decodes each Q5_K block once and dots it with every row selecting that expert (a row's value does
/// not depend on which rows share its expert). The weights stay Q5_K in place (rule 2); the activation is read as F32 straight from the gate/up buffers
/// (no SwiGLU dispatch, no Q8_1 scratch, no stored silu row). One pipeline per tokens-per-pass value (2..8), built on first use.
/// </remarks>
public sealed class MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel : IDisposable
{
    /// <summary>Elements per Q5_K super-block.</summary>
    public const int GroupSize = QuantFormat.KQuantGroupSize;

    private const int BuffersPerSet = 5;
    private const int PushConstantBytes = 5 * sizeof(uint);

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly uint _requiredSubgroupSize;
    private readonly Variant?[] _variants = new Variant?[MoeIndexedMatmulTokenGroupedKernel.MaxTokensPerPass + 1];
    private bool _disposed;

    private sealed class Variant(ComputePipeline pipeline, nint pool, DescriptorSetCache cache)
    {
        public readonly ComputePipeline Pipeline = pipeline;
        public readonly nint Pool = pool;
        public readonly DescriptorSetCache Cache = cache;
    }

    /// <summary>Output rows per workgroup; the dispatched M must be a multiple of it.</summary>
    public int RowsPerGroup { get; }

    /// <summary>Dispatches recorded (test hook: proves the path ran).</summary>
    public long RecordCount { get; private set; }

    private MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel(VulkanDevice device, VulkanModule module, int rowsPerGroup, uint subgroup)
    {
        _device = device; _module = module; RowsPerGroup = rowsPerGroup; _requiredSubgroupSize = subgroup;
    }

    /// <summary>
    /// Loads <c>moe_indexed_matmul_q5_k_f32in_swiglu_tg.spv</c>. Null when the SPIR-V is missing or the subgroups hold fewer than 32 lanes
    /// (the leader ballot needs the 32-thread workgroup in one subgroup).
    /// </summary>
    public static MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel? TryCreate(VulkanDevice device, string spvDir, int rowsPerGroup = 2)
    {
        if (rowsPerGroup < 1) throw new ArgumentOutOfRangeException(nameof(rowsPerGroup));
        string path = Path.Combine(spvDir, "moe_indexed_matmul_q5_k_f32in_swiglu_tg.spv");
        if (!File.Exists(path)) return null;
        uint subgroup = Wave32SubgroupControl.RequiredSubgroupSizeFor(device);
        if (subgroup != 32 && device.SubgroupSize < 32) return null;
        var module = VulkanModule.LoadFromFile(device, path);
        return new MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel(device, module, rowsPerGroup, subgroup);
    }

    private Variant GetVariant(int maxT)
    {
        if (_variants[maxT] is { } v) return v;
        Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[BuffersPerSet];
        for (int i = 0; i < BuffersPerSet; i++) bindings[i] = new VkDescriptorBinding((uint)i);
        var pipeline = _module.CreateComputePipeline(
            entryPoint: "main", bindings: bindings, pushConstantBytes: PushConstantBytes,
            requiredSubgroupSize: _requiredSubgroupSize, specConstants: new[] { (uint)RowsPerGroup, (uint)maxT });
        nint pool = KernelSupport.CreateDescriptorPool(_device, buffersPerSet: (uint)BuffersPerSet);
        v = new Variant(pipeline, pool, new DescriptorSetCache(_device, pool, pipeline, buffersPerSet: BuffersPerSet));
        _variants[maxT] = v;
        return v;
    }

    /// <summary>Drops every cached descriptor set; call when scratch buffers have been re-allocated.</summary>
    internal void InvalidateDescriptorCache()
    {
        foreach (var v in _variants) v?.Cache.Reset();
    }

    /// <summary>Synchronous launch - wraps <see cref="Record"/>; used by unit tests.</summary>
    public void Launch(VulkanDevice.Buffer bank, VulkanDevice.Buffer gate, VulkanDevice.Buffer up, VulkanDevice.Buffer indices, VulkanDevice.Buffer y,
        int m, int k, int n, int numExperts, int tokensPerPass)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, bank, gate, up, indices, y, m, k, n, numExperts, tokensPerPass);
        ctx.SubmitAndWait();
    }

    /// <summary>Records the token-grouped down.</summary>
    /// <param name="cmdBuf">Open command buffer.</param>
    /// <param name="bank">Raw Q5_K bank, <c>numExperts * M * (K/256) * 176</c> bytes.</param>
    /// <param name="gate">F32 gate rows <c>[n * K]</c>.</param>
    /// <param name="up">F32 up rows <c>[n * K]</c>.</param>
    /// <param name="indices">int32 expert id per expanded row.</param>
    /// <param name="y">F32 output <c>[n, m]</c> (unweighted).</param>
    /// <param name="m">Output dim (multiple of <see cref="RowsPerGroup"/>).</param>
    /// <param name="k">Input dim (multiple of 256).</param>
    /// <param name="n">Expanded rows (<c>seqLen * topK</c>, at most 64).</param>
    /// <param name="numExperts">Bank expert count (bounds check).</param>
    /// <param name="tokensPerPass">Rows one weight pass serves (1..8; normally the token count).</param>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer bank, VulkanDevice.Buffer gate, VulkanDevice.Buffer up, VulkanDevice.Buffer indices,
        VulkanDevice.Buffer y, int m, int k, int n, int numExperts, int tokensPerPass)
    {
        if (m <= 0 || (m % RowsPerGroup) != 0) throw new ArgumentOutOfRangeException(nameof(m));
        if (k <= 0 || (k % GroupSize) != 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (n <= 0 || n > MoeIndexedMatmulTokenGroupedKernel.MaxRows) throw new ArgumentOutOfRangeException(nameof(n));
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));
        if (tokensPerPass < 1 || tokensPerPass > MoeIndexedMatmulTokenGroupedKernel.MaxTokensPerPass) throw new ArgumentOutOfRangeException(nameof(tokensPerPass));
        int blocksPerRow = k / GroupSize;
        long xBytes = (long)n * k * sizeof(float);
        if (bank.Size < (long)numExperts * m * blocksPerRow * QuantFormat.Q5_KBlockBytes) throw new ArgumentException("bank buffer too small.", nameof(bank));
        if (gate.Size < xBytes) throw new ArgumentException("gate buffer too small.", nameof(gate));
        if (up.Size < xBytes) throw new ArgumentException("up buffer too small.", nameof(up));
        if (indices.Size < (long)n * sizeof(int)) throw new ArgumentException("indices buffer too small.", nameof(indices));
        if (y.Size < (long)n * m * sizeof(float)) throw new ArgumentException("y buffer too small.", nameof(y));

        var v = GetVariant(tokensPerPass);
        Span<nint> buffers = stackalloc nint[BuffersPerSet] { bank.Handle, gate.Handle, up.Handle, indices.Handle, y.Handle };
        nint set = v.Cache.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, v.Pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, v.Pipeline.Layout, 0, 1, set, 0, 0);
        Span<uint> pc = stackalloc uint[5] { (uint)m, (uint)k, (uint)n, (uint)numExperts, (uint)blocksPerRow };
        fixed (uint* p = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, v.Pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)p);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)(m / RowsPerGroup), (uint)n, 1);
        RecordCount++;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var v in _variants)
        {
            if (v is null) continue;
            if (v.Pool != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, v.Pool, 0);
            v.Pipeline.Dispose();
        }
        _module.Dispose();
    }
}
