using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>Weight formats served by <see cref="MoeIndexedMatmulTokenGroupedKernel"/>.</summary>
public enum MoeTokenGroupedQuant
{
    /// <summary>Q4_K, 144-byte super-blocks.</summary>
    Q4_K,
    /// <summary>Q5_K, 176-byte super-blocks.</summary>
    Q5_K,
    /// <summary>Q6_K, 210-byte super-blocks.</summary>
    Q6_K,
    /// <summary>IQ4_XS, 136-byte super-blocks.</summary>
    IQ4_XS,
}

/// <summary>
/// MoE indexed MMVQ for 2..8-row steps that reuses an expert's weights across the tokens selecting it (#2239 multi-row experts):
/// <c>y[n, m] = sum_k dequant(bank[indices[n], m, k]) * x[n / xDiv, k]</c>, the contract of <see cref="MoeIndexedMatmulKQuantMmvqKernel"/>
/// (same bindings, push constants, grid and output layout), but the workgroup of the first expanded row selecting an expert computes every row that
/// selects it from ONE pass over the expert's weights (the others exit after a ballot). Per-row arithmetic matches the multi-row kernel.
/// </summary>
/// <remarks>
/// One pipeline per tokens-per-pass value <c>MAXT</c> (2..8, a specialization constant), built on first use. Weights are read in place (rule 2);
/// activations are the row-major Q8_1 rows of <see cref="QuantizeQ8_1RowsKernel"/>. Requires <c>N &lt;= 64</c>.
/// </remarks>
public sealed class MoeIndexedMatmulTokenGroupedKernel : IDisposable
{
    /// <summary>Elements per super-block (all served formats).</summary>
    public const int GroupSize = 256;

    /// <summary>Largest expanded-row count the leader ballot covers.</summary>
    public const int MaxRows = 64;

    /// <summary>Largest tokens-per-pass specialization.</summary>
    public const int MaxTokensPerPass = 8;

    private const int BuffersPerSet = 5;
    private const int PushConstantBytes = 6 * sizeof(uint);

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly int _blockBytes;
    private readonly uint _requiredSubgroupSize;
    private readonly Variant?[] _variants = new Variant?[MaxTokensPerPass + 1];
    private readonly Variant?[] _vecVariants = new Variant?[MaxTokensPerPass + 1];
    private VulkanModule? _vecModule;
    private bool _vecProbed;
    private readonly string _spvDir;
    private bool _disposed;

    private sealed class Variant(ComputePipeline pipeline, nint pool, DescriptorSetCache cache)
    {
        public readonly ComputePipeline Pipeline = pipeline;
        public readonly nint Pool = pool;
        public readonly DescriptorSetCache Cache = cache;
    }

    /// <summary>Weight format.</summary>
    public MoeTokenGroupedQuant Quant { get; }

    /// <summary>Output rows per workgroup.</summary>
    public int RowsPerGroup { get; }

    /// <summary>Dispatches recorded (test hook: proves the path ran).</summary>
    public long RecordCount { get; private set; }

    private MoeIndexedMatmulTokenGroupedKernel(VulkanDevice device, VulkanModule module, string spvDir, MoeTokenGroupedQuant quant, int blockBytes, int rowsPerGroup, uint subgroup)
    {
        _device = device; _module = module; _spvDir = spvDir; Quant = quant; _blockBytes = blockBytes; RowsPerGroup = rowsPerGroup; _requiredSubgroupSize = subgroup;
    }

    /// <summary>SPIR-V file name of <paramref name="quant"/>.</summary>
    public static string SpvName(MoeTokenGroupedQuant quant) => quant switch
    {
        MoeTokenGroupedQuant.Q4_K => "moe_indexed_matmul_q4_k_mmvq_tg.spv",
        MoeTokenGroupedQuant.Q5_K => "moe_indexed_matmul_q5_k_mmvq_tg.spv",
        MoeTokenGroupedQuant.Q6_K => "moe_indexed_matmul_q6_k_mmvq_tg.spv",
        _ => "moe_indexed_matmul_iq4_xs_mmvq_tg.spv",
    };

    private static int BlockBytes(MoeTokenGroupedQuant quant) => quant switch
    {
        MoeTokenGroupedQuant.Q4_K => 144,
        MoeTokenGroupedQuant.Q5_K => 176,
        MoeTokenGroupedQuant.Q6_K => 210,
        _ => 136,
    };

    /// <summary>
    /// Loads the token-grouped shader of <paramref name="quant"/>. Returns <c>null</c> when the SPIR-V is missing, the device lacks integer dot products,
    /// or its subgroups are narrower than the 32-lane workgroup (the leader ballot needs the workgroup in one subgroup).
    /// </summary>
    public static MoeIndexedMatmulTokenGroupedKernel? TryCreate(VulkanDevice device, string spvDir, MoeTokenGroupedQuant quant, int rowsPerGroup = 2)
    {
        if (!device.HasIntegerDotProduct) return null;
        if (rowsPerGroup < 1) throw new ArgumentOutOfRangeException(nameof(rowsPerGroup));
        string path = Path.Combine(spvDir, SpvName(quant));
        if (!File.Exists(path)) return null;
        uint subgroup = Wave32SubgroupControl.RequiredSubgroupSizeFor(device);
        if (subgroup == 0 && device.SubgroupSize < 32) return null;
        var module = VulkanModule.LoadFromFile(device, path);
        return new MoeIndexedMatmulTokenGroupedKernel(device, module, spvDir, quant, BlockBytes(quant), rowsPerGroup, subgroup);
    }

    /// <summary>
    /// The vectorised-read module of the Q5_K shader (#2239 D5; bit-identical arithmetic: uvec4 block loads and word-parallel unpack in place of per-byte scalar reads),
    /// or null for other formats / when the SPIR-V is missing.
    /// </summary>
    private VulkanModule? VecModule()
    {
        if (_vecProbed) return _vecModule;
        _vecProbed = true;
        if (Quant != MoeTokenGroupedQuant.Q5_K) return null;
        string path = Path.Combine(_spvDir, "moe_indexed_matmul_q5_k_mmvq_tg_v.spv");
        if (File.Exists(path)) _vecModule = VulkanModule.LoadFromFile(_device, path);
        return _vecModule;
    }

    /// <summary>True when the vectorised-read (#2239 D5) SPIR-V is present (test hook: a bit-identity test must not compare the scalar shader with itself).</summary>
    internal bool HasVectorisedVariant => VecModule() is not null;

    private Variant GetVariant(int maxT, bool vectorized)
    {
        var table = vectorized ? _vecVariants : _variants;
        var module = vectorized ? VecModule()! : _module;
        if (table[maxT] is { } v) return v;
        Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[BuffersPerSet];
        for (int i = 0; i < BuffersPerSet; i++) bindings[i] = new VkDescriptorBinding((uint)i);
        var pipeline = module.CreateComputePipeline(
            entryPoint: "main", bindings: bindings, pushConstantBytes: PushConstantBytes,
            requiredSubgroupSize: _requiredSubgroupSize, specConstants: new[] { (uint)RowsPerGroup, (uint)maxT });
        nint pool = KernelSupport.CreateDescriptorPool(_device, buffersPerSet: (uint)BuffersPerSet);
        v = new Variant(pipeline, pool, new DescriptorSetCache(_device, pool, pipeline, buffersPerSet: BuffersPerSet));
        table[maxT] = v;
        return v;
    }

    /// <summary>Drops every cached descriptor set; call when scratch buffers have been re-allocated.</summary>
    internal void InvalidateDescriptorCache()
    {
        foreach (var v in _variants) v?.Cache.Reset();
        foreach (var v in _vecVariants) v?.Cache.Reset();
    }

    /// <summary>Records the token-grouped expert matmul.</summary>
    /// <param name="cmdBuf">Open command buffer.</param>
    /// <param name="bank">Packed bank, <c>numExperts * M * (K/256) * blockBytes</c> bytes.</param>
    /// <param name="xq">Q8_1 packed activations, <c>ceil(n / xDiv)</c> rows.</param>
    /// <param name="xds">Q8_1 (scale, sum) pairs of those rows.</param>
    /// <param name="indices">int32 expert id per expanded row.</param>
    /// <param name="y">F32 output <c>[n, m]</c>.</param>
    /// <param name="m">Output dim (multiple of <see cref="RowsPerGroup"/>).</param>
    /// <param name="k">Input dim (multiple of 256).</param>
    /// <param name="n">Expanded rows (<c>seqLen * topK</c>, at most 64).</param>
    /// <param name="numExperts">Bank expert count (bounds check).</param>
    /// <param name="tokensPerPass">Rows one weight pass serves (2..8; normally the token count, the most rows that can share an expert).</param>
    /// <param name="xDiv">Activation row of expanded row r = <c>r / xDiv</c>.</param>
    /// <param name="vectorized">Q5_K only (#2239 D5): the uvec4-read shader variant (bit-identical); ignored for other formats or when its SPIR-V is missing.</param>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer bank, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds,
        VulkanDevice.Buffer indices, VulkanDevice.Buffer y, int m, int k, int n, int numExperts, int tokensPerPass, int xDiv = 1, bool vectorized = false)
    {
        vectorized = vectorized && VecModule() is not null;
        if (m <= 0 || (m % RowsPerGroup) != 0) throw new ArgumentOutOfRangeException(nameof(m));
        if (k <= 0 || (k % GroupSize) != 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (n <= 0 || n > MaxRows) throw new ArgumentOutOfRangeException(nameof(n));
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));
        if (xDiv <= 0) throw new ArgumentOutOfRangeException(nameof(xDiv));
        if (tokensPerPass < 1 || tokensPerPass > MaxTokensPerPass) throw new ArgumentOutOfRangeException(nameof(tokensPerPass));
        int xRows = (n + xDiv - 1) / xDiv;
        int blocksPerRow = k / GroupSize;
        if (bank.Size < (long)numExperts * m * blocksPerRow * _blockBytes) throw new ArgumentException("bank buffer too small.", nameof(bank));
        if (xq.Size < QuantizeQ8_1RowsKernel.PackedBytes(xRows, k)) throw new ArgumentException("Packed activation buffer too small.", nameof(xq));
        if (xds.Size < QuantizeQ8_1RowsKernel.ScaleBytes(xRows, k)) throw new ArgumentException("Activation scale buffer too small.", nameof(xds));
        if (indices.Size < (long)n * sizeof(int)) throw new ArgumentException("indices buffer too small.", nameof(indices));
        if (y.Size < (long)n * m * sizeof(float)) throw new ArgumentException("y buffer too small.", nameof(y));

        var v = GetVariant(tokensPerPass, vectorized);
        Span<nint> buffers = stackalloc nint[BuffersPerSet] { bank.Handle, xq.Handle, xds.Handle, indices.Handle, y.Handle };
        nint set = v.Cache.GetOrCreate(buffers);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, v.Pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, v.Pipeline.Layout, 0, 1, set, 0, 0);
        Span<uint> pc = stackalloc uint[6] { (uint)m, (uint)k, (uint)n, (uint)numExperts, (uint)blocksPerRow, (uint)xDiv };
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
        foreach (var v in _variants.Concat(_vecVariants))
        {
            if (v is null) continue;
            if (v.Pool != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, v.Pool, 0);
            v.Pipeline.Dispose();
        }
        _vecModule?.Dispose();
        _module.Dispose();
    }
}
