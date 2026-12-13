using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Two-dispatch fused LoRA delta on an <b>F16 activation</b> (issue #2163): the encoder twin of <see cref="LoraDeltaGemvFusedF32Kernel"/> for the BERT / nomic-bert / EmbeddingGemma
/// Vulkan encoders, whose stored activations are F16 (docs/PRECISION.md rule 1).
/// <list type="number">
///   <item><c>tmp[t, r] = dot(B[r, :], x[t, :])</c> (one workgroup per <c>(r, t)</c>, F32 accumulate; <c>x</c> read as F16).</item>
///   <item><c>y[t, m] = f16(f32(y[t, m]) + sum_r A[m, r] * tmp[t, r])</c> (in place; F32 accumulate, one extra F16 rounding of the adapted output).</item>
/// </list>
/// The factors are the same device format the other models use (<see cref="VulkanLoraAdapter"/>: F16 or BF16 with <c>alpha / rank</c> folded into <c>B</c>, widened in registers);
/// the stage-1 <c>tmp</c> is F32 or BF16 (<c>DOTLLM_LORA_TMP</c>). There is no rank cap: the rank is a dispatch extent and a loop bound, so any adapter rank runs.
/// </summary>
internal sealed class LoraDeltaF16ActKernel : IDisposable
{
    private const int WorkgroupTile = 64;

    private readonly int _fmt;       // 0 = F16 factors, 1 = BF16 factors
    private readonly bool _tmpBf16;
    private readonly VulkanDevice _device;
    private readonly VulkanModule _moduleB, _moduleA;
    private readonly ComputePipeline _pipelineB, _pipelineA;
    private readonly nint _poolB, _poolA;
    private readonly DescriptorSetCache _cacheB, _cacheA;
    private bool _disposed;

    private LoraDeltaF16ActKernel(int fmt, bool tmpBf16, VulkanDevice device, VulkanModule moduleB, ComputePipeline pipelineB, nint poolB,
        VulkanModule moduleA, ComputePipeline pipelineA, nint poolA)
    {
        _fmt = fmt; _tmpBf16 = tmpBf16; _device = device;
        _moduleB = moduleB; _pipelineB = pipelineB; _poolB = poolB;
        _moduleA = moduleA; _pipelineA = pipelineA; _poolA = poolA;
        _cacheB = new DescriptorSetCache(device, poolB, pipelineB, buffersPerSet: 3);
        _cacheA = new DescriptorSetCache(device, poolA, pipelineA, buffersPerSet: 3);
    }

    private static string SpvName(string stage, bool tmpBf16) => $"{stage}_{(tmpBf16 ? "a16t" : "a16")}.spv";

    /// <summary>True when both SPIR-V blobs of this variant are present in <paramref name="spvDir"/>.</summary>
    public static bool IsAvailable(string spvDir, bool tmpBf16)
        => File.Exists(Path.Combine(spvDir, SpvName("lora_delta_b_reduce", tmpBf16))) && File.Exists(Path.Combine(spvDir, SpvName("lora_delta_gemv_fused", tmpBf16)));

    /// <summary>Creates the kernel for factor storage <paramref name="fmt"/> (0 F16, 1 BF16); <paramref name="tmpBf16"/> stores the stage-1 tmp as BF16 (needs <c>storageBuffer16BitAccess</c>).</summary>
    public static LoraDeltaF16ActKernel Create(VulkanDevice device, string spvDir, int fmt, bool tmpBf16)
    {
        if (fmt is not (0 or 1)) throw new ArgumentOutOfRangeException(nameof(fmt), "16-bit factors only (0 = F16, 1 = BF16).");
        string pathB = Path.Combine(spvDir, SpvName("lora_delta_b_reduce", tmpBf16));
        string pathA = Path.Combine(spvDir, SpvName("lora_delta_gemv_fused", tmpBf16));
        foreach (var p in new[] { pathB, pathA })
            if (!File.Exists(p))
                throw new FileNotFoundException($"Vulkan SPIR-V not found: {p}. Run native/vulkan/build.sh (or build.ps1) after installing the Vulkan SDK.");

        var moduleB = VulkanModule.LoadFromFile(device, pathB);
        VulkanModule? moduleA = null;
        ComputePipeline? pipelineB = null, pipelineA = null;
        nint poolB = 0, poolA = 0;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[3];
            for (int i = 0; i < 3; i++) bindings[i] = new VkDescriptorBinding((uint)i);
            pipelineB = moduleB.CreateComputePipeline("main", bindings, pushConstantBytes: 4 * sizeof(uint));
            poolB = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3);
            moduleA = VulkanModule.LoadFromFile(device, pathA);
            pipelineA = moduleA.CreateComputePipeline("main", bindings, pushConstantBytes: 4 * sizeof(uint));
            poolA = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3);
        }
        catch
        {
            pipelineA?.Dispose(); pipelineB?.Dispose(); moduleA?.Dispose(); moduleB.Dispose();
            if (poolB != 0) VulkanApi.vkDestroyDescriptorPool(device.Handle, poolB, 0);
            if (poolA != 0) VulkanApi.vkDestroyDescriptorPool(device.Handle, poolA, 0);
            throw;
        }
        return new LoraDeltaF16ActKernel(fmt, tmpBf16, device, moduleB, pipelineB, poolB, moduleA, pipelineA, poolA);
    }

    /// <summary>Descriptor sets cached across both stages (admission / test seam).</summary>
    internal int CachedSets => _cacheB.Count + _cacheA.Count;

    /// <summary>Drops every cached descriptor set (call when scratch or factor buffers were re-created, or the adapter changed).</summary>
    internal void InvalidateDescriptorCache() { _cacheB.Reset(); _cacheA.Reset(); }

    /// <summary>Bytes of the stage-1 <c>tmp</c> for <paramref name="rows"/> x <paramref name="rank"/>.</summary>
    internal long TmpBytes(int rows, int rank) => (long)rows * rank * (_tmpBf16 ? sizeof(ushort) : sizeof(float));

    /// <summary>
    /// Records the two-dispatch delta: <c>y[rows, outputDim] += x[rows, inputDim] B^T A^T</c>, <paramref name="x"/> and <paramref name="y"/> F16. A barrier orders stage 1's <c>tmp</c> before stage 2;
    /// the caller orders the base projection's write of <paramref name="y"/> before this call and this call's RMW of <paramref name="y"/> / its use of <paramref name="tmp"/> after it.
    /// </summary>
    public unsafe void Record(nint cmdBuf, VulkanDevice.Buffer x, VulkanDevice.Buffer bWeight, VulkanDevice.Buffer aWeight, VulkanDevice.Buffer y, VulkanDevice.Buffer tmp,
        int rows, int inputDim, int outputDim, int rank)
    {
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
        if (inputDim <= 0) throw new ArgumentOutOfRangeException(nameof(inputDim));
        if (outputDim <= 0) throw new ArgumentOutOfRangeException(nameof(outputDim));
        if (rank <= 0) throw new ArgumentOutOfRangeException(nameof(rank));
        if (x.Size < (long)rows * inputDim * sizeof(ushort)) throw new ArgumentException("x buffer too small.", nameof(x));
        if (bWeight.Size < (long)rank * inputDim * sizeof(ushort)) throw new ArgumentException("bWeight buffer too small.", nameof(bWeight));
        if (aWeight.Size < (long)outputDim * rank * sizeof(ushort)) throw new ArgumentException("aWeight buffer too small.", nameof(aWeight));
        if (y.Size < (long)rows * outputDim * sizeof(ushort)) throw new ArgumentException("y buffer too small.", nameof(y));
        if (tmp.Size < TmpBytes(rows, rank)) throw new ArgumentException("tmp buffer too small.", nameof(tmp));

        Span<nint> buffersB = stackalloc nint[3] { x.Handle, bWeight.Handle, tmp.Handle };
        nint setB = _cacheB.GetOrCreate(buffersB);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipelineB.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipelineB.Layout, 0, 1, setB, 0, 0);
        Span<uint> pcB = stackalloc uint[4] { (uint)inputDim, (uint)rank, (uint)rows, (uint)_fmt };
        fixed (uint* p = pcB) VulkanApi.vkCmdPushConstants(cmdBuf, _pipelineB.Layout, VkShaderStageFlags.Compute, 0, 4 * sizeof(uint), (nint)p);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)rank, (uint)rows, 1);

        if (_device.ActiveHazards is null) KernelSupport.ComputeToComputeBarrier(cmdBuf);

        Span<nint> buffersA = stackalloc nint[3] { tmp.Handle, aWeight.Handle, y.Handle };
        nint setA = _cacheA.GetOrCreate(buffersA);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipelineA.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipelineA.Layout, 0, 1, setA, 0, 0);
        Span<uint> pcA = stackalloc uint[4] { (uint)outputDim, (uint)rank, (uint)rows, (uint)_fmt };
        fixed (uint* p = pcA) VulkanApi.vkCmdPushConstants(cmdBuf, _pipelineA.Layout, VkShaderStageFlags.Compute, 0, 4 * sizeof(uint), (nint)p);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)((outputDim + WorkgroupTile - 1) / WorkgroupTile), (uint)rows, 1);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_poolB != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _poolB, 0);
        if (_poolA != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _poolA, 0);
        _pipelineB.Dispose(); _pipelineA.Dispose(); _moduleB.Dispose(); _moduleA.Dispose();
    }
}
