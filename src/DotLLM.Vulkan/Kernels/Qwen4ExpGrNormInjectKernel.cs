using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Qwen4-Exp gated-residual read at prefill (#2239 prefill-B, <c>qwen4exp_gr_norm_inject_f32.comp</c>): the out-of-place per-stream group
/// RMSNorm fused with the <c>S</c>-row inject projection (Q8_0 weight read in place) and its write gain <c>2 * sigmoid(g / S)</c>.
/// <c>xn</c> is bit-identical to <see cref="GroupRmsNormOopF32Kernel"/>; the gains are F32-accumulated (the M = 4 coopmat GEMM it replaces
/// staged both operands through F16). One workgroup per token.
/// </summary>
public sealed class Qwen4ExpGrNormInjectKernel : IDisposable
{
    /// <summary>SPIR-V file name.</summary>
    public const string SpvFileName = "qwen4exp_gr_norm_inject_f32.spv";

    /// <summary>SPIR-V of the twin that also writes xn as Q8_1 rows (int8 down GEMM input).</summary>
    public const string Q8SpvFileName = "qwen4exp_gr_norm_inject_q8_f32.spv";

    /// <summary>Largest stream count the shader handles.</summary>
    public const int MaxStreams = 4;

    private readonly int _bufferCount;
    private const int PushConstantBytes = 6 * sizeof(uint);   // seqLen, S, H, eps, rowBytes, invS

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    /// <summary>Whether this instance is the Q8_1-writing twin (<see cref="RecordQ8"/>).</summary>
    public bool WritesQ8 { get; }

    private Qwen4ExpGrNormInjectKernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool, bool q8)
    {
        WritesQ8 = q8;
        _bufferCount = q8 ? 7 : 5;
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: _bufferCount);
    }

    /// <summary>Whether the SPIR-V is present.</summary>
    public static bool IsAvailable(string spvDir, bool q8 = false) => File.Exists(Path.Combine(spvDir, q8 ? Q8SpvFileName : SpvFileName));

    /// <summary>Whether the fused kernel serves a row of <paramref name="streams"/> x <paramref name="hidden"/> (Q8_0 inject rows must stay 4-byte aligned).</summary>
    public static bool Accepts(int streams, int hidden) => streams >= 1 && streams <= MaxStreams && ((long)streams * hidden) % 64 == 0;

    /// <summary>Whether the Q8_1 twin serves the shape: <see cref="Accepts"/>, whole 256-lane iterations per group, and a subgroup of at least 32 lanes.</summary>
    public static bool AcceptsQ8(VulkanDevice device, int streams, int hidden) => Accepts(streams, hidden) && hidden % 256 == 0 && device.SubgroupSize >= 32;

    /// <summary>Loads the SPIR-V (<paramref name="q8"/>: the Q8_1-writing twin); null when it is absent.</summary>
    public static Qwen4ExpGrNormInjectKernel? TryCreate(VulkanDevice device, string spvDir, bool q8 = false)
    {
        if (!IsAvailable(spvDir, q8)) return null;
        int bufferCount = q8 ? 7 : 5;
        var module = VulkanModule.LoadFromFile(device, Path.Combine(spvDir, q8 ? Q8SpvFileName : SpvFileName));
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[bufferCount];
            for (int i = 0; i < bufferCount; i++) bindings[i] = new VkDescriptorBinding((uint)i);
            pipeline = module.CreateComputePipeline(entryPoint: "main", bindings: bindings, pushConstantBytes: PushConstantBytes);
        }
        catch
        {
            module.Dispose();
            throw;
        }
        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: (uint)bufferCount);
        return new Qwen4ExpGrNormInjectKernel(device, module, pipeline, pool, q8);
    }

    /// <summary>Drops every cached descriptor set; call when scratch buffers have been re-allocated.</summary>
    internal void InvalidateDescriptorCache() => _descriptorCache.Reset();

    /// <summary>
    /// Records <c>xn = groupRms(x) * gamma</c> and <c>gains[t, r] = 2 * sigmoid((xn[t] . inject[r]) / S)</c>.
    /// </summary>
    /// <param name="cmdBuf">Open command buffer.</param>
    /// <param name="x">F32 <c>[seqLen, S * H]</c> residual (read only).</param>
    /// <param name="gamma">F32 <c>[S * H]</c> norm weight.</param>
    /// <param name="xn">F32 <c>[seqLen, S * H]</c> output; must not alias <paramref name="x"/>.</param>
    /// <param name="injectQ8">Q8_0 inject projection, <c>S</c> rows of <c>S * H</c> (raw GGUF blocks).</param>
    /// <param name="gains">F32 <c>[seqLen, S]</c> output gains.</param>
    /// <param name="seqLen">Tokens.</param>
    /// <param name="streams">Streams S (= groups = inject rows).</param>
    /// <param name="hidden">Group width H.</param>
    /// <param name="eps">RMS epsilon.</param>
    public void Record(nint cmdBuf, VulkanDevice.Buffer x, VulkanDevice.Buffer gamma, VulkanDevice.Buffer xn,
        VulkanDevice.Buffer injectQ8, VulkanDevice.Buffer gains, int seqLen, int streams, int hidden, float eps)
    {
        if (WritesQ8) throw new InvalidOperationException("This is the Q8_1 twin; use RecordQ8.");
        RecordCore(cmdBuf, x, gamma, xn, injectQ8, gains, null, null, seqLen, streams, hidden, eps);
    }

    /// <summary>
    /// <see cref="Record"/> plus xn as Q8_1 rows: <paramref name="xq"/> (<see cref="QuantizeQ8_1RowsKernel.PackedBytes"/>) and <paramref name="xds"/>
    /// (<see cref="QuantizeQ8_1RowsKernel.ScaleBytes"/>), bit-identical to <see cref="QuantizeQ8_1RowsKernel"/> on xn.
    /// </summary>
    public void RecordQ8(nint cmdBuf, VulkanDevice.Buffer x, VulkanDevice.Buffer gamma, VulkanDevice.Buffer xn,
        VulkanDevice.Buffer injectQ8, VulkanDevice.Buffer gains, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds, int seqLen, int streams, int hidden, float eps)
    {
        if (!WritesQ8) throw new InvalidOperationException("This is the plain kernel; use Record.");
        if (hidden % 256 != 0) throw new ArgumentException($"The Q8_1 twin needs hidden % 256 == 0, got {hidden}.");
        if (xq.Size < QuantizeQ8_1RowsKernel.PackedBytes(seqLen, streams * hidden) || xds.Size < QuantizeQ8_1RowsKernel.ScaleBytes(seqLen, streams * hidden))
            throw new ArgumentException("xq / xds buffer too small.");
        RecordCore(cmdBuf, x, gamma, xn, injectQ8, gains, xq, xds, seqLen, streams, hidden, eps);
    }

    private unsafe void RecordCore(nint cmdBuf, VulkanDevice.Buffer x, VulkanDevice.Buffer gamma, VulkanDevice.Buffer xn,
        VulkanDevice.Buffer injectQ8, VulkanDevice.Buffer gains, VulkanDevice.Buffer? xq, VulkanDevice.Buffer? xds, int seqLen, int streams, int hidden, float eps)
    {
        if (!Accepts(streams, hidden)) throw new ArgumentException($"Unsupported row {streams} x {hidden}.");
        if (seqLen <= 0) return;
        long row = (long)streams * hidden;
        long rowBytes = row / 32 * 34;
        if (x.Size < seqLen * row * 4 || xn.Size < seqLen * row * 4) throw new ArgumentException("x / xn buffer too small.");
        if (gamma.Size < row * 4) throw new ArgumentException("gamma buffer too small.", nameof(gamma));
        if (injectQ8.Size < rowBytes * streams) throw new ArgumentException("inject buffer too small.", nameof(injectQ8));
        if (gains.Size < (long)seqLen * streams * 4) throw new ArgumentException("gains buffer too small.", nameof(gains));

        Span<nint> buffers = stackalloc nint[7] { x.Handle, gamma.Handle, xn.Handle, injectQ8.Handle, gains.Handle, xq?.Handle ?? 0, xds?.Handle ?? 0 };
        nint descriptorSet = _descriptorCache.GetOrCreate(buffers[.._bufferCount]);
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, descriptorSet, 0, 0);
        Span<byte> pc = stackalloc byte[PushConstantBytes];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pc, (uint)seqLen);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pc[4..], (uint)streams);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pc[8..], (uint)hidden);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(pc[12..], eps);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pc[16..], (uint)rowBytes);
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(pc[20..], 1f / streams);
        fixed (byte* p = pc)
            VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, PushConstantBytes, (nint)p);
        VulkanApi.vkCmdDispatch(cmdBuf, (uint)seqLen, 1, 1);
    }

    /// <summary>Synchronous launch (tests).</summary>
    public void Launch(VulkanDevice.Buffer x, VulkanDevice.Buffer gamma, VulkanDevice.Buffer xn, VulkanDevice.Buffer injectQ8,
        VulkanDevice.Buffer gains, int seqLen, int streams, int hidden, float eps)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        Record(ctx.CommandBuffer, x, gamma, xn, injectQ8, gains, seqLen, streams, hidden, eps);
        ctx.SubmitAndWait();
    }

    /// <summary>Synchronous launch of <see cref="RecordQ8"/> (tests).</summary>
    public void LaunchQ8(VulkanDevice.Buffer x, VulkanDevice.Buffer gamma, VulkanDevice.Buffer xn, VulkanDevice.Buffer injectQ8,
        VulkanDevice.Buffer gains, VulkanDevice.Buffer xq, VulkanDevice.Buffer xds, int seqLen, int streams, int hidden, float eps)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        RecordQ8(ctx.CommandBuffer, x, gamma, xn, injectQ8, gains, xq, xds, seqLen, streams, hidden, eps);
        ctx.SubmitAndWait();
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_descriptorPool != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _descriptorPool, 0);
        _pipeline.Dispose();
        _module.Dispose();
    }
}
