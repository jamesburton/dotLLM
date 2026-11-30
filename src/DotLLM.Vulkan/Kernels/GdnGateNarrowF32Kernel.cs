using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Device-side lossless F32 to BF16 narrowing of a GDN gate that DirectStorage loaded into a transient device buffer (#2082). The kernel writes the BF16
/// pairs and ORs the dropped low halves into a flag word; zero means the F32 values were all exactly BF16.
/// </summary>
internal sealed class GdnGateNarrowF32Kernel : IDisposable
{
    private const int WorkgroupSize = 256;
    private const int PushConstantBytes = 2 * sizeof(uint);

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<VulkanDevice, GdnGateNarrowF32Kernel> s_byDevice = new();
    private static readonly object s_lock = new();

    private readonly VulkanDevice _device;
    private readonly VulkanModule _module;
    private readonly ComputePipeline _pipeline;
    private readonly nint _descriptorPool;
    private readonly DescriptorSetCache _descriptorCache;
    private bool _disposed;

    private GdnGateNarrowF32Kernel(VulkanDevice device, VulkanModule module, ComputePipeline pipeline, nint pool)
    {
        _device = device;
        _module = module;
        _pipeline = pipeline;
        _descriptorPool = pool;
        _descriptorCache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 3);
    }

    /// <summary>The kernel of <paramref name="device"/> (created on first use from the resolved SPIR-V directory); null when the SPIR-V is absent.</summary>
    internal static GdnGateNarrowF32Kernel? For(VulkanDevice device)
    {
        lock (s_lock)
        {
            if (s_byDevice.TryGetValue(device, out var k)) return k;
            string path = Path.Combine(VulkanModelLoader.ResolveSpvDir(), "gdn_gate_narrow_f32_bf16.spv");
            if (!File.Exists(path)) return null;
            var created = Create(device, path);
            s_byDevice.Add(device, created);
            return created;
        }
    }

    /// <summary>Disposes the device's kernel (called from the device's own disposal, before its handle goes away).</summary>
    internal static void Forget(VulkanDevice device)
    {
        lock (s_lock)
        {
            if (!s_byDevice.TryGetValue(device, out var k)) return;
            s_byDevice.Remove(device);
            k.Dispose();
        }
    }

    internal static GdnGateNarrowF32Kernel Create(VulkanDevice device, string spvPath)
    {
        VulkanModule module = VulkanModule.LoadFromFile(device, spvPath);
        ComputePipeline pipeline;
        try
        {
            Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[3];
            bindings[0] = new VkDescriptorBinding(0);
            bindings[1] = new VkDescriptorBinding(1);
            bindings[2] = new VkDescriptorBinding(2);
            pipeline = module.CreateComputePipeline(entryPoint: "main", bindings: bindings, pushConstantBytes: PushConstantBytes);
        }
        catch
        {
            module.Dispose();
            throw;
        }
        nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3);
        return new GdnGateNarrowF32Kernel(device, module, pipeline, pool);
    }

    /// <summary>Verdict of <see cref="TryNarrow(VulkanDevice.Buffer, long, Func{long, VulkanDevice.Buffer}?, Action{VulkanDevice.Buffer}?, out VulkanDevice.Buffer?)"/>.</summary>
    internal enum NarrowResult
    {
        /// <summary>Every value was exactly BF16; the narrowed buffer was produced.</summary>
        Narrowed,

        /// <summary>The flag word was set: some value is not exactly BF16; nothing is kept.</summary>
        Inexact,

        /// <summary>The dispatch would exceed the guaranteed <c>maxComputeWorkGroupCount</c>; nothing ran.</summary>
        Unsupported,
    }

    /// <summary>Guaranteed minimum of <c>maxComputeWorkGroupCount[0]</c> in the Vulkan spec.</summary>
    internal const long MaxGuaranteedGroupCount = 65535;

    private readonly object _gate = new();
    private VulkanDevice.Buffer? _flag;                  // one 4 B host-readable flag word, reused (under _gate)
    private VulkanDevice.SubmitContext? _ctx;                           // one submit context, reused (under _gate)

    /// <summary>
    /// Narrows <paramref name="count"/> (even) F32 values of <paramref name="src"/> into a BF16 buffer. <paramref name="src"/> is untouched. The
    /// destination is taken from <paramref name="allocate"/> (default: a new device-local buffer) and handed to <paramref name="release"/> (default:
    /// disposed) when the verdict is not <see cref="NarrowResult.Narrowed"/>. Serialised: the descriptor cache and flag buffer are shared.
    /// </summary>
    internal unsafe NarrowResult TryNarrow(VulkanDevice.Buffer src, long count, Func<long, VulkanDevice.Buffer>? allocate,
        Action<VulkanDevice.Buffer>? release, out VulkanDevice.Buffer? narrowed)
    {
        narrowed = null;
        if (count <= 0 || (count & 1) != 0) throw new ArgumentOutOfRangeException(nameof(count));
        if (src.Size < count * sizeof(float)) throw new ArgumentException("src buffer too small.", nameof(src));
        long words = count / 2;
        long groups = (words + WorkgroupSize - 1) / WorkgroupSize;
        if (groups > MaxGuaranteedGroupCount) return NarrowResult.Unsupported;

        lock (_gate)
        {
            var dst = allocate?.Invoke(words * sizeof(uint)) ?? _device.AllocateDeviceLocal(words * sizeof(uint));
            bool keep = false;
            try
            {
                var flag = _flag ??= _device.AllocateHostReadback(sizeof(uint));
                _device.Upload(new byte[sizeof(uint)], flag);
                _descriptorCache.Reset();   // the three buffers are fresh handles; never reuse a set keyed on a recycled one
                var ctx = _ctx ??= _device.CreateSubmitContext();
                ctx.Begin();
                nint cmdBuf = ctx.CommandBuffer;
                Span<nint> buffers = stackalloc nint[3] { src.Handle, dst.Handle, flag.Handle };
                nint set = _descriptorCache.GetOrCreate(buffers);
                VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
                VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);
                uint* push = stackalloc uint[2] { checked((uint)words), 0u };
                VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, 2 * sizeof(uint), (nint)push);
                VulkanApi.vkCmdDispatch(cmdBuf, (uint)groups, 1, 1);
                KernelSupport.ComputeToHostBarrier(cmdBuf);
                ctx.SubmitAndWait();

                var raw = new float[1];
                _device.Download(flag, raw);
                keep = BitConverter.SingleToUInt32Bits(raw[0]) == 0;
                if (keep) narrowed = dst;
                return keep ? NarrowResult.Narrowed : NarrowResult.Inexact;
            }
            finally
            {
                if (!keep)
                {
                    if (release is not null) release(dst); else dst.Dispose();
                }
            }
        }
    }

    private VulkanDevice.Buffer? _flags;        // host-readable flag words of a batch (grown on demand, under _gate)

    /// <summary>
    /// Narrows a batch of gates (<paramref name="srcs"/>[i] holds <paramref name="counts"/>[i] F32 values) in ONE command buffer with one flag word per gate
    /// and a single submit. <paramref name="results"/>[i] / <paramref name="narrowed"/>[i] follow <see cref="NarrowResult"/>; destinations of gates that are
    /// not narrowed are released in reverse order (so slab room is handed back). At most <see cref="KernelSupport.DefaultMaxSetsPerPool"/> gates.
    /// </summary>
    internal unsafe void TryNarrowBatch(IReadOnlyList<VulkanDevice.Buffer> srcs, IReadOnlyList<long> counts, Func<long, VulkanDevice.Buffer>? allocate,
        Action<VulkanDevice.Buffer>? release, NarrowResult[] results, VulkanDevice.Buffer?[] narrowed)
    {
        int n = srcs.Count;
        if (n == 0) return;
        if (n > KernelSupport.DefaultMaxSetsPerPool) throw new ArgumentOutOfRangeException(nameof(srcs), "batch exceeds the descriptor pool");
        for (int i = 0; i < n; i++)
        {
            results[i] = NarrowResult.Unsupported;
            narrowed[i] = null;
            long c = counts[i];
            if (c <= 0 || (c & 1) != 0 || srcs[i].Size < c * sizeof(float)) throw new ArgumentException("bad gate " + i);
        }
        lock (_gate)
        {
            var dst = new VulkanDevice.Buffer?[n];
            bool done = false;
            try
            {
                for (int i = 0; i < n; i++)
                {
                    long words = counts[i] / 2;
                    if ((words + WorkgroupSize - 1) / WorkgroupSize > MaxGuaranteedGroupCount) continue;
                    dst[i] = allocate?.Invoke(words * sizeof(uint)) ?? _device.AllocateDeviceLocal(words * sizeof(uint));
                }
                long flagBytes = (long)n * sizeof(uint);
                if (_flags is null || _flags.Size < flagBytes)
                {
                    _flags?.Dispose();
                    _flags = _device.AllocateHostReadback(flagBytes);
                }
                _device.Upload(new byte[flagBytes], _flags);
                _descriptorCache.Reset();
                var ctx = _ctx ??= _device.CreateSubmitContext();
                ctx.Begin();
                nint cmdBuf = ctx.CommandBuffer;
                VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
                nint* bufs = stackalloc nint[3];
                uint* push = stackalloc uint[2];
                for (int i = 0; i < n; i++)
                {
                    if (dst[i] is null) continue;
                    bufs[0] = srcs[i].Handle; bufs[1] = dst[i]!.Handle; bufs[2] = _flags.Handle;
                    Span<nint> buffers = new Span<nint>(bufs, 3);
                    nint set = _descriptorCache.GetOrCreate(buffers);
                    VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);
                    long words = counts[i] / 2;
                    push[0] = checked((uint)words); push[1] = (uint)i;
                    VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, 2 * sizeof(uint), (nint)push);
                    VulkanApi.vkCmdDispatch(cmdBuf, (uint)((words + WorkgroupSize - 1) / WorkgroupSize), 1, 1);
                }
                KernelSupport.ComputeToHostBarrier(cmdBuf);
                ctx.SubmitAndWait();
                var raw = new float[n];
                _device.Download(_flags, raw);
                for (int i = 0; i < n; i++)
                {
                    if (dst[i] is null) { results[i] = NarrowResult.Unsupported; continue; }
                    if (BitConverter.SingleToUInt32Bits(raw[i]) == 0) { results[i] = NarrowResult.Narrowed; narrowed[i] = dst[i]; dst[i] = null; }
                    else results[i] = NarrowResult.Inexact;
                }
                done = true;
            }
            finally
            {
                // anything still owned here (inexact, unsupported, or an exception) goes back, last carved first, so slab room is rewound
                for (int i = n - 1; i >= 0; i--)
                {
                    if (dst[i] is null) continue;
                    if (release is not null) release(dst[i]!); else dst[i]!.Dispose();
                    dst[i] = null;
                }
                if (!done) for (int i = 0; i < n; i++) narrowed[i] = null;
            }
        }
    }

    /// <summary>Convenience for tests: the narrowed buffer, or null when the values are not exactly BF16 (or the dispatch is unsupported).</summary>
    internal VulkanDevice.Buffer? TryNarrow(VulkanDevice.Buffer src, long count)
    {
        TryNarrow(src, count, null, null, out var narrowed);
        return narrowed;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _flag?.Dispose();
        _flags?.Dispose();
        _ctx?.Dispose();
        if (_descriptorPool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _descriptorPool, 0);
        _pipeline.Dispose();
        _module.Dispose();
    }
}
