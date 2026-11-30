using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Device-side lossless F32 to BF16 narrowing of a GDN gate that DirectStorage loaded into a transient device buffer (#2082). The kernel writes the BF16
/// pairs and ORs the dropped low halves into a flag word; zero means the F32 values were all exactly BF16.
/// </summary>
internal sealed class GdnGateNarrowF32Kernel : IDisposable
{
    private const int WorkgroupSize = 256;
    private const int PushConstantBytes = 3 * sizeof(uint);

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

    /// <summary>Verdict of <see cref="TryNarrowBatch"/> for one gate.</summary>
    internal enum NarrowResult
    {
        /// <summary>Every value was exactly BF16; the narrowed buffer was produced.</summary>
        Narrowed,

        /// <summary>The flag word was set: some value is not exactly BF16; nothing was allocated or kept.</summary>
        Inexact,

        /// <summary>The dispatch would exceed the guaranteed <c>maxComputeWorkGroupCount</c>; nothing ran.</summary>
        Unsupported,
    }

    /// <summary>Guaranteed minimum of <c>maxComputeWorkGroupCount[0]</c> in the Vulkan spec.</summary>
    internal const long MaxGuaranteedGroupCount = 65535;

    /// <summary>True when narrowing <paramref name="count"/> values needs no more workgroups than the spec guarantees (checked before anything is loaded).</summary>
    internal static bool Fits(long count) => count > 0 && (count / 2 + WorkgroupSize - 1) / WorkgroupSize <= MaxGuaranteedGroupCount;

    private readonly object _gate = new();
    private VulkanDevice.Buffer? _flags;                  // host-readable flag words (one per gate), grown on demand, under _gate
    private VulkanDevice.SubmitContext? _ctx;                    // one submit context, reused (under _gate)

    /// <summary>
    /// Narrows a batch of gates (<paramref name="srcs"/>[i] holds <paramref name="counts"/>[i] F32 values). TWO passes in separate submissions, so nothing is
    /// ever allocated for a gate that will not be kept: pass 1 dispatches every gate in verdict-only mode (one command buffer, one flag word per gate, no
    /// destination touched); the host reads the flag words; pass 2 allocates a destination (through <paramref name="allocate"/>, default a new device-local
    /// buffer) ONLY for the exact gates and writes them. <paramref name="results"/> and <paramref name="narrowed"/> follow <see cref="NarrowResult"/>.
    /// Serialised: the descriptor cache, flag buffer and submit context are shared. At most <see cref="KernelSupport.DefaultMaxSetsPerPool"/> gates.
    /// </summary>
    internal unsafe void TryNarrowBatch(IReadOnlyList<VulkanDevice.Buffer> srcs, IReadOnlyList<long> counts, Func<long, VulkanDevice.Buffer>? allocate,
        NarrowResult[] results, VulkanDevice.Buffer?[] narrowed)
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
            long flagBytes = (long)n * sizeof(uint);
            if (_flags is null || _flags.Size < flagBytes)
            {
                _flags?.Dispose();
                _flags = _device.AllocateHostReadback(flagBytes);
            }
            _device.Upload(new byte[flagBytes], _flags);
            var ctx = _ctx ??= _device.CreateSubmitContext();

            // pass 1: verdicts. The dst slot is bound to the flag buffer; with write = 0 the shader never touches it.
            Dispatch(ctx, srcs, counts, null, write: false);
            var raw = new float[n];
            _device.Download(_flags, raw);
            var dst = new VulkanDevice.Buffer?[n];
            bool done = false;
            try
            {
                for (int i = 0; i < n; i++)
                {
                    if (!Fits(counts[i])) { results[i] = NarrowResult.Unsupported; continue; }
                    if (BitConverter.SingleToUInt32Bits(raw[i]) != 0) { results[i] = NarrowResult.Inexact; continue; }
                    results[i] = NarrowResult.Narrowed;
                    long bytes = counts[i] / 2 * sizeof(uint);
                    dst[i] = allocate?.Invoke(bytes) ?? _device.AllocateDeviceLocal(bytes);
                }
                // pass 2: write the exact gates (inexact / unsupported ones are skipped: their dst is null).
                if (Array.Exists(dst, d => d is not null)) Dispatch(ctx, srcs, counts, dst, write: true);
                done = true;
                for (int i = 0; i < n; i++) { narrowed[i] = dst[i]; dst[i] = null; }
            }
            finally
            {
                if (!done) foreach (var d in dst) d?.Dispose();
            }
        }
    }

    private unsafe void Dispatch(VulkanDevice.SubmitContext ctx, IReadOnlyList<VulkanDevice.Buffer> srcs, IReadOnlyList<long> counts,
        VulkanDevice.Buffer?[]? dst, bool write)
    {
        int n = srcs.Count;
        _descriptorCache.Reset();   // fresh buffer tuples each pass
        ctx.Begin();
        nint cmdBuf = ctx.CommandBuffer;
        VulkanApi.vkCmdBindPipeline(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
        nint* bufs = stackalloc nint[3];
        uint* push = stackalloc uint[3];
        for (int i = 0; i < n; i++)
        {
            if (!Fits(counts[i])) continue;
            if (write && dst![i] is null) continue;
            bufs[0] = srcs[i].Handle;
            bufs[1] = write ? dst![i]!.Handle : _flags!.Handle;
            bufs[2] = _flags!.Handle;
            nint set = _descriptorCache.GetOrCreate(new Span<nint>(bufs, 3));
            VulkanApi.vkCmdBindDescriptorSets(cmdBuf, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);
            long words = counts[i] / 2;
            push[0] = checked((uint)words); push[1] = (uint)i; push[2] = write ? 1u : 0u;
            VulkanApi.vkCmdPushConstants(cmdBuf, _pipeline.Layout, VkShaderStageFlags.Compute, 0, 3 * sizeof(uint), (nint)push);
            VulkanApi.vkCmdDispatch(cmdBuf, (uint)((words + WorkgroupSize - 1) / WorkgroupSize), 1, 1);
        }
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        ctx.SubmitAndWait();
    }

    /// <summary>Convenience for tests: one gate; the narrowed buffer, or null when the values are not exactly BF16 (or the dispatch is unsupported).</summary>
    internal VulkanDevice.Buffer? TryNarrow(VulkanDevice.Buffer src, long count)
    {
        var results = new NarrowResult[1];
        var narrowed = new VulkanDevice.Buffer?[1];
        TryNarrowBatch([src], [count], null, results, narrowed);
        return narrowed[0];
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _flags?.Dispose();
        _ctx?.Dispose();
        if (_descriptorPool != 0)
            VulkanApi.vkDestroyDescriptorPool(_device.Handle, _descriptorPool, 0);
        _pipeline.Dispose();
        _module.Dispose();
    }
}
