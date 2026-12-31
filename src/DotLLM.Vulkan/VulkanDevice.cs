using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan;

/// <summary>
/// Represents a Vulkan logical device bound to a single physical GPU plus a
/// compute queue and command pool. Owns the instance, device, and allocator
/// state; disposal tears everything down in reverse order.
/// </summary>
/// <remarks>
/// Scaffold semantics — proof-of-pipeline only:
/// <list type="bullet">
///   <item>No fence-based pipelining. Submits are synchronous (<c>vkQueueWaitIdle</c>).</item>
///   <item>No staging buffers. Device memory is allocated <c>HostVisible|HostCoherent</c>
///     so uploads/downloads hit the same VRAM region — fine for small tests, not for
///     large model weights. A proper arena + staging ring lands with the first real kernel.</item>
///   <item>Single queue. Multi-queue (transfer/compute separation) is deferred.</item>
/// </list>
/// </remarks>
public sealed class VulkanDevice : IDisposable
{
    /// <summary>
    /// Process-wide reader/writer gate for #369: xUnit runs test collections
    /// in parallel by default, and multiple collections calling
    /// <see cref="Create()"/> concurrently could drive the Vulkan loader/ICD
    /// into <c>vkCreateDevice</c> while another thread was mid-allocation,
    /// which crashed the testhost natively (0xC0000005) instead of returning
    /// a <c>VkResult</c> error.
    /// </summary>
    /// <remarks>
    /// A single mutex around instance/device create-destroy alone is NOT
    /// sufficient — proven empirically, not assumed. With only that
    /// narrower gate in place, a repro run still crashed:
    /// <c>vkCreateDevice</c> (via <see cref="CreateCore"/>) faulted on one
    /// thread while a second thread's <see cref="AllocateInternal"/> was
    /// mid-retry-loop on a transient <c>vkAllocateMemory</c>
    /// <c>VK_ERROR_OUT_OF_DEVICE_MEMORY</c> (the same retry warnings called
    /// out in the issue). So the hazard is create-vs-allocate, not just
    /// create-vs-create / create-vs-destroy.
    /// <para/>
    /// Modeled as a <see cref="ReaderWriterLockSlim"/> rather than a single
    /// exclusive lock so allocation throughput is preserved: allocations
    /// have raced each other across many test collections for this
    /// project's whole history without crashing, so they only take a
    /// shared <b>read</b> lock (many allocations can proceed concurrently).
    /// Only instance/device
    /// create-and-destroy (<c>vkCreateInstance</c>, <c>vkCreateDevice</c>,
    /// <c>vkDestroyDevice</c>, <c>vkDestroyInstance</c>) take the exclusive
    /// <b>write</b> lock — that pauses all in-flight allocations and waits
    /// for them to finish first, guaranteeing a create/destroy never
    /// overlaps a <c>vkAllocateMemory</c>/<c>vkFreeMemory</c>/
    /// <c>vkAllocateDescriptorSets</c> call anywhere in the process.
    /// Destruction takes the write lock too: a destroy racing a create (or
    /// an allocation) on another thread is the same class of loader-level
    /// race.
    /// <para/>
    /// The read lock is held across the whole retry-with-backoff loop in
    /// <see cref="AllocateInternal"/>, <c>Thread.Sleep</c> included —
    /// releasing between retries would let a pending create slip into
    /// exactly the memory-pressure window the retries are signaling, which
    /// is the scenario that crashed. The accepted cost: a retry storm plus
    /// a pending writer briefly convoys new allocations behind it (RWLS
    /// favors waiting writers), bounded by the existing retry/backoff
    /// schedule. Correctness over throughput, and only under contention
    /// that was already crashing the process.
    /// <para/>
    /// Both locks are scoped tightly to the actual vk* calls, never held
    /// while a device is in ordinary use (kernel dispatch, queue submit,
    /// map/unmap) — so normal test/production execution pays only
    /// uncontended read/write-lock overhead (tens of ns), not serialization
    /// of test bodies. In production, a process creates at most a handful
    /// of devices and rarely does so concurrently with heavy allocation, so
    /// the added contention is negligible.
    /// <para/>
    /// <c>internal</c> (not <c>private</c>) because <see cref="Interop.HostVisibleBuffer"/>'s
    /// own <c>vkAllocateMemory</c>/<c>vkFreeMemory</c> import path is the
    /// same class of hazard and shares this gate — see its Dispose/Create.
    /// </remarks>
    internal static readonly ReaderWriterLockSlim s_lifecycleLock = new(LockRecursionPolicy.NoRecursion);

    private nint _instance;
    private nint _physicalDevice;
    private nint _device;
    private nint _queue;

    /// <summary>
    /// External synchronisation of the device's single <c>VkQueue</c> (Vulkan: <c>vkQueueSubmit</c> needs host-side sync on the queue). Several threads can reach one
    /// device at once (a request thread's text forward, an image encode on a worker thread, the scheduler, load-time uploads); every submit takes this lock, held only for the
    /// submit call itself, never across the fence wait (issue #2068).
    /// </summary>
    private readonly object _queueLock = new();
    private int _inSubmit;

    /// <summary>Test seam (#2068): the largest number of threads ever inside <c>vkQueueSubmit</c> of this device at once. Must stay 1.</summary>
    internal int MaxConcurrentQueueSubmits { get; private set; }

    /// <summary>Test seam (#2068): runs inside the queue-submit critical section (a test widens the window to make an unsynchronised submit observable).</summary>
    internal Action? QueueSubmitWindowHook { get; set; }

    /// <summary>The only place the device queue is submitted to: serialised by <see cref="_queueLock"/> (the lock covers the submit call, never the fence wait).</summary>
    private void QueueSubmit(in VkSubmitInfo submit, nint fence, string site)
    {
        lock (_queueLock)
        {
            int n = Interlocked.Increment(ref _inSubmit);
            if (n > MaxConcurrentQueueSubmits) MaxConcurrentQueueSubmits = n;
            try
            {
                QueueSubmitWindowHook?.Invoke();
                Interop.ProfileCounters.Submits++;   // under the queue lock: one writer at a time (it was a racy ++ at each of the six call sites)
                VulkanApi.vkQueueSubmit(_queue, 1, submit, fence).ThrowOnError(site);
            }
            finally { Interlocked.Decrement(ref _inSubmit); }
        }
    }

    /// <summary>Command pools owned by the buffers handed out by <see cref="AllocateTransferCommandBuffer"/> (one private pool each, see <see cref="CreatePrivateCommandPool"/>).</summary>
    private readonly System.Collections.Concurrent.ConcurrentDictionary<nint, nint> _transferPools = new();

    /// <summary>
    /// Every live private pool (<see cref="CreatePrivateCommandPool"/>). Destroying the shared <see cref="_commandPool"/> used to free every command buffer implicitly; private pools
    /// must be destroyed one by one, so the ones whose owner was never disposed (a leaked <see cref="SubmitContext"/> or staging buffer) are drained by <see cref="Dispose"/> before
    /// <c>vkDestroyDevice</c>. An owner disposed after the device finds its pool gone and does not destroy it twice.
    /// </summary>
    private readonly System.Collections.Concurrent.ConcurrentDictionary<nint, byte> _privatePools = new();

    /// <summary>
    /// Descriptor pools a full <see cref="Kernels.DescriptorSetCache"/> chained beyond its kernel's own (#2143). A cache never frees a pool mid-recording, so these
    /// live as long as the device (reset, not destroyed, by the cache's Reset) and are destroyed here before <c>vkDestroyDevice</c>.
    /// </summary>
    private readonly System.Collections.Concurrent.ConcurrentDictionary<nint, byte> _overflowDescriptorPools = new();

    /// <summary>Creates a device-owned descriptor pool with the default set count for <paramref name="buffersPerSet"/> storage buffers per set (#2143).</summary>
    internal nint CreateOverflowDescriptorPool(uint buffersPerSet)
    {
        nint pool = Kernels.KernelSupport.CreateDescriptorPool(this, buffersPerSet);
        _overflowDescriptorPools[pool] = 0;
        return pool;
    }
    private nint _commandPool;
    private bool _disposed;

    /// <summary>Device name (e.g. "AMD Radeon RX 7900 XT", "NVIDIA GeForce RTX 4090").</summary>
    public string DeviceName { get; }

    /// <summary>PCI vendor ID (0x10DE = NVIDIA, 0x1002 = AMD, 0x8086 = Intel).</summary>
    public uint VendorId { get; }

    /// <summary>Vulkan device type (discrete, integrated, virtual, CPU).</summary>
    public int DeviceType { get; }

    /// <summary>Queue family index selected for compute.</summary>
    public uint QueueFamilyIndex { get; }

    /// <summary>
    /// Hardware subgroup width reported by the driver — e.g. 32 on NVIDIA /
    /// Intel, 64 on AMD GCN / RDNA3.5 iGPU. Zero when the probe could not
    /// run (Vulkan 1.0 driver, loader missing <c>vkGetPhysicalDeviceProperties2</c>).
    /// Exposed so kernel code can size cross-subgroup scratch without guessing.
    /// </summary>
    public uint SubgroupSize { get; }

    /// <summary>
    /// True when the physical device advertises
    /// <c>VK_SUBGROUP_FEATURE_ARITHMETIC_BIT</c> AND the compute stage is in
    /// <c>supportedStages</c>. Kernels use this to pick the
    /// <c>subgroupAdd</c> / <c>subgroupMax</c> fast path over shared-memory
    /// tree reductions. Falls back to <c>false</c> on any device that does not
    /// report Vulkan 1.1 core subgroup properties.
    /// </summary>
    public bool HasSubgroupArithmetic { get; }

    /// <summary>
    /// True when the physical device advertises <c>VK_KHR_cooperative_matrix</c>,
    /// the <c>cooperativeMatrix</c> feature bit is set, and the driver reports
    /// at least one F16×F16→F32 (or Sint8×Sint8→Sint32) tile shape ≥ 16×16×16 at
    /// subgroup scope. This is the prerequisite for the coopmat GEMM path
    /// (<c>MatMulQ8_0GemmCoopmatKernel</c>); scalar GEMM remains the safe
    /// fallback when <c>false</c>.
    /// </summary>
    public bool HasCooperativeMatrix { get; }

    /// <summary>
    /// All cooperative-matrix tile shapes reported by the driver, in the
    /// order returned by <c>vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR</c>.
    /// Empty when <see cref="HasCooperativeMatrix"/> is <c>false</c>. Kernels
    /// typically pick a 16×16×16 F16/F16/F32 entry at shader-compile time.
    /// </summary>
    public IReadOnlyList<CooperativeMatrixShape> SupportedCooperativeMatrixProperties { get; }

    /// <summary>
    /// True when the physical device advertises <c>VK_EXT_external_memory_host</c>
    /// AND the device-create call successfully enabled the extension. When set,
    /// callers may import a page-aligned host pointer (e.g. the mmap'd GGUF
    /// tensor data section) directly into a <c>VkDeviceMemory</c> via
    /// <c>HostVisibleBuffer.TryCreate</c>, eliminating the host→device staging
    /// copy on unified-memory APUs (Strix Halo, Intel iGPU, MoltenVK).
    /// </summary>
    public bool HasExternalMemoryHost { get; }

    /// <summary>
    /// Minimum alignment (in bytes) a host pointer must satisfy to be
    /// importable via <c>VK_EXT_external_memory_host</c>. Driver-reported
    /// (typically 4096 on x86-64 — page size). Zero when
    /// <see cref="HasExternalMemoryHost"/> is <c>false</c>. Callers can round
    /// the candidate pointer down to a multiple of this value and use the
    /// resulting offset as the <c>VkBuffer</c> view offset.
    /// </summary>
    public ulong MinImportedHostPointerAlignment { get; }

    /// <summary>
    /// True when the physical device advertises <c>VK_KHR_shader_integer_dot_product</c>
    /// (or Vulkan 1.3 core), the <c>shaderIntegerDotProduct</c> feature bit is
    /// set, AND the device-create call enabled it. Prerequisite for the dp4a
    /// MMVQ decode path (<c>MatMulQ8_0MmvqKernel</c>, which uses
    /// <c>dotPacked4x8AccSatEXT</c> / SPIR-V <c>DotProductInput4x8BitPackedKHR</c>).
    /// gfx1151 (Strix Halo, RDNA 3.5) reports this true. When <c>false</c> the
    /// router falls back to the F32-in Q8_0 GEMV.
    /// </summary>
    public bool HasIntegerDotProduct { get; }

    /// <summary>
    /// The 16-bit / 8-bit storage and float16 / int8 arithmetic features this device supports, all of which were ENABLED at device
    /// creation (issue #374). Shaders that declare <c>StorageBuffer16BitAccess</c>, <c>Float16</c>, <c>Int8</c> or
    /// <c>StorageBuffer8BitAccess</c> are only valid on a device whose matching flag is set here.
    /// </summary>
    public VulkanNumericFeatures NumericFeatures { get; private set; }

    /// <summary>
    /// True when the physical device advertises <c>VK_EXT_subgroup_size_control</c>
    /// (or Vulkan 1.3 core), reports a valid <c>minSubgroupSize</c>..<c>maxSubgroupSize</c>
    /// range with the compute stage in <c>requiredSubgroupSizeStages</c>, AND the
    /// device-create call enabled the <c>subgroupSizeControl</c> +
    /// <c>computeFullSubgroups</c> features. Prerequisite for pinning a single
    /// compute pipeline to a specific wave width via
    /// <c>VkPipelineShaderStageRequiredSubgroupSizeCreateInfo</c>. On RDNA3.5
    /// (gfx1151) this lets the K-quant decode GEMV run wave32 while the driver's
    /// global compute default stays wave64 — see <see cref="SupportsRequiredSubgroupSize"/>.
    /// </summary>
    /// <remarks>
    /// Support is keyed off the <c>VkPhysicalDeviceSubgroupSizeControlProperties</c>
    /// query (min/max + requiredSubgroupSizeStages), not the
    /// <c>VkPhysicalDeviceSubgroupSizeControlFeatures</c> bits: when the feature
    /// was promoted to Vulkan 1.3 core, some loader/driver combinations only
    /// populate the promoted feature struct for an instance created at
    /// apiVersion ≥ 1.3 (this backend's instance requests 1.2), whereas the
    /// EXT-keyed properties struct is populated reliably. The features are still
    /// enabled at device-create time; <c>vkCreateDevice</c> would fail if the
    /// driver could not honour them.
    /// </remarks>
    public bool HasSubgroupSizeControl { get; }

    /// <summary>
    /// Minimum subgroup width the device will accept as a required size
    /// (<c>minSubgroupSize</c> from <c>VkPhysicalDeviceSubgroupSizeControlProperties</c>).
    /// Zero when <see cref="HasSubgroupSizeControl"/> is <c>false</c>. gfx1151
    /// reports 32.
    /// </summary>
    public uint MinSubgroupSize { get; }

    /// <summary>
    /// Maximum subgroup width the device will accept as a required size
    /// (<c>maxSubgroupSize</c>). Zero when <see cref="HasSubgroupSizeControl"/>
    /// is <c>false</c>. gfx1151 reports 64.
    /// </summary>
    public uint MaxSubgroupSize { get; }

    // VkShaderStageFlags bitmask of stages that accept a required subgroup size
    // (requiredSubgroupSizeStages). Checked by SupportsRequiredSubgroupSize.
    private readonly uint _requiredSubgroupSizeStages;

    /// <summary>
    /// Returns <c>true</c> when the device can pin a pipeline of the given
    /// <paramref name="stage"/> to the exact wave width <paramref name="size"/>:
    /// the <c>subgroupSizeControl</c> feature is enabled, <paramref name="size"/>
    /// lies within <see cref="MinSubgroupSize"/>..<see cref="MaxSubgroupSize"/>,
    /// and <paramref name="stage"/> is in the driver's
    /// <c>requiredSubgroupSizeStages</c>. Pass <c>VkShaderStageFlags.Compute</c>
    /// (0x20) for the MMVQ decode kernels. Falls back to <c>false</c> (callers
    /// then use the unset/default subgroup size) on any device lacking the feature.
    /// </summary>
    public bool SupportsRequiredSubgroupSize(uint size, uint stage)
    {
        if (!HasSubgroupSizeControl) return false;
        if (size < MinSubgroupSize || size > MaxSubgroupSize) return false;
        return (_requiredSubgroupSizeStages & stage) != 0;
    }

    /// <summary>
    /// True when the physical device advertises both <c>VK_KHR_external_semaphore</c>
    /// and <c>VK_KHR_external_semaphore_win32</c> AND the device-create call enabled
    /// them. This is the prerequisite for exporting a <c>VkSemaphore</c> as a Win32
    /// HANDLE for cross-API synchronisation with CUDA (the M3 async handoff:
    /// <see cref="CreateExportableSemaphore"/> + <see cref="GetSemaphoreWin32Handle"/>).
    /// Falls back to <c>false</c> on non-Windows or on drivers that don't expose
    /// the extension; callers must keep the fence-serialized path available.
    /// </summary>
    public bool HasExternalSemaphoreWin32 { get; }

    /// <summary>
    /// True when <c>VK_KHR_external_memory_win32</c> was enabled at device creation, so a shared D3D12 heap can be imported as
    /// device memory (#1304, <see cref="DotLLM.Vulkan.DirectStorage.DirectWeightStore"/>).
    /// </summary>
    internal bool HasExternalMemoryWin32 { get; private set; }

    /// <summary>
    /// True when the physical device advertises <c>VK_AMD_shader_info</c> AND
    /// the device-create call enabled it. Prerequisite for
    /// <see cref="GetShaderStatisticsAmd"/>, which queries the driver's actual
    /// post-compile VGPR/SGPR/LDS allocation for a compiled pipeline — a
    /// vendor-specific (AMD proprietary driver only) diagnostic extension, not
    /// part of any codepath's correctness or performance.
    /// </summary>
    public bool HasShaderInfoAmd { get; }

    /// <summary>
    /// True when the physical device advertises
    /// <c>VK_KHR_pipeline_executable_properties</c> AND the device-create call
    /// enabled its <c>pipelineExecutableInfo</c> feature. Prerequisite for
    /// <see cref="GetPipelineSubgroupSizes"/>, which reports the wave width the
    /// driver actually compiled a pipeline stage for — a diagnostic-only query
    /// (issue #241); no codepath's correctness or performance depends on it.
    /// </summary>
    public bool HasPipelineExecutableProperties { get; }

    /// <summary>
    /// <c>timestampValidBits</c> of the compute queue family (64 = every bit of a timestamp is valid; 0 = the family cannot timestamp).
    /// Read lazily for the split trace (#2239), which needs full-width stamps.
    /// </summary>
    internal uint QueueTimestampValidBits
    {
        get
        {
            uint count = 0;
            VulkanApi.vkGetPhysicalDeviceQueueFamilyProperties(_physicalDevice, ref count, null);
            if (QueueFamilyIndex >= count) return 0;
            var families = new VkQueueFamilyProperties[count];
            VulkanApi.vkGetPhysicalDeviceQueueFamilyProperties(_physicalDevice, ref count, families);
            return families[QueueFamilyIndex].timestampValidBits;
        }
    }

    internal nint Handle => _device;
    internal nint Queue => _queue;
    internal nint CommandPool => _commandPool;
    internal nint PhysicalDevice => _physicalDevice;
    internal nint Instance => _instance;

    /// <summary>
    /// Nanoseconds per timestamp tick (<c>VkPhysicalDeviceLimits.timestampPeriod</c>).
    /// Read lazily for the env-gated decode profiler (issue #143). Returns 0 when
    /// the reported value is implausible (&lt;=0 or &gt;10µs) — callers should then
    /// skip GPU timestamping.
    /// </summary>
    internal unsafe float TimestampPeriodNs
    {
        get
        {
            VulkanApi.vkGetPhysicalDeviceProperties(_physicalDevice, out var props);
            // The C# struct's byte tail starts at offset 292 (after the UUID),
            // but VkPhysicalDeviceLimits is 8-byte aligned in the C layout, so
            // it begins at 296 = tail+4. timestampPeriod is the float at limits
            // offset 424 (right after timestampComputeAndGraphics) → tail+428.
            float p = *(float*)(props.tail + 428);
            return p >= 0.01f && p < 10_000f ? p : 0f;
        }
    }

    /// <summary><c>VkPhysicalDeviceLimits.maxComputeSharedMemorySize</c> in bytes (limits offset 216, so <c>tail + 220</c>).</summary>
    internal unsafe uint MaxComputeSharedMemorySize
    {
        get
        {
            VulkanApi.vkGetPhysicalDeviceProperties(_physicalDevice, out var props);
            return *(uint*)(props.tail + 220);
        }
    }

    /// <summary>
    /// <c>VkPhysicalDeviceLimits.maxComputeWorkGroupCount[0]</c> (spec minimum 65535): the largest X dimension of one <c>vkCmdDispatch</c> (#2239 V4).
    /// Limits offset 220 (after maxComputeSharedMemorySize at 216) → <c>tail + 224</c>. Returns 65535 when the limit reads as zero.
    /// </summary>
    internal unsafe uint MaxComputeWorkGroupCountX
    {
        get
        {
            VulkanApi.vkGetPhysicalDeviceProperties(_physicalDevice, out var props);
            uint v = *(uint*)(props.tail + 224);
            return v == 0 ? 65535u : v;
        }
    }

    private int _clusteredOps = -1;
    private int _shuffleOps = -1;

    /// <summary>
    /// Whether compute shaders may use the CLUSTERED subgroup operations (<c>VkPhysicalDeviceSubgroupProperties.supportedOperations</c> has
    /// <c>VK_SUBGROUP_FEATURE_CLUSTERED_BIT</c> and <c>supportedStages</c> has compute). The coalesced SwiGLU-Q8_1 kernel needs it (#2239 V4).
    /// </summary>
    internal bool HasClusteredSubgroupOps => QuerySubgroupOps(ref _clusteredOps, VkSubgroupFeatureFlags.Clustered);

    /// <summary>
    /// Whether compute shaders may use the SHUFFLE subgroup operations (<c>subgroupShuffleXor</c>: <c>VK_SUBGROUP_FEATURE_SHUFFLE_BIT</c> in
    /// <c>supportedOperations</c> and compute in <c>supportedStages</c>). The subgroup-reduce GDN scan needs it (#2239 P5).
    /// </summary>
    internal bool HasShuffleSubgroupOps => QuerySubgroupOps(ref _shuffleOps, VkSubgroupFeatureFlags.Shuffle);

    private unsafe bool QuerySubgroupOps(ref int cache, VkSubgroupFeatureFlags required)
    {
        if (cache >= 0) return cache == 1;
        bool ok = false;
        try
        {
            VkPhysicalDeviceSubgroupProperties sub = default;
            sub.sType = VkStructureType.PhysicalDeviceSubgroupProperties;
            VkPhysicalDeviceProperties2 props2 = default;
            props2.sType = VkStructureType.PhysicalDeviceProperties2;
            props2.pNext = (nint)(&sub);
            VulkanApi.vkGetPhysicalDeviceProperties2(_physicalDevice, ref props2);
            ok = (sub.supportedStages & VkShaderStageFlags.Compute) != 0
                 && ((VkSubgroupFeatureFlags)sub.supportedOperations & required) != 0;
        }
        catch { ok = false; }
        cache = ok ? 1 : 0;
        return ok;
    }

    /// <summary>
    /// <c>VkPhysicalDeviceLimits.maxStorageBufferRange</c> — the largest byte range a
    /// single <c>VkDescriptorBufferInfo</c> may expose to a shader. This is the hard
    /// ceiling that keeps every GLSL byte-offset computation in
    /// <c>native/vulkan/shaders/*.comp</c> sound: those offsets are 32-bit
    /// <c>uint</c> (GLSL has no 64-bit integers without
    /// <c>GL_EXT_shader_explicit_arithmetic_types_int64</c>, which our kernels do not
    /// enable), so an offset can only overflow if a buffer larger than 4 GiB−1 is bound
    /// whole. Vulkan's own floor for this limit is 2²⁷ (128 MiB); every desktop driver
    /// we target reports <c>0xFFFFFFFF</c>. Read lazily — this is not a hot path.
    /// </summary>
    /// <remarks>
    /// Byte offset: <c>VkPhysicalDeviceLimits</c> begins at <c>tail + 4</c> (see
    /// <see cref="TimestampPeriodNs"/>); <c>maxStorageBufferRange</c> is the 8th
    /// <c>uint32_t</c> field (after maxImageDimension1D/2D/3D/Cube,
    /// maxImageArrayLayers, maxTexelBufferElements, maxUniformBufferRange), i.e.
    /// limits offset 28 → <c>tail + 32</c>.
    /// </remarks>
    internal unsafe ulong MaxStorageBufferRange
    {
        get
        {
            VulkanApi.vkGetPhysicalDeviceProperties(_physicalDevice, out var props);
            return *(uint*)(props.tail + 32);
        }
    }

    /// <summary>
    /// Rejects a buffer allocation whose size exceeds the device's
    /// <c>maxStorageBufferRange</c>. Such a buffer cannot be bound with
    /// <c>VK_WHOLE_SIZE</c> (which is how every kernel in this backend binds its
    /// storage buffers — see <c>KernelSupport.WriteBufferBindings</c>), and past 4 GiB
    /// the shaders' 32-bit <c>uint</c> byte-offset arithmetic would silently wrap with
    /// no diagnostic. Failing loudly here converts undefined behaviour into a clear
    /// error naming the real constraint.
    /// </summary>
    internal static void ThrowIfExceedsStorageBufferRange(long bytes, ulong maxStorageBufferRange)
    {
        if (maxStorageBufferRange == 0) return;   // limit unreadable — don't block the caller
        if ((ulong)bytes <= maxStorageBufferRange) return;
        throw new InvalidOperationException(
            $"Requested buffer of {bytes} bytes exceeds the device's maxStorageBufferRange "
            + $"({maxStorageBufferRange} bytes). A larger buffer cannot be bound whole to a "
            + "compute shader, and the shaders' 32-bit uint byte offsets would wrap. Split the "
            + "tensor across multiple buffers (e.g. per-expert or per-row-block banks).");
    }

    private VulkanDevice(
        nint instance, nint physical, nint device, nint queue,
        nint commandPool, string name, uint vendor, int type, uint queueFamily,
        uint subgroupSize, bool hasSubgroupArithmetic,
        bool hasCooperativeMatrix, IReadOnlyList<CooperativeMatrixShape> coopmatShapes,
        bool hasExternalMemoryHost, ulong minImportedHostPointerAlignment,
        bool hasIntegerDotProduct,
        bool hasSubgroupSizeControl, uint minSubgroupSize, uint maxSubgroupSize,
        uint requiredSubgroupSizeStages,
        bool hasExternalSemaphoreWin32,
        bool hasShaderInfoAmd,
        bool hasPipelineExecutableProperties)
    {
        _instance = instance;
        _physicalDevice = physical;
        _device = device;
        _queue = queue;
        _commandPool = commandPool;
        DeviceName = name;
        VendorId = vendor;
        DeviceType = type;
        _allowDeviceLocalFallback = AllowsDeviceLocalFallback(
            type, Environment.GetEnvironmentVariable(StrictDeviceLocalEnvVar));
        QueueFamilyIndex = queueFamily;
        SubgroupSize = subgroupSize;
        HasSubgroupArithmetic = hasSubgroupArithmetic;
        HasCooperativeMatrix = hasCooperativeMatrix;
        SupportedCooperativeMatrixProperties = coopmatShapes;
        HasExternalMemoryHost = hasExternalMemoryHost;
        MinImportedHostPointerAlignment = minImportedHostPointerAlignment;
        HasIntegerDotProduct = hasIntegerDotProduct;
        HasSubgroupSizeControl = hasSubgroupSizeControl;
        MinSubgroupSize = minSubgroupSize;
        MaxSubgroupSize = maxSubgroupSize;
        _requiredSubgroupSizeStages = requiredSubgroupSizeStages;
        HasExternalSemaphoreWin32 = hasExternalSemaphoreWin32;
        HasShaderInfoAmd = hasShaderInfoAmd;
        HasPipelineExecutableProperties = hasPipelineExecutableProperties;
    }

    /// <summary>
    /// Probes whether a Vulkan loader is present and whether <c>vkCreateInstance</c>
    /// succeeds on this machine. Does not throw.
    /// </summary>
    public static bool IsAvailable()
    {
        VulkanTestGate.Check(); // #2190: before the try, which would swallow the guard's exception
        try
        {
            string lib = RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
                ? "vulkan-1.dll"
                : RuntimeInformation.IsOSPlatform(OSPlatform.OSX)
                    ? "libvulkan.dylib"
                    : "libvulkan.so.1";
            if (!NativeLibrary.TryLoad(lib, out nint handle))
                return false;
            NativeLibrary.Free(handle);

            return ProbeInstance();
        }
        catch
        {
            return false;
        }
    }

    // Isolated so the JIT only resolves VulkanApi P/Invokes when the loader is confirmed present.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool ProbeInstance()
    {
        VulkanLibraryResolver.Register();
        s_lifecycleLock.EnterWriteLock();
        try
        {
            nint inst = CreateInstance();
            if (inst == 0) return false;
            try
            {
                uint count = 0;
                int r = VulkanApi.vkEnumeratePhysicalDevices(inst, ref count, null);
                return r >= 0 && count > 0;
            }
            finally
            {
                VulkanApi.vkDestroyInstance(inst, 0);
            }
        }
        finally
        {
            s_lifecycleLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Returns the number of Vulkan physical devices the loader can enumerate, or 0 when no loader /
    /// driver is present. Used to gate cross-device tests (a two-GPU KV handoff needs ≥ 2 — e.g. the
    /// Framework iGPU + RTX 3060 box). Does not throw.
    /// </summary>
    public static int PhysicalDeviceCount()
    {
        if (!IsAvailable()) return 0;
        try { return ProbePhysicalDeviceCount(); }
        catch { return 0; }
    }

    // Isolated so the JIT only resolves VulkanApi P/Invokes when the loader is confirmed present.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int ProbePhysicalDeviceCount()
    {
        VulkanLibraryResolver.Register();
        s_lifecycleLock.EnterWriteLock();
        try
        {
            nint inst = CreateInstance();
            if (inst == 0) return 0;
            try
            {
                uint count = 0;
                int r = VulkanApi.vkEnumeratePhysicalDevices(inst, ref count, null);
                return r >= 0 ? (int)count : 0;
            }
            finally
            {
                VulkanApi.vkDestroyInstance(inst, 0);
            }
        }
        finally
        {
            s_lifecycleLock.ExitWriteLock();
        }
    }

    /// <summary>One Vulkan physical device as listed by <see cref="EnumeratePhysicalDevices"/>.</summary>
    /// <param name="Index"><c>vkEnumeratePhysicalDevices</c> index (what <see cref="Create(int)"/> takes).</param>
    /// <param name="Name">Driver-reported device name.</param>
    /// <param name="VendorId">PCI vendor id.</param>
    /// <param name="DeviceType">Vulkan <c>VkPhysicalDeviceType</c> value (1 integrated, 2 discrete, ...).</param>
    /// <param name="DeviceLocalHeapBytes">Size of the largest device-local heap (0 when none is reported). This is the heap size, not free memory.</param>
    /// <param name="IsDefault">True for the device a plain <see cref="Create()"/> (scoring plus the env overrides) would pick.</param>
    /// <param name="DeviceId">PCI device id (0 when not reported); part of the tuning-result device identity (#1902).</param>
    /// <param name="DriverVersion">Raw <c>VkPhysicalDeviceProperties::driverVersion</c> (vendor-encoded; 0 when not reported).</param>
    /// <param name="ApiVersion">Raw <c>VkPhysicalDeviceProperties::apiVersion</c> (0 when not reported).</param>
    /// <param name="DriverId"><c>VkPhysicalDeviceDriverProperties::driverID</c> (<c>VkDriverId</c>; 0 below Vulkan 1.2 or when not reported).</param>
    /// <param name="DriverInfo"><c>VkPhysicalDeviceDriverProperties::driverInfo</c>, the driver's own version string (null when not reported).</param>
    public readonly record struct PhysicalDeviceInfo(int Index, string Name, uint VendorId, int DeviceType, long DeviceLocalHeapBytes, bool IsDefault,
        uint DeviceId = 0, uint DriverVersion = 0, uint ApiVersion = 0, uint DriverId = 0, string? DriverInfo = null);

    /// <summary>
    /// Lists every Vulkan physical device without creating a logical device (one short-lived instance, under the lifecycle write lock like
    /// <see cref="PhysicalDeviceCount"/>). Empty when Vulkan is unavailable. Callers cache the result; do not call per request.
    /// </summary>
    public static PhysicalDeviceInfo[] EnumeratePhysicalDevices()
    {
        if (!IsAvailable()) return [];
        try { return ProbePhysicalDevices(); }
        catch { return []; }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe PhysicalDeviceInfo[] ProbePhysicalDevices()
    {
        VulkanLibraryResolver.Register();
        s_lifecycleLock.EnterWriteLock();
        try
        {
            nint inst = CreateInstance();
            if (inst == 0) return [];
            try
            {
                uint count = 0;
                if (VulkanApi.vkEnumeratePhysicalDevices(inst, ref count, null) < 0 || count == 0) return [];
                var devices = new nint[count];
                if (VulkanApi.vkEnumeratePhysicalDevices(inst, ref count, devices) < 0) return [];

                // The default is whatever SelectPhysicalDevice picks for Create(): one rule, not a copy of it.
                int defaultIndex = -1;
                try { defaultIndex = Array.IndexOf(devices, SelectPhysicalDevice(inst, null, out _, out _, out _, out _)); }
                catch { /* no default: none is marked */ }

                var result = new PhysicalDeviceInfo[count];
                for (int i = 0; i < devices.Length; i++)
                {
                    VulkanApi.vkGetPhysicalDeviceProperties(devices[i], out var props);
                    VulkanApi.vkGetPhysicalDeviceMemoryProperties(devices[i], out var mem);
                    ulong* heaps = (ulong*)mem.memoryHeaps;
                    ulong best = 0;
                    for (uint h = 0; h < mem.memoryHeapCount && h < 16; h++)
                        if ((heaps[h * 2 + 1] & 1u) != 0 && heaps[h * 2] > best) best = heaps[h * 2];   // VK_MEMORY_HEAP_DEVICE_LOCAL_BIT
                    ProbeDriverProperties(devices[i], props.apiVersion, out uint driverId, out string? driverInfo);
                    result[i] = new PhysicalDeviceInfo(i, ReadDeviceName(props), props.vendorID, props.deviceType, (long)best, i == defaultIndex,
                        props.deviceID, props.driverVersion, props.apiVersion, driverId, driverInfo);
                }
                return result;
            }
            finally { VulkanApi.vkDestroyInstance(inst, 0); }
        }
        finally { s_lifecycleLock.ExitWriteLock(); }
    }

    /// <summary>
    /// Reads <c>VkPhysicalDeviceDriverProperties</c> (Vulkan 1.2 core) through <c>vkGetPhysicalDeviceProperties2</c>: the driver id and the
    /// driver's version string (#1902). Zero and null below 1.2 or on any failure; the caller treats them as "not reported".
    /// </summary>
    private static unsafe void ProbeDriverProperties(nint physical, uint apiVersion, out uint driverId, out string? driverInfo)
    {
        driverId = 0;
        driverInfo = null;
        if (VkApiMajor(apiVersion) < 1u || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) < 2u)) return;
        try
        {
            VkPhysicalDeviceDriverProperties drv = default;
            drv.sType = VkStructureType.PhysicalDeviceDriverProperties;
            VkPhysicalDeviceProperties2 props2 = default;
            props2.sType = VkStructureType.PhysicalDeviceProperties2;
            props2.pNext = (nint)(&drv);
            VulkanApi.vkGetPhysicalDeviceProperties2(physical, ref props2);
            driverId = drv.driverID;
            string info = System.Text.Encoding.UTF8.GetString(drv.driverInfo, 256).Split('\0')[0].Trim();
            driverInfo = info.Length > 0 ? info : null;
        }
        catch
        {
            driverId = 0;
            driverInfo = null;
        }
    }

    /// <summary>
    /// Creates a Vulkan device bound to the first suitable GPU.
    /// Selection order: discrete GPU (preferring AMD/NVIDIA over Intel) → integrated → first available.
    /// </summary>
    public static VulkanDevice Create() => CreateCore(forcedIndex: null);

    /// <summary>
    /// Environment switch (#2465): <c>DOTLLM_VULKAN_DISABLE_COOPMAT=1</c> makes every device created afterwards report no cooperative matrix
    /// (<see cref="HasCooperativeMatrix"/> false, no tile shapes, <c>VK_KHR_cooperative_matrix</c> not enabled at device creation). It emulates a
    /// device WITHOUT cooperative matrix (e.g. an Intel Arc / Meteor Lake iGPU), so the dp4a and scalar fallbacks run on a coopmat-capable box
    /// (Strix) and in CI. Only coopmat is removed: subgroup size, integer dot product and every other capability stay the device's own.
    /// </summary>
    public const string DisableCooperativeMatrixEnvVar = "DOTLLM_VULKAN_DISABLE_COOPMAT";

    /// <summary>
    /// Creates a Vulkan device like <see cref="Create()"/> but reporting no cooperative matrix (the per-device form of
    /// <see cref="DisableCooperativeMatrixEnvVar"/>, for tests that must not leak a process-wide switch into parallel collections).
    /// </summary>
    public static VulkanDevice CreateWithoutCooperativeMatrix() => CreateCore(forcedIndex: null, disableCoopmat: true);

    /// <summary>
    /// Creates a Vulkan device bound to the physical device at the given <c>vkEnumeratePhysicalDevices</c>
    /// enumeration index. Unlike the parameterless overload (which scores devices) and the process-global
    /// <c>DOTLLM_VULKAN_DEVICE_INDEX</c> env override, this lets a single process bind <em>different</em>
    /// GPUs for different replicas — e.g. prefill on device 0 and decode on device 1 for a cross-device
    /// <see cref="T:DotLLM.Engine.Scheduler.DisaggregatedScheduler"/> KV handoff. The explicit index takes
    /// precedence over the env overrides.
    /// </summary>
    /// <param name="deviceIndex">Zero-based physical-device enumeration index.</param>
    public static VulkanDevice Create(int deviceIndex)
    {
        if (deviceIndex < 0) throw new ArgumentOutOfRangeException(nameof(deviceIndex));
        return CreateCore(deviceIndex);
    }

    private static VulkanDevice CreateCore(int? forcedIndex, bool disableCoopmat = false)
    {
        disableCoopmat |= Environment.GetEnvironmentVariable(DisableCooperativeMatrixEnvVar) == "1";
        VulkanTestGate.Check(); // #2190
        VulkanLibraryResolver.Register();

        // #369: the whole instance→device sequence runs under the
        // s_lifecycleLock WRITE lock — exclusive against every other
        // create/destroy AND against every in-flight allocation
        // (AllocateInternal/HostVisibleBuffer/descriptor-set alloc all take
        // the read lock). See the lock field's doc comment for the full
        // rationale, including why a create-only/destroy-only gate was
        // proven insufficient. The intermediate physical-device probes
        // (subgroup, coopmat, extension checks) are included too since they
        // run against the `instance`/`physical` handles created in this
        // same call and some (coopmat, integer dot product,
        // subgroup-size-control) gate what gets enabled at vkCreateDevice
        // time — they are not independent of the create sequence. The lock
        // is released as soon as this method returns; it is never held
        // while a device is in use.
        s_lifecycleLock.EnterWriteLock();
        try
        {
            nint instance = CreateInstance();
            if (instance == 0)
                throw new VulkanException(-3, "vkCreateInstance failed — no Vulkan loader or driver available.");

            try
            {
                nint physical = SelectPhysicalDevice(instance, forcedIndex, out string name, out uint vendor, out int type, out uint apiVersion);
                uint queueFamily = SelectComputeQueueFamily(physical);

                // Probe Vulkan 1.1 subgroup properties. Skipped gracefully on
                // Vulkan 1.0 drivers — SubgroupSize=0, HasSubgroupArithmetic=false.
                ProbeSubgroup(physical, apiVersion, out uint subgroupSize, out bool hasArithmetic);

                // Probe VK_KHR_cooperative_matrix. Requires the device extension
                // to be enabled at vkCreateDevice time for the shader to use it,
                // so we must decide support *before* creating the logical device.
                // Skipped gracefully on Vulkan 1.0 — returns empty shape list.
                ProbeCooperativeMatrix(
                    instance, physical, apiVersion,
                    out bool hasCoopmat, out var coopmatShapes);
                if (disableCoopmat && hasCoopmat)
                {
                    // #2465 test seam: behave as a device without VK_KHR_cooperative_matrix (not enabled at vkCreateDevice, no shapes).
                    hasCoopmat = false;
                    coopmatShapes = Array.Empty<CooperativeMatrixShape>();
                    Console.Error.WriteLine($"[vulkan] cooperative matrix disabled ({DisableCooperativeMatrixEnvVar} / CreateWithoutCooperativeMatrix): coopmat kernels are not created on {name}");
                }

                // Probe VK_EXT_external_memory_host. Same gating as coopmat — the
                // extension must be enabled at vkCreateDevice time before
                // vkAllocateMemory will accept VkImportMemoryHostPointerInfoEXT.
                // VK_KHR_external_memory is the dependency (core in 1.1) and is
                // always available on a 1.1+ driver. Falls back silently when
                // absent — caller checks HasExternalMemoryHost.
                ProbeExternalMemoryHost(
                    physical, apiVersion,
                    out bool hasExternalMemoryHost, out ulong minImportedHostPointerAlignment);

                // Probe VK_KHR_shader_integer_dot_product (Vulkan 1.3 core). Like
                // coopmat, the extension + feature must be enabled at
                // vkCreateDevice time before the dp4a MMVQ shader can run, so we
                // decide support before creating the logical device. Skipped
                // gracefully on Vulkan 1.0 — returns false.
                ProbeIntegerDotProduct(
                    physical, apiVersion,
                    out bool hasIntegerDotProduct);

                // Probe VK_EXT_subgroup_size_control (Vulkan 1.3 core). Like the
                // others, the feature must be enabled at vkCreateDevice time before
                // a pipeline may pin its subgroup size, so we decide support before
                // creating the logical device. Skipped gracefully on < 1.3 / missing
                // extension — returns false + zero sizes.
                ProbeSubgroupSizeControl(
                    physical, apiVersion,
                    out bool hasSubgroupSizeControl, out uint minSubgroupSize,
                    out uint maxSubgroupSize, out uint requiredSubgroupSizeStages);

                // Probe VK_KHR_external_semaphore + VK_KHR_external_semaphore_win32
                // (Win32 only). Required for the M3 cross-API handoff: the Vulkan
                // forward submit signals an exported semaphore that CUDA waits on.
                // Falls back silently when absent — caller checks HasExternalSemaphoreWin32.
                ProbeExternalSemaphoreWin32(physical, apiVersion, out bool hasExternalSemaphoreWin32);

                // Probe VK_KHR_external_memory_win32 (Win32 only): imports a shared D3D12 heap filled by DirectStorage as
                // device-local weight memory (#1304). Falls back silently when absent — caller checks HasExternalMemoryWin32.
                bool hasExternalMemoryWin32 = RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
                    && HasDeviceExtension(physical, "VK_KHR_external_memory_win32"u8);

                // Probe VK_AMD_shader_info — vendor extension, no feature bits, no
                // Vulkan-version gate. Just an extension-presence check; enabling
                // it at device-create is what makes vkGetShaderInfoAMD resolvable.
                bool hasShaderInfoAmd = HasDeviceExtension(physical, "VK_AMD_shader_info"u8);

                // Probe VK_KHR_pipeline_executable_properties — diagnostic only
                // (issue #241: read back the wave width the driver actually compiled
                // a pipeline for). Extension presence + the pipelineExecutableInfo
                // feature enable are both needed before the query is legal.
                bool hasPipelineExecutableProperties =
                    HasDeviceExtension(physical, "VK_KHR_pipeline_executable_properties"u8);

                // Issue #374: 16-bit / 8-bit storage and float16 / int8 arithmetic. ~60 shaders declare these capabilities;
                // every supported one is enabled (binding such a module on a device without the feature is spec-invalid).
                VulkanNumericFeatures numeric = ProbeNumericFeatures(physical, apiVersion);

                nint device = CreateLogicalDevice(
                    physical, queueFamily, hasCoopmat, hasExternalMemoryHost, hasIntegerDotProduct,
                    hasSubgroupSizeControl, hasExternalSemaphoreWin32, hasShaderInfoAmd,
                    hasPipelineExecutableProperties, numeric, hasExternalMemoryWin32);

                VulkanApi.vkGetDeviceQueue(device, queueFamily, 0, out nint queue);

                var cpInfo = new VkCommandPoolCreateInfo
                {
                    sType = VkStructureType.CommandPoolCreateInfo,
                    flags = VkCommandPoolCreateFlags.ResetCommandBuffer,
                    queueFamilyIndex = queueFamily,
                };
                VulkanApi.vkCreateCommandPool(device, cpInfo, 0, out nint pool)
                    .ThrowOnError("vkCreateCommandPool");

                // Transfer ownership of instance to the device on success.
                var result = new VulkanDevice(
                    instance, physical, device, queue, pool, name, vendor, type, queueFamily,
                    subgroupSize, hasArithmetic, hasCoopmat, coopmatShapes,
                    hasExternalMemoryHost, minImportedHostPointerAlignment,
                    hasIntegerDotProduct,
                    hasSubgroupSizeControl, minSubgroupSize, maxSubgroupSize,
                    requiredSubgroupSizeStages, hasExternalSemaphoreWin32, hasShaderInfoAmd,
                    hasPipelineExecutableProperties);
                result.PhysicalDeviceIndex = IndexOfPhysicalDevice(instance, physical);
                result.NumericFeatures = numeric;
                result.HasExternalMemoryWin32 = hasExternalMemoryWin32;
                instance = 0;
                return result;
            }
            finally
            {
                if (instance != 0)
                    VulkanApi.vkDestroyInstance(instance, 0);
            }
        }
        finally
        {
            s_lifecycleLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// <c>vkEnumeratePhysicalDevices</c> index this device was created on (what <see cref="Create(int)"/> takes), or -1 when unknown. A second device
    /// bound to the same GPU - e.g. the MTP-head headroom canary (#820) - must use the same index, or it would probe a different adapter.
    /// </summary>
    public int PhysicalDeviceIndex { get; private set; } = -1;

    private static int IndexOfPhysicalDevice(nint instance, nint physical)
    {
        uint count = 0;
        if (VulkanApi.vkEnumeratePhysicalDevices(instance, ref count, null) < 0 || count == 0) return -1;
        var devices = new nint[count];
        if (VulkanApi.vkEnumeratePhysicalDevices(instance, ref count, devices) < 0) return -1;
        return Array.IndexOf(devices, physical);
    }

    private static nint CreateInstance()
    {
        // VK_MAKE_API_VERSION(0, 1, 2, 0) = Vulkan 1.2
        const uint apiVersion = (1u << 22) | (2u << 12);

        // Note: pApplicationName / pEngineName left null — we don't need strings.
        var appInfo = new VkApplicationInfo
        {
            sType = VkStructureType.ApplicationInfo,
            apiVersion = apiVersion,
        };

        unsafe
        {
            VkInstanceCreateInfo ci = default;
            ci.sType = VkStructureType.InstanceCreateInfo;
            ci.pApplicationInfo = (nint)(&appInfo);
            int r = VulkanApi.vkCreateInstance(ci, 0, out nint inst);
            return r >= 0 ? inst : 0;
        }
    }

    private static nint SelectPhysicalDevice(
        nint instance, int? forcedIndex, out string name, out uint vendor, out int type, out uint apiVersion)
    {
        uint count = 0;
        VulkanApi.vkEnumeratePhysicalDevices(instance, ref count, null)
            .ThrowOnError("vkEnumeratePhysicalDevices (count)");
        if (count == 0)
            throw new VulkanException(-3, "No Vulkan physical devices found.");

        var devices = new nint[count];
        VulkanApi.vkEnumeratePhysicalDevices(instance, ref count, devices)
            .ThrowOnError("vkEnumeratePhysicalDevices");

        // Explicit per-replica selection (Create(int deviceIndex)) takes precedence over env + scoring, so a
        // single process can bind different GPUs for prefill vs decode in a cross-device handoff.
        if (forcedIndex is int fi)
        {
            if ((uint)fi >= (uint)devices.Length)
                throw new VulkanException(-3,
                    $"Requested Vulkan device index {fi} is out of range (0..{devices.Length - 1}).");
            nint chosen = devices[fi];
            VulkanApi.vkGetPhysicalDeviceProperties(chosen, out var cp);
            name = ReadDeviceName(cp);
            vendor = cp.vendorID;
            type = cp.deviceType;
            apiVersion = cp.apiVersion;
            return chosen;
        }

        // Manual override (testing / iGPU targeting): DOTLLM_VULKAN_DEVICE_INDEX picks a device by
        // enumeration index; DOTLLM_VULKAN_DEVICE_VENDOR (hex, e.g. 0x8086) picks the first device of
        // that PCI vendor. Either lets us force the integrated Intel Arc on a box where the scorer would
        // otherwise pick the discrete NVIDIA. Falls through to scoring if unset/invalid.
        nint forced = ResolveForcedDevice(devices);
        if (forced != 0)
        {
            VulkanApi.vkGetPhysicalDeviceProperties(forced, out var fp);
            name = ReadDeviceName(fp);
            vendor = fp.vendorID;
            type = fp.deviceType;
            apiVersion = fp.apiVersion;
            return forced;
        }

        // Score every device. Prefer: discrete > integrated > other/CPU.
        // Within discrete, prefer AMD/NVIDIA over Intel (Intel rarely has dGPUs,
        // but if one is present it's often weaker than an AMD/NVIDIA dGPU).
        nint bestDev = 0;
        int bestScore = int.MinValue;
        string bestName = "unknown";
        uint bestVendor = 0;
        int bestType = 0;
        uint bestApi = 0;

        foreach (var dev in devices)
        {
            VulkanApi.vkGetPhysicalDeviceProperties(dev, out var props);
            string devName = ReadDeviceName(props);
            int score = ScoreDevice(props.deviceType, props.vendorID);

            if (score > bestScore)
            {
                bestScore = score;
                bestDev = dev;
                bestName = devName;
                bestVendor = props.vendorID;
                bestType = props.deviceType;
                bestApi = props.apiVersion;
            }
        }

        name = bestName;
        vendor = bestVendor;
        type = bestType;
        apiVersion = bestApi;
        return bestDev;
    }

    /// <summary>
    /// Resolves a manually-forced physical device from environment overrides, or 0 if none/invalid.
    /// <c>DOTLLM_VULKAN_DEVICE_INDEX</c> selects by enumeration index; <c>DOTLLM_VULKAN_DEVICE_VENDOR</c>
    /// (hex PCI vendor, e.g. 0x8086 for Intel) selects the first device of that vendor.
    /// </summary>
    private static nint ResolveForcedDevice(nint[] devices)
    {
        string? idxEnv = Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DEVICE_INDEX");
        if (int.TryParse(idxEnv, out int idx) && idx >= 0 && idx < devices.Length)
            return devices[idx];

        string? vendorEnv = Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DEVICE_VENDOR");
        if (!string.IsNullOrEmpty(vendorEnv))
        {
            string hex = vendorEnv.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? vendorEnv[2..] : vendorEnv;
            if (uint.TryParse(hex, System.Globalization.NumberStyles.HexNumber, null, out uint wantVendor))
            {
                foreach (var dev in devices)
                {
                    VulkanApi.vkGetPhysicalDeviceProperties(dev, out var props);
                    if (props.vendorID == wantVendor)
                        return dev;
                }
            }
        }
        return 0;
    }

    // Packed Vulkan API version helpers. Layout: variant(3) | major(7) | minor(10) | patch(12).
    private static uint VkApiMajor(uint packed) => (packed >> 22) & 0x7Fu;
    private static uint VkApiMinor(uint packed) => (packed >> 12) & 0x3FFu;

    /// <summary>
    /// Queries <c>VkPhysicalDeviceSubgroupProperties</c> via the Vulkan 1.1
    /// core entry point <c>vkGetPhysicalDeviceProperties2</c>. Safely degrades
    /// on Vulkan 1.0 devices (where the entry point does not exist) by
    /// returning <c>size=0, hasArithmetic=false</c> — callers then stick to
    /// the shared-memory path without regressing on older hardware.
    /// </summary>
    private static void ProbeSubgroup(nint physical, uint apiVersion, out uint subgroupSize, out bool hasArithmetic)
    {
        subgroupSize = 0;
        hasArithmetic = false;

        // Gate on the driver's reported API version. vkGetPhysicalDeviceProperties2
        // is core in Vulkan 1.1 (May 2018). Prior to that the function symbol is
        // not guaranteed to exist in the loader's dispatch table.
        if (VkApiMajor(apiVersion) < 1u || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) < 1u))
            return;

        try
        {
            VkPhysicalDeviceSubgroupProperties sub = default;
            sub.sType = VkStructureType.PhysicalDeviceSubgroupProperties;

            VkPhysicalDeviceProperties2 props2 = default;
            props2.sType = VkStructureType.PhysicalDeviceProperties2;

            unsafe
            {
                props2.pNext = (nint)(&sub);
                VulkanApi.vkGetPhysicalDeviceProperties2(physical, ref props2);
            }

            subgroupSize = sub.subgroupSize;

            // Require BOTH: arithmetic op support AND compute-stage visibility.
            // The Vulkan spec (§36.2) lists individual stage bits in supportedStages;
            // COMPUTE is 0x20. On a conformant driver both conditions are usually
            // set together for arithmetic, but we're explicit.
            const uint stageCompute = VkShaderStageFlags.Compute;
            bool stageOk = (sub.supportedStages & stageCompute) != 0;
            bool featureOk = ((VkSubgroupFeatureFlags)sub.supportedOperations & VkSubgroupFeatureFlags.Arithmetic) != 0;
            hasArithmetic = stageOk && featureOk && subgroupSize > 0;
        }
        catch
        {
            // Loader or driver returned garbage — disable fast path. The
            // shared-memory shaders run on every Vulkan 1.0+ device.
            subgroupSize = 0;
            hasArithmetic = false;
        }
    }

    /// <summary>
    /// Probes <c>VK_KHR_cooperative_matrix</c> support. Enumerates the device
    /// extensions, chains the <c>VkPhysicalDeviceCooperativeMatrixFeaturesKHR</c>
    /// feature bit through <c>vkGetPhysicalDeviceFeatures2</c>, and
    /// dynamically resolves <c>vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR</c>
    /// via <c>vkGetInstanceProcAddr</c> to list every driver-supported tile
    /// shape. Support is declared when at least one F16×F16→F32 (or
    /// Sint8×Sint8→Sint32) shape of at least 16×16×16 at subgroup scope is
    /// reported. Safe on Vulkan 1.0 / non-coopmat drivers: returns
    /// <c>false</c> + empty list without throwing.
    /// </summary>
    private static unsafe void ProbeCooperativeMatrix(
        nint instance, nint physical, uint apiVersion,
        out bool hasCoopmat, out IReadOnlyList<CooperativeMatrixShape> shapes)
    {
        hasCoopmat = false;
        shapes = Array.Empty<CooperativeMatrixShape>();

        // vkGetPhysicalDeviceFeatures2 is core in Vulkan 1.1. Drivers that
        // only report 1.0 definitely don't support VK_KHR_cooperative_matrix
        // anyway (the extension requires 1.1 + subgroup_basic).
        if (VkApiMajor(apiVersion) < 1u || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) < 1u))
            return;

        try
        {
            // 1. Confirm the device advertises the extension.
            if (!HasDeviceExtension(physical, "VK_KHR_cooperative_matrix"u8))
                return;

            // 2. Confirm the `cooperativeMatrix` feature bit is actually set.
            VkPhysicalDeviceCooperativeMatrixFeaturesKhr coopFeatures = default;
            coopFeatures.sType = VkStructureType.PhysicalDeviceCooperativeMatrixFeaturesKhr;

            VkPhysicalDeviceFeatures2 features2 = default;
            features2.sType = VkStructureType.PhysicalDeviceFeatures2;
            features2.pNext = (nint)(&coopFeatures);

            VulkanApi.vkGetPhysicalDeviceFeatures2(physical, ref features2);
            if (coopFeatures.cooperativeMatrix == 0)
                return;

            // 3. Resolve vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR via
            //    vkGetInstanceProcAddr — it's instance-level but registered by
            //    the driver's extension dispatch table rather than the core
            //    loader, so a static P/Invoke would fail on non-coopmat drivers.
            nint fn = VulkanApi.vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            if (fn == 0) return;

            var getCoopmatProps = Marshal.GetDelegateForFunctionPointer<VkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(fn);

            // 4. Two-pass enumeration (spec idiom).
            uint count = 0;
            int r = getCoopmatProps(physical, ref count, 0);
            if (r < 0 || count == 0) return;

            var props = new VkCooperativeMatrixPropertiesKhr[count];
            for (int i = 0; i < count; i++)
                props[i].sType = VkStructureType.CooperativeMatrixPropertiesKhr;

            fixed (VkCooperativeMatrixPropertiesKhr* pPtr = props)
            {
                r = getCoopmatProps(physical, ref count, (nint)pPtr);
                if (r < 0) return;
            }

            // 5. Convert to the public shape list and check for a usable entry.
            var shapeList = new List<CooperativeMatrixShape>((int)count);
            bool foundUsable = false;
            for (int i = 0; i < count; i++)
            {
                var p = props[i];
                shapeList.Add(new CooperativeMatrixShape(
                    (int)p.MSize, (int)p.NSize, (int)p.KSize,
                    p.AType, p.BType, p.CType, p.ResultType,
                    p.scope));

                if (p.scope != VkScopeKhr.Subgroup) continue;
                if (p.MSize < 16u || p.NSize < 16u || p.KSize < 16u) continue;

                // F16 × F16 → F32 accumulator (the main dotLLM coopmat path).
                bool f16f32 =
                    p.AType == VkComponentTypeKhr.Float16 &&
                    p.BType == VkComponentTypeKhr.Float16 &&
                    p.CType == VkComponentTypeKhr.Float32 &&
                    p.ResultType == VkComponentTypeKhr.Float32;

                // Sint8 × Sint8 → Sint32 (future Q8_0-direct int tile path).
                bool i8i32 =
                    p.AType == VkComponentTypeKhr.Sint8 &&
                    p.BType == VkComponentTypeKhr.Sint8 &&
                    p.CType == VkComponentTypeKhr.Sint32 &&
                    p.ResultType == VkComponentTypeKhr.Sint32;

                if (f16f32 || i8i32) foundUsable = true;
            }

            shapes = shapeList;
            hasCoopmat = foundUsable;
        }
        catch
        {
            // Loader / driver behaved unexpectedly — disable coopmat and
            // fall back to the scalar GEMM path on every shape.
            hasCoopmat = false;
            shapes = Array.Empty<CooperativeMatrixShape>();
        }
    }

    // Delegate matching vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR for
    // dynamic resolution via vkGetInstanceProcAddr. Standalone function-pointer
    // type keeps the signature colocated with its sole use.
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int VkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
        nint physicalDevice, ref uint pPropertyCount, nint pProperties);

    // Delegate matching vkGetMemoryHostPointerPropertiesEXT for dynamic
    // resolution via vkGetDeviceProcAddr. Resolved lazily after device
    // creation (the device must have enabled VK_EXT_external_memory_host)
    // and cached on the VulkanDevice instance.
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int VkGetMemoryHostPointerPropertiesEXT(
        nint device, uint handleType, nint pHostPointer,
        ref VkMemoryHostPointerPropertiesExt pMemoryHostPointerProperties);

    // Delegate matching vkGetSemaphoreWin32HandleKHR (VK_KHR_external_semaphore_win32).
    // Resolved lazily via vkGetDeviceProcAddr after device creation (the extension
    // must have been enabled at vkCreateDevice). Returns the exportable
    // semaphore's Win32 HANDLE in pHandle for import into CUDA.
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int VkGetSemaphoreWin32HandleKHR(
        nint device, in VkSemaphoreGetWin32HandleInfoKhr pGetWin32HandleInfo, out nint pHandle);

    /// <summary>
    /// Probes <c>VK_EXT_external_memory_host</c> support. The extension lets
    /// callers back a <c>VkDeviceMemory</c> with an existing host mmap'd
    /// pointer via <c>VkImportMemoryHostPointerInfoEXT</c>, which on
    /// unified-memory APUs eliminates the host→device staging copy for
    /// weight uploads. We probe by enumerating device extensions; when
    /// present we chain a <c>VkPhysicalDeviceExternalMemoryHostPropertiesEXT</c>
    /// off <c>vkGetPhysicalDeviceProperties2</c> to fetch the minimum
    /// import alignment.
    /// </summary>
    /// <remarks>
    /// AMD driver coverage (researched 2026-05-14):
    /// <list type="bullet">
    ///   <item>amdvlk (Windows + Linux): supports VK_EXT_external_memory_host.</item>
    ///   <item>Mesa radv (Linux): supports VK_EXT_external_memory_host since
    ///     Mesa 18.3 (2018).</item>
    ///   <item>Windows AMD driver (radv stack via OpenCL or amdvlk): exposes
    ///     the extension on RDNA generations including gfx1151 (Strix Halo).</item>
    /// </list>
    /// Intel ANV exposes the extension as well; NVIDIA exposes it on
    /// post-Pascal hardware. On any driver that does not advertise the
    /// extension, this probe returns <c>false</c> and the caller falls
    /// back to the staging-copy upload path.
    /// </remarks>
    private static unsafe void ProbeExternalMemoryHost(
        nint physical, uint apiVersion,
        out bool hasExternalMemoryHost, out ulong minImportedHostPointerAlignment)
    {
        hasExternalMemoryHost = false;
        minImportedHostPointerAlignment = 0;

        // vkGetPhysicalDeviceProperties2 is core in Vulkan 1.1. Drivers that
        // only report 1.0 don't expose the extension either. Gate accordingly.
        if (VkApiMajor(apiVersion) < 1u || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) < 1u))
            return;

        try
        {
            if (!HasDeviceExtension(physical, "VK_EXT_external_memory_host"u8))
                return;

            VkPhysicalDeviceExternalMemoryHostPropertiesExt extProps = default;
            extProps.sType = VkStructureType.PhysicalDeviceExternalMemoryHostPropertiesExt;

            VkPhysicalDeviceProperties2 props2 = default;
            props2.sType = VkStructureType.PhysicalDeviceProperties2;
            props2.pNext = (nint)(&extProps);

            VulkanApi.vkGetPhysicalDeviceProperties2(physical, ref props2);

            // Drivers must return a non-zero alignment when the extension is
            // present. Defensive guard: a buggy driver reporting 0 would let
            // us divide by zero downstream — treat as "feature unusable".
            if (extProps.minImportedHostPointerAlignment == 0)
                return;

            minImportedHostPointerAlignment = extProps.minImportedHostPointerAlignment;
            hasExternalMemoryHost = true;
        }
        catch
        {
            // Loader/driver returned garbage — disable feature, callers fall
            // back to the staging-copy path. Mirrors the cooperative-matrix
            // probe's defensive posture.
            hasExternalMemoryHost = false;
            minImportedHostPointerAlignment = 0;
        }
    }

    /// <summary>
    /// Probes <c>VK_KHR_shader_integer_dot_product</c> (Vulkan 1.3 core)
    /// support. Chains a <c>VkPhysicalDeviceShaderIntegerDotProductFeatures</c>
    /// off <c>vkGetPhysicalDeviceFeatures2</c> and checks the
    /// <c>shaderIntegerDotProduct</c> bit. On a 1.3 driver the feature is core
    /// (no extension string needed); on a 1.1/1.2 driver the extension must
    /// also be advertised. We treat "extension present OR core 1.3" plus the
    /// feature bit set as supported. The actual hardware acceleration (the
    /// <c>integerDotProduct4x8BitPackedSignedAccelerated</c> property) is not
    /// required for correctness — the shader works on any driver exposing the
    /// feature; acceleration only affects throughput.
    /// </summary>
    /// <summary>
    /// Issue #374: queries the 16-bit storage (1.1 core), float16 / int8 and 8-bit storage (1.2 core) feature bits. A device below
    /// the version a struct became core reports none of its bits (the extensions are not probed: every target is 1.2+).
    /// </summary>
    /// <param name="physical">The physical device.</param>
    /// <param name="apiVersion">Its API version.</param>
    /// <returns>The supported bits.</returns>
    private static unsafe VulkanNumericFeatures ProbeNumericFeatures(nint physical, uint apiVersion)
    {
        bool v11 = VkApiMajor(apiVersion) > 1u || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) >= 1u);
        bool v12 = VkApiMajor(apiVersion) > 1u || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) >= 2u);
        if (!v11) return default;
        try
        {
            VkPhysicalDevice16BitStorageFeatures s16 = default;
            s16.sType = VkStructureType.PhysicalDevice16BitStorageFeatures;
            VkPhysicalDeviceShaderFloat16Int8Features f16i8 = default;
            f16i8.sType = VkStructureType.PhysicalDeviceShaderFloat16Int8Features;
            VkPhysicalDevice8BitStorageFeatures s8 = default;
            s8.sType = VkStructureType.PhysicalDevice8BitStorageFeatures;
            if (v12)
            {
                s16.pNext = (nint)(&f16i8);
                f16i8.pNext = (nint)(&s8);
            }

            VkPhysicalDeviceFeatures2 features2 = default;
            features2.sType = VkStructureType.PhysicalDeviceFeatures2;
            features2.pNext = (nint)(&s16);
            VulkanApi.vkGetPhysicalDeviceFeatures2(physical, ref features2);

            return new VulkanNumericFeatures(
                StorageBuffer16BitAccess: s16.storageBuffer16BitAccess != 0,
                UniformAndStorageBuffer16BitAccess: s16.uniformAndStorageBuffer16BitAccess != 0,
                StoragePushConstant16: s16.storagePushConstant16 != 0,
                ShaderFloat16: v12 && f16i8.shaderFloat16 != 0,
                ShaderInt8: v12 && f16i8.shaderInt8 != 0,
                StorageBuffer8BitAccess: v12 && s8.storageBuffer8BitAccess != 0,
                UniformAndStorageBuffer8BitAccess: v12 && s8.uniformAndStorageBuffer8BitAccess != 0,
                StoragePushConstant8: v12 && s8.storagePushConstant8 != 0);
        }
        catch
        {
            // Same defensive posture as the other probes: an unusable answer enables nothing.
            return default;
        }
    }

    private static unsafe void ProbeIntegerDotProduct(
        nint physical, uint apiVersion, out bool hasIntegerDotProduct)
    {
        hasIntegerDotProduct = false;

        // vkGetPhysicalDeviceFeatures2 is core in Vulkan 1.1.
        if (VkApiMajor(apiVersion) < 1u || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) < 1u))
            return;

        try
        {
            // On a Vulkan 1.2 driver the feature lives behind the extension;
            // on 1.3 it is core. Accept either: a 1.3+ device, or a device
            // that advertises the extension string.
            bool core13 = VkApiMajor(apiVersion) > 1u
                || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) >= 3u);
            if (!core13 && !HasDeviceExtension(physical, "VK_KHR_shader_integer_dot_product"u8))
                return;

            VkPhysicalDeviceShaderIntegerDotProductFeatures dotFeatures = default;
            dotFeatures.sType = VkStructureType.PhysicalDeviceShaderIntegerDotProductFeatures;

            VkPhysicalDeviceFeatures2 features2 = default;
            features2.sType = VkStructureType.PhysicalDeviceFeatures2;
            features2.pNext = (nint)(&dotFeatures);

            VulkanApi.vkGetPhysicalDeviceFeatures2(physical, ref features2);

            hasIntegerDotProduct = dotFeatures.shaderIntegerDotProduct != 0;
        }
        catch
        {
            // Loader/driver returned garbage — disable the feature; callers
            // fall back to the F32-in Q8_0 GEMV. Mirrors the coopmat /
            // external-memory probe's defensive posture.
            hasIntegerDotProduct = false;
        }
    }

    /// <summary>
    /// Probes <c>VK_EXT_subgroup_size_control</c> (Vulkan 1.3 core). Reads
    /// <c>VkPhysicalDeviceSubgroupSizeControlProperties</c> (min/max subgroup
    /// size + the stages that accept a required size) via
    /// <c>vkGetPhysicalDeviceProperties2</c> and the
    /// <c>subgroupSizeControl</c>/<c>computeFullSubgroups</c> feature bits via
    /// <c>vkGetPhysicalDeviceFeatures2</c>. Support is declared when the device
    /// reports a valid subgroup-size range AND the compute stage accepts a
    /// required size — that is exactly what a per-kernel wave32 pin (with
    /// REQUIRE_FULL_SUBGROUPS) needs, and what llama.cpp keys off. The feature
    /// bits are read for completeness but are NOT part of the gate (they are
    /// unreliable on a 1.3-core feature under a 1.2 instance — see the remarks on
    /// <see cref="HasSubgroupSizeControl"/>); the features are still enabled at
    /// device create. Like the integer-dot probe, accepts a 1.3+ core device or
    /// one that advertises the extension string. Safe on older drivers: returns
    /// <c>false</c> + zero sizes without throwing.
    /// </summary>
    private static unsafe void ProbeSubgroupSizeControl(
        nint physical, uint apiVersion,
        out bool hasSubgroupSizeControl, out uint minSubgroupSize,
        out uint maxSubgroupSize, out uint requiredSubgroupSizeStages)
    {
        hasSubgroupSizeControl = false;
        minSubgroupSize = 0;
        maxSubgroupSize = 0;
        requiredSubgroupSizeStages = 0;

        // vkGetPhysicalDeviceProperties2 / Features2 are core in Vulkan 1.1.
        if (VkApiMajor(apiVersion) < 1u || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) < 1u))
            return;

        try
        {
            // Core in Vulkan 1.3; on 1.1/1.2 the extension must be advertised.
            bool core13 = VkApiMajor(apiVersion) > 1u
                || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) >= 3u);
            bool hasExt = HasDeviceExtension(physical, "VK_EXT_subgroup_size_control"u8);
            if (!core13 && !hasExt)
                return;

            // Read the feature bits for completeness. NOTE: these are advisory —
            // when the feature was promoted to Vulkan 1.3 core, some loader/driver
            // combinations only populate the promoted *feature* struct when the
            // INSTANCE was created at apiVersion >= 1.3 (our instance requests
            // 1.2). The *properties* struct (below) is keyed off the EXT and is
            // populated reliably. We therefore gate support on the properties +
            // the compute stage being in requiredSubgroupSizeStages, which is
            // exactly what enabling a per-pipeline required size needs, and what
            // llama.cpp keys off. The features are still enabled at device
            // create; vkCreateDevice would fail if the driver could not honour
            // them (it does not on gfx1151).
            VkPhysicalDeviceSubgroupSizeControlFeatures sscFeatures = default;
            sscFeatures.sType = VkStructureType.PhysicalDeviceSubgroupSizeControlFeatures;

            VkPhysicalDeviceFeatures2 features2 = default;
            features2.sType = VkStructureType.PhysicalDeviceFeatures2;
            features2.pNext = (nint)(&sscFeatures);

            VulkanApi.vkGetPhysicalDeviceFeatures2(physical, ref features2);

            // Properties — min/max size and which stages accept a required size.
            VkPhysicalDeviceSubgroupSizeControlProperties sscProps = default;
            sscProps.sType = VkStructureType.PhysicalDeviceSubgroupSizeControlProperties;

            VkPhysicalDeviceProperties2 props2 = default;
            props2.sType = VkStructureType.PhysicalDeviceProperties2;
            props2.pNext = (nint)(&sscProps);

            VulkanApi.vkGetPhysicalDeviceProperties2(physical, ref props2);

            // Defensive: a driver reporting a degenerate range is unusable.
            if (sscProps.minSubgroupSize == 0 || sscProps.maxSubgroupSize == 0
                || sscProps.minSubgroupSize > sscProps.maxSubgroupSize)
                return;

            // Require the COMPUTE stage to accept a required subgroup size — the
            // MMVQ decode pipelines are compute. Without this bit a per-pipeline
            // pin is illegal and vkCreateComputePipelines would fail.
            if ((sscProps.requiredSubgroupSizeStages & VkShaderStageFlags.Compute) == 0)
                return;

            minSubgroupSize = sscProps.minSubgroupSize;
            maxSubgroupSize = sscProps.maxSubgroupSize;
            requiredSubgroupSizeStages = sscProps.requiredSubgroupSizeStages;
            hasSubgroupSizeControl = true;
        }
        catch
        {
            // Loader/driver returned garbage — disable; callers fall back to the
            // default (unset) subgroup size. Mirrors the other probes' posture.
            hasSubgroupSizeControl = false;
            minSubgroupSize = 0;
            maxSubgroupSize = 0;
            requiredSubgroupSizeStages = 0;
        }
    }

    /// <summary>
    /// Probes <c>VK_KHR_external_semaphore</c> + <c>VK_KHR_external_semaphore_win32</c>
    /// support. Both must be advertised for the Vulkan→CUDA Win32-handle handoff;
    /// the extensions carry no feature bit, so presence in the device extension
    /// list is sufficient. Windows-only (the win32 extension does not exist on
    /// other platforms). Safe on Vulkan 1.0 / non-Windows: returns <c>false</c>
    /// and callers fall back to the fence-serialized handoff.
    /// </summary>
    private static unsafe void ProbeExternalSemaphoreWin32(
        nint physical, uint apiVersion, out bool hasExternalSemaphoreWin32)
    {
        hasExternalSemaphoreWin32 = false;

        // The win32 export handle type only exists on Windows.
        if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            return;

        // VK_KHR_external_semaphore is core in Vulkan 1.1; the win32 companion
        // requires it. Gate on the reported API version.
        if (VkApiMajor(apiVersion) < 1u || (VkApiMajor(apiVersion) == 1u && VkApiMinor(apiVersion) < 1u))
            return;

        try
        {
            hasExternalSemaphoreWin32 =
                HasDeviceExtension(physical, "VK_KHR_external_semaphore"u8) &&
                HasDeviceExtension(physical, "VK_KHR_external_semaphore_win32"u8);
        }
        catch
        {
            hasExternalSemaphoreWin32 = false;
        }
    }

    /// <summary>
    /// Returns <c>true</c> when <paramref name="physical"/> advertises the
    /// given device extension. <paramref name="name"/> must be the
    /// NUL-terminated UTF-8 extension name (e.g. <c>"VK_KHR_cooperative_matrix\0"u8</c>).
    /// </summary>
    private static unsafe bool HasDeviceExtension(nint physical, ReadOnlySpan<byte> name)
    {
        uint count = 0;
        VulkanApi.vkEnumerateDeviceExtensionProperties(physical, 0, ref count, 0);
        if (count == 0) return false;

        // VkExtensionProperties = char extensionName[256] + uint specVersion.
        // Total stride 260 bytes per entry. Allocate from unmanaged memory —
        // safer than a large stackalloc when count is driver-dependent.
        const int entrySize = 256 + 4;
        nint ptr = (nint)NativeMemory.Alloc((nuint)entrySize * count);
        try
        {
            int r = VulkanApi.vkEnumerateDeviceExtensionProperties(physical, 0, ref count, ptr);
            if (r < 0) return false;

            byte* p = (byte*)ptr;
            for (uint i = 0; i < count; i++)
            {
                byte* entry = p + (nint)i * entrySize;
                if (EqualsUtf8CString(entry, name))
                    return true;
            }
            return false;
        }
        finally
        {
            NativeMemory.Free((void*)ptr);
        }
    }

    /// <summary>
    /// Compares a NUL-terminated C string at <paramref name="p"/> against a
    /// NUL-terminated <paramref name="needle"/> span. Returns true on exact
    /// match (including matching NULs).
    /// </summary>
    private static unsafe bool EqualsUtf8CString(byte* p, ReadOnlySpan<byte> needle)
    {
        for (int i = 0; i < needle.Length; i++)
        {
            if (p[i] != needle[i]) return false;
            if (needle[i] == 0) return true;
        }
        return p[needle.Length] == 0;
    }

    // Vendor IDs are PCI SIG assignments. 0x10DE=NVIDIA, 0x1002=AMD, 0x8086=Intel, 0x13B5=ARM, 0x5143=Qualcomm.
    private static int ScoreDevice(int deviceType, uint vendorId)
    {
        int typeScore = deviceType switch
        {
            VkPhysicalDeviceType.DiscreteGpu => 1000,
            VkPhysicalDeviceType.IntegratedGpu => 500,
            VkPhysicalDeviceType.VirtualGpu => 100,
            _ => 0,
        };
        int vendorScore = vendorId switch
        {
            0x10DE => 20, // NVIDIA
            0x1002 => 20, // AMD
            0x8086 => 10, // Intel — lower preference when a dGPU is also present
            _ => 5,
        };
        return typeScore + vendorScore;
    }

    private static unsafe string ReadDeviceName(VkPhysicalDeviceProperties props)
    {
        byte* p = props.deviceName;
        int len = 0;
        while (len < 256 && p[len] != 0) len++;
        return Encoding.UTF8.GetString(p, len);
    }

    private static uint SelectComputeQueueFamily(nint physical)
    {
        uint count = 0;
        VulkanApi.vkGetPhysicalDeviceQueueFamilyProperties(physical, ref count, null);
        if (count == 0)
            throw new VulkanException(-3, "Physical device reports zero queue families.");

        var families = new VkQueueFamilyProperties[count];
        VulkanApi.vkGetPhysicalDeviceQueueFamilyProperties(physical, ref count, families);

        // Pick the first family that supports COMPUTE. A dedicated compute-only
        // queue (compute without graphics) is nice-to-have but not required for
        // this scaffold.
        for (uint i = 0; i < count; i++)
        {
            if ((families[i].queueFlags & VkQueueFlags.Compute) != 0)
                return i;
        }
        throw new VulkanException(-3, "No queue family with COMPUTE capability.");
    }

    private static unsafe nint CreateLogicalDevice(
        nint physical, uint queueFamily,
        bool enableCoopmat, bool enableExternalMemoryHost, bool enableIntegerDotProduct,
        bool enableSubgroupSizeControl, bool enableExternalSemaphoreWin32, bool enableShaderInfoAmd,
        bool enablePipelineExecutableProperties, VulkanNumericFeatures numeric, bool enableExternalMemoryWin32 = false)
    {
        float priority = 1.0f;

        var qci = new VkDeviceQueueCreateInfo
        {
            sType = VkStructureType.DeviceQueueCreateInfo,
            queueFamilyIndex = queueFamily,
            queueCount = 1,
            pQueuePriorities = (nint)(&priority),
        };

        VkDeviceCreateInfo ci = default;
        ci.sType = VkStructureType.DeviceCreateInfo;
        ci.queueCreateInfoCount = 1;
        ci.pQueueCreateInfos = (nint)(&qci);
        // pEnabledFeatures is deliberately left null — in particular
        // `robustBufferAccess` stays OFF (issue #361 considered enabling it as
        // defence in depth and decided against): (a) it taxes every SSBO access
        // on some drivers, on the hot inference path; (b) it turns genuine
        // sizing bugs into silent clamps instead of loud faults, the exact
        // failure mode this project's verification history argues against.
        // In-range access is instead guaranteed allocation-side: every packed
        // upload is rounded up to a 4-byte multiple
        // (VulkanWeights.AllocateAndUploadPacked) so the uint-funnel shaders'
        // final read is always inside the buffer.

        // Stack-buffer for the (small) extension-name table. VK_KHR_external_memory
        // is a hard dependency of VK_EXT_external_memory_host and is core in 1.1,
        // but conservatively we enable both extension names explicitly — drivers
        // that promoted the symbol to core ignore the duplicate.
        ReadOnlySpan<byte> coopmatName = "VK_KHR_cooperative_matrix\0"u8;
        ReadOnlySpan<byte> extMemHostName = "VK_EXT_external_memory_host\0"u8;
        ReadOnlySpan<byte> extMemName = "VK_KHR_external_memory\0"u8;
        ReadOnlySpan<byte> intDotName = "VK_KHR_shader_integer_dot_product\0"u8;
        ReadOnlySpan<byte> sscName = "VK_EXT_subgroup_size_control\0"u8;
        ReadOnlySpan<byte> extSemName = "VK_KHR_external_semaphore\0"u8;
        ReadOnlySpan<byte> extSemWin32Name = "VK_KHR_external_semaphore_win32\0"u8;
        ReadOnlySpan<byte> shaderInfoAmdName = "VK_AMD_shader_info\0"u8;
        ReadOnlySpan<byte> pipeExecName = "VK_KHR_pipeline_executable_properties\0"u8;
        ReadOnlySpan<byte> extMemWin32Name = "VK_KHR_external_memory_win32\0"u8;

        // Pack name bytes + pointer array onto the stack. Worst case all eight
        // extension names are enabled at once (coopmat, external-memory ×2,
        // integer-dot-product, subgroup-size-control, external-semaphore ×2,
        // shader-info-amd). The integer-dot-product and subgroup-size-control
        // strings are harmless to name even on a 1.3 driver where they are
        // core — drivers ignore the duplicate, same as the external-memory/
        // semaphore names below.
        byte* nameBytes = stackalloc byte[
            coopmatName.Length + extMemHostName.Length + extMemName.Length
            + intDotName.Length + sscName.Length
            + extSemName.Length + extSemWin32Name.Length + shaderInfoAmdName.Length
            + pipeExecName.Length + extMemWin32Name.Length];
        nint* namePtrs = stackalloc nint[11];
        int nameOffset = 0;
        uint extCount = 0;

        if (enableCoopmat)
        {
            for (int i = 0; i < coopmatName.Length; i++) nameBytes[nameOffset + i] = coopmatName[i];
            namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
            nameOffset += coopmatName.Length;
        }

        if (enableExternalSemaphoreWin32)
        {
            // VK_KHR_external_semaphore is core in 1.1 but, like external_memory,
            // some drivers (amdvlk) require it named explicitly when the
            // VkExportSemaphoreCreateInfo pNext struct is used. Enable both names.
            for (int i = 0; i < extSemName.Length; i++) nameBytes[nameOffset + i] = extSemName[i];
            namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
            nameOffset += extSemName.Length;

            for (int i = 0; i < extSemWin32Name.Length; i++) nameBytes[nameOffset + i] = extSemWin32Name[i];
            namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
            nameOffset += extSemWin32Name.Length;
        }

        if (enableExternalMemoryHost)
        {
            // VK_KHR_external_memory is core in Vulkan 1.1 so the driver
            // typically does not require us to name it here, but spec is
            // explicit that the bit type's home extension must be in the
            // enabled-extension list when external-memory pNext structs are
            // used at allocation time. Mesa radv tolerates omitting it;
            // amdvlk is stricter. Enable both — costs one extra string pointer.
            for (int i = 0; i < extMemName.Length; i++) nameBytes[nameOffset + i] = extMemName[i];
            namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
            nameOffset += extMemName.Length;

            for (int i = 0; i < extMemHostName.Length; i++) nameBytes[nameOffset + i] = extMemHostName[i];
            namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
            nameOffset += extMemHostName.Length;
        }

        if (enableIntegerDotProduct)
        {
            for (int i = 0; i < intDotName.Length; i++) nameBytes[nameOffset + i] = intDotName[i];
            namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
            nameOffset += intDotName.Length;
        }

        if (enableSubgroupSizeControl)
        {
            for (int i = 0; i < sscName.Length; i++) nameBytes[nameOffset + i] = sscName[i];
            namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
            nameOffset += sscName.Length;
        }

        if (enableShaderInfoAmd)
        {
            for (int i = 0; i < shaderInfoAmdName.Length; i++) nameBytes[nameOffset + i] = shaderInfoAmdName[i];
            namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
            nameOffset += shaderInfoAmdName.Length;
        }

        if (enablePipelineExecutableProperties)
        {
            for (int i = 0; i < pipeExecName.Length; i++) nameBytes[nameOffset + i] = pipeExecName[i];
            namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
            nameOffset += pipeExecName.Length;
        }

        if (enableExternalMemoryWin32)
        {
            // #1304: VK_KHR_external_memory_win32 depends on VK_KHR_external_memory; name it too unless the host-pointer block did.
            if (!enableExternalMemoryHost)
            {
                for (int i = 0; i < extMemName.Length; i++) nameBytes[nameOffset + i] = extMemName[i];
                namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
                nameOffset += extMemName.Length;
            }

            for (int i = 0; i < extMemWin32Name.Length; i++) nameBytes[nameOffset + i] = extMemWin32Name[i];
            namePtrs[extCount++] = (nint)(nameBytes + nameOffset);
            nameOffset += extMemWin32Name.Length;
        }

        // Feature structs chained through pNext on top of the extension enables:
        //  - VK_KHR_cooperative_matrix requires `cooperativeMatrix=VK_TRUE`.
        //  - VK_KHR_shader_integer_dot_product requires
        //    `shaderIntegerDotProduct=VK_TRUE`.
        // Both are chained when enabled (coopmat first, dot-product second).
        // No feature bits are needed for VK_EXT_external_memory_host.
        VkPhysicalDeviceCooperativeMatrixFeaturesKhr coopmatFeatures = default;
        VkPhysicalDeviceShaderIntegerDotProductFeatures dotFeatures = default;
        VkPhysicalDeviceSubgroupSizeControlFeatures sscFeatures = default;
        nint featureChain = 0;
        if (enableCoopmat)
        {
            coopmatFeatures.sType = VkStructureType.PhysicalDeviceCooperativeMatrixFeaturesKhr;
            coopmatFeatures.cooperativeMatrix = 1; // VK_TRUE
            coopmatFeatures.cooperativeMatrixRobustBufferAccess = 0;
            coopmatFeatures.pNext = featureChain;
            featureChain = (nint)(&coopmatFeatures);
        }
        if (enableIntegerDotProduct)
        {
            dotFeatures.sType = VkStructureType.PhysicalDeviceShaderIntegerDotProductFeatures;
            dotFeatures.shaderIntegerDotProduct = 1; // VK_TRUE
            dotFeatures.pNext = featureChain;
            featureChain = (nint)(&dotFeatures);
        }
        if (enableSubgroupSizeControl)
        {
            // Enable both bits: subgroupSizeControl lets a pipeline pin its
            // subgroup size; computeFullSubgroups lets us set the
            // REQUIRE_FULL_SUBGROUPS stage flag that pairs with the pin.
            sscFeatures.sType = VkStructureType.PhysicalDeviceSubgroupSizeControlFeatures;
            sscFeatures.subgroupSizeControl = 1;  // VK_TRUE
            sscFeatures.computeFullSubgroups = 1; // VK_TRUE
            sscFeatures.pNext = featureChain;
            featureChain = (nint)(&sscFeatures);
        }

        // Timeline semaphores (core 1.2) require `timelineSemaphore=VK_TRUE` enabled
        // at device create. We need them for the D3D12_FENCE export type CUDA imports
        // cross-vendor (Intel Vulkan → NVIDIA CUDA) — the OPAQUE_WIN32 binary form
        // fails import on that pairing. Enable alongside the external-semaphore-win32
        // path so the M3 handoff can create exportable timeline semaphores.
        VkPhysicalDeviceTimelineSemaphoreFeatures timelineFeatures = default;
        if (enableExternalSemaphoreWin32)
        {
            timelineFeatures.sType = VkStructureType.PhysicalDeviceTimelineSemaphoreFeatures;
            timelineFeatures.timelineSemaphore = 1; // VK_TRUE
            timelineFeatures.pNext = featureChain;
            featureChain = (nint)(&timelineFeatures);
        }

        // VK_KHR_pipeline_executable_properties requires `pipelineExecutableInfo`
        // enabled before vkGetPipelineExecutablePropertiesKHR may be called.
        // Diagnostic-only (issue #241) — enabling it does not change compilation.
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKhr pipeExecFeatures = default;
        if (enablePipelineExecutableProperties)
        {
            pipeExecFeatures.sType = VkStructureType.PhysicalDevicePipelineExecutablePropertiesFeaturesKhr;
            pipeExecFeatures.pipelineExecutableInfo = 1; // VK_TRUE
            pipeExecFeatures.pNext = featureChain;
            featureChain = (nint)(&pipeExecFeatures);
        }

        // Issue #374: enable every supported 16-bit / 8-bit storage and float16 / int8 bit (core structs, no extension names).
        VkPhysicalDevice16BitStorageFeatures s16 = default;
        if (numeric.Any16BitStorage)
        {
            s16.sType = VkStructureType.PhysicalDevice16BitStorageFeatures;
            s16.storageBuffer16BitAccess = numeric.StorageBuffer16BitAccess ? 1u : 0u;
            s16.uniformAndStorageBuffer16BitAccess = numeric.UniformAndStorageBuffer16BitAccess ? 1u : 0u;
            s16.storagePushConstant16 = numeric.StoragePushConstant16 ? 1u : 0u;
            s16.pNext = featureChain;
            featureChain = (nint)(&s16);
        }

        VkPhysicalDeviceShaderFloat16Int8Features f16i8 = default;
        if (numeric.ShaderFloat16 || numeric.ShaderInt8)
        {
            f16i8.sType = VkStructureType.PhysicalDeviceShaderFloat16Int8Features;
            f16i8.shaderFloat16 = numeric.ShaderFloat16 ? 1u : 0u;
            f16i8.shaderInt8 = numeric.ShaderInt8 ? 1u : 0u;
            f16i8.pNext = featureChain;
            featureChain = (nint)(&f16i8);
        }

        VkPhysicalDevice8BitStorageFeatures s8 = default;
        if (numeric.Any8BitStorage)
        {
            s8.sType = VkStructureType.PhysicalDevice8BitStorageFeatures;
            s8.storageBuffer8BitAccess = numeric.StorageBuffer8BitAccess ? 1u : 0u;
            s8.uniformAndStorageBuffer8BitAccess = numeric.UniformAndStorageBuffer8BitAccess ? 1u : 0u;
            s8.storagePushConstant8 = numeric.StoragePushConstant8 ? 1u : 0u;
            s8.pNext = featureChain;
            featureChain = (nint)(&s8);
        }

        ci.pNext = featureChain;

        // NOTE: with the validation layers enabled you may see a benign
        // VUID-VkDeviceCreateInfo-pNext-pNext "unexpected VkStructureType" naming a
        // VkPipelineShaderStageRequiredSubgroupSizeCreateInfo in this chain. It is a
        // validation false-positive: the chained struct is VkPhysicalDeviceSubgroupSizeControl-
        // Features and its runtime sType is correct (1000225001, verified). The layer
        // mis-attributes it because we deliberately request a 1.2 instance while using the
        // (1.3-core) subgroup-size-control feature via its EXT alias. The driver accepts it
        // and the wave32 required-subgroup-size pins work. Not a real bug; do not "fix".

        if (extCount > 0)
        {
            ci.enabledExtensionCount = extCount;
            ci.ppEnabledExtensionNames = (nint)namePtrs;
        }

        VulkanApi.vkCreateDevice(physical, ci, 0, out nint dev)
            .ThrowOnError("vkCreateDevice");
        return dev;
    }

    // ────────────────────────────────────────────────────────────────
    // Buffer & memory helpers
    // ────────────────────────────────────────────────────────────────

    /// <summary>
    /// Device-owned buffer + backing memory. Caller owns the <see cref="IDisposable"/>.
    /// </summary>
    /// <remarks>
    /// A <see cref="Buffer"/> may wrap either a driver-allocated
    /// <c>VkDeviceMemory</c> (the default path produced by
    /// <see cref="VulkanDevice.Allocate(long)"/> and
    /// <see cref="VulkanDevice.AllocateDeviceLocal"/>) <i>or</i> a host-imported
    /// allocation backed by an mmap'd file (produced by
    /// <see cref="HostVisibleBuffer.TryCreate"/> and exposed through
    /// <see cref="VulkanDevice.TryWrapHostVisible"/>). Downstream kernel
    /// code reads only <see cref="Handle"/>; the distinction matters
    /// for lifetime — in the host-imported case <see cref="Dispose"/>
    /// frees the import but does NOT touch the underlying mmap (the
    /// <c>GgufFile</c> owns that).
    /// </remarks>
    public sealed class Buffer : IDisposable
    {
        private readonly VulkanDevice _device;
        private nint _buffer;
        private nint _memory;
        private readonly HostVisibleBuffer? _hostImport;

        /// <summary>Buffer size in bytes.</summary>
        public long Size { get; }

        /// <summary>Underlying <c>VkBuffer</c> handle.</summary>
        public nint Handle => _buffer;

        /// <summary>
        /// True when this buffer wraps an mmap'd host pointer via
        /// <c>VK_EXT_external_memory_host</c> — disposal frees the Vulkan
        /// import but the underlying pages outlive it.
        /// </summary>
        public bool IsHostImported => _hostImport is not null;

        /// <summary>
        /// True when this buffer's memory is <c>HOST_VISIBLE</c> and can be mapped with
        /// <c>vkMapMemory</c> directly. Host-visible allocations and UMA device-local types are
        /// mappable; a <em>strictly</em> <c>DEVICE_LOCAL</c> type on a discrete GPU is NOT — host
        /// readback/upload to such a buffer must stage through a host-visible buffer +
        /// <c>vkCmdCopyBuffer</c> (see <see cref="VulkanDevice.Download"/> /
        /// <see cref="VulkanDevice.UploadToDeviceLocal"/>). On UMA parts (Strix Halo iGPU, Intel Arc)
        /// device-local is typically host-visible too, so the direct map fast-path applies.
        /// </summary>
        public bool IsHostVisible { get; }

        /// <summary>
        /// True when the backing memory type is <c>HOST_CACHED</c> (or wraps ordinary host pages), so host reads go through the CPU
        /// cache. A host-visible buffer that is NOT cached is write-combined on AMD/Windows: reading it back costs ~5 ms per MB (#2517,
        /// #2523). Anything the host reads per token must come from <see cref="VulkanDevice.AllocateHostReadback"/>.
        /// </summary>
        public bool IsHostCached { get; internal set; }

        // Heap index and the ACTUAL allocated size (VkMemoryRequirements.size, which
        // can exceed the requested Size), so disposal decrements exactly what
        // AllocateInternal added to the per-heap accounting.
        private readonly uint _heapIndex;
        private readonly long _allocatedBytes;

        /// <summary>Bytes this buffer added to the device's live-byte accounting (<c>VkMemoryRequirements.size</c>); 0 for a sub-buffer of a slab or an imported host range.</summary>
        internal long AllocatedBytes => _allocatedBytes;

        // Sub-allocation (#1174): a buffer bound into another buffer's memory (a VulkanWeightArena slab)
        // releases its slab reference instead of freeing memory; a slab frees its memory when the last
        // reference (the arena's own, plus one per sub-buffer) goes.
        private readonly Buffer? _slab;
        private int _slabRefs;

        internal Buffer(VulkanDevice device, nint buffer, nint memory, long size, bool hostVisible,
            uint heapIndex = 0, long allocatedBytes = 0, uint typeIndex = uint.MaxValue)
        {
            _device = device;
            _buffer = buffer;
            _memory = memory;
            Size = size;
            _hostImport = null;
            IsHostVisible = hostVisible;
            _heapIndex = heapIndex;
            _allocatedBytes = allocatedBytes;
            TypeIndex = typeIndex;
        }

        /// <summary>A sub-buffer: <paramref name="buffer"/> is bound to <paramref name="slab"/>'s memory at <paramref name="memoryOffset"/>.</summary>
        internal Buffer(VulkanDevice device, nint buffer, Buffer slab, long memoryOffset, long size)
        {
            _device = device;
            _buffer = buffer;
            _memory = slab._memory;
            Size = size;
            MemoryOffset = memoryOffset;
            TypeIndex = slab.TypeIndex;
            _slab = slab;

            // Never mapped directly: two sub-buffers of one slab share a VkDeviceMemory, which can only be
            // mapped once, and a map at offset 0 would address the slab, not this buffer. Upload/Download stage instead.
            IsHostVisible = false;
            slab.AddSlabRef();
        }

        /// <summary>Memory type of the backing allocation; <see cref="uint.MaxValue"/> when unknown (imports).</summary>
        internal uint TypeIndex { get; }

        /// <summary>Runs once after this buffer's memory is freed (e.g. releases the D3D12 heap an imported allocation was backed by).</summary>
        internal Action? FreeHook { get; set; }

        /// <summary>Byte offset of this buffer inside <see cref="Memory"/>; non-zero only for a sub-allocated buffer.</summary>
        public long MemoryOffset { get; }

        /// <summary>True when this buffer is bound into a shared slab (<see cref="VulkanWeightArena"/>).</summary>
        internal bool IsSubAllocated => _slab is not null;

        internal void AddSlabRef() => Interlocked.Increment(ref _slabRefs);

        internal void ReleaseSlabRef()
        {
            if (Interlocked.Decrement(ref _slabRefs) == 0) Dispose();
        }

        internal Buffer(VulkanDevice device, HostVisibleBuffer hostImport)
        {
            _device = device;
            _buffer = hostImport.Handle;
            _memory = hostImport.Memory;
            Size = hostImport.Size;
            _hostImport = hostImport;
            IsHostVisible = true; // wraps host pages — mappable by construction
            IsHostCached = true;  // ordinary host pages
        }

        /// <summary>Underlying <c>VkDeviceMemory</c> handle.</summary>
        public nint Memory => _memory;

        /// <inheritdoc/>
        public void Dispose()
        {
            // #2143: a buffer disposed after its device (a pooled recurrent checkpoint or state cache released late) must not call vk* on the
            // destroyed, zeroed device handle (undefined behaviour); vkDestroyDevice already released its memory. Drop the handles. This covers a
            // host import too (its VkBuffer / VkDeviceMemory are device objects; the host pages belong to the caller's mapping, not to us).
            // The check is repeated under the read lock around each vk* call (TOCTOU against a concurrent VulkanDevice.Dispose, which zeroes the
            // handle under the write lock).
            if (_device._device == 0)
            {
                _hostImport?.Dispose();   // guarded the same way: marks it disposed, no vk* call
                _buffer = 0;
                _memory = 0;
                return;
            }
            if (_slab is not null)
            {
                if (_buffer == 0) return;
                s_lifecycleLock.EnterReadLock();
                try
                {
                    if (_device._device != 0)
                    {
                        _device.RecordBufferDestroyed(_buffer);
                        VulkanApi.vkDestroyBuffer(_device._device, _buffer, 0);
                    }
                    _buffer = 0;
                    _memory = 0;
                }
                finally
                {
                    s_lifecycleLock.ExitReadLock();
                }
                _slab.ReleaseSlabRef();
                return;
            }

            if (_hostImport is not null)
            {
                // The import wrapper owns lifetime — destroying the buffer +
                // freeing the memory go through its Dispose, which takes its
                // own #369 read lock (see HostVisibleBuffer.Dispose). Called
                // outside any lock here so we don't nest an EnterReadLock
                // inside another (ReaderWriterLockSlim is NoRecursion —
                // that would throw). Clear our local copies so we don't
                // double-free.
                _device.RecordBufferDestroyed(_buffer);
                _hostImport.Dispose();
                _buffer = 0;
                _memory = 0;
                return;
            }

            // #369: shared READ lock around the leaf vk* calls only — see
            // s_lifecycleLock's doc comment. Scoped tightly (not around the
            // whole method) so it never nests with another read/write
            // acquisition elsewhere in this Dispose.
            s_lifecycleLock.EnterReadLock();
            try
            {
                bool alive = _device._device != 0;   // re-checked under the lock: VulkanDevice.Dispose zeroes it under the write lock
                if (_buffer != 0)
                {
                    if (alive)
                    {
                        _device.RecordBufferDestroyed(_buffer);
                        VulkanApi.vkDestroyBuffer(_device._device, _buffer, 0);
                    }
                    _buffer = 0;
                }
                if (_memory != 0)
                {
                    if (alive) VulkanApi.vkFreeMemory(_device._device, _memory, 0);
                    _memory = 0;
                    if (_allocatedBytes != 0)
                    {
                        Interlocked.Add(ref _device._liveBytesByHeap[_heapIndex], -_allocatedBytes);
                        Interlocked.Decrement(ref _device._liveCountByHeap[_heapIndex]);
                    }
                }
            }
            finally
            {
                s_lifecycleLock.ExitReadLock();
            }

            var hook = FreeHook;
            FreeHook = null;
            hook?.Invoke();
        }
    }

    /// <summary>
    /// Allocates a storage buffer of <paramref name="bytes"/> bytes backed by
    /// host-visible, host-coherent device memory. The returned buffer can be
    /// mapped directly from the host — use for activations / scratch the
    /// forward pass reads/writes from the host between kernel launches.
    /// </summary>
    public Buffer Allocate(long bytes) => AllocateInternal(bytes, deviceLocal: false);

    /// <summary>
    /// Allocates a host-visible storage buffer optimised for per-token CPU
    /// readback (e.g. the logits buffer): prefers a memory type that is also
    /// <c>HOST_CACHED</c> so host reads go through the CPU cache hierarchy.
    /// The default host-visible type on AMD/Windows is write-combined
    /// (uncached) — CPU reads from it run at &lt;1 GB/s, which cost ~0.4 ms
    /// per decoded token on a 49k-vocab logits row (issue #143). Falls back
    /// to the plain host-visible type when no cached type exists.
    /// </summary>
    public Buffer AllocateHostReadback(long bytes)
        => AllocateInternal(bytes, deviceLocal: false, preferHostCached: true);

    /// <summary>
    /// Allocates a storage buffer of <paramref name="bytes"/> bytes backed by
    /// device-local memory. The buffer is <b>not</b> host-mappable; use this
    /// for immutable weights and the KV cache, populating the contents via
    /// <see cref="UploadToDeviceLocal"/> (weights) or <c>vkCmdCopyBuffer</c>
    /// between a host-visible source and this device-local destination
    /// (KV cache update path).
    /// </summary>
    /// <remarks>
    /// On discrete GPUs this puts the data in VRAM — reads from a compute
    /// shader hit the driver's native tiled layout rather than going over
    /// PCIe / DF at host-memory bandwidth. On UMA parts (iGPU, APU) the
    /// bytes still physically sit in shared DDR, but the driver picks a
    /// swizzled storage layout that reads significantly faster from a
    /// compute shader than host-coherent linear memory. Always measure.
    /// </remarks>
    public Buffer AllocateDeviceLocal(long bytes) => AllocateInternal(bytes, deviceLocal: true);

    /// <summary>
    /// Attempts to wrap an mmap'd host pointer (e.g. a GGUF tensor's offset
    /// inside <c>GgufFile.DataBasePointer</c>) in a <see cref="Buffer"/>
    /// backed by imported host memory via <c>VK_EXT_external_memory_host</c>.
    /// Returns <c>null</c> when the device does not advertise the extension,
    /// when the alignment math can't be satisfied, or when the driver rejects
    /// the import — callers must always have a staging-copy fallback ready.
    /// </summary>
    /// <param name="hostPointer">Host pointer to the buffer's logical first byte.</param>
    /// <param name="size">Logical buffer size in bytes.</param>
    /// <returns>The wrapped buffer, or <c>null</c> when zero-copy import is not possible.</returns>
    /// <remarks>
    /// On a unified-memory APU (Strix Halo, Apple Silicon, Intel iGPU) the
    /// returned <see cref="Buffer.Handle"/> reads the same DDR pages the host
    /// mmap exposes — no staging copy, no double-counting of physical RAM.
    /// On a discrete GPU the extension is still useful (e.g. NVIDIA exposes
    /// it via PCIe BAR) but the win is smaller. <see cref="Buffer.Dispose"/>
    /// destroys the import; the underlying <c>MemoryMappedFile</c> is the
    /// caller's responsibility.
    /// </remarks>
    public Buffer? TryWrapHostVisible(nint hostPointer, long size)
    {
        // Same 32-bit shader-offset ceiling as AllocateInternal: a zero-copy import is
        // still bound with VK_WHOLE_SIZE, so it must fit maxStorageBufferRange.
        ThrowIfExceedsStorageBufferRange(size, MaxStorageBufferRange);
        var import = HostVisibleBuffer.TryCreate(this, hostPointer, size);
        if (s_memTrace)
            Console.Error.WriteLine($"[vulkan-mem] import {size} B {(import is null ? "refused" : "ok")} at {TraceSite()}");
        return import is null ? null : new Buffer(this, import);
    }

    // ── #1304: shared D3D12 heap import (VK_KHR_external_memory_win32) ──────────────────────────────

    /// <summary><c>VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP_BIT</c>.</summary>
    internal const uint ExternalMemoryHandleD3D12Heap = 0x20;

    // Correct sType values (VkStructureType.ExternalMemoryBufferCreateInfo in VulkanStructs.cs holds 1000072002, which is
    // EXPORT_MEMORY_ALLOCATE_INFO; the buffer struct is 1000072000 - filed separately, not touched here).
    private const int StructExternalMemoryBufferCreateInfo = 1000072000;
    private const int StructImportMemoryWin32HandleInfoKhr = 1000073000;
    private const int StructMemoryWin32HandlePropertiesKhr = 1000073002;

    [StructLayout(LayoutKind.Sequential)]
    private struct VkMemoryWin32HandlePropertiesKhr
    {
        public int sType;
        public nint pNext;
        public uint memoryTypeBits;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct VkImportMemoryWin32HandleInfoKhr
    {
        public int sType;
        public nint pNext;
        public uint handleType;
        public nint handle;
        public nint name;
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int VkGetMemoryWin32HandlePropertiesKHR(
        nint device, uint handleType, nint handle, ref VkMemoryWin32HandlePropertiesKhr pProperties);

    /// <summary>
    /// Imports a shared D3D12 heap (a Win32 handle from <c>ID3D12Device::CreateSharedHandle</c>) as one device allocation and
    /// returns a whole-heap slab buffer bound to it; weight tensors are carved from it as sub-buffers like a
    /// <see cref="VulkanWeightArena"/> slab (#1304). Only a strictly device-local memory type is accepted: the point of the
    /// route is that the weights end up in the same memory a plain <see cref="AllocateDeviceLocal"/> would use.
    /// </summary>
    /// <param name="sharedHandle">Win32 handle of the D3D12 heap. The caller keeps ownership and closes it after the import.</param>
    /// <param name="bytes">Heap size in bytes (must match the D3D12 heap).</param>
    /// <param name="reason">Why the import was refused, when it returns null.</param>
    /// <returns>The slab buffer, or null when the driver refused the import.</returns>
    internal unsafe Buffer? TryImportD3D12Heap(nint sharedHandle, long bytes, out string reason)
    {
        reason = string.Empty;
        if (!HasExternalMemoryWin32) { reason = "no_external_memory_win32"; return null; }
        nint fn = VulkanApi.vkGetDeviceProcAddr(_device, "vkGetMemoryWin32HandlePropertiesKHR");
        if (fn == 0) { reason = "no_handle_properties_proc"; return null; }
        var getProps = Marshal.GetDelegateForFunctionPointer<VkGetMemoryWin32HandlePropertiesKHR>(fn);

        s_lifecycleLock.EnterReadLock();
        try
        {
            var ext = new VkExternalMemoryBufferCreateInfo
            {
                sType = StructExternalMemoryBufferCreateInfo,
                handleTypes = ExternalMemoryHandleD3D12Heap,
            };
            var bci = new VkBufferCreateInfo
            {
                sType = VkStructureType.BufferCreateInfo,
                pNext = (nint)(&ext),
                size = (ulong)bytes,
                usage = BufferUsage,
                sharingMode = VkSharingMode.Exclusive,
            };
            int cr = VulkanApi.vkCreateBuffer(_device, bci, 0, out nint buffer);
            if (cr < 0) { reason = $"vkCreateBuffer({cr})"; return null; }

            VulkanApi.vkGetBufferMemoryRequirements(_device, buffer, out var req);
            var props = new VkMemoryWin32HandlePropertiesKhr { sType = StructMemoryWin32HandlePropertiesKhr };
            int pr = getProps(_device, ExternalMemoryHandleD3D12Heap, sharedHandle, ref props);
            if (pr < 0 || (ulong)bytes < req.size)
            {
                VulkanApi.vkDestroyBuffer(_device, buffer, 0);
                reason = pr < 0 ? $"handle_properties({pr})" : "heap_smaller_than_requirements";
                return null;
            }

            uint bits = req.memoryTypeBits & props.memoryTypeBits;
            if (!TryFindMemoryType(bits, VkMemoryPropertyFlags.DeviceLocal, VkMemoryPropertyFlags.HostVisible, out uint typeIndex)
                && !TryFindMemoryType(bits, VkMemoryPropertyFlags.DeviceLocal, default, out typeIndex))
            {
                VulkanApi.vkDestroyBuffer(_device, buffer, 0);
                // #2490: an EMPTY intersection is not "the device has no device-local type" (the Intel Arc driver reports no
                // importable type for a D3D12 heap handle at all); report both masks so the two cases cannot be confused.
                reason = $"no_importable_device_local_type(buffer=0x{req.memoryTypeBits:X}, d3d12_heap_handle=0x{props.memoryTypeBits:X})";
                return null;
            }

            // #1994: the DirectStorage heaps are device-local weight memory too, so they honour the same synthetic limit as
            // AllocateInternal (DOTLLM_VULKAN_DEVICE_LOCAL_LIMIT_MIB / DOTLLM_VRAM_BUDGET_MB). Refusing here declines the tensor, which
            // then stages through AllocateDeviceLocal and its logged fallback ladder instead of silently passing the limit.
            if (_deviceLocalLimitBytes >= 0
                && Interlocked.Read(ref _liveBytesByHeap[HeapOfType(typeIndex)]) + (long)req.size > _deviceLocalLimitBytes)
            {
                VulkanApi.vkDestroyBuffer(_device, buffer, 0);
                reason = "device_local_limit";
                return null;
            }

            var import = new VkImportMemoryWin32HandleInfoKhr
            {
                sType = StructImportMemoryWin32HandleInfoKhr,
                handleType = ExternalMemoryHandleD3D12Heap,
                handle = sharedHandle,
            };
            var mai = new VkMemoryAllocateInfo
            {
                sType = VkStructureType.MemoryAllocateInfo,
                pNext = (nint)(&import),
                allocationSize = (ulong)bytes,
                memoryTypeIndex = typeIndex,
            };
            int ar = VulkanApi.vkAllocateMemory(_device, mai, 0, out nint memory);
            if (ar < 0)
            {
                VulkanApi.vkDestroyBuffer(_device, buffer, 0);
                reason = $"vkAllocateMemory({ar})";
                return null;
            }
            int br = VulkanApi.vkBindBufferMemory(_device, buffer, memory, 0);
            if (br < 0)
            {
                VulkanApi.vkFreeMemory(_device, memory, 0);
                VulkanApi.vkDestroyBuffer(_device, buffer, 0);
                reason = $"vkBindBufferMemory({br})";
                return null;
            }

            uint heap = HeapOfType(typeIndex);
            Interlocked.Add(ref _liveBytesByHeap[heap], bytes);
            Interlocked.Increment(ref _liveCountByHeap[heap]);
            return new Buffer(this, buffer, memory, bytes, hostVisible: false, heap, bytes, typeIndex);
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    // ── #2490: shared D3D12 committed-resource import (the Intel Arc route) ──────────────────────────

    /// <summary><c>VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT</c>.</summary>
    internal const uint ExternalMemoryHandleD3D12Resource = 0x40;

    private const int StructPhysicalDeviceExternalBufferInfo = 1000071002;
    private const int StructExternalBufferProperties = 1000071003;
    private const int StructMemoryDedicatedAllocateInfo = 1000127001;
    private const uint ExternalMemoryFeatureImportable = 0x4;

    [StructLayout(LayoutKind.Sequential)]
    private struct VkPhysicalDeviceExternalBufferInfo { public int sType; public nint pNext; public uint flags; public uint usage; public uint handleType; }

    [StructLayout(LayoutKind.Sequential)]
    private struct VkExternalBufferProperties { public int sType; public nint pNext; public uint features; public uint exportFromImported; public uint compatible; }

    [StructLayout(LayoutKind.Sequential)]
    private struct VkMemoryDedicatedAllocateInfo { public int sType; public nint pNext; public nint image; public nint buffer; }

    private uint? _externalBufferFeaturesD3D12Resource;

    /// <summary>
    /// <c>vkGetPhysicalDeviceExternalBufferProperties</c>' <c>externalMemoryFeatures</c> for a D3D12 committed-resource handle and the weight
    /// buffers' usage (0 when the query is unavailable). Cached.
    /// </summary>
    internal unsafe uint ExternalBufferFeaturesD3D12Resource
    {
        get
        {
            if (_externalBufferFeaturesD3D12Resource is { } cached) return cached;
            uint features = 0;
            nint fn = VulkanApi.vkGetInstanceProcAddr(_instance, "vkGetPhysicalDeviceExternalBufferProperties");
            if (fn == 0) fn = VulkanApi.vkGetInstanceProcAddr(_instance, "vkGetPhysicalDeviceExternalBufferPropertiesKHR");
            if (fn != 0 && HasExternalMemoryWin32)
            {
                var info = new VkPhysicalDeviceExternalBufferInfo
                {
                    sType = StructPhysicalDeviceExternalBufferInfo, usage = (uint)BufferUsage, handleType = ExternalMemoryHandleD3D12Resource,
                };
                var props = new VkExternalBufferProperties { sType = StructExternalBufferProperties };
                ((delegate* unmanaged<nint, VkPhysicalDeviceExternalBufferInfo*, VkExternalBufferProperties*, void>)fn)(_physicalDevice, &info, &props);
                features = props.features;
            }
            _externalBufferFeaturesD3D12Resource = features;
            return features;
        }
    }

    /// <summary>True when the driver reports a D3D12 committed resource as importable into a weight buffer (#2490).</summary>
    internal bool CanImportD3D12Resource => (ExternalBufferFeaturesD3D12Resource & ExternalMemoryFeatureImportable) != 0;

    /// <summary>
    /// Imports a shared D3D12 committed buffer resource (a Win32 handle from <c>ID3D12Device::CreateSharedHandle</c> on the resource) as a
    /// dedicated device allocation and returns ONE buffer bound to all of it (#2490). This is the route for drivers that refuse
    /// <see cref="TryImportD3D12Heap"/>: the Intel Arc driver reports D3D12 heap handles as not importable (empty memory-type mask) but
    /// D3D12 resources as importable, dedicated-only, into its DEVICE_LOCAL type, the type a staged weight would use. Being dedicated,
    /// nothing else can be bound into the allocation, so the returned buffer is the tensor buffer itself, not a slab.
    /// </summary>
    /// <param name="sharedHandle">Win32 handle of the D3D12 resource. The caller keeps ownership and closes it after the import.</param>
    /// <param name="resourceBytes">The resource's width in bytes; the Vulkan buffer bound to the dedicated allocation is this size.</param>
    /// <param name="bytes">Logical buffer size reported by the returned buffer (at most <paramref name="resourceBytes"/>).</param>
    /// <param name="reason">Why the import was refused, when it returns null.</param>
    internal unsafe Buffer? TryImportD3D12Resource(nint sharedHandle, long resourceBytes, long bytes, out string reason)
    {
        reason = string.Empty;
        if (!HasExternalMemoryWin32) { reason = "no_external_memory_win32"; return null; }
        nint fn = VulkanApi.vkGetDeviceProcAddr(_device, "vkGetMemoryWin32HandlePropertiesKHR");
        if (fn == 0) { reason = "no_handle_properties_proc"; return null; }
        var getProps = Marshal.GetDelegateForFunctionPointer<VkGetMemoryWin32HandlePropertiesKHR>(fn);

        s_lifecycleLock.EnterReadLock();
        try
        {
            var ext = new VkExternalMemoryBufferCreateInfo { sType = StructExternalMemoryBufferCreateInfo, handleTypes = ExternalMemoryHandleD3D12Resource };
            var bci = new VkBufferCreateInfo
            {
                sType = VkStructureType.BufferCreateInfo,
                pNext = (nint)(&ext),
                size = (ulong)resourceBytes,
                usage = BufferUsage,
                sharingMode = VkSharingMode.Exclusive,
            };
            if (bytes > resourceBytes) { reason = "buffer_larger_than_resource"; return null; }
            int cr = VulkanApi.vkCreateBuffer(_device, bci, 0, out nint buffer);
            if (cr < 0) { reason = $"vkCreateBuffer({cr})"; return null; }

            VulkanApi.vkGetBufferMemoryRequirements(_device, buffer, out var req);
            var props = new VkMemoryWin32HandlePropertiesKhr { sType = StructMemoryWin32HandlePropertiesKhr };
            int pr = getProps(_device, ExternalMemoryHandleD3D12Resource, sharedHandle, ref props);
            if (pr < 0)
            {
                VulkanApi.vkDestroyBuffer(_device, buffer, 0);
                reason = $"handle_properties({pr})";
                return null;
            }
            uint bits = req.memoryTypeBits & props.memoryTypeBits;
            if (!TryFindMemoryType(bits, VkMemoryPropertyFlags.DeviceLocal, VkMemoryPropertyFlags.HostVisible, out uint typeIndex)
                && !TryFindMemoryType(bits, VkMemoryPropertyFlags.DeviceLocal, default, out typeIndex))
            {
                VulkanApi.vkDestroyBuffer(_device, buffer, 0);
                reason = $"no_importable_device_local_type(buffer=0x{req.memoryTypeBits:X}, d3d12_resource_handle=0x{props.memoryTypeBits:X})";
                return null;
            }
            if (_deviceLocalLimitBytes >= 0
                && Interlocked.Read(ref _liveBytesByHeap[HeapOfType(typeIndex)]) + (long)req.size > _deviceLocalLimitBytes)
            {
                VulkanApi.vkDestroyBuffer(_device, buffer, 0);
                reason = "device_local_limit";
                return null;
            }

            // Dedicated (the driver reports DEDICATED_ONLY for this handle type on the Arc; chaining it is always valid for a resource import).
            var dedicated = new VkMemoryDedicatedAllocateInfo { sType = StructMemoryDedicatedAllocateInfo, buffer = buffer };
            var import = new VkImportMemoryWin32HandleInfoKhr
            {
                sType = StructImportMemoryWin32HandleInfoKhr,
                pNext = (nint)(&dedicated),
                handleType = ExternalMemoryHandleD3D12Resource,
                handle = sharedHandle,
            };
            var mai = new VkMemoryAllocateInfo
            {
                sType = VkStructureType.MemoryAllocateInfo,
                pNext = (nint)(&import),
                allocationSize = req.size,
                memoryTypeIndex = typeIndex,
            };
            int ar = VulkanApi.vkAllocateMemory(_device, mai, 0, out nint memory);
            if (ar < 0)
            {
                VulkanApi.vkDestroyBuffer(_device, buffer, 0);
                reason = $"vkAllocateMemory({ar})";
                return null;
            }
            int br = VulkanApi.vkBindBufferMemory(_device, buffer, memory, 0);
            if (br < 0)
            {
                VulkanApi.vkFreeMemory(_device, memory, 0);
                VulkanApi.vkDestroyBuffer(_device, buffer, 0);
                reason = $"vkBindBufferMemory({br})";
                return null;
            }

            uint heap = HeapOfType(typeIndex);
            long charged = (long)req.size;
            Interlocked.Add(ref _liveBytesByHeap[heap], charged);
            Interlocked.Increment(ref _liveCountByHeap[heap]);
            return new Buffer(this, buffer, memory, bytes, hostVisible: false, heap, charged, typeIndex);
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    /// <summary>VkResult VK_ERROR_OUT_OF_DEVICE_MEMORY.</summary>
    private const int VkErrorOutOfDeviceMemory = -2;

    /// <summary>Environment variable overriding <see cref="AllowsDeviceLocalFallback"/> (issue #1849).</summary>
    internal const string StrictDeviceLocalEnvVar = "DOTLLM_VULKAN_STRICT_DEVICE_LOCAL";

    /// <summary>
    /// Host-visible fallback policy for an exhausted device-local heap (issue #1849), as a pure
    /// function of the device type and the <c>DOTLLM_VULKAN_STRICT_DEVICE_LOCAL</c> value.
    /// <c>=1</c> forces strict everywhere (an exhausted device-local heap throws);
    /// <c>=0</c> forces the fallback on everywhere, discrete included. Unset (or any other value):
    /// discrete GPUs are strict, because spilling weights to host memory over PCIe silently
    /// cripples throughput and hides an over-committed model; integrated/UMA, virtual and CPU
    /// devices keep the fallback, since there the host-visible heap is the same DRAM.
    /// </summary>
    /// <param name="deviceType">The device's <c>VkPhysicalDeviceType</c> value.</param>
    /// <param name="envValue">The raw <c>DOTLLM_VULKAN_STRICT_DEVICE_LOCAL</c> value, or null.</param>
    internal static bool AllowsDeviceLocalFallback(int deviceType, string? envValue) => envValue?.Trim() switch
    {
        "1" => false,
        "0" => true,
        _ => deviceType != VkPhysicalDeviceType.DiscreteGpu,
    };

    /// <summary>This device's <see cref="AllowsDeviceLocalFallback"/> result, fixed at creation.</summary>
    private readonly bool _allowDeviceLocalFallback;

    private long _deviceLocalFallbacks;

    /// <summary>
    /// <c>DOTLLM_VULKAN_DEVICE_LOCAL_LIMIT_MIB=N</c> (test/A-B knob, issue #810): treat strict
    /// DEVICE_LOCAL allocations as out of memory once this device holds N MiB on the preferred
    /// device-local heap, forcing the heap-0 fallback path with a smaller model.
    /// </summary>
    /// <remarks>Without it, <c>DOTLLM_VRAM_BUDGET_MB</c> (#1295) sets the same limit, read when the device is created.</remarks>
    private static readonly long s_deviceLocalLimitBytes =
        long.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DEVICE_LOCAL_LIMIT_MIB"), out long mib) && mib >= 0
            ? mib * 1024 * 1024 : -1;

    private long _deviceLocalLimitBytes = s_deviceLocalLimitBytes >= 0
        ? s_deviceLocalLimitBytes
        : DotLLM.Core.Configuration.DeviceMemoryBudget.SimulatedBudgetBytes() ?? -1;

    /// <summary>Per-instance override of the synthetic device-local limit (test hook, issue #810); &lt; 0 disables.</summary>
    internal void SetDeviceLocalLimitBytes(long bytes) => _deviceLocalLimitBytes = bytes;

    /// <summary>
    /// Test hook (#1290): fill every new buffer with NaN bytes, so a shader that reads scratch it never wrote (padding rows
    /// past the token count, stale capacity) poisons its output instead of passing.
    /// </summary>
    internal static bool TestPoisonNewBuffers;

    /// <summary>Live bytes this device holds on <paramref name="heap"/> (test hook).</summary>
    internal long LiveBytesOnHeap(int heap) => Interlocked.Read(ref _liveBytesByHeap[heap]);

    private readonly long[] _fallbackBytesByHeap = new long[16];
    private int _fallbackLogged;

    /// <summary>Bytes that landed on each heap via the device-local fallback (not the preferred type).</summary>
    public long FallbackBytesOnHeap(int heap) => Interlocked.Read(ref _fallbackBytesByHeap[heap]);

    /// <summary>Live bytes in the heaps that count toward <see cref="ResidentCapacityBytes"/>: every heap on an integrated GPU, device-local heaps only on a discrete one (#880).</summary>
    internal unsafe long ResidentLiveBytes()
    {
        if (PhysicalDeviceTypeValue == VkPhysicalDeviceType.IntegratedGpu) return TotalLiveBytes();
        VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var mem);
        byte* heaps = (byte*)mem.memoryHeaps;
        long sum = 0;
        for (uint i = 0; i < mem.memoryHeapCount && i < _liveBytesByHeap.Length; i++)
            if ((*(uint*)(heaps + i * 16 + 8) & (uint)VkMemoryHeapFlags.DeviceLocal) != 0) sum += Interlocked.Read(ref _liveBytesByHeap[i]);
        return sum;
    }

    /// <summary>Bytes of live buffers this process currently holds, summed over every memory heap (what the <c>[vulkan-mem]</c> diagnostic prints as <c>ours</c>).</summary>
    public long TotalLiveBytes()
    {
        long sum = 0;
        for (int h = 0; h < _liveBytesByHeap.Length; h++) sum += Interlocked.Read(ref _liveBytesByHeap[h]);
        return sum;
    }

    /// <summary>
    /// Live allocated bytes and allocation count per memory heap, maintained by
    /// <see cref="AllocateInternal"/> and <see cref="Buffer.Dispose"/>.
    /// </summary>
    /// <remarks>
    /// Device-local memory is unmapped, so it does NOT appear in the process working
    /// set — "the process held 5.17 GB" says nothing about what is on the GPU heap.
    /// Without this counter an OOM on a heap reporting tens of GiB free is
    /// undiagnosable from the outside (see .docs/BONSAI2_27B_SUPPORT.md).
    /// Indexed by heapIndex; VK_MAX_MEMORY_HEAPS is 16.
    /// </remarks>
    private readonly long[] _liveBytesByHeap = new long[16];

    /// <summary>Number of live device allocations this device made (all heaps). Test hook for leak checks.</summary>
    internal long LiveAllocationCount
    {
        get
        {
            long n = 0;
            for (int h = 0; h < _liveCountByHeap.Length; h++) n += Interlocked.Read(ref _liveCountByHeap[h]);
            return n;
        }
    }
    private readonly long[] _liveCountByHeap = new long[16];

    /// <summary>
    /// Ring of the most recently destroyed <c>VkBuffer</c> handles (issue #467). The epoch
    /// <c>k</c> (1-based) destroy lives at slot <c>(k - 1) % DestroyLogCapacity</c>.
    /// </summary>
    /// <remarks>
    /// Drivers recycle <c>VkBuffer</c> handle values, and every <see cref="Kernels.DescriptorSetCache"/>
    /// keys on raw handles. Without this log, a buffer destroyed and re-created under the same
    /// handle value hits the old descriptor set, which still addresses the freed allocation — on
    /// gfx1151 a resident model decoding with a fresh KV cache per request returned wrong tokens in
    /// ~60% of requests. Caches consult <see cref="BufferDestroyEpoch"/> on every lookup (one
    /// volatile read) and only walk this log when it has moved. Only handles a cache has bound are
    /// logged (<see cref="_boundHandles"/>), so the per-call staging buffers of
    /// <see cref="Download"/> on a discrete GPU never move the epoch on the decode path.
    /// </remarks>
    internal const int DestroyLogCapacity = 4096;
    private readonly nint[] _destroyLog = new nint[DestroyLogCapacity];
    private readonly Lock _destroyLogLock = new();
    private readonly HashSet<nint> _boundHandles = new();
    private long _bufferDestroyEpoch;

    /// <summary>Count of <c>VkBuffer</c> handles destroyed on this device; see <see cref="_destroyLog"/>.</summary>
    internal long BufferDestroyEpoch => Volatile.Read(ref _bufferDestroyEpoch);

    /// <summary>Notes that a descriptor set now references <paramref name="handles"/>.</summary>
    internal void RecordBuffersBound(ReadOnlySpan<nint> handles)
    {
        lock (_destroyLogLock)
        {
            foreach (nint handle in handles)
            {
                if (handle != 0)
                    _boundHandles.Add(handle);
            }
        }
    }

    /// <summary>Records that <paramref name="handle"/> is about to be destroyed and may be recycled.</summary>
    internal void RecordBufferDestroyed(nint handle)
    {
        if (handle == 0) return;
        lock (_destroyLogLock)
        {
            if (!_boundHandles.Remove(handle))
                return;
            long epoch = _bufferDestroyEpoch + 1;
            _destroyLog[(int)((epoch - 1) % DestroyLogCapacity)] = handle;
            Volatile.Write(ref _bufferDestroyEpoch, epoch);
        }
    }

    /// <summary>
    /// Adds every handle destroyed after <paramref name="sinceEpoch"/> to <paramref name="destroyed"/>
    /// and returns the epoch the caller is now synchronised to. Returns <c>false</c> (with
    /// <paramref name="currentEpoch"/> still set) when the ring no longer reaches back that far, in
    /// which case the caller must treat every handle it holds as possibly destroyed.
    /// </summary>
    internal bool TryCollectDestroyedSince(long sinceEpoch, HashSet<nint> destroyed, out long currentEpoch)
    {
        lock (_destroyLogLock)
        {
            currentEpoch = _bufferDestroyEpoch;
            if (currentEpoch - sinceEpoch > DestroyLogCapacity)
                return false;
            for (long epoch = sinceEpoch + 1; epoch <= currentEpoch; epoch++)
                destroyed.Add(_destroyLog[(int)((epoch - 1) % DestroyLogCapacity)]);
            return true;
        }
    }

    /// <summary>
    /// <c>DOTLLM_VULKAN_MEM_TRACE=1</c> logs every device allocation with the running
    /// per-heap totals, so the whole commit curve is visible rather than just the
    /// endpoint an OOM reports.
    /// </summary>
    private static readonly bool s_memTrace =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_MEM_TRACE") == "1";

    /// <summary>
    /// The first few DotLLM callers outside this file, for attributing a traced allocation to its
    /// site (#1174). Only evaluated when <c>DOTLLM_VULKAN_MEM_TRACE=1</c>.
    /// </summary>
    private static string TraceSite()
    {
        var frames = new System.Diagnostics.StackTrace(2, false).GetFrames();
        var sb = new StringBuilder();
        int n = 0;
        foreach (var f in frames)
        {
            var m = System.Diagnostics.DiagnosticMethodInfo.Create(f);
            string? t = m?.DeclaringTypeName;
            if (t is null || !t.StartsWith("DotLLM", StringComparison.Ordinal)
                || t.StartsWith("DotLLM.Vulkan.VulkanDevice", StringComparison.Ordinal)) continue;
            if (n++ > 0) sb.Append(" < ");
            sb.Append(t, t.LastIndexOf('.') + 1, t.Length - t.LastIndexOf('.') - 1).Append('.').Append(m!.Name);
            if (n == 4) break;
        }
        return sb.ToString();
    }

    /// <summary>
    /// Memory type index to heap index. Built once — the mapping is immutable for the life of
    /// the physical device, and <see cref="AllocateInternal"/> is on the model-load path where a
    /// per-allocation <c>vkGetPhysicalDeviceMemoryProperties</c> would be pure waste.
    /// </summary>
    private uint[]? _typeToHeap;

    private unsafe uint HeapOfType(uint typeIndex)
    {
        var map = _typeToHeap;
        if (map is null)
        {
            VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var mem);
            uint* types = (uint*)mem.memoryTypes;
            map = new uint[mem.memoryTypeCount];
            for (uint i = 0; i < mem.memoryTypeCount; i++) map[i] = types[i * 2 + 1];
            _typeToHeap = map;
        }
        return typeIndex < map.Length ? map[typeIndex] : 0u;
    }

    /// <summary>
    /// Per-heap memory report: what this process has live (our own accounting) next to
    /// what the driver reports through <c>VK_EXT_memory_budget</c>. The driver's numbers
    /// are process-scoped, unlike <c>vulkaninfo</c>'s, which describe vulkaninfo.
    /// </summary>
    public unsafe string MemorySnapshot()
    {
        VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var mem);
        ulong* heaps = (ulong*)mem.memoryHeaps;

        // VkPhysicalDeviceMemoryBudgetPropertiesEXT chained onto
        // VkPhysicalDeviceMemoryProperties2. Diagnostic-only: when the driver does not
        // fill it the values stay zero and we simply print our own accounting.
        byte* budgetBlob = stackalloc byte[272];
        new Span<byte>(budgetBlob, 272).Clear();
        *(uint*)budgetBlob = 1000237000; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT
        byte* props2 = stackalloc byte[536];
        new Span<byte>(props2, 536).Clear();
        *(uint*)props2 = 1000059006; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2
        *(nint*)(props2 + 8) = (nint)budgetBlob;
        VulkanApi.vkGetPhysicalDeviceMemoryProperties2(_physicalDevice, props2);

        var sb = new StringBuilder();
        for (uint h = 0; h < mem.memoryHeapCount && h < 16; h++)
        {
            ulong size = heaps[h * 2];
            ulong budget = *(ulong*)(budgetBlob + 16 + h * 8);
            ulong usage = *(ulong*)(budgetBlob + 16 + 128 + h * 8);
            if (sb.Length > 0) sb.Append("; ");
            sb.Append($"heap{h} ours={Interlocked.Read(ref _liveBytesByHeap[h]) / (1024 * 1024)} MiB "
                    + $"in {Interlocked.Read(ref _liveCountByHeap[h])} allocs, "
                    + $"driver usage={usage / (1024 * 1024)} MiB, budget={budget / (1024 * 1024)} MiB, "
                    + $"size={size / (1024 * 1024)} MiB"
                    + (_fallbackBytesByHeap[h] > 0 ? $", of-which-fallback={Interlocked.Read(ref _fallbackBytesByHeap[h]) / (1024 * 1024)} MiB" : ""));
        }
        return sb.ToString();
    }

    /// <summary>
    /// <see cref="MemorySnapshot"/> plus this process's Windows <c>GPU Process Memory</c> counters on this adapter and the part of
    /// them no allocation of ours explains (driver-internal memory: pipelines, descriptor pools, command buffers, shader scratch;
    /// #1174). The counter read takes seconds on a busy box, so this is for the opt-in <c>DOTLLM_MEM_PROBE</c> lines only.
    /// </summary>
    public string MemoryProbeSnapshot()
    {
        string snap = MemorySnapshot();
        if (DeviceLuid() is not { } luid || VulkanGpuMemoryCounters.ReadProcessUsage(luid) is not { } all) return snap;
        int pid = Environment.ProcessId;
        foreach (var p in all)
        {
            if (p.Pid != pid) continue;
            return snap + $"; wddm(own) shared={p.SharedBytes / (1024 * 1024)} MiB dedicated={p.DedicatedBytes / (1024 * 1024)} MiB"
                 + $" untracked={(p.TotalBytes - TotalLiveBytes()) / (1024 * 1024)} MiB";
        }
        return snap;
    }

    /// <summary>Extra text for an out-of-device-memory failure: who else is holding GPU memory (#880). Empty for other results or when unknown.</summary>
    private string OtherProcessOomHint(int result)
    {
        if (result != VkErrorOutOfDeviceMemory) return string.Empty;
        try
        {
            var p = ReadOtherProcessPressure();
            if (p is null) return string.Empty;
            return $" Other processes currently hold {p.OtherBytes / (double)(1L << 30):F1} GiB of GPU memory on this adapter ({p.DescribeCulprits()}).";
        }
        catch (Exception) { return string.Empty; }   // diagnostics must never mask the real failure
    }

    private int? _computeUnits;
    private bool _computeUnitsProbed;

    /// <summary>
    /// Compute units (AMD CUs, <c>VK_AMD_shader_core_properties</c>) or streaming multiprocessors (NVIDIA SMs,
    /// <c>VK_NV_shader_sm_builtins</c>) of the device, or null when the driver reports neither (#1926: the v2 split-KV decode pass
    /// sizes its grid on it). Diagnostic-grade: a properties query only, no extension is enabled.
    /// </summary>
    internal unsafe int? ComputeUnitCount
    {
        get
        {
            if (_computeUnitsProbed) return _computeUnits;
            _computeUnitsProbed = true;
            try
            {
                byte* buf = stackalloc byte[128];
                new Span<byte>(buf, 128).Clear();
                bool amd = HasDeviceExtension(_physicalDevice, "VK_AMD_shader_core_properties"u8);
                bool nv = !amd && HasDeviceExtension(_physicalDevice, "VK_NV_shader_sm_builtins"u8);
                if (!amd && !nv) return null;
                // VkPhysicalDeviceShaderCorePropertiesAMD (1000185000): sType, pNext, shaderEngineCount@16, shaderArraysPerEngineCount@20,
                // computeUnitsPerShaderArray@24, ... VkPhysicalDeviceShaderSMBuiltinsPropertiesNV (1000154001): shaderSMCount@16.
                *(int*)buf = amd ? 1000185000 : 1000154001;
                var p2 = default(VkPhysicalDeviceProperties2);
                p2.sType = VkStructureType.PhysicalDeviceProperties2;
                p2.pNext = (nint)buf;
                VulkanApi.vkGetPhysicalDeviceProperties2(_physicalDevice, ref p2);
                long n = amd ? (long)*(uint*)(buf + 16) * *(uint*)(buf + 20) * *(uint*)(buf + 24) : *(uint*)(buf + 16);
                _computeUnits = n is > 0 and < 100_000 ? (int)n : null;
            }
            catch (Exception) { _computeUnits = null; }
            return _computeUnits;
        }
    }

    /// <summary>The adapter LUID (<c>high &lt;&lt; 32 | low</c>) from <c>VkPhysicalDeviceIDProperties</c>, or null when the driver does not report a valid one.</summary>
    internal unsafe ulong? DeviceLuid()
    {
        byte* id = stackalloc byte[88];
        new Span<byte>(id, 88).Clear();
        *(int*)id = 1000071004;   // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES
        var p2 = default(VkPhysicalDeviceProperties2);
        p2.sType = VkStructureType.PhysicalDeviceProperties2;
        p2.pNext = (nint)id;
        VulkanApi.vkGetPhysicalDeviceProperties2(_physicalDevice, ref p2);
        // sType(4)+pad(4), pNext(8), deviceUUID[16]@16, driverUUID[16]@32, deviceLUID[8]@48, deviceNodeMask@56, deviceLUIDValid@60
        if (*(uint*)(id + 60) == 0) return null;
        return *(ulong*)(id + 48);   // LUID = {u32 LowPart, i32 HighPart}, little-endian
    }

    /// <summary>
    /// GPU memory held by OTHER processes on this adapter (Windows PDH counters; <c>VK_EXT_memory_budget</c> cannot see other
    /// processes - see <see cref="VulkanGpuMemoryPressure"/>). Null when unavailable.
    /// </summary>
    internal VulkanGpuMemoryPressure? ReadOtherProcessPressure()
        => VulkanGpuMemoryPressure.TryRead(DeviceLuid(), PhysicalDeviceTypeValue == VkPhysicalDeviceType.IntegratedGpu);

    /// <summary>Bytes this device object currently has allocated, across every heap.</summary>
    internal long LiveBytesTotal()
    {
        long sum = 0;
        for (int h = 0; h < _liveBytesByHeap.Length; h++) sum += Interlocked.Read(ref _liveBytesByHeap[h]);
        return sum;
    }

    /// <summary>
    /// Number of device-local allocations that fell back to a host-visible memory
    /// type because the strict DEVICE_LOCAL heap was exhausted. Non-zero means part
    /// of the working set lives in the slower (on discrete GPUs) or GTT (on UMA)
    /// heap — perf harnesses should report it alongside any measurement.
    /// </summary>
    public long DeviceLocalFallbackCount => Interlocked.Read(ref _deviceLocalFallbacks);

    private static long s_allocateMemoryTicks;

    /// <summary>Process-wide wall time inside <c>vkAllocateMemory</c> on the primary path (#874 load-time diagnostic).</summary>
    internal static double AllocateMemoryMilliseconds => Interlocked.Read(ref s_allocateMemoryTicks) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

    /// <summary>Usage of every storage buffer this device creates (the arena's sub-buffers too).</summary>
    internal const VkBufferUsageFlags BufferUsage = VkBufferUsageFlags.StorageBuffer
        | VkBufferUsageFlags.TransferSrc
        | VkBufferUsageFlags.TransferDst
        | VkBufferUsageFlags.IndirectBuffer; // GPU-written dispatch arguments (grouped-MoE tile lists)

    private Buffer AllocateInternal(long bytes, bool deviceLocal, bool preferHostCached = false)
    {
        if (bytes <= 0) throw new ArgumentOutOfRangeException(nameof(bytes));
        ThrowIfExceedsStorageBufferRange(bytes, MaxStorageBufferRange);

        // #369: shared READ lock — see s_lifecycleLock's doc comment. Held
        // across the whole method, including the retry-with-backoff loop
        // below (Thread.Sleep included), so a concurrent device
        // create/destroy (WRITE lock) can never land mid-retry the way it
        // did in the crash that motivated widening this gate beyond
        // create/destroy-only.
        s_lifecycleLock.EnterReadLock();
        try
        {
        var bci = new VkBufferCreateInfo
        {
            sType = VkStructureType.BufferCreateInfo,
            size = (ulong)bytes,
            usage = BufferUsage,
            sharingMode = VkSharingMode.Exclusive,
        };
        VulkanApi.vkCreateBuffer(_device, bci, 0, out nint buffer)
            .ThrowOnError("vkCreateBuffer");

        VulkanApi.vkGetBufferMemoryRequirements(_device, buffer, out var req);

        VkMemoryPropertyFlags required = deviceLocal
            ? VkMemoryPropertyFlags.DeviceLocal
            : VkMemoryPropertyFlags.HostVisible | VkMemoryPropertyFlags.HostCoherent;

        // On UMA drivers (AMD integrated, Intel) every memory type may expose
        // DEVICE_LOCAL + HOST_VISIBLE simultaneously. For weights we prefer a
        // strictly device-local-only type (driver is free to use a tiled /
        // swizzled layout — see AllocateDeviceLocal remarks). Fall back to a
        // DEVICE_LOCAL-that-is-also-host-visible type when the GPU only
        // exposes the combined pool (older Intel, some mobile).
        uint typeIndex;
        if (deviceLocal)
        {
            if (!TryFindMemoryType(req.memoryTypeBits,
                    required: VkMemoryPropertyFlags.DeviceLocal,
                    excluded: VkMemoryPropertyFlags.HostVisible,
                    out typeIndex))
            {
                typeIndex = FindMemoryType(req.memoryTypeBits, VkMemoryPropertyFlags.DeviceLocal);
            }
        }
        else if (preferHostCached && !TestForceUncachedReadback
            && TryFindMemoryType(req.memoryTypeBits,
                required: required | VkMemoryPropertyFlags.HostCached,
                excluded: default,
                out typeIndex))
        {
            // Cached host-visible type found — CPU readback at full speed.
        }
        else
        {
            typeIndex = FindMemoryType(req.memoryTypeBits, required);
        }

        uint preferredTypeIndex = typeIndex;
        var mai = new VkMemoryAllocateInfo
        {
            sType = VkStructureType.MemoryAllocateInfo,
            allocationSize = req.size,
            memoryTypeIndex = typeIndex,
        };
        int allocResult;
        nint memory;
        for (int attempt = 0; ; attempt++)
        {
            typeIndex = preferredTypeIndex;
            mai.memoryTypeIndex = typeIndex;
            if (deviceLocal && _deviceLocalLimitBytes >= 0
                && Interlocked.Read(ref _liveBytesByHeap[HeapOfType(typeIndex)]) + (long)req.size > _deviceLocalLimitBytes)
            {
                allocResult = VkErrorOutOfDeviceMemory; memory = 0; // synthetic exhaustion (#810 knob)
            }
            else
            {
                long tAlloc = System.Diagnostics.Stopwatch.GetTimestamp();
                allocResult = VulkanApi.vkAllocateMemory(_device, mai, 0, out memory);
                Interlocked.Add(ref s_allocateMemoryTicks, System.Diagnostics.Stopwatch.GetTimestamp() - tAlloc);
            }

            // The strict device-local heap (discrete VRAM, or the UMA carve-out — e.g. a
            // 16 GB heap[0] on Strix Halo while heap[1] exposes 96 GB of DEVICE_LOCAL +
            // HOST_VISIBLE GTT) can be far smaller than what the device can actually
            // address. When it is exhausted, retry on the combined DEVICE_LOCAL +
            // HOST_VISIBLE type, then plain host-visible — the llama.cpp
            // GGML_VK_ALLOW_SYSMEM_FALLBACK equivalent. On UMA parts the fallback reads
            // the same DRAM; on discrete GPUs it is slower than VRAM but beats an OOM
            // crash. Discrete GPUs refuse by default (#1849); see AllowsDeviceLocalFallback
            // for the DOTLLM_VULKAN_STRICT_DEVICE_LOCAL overrides. Occurrences are
            // counted in DeviceLocalFallbackCount for harness reporting.
            if (allocResult == VkErrorOutOfDeviceMemory && deviceLocal && _allowDeviceLocalFallback)
            {
                // Heap-aware: on AMD APUs the FIRST type matching a fallback flag combo can
                // sit on the same exhausted carve-out heap as the failed type, so ranking by
                // flags alone re-fails. Try every eligible type, other heaps before the
                // failed heap, larger heaps first, host-visible rungs after combined ones.
                foreach (uint fbIndex in EnumerateDeviceLocalFallbackTypes(req.memoryTypeBits, typeIndex))
                {
                    mai.memoryTypeIndex = fbIndex;
                    allocResult = VulkanApi.vkAllocateMemory(_device, mai, 0, out memory);
                    if (allocResult >= 0)
                    {
                        typeIndex = fbIndex;
                        Interlocked.Increment(ref _deviceLocalFallbacks);
                        uint fbHeap = HeapOfType(fbIndex);
                        Interlocked.Add(ref _fallbackBytesByHeap[fbHeap], (long)req.size);
                        if (Interlocked.Exchange(ref _fallbackLogged, 1) == 0)
                            Console.Error.WriteLine(
                                $"[vulkan-mem] device-local heap {HeapOfType(preferredTypeIndex)} exhausted; " +
                                $"allocations now fall back to type {fbIndex} on heap {fbHeap} " +
                                $"(first fallback: {req.size} B). {MemorySnapshot()}");
                        break;
                    }
                }
            }

            // Transient memory pressure (issue #146): under back-to-back heavy runs the
            // previous process's allocations may not be reclaimed yet, so a large staging
            // or weight allocation fails once and succeeds moments later. Bounded
            // retry-with-backoff before giving up — same policy as MapMemoryWithRetry.
            if (allocResult >= 0 || !IsTransientMemoryResult(allocResult) || attempt >= s_memRetries)
                break;
            LogMemoryRetry("vkAllocateMemory",
                $"AllocateInternal(deviceLocal={deviceLocal})", bytes, allocResult, attempt);
            Thread.Sleep(RetryBackoffMs(attempt));
        }

        if (allocResult < 0)
        {
            VulkanApi.vkDestroyBuffer(_device, buffer, 0);
            // Name the memory type and heap we actually asked for. Without this an OOM on a part
            // whose device-local heap reports tens of GiB free is undiagnosable from the outside.
            uint chosenFlags = 0, chosenHeap = 0;
            ulong heapSize = 0;
            unsafe
            {
                VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var memDiag);
                uint* typesDiag = (uint*)memDiag.memoryTypes;
                if (preferredTypeIndex < memDiag.memoryTypeCount)
                {
                    chosenFlags = typesDiag[preferredTypeIndex * 2];
                    chosenHeap = typesDiag[preferredTypeIndex * 2 + 1];
                }
                ulong* heapsDiag = (ulong*)memDiag.memoryHeaps;
                if (chosenHeap < memDiag.memoryHeapCount)
                    heapSize = heapsDiag[chosenHeap * 2];
            }

            allocResult.ThrowOnError(
                $"vkAllocateMemory ({bytes} bytes{(IsTransientMemoryResult(allocResult) ? $", {s_memRetries} retries exhausted" : "")}" +
                $"; memoryTypeIndex={preferredTypeIndex} flags=0x{chosenFlags:X} heapIndex={chosenHeap} " +
                $"heapSize={heapSize / (1024 * 1024)} MiB; typeBits=0x{req.memoryTypeBits:X}" +
                $"; live: {MemorySnapshot()}){OtherProcessOomHint(allocResult)}" +
                (allocResult == VkErrorOutOfDeviceMemory && deviceLocal && !_allowDeviceLocalFallback
                    ? $" Host-visible fallback is disabled on this device (#1849); set {StrictDeviceLocalEnvVar}=0 to spill to system memory instead."
                    : ""));
        }

        int bindResult = VulkanApi.vkBindBufferMemory(_device, buffer, memory, 0);
        if (bindResult < 0)
        {
            VulkanApi.vkFreeMemory(_device, memory, 0);
            VulkanApi.vkDestroyBuffer(_device, buffer, 0);
            bindResult.ThrowOnError("vkBindBufferMemory");
        }

        // Host-visible allocations are mappable; a device-local allocation is mappable only when the
        // chosen type also carries HOST_VISIBLE (the UMA case). On a discrete GPU the strict
        // device-local type is NOT mappable, so Download/UploadToDeviceLocal must stage.
        bool hostVisible = !deviceLocal || MemoryTypeIsHostVisible(typeIndex);

        uint heapIndex = HeapOfType(typeIndex);
        Interlocked.Add(ref _liveBytesByHeap[heapIndex], (long)req.size);
        Interlocked.Increment(ref _liveCountByHeap[heapIndex]);
        if (s_memTrace)
        {
            Console.Error.WriteLine(
                $"[vulkan-mem] alloc {req.size} B type={typeIndex} heap={heapIndex} at {TraceSite()} -> {MemorySnapshot()}");
        }

        var result = new Buffer(this, buffer, memory, bytes, hostVisible, heapIndex, (long)req.size, typeIndex)
        {
            IsHostCached = hostVisible && MemoryTypeHasFlags(typeIndex, VkMemoryPropertyFlags.HostCached),
        };
        if (TestPoisonNewBuffers)
            FillBufferSynchronous(result, 0xFFFFFFFFu);   // NaN in F16 and F32 (#1290)
        return result;
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    private bool MemoryTypeIsHostVisible(uint typeIndex) => MemoryTypeHasFlags(typeIndex, VkMemoryPropertyFlags.HostVisible);

    private unsafe bool MemoryTypeHasFlags(uint typeIndex, VkMemoryPropertyFlags wanted)
    {
        VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var mem);
        uint* types = (uint*)mem.memoryTypes; // 8-byte entries: u32 propertyFlags, u32 heapIndex
        var flags = (VkMemoryPropertyFlags)types[typeIndex * 2];
        return (flags & wanted) == wanted;
    }

    /// <summary>
    /// Test / A-B seam (#2523): <see cref="AllocateHostReadback"/> returns the plain (write-combined on AMD/Windows) host-visible type, as
    /// if no <c>HOST_CACHED</c> type existed. Buffers already allocated keep their type.
    /// </summary>
    internal static bool TestForceUncachedReadback;

    private long _downloadBytes, _downloadUncachedBytes, _downloadTicks, _downloadCount;

    /// <summary>
    /// This device's host readback counters (#2523): bytes and calls through <see cref="Download"/>, the time spent in them (stage copy, map,
    /// copy out, unmap), and the bytes that were read from memory that is NOT <c>HOST_CACHED</c>. A decode step that reports a non-zero
    /// <c>UncachedBytes</c> is reading write-combined memory.
    /// </summary>
    public (long Bytes, long UncachedBytes, long Count, double Milliseconds) DownloadStats =>
        (Interlocked.Read(ref _downloadBytes), Interlocked.Read(ref _downloadUncachedBytes), Interlocked.Read(ref _downloadCount),
         Interlocked.Read(ref _downloadTicks) * 1000.0 / System.Diagnostics.Stopwatch.Frequency);

    /// <summary>Zeroes <see cref="DownloadStats"/>.</summary>
    public void ResetDownloadStats()
    {
        Interlocked.Exchange(ref _downloadBytes, 0); Interlocked.Exchange(ref _downloadUncachedBytes, 0);
        Interlocked.Exchange(ref _downloadTicks, 0); Interlocked.Exchange(ref _downloadCount, 0);
    }

    /// <summary>VkResult VK_ERROR_OUT_OF_HOST_MEMORY.</summary>
    private const int VkErrorOutOfHostMemory = -1;

    /// <summary>VkResult VK_ERROR_MEMORY_MAP_FAILED.</summary>
    private const int VkErrorMemoryMapFailed = -5;

    /// <summary>
    /// <c>DOTLLM_VULKAN_MEM_DIAG=1</c> dumps the physical-device heap/type table to stderr
    /// when a map/alloc hits a transient memory failure — the issue #146 diagnosis aid.
    /// </summary>
    private static readonly bool s_memDiag =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_MEM_DIAG") == "1";

    /// <summary>
    /// Number of retries after a transient memory failure (<c>VK_ERROR_MEMORY_MAP_FAILED</c> /
    /// host / device OOM) on <c>vkMapMemory</c> and <c>vkAllocateMemory</c>. Under memory
    /// pressure on UMA boxes (issue #146: back-to-back heavy runs on Strix Halo, the previous
    /// process's allocations not yet reclaimed) these calls fail transiently and succeed on
    /// retry — observed ~2/15 model loads failing at the GB-scale weight-staging buffer.
    /// Override with <c>DOTLLM_VULKAN_MEM_RETRIES</c> (0 disables, max 8). Default 4, with
    /// exponential backoff 25/100/400/1600 ms.
    /// </summary>
    private static readonly int s_memRetries = ParseMemRetries();

    private static int ParseMemRetries()
    {
        string? v = Environment.GetEnvironmentVariable("DOTLLM_VULKAN_MEM_RETRIES");
        return int.TryParse(v, out int n) && n >= 0 ? Math.Min(n, 8) : 4;
    }

    /// <summary>
    /// True for VkResults that indicate memory pressure rather than API misuse —
    /// the only failures worth retrying with backoff.
    /// </summary>
    internal static bool IsTransientMemoryResult(int result)
        => result is VkErrorOutOfHostMemory or VkErrorOutOfDeviceMemory or VkErrorMemoryMapFailed;

    /// <summary>Backoff before retry <paramref name="attempt"/> (0-based): 25, 100, 400, 1600, ... ms.</summary>
    internal static int RetryBackoffMs(int attempt) => 25 << Math.Min(2 * attempt, 12);

    /// <summary>
    /// Maps <paramref name="memory"/> with bounded retry-with-backoff on transient memory
    /// failures. All load-path (weight/KV staging) and host-copy maps go through this instead
    /// of raw <c>vkMapMemory</c>: on Windows/WDDM the map must make the <em>entire</em>
    /// allocation host-resident (residency is allocation-granular, not range-granular), so
    /// mapping a GB-scale staging buffer transiently fails with
    /// <c>VK_ERROR_MEMORY_MAP_FAILED</c> under system memory pressure even though the same
    /// call succeeds moments later (issue #146). Throws with <paramref name="site"/> +
    /// size context when all attempts fail.
    /// </summary>
    internal nint MapMemoryWithRetry(nint memory, ulong offset, ulong size, string site)
    {
        int r = VulkanApi.vkMapMemory(_device, memory, offset, size, 0, out nint mapped);
        for (int attempt = 0; r < 0 && IsTransientMemoryResult(r) && attempt < s_memRetries; attempt++)
        {
            LogMemoryRetry("vkMapMemory", site, (long)size, r, attempt);
            Thread.Sleep(RetryBackoffMs(attempt));
            r = VulkanApi.vkMapMemory(_device, memory, offset, size, 0, out mapped);
        }
        if (r < 0)
            r.ThrowOnError($"{site} ({size} bytes{(IsTransientMemoryResult(r) ? $", {s_memRetries} retries exhausted" : "")})");
        return mapped;
    }

    private void LogMemoryRetry(string op, string site, long bytes, int result, int attempt)
    {
        Console.Error.WriteLine(
            $"[vulkan-mem] transient {op} failure at '{site}' (VkResult {result}, {bytes} bytes); " +
            $"retrying {attempt + 1}/{s_memRetries} after {RetryBackoffMs(attempt)} ms");
        if (s_memDiag && attempt == 0)
            DumpMemoryDiagnostics();
    }

    /// <summary>Dumps the heap/type table to stderr (DOTLLM_VULKAN_MEM_DIAG=1 only).</summary>
    private unsafe void DumpMemoryDiagnostics()
    {
        VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var mem);
        uint* types = (uint*)mem.memoryTypes;   // 8-byte entries: u32 propertyFlags, u32 heapIndex
        byte* heaps = (byte*)mem.memoryHeaps;   // 16-byte entries: u64 size, u32 flags, padding
        for (uint i = 0; i < mem.memoryHeapCount; i++)
        {
            ulong size = *(ulong*)(heaps + i * 16);
            uint flags = *(uint*)(heaps + i * 16 + 8);
            Console.Error.WriteLine($"[vulkan-mem]   heap[{i}] size={size / (1024.0 * 1024 * 1024):F2} GiB flags=0x{flags:x}");
        }
        for (uint i = 0; i < mem.memoryTypeCount; i++)
        {
            Console.Error.WriteLine(
                $"[vulkan-mem]   type[{i}] heap={types[i * 2 + 1]} props=0x{types[i * 2]:x} " +
                $"({(VkMemoryPropertyFlags)types[i * 2]})");
        }
        Console.Error.WriteLine($"[vulkan-mem]   deviceLocalFallbacks={DeviceLocalFallbackCount}");
    }

    /// <summary>
    /// Candidate memory types for the device-local OOM fallback, best first: for each
    /// rung (DEVICE_LOCAL+HOST_VISIBLE, then HOST_VISIBLE+HOST_COHERENT) every eligible
    /// type is yielded — types on a different heap than the exhausted one before types
    /// sharing it, larger heaps before smaller. On a UMA APU this walks the allocation
    /// off the small strict carve-out (e.g. 15.8 GiB on Strix Halo) onto the large
    /// GTT heap that maps the same DRAM.
    /// </summary>
    private unsafe List<uint> EnumerateDeviceLocalFallbackTypes(uint typeBits, uint failedTypeIndex)
    {
        VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var mem);
        uint* types = (uint*)mem.memoryTypes;   // 8-byte entries: u32 propertyFlags, u32 heapIndex
        byte* heaps = (byte*)mem.memoryHeaps;   // 16-byte entries: u64 size, u32 flags, padding
        var t = new VkMemTypeInfo[mem.memoryTypeCount];
        for (int i = 0; i < t.Length; i++) t[i] = new((VkMemoryPropertyFlags)types[i * 2], types[i * 2 + 1]);
        var h = new ulong[mem.memoryHeapCount];
        for (int i = 0; i < h.Length; i++) h[i] = *(ulong*)(heaps + i * 16);
        return VulkanMemoryPlacement.RankDeviceLocalFallback(t, h, typeBits, failedTypeIndex);
    }

    /// <summary>
    /// Size in bytes of the largest <c>DEVICE_LOCAL</c> memory heap — the effective VRAM budget for
    /// weight/KV/compute allocations. On a discrete GPU this is the dedicated VRAM; on a UMA part
    /// (Strix Halo iGPU, Intel Arc integrated) it is the driver-reported device-local carve-out of
    /// system RAM, which is typically far smaller than total system memory and is the real ceiling
    /// for how many model layers that device can hold when spanning.
    /// </summary>
    public unsafe long DeviceLocalHeapBytes()
    {
        VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var mem);
        byte* heaps = (byte*)mem.memoryHeaps; // 16-byte entries: u64 size, u32 flags, padding
        long max = 0;
        for (uint i = 0; i < mem.memoryHeapCount; i++)
        {
            ulong size = *(ulong*)(heaps + i * 16);
            uint flags = *(uint*)(heaps + i * 16 + 8);
            if ((flags & (uint)VkMemoryHeapFlags.DeviceLocal) != 0)
                max = Math.Max(max, (long)size);
        }
        return DotLLM.Core.Configuration.DeviceMemoryBudget.ClampSimulatedCapacity(max);   // #1295
    }

    /// <summary>
    /// Bytes of weights this device can hold resident: <see cref="DeviceLocalHeapBytes"/> on a discrete GPU; on an
    /// integrated GPU also the non-device-local heaps (the 512 MB-BIOS-split GTT heap, issue #812).
    /// </summary>
    public unsafe long ResidentCapacityBytes()
    {
        VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var mem);
        byte* heaps = (byte*)mem.memoryHeaps; // 16-byte entries: u64 size, u32 flags, padding
        var sizes = new ulong[mem.memoryHeapCount];
        var flags = new VkMemoryHeapFlags[mem.memoryHeapCount];
        for (int i = 0; i < sizes.Length; i++)
        {
            sizes[i] = *(ulong*)(heaps + i * 16);
            flags[i] = (VkMemoryHeapFlags)(*(uint*)(heaps + i * 16 + 8));
        }
        return DotLLM.Core.Configuration.DeviceMemoryBudget.ClampSimulatedCapacity(   // #1295
            VulkanMemoryCapacity.ResidentCapacityBytes(sizes, flags, PhysicalDeviceTypeValue));
    }

    /// <summary>
    /// Copies <paramref name="source"/> through <paramref name="staging"/> into <paramref name="dst"/> at byte offset <paramref name="dstOffset"/> and waits: lets a caller stream a large
    /// device-local buffer through one bounded staging buffer, chunk by chunk (#2143).
    /// </summary>
    public unsafe void UploadToDeviceLocalAt(ReadOnlySpan<byte> source, Buffer staging, Buffer dst, ulong dstOffset)
    {
        if (source.Length > staging.Size)
            throw new ArgumentException("Staging buffer too small.", nameof(staging));
        if (dstOffset + (ulong)source.Length > (ulong)dst.Size)
            throw new ArgumentException("Destination buffer too small.", nameof(dst));
        if (source.Length == 0) return;
        nint mapped = MapMemoryWithRetry(staging.Memory, 0, (ulong)source.Length, "vkMapMemory staging");
        try { source.CopyTo(new Span<byte>((void*)mapped, source.Length)); }
        finally { VulkanApi.vkUnmapMemory(_device, staging.Memory); }
        CopyBufferRangeSynchronous(staging, dst, 0, dstOffset, (ulong)source.Length);
    }

    /// <summary>
    /// Copies <paramref name="source"/> bytes from host memory into
    /// <paramref name="dst"/> (which may be device-local, i.e. not
    /// host-mappable) via an intermediate <paramref name="staging"/> buffer.
    /// Records a <c>vkCmdCopyBuffer</c> on a transient command buffer and
    /// waits on a fence. <paramref name="staging"/> must be host-visible
    /// host-coherent and at least <paramref name="source"/>.Length bytes.
    /// </summary>
    /// <remarks>
    /// This is the weight-upload path. Callers pre-allocate one staging
    /// buffer sized for the largest single weight row/matrix and reuse it
    /// across all <c>vkCmdCopyBuffer</c> uploads — saves the per-upload
    /// <c>vkAllocateMemory</c>/<c>vkCreateBuffer</c> cost that would dominate
    /// at 30 layers × 7 matrices.
    /// </remarks>
    public unsafe void UploadToDeviceLocal(ReadOnlySpan<byte> source, Buffer staging, Buffer dst)
    {
        if (source.Length > staging.Size)
            throw new ArgumentException("Staging buffer too small.", nameof(staging));
        if (source.Length > dst.Size)
            throw new ArgumentException("Destination buffer too small.", nameof(dst));

        // 1. Copy host → staging.
        nint mapped = MapMemoryWithRetry(staging.Memory, 0, (ulong)source.Length, "vkMapMemory staging");
        try
        {
            source.CopyTo(new Span<byte>((void*)mapped, source.Length));
        }
        finally
        {
            VulkanApi.vkUnmapMemory(_device, staging.Memory);
        }

        // 2. Record + submit staging → dst copy, wait on fence.
        CopyBufferSynchronous(staging, dst, (ulong)source.Length);
    }

    // ────────────────────────────────────────────────────────────────
    // Deferred transfer primitives (issue #510)
    //
    // CopyBufferRangeSynchronous below allocates a command buffer and a
    // fence, submits, waits, and frees — per copy. VulkanStagingBuffer needs
    // to keep a copy in flight while the host fills the other slot, so it
    // owns long-lived command-buffer/fence pairs and drives them through
    // these three helpers instead.
    // ────────────────────────────────────────────────────────────────

    /// <summary>
    /// Allocates one primary command buffer from the device's transfer/compute
    /// pool, for a caller that will reuse it across many submissions. The
    /// caller owns it until <see cref="FreeTransferCommandBuffer"/>.
    /// </summary>
    internal nint AllocateTransferCommandBuffer()
    {
        nint pool = CreatePrivateCommandPool("AllocateTransferCommandBuffer");
        var cbai = new VkCommandBufferAllocateInfo
        {
            sType = VkStructureType.CommandBufferAllocateInfo,
            commandPool = pool,
            level = VkCommandBufferLevel.Primary,
            commandBufferCount = 1,
        };
        int rc = VulkanApi.vkAllocateCommandBuffers(_device, cbai, out nint cmdBuf);
        if (rc < 0) { DestroyPrivateCommandPool(pool); rc.ThrowOnError("vkAllocateCommandBuffers AllocateTransferCommandBuffer"); }
        _transferPools[cmdBuf] = pool;
        return cmdBuf;
    }

    /// <summary>
    /// A command pool used by exactly one command-buffer owner. Vulkan makes a <c>VkCommandPool</c> (and every command buffer allocated from it) externally synchronised for allocate, free, reset and
    /// all recording; the device-wide <see cref="_commandPool"/> shared by every model, loader and encoder could therefore not be used from two threads at once. Each long-lived command buffer
    /// (<see cref="SubmitContext"/>, staging slots, one-shot copies) now owns its pool, so concurrent recording on different threads touches no shared pool state (issue #2068).
    /// </summary>
    private nint CreatePrivateCommandPool(string site)
    {
        var cpInfo = new VkCommandPoolCreateInfo
        {
            sType = VkStructureType.CommandPoolCreateInfo,
            flags = VkCommandPoolCreateFlags.ResetCommandBuffer,
            queueFamilyIndex = QueueFamilyIndex,
        };
        VulkanApi.vkCreateCommandPool(_device, cpInfo, 0, out nint pool).ThrowOnError($"vkCreateCommandPool {site}");
        _privatePools[pool] = 0;
        return pool;
    }

    /// <summary>Destroys a pool from <see cref="CreatePrivateCommandPool"/> (and every command buffer allocated from it); a no-op when the device already drained it.</summary>
    private void DestroyPrivateCommandPool(nint pool)
    {
        if (pool != 0 && _privatePools.TryRemove(pool, out _)) VulkanApi.vkDestroyCommandPool(_device, pool, 0);
    }

    /// <summary>Frees a command buffer obtained from <see cref="AllocateTransferCommandBuffer"/>.</summary>
    internal void FreeTransferCommandBuffer(nint cmdBuf)
    {
        if (cmdBuf == 0) return;
        if (_transferPools.TryRemove(cmdBuf, out nint pool)) DestroyPrivateCommandPool(pool);   // frees the buffer with its private pool
    }

    /// <summary>Creates an unsignalled fence owned by the caller.</summary>
    internal nint CreateUnsignalledFence()
    {
        var fenceCi = new VkFenceCreateInfo { sType = VkStructureType.FenceCreateInfo };
        VulkanApi.vkCreateFence(_device, fenceCi, 0, out nint fence)
            .ThrowOnError("vkCreateFence CreateUnsignalledFence");
        return fence;
    }

    /// <summary>Destroys a fence from <see cref="CreateUnsignalledFence"/>.</summary>
    internal void DestroyOwnedFence(nint fence)
    {
        if (fence == 0) return;
        VulkanApi.vkDestroyFence(_device, fence, 0);
    }

    /// <summary>
    /// Records a single <c>vkCmdCopyBuffer</c> region into
    /// <paramref name="cmdBuf"/> and submits it signalling
    /// <paramref name="fence"/>. <b>Does not wait.</b> The caller must
    /// <see cref="WaitAndResetFence"/> before reusing either the command
    /// buffer, the fence, or the source memory.
    /// </summary>
    internal unsafe void SubmitCopyDeferred(
        nint cmdBuf, nint fence, Buffer src, Buffer dst,
        ulong srcOffset, ulong dstOffset, ulong size)
    {
        VulkanApi.vkResetCommandBuffer(cmdBuf, 0).ThrowOnError("vkResetCommandBuffer SubmitCopyDeferred");

        var begin = new VkCommandBufferBeginInfo
        {
            sType = VkStructureType.CommandBufferBeginInfo,
            flags = VkCommandBufferUsageFlags.OneTimeSubmit,
        };
        VulkanApi.vkBeginCommandBuffer(cmdBuf, begin).ThrowOnError("vkBeginCommandBuffer SubmitCopyDeferred");

        var region = new VkBufferCopy { srcOffset = srcOffset, dstOffset = dstOffset, size = size };
        VulkanApi.vkCmdCopyBuffer(cmdBuf, src.Handle, dst.Handle, 1, region);

        VulkanApi.vkEndCommandBuffer(cmdBuf).ThrowOnError("vkEndCommandBuffer SubmitCopyDeferred");

        nint cmdBufLocal = cmdBuf;
        var submit = new VkSubmitInfo
        {
            sType = VkStructureType.SubmitInfo,
            commandBufferCount = 1,
            pCommandBuffers = (nint)(&cmdBufLocal),
        };
        QueueSubmit(submit, fence, "vkQueueSubmit SubmitCopyDeferred");
    }

    /// <summary>Host-waits on <paramref name="fence"/> and resets it for reuse.</summary>
    internal void WaitAndResetFence(nint fence)
    {
        nint local = fence;
        VulkanApi.vkWaitForFences(_device, 1, local, waitAll: 1, ulong.MaxValue)
            .ThrowOnError("vkWaitForFences WaitAndResetFence");
        VulkanApi.vkResetFences(_device, 1, local).ThrowOnError("vkResetFences WaitAndResetFence");
    }

    /// <summary>
    /// Records a one-shot <c>vkCmdCopyBuffer</c> from offset 0 of
    /// <paramref name="src"/> to offset 0 of <paramref name="dst"/> and waits
    /// for it on a fence. Used by the device-local weight-upload path.
    /// </summary>
    public void CopyBufferSynchronous(Buffer src, Buffer dst, ulong size)
        => CopyBufferRangeSynchronous(src, dst, srcOffset: 0, dstOffset: 0, size: size);

    /// <summary>
    /// Records a one-shot <c>vkCmdCopyBuffer</c> between arbitrary offsets
    /// and waits for it on a fence. Used by the synchronous KV-cache update
    /// path (the fence-pipelined path uses <c>vkCmdCopyBuffer</c> directly
    /// against the forward pass's shared command buffer).
    /// </summary>
    public void CopyBufferRangeSynchronous(Buffer src, Buffer dst, ulong srcOffset, ulong dstOffset, ulong size)
    {
        nint cmdBuf = BeginOneShot("CopyBufferRangeSynchronous", out nint fence, out nint pool);
        var region = new VkBufferCopy { srcOffset = srcOffset, dstOffset = dstOffset, size = size };
        VulkanApi.vkCmdCopyBuffer(cmdBuf, src.Handle, dst.Handle, 1, region);
        SubmitOneShotAndWait("CopyBufferRangeSynchronous", cmdBuf, fence, pool);
    }

    /// <summary>Fills all of <paramref name="dst"/> with the 32-bit <paramref name="pattern"/> and waits (one-shot <c>vkCmdFillBuffer</c>).</summary>
    /// <param name="dst">Buffer to fill.</param>
    /// <param name="pattern">Repeated 4-byte pattern.</param>
    internal void FillBufferSynchronous(Buffer dst, uint pattern)
    {
        nint cmdBuf = BeginOneShot("FillBufferSynchronous", out nint fence, out nint pool);
        VulkanApi.vkCmdFillBuffer(cmdBuf, dst.Handle, 0, VkWholeSize, pattern);
        SubmitOneShotAndWait("FillBufferSynchronous", cmdBuf, fence, pool);
    }

    /// <summary>Fills <c>[offset, offset + size)</c> of every buffer in <paramref name="dsts"/> with <paramref name="pattern"/> in ONE one-shot submit (offset and size multiples of 4).</summary>
    internal void FillBufferRangesSynchronous(ReadOnlySpan<Buffer> dsts, ulong offset, ulong size, uint pattern)
    {
        nint cmdBuf = BeginOneShot("FillBufferRangesSynchronous", out nint fence, out nint pool);
        foreach (var dst in dsts) VulkanApi.vkCmdFillBuffer(cmdBuf, dst.Handle, offset, size, pattern);
        SubmitOneShotAndWait("FillBufferRangesSynchronous", cmdBuf, fence, pool);
    }

    private const ulong VkWholeSize = ulong.MaxValue;   // VK_WHOLE_SIZE

    /// <summary>Allocates a one-time command buffer and its fence and begins recording.</summary>
    private nint BeginOneShot(string site, out nint fence, out nint pool)
    {
        pool = CreatePrivateCommandPool(site);
        var cbai = new VkCommandBufferAllocateInfo
        {
            sType = VkStructureType.CommandBufferAllocateInfo,
            commandPool = pool,
            level = VkCommandBufferLevel.Primary,
            commandBufferCount = 1,
        };
        int arc = VulkanApi.vkAllocateCommandBuffers(_device, cbai, out nint cmdBuf);
        if (arc < 0) { DestroyPrivateCommandPool(pool); arc.ThrowOnError($"vkAllocateCommandBuffers {site}"); }

        var fenceCi = new VkFenceCreateInfo { sType = VkStructureType.FenceCreateInfo };
        if (VulkanApi.vkCreateFence(_device, fenceCi, 0, out fence) is var rc and < 0)
        {
            DestroyPrivateCommandPool(pool);
            rc.ThrowOnError($"vkCreateFence {site}");
        }

        var begin = new VkCommandBufferBeginInfo
        {
            sType = VkStructureType.CommandBufferBeginInfo,
            flags = VkCommandBufferUsageFlags.OneTimeSubmit,
        };
        if (VulkanApi.vkBeginCommandBuffer(cmdBuf, begin) is var brc and < 0)
        {
            VulkanApi.vkDestroyFence(_device, fence, 0);
            DestroyPrivateCommandPool(pool);
            brc.ThrowOnError($"vkBeginCommandBuffer {site}");
        }
        return cmdBuf;
    }

    /// <summary>Ends, submits and waits for a <see cref="BeginOneShot"/> command buffer, then frees it, its fence and its private pool.</summary>
    private unsafe void SubmitOneShotAndWait(string site, nint cmdBuf, nint fence, nint pool)
    {
        try
        {
            VulkanApi.vkEndCommandBuffer(cmdBuf).ThrowOnError($"vkEndCommandBuffer {site}");

            var submit = new VkSubmitInfo
            {
                sType = VkStructureType.SubmitInfo,
                commandBufferCount = 1,
                pCommandBuffers = (nint)(&cmdBuf),
            };
            QueueSubmit(submit, fence, $"vkQueueSubmit {site}");

            nint fenceLocal = fence;
            VulkanApi.vkWaitForFences(_device, 1, fenceLocal, waitAll: 1, ulong.MaxValue).ThrowOnError($"vkWaitForFences {site}");
        }
        finally
        {
            VulkanApi.vkDestroyFence(_device, fence, 0);
            DestroyPrivateCommandPool(pool);
        }
    }

    /// <summary>
    /// <c>VkPhysicalDeviceProperties.deviceType</c> of the selected physical
    /// device — one of the <see cref="VkPhysicalDeviceType"/> constants. Read
    /// on demand; used to gate the zero-copy host-pointer import (issue #507).
    /// </summary>
    internal unsafe int PhysicalDeviceTypeValue
    {
        get
        {
            VulkanApi.vkGetPhysicalDeviceProperties(_physicalDevice, out var props);
            return props.deviceType;
        }
    }

    /// <summary>
    /// Picks a memory type index for an imported host pointer. The candidate
    /// <paramref name="typeBits"/> is the intersection of
    /// <c>vkGetBufferMemoryRequirements.memoryTypeBits</c> and
    /// <c>VkMemoryHostPointerPropertiesEXT.memoryTypeBits</c>; both filters
    /// have already been applied by the caller. Thin wrapper over
    /// <see cref="TrySelectHostImportMemoryType"/> — see that method for the
    /// UMA-gating rationale (issue #507).
    /// </summary>
    internal unsafe bool TryFindHostImportMemoryType(uint typeBits, out uint memoryTypeIndex)
    {
        VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var mem);
        uint* types = (uint*)mem.memoryTypes;

        // VK_MAX_MEMORY_TYPES == 32; memoryTypes is an array of 8-byte entries
        // (u32 propertyFlags, u32 heapIndex).
        uint count = Math.Min(mem.memoryTypeCount, 32u);
        Span<VkMemoryPropertyFlags> flags = stackalloc VkMemoryPropertyFlags[(int)count];
        for (uint i = 0; i < count; i++)
            flags[(int)i] = (VkMemoryPropertyFlags)types[i * 2];

        return TrySelectHostImportMemoryType(
            typeBits, flags, PhysicalDeviceTypeValue, out memoryTypeIndex);
    }

    /// <summary>
    /// Pure memory-type selection for a <c>VK_EXT_external_memory_host</c>
    /// import. Returns false outright unless <paramref name="deviceType"/> is
    /// an integrated GPU (or a software/CPU device); otherwise returns the
    /// lowest index set in <paramref name="typeBits"/> whose property flags
    /// include <c>HOST_VISIBLE</c>. Index <c>i</c> of
    /// <paramref name="memoryTypes"/> is memory type <c>i</c>. There is
    /// deliberately no permissive "any type" fallback — a memory type that is
    /// not host-visible is nonsense for imported host memory.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the UMA gate for the zero-copy weight import (issue #507).
    /// Imported host memory is system RAM by construction. On an integrated
    /// GPU that RAM <i>is</i> the GPU's memory, so the import is a genuine
    /// zero-copy win. On a discrete GPU the weights would never reach VRAM and
    /// every matmul would read them across PCIe for the model's lifetime —
    /// presenting as mysteriously slow inference rather than as an error, so
    /// the import is refused and the caller's staging path runs instead.
    /// </para>
    /// <para>
    /// <b>Why the device type and not the memory properties.</b> The issue
    /// proposed requiring the chosen type to be <c>DEVICE_LOCAL</c> as well as
    /// <c>HOST_VISIBLE</c>, on the theory that on UMA every heap is both. That
    /// was implemented and <b>measured to be false on the target hardware</b>:
    /// on Strix Halo (gfx1151, amdvlk/Windows) the driver partitions the one
    /// physical DRAM into a GTT heap 0 — host-visible, <i>not</i> flagged
    /// device-local — and a device-local VRAM carve-out heap 1, and
    /// <c>vkGetMemoryHostPointerPropertiesEXT</c> reports masks
    /// <c>0x2222</c> (foreign memory) / <c>0xAAAA</c> (host allocation), all of
    /// which are heap-0 types. The device-local types 2/10 are not importable.
    /// A <c>DEVICE_LOCAL</c> requirement therefore refuses on UMA too — it
    /// keys on driver heap bookkeeping, not on locality, and cannot
    /// discriminate the two cases. The device type can.
    /// </para>
    /// <para>
    /// <c>Cpu</c> (software rasterizers such as lavapipe) is allowed for the
    /// same reason as an iGPU: there is no separate device memory to miss.
    /// <c>Other</c> and <c>VirtualGpu</c> are refused conservatively — staging
    /// is always correct, only slower to load.
    /// </para>
    /// </remarks>
    /// <param name="typeBits">Candidate memory-type mask (bit <c>i</c> = type <c>i</c>).</param>
    /// <param name="memoryTypes">Property flags of each memory type, indexed by type index.</param>
    /// <param name="deviceType">The device's <c>VkPhysicalDeviceType</c> value.</param>
    /// <param name="memoryTypeIndex">The selected memory type index; 0 when the method returns false.</param>
    internal static bool TrySelectHostImportMemoryType(
        uint typeBits, ReadOnlySpan<VkMemoryPropertyFlags> memoryTypes, int deviceType,
        out uint memoryTypeIndex)
    {
        memoryTypeIndex = 0;

        if (deviceType is not (VkPhysicalDeviceType.IntegratedGpu or VkPhysicalDeviceType.Cpu))
            return false;

        for (int i = 0; i < memoryTypes.Length && i < 32; i++)
        {
            if ((typeBits & (1u << i)) == 0) continue;
            if ((memoryTypes[i] & VkMemoryPropertyFlags.HostVisible) == 0) continue;
            memoryTypeIndex = (uint)i;
            return true;
        }

        return false;
    }

    private unsafe uint FindMemoryType(uint typeBits, VkMemoryPropertyFlags required)
    {
        if (TryFindMemoryType(typeBits, required, excluded: default, out uint idx))
            return idx;
        throw new VulkanException(-3,
            $"No memory type satisfies typeBits=0x{typeBits:X8} and flags={required}.");
    }

    private unsafe bool TryFindMemoryType(
        uint typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags excluded,
        out uint memoryTypeIndex)
    {
        VulkanApi.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, out var mem);
        // memoryTypes is an array of 8-byte entries: u32 propertyFlags, u32 heapIndex.
        uint* types = (uint*)mem.memoryTypes;
        for (uint i = 0; i < mem.memoryTypeCount; i++)
        {
            if ((typeBits & (1u << (int)i)) == 0) continue;
            var flags = (VkMemoryPropertyFlags)types[i * 2];
            if ((flags & required) != required) continue;
            if (excluded != default && (flags & excluded) != 0) continue;
            memoryTypeIndex = i;
            return true;
        }
        memoryTypeIndex = 0;
        return false;
    }

    /// <summary>Copies <paramref name="source"/> from host memory into the start of <paramref name="dst"/>.</summary>
    /// <remarks>
    /// When <paramref name="dst"/> is device-local-only (a discrete GPU's VRAM, or —
    /// as issue #370's CPU-MoE-offload host round-trip discovered — a scratch buffer
    /// allocated strictly DEVICE_LOCAL even on a UMA part) the host cannot map it
    /// directly, so the bytes are staged through a transient host-visible buffer and
    /// <c>vkCmdCopyBuffer</c>'d across (mirrors <see cref="UploadToDeviceLocal"/> /
    /// the <see cref="Download"/> readback-side fix, #364).
    /// </remarks>
    public unsafe void Upload(ReadOnlySpan<float> source, Buffer dst)
    {
        long bytes = (long)source.Length * sizeof(float);
        if (bytes > dst.Size)
            throw new ArgumentException("Source larger than destination buffer.", nameof(source));

        if (!dst.IsHostVisible)
        {
            using Buffer staging = Allocate(bytes);
            UploadToDeviceLocal(MemoryMarshal.AsBytes(source), staging, dst);
            return;
        }

        nint mapped = MapMemoryWithRetry(dst.Memory, 0, (ulong)bytes, "vkMapMemory");
        try
        {
            var destSpan = new Span<float>((void*)mapped, source.Length);
            source.CopyTo(destSpan);
        }
        finally
        {
            VulkanApi.vkUnmapMemory(_device, dst.Memory);
        }
    }

    /// <summary>
    /// Copies raw <paramref name="source"/> bytes from host memory into the start of <paramref name="dst"/>.
    /// Used for quantized weight blobs (Q8_0, Q4_K, etc.) where the GPU sees the
    /// data as <c>uint[]</c> and the shader extracts bytes.
    /// </summary>
    /// <remarks>
    /// Stages through a transient host-visible buffer when <paramref name="dst"/> is
    /// device-local-only — see the <see cref="Upload(ReadOnlySpan{float}, Buffer)"/> remarks.
    /// </remarks>
    public unsafe void Upload(ReadOnlySpan<byte> source, Buffer dst)
    {
        if (source.Length > dst.Size)
            throw new ArgumentException("Source larger than destination buffer.", nameof(source));

        if (!dst.IsHostVisible)
        {
            using Buffer staging = Allocate(source.Length);
            UploadToDeviceLocal(source, staging, dst);
            return;
        }

        nint mapped = MapMemoryWithRetry(dst.Memory, 0, (ulong)source.Length, "vkMapMemory");
        try
        {
            var destSpan = new Span<byte>((void*)mapped, source.Length);
            source.CopyTo(destSpan);
        }
        finally
        {
            VulkanApi.vkUnmapMemory(_device, dst.Memory);
        }
    }

    /// <summary>
    /// Copies rows <paramref name="rowIds"/> of a host table (<paramref name="tableBase"/>, <paramref name="rowCount"/> rows of
    /// <paramref name="rowBytes"/>) into the host-visible <paramref name="dst"/>, packed in order, under one mapping (#1161).
    /// </summary>
    /// <param name="dst">Host-visible destination of at least <c>rowIds.Length * rowBytes</c> bytes.</param>
    /// <param name="tableBase">Host address of row 0.</param>
    /// <param name="rowBytes">Bytes per row.</param>
    /// <param name="rowCount">Rows in the table (ids are range-checked).</param>
    /// <param name="rowIds">Rows to copy.</param>
    public unsafe void UploadRows(Buffer dst, nint tableBase, int rowBytes, int rowCount, ReadOnlySpan<int> rowIds)
    {
        long bytes = (long)rowIds.Length * rowBytes;
        if (!dst.IsHostVisible) throw new ArgumentException("Destination must be host-visible.", nameof(dst));
        if (bytes > dst.Size) throw new ArgumentException("Destination too small.", nameof(dst));
        foreach (int id in rowIds)
            if ((uint)id >= (uint)rowCount) throw new ArgumentOutOfRangeException(nameof(rowIds), $"Row {id} is out of range");
        nint mapped = MapMemoryWithRetry(dst.Memory, 0, (ulong)bytes, "vkMapMemory");
        try
        {
            for (int t = 0; t < rowIds.Length; t++)
                System.Buffer.MemoryCopy((void*)(tableBase + (nint)((long)rowIds[t] * rowBytes)), (void*)(mapped + (nint)((long)t * rowBytes)), rowBytes, rowBytes);
        }
        finally
        {
            VulkanApi.vkUnmapMemory(_device, dst.Memory);
        }
    }

    /// <summary>Copies from the start of <paramref name="src"/> into <paramref name="destination"/> host memory.</summary>
    /// <remarks>
    /// When <paramref name="src"/> is device-local-only (a discrete GPU's VRAM — see
    /// <see cref="Buffer.IsHostVisible"/>) the host cannot map it, so the bytes are first copied into a
    /// transient host-visible staging buffer via <c>vkCmdCopyBuffer</c> and that is mapped instead. On
    /// UMA parts the device-local memory is host-visible, so it is mapped directly (no copy). This is the
    /// readback mirror of <see cref="UploadToDeviceLocal"/>; the bug it fixes only surfaces on a discrete
    /// GPU (e.g. the cross-device KV handoff reading a prefill cache out of an RTX 3060's VRAM).
    /// </remarks>
    public unsafe void Download(Buffer src, Span<float> destination)
    {
        if (destination.IsEmpty) return;
        long bytes = (long)destination.Length * sizeof(float);
        if (bytes > src.Size)
            throw new ArgumentException("Destination larger than source buffer.", nameof(destination));

        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        if (!src.IsHostVisible)
        {
            // Device-local-only source: stage device → host-visible buffer, then map the staging copy. The staging buffer is only ever
            // read by the host, so it is HOST_CACHED: the plain host-visible type is write-combined on AMD/Windows (#2523).
            using Buffer staging = AllocateHostReadback(bytes);
            CopyBufferRangeSynchronous(src, staging, srcOffset: 0, dstOffset: 0, size: (ulong)bytes);
            DownloadHostVisible(staging, destination, bytes);
        }
        else
        {
            DownloadHostVisible(src, destination, bytes);
        }
        Interlocked.Add(ref _downloadTicks, System.Diagnostics.Stopwatch.GetTimestamp() - t0);
    }

    private unsafe void DownloadHostVisible(Buffer src, Span<float> destination, long bytes)
    {
        Interlocked.Add(ref _downloadBytes, bytes);
        Interlocked.Increment(ref _downloadCount);
        if (!src.IsHostCached) Interlocked.Add(ref _downloadUncachedBytes, bytes);
        nint mapped = MapMemoryWithRetry(src.Memory, 0, (ulong)bytes, "vkMapMemory");
        try
        {
            var srcSpan = new ReadOnlySpan<float>((void*)mapped, destination.Length);
            srcSpan.CopyTo(destination);
        }
        finally
        {
            VulkanApi.vkUnmapMemory(_device, src.Memory);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_device != 0)
        {
            // Not under s_lifecycleLock: this only waits on work already
            // submitted to *this* device's queue, it does not touch the
            // loader's instance/device create-destroy tables, so it cannot
            // race another thread's Create()/Dispose() the way the calls
            // below can.
            // vkDeviceWaitIdle needs every queue of the device externally synchronised, like vkQueueSubmit (#2068).
            lock (_queueLock) VulkanApi.vkDeviceWaitIdle(_device);
        }

        DotLLM.Vulkan.Kernels.GdnGateNarrowF32Kernel.Forget(this);
        DotLLM.Vulkan.DirectStorage.DirectWeightStore.Forget(this);

        // #369: vkDestroyDevice/vkDestroyInstance are the teardown half of
        // the same loader-level create-vs-allocate race that crashed
        // vkCreateDevice (see s_lifecycleLock's doc comment) — a destroy on
        // one thread racing a create, OR racing an in-flight allocation, on
        // another thread is the same hazard class, so destroy takes the
        // exclusive WRITE lock same as CreateCore (it waits for any
        // in-flight read-locked allocation to finish first).
        // vkDestroyCommandPool is included since it runs against the
        // device inside the same window.
        s_lifecycleLock.EnterWriteLock();
        try
        {
            if (_commandPool != 0)
            {
                VulkanApi.vkDestroyCommandPool(_device, _commandPool, 0);
                _commandPool = 0;
            }
            // Private pools whose owner was never disposed (see _privatePools): vkDestroyDevice needs every child object destroyed first.
            foreach (var pool in _privatePools.Keys)
                if (_privatePools.TryRemove(pool, out _)) VulkanApi.vkDestroyCommandPool(_device, pool, 0);
            _transferPools.Clear();
            foreach (var pool in _overflowDescriptorPools.Keys)   // #2143: descriptor pools chained by a full DescriptorSetCache
                if (_overflowDescriptorPools.TryRemove(pool, out _)) VulkanApi.vkDestroyDescriptorPool(_device, pool, 0);
            if (_device != 0)
            {
                VulkanApi.vkDestroyDevice(_device, 0);
                _device = 0;
            }
            if (_instance != 0)
            {
                VulkanApi.vkDestroyInstance(_instance, 0);
                _instance = 0;
            }
        }
        finally
        {
            s_lifecycleLock.ExitWriteLock();
        }
    }

    // ────────────────────────────────────────────────────────────────
    // External semaphores (cross-API sync with CUDA — M3 async handoff)
    // ────────────────────────────────────────────────────────────────

    /// <summary>
    /// Creates a binary <c>VkSemaphore</c> that may be exported as a Win32 HANDLE
    /// of <paramref name="handleType"/> (OPAQUE_WIN32 or D3D12_FENCE) for import
    /// into CUDA. Requires <see cref="HasExternalSemaphoreWin32"/>; the caller
    /// owns the returned handle and must release it via <see cref="DestroySemaphore"/>.
    /// </summary>
    /// <param name="handleType">The external handle type the semaphore will be exported as.</param>
    /// <returns>The created <c>VkSemaphore</c> handle.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the device did not enable the external-semaphore-win32 extension.</exception>
    public unsafe nint CreateExportableSemaphore(
        ExternalSemaphoreHandleType handleType = ExternalSemaphoreHandleType.OpaqueWin32)
    {
        if (!HasExternalSemaphoreWin32)
            throw new InvalidOperationException(
                "Device does not support VK_KHR_external_semaphore_win32 — cannot export a semaphore to CUDA.");

        var exportInfo = new VkExportSemaphoreCreateInfo
        {
            sType = VkStructureType.ExportSemaphoreCreateInfo,
            handleTypes = (uint)ToVkHandleType(handleType),
        };

        var ci = new VkSemaphoreCreateInfo
        {
            sType = VkStructureType.SemaphoreCreateInfo,
            pNext = (nint)(&exportInfo),
        };

        VulkanApi.vkCreateSemaphore(_device, ci, 0, out nint semaphore)
            .ThrowOnError("vkCreateSemaphore (exportable)");
        return semaphore;
    }

    /// <summary>
    /// Exports the Win32 HANDLE for an exportable semaphore created by
    /// <see cref="CreateExportableSemaphore"/>. The returned HANDLE is owned by
    /// the caller; once CUDA has imported it (CUDA duplicates the handle on
    /// import for OPAQUE_WIN32), the caller must <c>CloseHandle</c> this copy.
    /// </summary>
    /// <param name="semaphore">The exportable semaphore handle.</param>
    /// <param name="handleType">Must match the type the semaphore was created with.</param>
    /// <returns>The Win32 NT HANDLE referencing the semaphore.</returns>
    public unsafe nint GetSemaphoreWin32Handle(
        nint semaphore,
        ExternalSemaphoreHandleType handleType = ExternalSemaphoreHandleType.OpaqueWin32)
    {
        nint fn = VulkanApi.vkGetDeviceProcAddr(_device, "vkGetSemaphoreWin32HandleKHR");
        if (fn == 0)
            throw new VulkanException(-3,
                "vkGetSemaphoreWin32HandleKHR not resolvable — extension not enabled at device create.");

        var getInfo = new VkSemaphoreGetWin32HandleInfoKhr
        {
            sType = VkStructureType.SemaphoreGetWin32HandleInfoKhr,
            semaphore = semaphore,
            handleType = (uint)ToVkHandleType(handleType),
        };

        var getHandle = Marshal.GetDelegateForFunctionPointer<VkGetSemaphoreWin32HandleKHR>(fn);
        getHandle(_device, getInfo, out nint handle).ThrowOnError("vkGetSemaphoreWin32HandleKHR");
        return handle;
    }

    /// <summary>
    /// Creates an exportable <b>timeline</b> <c>VkSemaphore</c> for the
    /// cross-vendor M3 handoff. A timeline semaphore is required for the
    /// <see cref="ExternalSemaphoreHandleType.D3D12Fence"/> handle type, which is
    /// the form CUDA can import from an Intel-Arc Vulkan device (the
    /// <see cref="ExternalSemaphoreHandleType.OpaqueWin32"/> binary form fails
    /// <c>cuImportExternalSemaphore</c> on the Arc→NVIDIA pairing). The semaphore
    /// starts at counter value <paramref name="initialValue"/> and is advanced by
    /// each <see cref="SubmitContext.SubmitAndSignalTimeline"/> call.
    /// </summary>
    /// <param name="handleType">External handle type — D3D12_FENCE for the working cross-vendor path.</param>
    /// <param name="initialValue">Initial timeline counter value (typically 0).</param>
    /// <returns>The created timeline <c>VkSemaphore</c> handle.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the device did not enable the external-semaphore-win32 extension.</exception>
    public unsafe nint CreateExportableTimelineSemaphore(
        ExternalSemaphoreHandleType handleType = ExternalSemaphoreHandleType.D3D12Fence,
        ulong initialValue = 0)
    {
        if (!HasExternalSemaphoreWin32)
            throw new InvalidOperationException(
                "Device does not support VK_KHR_external_semaphore_win32 — cannot export a semaphore to CUDA.");

        // pNext chain: VkSemaphoreCreateInfo -> VkExportSemaphoreCreateInfo -> VkSemaphoreTypeCreateInfo.
        var typeInfo = new VkSemaphoreTypeCreateInfo
        {
            sType = VkStructureType.SemaphoreTypeCreateInfo,
            semaphoreType = VkSemaphoreType.Timeline,
            initialValue = initialValue,
        };

        var exportInfo = new VkExportSemaphoreCreateInfo
        {
            sType = VkStructureType.ExportSemaphoreCreateInfo,
            pNext = (nint)(&typeInfo),
            handleTypes = (uint)ToVkHandleType(handleType),
        };

        var ci = new VkSemaphoreCreateInfo
        {
            sType = VkStructureType.SemaphoreCreateInfo,
            pNext = (nint)(&exportInfo),
        };

        VulkanApi.vkCreateSemaphore(_device, ci, 0, out nint semaphore)
            .ThrowOnError("vkCreateSemaphore (exportable timeline)");
        return semaphore;
    }

    /// <summary>Destroys a semaphore previously created by <see cref="CreateExportableSemaphore"/>.</summary>
    /// <param name="semaphore">The semaphore handle; no-op when zero.</param>
    public void DestroySemaphore(nint semaphore)
    {
        if (semaphore != 0)
            VulkanApi.vkDestroySemaphore(_device, semaphore, 0);
    }

    // Delegate matching vkGetShaderInfoAMD (VK_AMD_shader_info). Resolved
    // lazily via vkGetDeviceProcAddr after device creation (the extension must
    // have been enabled at vkCreateDevice) — same pattern as
    // vkGetSemaphoreWin32HandleKHR above.
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private unsafe delegate int VkGetShaderInfoAMD(
        nint device, nint pipeline, uint shaderStage, int infoType,
        ref nuint pInfoSize, void* pInfo);

    /// <summary>
    /// Queries the driver's actual post-compile shader statistics (physical/
    /// used VGPR and SGPR counts, LDS usage, scratch memory usage) for a
    /// compiled compute pipeline via <c>VK_AMD_shader_info</c>. Ground-truth
    /// diagnostic — unlike SPIR-V-level IR inspection, this reflects what the
    /// driver's own ISA backend actually allocated, including register spill
    /// and LDS bank layout the SPIR-V disassembly cannot show.
    /// </summary>
    /// <param name="pipeline">The <c>VkPipeline</c> handle (e.g. <c>ComputePipeline.Pipeline</c>).</param>
    /// <param name="shaderStage">Defaults to the compute stage — the only stage dotLLM's compute kernels use.</param>
    /// <exception cref="InvalidOperationException">Thrown when the device did not enable <c>VK_AMD_shader_info</c> (see <see cref="HasShaderInfoAmd"/>).</exception>
    /// <exception cref="VulkanException">Thrown when the driver rejects the query (non-AMD driver, wrong pipeline type).</exception>
    internal unsafe VkShaderStatisticsInfoAmd GetShaderStatisticsAmd(
        nint pipeline, uint shaderStage = VkShaderStageFlags.Compute)
    {
        if (!HasShaderInfoAmd)
            throw new InvalidOperationException(
                "Device does not support VK_AMD_shader_info — cannot query shader statistics.");

        nint fn = VulkanApi.vkGetDeviceProcAddr(_device, "vkGetShaderInfoAMD");
        if (fn == 0)
            throw new VulkanException(-3,
                "vkGetShaderInfoAMD not resolvable — extension not enabled at device create.");

        var getShaderInfo = Marshal.GetDelegateForFunctionPointer<VkGetShaderInfoAMD>(fn);

        VkShaderStatisticsInfoAmd stats = default;
        nuint infoSize = (nuint)sizeof(VkShaderStatisticsInfoAmd);
        int r = getShaderInfo(
            _device, pipeline, shaderStage, VkShaderInfoTypeAmd.Statistics,
            ref infoSize, &stats);
        r.ThrowOnError("vkGetShaderInfoAMD");
        return stats;
    }

    /// <summary>
    /// DIAGNOSTIC ONLY (temporary, for the #390-followup investigation): calls
    /// <c>vkGetShaderInfoAMD</c> with <c>pInfo=null</c> to fetch the driver's
    /// self-reported required buffer size for <c>VkShaderStatisticsInfoAMD</c>,
    /// to check it against our assumed C# struct layout (<c>sizeof</c> should
    /// be 72 bytes per the Vulkan spec's C struct).
    /// </summary>
    internal unsafe int GetShaderInfoAmdReportedSize(nint pipeline, uint shaderStage = VkShaderStageFlags.Compute)
    {
        nint fn = VulkanApi.vkGetDeviceProcAddr(_device, "vkGetShaderInfoAMD");
        if (fn == 0) throw new VulkanException(-3, "vkGetShaderInfoAMD not resolvable.");
        var getShaderInfo = Marshal.GetDelegateForFunctionPointer<VkGetShaderInfoAMD>(fn);
        nuint size = 0;
        int r = getShaderInfo(_device, pipeline, shaderStage, VkShaderInfoTypeAmd.Statistics, ref size, null);
        r.ThrowOnError("vkGetShaderInfoAMD (size query)");
        return (int)size;
    }

    /// <summary>
    /// DIAGNOSTIC ONLY (issue #241): returns the driver's ISA disassembly text for
    /// a compiled compute pipeline via <c>VK_AMD_shader_info</c>. On the AMD
    /// proprietary driver (LLPC) the blob carries PAL metadata that names the
    /// wavefront size the stage was compiled for — the ground truth that
    /// <c>VkPipelineExecutablePropertiesKHR.subgroupSize</c> does NOT give on this
    /// driver (it reports the workgroup size there instead).
    /// </summary>
    internal unsafe string GetShaderDisassemblyAmd(nint pipeline, uint shaderStage = VkShaderStageFlags.Compute)
    {
        if (!HasShaderInfoAmd)
            throw new InvalidOperationException(
                "Device does not support VK_AMD_shader_info — cannot query shader disassembly.");

        nint fn = VulkanApi.vkGetDeviceProcAddr(_device, "vkGetShaderInfoAMD");
        if (fn == 0)
            throw new VulkanException(-3, "vkGetShaderInfoAMD not resolvable.");
        var getShaderInfo = Marshal.GetDelegateForFunctionPointer<VkGetShaderInfoAMD>(fn);

        nuint size = 0;
        getShaderInfo(_device, pipeline, shaderStage, VkShaderInfoTypeAmd.Disassembly, ref size, null)
            .ThrowOnError("vkGetShaderInfoAMD (disassembly size)");
        if (size == 0) return string.Empty;

        byte[] buffer = new byte[(int)size];
        fixed (byte* p = buffer)
        {
            nuint sz = size;
            getShaderInfo(_device, pipeline, shaderStage, VkShaderInfoTypeAmd.Disassembly, ref sz, p)
                .ThrowOnError("vkGetShaderInfoAMD (disassembly)");
        }
        int len = Array.IndexOf(buffer, (byte)0);
        return System.Text.Encoding.UTF8.GetString(buffer, 0, len < 0 ? buffer.Length : len);
    }

    // Delegate matching vkGetPipelineExecutablePropertiesKHR
    // (VK_KHR_pipeline_executable_properties). Resolved lazily via
    // vkGetDeviceProcAddr — same pattern as vkGetShaderInfoAMD above.
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private unsafe delegate int VkGetPipelineExecutablePropertiesKHR(
        nint device, VkPipelineInfoKhr* pPipelineInfo,
        uint* pExecutableCount, VkPipelineExecutablePropertiesKhr* pProperties);

    /// <summary>
    /// One compiled executable of a pipeline, as reported by
    /// <c>vkGetPipelineExecutablePropertiesKHR</c>.
    /// </summary>
    /// <param name="Name">Driver's name for the executable (e.g. "compute").</param>
    /// <param name="Description">Driver's free-text description.</param>
    /// <param name="SubgroupSize">
    /// The wave width the driver ACTUALLY compiled this executable for. This is
    /// the only introspection API in the codebase that reports it — it is
    /// invisible to timing A/Bs, to SPIR-V disassembly, and to
    /// <c>VK_AMD_shader_info</c>'s statistics (issue #241).
    /// </param>
    public readonly record struct PipelineExecutableInfo(string Name, string Description, uint SubgroupSize);

    /// <summary>
    /// Reports the compiled executables of <paramref name="pipeline"/>, including
    /// the driver's actual per-executable subgroup (wave) size, via
    /// <c>VK_KHR_pipeline_executable_properties</c>. Diagnostic only.
    /// </summary>
    /// <param name="pipeline">The <c>VkPipeline</c> handle (e.g. <c>ComputePipeline.Pipeline</c>).</param>
    /// <exception cref="InvalidOperationException">Thrown when the device did not enable the extension (see <see cref="HasPipelineExecutableProperties"/>).</exception>
    public unsafe IReadOnlyList<PipelineExecutableInfo> GetPipelineSubgroupSizes(nint pipeline)
    {
        if (!HasPipelineExecutableProperties)
            throw new InvalidOperationException(
                "Device does not support VK_KHR_pipeline_executable_properties — cannot query the compiled subgroup size.");

        nint fn = VulkanApi.vkGetDeviceProcAddr(_device, "vkGetPipelineExecutablePropertiesKHR");
        if (fn == 0)
            throw new VulkanException(-3,
                "vkGetPipelineExecutablePropertiesKHR not resolvable — extension not enabled at device create.");

        var query = Marshal.GetDelegateForFunctionPointer<VkGetPipelineExecutablePropertiesKHR>(fn);

        var info = new VkPipelineInfoKhr
        {
            sType = VkStructureType.PipelineInfoKhr,
            pipeline = pipeline,
        };

        uint count = 0;
        query(_device, &info, &count, null).ThrowOnError("vkGetPipelineExecutablePropertiesKHR (count)");
        if (count == 0)
            return Array.Empty<PipelineExecutableInfo>();

        var props = new VkPipelineExecutablePropertiesKhr[count];
        for (int i = 0; i < props.Length; i++)
            props[i].sType = VkStructureType.PipelineExecutablePropertiesKhr;

        var results = new PipelineExecutableInfo[count];
        fixed (VkPipelineExecutablePropertiesKhr* p = props)
        {
            query(_device, &info, &count, p).ThrowOnError("vkGetPipelineExecutablePropertiesKHR");
            for (uint i = 0; i < count; i++)
            {
                results[i] = new PipelineExecutableInfo(
                    ReadFixedUtf8(p[i].name, VkPipelineExecutablePropertiesKhr.MaxDescriptionSize),
                    ReadFixedUtf8(p[i].description, VkPipelineExecutablePropertiesKhr.MaxDescriptionSize),
                    p[i].subgroupSize);
            }
        }
        return results;
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private unsafe delegate int VkGetPipelineExecutableStatisticsKHR(
        nint device, VkPipelineExecutableInfoKhr* pExecutableInfo,
        uint* pStatisticCount, VkPipelineExecutableStatisticKhr* pStatistics);

    /// <summary>One driver statistic of a compiled pipeline executable (#2480); <paramref name="Value"/> is pre-formatted.</summary>
    public readonly record struct PipelineExecutableStatistic(string Name, string Value);

    /// <summary>
    /// The driver's statistics for executable <paramref name="executableIndex"/> of <paramref name="pipeline"/>, via
    /// <c>vkGetPipelineExecutableStatisticsKHR</c> (the query behind llama.cpp's <c>GGML_VK_PIPELINE_STATS</c>). On Intel this
    /// carries the compiled SIMD width, scratch (spill) bytes and instruction counts. Diagnostic only; a driver may report
    /// nothing unless the pipeline was created with <c>CAPTURE_STATISTICS</c>, which <see cref="VulkanModule"/> sets when
    /// <see cref="VulkanModule.CapturePipelineStatisticsEnvVar"/> is <c>1</c>.
    /// </summary>
    public unsafe IReadOnlyList<PipelineExecutableStatistic> GetPipelineExecutableStatistics(nint pipeline, uint executableIndex = 0)
    {
        if (!HasPipelineExecutableProperties)
            throw new InvalidOperationException(
                "Device does not support VK_KHR_pipeline_executable_properties — cannot query pipeline statistics.");

        nint fn = VulkanApi.vkGetDeviceProcAddr(_device, "vkGetPipelineExecutableStatisticsKHR");
        if (fn == 0)
            throw new VulkanException(-3, "vkGetPipelineExecutableStatisticsKHR not resolvable.");
        var query = Marshal.GetDelegateForFunctionPointer<VkGetPipelineExecutableStatisticsKHR>(fn);

        var info = new VkPipelineExecutableInfoKhr
        {
            sType = VkStructureType.PipelineExecutableInfoKhr,
            pipeline = pipeline,
            executableIndex = executableIndex,
        };
        uint count = 0;
        query(_device, &info, &count, null).ThrowOnError("vkGetPipelineExecutableStatisticsKHR (count)");
        if (count == 0)
            return Array.Empty<PipelineExecutableStatistic>();

        var stats = new VkPipelineExecutableStatisticKhr[count];
        for (int i = 0; i < stats.Length; i++)
            stats[i].sType = VkStructureType.PipelineExecutableStatisticKhr;
        var results = new PipelineExecutableStatistic[count];
        fixed (VkPipelineExecutableStatisticKhr* p = stats)
        {
            query(_device, &info, &count, p).ThrowOnError("vkGetPipelineExecutableStatisticsKHR");
            for (uint i = 0; i < count; i++)
            {
                ulong raw = p[i].value;
                string value = p[i].format switch
                {
                    0 => ((uint)raw != 0).ToString(),
                    1 => ((long)raw).ToString(System.Globalization.CultureInfo.InvariantCulture),
                    2 => raw.ToString(System.Globalization.CultureInfo.InvariantCulture),
                    3 => BitConverter.Int64BitsToDouble((long)raw).ToString("G6", System.Globalization.CultureInfo.InvariantCulture),
                    _ => $"0x{raw:X}",
                };
                results[i] = new PipelineExecutableStatistic(
                    ReadFixedUtf8(p[i].name, VkPipelineExecutableStatisticKhr.MaxDescriptionSize), value);
            }
        }
        return results;
    }

    private static unsafe string ReadFixedUtf8(byte* p, int max)
    {
        int len = 0;
        while (len < max && p[len] != 0) len++;
        return System.Text.Encoding.UTF8.GetString(p, len);
    }

    // Maps the public handle-type enum to the internal interop flag bits.
    private static VkExternalSemaphoreHandleTypeFlags ToVkHandleType(ExternalSemaphoreHandleType t) => t switch
    {
        ExternalSemaphoreHandleType.OpaqueWin32 => VkExternalSemaphoreHandleTypeFlags.OpaqueWin32,
        ExternalSemaphoreHandleType.D3D12Fence => VkExternalSemaphoreHandleTypeFlags.D3D12Fence,
        _ => throw new ArgumentOutOfRangeException(nameof(t), t, "Unsupported external semaphore handle type."),
    };

    // ────────────────────────────────────────────────────────────────
    // Forward-pass command submission
    // ────────────────────────────────────────────────────────────────

    /// <summary>
    /// Hazard-scoped barrier tracker armed for the recording currently in
    /// progress on this device (issue #144), or <c>null</c> when the legacy
    /// blanket-barrier scheme is in effect. Armed by
    /// <see cref="VulkanTransformerModel"/> right after
    /// <see cref="SubmitContext.Begin"/> on its tracked forward path;
    /// disarmed automatically by every <see cref="SubmitContext"/>
    /// begin/submit so an aborted recording can never leak tracking into an
    /// unrelated model's command buffer. Recording is single-threaded per
    /// device by one armed thread; other threads see no tracker (their dispatches fall back to explicit barriers).
    /// </summary>
    internal VulkanHazardTracker? ActiveHazards
    {
        // One slot per thread (#2068): arming, seeing and disarming are all scoped to the calling thread. A single device-wide slot was last-writer-wins: a second thread arming
        // (two models on one device) replaced the first thread's tracker, whose getter then returned null mid-recording, dropping both the tracker's deferred barriers and the
        // legacy barriers it had suppressed (a silent RAW race). Another thread's Begin / submit sets only its own slot to null. No allocation per arm.
        get => _hazardSlot.Value;
        set => _hazardSlot.Value = value;
    }

    private readonly ThreadLocal<VulkanHazardTracker?> _hazardSlot = new();

    /// <summary>
    /// Reusable command-buffer + fence pair used by the fence-pipelined
    /// forward pass. One instance per <see cref="VulkanTransformerModel"/>;
    /// <see cref="Begin"/> resets and opens the buffer, <see cref="SubmitAndWait"/>
    /// submits and waits on the fence, leaving both ready for the next forward.
    /// </summary>
    public sealed class SubmitContext : IDisposable
    {
        private readonly VulkanDevice _device;
        private nint _cmdBuf;
        private nint _fence;
        private readonly nint _pool;
        private bool _disposed;

        /// <summary>Underlying command buffer. Valid between <see cref="Begin"/> and <see cref="SubmitAndWait"/>.</summary>
        public nint CommandBuffer => _cmdBuf;

        internal SubmitContext(VulkanDevice device, nint cmdBuf, nint fence, nint pool)
        {
            _device = device;
            _cmdBuf = cmdBuf;
            _fence = fence;
            _pool = pool;
        }

        /// <summary>
        /// Resets the command buffer (and the fence) and opens the buffer for
        /// recording. Call once at the start of each forward pass.
        /// </summary>
        public void Begin()
        {
            // A fresh recording always starts untracked; the model re-arms
            // the hazard tracker for its tracked path after Begin returns.
            _device.ActiveHazards = null;
            _splitThisForward = false;
            // A forward that threw mid-recording can leave pipelined split submissions in flight (their fences were never retired by the
            // final SubmitAndWait). Drain them before this recording resets buffers or the caller recycles anything they read (#2239 V4).
            DrainPipelined();
            VulkanApi.vkResetCommandBuffer(_cmdBuf, 0).ThrowOnError("vkResetCommandBuffer");
            var begin = new VkCommandBufferBeginInfo
            {
                sType = VkStructureType.CommandBufferBeginInfo,
                flags = VkCommandBufferUsageFlags.OneTimeSubmit,
            };
            VulkanApi.vkBeginCommandBuffer(_cmdBuf, begin).ThrowOnError("vkBeginCommandBuffer");
        }

        /// <summary>
        /// Ends the command buffer, submits on the queue, waits on the fence,
        /// resets the fence for reuse. Call once at the end of each forward
        /// pass.
        /// </summary>
        public unsafe void SubmitAndWait()
        {
            _device.ActiveHazards = null;
            VulkanApi.vkEndCommandBuffer(_cmdBuf).ThrowOnError("vkEndCommandBuffer");

            nint cmdBufLocal = _cmdBuf;
            var submit = new VkSubmitInfo
            {
                sType = VkStructureType.SubmitInfo,
                commandBufferCount = 1,
                pCommandBuffers = (nint)(&cmdBufLocal),
            };
            _device.QueueSubmit(submit, _fence, "vkQueueSubmit SubmitContext");
            if (DiagTiming) DiagLastSubmitTicks = System.Diagnostics.Stopwatch.GetTimestamp();

            nint fenceLocal = _fence;
            WaitForFenceAdaptive(fenceLocal);
            VulkanApi.vkResetFences(_device._device, 1, fenceLocal).ThrowOnError("vkResetFences SubmitContext");
            if (_inflight.Count > 0) RetireAllPipelined();
        }

        // Fence wait policy. A blocking vkWaitForFences sleeps the host thread, and on this class of machine (Strix Halo UMA, Windows/WDDM) the
        // wake-up costs ~1.3 ms per forward: with a spin on vkGetFenceStatus instead, Tev1-4B decode went 48.7 -> 55.1 tok/s and
        // Qwen3.6-35B-A3B decode 39.7 -> ~44 (prefill unchanged: its single long wait hides the latency). Blocking for part of the wait and
        // spinning the tail did NOT recover it (0.3-0.9 block fractions all ~49-50 tok/s), so the policy is all-or-nothing per forward.
        // Spinning burns a core, so by default ("auto") it is used only when recent waits were short (EMA < SpinMaxMs: decode-sized forwards);
        // long prefill waits block as before. DOTLLM_VK_SPIN_WAIT = 0 (always block) | full (always spin) | auto (default).
        private static readonly string SpinMode = Environment.GetEnvironmentVariable("DOTLLM_VK_SPIN_WAIT") ?? "auto";
        private const double SpinMaxMs = 40.0;
        private double _emaWaitMs;

        private unsafe void WaitForFenceAdaptive(nint fence)
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            bool spin = SpinMode switch
            {
                "0" => false,
                "full" => true,
                _ => _emaWaitMs > 0 && _emaWaitMs < SpinMaxMs,
            };
            if (spin)
            {
                while (true)
                {
                    int s = VulkanApi.vkGetFenceStatus(_device._device, fence);
                    if (s == 0) break;
                    if (s != 1) s.ThrowOnError("vkGetFenceStatus");
                }
            }
            else
            {
                VulkanApi.vkWaitForFences(_device._device, 1, fence, waitAll: 1, ulong.MaxValue)
                    .ThrowOnError("vkWaitForFences SubmitContext");
            }
            double ms = (System.Diagnostics.Stopwatch.GetTimestamp() - t0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
            _emaWaitMs = _emaWaitMs == 0 ? ms : _emaWaitMs * 0.7 + ms * 0.3;
            DiagFenceWaits++;
            if (ms > DiagFenceWaitMaxMs) DiagFenceWaitMaxMs = ms;
        }

        /// <summary>
        /// Diagnostic (#1660): fence waits seen by every <see cref="SubmitContext"/> since the caller last reset it, and the longest
        /// one in ms (a lower bound on that submission's GPU time). Bench uses it to report per-submit cost against the TDR budget.
        /// Process-wide and unsynchronised: diagnostics only.
        /// </summary>
        public static long DiagFenceWaits;

        /// <summary>Diagnostic (#1660): longest fence wait in ms since the caller last reset it; see <see cref="DiagFenceWaits"/>.</summary>
        /// <remarks>
        /// With pipelined splits (#2239 V4) the final fence wait covers every split submission still in flight on the same queue (up to the
        /// ring depth, default 3, earlier halves plus the last one), so for a long prefill this figure is the GPU time of up to
        /// <c>depth + 1</c> submissions, not of one: a per-submission TDR budget read from it is conservative by that factor.
        /// </remarks>
        public static double DiagFenceWaitMaxMs;

        // Lazily-allocated second command buffer for SplitSubmit. At most ONE
        // split per Begin/SubmitAndWait cycle: with two buffers, a second split
        // would reset a buffer submitted earlier in the SAME forward (no fence
        // yet) — guarded below.
        private nint _cmdBufAlt;
        private bool _splitThisForward;

        /// <summary>
        /// Mid-forward split: ends and submits everything recorded so far
        /// WITHOUT a fence or host wait, then re-opens recording on a second
        /// command buffer. The GPU starts executing the first chunk while the
        /// host keeps recording — llama.cpp's chunked-submit overlap (issue
        /// #143: hides most of the ~0.2-0.3 ms/token host recording cost on
        /// small models). Queue-timeline pipeline barriers already recorded
        /// (and recorded later) synchronize across the submit boundary, so the
        /// dependency chain is unchanged — results are bit-identical.
        /// At most one split per forward; the final <see cref="SubmitAndWait"/>
        /// fence covers both submissions (same-queue ordering), so both
        /// buffers are idle by the next <see cref="Begin"/>.
        /// </summary>
        public unsafe void SplitSubmit()
        {
            if (_splitThisForward)
                throw new InvalidOperationException(
                    "SplitSubmit may be called at most once per forward (two-buffer ring).");
            _splitThisForward = true;

            VulkanApi.vkEndCommandBuffer(_cmdBuf).ThrowOnError("vkEndCommandBuffer SplitSubmit");
            nint cmdBufLocal = _cmdBuf;
            var submit = new VkSubmitInfo
            {
                sType = VkStructureType.SubmitInfo,
                commandBufferCount = 1,
                pCommandBuffers = (nint)(&cmdBufLocal),
            };
            _device.QueueSubmit(submit, 0, "vkQueueSubmit SplitSubmit");
            if (DiagTiming) DiagLastSubmitTicks = System.Diagnostics.Stopwatch.GetTimestamp();

            if (_cmdBufAlt == 0)
            {
                var cbai = new VkCommandBufferAllocateInfo
                {
                    sType = VkStructureType.CommandBufferAllocateInfo,
                    commandPool = _pool,
                    level = VkCommandBufferLevel.Primary,
                    commandBufferCount = 1,
                };
                VulkanApi.vkAllocateCommandBuffers(_device._device, cbai, out _cmdBufAlt)
                    .ThrowOnError("vkAllocateCommandBuffers SplitSubmit");
            }

            (_cmdBuf, _cmdBufAlt) = (_cmdBufAlt, _cmdBuf);
            VulkanApi.vkResetCommandBuffer(_cmdBuf, 0).ThrowOnError("vkResetCommandBuffer SplitSubmit");
            var begin = new VkCommandBufferBeginInfo
            {
                sType = VkStructureType.CommandBufferBeginInfo,
                flags = VkCommandBufferUsageFlags.OneTimeSubmit,
            };
            VulkanApi.vkBeginCommandBuffer(_cmdBuf, begin).ThrowOnError("vkBeginCommandBuffer SplitSubmit");

            // Keep the hazard tracker (issue #144) pointed at the live buffer.
            // Epoch state carries across the chunk boundary: pipeline barriers
            // synchronize prior command buffers in same-queue submission order.
            _device.ActiveHazards?.OnCommandBufferSwitch(_cmdBuf);
        }

        // #2239 V4: pipelined splits. Every split submission carries its own fence and goes into _inflight; the host only waits when it
        // needs a buffer and `depth` submissions are already queued (it then retires the OLDEST, which is normally long done). Unlike
        // SplitSubmit there is no once-per-forward limit, so a long prefill can split per half layer (watchdog budget per submission is
        // unchanged) without the GPU idling through fence wait + host recording + submit at every boundary.
        private readonly Queue<(nint Cmd, nint Fence)> _inflight = new();
        private readonly Stack<nint> _freeCmd = new();
        private readonly Stack<nint> _freeFence = new();
        private readonly List<nint> _ownedFences = new();

        /// <summary>Diagnostic (#2239 V4): host waits taken by <see cref="SplitSubmitPipelined"/> because the ring was full.</summary>
        public long PipelinedRingWaits { get; private set; }

        /// <summary>Diagnostic (#2239 V4): pipelined split submissions since construction.</summary>
        public long PipelinedSplits { get; private set; }

        /// <summary>
        /// Diagnostic (#2239 split-gap): enables the host timestamp reads behind <see cref="DiagLastSubmitTicks"/> / <see cref="DiagRingWaitTicks"/>.
        /// Off by default so the submit path pays no QueryPerformanceCounter reads; set by <c>VulkanQwen4ExpTransformerModel.SplitTraceEnabled</c>.
        /// </summary>
        internal static volatile bool DiagTiming;

        /// <summary>Diagnostic (#2239 split-gap): <see cref="System.Diagnostics.Stopwatch"/> ticks right after the most recent <c>vkQueueSubmit</c> returned (only while <see cref="DiagTiming"/>).</summary>
        internal long DiagLastSubmitTicks;

        /// <summary>Diagnostic (#2239 split-gap): host ticks spent blocked in <see cref="SplitSubmitPipelined"/> on a full ring, accumulated.</summary>
        internal long DiagRingWaitTicks;

        /// <summary>
        /// Diagnostic (#2239 split-gap): GPU-clock / host-clock correlation. Submits one buffer that writes a timestamp into
        /// <paramref name="queryPool"/>[<paramref name="query"/>] and spins on its fence. Returns the host ticks before the submit and after
        /// the spin: the GPU stamp lies between them. Must be called outside an open recording (between forwards). Leaves the
        /// adaptive-wait history untouched.
        /// </summary>
        internal unsafe (long Before, long After) SyncTimestamp(nint queryPool, uint query)
        {
            System.Diagnostics.Debug.Assert(_inflight.Count == 0, "SyncTimestamp reuses _cmdBuf/_fence: no pipelined split may be in flight");
            _device.ActiveHazards = null;
            VulkanApi.vkResetCommandBuffer(_cmdBuf, 0).ThrowOnError("vkResetCommandBuffer SyncTimestamp");
            var begin = new VkCommandBufferBeginInfo { sType = VkStructureType.CommandBufferBeginInfo, flags = VkCommandBufferUsageFlags.OneTimeSubmit };
            VulkanApi.vkBeginCommandBuffer(_cmdBuf, begin).ThrowOnError("vkBeginCommandBuffer SyncTimestamp");
            VulkanApi.vkCmdResetQueryPool(_cmdBuf, queryPool, query, 1);
            VulkanApi.vkCmdWriteTimestamp(_cmdBuf, VkPipelineStageFlags.BottomOfPipe, queryPool, query);
            VulkanApi.vkEndCommandBuffer(_cmdBuf).ThrowOnError("vkEndCommandBuffer SyncTimestamp");
            nint cmdBufLocal = _cmdBuf;
            var submit = new VkSubmitInfo { sType = VkStructureType.SubmitInfo, commandBufferCount = 1, pCommandBuffers = (nint)(&cmdBufLocal) };
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            _device.QueueSubmit(submit, _fence, "vkQueueSubmit SyncTimestamp");
            while (true)
            {
                int s = VulkanApi.vkGetFenceStatus(_device._device, _fence);
                if (s == 0) break;
                if (s != 1) s.ThrowOnError("vkGetFenceStatus SyncTimestamp");
            }
            long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
            nint fenceLocal = _fence;
            VulkanApi.vkResetFences(_device._device, 1, fenceLocal).ThrowOnError("vkResetFences SyncTimestamp");
            return (t0, t1);
        }

        /// <summary>
        /// Mid-forward split with no host wait and no per-forward limit (#2239 V4): ends and submits everything recorded so far with a
        /// private fence, then re-opens recording on a free command buffer. At most <paramref name="depth"/> split submissions are in
        /// flight; beyond that the host waits for the oldest. Same-queue submission order plus the barriers already recorded keep the
        /// dependency chain unchanged (bit-identical results), and the final <see cref="SubmitAndWait"/> fence covers every earlier split.
        /// </summary>
        public unsafe void SplitSubmitPipelined(int depth = 3)
        {
            if (depth < 1) throw new ArgumentOutOfRangeException(nameof(depth));
            VulkanApi.vkEndCommandBuffer(_cmdBuf).ThrowOnError("vkEndCommandBuffer SplitSubmitPipelined");
            long tRing = DiagTiming ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            bool waited = false;

            // Acquire the NEXT command buffer and the fence BEFORE the ended one is submitted and enqueued: a throw anywhere below then leaves
            // _cmdBuf pointing at a buffer that is not in flight (the ended one, never submitted), so the next Begin() can reset it safely.
            // Making room first: the ring holds at most `depth` submissions including the one about to be added.
            while (_inflight.Count >= depth)
            {
                PipelinedRingWaits++;
                waited = true;
                RetireOldest(wait: true);
            }
            if (waited && DiagTiming) DiagRingWaitTicks += System.Diagnostics.Stopwatch.GetTimestamp() - tRing;
            nint next;
            if (_freeCmd.Count > 0) next = _freeCmd.Pop();
            else
            {
                var cbai = new VkCommandBufferAllocateInfo
                {
                    sType = VkStructureType.CommandBufferAllocateInfo,
                    commandPool = _pool,
                    level = VkCommandBufferLevel.Primary,
                    commandBufferCount = 1,
                };
                VulkanApi.vkAllocateCommandBuffers(_device._device, cbai, out next).ThrowOnError("vkAllocateCommandBuffers SplitSubmitPipelined");
            }
            nint fence;
            if (_freeFence.Count > 0) fence = _freeFence.Pop();
            else
            {
                try { fence = _device.CreateUnsignalledFence(); }
                catch { _freeCmd.Push(next); throw; }
                _ownedFences.Add(fence);
            }
            nint cmdBufLocal = _cmdBuf;
            var submit = new VkSubmitInfo
            {
                sType = VkStructureType.SubmitInfo,
                commandBufferCount = 1,
                pCommandBuffers = (nint)(&cmdBufLocal),
            };
            try { _device.QueueSubmit(submit, fence, "vkQueueSubmit SplitSubmitPipelined"); }
            catch { _freeCmd.Push(next); _freeFence.Push(fence); throw; }
            if (DiagTiming) DiagLastSubmitTicks = System.Diagnostics.Stopwatch.GetTimestamp();
            _inflight.Enqueue((_cmdBuf, fence));
            PipelinedSplits++;
            _cmdBuf = next;   // never aliases an in-flight buffer from here on

            VulkanApi.vkResetCommandBuffer(_cmdBuf, 0).ThrowOnError("vkResetCommandBuffer SplitSubmitPipelined");
            var begin = new VkCommandBufferBeginInfo
            {
                sType = VkStructureType.CommandBufferBeginInfo,
                flags = VkCommandBufferUsageFlags.OneTimeSubmit,
            };
            VulkanApi.vkBeginCommandBuffer(_cmdBuf, begin).ThrowOnError("vkBeginCommandBuffer SplitSubmitPipelined");
            _device.ActiveHazards?.OnCommandBufferSwitch(_cmdBuf);
        }

        /// <summary>Pipelined split submissions not yet retired (their fences are still tracked). Zero outside a forward.</summary>
        internal int InFlightSplits => _inflight.Count;

        /// <summary>Diagnostic / test hook (#2239 V4): times <see cref="DrainPipelined"/> found submissions left over from an aborted forward.</summary>
        internal long OrphanDrains { get; private set; }

        /// <summary>
        /// Waits for and retires every pipelined split submission still in flight (no-op when none). Call before freeing or re-creating any
        /// buffer or descriptor pool an earlier, possibly aborted, forward's submissions may still be reading.
        /// </summary>
        internal void DrainPipelined()
        {
            if (_inflight.Count == 0) return;
            OrphanDrains++;
            RetireAllPipelined();
        }

        private void RetireOldest(bool wait)
        {
            var (cmd, fence) = _inflight.Peek();   // dequeue only once the fence is retired: a throwing wait must not orphan the entry
            nint f = fence;
            if (wait)
                VulkanApi.vkWaitForFences(_device._device, 1, f, waitAll: 1, ulong.MaxValue).ThrowOnError("vkWaitForFences SplitSubmitPipelined");
            VulkanApi.vkResetFences(_device._device, 1, f).ThrowOnError("vkResetFences SplitSubmitPipelined");
            _inflight.Dequeue();
            _freeFence.Push(fence);
            _freeCmd.Push(cmd);
        }

        /// <summary>After the final fence of a forward: every earlier pipelined split is complete (same queue), so recycle them all.</summary>
        private void RetireAllPipelined()
        {
            // Waiting is free here (the later submission's fence already signalled) and guards against a caller that skipped the final wait.
            while (_inflight.Count > 0) RetireOldest(wait: true);
        }

        /// <summary>
        /// Ends the command buffer and submits it on the queue with
        /// <paramref name="signalSemaphore"/> in <c>pSignalSemaphores</c>, so the
        /// semaphore signals once the GPU finishes this submission. Does NOT wait
        /// on the host fence — the consumer (CUDA, via
        /// <c>cuWaitExternalSemaphoresAsync</c>) gates on the semaphore instead.
        /// This is the M3 async-handoff submit: it removes the host fence-wait
        /// stall that serialized the M2 path.
        /// </summary>
        /// <param name="signalSemaphore">An exportable semaphore the GPU signals on completion.</param>
        /// <remarks>
        /// The fence is still passed to <c>vkQueueSubmit</c> so the host can
        /// reclaim the command buffer on the next <see cref="Begin"/> (which
        /// resets it). Callers that reuse the buffer across overlapping steps
        /// must double-buffer the <see cref="SubmitContext"/> — a single binary
        /// semaphore + single command buffer cannot overlap two in-flight
        /// submissions.
        /// </remarks>
        public unsafe void SubmitAndSignal(nint signalSemaphore)
        {
            _device.ActiveHazards = null;
            VulkanApi.vkEndCommandBuffer(_cmdBuf).ThrowOnError("vkEndCommandBuffer SubmitAndSignal");

            nint cmdBufLocal = _cmdBuf;
            nint semLocal = signalSemaphore;
            var submit = new VkSubmitInfo
            {
                sType = VkStructureType.SubmitInfo,
                commandBufferCount = 1,
                pCommandBuffers = (nint)(&cmdBufLocal),
                signalSemaphoreCount = 1,
                pSignalSemaphores = (nint)(&semLocal),
            };
            _device.QueueSubmit(submit, _fence, "vkQueueSubmit SubmitAndSignal");
        }

        /// <summary>
        /// Ends the command buffer and submits it with a <b>timeline</b> signal:
        /// <paramref name="signalSemaphore"/> is advanced to
        /// <paramref name="signalValue"/> once the GPU finishes this submission.
        /// CUDA gates on the same (semaphore, value) pair via
        /// <c>cuWaitExternalSemaphoresAsync</c>. Does NOT host-wait on the fence —
        /// this is the M3 async-handoff submit for the cross-vendor D3D12_FENCE path.
        /// </summary>
        /// <param name="signalSemaphore">An exportable timeline semaphore.</param>
        /// <param name="signalValue">The counter value to signal on GPU completion (must exceed the prior signalled value).</param>
        /// <remarks>
        /// The fence is still passed so the host can reclaim the command buffer on
        /// the next <see cref="Begin"/>. Overlapping in-flight submissions require a
        /// double-buffered <see cref="SubmitContext"/> ring — one command buffer +
        /// fence cannot host two simultaneous submissions even with a timeline
        /// semaphore (the fence and command buffer are still single-use-at-a-time).
        /// </remarks>
        public unsafe void SubmitAndSignalTimeline(nint signalSemaphore, ulong signalValue)
        {
            _device.ActiveHazards = null;
            VulkanApi.vkEndCommandBuffer(_cmdBuf).ThrowOnError("vkEndCommandBuffer SubmitAndSignalTimeline");

            nint cmdBufLocal = _cmdBuf;
            nint semLocal = signalSemaphore;
            ulong signalValueLocal = signalValue;

            var timelineInfo = new VkTimelineSemaphoreSubmitInfo
            {
                sType = VkStructureType.TimelineSemaphoreSubmitInfo,
                signalSemaphoreValueCount = 1,
                pSignalSemaphoreValues = (nint)(&signalValueLocal),
            };

            var submit = new VkSubmitInfo
            {
                sType = VkStructureType.SubmitInfo,
                pNext = (nint)(&timelineInfo),
                commandBufferCount = 1,
                pCommandBuffers = (nint)(&cmdBufLocal),
                signalSemaphoreCount = 1,
                pSignalSemaphores = (nint)(&semLocal),
            };
            _device.QueueSubmit(submit, _fence, "vkQueueSubmit SubmitAndSignalTimeline");
        }

        /// <summary>
        /// Host-waits on the fence from a prior <see cref="SubmitAndSignal"/> and
        /// resets it for reuse. Call before the next <see cref="Begin"/> when the
        /// previous submission did not host-wait, to guarantee the command buffer
        /// is no longer in flight before it is reset.
        /// </summary>
        public unsafe void WaitFence()
        {
            nint fenceLocal = _fence;
            VulkanApi.vkWaitForFences(_device._device, 1, fenceLocal, waitAll: 1, ulong.MaxValue)
                .ThrowOnError("vkWaitForFences WaitFence");
            VulkanApi.vkResetFences(_device._device, 1, fenceLocal).ThrowOnError("vkResetFences WaitFence");
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            if (_fence != 0)
            {
                VulkanApi.vkDestroyFence(_device._device, _fence, 0);
                _fence = 0;
            }
            if (_inflight.Count > 0) { try { RetireAllPipelined(); } catch { } }
            foreach (var f in _ownedFences) VulkanApi.vkDestroyFence(_device._device, f, 0);
            _ownedFences.Clear();
            _cmdBuf = 0; _cmdBufAlt = 0;
            _device.DestroyPrivateCommandPool(_pool);   // frees every command buffer allocated from it (incl. the pipelined ring)
        }
    }

    /// <summary>
    /// Allocates one command buffer and one fence bound to the compute
    /// queue. The returned <see cref="SubmitContext"/> is intended to live
    /// for the lifetime of the caller (e.g. <see cref="VulkanTransformerModel"/>)
    /// and be reused <see cref="SubmitContext.Begin"/>-&gt;record-&gt;
    /// <see cref="SubmitContext.SubmitAndWait"/> once per forward pass.
    /// </summary>
    public SubmitContext CreateSubmitContext()
    {
        nint pool = CreatePrivateCommandPool("CreateSubmitContext");   // private: recording on this context never touches another owner's pool (#2068)
        var cbai = new VkCommandBufferAllocateInfo
        {
            sType = VkStructureType.CommandBufferAllocateInfo,
            commandPool = pool,
            level = VkCommandBufferLevel.Primary,
            commandBufferCount = 1,
        };
        int ar = VulkanApi.vkAllocateCommandBuffers(_device, cbai, out nint cmdBuf);
        if (ar < 0) { DestroyPrivateCommandPool(pool); ar.ThrowOnError("vkAllocateCommandBuffers CreateSubmitContext"); }

        var fenceCi = new VkFenceCreateInfo { sType = VkStructureType.FenceCreateInfo };
        int r = VulkanApi.vkCreateFence(_device, fenceCi, 0, out nint fence);
        if (r < 0)
        {
            DestroyPrivateCommandPool(pool);
            r.ThrowOnError("vkCreateFence CreateSubmitContext");
        }

        return new SubmitContext(this, cmdBuf, fence, pool);
    }
}

/// <summary>
/// External-semaphore handle type for the Vulkan→CUDA M3 async handoff. Selects
/// which Win32 NT-handle flavour the exportable semaphore is created and exported
/// as; the same type must be passed to CUDA's <c>cuImportExternalSemaphore</c>.
/// </summary>
public enum ExternalSemaphoreHandleType
{
    /// <summary>
    /// Opaque Win32 NT handle (<c>VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT</c>).
    /// Works when the same handle semantics are understood by both APIs on Windows.
    /// </summary>
    OpaqueWin32,

    /// <summary>
    /// Direct3D 12 fence handle (<c>VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT</c>).
    /// The cross-vendor-portable Win32 fence both Intel Vulkan and NVIDIA CUDA accept.
    /// </summary>
    D3D12Fence,
}

/// <summary>
/// One cooperative-matrix tile shape reported by the Vulkan driver, mirroring
/// <c>VkCooperativeMatrixPropertiesKHR</c>. Component types are
/// <c>VkComponentTypeKHR</c> values (0=Float16, 1=Float32, 3=Sint8, 5=Sint32,
/// etc.); scope is a <c>VkScopeKHR</c> value (3=Subgroup).
/// </summary>
/// <param name="MSize">First tile dimension (rows of the A and C/Result tiles).</param>
/// <param name="NSize">Second tile dimension (cols of the B and C/Result tiles).</param>
/// <param name="KSize">Inner tile dimension (cols of A / rows of B).</param>
/// <param name="AType">Component type of the A (MatrixUseA) operand.</param>
/// <param name="BType">Component type of the B (MatrixUseB) operand.</param>
/// <param name="CType">Component type of the C (MatrixUseAccumulator input) operand.</param>
/// <param name="ResultType">Component type of the accumulator output.</param>
/// <param name="Scope">VkScopeKHR value — on KHR (non-NV) always Subgroup.</param>
public readonly record struct CooperativeMatrixShape(
    int MSize, int NSize, int KSize,
    int AType, int BType, int CType, int ResultType,
    int Scope);
