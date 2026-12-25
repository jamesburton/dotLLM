using System.Runtime.InteropServices;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.DirectStorage;

/// <summary>
/// Loads as-is weight tensors from the GGUF straight into device-local memory with Windows DirectStorage (#1304): the bytes
/// go disk -&gt; shared D3D12 heap, and Vulkan imports that heap (<c>VK_KHR_external_memory_win32</c>) as ordinary
/// device-local memory. Each tensor is a sub-buffer of an imported heap, like a <see cref="VulkanWeightArena"/> slab.
/// </summary>
/// <remarks>
/// <para>
/// <b>Why not import the mmap'd file pages</b> (#1250, <c>tools/d3d12-vk-import-spike</c>): file-backed host pages are about
/// 2x slower than device-local memory under weight reuse (Qwen3.8 dense pp512 -52%), while a D3D12 default heap imported
/// into Vulkan runs at device-local speed. DirectStorage fills it from the file without a process-private or page-cache
/// duplicate (CLAUDE.md rule 3). Its own bounded staging ring (<see cref="StagingMiB"/>) is the one host buffer on the path;
/// accepted by the user on 2026-10-26 and freed again at <see cref="Seal"/>.
/// </para>
/// <para>
/// <b>Contract.</b> <see cref="TryLoad"/> only sees tensors whose device bytes equal their file bytes (the callers are the
/// <see cref="VulkanWeightImportPolicy.TryImport"/> sites), and returns false - never throws - for anything it cannot do:
/// not Windows, the DLL or the extension is missing, the adapter cannot be matched, the file is held open for write, a heap
/// cannot be created. The caller then stages as before. Reads are asynchronous; <see cref="WaitAll"/> (called by
/// <see cref="VulkanStagingBuffer"/> at the end of each load) blocks until every read landed, and a failed read throws there.
/// </para>
/// <para>Default on Windows UMA when <c>dstorage.dll</c> is present (#1994); see <see cref="EnabledFor"/>.</para>
/// </remarks>
internal sealed unsafe class DirectWeightStore : IDisposable
{
    /// <summary>Shared slab size for small tensors: 128 MiB. A new one is opened when the current one is full.</summary>
    internal const long SlabBytes = 128L << 20;

    /// <summary>Tensors at least this large get an exactly-sized heap of their own (no slab tail to waste).</summary>
    internal const long DedicatedThresholdBytes = 16L << 20;

    /// <summary>D3D12 heap alignment: 64 KiB, or 4 MiB with <c>DOTLLM_VULKAN_DS_HEAP_ALIGN_MIB=4</c> (the only two values D3D12 accepts).</summary>
    private static readonly long HeapAlignment =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DS_HEAP_ALIGN_MIB") == "4" ? 4L << 20 : 64L << 10;
    /// <summary>Size of one DirectStorage read request (MiB), <c>DOTLLM_VULKAN_DS_REQUEST_MIB</c>, default 16.</summary>
    private static readonly uint RequestBytes =
        (uint.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DS_REQUEST_MIB"), out uint r) && r is >= 1 and <= 1024 ? r : 16u) << 20;
    private const int MaxPendingRequests = 6000;

    /// <summary>DirectStorage staging ring size (MiB), <c>DOTLLM_VULKAN_DS_STAGING_MIB</c>, default 64.</summary>
    internal static int StagingMiB { get; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DS_STAGING_MIB"), out int v) && v is >= 4 and <= 2048 ? v : 64;

    /// <summary>dstorage.dll found (cached: the per-tensor gate must be cheap).</summary>
    private static readonly Lazy<bool> s_dllAvailable = new(DirectStorageInstaller.IsAvailable);

    /// <summary>
    /// Whether the DirectStorage tier runs for <paramref name="device"/> (#1994). <c>DOTLLM_VULKAN_DIRECT_STORAGE</c>: <c>0</c> = never,
    /// <c>1</c> = always (any device, DLL permitting), unset = <b>on for an integrated (UMA) device on Windows when <c>dstorage.dll</c> is
    /// present</b>. Discrete GPUs keep staging by default (their weights must reach VRAM anyway). Read per call (tests toggle it).
    /// </summary>
    internal static bool EnabledFor(VulkanDevice device)
        => Decide(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DIRECT_STORAGE"), OperatingSystem.IsWindows(),
            device.PhysicalDeviceTypeValue == VkPhysicalDeviceType.IntegratedGpu, s_dllAvailable.Value);

    /// <summary>The pure tri-state decision behind <see cref="EnabledFor"/> (testable without a device).</summary>
    internal static bool Decide(string? env, bool windows, bool integrated, bool dllPresent)
    {
        if (string.Equals(env, "0", StringComparison.Ordinal)) return false;
        if (string.Equals(env, "1", StringComparison.Ordinal)) return true;
        return windows && integrated && dllPresent;
    }

    /// <summary>True when the default would apply but for a missing DLL: Windows, integrated device, tier not switched off.</summary>
    internal static bool WouldBeDefaultButDllMissing(VulkanDevice device)
    {
        string? v = Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DIRECT_STORAGE");
        if (v is "0" or "1") return false;
        return OperatingSystem.IsWindows()
            && device.PhysicalDeviceTypeValue == VkPhysicalDeviceType.IntegratedGpu
            && DirectStorageInstaller.IsSupportedPlatform && !s_dllAvailable.Value;
    }

    private static readonly object s_lock = new();
    private static readonly Dictionary<VulkanDevice, DirectWeightStore> s_byDevice = [];

    /// <summary>The store for <paramref name="device"/>, created on first use; null when this platform / device cannot use it.</summary>
    internal static DirectWeightStore? For(VulkanDevice device)
    {
        if (!OperatingSystem.IsWindows() || !device.HasExternalMemoryWin32) return null;
        lock (s_lock)
        {
            if (s_byDevice.TryGetValue(device, out var existing)) return existing.Failed ? null : existing;
            var created = new DirectWeightStore(device);
            s_byDevice[device] = created;
            return created.Failed ? null : created;
        }
    }

    /// <summary>Why <see cref="For"/> returned null for <paramref name="device"/> (diagnostics).</summary>
    internal static string UnavailableReason(VulkanDevice device)
    {
        if (!OperatingSystem.IsWindows()) return "not_windows";
        if (!device.HasExternalMemoryWin32) return "no_VK_KHR_external_memory_win32";
        lock (s_lock)
            return s_byDevice.TryGetValue(device, out var s) ? s.FailureReason : "no_store";
    }

    /// <summary>The existing store for <paramref name="device"/>, or null when none was created or it failed.</summary>
    internal static DirectWeightStore? TryGet(VulkanDevice device)
    {
        lock (s_lock)
            return s_byDevice.TryGetValue(device, out var s) && !s.Failed ? s : null;
    }

    /// <summary>Releases and forgets the store of a device that is going away.</summary>
    internal static void Forget(VulkanDevice device)
    {
        DirectWeightStore? store;
        lock (s_lock)
        {
            if (!s_byDevice.Remove(device, out store)) return;
        }
        store.Dispose();
    }

    private sealed class Heap
    {
        public nint D3dHeap;
        public nint Resource;
        public required VulkanDevice.Buffer Slab;
        public long Used;
        public bool Dedicated;
        public bool Scratch;

        /// <summary>#2490: a D3D12 committed resource imported as a dedicated allocation; <see cref="Slab"/> IS the tensor buffer (caller-owned, no store reference).</summary>
        public bool Committed;

        /// <summary>Drops the D3D12 heap + resource (idempotent). Vulkan's import holds its own reference to the allocation.</summary>
        public void ReleaseD3d()
        {
            nint r = Resource, h = D3dHeap;
            if (h != 0 || (Committed && r != 0)) Interlocked.Decrement(ref s_liveD3dHeaps);
            Resource = 0;
            D3dHeap = 0;
            ComVtbl.Release(r);
            ComVtbl.Release(h);
        }
    }

    private static int s_liveD3dHeaps;

    /// <summary>D3D12 heap (or, #2490, committed resource) objects currently held by any store (created minus released). Tests and diagnostics.</summary>
    internal static int LiveD3d12Heaps => Volatile.Read(ref s_liveD3dHeaps);

    /// <summary>
    /// D3D12 "local" usage fraction (of the DXGI budget) that DirectStorage heaps may not push the process past,
    /// <c>DOTLLM_VULKAN_DS_BUDGET_PCT</c> (default 75). Measured on Strix Halo (#2044): the device is removed at
    /// ~85 GiB of a 101 GiB budget (84%), so the margin is deliberately generous.
    /// </summary>
    internal static double BudgetFraction { get; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DS_BUDGET_PCT"), out int pct) && pct is >= 10 and <= 100 ? pct / 100.0 : 0.75;

    /// <summary>
    /// Retire window, <c>DOTLLM_VULKAN_DS_RETIRE_MIB</c> (default 2048, range 64..65536): once this many bytes of reads were enqueued since
    /// the last drain, the next heap first drains and releases the D3D12 side of the finished dedicated heaps (#2044).
    /// </summary>
    internal static long RetireEveryBytes { get; } =
        (long.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DS_RETIRE_MIB"), out long rm) && rm is >= 64 and <= 65536 ? rm : 2048) << 20;

    /// <summary>
    /// The admission rule (#2044), pure so it is testable without a device: may a heap of <paramref name="heapBytes"/> be created
    /// given D3D12's <paramref name="currentUsage"/> and <paramref name="budget"/>? While a heap is live on both sides (the D3D12
    /// heap and the Vulkan import of it are each charged) it costs <b>twice</b> its size, so the projection is
    /// <c>usage + 2 x heap</c>. An unknown budget (0) admits.
    /// </summary>
    internal static bool AdmitHeap(long currentUsage, long budget, long heapBytes, double fraction)
        => budget <= 0 || currentUsage + 2 * heapBytes <= (long)(budget * fraction);

    /// <summary>This store's retire window (bytes); starts at <see cref="RetireEveryBytes"/>. Tests shrink it so the mid-load retire runs on small data.</summary>
    internal long RetireWindowBytes { get; set; } = RetireEveryBytes;

    private readonly VulkanDevice _device;
    private readonly Dictionary<string, nint> _files = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<Heap> _heaps = [];
    private nint _d3dDevice;
    private nint _adapter;
    private nint _fence;
    private nint _event;
    private ulong _fenceValue;
    private nint _dsFactory;
    private nint _dsQueue;

    // Transient loads (#2082) use their OWN queue and fence: waiting for a one-tensor read must not drain the persistent queue, whose big reads would
    // otherwise be serialized with the host 96 times (measured: +600 ms of a 2.9 s Bonsai 2.5 load with a shared queue).
    private nint _dsQueueT;
    private nint _fenceT;
    private nint _eventT;
    private ulong _fenceValueT;
    private int _pendingRequests;
    private long _inflightBytes;
    private bool _disposed;

    /// <summary>
    /// #2490: <c>DOTLLM_VULKAN_DS_COMMITTED</c>: <c>0</c> = never use committed resources, <c>1</c> = use them from the first tensor (any device that can
    /// import them; tests), unset = switch to them when the driver refuses the D3D12 heap import with an empty memory-type mask and reports D3D12
    /// resources importable (the Intel Arc driver). A device whose heap import works (Strix) never reaches the switch. Read per store.
    /// </summary>
    internal const string CommittedEnvVar = "DOTLLM_VULKAN_DS_COMMITTED";

    /// <summary>Returned as the decline reason by a heap placement that just switched the store to committed resources: place the tensor again.</summary>
    internal const string RetryCommitted = "retry_committed";

    /// <summary>
    /// The switch rule (#2490), pure so it is testable without a device: after the D3D12 heap import declined with
    /// <paramref name="heapDeclineReason"/>, does the store move to per-tensor committed resources?
    /// </summary>
    internal static bool ShouldSwitchToCommitted(string? env, string heapDeclineReason, bool resourceImportable)
    {
        if (string.Equals(env, "0", StringComparison.Ordinal) || !resourceImportable) return false;
        return heapDeclineReason.StartsWith("no_importable_device_local_type", StringComparison.Ordinal);
    }

    private bool _committed;

    /// <summary>True while a committed-mode batch is carving: placements must not retire (release) the resources already carved for it.</summary>
    private bool _batchCarving;

    private bool _inBatchCarve;

    /// <summary>Retirements that ran while a committed-mode batch was carving (must stay 0: they release carved, unread resources). Tests.</summary>
    internal int RetiresDuringBatchCarve { get; private set; }

    /// <summary>Decline reason when a carved batch resource was released before its read was enqueued (the guard; must never fire).</summary>
    internal const string BatchResourceRetired = "batch_resource_retired_before_read";

    /// <summary>This store's budget fraction; starts at <see cref="BudgetFraction"/>. Tests lower it to force the admission path.</summary>
    internal double BudgetFractionValue { get; set; } = BudgetFraction;

    /// <summary>Fault injection for the committed route's failure paths (tests only).</summary>
    internal enum CommittedFault { None, CreateResource, Import, Read }

    /// <summary>The fault <see cref="PlaceCommitted"/> / the read enqueue injects (tests only).</summary>
    internal CommittedFault InjectFault { get; set; }

    /// <summary>Heap / committed-resource records the store currently tracks (tests: transient records must not accumulate).</summary>
    internal int TrackedHeapCount => _heaps.Count;

    /// <summary>D3D12's local budget for this adapter (bytes), 0 when unknown. Tests.</summary>
    internal long D3d12LocalBudgetBytes()
        => _adapter != 0 && D3dNative.QueryVideoMemoryInfo(_adapter, false, out var i) >= 0 ? (long)i.Budget : 0;

    /// <summary>True once the store loads into D3D12 committed resources instead of shared heaps (#2490).</summary>
    internal bool CommittedMode => _committed;

    /// <summary>The heap-import refusal that moved the store to committed resources (empty when it did not, or when forced by the env).</summary>
    internal string CommittedSwitchReason { get; private set; } = string.Empty;

    /// <summary>Persistent tensors loaded into committed resources since the last <see cref="Reset"/> (#2490; a subset of <see cref="LoadedTensorCount"/>).</summary>
    internal int CommittedTensorCount { get; private set; }

    /// <summary>Bytes of the tensors counted by <see cref="CommittedTensorCount"/>.</summary>
    internal long CommittedBytes { get; private set; }

    /// <summary>Why the store is unusable on this device (empty when usable).</summary>
    internal string FailureReason { get; private set; } = string.Empty;

    private bool Failed => FailureReason.Length > 0;

    /// <summary>Tensors loaded through DirectStorage since the last <see cref="Reset"/>.</summary>
    internal int LoadedTensorCount { get; private set; }

    /// <summary>Bytes read through DirectStorage since the last <see cref="Reset"/>.</summary>
    internal long LoadedBytes { get; private set; }

    /// <summary>Last reason <see cref="TryLoad"/> declined a tensor (empty after a success).</summary>
    internal string LastFallbackReason { get; private set; } = string.Empty;

    private DirectWeightStore(VulkanDevice device)
    {
        _device = device;
        try
        {
            ulong? luid = device.DeviceLuid();
            if (luid is null) { FailureReason = "no_adapter_luid"; return; }

            int hr = D3dNative.CreateDXGIFactory1(D3dNative.IidDxgiFactory4, out nint factory);
            if (hr < 0) { FailureReason = $"CreateDXGIFactory1(0x{hr:X8})"; return; }
            try
            {
                hr = D3dNative.EnumAdapterByLuid(factory, luid.Value, out nint adapter);
                if (hr < 0) { FailureReason = $"EnumAdapterByLuid(0x{hr:X8})"; return; }
                try
                {
                    hr = D3dNative.D3D12CreateDevice(adapter, D3dNative.D3D_FEATURE_LEVEL_11_0, D3dNative.IidD3D12Device, out _d3dDevice);
                    if (hr < 0) { FailureReason = $"D3D12CreateDevice(0x{hr:X8})"; return; }
                    _adapter = adapter; // kept for QueryVideoMemoryInfo; released in ReleaseDevice
                    adapter = 0;
                }
                finally { ComVtbl.Release(adapter); }
            }
            finally { ComVtbl.Release(factory); }

            hr = D3dNative.CreateFence(_d3dDevice, out _fence);
            if (hr < 0) { FailureReason = $"CreateFence(0x{hr:X8})"; return; }
            _event = D3dNative.CreateEvent(0, 0, 0, 0);
            if (_event == 0) { FailureReason = "CreateEvent"; return; }

            if (!TryLoadDStorage(out string why)) { FailureReason = why; return; }
            _committed = string.Equals(Environment.GetEnvironmentVariable(CommittedEnvVar), "1", StringComparison.Ordinal) && device.CanImportD3D12Resource;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            FailureReason = $"{e.GetType().Name}: {e.Message}";
        }
        if (Failed) ReleaseDevice();
    }

    private static nint s_dstorageModule;
    private static delegate* unmanaged[Stdcall]<Guid*, nint*, int> s_getFactory;

    private static bool TryLoadDStorage(out string why)
    {
        why = string.Empty;
        if (s_getFactory != null) return true;
        string? found = DirectStorageInstaller.FindDll();
        nint module = 0;
        // Full path, restricted search (own folder + System32): a dstorage.dll in the CWD or on PATH is never loaded.
        // dstorage.dll does NOT import dstoragecore.dll: it LoadLibrary's it by bare name at DStorageGetFactory time, with the default search
        // order. For a pair outside the application directory (the install dir after the NuGet fetch, DOTLLM_DIRECTSTORAGE_DIR) that fails and the
        // factory returns E_NOTIMPL (0x80004001), so every tensor is declined (#1994 regression of the LoadLibraryEx change). Load the core by
        // FULL PATH first, from the same directory: the later bare-name load then resolves to this already-mapped module, and no CWD/PATH search runs.
        if (found is not null && !DirectStorageInstaller.PairVersionsMatch(Path.GetDirectoryName(found)!))
        {
            why = "dstorage_pair_version_mismatch";
            return false;
        }
        if (found is not null)
        {
            string core = Path.Combine(Path.GetDirectoryName(found)!, "dstoragecore.dll");
            if (!DirectStorageInstaller.TryLoad(core, out _))
            {
                why = "dstoragecore.dll_not_loadable";
                return false;
            }
        }
        if (found is null || !DirectStorageInstaller.TryLoad(found, out module))
        {
            why = "dstorage.dll_not_found";
            return false;
        }
        if (!NativeLibrary.TryGetExport(module, "DStorageGetFactory", out nint export))
        {
            why = "DStorageGetFactory_missing";
            return false;
        }
        s_dstorageModule = module;
        s_getFactory = (delegate* unmanaged[Stdcall]<Guid*, nint*, int>)export;
        return true;
    }

    /// <summary>
    /// Tries to load <paramref name="bytes"/> bytes of the GGUF that <paramref name="srcPtr"/> points into, straight into
    /// device-local memory. False (with <see cref="LastFallbackReason"/>) means "stage it as usual".
    /// </summary>
    /// <param name="srcPtr">Address of the tensor inside an open <see cref="GgufFile"/>'s mapping.</param>
    /// <param name="bytes">Tensor size in bytes (as stored in the file).</param>
    /// <param name="buf">The tensor's device buffer; its size is <paramref name="bytes"/> rounded up to a uint.</param>
    internal bool TryLoad(nint srcPtr, long bytes, out VulkanDevice.Buffer? buf) => TryLoadCore(srcPtr, bytes, transient: false, out buf);

    /// <summary>
    /// Loads a small tensor into a TRANSIENT sub-buffer of the store's reusable scratch heap and waits for the read on the transient queue only, so the caller
    /// can run a device kernel on it straight away. Hand the buffer back to <see cref="ReleaseTransient"/> before the next transient load (the scratch heap
    /// is reused; it is freed at <see cref="Seal"/>). Not counted in <see cref="LoadedTensorCount"/>. Used to narrow GDN gates on the device (#2082).
    /// </summary>
    internal bool TryLoadTransient(nint srcPtr, long bytes, out VulkanDevice.Buffer? buf) => TryLoadCore(srcPtr, bytes, transient: true, out buf);

    /// <summary>
    /// A plain device-local buffer carved from the open DirectStorage slabs (first fit, else a fresh slab): no read is enqueued. The narrowed GDN gates (#2082)
    /// take the room the F32 originals would have occupied instead of opening a separate allocation next to slabs whose slack is already paid for.
    /// Null when the store is unusable, or the buffer would not fit a slab.
    /// </summary>
    internal VulkanDevice.Buffer? TryAllocateInSlab(long bytes)
    {
        if (_disposed || Failed || bytes <= 0) return null;
        long padded = (bytes + 3) & ~3L;
        if (padded >= DedicatedThresholdBytes || _committed) return null;   // committed resources have no shared slab to carve from (#2490)
        var sub = Place(padded, out _);
        return _committed ? null : sub?.Buffer;
    }

    /// <summary>
    /// Loads SEVERAL small tensors into transient sub-buffers of one scratch heap, enqueues every read, and waits ONCE on the transient queue
    /// (one drain for the whole batch instead of one per tensor). All or nothing: false (nothing kept) if any tensor cannot be placed or read.
    /// Hand every buffer back with <see cref="ReleaseTransientBatch"/>; the heap is freed then, so the peak is the batch's total bytes.
    /// </summary>
    internal bool TryLoadTransientBatch(IReadOnlyList<(nint Src, long Bytes)> items, out List<VulkanDevice.Buffer> buffers)
    {
        buffers = [];
        if (_disposed || Failed || items.Count == 0) return false;
        long total = 0;
        foreach (var (_, bytes) in items) total += AlignUp((bytes + 3) & ~3L, 256) + 256;
        if (total >= (long)_device.MaxStorageBufferRange) return Decline("batch_too_large");
        if (!EnsureTransientQueue(out string tWhy)) return Decline(tWhy);

        var planned = new List<(long FileOffset, nint DsFile, long Bytes, long Padded)>();
        try
        {
            foreach (var (src, bytes) in items)
            {
                if (!GgufFile.TryResolveFileRange(src, bytes, out string path, out long fileOffset)) return Decline("not_file_backed");
                if (!_files.TryGetValue(path, out nint dsFile))
                {
                    int hr = DStorageNative.OpenFile(_dsFactory, path, out dsFile);
                    if (hr < 0) return Decline($"OpenFile(0x{hr:X8})");
                    _files[path] = dsFile;
                }
                planned.Add((fileOffset, dsFile, bytes, (bytes + 3) & ~3L));
            }
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            FailureReason = e.Message;
            return Decline("store_unavailable");
        }

        // A dedicated batch heap sized for the whole batch (replaces any scratch heap; freed again by ReleaseTransientBatch).
        if (_scratch is not null)
        {
            var old = _scratch;
            _scratch = null;
            _heaps.Remove(old);
            old.ReleaseD3d();
            DropStoreRef(old);
        }
        var offsets = new long[planned.Count];
        var resources = new nint[planned.Count];
        string why = string.Empty;
        Heap? heap = null;
        if (!_committed)
        {
            heap = OpenHeap(AlignUp(total, HeapAlignment), dedicated: false, out why);
            if (heap is null && why != RetryCommitted) return Decline(why);
        }
        if (heap is not null)
        {
            heap.Scratch = true;
            _scratch = heap;
            heap.Used = 0;
        }

        // Carve EVERY sub-buffer first: a carve failure then leaves no read queued into a heap that is about to be freed.
        // Committed mode (#2490): one committed resource per tensor instead of one batch heap. Each is a Dedicated heap, which DrainAndRetire releases on
        // the D3D12 side, so retirement may run only BEFORE the first carve: once an item is carved its resource is unread until the enqueue below, and a
        // retire in a later item's placement (window or budget admission) would leave resources[i] dangling (use after release).
        var carvedHeaps = new List<Heap>(planned.Count);
        if (heap is null && _inflightBytes >= RetireWindowBytes) DrainAndRetire();
        _batchCarving = heap is null;
        _inBatchCarve = heap is null;
        try
        {
            for (int i = 0; i < planned.Count; i++)
            {
                var carved = heap is null ? PlaceCommitted(planned[i].Padded, out why) : CarveSubBuffer(heap, planned[i].Padded, out why);
                if (carved is null)
                {
                    ReleaseTransientBatch(buffers);
                    buffers = [];
                    return Decline("batch carve failed: " + why);
                }
                buffers.Add(carved.Value.Item2);
                offsets[i] = carved.Value.Item3;
                resources[i] = carved.Value.Item1.Resource;
                carvedHeaps.Add(carved.Value.Item1);
            }
        }
        finally
        {
            _batchCarving = false;
            _inBatchCarve = false;
        }
        // Guard: never enqueue a read into a resource whose D3D12 side is gone (it would write through a released resource).
        if (carvedHeaps.Exists(h => h.Committed && h.Resource == 0))
        {
            ReleaseTransientBatch(buffers);
            buffers = [];
            return Decline(BatchResourceRetired);
        }

        try
        {
            for (int i = 0; i < planned.Count; i++)
            {
                long remaining = planned[i].Bytes, fileCursor = planned[i].FileOffset, destCursor = offsets[i];
                while (remaining > 0)
                {
                    uint chunk = (uint)Math.Min(remaining, RequestBytes);
                    DStorageNative.EnqueueRequest(_dsQueueT, new DStorageNative.Request
                    {
                        OptionsWord0 = 0,
                        OptionsWord1 = 2,
                        SourceFile = planned[i].DsFile,
                        SourceOffset = (ulong)(InjectFault == CommittedFault.Read ? fileCursor + (1L << 40) : fileCursor),   // injected: past EOF
                        SourceSize = chunk,
                        DestResource = resources[i],
                        DestOffset = (ulong)destCursor,
                        DestSize = chunk,
                        UncompressedSize = chunk,
                    });
                    remaining -= chunk;
                    fileCursor += chunk;
                    destCursor += chunk;
                }
                if ((i & 31) == 31) { DStorageNative.Submit(_dsQueueT); WaitTransient(); }   // bound the pending requests by the queue capacity
            }
            DStorageNative.Submit(_dsQueueT);
            WaitTransient();
        }
        catch
        {
            // Reads may still be queued into this heap: submit and wait them out before it is freed.
            try { DStorageNative.Submit(_dsQueueT); WaitTransient(); } catch { /* the original failure is the one to report */ }
            ReleaseTransientBatch(buffers);
            buffers = [];
            throw;
        }
        LastFallbackReason = string.Empty;
        return true;
    }

    /// <summary>Frees the buffers of <see cref="TryLoadTransientBatch"/> and the batch heap behind them.</summary>
    internal void ReleaseTransientBatch(List<VulkanDevice.Buffer> buffers)
    {
        foreach (var b in buffers) ReleaseTransient(b);
        buffers.Clear();
        if (_scratch is { } h)
        {
            _scratch = null;
            _heaps.Remove(h);
            h.ReleaseD3d();
            DropStoreRef(h);
        }
    }

    /// <summary>Frees a buffer from <see cref="TryLoadTransient"/> and its heap (immediately; this store's reference is dropped too).</summary>
    internal void ReleaseTransient(VulkanDevice.Buffer buf)
    {
        buf.Dispose();                       // drops the sub-buffer's slab reference; the scratch heap itself stays for the next transient load
        // #2491 review: a committed transient's record goes with it (per-layer streaming would otherwise grow _heaps, and every Place scan, until Seal).
        // Its D3D12 side was already dropped by the buffer's free hook.
        if (_committed) _heaps.RemoveAll(h => h.Committed && ReferenceEquals(h.Slab, buf));
    }

    private bool TryLoadCore(nint srcPtr, long bytes, bool transient, out VulkanDevice.Buffer? buf)
    {
        buf = null;
        if (_disposed || Failed) return Decline("store_unavailable");
        if (!GgufFile.TryResolveFileRange(srcPtr, bytes, out string path, out long fileOffset))
            return Decline("not_file_backed");

        long padded = (bytes + 3) & ~3L;
        if (padded > (long)_device.MaxStorageBufferRange) return Decline("exceeds_storage_buffer_range");
        nint dsFile;
        try
        {
            if (!EnsureSession(out string sessionWhy)) return Decline(sessionWhy);
            if (!_files.TryGetValue(path, out dsFile))
            {
                int hr = DStorageNative.OpenFile(_dsFactory, path, out dsFile);
                if (hr < 0) return Decline($"OpenFile(0x{hr:X8})");
                _files[path] = dsFile;
            }
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            FailureReason = e.Message;
            return Decline("store_unavailable");
        }

        // Place it: a dedicated, exactly-sized heap for big tensors; otherwise first fit in the open slab.
        var sub = transient ? PlaceTransient(padded, out string placeWhy) : Place(padded, out placeWhy);
        if (sub is null && placeWhy == RetryCommitted)   // #2490: the heap import was just refused and the store moved to committed resources
            sub = transient ? PlaceTransient(padded, out placeWhy) : Place(padded, out placeWhy);
        if (sub is null) return Decline(placeWhy);
        var (heap, subBuffer, offset) = sub.Value;

        nint queue = _dsQueue;
        if (transient && !EnsureTransientQueue(out string tWhy))
        {
            buf = null;
            subBuffer.Dispose();
            return Decline(tWhy);
        }
        if (transient) queue = _dsQueueT;

        // Pending requests are bounded by the queue capacity: drain before it fills.
        long remaining = bytes;
        long fileCursor = fileOffset;
        long destCursor = offset;
        while (remaining > 0)
        {
            if (!transient && _pendingRequests >= MaxPendingRequests) DrainQueue();
            uint chunk = (uint)Math.Min(remaining, RequestBytes);
            var req = new DStorageNative.Request
            {
                OptionsWord0 = 0,
                OptionsWord1 = 2, // source = FILE (bit 0 = 0), destination = BUFFER (bits 1..7 = 1)
                SourceFile = dsFile,
                SourceOffset = (ulong)(InjectFault == CommittedFault.Read && heap.Committed ? fileCursor + (1L << 40) : fileCursor),   // injected: past EOF
                SourceSize = chunk,
                DestResource = heap.Resource,
                DestOffset = (ulong)destCursor,
                DestSize = chunk,
                UncompressedSize = chunk,
            };
            DStorageNative.EnqueueRequest(queue, req);
            if (!transient)
            {
                _pendingRequests++;
                _inflightBytes += chunk;
            }
            remaining -= chunk;
            fileCursor += chunk;
            destCursor += chunk;
        }
        DStorageNative.Submit(queue);
        if (s_trace && D3dNative.GetDeviceRemovedReason(_d3dDevice) != 0)
            Console.Error.WriteLine($"[ds-mem] DEVICE REMOVED right after enqueue of {bytes >> 20} MiB: {Diagnose()}");

        if (transient)
        {
            try { WaitTransient(); }         // the caller reads it on the device right away; waits on the transient queue only
            catch
            {
                ReleaseTransient(subBuffer); // a failed read must not leak the sub-buffer or its heap
                throw;
            }
            LastFallbackReason = string.Empty;
            buf = subBuffer;
            return true;
        }

        LoadedTensorCount++;
        LoadedBytes += bytes;
        if (heap.Committed)
        {
            CommittedTensorCount++;
            CommittedBytes += bytes;
        }
        LastFallbackReason = string.Empty;
        buf = subBuffer;
        return true;
    }

    private bool EnsureTransientQueue(out string why)
    {
        why = string.Empty;
        if (_dsQueueT != 0) return true;
        if (!EnsureSession(out why)) return false;     // the factory
        int hr = D3dNative.CreateFence(_d3dDevice, out _fenceT);
        if (hr < 0) { why = $"CreateFence(T)(0x{hr:X8})"; return false; }
        _eventT = D3dNative.CreateEvent(0, 0, 0, 0);
        if (_eventT == 0) { why = "CreateEvent(T)"; return false; }
        var qd = new DStorageNative.QueueDesc { SourceType = 0, Capacity = DStorageNative.MaxQueueCapacity, Priority = 0, Device = _d3dDevice };
        int qr = DStorageNative.CreateQueue(_dsFactory, qd, out _dsQueueT);
        if (qr < 0) { why = $"CreateQueue(T)(0x{qr:X8})"; _dsQueueT = 0; return false; }
        return true;
    }

    /// <summary>Waits for the reads enqueued on the transient queue only; throws on a failed request like <see cref="WaitAll"/>.</summary>
    private void WaitTransient()
    {
        ulong value = ++_fenceValueT;
        DStorageNative.EnqueueSignal(_dsQueueT, _fenceT, value);
        DStorageNative.Submit(_dsQueueT);
        if (D3dNative.FenceGetCompletedValue(_fenceT) < value)
        {
            int hr = D3dNative.FenceSetEventOnCompletion(_fenceT, value, _eventT);
            if (hr < 0) throw new InvalidOperationException($"DirectStorage transient fence wait failed (0x{hr:X8}).");
            D3dNative.WaitForSingleObject(_eventT, 0xFFFFFFFF);
        }
        byte* record = stackalloc byte[DStorageNative.ErrorRecordSize];
        new Span<byte>(record, DStorageNative.ErrorRecordSize).Clear();
        DStorageNative.RetrieveErrorRecord(_dsQueueT, record);
        uint failures = *(uint*)(record + DStorageNative.ErrorRecordFailureCountOffset);
        if (failures != 0)
        {
            int hr = *(int*)(record + DStorageNative.ErrorRecordHResultOffset);
            throw new IOException($"DirectStorage failed {failures} transient read request(s); first failure 0x{hr:X8}.");
        }
    }

    private bool Decline(string reason)
    {
        LastFallbackReason = reason;
        return false;
    }

    private bool EnsureSession(out string why)
    {
        why = string.Empty;
        if (_dsQueue != 0) return true;
        if (_dsFactory == 0)
        {
            Guid iid = DStorageNative.IidFactory;
            nint f = 0;
            int hr = s_getFactory(&iid, &f);
            if (hr < 0) { why = $"DStorageGetFactory(0x{hr:X8})"; return false; }
            _dsFactory = f;
            DStorageNative.SetStagingBufferSize(_dsFactory, (uint)StagingMiB << 20);
        }

        var qd = new DStorageNative.QueueDesc
        {
            SourceType = 0, // FILE
            Capacity = DStorageNative.MaxQueueCapacity,
            Priority = 0,
            Device = _d3dDevice,
        };
        int qr = DStorageNative.CreateQueue(_dsFactory, qd, out _dsQueue);
        if (qr < 0) { why = $"CreateQueue(0x{qr:X8})"; _dsQueue = 0; return false; }
        _pendingRequests = 0;
        return true;
    }

    /// <summary>
    /// ONE reusable scratch heap serves every transient load (one heap creation per load instead of one per tensor: 96 GDN gates of Bonsai 2.5 would
    /// otherwise each create, import and free a D3D12 heap). Grown (replaced) when a larger tensor arrives; freed at <see cref="Seal"/>. Each load carves a
    /// fresh sub-buffer at offset 0, so the previous one must have been released (callers load, narrow and release one at a time).
    /// </summary>
    private Heap? _scratch;

    private (Heap Heap, VulkanDevice.Buffer Buffer, long Offset)? PlaceTransient(long padded, out string why)
    {
        why = string.Empty;
        if (_committed) return PlaceCommitted(padded, out why);   // freed by ReleaseTransient (its FreeHook drops the D3D12 resource)
        if (_scratch is not null && _scratch.Slab.Size < padded)
        {
            var old = _scratch;
            _scratch = null;
            _heaps.Remove(old);
            old.ReleaseD3d();
            DropStoreRef(old);
        }
        if (_scratch is null)
        {
            var heap = OpenHeap(AlignUp(padded, HeapAlignment), dedicated: false, out why);
            if (heap is null) return null;
            heap.Scratch = true;
            _scratch = heap;
        }
        _scratch.Used = 0;
        return CarveSubBuffer(_scratch, padded, out why);
    }

    private (Heap Heap, VulkanDevice.Buffer Buffer, long Offset)? Place(long padded, out string why)
    {
        why = string.Empty;
        if (_committed) return PlaceCommitted(padded, out why);
        if (padded >= DedicatedThresholdBytes)
        {
            var heap = OpenHeap(AlignUp(padded, HeapAlignment), dedicated: true, out why);
            if (heap is null) return null;
            return CarveSubBuffer(heap, padded, out why);
        }

        // Small tensor: first fit over every open slab (the tail a big tensor left behind is reused by later small ones, which
        // keeps the unused bytes - allocated device memory - to a fraction of one slab), then a fresh slab.
        foreach (var open in _heaps)
        {
            if (open.Dedicated || open.Scratch) continue;
            var carved = CarveSubBuffer(open, padded, out why);
            if (carved is not null) return carved;
            if (why != "slab_full") return null;
        }

        var fresh = OpenHeap(SlabBytes, dedicated: false, out why);
        if (fresh is null) return null;
        return CarveSubBuffer(fresh, padded, out why);
    }

    private (Heap, VulkanDevice.Buffer, long)? CarveSubBuffer(Heap heap, long padded, out string why)
    {
        why = string.Empty;
        var ext = new VkExternalMemoryBufferCreateInfo { sType = 1000072000, handleTypes = VulkanDevice.ExternalMemoryHandleD3D12Heap };
        var bci = new VkBufferCreateInfo
        {
            sType = VkStructureType.BufferCreateInfo,
            pNext = (nint)(&ext),
            size = (ulong)padded,
            usage = VulkanDevice.BufferUsage,
            sharingMode = VkSharingMode.Exclusive,
        };
        int cr = VulkanApi.vkCreateBuffer(_device.Handle, bci, 0, out nint buffer);
        if (cr < 0) { why = $"vkCreateBuffer({cr})"; return null; }

        VulkanApi.vkGetBufferMemoryRequirements(_device.Handle, buffer, out var req);
        long align = Math.Max(256L, (long)req.alignment);
        long offset = AlignUp(heap.Used, align);
        if (offset + (long)req.size > heap.Slab.Size)
        {
            VulkanApi.vkDestroyBuffer(_device.Handle, buffer, 0);
            why = "slab_full";
            return null;
        }
        if (heap.Slab.TypeIndex < 32 && (req.memoryTypeBits & (1u << (int)heap.Slab.TypeIndex)) == 0)
        {
            VulkanApi.vkDestroyBuffer(_device.Handle, buffer, 0);
            why = "memory_type_mismatch";
            return null;
        }
        int br = VulkanApi.vkBindBufferMemory(_device.Handle, buffer, heap.Slab.Memory, (ulong)offset);
        if (br < 0)
        {
            VulkanApi.vkDestroyBuffer(_device.Handle, buffer, 0);
            why = $"vkBindBufferMemory({br})";
            return null;
        }
        heap.Used = offset + (long)req.size;
        return (heap, new VulkanDevice.Buffer(_device, buffer, heap.Slab, offset, padded), offset);
    }

    /// <summary>
    /// #2490: a committed resource of exactly <paramref name="padded"/> bytes imported as a dedicated allocation; the imported buffer is the tensor
    /// buffer. The D3D12 side is dropped by <see cref="DrainAndRetire"/> / <see cref="Seal"/> once its reads landed (Vulkan's import keeps the memory),
    /// or by the buffer's free hook.
    /// </summary>
    private (Heap Heap, VulkanDevice.Buffer Buffer, long Offset)? PlaceCommitted(long padded, out string why)
    {
        why = string.Empty;
        // D3D12 places a committed buffer in 64 KiB pages; size the resource (and the Vulkan buffer the dedicated import binds) to whole pages
        // so the imported allocation and the D3D12 resource agree on the size. The tensor buffer still reports the tensor's padded size.
        long resourceBytes = AlignUp(padded, 64L << 10);
        if (!_batchCarving && _inflightBytes >= RetireWindowBytes) DrainAndRetire();
        if (!AdmitAgainstBudget(resourceBytes, out why, allowRetire: !_batchCarving)) return null;
        nint resource = 0;
        int hr = InjectFault == CommittedFault.CreateResource
            ? unchecked((int)0x80004005)
            : D3dNative.CreateCommittedBufferResource(_d3dDevice, (ulong)resourceBytes, D3dNative.HeapFlagShared, out resource);
        if (hr < 0) { why = $"CreateCommittedResource(0x{hr:X8}; {Diagnose()})"; return null; }
        nint sharedHandle = 0;
        VulkanDevice.Buffer? buf = null;
        try
        {
            hr = D3dNative.CreateSharedHandle(_d3dDevice, resource, out sharedHandle);
            if (hr < 0) { why = $"CreateSharedHandle(resource)(0x{hr:X8})"; return null; }
            buf = InjectFault == CommittedFault.Import ? null : _device.TryImportD3D12Resource(sharedHandle, resourceBytes, padded, out why);
            if (InjectFault == CommittedFault.Import) why = "injected_import_failure";
            if (buf is null) return null;
            var heap = new Heap { Resource = resource, Slab = buf, Dedicated = true, Committed = true, Used = padded };
            Interlocked.Increment(ref s_liveD3dHeaps);   // counted like a heap: it is charged on the D3D12 side until released (#2044)
            buf.FreeHook = heap.ReleaseD3d;
            _heaps.Add(heap);
            resource = 0;
            return (heap, buf, 0);
        }
        finally
        {
            if (sharedHandle != 0) D3dNative.CloseHandle(sharedHandle);
            if (buf is null) ComVtbl.Release(resource);
        }
    }

    /// <summary>Drops this store's reference to a heap's slab; a committed resource's buffer belongs to the caller, so there is none (#2490).</summary>
    private static void DropStoreRef(Heap h)
    {
        if (!h.Committed) h.Slab.ReleaseSlabRef();
    }

    private Heap? OpenHeap(long bytes, bool dedicated, out string why)
    {
        why = string.Empty;
        if (_inflightBytes >= RetireWindowBytes) DrainAndRetire();
        if (!AdmitAgainstBudget(bytes, out why)) return null;
        var desc = new D3dNative.HeapDesc
        {
            SizeInBytes = (ulong)bytes,
            Type = D3dNative.HeapTypeDefault,
            Alignment = (ulong)HeapAlignment,
            Flags = D3dNative.HeapFlagShared | D3dNative.HeapFlagAllowOnlyBuffers,
        };
        int hr = D3dNative.CreateHeap(_d3dDevice, desc, out nint d3dHeap);
        if (hr < 0) { why = $"CreateHeap(0x{hr:X8}; {Diagnose()})"; return null; }
        if (s_trace && (_heaps.Count & 15) == 0) Console.Error.WriteLine($"[ds-mem] heaps={_heaps.Count} +{bytes >> 20} MiB; {Diagnose()}");

        nint resource = 0, sharedHandle = 0;
        VulkanDevice.Buffer? slab = null;
        try
        {
            hr = D3dNative.CreateBufferResource(_d3dDevice, d3dHeap, 0, (ulong)bytes, out resource);
            if (hr < 0) { why = $"CreatePlacedResource(0x{hr:X8}; {Diagnose()})"; return null; }
            hr = D3dNative.CreateSharedHandle(_d3dDevice, d3dHeap, out sharedHandle);
            if (hr < 0) { why = $"CreateSharedHandle(0x{hr:X8})"; return null; }
            slab = _device.TryImportD3D12Heap(sharedHandle, bytes, out why);
            if (slab is null)
            {
                // #2490: a driver that cannot import D3D12 heaps at all (empty mask) but can import committed resources (Intel Arc): switch
                // this store to per-tensor committed resources and have the caller place the tensor again. A refusal for any other reason
                // (budget, limit, allocation failure) keeps the heap route and declines as before.
                if (ShouldSwitchToCommitted(Environment.GetEnvironmentVariable(CommittedEnvVar), why, _device.CanImportD3D12Resource))
                {
                    _committed = true;
                    CommittedSwitchReason = why;
                    why = RetryCommitted;
                }
                return null;
            }

            Interlocked.Increment(ref s_liveD3dHeaps);
            slab.AddSlabRef(); // this store's reference, released by Seal / Dispose
            var heap = new Heap { D3dHeap = d3dHeap, Resource = resource, Slab = slab, Dedicated = dedicated };
            slab.FreeHook = heap.ReleaseD3d; // no-op when the heap was already retired after its reads landed
            _heaps.Add(heap);
            d3dHeap = 0;
            resource = 0;
            return heap;
        }
        finally
        {
            if (sharedHandle != 0) D3dNative.CloseHandle(sharedHandle);
            if (slab is null || d3dHeap != 0)
            {
                ComVtbl.Release(resource);
                ComVtbl.Release(d3dHeap);
            }
        }
    }

    private static readonly bool s_trace = Environment.GetEnvironmentVariable("DOTLLM_VULKAN_MEM_TRACE") == "1";

    /// <summary>D3D12's current "local" usage of this process on the adapter (bytes), 0 when unknown. Tests and diagnostics.</summary>
    internal long D3d12LocalUsageBytes()
        => _adapter != 0 && D3dNative.QueryVideoMemoryInfo(_adapter, false, out var i) >= 0 ? (long)i.CurrentUsage : 0;

    /// <summary>"removed=0x.. local usage/budget MiB, nonlocal usage/budget MiB, ds-live MiB": what D3D12 itself thinks (diagnostics).</summary>
    internal string Diagnose()
    {
        if (_d3dDevice == 0 || _adapter == 0) return "no_device";
        int removed = D3dNative.GetDeviceRemovedReason(_d3dDevice);
        int lhr = D3dNative.QueryVideoMemoryInfo(_adapter, false, out var l);
        string local = lhr >= 0 ? $"local {l.CurrentUsage >> 20}/{l.Budget >> 20} MiB (avail-for-reservation {l.AvailableForReservation >> 20})" : $"local n/a(0x{lhr:X8})";
        int nhr = D3dNative.QueryVideoMemoryInfo(_adapter, true, out var n);
        string non = nhr >= 0 ? $"nonlocal {n.CurrentUsage >> 20}/{n.Budget >> 20} MiB" : $"nonlocal n/a(0x{nhr:X8})";
        D3dNative.GetAdapterMemory(_adapter, out long ded, out long shr);
        return $"removed=0x{removed:X8}, adapter dedicated {ded >> 20} MiB shared {shr >> 20} MiB, {local}, {non}, heaps={_heaps.Count}, ds_loaded={LoadedBytes >> 20} MiB";
    }

    /// <summary>Checks D3D12's own usage/budget (what the OS acts on) before a heap is created; retires finished heaps once if over.</summary>
    private bool AdmitAgainstBudget(long bytes, out string why, bool allowRetire = true)
    {
        why = string.Empty;
        if (_adapter == 0 || D3dNative.QueryVideoMemoryInfo(_adapter, false, out var info) < 0) return true;
        if (AdmitHeap((long)info.CurrentUsage, (long)info.Budget, bytes, BudgetFractionValue)) return true;
        if (!allowRetire)
        {
            why = $"d3d12_budget(usage {info.CurrentUsage >> 20} MiB + 2 x {bytes >> 20} MiB exceeds {(int)(BudgetFractionValue * 100)}% of {info.Budget >> 20} MiB; no retire mid-batch)";
            return false;
        }
        DrainAndRetire(); // finished heaps give back their D3D12-side charge
        if (D3dNative.QueryVideoMemoryInfo(_adapter, false, out info) < 0
            || AdmitHeap((long)info.CurrentUsage, (long)info.Budget, bytes, BudgetFractionValue)) return true;
        why = $"d3d12_budget(usage {info.CurrentUsage >> 20} MiB + 2 x {bytes >> 20} MiB exceeds {(int)(BudgetFractionValue * 100)}% of {info.Budget >> 20} MiB)";
        // No per-store warning here: the declined tensors are counted in the model ledger and VulkanModelLoader prints ONE warning per load (#2044).
        return false;
    }

    private static long AlignUp(long value, long alignment) => (value + alignment - 1) / alignment * alignment;

    /// <summary>
    /// Waits for every enqueued read, then drops the D3D12 side (heap + resource) of every dedicated heap: its reads have landed and
    /// Vulkan's import keeps the allocation alive, so the second charge (#2044: D3D12 and Vulkan each count a shared heap) goes away.
    /// Only called between tensors, never while a tensor's requests are still being enqueued. Open slabs stay until <see cref="Seal"/>.
    /// </summary>
    private void DrainAndRetire()
    {
        if (_inBatchCarve) RetiresDuringBatchCarve++;
        WaitAll();
        foreach (var h in _heaps)
            if (h.Dedicated) h.ReleaseD3d();   // the transient scratch heap is deliberately kept: it is reused until Seal
    }

    private void DrainQueue()
    {
        if (_dsQueue == 0) return;
        WaitAll();
    }

    /// <summary>
    /// Blocks until every enqueued read has landed in its heap. Throws when DirectStorage reports a failed request (the
    /// weights would be incomplete). Cheap when nothing is pending.
    /// </summary>
    internal void WaitAll()
    {
        if (_dsQueue == 0 || _pendingRequests == 0) return;
        ulong value = ++_fenceValue;
        DStorageNative.EnqueueSignal(_dsQueue, _fence, value);
        DStorageNative.Submit(_dsQueue);
        if (D3dNative.FenceGetCompletedValue(_fence) < value)
        {
            int hr = D3dNative.FenceSetEventOnCompletion(_fence, value, _event);
            if (hr < 0) throw new InvalidOperationException($"DirectStorage fence wait failed (0x{hr:X8}).");
            D3dNative.WaitForSingleObject(_event, 0xFFFFFFFF);
        }
        _pendingRequests = 0;
        _inflightBytes = 0;

        byte* record = stackalloc byte[DStorageNative.ErrorRecordSize];
        new Span<byte>(record, DStorageNative.ErrorRecordSize).Clear();
        DStorageNative.RetrieveErrorRecord(_dsQueue, record);
        uint failures = *(uint*)(record + DStorageNative.ErrorRecordFailureCountOffset);
        if (failures != 0)
        {
            int hr = *(int*)(record + DStorageNative.ErrorRecordHResultOffset);
            throw new IOException($"DirectStorage failed {failures} weight read request(s); first failure 0x{hr:X8}. The model weights are incomplete.");
        }
    }

    /// <summary>Clears the per-load counters.</summary>
    internal void Reset()
    {
        LoadedTensorCount = 0;
        LoadedBytes = 0;
        CommittedTensorCount = 0;
        CommittedBytes = 0;
        LastFallbackReason = string.Empty;
    }

    /// <summary>
    /// Ends a load: waits for the reads, closes the file handles and the DirectStorage queue and factory (freeing the staging
    /// ring), and drops this store's reference to every heap so each is freed when its last tensor is disposed.
    /// </summary>
    internal void Seal()
    {
        try
        {
            WaitAll();
            foreach (var h in _heaps) h.ReleaseD3d(); // every read landed; Vulkan owns the memory from here
            if (s_trace) Console.Error.WriteLine($"[ds-mem] seal: {Diagnose()}");
        }
        finally
        {
            foreach (var f in _files.Values) DStorageNative.CloseFile(f);
            _files.Clear();
            DStorageNative.CloseQueue(_dsQueue);
            _dsQueue = 0;
            if (_dsQueueT != 0) { DStorageNative.CloseQueue(_dsQueueT); _dsQueueT = 0; }
            if (_eventT != 0) { D3dNative.CloseHandle(_eventT); _eventT = 0; }
            ComVtbl.Release(_fenceT); _fenceT = 0;
            ComVtbl.Release(_dsFactory);
            _dsFactory = 0;
            _pendingRequests = 0;
            foreach (var h in _heaps) DropStoreRef(h);
            _heaps.Clear();
            _scratch = null;
        }
    }

    private void ReleaseDevice()
    {
        if (_event != 0) { D3dNative.CloseHandle(_event); _event = 0; }
        ComVtbl.Release(_fence); _fence = 0;
        ComVtbl.Release(_d3dDevice); _d3dDevice = 0;
        ComVtbl.Release(_adapter); _adapter = 0;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try { Seal(); } catch { /* disposing a store whose reads failed must not mask the original error */ }
        ReleaseDevice();
    }
}
