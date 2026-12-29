using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Small lookup-by-buffer-handles cache of populated descriptor sets. One
/// instance per kernel — trades a little host-side memory for eliminating
/// <c>vkAllocateDescriptorSets</c> + <c>vkUpdateDescriptorSets</c> on the
/// hot forward path whenever a kernel is called with the same buffer set
/// as a previous call.
/// </summary>
/// <remarks>
/// <para>
/// The cache keys on the descriptor set's buffer handles — not on any
/// push-constant values, because the Vulkan spec lets the same set be
/// rebound under different push constants, and the kernel re-issues
/// <c>vkCmdPushConstants</c> per call anyway. Within one forward pass
/// every kernel is called with many distinct buffer tuples (one per
/// layer × one per projection), but across forwards the tuples repeat —
/// weights are fixed, activation scratch is fixed, only the token sequence
/// changes. So the cache warms up in the first forward and stays warm for
/// the life of the model.
/// </para>
/// <para>
/// Structure is a linear probe over a fixed-capacity array of slots. With
/// <c>Capacity = 256</c> we comfortably cover SmolLM-135M's 211 matmul
/// descriptor variants per forward and still fit larger models; the
/// linear scan cost is trivial compared to a single
/// <c>vkAllocateDescriptorSets</c> round-trip. A cache that needs more than <c>Capacity</c> distinct tuples chains an
/// overflow pool (#2143); only <see cref="Reset"/> frees sets.
/// </para>
/// <para>
/// Raw handles are only a safe key while the buffer lives: drivers recycle <c>VkBuffer</c>
/// handle values, so a buffer destroyed and re-created (a per-request KV cache is the common
/// case) can come back under a handle that still has an entry. Entries naming a destroyed
/// buffer are therefore evicted via the device's destroy log before every lookup — see
/// <see cref="VulkanDevice.BufferDestroyEpoch"/> and issue #467.
/// </para>
/// </remarks>
internal sealed class DescriptorSetCache
{
    /// <summary>
    /// Fixed cache slot count. MUST equal the pool's <see cref="KernelSupport.DefaultMaxSetsPerPool"/>
    /// so the cache can hold every set the pool can allocate. Previously 256 while the pool held
    /// 1024 — a model with &gt;256 distinct buffer tuples for one kernel (e.g. gemma4-26B: 30 layers ×
    /// many projections) overflowed the cache MID-COMMAND-BUFFER, triggering <see cref="Reset"/>
    /// (vkResetDescriptorPool) which freed descriptor sets still referenced by already-recorded
    /// dispatches — silent cross-layer corruption that a pipeline barrier could not fix (only a full
    /// submit between layers, which drains the queue). Keeping the two equal makes overflow unreachable
    /// until a caller genuinely needs more sets than the pool holds; since #2143 the cache then chains an overflow pool and grows (never resets mid-pass).
    /// </summary>
    internal const int Capacity = (int)KernelSupport.DefaultMaxSetsPerPool;

    /// <summary>Hard upper bound on buffers per descriptor set — matches the widest kernel (mamba3 canonical SSD MIMO scan, 13 bindings: state, v, qRoped, kRoped, qkPreDotSum, scale, gamma, adt, d, z, mimoZ, mimoO, y).</summary>
    private const int MaxBuffersPerSet = 13;

    private readonly VulkanDevice _device;
    private readonly nint _pool;
    private readonly nint _setLayout;
    private readonly int _buffersPerSet;
    private readonly uint _writesMask;
    private readonly int _tailCount;
    private readonly uint _tailFirstBinding;

    // Parallel arrays indexed by slot. _keys[i] holds MaxBuffersPerSet nints;
    // unused trailing slots are zero. _sets[i] is the descriptor set handle
    // populated for that key; 0 means empty.
    private nint[] _keys;
    private nint[] _sets;
    private int _count;

    // Growth (#2143): the kernel's own pool holds Capacity sets. A caller that needs more distinct tuples in one forward (a LoRA adapter with thousands of
    // routed-expert sites: one tuple per (layer, expert, projection)) used to throw MID-COMMAND-BUFFER. Allocating more sets never invalidates the ones
    // already recorded, so the cache now chains overflow pools (device-owned, destroyed with the device) and grows its slot arrays; only Reset frees.
    private readonly List<nint> _overflowPools = new();
    private int _poolIndex;          // 0 = the kernel's pool, i = _overflowPools[i - 1]
    private int _allocatedInPool;    // sets allocated from the current pool since the last Reset

    // Descriptor sets whose entries were evicted because one of their buffers was destroyed
    // (issue #467). Still allocated from _pool, so they are rewritten on the next miss rather
    // than allocating afresh — without reuse, per-request KV caches would exhaust the pool.
    private nint[] _freeSets;
    private int _freeCount;

    // The device's BufferDestroyEpoch this cache has evicted up to; see EvictDestroyed.
    private long _seenDestroyEpoch;
    private HashSet<nint>? _destroyedScratch;

    /// <summary>
    /// Builds the cache against <paramref name="pipeline"/>'s descriptor-set
    /// layout. The pipeline also supplies its SPIR-V-reflected storage-buffer
    /// writes mask (<see cref="ComputePipeline.StorageWritesMask"/>) — this is
    /// the single choke point every kernel dispatch passes through, so
    /// <see cref="GetOrCreate"/> declares the dispatch's read/write buffer
    /// set to the device's active <see cref="VulkanHazardTracker"/> (issue
    /// #144) right before the caller records the dispatch.
    /// </summary>
    /// <param name="device">The device.</param>
    /// <param name="pool">Descriptor pool the sets come from.</param>
    /// <param name="pipeline">Pipeline whose set layout the sets use.</param>
    /// <param name="buffersPerSet">Buffers per set, the tail included.</param>
    /// <param name="tailCount">
    /// Number of trailing buffers bound at fixed binding numbers from <paramref name="tailFirstBinding"/> instead of at their index
    /// (the TurboQuant KV operands at bindings 12..14, #1892). Their hazard-mask bits are clear: the tail is read-only by contract.
    /// </param>
    /// <param name="tailFirstBinding">Binding number of the first tail buffer.</param>
    public DescriptorSetCache(VulkanDevice device, nint pool, ComputePipeline pipeline, int buffersPerSet, int tailCount = 0, uint tailFirstBinding = 0)
    {
        if (tailCount < 0 || tailCount >= buffersPerSet || (tailCount > 0 && tailFirstBinding < (uint)(buffersPerSet - tailCount)))
            throw new ArgumentOutOfRangeException(nameof(tailCount));
        _tailCount = tailCount;
        _tailFirstBinding = tailFirstBinding;
        if (buffersPerSet <= 0 || buffersPerSet > MaxBuffersPerSet)
            throw new ArgumentOutOfRangeException(nameof(buffersPerSet));
        _device = device;
        _pool = pool;
        _setLayout = pipeline.DescriptorSetLayout;
        _writesMask = pipeline.StorageWritesMask;
        _buffersPerSet = buffersPerSet;
        _keys = new nint[Capacity * MaxBuffersPerSet];
        _sets = new nint[Capacity];
        _freeSets = new nint[Capacity];
        _seenDestroyEpoch = device.BufferDestroyEpoch;
    }

    /// <summary>Live entries. Exposed for tests.</summary>
    internal int Count => _count;

    /// <summary>Overflow pools chained beyond the kernel's own (test hook, #2143).</summary>
    internal int OverflowPoolCount => _overflowPools.Count;

    /// <summary>
    /// Allocates one set, moving to the next pool when the current one holds <see cref="Capacity"/> (every pool here is created with that many sets).
    /// Never frees or resets anything, so it is safe mid-recording.
    /// </summary>
    private nint AllocateSet()
    {
        if (_allocatedInPool >= Capacity)
        {
            _poolIndex++;
            if (_poolIndex > _overflowPools.Count)
                _overflowPools.Add(_device.CreateOverflowDescriptorPool((uint)_buffersPerSet));
            _allocatedInPool = 0;
        }
        nint pool = _poolIndex == 0 ? _pool : _overflowPools[_poolIndex - 1];
        nint set = KernelSupport.AllocateDescriptorSet(_device, pool, _setLayout);
        _allocatedInPool++;
        return set;
    }

    private void GrowSlots()
    {
        int n = _sets.Length * 2;
        Array.Resize(ref _keys, n * MaxBuffersPerSet);
        Array.Resize(ref _sets, n);
        Array.Resize(ref _freeSets, n);
    }

    /// <summary>
    /// Returns a populated descriptor set for <paramref name="buffers"/> —
    /// allocates + writes one on first call, reuses it thereafter. The
    /// caller owns the cache lifetime; <see cref="Reset"/> drops every
    /// entry (e.g. on pool exhaustion).
    /// </summary>
    public nint GetOrCreate(ReadOnlySpan<nint> buffers)
    {
        if (buffers.Length != _buffersPerSet)
            throw new ArgumentException(
                $"Expected {_buffersPerSet} buffers, got {buffers.Length}.", nameof(buffers));

        // Hazard-scoped barriers (issue #144): every kernel calls GetOrCreate
        // with the exact buffer list of the dispatch it is about to record,
        // so this is where the dispatch's access set is declared. Emits a
        // batched barrier into the current command buffer only on a real
        // RAW/WAR/WAW conflict. No-op (null) outside a tracked forward.
        _device.ActiveHazards?.OnDispatch(buffers, _writesMask);

        // A destroyed buffer's handle value may already belong to a new buffer, so an entry keyed
        // on it would bind the freed allocation (issue #467). One volatile read when nothing moved.
        if (_device.BufferDestroyEpoch != _seenDestroyEpoch)
            EvictDestroyed();

        // Linear scan — 256 entries × up-to-4 pointer comparisons is
        // ~a microsecond, well below vkAllocateDescriptorSets latency.
        for (int i = 0; i < _count; i++)
        {
            if (Matches(i, buffers))
                return _sets[i];
        }

        // Miss — write + insert, reusing an evicted set when there is one. Resetting a pool here would free sets still referenced by dispatches already
        // recorded in the open command buffer (silent corruption), so a full cache GROWS instead (#2143): more slots, and sets from a chained overflow pool.
        if (_count >= _sets.Length) GrowSlots();

        nint set = _freeCount > 0
            ? _freeSets[--_freeCount]
            : AllocateSet();
        KernelSupport.WriteBufferBindings(_device, set, buffers, tailCount: _tailCount, tailFirstBinding: _tailFirstBinding);
        _device.RecordBuffersBound(buffers);

        int slot = _count;
        int baseIdx = slot * MaxBuffersPerSet;
        for (int j = 0; j < _buffersPerSet; j++)
            _keys[baseIdx + j] = buffers[j];
        _sets[slot] = set;
        _count++;
        return set;
    }

    // Sub-range descriptor sets (#1437): the same buffer handles bound at different byte offsets (one set per packed-embedding segment).
    // Kept apart from the whole-buffer slots so the existing key arrays and their scans are untouched.
    private readonly record struct RangedKey(nint B0, nint B1, nint B2, nint B3, ulong O0, ulong O1, ulong O2, ulong O3);
    private readonly Dictionary<RangedKey, nint> _ranged = new();
    private readonly List<nint> _rangedFree = new();

    /// <summary>Hard cap on live sub-range sets (they share the pool with the whole-buffer sets).</summary>
    internal const int MaxRangedSets = 256;

    /// <summary>
    /// Like <see cref="GetOrCreate"/>, but binds buffer <c>i</c> from byte offset <paramref name="offsets"/>[i] to its end (a sub-range
    /// descriptor). At most four buffers. Offsets must be multiples of 256 (the Vulkan ceiling for minStorageBufferOffsetAlignment).
    /// The hazard tracker still sees the whole buffers, which is conservative.
    /// </summary>
    public nint GetOrCreateWithOffsets(ReadOnlySpan<nint> buffers, ReadOnlySpan<ulong> offsets)
    {
        if (_tailCount != 0) throw new InvalidOperationException("Sub-range sets do not support tail bindings.");
        if (buffers.Length != _buffersPerSet || buffers.Length > 4 || offsets.Length != buffers.Length)
            throw new ArgumentException($"Expected {_buffersPerSet} (<= 4) buffers and as many offsets.", nameof(buffers));
        for (int i = 0; i < offsets.Length; i++)
            if ((offsets[i] & 255UL) != 0) throw new ArgumentException("Descriptor offsets must be multiples of 256.", nameof(offsets));

        _device.ActiveHazards?.OnDispatch(buffers, _writesMask);
        if (_device.BufferDestroyEpoch != _seenDestroyEpoch)
            EvictDestroyed();

        var key = new RangedKey(buffers[0], buffers.Length > 1 ? buffers[1] : 0, buffers.Length > 2 ? buffers[2] : 0, buffers.Length > 3 ? buffers[3] : 0,
            offsets[0], offsets.Length > 1 ? offsets[1] : 0, offsets.Length > 2 ? offsets[2] : 0, offsets.Length > 3 ? offsets[3] : 0);
        if (_ranged.TryGetValue(key, out nint existing)) return existing;
        if (_ranged.Count >= MaxRangedSets)
            throw new InvalidOperationException($"DescriptorSetCache: more than {MaxRangedSets} distinct sub-range tuples in one forward.");

        nint set;
        if (_rangedFree.Count > 0) { set = _rangedFree[^1]; _rangedFree.RemoveAt(_rangedFree.Count - 1); }
        else if (_freeCount > 0) set = _freeSets[--_freeCount];
        else set = AllocateSet();
        KernelSupport.WriteBufferBindings(_device, set, buffers, offsets);
        _device.RecordBuffersBound(buffers);
        _ranged[key] = set;
        return set;
    }

    /// <summary>
    /// Forgets every cached entry and resets the underlying descriptor
    /// pool. Call when the caller has externally invalidated the sets
    /// (e.g. the kernel's scratch buffers were re-allocated).
    /// </summary>
    public void Reset()
    {
        // #369: shared READ lock — see VulkanDevice.s_lifecycleLock's doc
        // comment. vkResetDescriptorPool bulk-frees every descriptor set in
        // the pool, the same "device frees an object" hazard class as
        // AllocateDescriptorSet's vkAllocateDescriptorSets.
        VulkanDevice.s_lifecycleLock.EnterReadLock();
        try
        {
            VulkanApi.vkResetDescriptorPool(_device.Handle, _pool, 0)
                .ThrowOnError("vkResetDescriptorPool DescriptorSetCache");
            foreach (nint extra in _overflowPools)   // kept for reuse; destroyed with the device
                VulkanApi.vkResetDescriptorPool(_device.Handle, extra, 0)
                    .ThrowOnError("vkResetDescriptorPool DescriptorSetCache overflow");
        }
        finally
        {
            VulkanDevice.s_lifecycleLock.ExitReadLock();
        }
        Array.Clear(_keys);
        Array.Clear(_sets);
        _count = 0;
        _freeCount = 0;
        _poolIndex = 0;
        _allocatedInPool = 0;
        _ranged.Clear();
        _rangedFree.Clear();
        _seenDestroyEpoch = _device.BufferDestroyEpoch;
    }

    /// <summary>
    /// Drops every entry that references a buffer destroyed since the last call, moving its set to
    /// the free list for reuse.
    /// </summary>
    /// <remarks>
    /// Rewriting an evicted set is safe even mid-recording: its entry names a destroyed buffer, so
    /// no pending or recording command buffer can legally still use it. The one exception is the
    /// overrun path — more than <see cref="VulkanDevice.DestroyLogCapacity"/> destroys since this
    /// cache last ran — which evicts everything, including sets a recording command buffer might
    /// hold. That needs thousands of buffer destroys between two dispatches of one kernel inside a
    /// single recording, which no forward pass does; it is accepted rather than guarded.
    /// </remarks>
    private void EvictDestroyed()
    {
        var destroyed = _destroyedScratch ??= new HashSet<nint>();
        destroyed.Clear();
        bool complete = _device.TryCollectDestroyedSince(_seenDestroyEpoch, destroyed, out long epoch);
        _seenDestroyEpoch = epoch;

        if (_ranged.Count > 0)
        {
            List<RangedKey>? drop = null;
            foreach (var kv in _ranged)
            {
                var k = kv.Key;
                if (!complete || destroyed.Contains(k.B0) || destroyed.Contains(k.B1) || destroyed.Contains(k.B2) || destroyed.Contains(k.B3))
                    (drop ??= new()).Add(k);
            }
            if (drop is not null)
                foreach (var k in drop) { _rangedFree.Add(_ranged[k]); _ranged.Remove(k); }
        }

        int i = 0;
        while (i < _count)
        {
            if (complete && !ReferencesAny(i, destroyed))
            {
                i++;
                continue;
            }

            // Evict slot i: park its set, then move the last live entry into the hole.
            _freeSets[_freeCount++] = _sets[i];
            int last = --_count;
            if (i != last)
            {
                Array.Copy(_keys, last * MaxBuffersPerSet, _keys, i * MaxBuffersPerSet, MaxBuffersPerSet);
                _sets[i] = _sets[last];
            }
            Array.Clear(_keys, last * MaxBuffersPerSet, MaxBuffersPerSet);
            _sets[last] = 0;
        }
    }

    private bool ReferencesAny(int slot, HashSet<nint> handles)
    {
        int baseIdx = slot * MaxBuffersPerSet;
        for (int j = 0; j < _buffersPerSet; j++)
        {
            if (handles.Contains(_keys[baseIdx + j]))
                return true;
        }
        return false;
    }

    private bool Matches(int slot, ReadOnlySpan<nint> buffers)
    {
        int baseIdx = slot * MaxBuffersPerSet;
        for (int j = 0; j < _buffersPerSet; j++)
        {
            if (_keys[baseIdx + j] != buffers[j])
                return false;
        }
        return true;
    }
}
