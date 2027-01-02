using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan;

/// <summary>
/// Label-keyed GPU-timestamp stage profile for one command buffer (#2517). <see cref="Mark"/> writes a BOTTOM_OF_PIPE timestamp; after the submit,
/// <see cref="Collect"/> charges each delta to the label of the later stamp. Unlike a split-submit mark it adds no submit/fence sync, so a stage of a few
/// microseconds reads as itself. Overlapping dispatches (no barrier between them) are charged to whichever stamp they finish before, so the per-label
/// split is approximate but the total is exact.
/// </summary>
internal sealed class VulkanStageTimestamps : IDisposable
{
    private readonly VulkanDevice _device;
    private readonly int _max;
    private nint _pool;
    private float _periodNs;
    private readonly List<string> _labels = new();
    private readonly Dictionary<string, (double Ms, int Count)> _acc = new();

    public VulkanStageTimestamps(VulkanDevice device, int maxQueries = 4096) { _device = device; _max = maxQueries; }

    /// <summary>Whether the queue can timestamp and the pool exists.</summary>
    public bool Available { get; private set; }

    /// <summary>Records the pool reset and the baseline stamp at the top of a command buffer.</summary>
    public void Begin(nint cmd)
    {
        if (_pool == 0)
        {
            _periodNs = _device.TimestampPeriodNs;
            if (_periodNs <= 0f) return;
            var qci = new VkQueryPoolCreateInfo { sType = 11, queryType = 2, queryCount = (uint)_max };
            if (VulkanApi.vkCreateQueryPool(_device.Handle, qci, 0, out _pool) < 0 || _pool == 0) { _pool = 0; return; }
        }
        Available = true;
        VulkanApi.vkCmdResetQueryPool(cmd, _pool, 0, (uint)_max);
        _labels.Clear();
        _labels.Add("<base>");
        VulkanApi.vkCmdWriteTimestamp(cmd, VkPipelineStageFlags.BottomOfPipe, _pool, 0);
    }

    /// <summary>Stamps the boundary after a stage.</summary>
    public void Mark(nint cmd, string label)
    {
        if (!Available || _labels.Count >= _max) return;
        VulkanApi.vkCmdWriteTimestamp(cmd, VkPipelineStageFlags.BottomOfPipe, _pool, (uint)_labels.Count);
        _labels.Add(label);
    }

    /// <summary>Reads the stamps of the submitted (fence-signalled) command buffer and accumulates the per-label deltas.</summary>
    public unsafe void Collect()
    {
        if (!Available || _labels.Count < 2) return;
        var ts = new ulong[_labels.Count];
        fixed (ulong* p = ts)
        {
            if (VulkanApi.vkGetQueryPoolResults(_device.Handle, _pool, 0, (uint)ts.Length, (nuint)(ts.Length * sizeof(ulong)), (nint)p, sizeof(ulong), flags: 0x1 | 0x2) < 0) return;
        }
        double toMs = _periodNs / 1_000_000.0;
        for (int i = 1; i < ts.Length; i++)
        {
            _acc.TryGetValue(_labels[i], out var v);
            _acc[_labels[i]] = (v.Ms + (ts[i] - ts[i - 1]) * toMs, v.Count + 1);
        }
    }

    /// <summary>Accumulated (ms, count) per label.</summary>
    public IReadOnlyDictionary<string, (double Ms, int Count)> Totals => _acc;

    /// <summary>Drops the accumulated totals (a bench reads one arm's profile at a time).</summary>
    public void ClearTotals() => _acc.Clear();

    public void Dispose()
    {
        if (_pool != 0) { VulkanApi.vkDestroyQueryPool(_device.Handle, _pool, 0); _pool = 0; }
    }
}
