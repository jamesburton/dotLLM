using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

public sealed partial class VulkanQwen3MoeHybridTransformerModel
{
    // Test-only sub-layer taps (#2290): which op of one layer first differs between a 1-row and an n-row forward. Null / -1 in production: every tap site is one int compare.
    // A tap copies the first rows of an intermediate buffer into a capture slot INSIDE the open command buffer (no submission split, no descriptor-cached buffer is re-created);
    // the host reads the slots after the forward (Q4TakeTaps).
    private const int TapMaxRows = 4, TapMaxWidth = 32768, TapMaxSlots = 40;
    private VulkanDevice.Buffer? _tapBuf;
    private readonly List<(string Name, int Rows, int Width)> _tapSlots = [];

    /// <summary>Layer whose taps are captured, or -1 (production). Set before a forward, read with <see cref="Q4TakeTaps"/> after it.</summary>
    internal int Q4TapLayer { get; set; } = -1;

    /// <summary>Captures the first <paramref name="width"/> floats of the first rows of <paramref name="src"/> (row stride <paramref name="rowWidth"/> floats, default = <paramref name="width"/>) when <paramref name="layer"/> is the tapped layer.</summary>
    internal void Q4Tap(nint cmdBuf, string name, int layer, VulkanDevice.Buffer src, int rows, int width, int rowWidth = 0)
    {
        if (layer != Q4TapLayer) return;
        if (rowWidth <= 0) rowWidth = width;
        rows = Math.Min(rows, TapMaxRows); width = Math.Min(width, TapMaxWidth);
        if (_tapSlots.Count >= TapMaxSlots) return;
        _tapBuf ??= _device.AllocateDeviceLocal((long)TapMaxSlots * TapMaxRows * TapMaxWidth * sizeof(float));
        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        long slotBase = (long)_tapSlots.Count * TapMaxRows * TapMaxWidth * sizeof(float);
        for (int r = 0; r < rows; r++)
            RecordCopyBufferRange(cmdBuf, src, _tapBuf, (ulong)((long)r * rowWidth * sizeof(float)), (ulong)(slotBase + (long)r * width * sizeof(float)), (ulong)((long)width * sizeof(float)));
        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        _tapSlots.Add((name, rows, width));
    }

    /// <summary>Reads the captured slots (call after the forward returned) and clears them for the next forward.</summary>
    internal List<(string Name, int Rows, int Width, float[] Data)> Q4TakeTaps()
    {
        var res = new List<(string, int, int, float[])>();
        if (_tapBuf is null) { _tapSlots.Clear(); return res; }
        var all = new float[(long)TapMaxSlots * TapMaxRows * TapMaxWidth];
        _device.Download(_tapBuf, all);
        for (int s = 0; s < _tapSlots.Count; s++)
        {
            var (name, rows, width) = _tapSlots[s];
            var d = new float[rows * width];
            for (int r = 0; r < rows; r++) Array.Copy(all, (long)s * TapMaxRows * TapMaxWidth + (long)r * width, d, (long)r * width, width);
            res.Add((name, rows, width, d));
        }
        _tapSlots.Clear();
        return res;
    }
}
