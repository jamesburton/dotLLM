using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;

namespace DotLLM.Vulkan;

/// <summary>
/// Admission of runtime LoRA device allocations on Vulkan (#2143): adapter factor uploads and the stage-1 scratch, whose size grows with the adapter's rank now that no rank is
/// capped. Asked BEFORE anything is allocated, against the device's free resident capacity (capacity minus this process's live bytes minus other processes' GPU memory, the
/// <c>VulkanNemotronHKvCache</c> eager-growth formula) beside the <see cref="DeviceMemoryBudget.ReserveEnvVar"/> reserve, so a refusal is a typed
/// <see cref="DeviceMemoryAdmissionException"/> that leaves the model and the adapter cache untouched instead of a driver spill or a mid-upload failure.
/// </summary>
internal static class VulkanLoraAdmission
{
    private static readonly AsyncLocal<Func<long?>?> s_freeBytesOverride = new();

    /// <summary>Test seam: a fake free-bytes source for the current async flow (null reading = no reading, admitted: the allocation's own failure is the check).</summary>
    internal static Func<long?>? FreeBytesOverride
    {
        get => s_freeBytesOverride.Value;
        set => s_freeBytesOverride.Value = value;
    }

    private sealed class OtherReading { public long Bytes; public long Ticks; }
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<VulkanDevice, OtherReading> s_other = new();

    /// <summary>How long a reading of other processes' GPU memory is reused.</summary>
    internal static readonly TimeSpan OtherProcessReadingTtl = TimeSpan.FromSeconds(5);

    /// <summary>
    /// Other processes' GPU memory on <paramref name="device"/>, re-read at most every <see cref="OtherProcessReadingTtl"/>. The read is a Windows PDH counter query that takes
    /// tens to hundreds of milliseconds; doing it on every adapter upload and scratch growth put it on the first adapter forward's latency (the #2140 runner saw
    /// <c>Forward_AdapterCache_AmortisesUploadCost</c> slow down). Other processes' usage moves on a seconds scale, so a short-lived reading admits the same.
    /// </summary>
    private static long OtherProcessBytes(VulkanDevice device)
    {
        var r = s_other.GetOrCreateValue(device);
        long now = Environment.TickCount64;
        lock (r)
        {
            if (r.Ticks != 0 && now - r.Ticks < (long)OtherProcessReadingTtl.TotalMilliseconds) return r.Bytes;
            long other = 0;
            try { other = device.ReadOtherProcessPressure()?.OtherBytes ?? 0; } catch (Exception) { /* diagnostics only */ }
            r.Bytes = other; r.Ticks = now == 0 ? 1 : now;
            return other;
        }
    }

    /// <summary>Free resident bytes as admission sees them, or null when they cannot be read.</summary>
    internal static long? QueryFreeBytes(VulkanDevice device)
    {
        if (FreeBytesOverride is { } fake) return fake();
        try
        {
            long capacity = device.ResidentCapacityBytes();
            if (capacity <= 0) return null;
            return capacity - device.ResidentLiveBytes() - OtherProcessBytes(device);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return null;
        }
    }

    /// <summary>Whether <paramref name="bytes"/> fit beside the reserve (true when the free figure cannot be read: the allocation is then the check).</summary>
    internal static bool Fits(VulkanDevice device, long bytes)
    {
        if (bytes <= 0 || QueryFreeBytes(device) is not long free) return true;
        long reserve = DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DeviceMemoryBudget.ReserveEnvVar));
        return DeviceMemoryBudget.Fits(free, bytes, reserve);
    }

    /// <summary>
    /// Admits the uploads a batch still needs BEFORE any request of it runs (#2131 review): every distinct, non-zero-scale adapter of the batch not yet in
    /// <paramref name="cache"/>, less what evicting the cached uploads of other adapters would free, plus <paramref name="scratchBytes"/> of stage-1 scratch growth. A refusal
    /// leaves every request of the batch un-run (no KV or recurrent state advanced). <paramref name="contract"/> is the host's own site contract (#2215): the cache is keyed on
    /// it, so the same instance the host uploads under must be passed here, or a cached upload would be planned (and admitted) a second time.
    /// </summary>
    internal static void AdmitBatch(VulkanDevice device, VulkanLoraAdapterCache? cache, IEnumerable<ILoraAdapter?> adapters, VulkanLoraAdapter.FactorFormat format,
        VulkanLoraAdapter.SiteContract contract, long scratchBytes)
    {
        var batch = new HashSet<ILoraAdapter>(ReferenceEqualityComparer.Instance);
        long need = Math.Max(0, scratchBytes);
        foreach (var a in adapters)
        {
            if (a is null || DotLLM.Core.Lora.LoraScale.IsZero(a) || !batch.Add(a)) continue;
            if (cache?.Contains(a, format, contract) == true) continue;
            need += VulkanLoraAdapter.PlannedDeviceBytes(a, format, contract, VulkanLoraAdapter.PackedRange(device));
        }
        if (need <= 0 || QueryFreeBytes(device) is not long free) return;
        long reserve = DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DeviceMemoryBudget.ReserveEnvVar));
        long freeable = cache?.EvictableBytes(batch) ?? 0;
        if (DeviceMemoryBudget.Fits(free + freeable, need, reserve)) return;
        throw new DeviceMemoryAdmissionException(
            DeviceMemoryBudget.DescribeRefusal($"LoRA uploads of a {batch.Count}-adapter batch", need, free + freeable, reserve,
                "Use lower-rank adapters, fewer distinct adapters per batch, or free GPU memory"),
            need, free + freeable, reserve);
    }

    /// <summary>
    /// Admits <paramref name="bytes"/> on <paramref name="device"/> or throws. Where the free figure cannot be read the allocation attempt is the admission (as the KV cache does).
    /// </summary>
    /// <param name="device">The device.</param>
    /// <param name="what">What the allocation is for.</param>
    /// <param name="bytes">Bytes it needs.</param>
    /// <exception cref="DeviceMemoryAdmissionException">It does not fit.</exception>
    internal static void EnsureFits(VulkanDevice device, string what, long bytes)
    {
        if (bytes <= 0 || QueryFreeBytes(device) is not long free) return;
        long reserve = DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DeviceMemoryBudget.ReserveEnvVar));
        if (DeviceMemoryBudget.Fits(free, bytes, reserve)) return;
        throw new DeviceMemoryAdmissionException(
            DeviceMemoryBudget.DescribeRefusal(what, bytes, free, reserve, "Use a lower-rank adapter, fewer stacked adapters, or free GPU memory"),
            bytes, free, reserve);
    }
}
