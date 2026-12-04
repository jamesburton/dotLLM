using DotLLM.Core.Configuration;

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

    /// <summary>Free resident bytes as admission sees them, or null when they cannot be read.</summary>
    internal static long? QueryFreeBytes(VulkanDevice device)
    {
        if (FreeBytesOverride is { } fake) return fake();
        try
        {
            long capacity = device.ResidentCapacityBytes();
            if (capacity <= 0) return null;
            long other = 0;
            try { other = device.ReadOtherProcessPressure()?.OtherBytes ?? 0; } catch (Exception) { /* diagnostics only */ }
            return capacity - device.ResidentLiveBytes() - other;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return null;
        }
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
