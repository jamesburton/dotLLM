using System.Runtime.CompilerServices;

namespace DotLLM.Vulkan;

/// <summary>
/// Test-only seam (#2190): a hook invoked before any native Vulkan call that probes or creates a device.
/// Always null in production; the test assemblies install a guard that refuses GPU access unless the
/// GPU lock is held. Kept in its own type so installing it never runs <see cref="VulkanDevice"/>'s static constructor.
/// </summary>
internal static class VulkanTestGate
{
    internal static Action? Hook;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Check() => Hook?.Invoke();
}
