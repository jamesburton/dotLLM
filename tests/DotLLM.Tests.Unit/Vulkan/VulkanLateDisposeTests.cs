using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Interop;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2143: a buffer disposed after its device (a pooled recurrent checkpoint or a state cache released late) must not reach a vk* call on the
/// destroyed device handle. The CUDA analogue (a late free releasing another model's reused address) corrupted a later test's model; on Vulkan a
/// call on the zeroed handle is undefined behaviour. The control disposes a buffer while the device is alive, so both paths run.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanLateDisposeTests
{
    [SkippableFact]
    public void BufferDisposedAfterItsDevice_IsDroppedWithoutTouchingTheDevice()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        var device = VulkanDevice.Create();
        var control = device.Allocate(4096);
        var late = device.AllocateDeviceLocal(4096);
        control.Dispose();   // device alive: the ordinary free path
        device.Dispose();
        late.Dispose();      // device gone: must return without a vk* call (this used to call vkDestroyBuffer on a null device handle)
        late.Dispose();      // and stay idempotent
    }

    /// <summary>
    /// A host-import buffer owns a VkBuffer and VkDeviceMemory on the device (the host pages belong to the caller), so disposing it after its device
    /// must also skip vk*. Exercises both the <see cref="VulkanDevice.Buffer"/> wrapper (<c>TryWrapHostVisible</c>) and the raw
    /// <see cref="HostVisibleBuffer"/>. Mutant: restore the <c>_hostImport is null</c> exemption in Buffer.Dispose and drop the guard in
    /// HostVisibleBuffer.Dispose; this test then calls vkDestroyBuffer / vkFreeMemory on a zeroed handle.
    /// </summary>
    [SkippableFact]
    public unsafe void HostImportBufferDisposedAfterItsDevice_IsDroppedWithoutTouchingTheDevice()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        var device = VulkanDevice.Create();
        Skip.IfNot(device.HasExternalMemoryHost, "Driver does not support VK_EXT_external_memory_host on this host.");
        long align = (long)device.MinImportedHostPointerAlignment;
        long bytes = Math.Max(align, 4096);
        void* host = NativeMemory.AlignedAlloc((nuint)bytes, (nuint)align);
        try
        {
            var wrapped = device.TryWrapHostVisible((nint)host, bytes);
            var raw = HostVisibleBuffer.TryCreate(device, (nint)host, bytes);
            Skip.If(wrapped is null || raw is null, "Driver rejected the host-pointer import.");
            device.Dispose();
            wrapped!.Dispose();
            wrapped.Dispose();
            raw!.Dispose();
            raw.Dispose();
        }
        finally
        {
            NativeMemory.AlignedFree(host);
        }
    }
}
