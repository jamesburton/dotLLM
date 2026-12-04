using DotLLM.Vulkan;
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
}
