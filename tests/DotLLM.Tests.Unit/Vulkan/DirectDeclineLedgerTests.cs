using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2082 decline ledger: only the persistent DirectStorage attempt (DirectStorage's final answer for a tensor) counts a decline; the transient attempts that
/// precede it are optimisation attempts and must not (they used to double count, count phantoms, and a persistent attempt that skipped counting hid declines).
/// A synthetic pointer is not file-backed, so DirectStorage declines it with "not_file_backed" whatever the device.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class DirectDeclineLedgerTests
{
    [SkippableFact]
    public void OnlyThePersistentAttemptCountsADecline()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        string? saved = Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DIRECT_STORAGE");
        Environment.SetEnvironmentVariable("DOTLLM_VULKAN_DIRECT_STORAGE", "1");   // read per call
        nint mem = (nint)NativeMemory.AlignedAlloc(1 << 20, 4096);
        try
        {
            using var device = VulkanDevice.Create();
            Skip.IfNot(VulkanWeightImportPolicy.TryDirectEnabledForTests(device), "DirectStorage is not usable on this host (dstorage.dll missing).");
            VulkanWeightImportPolicy.Reset();
            const long bytes = 256 * 1024;   // above the 64 KiB direct threshold

            Assert.False(VulkanWeightImportPolicy.TryDirectTransient(device, mem, bytes, out _));
            Assert.False(VulkanWeightImportPolicy.TryDirectTransientBatch(device, [(mem, bytes), (mem + (nint)bytes, bytes)], out _));
            Assert.Equal(0, VulkanWeightImportPolicy.DirectDeclinedCount);   // optimisation attempts: not counted

            Assert.False(VulkanWeightImportPolicy.TryDirectPersistent(device, mem, bytes, out _));
            Assert.Equal(1, VulkanWeightImportPolicy.DirectDeclinedCount);   // the final answer: counted once
            Assert.Equal(bytes, VulkanWeightImportPolicy.DirectDeclinedBytes);
        }
        finally
        {
            Environment.SetEnvironmentVariable("DOTLLM_VULKAN_DIRECT_STORAGE", saved);
            NativeMemory.AlignedFree((void*)mem);
        }
    }
}
