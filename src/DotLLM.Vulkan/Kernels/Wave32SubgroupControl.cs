using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan.Kernels;

/// <summary>
/// Centralises the targeted wave32 decision for the decode MMVQ pipelines
/// (issue #54 / #330). On AMD RDNA3.5 (gfx1151) the Vulkan driver defaults
/// compute to wave64; llama.cpp forces wave32 PER-KERNEL for K-quant decode
/// via <c>VkPipelineShaderStageRequiredSubgroupSizeCreateInfo</c> on just those
/// pipelines — never globally. This helper returns the required subgroup size
/// to chain into the MMVQ pipeline create info, or <c>0</c> (driver default /
/// unset) when the device does not support pinning a compute subgroup size or
/// when the env opt-out is set.
/// </summary>
/// <remarks>
/// Applied ONLY to <see cref="MatMulQ4KMmvqKernel"/> and
/// <see cref="MatMulQ8_0MmvqKernel"/>. Numerically a no-op only where the unpinned
/// width is at least the workgroup width (see <see cref="UnpinnedSubgroupCoversWorkgroup(VulkanDevice)"/>).
/// </remarks>
internal static class Wave32SubgroupControl
{
    /// <summary>The wave width pinned on the decode MMVQ pipelines.</summary>
    internal const uint Wave32 = 32;

    /// <summary>
    /// Env-var opt-out for the targeted wave32 MMVQ pin (issue #54). Set
    /// <c>DOTLLM_VULKAN_DISABLE_WAVE32=1</c> to force the default (unset)
    /// subgroup-size path on the decode MMVQ pipelines — e.g. to A/B benchmark
    /// wave32 vs the driver default, or to work around a driver bug. Ignored on variable-width devices (Intel, subgroup 8..32), where unpinned is not a defined width and the single-subgroup shaders would be wrong (#2468). Mirrors the
    /// <c>DOTLLM_VULKAN_DISABLE_MMVQ</c> convention. When unset, wave32 is pinned
    /// whenever the device advertises required-subgroup-size support for the
    /// compute stage.
    /// </summary>
    internal const string DisableWave32EnvVar = "DOTLLM_VULKAN_DISABLE_WAVE32";

    internal static bool IsWave32Disabled() =>
        System.Environment.GetEnvironmentVariable(DisableWave32EnvVar) == "1";

    /// <summary>
    /// True when a pipeline created WITHOUT a required subgroup size still gets a subgroup at least as wide as every 32-lane workgroup on
    /// <paramref name="device"/>, so the "one subgroup is the whole workgroup" MMVQ shaders (<c>subgroupAdd</c> + <c>subgroupElect</c>, no shared-memory
    /// combine) stay correct unpinned. True on NVIDIA (fixed 32), AMD (32 or 64) and any part whose subgroup-size range starts at 32 or more. False on
    /// Intel (range 8..32, the driver picks 8/16/32 per pipeline from register pressure) and on a device that reports no size control and a narrow width.
    /// </summary>
    internal static bool UnpinnedSubgroupCoversWorkgroup(VulkanDevice device)
        => UnpinnedSubgroupCoversWorkgroup(device.HasSubgroupSizeControl, device.MinSubgroupSize, device.SubgroupSize);

    /// <summary>Pure policy behind <see cref="UnpinnedSubgroupCoversWorkgroup(VulkanDevice)"/>.</summary>
    internal static bool UnpinnedSubgroupCoversWorkgroup(bool hasSubgroupSizeControl, uint minSubgroupSize, uint defaultSubgroupSize)
        => defaultSubgroupSize >= Wave32 && (!hasSubgroupSizeControl || minSubgroupSize >= Wave32);

    /// <summary>
    /// Pure policy behind <see cref="RequiredSubgroupSizeFor"/>: 32 = pin, 0 = leave unpinned, <c>null</c> = REFUSE (the single-subgroup shaders
    /// cannot run correctly here). The <c>DOTLLM_VULKAN_DISABLE_WAVE32</c> opt-out only takes effect where an unpinned subgroup still covers the
    /// 32-lane workgroup; on a variable-width part (Intel Arc, 8..32) an unpinned pipeline can compile at SIMD8/16, each narrow subgroup of such a
    /// shader then writes a partial sum into <c>y[m]</c> and the output is garbage (#2468), so the 32 pin is kept. A variable-width device that
    /// cannot pin 32 at all has no correct way to run them: refuse.
    /// </summary>
    internal static uint? ResolvePin(bool optOut, bool canPin32, bool unpinnedCoversWorkgroup)
    {
        if (optOut && unpinnedCoversWorkgroup)
            return 0;
        if (canPin32)
            return Wave32;
        return unpinnedCoversWorkgroup ? 0u : null;
    }

    private static int _overrideLogged;

    /// <summary>
    /// Returns <see cref="Wave32"/> (32) when the decode MMVQ pipelines should be
    /// pinned to wave32 on <paramref name="device"/>, else <c>0</c> (leave the
    /// driver's per-pipeline default in place). Pins when the device supports a
    /// required compute subgroup size of 32 and either the env opt-out is not set
    /// or the device is variable-width (see <see cref="ResolvePin"/>).
    /// </summary>
    internal static uint RequiredSubgroupSizeFor(VulkanDevice device)
    {
        bool optOut = IsWave32Disabled();
        bool canPin = device.SupportsRequiredSubgroupSize(Wave32, VkShaderStageFlags.Compute);
        bool covers = UnpinnedSubgroupCoversWorkgroup(device);
        uint? resolved = ResolvePin(optOut, canPin, covers);
        if (resolved is not { } pin)
        {
            string msg = $"[vulkan] this device's subgroup width varies (min {device.MinSubgroupSize}, default {device.SubgroupSize}) and it cannot pin a 32-wide subgroup; the single-subgroup GEMV shaders would give wrong results, so they are refused (#2468).";
            if (System.Threading.Interlocked.Exchange(ref _refusalLogged, 1) == 0)
                System.Console.Error.WriteLine(msg);
            throw new System.NotSupportedException(msg);
        }
        if (optOut && pin != 0 && System.Threading.Interlocked.Exchange(ref _overrideLogged, 1) == 0)
            System.Console.Error.WriteLine($"[vulkan] {DisableWave32EnvVar}=1 ignored: this device's subgroup width varies (min {device.MinSubgroupSize}, default {device.SubgroupSize}) and the single-subgroup GEMV shaders need a 32-wide subgroup; keeping the wave32 pin (#2468).");
        return pin;
    }

    private static int _refusalLogged;
}
