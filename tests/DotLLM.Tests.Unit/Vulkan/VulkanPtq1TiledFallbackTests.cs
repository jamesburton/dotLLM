using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2109 review: when the tiled PTQ1_0 pipeline cannot be created, <c>HasTiledPipeline</c> must stop claiming the tiled arm. The slicing, layer-per-submission,
/// LM-head row cap and submit-budget prior all key on it; a stale true left an untiled run on the tiled schedule (1.5 s submissions again).
/// Skips on a device without the tiled arm (needs cooperative matrix and wave64).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanPtq1TiledFallbackTests
{
    [SkippableFact]
    public void FailedTiledPipelineCreation_ClearsHasTiledPipeline_AndTheSlicingPolicyFollows()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var kernel = MatMulPTQ1_0GemmF32Kernel.Create(device, spvDir);
        Skip.IfNot(kernel.HasTiledPipeline, "the tiled PTQ1_0 arm is not supported here (needs cooperative matrix, wave64, not DOTLLM_VK_PTQ1_GEMM_LEGACY=1)");

        // Before the failure the device is tiled: a 1024-row problem is not sliced.
        Assert.Equal(0, Ptq1PrefillPolicy.GemmSliceRows(256, kernel.HasTiledPipeline, 1024, MatMulPTQ1_0GemmF32Kernel.TiledMinTokens));

        var saved = MatMulPTQ1_0GemmF32Kernel.TiledModuleLoaderForTest;
        try
        {
            MatMulPTQ1_0GemmF32Kernel.TiledModuleLoaderForTest = (_, _) => throw new InvalidOperationException("injected tiled pipeline failure");
            Assert.False(kernel.EnsureTiled());
            Assert.False(kernel.HasTiledPipeline);   // the stale-true mutant leaves this true
            Assert.Equal(256, Ptq1PrefillPolicy.GemmSliceRows(256, kernel.HasTiledPipeline, 1024, MatMulPTQ1_0GemmF32Kernel.TiledMinTokens));
            Assert.True(Ptq1PrefillPolicy.LayerPerSubmission(true, 256, kernel.HasTiledPipeline, 1024, MatMulPTQ1_0GemmF32Kernel.TiledMinTokens));
            Assert.False(kernel.EnsureTiled());      // stays failed, no retry
        }
        finally { MatMulPTQ1_0GemmF32Kernel.TiledModuleLoaderForTest = saved; }
    }
}
