using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Tests.Unit.Models.Lora;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>#2359, Vulkan host: <see cref="VulkanTransformerModel"/> binds its KV cache to the adapter that wrote it (see <see cref="DenseKvBindingScenarios"/>).</summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanDenseKvBindingTests
{
    private static string? FindSpvDir()
    {
        foreach (var dir in new[] { Path.Combine(AppContext.BaseDirectory, "spv"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv") })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.spv").Length > 0) return full;
        }
        return null;
    }

    private static void With(Action<DenseKvBindingScenarios> body)
    {
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan loader/driver available.");
        string? spv = FindSpvDir();
        Skip.If(spv is null, "SPIR-V shader files not found.");
        using var fx = new DenseKvBindingFixture();
        using var device = VulkanDevice.Create();
        using var model = VulkanTransformerModel.BuildFromPrebuiltWeights(device, fx.Config, fx.Weights, spv!);
        body(new DenseKvBindingScenarios(model, () => model.CreateKvCache(DenseKvBindingFixture.MaxSeq), off => model.LoraOwnershipGuardDisabled = off, fx));
    }

    private static void WithPipeline(Action<DenseKvBindingScenarios> body)
    {
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan loader/driver available.");
        string? spv = FindSpvDir();
        Skip.If(spv is null, "SPIR-V shader files not found.");
        using var fx = new DenseKvBindingFixture();
        using var device = VulkanDevice.Create();
        using var pipe = VulkanPipelineTransformerModel.BuildFromPrebuiltWeights(device, device, fx.Config, fx.Weights, 1, spv!);
        body(new DenseKvBindingScenarios(pipe, () => pipe.CreateKvCache(DenseKvBindingFixture.MaxSeq), off => pipe.LoraOwnershipGuardDisabled = off, fx));
    }

    [SkippableFact] public void Pipeline_CrossAdapterContinuation_IsRefused() => WithPipeline(s => s.CrossAdapterContinuation_IsRefused());
    [SkippableFact] public void Pipeline_BaseAfterAdapter_IsRefused() => WithPipeline(s => s.BaseAfterAdapter_IsRefused());
    [SkippableFact] public void Pipeline_SameOwnerContinuation_Works() => WithPipeline(s => s.SameOwnerContinuation_Works());
    [SkippableFact] public void Pipeline_RestartAtPositionZero_Rebinds() => WithPipeline(s => s.RestartAtPositionZero_Rebinds());
    [SkippableFact] public void Pipeline_ZeroScaleAdapter_IsTheBaseModel() => WithPipeline(s => s.ZeroScaleAdapter_IsTheBaseModel());
    [SkippableFact] public void Pipeline_Batch_AdmitsWhole_AndSchedulerShapedBatchesPass() => WithPipeline(s => s.Batch_AdmitsWhole_AndSchedulerShapedBatchesPass());
    [SkippableFact] public void Pipeline_Mutant_GuardRemoved_LetsTheBlendThrough() => WithPipeline(s => s.GuardRemoved_LetsTheBlendThrough());

    [SkippableFact] public void CrossAdapterContinuation_IsRefused() => With(s => s.CrossAdapterContinuation_IsRefused());
    [SkippableFact] public void BaseAfterAdapter_IsRefused() => With(s => s.BaseAfterAdapter_IsRefused());
    [SkippableFact] public void AdapterAfterBase_IsRefused() => With(s => s.AdapterAfterBase_IsRefused());
    [SkippableFact] public void SameOwnerContinuation_Works() => With(s => s.SameOwnerContinuation_Works());
    [SkippableFact] public void RestartAtPositionZero_Rebinds() => With(s => s.RestartAtPositionZero_Rebinds());
    [SkippableFact] public void ZeroScaleAdapter_IsTheBaseModel() => With(s => s.ZeroScaleAdapter_IsTheBaseModel());
    [SkippableFact] public void Batch_AdmitsWhole_AndSchedulerShapedBatchesPass() => With(s => s.Batch_AdmitsWhole_AndSchedulerShapedBatchesPass());
    [SkippableFact] public void SeededCache_CarriesTheOwner() => With(s => s.SeededCache_CarriesTheOwner());
    [SkippableFact] public void Mutant_GuardRemoved_LetsTheBlendThrough() => With(s => s.GuardRemoved_LetsTheBlendThrough());
}
