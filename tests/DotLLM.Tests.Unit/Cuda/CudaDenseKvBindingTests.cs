using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Cuda;
using DotLLM.Tests.Unit.Models.Lora;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>#2359, CUDA host: <see cref="CudaTransformerModel"/> binds its KV cache to the adapter that wrote it (see <see cref="DenseKvBindingScenarios"/>).</summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaDenseKvBindingTests
{
    private static string? FindPtxDir()
    {
        foreach (var dir in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    private static bool CudaPresent()
    {
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return Probe();
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool Probe() => CudaDevice.IsAvailable();

    private static void With(Action<DenseKvBindingScenarios> body)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "PTX files not found");
        using var fx = new DenseKvBindingFixture();
        using var model = CudaTransformerModel.BuildFromPrebuiltWeights(fx.Weights, fx.Config, deviceId: 0, ptxDir: ptx!);
        body(new DenseKvBindingScenarios(model, () => model.CreateKvCache(DenseKvBindingFixture.MaxSeq), off => model.LoraOwnershipGuardDisabled = off, fx));
    }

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
