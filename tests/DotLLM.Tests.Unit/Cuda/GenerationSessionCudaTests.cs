using System.Runtime.InteropServices;
using DotLLM.Cuda;
using DotLLM.Tests.Unit.Engine;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #1919 T5: the <see cref="GenerationSessionBackendSuite"/> on the CUDA backend for all three families. Written here, run only on a
/// CUDA box (the T5500 / framework, with the owner's go): the Strix Halo dev box has no NVIDIA GPU, so every test skips.
/// The Qwen3MoeHybrid rollback tests are the ones that need <c>CudaQwen3MoeHybridTransformerModel.RestoreRecurrentState</c>.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class GenerationSessionCudaTests : GenerationSessionBackendSuite
{
    internal override GenerationSessionFixture Open(string family, int? headDim = null)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        return GenerationSessionFixture.Create(family, headDim, SessionBackend.Cuda);
    }


    /// <summary>
    /// Dense CUDA declares speculation off (#2085: its verify rows differ from one-token decode). An explicit session lookup is refused with that reason
    /// Skipped when <c>DOTLLM_CUDA_SPECULATION=1</c> opted in (then the shared oracle test exercises the multi-row path).
    /// </summary>
    [SkippableFact]
    public void DenseCuda_ExplicitPromptLookup_IsRefusedByDefault()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_CUDA_SPECULATION") == "1", "speculation was opted in");
        using var fx = Open(GenerationSessionFixture.Llama);
        var ex = Assert.Throws<NotSupportedException>(() => fx.NewGenerator().CreateSession(
            GenerationSessionFixture.Greedy(), GenerationSessionFixture.Tag(), promptLookup: DotLLM.Engine.PromptLookupOptions.Create(4, 3)));
        Assert.Contains("#2085", ex.Message);
    }

    private static bool IsCudaDriverPresent()
    {
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return CudaDevice.IsAvailable();
    }
}
