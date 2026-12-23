using DotLLM.Cuda;
using DotLLM.Tests.Unit.Models;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// DFlash2 drafting for Muse Glimmer 1.5 on the dense CUDA host (#2430, epic #2404): the same synthetic Glimmer trunk and DFlash2 drafter as the CPU gates
/// (<see cref="MuseGlimmerDFlashKit"/>), greedy-identity against the same host's plain decode, with accepts and rejects exercised.
/// Run through ZLUDA on the Strix iGPU or on an NVIDIA card with <c>DOTLLM_GPU_TESTS=1</c>.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaMuseGlimmerDFlashTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-muse-dflash-cuda-{Guid.NewGuid():N}");

    public CudaMuseGlimmerDFlashTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }
    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ } }

    private static bool CudaPresent() { try { return CudaDevice.IsAvailable(); } catch { return false; } }

    private static MuseGlimmerDFlashKit.Host Open(string trunk)
    {
        var (model, gguf, _) = CudaModelLoader.LoadFromGguf(trunk);
        return new MuseGlimmerDFlashKit.Host(model, model.Config, model.CreateKvCache(160), gguf);
    }

    [SkippableFact]
    public void SharedGates_Cuda()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        MuseGlimmerDFlashKit.AssertGates(Open, _dir, _out);
    }

    [SkippableFact]
    public void PauseAndResume_Cuda()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        MuseGlimmerDFlashKit.AssertPauseResume(Open, _dir, _out);
    }

    [SkippableFact]
    public void OpenRoundsInject_Cuda()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        MuseGlimmerDFlashKit.AssertOpenRoundsInject(Open, _dir, _out);
    }
}
