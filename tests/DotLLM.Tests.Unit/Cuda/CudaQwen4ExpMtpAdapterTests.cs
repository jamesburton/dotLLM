using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Engine;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// qwen4exp MTP self-speculation under a LoRA adapter on the CUDA host (#2291 phase 2): the checks of the CPU and Vulkan hosts
/// (<see cref="Qwen4ExpMtpAdapterChecks"/>), within this backend. The host used to refuse an MTP state with an adapter by name. Iterated on ZLUDA, confirmed on an RTX 3060.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpMtpAdapterTests : IDisposable
{
    private static readonly Q4eGeometry Geo = Qwen4ExpRandomGguf.Tiny with { Layers = 8 };
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-cuda-q4e-mtp-adapter-").FullName;
    private readonly ITestOutputHelper _out;
    private string _ptx = "";

    public CudaQwen4ExpMtpAdapterTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    private void Require() => Q4eCudaEnv.SkipUnlessReady(out _ptx);

    private LoadedQ4eMtp Load(string dir, string tag)
    {
        string path = Path.Combine(dir, tag + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(Geo, Q4eQuant.F32));
        string head = Path.Combine(dir, tag + "-mtp.gguf");
        File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(Geo, Q4eQuant.F32));
        var m = Q4eCudaRig.LoadCuda(path, _ptx, CudaQwen4ExpPrecision.Compact, out var gguf);
        m.AttachMtpHead(head);
        return new LoadedQ4eMtp(m, n => m.CreateKvCache(n), gguf);
    }

    [SkippableFact]
    public void ClaimsMtpWithAdapter()
    {
        Require();
        using var m = Load(_dir, "claim");
        Assert.True(m.Model.SupportsMtp);
        Assert.True(m.Model.SupportsMtpWithAdapter);
    }

    [SkippableFact]
    public void CapturingForward_UnderAdapter_MatchesAdapterForward()
    {
        Require();
        Qwen4ExpMtpAdapterChecks.CapturingForward_UnderAdapter_MatchesAdapterForward(_dir, Load, _out);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task GreedyUnderAdapter_MtpOn_EqualsMtpOff(bool streaming)
    {
        Require();
        await Qwen4ExpMtpAdapterChecks.GreedyUnderAdapter_MtpOn_EqualsMtpOff(_dir, Load, streaming, _out);
    }

    [SkippableFact]
    public void ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp()
    {
        Require();
        Qwen4ExpMtpAdapterChecks.ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp(_dir, Load, _out);
    }

    [SkippableTheory]
    [InlineData(2)]
    [InlineData(4)]
    public void DecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(int k)
    {
        Require();
        Qwen4ExpMtpAdapterChecks.DecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(_dir, Load, k, _out);
    }
}
