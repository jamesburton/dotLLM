using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Lora.IqLoraFixture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2143: the CUDA uncached high-precision (IQ-quant) forward applies a runtime LoRA. Tiny dense IQ4_NL llama GGUF (<see cref="Fx"/>), no KV cache (the
/// route the high-precision forward serves), an adapter on all seven sites of every layer. The CPU <see cref="TransformerModel"/> on the F32 twin of the GGUF (the same weights dequantized: F32 throughout, like the high-precision forward) with the same adapter is the
/// oracle, within <see cref="Fx.ParityTolerance"/> (provisional: the CUDA factors are F16). A counter proves the high-precision path ran and applied the delta
/// at every site; the mutants (skip o_proj, skip down_proj, scale dropped, applied twice) must each break the parity (the CPU suite's
/// <c>IqLoraFixtureTests</c> shows the fixture can tell them apart); a weight-0 <see cref="ScaledLoraAdapter"/> is bit-identical to the base forward; adapter
/// A then B restages (one staged copy, B's bytes), and a released adapter's copy is freed at the next forward.
/// <b>Build-verified only on the dev host (no NVIDIA GPU): the CUDA test list in the PR is for the RTX 3060 box.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaHighPrecisionIqLoraTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-cuda-iq-lora-" + Guid.NewGuid().ToString("N")[..12]);
    private readonly bool _hpBefore = CudaTransformerModel.EnableHighPrecisionIQuants;

    public CudaHighPrecisionIqLoraTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        CudaTransformerModel.EnableHighPrecisionIQuants = _hpBefore;
        try { Directory.Delete(_dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static bool Cuda() => OperatingSystem.IsWindows()
        ? NativeLibrary.TryLoad("nvcuda.dll", out nint h) && Free(h) && DeviceOk()
        : NativeLibrary.TryLoad("libcuda.so.1", out nint h2) && Free(h2) && DeviceOk();
    private static bool Free(nint h) { NativeLibrary.Free(h); return true; }
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool DeviceOk() => CudaDevice.IsAvailable();

    private static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    /// <summary>The CPU reference's LAST row: the CUDA forward returns the last token's logits only (the CPU model returns every row).</summary>
    private static float[] CpuLast(TransformerModel m, ILoraAdapter? adapter)
    {
        float[] all = Fx.Cpu(m, adapter);
        return all[^m.Config.VocabSize..];
    }

    private static float[] Gpu(CudaTransformerModel m, ILoraAdapter? adapter)
    {
        using ITensor t = adapter is null ? m.Forward(Fx.Tokens, Fx.Positions, 0, null) : m.Forward(Fx.Tokens, Fx.Positions, 0, null, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, checked((int)t.Shape.ElementCount)).ToArray();
    }

    [SkippableFact]
    public void HighPrecisionForward_AppliesTheAdapter_AtEverySite_MatchingTheCpuModel_AndEveryMutantBreaksIt()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU available");
        string? ptx = Ptx();
        Skip.If(ptx is null, "PTX files not found");

        var (gguf, config) = Fx.Open(Fx.Write(Path.Combine(_dir, "iq.gguf")));
        using var _g = gguf;
        var (twin, twinConfig) = Fx.Open(Fx.WriteF32Twin(Path.Combine(_dir, "iq-f32.gguf")));   // the oracle: the same weights dequantized, F32 throughout
        using var _t = twin;
        using var cpu = TransformerModel.LoadFromGguf(twin, twinConfig, ThreadingConfig.SingleThreaded);
        CudaTransformerModel.EnableHighPrecisionIQuants = true;   // the env-gated IQ-quant route (DOTLLM_ENABLE_HIGH_PRECISION_IQUANTS=1)
        using var gpu = CudaTransformerModel.LoadFromGguf(gguf, config, 0, ptx);

        using var a = Fx.Adapter(seed: 7, name: "a");
        float[] cpuBase = CpuLast(cpu, null), cpuA = CpuLast(cpu, a);
        float[] gpuBase = Gpu(gpu, null);
        long forwardsBefore = gpu.HighPrecisionForwards, launchesBefore = gpu.HighPrecisionLoraLaunches;
        float[] gpuA = Gpu(gpu, a);

        // The IQ-quant high-precision path ran, and applied the delta at all seven sites of every layer (once each).
        Assert.Equal(forwardsBefore + 1, gpu.HighPrecisionForwards);
        Assert.Equal(launchesBefore + config.NumLayers * Fx.Sites.Length, gpu.HighPrecisionLoraLaunches);

        float baseDiff = Fx.MaxDiff(cpuBase, gpuBase), parity = Fx.MaxDiff(cpuA, gpuA), effect = Fx.MaxDiff(cpuA, cpuBase);
        _out.WriteLine($"base |cpu-gpu| {baseDiff:E3}, adapter |cpu-gpu| {parity:E3}, adapter effect {effect:E3}, tolerance {Fx.ParityTolerance:E1}");
        Assert.True(baseDiff <= Fx.ParityTolerance, $"the base IQ-quant forward differs from the CPU model by {baseDiff}");
        Assert.True(parity <= Fx.ParityTolerance, $"with the adapter the CUDA forward differs from the CPU model by {parity}");
        Assert.True(effect > 20 * Fx.ParityTolerance, $"the adapter must move the logits visibly: {effect}");

        foreach (var mutant in new[] { CudaTransformerModel.HighPrecisionLoraMutant.SkipOProj, CudaTransformerModel.HighPrecisionLoraMutant.SkipDownProj,
                     CudaTransformerModel.HighPrecisionLoraMutant.DropScale, CudaTransformerModel.HighPrecisionLoraMutant.ApplyTwice })
        {
            gpu.HpLoraMutant = mutant;
            try
            {
                float d = Fx.MaxDiff(cpuA, Gpu(gpu, a));
                _out.WriteLine($"mutant {mutant}: |cpu-gpu| {d:E3}");
                Assert.True(d > Fx.ParityTolerance, $"mutant {mutant} survived: {d} <= {Fx.ParityTolerance}");
            }
            finally { gpu.HpLoraMutant = CudaTransformerModel.HighPrecisionLoraMutant.None; }
        }

        // Weight 0: the delta is skipped, so the output is the base forward's, bit for bit.
        float[] zero = Gpu(gpu, new ScaledLoraAdapter(a, 0f));
        Assert.True(gpuBase.AsSpan().SequenceEqual(zero), "a weight-0 adapter must be bit-identical to the base forward");
    }

    [SkippableFact]
    public void AdapterAThenB_Restages_OneCopy_AndAReleasedAdapterIsFreedAtTheNextForward()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU available");
        string? ptx = Ptx();
        Skip.If(ptx is null, "PTX files not found");

        var (gguf, config) = Fx.Open(Fx.Write(Path.Combine(_dir, "iq.gguf")));
        using var _g = gguf;
        var (twin, twinConfig) = Fx.Open(Fx.WriteF32Twin(Path.Combine(_dir, "iq-f32.gguf")));   // the oracle: the same weights dequantized, F32 throughout
        using var _t = twin;
        using var cpu = TransformerModel.LoadFromGguf(twin, twinConfig, ThreadingConfig.SingleThreaded);
        CudaTransformerModel.EnableHighPrecisionIQuants = true;
        using var gpu = CudaTransformerModel.LoadFromGguf(gguf, config, 0, ptx);
        using var a = Fx.Adapter(seed: 7, name: "a");
        using var b = Fx.Adapter(seed: 11, name: "b");
        long f16Bytes = config.NumLayers * Fx.Sites.Sum(s => { var (i, o) = Fx.Dims(s); return (long)(o + i) * Fx.Rank * sizeof(ushort); });

        Gpu(gpu, a);
        Assert.Same(a, gpu.StagedLoraForTest.Source);
        Assert.Equal(f16Bytes, gpu.StagedLoraForTest.DeviceBytes);       // one F16 copy (the cached and the high-precision forwards share it)

        float[] gpuB = Gpu(gpu, b);
        Assert.Same(b, gpu.StagedLoraForTest.Source);                    // B replaced A: still one copy
        Assert.Equal(f16Bytes, gpu.StagedLoraForTest.DeviceBytes);
        float parityB = Fx.MaxDiff(CpuLast(cpu, b), gpuB);
        Assert.True(parityB <= Fx.ParityTolerance, $"after the restage the CUDA forward with B differs from the CPU model by {parityB}");

        LoraAdapterLifetime.NotifyReleased(b);                           // what the registry does when B's last lease goes
        Gpu(gpu, null);                                                  // the next forward (a base one) frees B's copy on the model's thread
        Assert.Null(gpu.StagedLoraForTest.Source);
        Assert.Equal(0, gpu.StagedLoraForTest.DeviceBytes);
    }
}
