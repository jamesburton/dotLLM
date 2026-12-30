using System.Runtime.InteropServices;
using System.Security.Cryptography;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// No regression without a DoRA adapter (#2516): the logits of the CPU Inkling 2 model with NO adapter and with a PLAIN LoRA adapter are byte-identical to the logits of the build before layer-site DoRA
/// landed (origin/dev 5525258ba, same synthetic fixture, same prompt). The hashes in <see cref="Baseline"/> were recorded by running this probe on that commit; a comparison run only needs the constants.
/// <c>DOTLLM_HASH_PROBE_OUT</c> appends the current hashes to a file (how the baseline was recorded).
/// </summary>
public sealed class Inkling2NoRegressionProbeTests : IDisposable
{
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];

    public Inkling2NoRegressionProbeTests(ITestOutputHelper output) => _output = output;
    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    internal static class Baseline
    {
        public const string CpuNoAdapter = "FBAAF87D186172EDF45993638D10068181545726F8E213706D53B5C2CDD54E42";
        public const string CpuPlainLora = "4172C2F07D347BBD22A6DA334AF86E7CE3637FDD5C142438CBC88CEBFBFC6327";
    }

    [SkippableFact]
    public unsafe void CpuNoAdapterAndPlainLora_LogitsAreByteIdentical_ToTheBaseline()
    {
        // The CPU kernels pick their SIMD path by ISA, so float bit patterns differ between machines: the hashes were recorded on the Strix dev box (Zen 5) and only hold there. CI (a different CPU) skips.
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NOREGRESSION_HASHES") == "1" || Environment.GetEnvironmentVariable("DOTLLM_HASH_PROBE_OUT") is { Length: > 0 }, "machine-specific hashes: set DOTLLM_NOREGRESSION_HASHES=1 on the recording box");
        var fx = new Inkling2LoraFixture(); _owned.Add(fx);
        var file = GgufFile.Open(fx.WriteGguf(q8: false)); _owned.Add(file);
        var model = Inkling2TransformerModel.LoadFromGguf(file, GgufModelConfigExtractor.Extract(file.Metadata), ThreadingConfig.SingleThreaded,
            new Inkling2Options(LoopController: QuantizationType.F32, ConvState: Inkling2ConvStateStorage.F32)); _owned.Add(model);
        using var plain = Inkling2LoraFixture.BuildAdapter("plain", Inkling2LoraFixture.AllSites(), 5, 7f);
        float[] Run(ILoraAdapter? a)
        {
            using var st = model.CreateState();
            using var r = model.ForwardWithState(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, st, false, a);
            return new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray();
        }
        static string H(float[] x) => Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(x.AsSpan())));
        string noAdapter = H(Run(null)), withPlain = H(Run(plain));
        string line = $"cpu no-adapter {noAdapter}\ncpu plain-lora {withPlain}\n";
        _output.WriteLine(line);
        if (Environment.GetEnvironmentVariable("DOTLLM_HASH_PROBE_OUT") is { Length: > 0 } path) File.AppendAllText(path, line);
        if (Baseline.CpuNoAdapter.Length > 0) { Assert.Equal(Baseline.CpuNoAdapter, noAdapter); Assert.Equal(Baseline.CpuPlainLora, withPlain); }
    }
}
