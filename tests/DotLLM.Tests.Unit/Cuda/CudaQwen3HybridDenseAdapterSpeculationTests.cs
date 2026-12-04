using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Engine;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Speculation under a LoRA adapter on the CUDA Qwen3.5 dense hybrid (#2143): the backend-neutral <see cref="AdapterSpeculationChecks"/> (validated on
/// the CPU in <see cref="Qwen3HybridDenseAdapterSpeculationTests"/>). MTP + adapter verify parity, greedy identity (streaming and not; the decode graph
/// runs under the adapter), the zero-scale + MTP acceptance identity (#2140 merge hazard), decoder rounds across rejections with a drop-the-adapter arm
/// that must diverge, and the verify / replay primitives a draft-model / prompt-lookup opt-in would rest on.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen3HybridDenseAdapterSpeculationTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-adapter-spec-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;
    private string _ptx = "";

    public CudaQwen3HybridDenseAdapterSpeculationTests(ITestOutputHelper output)
    {
        _out = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    private void RequireCuda()
    {
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        bool driver = NativeLibrary.TryLoad(lib, out nint h);
        if (driver) NativeLibrary.Free(h);
        Skip.IfNot(driver && CudaDevice.IsAvailable(), "No CUDA GPU available");
        foreach (var dir in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"),
                     Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) { _ptx = full; return; }
        }
        Skip.If(true, "PTX files not found");
    }

    private (IModel, Func<int, IKvCache>) Cuda(GgufFile gguf, ModelConfig config)
    {
        var m = CudaQwen3HybridDenseTransformerModel.LoadFromGguf(gguf, config, deviceId: 0, _ptx);
        return (m, size => m.CreateKvCache(size));
    }

    [SkippableFact]
    public void MtpCapturingForward_UnderAdapter_MatchesAdapterForward()
    {
        RequireCuda();
        AdapterSpeculationChecks.MtpCapturingForward_UnderAdapter_MatchesAdapterForward(_dir, Cuda, _out);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task GreedyUnderAdapter_MtpOn_EqualsMtpOff(bool streaming)
    {
        RequireCuda();
        await AdapterSpeculationChecks.GreedyUnderAdapter_MtpOn_EqualsMtpOff(_dir, Cuda, streaming, _out);
    }

    [SkippableFact]
    public void ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp()
    {
        RequireCuda();
        AdapterSpeculationChecks.ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp(_dir, Cuda, _out);
    }

    [SkippableFact]
    public void MtpDecoderRounds_UnderAdapter_MatchPlainAdapterGreedy()
    {
        RequireCuda();
        AdapterSpeculationChecks.MtpDecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(_dir, Cuda, _out);
    }

    [SkippableFact]
    public void VerifyAndReplayPrimitives_UnderAdapter()
    {
        RequireCuda();
        AdapterSpeculationChecks.VerifyAndReplayPrimitives_UnderAdapter(_dir, Cuda, _out);
    }

    // ── Draft-model / prompt-lookup under an adapter (#2143): the hosts claim SupportsSpeculativeVerifyWithAdapter on these checks. ──

    private SpecCase CudaCase(string name) => name switch
    {
        "cuda-dense-qwen3" => new SpecCase(name, (dir, tag) =>
        {
            var gguf = GgufFile.Open(AdapterSpeculationCases.DenseFixture(dir, tag));
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            var m = CudaTransformerModel.LoadFromGguf(gguf, config, deviceId: 0, _ptx);
            return new LoadedSpecModel(m, n => m.CreateKvCache(n), gguf);
        }, c => SyntheticLoraAdapters.Dense(c, "dense-style", seed: 11), 24),
        "cuda-qwen35-hybrid" => new SpecCase(name, (dir, tag) =>
        {
            var gguf = GgufFile.Open(AdapterSpeculationCases.HybridFixture(dir, tag));
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            var m = CudaQwen3HybridDenseTransformerModel.LoadFromGguf(gguf, config, deviceId: 0, _ptx);
            return new LoadedSpecModel(m, n => m.CreateKvCache(n), gguf);
        }, c => SyntheticLoraAdapters.Qwen35Hybrid(c, "hybrid-style", seed: 5), 30),
        _ => throw new ArgumentException(name),
    };

    public static IEnumerable<object[]> EngineCases()
    {
        foreach (string m in new[] { "cuda-dense-qwen3", "cuda-qwen35-hybrid" })
            foreach (bool lookup in new[] { false, true })
                foreach (bool streaming in new[] { false, true })
                    yield return [m, lookup, streaming];
    }

    public static IEnumerable<object[]> DecoderCases()
    {
        foreach (string m in new[] { "cuda-dense-qwen3", "cuda-qwen35-hybrid" })
            foreach (bool lookup in new[] { false, true })
                yield return [m, lookup];
    }

    [SkippableTheory]
    [MemberData(nameof(EngineCases))]
    public async Task DraftOrLookup_TextGenerator_UnderAdapter_EqualsPlain(string model, bool lookup, bool streaming)
    {
        RequireCuda();
        await AdapterSpeculationCases.TextGenerator_UnderAdapter_EqualsPlain(_dir, CudaCase(model), lookup, streaming, _out);
    }

    [SkippableTheory]
    [MemberData(nameof(DecoderCases))]
    public void DraftOrLookup_DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(string model, bool lookup)
    {
        RequireCuda();
        AdapterSpeculationCases.DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(_dir, CudaCase(model), lookup, _out);
    }
}