using System.Runtime.CompilerServices;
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
    private readonly bool _speculationOptIn = CudaTransformerModel.SpeculationOptIn;

    public CudaQwen3HybridDenseAdapterSpeculationTests(ITestOutputHelper output)
    {
        _out = output;
        // #2085: dense CUDA refuses speculation by default; these cases test the speculative path itself. The CUDA collection runs serially.
        CudaTransformerModel.SpeculationOptIn = true;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        CudaTransformerModel.SpeculationOptIn = _speculationOptIn;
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

    // Isolation arms for the draft-model cases (#2143 runner failures at d1e559d6): "+cpudraft" drafts with the CPU model of the same fixture (one model
    // on the device), "+nograph" keeps both CUDA models on the eager path (dense UseGraphCapture off; hybrid DecodeGraphOverride = false for the test).
    private SpecCase CudaCase(string name)
    {
        string baseName = name.Split('+')[0];
        bool cpuDraft = name.Contains("+cpudraft", StringComparison.Ordinal);
        bool noGraph = name.Contains("+nograph", StringComparison.Ordinal);
        SpecCase c = baseName switch
        {
            "cuda-dense-qwen3" => new SpecCase(name, (dir, tag) =>
            {
                var gguf = GgufFile.Open(AdapterSpeculationCases.DenseFixture(dir, tag));
                var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
                var m = CudaTransformerModel.LoadFromGguf(gguf, config, deviceId: 0, _ptx);
                if (noGraph) m.UseGraphCapture = false;
                return new LoadedSpecModel(m, n => m.CreateKvCache(n), gguf);
            }, c => SyntheticLoraAdapters.Dense(c, "dense-style", seed: 11), 24)
            {
                Probe = m => m is CudaTransformerModel d ? $"cuda-dense#{RuntimeHelpers.GetHashCode(d) % 1000} graphCapture={d.UseGraphCapture} eagerDecodes={d.EagerDecodeCount}" : m.GetType().Name,
                CpuReference = AdapterSpeculationCases.CpuDense,
            },
            "cuda-qwen35-hybrid" => new SpecCase(name, (dir, tag) =>
            {
                var gguf = GgufFile.Open(AdapterSpeculationCases.HybridFixture(dir, tag));
                var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
                var m = CudaQwen3HybridDenseTransformerModel.LoadFromGguf(gguf, config, deviceId: 0, _ptx);
                return new LoadedSpecModel(m, n => m.CreateKvCache(n), gguf);
            }, c => SyntheticLoraAdapters.Qwen35Hybrid(c, "hybrid-style", seed: 5), 30)
            {
                Probe = m => m is CudaQwen3HybridDenseTransformerModel h
                    ? $"cuda-hybrid#{RuntimeHelpers.GetHashCode(h) % 1000} graph(launches,aheadHits,inst,eagerFallbacks)={h.DecodeGraphCounts} allocEpoch={CudaQwen3HybridDenseTransformerModel.DeviceAllocEpoch}"
                    : m.GetType().Name,
                CpuReference = AdapterSpeculationCases.CpuHybrid,
            },
            _ => throw new ArgumentException(name),
        };
        if (cpuDraft) c = c with { LoadDraft = baseName == "cuda-dense-qwen3" ? AdapterSpeculationCases.CpuDense.Load : AdapterSpeculationCases.CpuHybrid.Load };
        return c;
    }

    // "+nograph" on the hybrid flips a process-wide switch: set for the duration of one test (the class runs in the CUDA collection, serially).
    private static T WithGraphs<T>(string name, Func<T> run)
    {
        if (!name.Contains("+nograph", StringComparison.Ordinal)) return run();
        var before = CudaQwen3HybridDenseTransformerModel.DecodeGraphOverride;
        CudaQwen3HybridDenseTransformerModel.DecodeGraphOverride = false;
        try { return run(); }
        finally { CudaQwen3HybridDenseTransformerModel.DecodeGraphOverride = before; }
    }

    private static readonly string[] Models = ["cuda-dense-qwen3", "cuda-qwen35-hybrid"];
    private static readonly string[] DraftIsolationArms = ["+cpudraft", "+nograph"];

    public static IEnumerable<object[]> EngineCases()
    {
        foreach (string m in Models)
            foreach (bool lookup in new[] { false, true })
                foreach (bool streaming in new[] { false, true })
                    yield return [m, lookup, streaming];
    }

    public static IEnumerable<object[]> DecoderCases()
    {
        foreach (string m in Models)
            foreach (bool lookup in new[] { false, true })
                yield return [m, lookup];
    }

    /// <summary>Diagnostic arms of the draft-model cases only (lookup has no second model): the same checks with the drafter on the CPU, or with graphs off.</summary>
    public static IEnumerable<object[]> DraftIsolationEngineCases()
    {
        foreach (string m in Models)
            foreach (string arm in DraftIsolationArms)
                foreach (bool streaming in new[] { false, true })
                    yield return [m + arm, streaming];
    }

    public static IEnumerable<object[]> DraftIsolationDecoderCases()
    {
        foreach (string m in Models)
            foreach (string arm in DraftIsolationArms)
                yield return [m + arm];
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

    [SkippableTheory]
    [MemberData(nameof(DraftIsolationEngineCases))]
    public async Task DraftIsolation_TextGenerator_UnderAdapter_EqualsPlain(string model, bool streaming)
    {
        RequireCuda();
        await WithGraphs(model, () => AdapterSpeculationCases.TextGenerator_UnderAdapter_EqualsPlain(_dir, CudaCase(model), lookup: false, streaming, _out));
    }

    [SkippableTheory]
    [MemberData(nameof(DraftIsolationDecoderCases))]
    public void DraftIsolation_DecoderRounds_UnderAdapter_MatchPlain(string model)
    {
        RequireCuda();
        WithGraphs(model, () =>
        {
            AdapterSpeculationCases.DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(_dir, CudaCase(model), lookup: false, _out);
            return 0;
        });
    }

    private static readonly Qwen4ExpMtpAdapterChecks.FastHooks Hooks = new(
        (m, arm) => arm == FastArm.Snapshots ? ((CudaQwen3HybridDenseTransformerModel)m).AdapterSnapshotForwards : 0,
        (m, arm) => { if (arm == FastArm.Snapshots) ((CudaQwen3HybridDenseTransformerModel)m).DropAdapterInSnapshotForward = true; });

    /// <summary>#2291 fast: under an adapter a rejection restores a recorded row on the CUDA hybrid, as without one.</summary>
    [SkippableTheory]
    [InlineData(2)]
    [InlineData(3)]
    public void RowSnapshotVerify_UnderAdapter_IsTaken_AndMatchesReplay(int k)
    {
        RequireCuda();
        AdapterSpeculationChecks.FastPath_UnderAdapter_IsTaken_AndMatchesReplay(_dir, Cuda, k, FastArm.Snapshots, Hooks, _out, wide: true);
    }
}
