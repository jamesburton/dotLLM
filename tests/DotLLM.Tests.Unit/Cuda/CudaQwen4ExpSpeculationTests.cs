using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Engine;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;
using Fx35 = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Planned (suffix / forced), prompt-lookup and draft-model speculation on the CUDA qwen4exp host, with and without a LoRA adapter, plus prompt lookup on the qwen35moe
/// host that shares the class and its <c>SupportsSpeculativeVerifyWithAdapter</c> claim (#2290). Greedy identity against plain decode on the same host and adapter; one mutant per
/// restored component (GDN state, conv, indexer tail, indexer count, n-gram state, the whole restore) and the adapter-only-on-single-row mutant must each be detected.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpSpeculationTests : IDisposable
{
    private static readonly Lazy<Qwen4ExpReferenceFixture> Fx = new(() => Qwen4ExpReferenceFixture.Load("tiny_model.json"));
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-q4e-spec-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;
    private string _ptx = "";

    public CudaQwen4ExpSpeculationTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ } }

    private void Require() => Q4eCudaEnv.SkipUnlessReady(out _ptx);

    private SpecCase Case() => new("cuda-qwen4exp", (dir, tag) =>
    {
        string path = Path.Combine(dir, tag + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpTinyGguf.Build(Fx.Value));
        var m = Q4eCudaRig.LoadCuda(path, _ptx, CudaQwen4ExpPrecision.Compact, out var gguf);
        return new LoadedSpecModel(m, n => m.CreateKvCache(n), gguf);
    }, c => SyntheticLoraAdapters.Qwen4Exp(c, "q4e-style", seed: 7), 24, LoadDraft: AdapterSpeculationCases.CpuQwen4Exp.LoadDraft)
    { CpuReference = AdapterSpeculationCases.CpuQwen4Exp };

    private SpecCase Case35() => new("cuda-qwen35moe", (dir, tag) =>
    {
        var fx = Fx35.Build(5);
        var m = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config with { MaxSequenceLength = 64 }, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr,
            QuantizationType.F32, fx.OutputWeightPtr, QuantizationType.F32, Fx35.VocabSize, Fx35.Hidden, deviceId: 0, ptxDir: _ptx);
        return new LoadedSpecModel(m, n => new DotLLM.Engine.KvCache.SimpleKvCache(m.AttentionLayerCount, Fx35.NumKvHeads, Fx35.HeadDim, n), fx);
    }, _ => SyntheticLoraAdapters.Qwen35Moe("moe-style"), 24);

    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public async Task Suffix_EqualsPlain(bool streaming, bool withAdapter)
    {
        Require();
        await HybridDraftChecks.Suffix_EqualsPlain(_dir, Case(), streaming, withAdapter, _out, requireAcceptedUnderAdapter: false);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Forced_EqualsPlain(bool withAdapter)
    {
        Require();
        await HybridDraftChecks.Forced_EqualsPlain(_dir, Case(), withAdapter, _out);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ForcedOnly_KeepsPromptLookup(bool withAdapter)
    {
        Require();
        await HybridDraftChecks.ForcedOnly_KeepsPromptLookup(_dir, Case(), withAdapter, _out);
    }

    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public async Task DraftOrLookup_TextGenerator_UnderAdapter_EqualsPlain(bool lookup, bool streaming)
    {
        Require();
        await AdapterSpeculationCases.TextGenerator_UnderAdapter_EqualsPlain(_dir, Case(), lookup, streaming, _out);
    }

    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void DraftOrLookup_DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(bool lookup)
    {
        Require();
        AdapterSpeculationCases.DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(_dir, Case(), lookup, _out);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Qwen35Moe_Lookup_TextGenerator_UnderAdapter_EqualsPlain(bool streaming)
    {
        Require();
        await AdapterSpeculationCases.TextGenerator_UnderAdapter_EqualsPlain(_dir, Case35(), lookup: true, streaming, _out);
    }

    [SkippableFact]
    public void Qwen35Moe_Lookup_DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges()
    {
        Require();
        AdapterSpeculationCases.DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(_dir, Case35(), lookup: true, _out);
    }

    [SkippableFact]
    public void Qwen35Moe_SkippingTheRestore_IsDetected()
    {
        Require();
        string? kill = AdapterSpeculationCases.MutantKill(_dir, Case35(), lookup: true, "mut35-skip-restore", m => ((CudaQwen3MoeHybridTransformerModel)m).MtpSkipRestore = true, _out);
        _out.WriteLine($"MUTANT qwen35moe skip-restore: {(kill is null ? "SURVIVED" : "killed: " + kill)}");
        Assert.NotNull(kill);
    }

    [SkippableTheory]
    [InlineData("SkipGdnState")]
    [InlineData("SkipConv")]
    [InlineData("SkipIndexerTail")]
    [InlineData("SkipIndexerCount")]
    [InlineData("SkipPle")]
    [InlineData("SkipAll")]
    public void RestoreMutant_IsDetected(string name)
    {
        Require();
        string? kill = AdapterSpeculationCases.MutantKill(_dir, Case(), lookup: true, $"mut-{name}", m =>
        {
            var cuda = (CudaQwen3MoeHybridTransformerModel)m;
            if (name == "SkipAll") cuda.MtpSkipRestore = true;
            else cuda.CheckpointMutation = Enum.Parse<CudaQwen3MoeHybridTransformerModel.CheckpointMutant>(name);
        }, _out);
        _out.WriteLine($"MUTANT {name}: {(kill is null ? "SURVIVED" : "killed: " + kill)}");
        Assert.NotNull(kill);
    }

    [SkippableFact]
    public void AdapterOnSingleRowForwardsOnly_IsDetected()
    {
        Require();
        string? kill = AdapterSpeculationCases.MutantKill(_dir, Case(), lookup: true, "mut-single-row",
            m => ((CudaQwen3MoeHybridTransformerModel)m).AdapterOnSingleRowOnlyMutant = true, _out);
        _out.WriteLine($"MUTANT adapter-single-row-only: {(kill is null ? "SURVIVED" : "killed: " + kill)}");
        Assert.NotNull(kill);
    }
}
