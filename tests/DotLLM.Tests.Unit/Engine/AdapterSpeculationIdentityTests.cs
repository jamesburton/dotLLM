using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Samplers;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Engine.RecurrentPrefixMtpHarness;
using TinyQwen = DotLLM.Tests.Unit.Engine.PrefixCacheFailedRequestTests.TinyQwen;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// Draft-model and prompt-lookup speculation under a LoRA adapter (#2143). The verify forward and the recurrent replay must run the adapter-applied
/// target, so greedy output with speculation on equals plain greedy decode under the same adapter. Each case uses an adapter that visibly changes the
/// output, a base-model drafter (so drafts are rejected and the correction / rollback / replay paths run), and the non-streaming and streaming loops
/// separately (each has its own call sites). Covers a dense <see cref="TransformerModel"/> and the recurrent Qwen3.5 dense hybrid (GDN + attention),
/// the two CPU models that claim <see cref="IModel.SupportsSpeculativeVerifyWithAdapter"/>. A model that does not claim it decodes plain.
/// </summary>
public sealed class AdapterSpeculationIdentityTests : IClassFixture<TinyQwen>, IDisposable
{
    private const int K = 3;
    private readonly TinyQwen _tiny;
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Directory.CreateTempSubdirectory("dotllm-spec-adapter-").FullName;
    private readonly List<IDisposable> _owned = [];

    public AdapterSpeculationIdentityTests(TinyQwen tiny, ITestOutputHelper output)
    {
        _tiny = tiny;
        _out = output;
    }

    public void Dispose()
    {
        for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose();
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    private static InferenceOptions Opts(int max) => new() { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = max };

    /// <summary>One backend arm: a fresh target, a base drafter, the adapter and the prompt.</summary>
    private sealed record Arm(IModel Target, IModel Draft, Func<ModelConfig, int, IKvCache> Kv, ILoraAdapter Adapter, string Prompt, string LookupPrompt, int MaxTokens);

    private Arm Dense()
    {
        var adapter = SyntheticLoraAdapters.Dense(_tiny.Config, "dense-style", seed: 11);
        _owned.Add(adapter);
        // A short period repeated: prompt lookup hits from the first round.
        return new Arm(_tiny.Model, _tiny.Model, (cfg, size) => new SimpleKvCache(cfg.NumLayers, cfg.NumKvHeads, cfg.HeadDim, size), adapter,
            "5,11,23,7,30,2,9,41,17,3,12", "5,11,23,7,5,11,23,7,5,11,23,7", 24);
    }

    private Qwen3HybridDenseTransformerModel LoadHybrid(string name)
    {
        var gguf = GgufFile.Open(SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_scratch, name), withMtp: false, contextLength: 256));
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var model = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        _owned.Add(gguf);
        _owned.Add(model);
        return model;
    }

    private Arm Hybrid()
    {
        var target = LoadHybrid("target.gguf");
        var draft = LoadHybrid("draft.gguf");
        var adapter = SyntheticLoraAdapters.Qwen35Hybrid(target.Config, "hybrid-style", seed: 5);
        _owned.Add(adapter);
        int vocab = target.Config.VocabSize;
        return new Arm(target, draft, (cfg, size) => new SimpleKvCache(target.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, size), adapter,
            Csv(MtpLongContextHarness.Prompt(24, vocab)), Csv(Enumerable.Range(0, 30).Select(i => 2 + i % 4).ToArray()), 40);
    }

    private static async Task<(int[] Ids, InferenceTimings T)> Run(TextGenerator gen, string prompt, int max, ILoraAdapter? adapter, bool streaming)
    {
        if (!streaming)
        {
            var r = gen.Generate(prompt, Opts(max), adapter: adapter);
            return (r.GeneratedTokenIds, r.Timings);
        }
        var ids = new List<int>();
        InferenceTimings? last = null;
        await foreach (var t in gen.GenerateStreamingTokensAsync(prompt, Opts(max), default, adapter)) { ids.Add(t.TokenId); last = t.Timings ?? last; }
        return (ids.ToArray(), last!.Value);
    }

    private static TextGenerator Plain(Arm a) => new(a.Target, new TokenIdsTokenizer(a.Target.Config.VocabSize), a.Kv, mtpEnabled: false);

    private static TextGenerator Speculative(Arm a, bool lookup) => lookup
        ? new TextGenerator(a.Target, new TokenIdsTokenizer(a.Target.Config.VocabSize), a.Kv, mtpEnabled: false,
            promptLookup: new PromptLookupOptions(DraftTokens: 4, MaxNgram: 3, MinNgram: 1))
        : new TextGenerator(a.Target, new TokenIdsTokenizer(a.Target.Config.VocabSize), a.Kv, mtpEnabled: false,
            draftModel: a.Draft, draftKvCacheFactory: a.Kv, speculativeCandidates: K);

    /// <summary>
    /// The gate: greedy ids under the adapter with speculation equal plain decode under the adapter; the adapter changes the output (so the identity is
    /// not base == base); speculation engaged AND rejected drafts (so the verify's correction token and, on the hybrid, the checkpoint + adapter replay
    /// decided tokens). Dropping the adapter from any verify call site, from <c>SpeculativeDecoder.Verify</c>'s forward or from the replay fails it.
    /// </summary>
    [Theory]
    [InlineData(false, false, false)]
    [InlineData(false, false, true)]
    [InlineData(false, true, false)]
    [InlineData(false, true, true)]
    [InlineData(true, false, false)]
    [InlineData(true, false, true)]
    [InlineData(true, true, false)]
    [InlineData(true, true, true)]
    public async Task GreedyUnderAdapter_SpeculationOn_EqualsPlain(bool hybrid, bool lookup, bool streaming)
    {
        var a = hybrid ? Hybrid() : Dense();
        Assert.True(a.Target.SupportsSpeculativeVerifyWithAdapter);
        string prompt = lookup ? a.LookupPrompt : a.Prompt;

        var (plainBase, _) = await Run(Plain(a), prompt, a.MaxTokens, null, streaming);
        var (plainAdapter, _) = await Run(Plain(a), prompt, a.MaxTokens, a.Adapter, streaming);
        var (spec, t) = await Run(Speculative(a, lookup), prompt, a.MaxTokens, a.Adapter, streaming);
        _out.WriteLine($"base   =[{string.Join(",", plainBase)}]\nadapter=[{string.Join(",", plainAdapter)}]\nspec   =[{string.Join(",", spec)}]");
        _out.WriteLine($"drafts={t.SpeculativeDraftTokens} accepted={t.SpeculativeAcceptedTokens} rounds={t.SpeculativeSteps}");

        Assert.NotEqual(plainBase, plainAdapter);   // the adapter acts
        Assert.Equal(plainAdapter, spec);           // speculation does not change the adapter-applied greedy output
        Assert.True(t.SpeculativeDraftTokens > 0, "speculation must engage under the adapter");
        Assert.True(t.SpeculativeDraftTokens - t.SpeculativeAcceptedTokens > K,
            "fewer rejected drafts than one round: the correction / rollback path under the adapter was not exercised");
    }

    /// <summary>
    /// A model that does not claim <see cref="IModel.SupportsSpeculativeVerifyWithAdapter"/> decodes an adapter request plain (with a reason), while the
    /// same model speculates on a base request and, when it claims the flag, on the adapter request too. The output is the adapter-applied one either way.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ModelWithoutTheFlag_DecodesAnAdapterRequestPlain(bool lookup)
    {
        var a = Dense();
        var unclaimed = new Claiming(a.Target, claims: false);
        var claimed = new Claiming(a.Target, claims: true);
        string prompt = lookup ? a.LookupPrompt : a.Prompt;
        TextGenerator Gen(IModel m) => Speculative(a with { Target = m }, lookup);

        var plainAdapter = Plain(a).Generate(prompt, Opts(a.MaxTokens), adapter: a.Adapter).GeneratedTokenIds;
        Assert.True(Gen(unclaimed).Generate(prompt, Opts(a.MaxTokens)).Timings.SpeculativeDraftTokens > 0, "control arm: a base request must speculate");
        var refused = Gen(unclaimed).Generate(prompt, Opts(a.MaxTokens), adapter: a.Adapter);
        var allowed = Gen(claimed).Generate(prompt, Opts(a.MaxTokens), adapter: a.Adapter);

        Assert.Equal(0, refused.Timings.SpeculativeDraftTokens);
        Assert.Equal(plainAdapter, refused.GeneratedTokenIds);
        Assert.True(allowed.Timings.SpeculativeDraftTokens > 0, "a claiming wrapper of the same model must speculate");
        Assert.Equal(plainAdapter, allowed.GeneratedTokenIds);
        Assert.Contains("SupportsSpeculativeVerifyWithAdapter", SpeculationSupport.RequestBlocker(unclaimed, new SimpleKvCache(1, 1, 16, 4), hasAdapter: true));
        Assert.Null(SpeculationSupport.RequestBlocker(unclaimed, new SimpleKvCache(1, 1, 16, 4), hasAdapter: false));
    }

    /// <summary>
    /// The decoders refuse an adapter on a target that does not claim adapter-carrying verify forwards with a typed <see cref="LoraNotSupportedException"/>,
    /// before any forward runs (the target throws if one does), instead of verifying against the base model.
    /// </summary>
    [Fact]
    public void Decoders_RefuseAnAdapter_OnATargetThatDoesNotClaimIt()
    {
        var a = Dense();
        var target = new NoForward(a.Target.Config, supportsMtp: true);
        using var kv = new SimpleKvCache(1, 1, 16, 32);
        using var kvDraft = new SimpleKvCache(1, 1, 16, 32);
        var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
        var ids = new List<int> { 1, 2, 3 };
        var buf = new int[K + 1];
        var decoder = new SpeculativeDecoder(greedy: true);

        var ex1 = Assert.Throws<LoraNotSupportedException>(() => decoder.DraftAndVerify(target, a.Draft, kv, kvDraft, pipeline, ids, null, 2,
            target.Config.VocabSize, a.Draft.Config.VocabSize, K, buf, a.Adapter));
        using var drafter = new PromptLookupDrafter(PromptLookupOptions.Create(K, 2), [1, 2, 3, 1, 2], [], 64);
        var ex2 = Assert.Throws<LoraNotSupportedException>(() => decoder.LookupAndVerify(target, kv, drafter, 2, null, 4, target.Config.VocabSize, K, buf, a.Adapter));
        using var mtp = new NullMtpState();
        var ex3 = Assert.Throws<LoraNotSupportedException>(() => new MtpSpeculativeDecoder(greedy: true).DraftAndVerify(target, kv, mtp, pipeline, ids, null, 2,
            target.Config.VocabSize, K, buf, allowZeroDraft: false, adapter: a.Adapter));
        Assert.Contains("SupportsSpeculativeVerifyWithAdapter", ex1.Message);
        Assert.Contains("SupportsSpeculativeVerifyWithAdapter", ex2.Message);
        Assert.Contains("SupportsMtpWithAdapter", ex3.Message);
    }

    /// <summary>Forwards everything to <paramref name="inner"/> (the adapter included) and claims or not the speculative-verify flag.</summary>
    private sealed class Claiming(IModel inner, bool claims) : IModel
    {
        public ModelConfig Config => inner.Config;
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => true;
        public bool SupportsSpeculativeVerifyWithAdapter => claims;
        public int MaxAllRowLogitsLength => inner.MaxAllRowLogitsLength;
        public bool TrySetAllRowLogitsLimit(int maxSeqLen) => inner.TrySetAllRowLogitsLimit(maxSeqLen);
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
            => inner.Forward(tokenIds, positions, deviceId);
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
            => inner.Forward(tokenIds, positions, deviceId, kvCache);
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
            => inner.Forward(tokenIds, positions, deviceId, kvCache, adapter);
        public void Dispose() { }
    }

    /// <summary>A target that must never be forwarded: the refusal has to come first.</summary>
    private sealed class NoForward(ModelConfig config, bool supportsMtp) : IModel
    {
        public ModelConfig Config => config;
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => true;
        public bool SupportsMtp => supportsMtp;
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
            => throw new InvalidOperationException("forwarded before the adapter refusal");
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
            => throw new InvalidOperationException("forwarded before the adapter refusal");
        public void Dispose() { }
    }

    private sealed class NullMtpState : IMtpState
    {
        public int CurrentLength => 2;
        public ReadOnlySpan<float> CapturedHiddenRows => default;
        public int CapturedRowCount => 0;
        public int HiddenSize => 0;
        public void Rollback(int length) => throw new InvalidOperationException("rolled back before the adapter refusal");
        public void SeedFromCapturedRow(int rowIndex) => throw new InvalidOperationException("seeded before the adapter refusal");
        public void Dispose() { }
    }
}
