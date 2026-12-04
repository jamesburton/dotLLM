using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Threading;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Samplers;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.ChunkReuse;
using DotLLM.Tests.Unit.Models.Lfm2Moe;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Engine.RecurrentPrefixMtpHarness;
using MoeFx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>A loaded model, its KV-cache factory (capacity in positions) and whatever must outlive it (GGUF mapping, prebuilt weights, device).</summary>
internal sealed class LoadedSpecModel(IModel model, Func<int, IKvCache> newKv, params IDisposable?[] owned) : IDisposable
{
    public IModel Model { get; } = model;
    public Func<int, IKvCache> NewKv { get; } = newKv;
    public ModelConfig Config => Model.Config;

    public void Dispose()
    {
        (Model as IDisposable)?.Dispose();
        foreach (var d in owned) d?.Dispose();
    }
}

/// <summary>
/// One model under test for draft-model / prompt-lookup speculation under a LoRA adapter (#2143): how to load a fresh instance (each call is independent,
/// so recurrent state never leaks between arms), the adapter (all of the model's adaptable sites, strong enough to change greedy decoding) and prompts.
/// </summary>
internal sealed record SpecCase(string Name, Func<string, string, LoadedSpecModel> Load, Func<ModelConfig, ILoraAdapter> Adapter, int MaxTokens,
    Func<string, string, LoadedSpecModel>? LoadDraft = null)
{
    /// <summary>The base drafter: <see cref="LoadDraft"/>, else another instance of the target.</summary>
    public LoadedSpecModel Draft(string dir, string tag) => (LoadDraft ?? Load)(dir, tag);

    public override string ToString() => Name;

    /// <summary>A varied prompt of ids in [2, vocab).</summary>
    public static int[] Prompt(int vocab) => Enumerable.Range(0, 11).Select(i => 2 + (i * 7 + 3) % (vocab - 2)).ToArray();

    /// <summary>A short period repeated: prompt lookup hits from the first round.</summary>
    public static int[] LookupPrompt(int vocab) => Enumerable.Range(0, 12).Select(i => 2 + i % Math.Min(4, vocab - 2)).ToArray();
}

/// <summary>The CPU cases, and the generic checks every backend runs on its own cases.</summary>
internal static class AdapterSpeculationCases
{
    private static string Write(string dir, string tag, byte[] bytes)
    {
        string path = Path.Combine(dir, tag + ".gguf");
        File.WriteAllBytes(path, bytes);
        return path;
    }

    /// <summary>The synthetic dense qwen3 fixture (<see cref="SyntheticDenseGguf"/>): the same file the Vulkan / CUDA dense arms load.</summary>
    public static string DenseFixture(string dir, string tag) => Write(dir, tag, SyntheticDenseGguf.Build("qwen3"));

    /// <summary>The synthetic Qwen3.5 dense hybrid (GDN + attention), no MTP head.</summary>
    public static string HybridFixture(string dir, string tag)
        => SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(dir, tag + ".gguf"), withMtp: false, contextLength: 256);

    public static readonly SpecCase CpuDense = new("cpu-dense-qwen3", (dir, tag) =>
    {
        var gguf = GgufFile.Open(DenseFixture(dir, tag));
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var m = TransformerModel.LoadFromGguf(gguf, config, ThreadingConfig.SingleThreaded);
        return new LoadedSpecModel(m, n => new SimpleKvCache(config.NumLayers, config.NumKvHeads, config.HeadDim, n), gguf);
    }, c => SyntheticLoraAdapters.Dense(c, "dense-style", seed: 11), 24);

    public static readonly SpecCase CpuHybrid = new("cpu-qwen35-hybrid", (dir, tag) =>
    {
        var gguf = GgufFile.Open(HybridFixture(dir, tag));
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var m = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        return new LoadedSpecModel(m, n => new SimpleKvCache(m.AttentionLayerCount, config.NumKvHeads, config.HeadDim, n), gguf);
    }, c => SyntheticLoraAdapters.Qwen35Hybrid(c, "hybrid-style", seed: 5), 30);

    public static readonly SpecCase CpuQwen35Moe = new("cpu-qwen35moe", (dir, tag) =>
    {
        var fx = MoeFx.Build(5);
        var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config with { MaxSequenceLength = 64 }, fx.Layers, fx.OutputNormWeight,
            fx.TokenEmbedPtr, QuantizationType.F32, fx.OutputWeightPtr, QuantizationType.F32, MoeFx.VocabSize, MoeFx.Hidden);
        return new LoadedSpecModel(m, n => new SimpleKvCache(m.AttentionLayerCount, MoeFx.NumKvHeads, MoeFx.HeadDim, n), fx);
    }, _ => SyntheticLoraAdapters.Qwen35Moe("moe-style"), 24);

    public static readonly SpecCase CpuLfm2Moe = new("cpu-lfm2moe", (dir, tag) =>
    {
        var gguf = GgufFile.Open(Write(dir, tag, Lfm2LoraTests.Build()));
        var config = Lfm2LoraTests.Config with { MaxSequenceLength = 64 };
        var m = Lfm2MoeTransformerModel.LoadFromGguf(gguf, config);
        return new LoadedSpecModel(m, n => new SimpleKvCache(m.AttentionLayerCount, config.NumKvHeads, config.HeadDim, n), gguf);
    }, _ => SyntheticLoraAdapters.Lfm2Moe("lfm2-style"), 24);

    private static readonly Lazy<Qwen4ExpReferenceFixture> Q4eFx = new(() => Qwen4ExpReferenceFixture.Load("tiny_model.json"));

    public static readonly SpecCase CpuQwen4Exp = new("cpu-qwen4exp", (dir, tag) =>
    {
        string path = Write(dir, tag, Qwen4ExpTinyGguf.Build(Q4eFx.Value));
        var (m, g, c) = ModelLoader.LoadFromGguf(path);
        return new LoadedSpecModel(m, n => new SimpleKvCache(KvGeometry.FromConfig(c), n), g);
    }, c => SyntheticLoraAdapters.Qwen4Exp(c, "q4e-style", seed: 7), 24,
        // A position-tracking recurrent model cannot be its own drafter (its draft-side state is never rolled back; it refuses the next position),
        // with or without an adapter: a dense qwen3 drafter does instead.
        LoadDraft: (dir, tag) =>
        {
            // Dense qwen3 widened to the target's 100-token vocabulary with 52 extra (control-type) rows, so every target token is a valid draft input.
            var gguf = GgufFile.Open(Write(dir, tag, SyntheticDenseGguf.Build("qwen3", specials: [.. Enumerable.Range(0, 52).Select(i => $"<x{i}>")])));
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            var m = TransformerModel.LoadFromGguf(gguf, config, ThreadingConfig.SingleThreaded);
            return new LoadedSpecModel(m, n => new SimpleKvCache(config.NumLayers, config.NumKvHeads, config.HeadDim, n), gguf);
        });

    public static readonly IReadOnlyList<SpecCase> Cpu = [CpuDense, CpuHybrid, CpuQwen35Moe, CpuLfm2Moe, CpuQwen4Exp];

    private static InferenceOptions Opts(int max) => new() { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = max };

    private static int ArgMaxLastRow(ITensor t, int vocab)
    {
        unsafe
        {
            var all = new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * vocab);
            return System.Numerics.Tensors.TensorPrimitives.IndexOfMax(all.Slice((t.Shape[0] - 1) * vocab, vocab));
        }
    }

    /// <summary>
    /// Engine level: greedy ids under the adapter with draft-model (base drafter) or prompt-lookup speculation equal plain decode under the adapter, the adapter
    /// changes the output, the model claims the flag, speculation engaged and rejected more than one round of drafts.
    /// </summary>
    public static async Task TextGenerator_UnderAdapter_EqualsPlain(string dir, SpecCase c, bool lookup, bool streaming, ITestOutputHelper output)
    {
        const int K = 3;
        using var target = c.Load(dir, "tg-target");
        using var draft = lookup ? null : c.Draft(dir, "tg-draft");
        using var adapter = c.Adapter(target.Config);
        int vocab = target.Config.VocabSize;
        string prompt = Csv(lookup ? SpecCase.LookupPrompt(vocab) : SpecCase.Prompt(vocab));
        Func<ModelConfig, int, IKvCache> kv = (_, n) => target.NewKv(n);
        Func<ModelConfig, int, IKvCache>? draftKv = draft is null ? null : (_, n) => draft.NewKv(n);
        Assert.True(target.Model.SupportsSpeculativeVerifyWithAdapter, $"{c.Name}: the model must claim SupportsSpeculativeVerifyWithAdapter");

        async Task<(int[] Ids, InferenceTimings T)> Run(TextGenerator gen, ILoraAdapter? a)
        {
            if (!streaming)
            {
                var r = gen.Generate(prompt, Opts(c.MaxTokens), adapter: a);
                return (r.GeneratedTokenIds, r.Timings);
            }
            var ids = new List<int>();
            InferenceTimings? last = null;
            await foreach (var t in gen.GenerateStreamingTokensAsync(prompt, Opts(c.MaxTokens), default, a)) { ids.Add(t.TokenId); last = t.Timings ?? last; }
            return (ids.ToArray(), last!.Value);
        }

        var tok = new TokenIdsTokenizer(vocab);
        TextGenerator Plain() => new(target.Model, tok, kv, mtpEnabled: false);
        var (plainBase, _) = await Run(Plain(), null);
        var (plainAdapter, _) = await Run(Plain(), adapter);
        var spec = lookup
            ? new TextGenerator(target.Model, tok, kv, mtpEnabled: false, promptLookup: new PromptLookupOptions(DraftTokens: 4, MaxNgram: 3, MinNgram: 1))
            : new TextGenerator(target.Model, tok, kv, mtpEnabled: false, draftModel: draft!.Model, draftKvCacheFactory: draftKv, speculativeCandidates: K);
        var (specIds, timings) = await Run(spec, adapter);
        output.WriteLine($"{c.Name} lookup={lookup} streaming={streaming}\nbase   =[{string.Join(",", plainBase)}]\nadapter=[{string.Join(",", plainAdapter)}]\nspec   =[{string.Join(",", specIds)}]");
        output.WriteLine($"drafts={timings.SpeculativeDraftTokens} accepted={timings.SpeculativeAcceptedTokens} rounds={timings.SpeculativeSteps}");

        Assert.NotEqual(plainBase, plainAdapter);
        Assert.Equal(plainAdapter, specIds);
        Assert.True(timings.SpeculativeDraftTokens > 0, $"{c.Name}: speculation must engage under the adapter");
        Assert.True(timings.SpeculativeDraftTokens - timings.SpeculativeAcceptedTokens > K,
            $"{c.Name}: fewer rejected drafts than one round: the correction / rollback path under the adapter was not exercised");
    }

    /// <summary>
    /// Decoder level: <c>SpeculativeDecoder</c> rounds (draft model or prompt lookup) after an adapter prefill reproduce plain greedy decode under the adapter,
    /// across rejections. The same rounds with the adapter dropped from the verify (the prefill keeps it) must diverge, so the comparison can fail here.
    /// </summary>
    public static void DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(string dir, SpecCase c, bool lookup, ITestOutputHelper output)
    {
        const int K = 3;
        int total = c.MaxTokens;
        List<int> plain;
        int[] prompt;
        using (var p = c.Load(dir, "dr-plain"))
        using (var adapter0 = c.Adapter(p.Config))
        {
            int vocab = p.Config.VocabSize;
            prompt = lookup ? SpecCase.LookupPrompt(vocab) : SpecCase.Prompt(vocab);
            using var kv = p.NewKv(p.Config.MaxSequenceLength);
            using (var l = p.Model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, kv, adapter0)) plain = [ArgMaxLastRow(l, vocab)];
            while (plain.Count < total)
                using (var l = p.Model.Forward([plain[^1]], [prompt.Length + plain.Count - 1], -1, kv, adapter0)) plain.Add(ArgMaxLastRow(l, vocab));
        }

        List<int> Speculative(string tag, bool dropAdapter, out int drafted, out int rejectedRounds)
        {
            using var m = c.Load(dir, tag);
            using var d = lookup ? null : c.Draft(dir, tag + "-draft");
            using var adapter = c.Adapter(m.Config);
            int vocab = m.Config.VocabSize, cap = m.Config.MaxSequenceLength;
            m.Model.TrySetAllRowLogitsLimit(K + 2);
            using var kv = m.NewKv(cap);
            using var dkv = d?.NewKv(cap);
            List<int> ids;
            using (var l = m.Model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, kv, adapter)) ids = [ArgMaxLastRow(l, vocab)];
            if (d is not null) using (d.Model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, dkv)) { }
            using var drafter = lookup ? new PromptLookupDrafter(new PromptLookupOptions(DraftTokens: 4, MaxNgram: 3, MinNgram: 1), prompt, ids.ToArray(), cap) : null;
            var decoder = new SpeculativeDecoder(greedy: true);
            var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
            ILoraAdapter? verifyWith = dropAdapter ? null : adapter;
            var buf = new int[K + 2];
            drafted = 0; rejectedRounds = 0;
            int guard = 0;
            while (ids.Count < total && guard++ < total * 4)
            {
                int pos = prompt.Length + ids.Count - 1;
                var r = drafter is not null
                    ? decoder.LookupAndVerify(m.Model, kv, drafter, ids[^1], null, pos, vocab, K, buf, verifyWith)
                    : decoder.DraftAndVerify(m.Model, d!.Model, kv, dkv!, pipeline, ids, null, pos, vocab, d.Config.VocabSize, K, buf, verifyWith);
                Assert.True(r.AcceptedCount > 0);
                drafted += r.DraftedCount;
                if (r.AcceptedCount <= r.DraftedCount) rejectedRounds++;
                for (int i = 0; i < r.AcceptedCount; i++) { ids.Add(buf[i]); drafter?.Append(buf[i]); }
            }
            return ids.Take(total).ToList();
        }

        var spec = Speculative("dr-spec", dropAdapter: false, out int drafted, out int rejected);
        var mutant = Speculative("dr-mutant", dropAdapter: true, out _, out _);
        output.WriteLine($"{c.Name} lookup={lookup}\nplain  =[{string.Join(",", plain)}]\nspec   =[{string.Join(",", spec)}]\nmutant =[{string.Join(",", mutant)}]  drafted={drafted} rejectedRounds={rejected}");
        Assert.True(drafted > 0, $"{c.Name}: nothing was drafted");
        Assert.True(rejected > 0, $"{c.Name}: no round rejected a draft: the correction / replay under the adapter was not exercised");
        Assert.Equal(plain, spec);
        Assert.NotEqual(plain, mutant);
    }
}
