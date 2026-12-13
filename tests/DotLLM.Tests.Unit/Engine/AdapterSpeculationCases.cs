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
    /// <summary>
    /// Diagnostics only: a one-line description of which forward entries a model ran (graph launches, eager decodes...), printed after each arm so a
    /// failing GPU run says which path produced the tokens. Null: nothing printed.
    /// </summary>
    public Func<IModel, string>? Probe { get; init; }

    /// <summary>Diagnostics only: the CPU case on the same fixture and adapter, whose plain greedy ids are printed as an independent reference.</summary>
    public SpecCase? CpuReference { get; init; }

    public string Describe(IModel m) => Probe is null ? "" : $" [{Probe(m)}]";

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

    /// <summary>"identical", or the first differing position with both ids (and the length difference).</summary>
    internal static string FirstDivergence(IReadOnlyList<int> expected, IReadOnlyList<int> actual)
    {
        int n = Math.Min(expected.Count, actual.Count);
        for (int i = 0; i < n; i++)
            if (expected[i] != actual[i]) return $"first divergence at pos {i}: expected {expected[i]}, actual {actual[i]}";
        return expected.Count == actual.Count ? "identical" : $"prefix identical, lengths {expected.Count} vs {actual.Count}";
    }

    /// <summary>Plain greedy decode under the adapter by direct forwards (prefill, then one token per step): the reference the CPU arm prints.</summary>
    private static List<int> DirectGreedy(LoadedSpecModel m, ILoraAdapter? adapter, int[] prompt, int total)
    {
        int vocab = m.Config.VocabSize;
        using var kv = m.NewKv(m.Config.MaxSequenceLength);
        List<int> ids;
        using (var l = m.Model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, kv, adapter)) ids = [ArgMaxLastRow(l, vocab)];
        while (ids.Count < total)
            using (var l = m.Model.Forward([ids[^1]], [prompt.Length + ids.Count - 1], -1, kv, adapter)) ids.Add(ArgMaxLastRow(l, vocab));
        return ids;
    }

    private static void PrintCpuReference(string dir, SpecCase c, int[] prompt, int total, ITestOutputHelper output)
    {
        if (c.CpuReference is not { } r) return;
        using var m = r.Load(dir, "cpu-ref");
        if (m.Model.RequiresPerSequenceState) m.Model.ResetSequenceState();
        using var a = r.Adapter(m.Config);
        output.WriteLine($"cpu reference ({r.Name}) adapter=[{string.Join(",", DirectGreedy(m, a, prompt, total))}]");
    }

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
        string probeBefore = c.Describe(target.Model);
        var (specIds, timings) = await Run(spec, adapter);
        output.WriteLine($"{c.Name} lookup={lookup} streaming={streaming}\nbase   =[{string.Join(",", plainBase)}]\nadapter=[{string.Join(",", plainAdapter)}]\nspec   =[{string.Join(",", specIds)}]");
        output.WriteLine($"drafts={timings.SpeculativeDraftTokens} accepted={timings.SpeculativeAcceptedTokens} rounds={timings.SpeculativeSteps}");
        output.WriteLine($"spec vs adapter: {FirstDivergence(plainAdapter, specIds)}; target probe before spec{probeBefore}, after{c.Describe(target.Model)}" +
            (draft is null ? "" : $"; draft probe{c.Describe(draft.Model)}"));
        if (!plainAdapter.SequenceEqual(specIds))
        {
            // Localise: is the TARGET itself now different (state left by the speculative request or by the drafter on the same device), or only
            // the speculative path? A fresh direct greedy decode under the adapter on the same instance, then the CPU reference.
            if (target.Model.RequiresPerSequenceState) target.Model.ResetSequenceState();
            var again = DirectGreedy(target, adapter, lookup ? SpecCase.LookupPrompt(vocab) : SpecCase.Prompt(vocab), c.MaxTokens);
            output.WriteLine($"direct adapter decode on the same target after spec=[{string.Join(",", again)}] ({FirstDivergence(plainAdapter, again)} vs the plain run){c.Describe(target.Model)}");
            PrintCpuReference(dir, c, lookup ? SpecCase.LookupPrompt(vocab) : SpecCase.Prompt(vocab), c.MaxTokens, output);
        }

        Assert.NotEqual(plainBase, plainAdapter);
        Assert.True(plainAdapter.SequenceEqual(specIds), $"{c.Name} lookup={lookup} streaming={streaming}: {FirstDivergence(plainAdapter, specIds)} (see the output for the forward-entry probes and the CPU reference)");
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
            => SpeculativeRounds(dir, c, lookup, prompt, plain, tag, dropAdapter, null, output, out drafted, out rejectedRounds);

        PrintCpuReference(dir, c, prompt, total, output);
        var spec = Speculative("dr-spec", dropAdapter: false, out int drafted, out int rejected);
        // The mutant arm (adapter dropped from the verify) must be detected: it diverges, or the model refuses to continue an adapter's KV under the base model
        // (LFM2-MoE binds a sequence to its adapter since #2167). Either way a base-model verify cannot pass for the adapter one.
        List<int>? mutant;
        try { mutant = Speculative("dr-mutant", dropAdapter: true, out _, out _); }
        catch (LoraStateConflictException ex) { mutant = null; output.WriteLine($"mutant arm refused by the model: {ex.Message}"); }
        output.WriteLine($"{c.Name} lookup={lookup}\nplain  =[{string.Join(",", plain)}]\nspec   =[{string.Join(",", spec)}]\nmutant =[{(mutant is null ? "refused" : string.Join(",", mutant))}]  drafted={drafted} rejectedRounds={rejected}");
        Assert.True(drafted > 0, $"{c.Name}: nothing was drafted");
        Assert.True(rejected > 0, $"{c.Name}: no round rejected a draft: the correction / replay under the adapter was not exercised");
        Assert.True(plain.SequenceEqual(spec), $"{c.Name} lookup={lookup}: {FirstDivergence(plain, spec)} (per-round lines and forward-entry probes in the output)");
        if (mutant is not null) Assert.NotEqual(plain, mutant);
    }

    /// <summary>
    /// Speculative decoder rounds (draft model or prompt lookup) after an adapter prefill, on a fresh model with <paramref name="mutate"/> applied before the prefill.
    /// <paramref name="dropAdapter"/> passes no adapter to the verify (the prefill keeps it).
    /// </summary>
    internal static List<int> SpeculativeRounds(string dir, SpecCase c, bool lookup, int[] prompt, IReadOnlyList<int> plain, string tag, bool dropAdapter,
        Action<IModel>? mutate, ITestOutputHelper output, out int drafted, out int rejectedRounds)
    {
        const int K = 3;
        int total = c.MaxTokens;
        using var m = c.Load(dir, tag);
        mutate?.Invoke(m.Model);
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
        int guard = 0, round = 0;
        bool reported = false;
        output.WriteLine($"{tag}: after prefill first={ids[0]} (plain {plain[0]}) target{c.Describe(m.Model)}" + (d is null ? "" : $" draft{c.Describe(d.Model)}"));
        while (ids.Count < total && guard++ < total * 4)
        {
            int pos = prompt.Length + ids.Count - 1;
            int before = ids.Count;
            var r = drafter is not null
                ? decoder.LookupAndVerify(m.Model, kv, drafter, ids[^1], null, pos, vocab, K, buf, verifyWith)
                : decoder.DraftAndVerify(m.Model, d!.Model, kv, dkv!, pipeline, ids, null, pos, vocab, d.Config.VocabSize, K, buf, verifyWith);
            Assert.True(r.AcceptedCount > 0);
            drafted += r.DraftedCount;
            if (r.AcceptedCount <= r.DraftedCount) rejectedRounds++;
            for (int i = 0; i < r.AcceptedCount; i++) { ids.Add(buf[i]); drafter?.Append(buf[i]); }
            round++;
            // One line per round until the first round that leaves the plain sequence, then that round's detail and stop printing.
            if (!reported && !dropAdapter)
            {
                var want = plain.Skip(before).Take(ids.Count - before);
                bool ok = want.SequenceEqual(ids.Skip(before).Take(want.Count()));
                output.WriteLine($"{tag} round {round}: pos {pos} drafted {r.DraftedCount} accepted {r.AcceptedCount} emitted [{string.Join(",", ids.Skip(before))}] " +
                    $"plain [{string.Join(",", want)}]{(ok ? "" : " <-- FIRST DIVERGENT ROUND")} target{c.Describe(m.Model)}" + (d is null ? "" : $" draft{c.Describe(d.Model)}"));
                reported = !ok;
            }
        }
        return ids.Take(total).ToList();
    }

    /// <summary>Plain greedy decode under the case's adapter (prefill, then one token per step) on a fresh model, and the prompt it used.</summary>
    internal static (List<int> Plain, int[] Prompt) PlainUnderAdapter(string dir, SpecCase c, bool lookup, string tag)
    {
        using var p = c.Load(dir, tag);
        using var adapter0 = c.Adapter(p.Config);
        int vocab = p.Config.VocabSize;
        int[] prompt = lookup ? SpecCase.LookupPrompt(vocab) : SpecCase.Prompt(vocab);
        using var kv = p.NewKv(p.Config.MaxSequenceLength);
        List<int> plain;
        using (var l = p.Model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, kv, adapter0)) plain = [ArgMaxLastRow(l, vocab)];
        while (plain.Count < c.MaxTokens)
            using (var l = p.Model.Forward([plain[^1]], [prompt.Length + plain.Count - 1], -1, kv, adapter0)) plain.Add(ArgMaxLastRow(l, vocab));
        return (plain, prompt);
    }

    /// <summary>
    /// Mutant probe: runs the decoder rounds with <paramref name="mutate"/> applied to the target and returns how the defect was detected (the rounds threw, or the ids left
    /// the plain greedy ids at some position), or null when the mutant SURVIVED (identical ids). The same rounds unmutated are asserted identical first, so a kill is the mutant's.
    /// </summary>
    internal static string? MutantKill(string dir, SpecCase c, bool lookup, string tag, Action<IModel> mutate, ITestOutputHelper output)
    {
        var (plain, prompt) = PlainUnderAdapter(dir, c, lookup, tag + "-plain");
        var clean = SpeculativeRounds(dir, c, lookup, prompt, plain, tag + "-clean", dropAdapter: false, null, output, out int drafted, out int rejected);
        Assert.True(plain.SequenceEqual(clean), $"{c.Name}: the unmutated rounds must equal plain greedy first: {FirstDivergence(plain, clean)}");
        Assert.True(drafted > 0 && rejected > 0, $"{c.Name}: the clean rounds must draft and reject (drafted {drafted}, rejected rounds {rejected}) or the mutant has nothing to break");
        try
        {
            var got = SpeculativeRounds(dir, c, lookup, prompt, plain, tag + "-mutant", dropAdapter: false, mutate, output, out _, out _);
            return plain.SequenceEqual(got) ? null : FirstDivergence(plain, got);
        }
        catch (Exception e) when (e is not Xunit.Sdk.XunitException)
        {
            return $"threw {e.GetType().Name}: {e.Message}";
        }
    }
}
