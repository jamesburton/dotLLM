using System.Globalization;
using DotLLM.Core.Configuration;
using DotLLM.Core.Constraints;
using DotLLM.Core.Lora;
using DotLLM.Engine;
using DotLLM.Engine.Constraints;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Speculation;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Engine.RecurrentPrefixMtpHarness;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// Grammar-forced and suffix-automaton drafting (issue #2290): the forced-run query, the per-round arbitration, and end-to-end greedy identity
/// (drafting on == drafting off) through the MTP loop (synthetic Qwen3.5 hybrid + MTP head) and the no-MTP verify loop (CPU qwen4exp).
/// </summary>
public sealed class HybridDraftingTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-hybrid-draft-").FullName;
    private readonly ITestOutputHelper _out;

    public HybridDraftingTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    // ── TokenMask.TryGetSingle ──────────────────────────────────────────────────────────────────────────────────

    [Fact]
    public void TokenMask_TryGetSingle_ReportsExactlyOneAllowedToken()
    {
        var none = new TokenMask(200);
        Assert.False(none.TryGetSingle(out int id));
        Assert.Equal(-1, id);

        foreach (int t in new[] { 0, 63, 64, 127, 199 })
        {
            var one = new TokenMask(200);
            one.Allow(t);
            Assert.True(one.TryGetSingle(out id));
            Assert.Equal(t, id);
        }

        var sameWord = new TokenMask(200); sameWord.Allow(3); sameWord.Allow(4);
        var acrossWords = new TokenMask(200); acrossWords.Allow(3); acrossWords.Allow(130);
        var topBits = new TokenMask(200); topBits.Allow(63); topBits.Allow(62);
        Assert.False(sameWord.TryGetSingle(out id));
        Assert.False(acrossWords.TryGetSingle(out id));
        Assert.False(topBits.TryGetSingle(out id));
        var all = new TokenMask(200); all.AllowAll();
        Assert.False(all.TryGetSingle(out _));
    }

    // ── forced-run extraction from a real constraint ────────────────────────────────────────────────────────────

    private static RegexConstraint Constraint(string pattern) => RegexConstraint.Create(new LetterTokenizer(12), pattern);

    /// <summary>A forced run ends before the image placeholder (#2447): the planner proposes that id from neither source.</summary>
    [Fact]
    public void ForcedRun_EndsBeforeTheBreakToken()
    {
        int[] run = Forced(Constraint("abcde"));
        Assert.True(run.Length >= 4);
        int[] Plan(int breakToken)
        {
            var buf = new int[16];
            int n = new HybridDraftPlanner(new HybridDraftOptions(Forced: true, Suffix: false), [], [], breakToken: breakToken).Plan(Constraint("abcde"), 16, buf, out _);
            return buf[..n];
        }
        Assert.Equal(run, Plan(-1));
        Assert.Equal(run[..3], Plan(run[3]));
        Assert.Empty(Plan(run[0]));
    }

    private static int[] Forced(IDecodingConstraint c, int max = 16)
    {
        Span<int> dst = stackalloc int[max];
        int n = c.TryGetForcedTokens(dst);
        return dst[..n].ToArray();
    }

    [Fact]
    public void ForcedRun_IsTheLiteralUpToTheFirstChoice()
    {
        var c = Constraint("(abc[def]){3}");
        Assert.Equal([0, 1, 2], Forced(c));            // a b c, then d|e|f is a real choice
        c.Advance(0);
        Assert.Equal([1, 2], Forced(c));
        c.Advance(1); c.Advance(2);
        Assert.Empty(Forced(c));                       // at the choice: three tokens are legal
        c.Advance(4);
        Assert.Equal([0, 1, 2], Forced(c));            // the next repetition
    }

    [Fact]
    public void ForcedRun_RespectsTheDestinationLength_AndNeverMovesTheConstraint()
    {
        var c = Constraint("(abc[def]){3}");
        Assert.Equal([0, 1], Forced(c, max: 2));
        Assert.Equal([0, 1, 2], Forced(c));            // unchanged after the earlier queries
        c.Advance(0); c.Advance(1); c.Advance(2);
        Assert.True(c.GetAllowedTokens().IsAllowed(3));
        Assert.True(c.GetAllowedTokens().IsAllowed(5));
    }

    [Fact]
    public void ForcedRun_EndsWithTheTokenThatCompletesTheConstraint_AndIsEmptyOnceComplete()
    {
        var c = Constraint("ab");
        Assert.Equal([0, 1], Forced(c));
        c.Advance(0); c.Advance(1);
        Assert.True(c.IsComplete());
        Assert.Empty(Forced(c));
    }

    [Fact]
    public void ForcedRun_AtAChoice_IsEmpty()
        => Assert.Empty(Forced(Constraint("[abc]d")));

    // ── per-round arbitration ───────────────────────────────────────────────────────────────────────────────────

    private static HybridDraftPlanner Planner(int[] prompt, HybridDraftOptions? options = null, int[]? stops = null)
        => new(options ?? new HybridDraftOptions(MinSuffixMatch: 4, MinForcedRun: 2), prompt, [], stops ?? []);

    [Fact]
    public void Plan_PrefersAForcedRunOverASuffixMatch()
    {
        // The history also ends in a recurring suffix, with a different continuation than the forced run.
        var p = Planner([5, 6, 7, 8, 9, 5, 6, 7, 8]);
        var c = Constraint("abc[def]");
        Span<int> dst = stackalloc int[4];
        int n = p.Plan(c, 4, dst, out var src);
        Assert.Equal(DraftSource.Forced, src);
        Assert.Equal([0, 1, 2], dst[..n].ToArray());
    }

    [Fact]
    public void Plan_ForcedRunShorterThanTheMinimum_FallsThroughToTheSuffix()
    {
        var p = Planner([4, 4, 4, 4, 0, 1, 3, 3, 4, 4, 4, 4], new HybridDraftOptions(MinSuffixMatch: 4, MinForcedRun: 3));
        var c = Constraint("ab[def]");                  // a run of two (a, b), below MinForcedRun = 3
        Span<int> dst = stackalloc int[4];
        int n = p.Plan(c, 4, dst, out var src);
        Assert.Equal(DraftSource.Suffix, src);
        Assert.Equal([0, 1, 3], dst[..n].ToArray());     // a b d: the suffix continuation, ended where the constraint completes
    }

    [Theory]
    [InlineData(4, true)]    // a match of exactly the threshold drafts
    [InlineData(5, false)]   // one below it does not
    public void Plan_SuffixNeedsMatchLengthAtLeastTheThreshold(int minMatch, bool expectDraft)
    {
        // The longest recurring suffix of [1 2 3 4 | 9 | 1 2 3 4] is 4 tokens.
        var p = Planner([1, 2, 3, 4, 9, 1, 2, 3, 4], new HybridDraftOptions(MinSuffixMatch: minMatch));
        Assert.Equal(4, p.Automaton!.MatchLength);
        Span<int> dst = stackalloc int[3];
        int n = p.Plan(null, 3, dst, out var src);
        Assert.Equal(expectDraft, n > 0);
        Assert.Equal(expectDraft ? DraftSource.Suffix : DraftSource.None, src);
        if (expectDraft) Assert.Equal([9, 1, 2], dst[..n].ToArray());
    }

    [Fact]
    public void Plan_SuffixDraftEndsBeforeATokenTheConstraintForbids()
    {
        // The suffix "8 8 8 8" occurred before, followed by 3 4 9 9. Under "de[abc]" the tokens d(3) e(4) are legal, then 9 is not.
        var p = Planner([8, 8, 8, 8, 3, 4, 9, 9, 8, 8, 8, 8], new HybridDraftOptions(MinSuffixMatch: 4, MinForcedRun: 5));
        var c = Constraint("de[abc]");
        Span<int> dst = stackalloc int[4];
        int n = p.Plan(c, 4, dst, out var src);
        Assert.Equal(DraftSource.Suffix, src);
        Assert.Equal([3, 4], dst[..n].ToArray());
        // Unconstrained it would have drafted all four.
        n = p.Plan(null, 4, dst, out _);
        Assert.Equal([3, 4, 9, 9], dst[..n].ToArray());
    }

    [Fact]
    public void Plan_DraftEndsAtAStopToken()
    {
        var p = Planner([1, 2, 3, 4, 9, 8, 7, 1, 2, 3, 4], new HybridDraftOptions(MinSuffixMatch: 4), stops: [8]);
        Span<int> dst = stackalloc int[5];
        int n = p.Plan(null, 5, dst, out _);
        Assert.Equal([9, 8], dst[..n].ToArray());         // includes the stop token, nothing past it
    }

    [Fact]
    public void Plan_SuffixBacksOffWhenItKeepsMissing_AndProbesAgain()
    {
        var p = Planner([1, 2, 3, 4, 9, 1, 2, 3, 4], new HybridDraftOptions(MinSuffixMatch: 4));
        Span<int> dst = stackalloc int[3];
        Assert.True(p.Plan(null, 3, dst, out _) > 0);
        for (int i = 0; i < 6; i++) p.Record(DraftSource.Suffix, 3, 0);   // six rounds with nothing accepted
        int probes = 0;
        for (int i = 0; i < 16; i++) if (p.Plan(null, 3, dst, out _) > 0) probes++;
        Assert.InRange(probes, 1, 4);                      // mostly skipped, but never starved for good
        for (int i = 0; i < 8; i++) p.Record(DraftSource.Suffix, 3, 3);   // and recovers once it pays again
        Assert.True(p.Plan(null, 3, dst, out _) > 0);
    }

    // ── end to end: MTP loop (synthetic Qwen3.5 hybrid with an MTP head) ────────────────────────────────────────

    private static InferenceOptions Greedy(int max, ResponseFormat? format = null)
        => new() { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = max, ResponseFormat = format };

    private (IDisposable Owner, DotLLM.Core.Models.IModel Model, Func<DotLLM.Core.Models.ModelConfig, int, DotLLM.Core.Attention.IKvCache> Kv) LoadMtp(string tag, bool withMtp = true)
    {
        var gguf = GgufFile.Open(SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(_dir, tag + ".gguf"), withMtp: withMtp, contextLength: 512));
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var model = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        return (new Disposer(gguf, model), model,
            (cfg, size) => new SimpleKvCache(model.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, size));
    }

    private sealed class Disposer(params IDisposable[] items) : IDisposable
    {
        public void Dispose() { foreach (var i in items.Reverse()) i.Dispose(); }
    }

    private static async Task<(int[] Ids, TextGenerator Gen)> Run(TextGenerator gen, string prompt, InferenceOptions options, bool streaming, ILoraAdapter? adapter = null)
    {
        if (!streaming)
            return (gen.Generate(prompt, options, adapter: adapter).GeneratedTokenIds, gen);
        var ids = new List<int>();
        await foreach (var t in gen.GenerateStreamingTokensAsync(prompt, options, adapter: adapter)) ids.Add(t.TokenId);
        return ([.. ids], gen);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task MtpLoop_ForcedRuns_GreedyIdentity_AndTheForcedSourceEngages(bool streaming)
    {
        const string pattern = "(abc[def]){6}";
        var options = Greedy(40, new ResponseFormat.Regex { Pattern = pattern });
        string prompt = Csv(MtpLongContextHarness.Prompt(16, 12));
        var (o1, m1, kv1) = LoadMtp("f1"); using var _1 = o1;
        var (o2, m2, kv2) = LoadMtp("f2"); using var _2 = o2;
        var (o3, m3, kv3) = LoadMtp("f3"); using var _3 = o3;

        var plain = (await Run(new TextGenerator(m1, new LetterTokenizer(12), kv1, mtpEnabled: false), prompt, options, streaming)).Ids;
        var mtpOnly = (await Run(new TextGenerator(m2, new LetterTokenizer(12), kv2, mtpEnabled: true, speculativeCandidates: 3), prompt, options, streaming)).Ids;
        var (forced, gen) = await Run(new TextGenerator(m3, new LetterTokenizer(12), kv3, mtpEnabled: true, speculativeCandidates: 3,
            hybridDrafts: new HybridDraftOptions(Forced: true, Suffix: false)), prompt, options, streaming);

        var planner = gen.LastDraftPlanner!;
        _out.WriteLine($"plain=[{string.Join(",", plain)}]\n{planner.Describe()}");
        Assert.Equal(plain, mtpOnly);
        Assert.Equal(plain, forced);
        Assert.Matches("^" + pattern + "$", string.Concat(forced.Where(i => i != 11).Select(i => (char)('a' + i))));
        Assert.True(planner.ForcedRounds > 0, "no round drafted a forced run");
        Assert.True(planner.ForcedAccepted > 0, "no forced token was accepted");
        Assert.Equal(planner.ForcedDrafted, planner.ForcedAccepted);   // a forced token is the only legal one: the verify can never reject it
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task MtpLoop_SuffixDrafts_GreedyIdentity_WithRejectionsAndAcceptances(bool streaming)
    {
        // A repeating prompt, so the suffix source matches from the first round; some of its drafts hold and some are rejected.
        int[] seed = MtpLongContextHarness.Prompt(14, 12);
        string prompt = Csv([.. seed, .. seed, .. seed]);
        var options = Greedy(80);
        var (o1, m1, kv1) = LoadMtp("s1"); using var _1 = o1;
        var (o2, m2, kv2) = LoadMtp("s2"); using var _2 = o2;

        var plain = (await Run(new TextGenerator(m1, new TokenIdsTokenizer(12), kv1, mtpEnabled: false), prompt, options, streaming)).Ids;
        var (suffix, gen) = await Run(new TextGenerator(m2, new TokenIdsTokenizer(12), kv2, mtpEnabled: true, speculativeCandidates: 3,
            hybridDrafts: new HybridDraftOptions(Forced: false, Suffix: true, MinSuffixMatch: 3)), prompt, options, streaming);
        var planner = gen.LastDraftPlanner!;
        _out.WriteLine($"plain=[{string.Join(",", plain)}]; {planner.Describe()}");
        Assert.Equal(plain, suffix);
        Assert.True(planner.SuffixRounds > 0, "the suffix source never drafted");
        Assert.True(planner.SuffixAccepted > 0, "no suffix draft was accepted");
        Assert.True(planner.SuffixAccepted < planner.SuffixDrafted, "no suffix draft was rejected: the rollback went unexercised");
    }

    // ── #2294: suffix drafting is ON by default inside a speculative round; DOTLLM_SPEC_SAM=0 is the off switch ────────────────────

    [Theory]
    [InlineData(null, true)]      // unset: on
    [InlineData("1", true)]
    [InlineData("0", false)]      // the off switch
    [InlineData("false", false)]
    [InlineData("off", false)]
    public void DefaultOptions_SuffixIsOnUnlessSwitchedOff(string? value, bool expectSuffix)
    {
        var o = HybridDraftOptions.Default(n => n == HybridDraftOptions.SuffixEnvVar ? value : null);
        if (expectSuffix) { Assert.NotNull(o); Assert.True(o!.Suffix); Assert.False(o.Forced); }   // forced stays opt-in
        else Assert.Null(o);
    }

    [Fact]
    public void DefaultOptions_OffSwitchKeepsForcedWhenAskedFor()
    {
        var o = HybridDraftOptions.Default(n => n switch { HybridDraftOptions.SuffixEnvVar => "0", HybridDraftOptions.ForcedEnvVar => "1", _ => null });
        Assert.NotNull(o); Assert.False(o!.Suffix); Assert.True(o.Forced);
    }

    [Fact]
    public async Task MtpLoop_NoOptions_SuffixDraftsByDefault_AndGreedyIdentity()
    {
        int[] seed = MtpLongContextHarness.Prompt(14, 12);
        string prompt = Csv([.. seed, .. seed, .. seed]);
        var options = Greedy(80);
        var (o1, m1, kv1) = LoadMtp("d1"); using var _1 = o1;
        var (o2, m2, kv2) = LoadMtp("d2"); using var _2 = o2;
        var (o3, m3, kv3) = LoadMtp("d3"); using var _3 = o3;

        var plain = (await Run(new TextGenerator(m1, new TokenIdsTokenizer(12), kv1, mtpEnabled: false), prompt, options, false)).Ids;
        var (def, genDef) = await Run(new TextGenerator(m2, new TokenIdsTokenizer(12), kv2, mtpEnabled: true, speculativeCandidates: 3), prompt, options, false);
        Assert.Equal(plain, def);
        Assert.NotNull(genDef.LastDraftPlanner);
        Assert.True(genDef.LastDraftPlanner!.Options.Suffix, "the default must have the suffix source on");
        Assert.True(genDef.LastDraftPlanner.SuffixRounds > 0, "default-on suffix drafting never engaged on a repeating prompt");

        // the off switch: an options object with both sources off builds no planner
        var (off, genOff) = await Run(new TextGenerator(m3, new TokenIdsTokenizer(12), kv3, mtpEnabled: true, speculativeCandidates: 3,
            hybridDrafts: new HybridDraftOptions(Forced: false, Suffix: false)), prompt, options, false);
        Assert.Equal(plain, off);
        Assert.Null(genOff.LastDraftPlanner);
    }

    [Fact]
    public async Task NoSpeculationRunning_DefaultSuffixDoesNotStartSpeculating()
    {
        // Default-on SAM joins speculation that is running; it must not turn a plain-decode request into a speculative one.
        int[] seed = MtpLongContextHarness.Prompt(14, 12);
        string prompt = Csv([.. seed, .. seed, .. seed]);
        var (o1, m1, kv1) = LoadMtp("n1"); using var _1 = o1;
        var (_, gen) = await Run(new TextGenerator(m1, new TokenIdsTokenizer(12), kv1, mtpEnabled: false), prompt, Greedy(40), false);
        Assert.Null(gen.LastDraftPlanner);
    }

    [Fact]
    public async Task MtpLoop_UnderAnAdapter_SuffixAndForcedDrafts_EqualPlainAdapterDecode()
    {
        var (o1, m1, kv1) = LoadMtp("l1"); using var _1 = o1;
        var (o2, m2, kv2) = LoadMtp("l2"); using var _2 = o2;
        using var adapter = SyntheticLoraAdapters.Qwen35Hybrid(m1.Config, "style", seed: 5);
        int[] seed = MtpLongContextHarness.Prompt(14, 12);
        string prompt = Csv([.. seed, .. seed, .. seed]);
        var options = Greedy(60);

        var plain = (await Run(new TextGenerator(m1, new TokenIdsTokenizer(12), kv1, mtpEnabled: false), prompt, options, false, adapter)).Ids;
        var (hybrid, gen) = await Run(new TextGenerator(m2, new TokenIdsTokenizer(12), kv2, mtpEnabled: true, speculativeCandidates: 3,
            hybridDrafts: new HybridDraftOptions(Forced: true, Suffix: true, MinSuffixMatch: 3)), prompt, options, false, adapter);
        _out.WriteLine(gen.LastDraftPlanner!.Describe());
        Assert.Equal(plain, hybrid);
        Assert.True(gen.LastDraftPlanner!.SuffixRounds > 0, "suffix drafting did not engage under the adapter");
    }

    // ── end to end at T > 0: the sampled MTP verify accepts an external (point-mass) draft with probability p(draft) ────────────────
    // With position-seeded Gumbel sampling every emitted token is a pure function of (logits, seed, index), so speculative text must equal plain
    // sampled text token for token: a draft that is accepted when the row's own sample differs would show up as a different token.

    private static InferenceOptions Sampled(int max, int seed, ResponseFormat? format = null, float temperature = 0.8f)
        => new() { Temperature = temperature, RepetitionPenalty = 1f, MaxTokens = max, Seed = seed, GumbelSampling = true, ResponseFormat = format };

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task MtpLoop_Sampled_SuffixDrafts_EqualPlainSampledText(bool streaming)
    {
        int[] seed = MtpLongContextHarness.Prompt(14, 12);
        string prompt = Csv([.. seed, .. seed, .. seed]);
        int rounds = 0, drafted = 0, accepted = 0;
        for (int s = 1; s <= 6; s++)
        {
            var options = Sampled(60, s, temperature: 0.2f);   // the synthetic model's rows are flat: a low temperature lets some copied drafts hold
            var (o1, m1, kv1) = LoadMtp($"ts{s}a"); using var _1 = o1;
            var (o2, m2, kv2) = LoadMtp($"ts{s}b"); using var _2 = o2;
            var plain = (await Run(new TextGenerator(m1, new TokenIdsTokenizer(12), kv1, mtpEnabled: false), prompt, options, streaming)).Ids;
            var (spec, gen) = await Run(new TextGenerator(m2, new TokenIdsTokenizer(12), kv2, mtpEnabled: true, speculativeCandidates: 3,
                hybridDrafts: new HybridDraftOptions(Forced: false, Suffix: true, MinSuffixMatch: 3)), prompt, options, streaming);
            var planner = gen.LastDraftPlanner!;
            _out.WriteLine($"seed {s}: plain=[{string.Join(",", plain)}] {planner.Describe()}");
            Assert.Equal(plain, spec);
            rounds += planner.SuffixRounds; drafted += planner.SuffixDrafted; accepted += planner.SuffixAccepted;
        }
        // The sampled path is only reached through the MTP loop (the no-MTP verify loop is greedy-only), so suffix rounds prove it ran.
        Assert.True(rounds > 0, "the suffix source never drafted at T > 0");
        Assert.True(accepted > 0, "no suffix draft was accepted at T > 0");
        Assert.True(accepted < drafted, "no suffix draft was rejected at T > 0: the residual draw went unexercised");
    }

    [Fact]
    public async Task MtpLoop_Sampled_ForcedRuns_EqualPlainSampledText()
    {
        const string pattern = "(abc[def]){6}";
        string prompt = Csv(MtpLongContextHarness.Prompt(16, 12));
        for (int s = 1; s <= 3; s++)
        {
            var options = Sampled(40, s, new ResponseFormat.Regex { Pattern = pattern });
            var (o1, m1, kv1) = LoadMtp($"tf{s}a"); using var _1 = o1;
            var (o2, m2, kv2) = LoadMtp($"tf{s}b"); using var _2 = o2;
            var plain = (await Run(new TextGenerator(m1, new LetterTokenizer(12), kv1, mtpEnabled: false), prompt, options, false)).Ids;
            var (forced, gen) = await Run(new TextGenerator(m2, new LetterTokenizer(12), kv2, mtpEnabled: true, speculativeCandidates: 3,
                hybridDrafts: new HybridDraftOptions(Forced: true, Suffix: false)), prompt, options, false);
            var planner = gen.LastDraftPlanner!;
            _out.WriteLine($"seed {s}: {planner.Describe()}");
            Assert.Equal(plain, forced);
            Assert.True(planner.ForcedRounds > 0, "no round drafted a forced run at T > 0");
            Assert.Equal(planner.ForcedDrafted, planner.ForcedAccepted);   // p(forced) = 1 after the mask
        }
    }

    // ── end to end: no-MTP verify loop on the CPU qwen4exp fixture (also under an adapter) ─────────────────────

    private LoadedSpecModel LoadQwen4Exp(string tag) => AdapterSpeculationCases.CpuQwen4Exp.Load(_dir, tag);

    private static TextGenerator Q4Gen(LoadedSpecModel m, HybridDraftOptions? hybrid, bool letters = false)
        => new(m.Model, letters ? new LetterTokenizer(m.Config.VocabSize) : new TokenIdsTokenizer(m.Config.VocabSize),
            (cfg, size) => m.NewKv(size), mtpEnabled: false, hybridDrafts: hybrid);

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public async Task Qwen4Exp_Cpu_SuffixDrafts_EqualPlain_AndEngage(bool streaming, bool withAdapter)
    {
        using var a = LoadQwen4Exp("q1");
        using var b = LoadQwen4Exp("q2");
        using var adapter = withAdapter ? AdapterSpeculationCases.CpuQwen4Exp.Adapter(a.Config) as IDisposable : null;
        var ad = adapter as ILoraAdapter;
        string prompt = Csv(SpecCase.LookupPrompt(a.Config.VocabSize));
        var options = Greedy(48);

        var plain = (await Run(Q4Gen(a, null), prompt, options, streaming, ad)).Ids;
        var (hybrid, gen) = await Run(Q4Gen(b, new HybridDraftOptions(Forced: false, Suffix: true, MinSuffixMatch: 2)), prompt, options, streaming, ad);
        var planner = gen.LastDraftPlanner!;
        _out.WriteLine($"{(withAdapter ? "adapter" : "base")} plain=[{string.Join(",", plain)}] {planner.Describe()}");
        Assert.Equal(plain, hybrid);
        Assert.True(planner.SuffixRounds > 0, "the suffix source never drafted");
        if (withAdapter) Assert.True(planner.SuffixAccepted > 0, "no suffix draft was accepted");   // the adapter makes this fixture repeat itself; the base model's output only has bigram repeats
    }

    [Fact]
    public async Task Qwen4Exp_Cpu_ForcedOnly_KeepsPromptLookup_ForRoundsWithNoForcedRun()
    {
        // A forced-only planner has nothing to propose without a constraint: prompt lookup, also configured, must still draft those rounds.
        using var a = LoadQwen4Exp("pl1");
        using var b = LoadQwen4Exp("pl2");
        string prompt = Csv(SpecCase.LookupPrompt(a.Config.VocabSize));
        var options = Greedy(48);
        var lookup = new PromptLookupOptions(DraftTokens: 4, MaxNgram: 3, MinNgram: 1);

        var plain = (await Run(Q4Gen(a, null), prompt, options, false)).Ids;
        var gen = new TextGenerator(b.Model, new TokenIdsTokenizer(b.Config.VocabSize), (cfg, size) => b.NewKv(size), mtpEnabled: false,
            promptLookup: lookup, hybridDrafts: new HybridDraftOptions(Forced: true, Suffix: false));
        var response = gen.Generate(prompt, options);
        Assert.Equal(plain, response.GeneratedTokenIds);
        Assert.Equal(0, gen.LastDraftPlanner!.ForcedRounds);
        Assert.True(response.Timings.SpeculativeDraftTokens > 0, "prompt lookup drafted nothing: the forced-only planner displaced it");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Qwen4Exp_Cpu_ForcedDrafts_EqualPlain_AndTheConstraintStaysInStep(bool withAdapter)
    {
        const string pattern = "(abc[def]){5}";
        using var a = LoadQwen4Exp("c1");
        using var b = LoadQwen4Exp("c2");
        using var adapter = withAdapter ? AdapterSpeculationCases.CpuQwen4Exp.Adapter(a.Config) as IDisposable : null;
        var ad = adapter as ILoraAdapter;
        string prompt = Csv(SpecCase.Prompt(a.Config.VocabSize));
        var options = Greedy(40, new ResponseFormat.Regex { Pattern = pattern });

        var plain = (await Run(Q4Gen(a, null, letters: true), prompt, options, false, ad)).Ids;
        var (forced, gen) = await Run(Q4Gen(b, new HybridDraftOptions(Forced: true, Suffix: false), letters: true), prompt, options, false, ad);
        var planner = gen.LastDraftPlanner!;
        _out.WriteLine(planner.Describe());
        Assert.Equal(plain, forced);
        Assert.Matches("^" + pattern + "$", string.Concat(forced.Where(i => i != 11).Select(i => (char)('a' + i))));
        Assert.True(planner.ForcedAccepted > 0);
        Assert.Equal(planner.ForcedDrafted, planner.ForcedAccepted);
    }
}
