using System.Globalization;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Engine;
using DotLLM.Engine.Speculation;
using DotLLM.Tokenizers;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Engine.RecurrentPrefixMtpHarness;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>Token i is the letter 'a' + i (ids above 25 are "&lt;i&gt;"); the end-of-sequence id is the last one.</summary>
internal sealed class LetterTokenizer(int vocab) : ITokenizer
{
    public int VocabSize => vocab;
    public int BosTokenId => 0;
    public int EosTokenId => vocab - 1;
    public string DecodeToken(int id) => id == vocab - 1 ? "<eos>" : id < 26 ? ((char)('a' + id)).ToString() : $"<{id}>";
    public int[] Encode(string text) => text.Split(',').Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray();
    public int CountTokens(string text) => Encode(text).Length;
    public string Decode(ReadOnlySpan<int> ids) => string.Concat(ids.ToArray().Select(DecodeToken));
    public string Decode(ReadOnlySpan<int> ids, bool stripBosSpace) => Decode(ids);
}

/// <summary>
/// Engine-level greedy identity of the planned (suffix automaton / grammar-forced) draft sources on a position-tracking recurrent host with no MTP head
/// (#2290), shared by the CPU, Vulkan and CUDA qwen4exp tests: the same generator and adapter with the sources on must emit exactly the plain greedy ids,
/// the source must have engaged, and rejected drafts must have been rolled back (the checkpoint / restore / replay under the adapter is what is being proven).
/// </summary>
internal static class HybridDraftChecks
{
    public static InferenceOptions Greedy(int max, ResponseFormat? format = null)
        => new() { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = max, ResponseFormat = format };

    public static async Task<(int[] Ids, TextGenerator Gen)> Run(TextGenerator gen, string prompt, InferenceOptions options, bool streaming, ILoraAdapter? adapter = null)
    {
        if (!streaming)
            return (gen.Generate(prompt, options, adapter: adapter).GeneratedTokenIds, gen);
        var ids = new List<int>();
        await foreach (var t in gen.GenerateStreamingTokensAsync(prompt, options, adapter: adapter)) ids.Add(t.TokenId);
        return ([.. ids], gen);
    }

    public static TextGenerator Gen(LoadedSpecModel m, HybridDraftOptions? hybrid, bool letters = false, PromptLookupOptions? lookup = null)
        => new(m.Model, letters ? new LetterTokenizer(m.Config.VocabSize) : new TokenIdsTokenizer(m.Config.VocabSize),
            (cfg, size) => m.NewKv(size), mtpEnabled: false, promptLookup: lookup, hybridDrafts: hybrid);

    /// <summary>Suffix-automaton drafts equal plain greedy decode (under the case's adapter when asked), engage, and are rejected at least once.</summary>
    public static async Task Suffix_EqualsPlain(string dir, SpecCase c, bool streaming, bool withAdapter, ITestOutputHelper output, bool requireAcceptedUnderAdapter = true)
    {
        using var a = c.Load(dir, "hs1");
        using var b = c.Load(dir, "hs2");
        using var adapter = withAdapter ? (IDisposable?)c.Adapter(a.Config) : null;
        var ad = adapter as ILoraAdapter;
        string prompt = Csv(SpecCase.LookupPrompt(a.Config.VocabSize));
        var options = Greedy(48);

        var plain = (await Run(Gen(a, null), prompt, options, streaming, ad)).Ids;
        var (hybrid, gen) = await Run(Gen(b, new HybridDraftOptions(Forced: false, Suffix: true, MinSuffixMatch: 2)), prompt, options, streaming, ad);
        var planner = gen.LastDraftPlanner!;
        output.WriteLine($"{c.Name} {(withAdapter ? "adapter" : "base")} streaming={streaming} plain=[{string.Join(",", plain)}]\nhybrid=[{string.Join(",", hybrid)}] {planner.Describe()} {AdapterSpeculationCases.FirstDivergence(plain, hybrid)}");
        Assert.True(plain.SequenceEqual(hybrid), $"{c.Name}: {AdapterSpeculationCases.FirstDivergence(plain, hybrid)}");
        Assert.True(planner.SuffixRounds > 0, "the suffix source never drafted");
        Assert.True(planner.SuffixDrafted > planner.SuffixAccepted, "no suffix draft was rejected: the rollback was not exercised");
        if (withAdapter && requireAcceptedUnderAdapter) Assert.True(planner.SuffixAccepted > 0, "no suffix draft was accepted");
    }

    /// <summary>Grammar-forced runs equal plain greedy decode, the output matches the regex, and the constraint stayed in step.</summary>
    public static async Task Forced_EqualsPlain(string dir, SpecCase c, bool withAdapter, ITestOutputHelper output)
    {
        const string pattern = "(abc[def]){5}";
        using var a = c.Load(dir, "hf1");
        using var b = c.Load(dir, "hf2");
        using var adapter = withAdapter ? (IDisposable?)c.Adapter(a.Config) : null;
        var ad = adapter as ILoraAdapter;
        string prompt = Csv(SpecCase.Prompt(a.Config.VocabSize));
        var options = Greedy(40, new ResponseFormat.Regex { Pattern = pattern });

        var plain = (await Run(Gen(a, null, letters: true), prompt, options, false, ad)).Ids;
        var (forced, gen) = await Run(Gen(b, new HybridDraftOptions(Forced: true, Suffix: false), letters: true), prompt, options, false, ad);
        var planner = gen.LastDraftPlanner!;
        output.WriteLine($"{c.Name} {(withAdapter ? "adapter" : "base")} {planner.Describe()}\nplain =[{string.Join(",", plain)}]\nforced=[{string.Join(",", forced)}]");
        Assert.True(plain.SequenceEqual(forced), $"{c.Name}: {AdapterSpeculationCases.FirstDivergence(plain, forced)}");
        Assert.Matches("^" + pattern + "$", string.Concat(forced.Where(i => i != a.Config.VocabSize - 1).Select(i => (char)('a' + i))));
        Assert.True(planner.ForcedAccepted > 0, "no forced draft was accepted");
        Assert.Equal(planner.ForcedDrafted, planner.ForcedAccepted);
    }

    /// <summary>
    /// Prompt lookup with the planned sources configured, a forced-only planner: the rounds with no forced run still use prompt lookup, and the result is plain greedy.
    /// </summary>
    public static async Task ForcedOnly_KeepsPromptLookup(string dir, SpecCase c, bool withAdapter, ITestOutputHelper output)
    {
        using var a = c.Load(dir, "hp1");
        using var b = c.Load(dir, "hp2");
        using var adapter = withAdapter ? (IDisposable?)c.Adapter(a.Config) : null;
        var ad = adapter as ILoraAdapter;
        string prompt = Csv(SpecCase.LookupPrompt(a.Config.VocabSize));
        var options = Greedy(48);
        var lookup = new PromptLookupOptions(DraftTokens: 4, MaxNgram: 3, MinNgram: 1);

        var plain = (await Run(Gen(a, null), prompt, options, false, ad)).Ids;
        var gen = Gen(b, new HybridDraftOptions(Forced: true, Suffix: false), lookup: lookup);
        var response = gen.Generate(prompt, options, adapter: ad);
        output.WriteLine($"{c.Name} drafts={response.Timings.SpeculativeDraftTokens} accepted={response.Timings.SpeculativeAcceptedTokens} {AdapterSpeculationCases.FirstDivergence(plain, response.GeneratedTokenIds)}");
        Assert.True(plain.SequenceEqual(response.GeneratedTokenIds), $"{c.Name}: {AdapterSpeculationCases.FirstDivergence(plain, response.GeneratedTokenIds)}");
        Assert.Equal(0, gen.LastDraftPlanner!.ForcedRounds);
        Assert.True(response.Timings.SpeculativeDraftTokens > 0, "prompt lookup drafted nothing");
        Assert.True(response.Timings.SpeculativeDraftTokens > response.Timings.SpeculativeAcceptedTokens, "no draft was rejected: the rollback was not exercised");
    }
}
