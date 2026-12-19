using DotLLM.Core.Lora;
using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Engine.PromptCache;
using DotLLM.Tests.Unit.Cuda;
using DotLLM.Tokenizers;
using Xunit;
using static DotLLM.Tests.Unit.Engine.PrefixCacheFailedRequestTests;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// #2359: a cached prefix computed under adapter A is never reused under adapter B or under the base model, and an adapter's KV is never filed in the dense prefix cache.
/// The cache is keyed by tokens only, so the engine keeps adapter requests out of it (both directions); the KV-cache owner binding is the second line of defence.
/// </summary>
public sealed class DenseKvAdapterPrefixCacheTests : IClassFixture<TinyQwen>
{
    private readonly TinyQwen _tiny;
    public DenseKvAdapterPrefixCacheTests(TinyQwen tiny) => _tiny = tiny;

    private sealed class Tok(int v) : ITokenizer
    {
        public int VocabSize => v;
        public int BosTokenId => 1;
        public int EosTokenId => -1;
        public int[] Encode(string text) => text.Split(',').Select(int.Parse).ToArray();
        public int CountTokens(string text) => Encode(text).Length;
        public string Decode(ReadOnlySpan<int> ids) => string.Join(",", ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool stripBosSpace) => Decode(ids);
        public string DecodeToken(int id) => id.ToString();
    }

    private static readonly int[] Prompt = Enumerable.Range(0, 20).Select(i => 2 + (i * 13 + 5) % (TinyQwen.Vocab - 2)).ToArray();
    private static string Text => string.Join(",", Prompt);
    private static InferenceOptions Opts() => new() { Temperature = 0f, MaxTokens = 4 };

    private (TextGenerator Gen, PrefixCache Prefix) Make()
    {
        var prefix = new PrefixCache(4, PrefixCachePolicy.Lru);
        return (new TextGenerator(_tiny.Model, new Tok(TinyQwen.Vocab), prefixCache: prefix, prefillChunkSize: 4), prefix);
    }

    private static DotLLM.Core.Lora.LoraAdapter Adapter(string name, int seed)
        => DenseSyntheticLoraAdapter.Build(name, seed, TinyQwen.Layers, TinyQwen.Hidden, TinyQwen.Heads * 16, TinyQwen.Kv * 16, TinyQwen.Ff);

    [Fact]
    public void AdapterPrefix_IsNeverFiled_NorReusedByBase_NorByAnotherAdapter()
    {
        using var a = Adapter("A", 21);
        using var b = Adapter("B", 22);
        var (gen, prefix) = Make();
        using var _ = prefix;

        gen.Generate(Text, Opts(), adapter: a);
        Assert.Equal(0, prefix.EntryCount);                                   // adapter KV is never filed

        Assert.Equal(0, gen.Generate(Text, Opts()).Timings.CachedTokenCount);   // base: nothing of A's to reuse
        Assert.Equal(1, prefix.EntryCount);                                   // the base request filed its own
        Assert.True(gen.Generate(Text, Opts()).Timings.CachedTokenCount > 0, "positive control: the base prefix is reused by base");

        // Under an adapter the base entry is not read (a hit would hand adapter A base K/V, which the owner guard would also refuse) and is not consumed or replaced.
        Assert.Equal(0, gen.Generate(Text, Opts(), adapter: a).Timings.CachedTokenCount);
        Assert.Equal(0, gen.Generate(Text, Opts(), adapter: b).Timings.CachedTokenCount);
        Assert.Equal(1, prefix.EntryCount);
        Assert.True(gen.Generate(Text, Opts()).Timings.CachedTokenCount > 0, "the base entry survived the adapter requests");
    }
}
