using DotLLM.ChunkCache;
using DotLLM.ChunkReuse;
using DotLLM.ChunkReuse.CodeCorpus;
using DotLLM.ChunkReuse.Store;
using DotLLM.Server.ChunkCache;
using Xunit;

namespace DotLLM.Tests.Unit.Server.ChunkCache;

/// <summary>
/// The server and the <c>chunkcache</c> CLI agree (Phase I Task 13): a CLI-built store is a hit for the server, and both derive
/// the same identity from one GGUF. Moved out of <see cref="ChunkCachePipelineTests"/> (whose fixture and helpers it uses)
/// because it references the CLI, which ships after the server PRs.
/// </summary>
public sealed class ChunkCacheCliServerTests : IClassFixture<ChunkCachePipelineTests.Fixture>
{
    private readonly ChunkCachePipelineTests.Fixture _fx;

    public ChunkCacheCliServerTests(ChunkCachePipelineTests.Fixture fx) => _fx = fx;

    private ChunkCachePipelineTests.Run Apply(string body, IChunkStore? store = null) =>
        ChunkCachePipelineTests.Apply(body, _fx.Tok, _fx.Template, _fx.Identity, store);

    private static string Body((string Role, string Content)[] messages, string policy, (int Message, string Text)[] spans) =>
        ChunkCachePipelineTests.Body(messages, policy, spans);

    private static DotLLM.Server.Models.ChunkCacheReportDto Report(ChunkCachePlan plan) => ChunkCachePipelineTests.Report(plan);

    /// <summary>
    /// Ruling 21: a chunk containing <c>&lt;think&gt;</c>, built into a store by the <c>chunkcache</c> CLI from a source tree
    /// with the same GGUF, is a hit for the server: the CLI's index loads under the server's identity (same producer), the
    /// server's key for the span equals the index's key, and <c>shadow</c> finds the entry.
    /// </summary>
    [Fact]
    public void ShadowKey_ChunkWithThinkTag_HitsStoreEntryFromCli()
    {
        string tree = _fx.NewDir("tree");
        string source = """
            namespace Demo;

            /// <summary>Reasoning tags.</summary>
            public static class Tags
            {
                /// <summary>The model writes <think> before it reasons, then </think>.</summary>
                public const string Open = "<think>";
            }

            """.Replace("\r\n", "\n", StringComparison.Ordinal);
        Directory.CreateDirectory(Path.Combine(tree, "src"));
        File.WriteAllText(Path.Combine(tree, "src", "Tags.cs"), source);
        string store = _fx.NewDir("clistore");
        var o = new StringWriter();
        var e = new StringWriter();
        Assert.True(0 == ChunkCacheCli.Run(["build", "--model", _fx.ModelPath, "--store", store, "--directory", tree, "--json"], o, e, _fx.Scratch), e.ToString());

        var index = ChunkIndex.Load(Directory.GetFiles(store, "index-*.json").Single(), ids => _fx.Identity.KeyOf(ids, ChunkNamespace.Default));
        Assert.Null(index.LoadNote); // the CLI's producer identity is the server's
        var chunk = index.ChunksOf("src/Tags.cs").First(c => source[c.StartOffset..c.EndOffset].Contains("<think>", StringComparison.Ordinal));
        string text = source[chunk.StartOffset..chunk.EndOffset];
        int[] ids = ChunkTokenization.Encode(_fx.Tok, text);
        Assert.DoesNotContain(_fx.Tok.EncodeRaw("<think>").Single(), ids); // plain text, as on the chat path
        Assert.Equal(chunk.KeyHex, _fx.Identity.KeyOf(ids, ChunkNamespace.Default).Hex);

        string user = "Look:\n" + text + "\nWhy?";
        var run = Apply(Body([("user", user)], "shadow", [(0, text)]), new FileChunkStore(store));
        var planned = Assert.Single(run.Plan.Spans);
        Assert.True(planned.Hit);
        Assert.Equal(1, Report(run.Plan).Chunks.Hit);
    }

    /// <summary>
    /// Review S4: the server keys exactly as the <c>chunkcache</c> CLI for the same GGUF: the CLI's own model handle has the
    /// same quantisation label (one shared helper) and fingerprint as the server identity.
    /// </summary>
    [Fact]
    public void ServerIdentity_EqualsCliModelHandle()
    {
        using var handle = ModelHandle.Open(new CliContext(TextWriter.Null, TextWriter.Null, _fx.Scratch), _fx.ModelPath, fullHash: false, threads: 1);
        Assert.Equal(GgufIdentity.QuantizationLabel(_fx.Gguf.Metadata), handle.Quant);
        Assert.Equal(handle.Quant, _fx.Identity.Quantization);
        Assert.Equal(handle.ModelId, _fx.Identity.ModelId);
        Assert.Equal(handle.TokenizerId, _fx.Identity.TokenizerId);
        Assert.Equal(handle.Fingerprint, _fx.Identity.Fingerprint);
        Assert.Equal(handle.Producer, _fx.Identity.KeyOf([], ChunkNamespace.Default).Hex);
    }
}
