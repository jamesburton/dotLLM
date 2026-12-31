using System.Text;
using DotLLM.ChunkReuse.CodeCorpus;
using DotLLM.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>
/// Reproducible edge census (issue #1916, the lab's Task 19 census as a unit test): over a small checked-in sample corpus and the
/// tiny real byte-level BPE, count every edge between adjacent chunks of a file and require that none merges when the chunks are
/// shown back to back. The wire chunkers at their wire size (<c>symbol-512</c>, <c>lines-512</c>) and at small sizes that force
/// many more edges. The lab ran the same census on real code with real vocabularies; this one needs no model.
/// </summary>
public sealed class ChunkEdgeCensusTests(ITestOutputHelper log)
{
    /// <summary>Three small files in the shapes code has (members, blank-line runs, deep indentation, expression bodies) and one long generated file.</summary>
    private static IReadOnlyList<SourceFile> Corpus(bool crlf)
    {
        string[] texts = [Shapes, Service, Options, Generated()];
        string[] names = ["Shapes.cs", "Service.cs", "Options.cs", "Generated.cs"];
        return [.. texts.Select((t, i) => new SourceFile(names[i], crlf ? t.Replace("\n", "\r\n", StringComparison.Ordinal) : t))];
    }

    private static readonly string Shapes = """
        namespace Census;

        public abstract class Shape
        {
            public abstract double Area();

            public override string ToString() => $"{GetType().Name} {Area():F2}";
        }

        public sealed class Circle(double r) : Shape
        {
            public override double Area() => Math.PI * r * r;
        }


        public sealed class Rect(double w, double h) : Shape
        {
            public override double Area()
            {
                return w * h;
            }
        }

        """.ReplaceLineEndings("\n");

    private static readonly string Service = """
        using System.Collections.Generic;

        namespace Census;

        public sealed class Service
        {
            private readonly Dictionary<string, int> _hits = new();

            public int Hit(string key)
            {
                if (_hits.TryGetValue(key, out int n))
                {
                    _hits[key] = n + 1;
                    return n + 1;
                }

                _hits[key] = 1;
                return 1;
            }



            public IEnumerable<string> Keys()
            {
                foreach (string k in _hits.Keys)
                {
                    yield return k;
                }
            }
        }

        """.ReplaceLineEndings("\n");

    private static readonly string Options = """
        namespace Census;

        public sealed record Options
        {
            public int Retries { get; init; }
            public string? Name { get; init; }

            public bool Verbose { get; init; }
        }

        """.ReplaceLineEndings("\n");

    /// <summary>A file of 60 members, so a 512-token limit cuts it into several chunks whichever way the chunker cuts.</summary>
    private static string Generated()
    {
        var sb = new StringBuilder("namespace Census;\n\npublic static class Generated\n{\n");
        for (int i = 0; i < 60; i++)
        {
            sb.Append("    public static int M").Append(i).Append("(int a)\n    {\n");
            sb.Append("        int r = a + ").Append(i).Append(";\n");
            sb.Append("        return r * ").Append(i + 1).Append(";\n    }\n");
            sb.Append('\n', 1 + i % 3);
        }
        return sb.Append("}\n").ToString();
    }

    /// <summary>The unstable edges of a deliberately naive split: every line is a chunk (cut at every line start, whatever the tokenizer merges).</summary>
    internal static int NaiveLineSplitUnstableEdges(ITokenizer tok, string text)
    {
        var lines = new List<string>();
        for (int start = 0; start < text.Length;)
        {
            int end = text.IndexOf('\n', start);
            end = end < 0 ? text.Length : end + 1;
            lines.Add(text[start..end]);
            start = end;
        }
        int unstable = 0;
        for (int k = 0; k + 1 < lines.Count; k++)
            if (!ChunkBoundary.IsStable(tok, lines[k], lines[k + 1])) unstable++;
        return unstable;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Control_ANaiveSplitAtEveryLineStart_HasUnstableEdges_OnEachCensusFile(bool crlf)
    {
        // The census passes only if the corpus can fail: cut at every line start, the blank-line runs and the CRLF pairs merge
        // across the edge under this tokenizer. (Options.cs has one blank line; every file has at least one.)
        ITokenizer tok = TinyByteLevelBpe.Create();
        foreach (SourceFile f in Corpus(crlf))
        {
            int unstable = NaiveLineSplitUnstableEdges(tok, f.Text);
            log.WriteLine($"naive split {f.Path} crlf={crlf}: {unstable} unstable edges");
            Assert.True(unstable >= 1, $"{f.Path}: a naive split shows no unstable edge, so a census over it proves nothing");
        }
    }

    private (int Edges, int Unstable, int UnstableUnderNewlineJoin, int FilesWithEdges, int LeftChunksNotEndingInNewline) Census(ITokenizer tok, IChunker chunker, IReadOnlyList<SourceFile> files)
    {
        int edges = 0, unstable = 0, unstableJoin = 0, filesWithEdges = 0, notNewline = 0;
        foreach (SourceFile f in files)
        {
            if (chunker.Chunk(f).Count > 1) filesWithEdges++;
            IReadOnlyList<Chunk> chunks = chunker.Chunk(f);
            Assert.Equal(f.Text, string.Concat(chunks.Select(c => f.Text[c.StartOffset..c.EndOffset])));
            log.WriteLine($"{chunker.Name} {f.Path}: {chunks.Count} chunks, {chunks.Count(c => !c.WireEligible)} token slices");
            for (int k = 0; k + 1 < chunks.Count; k++)
            {
                string a = f.Text[chunks[k].StartOffset..chunks[k].EndOffset], b = f.Text[chunks[k + 1].StartOffset..chunks[k + 1].EndOffset];
                edges++;
                if (!a.EndsWith('\n')) notNewline++;
                if (!ChunkBoundary.IsStable(tok, a, b))
                {
                    unstable++;
                    log.WriteLine($"UNSTABLE {chunker.Name} {f.Path} edge {k}/{k + 1}");
                }
                if (!ChunkBoundary.IsStable(tok, a, b, "\n")) unstableJoin++; // the Anthropic inline join: documented as NOT safe (docs/CHUNK_CACHE.md, "A newline join is not safe")
            }
        }
        return (edges, unstable, unstableJoin, filesWithEdges, notNewline);
    }

    [Theory]
    [InlineData(false, 512)]
    [InlineData(true, 512)]
    [InlineData(false, 64)]
    [InlineData(true, 64)]
    public void EveryAdjacentEdge_OfBothWireChunkers_IsTokenStable(bool crlf, int limit)
    {
        ITokenizer tok = TinyByteLevelBpe.Create();
        IReadOnlyList<SourceFile> files = Corpus(crlf);
        foreach (IChunker chunker in new IChunker[] { new SymbolChunker(tok, limit), new LinesChunker(tok, limit) })
        {
            var (edges, unstable, join, filesWithEdges, notNewline) = Census(tok, chunker, files);
            log.WriteLine($"edges {chunker.Name} crlf={crlf} limit={limit}: {edges} boundaries in {filesWithEdges} files; token-unstable back to back {unstable}; unstable under newline join {join}");
            Assert.True(edges >= 5, $"{chunker.Name} produced {edges} edges: the census would pass vacuously");
            // At the wire size only the long generated file is cut by lines-512 (the small files fit in one chunk), so that guard is
            // per-file only where the small limit forces cuts in every file.
            if (limit == 64) Assert.True(filesWithEdges == files.Count, $"{chunker.Name} cut only {filesWithEdges} of {files.Count} files: one file alone would satisfy the guard");
            else Assert.True(filesWithEdges >= 1, $"{chunker.Name} cut no file");
            Assert.Equal(0, unstable);
            // Documented client join (docs/CHUNK_CACHE.md, "A newline join is not safe"): every chunk is whole lines, so each left-hand
            // chunk ends in a newline, and a "\n" inserted after it merges. The chunkers do not avoid this; they cannot (the merge only moves).
            Assert.Equal(0, notNewline);
            Assert.True(join >= 1, $"{chunker.Name}: no edge merges under the \"\\n\" join, but the docs say they do (a census that cannot see it is blind)");
            if (!crlf) Assert.Equal(edges, join); // LF: "\n" + "\n" is a newline run, so every edge merges
        }
    }

    [Fact]
    public void Control_ACutInsideANewlineRun_IsUnstableOnThisTokenizer()
    {
        // Control: cut the same files at a fixed character offset inside a newline run and the census must see it.
        ITokenizer tok = TinyByteLevelBpe.Create();
        var f = new SourceFile("c.cs", "class A\n{\n}\n\n\nclass B\n{\n}\n");
        int at = f.Text.IndexOf("\n\n\n", StringComparison.Ordinal) + 1; // inside the run of three newlines
        string a = f.Text[..at], b = f.Text[at..];
        Assert.False(ChunkBoundary.IsStable(tok, a, b));
    }
}
