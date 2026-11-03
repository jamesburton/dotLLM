using DotLLM.ChunkReuse.CodeCorpus;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>
/// Research (fork only): the cross-file task generator (semantic resolution of a masked call site's callee to the chunk
/// holding its definition), the task validity filter and the model-backed task scorer on the synthetic dense <c>qwen3</c>
/// GGUF. Split out of <see cref="CorpusTests"/> (chunker and corpus tests, upstream) because the generator lives in
/// DotLLM.ChunkReuse.Research.
/// </summary>
public sealed class CrossFileTaskTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-crossfile-" + Guid.NewGuid().ToString("N"));

    public CrossFileTaskTests() => Directory.CreateDirectory(_scratch);

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); }
        catch (IOException) { /* best effort: a still-mapped file on Windows */ }
        catch (UnauthorizedAccessException) { }
    }

    private static string Text(Chunk c) => CorpusTests.Text(c);

    private static string Sample(string name) => CorpusTests.Sample(name);

    // ---------------------------------------------------------------------------------------------------------------
    // Cross-file task generator
    // ---------------------------------------------------------------------------------------------------------------

    private static readonly (string Path, string Text)[] TaskRepo =
    [
        ("Lib/MathUtil.cs",
            "namespace Lib;\n\npublic static class MathUtil\n{\n    public static int Add(int a, int b) => a + b;\n\n" +
            "    public static int Twice(int v)\n    {\n        return Add(v, v);\n    }\n}\n"),
        ("Lib/Text.cs",
            "namespace Lib;\n\npublic static class Text\n{\n    public static string Pad(string s, int width)\n    {\n" +
            "        return s.PadLeft(width);\n    }\n\n    public static string Upper(string s) => s.ToUpperInvariant();\n}\n"),
        ("App/Program.cs",
            "using Lib;\n\nnamespace App;\n\npublic class Calc\n{\n    public int Run(int seed)\n    {\n" +
            "        var x = MathUtil.Add(seed, 2);\n        var y = MathUtil.Twice(x);\n        return x + y;\n    }\n\n" +
            "    public string Show(int v)\n    {\n        string s = Text.Pad(v.ToString(), 8);\n        return Text.Upper(s);\n    }\n}\n"),
        ("App/More.cs",
            "using Lib;\n\nnamespace App;\n\npublic class More\n{\n    public int Go() => MathUtil.Add(40, 2);\n\n" +
            "    public string Name() => Text.Upper(\"name\");\n}\n"),
        ("Filler/F1.cs",
            "namespace Filler;\n\npublic class F1\n{\n    public int Alpha() => 1;\n\n    public int Beta() => 2;\n}\n"),
        ("Filler/F2.cs",
            "namespace Filler;\n\npublic class F2\n{\n    public int Gamma() => 3;\n\n    public int Delta() => 4;\n}\n"),
    ];

    private static Corpus BuildCorpus((string Path, string Text)[] files) =>
        new(files.Select(f => new SourceFile(f.Path, f.Text)), new SymbolChunker(new CharTokenizer(), 4096), new CharTokenizer());

    private static TaskGeneratorOptions SmallOptions => new()
    {
        ContextTokens = 100_000, ContinuationTokens = 24, PrefixTokens = 120, TasksPerContext = 1,
    };

    [Fact]
    public void TaskGenerator_RequiredChunkContainsDefinitionOfMaskedSymbol()
    {
        Corpus corpus = BuildCorpus(TaskRepo);
        IReadOnlyList<CodeTask> tasks = new CrossFileTaskGenerator(SmallOptions).Generate(corpus, count: 100, seed: 1);

        // Cross-file call sites: Add x2, Twice, Pad, Upper x2. The same-file call Add(v, v) inside Twice and the BCL calls
        // (PadLeft, ToString, ToUpperInvariant) are never tasks.
        Assert.True(tasks.Count == 6, Describe(tasks) + "\n" + new CrossFileTaskGenerator(SmallOptions).CountCallSites(corpus));
        var defs = new Dictionary<string, (string File, string Decl)>
        {
            ["Add"] = ("Lib/MathUtil.cs", "public static int Add(int a, int b)"),
            ["Twice"] = ("Lib/MathUtil.cs", "public static int Twice(int v)"),
            ["Pad"] = ("Lib/Text.cs", "public static string Pad(string s, int width)"),
            ["Upper"] = ("Lib/Text.cs", "public static string Upper(string s)"),
        };
        foreach (CodeTask t in tasks)
        {
            string callee = t.MaskedText[..t.MaskedText.IndexOf('(')];
            (string file, string decl) = defs[callee];
            Chunk req = Assert.Single(t.RequiredChunks);
            Assert.Equal(file, req.FilePath);
            Assert.Contains(decl, Text(req));
            Assert.NotEqual(t.CallSitePath, req.FilePath);
            // The other method of the same file is a different chunk: the required chunk is the definition, not the file.
            foreach (var (other, (ofile, odecl)) in defs)
                if (other != callee && ofile == file) Assert.DoesNotContain(odecl, Text(req));

            // Masked region: the prefix stops right before the callee name; the continuation starts with the call text.
            Assert.EndsWith(".", t.Prefix);
            Assert.StartsWith(t.MaskedText, t.ExpectedContinuation);
            string source = TaskRepo.Single(f => f.Path == t.CallSitePath).Text;
            string prefixBody = t.Prefix[(t.Prefix.IndexOf('\n') + 1)..];          // after the "// path" header line
            Assert.Contains(prefixBody + t.MaskedText, source);
            // File offsets of the query text and the mask.
            Assert.Equal(prefixBody, source[t.PrefixStartOffset..t.MaskStartOffset]);
            Assert.Equal(t.MaskedText, source.Substring(t.MaskStartOffset, t.MaskedText.Length));
            Assert.Equal(t.PrefixTokenIds.Length, t.MaskTokenOffset);
            Assert.Equal(t.MaskedText.Length, t.MaskTokenCount);                   // char tokenizer: one token per char
            Assert.Equal(t.ExpectedContinuation, new CharTokenizer().Decode(t.ContinuationTokenIds));
            Assert.True(t.ContinuationTokenIds.Length <= 24);

            // No context chunk comes from the call-site file (the answer would leak), none repeats the masked call.
            Assert.All(t.DistractorChunks, d => Assert.NotEqual(t.CallSitePath, d.FilePath));
            Assert.All(t.DistractorChunks, d => Assert.DoesNotContain(t.MaskedText, Text(d)));
            Assert.DoesNotContain(t.DistractorChunks, d => d.Id == req.Id);
        }
    }

    [Fact]
    public void TaskGenerator_MaskStartsOnANaturalTokenBoundary()
    {
        // The tokenizer glues '.' to a following letter (as Qwen's pre-tokenizer does with ".Add"). Splitting the query at the
        // callee name would give "." + "A" ids, which the joint text never tokenises to; the boundary must move before the dot.
        var tok = new DotMergingTokenizer();
        var corpus = new Corpus(TaskRepo.Select(f => new SourceFile(f.Path, f.Text)), new SymbolChunker(tok, 4096), tok);
        IReadOnlyList<CodeTask> tasks = new CrossFileTaskGenerator(SmallOptions).Generate(corpus, 100, seed: 1);

        Assert.Equal(6, tasks.Count);
        foreach (CodeTask t in tasks)
        {
            Assert.StartsWith(".", t.MaskedText);
            Assert.False(t.Prefix.EndsWith('.'), t.Prefix);
            string source = TaskRepo.Single(f => f.Path == t.CallSitePath).Text;
            Assert.Equal(t.Prefix[(t.Prefix.IndexOf('\n') + 1)..], source[t.PrefixStartOffset..t.MaskStartOffset]);
            Assert.Equal('.', source[t.MaskStartOffset]);
            int[] joint = tok.Encode(t.Prefix + t.ExpectedContinuation);
            Assert.Equal([.. t.PrefixTokenIds, .. t.ContinuationTokenIds], joint);
            Assert.Equal(t.MaskedText, tok.Decode(t.ContinuationTokenIds.AsSpan(0, t.MaskTokenCount))[..t.MaskedText.Length]);
        }
    }

    [Fact]
    public void TaskGenerator_SameSeed_SameTasks()
    {
        IReadOnlyList<CodeTask> a = new CrossFileTaskGenerator(SmallOptions).Generate(BuildCorpus(TaskRepo), 5, seed: 3);
        IReadOnlyList<CodeTask> b = new CrossFileTaskGenerator(SmallOptions).Generate(BuildCorpus(TaskRepo), 5, seed: 3);
        IReadOnlyList<CodeTask> c = new CrossFileTaskGenerator(SmallOptions).Generate(BuildCorpus(TaskRepo), 5, seed: 4);

        Assert.Equal(5, a.Count);
        Assert.Equal(Describe(a), Describe(b));
        Assert.NotEqual(Describe(a), Describe(c));
    }

    [Fact]
    public void TaskGenerator_DuplicateNamesInDifferentNamespaces_ResolvesSemantically()
    {
        (string, string)[] repo =
        [
            ("A/Util.cs", "namespace A;\n\npublic static class Util\n{\n    public static string Format(int v) => \"A\" + v;\n}\n"),
            ("B/Util.cs", "namespace B;\n\npublic static class Util\n{\n    public static string Format(int v) => \"B\" + v;\n}\n"),
            ("C/Use.cs", "using B;\n\nnamespace C;\n\npublic class Use\n{\n    public string F() => Util.Format(3);\n}\n"),
        ];
        IReadOnlyList<CodeTask> tasks = new CrossFileTaskGenerator(SmallOptions).Generate(BuildCorpus(repo), 10, seed: 0);

        CodeTask t = Assert.Single(tasks);
        Assert.Equal("Format(3)", t.MaskedText);
        Assert.Equal("B/Util.cs", Assert.Single(t.RequiredChunks).FilePath);
        // A's same-named definition would make the task ambiguous; it is not offered as a distractor.
        Assert.DoesNotContain(t.DistractorChunks, d => d.FilePath == "A/Util.cs");
    }

    [Fact]
    public void TaskGenerator_UnresolvedSymbolsAreSkipped()
    {
        (string, string)[] repo =
        [
            ("Lib/Known.cs", "namespace Lib;\n\npublic static class Known\n{\n    public static int Run(int v) => v;\n}\n"),
            // JsonConvert is not in the corpus or the BCL; Missing.Call does not exist; Ambig is ambiguous between two
            // namespaces brought in by usings; Over.Call(null) is an ambiguous overload (two candidate symbols, neither may be
            // guessed); the delegate call has no source definition. Only Known.Run is a task.
            ("Lib/Ambig1.cs", "namespace X1;\n\npublic static class Ambig\n{\n    public static int Go() => 1;\n}\n"),
            ("Lib/Ambig2.cs", "namespace X2;\n\npublic static class Ambig\n{\n    public static int Go() => 2;\n}\n"),
            ("Lib/Over.cs", "namespace Lib;\n\npublic static class Over\n{\n    public static int Call(string s) => 1;\n\n" +
                "    public static int Call(int[] a) => 2;\n}\n"),
            ("App/Use.cs",
                "using Lib;\nusing X1;\nusing X2;\n\nnamespace App;\n\npublic class Use\n{\n    public void G(System.Func<int> f)\n    {\n" +
                "        Newtonsoft.Json.JsonConvert.SerializeObject(1);\n        Missing.Call(2);\n        Ambig.Go();\n        Over.Call(null);\n" +
                "        f();\n        Known.Run(5);\n    }\n}\n"),
        ];
        Corpus corpus = BuildCorpus(repo);
        IReadOnlyList<CodeTask> tasks = new CrossFileTaskGenerator(SmallOptions).Generate(corpus, 10, seed: 0);

        CodeTask t = Assert.Single(tasks);
        Assert.Equal("Run(5)", t.MaskedText);
        Assert.Equal("Lib/Known.cs", Assert.Single(t.RequiredChunks).FilePath);
        CallSiteCounts counts = new CrossFileTaskGenerator(SmallOptions).CountCallSites(corpus);
        Assert.Equal(1, counts.CrossFile);
        Assert.Equal(4, counts.Unresolved); // JsonConvert, Missing, Ambig, Over (f() resolves to the BCL delegate Invoke)
    }

    [Fact]
    public void TaskGenerator_PartialClass_RequiredChunkIsInTheOtherPartsFile()
    {
        string[] parts = Sample("partial").Split("//--split--\n");
        IReadOnlyList<CodeTask> tasks = new CrossFileTaskGenerator(SmallOptions)
            .Generate(BuildCorpus([("P/P1.cs", parts[0]), ("P/P2.cs", parts[1])]), 10, seed: 0);

        CodeTask t = Assert.Single(tasks); // Use() calls Compute (other file); Helper's call to Compute is same-file
        Assert.Equal("Compute(5)", t.MaskedText);
        Chunk req = Assert.Single(t.RequiredChunks);
        Assert.Equal("P/P1.cs", req.FilePath);
        Assert.Contains("public int Compute(int x)", Text(req));
    }

    [Fact]
    public void TaskGenerator_PlansFor_KeepsTheNamedTasks_VariesDistractorsBySeed_AcrossChunkers()
    {
        // E4 re-samples contexts around a fixed task set: the same call sites (ids are seed- and chunker-independent), grouped
        // by required chunk, with seeded distractors and order.
        Corpus corpus = BuildCorpus(TaskRepo);
        var options = SmallOptions with { TasksPerContext = 4, ContextTokens = 260 };
        var gen = new CrossFileTaskGenerator(options);
        CodeTask[] all = gen.Generate(corpus, 100, seed: 1).ToArray();
        Assert.Equal(6, all.Length);
        string[] wanted = all.Where(t => !t.MaskedText.StartsWith("Pad", StringComparison.Ordinal)).Select(t => t.Id).Append("nope.cs:1:1").ToArray();

        IReadOnlyList<CodeContextPlan> a = gen.GeneratePlansFor(corpus, wanted, seed: 5);
        IReadOnlyList<CodeContextPlan> b = gen.GeneratePlansFor(corpus, wanted, seed: 5);
        Assert.Equal(wanted[..^1].Order(StringComparer.Ordinal), a.SelectMany(p => p.Tasks).Select(t => t.Id).Order(StringComparer.Ordinal));
        Assert.Equal(a.Select(p => string.Join('|', p.Chunks.Select(c => c.Id))), b.Select(p => string.Join('|', p.Chunks.Select(c => c.Id))));
        foreach (CodeContextPlan p in a)
        {
            string[] required = p.Tasks[0].RequiredChunks.Select(c => c.Id).ToArray();
            Assert.All(p.Tasks, t => Assert.Equal(required, t.RequiredChunks.Select(c => c.Id).ToArray()));
            Assert.All(required, r => Assert.Contains(p.Chunks, c => c.Id == r));
            Assert.True(p.ContextTokenIds.Length <= 260);
            Assert.True(p.Tasks.Count <= 4);
            var callFiles = p.Tasks.Select(t => t.CallSitePath).ToHashSet();
            Assert.DoesNotContain(p.Chunks, c => callFiles.Contains(c.FilePath));
            CodeTask same = all.Single(t => t.Id == p.Tasks[0].Id);
            Assert.Equal(same.PrefixTokenIds, p.Tasks[0].PrefixTokenIds);
            Assert.Equal(same.MaskedText, p.Tasks[0].MaskedText);
        }
        // One task per context: every named task gets its own plan, none repeated.
        IReadOnlyList<CodeContextPlan> single = new CrossFileTaskGenerator(options with { TasksPerContext = 1 }).GeneratePlansFor(corpus, wanted, seed: 5);
        Assert.Equal(5, single.Count);
        Assert.All(single, p => Assert.Single(p.Tasks));
        Assert.Equal(5, single.Select(p => p.Tasks[0].Id).Distinct().Count());
        // Add's two call sites share one plan (one required chunk).
        Assert.Contains(a, p => p.Tasks.Count == 2 && p.Tasks.All(t => t.MaskedText.StartsWith("Add(", StringComparison.Ordinal)));
        // Another seed keeps the tasks and required chunks but samples other distractors or another order.
        IReadOnlyList<CodeContextPlan> c = gen.GeneratePlansFor(corpus, wanted, seed: 6);
        Assert.Equal(a.Select(p => string.Join('|', p.Tasks.Select(t => t.Id))), c.Select(p => string.Join('|', p.Tasks.Select(t => t.Id))));
        Assert.NotEqual(a.Select(p => string.Join('|', p.Chunks.Select(x => x.Id))), c.Select(p => string.Join('|', p.Chunks.Select(x => x.Id))));

        // The fixed-size chunker finds the same call sites; their required chunk is the fixed chunk holding the declaration.
        var tok = new CharTokenizer();
        var fixedCorpus = new Corpus(TaskRepo.Select(f => new SourceFile(f.Path, f.Text)), new FixedSizeChunker(tok, 64), tok);
        IReadOnlyList<CodeContextPlan> f = new CrossFileTaskGenerator(options).GeneratePlansFor(fixedCorpus, wanted, seed: 5);
        Assert.Equal(wanted[..^1].Order(StringComparer.Ordinal), f.SelectMany(p => p.Tasks).Select(t => t.Id).Order(StringComparer.Ordinal));
        foreach (CodeTask t in f.SelectMany(p => p.Tasks))
        {
            Chunk req = Assert.Single(t.RequiredChunks);
            string name = t.MaskedText.TrimStart('.')[..t.MaskedText.TrimStart('.').IndexOf('(')];
            string text = TaskRepo.Single(x => x.Path == req.FilePath).Text;
            int decl = text.IndexOf(" " + name + "(", StringComparison.Ordinal) + 1;
            Assert.InRange(decl, req.StartOffset, req.EndOffset - 1);
            Assert.True(req.TokenIds.Length <= 64);
        }
    }

    [Fact]
    public void TaskGenerator_Plans_ShareOneRequiredChunk_ContextFitsBudget_AndExcludesCallSiteFiles()
    {
        Corpus corpus = BuildCorpus(TaskRepo);
        var options = SmallOptions with { TasksPerContext = 4, ContextTokens = 400 };
        IReadOnlyList<CodeContextPlan> plans = new CrossFileTaskGenerator(options).GeneratePlans(corpus, taskCount: 6, seed: 2);

        Assert.Equal(6, plans.Sum(p => p.Tasks.Count));
        foreach (CodeContextPlan p in plans)
        {
            Assert.True(p.ContextTokenIds.Length <= 400);
            Assert.Equal(p.Chunks.SelectMany(c => c.TokenIds).ToArray(), p.ContextTokenIds);
            string[] required = p.Tasks[0].RequiredChunks.Select(c => c.Id).ToArray();
            Assert.All(p.Tasks, t => Assert.Equal(required, t.RequiredChunks.Select(c => c.Id).ToArray()));
            Assert.All(p.Tasks, t => Assert.Equal(
                p.Chunks.Select(c => c.Id).Where(id => !required.Contains(id)).Order(StringComparer.Ordinal),
                t.DistractorChunks.Select(c => c.Id).Order(StringComparer.Ordinal)));
            var callFiles = p.Tasks.Select(t => t.CallSitePath).ToHashSet();
            Assert.DoesNotContain(p.Chunks, c => callFiles.Contains(c.FilePath));
            Assert.Equal(p.Chunks.Where(c => !required.Contains(c.Id)).SelectMany(c => c.TokenIds).ToArray(), p.ContextWithoutRequired);
        }
        // Add has two cross-file call sites in different files; with 4 tasks per context they share one plan.
        Assert.Contains(plans, p => p.Tasks.Count == 2 && p.Tasks.All(t => t.MaskedText.StartsWith("Add(", StringComparison.Ordinal)));
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Validity filter
    // ---------------------------------------------------------------------------------------------------------------

    [Fact]
    public void TaskValidator_KeepsOnlyTasksSolvedWithRequiredChunk_NotWithout_ByMargin()
    {
        var req = new Chunk("R.cs", 1, 1, [7, 7]);
        var d1 = new Chunk("D1.cs", 1, 1, [1]);
        var d2 = new Chunk("D2.cs", 1, 1, [2, 3]);
        double m = Math.Log(2);
        // (with: EM, mask NLL) / (without: EM, mask NLL), expected keep, expected reason
        var cases = new (bool EmW, double NllW, bool EmO, double NllO, bool Keep, string Reason)[]
        {
            (true, 1.0, false, 3.0, true, "kept"),
            (false, 1.0, false, 5.0, false, "reference-fails"),
            (true, 0.5, true, 4.0, false, "solved-without"),
            (true, 1.0, false, 1.3, false, "below-margin"),
            (true, 1.0, false, 1.0 + m, true, "kept"),
            (true, 2.0, false, 1.0, false, "below-margin"),
        };
        var tasks = cases.Select((c, i) => new CodeTask($"p{i}", "c", [req], [d1, d2])
        {
            Id = "t" + i, PrefixTokenIds = [10 + i], ContinuationTokenIds = [20, 21], MaskTokenCount = 2,
        }).ToList();
        var plan = new CodeContextPlan(0, [d2, req, d1], tasks);
        var scorer = new StubScorer(plan, cases.Select(c => (new TaskScore(c.NllW, c.NllW, c.EmW, 2, c.EmW ? 2 : 0),
                                                              new TaskScore(c.NllO, c.NllO, c.EmO, 2, c.EmO ? 2 : 0))).ToArray());

        IReadOnlyList<TaskValidation> v = new TaskValidator(scorer, marginNats: m).Validate(plan);

        Assert.Equal(cases.Select(c => c.Keep), v.Select(x => x.Keep));
        Assert.Equal(cases.Select(c => c.Reason), v.Select(x => x.Reason));
        Assert.Equal(2, scorer.Calls); // one WITH pass and one WITHOUT pass for the whole plan
        Assert.Equal(cases[0].NllO - cases[0].NllW, v[0].NllGain, 12);
    }

    [Fact]
    public void ModelTaskScorer_NllAndExactMatch_EqualSingleStepForwards()
    {
        string path = Path.Combine(_scratch, "qwen3.gguf");
        File.WriteAllBytes(path, SyntheticDenseGguf.Build("qwen3"));
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = TransformerModel.LoadFromGguf(gguf, config, ThreadingConfig.SingleThreaded);
        var geometry = KvGeometry.FromConfig(config, compactSlidingWindows: false);

        int[] context = [3, 17, 5, 29, 11, 40, 8, 22, 1, 35];
        int[] prefixA = [12, 7, 44];
        int[] prefixB = [31, 26];
        // Query A's continuation is the model's own greedy continuation (exact match must be true); B's is arbitrary.
        int[] contA = Greedy(model, geometry, [.. context, .. prefixA], 5);
        int[] contB = [9, 14, 38, 0, 45];
        var scorer = new ModelTaskScorer(model, cap => new SimpleKvCache(geometry, cap), prefillBlock: 4);

        IReadOnlyList<TaskScore> scores = scorer.Score(context,
            [new TaskQuery(prefixA, contA, MaskTokens: 3), new TaskQuery(prefixB, contB, MaskTokens: 4)]);

        foreach (var (prefix, cont, mask, s) in new[] { (prefixA, contA, 3, scores[0]), (prefixB, contB, 4, scores[1]) })
        {
            double[] nll = SingleStepNll(model, geometry, [.. context, .. prefix], cont, out bool[] argmaxHit);
            Assert.Equal(nll.Take(mask).Sum(), s.MaskNll, 4);
            Assert.Equal(nll.Sum(), s.ContinuationNll, 4);
            Assert.Equal(argmaxHit.Take(mask).All(h => h), s.MaskExactMatch);
            Assert.Equal(argmaxHit.TakeWhile(h => h).Count(), s.GreedyMatchedTokens);
        }
        Assert.True(scores[0].MaskExactMatch);
        Assert.False(scores[1].MaskExactMatch);
    }

    private static string Describe(IReadOnlyList<CodeTask> tasks) => string.Join("\n", tasks.Select(t =>
        $"{t.Id}|{t.Prefix}|{t.ExpectedContinuation}|{string.Join(',', t.RequiredChunks.Select(c => c.Id))}|" +
        $"{string.Join(',', t.DistractorChunks.Select(c => c.Id))}"));

    private static int[] Greedy(TransformerModel model, KvGeometry geometry, int[] ids, int n)
    {
        using var cache = new SimpleKvCache(geometry, SyntheticDenseGguf.Context);
        var result = new int[n];
        float[] last = Forward(model, cache, ids, 0);
        int pos = ids.Length;
        for (int i = 0; i < n; i++)
        {
            result[i] = ArgMax(last);
            last = Forward(model, cache, [result[i]], pos++);
        }
        return result;
    }

    private static double[] SingleStepNll(TransformerModel model, KvGeometry geometry, int[] ids, int[] cont, out bool[] argmaxHit)
    {
        using var cache = new SimpleKvCache(geometry, SyntheticDenseGguf.Context);
        var nll = new double[cont.Length];
        argmaxHit = new bool[cont.Length];
        float[] last = [];
        for (int i = 0; i < ids.Length; i++) last = Forward(model, cache, [ids[i]], i);
        int pos = ids.Length;
        for (int j = 0; j < cont.Length; j++)
        {
            double max = last.Max();
            double lse = max + Math.Log(last.Sum(v => Math.Exp(v - max)));
            nll[j] = lse - last[cont[j]];
            argmaxHit[j] = ArgMax(last) == cont[j];
            last = Forward(model, cache, [cont[j]], pos++);
        }
        return nll;
    }

    private static unsafe float[] Forward(TransformerModel model, SimpleKvCache cache, int[] ids, int firstPos)
    {
        int[] positions = Enumerable.Range(firstPos, ids.Length).ToArray();
        using var logits = model.Forward(ids, positions, -1, cache, lastTokenLogitsOnly: true);
        int vocab = logits.Shape[1];
        return new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(logits.Shape[0] - 1) * vocab, vocab).ToArray();
    }

    private static int ArgMax(float[] row)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++) if (row[i] > row[best]) best = i;
        return best;
    }

    /// <summary>Char tokenizer that merges '.' + letter into one token (id 0x20000 + letter).</summary>
    private sealed class DotMergingTokenizer : ITokenizer
    {
        public int[] Encode(string text)
        {
            var ids = new List<int>(text.Length);
            for (int i = 0; i < text.Length; i++)
            {
                if (text[i] == '.' && i + 1 < text.Length && char.IsLetter(text[i + 1])) ids.Add(0x20000 + text[++i]);
                else ids.Add(text[i]);
            }
            return ids.ToArray();
        }
        public string Decode(ReadOnlySpan<int> tokenIds)
        {
            var sb = new System.Text.StringBuilder();
            foreach (int id in tokenIds)
            {
                if (id >= 0x20000) sb.Append('.').Append((char)(id - 0x20000));
                else sb.Append((char)id);
            }
            return sb.ToString();
        }
        public string DecodeToken(int tokenId) => Decode([tokenId]);
        public int BosTokenId => -1;
        public int EosTokenId => -1;
        public int VocabSize => 0x30000;
        public int CountTokens(string text) => Encode(text).Length;
    }

    /// <summary>Returns planted scores: the first call must be the full context (WITH), the second the context without R.</summary>
    private sealed class StubScorer(CodeContextPlan plan, (TaskScore With, TaskScore Without)[] planted) : ITaskScorer
    {
        public int Calls { get; private set; }

        public IReadOnlyList<TaskScore> Score(ReadOnlySpan<int> context, IReadOnlyList<TaskQuery> queries)
        {
            Calls++;
            Assert.Equal(plan.Tasks.Count, queries.Count);
            for (int i = 0; i < queries.Count; i++)
            {
                Assert.Equal(plan.Tasks[i].PrefixTokenIds, queries[i].Prefix);
                Assert.Equal(plan.Tasks[i].ContinuationTokenIds, queries[i].Continuation);
                Assert.Equal(plan.Tasks[i].MaskTokenCount, queries[i].MaskTokens);
            }
            bool with = context.SequenceEqual(plan.ContextTokenIds);
            bool without = context.SequenceEqual(plan.ContextWithoutRequired);
            Assert.True(with ^ without, "scorer got neither the full context nor the context without the required chunks");
            return planted.Select(p => with ? p.With : p.Without).ToArray();
        }
    }
}
