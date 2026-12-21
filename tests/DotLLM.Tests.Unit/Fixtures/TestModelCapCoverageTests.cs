using System.Text.RegularExpressions;
using Xunit;

namespace DotLLM.Tests.Unit.Fixtures;

/// <summary>
/// #2450: a source scan so a NEW test that finds a model on its own (an environment variable naming a GGUF,
/// or a path into a model cache) cannot silently bypass <c>DOTLLM_TEST_MAX_MODEL_GB</c>. A test file that
/// shows any model-location signal must route through <c>TestFixtureResolver</c> or <c>TestModelSizeCap</c>
/// (<c>EnvPath</c> / <c>Gate</c> / <c>SkipIfOver</c>), or be listed in <see cref="AllowList"/> with its reason.
/// </summary>
public sealed class TestModelCapCoverageTests
{
    private const string ModelVar = @"DOTLLM_[A-Z0-9_]*(?:GGUF|MODEL|SAFETENSORS|CKPT|CHECKPOINT|SNAPSHOT)[A-Z0-9_]*";

    // A raw read of a model-naming variable: must be wrapped by TestModelSizeCap.EnvPath in every file.
    private static readonly Regex RawEnvRead = new(
        @"Environment\.GetEnvironmentVariable\(\s*""" + ModelVar + @"""\s*\)", RegexOptions.Compiled | RegexOptions.CultureInvariant, TimeSpan.FromSeconds(5));

    // Any model-location signal: a model variable name, a cache directory literal, or a hard-coded drive path to weights.
    private static readonly Regex Signal = new(
        @"""" + ModelVar + @"""|""\.dotllm""|""huggingface""|gguf-cache|models--|""[A-Za-z]:[\\/][^""]*\.(?:gguf|safetensors)""|@""[A-Za-z]:\\[^""]*\.(?:gguf|safetensors)""",
        RegexOptions.Compiled | RegexOptions.CultureInvariant, TimeSpan.FromSeconds(5));

    // EnvPath(...) ?? <fallback>: the cap refuses the variable's file by returning null, so an ungated fallback path would open it anyway.
    private static readonly Regex UngatedFallback = new(
        @"EnvPath\([^)]*\)\s*\?\?(?>\s*)(?!TestModelSizeCap\.|TestFixtureResolver\.|KnownTestFixtures|null\b|""""|string\.Empty)",
        RegexOptions.Compiled | RegexOptions.CultureInvariant, TimeSpan.FromSeconds(5));

    private static readonly Regex Routed = new(@"TestFixtureResolver|TestModelSizeCap|KnownTestFixtures|Inkling2RealModelTests\.Find|Inkling2VisionFixtures\.Find|Inkling2DSparkTests\.Find|NanoQuantTests\.RealGguf|Qwen4Exp35BRealModelTests\.Find", RegexOptions.Compiled | RegexOptions.CultureInvariant, TimeSpan.FromSeconds(5));

    internal static string RepoRoot()
    {
        string dir = AppContext.BaseDirectory;
        while (dir.Length > 3 && !File.Exists(Path.Combine(dir, "dotLLM.slnx")))
            dir = Path.GetDirectoryName(dir)!;
        return dir;
    }

    /// <summary>Repo-relative path (forward slashes) to the reason it may touch model locations without the cap.</summary>
    internal static readonly Dictionary<string, string> AllowList = CoverageAllowList.Entries;

    internal static IEnumerable<(string Rel, string Text)> TestSources(string root)
    {
        foreach (string project in new[] { "tests/DotLLM.Tests.Unit", "tests/DotLLM.Tests.Integration" })
        {
            string dir = Path.Combine(root, project);
            if (!Directory.Exists(dir)) continue;
            foreach (string f in Directory.EnumerateFiles(dir, "*.cs", SearchOption.AllDirectories))
            {
                string rel = Path.GetRelativePath(root, f).Replace('\\', '/');
                if (rel.Contains("/obj/", StringComparison.Ordinal) || rel.Contains("/bin/", StringComparison.Ordinal)) continue;
                yield return (rel, File.ReadAllText(f));
            }
        }
    }

    /// <summary>Files that break the rule, given an allow-list (exposed so the guard itself can be tested).</summary>
    internal static List<string> Offenders(IEnumerable<(string Rel, string Text)> sources, IReadOnlyDictionary<string, string> allow)
    {
        var bad = new List<string>();
        foreach (var (rel, text) in sources)
        {
            if (rel.EndsWith("Fixtures/TestModelSizeCap.cs", StringComparison.Ordinal)
                || rel.EndsWith("Fixtures/TestFixtureResolver.cs", StringComparison.Ordinal)
                || rel.EndsWith("Fixtures/TestModelSizeCapTests.cs", StringComparison.Ordinal)
                || rel.EndsWith("Fixtures/TestModelCapCoverageTests.cs", StringComparison.Ordinal)
                || rel.EndsWith("Fixtures/CoverageAllowList.cs", StringComparison.Ordinal))
                continue;
            if (allow.ContainsKey(rel)) continue;
            if (UngatedFallback.IsMatch(text)) { bad.Add(rel + "  [EnvPath(...) ?? <ungated fallback>: gate the fallback with TestModelSizeCap.Gate/SkipIfOver]"); continue; }
            if (RawEnvRead.IsMatch(text) && !text.Contains("TestModelSizeCap.SkipIfOver(", StringComparison.Ordinal)) { bad.Add(rel + "  [raw GetEnvironmentVariable of a model variable; use TestModelSizeCap.EnvPath]"); continue; }
            if (Signal.IsMatch(text) && !Routed.IsMatch(text)) bad.Add(rel + "  [locates a model but never mentions TestFixtureResolver / TestModelSizeCap]");
        }
        return bad;
    }

    [Fact]
    public void EveryTestThatLocatesAModelIsCapRoutedOrAllowListedWithAReason()
    {
        string root = RepoRoot();
        Skip.If(!File.Exists(Path.Combine(root, "dotLLM.slnx")), "source tree not available");
        List<string> bad = Offenders(TestSources(root), AllowList);
        Assert.True(bad.Count == 0,
            "Test files that can open a model without honouring DOTLLM_TEST_MAX_MODEL_GB (#2450). Route them through "
            + "TestFixtureResolver / TestModelSizeCap.EnvPath, or add them to CoverageAllowList with a reason:\n  " + string.Join("\n  ", bad));
    }

    [Fact]
    public void AllowList_HasNoStaleEntriesAndEveryEntryHasAReason()
    {
        string root = RepoRoot();
        foreach (var (rel, reason) in AllowList)
        {
            Assert.False(string.IsNullOrWhiteSpace(reason), rel + " has no reason");
            Assert.True(File.Exists(Path.Combine(root, rel)), rel + " is on the allow-list but does not exist (remove it)");
        }
    }

    [Fact]
    public void TheScan_CatchesABypassingFile_AndAcceptsARoutedOne()
    {
        var empty = new Dictionary<string, string>();
        var rawVar = ("tests/X/Bypass.cs", "var p = Environment.GetEnvironmentVariable(\"DOTLLM_FOO_GGUF\");");
        var cachePath = ("tests/X/Cache.cs", "var p = Path.Combine(home, \".dotllm\", \"models\", \"a.gguf\");");
        var drive = ("tests/X/Drive.cs", "const string P = @\"E:\\models\\big.gguf\";");
        var routed = ("tests/X/Routed.cs", "var p = TestModelSizeCap.EnvPath(\"DOTLLM_FOO_GGUF\");");
        var resolved = ("tests/X/Resolved.cs", "var f = TestFixtureResolver.ResolveFile(\"DOTLLM_FOO_GGUF\", \"o\", \"r\", \"m.gguf\");");
        var partlyRaw = ("tests/X/Mixed.cs", "var a = TestFixtureResolver.ResolveFile(\"DOTLLM_A_GGUF\",\"o\",\"r\",\"m.gguf\"); var b = Environment.GetEnvironmentVariable(\"DOTLLM_B_GGUF\");");
        var fallback = ("tests/X/Fallback.cs", "string p = TestModelSizeCap.EnvPath(Var) ?? DefaultGgufPath;");
        var fallbackOk = ("tests/X/FallbackOk.cs", "string? p = TestModelSizeCap.EnvPath(Var) ?? TestModelSizeCap.Gate(DefaultGgufPath);");
        var unrelated = ("tests/X/Plain.cs", "var x = Environment.GetEnvironmentVariable(\"DOTLLM_SKIP_VULKAN\");");

        List<string> bad = Offenders([rawVar, cachePath, drive, routed, resolved, partlyRaw, fallback, fallbackOk, unrelated], empty);
        Assert.Equal(5, bad.Count);
        Assert.Contains(bad, b => b.StartsWith("tests/X/Fallback.cs", StringComparison.Ordinal));
        Assert.Contains(bad, b => b.StartsWith("tests/X/Bypass.cs", StringComparison.Ordinal));
        Assert.Contains(bad, b => b.StartsWith("tests/X/Cache.cs", StringComparison.Ordinal));
        Assert.Contains(bad, b => b.StartsWith("tests/X/Drive.cs", StringComparison.Ordinal));
        Assert.Contains(bad, b => b.StartsWith("tests/X/Mixed.cs", StringComparison.Ordinal));

        // allow-listing silences exactly the listed file
        var allow = new Dictionary<string, string> { ["tests/X/Bypass.cs"] = "reason" };
        Assert.DoesNotContain(Offenders([rawVar], allow), _ => true);
    }
}
