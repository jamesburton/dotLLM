using Xunit;

namespace DotLLM.Tests.Unit.Conventions;

/// <summary>
/// Guard against locating a test fixture through <c>[CallerFilePath]</c> — a path that is correct
/// on the author's machine and wrong on CI, so the test passes locally and fails only after push.
/// </summary>
/// <remarks>
/// <para><b>The mechanism.</b> <c>Directory.Build.props</c> sets
/// <c>ContinuousIntegrationBuild=true</c> whenever <c>GITHUB_ACTIONS=true</c>. That enables
/// SourceLink's <c>DeterministicSourcePaths</c>, which rewrites every compile-time source path to
/// the <c>/_/</c> placeholder so the produced binaries are reproducible. <c>[CallerFilePath]</c> is
/// baked in at compile time, so on CI it yields <c>/_/tests/…</c> — a path that does not exist at
/// run time. <c>File.ReadAllText</c> then throws <see cref="DirectoryNotFoundException"/>.</para>
/// <para><b>What to use instead.</b> Walk up from <see cref="AppContext.BaseDirectory"/> to the
/// repository root (the directory holding <c>dotLLM.slnx</c>) and build the fixture path from
/// there; the test output directory genuinely exists at run time on every machine. See
/// <c>QuantFormatTests.FindRepoRoot</c> and <c>SilentSkipConventionTests.FindTestsRoot</c>.</para>
/// <para><b>Textual scan, deliberately.</b> The defect is a compile-time attribute on a private
/// helper; it leaves no distinguishing run-time metadata, and the anti-pattern is textual, so a
/// textual check is proportionate. A deliberate exception can be annotated with a
/// <c>// callerfilepath-ok: &lt;reason&gt;</c> comment on the same line.</para>
/// </remarks>
public class CallerFilePathConventionTests
{
    [Fact]
    public void NoTestSourceLocatesFilesViaCallerFilePath()
    {
        string? testsRoot = FindTestsRoot();
        Skip.If(testsRoot is null, "not running from a source checkout");

        var offenders = new List<string>();
        int scanned = 0;

        foreach (string file in Directory.EnumerateFiles(testsRoot!, "*.cs", SearchOption.AllDirectories))
        {
            if (IsBuildOutput(file, testsRoot!))
                continue;

            // This file names the attribute throughout its own documentation.
            if (Path.GetFileName(file) == "CallerFilePathConventionTests.cs")
                continue;

            scanned++;
            string[] lines = File.ReadAllLines(file);
            for (int i = 0; i < lines.Length; i++)
            {
                string line = lines[i];

                // Only the attribute application is a defect; prose that names it is not.
                if (!line.Contains("[CallerFilePath]", StringComparison.Ordinal))
                    continue;

                string trimmed = line.TrimStart();
                if (trimmed.StartsWith("//", StringComparison.Ordinal)
                    || trimmed.StartsWith("/*", StringComparison.Ordinal)
                    || trimmed.StartsWith('*'))
                    continue;

                if (line.Contains("callerfilepath-ok:", StringComparison.OrdinalIgnoreCase))
                    continue;

                offenders.Add($"{Path.GetRelativePath(testsRoot!, file)}:{i + 1}: {lines[i].Trim()}");
            }
        }

        // Guard the scan itself against silently matching nothing (a moved tests tree, say).
        Assert.True(scanned > 100, $"scan only reached {scanned} test source files — tests root is wrong");

        Assert.True(
            offenders.Count == 0,
            "[CallerFilePath] must not be used to locate files in tests — it resolves to the "
            + "deterministic '/_/' placeholder under ContinuousIntegrationBuild and fails on CI "
            + "while passing locally. Walk up from AppContext.BaseDirectory instead.\n"
            + string.Join("\n", offenders));
    }

    private static bool IsBuildOutput(string file, string root)
    {
        string rel = Path.GetRelativePath(root, file);
        return rel.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal)
            || rel.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal)
            || rel.StartsWith($"obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal)
            || rel.StartsWith($"bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal);
    }

    private static string? FindTestsRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            string tests = Path.Combine(dir.FullName, "tests");
            if (File.Exists(Path.Combine(dir.FullName, "dotLLM.slnx")) && Directory.Exists(tests))
                return tests;
            dir = dir.Parent;
        }

        return null;
    }
}
