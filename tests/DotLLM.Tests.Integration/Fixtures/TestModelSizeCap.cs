using System.Collections.Concurrent;
using System.Globalization;
using System.Text.RegularExpressions;

namespace DotLLM.Tests.Integration.Fixtures;

/// <summary>
/// Opt-in size cap for real-model test fixtures (issue #2450). A broad filter such as
/// <c>~Lora</c>, <c>~Inkling2</c> or <c>~Gate</c> matches suites that load 16-30 GB models; on a
/// machine that hard-resets under load that is an accident, not a test run.
/// </summary>
/// <remarks>
/// <para><c>DOTLLM_TEST_MAX_MODEL_GB</c> (decimal, GiB = 1024^3 bytes). <b>Unset: no behaviour
/// change.</b> Set: any fixture whose size (all shards of a split GGUF / safetensors set, or every
/// weight file of a fixture directory) is <b>above</b> the cap counts as not found. An explicit
/// <c>DOTLLM_*_GGUF</c> override does not lift the cap; only raising or unsetting the cap does. An
/// unparsable value throws — it is never silently ignored.</para>
/// <para>This is the single decision point. <see cref="TestFixtureResolver"/> applies it to every
/// resolution; suites that locate files themselves call <see cref="Gate"/> or
/// <see cref="SkipIfOver"/> on the path they are about to open.</para>
/// </remarks>
internal static class TestModelSizeCap
{
    /// <summary>The environment variable naming the cap in GiB.</summary>
    internal const string EnvVar = "DOTLLM_TEST_MAX_MODEL_GB";

    private static readonly Regex ShardPattern = new(
        @"^(?<stem>.+)-(?<idx>\d{3,6})-of-(?<n>\d{3,6})(?<ext>\.[^.]+)$", RegexOptions.Compiled | RegexOptions.CultureInvariant, TimeSpan.FromSeconds(1));

    private static readonly string[] WeightExtensions = [".gguf", ".safetensors", ".bin", ".pt", ".pth"];

    private static readonly ConcurrentDictionary<string, long> RefusedFiles = new(StringComparer.OrdinalIgnoreCase);
    private static int _refusals;
    private static int _announced;

    /// <summary>Test seam: every path that was admitted or refused, with the decision.</summary>
    internal static Action<string, bool>? Observer { get; set; }

    /// <summary>Number of lookups the cap refused in this process.</summary>
    internal static int RefusalCount => Volatile.Read(ref _refusals);

    /// <summary>Distinct files/directories the cap refused in this process.</summary>
    internal static int DistinctRefusedCount => RefusedFiles.Count;

    /// <summary>Clears counters (test use).</summary>
    internal static void ResetCounters()
    {
        RefusedFiles.Clear();
        Interlocked.Exchange(ref _refusals, 0);
    }

    /// <summary>The cap in bytes, or <c>null</c> when <c>DOTLLM_TEST_MAX_MODEL_GB</c> is unset. Throws on an unparsable value.</summary>
    internal static long? CapBytes()
    {
        string? raw = Environment.GetEnvironmentVariable(EnvVar);
        if (raw is null || raw.Length == 0)
            return null;

        if (!decimal.TryParse(raw.Trim(), NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out decimal gb)
            || gb <= 0m || gb > 1_000_000m)
        {
            throw new InvalidOperationException(
                $"{EnvVar}='{raw}' is not a positive decimal number of GiB (e.g. 4 or 7.5). Unset it to disable the test model size cap.");
        }

        Announce(raw);
        return (long)(gb * 1024m * 1024m * 1024m);
    }

    /// <summary>
    /// Returns <c>null</c> when <paramref name="path"/> is within the cap (or no cap is set), else the
    /// skip message. Missing paths are not this class's business: they return <c>null</c>.
    /// </summary>
    internal static string? CheckPath(string? path)
    {
        if (string.IsNullOrEmpty(path))
            return null;
        long? cap = CapBytes();
        if (cap is null)
            return null;

        long size = TotalBytes(path, out int fileCount);
        bool over = size > cap.Value;
        Observer?.Invoke(path, !over);
        if (!over)
            return null;

        Interlocked.Increment(ref _refusals);
        RefusedFiles[path] = size;
        return string.Create(CultureInfo.InvariantCulture,
            $"Skipped by the test model size cap: {path} is {size / (1024.0 * 1024 * 1024):F2} GiB ({fileCount} file(s)), above {EnvVar}={Environment.GetEnvironmentVariable(EnvVar)} GiB. "
            + $"An explicit DOTLLM_*_GGUF override does not lift the cap; raise {EnvVar} or unset it to run this test.");
    }

    /// <summary>The path when within the cap, else <c>null</c> (counts as "not found" for callers that already skip on null).</summary>
    internal static string? Gate(string? path) => CheckPath(path) is null ? path : null;

    /// <summary>
    /// Drop-in for <c>Environment.GetEnvironmentVariable(name)</c> on a variable that names a model file or
    /// directory: identical when the cap is unset or the target is within it; <c>null</c> (so the caller's
    /// existing "variable not set" skip fires) when the target is over the cap. The refusal is written to
    /// stderr naming the variable, because the caller's own skip message will not mention the cap.
    /// </summary>
    internal static string? EnvPath(string name)
    {
        string? value = Environment.GetEnvironmentVariable(name);
        if (string.IsNullOrEmpty(value))
            return value;
        if (CheckPath(value) is { } refusal)
        {
            Console.Error.WriteLine($"[test-size-cap] {name}: {refusal}");
            return null;
        }
        return value;
    }

    /// <summary>Throws <see cref="Xunit.SkipException"/> naming the cap when <paramref name="path"/> is over it. For <c>[SkippableFact]</c> tests.</summary>
    internal static void SkipIfOver(string? path)
    {
        if (CheckPath(path) is { } message)
            throw new Xunit.SkipException(message);
    }

    /// <summary>Sum of all shards (split GGUF/safetensors) or of every weight file in a directory.</summary>
    internal static long TotalBytes(string path, out int fileCount)
    {
        fileCount = 0;
        if (Directory.Exists(path))
        {
            long dirTotal = 0;
            foreach (string f in SafeGetFiles(path, "*"))
            {
                if (Array.IndexOf(WeightExtensions, Path.GetExtension(f).ToLowerInvariant()) < 0)
                    continue;
                dirTotal += LengthOf(f);
                fileCount++;
            }
            return dirTotal;
        }

        if (!File.Exists(path))
            return 0;

        string name = Path.GetFileName(path);
        Match m = ShardPattern.Match(name);
        if (!m.Success)
        {
            fileCount = 1;
            return LengthOf(path);
        }

        string dir = Path.GetDirectoryName(Path.GetFullPath(path))!;
        string prefix = m.Groups["stem"].Value + "-";
        string suffix = "-of-" + m.Groups["n"].Value + m.Groups["ext"].Value;
        long total = 0;
        foreach (string f in SafeGetFiles(dir, "*" + m.Groups["ext"].Value))
        {
            string n = Path.GetFileName(f);
            if (n.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) && n.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)
                && ShardPattern.IsMatch(n))
            {
                total += LengthOf(f);
                fileCount++;
            }
        }
        if (fileCount == 0)
        {
            fileCount = 1;
            return LengthOf(path);
        }
        return total;
    }

    private static string[] SafeGetFiles(string dir, string pattern)
    {
        try { return Directory.GetFiles(dir, pattern); }
        catch (IOException) { return []; }
        catch (UnauthorizedAccessException) { return []; }
    }

    /// <summary>File length following symlinks (HF cache snapshot entries are links to blobs).</summary>
    private static long LengthOf(string file)
    {
        try
        {
            var info = new FileInfo(file);
            if (info.LinkTarget is not null && info.ResolveLinkTarget(true) is FileInfo target && target.Exists)
                return target.Length;
            return info.Exists ? info.Length : 0;
        }
        catch (IOException) { return 0; }
        catch (UnauthorizedAccessException) { return 0; }
    }

    private static void Announce(string raw)
    {
        if (Interlocked.Exchange(ref _announced, 1) != 0)
            return;
        Console.Error.WriteLine($"[test-size-cap] {EnvVar}={raw} GiB is active: real-model fixtures above it are skipped.");
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"[test-size-cap] {EnvVar}={raw} GiB: {RefusalCount} fixture lookup(s) refused over the cap ({DistinctRefusedCount} distinct file(s)); those tests were SKIPPED, not passed."));
    }
}
