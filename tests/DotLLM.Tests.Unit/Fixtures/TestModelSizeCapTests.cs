using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using System.Runtime.InteropServices;
using Xunit;

namespace DotLLM.Tests.Unit.Fixtures;

[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class TestModelSizeCapCollection { public const string Name = "TestModelSizeCap"; }

/// <summary>
/// #2450: the opt-in <c>DOTLLM_TEST_MAX_MODEL_GB</c> cap. Fixtures here are 1-12 MiB files and the cap is
/// a fraction of a GiB, so nothing large is ever created or opened. The environment variables they
/// mutate are process-wide, hence the non-parallel collection.
/// </summary>
[Collection(TestModelSizeCapCollection.Name)]
public sealed partial class TestModelSizeCapTests : IDisposable
{
    private const long MiB = 1024 * 1024;
    private const string Cap = TestModelSizeCap.EnvVar;
    private static readonly string[] Touched = [Cap, "HF_HUB_CACHE", "DOTLLM_TEST_CACHE_DIR", "DOTLLM_SIZECAP_TEST_GGUF", "DOTLLM_INKLING2_NVFP4_GGUF"];

    private readonly Dictionary<string, string?> _saved = Touched.ToDictionary(k => k, Environment.GetEnvironmentVariable);
    private readonly string _root = Path.Combine(Path.GetTempPath(), "dotllm-sizecap-" + Guid.NewGuid().ToString("N"));

    public TestModelSizeCapTests()
    {
        Directory.CreateDirectory(_root);
        foreach (string k in Touched) Environment.SetEnvironmentVariable(k, null);
        Environment.SetEnvironmentVariable("DOTLLM_TEST_CACHE_DIR", Path.Combine(_root, "store"));
        TestModelSizeCap.ResetCounters();
    }

    public void Dispose()
    {
        TestModelSizeCap.Observer = null;
        foreach (var (k, v) in _saved) Environment.SetEnvironmentVariable(k, v);
        try { Directory.Delete(_root, true); } catch (IOException) { }
    }

    private string MakeFile(string rel, long bytes)
    {
        string p = Path.GetFullPath(Path.Combine(_root, rel));
        Directory.CreateDirectory(Path.GetDirectoryName(p)!);
        using var f = new FileStream(p, FileMode.Create);
        f.SetLength(bytes);
        return p;
    }

    private static void SetCapGb(string? v) => Environment.SetEnvironmentVariable(Cap, v);

    // Exact in binary: 5 MiB and 7 MiB expressed in GiB.
    private const string Cap5MiB = "0.0048828125";
    private const string Cap7MiB = "0.0068359375";

    [Fact]
    public void Unset_MeansNoCap()
    {
        Assert.Null(TestModelSizeCap.CapBytes());
        string big = MakeFile("a/big.gguf", 40 * MiB);
        Assert.Null(TestModelSizeCap.CheckPath(big));
        Assert.Equal(big, TestModelSizeCap.Gate(big));
        Assert.Equal(0, TestModelSizeCap.RefusalCount);
    }

    [Theory]
    [InlineData("4", 4L * 1024 * MiB)]
    [InlineData("7.5", 7680L * MiB)]
    [InlineData(" 1 ", 1024L * MiB)]
    public void Parses_DecimalGiB(string raw, long expected)
    {
        SetCapGb(raw);
        Assert.Equal(expected, TestModelSizeCap.CapBytes());
    }

    [Theory]
    [InlineData("abc")]
    [InlineData("4GB")]
    [InlineData("0")]
    [InlineData("-3")]
    [InlineData("   ")]
    [InlineData("NaN")]
    [InlineData("4,5")]
    public void Unparsable_FailsLoudly_EverywhereTheCapIsRead(string raw)
    {
        SetCapGb(raw);
        string f = MakeFile("a/m.gguf", MiB);
        Assert.Throws<InvalidOperationException>(() => TestModelSizeCap.CapBytes());
        Assert.Throws<InvalidOperationException>(() => TestModelSizeCap.CheckPath(f));
        Environment.SetEnvironmentVariable("DOTLLM_SIZECAP_TEST_GGUF", f);
        Assert.Throws<InvalidOperationException>(() =>
            TestFixtureResolver.ResolveFile("DOTLLM_SIZECAP_TEST_GGUF", "nobody", "sizecap-x", "m.gguf"));
    }

    [Fact]
    public void SplitGguf_CountsAllShards_NotJustTheNamedOne()
    {
        // 3 shards x 2 MiB = 6 MiB > 5 MiB cap, though each shard alone is under it.
        string s1 = MakeFile("m/Big-Q4-00001-of-00003.gguf", 2 * MiB);
        MakeFile("m/Big-Q4-00002-of-00003.gguf", 2 * MiB);
        MakeFile("m/Big-Q4-00003-of-00003.gguf", 2 * MiB);
        MakeFile("m/Other-Q4-00001-of-00002.gguf", 30 * MiB);   // a different model in the same folder must not be counted
        Assert.Equal(6 * MiB, TestModelSizeCap.TotalBytes(s1, out int n));
        Assert.Equal(3, n);
        SetCapGb(Cap5MiB);
        Assert.NotNull(TestModelSizeCap.CheckPath(s1));
        SetCapGb(Cap7MiB);
        Assert.Null(TestModelSizeCap.CheckPath(s1));
    }

    [Fact]
    public void SafetensorsDirectory_CountsEveryWeightFile()
    {
        MakeFile("st/model-00001-of-00002.safetensors", 3 * MiB);
        MakeFile("st/model-00002-of-00002.safetensors", 3 * MiB);
        MakeFile("st/config.json", 100);
        SetCapGb(Cap5MiB);
        Assert.NotNull(TestModelSizeCap.CheckPath(Path.Combine(_root, "st")));
        SetCapGb(Cap7MiB);
        Assert.Null(TestModelSizeCap.CheckPath(Path.Combine(_root, "st")));
    }

    [Fact]
    public void ResolveFile_OverCap_IsNotFound_AndTheMessageNamesFileSizeCapAndRemedy()
    {
        string big = MakeFile("e/big.gguf", 12 * MiB);
        Environment.SetEnvironmentVariable("DOTLLM_SIZECAP_TEST_GGUF", big);

        // Unset: exactly today's behaviour.
        var before = TestFixtureResolver.ResolveFile("DOTLLM_SIZECAP_TEST_GGUF", "nobody", "sizecap-x", "big.gguf");
        Assert.True(before.Found);
        Assert.Equal(Path.GetFullPath(big), before.Path);
        Assert.Null(before.CapRefusal);

        SetCapGb(Cap5MiB);   // the explicit override must NOT lift the cap
        var capped = TestFixtureResolver.ResolveFile("DOTLLM_SIZECAP_TEST_GGUF", "nobody", "sizecap-x", "big.gguf");
        Assert.False(capped.Found);
        Assert.Null(capped.Path);
        string msg = capped.SkipMessage("big model");
        Assert.Contains(big, msg);
        Assert.Contains("0.01 GiB", msg);
        Assert.Contains(Cap + "=" + Cap5MiB, msg);
        Assert.Contains("raise", msg);
        Assert.Contains("unset", msg);
        Assert.Equal(1, TestModelSizeCap.RefusalCount);
        Assert.Equal(1, TestModelSizeCap.DistinctRefusedCount);

        SetCapGb("1");   // raised: found again, same result as unset
        var raised = TestFixtureResolver.ResolveFile("DOTLLM_SIZECAP_TEST_GGUF", "nobody", "sizecap-x", "big.gguf");
        Assert.Equal(before.Path, raised.Path);
    }

    [Fact]
    public void ResolveFile_OverCapFirstChoice_FallsThroughToASmallerCandidate()
    {
        MakeFile("store/nobody/sizecap-y/big.gguf", 12 * MiB);
        string small = MakeFile("store/nobody/sizecap-y/small.gguf", MiB);
        SetCapGb(Cap5MiB);
        var loc = TestFixtureResolver.ResolveFile([], "nobody", "sizecap-y", ["big.gguf", "small.gguf"], null);
        Assert.True(loc.Found);
        Assert.Equal(Path.GetFullPath(small), loc.Path);
    }

    [Fact]
    public void ResolveDirectory_OverCap_IsNotFound()
    {
        string dir = Path.Combine(_root, "snap");
        MakeFile("snap/config.json", 10);
        MakeFile("snap/model-00001-of-00002.safetensors", 3 * MiB);
        MakeFile("snap/model-00002-of-00002.safetensors", 3 * MiB);
        Environment.SetEnvironmentVariable("DOTLLM_SIZECAP_TEST_GGUF", dir);
        Assert.True(TestFixtureResolver.ResolveDirectory("DOTLLM_SIZECAP_TEST_GGUF", "nobody", "sizecap-z", "config.json").Found);

        SetCapGb(Cap5MiB);
        var loc = TestFixtureResolver.ResolveDirectory("DOTLLM_SIZECAP_TEST_GGUF", "nobody", "sizecap-z", "config.json");
        Assert.False(loc.Found);
        Assert.Contains(Cap, loc.SkipMessage("snapshot"));
    }

    [Fact]
    public void Inkling2Finders_HonourTheCap_ForEnvOverrideAndHubCache()
    {
        Environment.SetEnvironmentVariable("HF_HUB_CACHE", Path.Combine(_root, "hub"));
        string target = MakeFile("hub/models--ggml-org--Inkling-2-Mini-GGUF/snapshots/s1/Inkling-2-Mini-NVFP4.gguf", 12 * MiB);
        string mm = MakeFile("hub/models--ggml-org--Inkling-2-Mini-GGUF/snapshots/s1/mmproj-Inkling-2-Mini-Q8_0.gguf", 12 * MiB);
        string draft = MakeFile("hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/s1/dspark-Inkling-2-Mini-Q8_0.gguf", 12 * MiB);

        Assert.Equal(target, Inkling2RealModelTests.FindGguf());
        Assert.Equal(mm, Inkling2VisionFixtures.FindMmproj());
        Assert.Equal(draft, Inkling2DSparkTests.FindDraft());

        SetCapGb(Cap5MiB);
        var seen = new List<(string Path, bool Admitted)>();
        TestModelSizeCap.Observer = (p, ok) => seen.Add((p, ok));
        Assert.Null(Inkling2RealModelTests.FindGguf());
        Assert.Null(Inkling2VisionFixtures.FindMmproj());
        Assert.Null(Inkling2DSparkTests.FindDraft());
        Assert.Equal(3, seen.Count);
        Assert.All(seen, s => Assert.False(s.Admitted));

        // an explicit override does not lift the cap either
        Environment.SetEnvironmentVariable("DOTLLM_INKLING2_NVFP4_GGUF", target);
        Assert.Null(Inkling2RealModelTests.FindGguf());
    }

    [Fact]
    public void WithCap4_NoFinderOnThisMachineYieldsAFileAbove4GiB()
    {
        // Acceptance for #2450 on the REAL caches: stats files only, never opens one.
        SetCapGb("4");
        // The constructor pointed the store at a temp dir; restore the real locations for this check.
        Environment.SetEnvironmentVariable("DOTLLM_TEST_CACHE_DIR", _saved["DOTLLM_TEST_CACHE_DIR"]);
        Environment.SetEnvironmentVariable("HF_HUB_CACHE", _saved["HF_HUB_CACHE"]);
        var admitted = new List<string>();
        TestModelSizeCap.Observer = (p, ok) => { if (ok) admitted.Add(p); };

        string?[] returned =
        [
            Inkling2RealModelTests.FindGguf(),
            Inkling2VisionFixtures.FindMmproj(),
            Inkling2DSparkTests.FindDraft(),
            Qwen4Exp35BRealModelTests.FindGguf(),
        ];
        long cap = 4L * 1024 * MiB;
        foreach (string c in returned.OfType<string>())
            Assert.True(TestModelSizeCap.TotalBytes(c, out _) <= cap, $"{c} is above the 4 GiB cap but was returned");
        foreach (string p in admitted)
            Assert.True(TestModelSizeCap.TotalBytes(p, out _) <= cap, $"{p} admitted above the cap");
    }

    [LibraryImport("kernel32.dll", EntryPoint = "CreateHardLinkW", StringMarshalling = StringMarshalling.Utf16, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CreateHardLinkWin(string newName, string existing, nint securityAttributes);

    [SkippableFact]
    public void SizeLookup_FollowsAHardLink()
    {
        string target = MakeFile("hl/real.gguf", 12 * MiB);
        string link = Path.Combine(_root, "hl", "linked.gguf");
        bool ok = OperatingSystem.IsWindows()
            ? CreateHardLinkWin(link, target, 0)
            : System.Diagnostics.Process.Start("ln", [target, link])!.WaitForExit(5000);
        Skip.IfNot(ok && File.Exists(link), "could not create a hardlink on this machine");
        Assert.Equal(12 * MiB, TestModelSizeCap.TotalBytes(link, out _));
        SetCapGb(Cap5MiB);
        Assert.NotNull(TestModelSizeCap.CheckPath(link));
    }

    [SkippableFact]
    public void SizeLookup_FollowsASymlink_LikeAnHfCacheSnapshotEntry()
    {
        // HF hub snapshots hold symlinks into blobs/: the link's own length is not the model's size.
        string blob = MakeFile("hf/blobs/abc123", 12 * MiB);
        string link = Path.Combine(_root, "hf", "snapshots", "s1", "model.gguf");
        Directory.CreateDirectory(Path.GetDirectoryName(link)!);
        try { File.CreateSymbolicLink(link, blob); }
        catch (Exception e) when (e is UnauthorizedAccessException or IOException)
        {
            Skip.If(true, "symlink creation not permitted on this machine (needs Developer Mode or admin): " + e.Message);
        }
        Assert.Equal(12 * MiB, TestModelSizeCap.TotalBytes(link, out _));
        SetCapGb(Cap5MiB);
        Assert.NotNull(TestModelSizeCap.CheckPath(link));
        SetCapGb("1");
        Assert.Null(TestModelSizeCap.CheckPath(link));
    }
}
