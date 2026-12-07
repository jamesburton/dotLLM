using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using DotLLM.HuggingFace;
using DotLLM.Server;
using Xunit;

namespace DotLLM.Tests.Unit.HuggingFace;

/// <summary>
/// Issue #2105: the model variants index, variant selection (including the loud missing-variant failure), sha256 verification of
/// downloaded and local files, the sidecar, and the profile <c>variant</c> field.
/// </summary>
/// <remarks>
/// No test touches the real Hub: downloads run against a loopback <see cref="HttpListener"/> serving a few KiB, with the hub cache and the
/// models directory pointed at temp folders. The files these tests care about are made verifiably "the pinned build" by pinning the sha256
/// of the stub payload in a test index.
/// </remarks>
[Collection("SequentialFileIO")]   // DOTLLM_PROFILES_DIR / DOTLLM_MODELS_DIR / HF_HUB_CACHE / DOTLLM_VARIANTS_FILE are process-global
public sealed class ModelVariantsTests : IDisposable
{
    private const string BaseRepo = "acme/base-GGUF";
    private const string VariantRepo = "evil/variant-GGUF";
    private const string VariantFile = "variant-PQ2_0-mtp.gguf";
    private const string Commit = "0123456789abcdef0123456789abcdef01234567";

    private readonly string _root = Path.Combine(Path.GetTempPath(), "dotllm-2105-" + Guid.NewGuid().ToString("N"));
    private string CacheRoot => Path.Combine(_root, "hub");
    private string ModelsDir => Path.Combine(_root, "models");
    private readonly Dictionary<string, string?> _env = [];

    public ModelVariantsTests()
    {
        foreach (string k in new[] { "DOTLLM_PROFILES_DIR", "DOTLLM_MODELS_DIR", "HF_HUB_CACHE", "DOTLLM_VARIANTS_FILE", "HF_ENDPOINT" })
            _env[k] = Environment.GetEnvironmentVariable(k);
        Environment.SetEnvironmentVariable("DOTLLM_PROFILES_DIR", Path.Combine(_root, "profiles"));
        Environment.SetEnvironmentVariable("DOTLLM_MODELS_DIR", ModelsDir);
        Environment.SetEnvironmentVariable("HF_HUB_CACHE", CacheRoot);
        Environment.SetEnvironmentVariable("DOTLLM_VARIANTS_FILE", Path.Combine(_root, "variants.json"));
    }

    public void Dispose()
    {
        foreach (var (k, v) in _env) Environment.SetEnvironmentVariable(k, v);
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    // ───────────────────────────── helpers ─────────────────────────────

    private static byte[] Payload(int seed = 7, int n = 4096)
    {
        var b = new byte[n];
        new Random(seed).NextBytes(b);
        return b;
    }

    private static string Sha(byte[] b) => Convert.ToHexStringLower(SHA256.HashData(b));

    private static string EntryJson(string tag, string source, string repo, string file, string sha, string quant = "PQ2_0-mtp", string flags = "[]", string @base = BaseRepo, string revision = Commit) =>
        $$"""{"base":"{{@base}}","quant":"{{quant}}","variant":"{{tag}}","source":"{{source}}","repo":"{{repo}}","file":"{{file}}","revision":"{{revision}}","sha256":"{{sha}}","license":"Apache-2.0","flags":{{flags}}}""";

    private static string IndexJson(params string[] entries) => $$"""{"version":1,"variants":[{{string.Join(",", entries)}}]}""";

    private static ModelVariantIndex Index(params string[] entries) => ModelVariantIndex.Parse(IndexJson(entries), "test");

    private static string Sha0 => new('a', 64);

    private ModelVariant Pinned(byte[] payload, string source = "one") =>
        Index(EntryJson("abliterated", source, VariantRepo, VariantFile, Sha(payload))).Entries[0];

    /// <summary>Places <paramref name="content"/> where an <c>hf download</c> / earlier pull would have: hub-cache snapshot (hardlink-free copy).</summary>
    private string PutInHubCache(string repo, string file, byte[] content)
    {
        string p = HubCache.SnapshotFilePath(repo, Commit, file, CacheRoot);
        Directory.CreateDirectory(Path.GetDirectoryName(p)!);
        File.WriteAllBytes(p, content);
        return p;
    }

    // ───────────────────────────── the embedded index ─────────────────────────────

    [Fact]
    public void EmbeddedIndex_ListsBonsai25Abliterated_HereticFirstThenKelseyFlagged_AllApachePinned()
    {
        var index = ModelVariantIndex.Embedded();
        var e = index.For("prism-ml/Ternary-Bonsai-2.5-27B-GGUF");
        Assert.Equal(4, e.Count);   // heretic, kelsey, then the two LoRA adapter variants (#2111)

        Assert.Equal("OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF", e[0].Repo);
        Assert.Equal("Ternary-Bonsai-2.5-27B-Uncensored-Heretic-PQ2_0-mtp.gguf", e[0].File);
        Assert.Equal("abliterated:heretic", e[0].Spec);
        Assert.Equal("815a3a626a087821d91b26944e1c6ecd562e243e311f6ccaa8017f0ef00dcabe", e[0].Sha256);
        Assert.Empty(e[0].Flags);

        Assert.Equal("kelsey1337/Ternary-Bonsai-2.5-27B-Uncensored-MTP-GGUF", e[1].Repo);
        Assert.Equal("Ternary-Bonsai-2.5-27B-Uncensored-PQ2_0-mtp.gguf", e[1].File);
        Assert.Equal("d2761cd8929758d25793c27d5221e4f10e11952a0683db535272013f66e539e1", e[1].Sha256);
        Assert.Contains("empty-greedy-replies", e[1].Flags);
        Assert.Contains("empty", e[1].Notes!, StringComparison.OrdinalIgnoreCase);

        Assert.All(e, v =>
        {
            Assert.Equal("Apache-2.0", v.License);   // licence gating is undecided: only Apache-2.0 is listed
            Assert.Equal(40, v.Revision.Length);
            Assert.Equal("PQ2_0-mtp", v.Quant);
            Assert.Equal(7492338944L, v.SizeBytes);
        });
    }

    // ───────────────────────────── parsing / validation ─────────────────────────────

    [Theory]
    [InlineData("not json")]
    [InlineData("{\"version\":3,\"variants\":[]}")]
    [InlineData("{\"variants\":[]}")]
    public void Parse_RejectsMalformedDocumentsAndUnknownVersions(string json) =>
        Assert.Throws<ModelVariantIndexException>(() => ModelVariantIndex.Parse(json, "t"));

    [Fact]
    public void Parse_RejectsInvalidEntries()
    {
        string ok = EntryJson("abliterated", "", VariantRepo, VariantFile, Sha0);
        Assert.Single(Index(ok).Entries);

        Assert.Throws<ModelVariantIndexException>(() => Index(EntryJson("abliterated", "", VariantRepo, VariantFile, "abc")));                  // short sha
        Assert.Throws<ModelVariantIndexException>(() => Index(EntryJson("abliterated", "", VariantRepo, VariantFile, new string('z', 64))));   // non-hex sha
        foreach (string badRev in new[] { "main", "dev", "../x", "0123456789abcdef", new string('g', 40), new string('a', 39), new string('a', 41) })
            Assert.Throws<ModelVariantIndexException>(() => Index(EntryJson("abliterated", "", VariantRepo, VariantFile, Sha0, revision: badRev)));   // only a 40-hex commit pins
        Assert.Throws<ModelVariantIndexException>(() => Index(EntryJson("abl:iterated", "", VariantRepo, VariantFile, Sha0)));                // ':' would break tag:source
        foreach (string badFile in new[] { "../x.gguf", "a/../x.gguf", "a:ads.gguf", "a\\b.gguf", "dir//f.gguf", "./f.gguf", "/abs.gguf", "C:/x.gguf", " .gguf" })
            Assert.Throws<ModelVariantIndexException>(() => Index(EntryJson("abliterated", "", VariantRepo, badFile, Sha0)));                  // escapes the repo or hides a stream
        foreach (string badRepo in new[] { "x/../../../outside", "../a/b", "a/b/c", "a", "a/.", "a\\b", "/a/b", "C:/b", "a/b:s" })
        {
            Assert.Throws<ModelVariantIndexException>(() => Index(EntryJson("abliterated", "", badRepo, VariantFile, Sha0)));
            Assert.Throws<ModelVariantIndexException>(() => Index(EntryJson("abliterated", "", VariantRepo, VariantFile, Sha0, @base: badRepo)));
        }
        Assert.Single(Index(EntryJson("abliterated", "", "Org-1/Repo_2.x", "sub/dir/m-PQ2_0.mtp.gguf", Sha0)).Entries);                      // legitimate shapes still parse
        Assert.Throws<ModelVariantIndexException>(() => Index(ok, ok));                                                                          // duplicate key
        Assert.Throws<ModelVariantIndexException>(() => Index("""{"base":"a/b","quant":"Q","variant":"v","repo":"a/b","file":"f.gguf","revision":"0123456789abcdef0123456789abcdef01234567","sha256":"%s"}""".Replace("%s", Sha0))); // no license
    }

    // ───────────────────────────── override merge ─────────────────────────────

    [Fact]
    public void Load_NoOverrideFile_IsTheEmbeddedIndex()
    {
        var index = ModelVariantIndex.Load(Path.Combine(_root, "absent.json"));
        Assert.Equal(ModelVariantIndex.Embedded().Entries.Select(e => e.Spec + e.Sha256), index.Entries.Select(e => e.Spec + e.Sha256));
    }

    [Fact]
    public void Load_OverrideReplacesAnEmbeddedEntryInPlace_AndAppendsNewOnes()
    {
        Directory.CreateDirectory(_root);
        string o = Path.Combine(_root, "o.json");
        string replacement = EntryJson("abliterated", "heretic", "mine/heretic-copy", "h.gguf", Sha0, @base: "prism-ml/Ternary-Bonsai-2.5-27B-GGUF");
        string extra = EntryJson("tuned", "", "mine/tuned", "t.gguf", Sha0, @base: "other/base");
        File.WriteAllText(o, IndexJson(replacement, extra));

        var merged = ModelVariantIndex.Load(o);
        var embedded = ModelVariantIndex.Embedded();

        Assert.Equal(embedded.Entries.Count + 1, merged.Entries.Count);
        Assert.Equal("mine/heretic-copy", merged.Entries[0].Repo);                 // replaced, same position (heretic stays first)
        Assert.Equal("abliterated:kelsey", merged.Entries[1].Spec);                // untouched neighbour
        Assert.Equal(embedded.Entries[1].Sha256, merged.Entries[1].Sha256);
        Assert.Equal("tuned", merged.Entries[^1].Tag);                              // new key appended after
    }

    [Fact]
    public void Load_MalformedOverride_IsAnError_NotIgnored()
    {
        Directory.CreateDirectory(_root);
        string o = Path.Combine(_root, "bad.json");
        File.WriteAllText(o, "{ nope");
        Assert.Throws<ModelVariantIndexException>(() => ModelVariantIndex.Load(o));
    }

    [Fact]
    public void Load_DefaultsToTheEnvOverridePath()
    {
        File.WriteAllText(Path.Combine(Directory.CreateDirectory(_root).FullName, "variants.json"),
            IndexJson(EntryJson("tuned", "", "mine/tuned", "t.gguf", Sha0, @base: "other/base")));
        Assert.Contains(ModelVariantIndex.Load().Entries, e => e.Tag == "tuned");
    }

    // ───────────────────────────── selection ─────────────────────────────

    private static ModelVariantIndex Two() => Index(
        EntryJson("abliterated", "heretic", "a/heretic", "h.gguf", Sha0),
        EntryJson("abliterated", "kelsey", "b/kelsey", "k.gguf", new string('b', 64), flags: "[\"empty-greedy-replies\"]"),
        EntryJson("abliterated", "heretic", "a/heretic-q2", "h2.gguf", new string('c', 64), quant: "Q2_0-mtp"));

    [Fact]
    public void Select_ByTag_PicksThePreferredFirstEntry_AndBySource_PicksThatOne()
    {
        var ix = Two();
        Assert.Equal("a/heretic", ix.Select(BaseRepo, "PQ2_0-mtp", "abliterated").Repo);
        Assert.Equal("b/kelsey", ix.Select(BaseRepo, "PQ2_0-mtp", "abliterated:kelsey").Repo);
        Assert.Equal("a/heretic-q2", ix.Select(BaseRepo, "Q2_0-mtp", "abliterated").Repo);          // quant narrows the family
        Assert.Equal("a/heretic", ix.Select("ACME/Base-gguf", null, "ABLITERATED:Heretic").Repo);    // case-insensitive
    }

    [Fact]
    public void Select_MissingVariant_Throws_NeverFallsBack_AndListsWhatExists()
    {
        var ix = Two();
        var ex = Assert.Throws<ModelVariantNotFoundException>(() => ix.Select(BaseRepo, null, "uncensored"));
        Assert.Equal("variant_not_found", ex.Code);
        Assert.Contains("--variant abliterated:heretic", ex.Message);
        Assert.Contains("--variant abliterated:kelsey", ex.Message);
        Assert.Contains("empty-greedy-replies", ex.Message);

        // A real tag, but not for this quant: still an error naming the quant, never "the nearest quant" and never stock.
        var q = Assert.Throws<ModelVariantNotFoundException>(() => ix.Select(BaseRepo, "Q4_K_M", "abliterated"));
        Assert.Contains("quant 'Q4_K_M'", q.Message);
        Assert.Contains("PQ2_0-mtp", q.Message);

        // A real tag, wrong source.
        Assert.Throws<ModelVariantNotFoundException>(() => ix.Select(BaseRepo, null, "abliterated:nobody"));

        // A base with no variants at all.
        var none = Assert.Throws<ModelVariantNotFoundException>(() => ix.Select("x/y", null, "abliterated"));
        Assert.Contains("No variants are indexed for 'x/y'", none.Message);
        Assert.Contains(BaseRepo, none.Message);
    }

    [Fact]
    public void SelectFor_ParsesTheReference_AndRefusesWhatCannotTakeAVariant()
    {
        var ix = Two();
        Assert.Equal("a/heretic-q2", ModelVariantIndex.SelectFor($"{BaseRepo}:Q2_0-mtp", null, "abliterated", ix).Repo);   // quant from the ":tag"
        Assert.Equal("a/heretic-q2", ModelVariantIndex.SelectFor(BaseRepo, "Q2_0-mtp", "abliterated", ix).Repo);           // quant from --quant
        Assert.Throws<ModelVariantNotFoundException>(() => ModelVariantIndex.SelectFor(@"C:\models\x.gguf", null, "abliterated", ix));
        Assert.Throws<ModelVariantNotFoundException>(() => ModelVariantIndex.SelectFor($"{BaseRepo}/file.gguf", null, "abliterated", ix));
    }

    // ───────────────────────────── local verification + sidecar ─────────────────────────────

    [Fact]
    public void FindVerifiedLocal_AcceptsThePinnedFile_RecordsTheSidecar_AndListsItAsTheVariant()
    {
        var bytes = Payload();
        var v = Pinned(bytes);
        PutInHubCache(VariantRepo, VariantFile, bytes);

        string? path = ModelVariantStore.FindVerifiedLocal(v, ModelsDir, CacheRoot);

        Assert.NotNull(path);
        var rec = ModelVariantStore.ReadRecord(VariantRepo, VariantFile, ModelsDir)!;
        Assert.Equal("abliterated:one", rec.Spec);
        Assert.Equal(Sha(bytes), rec.Sha256);
        Assert.Equal(bytes.Length, rec.SizeBytes);
        Assert.Equal(BaseRepo, rec.Base);

        // The model listing reports the variant from that sidecar; a stock file next to it reports none.
        var listed = ModelResolver.EnumerateLocal(ModelsDir, CacheRoot).Single(m => m.RepoId == VariantRepo);
        Assert.Equal("abliterated:one", ModelVariantStore.ReadRecord(listed, ModelsDir)!.Spec);
        PutInHubCache("plain/stock-GGUF", "stock-Q4_K_M.gguf", Payload(9));
        var stock = ModelResolver.EnumerateLocal(ModelsDir, CacheRoot).Single(m => m.RepoId == "plain/stock-GGUF");
        Assert.Null(ModelVariantStore.ReadRecord(stock, ModelsDir));
    }

    [Fact]
    public void FindVerifiedLocal_RejectsAFileWithTheWrongSha256_AndWritesNoSidecar()
    {
        var v = Pinned(Payload(1));
        PutInHubCache(VariantRepo, VariantFile, Payload(2));   // same name, different bytes

        var ex = Assert.Throws<ModelVariantChecksumException>(() => ModelVariantStore.FindVerifiedLocal(v, ModelsDir, CacheRoot));
        Assert.Equal("variant_checksum_mismatch", ex.Code);
        Assert.Contains(v.Sha256, ex.Message);
        Assert.Null(ModelVariantStore.ReadRecord(VariantRepo, VariantFile, ModelsDir));
    }

    [Fact]
    public async Task FindVerifiedLocal_NotOnDisk_IsNull_AndEnsureWithoutPullThrowsWithThePullCommand()
    {
        var v = Pinned(Payload());
        Assert.Null(ModelVariantStore.FindVerifiedLocal(v, ModelsDir, CacheRoot));

        var ex = await Assert.ThrowsAsync<ModelVariantNotDownloadedException>(() =>
            ModelVariantStore.EnsureAsync(v, allowPull: false, null, null, default, CacheRoot, ModelsDir));
        Assert.Contains($"dotllm model pull {BaseRepo}:PQ2_0-mtp --variant abliterated:one", ex.Message);
    }

    [Fact]
    public void DeleteLocal_RemovesTheVariantSidecarWithItsFile()
    {
        var bytes = Payload();
        PutInHubCache(VariantRepo, VariantFile, bytes);
        ModelVariantStore.FindVerifiedLocal(Pinned(bytes), ModelsDir, CacheRoot);
        string sidecar = ModelVariantStore.SidecarPath(VariantRepo, VariantFile, ModelsDir);
        Assert.True(File.Exists(sidecar));

        var model = ModelResolver.EnumerateLocal(ModelsDir, CacheRoot).Single(m => m.RepoId == VariantRepo);
        ModelResolver.DeleteLocal(model, ModelsDir, CacheRoot);

        Assert.False(File.Exists(sidecar));
    }

    // ───────────────────────────── download + verify ─────────────────────────────

    [Fact]
    public async Task PullAsync_VerifiesTheSha256_RecordsTheVariant_AndUsesThePinnedRevision()
    {
        var bytes = Payload();
        using var hub = new MiniHub(bytes);
        var v = Pinned(bytes);

        using var downloader = new HuggingFaceDownloader(cdnBase: hub.BaseUrl);
        string path = await ModelVariantStore.PullAsync(v, downloader, null, default, CacheRoot, ModelsDir);

        Assert.Equal(HubCache.MirrorPath(VariantRepo, VariantFile, ModelsDir), path);
        Assert.Equal(bytes, await File.ReadAllBytesAsync(path));
        Assert.Equal("abliterated:one", ModelVariantStore.ReadRecord(VariantRepo, VariantFile, ModelsDir)!.Spec);
        Assert.Contains($"/{VariantRepo}/resolve/{Commit}/{VariantFile}", hub.Requests);   // the pinned revision, never "main"
        Assert.DoesNotContain(hub.Requests, r => r.Contains("/resolve/main/", StringComparison.Ordinal));
    }

    [Fact]
    public async Task PullAsync_ShaMismatch_Throws_RemovesTheMirror_AndRecordsNothing()
    {
        var served = Payload(5);
        using var hub = new MiniHub(served);
        var v = Pinned(Payload(6));                        // the index pins different bytes than the Hub serves

        using var downloader = new HuggingFaceDownloader(cdnBase: hub.BaseUrl);
        var ex = await Assert.ThrowsAsync<ModelVariantChecksumException>(() =>
            ModelVariantStore.PullAsync(v, downloader, null, default, CacheRoot, ModelsDir));

        Assert.Contains(v.Sha256, ex.Message);
        Assert.Contains(Sha(served), ex.Message);
        Assert.False(File.Exists(HubCache.MirrorPath(VariantRepo, VariantFile, ModelsDir)));   // not left where the resolver finds it
        Assert.Null(ModelVariantStore.ReadRecord(VariantRepo, VariantFile, ModelsDir));        // and never listed as the variant
    }

    [Fact]
    public async Task EnsureAsync_PullsOnceThenReusesTheVerifiedCopy()
    {
        var bytes = Payload();
        using var hub = new MiniHub(bytes);
        var v = Pinned(bytes);

        string first = await ModelVariantStore.EnsureAsync(v, true, () => new HuggingFaceDownloader(cdnBase: hub.BaseUrl), null, default, CacheRoot, ModelsDir);
        int gets = hub.GetCount;
        string second = await ModelVariantStore.EnsureAsync(v, false, null, null, default, CacheRoot, ModelsDir);

        Assert.Equal(first, second);
        Assert.Equal(1, gets);
        Assert.Equal(gets, hub.GetCount);
    }

    // ───────────────────────────── profile field ─────────────────────────────

    [Fact]
    public void Profile_Variant_RoundTripsThroughTheSourceGeneratedContext_AndIsOmittedWhenNull()
    {
        ModelProfileStore.Save("abl", new ModelProfile { From = BaseRepo + ":PQ2_0-mtp", Variant = "abliterated:kelsey", Temperature = 0.3f });
        ModelProfileStore.Save("plain", new ModelProfile { From = BaseRepo });

        Assert.Equal("abliterated:kelsey", ModelProfileStore.TryGet("abl")!.Variant);
        Assert.Null(ModelProfileStore.TryGet("plain")!.Variant);
        Assert.Contains("\"variant\": \"abliterated:kelsey\"", File.ReadAllText(Path.Combine(_root, "profiles", "abl.json")));
        Assert.DoesNotContain("variant", File.ReadAllText(Path.Combine(_root, "profiles", "plain.json")));
    }

    /// <summary>
    /// CLAUDE.md JSON DTO rule: an <c>init</c> initializer is silently dropped by the source-generated context. The oracle is direct construction
    /// (initializers are invisible to reflection): deserialising <c>{"from":"x"}</c> must equal <c>new ModelProfile { From = "x" }</c>
    /// property by property, so a defaulted <c>Variant</c> (or any other field) would show up here.
    /// </summary>
    [Fact]
    public void ModelProfile_DefaultsGuard_DeserialisingOnlyFrom_EqualsDirectConstruction()
    {
        Directory.CreateDirectory(Path.Combine(_root, "profiles"));
        File.WriteAllText(Path.Combine(_root, "profiles", "g.json"), """{"from":"x"}""");

        var parsed = ModelProfileStore.TryGet("g")!;
        var direct = new ModelProfile { From = "x" };
        var diffs = new List<string>();
        foreach (PropertyInfo p in typeof(ModelProfile).GetProperties(BindingFlags.Public | BindingFlags.Instance))
        {
            object? a = p.GetValue(direct), b = p.GetValue(parsed);
            if (!Equals(a, b)) diffs.Add($"{p.Name}: constructed {a ?? "null"} vs deserialised {b ?? "null"}");
        }
        Assert.True(diffs.Count == 0, string.Join("; ", diffs));
        Assert.Null(direct.Variant);   // the contract: no variant unless asked for
    }

    [Fact]
    public void ModelProfile_VariantIsAnInitOnlyPropertyWithoutAnInitializer()
    {
        // Complements the oracle above for the one new member: its default must stay "null" (stock), never a literal.
        Assert.Null(new ModelProfile().Variant);
        Assert.Equal(typeof(string), typeof(ModelProfile).GetProperty(nameof(ModelProfile.Variant))!.PropertyType);
    }

    [Fact]
    public void Merge_CarriesTheVariant_OuterProfileWins_AndAnInnerOneIsInherited()
    {
        ModelProfileStore.Save("inner", new ModelProfile { From = BaseRepo, Variant = "abliterated:heretic" });
        ModelProfileStore.Save("inherits", new ModelProfile { From = "inner", Temperature = 0.1f });
        ModelProfileStore.Save("overrides", new ModelProfile { From = "inner", Variant = "abliterated:kelsey" });

        Assert.Equal("abliterated:heretic", ModelProfileStore.Merge(ModelProfileStore.Resolve("inherits")!.Value.Chain).Variant);
        Assert.Equal("abliterated:kelsey", ModelProfileStore.Merge(ModelProfileStore.Resolve("overrides")!.Value.Chain).Variant);
    }

    // ───────────────────────────── server-side profile resolution ─────────────────────────────

    /// <summary>Points the index override at an entry that replaces the embedded heretic key with the test payload's repo/file/sha.</summary>
    private ModelVariant OverrideHeretic(byte[] payload)
    {
        string entry = EntryJson("abliterated", "heretic", VariantRepo, VariantFile, Sha(payload), @base: "prism-ml/Ternary-Bonsai-2.5-27B-GGUF");
        File.WriteAllText(Path.Combine(Directory.CreateDirectory(_root).FullName, "variants.json"), IndexJson(entry));
        return ModelVariantIndex.Load().Select("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "PQ2_0-mtp", "abliterated:heretic");
    }

    [Fact]
    public void ServerResolve_ProfileWithVariant_LoadsThePinnedVariantFile_NotTheStockOne()
    {
        var bytes = Payload();
        OverrideHeretic(bytes);
        string variantPath = PutInHubCache(VariantRepo, VariantFile, bytes);
        string stockPath = PutInHubCache("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", Payload(99));
        ModelProfileStore.Save("abl", new ModelProfile { From = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0-mtp", Variant = "abliterated" });
        ModelProfileStore.Save("stock", new ModelProfile { From = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0-mtp" });

        string? resolved = ServerStartup.ResolveModelPath("abl", null);
        string? stock = ServerStartup.ResolveModelPath("stock", null);

        Assert.NotNull(resolved);
        Assert.Equal(Sha(bytes), ModelVariantStore.Sha256Hex(resolved!));
        Assert.EndsWith(VariantFile, resolved!);
        Assert.NotNull(stock);
        Assert.EndsWith("Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", stock!);   // no variant on the profile: stock stays the default
        Assert.NotEqual(variantPath, stockPath);
    }

    [Fact]
    public void ServerResolve_ProfileVariantMissingFromTheIndex_Throws_NeverResolvesToStock()
    {
        PutInHubCache("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", Payload(99));
        ModelProfileStore.Save("bad", new ModelProfile { From = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0-mtp", Variant = "no-such-variant" });

        var ex = Assert.Throws<ModelVariantNotFoundException>(() => ServerStartup.ResolveModelPath("bad", null));
        Assert.Contains("abliterated:heretic", ex.Message);   // the message lists what does exist
    }

    [Fact]
    public void ServerResolve_ProfileVariantNotDownloaded_IsNull_AndTheNotFoundMessageNamesTheVariant()
    {
        ModelProfileStore.Save("abl", new ModelProfile { From = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0-mtp", Variant = "abliterated" });
        PutInHubCache("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", Payload(99));   // stock IS local

        Assert.Null(ServerStartup.ResolveModelPath("abl", null));   // not "fall back to the stock file that is present"
        string msg = ServerStartup.NotFoundMessage("abl");
        Assert.Contains("'abliterated' variant", msg);
        Assert.Contains("--variant abliterated", msg);
    }

    [Fact]
    public void ServerResolve_ProfileVariantFileWithWrongBytes_ThrowsChecksum()
    {
        OverrideHeretic(Payload(1));
        PutInHubCache(VariantRepo, VariantFile, Payload(2));
        ModelProfileStore.Save("abl", new ModelProfile { From = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0-mtp", Variant = "abliterated" });

        Assert.Throws<ModelVariantChecksumException>(() => ServerStartup.ResolveModelPath("abl", null));
    }

    [Fact]
    public void VariantOfModelId_ReadsTheSidecarForFileIds_AndTheProfileForProfileIds()
    {
        var bytes = Payload();
        PutInHubCache(VariantRepo, VariantFile, bytes);
        ModelVariantStore.FindVerifiedLocal(Pinned(bytes), ModelsDir, CacheRoot);
        ModelProfileStore.Save("abl", new ModelProfile { From = BaseRepo, Variant = "abliterated" });
        ModelProfileStore.Save("plain", new ModelProfile { From = BaseRepo });

        Assert.Equal("abliterated:one", ModelVariantStore.VariantOfModelId($"{VariantRepo}/{VariantFile}", ModelsDir));
        Assert.Equal("abliterated", ModelVariantStore.VariantOfModelId("abl", ModelsDir));
        Assert.Null(ModelVariantStore.VariantOfModelId("plain", ModelsDir));
        Assert.Null(ModelVariantStore.VariantOfModelId("some/stock/model.gguf", ModelsDir));
        Assert.Null(ModelVariantStore.VariantOfModelId(null, ModelsDir));
    }

    // ───────────────────────────── review fixes ─────────────────────────────

    [Fact]
    public void Index_SourcelessEntryBesideSiblingsOfTheSameTag_IsRefused_SoEverySpecIsSelectable()
    {
        // Parse: the same document.
        Assert.Throws<ModelVariantIndexException>(() => Index(
            EntryJson("abliterated", "heretic", "a/h", "h.gguf", Sha0), EntryJson("abliterated", "", "b/k", "k.gguf", new string('b', 64))));
        // An override that adds a source-less sibling to the embedded abliterated pair.
        Directory.CreateDirectory(_root);
        string o = Path.Combine(_root, "o2.json");
        File.WriteAllText(o, IndexJson(EntryJson("abliterated", "", "mine/x", "x.gguf", Sha0, @base: "prism-ml/Ternary-Bonsai-2.5-27B-GGUF")));
        var ex = Assert.Throws<ModelVariantIndexException>(() => ModelVariantIndex.Load(o));
        Assert.Contains("source", ex.Message);
        // Alone, or with a source, it is fine.
        Assert.Single(Index(EntryJson("abliterated", "", "a/h", "h.gguf", Sha0)).Entries);
        Assert.Equal(2, Index(EntryJson("abliterated", "one", "a/h", "h.gguf", Sha0), EntryJson("abliterated", "two", "b/k", "k.gguf", new string('b', 64))).Entries.Count);
    }

    [Fact]
    public async Task PullAsync_AnOlderSameSizeFileAtTheStorePath_IsNotRecordedAsTheVariant()
    {
        // Review item 1: LinkOrCopy keeps an existing same-size file, so the store entry could be an older stock pull while the blob is the
        // verified variant. The sidecar must describe what is at the returned path.
        var bytes = Payload(7);
        var older = Payload(8);   // same length, different content
        string mirror = HubCache.MirrorPath(VariantRepo, VariantFile, ModelsDir);
        Directory.CreateDirectory(Path.GetDirectoryName(mirror)!);
        File.WriteAllBytes(mirror, older);
        using var hub = new MiniHub(bytes);
        var v = Pinned(bytes);

        using var downloader = new HuggingFaceDownloader(cdnBase: hub.BaseUrl);
        var warnings = new List<string>();
        string path = await ModelVariantStore.PullAsync(v, downloader, null, default, CacheRoot, ModelsDir, warnings.Add);

        Assert.Equal(mirror, path);
        Assert.Equal(Sha(bytes), ModelVariantStore.Sha256Hex(path));                         // the returned file IS the pinned build
        // The move is never silent: one warning naming the stale path, its size, and that it is safe to delete.
        string warning = Assert.Single(warnings);
        Assert.Contains(".stale-", warning);
        Assert.Contains(Path.GetDirectoryName(mirror)!, warning);
        Assert.Contains("GiB", warning);
        Assert.Contains("safe to delete", warning);
        Assert.Equal("abliterated:one", ModelVariantStore.ReadRecord(VariantRepo, VariantFile, ModelsDir)!.Spec);
        string aside = Assert.Single(Directory.GetFiles(Path.GetDirectoryName(mirror)!, "*.stale-*"));
        Assert.Equal(older, await File.ReadAllBytesAsync(aside));                            // the old file was moved aside, not deleted
    }

    [Fact]
    public void VerifyDownloaded_WhenNoHardlinkWasPossible_NeverKeepsACopy_AndUsesTheCacheFileInPlace()
    {
        // The downloader falls back to copying into the store when a hardlink is impossible (another volume). A variant keeps no second copy:
        // the store copy is dropped and the hub-cache file is used in place (and, since it is not the store entry, no sidecar is written).
        var bytes = Payload();
        var v = Pinned(bytes);
        string blob = HubCache.BlobPath(VariantRepo, Sha(bytes), CacheRoot);
        string snap = HubCache.SnapshotFilePath(VariantRepo, Commit, VariantFile, CacheRoot);
        string mirror = HubCache.MirrorPath(VariantRepo, VariantFile, ModelsDir);
        foreach (string p in new[] { blob, snap, mirror })
        {
            Directory.CreateDirectory(Path.GetDirectoryName(p)!);
            File.WriteAllBytes(p, bytes);
        }
        var result = new HuggingFaceDownloader.HubCacheDownloadResult(blob, snap, mirror, bytes.Length, Hardlinked: false);

        string used = ModelVariantStore.VerifyDownloaded(v, result, ModelsDir);

        Assert.Equal(snap, used);
        Assert.False(File.Exists(mirror));
        Assert.Null(ModelVariantStore.ReadRecord(VariantRepo, VariantFile, ModelsDir));
        Assert.Equal(Sha(bytes), ModelVariantStore.Sha256Hex(used));
    }

    [Fact]
    public async Task PullAsync_AMatchingStoreEntryAlreadyThere_IsKeptAsIs()
    {
        var bytes = Payload();
        string mirror = HubCache.MirrorPath(VariantRepo, VariantFile, ModelsDir);
        Directory.CreateDirectory(Path.GetDirectoryName(mirror)!);
        File.WriteAllBytes(mirror, bytes);
        using var hub = new MiniHub(bytes);

        using var downloader = new HuggingFaceDownloader(cdnBase: hub.BaseUrl);
        await ModelVariantStore.PullAsync(Pinned(bytes), downloader, null, default, CacheRoot, ModelsDir);

        Assert.Empty(Directory.GetFiles(Path.GetDirectoryName(mirror)!, "*.stale-*"));
        Assert.NotNull(ModelVariantStore.ReadRecord(VariantRepo, VariantFile, ModelsDir));
    }

    [Fact]
    public async Task PullAsync_ACorruptCachedBlob_IsRemoved_SoARetryDownloadsAgain()
    {
        // Review item 4: a blob that does not match its own content-hash name used to stay (and a retry made 0 downloads).
        var bytes = Payload();
        string blob = HubCache.BlobPath(VariantRepo, Sha(bytes), CacheRoot);
        Directory.CreateDirectory(Path.GetDirectoryName(blob)!);
        File.WriteAllBytes(blob, Payload(99));
        using var hub = new MiniHub(bytes);
        var v = Pinned(bytes);
        using var downloader = new HuggingFaceDownloader(cdnBase: hub.BaseUrl);

        var ex = await Assert.ThrowsAsync<ModelVariantChecksumException>(() => ModelVariantStore.PullAsync(v, downloader, null, default, CacheRoot, ModelsDir));

        Assert.Contains("corrupt", ex.Message);
        Assert.False(File.Exists(blob));
        Assert.False(File.Exists(HubCache.SnapshotFilePath(VariantRepo, Commit, VariantFile, CacheRoot)));
        Assert.False(File.Exists(HubCache.MirrorPath(VariantRepo, VariantFile, ModelsDir)));
        Assert.Null(ModelVariantStore.ReadRecord(VariantRepo, VariantFile, ModelsDir));

        string path = await ModelVariantStore.PullAsync(v, downloader, null, default, CacheRoot, ModelsDir);   // the retry works and downloads once
        Assert.Equal(Sha(bytes), ModelVariantStore.Sha256Hex(path));
        Assert.Equal(1, hub.GetCount);
    }

    [Fact]
    public async Task PullAsync_StaleIndex_KeepsThePreExistingStoreEntry_AndNamesTheFilesToRemove()
    {
        var served = Payload(5);
        var existing = Payload(6);
        string mirror = HubCache.MirrorPath(VariantRepo, VariantFile, ModelsDir);
        Directory.CreateDirectory(Path.GetDirectoryName(mirror)!);
        File.WriteAllBytes(mirror, existing);
        using var hub = new MiniHub(served);
        using var downloader = new HuggingFaceDownloader(cdnBase: hub.BaseUrl);

        var ex = await Assert.ThrowsAsync<ModelVariantChecksumException>(() =>
            ModelVariantStore.PullAsync(Pinned(Payload(1)), downloader, null, default, CacheRoot, ModelsDir));

        Assert.Equal(existing, await File.ReadAllBytesAsync(mirror));                       // not ours to remove
        Assert.Contains(HubCache.BlobPath(VariantRepo, Sha(served), CacheRoot), ex.Message);   // the user is told exactly what to delete
        Assert.Contains(HubCache.SnapshotFilePath(VariantRepo, Commit, VariantFile, CacheRoot), ex.Message);
    }

    [Fact]
    public void FindVerifiedLocal_AnHfDownloadCopy_IsLinkedIntoTheStoreAndRecordedOnce()
    {
        // Review item 5: a copy fetched by `hf download` is adopted (hardlinked, never copied) so listings show it and it is not re-hashed.
        var bytes = Payload();
        var v = Pinned(bytes);
        PutInHubCache(VariantRepo, VariantFile, bytes);
        string mirror = HubCache.MirrorPath(VariantRepo, VariantFile, ModelsDir);
        Assert.False(File.Exists(mirror));

        Assert.Equal(mirror, ModelVariantStore.FindVerifiedLocal(v, ModelsDir, CacheRoot));

        Assert.True(File.Exists(mirror));
        Assert.Equal(mirror, ModelVariantStore.TryFindRecorded(v, ModelsDir));   // what /v1/models/variants reports as downloaded
        Assert.Equal(bytes.Length, ModelResolver.FileLength(mirror));
        // Second call is served from the sidecar: corrupt the snapshot copy and it still resolves (no re-hash of the source).
        File.WriteAllBytes(HubCache.SnapshotFilePath(VariantRepo, Commit, VariantFile, CacheRoot), new byte[bytes.Length]);
        Assert.Equal(mirror, ModelVariantStore.FindVerifiedLocal(v, ModelsDir, CacheRoot));
    }

    [Fact]
    public void FindVerifiedLocal_ADifferentFileAtTheStorePath_IsLeftAlone_AndTheVerifiedCopyIsUsed()
    {
        var bytes = Payload();
        string snap = PutInHubCache(VariantRepo, VariantFile, bytes);
        string mirror = HubCache.MirrorPath(VariantRepo, VariantFile, ModelsDir);
        Directory.CreateDirectory(Path.GetDirectoryName(mirror)!);
        File.WriteAllBytes(mirror, Payload(9));

        string? path = ModelVariantStore.FindVerifiedLocal(Pinned(bytes), ModelsDir, CacheRoot);

        Assert.Equal(Path.GetFullPath(snap), path);                                          // verified bytes, not the same-named stranger
        Assert.Equal(Payload(9), File.ReadAllBytes(mirror));
        Assert.Null(ModelVariantStore.ReadRecord(VariantRepo, VariantFile, ModelsDir));      // and nothing recorded for the stranger
    }

    [Fact]
    public void FindVerifiedLocal_ANewerSnapshotOfAnotherRevision_DoesNotHideTheValidPinnedOne()
    {
        // Review item 6: EnumerateLocal keeps only the newest snapshot of a repo/file; the pinned revision's snapshot must be tried too.
        var bytes = Payload();
        string pinned = PutInHubCache(VariantRepo, VariantFile, bytes);                       // snapshots/{Commit}/...
        string other = HubCache.SnapshotFilePath(VariantRepo, new string('f', 40), VariantFile, CacheRoot);
        Directory.CreateDirectory(Path.GetDirectoryName(other)!);
        File.WriteAllBytes(other, Payload(77));
        File.SetLastWriteTimeUtc(other, DateTime.UtcNow.AddHours(1));                        // the newer one wins the listing

        string? path = ModelVariantStore.FindVerifiedLocal(Pinned(bytes), ModelsDir, CacheRoot);

        Assert.NotNull(path);
        Assert.Equal(Sha(bytes), ModelVariantStore.Sha256Hex(path!));
    }

    [Fact]
    public void Codes_SurviveTheActivationStringPath()
    {
        // Review item 8: ServerState.EnsureActiveAsync returns the exception message; the HTTP layer recovers the code from it.
        var notFound = Assert.Throws<ModelVariantNotFoundException>(() => Two().Select(BaseRepo, null, "nope"));
        Assert.Equal("variant_not_found", AmbiguousModelReferenceException.CodeFor(notFound.Message));
        Assert.Equal("variant_not_found", AmbiguousModelReferenceException.CodeFor(
            Assert.Throws<ModelVariantNotFoundException>(() => ModelVariantIndex.SelectFor(@"C:\x.gguf", null, "v", Two())).Message));
        Assert.Equal("variant_not_found", AmbiguousModelReferenceException.CodeFor(
            Assert.Throws<ModelVariantNotFoundException>(() => Two().Select("x/y", null, "v")).Message));
        var v = Pinned(Payload(1));
        PutInHubCache(VariantRepo, VariantFile, Payload(2));
        var sum = Assert.Throws<ModelVariantChecksumException>(() => ModelVariantStore.FindVerifiedLocal(v, ModelsDir, CacheRoot));
        Assert.Equal("variant_checksum_mismatch", AmbiguousModelReferenceException.CodeFor(sum.Message));
        Assert.Equal("variant_index_invalid", AmbiguousModelReferenceException.CodeFor(
            Assert.Throws<ModelVariantIndexException>(() => ModelVariantIndex.Parse("{ nope", "t")).Message));
        Assert.Equal("model_not_found", AmbiguousModelReferenceException.CodeFor("Model not found: x"));   // unchanged for everything else
    }

    [Fact]
    public async Task ActivationOfAProfileWithAMissingVariant_ReportsVariantNotFound_NotModelNotFound()
    {
        ModelProfileStore.Save("bad", new ModelProfile { From = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:PQ2_0-mtp", Variant = "no-such-variant" });
        var state = new ServerState { Options = new ServerOptions { Model = "x", ModelId = "x" } };

        string? error = await state.EnsureActiveAsync("bad", null, default);

        Assert.NotNull(error);
        Assert.Equal("variant_not_found", AmbiguousModelReferenceException.CodeFor(error!));
        Assert.Contains("abliterated:heretic", error);
    }

    [Fact]
    public async Task Downloader_HonoursHfEndpoint_SoTestsCanPointItAtADeadPort()
    {
        var bytes = Payload();
        using var hub = new MiniHub(bytes);
        Environment.SetEnvironmentVariable("HF_ENDPOINT", hub.BaseUrl);
        using var downloader = new HuggingFaceDownloader();   // no explicit cdnBase
        await ModelVariantStore.PullAsync(Pinned(bytes), downloader, null, default, CacheRoot, ModelsDir);
        Assert.Equal(1, hub.GetCount);

        Environment.SetEnvironmentVariable("HF_ENDPOINT", "http://127.0.0.1:9");
        using var dead = new HuggingFaceDownloader();
        await Assert.ThrowsAnyAsync<HttpRequestException>(() => dead.DownloadToHubCacheAsync("a/b", "c.gguf", null, CacheRoot, ModelsDir));
    }

    /// <summary>
    /// CLAUDE.md JSON rule for a new context: an <c>init</c> initializer is dropped by source generation, so every deserialisable type of
    /// the internal <c>ModelVariantJsonContext</c> (reached by reflection) must equal direct construction when <c>{}</c> is read.
    /// </summary>
    [Theory]
    [InlineData("DotLLM.HuggingFace.ModelVariantJsonContext")]
    [InlineData("DotLLM.HuggingFace.ModelProfileJsonContext")]
    public void JsonContexts_DefaultsGuard_EveryTypeRoundTripsItsConstructionDefaults(string contextTypeName)
    {
        var ctxType = typeof(ModelVariantIndex).Assembly.GetType(contextTypeName)!;
        var context = (System.Text.Json.Serialization.JsonSerializerContext)ctxType.GetProperty("Default", BindingFlags.Public | BindingFlags.Static)!.GetValue(null)!;
        // The same enumeration JsonContextDefaultsTests uses: every JsonTypeInfo<T> property of the generated context.
        var types = ctxType.GetProperties(BindingFlags.Public | BindingFlags.Instance)
            .Select(p => p.PropertyType)
            .Where(t => t.IsGenericType && t.GetGenericTypeDefinition() == typeof(System.Text.Json.Serialization.Metadata.JsonTypeInfo<>))
            .Select(t => t.GetGenericArguments()[0])
            .Where(t => t is { IsClass: true, IsAbstract: false } && t != typeof(string) && !t.IsArray && !typeof(System.Collections.IEnumerable).IsAssignableFrom(t))
            .Distinct().ToList();
        Assert.NotEmpty(types);
        if (contextTypeName.EndsWith("ModelVariantJsonContext", StringComparison.Ordinal))
            Assert.Contains(typeof(ModelVariantDto), types);   // the nested entry DTO is covered too

        var failures = new List<string>();
        foreach (Type type in types)
        {
            object direct = Activator.CreateInstance(type, nonPublic: true)!;
            object? parsed = JsonSerializer.Deserialize("{}", type, context);
            Assert.NotNull(parsed);
            foreach (PropertyInfo p in type.GetProperties(BindingFlags.Public | BindingFlags.Instance).Where(p => p.CanRead && p.GetIndexParameters().Length == 0))
            {
                object? a = p.GetValue(direct), b = p.GetValue(parsed);
                bool same = a is Array xa && b is Array xb ? xa.Length == xb.Length : Equals(a, b);
                if (!same) failures.Add($"{type.Name}.{p.Name}: constructed {a ?? "null"} vs deserialised {b ?? "null"}");
            }
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    // ───────────────────────────── loopback hub ─────────────────────────────

    /// <summary>Serves one payload for any <c>/{owner}/{repo}/resolve/{rev}/{file}</c>, with the LFS identity headers of the real Hub.</summary>
    private sealed class MiniHub : IDisposable
    {
        private readonly HttpListener _listener = new();
        private readonly byte[] _payload;
        private readonly List<string> _requests = [];
        public int GetCount;

        public string BaseUrl { get; }

        public IReadOnlyList<string> Requests { get { lock (_requests) return _requests.ToList(); } }

        public MiniHub(byte[] payload)
        {
            _payload = payload;
            var l = new System.Net.Sockets.TcpListener(IPAddress.Loopback, 0);
            l.Start();
            int port = ((IPEndPoint)l.LocalEndpoint).Port;
            l.Stop();
            BaseUrl = $"http://127.0.0.1:{port}";
            _listener.Prefixes.Add(BaseUrl + "/");
            _listener.Start();
            _ = Task.Run(async () =>
            {
                while (true)
                {
                    HttpListenerContext ctx;
                    try { ctx = await _listener.GetContextAsync(); } catch { return; }
                    _ = Task.Run(() => Handle(ctx));
                }
            });
        }

        private async Task Handle(HttpListenerContext ctx)
        {
            try
            {
                lock (_requests) _requests.Add(ctx.Request.Url!.AbsolutePath);
                string sha = Convert.ToHexStringLower(SHA256.HashData(_payload));
                ctx.Response.Headers["ETag"] = $"\"{sha}\"";
                ctx.Response.Headers["X-Linked-Etag"] = $"\"{sha}\"";
                ctx.Response.Headers["X-Repo-Commit"] = Commit;
                ctx.Response.Headers["X-Linked-Size"] = _payload.Length.ToString();
                ctx.Response.ContentLength64 = _payload.Length;
                if (ctx.Request.HttpMethod != "HEAD")
                {
                    Interlocked.Increment(ref GetCount);
                    await ctx.Response.OutputStream.WriteAsync(_payload);
                }
                ctx.Response.Close();
            }
            catch { try { ctx.Response.Abort(); } catch { } }
        }

        public void Dispose()
        {
            try { _listener.Stop(); _listener.Close(); } catch { }
        }
    }
}
