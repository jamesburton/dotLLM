using System.Net;
using System.Security.Cryptography;
using System.Text.Json;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.HuggingFace;
using DotLLM.Server;
using DotLLM.Server.Endpoints;
using Xunit;

namespace DotLLM.Tests.Unit.HuggingFace;

/// <summary>
/// Issue #2111: LoRA adapter variants in the variants index (a variant that is the stock base file plus an adapter applied at runtime).
/// Index schema and validation, path-only APIs refusing adapter entries, two-file verification (no sidecar on the stock base, a kind-marked
/// sidecar on the adapter), the model id that keeps a variant apart from the stock id, server activation (the adapter is decided afresh per load),
/// and the listings. No test touches the real Hub: downloads run against a loopback listener serving a few KiB.
/// </summary>
[Collection("SequentialFileIO")]   // DOTLLM_PROFILES_DIR / DOTLLM_MODELS_DIR / HF_HUB_CACHE / DOTLLM_VARIANTS_FILE are process-global
public sealed class ModelAdapterVariantsTests : IDisposable
{
    private const string BaseRepo = "acme/base-GGUF";
    private const string BaseFile = "base-PQ2_0-mtp.gguf";
    private const string AdapterRepo = "evil/lora-GGUF";
    private const string AdapterFile = "lora.gguf";
    private const string BaseCommit = "0123456789abcdef0123456789abcdef01234567";
    private const string AdapterCommit = "fedcba9876543210fedcba9876543210fedcba98";
    private const string StockId = BaseRepo + "/" + BaseFile;
    private const string VariantId = StockId + "+abliterated+lora";

    private readonly string _root = Path.Combine(Path.GetTempPath(), "dotllm-2111-" + Guid.NewGuid().ToString("N"));
    private string CacheRoot => Path.Combine(_root, "hub");
    private string ModelsDir => Path.Combine(_root, "models");
    private readonly Dictionary<string, string?> _env = [];
    private readonly List<ServerState> _states = [];

    public ModelAdapterVariantsTests()
    {
        foreach (string k in new[] { "DOTLLM_PROFILES_DIR", "DOTLLM_MODELS_DIR", "HF_HUB_CACHE", "DOTLLM_VARIANTS_FILE", "OLLAMA_MODELS", "HF_ENDPOINT" })
            _env[k] = Environment.GetEnvironmentVariable(k);
        Environment.SetEnvironmentVariable("DOTLLM_PROFILES_DIR", Path.Combine(_root, "profiles"));
        Environment.SetEnvironmentVariable("DOTLLM_MODELS_DIR", ModelsDir);
        Environment.SetEnvironmentVariable("HF_HUB_CACHE", CacheRoot);
        Environment.SetEnvironmentVariable("OLLAMA_MODELS", Path.Combine(_root, "ollama"));
        Environment.SetEnvironmentVariable("DOTLLM_VARIANTS_FILE", Path.Combine(_root, "variants.json"));
        Environment.SetEnvironmentVariable("HF_ENDPOINT", "http://127.0.0.1:9");   // a test that reaches the real Hub fails at once on a dead port
    }

    public void Dispose()
    {
        foreach (var s in _states) { try { s.Dispose(); } catch { } }
        foreach (var (k, v) in _env) Environment.SetEnvironmentVariable(k, v);
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    // ───────────────────────────── helpers ─────────────────────────────

    private static byte[] Payload(int seed, int n = 4096)
    {
        var b = new byte[n];
        new Random(seed).NextBytes(b);
        return b;
    }

    private static string Sha(byte[] b) => Convert.ToHexStringLower(SHA256.HashData(b));

    private static readonly byte[] BaseBytes = Payload(1);
    private static readonly byte[] AdapterBytes = Payload(2, 2048);

    private static string AdapterEntryJson(string source = "lora", string quant = "PQ2_0-mtp", string? baseSha = null, string? adapterSha = null,
        string scale = "1.25", string adapterRevision = AdapterCommit, string adapterRepo = AdapterRepo, string adapterFile = AdapterFile,
        string adapterLicense = "Apache-2.0", string @base = BaseRepo, string baseRevision = BaseCommit) =>
        $$"""
        {"base":"{{@base}}","quant":"{{quant}}","variant":"abliterated","source":"{{source}}","repo":"{{BaseRepo}}","file":"{{BaseFile}}",
         "revision":"{{baseRevision}}","sha256":"{{baseSha ?? Sha(BaseBytes)}}","license":"Apache-2.0",
         "adapter":{"repo":"{{adapterRepo}}","file":"{{adapterFile}}","revision":"{{adapterRevision}}","sha256":"{{adapterSha ?? Sha(AdapterBytes)}}",
                    "size_bytes":{{AdapterBytes.Length}},"license":"{{adapterLicense}}","scale":{{scale}} } }
        """;

    private static string WholeFileEntryJson(string source = "other") =>
        $$"""{"base":"{{BaseRepo}}","quant":"PQ2_0-mtp","variant":"abliterated","source":"{{source}}","repo":"x/y","file":"v.gguf","revision":"{{BaseCommit}}","sha256":"{{new string('a', 64)}}","license":"Apache-2.0"}""";

    private static string IndexJson(int version, params string[] entries) => $$"""{"version":{{version}},"variants":[{{string.Join(",", entries)}}]}""";

    private static ModelVariantIndex Index(params string[] entries) => ModelVariantIndex.Parse(IndexJson(2, entries), "test");

    private ModelVariant Entry() => Index(AdapterEntryJson()).Entries[0];

    private string Put(string repo, string commit, string file, byte[] content)
    {
        string p = HubCache.SnapshotFilePath(repo, commit, file, CacheRoot);
        Directory.CreateDirectory(Path.GetDirectoryName(p)!);
        File.WriteAllBytes(p, content);
        return p;
    }

    /// <summary>Writes the effective index (the override file) with a valid adapter entry for the test payloads and returns it.</summary>
    private ModelVariant InstallIndex(params string[] entries)
    {
        Directory.CreateDirectory(_root);
        File.WriteAllText(Path.Combine(_root, "variants.json"), IndexJson(2, entries.Length == 0 ? [AdapterEntryJson()] : entries));
        return ModelVariantIndex.Load().Entries.First(e => e.IsAdapter && e.Repo == BaseRepo);   // the test entry (the embedded ones pin the real prism-ml base)
    }

    // ───────────────────────────── the embedded index ─────────────────────────────

    [Fact]
    public void EmbeddedIndex_ListsBothAdapters_PinnedToTheStockBase_AfterHereticAndKelsey_AllApache()
    {
        var all = ModelVariantIndex.Embedded().For("prism-ml/Ternary-Bonsai-2.5-27B-GGUF");
        Assert.Equal(["abliterated:heretic", "abliterated:kelsey", "abliterated:atomicchat-lora", "abliterated:gyr0zepp-lora"], all.Select(e => e.Spec));

        var atomic = all[2];
        Assert.True(atomic.IsAdapter);
        Assert.Equal("PQ2_0-mtp", atomic.Quant);
        // repo/file/revision/sha256 pin the STOCK base (the sha is the stock PQ2_0-mtp blob), the adapter block pins the adapter
        Assert.Equal("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", atomic.Repo);
        Assert.Equal("Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", atomic.File);
        Assert.Equal("ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23", atomic.Sha256);
        Assert.Equal("AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-LoRA-GGUF", atomic.Adapter!.Repo);
        Assert.Equal("0573a04fa75ffbf72282e5cff13ae95b05fe6598b653d296c6007cffdb82430d", atomic.Adapter.Sha256);
        Assert.Equal(1.0f, atomic.Adapter.Scale);                                   // 1.0 removes the direction exactly; the card's 1.25 over-ablates (James, 2026-12-02)

        var gyr = all[3];
        Assert.Equal("gyr0zepp/Ternary-Bonsai-2.5-27B-Ablation-LoRA-GGUF", gyr.Adapter!.Repo);
        Assert.Equal("3d51c4c275a27226d46354a37dd49f29226d4dc5295a6bb8f05be5593dd5c81d", gyr.Adapter.Sha256);
        Assert.Equal(1.0f, gyr.Adapter.Scale);
        Assert.Equal(atomic.Sha256, gyr.Sha256);                                     // both ride the same stock base file

        Assert.All(new[] { atomic, gyr }, e =>
        {
            Assert.Equal("Apache-2.0", e.License);
            Assert.Equal("Apache-2.0", e.Adapter!.License);                          // licence gating is undecided: Apache-2.0 only
            Assert.Equal(40, e.Adapter.Revision.Length);
            Assert.Equal(40, e.Revision.Length);
        });
    }

    [Fact]
    public void EmbeddedIndex_BareAbliterated_StillSelectsHeretic_NotAnAdapter()
    {
        var picked = ModelVariantIndex.Embedded().Select("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "PQ2_0-mtp", "abliterated");
        Assert.Equal("abliterated:heretic", picked.Spec);
        Assert.False(picked.IsAdapter);
        Assert.True(ModelVariantIndex.Embedded().Select("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "PQ2_0-mtp", "abliterated:atomicchat-lora").IsAdapter);
    }

    // ───────────────────────────── schema / validation ─────────────────────────────

    [Fact]
    public void Parse_AnAdapterEntryNeedsVersion2_SoAnOlderBuildRefusesRatherThanServeStockUnderTheVariantsName()
    {
        string entry = AdapterEntryJson();
        Assert.Throws<ModelVariantIndexException>(() => ModelVariantIndex.Parse(IndexJson(1, entry), "t"));   // an adapter entry in a version-1 file
        Assert.Throws<ModelVariantIndexException>(() => ModelVariantIndex.Parse(IndexJson(3, entry), "t"));   // an unknown future version
        Assert.Single(ModelVariantIndex.Parse(IndexJson(2, entry), "t").Entries);
        Assert.Single(ModelVariantIndex.Parse(IndexJson(1, WholeFileEntryJson()), "t").Entries);              // a whole-file index may stay version 1
        Assert.Single(ModelVariantIndex.Parse(IndexJson(2, WholeFileEntryJson()), "t").Entries);
    }

    [Fact]
    public void Parse_RejectsInvalidAdapterBlocks()
    {
        Assert.Single(Index(AdapterEntryJson()).Entries);

        foreach (string badRev in new[] { "main", "0123", new string('g', 40), new string('a', 39), new string('a', 41), "../x" })
            Assert.Throws<ModelVariantIndexException>(() => Index(AdapterEntryJson(adapterRevision: badRev)));        // only a 40-hex commit pins
        foreach (string badSha in new[] { "abc", new string('z', 64) })
            Assert.Throws<ModelVariantIndexException>(() => Index(AdapterEntryJson(adapterSha: badSha)));
        foreach (string badRepo in new[] { "x/../../out", "../a/b", "a/b/c", "a", "a\\b", "C:/b" })
            Assert.Throws<ModelVariantIndexException>(() => Index(AdapterEntryJson(adapterRepo: badRepo)));
        foreach (string badFile in new[] { "../x.gguf", "a/../x.gguf", "a:ads.gguf", "a\\b.gguf", "dir//f.gguf", "/abs.gguf", "C:/x.gguf" })
            Assert.Throws<ModelVariantIndexException>(() => Index(AdapterEntryJson(adapterFile: badFile)));
        foreach (string badScale in new[] { "0", "-1", "17", "1e400", "null" })
            Assert.Throws<ModelVariantIndexException>(() => Index(AdapterEntryJson(scale: badScale)));               // finite, > 0, <= 16, present
        Assert.Throws<ModelVariantIndexException>(() => Index(AdapterEntryJson(adapterLicense: " ")));              // the adapter's licence is required too
    }

    [Fact]
    public void Parse_AnAdapterThatIsTheBaseFile_IsRefused()
    {
        string entry = $$"""
            {"base":"{{BaseRepo}}","quant":"PQ2_0-mtp","variant":"abliterated","source":"x","repo":"{{BaseRepo}}","file":"{{BaseFile}}","revision":"{{BaseCommit}}","sha256":"{{Sha(BaseBytes)}}","license":"Apache-2.0",
             "adapter":{"repo":"{{BaseRepo}}","file":"{{BaseFile}}","revision":"{{AdapterCommit}}","sha256":"{{Sha(AdapterBytes)}}","license":"Apache-2.0","scale":1 } }
            """;
        Assert.Throws<ModelVariantIndexException>(() => Index(entry));
    }

    [Fact]
    public void Select_TheAdapterEntryIsChosenOnlyByItsOwnSource_AndCarriesItsDefaultScale()
    {
        var ix = Index(WholeFileEntryJson("first"), AdapterEntryJson("lora"));
        Assert.False(ix.Select(BaseRepo, "PQ2_0-mtp", "abliterated").IsAdapter);                         // first entry wins a bare tag
        var lora = ix.Select(BaseRepo, "PQ2_0-mtp", "abliterated:lora");
        Assert.True(lora.IsAdapter);
        Assert.Equal(1.25f, lora.Adapter!.Scale);
        Assert.Contains("base + LoRA adapter from evil/lora-GGUF", ix.Describe(BaseRepo));
    }

    // ───────────────────────────── path-only APIs cannot silently drop the adapter ─────────────────────────────

    [Fact]
    public async Task PathOnlyApis_RefuseAnAdapterEntry_BecauseReturningTheBasePathWouldRunStockUnderTheVariantsName()
    {
        var v = Entry();
        Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);
        Put(AdapterRepo, AdapterCommit, AdapterFile, AdapterBytes);

        Assert.Equal("variant_adapter_entry", Assert.Throws<ModelVariantException>(() => ModelVariantStore.FindVerifiedLocal(v, ModelsDir, CacheRoot)).Code);
        Assert.Throws<ModelVariantException>(() => ModelVariantStore.TryFindRecorded(v, ModelsDir));
        await Assert.ThrowsAsync<ModelVariantException>(() => ModelVariantStore.EnsureAsync(v, false, null, null, default, CacheRoot, ModelsDir));
        using var downloader = new HuggingFaceDownloader();
        await Assert.ThrowsAsync<ModelVariantException>(() => ModelVariantStore.PullAsync(v, downloader, null, default, CacheRoot, ModelsDir));
    }

    // ───────────────────────────── two-file verification ─────────────────────────────

    [Fact]
    public void FindResolvedLocal_VerifiesBothFiles_RecordsTheAdapterAsAdapter_AndNeverMarksTheStockBaseAsAVariant()
    {
        var v = InstallIndex();
        string basePath = Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);
        string adapterPath = Put(AdapterRepo, AdapterCommit, AdapterFile, AdapterBytes);

        var r = ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot)!;

        Assert.NotNull(r);
        Assert.Equal(BaseBytes, File.ReadAllBytes(r.ModelPath));
        Assert.Equal(AdapterBytes, File.ReadAllBytes(r.AdapterPath!));
        Assert.Equal(1.25f, r.AdapterScale);
        // The sidecar sits on the ADAPTER and says so ...
        var rec = ModelVariantStore.ReadRecord(AdapterRepo, AdapterFile, ModelsDir)!;
        Assert.True(rec.IsAdapter);
        Assert.Equal("abliterated:lora", rec.Spec);
        Assert.Equal(1.25, rec.Scale);
        Assert.Equal($"{BaseRepo}/{BaseFile}", rec.AppliesTo);
        // ... and never on the stock base: it must keep listing as a stock file, or every listing would show stock as "abliterated".
        Assert.Null(ModelVariantStore.ReadRecord(BaseRepo, BaseFile, ModelsDir));
        Assert.False(File.Exists(ModelVariantStore.SidecarPath(BaseRepo, BaseFile, ModelsDir)));
        Assert.Null(ModelVariantStore.VariantOfModelId(StockId, ModelsDir));
        Assert.Equal("abliterated:lora", ModelVariantStore.VariantOfModelId(VariantId, ModelsDir));
        Assert.NotNull(basePath); Assert.NotNull(adapterPath);
    }

    [Fact]
    public void FindResolvedLocal_AnAdapterThatIsNotThePinnedFile_Throws_NeverFallsBackToTheBaseAlone()
    {
        var v = Entry();
        Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);
        Put(AdapterRepo, AdapterCommit, AdapterFile, Payload(99, 2048));

        var ex = Assert.Throws<ModelVariantChecksumException>(() => ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot));
        Assert.Contains(v.Adapter!.Sha256, ex.Message);
        Assert.Null(ModelVariantStore.ReadRecord(AdapterRepo, AdapterFile, ModelsDir));
    }

    [Fact]
    public void FindResolvedLocal_ABaseThatIsNotThePinnedFile_Throws()
    {
        var v = Entry();
        Put(BaseRepo, BaseCommit, BaseFile, Payload(98));
        Put(AdapterRepo, AdapterCommit, AdapterFile, AdapterBytes);

        var ex = Assert.Throws<ModelVariantChecksumException>(() => ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot));
        Assert.Contains(v.Sha256, ex.Message);
        Assert.False(File.Exists(HubCache.MirrorPath(BaseRepo, BaseFile, ModelsDir) + ".dotllm-verified.json"));   // a failed check caches nothing
    }

    [Fact]
    public void FindResolvedLocal_MissingAdapterOrMissingBase_IsNull_NeverHalfAVariant()
    {
        var v = Entry();
        Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);
        Assert.Null(ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot));                                 // adapter missing

        string adapterPath = Put(AdapterRepo, AdapterCommit, AdapterFile, AdapterBytes);
        Assert.NotNull(ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot));

        File.Delete(HubCache.SnapshotFilePath(BaseRepo, BaseCommit, BaseFile, CacheRoot));
        File.Delete(HubCache.MirrorPath(BaseRepo, BaseFile, ModelsDir));
        Assert.Null(ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot));                                 // base missing
        Assert.NotNull(adapterPath);
    }

    [Fact]
    public void TheBaseVerificationCache_IsNotBlind_AFileChangedAfterVerificationIsHashedAgainAndRejected()
    {
        var v = Entry();
        Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);
        Put(AdapterRepo, AdapterCommit, AdapterFile, AdapterBytes);
        var first = ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot)!;
        Assert.NotNull(ModelVariantStore.TryFindRecordedResolved(v, ModelsDir));                                   // recorded: listings need no hashing

        // Same length, different bytes, later write time: the recorded verification must not be trusted.
        var tampered = (byte[])BaseBytes.Clone();
        tampered[100] ^= 0xFF;
        string real = ModelResolver.ResolveLinks(first.ModelPath);
        File.WriteAllBytes(real, tampered);
        File.SetLastWriteTimeUtc(real, DateTime.UtcNow.AddMinutes(5));

        Assert.Null(ModelVariantStore.TryFindRecordedResolved(v, ModelsDir));
        Assert.Throws<ModelVariantChecksumException>(() => ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot));
    }

    [Fact]
    public void TryFindRecordedResolved_NeedsBothFilesOnRecord()
    {
        var v = Entry();
        Assert.Null(ModelVariantStore.TryFindRecordedResolved(v, ModelsDir));
        Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);
        Put(AdapterRepo, AdapterCommit, AdapterFile, AdapterBytes);
        Assert.Null(ModelVariantStore.TryFindRecordedResolved(v, ModelsDir));                                      // present but never verified: not "recorded"
        ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot);
        Assert.NotNull(ModelVariantStore.TryFindRecordedResolved(v, ModelsDir));
    }

    // ───────────────────────────── download ─────────────────────────────

    [Fact]
    public async Task EnsureResolvedAsync_DownloadsAdapterAndBase_FromTheirPinnedRevisions_AndVerifiesBoth()
    {
        var v = Entry();
        using var hub = new MultiHub(new() { [$"/{AdapterRepo}/resolve/{AdapterCommit}/{AdapterFile}"] = AdapterBytes, [$"/{BaseRepo}/resolve/{BaseCommit}/{BaseFile}"] = BaseBytes });

        var r = await ModelVariantStore.EnsureResolvedAsync(v, true, () => new HuggingFaceDownloader(cdnBase: hub.BaseUrl), null, default, CacheRoot, ModelsDir);

        Assert.Equal(BaseBytes, await File.ReadAllBytesAsync(r.ModelPath));
        Assert.Equal(AdapterBytes, await File.ReadAllBytesAsync(r.AdapterPath!));
        Assert.Equal("abliterated:lora", ModelVariantStore.ReadRecord(AdapterRepo, AdapterFile, ModelsDir)!.Spec);
        Assert.Null(ModelVariantStore.ReadRecord(BaseRepo, BaseFile, ModelsDir));
        Assert.DoesNotContain(hub.Requests, q => q.Contains("/resolve/main/", StringComparison.Ordinal));          // pinned revisions only
        int gets = hub.GetCount;

        var again = await ModelVariantStore.EnsureResolvedAsync(v, false, null, null, default, CacheRoot, ModelsDir);   // nothing to download the second time
        Assert.Equal(r.ModelPath, again.ModelPath);
        Assert.Equal(gets, hub.GetCount);
    }

    [Fact]
    public async Task EnsureResolvedAsync_HubServesOtherBaseBytes_FailsAndLeavesNoRecord()
    {
        var v = Entry();
        using var hub = new MultiHub(new() { [$"/{AdapterRepo}/resolve/{AdapterCommit}/{AdapterFile}"] = AdapterBytes, [$"/{BaseRepo}/resolve/{BaseCommit}/{BaseFile}"] = Payload(77) });

        await Assert.ThrowsAsync<ModelVariantChecksumException>(() =>
            ModelVariantStore.EnsureResolvedAsync(v, true, () => new HuggingFaceDownloader(cdnBase: hub.BaseUrl), null, default, CacheRoot, ModelsDir));

        Assert.False(File.Exists(HubCache.MirrorPath(BaseRepo, BaseFile, ModelsDir)));
        Assert.Null(ModelVariantStore.TryFindRecordedResolved(v, ModelsDir));
    }

    [Fact]
    public async Task EnsureResolvedAsync_WithoutPull_NamesThePullCommand_WhenAFileIsMissing()
    {
        var v = Entry();
        Put(AdapterRepo, AdapterCommit, AdapterFile, AdapterBytes);   // adapter present, base absent
        var ex = await Assert.ThrowsAsync<ModelVariantNotDownloadedException>(() =>
            ModelVariantStore.EnsureResolvedAsync(v, false, null, null, default, CacheRoot, ModelsDir));
        Assert.Contains("--variant abliterated:lora", ex.Message);
        Assert.Contains(BaseFile, ex.Message);
    }

    [Fact]
    public async Task PullJob_ForAnAdapterVariant_FetchesTheAdapterThenTheBase_AndCompletesOnlyWhenBothMatchTheirPins()
    {
        var v = Entry();
        using var hub = new MultiHub(new() { [$"/{AdapterRepo}/resolve/{AdapterCommit}/{AdapterFile}"] = AdapterBytes, [$"/{BaseRepo}/resolve/{BaseCommit}/{BaseFile}"] = BaseBytes });
        using var manager = new ModelPullManager(() => new HuggingFaceDownloader(cdnBase: hub.BaseUrl), CacheRoot, ModelsDir);

        var job = manager.StartVariant(v);
        await job.WaitAsync();
        var dto = job.ToDto();

        Assert.Equal("completed", dto.Status);
        Assert.Equal("abliterated:lora", dto.Variant);
        Assert.Equal(BaseFile, dto.Filename);                                   // the job's own file is the stock base ...
        Assert.Equal(Sha(BaseBytes), dto.VerifiedSha256);
        Assert.NotNull(dto.AdapterPath);                                         // ... and the adapter rode along, verified
        Assert.Equal(Sha(AdapterBytes), dto.AdapterSha256);
        Assert.Equal(AdapterBytes, await File.ReadAllBytesAsync(dto.AdapterPath!));
        Assert.Null(ModelVariantStore.ReadRecord(BaseRepo, BaseFile, ModelsDir));   // still no variant sidecar on the base
        Assert.NotNull(ModelVariantStore.TryFindRecordedResolved(v, ModelsDir));
    }

    [Fact]
    public async Task PullJob_ForAnAdapterVariant_FailsWhenTheAdapterIsNotThePinnedFile()
    {
        var v = Entry();
        using var hub = new MultiHub(new() { [$"/{AdapterRepo}/resolve/{AdapterCommit}/{AdapterFile}"] = Payload(55, 2048), [$"/{BaseRepo}/resolve/{BaseCommit}/{BaseFile}"] = BaseBytes });
        using var manager = new ModelPullManager(() => new HuggingFaceDownloader(cdnBase: hub.BaseUrl), CacheRoot, ModelsDir);

        var job = manager.StartVariant(v);
        await job.WaitAsync();

        Assert.Equal("failed", job.ToDto().Status);
        Assert.Contains("sha256 mismatch", job.ToDto().Error);
        Assert.Null(job.ToDto().AdapterPath);
    }

    // ───────────────────────────── ids ─────────────────────────────

    [Fact]
    public void TheVariantsId_IsTheStockIdPlusASuffix_ItParsesOnlyForAnIndexedEntry_AndNeverEqualsTheStockId()
    {
        var ix = Index(AdapterEntryJson(), WholeFileEntryJson());
        var v = ix.Entries[0];
        Assert.Equal(VariantId, AdapterVariantId.Of(v));
        Assert.NotEqual(StockId, AdapterVariantId.Of(v));
        Assert.Equal(StockId, AdapterVariantId.BaseIdOf(v));
        Assert.Same(v, AdapterVariantId.TryParse(VariantId, ix));
        Assert.Same(v, AdapterVariantId.TryParse(VariantId.ToUpperInvariant(), ix));
        Assert.Null(AdapterVariantId.TryParse(StockId, ix));                                      // the plain base id is never a variant
        Assert.Null(AdapterVariantId.TryParse(StockId + "+abliterated+nobody", ix));              // an unknown source
        Assert.Null(AdapterVariantId.TryParse(StockId + "+abliterated+other", ix));               // a whole-file entry is not an adapter variant
        Assert.Null(AdapterVariantId.TryParse("", ix));
        Assert.Null(AdapterVariantId.TryParse(null, ix));
    }

    // ───────────────────────────── server: model identity and activation ─────────────────────────────

    private string InstallBothFiles()
    {
        InstallIndex();
        Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);
        Put(AdapterRepo, AdapterCommit, AdapterFile, AdapterBytes);
        return HubCache.SnapshotFilePath(BaseRepo, BaseCommit, BaseFile, CacheRoot);
    }

    [Fact]
    public void Server_TheVariantsIdResolvesToTheBaseFile_ButKeepsItsOwnModelId()
    {
        InstallBothFiles();

        string? path = ServerStartup.ResolveModelPath(VariantId, null);
        var adapter = ServerStartup.ResolveVariantAdapter(VariantId)!.Value;

        Assert.NotNull(path);
        Assert.Equal(BaseBytes, File.ReadAllBytes(path!));
        Assert.Equal(VariantId, ServerStartup.ModelIdFor(VariantId, path!));                       // not collapsed to the stock id
        Assert.Equal(AdapterBytes, File.ReadAllBytes(adapter.AdapterPath));
        Assert.Equal(1.25f, adapter.Scale);
        Assert.Equal("abliterated:lora", adapter.Spec);
        Assert.Null(ServerStartup.ResolveVariantAdapter(StockId));                                 // the stock id carries no adapter
        Assert.NotEqual(ServerStartup.ModelIdFor(StockId, path!), ServerStartup.ModelIdFor(VariantId, path!));
    }

    [Fact]
    public void Server_AVariantWhoseAdapterIsMissing_FailsToResolveItsAdapter_NeverLoadsWithout()
    {
        InstallIndex();
        Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);                                             // base only
        Assert.Throws<ModelVariantNotDownloadedException>(() => ServerStartup.ResolveVariantAdapter(VariantId));
        Assert.Null(ServerStartup.ResolveModelPath(VariantId, null));                               // and the id does not resolve to a bare base
        Assert.Contains("--variant abliterated:lora", ServerStartup.NotFoundMessage(VariantId));
    }

    [Fact]
    public void Server_AProfileOverAnAdapterVariant_ResolvesTheBaseFileAndTheAdapter_UnderTheProfilesOwnId()
    {
        InstallBothFiles();
        ModelProfileStore.Save("lora-bonsai", new ModelProfile { From = BaseRepo + ":PQ2_0-mtp", Variant = "abliterated:lora" });

        string? path = ServerStartup.ResolveModelPath("lora-bonsai", null);
        var adapter = ServerStartup.ResolveVariantAdapter("lora-bonsai");

        Assert.Equal(BaseBytes, File.ReadAllBytes(path!));
        Assert.NotNull(adapter);
        Assert.Equal("lora-bonsai", ServerStartup.ModelIdFor("lora-bonsai", path!));
        Assert.Equal(AdapterRepo + "/" + AdapterFile, ModelVariantStore.AdapterOfModelId("lora-bonsai"));
    }

    private sealed class StubModel : IModel
    {
        public ModelConfig Config { get; } = new() { Architecture = Architecture.Llama, VocabSize = 8, HiddenSize = 8, NumLayers = 1, IntermediateSize = 8, NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 8, MaxSequenceLength = 8 };
        public long ComputeMemoryBytes => 0;
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache) => throw new NotSupportedException();
        public void Dispose() { }
    }

    private ServerState NewState(List<ServerOptions> loadedWith)
    {
        var state = new ServerState
        {
            Options = new ServerOptions { Model = "", ModelId = "none", Device = "cpu", UsePaged = false, PromptCacheEnabled = false },
            Residency = new ModelResidencyManager { MaxResidentModels = 1 },
        };
        state.ModelLoader = (path, options) =>
        {
            loadedWith.Add(options);
            return new ServerState { Options = options, Model = new StubModel(), LoadedModelPath = path };
        };
        _states.Add(state);
        return state;
    }

    [Fact]
    public async Task Activation_TheAdapterBelongsToTheVariantLoadOnly_AStockRequestAfterItInheritsNothing_AndTheTwoNeverAnswerForEachOther()
    {
        InstallBothFiles();
        var loads = new List<ServerOptions>();
        var state = NewState(loads);

        Assert.Null(await state.EnsureActiveAsync(VariantId, null, CancellationToken.None));
        Assert.Single(loads);
        Assert.Equal(VariantId, loads[0].ModelId);
        Assert.NotNull(loads[0].VariantAdapterPath);
        Assert.Equal(AdapterBytes, File.ReadAllBytes(loads[0].VariantAdapterPath!));
        Assert.Equal(1.25f, loads[0].VariantAdapterScale);
        Assert.Equal("abliterated:lora", loads[0].VariantSpec);
        Assert.True(state.IsActiveModel(VariantId));
        Assert.False(state.IsActiveModel(StockId));                                                 // the variant never answers for the stock id ...

        // ... and the stock id, requested next, loads the stock model: no adapter inherited from the previous model's options.
        Assert.Null(await state.EnsureActiveAsync(StockId, null, CancellationToken.None));
        Assert.Equal(2, loads.Count);
        Assert.Equal(StockId, loads[1].ModelId);
        Assert.Null(loads[1].VariantAdapterPath);
        Assert.Null(loads[1].VariantAdapterScale);
        Assert.Null(loads[1].VariantSpec);
        Assert.False(state.IsActiveModel(VariantId));                                               // ... nor the stock model for the variant's id
        Assert.True(state.IsActiveModel(StockId));
        Assert.Null(state.Options.VariantAdapterPath);

        // Back to the variant: the adapter is re-resolved, not remembered.
        Assert.Null(await state.EnsureActiveAsync(VariantId, null, CancellationToken.None));
        Assert.Equal(3, loads.Count);
        Assert.NotNull(loads[2].VariantAdapterPath);
    }

    [Fact]
    public async Task Activation_AVariantWhoseAdapterIsMissing_IsAnError_NotAStockLoad()
    {
        InstallIndex();
        Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);
        var loads = new List<ServerOptions>();
        var state = NewState(loads);

        string? error = await state.EnsureActiveAsync(VariantId, null, CancellationToken.None);

        Assert.NotNull(error);
        Assert.Empty(loads);
    }

    [Fact]
    public void ServeCommand_AdapterVariantOptions_UseTheVariantsOwnId_NotTheBases()
    {
        InstallIndex();
        Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);
        Put(AdapterRepo, AdapterCommit, AdapterFile, AdapterBytes);
        var resolved = ModelVariantStore.FindResolvedLocal(Entry(), ModelsDir, CacheRoot)!;
        var stock = new ServerOptions { Model = BaseRepo + ":PQ2_0-mtp", ModelId = StockId, Quant = "PQ2_0-mtp" };

        var options = DotLLM.Cli.Commands.ServeCommand.WithAdapterVariant(stock, resolved);

        Assert.Equal(VariantId, options.ModelId);
        Assert.Equal(VariantId, options.Model);
        Assert.Null(options.Quant);
        Assert.Equal(resolved.AdapterPath, options.VariantAdapterPath);
        Assert.Equal(1.25f, options.VariantAdapterScale);
        Assert.Null(stock.VariantAdapterPath);                                                       // the stock options object is untouched
    }

    // ───────────────────────────── server: requests and listings ─────────────────────────────

    private sealed class StubTokenizer : DotLLM.Tokenizers.ITokenizer
    {
        public int VocabSize => 8;
        public int BosTokenId => 1;
        public int EosTokenId => 7;
        public int[] Encode(string text) => [2];
        public string Decode(ReadOnlySpan<int> tokenIds) => "";
        public string Decode(ReadOnlySpan<int> tokenIds, bool stripBosSpace) => "";
        public string DecodeToken(int tokenId) => "";
        public int CountTokens(string text) => 1;
    }

    private sealed class StubAdapter : ILoraAdapter
    {
        public bool Disposed { get; private set; }
        public string Name => "stub";
        public int Rank => 1;
        public float Alpha => 1f;
        public IReadOnlyList<string> TargetModules => [];
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => null;
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public void Dispose() => Disposed = true;
    }

    private ServerState StateWithDefaultAdapter(bool withAdapter)
    {
        var model = new StubModel();
        var generator = new TextGenerator(model, new StubTokenizer(), (cfg, size) => throw new NotSupportedException());
        if (withAdapter) generator.DefaultAdapter = new StubAdapter();
        var state = new ServerState
        {
            Config = model.Config,
            Options = new ServerOptions { Model = VariantId, ModelId = VariantId, Device = "cpu", VariantSpec = withAdapter ? "abliterated:lora" : null },
            Residency = new ModelResidencyManager { MaxResidentModels = 1 },
            Model = model, Generator = generator, IsReady = true,
            LoraRegistry = ServerStartup.CreateLoraRegistry(),
        };
        _states.Add(state);
        return state;
    }

    [Fact]
    public void Requests_AVariantModelTakesNoPerRequestAdapter_AndPassesNoneItself_TheGeneratorAppliesItsOwn()
    {
        var variant = StateWithDefaultAdapter(withAdapter: true);
        Assert.Null(LoraEndpoints.Resolve(null, variant));                                          // not passed per request: the generator's own default applies
        Assert.Null(LoraEndpoints.Resolve("  ", variant));
        var ex = Assert.Throws<LoraAdapterNotFoundException>(() => LoraEndpoints.Resolve("someone-elses", variant));
        Assert.Contains("already applies its adapter", ex.Message);

        var stock = StateWithDefaultAdapter(withAdapter: false);                                    // control: a stock model still reports an unknown adapter as before
        Assert.Null(LoraEndpoints.Resolve(null, stock));
        Assert.Contains("is not loaded", Assert.Throws<LoraAdapterNotFoundException>(() => LoraEndpoints.Resolve("someone-elses", stock)).Message);
    }

    [Fact]
    public void LoadWithAnExplicitPath_IsRefusedForAVariantId_SoStockIsNeverServedUnderTheVariantsId()
    {
        InstallBothFiles();
        string stockPath = HubCache.SnapshotFilePath(BaseRepo, BaseCommit, BaseFile, CacheRoot);

        var ex = Assert.Throws<ModelVariantException>(() => ModelManagementEndpoint.ResolveLoadAdapter(VariantId, stockPath, null));
        Assert.Equal("variant_path_conflict", ex.Code);
        Assert.NotNull(ModelManagementEndpoint.ResolveLoadAdapter(VariantId, null, null));        // without a path the variant loads with its adapter
        Assert.Null(ModelManagementEndpoint.ResolveLoadAdapter(StockId, stockPath, null));        // the stock id with its file is a plain stock load
        Assert.Null(ModelManagementEndpoint.ResolveLoadAdapter(StockId, null, null));

        ModelProfileStore.Save("lora-bonsai", new ModelProfile { From = BaseRepo + ":PQ2_0-mtp", Variant = "abliterated:lora" });
        Assert.Throws<ModelVariantException>(() => ModelManagementEndpoint.ResolveLoadAdapter("lora-bonsai", stockPath, null));   // a variant profile too
    }

    [Fact]
    public void SchedulerAllowed_IsFalseForAnyModelCarryingAnAdapter_AtLoadAndAtRebuild()
    {
        var plain = new ServerOptions { Model = "m", ModelId = "m" };
        var withOptions = plain with { VariantAdapterPath = "x.gguf" };
        var stateNo = StateWithDefaultAdapter(withAdapter: false);
        var stateYes = StateWithDefaultAdapter(withAdapter: true);

        Assert.True(ServerStartup.SchedulerAllowed(plain, null));
        Assert.True(ServerStartup.SchedulerAllowed(plain, stateNo.Generator));
        Assert.False(ServerStartup.SchedulerAllowed(withOptions, null));
        Assert.False(ServerStartup.SchedulerAllowed(plain, stateYes.Generator));
    }

    [Fact]
    public void ChunkCache_TreatsAnAdapterVariantAsUnsupported_AndAStockModelNotForThatReason()
    {
        Assert.Equal("LoRA adapter variant", DotLLM.Server.ChunkCache.ChunkCacheRuntime.UnsupportedReason(StateWithDefaultAdapter(withAdapter: true)));
        Assert.NotEqual("LoRA adapter variant", DotLLM.Server.ChunkCache.ChunkCacheRuntime.UnsupportedReason(StateWithDefaultAdapter(withAdapter: false)));
    }

    [Fact]
    public async Task Residency_AVariantStashedForAStockRequest_ComesBackWithItsAdapterStillLive()
    {
        InstallBothFiles();
        var adapters = new List<StubAdapter>();
        var state = new ServerState
        {
            Options = new ServerOptions { Model = "", ModelId = "none", Device = "cpu", UsePaged = false, PromptCacheEnabled = false },
            Residency = new ModelResidencyManager { MaxResidentModels = 2 },
        };
        state.ModelLoader = (path, options) =>
        {
            var model = new StubModel();
            var gen = new TextGenerator(model, new StubTokenizer(), (cfg, size) => throw new NotSupportedException());
            if (options.VariantAdapterPath is not null) { var a = new StubAdapter(); adapters.Add(a); gen.DefaultAdapter = a; }
            return new ServerState { Options = options, Model = model, Generator = gen, Config = model.Config, LoadedModelPath = path };
        };
        _states.Add(state);

        Assert.Null(await state.EnsureActiveAsync(VariantId, null, CancellationToken.None));
        var first = state.Generator!.DefaultAdapter;
        Assert.Null(await state.EnsureActiveAsync(StockId, null, CancellationToken.None));       // the variant is stashed, not dropped
        Assert.Null(state.Generator!.DefaultAdapter);
        Assert.False(adapters[0].Disposed);

        Assert.Null(await state.EnsureActiveAsync(VariantId, null, CancellationToken.None));     // and comes back as the same live adapter, not a reload
        Assert.Same(first, state.Generator!.DefaultAdapter);
        Assert.False(adapters[0].Disposed);
        Assert.Single(adapters);
    }

    [Fact]
    public void TheAdapterIsHashedOnEveryResolve_ASameSizeEditAfterVerificationIsRejected()
    {
        var v = Entry();
        Put(BaseRepo, BaseCommit, BaseFile, BaseBytes);
        string adapterPath = Put(AdapterRepo, AdapterCommit, AdapterFile, AdapterBytes);
        Assert.NotNull(ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot));          // verified and recorded
        string mirror = HubCache.MirrorPath(AdapterRepo, AdapterFile, ModelsDir);

        var edited = (byte[])AdapterBytes.Clone();
        edited[10] ^= 0xFF;                                                                    // same length
        File.WriteAllBytes(ModelResolver.ResolveLinks(File.Exists(mirror) ? mirror : adapterPath), edited);
        File.WriteAllBytes(adapterPath, edited);

        Assert.Throws<ModelVariantChecksumException>(() => ModelVariantStore.FindResolvedLocal(v, ModelsDir, CacheRoot));
    }

    [Fact]
    public void ModelListing_ShowsAVariantAsBasePlusAdapter_AndAStockModelAsNeither()
    {
        InstallBothFiles();
        ModelVariantStore.FindResolvedLocal(Entry(), ModelsDir, CacheRoot);                         // record the sidecar like a pull does

        var variant = StateWithDefaultAdapter(withAdapter: true);
        var dto = ModelEndpoint.BuildList(variant).Data.Single();
        Assert.Equal(VariantId, dto.Id);
        Assert.Equal("abliterated:lora", dto.Variant);
        Assert.Equal($"{AdapterRepo}/{AdapterFile}", dto.VariantAdapter);

        var stock = new ServerState
        {
            Options = new ServerOptions { Model = StockId, ModelId = StockId, Device = "cpu" },
            Residency = new ModelResidencyManager { MaxResidentModels = 1 },
            Model = new StubModel(), IsReady = true,
        };
        _states.Add(stock);
        var stockDto = ModelEndpoint.BuildList(stock).Data.Single();
        Assert.Null(stockDto.Variant);
        Assert.Null(stockDto.VariantAdapter);
    }

    [Fact]
    public void ListingLabels_TheAdapterFileIsMarkedAdapter_AndTheStockBaseStaysStock()
    {
        InstallBothFiles();
        ModelVariantStore.FindResolvedLocal(Entry(), ModelsDir, CacheRoot);

        var local = ModelResolver.EnumerateLocal(ModelsDir, CacheRoot);
        var adapterRow = local.First(m => m.RepoId == AdapterRepo);
        var baseRow = local.First(m => m.RepoId == BaseRepo);

        Assert.Equal("abliterated:lora (adapter)", DotLLM.Cli.Commands.ModelListCommand.VariantLabel(adapterRow));
        Assert.Null(DotLLM.Cli.Commands.ModelListCommand.VariantLabel(baseRow));
        var listed = DotLLM.Cli.Commands.ModelListCommand.DownloadedAdapterVariants();
        Assert.Equal(VariantId, Assert.Single(listed).ModelId);
    }

    // ───────────────────────────── a loopback hub serving several files ─────────────────────────────

    private sealed class MultiHub : IDisposable
    {
        private readonly HttpListener _listener = new();
        private readonly Dictionary<string, byte[]> _files;
        private readonly List<string> _requests = [];
        public int GetCount;

        public string BaseUrl { get; }
        public IReadOnlyList<string> Requests { get { lock (_requests) return _requests.ToList(); } }

        public MultiHub(Dictionary<string, byte[]> files)
        {
            _files = files;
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
                string path = ctx.Request.Url!.AbsolutePath;
                lock (_requests) _requests.Add(path);
                if (!_files.TryGetValue(path, out var payload)) { ctx.Response.StatusCode = 404; ctx.Response.Close(); return; }
                string commit = path.Split('/').SkipWhile(s => s != "resolve").Skip(1).First();
                string sha = Convert.ToHexStringLower(SHA256.HashData(payload));
                ctx.Response.Headers["ETag"] = $"\"{sha}\"";
                ctx.Response.Headers["X-Linked-Etag"] = $"\"{sha}\"";
                ctx.Response.Headers["X-Repo-Commit"] = commit;
                ctx.Response.Headers["X-Linked-Size"] = payload.Length.ToString();
                ctx.Response.ContentLength64 = payload.Length;
                if (ctx.Request.HttpMethod != "HEAD")
                {
                    Interlocked.Increment(ref GetCount);
                    await ctx.Response.OutputStream.WriteAsync(payload);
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
