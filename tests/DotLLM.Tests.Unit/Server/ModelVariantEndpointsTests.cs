using System.Net;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text.Json;
using DotLLM.HuggingFace;
using DotLLM.Server;
using DotLLM.Server.Endpoints;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace DotLLM.Tests.Unit.Server;

/// <summary>
/// Issue #2105 over real HTTP: <c>POST /v1/models/pull</c> with a <c>variant</c>, <c>GET /v1/models/variants</c>, and the variant fields of
/// <c>/v1/models/available</c>. A loopback Kestrel app hosts the production endpoint wiring; a loopback stub plays the Hub.
/// </summary>
[Collection("SequentialFileIO")]
public sealed class ModelVariantEndpointsTests : IAsyncLifetime
{
    private const string VariantRepo = "evil/variant-GGUF";
    private const string VariantFile = "variant-PQ2_0-mtp.gguf";
    private const string Commit = "0123456789abcdef0123456789abcdef01234567";
    private const string Base = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF";

    private readonly string _root = Path.Combine(Path.GetTempPath(), "dotllm-2105-http-" + Guid.NewGuid().ToString("N"));
    private readonly Dictionary<string, string?> _env = [];
    private readonly byte[] _payload = new byte[4096];
    private WebApplication _app = null!;
    private HttpClient _http = null!;
    private Hub _hub = null!;
    private ServerState _state = null!;

    public async Task InitializeAsync()
    {
        new Random(3).NextBytes(_payload);
        foreach (string k in new[] { "DOTLLM_PROFILES_DIR", "DOTLLM_MODELS_DIR", "HF_HUB_CACHE", "DOTLLM_VARIANTS_FILE" })
            _env[k] = Environment.GetEnvironmentVariable(k);
        Environment.SetEnvironmentVariable("DOTLLM_PROFILES_DIR", Path.Combine(_root, "profiles"));
        Environment.SetEnvironmentVariable("DOTLLM_MODELS_DIR", Path.Combine(_root, "models"));
        Environment.SetEnvironmentVariable("HF_HUB_CACHE", Path.Combine(_root, "hub"));
        Environment.SetEnvironmentVariable("DOTLLM_VARIANTS_FILE", Path.Combine(_root, "variants.json"));
        Directory.CreateDirectory(_root);

        // The test index REPLACES the embedded heretic entry with one pointing at the stub, and adds nothing else.
        string sha = Convert.ToHexStringLower(SHA256.HashData(_payload));
        await File.WriteAllTextAsync(Path.Combine(_root, "variants.json"), $$"""
            {"version":1,"variants":[{"base":"{{Base}}","quant":"PQ2_0-mtp","variant":"abliterated","source":"heretic","repo":"{{VariantRepo}}",
            "file":"{{VariantFile}}","revision":"{{Commit}}","sha256":"{{sha}}","license":"Apache-2.0","flags":[]}]}
            """);

        _hub = new Hub(_payload);
        _state = new ServerState
        {
            Options = new ServerOptions { Model = "test", ModelId = "test-model", AllowModelAdminApi = true },
            PullManager = new ModelPullManager(() => new HuggingFaceDownloader(cdnBase: _hub.BaseUrl),
                Path.Combine(_root, "hub"), Path.Combine(_root, "models")),
        };
        var builder = WebApplication.CreateSlimBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddSingleton(_state);
        _app = builder.Build();
        _app.MapDotLLMEndpoints();
        await _app.StartAsync();
        string addr = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(addr) };
    }

    public async Task DisposeAsync()
    {
        _http.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        _hub.Dispose();
        foreach (var (k, v) in _env) Environment.SetEnvironmentVariable(k, v);
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    private static async Task<JsonElement> Json(HttpResponseMessage r) =>
        JsonDocument.Parse(await r.Content.ReadAsStringAsync()).RootElement.Clone();

    [Fact]
    public async Task Variants_ListsTheIndexForABase_AndOnlyThatBase()
    {
        var all = await Json(await _http.GetAsync("/v1/models/variants"));
        Assert.Equal(["abliterated:heretic", "abliterated:kelsey", "abliterated:atomicchat-lora", "abliterated:gyr0zepp-lora"],
            all.GetProperty("variants").EnumerateArray().Select(x => x.GetProperty("variant").GetString()));   // override replaced heretic in place; embedded kelsey and the two LoRA variants remain

        // A base + LoRA adapter entry (#2111) says so: its own adapter pin and the model id it is served as; a whole-file entry has no adapter block.
        var entries = all.GetProperty("variants").EnumerateArray().ToArray();
        Assert.False(entries[0].TryGetProperty("adapter", out _));
        Assert.Equal("AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-LoRA-GGUF", entries[2].GetProperty("adapter").GetProperty("repo").GetString());
        Assert.Equal(1.25, entries[2].GetProperty("adapter").GetProperty("scale").GetDouble());
        Assert.EndsWith("+abliterated+atomicchat-lora", entries[2].GetProperty("adapter").GetProperty("model_id").GetString());

        var one = await Json(await _http.GetAsync($"/v1/models/variants?base={Uri.EscapeDataString(Base + ":PQ2_0-mtp")}"));
        var e = one.GetProperty("variants")[0];
        Assert.Equal("abliterated:heretic", e.GetProperty("variant").GetString());
        Assert.Equal(VariantRepo, e.GetProperty("repo").GetString());
        Assert.False(e.GetProperty("downloaded").GetBoolean());

        var other = await Json(await _http.GetAsync("/v1/models/variants?base=nobody/else"));
        Assert.Empty(other.GetProperty("variants").EnumerateArray());
    }

    [Fact]
    public async Task Pull_WithAVariant_DownloadsThePinnedFile_VerifiesIt_AndReportsTheVariant()
    {
        using var resp = await _http.PostAsJsonAsync("/v1/models/pull", new { repo_id = Base, variant = "abliterated", quant = "PQ2_0-mtp", stream = false });
        Assert.Equal(HttpStatusCode.Accepted, resp.StatusCode);
        string id = (await Json(resp)).GetProperty("id").GetString()!;

        var job = _state.PullManager.Get(id)!;
        await job.WaitAsync();
        var dto = job.ToDto();

        Assert.Equal("completed", dto.Status);
        Assert.Equal("abliterated:heretic", dto.Variant);
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(_payload)), dto.VerifiedSha256);
        Assert.Equal(VariantRepo, dto.RepoId);
        Assert.Equal(Commit, dto.Revision);   // the pinned revision, not "main"

        // Both listings now say which variant the file is.
        var available = await Json(await _http.GetAsync("/v1/models/available"));
        var m = available.GetProperty("models").EnumerateArray().Single(x => x.GetProperty("repo_id").GetString() == VariantRepo);
        Assert.Equal("abliterated:heretic", m.GetProperty("variant").GetString());

        var variants = await Json(await _http.GetAsync($"/v1/models/variants?base={Uri.EscapeDataString(Base)}"));
        Assert.True(variants.GetProperty("variants")[0].GetProperty("downloaded").GetBoolean());
    }

    [Fact]
    public async Task Pull_UnknownVariant_Is400_ListsTheAvailableOnes_AndStartsNoJob()
    {
        using var resp = await _http.PostAsJsonAsync("/v1/models/pull", new { repo_id = Base, variant = "uncensored", stream = false });

        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
        var err = (await Json(resp)).GetProperty("error");
        Assert.Equal("variant_not_found", err.GetProperty("code").GetString());
        Assert.Contains("--variant abliterated:heretic", err.GetProperty("message").GetString());
        Assert.Empty(_state.PullManager.List());   // never silently pulled stock (or anything)
        Assert.Equal(0, _hub.GetCount);
    }

    [Fact]
    public async Task Pull_VariantWithAMissingQuant_Is400()
    {
        using var resp = await _http.PostAsJsonAsync("/v1/models/pull", new { repo_id = Base, variant = "abliterated", quant = "Q4_K_M", stream = false });
        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
        Assert.Contains("Q4_K_M", (await Json(resp)).GetProperty("error").GetProperty("message").GetString());
        Assert.Empty(_state.PullManager.List());
    }

    [Theory]
    [InlineData("filename")]
    [InlineData("revision")]
    public async Task Pull_VariantPlusAFileOrRevision_Is400_BecauseTheIndexPinsThem(string extra)
    {
        var body = new Dictionary<string, object> { ["repo_id"] = Base, ["variant"] = "abliterated", ["stream"] = false, [extra] = "main" };
        using var resp = await _http.PostAsJsonAsync("/v1/models/pull", body);
        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
        Assert.Empty(_state.PullManager.List());
    }

    [Fact]
    public async Task Pull_WithoutAVariant_StillRequiresAFilename_AndStockPullsAreUnchanged()
    {
        using var noFile = await _http.PostAsJsonAsync("/v1/models/pull", new { repo_id = "acme/x", stream = false });
        Assert.Equal(HttpStatusCode.BadRequest, noFile.StatusCode);

        using var stock = await _http.PostAsJsonAsync("/v1/models/pull", new { repo_id = "acme/stock-GGUF", filename = "stock-Q4_K_M.gguf", stream = false });
        Assert.Equal(HttpStatusCode.Accepted, stock.StatusCode);
        var job = _state.PullManager.Get((await Json(stock)).GetProperty("id").GetString()!)!;
        await job.WaitAsync();
        Assert.Null(job.ToDto().Variant);
        Assert.Null(job.ToDto().VerifiedSha256);
    }

    [Fact]
    public async Task VariantPull_IsNeverAnsweredByARunningStockJobForTheSameFile()
    {
        // Review item 9: the dedupe key was repo@rev/file only, so a variant request could be handed a running stock job (no sha check, no sidecar).
        _hub.DelayMs = 400;
        var stock = _state.PullManager.Start(VariantRepo, VariantFile, Commit);
        var variant = _state.PullManager.StartVariant(ModelVariantIndex.Load().Select(Base, "PQ2_0-mtp", "abliterated:heretic"));

        Assert.NotSame(stock, variant);
        await Task.WhenAll(stock.WaitAsync(), variant.WaitAsync());
        Assert.Equal("completed", stock.ToDto().Status);
        Assert.Null(stock.ToDto().VerifiedSha256);
        Assert.Equal("completed", variant.ToDto().Status);
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(_payload)), variant.ToDto().VerifiedSha256);
        Assert.NotNull(ModelVariantStore.ReadRecord(VariantRepo, VariantFile, Path.Combine(_root, "models")));
        Assert.Equal(1, _hub.GetCount);   // the variant job ran behind the stock one and reused its blob
    }

    [Fact]
    public async Task VariantPull_OverAnOlderSameSizeFile_ReportsAWarningOnTheJob()
    {
        string mirror = HubCache.MirrorPath(VariantRepo, VariantFile, Path.Combine(_root, "models"));
        Directory.CreateDirectory(Path.GetDirectoryName(mirror)!);
        var older = new byte[_payload.Length];
        older[0] = 1;
        File.WriteAllBytes(mirror, older);

        var job = _state.PullManager.StartVariant(ModelVariantIndex.Load().Select(Base, "PQ2_0-mtp", "abliterated:heretic"));
        await job.WaitAsync();

        var dto = job.ToDto();
        Assert.Equal("completed", dto.Status);
        Assert.Contains("safe to delete", dto.Warning);
        Assert.Contains(".stale-", dto.Warning);
        Assert.Equal(mirror, dto.ModelPath);
        Assert.Single(Directory.GetFiles(Path.GetDirectoryName(mirror)!, "*.stale-*"));
    }

    [Fact]
    public async Task VariantPull_TwiceWhileRunning_IsDeduplicatedToOneJob()
    {
        _hub.DelayMs = 300;
        var v = ModelVariantIndex.Load().Select(Base, "PQ2_0-mtp", "abliterated:heretic");
        var a = _state.PullManager.StartVariant(v);
        var b = _state.PullManager.StartVariant(v);
        Assert.Same(a, b);
        await a.WaitAsync();
    }

    // ───────────── loopback hub ─────────────

    private sealed class Hub : IDisposable
    {
        private readonly HttpListener _l = new();
        private readonly byte[] _p;
        public int GetCount;
        public volatile int DelayMs;
        public string BaseUrl { get; }

        public Hub(byte[] payload)
        {
            _p = payload;
            var t = new System.Net.Sockets.TcpListener(IPAddress.Loopback, 0);
            t.Start();
            int port = ((IPEndPoint)t.LocalEndpoint).Port;
            t.Stop();
            BaseUrl = $"http://127.0.0.1:{port}";
            _l.Prefixes.Add(BaseUrl + "/");
            _l.Start();
            _ = Task.Run(async () =>
            {
                while (true)
                {
                    HttpListenerContext c;
                    try { c = await _l.GetContextAsync(); } catch { return; }
                    _ = Task.Run(async () =>
                    {
                        try
                        {
                            string sha = Convert.ToHexStringLower(SHA256.HashData(_p));
                            c.Response.Headers["X-Linked-Etag"] = $"\"{sha}\"";
                            c.Response.Headers["X-Repo-Commit"] = Commit;
                            c.Response.ContentLength64 = _p.Length;
                            if (c.Request.HttpMethod != "HEAD") { Interlocked.Increment(ref GetCount); if (DelayMs > 0) await Task.Delay(DelayMs); await c.Response.OutputStream.WriteAsync(_p); }
                            c.Response.Close();
                        }
                        catch { try { c.Response.Abort(); } catch { } }
                    });
                }
            });
        }

        public void Dispose() { try { _l.Stop(); _l.Close(); } catch { } }
    }
}
