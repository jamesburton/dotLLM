using System.Text.Json;
using DotLLM.Server;
using DotLLM.Server.Models;
using DotLLM.Tray.Api;
using Xunit;

namespace DotLLM.Tray.Tests;

/// <summary>
/// Issue #2105: the pull dialog's variant dropdown (as plain logic), its wire contract with the server, and the client call that feeds it.
/// </summary>
public sealed class PullVariantViewModelTests
{
    private static TrayVariantInfo Entry(string spec, string quant = "PQ2_0-mtp", string[]? flags = null, bool? downloaded = null, string? notes = null) =>
        new() { Variant = spec, Quant = quant, License = "Apache-2.0", Flags = flags, Downloaded = downloaded, Notes = notes };

    [Fact]
    public void Choices_StockIsAlwaysFirstAndTheDefault_EvenWithoutAServerAnswer()
    {
        Assert.True(PullVariantViewModel.BuildChoices(null)[0].IsStock);
        Assert.Single(PullVariantViewModel.BuildChoices(null));
        Assert.Single(PullVariantViewModel.BuildChoices([]));

        var choices = PullVariantViewModel.BuildChoices([Entry("abliterated:heretic"), Entry("abliterated:kelsey", flags: ["empty-greedy-replies"])]);
        Assert.Equal(3, choices.Count);
        Assert.True(choices[0].IsStock);
        Assert.Equal(PullVariantViewModel.StockLabel, choices[0].Label);
        Assert.Equal(["abliterated:heretic", "abliterated:kelsey"], choices.Skip(1).Select(c => c.Spec));   // index order = preference
    }

    [Fact]
    public void Choices_FlaggedEntriesCarryAWarning_AndDownloadedOnesSayWhy()
    {
        var choices = PullVariantViewModel.BuildChoices([
            Entry("abliterated:heretic", downloaded: true),
            Entry("abliterated:kelsey", flags: ["empty-greedy-replies"], notes: "greedy can return nothing"),
        ]);

        Assert.Null(choices[1].Warning);
        Assert.Contains("(downloaded)", choices[1].Label);
        Assert.Contains("empty-greedy-replies", choices[2].Warning);
        Assert.Contains("greedy can return nothing", choices[2].Warning);
        Assert.Contains("[!]", choices[2].Label);
    }

    // ── #2111: base + LoRA adapter variants ──

    [Fact]
    public void Choices_ABasePlusAdapterVariantSaysSo_AndShowsTheAdaptersLicenceAndScale()
    {
        var choices = PullVariantViewModel.BuildChoices([new TrayVariantInfo
        {
            Variant = "abliterated:atomicchat-lora", Quant = "PQ2_0-mtp", License = "Apache-2.0",
            Adapter = new TrayVariantAdapterInfo { Repo = "AtomicChat/x-LoRA-GGUF", License = "MIT", Scale = 1.25 },
        }]);

        Assert.Contains("base + LoRA AtomicChat/x-LoRA-GGUF x1.25", choices[1].Label);
        Assert.Contains("MIT", choices[1].Label);                 // the adapter's licence, not only the base's
        Assert.Equal("abliterated:atomicchat-lora", choices[1].Spec);
    }

    [Fact]
    public void AvailableModel_ABasePlusAdapterRowLoadsByItsModelId_NeverByTheBaseFilesPath()
    {
        var variant = new TrayAvailableModel { ModelId = "o/r/base.gguf+abliterated+x", FullPath = @"C:\mase.gguf", Variant = "abliterated:x", VariantAdapter = "a/b.gguf" };
        var stock = new TrayAvailableModel { ModelId = "o/r/base.gguf", FullPath = @"C:\mase.gguf" };

        Assert.Equal("o/r/base.gguf+abliterated+x", variant.LoadReference);   // the path would load the stock model WITHOUT the adapter
        Assert.Equal(@"C:\mase.gguf", stock.LoadReference);
        Assert.Equal("abliterated:x (+ LoRA)", variant.VariantLabel);
        Assert.Equal("", stock.VariantLabel);
        Assert.Equal("abliterated:kelsey", new TrayAvailableModel { Variant = "abliterated:kelsey" }.VariantLabel);   // a whole-file variant is not marked
        Assert.Equal("abliterated:x (+ LoRA)", new TrayModelInfo { Variant = "abliterated:x", VariantAdapter = "a/b.gguf" }.VariantLabel);
    }

    [Fact]
    public void AvailableModel_VariantAdapter_RoundTripsThroughTheSourceGeneratedContext()
    {
        var m = JsonSerializer.Deserialize("{\"model_id\":\"i\",\"variant\":\"v\",\"variant_adapter\":\"a/b.gguf\"}", TrayJsonContext.Default.TrayAvailableModel)!;
        Assert.Equal("a/b.gguf", m.VariantAdapter);
        Assert.Null(JsonSerializer.Deserialize("{}", TrayJsonContext.Default.TrayAvailableModel)!.VariantAdapter);   // absent stays null (no initialiser to drop)
    }

    [Fact]
    public void Choices_SkipsEntriesWithoutAVariantSpec()
    {
        Assert.Single(PullVariantViewModel.BuildChoices([new TrayVariantInfo { Quant = "Q" }]));
    }

    [Fact]
    public void Request_Stock_NeedsRepoAndFile_AndSendsNoVariant()
    {
        var stock = PullVariantViewModel.BuildChoices(null)[0];

        Assert.True(PullVariantViewModel.TryBuildRequest(" org/repo ", " m-Q4_K_M.gguf ", stock, out var req, out var err));
        Assert.Null(err);
        Assert.Equal("org/repo", req!.RepoId);
        Assert.Equal("m-Q4_K_M.gguf", req.Filename);
        Assert.Null(req.Variant);
        Assert.Null(req.Quant);

        Assert.False(PullVariantViewModel.TryBuildRequest("org/repo", "  ", stock, out _, out var err2));
        Assert.Contains("filename", err2);
        Assert.False(PullVariantViewModel.TryBuildRequest("", "f.gguf", null, out _, out _));   // no selection = stock
    }

    [Fact]
    public void Request_Variant_SendsTheBaseRepoAndVariantAndQuant_NeverAFilename()
    {
        var choice = PullVariantViewModel.BuildChoices([Entry("abliterated:kelsey")])[1];

        Assert.True(PullVariantViewModel.TryBuildRequest("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "stale-typed-file.gguf", choice, out var req, out _));
        Assert.Equal("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", req!.RepoId);
        Assert.Equal("abliterated:kelsey", req.Variant);
        Assert.Equal("PQ2_0-mtp", req.Quant);
        Assert.Null(req.Filename);    // the index pins the file; a leftover filename must not reach the server (it would be refused)
        Assert.Null(req.Revision);

        Assert.False(PullVariantViewModel.TryBuildRequest("  ", null, choice, out _, out var err));
        Assert.Contains("base", err);
    }

    [Fact]
    public void Request_Variant_SerialisesWithoutFilenameOrRevision_AndTheServerReadsItBack()
    {
        var choice = PullVariantViewModel.BuildChoices([Entry("abliterated:heretic")])[1];
        PullVariantViewModel.TryBuildRequest("o/base", "ignored.gguf", choice, out var req, out _);

        string json = JsonSerializer.Serialize(req! with { Stream = false }, TrayJsonContext.Default.TrayPullRequest);

        Assert.DoesNotContain("\"filename\"", json, StringComparison.Ordinal);
        Assert.DoesNotContain("\"revision\"", json, StringComparison.Ordinal);
        var server = JsonSerializer.Deserialize(json, ServerJsonContext.Default.ModelPullRequest)!;
        Assert.Equal("o/base", server.RepoId);
        Assert.Equal("abliterated:heretic", server.Variant);
        Assert.Equal("PQ2_0-mtp", server.Quant);
        Assert.Null(server.Filename);
        Assert.False(server.Stream);
    }

    [Fact]
    public void VariantDtos_RoundTripServerToTray()
    {
        var server = new ModelVariantListResponse
        {
            Variants = [new ModelVariantInfoDto
            {
                Base = "b/r", Quant = "PQ2_0-mtp", Variant = "abliterated:heretic", Repo = "x/y", File = "f.gguf", Revision = "abc", Sha256 = "def",
                SizeBytes = 5, License = "Apache-2.0", Notes = "n", Flags = ["f1"], Downloaded = true,
            }],
        };
        var tray = JsonSerializer.Deserialize(JsonSerializer.Serialize(server, ServerJsonContext.Default.ModelVariantListResponse), TrayJsonContext.Default.TrayVariantList)!;
        var v = Assert.Single(tray.Variants!);
        Assert.Equal("abliterated:heretic", v.Variant);
        Assert.Equal("PQ2_0-mtp", v.Quant);
        Assert.Equal("def", v.Sha256);
        Assert.Equal(["f1"], v.Flags!);
        Assert.True(v.Downloaded);
        Assert.Equal(5, v.SizeBytes);
    }

    [Fact]
    public void ListingAndJobDtos_CarryTheVariantFromTheServer()
    {
        var job = JsonSerializer.Deserialize(JsonSerializer.Serialize(
            new ModelPullJobDto { Id = "j", RepoId = "o/r", Filename = "f", Revision = "r", Status = "completed", Variant = "abliterated", VerifiedSha256 = "ab" },
            ServerJsonContext.Default.ModelPullJobDto), TrayJsonContext.Default.TrayPullJob)!;
        Assert.Equal("abliterated", job.Variant);
        Assert.Equal("ab", job.VerifiedSha256);

        var avail = JsonSerializer.Deserialize(JsonSerializer.Serialize(
            new AvailableModelsResponse { Models = [new AvailableModelDto { RepoId = "o/r", Filename = "f", FullPath = "p", Variant = "abliterated:kelsey" }] },
            ServerJsonContext.Default.AvailableModelsResponse), TrayJsonContext.Default.TrayAvailableModelList)!;
        Assert.Equal("abliterated:kelsey", avail.Models![0].Variant);

        var stockAvail = JsonSerializer.Deserialize(JsonSerializer.Serialize(
            new AvailableModelsResponse { Models = [new AvailableModelDto { RepoId = "o/r", Filename = "f", FullPath = "p" }] },
            ServerJsonContext.Default.AvailableModelsResponse), TrayJsonContext.Default.TrayAvailableModelList)!;
        Assert.Null(stockAvail.Models![0].Variant);

        var resident = JsonSerializer.Deserialize(JsonSerializer.Serialize(
            new ModelListResponse { Data = [new ModelInfoDto { Id = "m", Variant = "abliterated" }] },
            ServerJsonContext.Default.ModelListResponse), TrayJsonContext.Default.TrayModelList)!;
        Assert.Equal("abliterated", resident.Data![0].Variant);
    }

    [Fact]
    public async Task Client_GetVariants_CallsTheRouteWithTheEscapedBase()
    {
        using var http = StubHttpMessageHandler.Client(
            _ => StubHttpMessageHandler.Json("""{"variants":[{"variant":"abliterated:heretic","quant":"PQ2_0-mtp"}]}"""), out var handler);

        var list = await new DotLlmApiClient(http).GetVariantsAsync("prism-ml/Ternary-Bonsai-2.5-27B-GGUF");

        var req = Assert.Single(handler.Requests);
        Assert.Equal("/v1/models/variants", req.Uri.AbsolutePath);
        Assert.Equal("?base=prism-ml%2FTernary-Bonsai-2.5-27B-GGUF", req.Uri.Query);
        Assert.Equal("abliterated:heretic", Assert.Single(list.Variants!).Variant);
    }

    [Fact]
    public async Task Client_StartPull_WithAVariant_PostsVariantAndNoFilename()
    {
        using var http = StubHttpMessageHandler.Client(
            _ => StubHttpMessageHandler.Json("""{"id":"j1","status":"running"}""", System.Net.HttpStatusCode.Accepted), out var handler);
        PullVariantViewModel.TryBuildRequest("o/base", null, PullVariantViewModel.BuildChoices([Entry("abliterated")])[1], out var req, out _);

        await new DotLlmApiClient(http).StartPullAsync(req!);

        string body = Assert.Single(handler.Requests).Body!;
        Assert.Contains("\"variant\":\"abliterated\"", body, StringComparison.Ordinal);
        Assert.Contains("\"stream\":false", body, StringComparison.Ordinal);
        Assert.DoesNotContain("\"filename\"", body, StringComparison.Ordinal);
    }
}
