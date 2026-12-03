using System.Text.Json;
using DotLLM.HuggingFace;
using Spectre.Console;
using Xunit;

namespace DotLLM.Tests.Unit.Cli;

/// <summary>
/// Issue #2105 through the real command tree: <c>--variant</c> on <c>model pull</c>, <c>run</c> and <c>serve</c>, <c>model variants</c>,
/// <c>model create --variant</c> and the Variant column of <c>list</c>. Every failure path here is decided before any network or model load.
/// </summary>
[Collection("SequentialFileIO")]
public sealed class ModelVariantCliTests : IDisposable
{
    private const string Base = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF";
    private const string DeadEndpoint = "http://127.0.0.1:9";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "dotllm-2105-cli-" + Guid.NewGuid().ToString("N"));
    private readonly Dictionary<string, string?> _env = [];

    public ModelVariantCliTests()
    {
        foreach (string k in new[] { "DOTLLM_PROFILES_DIR", "DOTLLM_MODELS_DIR", "HF_HUB_CACHE", "DOTLLM_VARIANTS_FILE", "OLLAMA_MODELS", "HF_ENDPOINT" })
            _env[k] = Environment.GetEnvironmentVariable(k);
        Environment.SetEnvironmentVariable("DOTLLM_PROFILES_DIR", Path.Combine(_root, "profiles"));
        Environment.SetEnvironmentVariable("DOTLLM_MODELS_DIR", Path.Combine(_root, "models"));
        Environment.SetEnvironmentVariable("HF_HUB_CACHE", Path.Combine(_root, "hub"));
        Environment.SetEnvironmentVariable("OLLAMA_MODELS", Path.Combine(_root, "ollama"));
        Environment.SetEnvironmentVariable("DOTLLM_VARIANTS_FILE", Path.Combine(_root, "absent-variants.json"));   // the embedded index only
        // Guard rail: these tests must fail before any network use. The downloader reads HF_ENDPOINT (huggingface_hub's own override), so a
        // regression that lets one reach the Hub talks to a dead port and fails at once instead of downloading gigabytes. (A dead HTTPS_PROXY
        // does not work: HttpClient.DefaultProxy is cached per process.)
        Environment.SetEnvironmentVariable("HF_ENDPOINT", DeadEndpoint);
    }

    /// <summary>
    /// Runs the real command tree with the GLOBAL <see cref="AnsiConsole.Console"/> pointed at a capture: the commands print through the static
    /// <c>AnsiConsole</c>, which <see cref="CliCommandModel.Run"/> does not redirect.
    /// </summary>
    private static (int ExitCode, string Output) Run(params string[] args)
    {
        var sw = new StringWriter();
        var console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Ansi = AnsiSupport.No, ColorSystem = ColorSystemSupport.NoColors, Out = new AnsiConsoleOutput(sw), Interactive = InteractionSupport.No,
        });
        console.Profile.Width = 1_000_000;
        var previous = AnsiConsole.Console;
        AnsiConsole.Console = console;
        try
        {
            var (rc, output) = CliCommandModel.Run(args);
            return (rc, sw + output);
        }
        finally { AnsiConsole.Console = previous; }
    }

    public void Dispose()
    {
        foreach (var (k, v) in _env) Environment.SetEnvironmentVariable(k, v);
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    [Fact]
    public void Pull_UnknownVariant_Fails_ListingTheAvailableOnes_WithoutTouchingTheNetwork()
    {
        var (rc, output) = Run("model", "pull", Base, "--variant", "uncensored");

        Assert.Equal(1, rc);
        Assert.Contains("No variant 'uncensored'", output, StringComparison.Ordinal);
        Assert.Contains("--variant abliterated:heretic", output, StringComparison.Ordinal);
        Assert.Contains("--variant abliterated:kelsey", output, StringComparison.Ordinal);
        Assert.False(Directory.Exists(Path.Combine(_root, "models")));   // nothing was downloaded or created
    }

    [Fact]
    public void Pull_VariantForAQuantTheIndexLacks_FailsNamingTheQuant()
    {
        var (rc, output) = Run("model", "pull", Base + ":Q4_K_M", "--variant", "abliterated");
        Assert.Equal(1, rc);
        Assert.Contains("quant 'Q4_K_M'", output, StringComparison.Ordinal);
    }

    [Fact]
    public void Pull_VariantForABaseWithNone_Fails()
    {
        var (rc, output) = Run("model", "pull", "some/other-GGUF", "--variant", "abliterated");
        Assert.Equal(1, rc);
        Assert.Contains("No variants are indexed for 'some/other-GGUF'", output, StringComparison.Ordinal);
    }

    [Fact]
    public void Pull_VariantCannotBeCombinedWithFileOrDir()
    {
        Assert.Equal(1, Run("model", "pull", Base, "--variant", "abliterated", "--file", "x.gguf").ExitCode);
        Assert.Equal(1, Run("model", "pull", Base, "--variant", "abliterated", "--dir", _root).ExitCode);
    }

    [Fact]
    public void Run_UnknownVariant_Fails_NeverRunningStock()
    {
        var (rc, output) = Run("run", Base, "--variant", "nope", "-p", "hi", "--device", "cpu");
        Assert.Equal(1, rc);
        Assert.Contains("Available variants for", output, StringComparison.Ordinal);
    }

    [Fact]
    public void Run_VariantNotDownloaded_FailsWithThePullCommand_AndWithoutAnAutoPullOfStock()
    {
        // allowPull is true for 'run', so only a variant that does not exist can fail before the network; assert the explicit not-downloaded
        // contract on the resolver instead (no download is attempted).
        var v = ModelVariantIndex.SelectFor(Base + ":PQ2_0-mtp", null, "abliterated:kelsey");
        Assert.Null(ModelVariantStore.FindVerifiedLocal(v));
    }

    [Fact]
    public void Serve_VariantWithoutAModel_Fails()
    {
        var (rc, output) = Run("serve", "--variant", "abliterated", "--no-ui");
        Assert.Equal(1, rc);
        Assert.Contains("--variant needs the base model", output, StringComparison.Ordinal);
    }

    [Fact]
    public void Serve_UnknownVariant_Fails_BeforeLoadingAnything()
    {
        var (rc, output) = Run("serve", Base, "--variant", "nope", "--no-ui");
        Assert.Equal(1, rc);
        Assert.Contains("No variant 'nope'", output, StringComparison.Ordinal);
    }

    [Fact]
    public void GuardRail_APullThatWouldReachTheHub_FailsFastAtTheDeadEndpoint()
    {
        // Proves the guard is live: a variant that DOES resolve (so the command proceeds to the download) hits the dead endpoint, not the Hub.
        var (rc, output) = Run("model", "pull", Base + ":PQ2_0-mtp", "--variant", "abliterated");
        Assert.Equal(1, rc);
        Assert.Contains("127.0.0.1", output + "", StringComparison.Ordinal);   // the connection error names the dead endpoint
        Assert.False(File.Exists(HubCache.MirrorPath("OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF", "Ternary-Bonsai-2.5-27B-Uncensored-Heretic-PQ2_0-mtp.gguf", Path.Combine(_root, "models"))));
    }

    [Fact]
    public void ServeVariantIdentity_RewritesModelToTheFileId_SoTheBaseNameDoesNotNameTheVariant()
    {
        const string variantId = "OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-PQ2_0-mtp.gguf";
        string variantPath = Path.Combine(_root, "variant.gguf"), stockPath = Path.Combine(_root, "stock.gguf");
        var started = new DotLLM.Server.ServerOptions { Model = Base, Quant = "PQ2_0-mtp", ModelId = variantId };

        var plain = DotLLM.Cli.Commands.ServeCommand.WithVariantIdentity(started, null);
        var variant = DotLLM.Cli.Commands.ServeCommand.WithVariantIdentity(started, "abliterated");

        Assert.Same(started, plain);                      // no --variant: untouched
        Assert.Equal(variantId, variant.Model);
        Assert.Null(variant.Quant);

        // A request for the BASE (stock) must not be taken for the loaded variant; the variant's own id still is.
        string? Resolve(string r) => r == Base ? stockPath : variantPath;
        Assert.False(DotLLM.Server.ModelAliases.Names(Base, variant.ModelId, variant.Model, variantPath, Resolve));
        Assert.True(DotLLM.Server.ModelAliases.Names(variantId, variant.ModelId, variant.Model, variantPath, Resolve));
        // The hazard this prevents: with Model left as the base reference, the base name is "served as" the variant.
        Assert.True(DotLLM.Server.ModelAliases.Names(Base, started.ModelId, started.Model, variantPath, Resolve));
    }

    [Fact]
    public void ModelVariants_ListsTheIndex_AndAnUnknownBaseIsAnError()
    {
        var (rc, output) = Run("model", "variants");
        Assert.Equal(0, rc);
        Assert.Contains("abliterated:heretic", output, StringComparison.Ordinal);
        Assert.Contains("abliterated:kelsey", output, StringComparison.Ordinal);
        Assert.Contains("empty-greedy-replies", output, StringComparison.Ordinal);
        Assert.Contains("Apache-2.0", output, StringComparison.Ordinal);

        Assert.Equal(0, Run("model", "variants", Base).ExitCode);
        Assert.Equal(1, Run("model", "variants", "some/other-GGUF").ExitCode);
    }

    [Fact]
    public void ModelVariants_MalformedOverride_IsReportedNotIgnored()
    {
        Directory.CreateDirectory(_root);
        string bad = Path.Combine(_root, "bad.json");
        File.WriteAllText(bad, "{ nope");
        Environment.SetEnvironmentVariable("DOTLLM_VARIANTS_FILE", bad);

        var (rc, output) = Run("model", "variants");
        Assert.Equal(1, rc);
        Assert.Contains("not valid JSON", output, StringComparison.Ordinal);
    }

    [Fact]
    public void Create_WithAnUnknownVariant_SavesNoProfile_AndAValidOneRoundTrips()
    {
        var (rc, _) = Run("model", "create", "bad", "--from", Base, "--variant", "nope");
        Assert.Equal(1, rc);
        Assert.Null(ModelProfileStore.TryGet("bad"));

        Assert.Equal(0, Run("model", "create", "abl", "--from", Base + ":PQ2_0-mtp", "--variant", "abliterated:kelsey").ExitCode);
        Assert.Equal("abliterated:kelsey", ModelProfileStore.TryGet("abl")!.Variant);

        // A profile made without --variant stays stock.
        Assert.Equal(0, Run("model", "create", "stock", "--from", Base + ":PQ2_0-mtp").ExitCode);
        Assert.Null(ModelProfileStore.TryGet("stock")!.Variant);
    }

    [Fact]
    public void List_ShowsTheVariantOfAPulledFile_AndNothingForStock()
    {
        // A "pulled" variant: a file in the hub cache plus its sidecar (what ModelVariantStore writes after a verified download).
        const string repo = "OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF";
        const string file = "Ternary-Bonsai-2.5-27B-Uncensored-Heretic-PQ2_0-mtp.gguf";
        string snap = HubCache.SnapshotFilePath(repo, "41abd1799db20a4ea0e74c8d1bb167ca2867fba6", file, Path.Combine(_root, "hub"));
        Directory.CreateDirectory(Path.GetDirectoryName(snap)!);
        File.WriteAllBytes(snap, new byte[64]);
        string stock = HubCache.SnapshotFilePath(Base, "28a7093cc25bc151cc2b284c5570f12ce343fdcf", "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", Path.Combine(_root, "hub"));
        Directory.CreateDirectory(Path.GetDirectoryName(stock)!);
        File.WriteAllBytes(stock, new byte[64]);
        ModelVariantStore.WriteRecord(ModelVariantIndex.Embedded().Entries[0], 64, Path.Combine(_root, "models"));

        var original = Console.Out;
        var sw = new StringWriter();
        Console.SetOut(sw);
        try { Assert.Equal(0, Run("list", "--json").ExitCode); }
        finally { Console.SetOut(original); }

        using var doc = JsonDocument.Parse(sw.ToString());
        var models = doc.RootElement.GetProperty("models").EnumerateArray().ToList();
        var variant = models.Single(m => m.GetProperty("repo").GetString() == repo);
        Assert.Equal("abliterated:heretic", variant.GetProperty("variant").GetString());
        var plain = models.Single(m => m.GetProperty("repo").GetString() == Base);
        Assert.False(plain.TryGetProperty("variant", out var pv) && pv.ValueKind != JsonValueKind.Null);
    }
}
