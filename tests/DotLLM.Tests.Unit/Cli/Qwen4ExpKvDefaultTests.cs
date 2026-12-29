using DotLLM.Cli.Commands;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Server;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;

namespace DotLLM.Tests.Unit.Cli;

/// <summary>
/// #2299 (James, 2026-12-18): tq8 is the default K/V format of Qwen4-35B-A3B on Vulkan; CUDA, CPU, <c>auto</c> and every other architecture keep their defaults, and any
/// explicit choice (a flag in either spelling, <c>DOTLLM_VK_QWEN4EXP_KV</c>) wins. The decision table is <c>Qwen4ExpKv.DefaultFormat</c>;
/// the wiring tests prove the commands hand that default to the shared loader. Mutants are recorded in the PR body.
/// </summary>
[Collection("CliPlanWiring")]   // RunCommand / ChatCommand open a Spectre status display; the tests also set a process-wide environment variable
public sealed class Qwen4ExpKvDefaultTests : IDisposable
{
    private sealed class Abort : Exception { }

    private static readonly ModelConfig Q4e = new()
    {
        Architecture = Architecture.Qwen4Exp, VocabSize = 100, HiddenSize = 64, IntermediateSize = 64, NumLayers = 2,
        NumAttentionHeads = 2, NumKvHeads = 2, HeadDim = 32, MaxSequenceLength = 64,
    };

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-kvdef-" + Guid.NewGuid().ToString("N"));
    private readonly string? _savedEnv = Environment.GetEnvironmentVariable(Qwen4ExpKv.VulkanEnvVar);

    public void Dispose()
    {
        Environment.SetEnvironmentVariable(Qwen4ExpKv.VulkanEnvVar, _savedEnv);
        try { Directory.Delete(_dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string Fixture()
    {
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, "q4e.gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Tiny, Q4eQuant.F32));
        return path;
    }

    private static string? Def(KvBackendKind b, string? k = null, string? v = null, int window = 0, bool draft = false, bool edge0 = false,
        string? env = null, string? qsa = null, ModelConfig? cfg = null)
        => Qwen4ExpKv.DefaultFormat(cfg ?? Q4e, b, k, v, window, draft, edge0, env, qsa);

    // ---- the decision table ----

    [Fact]
    public void Default_IsTq8_OnVulkanQwen4Exp_AndNothingElse()
    {
        Assert.Equal("tq8", Def(KvBackendKind.Vulkan));
        Assert.Equal("tq8", Qwen4ExpKv.VulkanDefaultFormat);
        foreach (var b in new[] { KvBackendKind.Cuda, KvBackendKind.Cpu, KvBackendKind.Unknown, KvBackendKind.Hip })
            Assert.Null(Def(b));                                                     // CUDA / CPU / auto keep F16 until the CUDA grid is re-measured
        foreach (var arch in new[] { Architecture.Llama, Architecture.Qwen3MoeHybrid, Architecture.NemotronHMoe })
            Assert.Null(Def(KvBackendKind.Vulkan, cfg: Q4e with { Architecture = arch }));
        Assert.Null(Def(KvBackendKind.Vulkan, edge0: true));                         // not validated for Edge0
    }

    [Theory]
    [InlineData("f16", "f16")]
    [InlineData("q8_0", "q8_0")]
    [InlineData("tq4", "tq4")]
    [InlineData("f32", null)]
    [InlineData(null, "f16")]
    public void ExplicitFlag_Wins(string? k, string? v) => Assert.Null(Def(KvBackendKind.Vulkan, k, v));

    [Fact]
    public void EnvironmentOverride_QswOff_Window_AndDraftModel_SuppressTheDefault()
    {
        Assert.Null(Def(KvBackendKind.Vulkan, env: "f16"));
        Assert.Null(Def(KvBackendKind.Vulkan, env: "q8_0"));
        Assert.Null(Def(KvBackendKind.Vulkan, qsa: "0"));        // QSA off needs an F32 cache
        Assert.Equal("tq8", Def(KvBackendKind.Vulkan, qsa: "1"));
        Assert.Null(Def(KvBackendKind.Vulkan, window: 16));      // TurboQuant has no window: would be a refusal
        Assert.Null(Def(KvBackendKind.Vulkan, draft: true));
    }

    [Theory]
    [InlineData("vulkan", KvBackendKind.Vulkan)]
    [InlineData("vulkan:1", KvBackendKind.Vulkan)]
    [InlineData("cpu", KvBackendKind.Cpu)]
    [InlineData("gpu:0", KvBackendKind.Cuda)]
    [InlineData("auto", KvBackendKind.Unknown)]
    [InlineData(null, KvBackendKind.Unknown)]
    public void BackendOfDevice_MapsTheFlag(string? device, KvBackendKind expected) => Assert.Equal(expected, Qwen4ExpKv.BackendOfDevice(device));

    [Fact]
    public void TheDefault_IsAcceptedByTheTurboQuantPreLoadRules()
    {
        var kv = TurboQuantKv.Parse("tq8", "tq8", 0, out string? mismatch);
        Assert.Equal(8, kv.TurboQuantBits);
        Assert.Null(TurboQuantKv.PreLoadRefusal(kv, mismatch, KvCommand.Serve, KvBackendKind.Vulkan, paged: true, Q4e, hasDraftModel: false));
        Assert.Null(TurboQuantKv.QualityWarning(kv, Q4e));       // 8 bits carries no lower-precision warning
        Assert.Contains("--cache-type-k f16", Qwen4ExpKv.DefaultNotice);
        Assert.Contains("DOTLLM_VK_QWEN4EXP_KV=f16", Qwen4ExpKv.DefaultNotice);
    }

    // ---- the wiring: what run / chat resolve before they hand the request to the shared loader ----
    // The commands write the resolved format back into their settings before the load, so these need no GPU: a machine without a servable Vulkan device
    // gets a DeviceUnavailableException from the loader afterwards, which is swallowed here (the observer aborts first where a device exists).

    private static async Task Drive(Func<Task<int>> run)
    {
        DeviceModelLoader.PlanObserver = (_, _, _) => throw new Abort();
        try { await run(); }
        catch (Abort) { }
        catch (DeviceUnavailableException) { }
        finally { DeviceModelLoader.PlanObserver = null; }
    }

    [Fact]
    public async Task RunAndChat_OnVulkan_ResolveTq8_WhenNoFlag()
    {
        Environment.SetEnvironmentVariable(Qwen4ExpKv.VulkanEnvVar, null);
        string path = Fixture();

        var run = new RunCommand.Settings { Model = path, Prompt = "hi", Device = "vulkan" };
        await Drive(() => new RunCommand().ExecuteAsync(null!, run));
        Assert.Equal("tq8", run.CacheTypeK);
        Assert.Equal("tq8", run.CacheTypeV);

        var chat = new ChatCommand.Settings { Model = path, Device = "vulkan" };
        await Drive(() => new ChatCommand().ExecuteAsync(null!, chat));
        Assert.Equal("tq8", chat.CacheTypeK);
        Assert.Equal("tq8", chat.CacheTypeV);
    }

    [Fact]
    public async Task RunAndChat_ExplicitF16_TheAliasAndTheEnvironment_AreLeftAlone()
    {
        Environment.SetEnvironmentVariable(Qwen4ExpKv.VulkanEnvVar, null);
        string path = Fixture();

        var run = new RunCommand.Settings { Model = path, Prompt = "hi", Device = "vulkan", CacheTypeK = "f16", CacheTypeV = "f16" };
        await Drive(() => new RunCommand().ExecuteAsync(null!, run));
        Assert.Equal(("f16", "f16"), (run.CacheTypeK, run.CacheTypeV));

        var alias = new RunCommand.Settings { Model = path, Prompt = "hi", Device = "vulkan", KvQuantK = "f16", KvQuantV = "f16" };
        await Drive(() => new RunCommand().ExecuteAsync(null!, alias));
        Assert.Null(alias.CacheTypeK);                                  // the alias spelling is an explicit request too: no default is written
        Assert.Null(alias.CacheTypeV);

        var chat = new ChatCommand.Settings { Model = path, Device = "vulkan", CacheTypeK = "f16", CacheTypeV = "f16" };
        await Drive(() => new ChatCommand().ExecuteAsync(null!, chat));
        Assert.Equal(("f16", "f16"), (chat.CacheTypeK, chat.CacheTypeV));

        Environment.SetEnvironmentVariable(Qwen4ExpKv.VulkanEnvVar, "f16");
        var env = new RunCommand.Settings { Model = path, Prompt = "hi", Device = "vulkan" };
        await Drive(() => new RunCommand().ExecuteAsync(null!, env));
        Assert.Null(env.CacheTypeK);                                    // no flag: the legacy variable still decides, as before
    }

    [Fact]
    public async Task RunAndChat_OnCpuAndAuto_KeepTheEngineDefault()
    {
        Environment.SetEnvironmentVariable(Qwen4ExpKv.VulkanEnvVar, null);
        string path = Fixture();
        foreach (string device in new[] { "cpu", "auto", "gpu:0" })
        {
            var run = new RunCommand.Settings { Model = path, Prompt = "hi", Device = device };
            await Drive(() => new RunCommand().ExecuteAsync(null!, run));
            Assert.Null(run.CacheTypeK);
            Assert.Null(run.CacheTypeV);
            var chat = new ChatCommand.Settings { Model = path, Device = device };
            await Drive(() => new ChatCommand().ExecuteAsync(null!, chat));
            Assert.Null(chat.CacheTypeK);
        }
    }

    // ---- --device auto (and no device): decided where the backend is known ----

    [Theory]
    [InlineData(null, true)]
    [InlineData("", true)]
    [InlineData("auto", true)]
    [InlineData("vulkan", false)]
    [InlineData("cpu", false)]
    [InlineData("gpu:0", false)]
    public void IsAutoDevice_OnlyForAutoOrUnset(string? device, bool expected) => Assert.Equal(expected, Qwen4ExpKv.IsAutoDevice(device));

    [Fact]
    public void Auto_PlansTq8_OnlyForAVulkanCandidate()
    {
        var tq8 = DeviceModelLoader.PlanKv(Q4e, "tq8", "tq8", 0);
        var user = DeviceModelLoader.PlanKv(Q4e, "q8_0", "q8_0", 0);
        Assert.NotNull(tq8);
        Assert.Equal(tq8, DeviceModelLoader.KvForCandidate(null, tq8, "vulkan"));
        Assert.Equal(tq8, DeviceModelLoader.KvForCandidate(null, tq8, "vulkan:1"));
        foreach (string d in new[] { "cpu", "gpu:0" })
            Assert.Null(DeviceModelLoader.KvForCandidate(null, tq8, d));                       // auto landing on CUDA / CPU keeps F16
        Assert.Equal(user, DeviceModelLoader.KvForCandidate(user, null, "vulkan"));            // not eligible (a flag was given): the request is untouched
    }

    [Fact]
    public void Auto_MarksTheResult_OnlyWhenItLandedOnVulkan()
    {
        var tq8 = DeviceModelLoader.PlanKv(Q4e, "tq8", "tq8", 0);
        Assert.Equal("tq8", DeviceModelLoader.WithDefaultedKv(new DeviceLoadResult(null!, null, "vulkan", null), tq8).DefaultedKvFormat);
        Assert.Null(DeviceModelLoader.WithDefaultedKv(new DeviceLoadResult(null!, null, "cpu", null), tq8).DefaultedKvFormat);
        Assert.Null(DeviceModelLoader.WithDefaultedKv(new DeviceLoadResult(null!, null, "gpu:0", null), tq8).DefaultedKvFormat);
        Assert.Null(DeviceModelLoader.WithDefaultedKv(new DeviceLoadResult(null!, null, "vulkan", null), null).DefaultedKvFormat);   // ineligible (flag / env / skip)
        Assert.Contains("--device auto resolved to Vulkan", Qwen4ExpKv.DefaultNoticeFor(auto: true));
        Assert.DoesNotContain("--device auto", Qwen4ExpKv.DefaultNoticeFor(auto: false));
    }

    [Fact]
    public void AutoEligibility_UsesTheSameSkipsAsAnExplicitVulkanDevice()
    {
        // run / chat ask DefaultFormat with the Vulkan backend for an auto device: the skips are the table above.
        Assert.Equal("tq8", Def(KvBackendKind.Vulkan));
        Assert.Null(Def(KvBackendKind.Vulkan, k: "f16", v: "f16"));
        Assert.Null(Def(KvBackendKind.Vulkan, env: "f16"));
        Assert.Null(Def(KvBackendKind.Vulkan, window: 8));
        Assert.Null(Def(KvBackendKind.Vulkan, edge0: true));
    }
}
