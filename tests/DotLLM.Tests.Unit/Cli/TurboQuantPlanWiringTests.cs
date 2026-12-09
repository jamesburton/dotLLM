using DotLLM.Cli.Commands;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Server;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;

namespace DotLLM.Tests.Unit.Cli;

/// <summary>
/// #2299: the commands hand a TurboQuant request to the shared loader so the load plan (CUDA planner, Vulkan plan bits) is sized with codes + norms bytes. The
/// observer on <see cref="DeviceModelLoader.PlanObserver"/> sees what <c>LoadExact</c> is about to plan with and aborts the load before any device is touched,
/// so these run on CPU only. Mutants (each recorded in the PR): delete the <c>kv</c> argument in <c>RunCommand</c> / <c>ChatCommand</c> / <c>DeviceCli.Load</c>, or the
/// <c>WithQwen4ExpTqPlan</c> call in <c>LoadExact</c>: <c>KvRequest</c> stays null and the assertions fail.
/// </summary>
[Collection("CliPlanWiring")]
public sealed class TurboQuantPlanWiringTests : IDisposable
{
    private sealed class Abort : Exception { }

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-tq-plan-wiring-" + Guid.NewGuid().ToString("N"));
    public void Dispose() { try { Directory.Delete(_dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { } }

    private string Fixture()
    {
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, "q4e.gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Tiny, Q4eQuant.F32));
        return path;
    }

    private static (DeviceKind Kind, MoeOffloadOptions? Moe, int? Bits)? Capture(Action run)
    {
        (DeviceKind, MoeOffloadOptions?, int?)? seen = null;
        DeviceModelLoader.PlanObserver = (k, m, b) => { seen = (k, m, b); throw new Abort(); };
        try { run(); } catch (Abort) { } finally { DeviceModelLoader.PlanObserver = null; }
        return seen;
    }

    private static async Task<(DeviceKind Kind, MoeOffloadOptions? Moe, int? Bits)?> CaptureAsync(Func<Task<int>> run)
    {
        (DeviceKind, MoeOffloadOptions?, int?)? seen = null;
        DeviceModelLoader.PlanObserver = (k, m, b) => { seen = (k, m, b); throw new Abort(); };
        try { await run(); } catch (Abort) { } finally { DeviceModelLoader.PlanObserver = null; }
        return seen;
    }

    [Fact]
    public void LoadExact_AttachesTheTurboQuantRequestToThePlannerOptions_ForQwen4Exp()
    {
        var cfg = new ModelConfig
        {
            Architecture = Architecture.Qwen4Exp, VocabSize = 100, HiddenSize = 64, IntermediateSize = 64, NumLayers = 2,
            NumAttentionHeads = 2, NumKvHeads = 2, HeadDim = 32, MaxSequenceLength = 64,
        };
        var tq4 = new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: 4);
        var threading = new ThreadingConfig(0, 0);
        var seen = Capture(() => DeviceModelLoader.LoadExact(null!, cfg, "gpu:0", null, threading, _ => { }, _ => { }, kv: tq4));
        Assert.NotNull(seen);
        Assert.Equal(DeviceKind.Cuda, seen!.Value.Kind);
        Assert.Equal(tq4, seen.Value.Moe!.KvRequest);
        Assert.Equal(4, seen.Value.Bits);

        var vk = Capture(() => DeviceModelLoader.LoadExact(null!, cfg, "vulkan", null, threading, _ => { }, _ => { }, kv: tq4));
        Assert.Equal(DeviceKind.Vulkan, vk!.Value.Kind);
        Assert.Equal(4, vk.Value.Bits);

        // No request, or another architecture: nothing is attached.
        var none = Capture(() => DeviceModelLoader.LoadExact(null!, cfg, "gpu:0", null, threading, _ => { }, _ => { }));
        Assert.Null(none!.Value.Moe?.KvRequest);
        Assert.Null(none.Value.Bits);
        var llama = Capture(() => DeviceModelLoader.LoadExact(null!, cfg with { Architecture = Architecture.Llama }, "gpu:0", null, threading, _ => { }, _ => { }, kv: tq4));
        Assert.Null(llama!.Value.Moe?.KvRequest);
    }

    [Fact]
    public async Task RunCommand_PassesTheTurboQuantRequestToTheSharedLoader()
    {
        string path = Fixture();
        var s = new RunCommand.Settings { Model = path, Prompt = "hi", Device = "cpu", CacheTypeK = "tq4", CacheTypeV = "tq4", Paged = false };
        var seen = await CaptureAsync(() => new RunCommand().ExecuteAsync(null!, s));
        Assert.NotNull(seen);
        Assert.Equal(4, seen!.Value.Moe!.KvRequest!.Value.TurboQuantBits);
        var none = await CaptureAsync(() => new RunCommand().ExecuteAsync(null!, new RunCommand.Settings { Model = path, Prompt = "hi", Device = "cpu" }));
        Assert.NotNull(none);
        Assert.Null(none!.Value.Moe?.KvRequest);
    }

    [Fact]
    public async Task ChatCommand_PassesTheTurboQuantRequestToTheSharedLoader()
    {
        string path = Fixture();
        var s = new ChatCommand.Settings { Model = path, Device = "cpu", CacheTypeK = "tq4", CacheTypeV = "tq4" };
        var seen = await CaptureAsync(() => new ChatCommand().ExecuteAsync(null!, s));
        Assert.NotNull(seen);
        Assert.Equal(4, seen!.Value.Moe!.KvRequest!.Value.TurboQuantBits);
    }
}
