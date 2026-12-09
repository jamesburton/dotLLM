using DotLLM.Cli.Commands;
using DotLLM.Cli.Helpers;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Server;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Cli;

/// <summary>
/// #2309: <c>--cache-type-k/-v q8_0</c> (and the <c>--kv-quant-k/-v</c> alias) for Qwen4-35B-A3B reaches a q8_0 K/V cache on every backend through the per-instance route
/// TurboQuant uses. These tests need no device: they cover the flag grammar (<see cref="Qwen4ExpKv.Refusal"/>), the precedence notice, what the commands hand the shared
/// loader (<see cref="DeviceModelLoader.PlanObserver"/>, which aborts before a device is touched), and the CPU cache the request builds. The CUDA / Vulkan instances are
/// covered by <c>CudaQwen4ExpQ8CliTests</c> / <c>VulkanQwen4ExpQ8CliTests</c>. Mutants are recorded in the PR body.
/// </summary>
[Collection("CliPlanWiring")]   // RunCommand / ChatCommand open a Spectre status display: two of them at once throw
public sealed class Qwen4ExpKvCliTests : IDisposable
{
    private sealed class Abort : Exception { }

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-kvcli-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _d = [];
    public void Dispose()
    {
        foreach (var x in _d) x.Dispose();
        try { Directory.Delete(_dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string Fixture()
    {
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, "q4e.gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Tiny, Q4eQuant.F32));
        return path;
    }

    private static readonly ModelConfig Q4e = new()
    {
        Architecture = Architecture.Qwen4Exp, VocabSize = 100, HiddenSize = 64, IntermediateSize = 64, NumLayers = 2,
        NumAttentionHeads = 2, NumKvHeads = 2, HeadDim = 32, MaxSequenceLength = 64,
    };

    private static KvCacheConfig Kv(string? k, string? v)
    {
        Assert.True(KvStorageCli.TryBuild(k, v, null, null, 0, out var req, out _));
        return KvStorageCli.BuildKvConfig(req, 0, out _);
    }

    // ---- the grammar: what each backend accepts, refuses, and selects ----

    [Theory]
    [InlineData(null, null, 0, KvBackendKind.Cuda, false, null, null)]
    [InlineData("q8_0", "q8_0", 0, KvBackendKind.Cuda, false, null, Qwen4ExpKvFormat.Q8_0)]
    [InlineData("q8_0", "q8_0", 0, KvBackendKind.Vulkan, false, null, Qwen4ExpKvFormat.Q8_0)]
    [InlineData("q8", "q8", 0, KvBackendKind.Vulkan, false, null, Qwen4ExpKvFormat.Q8_0)]
    [InlineData("f16", "f16", 0, KvBackendKind.Cuda, false, null, Qwen4ExpKvFormat.F16)]
    [InlineData("f32", null, 0, KvBackendKind.Vulkan, false, null, Qwen4ExpKvFormat.F16)]
    [InlineData("q8_0", null, 0, KvBackendKind.Cuda, false, "same family", null)]
    [InlineData(null, "q8_0", 0, KvBackendKind.Vulkan, false, "same family", null)]
    [InlineData("q8_0", "f16", 0, KvBackendKind.Vulkan, false, "same family", null)]
    [InlineData("q8_0", null, 0, KvBackendKind.Cpu, false, "same family", null)]       // the CPU would only fail in the first forward
    [InlineData("q8_0", "q8_0", 0, KvBackendKind.Cuda, true, "Edge0", null)]
    [InlineData("q4_0", "q4_0", 0, KvBackendKind.Cuda, false, "q4_0", null)]
    [InlineData("q4_0", "q4_0", 0, KvBackendKind.Vulkan, false, "q4_0", null)]
    [InlineData("q8_0", "q4_0", 0, KvBackendKind.Cuda, false, "q4_0", null)]
    [InlineData("q4_0", "q4_0", 0, KvBackendKind.Cpu, false, null, Qwen4ExpKvFormat.F16)]   // CPU: the engine cache does q4_0
    [InlineData("q8_0", "q4_0", 0, KvBackendKind.Cpu, false, null, Qwen4ExpKvFormat.F16)]
    [InlineData("q8_0", "q8_0", 128, KvBackendKind.Vulkan, false, "--cache-window", null)]
    [InlineData("q8_0", "q8_0", 128, KvBackendKind.Cpu, false, null, Qwen4ExpKvFormat.Q8_0)]
    [InlineData("q8_0", "q4_0", 0, KvBackendKind.Unknown, false, null, Qwen4ExpKvFormat.F16)]   // an auto device: the post-load Apply repeats the GPU rules
    [InlineData("tq4", "tq4", 0, KvBackendKind.Cuda, false, null, null)]                      // TurboQuant has its own path
    public void Refusal_FollowsTheBackendGrammar(string? k, string? v, int window, KvBackendKind backend, bool edge0, string? refusalContains, Qwen4ExpKvFormat? format)
    {
        string? refusal = Qwen4ExpKv.Refusal(k, v, window, backend, edge0, out var fmt);
        if (refusalContains is null) { Assert.Null(refusal); Assert.Equal(format, fmt); }
        else { Assert.Contains(refusalContains, refusal); Assert.Null(fmt); }
    }

    // ---- precedence: a flag that was given wins over the legacy variable, with a one-line notice ----

    [Theory]
    [InlineData(KvBackendKind.Cuda, Qwen4ExpKvFormat.Q8_0, null, null)]
    [InlineData(KvBackendKind.Cuda, Qwen4ExpKvFormat.Q8_0, "", null)]
    [InlineData(KvBackendKind.Cuda, Qwen4ExpKvFormat.Q8_0, "q8_0", null)]
    [InlineData(KvBackendKind.Cuda, Qwen4ExpKvFormat.Q8_0, "q8", null)]
    [InlineData(KvBackendKind.Vulkan, Qwen4ExpKvFormat.F16, "F16", null)]
    [InlineData(KvBackendKind.Cuda, Qwen4ExpKvFormat.Q8_0, "f16", "DOTLLM_CUDA_QWEN4EXP_KV=f16")]
    [InlineData(KvBackendKind.Cuda, Qwen4ExpKvFormat.F16, "q8_0", "DOTLLM_CUDA_QWEN4EXP_KV=q8_0")]
    [InlineData(KvBackendKind.Vulkan, Qwen4ExpKvFormat.F16, "q8_0", "DOTLLM_VK_QWEN4EXP_KV=q8_0")]
    [InlineData(KvBackendKind.Vulkan, Qwen4ExpKvFormat.Q8_0, "f32", "DOTLLM_VK_QWEN4EXP_KV=f32")]
    [InlineData(KvBackendKind.Cuda, Qwen4ExpKvFormat.F16, "banana", "DOTLLM_CUDA_QWEN4EXP_KV=banana")]   // an invalid legacy value is overridden, not parsed
    public void PrecedenceNotice_NamesTheVariableTheFlagOverrides(KvBackendKind backend, Qwen4ExpKvFormat flag, string? env, string? expectContains)
    {
        string? notice = Qwen4ExpKv.PrecedenceNotice(backend, flag, env);
        if (expectContains is null) Assert.Null(notice);
        else
        {
            Assert.NotNull(notice);
            Assert.Contains(expectContains, notice);
            Assert.Contains("overrides", notice);
            Assert.DoesNotContain('\n', notice);   // one line
        }
    }

    // ---- reachability: flags -> TryBuild -> BuildKvConfig -> plan / refusal ----

    [Theory]
    [InlineData("q8_0", "q8_0", null, null)]
    [InlineData(null, null, "q8_0", "q8_0")]   // the --kv-quant-k/-v alias (bench's only spelling)
    public void Q8Flags_BuildAQ8Request_ThatPlansQ8(string? ck, string? cv, string? kk, string? kvq)
    {
        Assert.True(KvStorageCli.TryBuild(ck, cv, kk, kvq, 0, out var req, out _));
        var kv = KvStorageCli.BuildKvConfig(req, 0, out string? mismatch);
        Assert.Null(mismatch);
        Assert.Equal(KvCacheDType.Q8_0, kv.KeyDType);
        Assert.Equal(KvCacheDType.Q8_0, kv.ValueDType);
        Assert.False(kv.IsTurboQuantAny);
        Assert.Null(KvStorageCli.Qwen4ExpRefusal(Q4e, req.KeyText, req.ValueText, 0, "vulkan"));

        var planned = DeviceModelLoader.PlanKv(Q4e, req.KeyText, req.ValueText, 0);
        Assert.Equal(kv, planned);                                                   // the command hands the loader the request
        Assert.Equal(VulkanKvStorage.Q8_0, DeviceModelLoader.Qwen4ExpVulkanKvPlan(Q4e, planned));
        Assert.Equal(planned, DeviceModelLoader.WithQwen4ExpTqPlan(new MoeOffloadOptions(), Q4e, planned)!.KvRequest);   // and the CUDA planner reads it from the offload options
        Assert.Null(DeviceModelLoader.Qwen4ExpTqPlanBits(Q4e, planned));             // not a TurboQuant plan
    }

    [Fact]
    public void ExplicitF16_PlansF16_SoItBeatsALegacyQ8Variable_AndNoFlagPlansNothing()
    {
        var f16 = DeviceModelLoader.PlanKv(Q4e, "f16", "f16", 0);
        Assert.NotNull(f16);
        Assert.Equal(VulkanKvStorage.F16, DeviceModelLoader.Qwen4ExpVulkanKvPlan(Q4e, f16));
        Assert.Null(DeviceModelLoader.PlanKv(Q4e, null, null, 0));
        Assert.Null(DeviceModelLoader.PlanKv(Q4e, "  ", "", 0));
        Assert.Null(DeviceModelLoader.Qwen4ExpVulkanKvPlan(Q4e, null));
        Assert.Null(DeviceModelLoader.WithQwen4ExpTqPlan(null, Q4e, null));          // no flag: the offload options are left to the environment
        // Another architecture never gets a qwen4exp plan, and a TurboQuant request still plans as before.
        var llama = Q4e with { Architecture = Architecture.Llama };
        Assert.Null(DeviceModelLoader.PlanKv(llama, "q8_0", "q8_0", 0));
        Assert.Null(DeviceModelLoader.Qwen4ExpVulkanKvPlan(llama, Kv("q8_0", "q8_0")));
        Assert.Equal(4, DeviceModelLoader.PlanKv(Q4e, "tq4", "tq4", 0)!.Value.TurboQuantBits);
        Assert.Null(DeviceModelLoader.Qwen4ExpVulkanKvPlan(Q4e, DeviceModelLoader.PlanKv(Q4e, "tq4", "tq4", 0)));
    }

    [Fact]
    public void MixedPairs_AreRefusedWithAClearMessage_OnEveryEntryPoint()
    {
        Assert.True(KvStorageCli.TryBuild("q8_0", null, null, null, 0, out var req, out _));
        foreach (string device in new[] { "cpu", "gpu:0", "vulkan" })
            Assert.Contains("same family", KvStorageCli.Qwen4ExpRefusal(Q4e, req.KeyText, req.ValueText, 0, device));
        var serve = new ServerOptions { Model = "m", CacheTypeK = "q8_0", Device = "gpu:0" };
        Assert.Contains("same family", ServerStartup.PreLoadQwen4ExpKvRefusal(serve, Q4e));
        Assert.Null(ServerStartup.PreLoadQwen4ExpKvRefusal(serve with { CacheTypeV = "q8_0" }, Q4e));
        Assert.Null(ServerStartup.PreLoadQwen4ExpKvRefusal(serve, Q4e with { Architecture = Architecture.Llama }));
        Assert.Contains("q4_0", ServerStartup.PreLoadQwen4ExpKvRefusal(new ServerOptions { Model = "m", CacheTypeK = "q4_0", CacheTypeV = "q4_0", Device = "vulkan" }, Q4e));
    }

    // ---- the load plan: the commands pass the request to LoadExact ----

    private static (DeviceKind Kind, MoeOffloadOptions? Moe, int? Bits, VulkanKvStorage? Q4eKv)? Capture(Action run)
    {
        VulkanKvStorage? q4e = null; (DeviceKind, MoeOffloadOptions?, int?)? seen = null;
        DeviceModelLoader.PlanKvObserver = (_, f) => q4e = f;
        DeviceModelLoader.PlanObserver = (k, m, b) => { seen = (k, m, b); throw new Abort(); };
        try { run(); } catch (Abort) { } finally { DeviceModelLoader.PlanObserver = null; DeviceModelLoader.PlanKvObserver = null; }
        return seen is { } s ? (s.Item1, s.Item2, s.Item3, q4e) : null;
    }

    private static async Task<(DeviceKind Kind, MoeOffloadOptions? Moe, int? Bits, VulkanKvStorage? Q4eKv)?> CaptureAsync(Func<Task<int>> run)
    {
        VulkanKvStorage? q4e = null; (DeviceKind, MoeOffloadOptions?, int?)? seen = null;
        DeviceModelLoader.PlanKvObserver = (_, f) => q4e = f;
        DeviceModelLoader.PlanObserver = (k, m, b) => { seen = (k, m, b); throw new Abort(); };
        try { await run(); } catch (Abort) { } finally { DeviceModelLoader.PlanObserver = null; DeviceModelLoader.PlanKvObserver = null; }
        return seen is { } s ? (s.Item1, s.Item2, s.Item3, q4e) : null;
    }

    [Fact]
    public void LoadExact_PlansTheFlagFormat_OnBothGpuPaths()
    {
        var threading = new ThreadingConfig(0, 0);
        var q8 = Kv("q8_0", "q8_0");
        var cuda = Capture(() => DeviceModelLoader.LoadExact(null!, Q4e, "gpu:0", null, threading, _ => { }, _ => { }, kv: q8));
        Assert.Equal(DeviceKind.Cuda, cuda!.Value.Kind);
        Assert.Equal(q8, cuda.Value.Moe!.KvRequest);                      // the CUDA planner reads Q8_0 from here (CudaQwen4ExpQ8CliTests)
        Assert.Null(cuda.Value.Bits);
        var vk = Capture(() => DeviceModelLoader.LoadExact(null!, Q4e, "vulkan", null, threading, _ => { }, _ => { }, kv: q8));
        Assert.Equal(VulkanKvStorage.Q8_0, vk!.Value.Q4eKv);              // the Vulkan plan charges 36-byte blocks and the model keeps the format
        Assert.Null(vk.Value.Bits);

        var f16 = Capture(() => DeviceModelLoader.LoadExact(null!, Q4e, "vulkan", null, threading, _ => { }, _ => { }, kv: Kv("f16", "f16")));
        Assert.Equal(VulkanKvStorage.F16, f16!.Value.Q4eKv);

        var none = Capture(() => DeviceModelLoader.LoadExact(null!, Q4e, "vulkan", null, threading, _ => { }, _ => { }));
        Assert.Null(none!.Value.Q4eKv);
        Assert.Null(none.Value.Moe?.KvRequest);
        var llama = Capture(() => DeviceModelLoader.LoadExact(null!, Q4e with { Architecture = Architecture.Llama }, "gpu:0", null, threading, _ => { }, _ => { }, kv: q8));
        Assert.Null(llama!.Value.Moe?.KvRequest);
    }

    [Fact]
    public async Task RunAndChat_PassTheQ8Request_ToTheSharedLoader()
    {
        string path = Fixture();
        var run = await CaptureAsync(() => new RunCommand().ExecuteAsync(null!,
            new RunCommand.Settings { Model = path, Prompt = "hi", Device = "cpu", CacheTypeK = "q8_0", CacheTypeV = "q8_0" }));
        Assert.Equal(KvCacheDType.Q8_0, run!.Value.Moe!.KvRequest!.Value.KeyDType);
        Assert.Equal(KvCacheDType.Q8_0, run.Value.Moe.KvRequest!.Value.ValueDType);

        // the --kv-quant-k/-v spelling reaches the same plan
        var alias = await CaptureAsync(() => new RunCommand().ExecuteAsync(null!,
            new RunCommand.Settings { Model = path, Prompt = "hi", Device = "cpu", KvQuantK = "q8_0", KvQuantV = "q8_0" }));
        Assert.Equal(KvCacheDType.Q8_0, alias!.Value.Moe!.KvRequest!.Value.KeyDType);

        var chat = await CaptureAsync(() => new ChatCommand().ExecuteAsync(null!,
            new ChatCommand.Settings { Model = path, Device = "cpu", CacheTypeK = "q8_0", CacheTypeV = "q8_0" }));
        Assert.Equal(KvCacheDType.Q8_0, chat!.Value.Moe!.KvRequest!.Value.KeyDType);

        var none = await CaptureAsync(() => new RunCommand().ExecuteAsync(null!, new RunCommand.Settings { Model = path, Prompt = "hi", Device = "cpu" }));
        Assert.NotNull(none);
        Assert.Null(none!.Value.Moe?.KvRequest);
    }

    [Fact]
    public async Task RunAndChat_RefuseAMixedPair_BeforeAnythingLoads()
    {
        string path = Fixture();
        int exit = 0;
        var run = await CaptureAsync(async () => exit = await new RunCommand().ExecuteAsync(null!,
            new RunCommand.Settings { Model = path, Prompt = "hi", Device = "cpu", CacheTypeK = "q8_0" }));
        Assert.Null(run);          // the load plan was never reached
        Assert.Equal(1, exit);
        int chatExit = 0;
        var chat = await CaptureAsync(async () => chatExit = await new ChatCommand().ExecuteAsync(null!,
            new ChatCommand.Settings { Model = path, Device = "cpu", CacheTypeV = "q8_0" }));
        Assert.Null(chat);
        Assert.Equal(1, chatExit);
        int benchExit = new BenchCommand().Execute(null!, new BenchCommand.Settings { Model = path, Device = "cpu", KvQuantK = "q8_0" });
        Assert.Equal(1, benchExit);
    }

    // ---- CPU: the request builds the engine's quantized cache and the model runs on it ----

    [Fact]
    public unsafe void Cpu_Q8Request_RunsOnAQuantizedCache_WithRowsInTheQuantizedRegion()
    {
        var kv = Kv("q8_0", "q8_0");
        var (m, g, c) = ModelLoader.LoadFromGguf(Fixture());
        _d.Add(g); _d.Add(m);
        var q4e = (Qwen4ExpTransformerModel)m;
        Assert.Equal(KvFlagTarget.Cpu, KvStorageCli.Classify(q4e, isVulkan: false));
        Assert.True(KvStorageCli.TryBuild("q8_0", "q8_0", null, null, 0, out var req, out _));
        KvStorageCli.Apply(q4e, req);                                                 // accepted, no per-instance state on the CPU
        // What RunCommand / ChatCommand / the bench CPU path build for a quantized request.
        using var cache = new QuantizedKvCache(KvGeometry.FromConfig(c, ((IModel)q4e).SupportsCompactSlidingKv), 64, kv.KeyDType, kv.ValueDType, kv.MixedPrecisionWindowSize);
        int[] ids = Enumerable.Range(4, 12).ToArray();
        using var st = q4e.CreateState();
        using (q4e.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, st, cache, lastTokenLogitsOnly: false)) { }
        Assert.Equal(KvCacheDType.Q8_0, cache.KeyDType);
        Assert.Equal(KvCacheDType.Q8_0, cache.ValueDType);
        Assert.True(cache.QuantizedLength > 0, "rows must be stored quantized");
        // serve's paged default must not take a qwen4exp request: the QSA row gather needs the engine's quantized cache
        Assert.False(ServerStartup.IsPagedQ8Eligible(kv, c, q4e));
    }

    [Fact]
    public void Cpu_MixedQuantizedAndUnquantized_IsRefusedByApply_NotByTheFirstForward()
    {
        var (m, g, _) = ModelLoader.LoadFromGguf(Fixture());
        _d.Add(g); _d.Add(m);
        Assert.True(KvStorageCli.TryBuild("q8_0", null, null, null, 0, out var req, out _));
        var ex = Assert.Throws<NotSupportedException>(() => KvStorageCli.Apply(m, req));
        Assert.Contains("same family", ex.Message);
        // q8_0 mixed with q4_0 is a real CPU format pair and is accepted
        Assert.True(KvStorageCli.TryBuild("q8_0", "q4_0", null, null, 0, out var ok, out _));
        KvStorageCli.Apply(m, ok);
    }

    [Fact]
    public void Warnings_TheQwen4ExpTarget_HonoursTheFlags()
    {
        Assert.True(KvStorageCli.TryBuild("q8_0", "q8_0", null, null, 0, out var req, out _));
        Assert.Empty(KvStorageCli.Warnings(req, KvFlagTarget.Qwen4Exp, "Qwen4Exp", "vulkan", engineCacheHonoured: true));
        Assert.Empty(KvStorageCli.Warnings(req, KvFlagTarget.Qwen4Exp, "Qwen4Exp", "cuda", engineCacheHonoured: false));
        Assert.Equal(2, KvStorageCli.Warnings(req, KvFlagTarget.Vulkan, "Qwen4Exp", "vulkan", engineCacheHonoured: true).Count);   // the old "ignored" shape still exists for other hosts
    }
}
