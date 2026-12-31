using DotLLM.Engine.KvCache;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Server;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;

namespace DotLLM.Tests.Unit.Server;

/// #2299 shared base and F1 flip: the host-answered MTP rule, the paged-rule exemption for a host that has no paged pool, the per-instance
/// preparation seam of the qwen4exp hosts, and the proof that the real hosts now run TurboQuant in place while other hosts still refuse. Each test names the mutant it kills; the PR records which died.
/// preparation seam of the qwen4exp hosts, and the proof that the real hosts still refuse. Each test names the mutant it kills; the PR records which died.
/// </summary>
public sealed class TurboQuantQwen4ExpBaseTests : IDisposable
{
    private static readonly KvCacheConfig Tq4 = new(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: 4);

    private static ModelConfig Q4eConfig(int headDim = 64) => new()
    {
        Architecture = Architecture.Qwen4Exp, VocabSize = 1000, HiddenSize = 1024, IntermediateSize = 2048,
        NumLayers = 8, NumAttentionHeads = 16, NumKvHeads = 2, HeadDim = headDim, MaxSequenceLength = 2048,
    };

    private static TurboQuantContext Ctx(ModelConfig? c = null) => new(
        KvCommand.Serve, KvBackendKind.Cpu, Paged: false, c ?? Q4eConfig(), HostSupportsInPlace: true,
        HasDraftModel: false, MtpWillAttach: false);

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-tq-q4e-base-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _disposables = [];
    public void Dispose()
    {
        foreach (var d in _disposables) d.Dispose();
        try { Directory.Delete(_dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    // ---------------------------------------------------------------- paged rule

    /// <summary>
    /// A host that has no paged pool and runs the request in place is not refused for the pool. Mutant "exemption without the capability"
    /// (<c>pagedNotApplicable = HostNeverPaged == true</c>) fails the next test; mutant "exemption never applies" fails this one.
    /// </summary>
    [Fact]
    public void Paged_NeverPagedHostThatRunsInPlace_IsNotRefusedForThePool()
        => Assert.Null(TurboQuantKvSupport.RefusalReason(Tq4, Ctx() with { Paged = true, HostNeverPaged = true }));

    [Theory]
    [InlineData(true, false)]    // never paged but the host does not run it in place: today's refusal, message and all
    [InlineData(true, null)]
    [InlineData(false, true)]    // runs in place but is a paged-capable host
    [InlineData(null, true)]
    public void Paged_StillRefused_UnlessTheHostIsNeverPagedAndRunsInPlace(bool? neverPaged, bool? inPlace)
    {
        string? reason = TurboQuantKvSupport.RefusalReason(Tq4, Ctx() with { Paged = true, HostNeverPaged = neverPaged, HostSupportsInPlace = inPlace });
        Assert.NotNull(reason);
        Assert.Contains("--no-paged", reason);
        Assert.Contains("#1893", reason);
    }

    // ---------------------------------------------------------------- MTP rule

    /// <summary>The host answers for its own head. Mutant "MTP rule ignores the host" (back to <c>if (ctx.MtpWillAttach)</c>) fails the first row.</summary>
    [Fact]
    public void Mtp_HostThatRunsItsHeadInPlace_IsAccepted()
        => Assert.Null(TurboQuantKvSupport.RefusalReason(Tq4, Ctx() with { MtpWillAttach = true, HostMtpSupportsInPlace = true }));

    /// <summary>No answer is a refusal. Mutant "null counts as yes" (<c>HostMtpSupportsInPlace == false</c>) fails the null row.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(null)]
    public void Mtp_HostThatDoesNotAnswerYes_IsRefusedAsBefore(bool? answer)
    {
        string? reason = TurboQuantKvSupport.RefusalReason(Tq4, Ctx() with { MtpWillAttach = true, HostMtpSupportsInPlace = answer });
        Assert.NotNull(reason);
        Assert.Contains("--no-mtp", reason);
        Assert.Contains("#1901", reason);
    }

    // ---------------------------------------------------------------- pre-load

    /// <summary>
    /// F1 flip: before the load a qwen4exp config is no longer asked for <c>--no-paged</c> (its hosts never use the paged pool and run the request in place),
    /// while every other architecture keeps the paged refusal. Mutant "ArchitectureRunsInPlace returns false" fails the first assertion; mutant "returns true for
    /// every architecture" fails the Llama and Qwen3MoeHybrid rows.
    /// </summary>
    [Fact]
    public void PreLoad_Qwen4ExpConfig_NoLongerAsksForNoPaged_OtherArchitecturesStillDo()
    {
        var kv = Tq4;
        Assert.Null(TurboQuantKv.PreLoadRefusal(kv, null, KvCommand.Serve, KvBackendKind.Cpu, paged: true, Q4eConfig(), hasDraftModel: false));
        Assert.Null(TurboQuantKv.PreLoadRefusal(kv, null, KvCommand.Serve, KvBackendKind.Vulkan, paged: true, Q4eConfig(), hasDraftModel: false));
        Assert.Null(TurboQuantKv.PreLoadRefusal(kv, null, KvCommand.Serve, KvBackendKind.Cuda, paged: true, Q4eConfig(), hasDraftModel: false));
        Assert.True(TurboQuantKvSupport.NeverPagedArchitecture(Q4eConfig()));
        Assert.True(TurboQuantKvSupport.ArchitectureRunsInPlace(Q4eConfig()));
        foreach (var arch in new[] { Architecture.Llama, Architecture.Qwen3MoeHybrid })
        {
            var other = Q4eConfig() with { Architecture = arch };
            Assert.False(TurboQuantKvSupport.NeverPagedArchitecture(other));
            Assert.False(TurboQuantKvSupport.ArchitectureRunsInPlace(other));
            string? paged = TurboQuantKv.PreLoadRefusal(kv, null, KvCommand.Serve, KvBackendKind.Cpu, paged: true, other, hasDraftModel: false);
            Assert.NotNull(paged);
            Assert.Contains("--no-paged", paged);
        }
        // Still refused for reasons that have nothing to do with the host: a draft model, a window.
        Assert.Contains("--speculative-model", TurboQuantKv.PreLoadRefusal(kv, null, KvCommand.Serve, KvBackendKind.Cpu, false, Q4eConfig(), hasDraftModel: true));
        Assert.NotNull(TurboQuantKv.PreLoadRefusal(kv with { MixedPrecisionWindowSize = 16 }, null, KvCommand.Serve, KvBackendKind.Cpu, false, Q4eConfig(), false));
    }

    /// <summary>The refusals that name another host stay: a hybrid that does not run in place is refused for the host (#1900) and for its head (#1901), and the host message no longer lists Qwen4-Exp.</summary>
    [Fact]
    public void OtherHybridHosts_StillRefuseTheHostAndTheirMtpHead()
    {
        var hybrid = new PreparableModel(Q4eConfig() with { Architecture = Architecture.Qwen3MoeHybrid }, prepares: false, inPlace: false, mtp: false);
        string? host = TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Run, paged: false, hybrid.Config, hybrid, false, mtpWillAttach: false);
        Assert.Contains("#1900", host);
        Assert.DoesNotContain("Qwen4Exp and", host);
        Assert.Contains("#1901", TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Run, false, hybrid.Config, hybrid, false, mtpWillAttach: true));
    }

    // ---------------------------------------------------------------- the preparation seam

    private sealed class PreparableModel(ModelConfig config, bool prepares, bool inPlace, bool mtp = false, bool edge0 = false, bool locked = false) : IModel, IInPlaceTurboQuantPreparable
    {
        public bool IsEdge0Host => edge0;
        public int Prepared;
        public ModelConfig Config { get; } = config;
        public long ComputeMemoryBytes => 0;
        public bool SupportsInPlaceTurboQuant(KvCacheConfig kv) => inPlace && Prepared > 0;
        public bool SupportsInPlaceTurboQuantMtp(KvCacheConfig kv) => mtp;
        public bool NeverUsesPagedKv => true;
        public bool TryPrepareInPlaceTurboQuantKv(KvCacheConfig kv)
        {
            Prepared++;
            if (locked) throw new InvalidOperationException("the KV format is already live");
            return prepares;
        }
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache) => throw new NotSupportedException();
        public void Dispose() { }
    }

    /// <summary>
    /// The shared entry point prepares a preparable host per request, and only for a TurboQuant request on an eligible geometry; the host's own
    /// capability then decides. Mutant "PrepareHost skips the qwen4exp hosts" fails the count; mutant "prepare for any request" fails the F16 row.
    /// </summary>
    [Fact]
    public void PostLoadRefusal_PreparesAPreparableHost_OncePerTurboQuantRequest()
    {
        var m = new PreparableModel(Q4eConfig(), prepares: true, inPlace: true);
        Assert.Null(TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Serve, paged: true, m.Config, m, hasDraftModel: false, mtpWillAttach: false));
        Assert.Equal(1, m.Prepared);   // and the paged rule did not fire: the host is never paged and now runs in place

        var f16 = new PreparableModel(Q4eConfig(), true, true);
        Assert.Null(TurboQuantKv.PostLoadRefusal(new KvCacheConfig(KvCacheDType.Q8_0, KvCacheDType.Q8_0), null, KvCommand.Serve, true, f16.Config, f16, false, false));
        Assert.Equal(0, f16.Prepared);

        var bad = new PreparableModel(Q4eConfig(headDim: 80), true, true);   // ineligible geometry: refused for the head dim, nothing prepared
        Assert.Contains("head dim 80", TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Serve, false, bad.Config, bad, false, false));
        Assert.Equal(0, bad.Prepared);
    }

    /// <summary>
    /// A second, different request on an instance whose KV already exists is a refusal message, never an <see cref="InvalidOperationException"/> out of the shared pass.
    /// Mutant: drop the catch in <c>PrepareHost</c> (the call throws) or ignore the message (the result is null).
    /// </summary>
    [Fact]
    public void PostLoadRefusal_SecondRequestOnAUsedInstance_IsARefusalNotAnException()
    {
        var m = new PreparableModel(Q4eConfig(), prepares: true, inPlace: true, locked: true);
        string? r = TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Serve, true, m.Config, m, false, false);
        Assert.NotNull(r);
        Assert.Contains("conflicts with the format this model instance already runs", r);
        Assert.Contains("already live", r);
        Assert.Equal(1, m.Prepared);
        Assert.Throws<NotSupportedException>(() => TurboQuantKv.CreateFactory(m, Tq4));   // and the factory path reports it the same way
    }

    /// <summary>
    /// Edge0 shares <c>Architecture.Qwen4Exp</c> but is not validated: refused on every backend with one message, before the load (skeleton check) and after it
    /// (host answer), and never warned about. Mutants: <c>ArchitectureRunsInPlace</c> ignoring the flag (the pre-load row returns the generic text or null), the host
    /// rule ignoring <c>IsEdge0Host</c> (Prepared becomes 1 / refusal null), the warning ignoring it.
    /// </summary>
    [Fact]
    public void Edge0_IsRefusedOnEveryBackend_BeforeAndAfterTheLoad_WithItsOwnMessage()
    {
        const string text = "TurboQuant KV is not yet validated for Edge0";
        foreach (var backend in new[] { KvBackendKind.Cpu, KvBackendKind.Vulkan, KvBackendKind.Cuda })
        {
            Assert.Contains(text, TurboQuantKv.PreLoadRefusal(Tq4, null, KvCommand.Serve, backend, paged: true, Q4eConfig(), hasDraftModel: false, isEdge0: true));
            Assert.Null(TurboQuantKv.PreLoadRefusal(Tq4, null, KvCommand.Serve, backend, paged: true, Q4eConfig(), hasDraftModel: false, isEdge0: false));
        }
        Assert.False(TurboQuantKvSupport.ArchitectureRunsInPlace(Q4eConfig(), isEdge0: true));
        Assert.True(TurboQuantKvSupport.ArchitectureRunsInPlace(Q4eConfig()));

        var e0 = new PreparableModel(Q4eConfig(), prepares: true, inPlace: true, edge0: true);
        Assert.Contains(text, TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Run, false, e0.Config, e0, false, false));
        Assert.Equal(0, e0.Prepared);   // nothing prepared on a host that is refused
        Assert.Null(TurboQuantKv.QualityWarning(Tq4, Q4eConfig(), isEdge0: true));
        Assert.NotNull(TurboQuantKv.QualityWarning(Tq4, Q4eConfig(), isEdge0: false));
        // F16 is never touched.
        Assert.Null(TurboQuantKv.PostLoadRefusal(KvCacheConfig.Default, null, KvCommand.Run, false, e0.Config, e0, false, false));
    }

    [Fact]
    public void PostLoadRefusal_HostThatCannotPrepare_IsRefusedByTheHostRule_NotServedElsewhere()
    {
        var m = new PreparableModel(Q4eConfig(), prepares: false, inPlace: false);
        string? reason = TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Serve, paged: false, m.Config, m, false, false);
        Assert.Contains("#1900", reason);
        Assert.Throws<NotSupportedException>(() => TurboQuantKv.CreateFactory(m, Tq4));   // no other cache is built
    }

    [Fact]
    public void PostLoadRefusal_AsksTheHostAboutItsMtpHead()
    {
        var yes = new PreparableModel(Q4eConfig(), true, true, mtp: true);
        Assert.Null(TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Run, false, yes.Config, yes, false, mtpWillAttach: true));
        var no = new PreparableModel(Q4eConfig(), true, true, mtp: false);
        Assert.Contains("--no-mtp", TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Run, false, no.Config, no, false, mtpWillAttach: true));
    }

    // ---------------------------------------------------------------- the real CPU host (F1: flipped)

    private Qwen4ExpTransformerModel LoadCpuHost(bool withMtp)
    {
        Directory.CreateDirectory(_dir);
        var g = Qwen4ExpRandomGguf.Tiny;
        string path = Path.Combine(_dir, "trunk.gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(g, Q4eQuant.F32));
        var (m, f, _) = ModelLoader.LoadFromGguf(path);
        _disposables.Add(f); _disposables.Add(m);
        var model = (Qwen4ExpTransformerModel)m;
        if (withMtp)
        {
            string head = Path.Combine(_dir, "mtp.gguf");
            File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(g, Q4eQuant.F32));
            model.AttachMtpHead(head);
        }
        return model;
    }

    private static IKvCache BuildThroughFactory(IModel model, KvCacheConfig kv, List<IDisposable> owner)
    {
        IKvCache? seen = null;
        TurboQuantKv.Observer = k => seen = k;
        try { owner.Add(TurboQuantKv.CreateFactory(model, kv)(model.Config, 64)); }
        finally { TurboQuantKv.Observer = null; }
        return seen!;
    }

    /// <summary>
    /// F1: the real CPU qwen4exp host runs a both-side MSE TurboQuant request in place: capability and MTP capability true, no <c>--no-paged</c> needed, the MTP head
    /// accepted, and the shared factory builds a <see cref="TurboQuantInPlaceKvCache"/> (counted). Mixed pairs, QJL, q8_0 and the F16 default stay refused.
    /// Mutants: capability returns false (fails the first line); capability ignores eligibility (fails the QJL / mixed rows); the factory falls through to another
    /// cache (fails the type assertion); the MTP rule ignores the host (fails <c>PostLoadRefusal_AsksTheHostAboutItsMtpHead</c>).
    /// </summary>
    [Fact]
    public void RealCpuHost_RunsTurboQuantInPlace_AndTheFactoryBuildsTheTurboQuantCache()
    {
        var model = LoadCpuHost(withMtp: true);
        IModel im = model;
        Assert.True(im.SupportsInPlaceTurboQuant(Tq4));
        Assert.True(im.SupportsInPlaceTurboQuantMtp(Tq4));
        Assert.True(im.NeverUsesPagedKv);
        Assert.True(model.TryPrepareInPlaceTurboQuantKv(Tq4));
        Assert.False(im.SupportsInPlaceTurboQuant(new KvCacheConfig(KvCacheDType.Q8_0, KvCacheDType.Q8_0)));
        Assert.False(im.SupportsInPlaceTurboQuant(KvCacheConfig.Default));
        Assert.False(im.SupportsInPlaceTurboQuant(Tq4 with { ValueDType = KvCacheDType.Q8_0 }));       // mixed pair stays refused
        Assert.False(im.SupportsInPlaceTurboQuant(Tq4 with { TurboQuantUseQjl = true }));              // QJL stays the plain CPU transformer's

        Assert.Null(TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Run, paged: false, model.Config, model, false, mtpWillAttach: false));
        Assert.Null(TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Serve, paged: true, model.Config, model, false, false));            // no --no-paged
        Assert.Null(TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Run, false, model.Config, model, false, mtpWillAttach: true));     // head accepted
        Assert.Contains("--speculative-model", TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Run, false, model.Config, model, hasDraftModel: true, false));

        long before = TurboQuantKv.InPlaceCachesBuilt;
        Assert.IsType<TurboQuantInPlaceKvCache>(BuildThroughFactory(model, Tq4, _disposables));
        Assert.True(TurboQuantKv.InPlaceCachesBuilt > before);
    }

    /// <summary>
    /// Reachability (#2299 F1): the option paths of the CLI (flag parse, then the shared post-load pass and factory run/chat/bench use) and of <c>serve</c>
    /// (<c>ServerOptions</c> with the paged default, then <c>ServerStartup</c> pre/post-load) lead, on the real qwen4exp host, to a TurboQuant cache. Mutant: revert
    /// any capability, <c>ArchitectureRunsInPlace</c> or the host-answered MTP rule and a refusal string (or a throw) comes back here instead.
    /// </summary>
    [Fact]
    public void OptionPaths_CliAndServe_ReachTheTurboQuantCache_OnTheQwen4ExpHost()
    {
        var model = LoadCpuHost(withMtp: true);

        foreach (var cmd in new[] { KvCommand.Run, KvCommand.Chat, KvCommand.Bench })
        {
            var kv = TurboQuantKv.Parse("tq4", "tq4", 0, out string? mismatch);
            Assert.Null(mismatch);
            Assert.Null(TurboQuantKv.PostLoadRefusal(kv, mismatch, cmd, paged: false, model.Config, model, false, mtpWillAttach: true));
            var cache = Assert.IsType<TurboQuantInPlaceKvCache>(BuildThroughFactory(model, kv, _disposables));
            Assert.Equal(4, cache.Layout.MseBits);
        }

        // The real flag front door of run / chat / bench: TryBuild, then the pre-load TurboQuantRefusal, then BuildKvConfig, then the shared post-load pass and factory.
        Assert.True(DotLLM.Cli.Helpers.KvStorageCli.TryBuild("tq4", "tq4", null, null, 0, out var request, out string? flagError), flagError);
        Assert.Null(DotLLM.Cli.Helpers.KvStorageCli.TurboQuantRefusal(KvCommand.Run, "tq4", "tq4", 0, false, "cpu"));
        Assert.Null(DotLLM.Cli.Helpers.KvStorageCli.TurboQuantRefusal(KvCommand.Run, "tq4", "tq4", 0, false, "vulkan"));
        var cliKv = DotLLM.Cli.Helpers.KvStorageCli.BuildKvConfig(request, 0, out _);
        Assert.True(cliKv.IsTurboQuantAny);
        Assert.Null(TurboQuantKv.PostLoadRefusal(cliKv, null, KvCommand.Run, false, model.Config, model, false, false));
        Assert.Equal(4, Assert.IsType<TurboQuantInPlaceKvCache>(BuildThroughFactory(model, cliKv, _disposables)).Layout.MseBits);

        var options = new ServerOptions { Model = "x.gguf", Device = "cpu", CacheTypeK = "tq8", CacheTypeV = "tq8", UsePaged = true };
        Assert.Null(ServerStartup.PreLoadTurboQuantRefusal(options, model.Config));
        Assert.Null(ServerStartup.PostLoadTurboQuantRefusal(options, model.Config, model));
        var served = Assert.IsType<TurboQuantInPlaceKvCache>(BuildThroughFactory(model, ServerStartup.BuildKvConfig(options, out _), _disposables));
        Assert.Equal(8, served.Layout.MseBits);
    }

    // ---------------------------------------------------------------- load plan (F1 fold-in): the plan is sized with TurboQuant bytes

    /// <summary>
    /// The CLI / serve load path sizes the qwen4exp plan with the request: the shared loader derives the Vulkan plan bits and attaches the KV request to the CUDA planner
    /// options, and the planner then charges codes + norms (<c>2 x layers x kvHeads x (4 x CodeUintsPerVec + NormBytes)</c> per token), not F16. Mutants: the helper returns the
    /// options unchanged (KvRequest stays null, so the planned bytes are the F16 figure: fails the equality); the bits helper ignores the architecture / eligibility (fails the
    /// Llama and QJL rows); the CUDA planner ignoring the request is pinned by <c>CudaQwen4ExpTqTests</c>.
    /// </summary>
    [Fact]
    public void LoadPlan_Qwen4ExpTurboQuantRequest_IsPlannedWithCodesAndNorms_NotF16()
    {
        var cfg = Q4eConfig(headDim: 256);
        const int layers = 10, tokens = 4096;
        Assert.Equal(4, DeviceModelLoader.Qwen4ExpTqPlanBits(cfg, Tq4));
        Assert.Equal(8, DeviceModelLoader.Qwen4ExpTqPlanBits(cfg, Tq4 with { TurboQuantBits = 8 }));
        Assert.Null(DeviceModelLoader.Qwen4ExpTqPlanBits(cfg, null));
        Assert.Null(DeviceModelLoader.Qwen4ExpTqPlanBits(cfg, new KvCacheConfig(KvCacheDType.Q8_0, KvCacheDType.Q8_0)));
        Assert.Null(DeviceModelLoader.Qwen4ExpTqPlanBits(cfg, Tq4 with { TurboQuantUseQjl = true }));
        Assert.Null(DeviceModelLoader.Qwen4ExpTqPlanBits(cfg with { Architecture = Architecture.Llama }, Tq4));

        var opts = DeviceModelLoader.WithQwen4ExpTqPlan(null, cfg, Tq4);
        Assert.NotNull(opts);
        Assert.Equal(Tq4, opts!.KvRequest);
        long planned = DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel.PlannedKvBytes(cfg, layers, tokens, opts.KvRequest, q8: false);
        long f16 = DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel.PlannedKvBytes(cfg, layers, tokens, null, q8: false);
        long expected = tokens * new TurboQuantLayout(cfg.HeadDim, cfg.NumKvHeads, 4, TurboQuantLayout.DefaultNorm).KvBytesPerPosition(layers);
        Assert.Equal(expected, planned);
        Assert.True(planned * 3 < f16, $"tq4 plan {planned} B should be under a third of the F16 plan {f16} B");
        // 35B-A3B geometry (10 QSA layers, 2 KV heads, hd256): 5,200 B/token at tq4 against 20,480 at F16.
        Assert.Equal(5200, new TurboQuantLayout(256, 2, 4, TurboQuantLayout.DefaultNorm).KvBytesPerPosition(10));
        Assert.Equal(20480, 10L * 2 * 2 * 256 * 2);

        // Anything else is left exactly as given.
        var own = new DotLLM.Core.Moe.MoeOffloadOptions { ContextTokens = 123 };
        Assert.Same(own, DeviceModelLoader.WithQwen4ExpTqPlan(own, cfg, null));
        Assert.Same(own, DeviceModelLoader.WithQwen4ExpTqPlan(own, cfg with { Architecture = Architecture.Llama }, Tq4));
        Assert.Equal(123, DeviceModelLoader.WithQwen4ExpTqPlan(own, cfg, Tq4)!.ContextTokens);   // the caller's other settings survive
    }

    /// <summary>D7: tq4 carries a lower-precision warning on this host; tq8 and other hosts carry none; the wording claims no measured result.</summary>
    [Fact]
    public void QualityWarning_Tq4OnQwen4Exp_IsLoudAndNeutral()
    {
        string? w = TurboQuantKv.QualityWarning(Tq4, Q4eConfig());
        Assert.NotNull(w);
        Assert.Contains("lower-precision", w);
        Assert.Contains("passes the KL gate", w);
        Assert.DoesNotContain("not been gated", w);
        Assert.Null(TurboQuantKv.QualityWarning(Tq4 with { TurboQuantBits = 8 }, Q4eConfig()));
        Assert.Null(TurboQuantKv.QualityWarning(Tq4, Q4eConfig() with { Architecture = Architecture.Llama }));
        Assert.Null(TurboQuantKv.QualityWarning(KvCacheConfig.Default, Q4eConfig()));
    }
}
