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

/// <summary>
/// #2299 step 1 (shared base, still refusing): the host-answered MTP rule, the paged-rule exemption for a host that has no paged pool, the per-instance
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
    /// Before the load a qwen4exp config still gets the paged refusal: the architecture's hosts do not run TurboQuant yet
    /// (<see cref="TurboQuantKvSupport.ArchitectureRunsInPlace"/> is false until the flip step). Mutant: that returns true.
    /// </summary>
    [Fact]
    public void PreLoad_Qwen4ExpConfig_StillAsksForNoPaged_UntilTheFlip()
    {
        var kv = Tq4;
        string? paged = TurboQuantKv.PreLoadRefusal(kv, null, KvCommand.Serve, KvBackendKind.Cpu, paged: true, Q4eConfig(), hasDraftModel: false);
        Assert.NotNull(paged);
        Assert.Contains("--no-paged", paged);
        Assert.Null(TurboQuantKv.PreLoadRefusal(kv, null, KvCommand.Serve, KvBackendKind.Cpu, paged: false, Q4eConfig(), hasDraftModel: false));
        Assert.True(TurboQuantKvSupport.NeverPagedArchitecture(Q4eConfig()));
        Assert.False(TurboQuantKvSupport.NeverPagedArchitecture(Q4eConfig() with { Architecture = Architecture.Llama }));
        Assert.False(TurboQuantKvSupport.ArchitectureRunsInPlace(Q4eConfig()));
    }

    // ---------------------------------------------------------------- the preparation seam

    private sealed class PreparableModel(ModelConfig config, bool prepares, bool inPlace, bool mtp = false) : IModel, IInPlaceTurboQuantPreparable
    {
        public int Prepared;
        public ModelConfig Config { get; } = config;
        public long ComputeMemoryBytes => 0;
        public bool SupportsInPlaceTurboQuant(KvCacheConfig kv) => inPlace && Prepared > 0;
        public bool SupportsInPlaceTurboQuantMtp(KvCacheConfig kv) => mtp;
        public bool NeverUsesPagedKv => true;
        public bool TryPrepareInPlaceTurboQuantKv(KvCacheConfig kv) { Prepared++; return prepares; }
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

    // ---------------------------------------------------------------- the real CPU host still refuses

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

    /// <summary>
    /// Step 1 changes no behaviour: the real CPU qwen4exp host is refused for the host (#1900), asks for --no-paged when paged, and refuses its MTP head
    /// (#1901); its capability is false, the factory throws and nothing falls back to another cache. Mutant "capability true with the twin missing" fails this.
    /// </summary>
    [Fact]
    public void RealCpuHost_StillRefusesEveryTurboQuantRequest()
    {
        var model = LoadCpuHost(withMtp: true);
        IModel im = model;
        Assert.False(im.SupportsInPlaceTurboQuant(Tq4));
        Assert.False(im.SupportsInPlaceTurboQuantMtp(Tq4));
        Assert.True(im.NeverUsesPagedKv);
        Assert.False(model.TryPrepareInPlaceTurboQuantKv(Tq4));

        string? plain = TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Run, paged: false, model.Config, model, false, mtpWillAttach: false);
        Assert.Contains("#1900", plain);
        string? paged = TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Serve, paged: true, model.Config, model, false, false);
        Assert.Contains("--no-paged", paged);
        string? mtp = TurboQuantKv.PostLoadRefusal(Tq4, null, KvCommand.Run, false, model.Config, model, false, mtpWillAttach: true);
        Assert.Contains("--no-mtp", mtp);
        Assert.Throws<NotSupportedException>(() => TurboQuantKv.CreateFactory(model, Tq4));
    }
}
