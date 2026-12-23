using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Threading;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Samplers;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Architectures.DFlash;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// DFlash2 drafting for Muse Glimmer 1.5 on the CPU host (#2404 phase 3). A synthetic Glimmer trunk (gated attention, sandwich norms, NoPE/SWA layers) and a
/// synthetic DFlash2 drafter of the same hidden size, vocabulary and a 16-ish block; the speculative decoder's output must equal plain greedy decode of the
/// same host (the verify is the target's own forward), the drafter really drafts (some drafts accepted, some rejected, so both the accept and the rollback
/// paths run), the taps feed the right layers (a shifted tap changes the drafts), and a zeroed-fc drafter is just a bad drafter: identical text.
/// </summary>
public sealed class MuseGlimmerDFlashTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-muse-dflash-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;

    public MuseGlimmerDFlashTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }
    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ } }

    internal static MuseGlimmerDFlashKit.Host Open(string trunk)
    {
        var (model, gguf, config) = ModelLoader.LoadFromGguf(trunk, ThreadingConfig.SingleThreaded);
        return new MuseGlimmerDFlashKit.Host(model, config, new SimpleKvCache(KvGeometry.FromConfig(config), 160), gguf);
    }

    private static DFlashDrafterTests.Dims MuseDims(int[]? targets = null, float fcScale = 0.15f) => MuseGlimmerDFlashKit.MuseDims(targets, fcScale);
    private string WriteTrunk() => MuseGlimmerDFlashKit.WriteTrunk(_dir);
    private string WriteDrafter(uint seed, DFlashDrafterTests.Dims dims) => MuseGlimmerDFlashKit.WriteDrafter(_dir, seed, dims);
    private static readonly int[] Prompt = MuseGlimmerDFlashKit.Prompt;

    [Fact]
    public void SharedGates_Cpu() => MuseGlimmerDFlashKit.AssertGates(Open, _dir, _out);

    [Fact]
    public void PauseAndResume_Cpu() => MuseGlimmerDFlashKit.AssertPauseResume(Open, _dir, _out);

    [Fact]
    public void DraftWidth_HostDefaultThenCallersExplicitK()
    {
        // The Vulkan host defaults to 8 drafts (#2430); a caller's explicit K must still win in both directions, and the environment variable beats both.
        using var host = Open(WriteTrunk());
        ((IDFlashDraftAttachable)host.Model).AttachDFlashDrafter(WriteDrafter(0xBEEF, MuseDims()));
        using var mtp = (DFlashMtpState)host.Model.CreateMtpState()!;
        var d = mtp.Drafter;
        Assert.Equal(MuseGlimmerDFlashKit.Block - 1, d.DraftTokensPerRound);
        d.DefaultDrafts = 2;
        Assert.Equal(2, d.DraftTokensPerRound);
        d.RequestedDrafts = MuseGlimmerDFlashKit.Block - 1;   // wider than the default: the explicit K wins
        Assert.Equal(MuseGlimmerDFlashKit.Block - 1, d.DraftTokensPerRound);
        d.RequestedDrafts = 1;                                  // narrower: wins too
        Assert.Equal(1, d.DraftTokensPerRound);
        d.RequestedDrafts = 99;                                 // capped at the block
        Assert.Equal(MuseGlimmerDFlashKit.Block - 1, d.DraftTokensPerRound);
    }

    [Fact]
    public void OpenRoundsInject_Cpu() => MuseGlimmerDFlashKit.AssertOpenRoundsInject(Open, _dir, _out);

    [Fact]
    public void Drafter_AttachesOnlyToMuse_AndOpensAgainstMuseDimensions()
    {
        using var opened = Open(WriteTrunk());
        var attachable = (IDFlashDraftAttachable)opened.Model;
        Assert.False(attachable.HasDFlashDrafter);
        attachable.AttachDFlashDrafter(WriteDrafter(0xBEEF, MuseDims()));
        Assert.True(attachable.HasDFlashDrafter);
        // A block drafter is tried first by the engine's gate: the size prior (scratch bytes of a mapped 15 GiB file) would start the first request on plain decode.
        Assert.Equal(long.MaxValue, opened.Model.MtpGatePriorBytes);
        Assert.Throws<InvalidOperationException>(() => attachable.AttachDFlashDrafter(WriteDrafter(0xBEEF, MuseDims())));
    }

    /// <summary>
    /// The rows the drafter conditions on are the target's own layer inputs: an independently registered tap (PostEmbedding for input 0, PostLayer L for input
    /// L + 1) delivers the same F32 rows, which the state holds rounded to F16, in the slot of each target layer. Fails if the layer is off by one.
    /// </summary>
    [Fact]
    public void CapturedTapRows_AreTheTargetsLayerInputs()
    {
        string trunk = WriteTrunk();
        var dims = MuseDims([0, 2, 4]);   // the embedding output, the input of layer 2, and the last layer's output
        using var host = Open(trunk);
        var (model, config, kv) = (host.Model, host.Config, host.Kv);
        {
            ((IDFlashDraftAttachable)model).AttachDFlashDrafter(WriteDrafter(0xBEEF, dims));
            int h = config.HiddenSize, n = Prompt.Length;
            var expected = new float[3][];
            for (int i = 0; i < 3; i++) expected[i] = new float[n * h];
            using (((DotLLM.Core.Diagnostics.IHiddenStateTapHost)model).RegisterTap(
                new DotLLM.Core.Diagnostics.HiddenStateTapSubscription([1, 3], [DotLLM.Core.Diagnostics.HookPoint.PostEmbedding, DotLLM.Core.Diagnostics.HookPoint.PostLayer],
                    DotLLM.Core.Diagnostics.TapRows.All),
                s =>
                {
                    int slot = s.Point == DotLLM.Core.Diagnostics.HookPoint.PostEmbedding ? 0 : s.LayerIndex == 1 ? 1 : 2;
                    s.Data.Span.CopyTo(expected[slot].AsSpan(s.RowIndex * h, h));
                }))
            using (var mtp = (DFlashMtpState)model.CreateMtpState()!)
            {
                using (model.Forward(Prompt, Enumerable.Range(0, n).ToArray(), -1, kv, adapter: null, mtp)) { }
                for (int row = 0; row < n; row++)
                {
                    var got = mtp.TapRowForTest(row);
                    for (int slot = 0; slot < 3; slot++)
                        for (int j = 0; j < h; j++)
                            Assert.Equal((Half)expected[slot][row * h + j], got[slot * h + j]);
                }
            }
        }
    }
}
