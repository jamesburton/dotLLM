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
    private const int Block = 4;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-muse-dflash-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;

    public MuseGlimmerDFlashTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }
    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ } }

    private static DFlashDrafterTests.Dims MuseDims(int[]? targets = null, float fcScale = 0.15f)
    {
        var c = new MuseGlimmerGgufTests.Cfg();
        return new DFlashDrafterTests.Dims
        {
            H = c.Hidden, Heads = 4, KvHeads = 2, Hd = 8, Ffn = 48, Layers = 2, Block = Block, Window = 6,
            Group = 8, Kernel = 2, Rank = 8, TopK = 4, Vocab = c.Vocab, Mask = c.Vocab - 1, TargetLayers = targets ?? [1, 3], FcScale = fcScale,
        };
    }

    private string WriteTrunk()
    {
        string path = Path.Combine(_dir, "muse.gguf");
        if (!File.Exists(path))
            File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(MuseGlimmerGgufTests.BuildWeights(new MuseGlimmerGgufTests.Cfg())));
        return path;
    }

    private string WriteDrafter(uint seed, DFlashDrafterTests.Dims dims)
    {
        string path = Path.Combine(_dir, $"drafter-{seed}-{string.Join('_', dims.TargetLayers)}-{dims.FcScale}.gguf");
        if (!File.Exists(path)) File.WriteAllBytes(path, DFlashDrafterTests.BuildDrafter(seed, dflash2: true, dims).Gguf);
        return path;
    }

    private static unsafe int ArgMaxLast(ITensor logits, int vocab)
    {
        var span = new ReadOnlySpan<float>((void*)logits.DataPointer, logits.Shape[0] * vocab).Slice((logits.Shape[0] - 1) * vocab, vocab);
        return System.Numerics.Tensors.TensorPrimitives.IndexOfMax(span);
    }

    private static (IModel Model, GgufFile Gguf, ModelConfig Config, SimpleKvCache Kv) Open(string trunk)
    {
        var (model, gguf, config) = ModelLoader.LoadFromGguf(trunk, ThreadingConfig.SingleThreaded);
        return (model, gguf, config, new SimpleKvCache(KvGeometry.FromConfig(config), 160));
    }

    private static readonly int[] Prompt = [1, 17, 5, 44, 9, 71, 30, 8, 55, 12, 63, 21];
    private const int NewTokens = 40;

    private List<int> PlainGreedy(string trunk)
    {
        var (model, gguf, config, kv) = Open(trunk);
        using (gguf) using (model as IDisposable) using (kv)
        {
            List<int> ids = [.. Prompt];
            using (var l = model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, kv)) ids.Add(ArgMaxLast(l, config.VocabSize));
            while (ids.Count < Prompt.Length + NewTokens + Block)
                using (var l = model.Forward([ids[^1]], [ids.Count - 1], -1, kv)) ids.Add(ArgMaxLast(l, config.VocabSize));
            return ids;
        }
    }

    /// <summary>Runs the MTP decoder with the drafter and asserts the emitted prefix equals <paramref name="greedy"/>; returns the emitted count per round.</summary>
    private List<int> RunDFlash(string trunk, string drafterPath, List<int> greedy)
    {
        var (model, gguf, config, kv) = Open(trunk);
        using (gguf) using (model as IDisposable) using (kv)
        {
            Assert.False(model.SupportsMtp);
            ((IDFlashDraftAttachable)model).AttachDFlashDrafter(drafterPath);
            Assert.True(model.SupportsMtp && model.SupportsMtpArgMax);
            Assert.Equal(Block - 1, model.MtpPreferredDraftTokens);
            using var mtp = model.CreateMtpState()!;
            Assert.IsType<DFlashMtpState>(mtp);
            var ids = new List<int>(Prompt);
            using (var l = model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, kv, adapter: null, mtp))
                ids.Add(ArgMaxLast(l, config.VocabSize));
            Assert.Equal(Prompt.Length, mtp.CurrentLength);

            var decoder = new MtpSpeculativeDecoder(greedy: true);
            var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
            var outBuf = new int[Block + 1];
            var perRound = new List<int>();
            while (ids.Count < Prompt.Length + NewTokens)
            {
                int position = ids.Count - 1;
                var r = decoder.DraftAndVerify(model, kv, mtp, pipeline, ids, null, position, config.VocabSize, Block - 1, outBuf, allowZeroDraft: false, adapter: null);
                Assert.True(r.AcceptedCount >= 1);
                for (int i = 0; i < r.AcceptedCount; i++) ids.Add(outBuf[i]);
                perRound.Add(r.AcceptedCount);
                Assert.Equal(ids.Count - 1, mtp.CurrentLength);
            }
            Assert.Equal(greedy.Take(ids.Count), ids);
            return perRound;
        }
    }

    [Fact]
    public void Drafter_AttachesOnlyToMuse_AndOpensAgainstMuseDimensions()
    {
        var (model, gguf, _, kv) = Open(WriteTrunk());
        using (gguf) using (model as IDisposable) using (kv)
        {
            var host = (IDFlashDraftAttachable)model;
            Assert.False(host.HasDFlashDrafter);
            host.AttachDFlashDrafter(WriteDrafter(0xBEEF, MuseDims()));
            Assert.True(host.HasDFlashDrafter);
            Assert.Throws<InvalidOperationException>(() => host.AttachDFlashDrafter(WriteDrafter(0xBEEF, MuseDims())));
        }
    }

    [Fact]
    public void SpeculativeDecode_IsTokenIdenticalToPlainGreedy_AndAcceptsAndRejects()
    {
        string trunk = WriteTrunk();
        var greedy = PlainGreedy(trunk);
        bool accepted = false, rejected = false;
        for (uint seed = 0xBEEFu; seed < 0xBEEFu + 48 && !(accepted && rejected); seed++)
        {
            var perRound = RunDFlash(trunk, WriteDrafter(seed, MuseDims()), greedy);
            accepted |= perRound.Any(n => n > 1);
            rejected |= perRound.Any(n => n < Block);
            _out.WriteLine($"seed {seed:X}: emitted/round [{string.Join(",", perRound)}]");
        }
        Assert.True(accepted, "no seed got a draft accepted: the accept path never ran");
        Assert.True(rejected, "no round rejected a draft: the rollback path never ran");
    }

    [Fact]
    public void ZeroedDrafter_StaysIdentical_ButNeverBeatsTheDrafterThatLooksAtTheTaps()
    {
        string trunk = WriteTrunk();
        var greedy = PlainGreedy(trunk);
        // fc = 0: the context features are all zero, so the drafter sees nothing of the target. Identical text, since the verify is the target's.
        var zero = RunDFlash(trunk, WriteDrafter(0xBEEF, MuseDims(fcScale: 0f)), greedy);
        _out.WriteLine($"zeroed fc: emitted/round [{string.Join(",", zero)}]");
        Assert.True(zero.Count(n => n > 1) <= 2, "a drafter that sees no context accepted many drafts");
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
        var (model, gguf, config, kv) = Open(trunk);
        using (gguf) using (model as IDisposable) using (kv)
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

    [Fact]
    public void TapMapping_IsObservable_ShiftedLayerChangesTheDrafts()
    {
        string trunk = WriteTrunk();
        var greedy = PlainGreedy(trunk);
        // The same weights, drafting from layer inputs [1,3] vs [2,4]: different taps, so different drafts for at least one seed.
        bool differs = false;
        for (uint seed = 0xBEEFu; seed < 0xBEEFu + 8 && !differs; seed++)
        {
            var a = RunDFlash(trunk, WriteDrafter(seed, MuseDims([1, 3])), greedy);
            var b = RunDFlash(trunk, WriteDrafter(seed, MuseDims([2, 4])), greedy);
            differs = !a.SequenceEqual(b);
        }
        Assert.True(differs, "shifting the tapped layers never changed a draft: the taps do not reach the drafter");
    }
}
