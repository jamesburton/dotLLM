using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.Samplers;
using DotLLM.Models.Architectures.DFlash;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models;

/// <summary>Shared fixture and decode loops of the Muse Glimmer DFlash2 gates (#2430): one per host (CPU, CUDA, Vulkan), each supplying its own model opener.</summary>
internal static class MuseGlimmerDFlashKit
{
    internal const int Block = 4;
    internal const int NewTokens = 40;
    internal static readonly int[] Prompt = [1, 17, 5, 44, 9, 71, 30, 8, 55, 12, 63, 21];

    /// <summary>An opened host: the model, whatever must be disposed with it, its config and a KV cache.</summary>
    internal sealed record Host(IModel Model, ModelConfig Config, IKvCache Kv, IDisposable Owner) : IDisposable
    {
        public void Dispose() { Kv.Dispose(); (Model as IDisposable)?.Dispose(); Owner.Dispose(); }
    }

    internal delegate Host Opener(string trunkPath);

    internal static DFlashDrafterTests.Dims MuseDims(int[]? targets = null, float fcScale = 0.15f)
    {
        var c = new MuseGlimmerGgufTests.Cfg();
        return new DFlashDrafterTests.Dims
        {
            H = c.Hidden, Heads = 4, KvHeads = 2, Hd = 8, Ffn = 48, Layers = 2, Block = Block, Window = 6,
            Group = 8, Kernel = 2, Rank = 8, TopK = 4, Vocab = c.Vocab, Mask = c.Vocab - 1, TargetLayers = targets ?? [1, 3], FcScale = fcScale,
        };
    }

    internal static string WriteTrunk(string dir)
    {
        string path = Path.Combine(dir, "muse.gguf");
        if (!File.Exists(path))
            File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(MuseGlimmerGgufTests.BuildWeights(new MuseGlimmerGgufTests.Cfg())));
        return path;
    }

    internal static string WriteDrafter(string dir, uint seed, DFlashDrafterTests.Dims dims)
    {
        string path = Path.Combine(dir, $"drafter-{seed}-{string.Join('_', dims.TargetLayers)}-{dims.FcScale}.gguf");
        if (!File.Exists(path)) File.WriteAllBytes(path, DFlashDrafterTests.BuildDrafter(seed, dflash2: true, dims).Gguf);
        return path;
    }

    internal static unsafe int ArgMaxLast(ITensor logits, int vocab)
    {
        int rows = logits.Shape[0];
        var span = new ReadOnlySpan<float>((void*)logits.DataPointer, rows * vocab).Slice((rows - 1) * vocab, vocab);
        return System.Numerics.Tensors.TensorPrimitives.IndexOfMax(span);
    }

    internal static List<int> PlainGreedy(Opener open, string trunk)
    {
        using var host = open(trunk);
        var (model, config, kv) = (host.Model, host.Config, host.Kv);
        List<int> ids = [.. Prompt];
        using (var l = model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, kv)) ids.Add(ArgMaxLast(l, config.VocabSize));
        while (ids.Count < Prompt.Length + NewTokens + Block)
            using (var l = model.Forward([ids[^1]], [ids.Count - 1], -1, kv)) ids.Add(ArgMaxLast(l, config.VocabSize));
        return ids;
    }

    /// <summary>Runs the MTP decoder with the drafter and asserts the emitted prefix equals <paramref name="greedy"/>; returns the emitted count per round.</summary>
    internal static List<int> RunDFlash(Opener open, string trunk, string drafterPath, List<int> greedy)
    {
        using var host = open(trunk);
        var (model, config, kv) = (host.Model, host.Config, host.Kv);
        Assert.False(model.SupportsMtp);
        ((IDFlashDraftAttachable)model).AttachDFlashDrafter(drafterPath);
        Assert.True(model.SupportsMtp && model.SupportsMtpArgMax);
        Assert.Equal(Block - 1, model.MtpPreferredDraftTokens);
        model.TrySetAllRowLogitsLimit(Block);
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

    /// <summary>The gates every host shares: identity with accepts and rejects, a zeroed-fc drafter keeps identical text, and shifted taps change drafts.</summary>
    internal static void AssertGates(Opener open, string dir, ITestOutputHelper output)
    {
        string trunk = WriteTrunk(dir);
        var greedy = PlainGreedy(open, trunk);
        bool accepted = false, rejected = false;
        for (uint seed = 0xBEEFu; seed < 0xBEEFu + 48 && !(accepted && rejected); seed++)
        {
            var perRound = RunDFlash(open, trunk, WriteDrafter(dir, seed, MuseDims()), greedy);
            accepted |= perRound.Any(n => n > 1);
            rejected |= perRound.Any(n => n < Block);
            output.WriteLine($"seed {seed:X}: emitted/round [{string.Join(",", perRound)}]");
        }
        Assert.True(accepted, "no seed got a draft accepted: the accept path never ran");
        Assert.True(rejected, "no round rejected a draft: the rollback path never ran");

        var zero = RunDFlash(open, trunk, WriteDrafter(dir, 0xBEEF, MuseDims(fcScale: 0f)), greedy);
        Assert.True(zero.Count(n => n > 1) <= 2, "a drafter that sees no context accepted many drafts");

        bool differs = false;
        for (uint seed = 0xBEEFu; seed < 0xBEEFu + 8 && !differs; seed++)
        {
            var a = RunDFlash(open, trunk, WriteDrafter(dir, seed, MuseDims([1, 3])), greedy);
            var b = RunDFlash(open, trunk, WriteDrafter(dir, seed, MuseDims([2, 4])), greedy);
            differs = !a.SequenceEqual(b);
        }
        Assert.True(differs, "shifting the tapped layers never changed a draft: the taps do not reach the drafter");
    }
}
