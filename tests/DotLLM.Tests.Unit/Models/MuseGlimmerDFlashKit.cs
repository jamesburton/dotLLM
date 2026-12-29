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

    // ── Pausing and resuming drafting inside a request (#2430) ────────────────────────────────────────────────────────

    private static int[] DraftChain(Opener open, Host host, int[] ids, int position, string drafterPath, DFlashMtpState? borrowed)
    {
        var model = host.Model;
        int k = model.MtpPreferredDraftTokens;
        var chain = new int[k];
        int token = ids[position];
        for (int i = 0; i < k; i++) { token = model.ForwardMtpArgMax(borrowed!, token, position + i); chain[i] = token; }
        borrowed!.Rollback(position);
        return chain;
    }

    /// <summary>
    /// Runs open rounds, then a paused stretch (zero-draft rounds, or plain forwards that skip the drafter when <paramref name="injectWhileClosed"/> is false), and
    /// returns the first draft chain after it with the ids decoded so far. Open rounds and zero-draft rounds are exactly what the generator's round controller issues.
    /// </summary>
    private static (List<int> Ids, int[] Drafts, int Position) RunPaused(Opener open, string trunk, string drafterPath, List<int> greedy, bool injectWhileClosed)
    {
        using var host = open(trunk);
        var (model, config, kv) = (host.Model, host.Config, host.Kv);
        ((IDFlashDraftAttachable)model).AttachDFlashDrafter(drafterPath);
        model.TrySetAllRowLogitsLimit(Block);
        using var mtp = (DFlashMtpState)model.CreateMtpState()!;
        var ids = new List<int>(Prompt);
        using (var l = model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, kv, adapter: null, mtp)) ids.Add(ArgMaxLast(l, config.VocabSize));
        var decoder = new MtpSpeculativeDecoder(greedy: true);
        var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
        var outBuf = new int[Block + 1];
        int Round(int k)
        {
            var r = decoder.DraftAndVerify(model, kv, mtp, pipeline, ids, null, ids.Count - 1, config.VocabSize, k, outBuf, allowZeroDraft: true, adapter: null);
            for (int i = 0; i < r.AcceptedCount; i++) ids.Add(outBuf[i]);
            return r.AcceptedCount;
        }
        while (ids.Count < Prompt.Length + 8) Round(Block - 1);            // open
        while (ids.Count < Prompt.Length + 8 + 14)                          // paused
        {
            if (injectWhileClosed) Assert.Equal(1, Round(0));
            else
            {
                int pos = ids.Count - 1;
                using var l = model.Forward([ids[^1]], [pos], -1, kv);
                ids.Add(ArgMaxLast(l, config.VocabSize));
            }
        }
        int position = ids.Count - 1;
        Assert.Equal(greedy.Take(ids.Count), ids);
        var drafts = DraftChain(open, host, [.. ids], position, drafterPath, mtp);
        if (injectWhileClosed)
        {
            // Resumed: two open rounds, still token-identical to plain greedy.
            Round(Block - 1); Round(Block - 1);
            Assert.Equal(greedy.Take(ids.Count), ids);
        }
        return (ids, drafts, position);
    }

    /// <summary>The draft chain a drafter that was handed every row of the text up to <paramref name="position"/> in one prefill proposes there.</summary>
    private static int[] FullyInjectedDrafts(Opener open, string trunk, string drafterPath, List<int> ids, int position)
    {
        using var host = open(trunk);
        var (model, kv) = (host.Model, host.Kv);
        ((IDFlashDraftAttachable)model).AttachDFlashDrafter(drafterPath);
        model.TrySetAllRowLogitsLimit(Block);
        using var mtp = (DFlashMtpState)model.CreateMtpState()!;
        using (model.Forward(ids.Take(position).ToArray(), Enumerable.Range(0, position).ToArray(), -1, kv, adapter: null, mtp)) { }
        return DraftChain(open, host, [.. ids], position, drafterPath, mtp);
    }

    /// <summary>
    /// Pause and resume gates (every host): the text stays plain-greedy through open, paused and open rounds, and after a paused stretch the drafter proposes what a drafter
    /// that was fed every row would (no stale context). The control arm (paused stretch that skips the drafter) must differ or be refused for some seed, or the check could not fail.
    /// </summary>
    internal static void AssertPauseResume(Opener open, string dir, ITestOutputHelper output)
    {
        string trunk = WriteTrunk(dir);
        var greedy = PlainGreedy(open, trunk);
        bool controlDiffered = false;
        for (uint seed = 0xBEEFu; seed < 0xBEEFu + 6; seed++)
        {
            string drafter = WriteDrafter(dir, seed, MuseDims());
            var (ids, drafts, position) = RunPaused(open, trunk, drafter, greedy, injectWhileClosed: true);
            Assert.Equal(FullyInjectedDrafts(open, trunk, drafter, ids, position), drafts);
            bool differs;
            try
            {
                var (staleIds, stale, stalePos) = RunPaused(open, trunk, drafter, greedy, injectWhileClosed: false);
                differs = !FullyInjectedDrafts(open, trunk, drafter, staleIds, stalePos).SequenceEqual(stale);
            }
            catch (InvalidOperationException e) when (e.Message.Contains("no block", StringComparison.Ordinal) || e.Message.Contains("context", StringComparison.Ordinal))
            {
                differs = true;   // the drafter refuses a context with a hole in it: loud, not silent
            }
            output.WriteLine($"seed {seed:X}: drafts after the pause [{string.Join(",", drafts)}]; skipping injection {(differs ? "is caught (different drafts or refused)" : "does not change them")}");
            controlDiffered |= differs;
        }
        Assert.True(controlDiffered, "a paused stretch that skipped the drafter never changed the drafts: the stale-context check could not fail");
    }

    /// <summary>
    /// Cross-host agreement (#2430): the same synthetic trunk, drafter and token history must give the same first draft token on this host as on the CPU host. Identity with
    /// plain greedy cannot see a drafter that proposes garbage (a rejected draft costs nothing in correctness), only acceptance can; this fails when a GPU host feeds its
    /// drafter the wrong context, head or embedding. Compared at several positions over several seeds; sub-ULP ties may differ, a systematic error cannot hide.
    /// </summary>
    internal static void AssertDraftsMatchCpu(Opener open, Opener cpuOpen, string dir, ITestOutputHelper output)
    {
        string trunk = WriteTrunk(dir);
        int total = 0, agree = 0, first = 0, firstAgree = 0;
        for (uint seed = 0xBEEFu; seed < 0xBEEFu + 6; seed++)
        {
            string drafter = WriteDrafter(dir, seed, MuseDims());
            var greedyHost = PlainGreedy(open, trunk);
            var greedyCpu = PlainGreedy(cpuOpen, trunk);
            if (!greedyHost.Take(Prompt.Length + 24).SequenceEqual(greedyCpu.Take(Prompt.Length + 24))) continue;   // trunk numerics diverged: not this test's subject
            foreach (int extra in new[] { 4, 10, 18 })
            {
                int position = Prompt.Length + extra;
                var onHost = FullyInjectedDrafts(open, trunk, drafter, greedyHost, position);
                var onCpu = FullyInjectedDrafts(cpuOpen, trunk, drafter, greedyCpu, position);
                for (int i = 0; i < onHost.Length; i++) { total++; if (onHost[i] == onCpu[i]) agree++; }
                first++; if (onHost[0] == onCpu[0]) firstAgree++;
            }
        }
        output.WriteLine($"first draft token agrees {firstAgree}/{first}, whole chains {agree}/{total}");
        Assert.True(first >= 6, $"too few comparable positions ({first}): the trunks diverged on most seeds");
        Assert.True(firstAgree >= first * 0.8, $"the first draft token agrees with the CPU host on only {firstAgree}/{first} positions: this host feeds the drafter a different context, embedding or head");
    }

    /// <summary>
    /// Verify rows inject their target features (#2430). Every multi-row forward (a speculative round's verify, 2..BlockSize rows) must hand the drafter the same context a
    /// single prefill would. On Vulkan the all-row head path returned before delivering its deferred taps, so every verify injected nothing and the drafter ran on a stale
    /// context: acceptance collapsed to about one token per round on the real model while greedy text stayed identical. The pause test cannot see that (its comparison comes after
    /// 14 single-row rounds, past the drafter's context window), so this compares right after each open round, over seeds, and needs more than one open round.
    /// </summary>
    internal static void AssertOpenRoundsInject(Opener open, string dir, ITestOutputHelper output)
    {
        string trunk = WriteTrunk(dir);
        var greedy = PlainGreedy(open, trunk);
        int compared = 0, multiRow = 0;
        for (uint seed = 0xBEEFu; seed < 0xBEEFu + 4; seed++)
        {
            string drafterPath = WriteDrafter(dir, seed, MuseDims());
            using var host = open(trunk);
            var (model, config, kv) = (host.Model, host.Config, host.Kv);
            ((IDFlashDraftAttachable)model).AttachDFlashDrafter(drafterPath);
            model.TrySetAllRowLogitsLimit(Block);
            using var mtp = (DFlashMtpState)model.CreateMtpState()!;
            var ids = new List<int>(Prompt);
            using (var l = model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, kv, adapter: null, mtp)) ids.Add(ArgMaxLast(l, config.VocabSize));
            var decoder = new MtpSpeculativeDecoder(greedy: true);
            var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
            var outBuf = new int[Block + 1];
            for (int round = 0; round < 3; round++)
            {
                var r = decoder.DraftAndVerify(model, kv, mtp, pipeline, ids, null, ids.Count - 1, config.VocabSize, Block - 1, outBuf, allowZeroDraft: true, adapter: null);
                for (int i = 0; i < r.AcceptedCount; i++) ids.Add(outBuf[i]);
                Assert.Equal(greedy.Take(ids.Count), ids);
                if (r.DraftedCount > 0) multiRow++;
                int position = ids.Count - 1;
                var drafts = DraftChain(open, host, [.. ids], position, drafterPath, mtp);
                var expected = FullyInjectedDrafts(open, trunk, drafterPath, ids, position);
                output.WriteLine($"seed {seed:X} round {round}: drafted {r.DraftedCount} accepted {r.AcceptedCount}; chain {string.Join(",", drafts)} vs prefill {string.Join(",", expected)}");
                Assert.True(drafts.Take(4).SequenceEqual(expected.Take(4)),
                    $"after a {r.DraftedCount + 1}-row verify the drafter proposes [{string.Join(",", drafts)}] but a drafter fed every row proposes [{string.Join(",", expected)}]: the verify forward did not inject its taps");
                compared++;
            }
        }
        Assert.True(multiRow >= 4, $"only {multiRow} multi-row verifies ran: the check could not fail");
        output.WriteLine($"{compared} comparisons, {multiRow} after a multi-row verify");
    }
}
