using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.Samplers;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;
using static DotLLM.Tests.Unit.Engine.RecurrentPrefixMtpHarness;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>The three verify forwards that gained an adapter parameter (#2291 fast).</summary>
public enum FastArm { Snapshots, DeviceGreedy, DeviceGumbel }

/// <summary>A loaded qwen4exp host with an attached MTP head: the model, a KV factory (capacity in positions) and what must outlive it.</summary>
internal sealed class LoadedQ4eMtp(IModel model, Func<int, IKvCache> newKv, params IDisposable?[] owned) : IDisposable
{
    public IModel Model { get; } = model;
    public Func<int, IKvCache> NewKv { get; } = newKv;
    public ModelConfig Config => Model.Config;

    public void Dispose()
    {
        (Model as IDisposable)?.Dispose();
        foreach (var d in owned) d?.Dispose();
    }
}

/// <summary>
/// Backend-neutral checks of qwen4exp MTP self-speculation under a LoRA adapter (#2291 phase 2). The MTP head only proposes; every verify forward runs the
/// adapter-applied trunk, so greedy output with MTP on equals plain decode under the same adapter. One implementation runs on CPU, Vulkan and CUDA; each
/// comparison is within one backend. Every check carries an arm that must FAIL (adapter dropped from the verify), so the comparison is shown able to fail.
/// </summary>
internal static class Qwen4ExpMtpAdapterChecks
{
    public delegate LoadedQ4eMtp Loader(string dir, string tag);

    /// <summary>The adapter every arm uses: all sites of the tiny fixture, strong enough to change greedy decoding.</summary>
    public static LoraAdapter Adapter(ModelConfig config)
        => config.Architecture == Architecture.Qwen3MoeHybrid
            ? SyntheticLoraAdapters.Qwen35MoeFromConfig(config, "q35moe-mtp-style", seed: 7)   // #2291: the same checks run on the qwen35moe hosts
            : SyntheticLoraAdapters.Qwen4Exp(config, "q4e-mtp-style", seed: 7);

    private static InferenceOptions Opts(int max = 32) => new() { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = max };

    private static TextGenerator Gen(LoadedQ4eMtp l, bool mtp)
        => new(l.Model, new TokenIdsTokenizer(l.Config.VocabSize), (_, size) => l.NewKv(size), mtpEnabled: mtp, speculativeCandidates: 3);

    private static unsafe float[] Copy(ITensor t, int count) => new ReadOnlySpan<float>((void*)t.DataPointer, count).ToArray();

    private static int ArgMax(ReadOnlySpan<float> row) => System.Numerics.Tensors.TensorPrimitives.IndexOfMax(row);

    /// <summary>
    /// The MTP-capturing verify forward under an adapter returns the same rows as the adapter forward without the state, advances the MTP state by one
    /// row per token, and differs from the base model (the adapter acts).
    /// </summary>
    public static void CapturingForward_UnderAdapter_MatchesAdapterForward(string dir, Loader load, ITestOutputHelper output)
    {
        using var a = load(dir, "cap-a");
        using var b = load(dir, "cap-b");
        using var c = load(dir, "cap-c");
        using var adapter = Adapter(a.Config);
        Assert.True(a.Model.SupportsMtp, "the fixture's head did not attach");
        int vocab = a.Config.VocabSize;
        int[] tokens = new[] { 11, 5, 33, 7, 2, 9, 4 }.Select(t => t % vocab).ToArray();
        int[] positions = Enumerable.Range(0, tokens.Length).ToArray();

        using var mtp = a.Model.CreateMtpState(64)!;
        using var kvA = a.NewKv(64);
        using var kvB = b.NewKv(64);
        using var kvC = c.NewKv(64);
        float[] withState, without, baseRows;
        int rows;
        using (var t = a.Model.Forward(tokens, positions, -1, kvA, adapter, mtp)) { rows = t.Shape[0]; withState = Copy(t, rows * vocab); }
        using (var t = b.Model.Forward(tokens, positions, -1, kvB, adapter)) { Assert.Equal(rows, t.Shape[0]); without = Copy(t, rows * vocab); }
        using (var t = c.Model.Forward(tokens, positions, -1, kvC)) { Assert.Equal(rows, t.Shape[0]); baseRows = Copy(t, rows * vocab); }

        Assert.Equal(tokens.Length, mtp.CurrentLength);
        double maxDiff = 0, adapterEffect = 0;
        for (int i = 0; i < withState.Length; i++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(withState[i] - without[i]));
            adapterEffect = Math.Max(adapterEffect, Math.Abs(without[i] - baseRows[i]));
        }
        output.WriteLine($"rows={rows} max|with state - without| = {maxDiff:E3}, max|adapter - base| = {adapterEffect:E3}");
        for (int r = 0; r < rows; r++)
            Assert.Equal(ArgMax(without.AsSpan(r * vocab, vocab)), ArgMax(withState.AsSpan(r * vocab, vocab)));
        Assert.True(adapterEffect > 100 * Math.Max(maxDiff, 1e-6), $"the adapter barely acts ({adapterEffect:E3} vs {maxDiff:E3}): the comparison could not fail");
    }

    /// <summary>
    /// The engine gate under an adapter: greedy ids with MTP on equal MTP off (the adapter-applied reference), MTP engaged, the adapter changes the output.
    /// </summary>
    public static async Task GreedyUnderAdapter_MtpOn_EqualsMtpOff(string dir, Loader load, bool streaming, ITestOutputHelper output)
    {
        using var m1 = load(dir, "g1");
        using var m2 = load(dir, "g2");
        using var m3 = load(dir, "g3");
        using var adapter = Adapter(m1.Config);
        Assert.True(m1.Model.SupportsMtpWithAdapter, "this host must claim adapter-carrying MTP verify forwards");
        string prompt = Csv(MtpLongContextHarness.Prompt(24, m1.Config.VocabSize));

        async Task<(int[] Ids, InferenceTimings T)> Run(LoadedQ4eMtp l, bool mtp, ILoraAdapter? a)
        {
            var gen = Gen(l, mtp);
            if (!streaming)
            {
                var r = gen.Generate(prompt, Opts(), adapter: a);
                return (r.GeneratedTokenIds, r.Timings);
            }
            var ids = new List<int>();
            InferenceTimings? last = null;
            await foreach (var t in gen.GenerateStreamingTokensAsync(prompt, Opts(), default, a)) { ids.Add(t.TokenId); last = t.Timings ?? last; }
            return (ids.ToArray(), last!.Value);
        }

        var (plainAdapter, _) = await Run(m1, false, adapter);
        var (mtpAdapter, timings) = await Run(m2, true, adapter);
        var (plainBase, _) = await Run(m3, false, null);
        output.WriteLine($"plain+adapter=[{string.Join(",", plainAdapter)}]\nmtp  +adapter=[{string.Join(",", mtpAdapter)}]\nplain base   =[{string.Join(",", plainBase)}]");
        output.WriteLine($"drafts={timings.SpeculativeDraftTokens} accepted={timings.SpeculativeAcceptedTokens} steps={timings.SpeculativeSteps}");
        Assert.NotEqual(plainBase, plainAdapter);
        Assert.Equal(plainAdapter, mtpAdapter);
        Assert.True(timings.SpeculativeDraftTokens > 0, "MTP must engage under an adapter");
    }

    /// <summary>
    /// A zero-scale adapter with MTP equals the base model with MTP: ids AND draft / accepted / round counts (text alone cannot see a shortcut that also
    /// drops the MTP state, because the verify corrects every draft).
    /// </summary>
    public static void ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp(string dir, Loader load, ITestOutputHelper output)
    {
        using var m1 = load(dir, "z1");
        using var m2 = load(dir, "z2");
        using var inner = Adapter(m1.Config);
        var zero = new ScaledLoraAdapter(inner, 0f);
        string prompt = Csv(MtpLongContextHarness.Prompt(24, m1.Config.VocabSize));

        var baseMtp = Gen(m1, true).Generate(prompt, Opts());
        var zeroMtp = Gen(m2, true).Generate(prompt, Opts(), adapter: zero);
        output.WriteLine($"base mtp drafts={baseMtp.Timings.SpeculativeDraftTokens} accepted={baseMtp.Timings.SpeculativeAcceptedTokens}; " +
            $"zero-scale mtp drafts={zeroMtp.Timings.SpeculativeDraftTokens} accepted={zeroMtp.Timings.SpeculativeAcceptedTokens}");
        Assert.True(baseMtp.Timings.SpeculativeDraftTokens > 0, "MTP must engage on the base request");
        Assert.Equal(baseMtp.GeneratedTokenIds, zeroMtp.GeneratedTokenIds);
        Assert.Equal(baseMtp.Timings.SpeculativeDraftTokens, zeroMtp.Timings.SpeculativeDraftTokens);
        Assert.Equal(baseMtp.Timings.SpeculativeAcceptedTokens, zeroMtp.Timings.SpeculativeAcceptedTokens);
        Assert.Equal(baseMtp.Timings.SpeculativeSteps, zeroMtp.Timings.SpeculativeSteps);
    }

    /// <summary>
    /// Decoder level, across rejection rounds: <c>MtpSpeculativeDecoder.DraftAndVerify(adapter)</c> reproduces plain greedy decode of the adapter-applied model.
    /// The same rounds with the adapter dropped from the verify (the mutant) must diverge, which is what shows the comparison can fail on this backend.
    /// </summary>
    public static void DecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(string dir, Loader load, int k, ITestOutputHelper output)
    {
        const int start = 3, total = 20;
        List<int> plain;
        using (var p = load(dir, "d-plain"))
        using (var adapter0 = Adapter(p.Config))
        {
            using var kv = p.NewKv(p.Config.MaxSequenceLength);
            plain = [start];
            for (int pos = 0; pos < total; pos++)
                using (var l = p.Model.Forward([plain[^1]], [pos], -1, kv, adapter0))
                    plain.Add(ArgMax(new ReadOnlySpan<float>(Copy(l, p.Config.VocabSize))));
        }

        List<int> Speculative(string tag, bool dropAdapter, out int rejections, out int drafted)
        {
            using var m = load(dir, tag);
            using var adapter = Adapter(m.Config);
            var decoder = new MtpSpeculativeDecoder(greedy: true);
            var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
            using var kv = m.NewKv(m.Config.MaxSequenceLength);
            using var mtp = m.Model.CreateMtpState(m.Config.MaxSequenceLength)!;
            // The mutant drops the adapter from the verify forwards AND the prefill, i.e. the trunk the drafts are checked against is the base model.
            ILoraAdapter? verifyWith = dropAdapter ? null : adapter;
            var ids = new List<int> { start };
            // Mirror TextGenerator: prefill [start] with the state, take t1 from the prefill, enter the rounds at t1's slot.
            using (var l = m.Model.Forward([start], [0], -1, kv, verifyWith, mtp, true))
                ids.Add(ArgMax(new ReadOnlySpan<float>(Copy(l, m.Config.VocabSize))));
            int pos = 1;
            rejections = 0; drafted = 0;
            var buf = new int[k + 1];
            int guard = 0;
            while (ids.Count - 1 < total && guard++ < total * 4)
            {
                var res = decoder.DraftAndVerify(m.Model, kv, mtp, pipeline, ids, null, pos, m.Config.VocabSize, k, buf, allowZeroDraft: false, adapter: verifyWith);
                Assert.True(res.AcceptedCount > 0);
                drafted += res.DraftedCount;
                if (res.AcceptedCount <= res.DraftedCount) rejections++;
                for (int i = 0; i < res.AcceptedCount && ids.Count - 1 < total; i++) ids.Add(buf[i]);
                pos += res.AcceptedCount;
            }
            return ids.Take(total + 1).ToList();
        }

        var spec = Speculative("d-spec", dropAdapter: false, out int rej, out int drafted);
        var mutant = Speculative("d-mutant", dropAdapter: true, out _, out _);
        output.WriteLine($"plain  =[{string.Join(",", plain)}]\nspec   =[{string.Join(",", spec)}]\nmutant =[{string.Join(",", mutant)}]  rejections={rej} drafted={drafted}");
        Assert.True(drafted > 0);
        Assert.True(rej > 0, "no rejection round: the checkpoint / restore / adapter replay path was not exercised");
        Assert.Equal(plain, spec);
        Assert.NotEqual(plain, mutant);
    }

    // ───────────── #2291 fast: the verify fast paths under an adapter ─────────────

    /// <summary>
    /// What a backend exposes to the checks: how many verify forwards of a kind ran under a non-null adapter (the model's own counter), and a switch that
    /// drops the adapter in exactly that forward (the mutant).
    /// </summary>
    public sealed record FastHooks(Func<IModel, FastArm, int> AdapterForwards, Action<IModel, FastArm> DropAdapter);

    private sealed record RoundsResult(List<int> Ids, int Rejections, int Drafted, int Replays, int ReplaysAvoided, int GreedyRounds, int GumbelRounds, int AdapterForwards);

    private static List<int> PlainAdapterGreedy(string dir, Loader load, int start, int total)
    {
        using var p = load(dir, "f-plain");
        using var adapter = Adapter(p.Config);
        using var kv = p.NewKv(p.Config.MaxSequenceLength);
        var plain = new List<int> { start };
        for (int pos = 0; pos < total; pos++)
            using (var l = p.Model.Forward([plain[^1]], [pos], -1, kv, adapter))
                plain.Add(ArgMax(new ReadOnlySpan<float>(Copy(l, p.Config.VocabSize))));
        return plain;
    }

    /// <summary>
    /// Decoder rounds under an adapter, either on the fast path of <paramref name="arm"/> (<paramref name="fast"/>) or on the checkpoint + replay reference with
    /// every fast flag off; <paramref name="drop"/> additionally drops the adapter inside that one forward.
    /// </summary>
    private static RoundsResult Rounds(string dir, Loader load, string tag, int k, FastArm arm, bool fast, FastHooks hooks, bool drop)
    {
        const int start = 3, total = 20;
        using var m = load(dir, tag);
        using var adapter = Adapter(m.Config);
        var decoder = new MtpSpeculativeDecoder
        {
            UseRecurrentRowSnapshots = fast,
            UseDeviceGreedyVerify = fast && arm == FastArm.DeviceGreedy,
            UseDeviceGumbel = fast && arm == FastArm.DeviceGumbel,
        };
        if (drop) hooks.DropAdapter(m.Model, arm);
        var opts = arm == FastArm.DeviceGumbel
            ? new InferenceOptions { Temperature = 1f, Seed = 11, GumbelSampling = true }
            : new InferenceOptions { Temperature = 0f };
        var pipeline = new SamplerPipeline(opts);
        using var kv = m.NewKv(m.Config.MaxSequenceLength);
        using var mtp = m.Model.CreateMtpState(m.Config.MaxSequenceLength)!;
        var ids = new List<int> { start };
        using (var l = m.Model.Forward([start], [0], -1, kv, adapter, mtp, true))
            ids.Add(ArgMax(new ReadOnlySpan<float>(Copy(l, m.Config.VocabSize))));
        int pos = 1, rejections = 0, drafted = 0, guard = 0;
        var buf = new int[k + 1];
        while (ids.Count - 1 < total && guard++ < total * 4)
        {
            var res = decoder.DraftAndVerify(m.Model, kv, mtp, pipeline, ids, null, pos, m.Config.VocabSize, k, buf, allowZeroDraft: false, adapter: adapter);
            Assert.True(res.AcceptedCount > 0);
            drafted += res.DraftedCount;
            if (res.AcceptedCount <= res.DraftedCount) rejections++;
            for (int i = 0; i < res.AcceptedCount && ids.Count - 1 < total; i++) ids.Add(buf[i]);
            pos += res.AcceptedCount;
        }
        return new RoundsResult(ids.Take(total + 1).ToList(), rejections, drafted, decoder.Replays, decoder.ReplaysAvoided,
            decoder.DeviceGreedyRounds, decoder.DeviceGumbelRounds, hooks.AdapterForwards(m.Model, arm));
    }

    /// <summary>
    /// Under an adapter, a rejected round rolls back through the SAME fast path as without one (#2291 fast): the recurrent row snapshot, with the device argmax or the
    /// device Gumbel draw reducing the verify rows. Proves four things, each able to fail:
    /// the text equals the checkpoint + replay reference (and, for greedy, plain adapter decode); the fast path ran (the decoder's own round counters and the model's
    /// adapter-forward counter are positive, no replay was issued) while the reference arm shows the same counters at zero (they discriminate); and dropping the adapter
    /// inside that one forward diverges (the mutant).
    /// </summary>
    public static void FastPath_UnderAdapter_IsTaken_AndMatchesReplay(string dir, Loader load, int k, FastArm arm, FastHooks hooks, ITestOutputHelper output)
    {
        using (var probe = load(dir, "f-probe"))
        {
            Assert.True(probe.Model.SupportsVerifyFastPathsWithAdapter, "the host must claim the adapter-carrying fast paths");
            Assert.True(probe.Model.SupportsRecurrentRowSnapshots, "no row snapshots on this host: the comparison would be vacuous");
            if (arm == FastArm.DeviceGreedy) Assert.True(probe.Model.SupportsDeviceGreedyVerify, "no device greedy verify on this host");
            if (arm == FastArm.DeviceGumbel) Assert.True(probe.Model.SupportsDeviceGumbelSampling, "no device Gumbel draw on this host");
        }

        var fast = Rounds(dir, load, "f-fast", k, arm, fast: true, hooks, drop: false);
        var reference = Rounds(dir, load, "f-ref", k, arm, fast: false, hooks, drop: false);
        var mutant = Rounds(dir, load, "f-mut", k, arm, fast: true, hooks, drop: true);
        output.WriteLine($"[{arm} k={k}]\nfast     =[{string.Join(",", fast.Ids)}] rej={fast.Rejections} drafted={fast.Drafted} replays={fast.Replays} avoided={fast.ReplaysAvoided} greedy={fast.GreedyRounds} gumbel={fast.GumbelRounds} adapterFwd={fast.AdapterForwards}\n" +
            $"reference=[{string.Join(",", reference.Ids)}] replays={reference.Replays} avoided={reference.ReplaysAvoided} adapterFwd={reference.AdapterForwards}\nmutant   =[{string.Join(",", mutant.Ids)}]");

        Assert.True(fast.Drafted > 0);
        Assert.True(fast.Rejections > 0, "no rejection round: the rollback was not exercised");
        Assert.Equal(reference.Ids, fast.Ids);
        if (arm != FastArm.DeviceGumbel) Assert.Equal(PlainAdapterGreedy(dir, load, 3, 20), fast.Ids);

        // The fast path was taken, shown by counters rather than inferred from the text.
        Assert.Equal(0, fast.Replays);
        Assert.True(fast.ReplaysAvoided > 0, "no row-snapshot restore under the adapter");
        Assert.True(fast.AdapterForwards > 0, "the model's adapter-carrying forward never ran under the adapter");
        if (arm == FastArm.DeviceGreedy) Assert.True(fast.GreedyRounds > 0, "no device-argmax verify round");
        if (arm == FastArm.DeviceGumbel) Assert.True(fast.GumbelRounds > 0, "no device-Gumbel verify round");
        // The reference arm is the old behaviour: replays, none of the fast counters.
        Assert.True(reference.Replays > 0, "the reference arm issued no replay: its counters cannot discriminate");
        Assert.Equal(0, reference.ReplaysAvoided);
        Assert.Equal(0, reference.GreedyRounds + reference.GumbelRounds + reference.AdapterForwards);

        // Mutant: the adapter dropped inside this one forward must change the text.
        Assert.NotEqual(reference.Ids, mutant.Ids);
    }
}
