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
using static DotLLM.Tests.Unit.Engine.RecurrentPrefixMtpHarness;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// Backend-neutral checks of speculation under a LoRA adapter (#2143) on the synthetic Qwen3.5 dense hybrid with an MTP head. One implementation runs on
/// CPU (<see cref="Qwen3HybridDenseAdapterSpeculationTests"/>, which also proves the checks themselves can fail) and on Vulkan / CUDA
/// (<c>VulkanQwen3HybridDenseAdapterSpeculationTests</c>, <c>CudaQwen3HybridDenseAdapterSpeculationTests</c>), so the GPU runs execute exactly what was
/// validated here. Every comparison is within one backend: what is checked is that speculating under an adapter changes nothing, not cross-backend drift.
/// </summary>
internal static class AdapterSpeculationChecks
{
    /// <summary>Loads the fixture at <paramref name="path"/> on one backend: the model and a KV-cache factory (capacity in positions).</summary>
    public delegate (IModel Model, Func<int, IKvCache> NewKv) Backend(GgufFile gguf, ModelConfig config);

    /// <summary>The adapter every arm uses: all sites, rank 3, strong enough to change greedy decoding.</summary>
    public static DotLLM.Core.Lora.LoraAdapter Adapter(ModelConfig config) => SyntheticLoraAdapters.Qwen35Hybrid(config, "style", seed: 5);

    private sealed class Loaded : IDisposable
    {
        public required GgufFile Gguf { get; init; }
        public required IModel Model { get; init; }
        public required Func<int, IKvCache> NewKv { get; init; }
        public ModelConfig Config => Model.Config;
        public void Dispose() { (Model as IDisposable)?.Dispose(); Gguf.Dispose(); }
    }

    private static Loaded Load(string dir, string name, Backend backend, bool wide = false)
    {
        // wide: the Bonsai-2 widths (GDN dState 128, 4 value heads over 2 key heads) that the CUDA read-only verify's register scan needs (#1194).
        var gguf = GgufFile.Open(wide
            ? SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(dir, name), withMtp: true, contextLength: 256, pq2_0Projections: true, gdnKeyHeads: 2, gdnValueHeads: 4)
            : SyntheticQwen35HybridDenseMtpGguf.Write(Path.Combine(dir, name), withMtp: true, contextLength: 256));
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var (model, kv) = backend(gguf, config);
        // As TextGenerator does before a speculative verify: GPU hosts return only the last row past a small default bound.
        model.TrySetAllRowLogitsLimit(8);
        return new Loaded { Gguf = gguf, Model = model, NewKv = kv };
    }

    private static InferenceOptions Opts(int max = 40) => new() { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = max };

    private static TextGenerator Gen(Loaded l, bool mtp)
        => new(l.Model, new TokenIdsTokenizer(l.Config.VocabSize), (_, size) => l.NewKv(size), mtpEnabled: mtp, speculativeCandidates: 3);

    private static unsafe float[] Copy(ITensor t, int count) => new ReadOnlySpan<float>((void*)t.DataPointer, count).ToArray();

    private static int ArgMax(ReadOnlySpan<float> row) => System.Numerics.Tensors.TensorPrimitives.IndexOfMax(row);

    /// <summary>
    /// The MTP-capturing verify forward under an adapter (<c>Forward(adapter, mtpState)</c>, which used to throw) returns the same logits as the
    /// adapter forward without the state, advances the MTP state by one row per token, and differs from the base model's logits (the adapter acts).
    /// </summary>
    public static void MtpCapturingForward_UnderAdapter_MatchesAdapterForward(string dir, Backend backend, ITestOutputHelper output)
    {
        using var a = Load(dir, "cap-a.gguf", backend);
        using var b = Load(dir, "cap-b.gguf", backend);
        using var c = Load(dir, "cap-c.gguf", backend);
        using var adapter = Adapter(a.Config);
        int vocab = a.Config.VocabSize;
        int[] tokens = [1, 5, 3, 7, 2, 9, 4];
        int[] positions = Enumerable.Range(0, tokens.Length).ToArray();

        using var mtp = a.Model.CreateMtpState()!;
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
        Assert.True(maxDiff <= 1e-3 * Math.Max(1.0, adapterEffect), $"the MTP-capturing forward differs from the plain adapter forward by {maxDiff:E3}");
        Assert.True(adapterEffect > 100 * Math.Max(maxDiff, 1e-6), $"the adapter barely acts ({adapterEffect:E3}): the comparison above could not fail");
    }

    /// <summary>
    /// The engine gate under an adapter: greedy ids with MTP on equal MTP off (the adapter-applied reference), MTP engaged (drafts made), the adapter
    /// changes the output. Streaming and non-streaming have separate call sites.
    /// </summary>
    public static async Task GreedyUnderAdapter_MtpOn_EqualsMtpOff(string dir, Backend backend, bool streaming, ITestOutputHelper output)
    {
        using var m1 = Load(dir, "g1.gguf", backend);
        using var m2 = Load(dir, "g2.gguf", backend);
        using var m3 = Load(dir, "g3.gguf", backend);
        using var adapter = Adapter(m1.Config);
        Assert.True(m1.Model.SupportsMtpWithAdapter);
        string prompt = Csv(MtpLongContextHarness.Prompt(24, m1.Config.VocabSize));

        async Task<(int[] Ids, InferenceTimings T)> Run(Loaded l, bool mtp, ILoraAdapter? a)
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
        output.WriteLine($"drafts={timings.SpeculativeDraftTokens} accepted={timings.SpeculativeAcceptedTokens}");
        Assert.NotEqual(plainBase, plainAdapter);
        Assert.Equal(plainAdapter, mtpAdapter);
        Assert.True(timings.SpeculativeDraftTokens > 0, "MTP must engage under an adapter");
    }

    /// <summary>
    /// A zero-weight adapter with MTP equals the base model with MTP: ids AND draft / accepted / round counts. Text identity alone cannot see a
    /// zero-scale shortcut that also drops the MTP state (the verify corrects every draft); acceptance can (#2140 merge hazard).
    /// </summary>
    public static void ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp(string dir, Backend backend, ITestOutputHelper output)
    {
        using var m1 = Load(dir, "z1.gguf", backend);
        using var m2 = Load(dir, "z2.gguf", backend);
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
    /// Decoder level, across rejection rounds: <c>MtpSpeculativeDecoder.DraftAndVerify(adapter)</c> (checkpoint + adapter replay; the row-snapshot verify is
    /// skipped under an adapter) reproduces plain greedy decode of the adapter-applied model. The same rounds with the adapter dropped from the decoder must
    /// diverge, which is what shows the comparison can fail on this backend.
    /// </summary>
    public static void MtpDecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(string dir, Backend backend, ITestOutputHelper output)
    {
        const int start = 3, total = 16, k = 3;
        List<int> plain;
        using (var p = Load(dir, "d-plain.gguf", backend))
        using (var adapter0 = Adapter(p.Config))
        {
            using var kv = p.NewKv(p.Config.MaxSequenceLength);
            plain = [start];
            for (int pos = 0; pos < total; pos++)
                using (var l = p.Model.Forward([plain[^1]], [pos], -1, kv, adapter0))
                    plain.Add(ArgMax(new ReadOnlySpan<float>(Copy(l, p.Config.VocabSize))));
        }

        List<int> Speculative(string file, bool dropAdapter, out int rejections, out int drafted)
        {
            using var m = Load(dir, file, backend);
            using var adapter = Adapter(m.Config);
            var decoder = new MtpSpeculativeDecoder(greedy: true);
            var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
            using var kv = m.NewKv(m.Config.MaxSequenceLength);
            using var mtp = m.Model.CreateMtpState()!;
            ILoraAdapter? verifyWith = dropAdapter ? null : adapter;
            var ids = new List<int> { start };
            // Mirror TextGenerator: prefill [start] with the state, take t1 from the prefill, enter the rounds at t1's slot.
            using (var l = m.Model.Forward([start], [0], -1, kv, verifyWith, mtp))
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

        var spec = Speculative("d-spec.gguf", dropAdapter: false, out int rej, out int drafted);
        var mutant = Speculative("d-mutant.gguf", dropAdapter: true, out _, out _);
        output.WriteLine($"plain  =[{string.Join(",", plain)}]\nspec   =[{string.Join(",", spec)}]\nmutant =[{string.Join(",", mutant)}]  rejections={rej} drafted={drafted}");
        Assert.True(drafted > 0);
        Assert.True(rej > 0, "no rejection round: the checkpoint + adapter replay path was not exercised");
        Assert.Equal(plain, spec);
        Assert.NotEqual(plain, mutant);
    }

    /// <summary>
    /// The two primitives draft-model and prompt-lookup speculation need under an adapter (what a backend must show before it claims
    /// <see cref="IModel.SupportsSpeculativeVerifyWithAdapter"/>): (1) a multi-row verify forward under the adapter gives every row the argmax of
    /// sequential adapter decode; (2) after restoring the recurrent checkpoint and replaying an accepted prefix under the adapter, the next step matches
    /// sequential adapter decode. Replaying WITHOUT the adapter (the mutant arm) must not match, so the check can fail here.
    /// </summary>
    public static void VerifyAndReplayPrimitives_UnderAdapter(string dir, Backend backend, ITestOutputHelper output)
    {
        int[] prompt = [1, 5, 3, 7, 2, 9];
        const int Rows = 4, Accepted = 1;   // verify [last, d1..d3]; keep last + d1, reject d2
        // Sequential adapter decode: the reference ids and logits at every position.
        List<int> seq = [.. prompt];
        var seqRows = new List<float[]>();
        using (var s = Load(dir, "p-seq.gguf", backend))
        using (var adapter = Adapter(s.Config))
        {
            using var kv = s.NewKv(64);
            int vocab = s.Config.VocabSize;
            using (var l = s.Model.Forward(prompt[..^1], Enumerable.Range(0, prompt.Length - 1).ToArray(), -1, kv, adapter)) { }
            for (int pos = prompt.Length - 1; pos < prompt.Length - 1 + Rows + 2; pos++)
                using (var l = s.Model.Forward([seq[pos]], [pos], -1, kv, adapter))
                {
                    var row = Copy(l, vocab);
                    seqRows.Add(row);
                    if (pos + 1 >= seq.Count) seq.Add(ArgMax(row));
                }
        }

        float[] NextAfterReplay(string file, bool replayWithAdapter, out int[] verifyArgMax)
        {
            using var m = Load(dir, file, backend);
            using var adapter = Adapter(m.Config);
            int vocab = m.Config.VocabSize;
            using var kv = m.NewKv(64);
            int last = prompt.Length - 1;
            using (var l = m.Model.Forward(prompt[..^1], Enumerable.Range(0, last).ToArray(), -1, kv, adapter)) { }
            Assert.True(m.Model.SupportsRecurrentStateCheckpoint);
            object? checkpoint = m.Model.CheckpointRecurrentState();
            // Drafts: the reference continuation with the third draft corrupted, as a rejected round would carry.
            int[] verify = [seq[last], seq[last + 1], (seq[last + 2] + 1) % vocab, seq[last + 3]];
            verifyArgMax = new int[Rows];
            using (var l = m.Model.Forward(verify, Enumerable.Range(last, Rows).ToArray(), -1, kv, adapter))
            {
                Assert.Equal(Rows, l.Shape[0]);
                var all = Copy(l, Rows * vocab);
                for (int r = 0; r < Rows; r++) verifyArgMax[r] = ArgMax(all.AsSpan(r * vocab, vocab));
            }
            // Roll back to the accepted prefix [last, d1] and replay it, as SpeculativeDecoder.RollbackCaches does.
            m.Model.RestoreRecurrentState(checkpoint);
            (checkpoint as IDisposable)?.Dispose();
            kv.Rollback(last);
            using (var l = m.Model.Forward(verify.AsSpan(0, Accepted + 1), Enumerable.Range(last, Accepted + 1).ToArray(), -1, kv,
                       replayWithAdapter ? adapter : null)) { }
            int next = last + Accepted + 1;
            using (var l = m.Model.Forward([seq[next]], [next], -1, kv, adapter)) return Copy(l, vocab);
        }

        var good = NextAfterReplay("p-good.gguf", replayWithAdapter: true, out int[] verifyArgMax);
        var bad = NextAfterReplay("p-bad.gguf", replayWithAdapter: false, out _);
        var want = seqRows[Accepted + 1];   // seqRows[i] is the step at last + i; the next step is last + Accepted + 1
        double goodDiff = 0, badDiff = 0;
        for (int i = 0; i < want.Length; i++) { goodDiff = Math.Max(goodDiff, Math.Abs(good[i] - want[i])); badDiff = Math.Max(badDiff, Math.Abs(bad[i] - want[i])); }
        output.WriteLine($"verify argmax [{string.Join(",", verifyArgMax)}] vs sequential [{string.Join(",", seq.Skip(prompt.Length).Take(Rows))}]; " +
            $"next-step max|diff| after adapter replay {goodDiff:E3}, after base replay (mutant) {badDiff:E3}");
        // Rows 0..1 see the reference history; their argmax is the sequential one. Row 2 follows the corrupted draft.
        for (int r = 0; r <= Accepted; r++) Assert.Equal(seq[prompt.Length + r], verifyArgMax[r]);
        Assert.Equal(ArgMax(want), ArgMax(good));
        Assert.True(badDiff > 10 * Math.Max(goodDiff, 1e-6), $"a base-model replay was indistinguishable ({badDiff:E3}): the check could not fail");
    }

    // ───────────── #2291 fast: the verify fast paths under an adapter (dense hybrid hosts) ─────────────

    private sealed record FastRun(List<int> Ids, int Rejections, int Drafted, int Replays, int ReplaysAvoided, int GumbelRounds, int AdapterForwards);

    private static FastRun FastRounds(string dir, string file, Backend backend, int k, FastArm arm, bool fast, Qwen4ExpMtpAdapterChecks.FastHooks hooks, bool drop, bool wide)
    {
        const int start = 3, total = 20;
        using var m = Load(dir, file, backend, wide);
        using var adapter = Adapter(m.Config);
        var decoder = new MtpSpeculativeDecoder
        {
            UseRecurrentRowSnapshots = fast,
            UseDeviceGreedyVerify = false,
            UseDeviceGumbel = fast && arm == FastArm.DeviceGumbel,
        };
        if (drop) hooks.DropAdapter(m.Model, arm);
        var opts = arm == FastArm.DeviceGumbel
            ? new InferenceOptions { Temperature = 0.05f, Seed = 11, GumbelSampling = true }   // cold enough that the logits, not the noise, pick the token: the adapter-drop mutant must be observable
            : new InferenceOptions { Temperature = 0f };
        var pipeline = new SamplerPipeline(opts);
        using var kv = m.NewKv(m.Config.MaxSequenceLength);
        using var mtp = m.Model.CreateMtpState()!;
        var ids = new List<int> { start };
        using (var l = m.Model.Forward([start], [0], -1, kv, adapter, mtp))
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
        return new FastRun(ids.Take(total + 1).ToList(), rejections, drafted, decoder.Replays, decoder.ReplaysAvoided, decoder.DeviceGumbelRounds, hooks.AdapterForwards(m.Model, arm));
    }

    /// <summary>
    /// Under an adapter a rejected round takes the row-snapshot (and, where the host has it, device-Gumbel) path as without one (#2291 fast): the text equals the
    /// checkpoint + replay reference (and plain adapter greedy for the greedy arm); the decoder's counters and the model's adapter-forward counter show the fast path
    /// ran while the reference arm shows the opposite; the adapter dropped inside that one forward diverges.
    /// </summary>
    public static void FastPath_UnderAdapter_IsTaken_AndMatchesReplay(string dir, Backend backend, int k, FastArm arm, Qwen4ExpMtpAdapterChecks.FastHooks hooks, ITestOutputHelper output, bool wide = false)
    {
        using (var probe = Load(dir, "f-probe.gguf", backend, wide))
        {
            Assert.True(probe.Model.SupportsVerifyFastPathsWithAdapter, "the host must claim the adapter-carrying fast paths");
            Assert.True(probe.Model.SupportsRecurrentRowSnapshots, "no row snapshots on this host: the comparison would be vacuous");
            if (arm == FastArm.DeviceGumbel) Assert.True(probe.Model.SupportsDeviceGumbelSampling, "no device Gumbel draw on this host");
        }
        var fast = FastRounds(dir, "f-fast.gguf", backend, k, arm, true, hooks, false, wide);
        var reference = FastRounds(dir, "f-ref.gguf", backend, k, arm, false, hooks, false, wide);
        var mutant = FastRounds(dir, "f-mut.gguf", backend, k, arm, true, hooks, true, wide);
        output.WriteLine($"[{arm} k={k}]\nfast     =[{string.Join(",", fast.Ids)}] rej={fast.Rejections} drafted={fast.Drafted} replays={fast.Replays} avoided={fast.ReplaysAvoided} gumbel={fast.GumbelRounds} adapterFwd={fast.AdapterForwards}\n" +
            $"reference=[{string.Join(",", reference.Ids)}] replays={reference.Replays} avoided={reference.ReplaysAvoided} adapterFwd={reference.AdapterForwards}\nmutant   =[{string.Join(",", mutant.Ids)}]");

        Assert.True(fast.Drafted > 0);
        Assert.True(fast.Rejections > 0, "no rejection round: the rollback was not exercised");
        Assert.Equal(reference.Ids, fast.Ids);
        if (arm != FastArm.DeviceGumbel)
        {
            using var p = Load(dir, "f-plain.gguf", backend, wide);
            using var adapter = Adapter(p.Config);
            using var kv = p.NewKv(p.Config.MaxSequenceLength);
            var plain = new List<int> { 3 };
            for (int pos = 0; pos < 20; pos++)
                using (var l = p.Model.Forward([plain[^1]], [pos], -1, kv, adapter))
                    plain.Add(ArgMax(new ReadOnlySpan<float>(Copy(l, p.Config.VocabSize))));
            Assert.Equal(plain, fast.Ids);
        }
        Assert.Equal(0, fast.Replays);
        Assert.True(fast.ReplaysAvoided > 0, "no row-snapshot restore under the adapter");
        Assert.True(fast.AdapterForwards > 0, "the model's adapter-carrying forward never ran under the adapter");
        if (arm == FastArm.DeviceGumbel) Assert.True(fast.GumbelRounds > 0, "no device-Gumbel verify round");
        Assert.True(reference.Replays > 0, "the reference arm issued no replay: its counters cannot discriminate");
        Assert.Equal(0, reference.ReplaysAvoided);
        Assert.Equal(0, reference.GumbelRounds + reference.AdapterForwards);
        Assert.NotEqual(reference.Ids, mutant.Ids);
    }
}
