using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Samplers;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// Reproduction harness for issue #287: speculative decoding has no rollback mechanism for a
/// rejected draft token's effect on <b>recurrent</b> trunk state (<see cref="IGdnState"/>).
/// </summary>
/// <remarks>
/// Uses the real (if tiny) <see cref="Qwen3HybridDenseTransformerModel"/> loaded from the
/// deterministic <see cref="SyntheticQwen35HybridDenseMtpGguf"/> fixture with its DEFAULT
/// (mixed GDN + attention) layout — deliberately NOT passing <c>fullAttnInterval: 1</c>, which
/// is the exact escape hatch the fixture's own doc comment says other tests use "to isolate a
/// test from the separate, pre-existing 'speculative decoding + recurrent trunk state has no
/// rollback' limitation." This test does the opposite: it targets that limitation directly.
/// </remarks>
public sealed class MtpSpeculativeDecoderGdnStateTests : IDisposable
{
    private readonly string _scratch;
    private readonly ITestOutputHelper _output;

    public MtpSpeculativeDecoderGdnStateTests(ITestOutputHelper output)
    {
        _output = output;
        _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-gdn-rollback-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_scratch);
    }

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    /// <summary>
    /// Ground truth: plain token-by-token greedy decode of the target model alone, advancing the
    /// model's own recurrent GDN state exactly once per accepted token, matching
    /// <see cref="MtpSpeculativeDecoder"/>'s documented "the accepted sequence is identical to what
    /// argmax-decoding the target model would produce" claim. The MTP head's guesses are real
    /// (untrained-random) weights independent of the trunk, so they disagree with the trunk's own
    /// argmax often (12-way vocab ⇒ ~1/12 chance of agreement per step) — guaranteeing multiple
    /// genuine rejection rounds without any adversarial mock.
    /// </summary>
    [Fact]
    public void DraftAndVerify_RealGdnModel_MatchesPlainGreedyDecode_AcrossRejections()
    {
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(
            Path.Combine(_scratch, "qwen35-mtp-gdn.gguf"), withMtp: true);

        const int startToken = 3;
        const int totalNewTokens = 10;
        const int k = 3;

        List<int> plain = RunPlainGreedy(path, startToken, totalNewTokens);
        (List<int> speculative, int rejectionRounds) = RunSpeculative(path, startToken, totalNewTokens, k);

        _output.WriteLine($"plain:       [{string.Join(", ", plain)}]");
        _output.WriteLine($"speculative: [{string.Join(", ", speculative)}]");
        _output.WriteLine($"rejectionRounds: {rejectionRounds}");

        // The fixture's default layout includes a GDN layer (layer 0), so unless the target model
        // happens to accept literally every drafted token across the whole run (astronomically
        // unlikely given ~1/12 draft/target agreement odds), at least one round must have rejected
        // a draft token. If NO rejection occurred this run isn't discriminating — fail loudly
        // instead of silently passing on a non-reproduction.
        Assert.True(rejectionRounds > 0,
            "Test setup failure: no rejection rounds occurred, so this run cannot discriminate " +
            "between correct and GDN-state-corrupted behavior. Adjust startToken/k/seed.");

        Assert.Equal(plain, speculative);
    }

    /// <summary>
    /// The strong regression test for issue #287's fix: compares RAW LOGITS (not argmax-derived
    /// tokens, which the earlier test above showed can coincidentally match even when the
    /// underlying recurrent state differs — this tiny model's argmax decisions never happened to
    /// be sensitive to the corruption within a 10-token horizon, see
    /// <c>DotLLM.Tests.Unit.Models.Architectures.GdnStateSpeculativeCorruptionTests</c> for the
    /// direct, argmax-independent proof that the corruption mechanism itself is real). After
    /// running <see cref="MtpSpeculativeDecoder"/> through several rounds against a real GDN model
    /// (hitting at least one genuine rejection), forwarding the LAST accepted/corrected token
    /// against the model's own internal, decoder-managed GDN state must produce BYTE-IDENTICAL
    /// logits to forwarding the exact same accepted-token history, one token at a time, through a
    /// fresh model instance.
    /// </summary>
    /// <remarks>
    /// <b>Why the last accepted token specifically.</b> Per the type's own remarks, a corrected or
    /// bonus token "has, by construction, never been forwarded through the trunk as an input" —
    /// it only gets fed once a NEXT round's catchup call runs. So after N rounds, the trunk's
    /// recurrent state has only ever processed <c>acceptedHistory[0..^2]</c>
    /// (<c>acceptedHistory[^1]</c> is still pending). Forwarding
    /// <c>acceptedHistory[^1]</c> now is exactly the "next round's catchup" the decoder would do,
    /// and is the most direct way to observe whether the decoder's internal state matches a clean
    /// serial replay of the identical token sequence.
    /// </remarks>
    [Fact]
    public void DraftAndVerify_AfterRejection_NextTokenLogitsMatchCleanReplay_RawFloats()
    {
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(
            Path.Combine(_scratch, "qwen35-mtp-gdn-logits.gguf"), withMtp: true);

        const int startToken = 3;
        const int k = 3;
        const int rounds = 3;

        List<int> acceptedHistory;
        int lastTokenPosition;
        float[] nextLogitsFromDecoder;
        bool anyRejection;

        // ── Run the (fixed) decoder through several rounds, then forward the still-pending last
        //    token against the SAME model instance's internal, decoder-managed GDN state — exactly
        //    what a hypothetical next round's catchup call would do. ──
        {
            using var gguf = GgufFile.Open(path);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            using var model = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
            // Pinned to checkpoint + replay: byte-identity with a serial decode holds only because
            // every rejection here happens at row 0, so the replay is a 1-row forward exactly like
            // the serial one. Row snapshots (issue #473) come from inside the K+1-row verify batch,
            // whose GEMM reduces in a different order — ~1 ULP apart. MtpRecurrentRowSnapshotTests
            // covers that path against this one within tolerance.
            var decoder = new MtpSpeculativeDecoder(greedy: true) { UseRecurrentRowSnapshots = false };
            var pipeline = new SamplerPipeline(new DotLLM.Core.Configuration.InferenceOptions { Temperature = 0f });

            var generatedIds = new List<int> { startToken };
            using var kvCache = new SimpleKvCache(
                model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, config.MaxSequenceLength);
            using var mtpState = model.CreateMtpState()!;

            int position = 0;
            anyRejection = false;
            Span<int> outputBuffer = stackalloc int[k + 1];
            for (int r = 0; r < rounds; r++)
            {
                // Leave one spare slot for the trailing forward below.
                int kThisRound = Math.Min(k, config.MaxSequenceLength - position - 2);
                if (kThisRound <= 0) break;

                var result = decoder.DraftAndVerify(
                    model, kvCache, mtpState, pipeline, generatedIds,
                    constraint: null, position, vocabSize: config.VocabSize, numCandidates: kThisRound, outputBuffer);

                if (result.AcceptedCount <= result.DraftedCount)
                    anyRejection = true;

                _output.WriteLine(
                    $"[logits-test] round {r} @ position={position} k={kThisRound} accepted={result.AcceptedCount} " +
                    $"drafted={result.DraftedCount} out=[{string.Join(",", outputBuffer.Slice(0, result.AcceptedCount).ToArray())}]");

                for (int i = 0; i < result.AcceptedCount; i++)
                    generatedIds.Add(outputBuffer[i]);

                position += result.AcceptedCount;
            }

            Assert.True(anyRejection,
                "Test setup failure: no rejection occurred across the rounds run, so this comparison " +
                "cannot discriminate between correct and GDN-state-corrupted behavior.");

            acceptedHistory = generatedIds;
            lastTokenPosition = position; // == acceptedHistory.Count - 1; the pending last token's own slot.
            _output.WriteLine($"[logits-test] acceptedHistory=[{string.Join(",", acceptedHistory)}] lastTokenPosition={lastTokenPosition}");

            using ITensor nextLogits = model.Forward([acceptedHistory[^1]], [lastTokenPosition], deviceId: -1, kvCache);
            unsafe
            {
                var span = new ReadOnlySpan<float>((void*)nextLogits.DataPointer, config.VocabSize);
                nextLogitsFromDecoder = span.ToArray();
            }
        }

        // ── Clean reference: fresh model instance, forward EXACTLY the same accepted-token history,
        //    one token at a time — no decoder involved at all. ──
        float[] nextLogitsClean;
        {
            using var gguf = GgufFile.Open(path);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            using var model = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
            using var kvCache = new SimpleKvCache(
                model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, config.MaxSequenceLength);

            ITensor? last = null;
            for (int pos = 0; pos < acceptedHistory.Count; pos++)
            {
                last?.Dispose();
                last = model.Forward([acceptedHistory[pos]], [pos], deviceId: -1, kvCache);
            }

            using ITensor probeLogits = last!;
            unsafe
            {
                var span = new ReadOnlySpan<float>((void*)probeLogits.DataPointer, config.VocabSize);
                nextLogitsClean = span.ToArray();
            }
        }

        Assert.Equal(nextLogitsClean.Length, nextLogitsFromDecoder.Length);
        for (int i = 0; i < nextLogitsClean.Length; i++)
            Assert.Equal(nextLogitsClean[i], nextLogitsFromDecoder[i]); // byte-identical float compare
    }

    /// <summary>
    /// Issue #475: the TextGenerator shape — prefill the prompt WITH the MTP state, sample
    /// <c>t1</c>, then rounds from <c>t1</c>'s own slot — must leave the trunk's GDN state exactly
    /// where a serial decode of the same tokens leaves it, and a helper that forwards the last prompt
    /// token twice (the shape the Vulkan and CUDA E2E helpers had) must be caught.
    /// </summary>
    /// <remarks>
    /// Why raw logits and a tight bar: the double forward is one extra GDN step through one token.
    /// It shifts next-token logits by ~1e-3 and need not flip an argmax, so the token-level greedy
    /// comparison the GPU E2E tests make cannot see it, and neither can the Vulkan tolerance
    /// (5e-3 + 1e-3·|x|). The correct shape lands within ~1e-7 of the serial replay here — replays
    /// after a row-n rejection are (n+1)-row batches, so not bit-identical — which leaves orders of
    /// magnitude between the bar and the mutant.
    /// <para><b>Why the prompt has two tokens (#2531).</b> The double forward must happen ABOVE
    /// position 0. A forward at position 0 on the model-owned state is a new sequence and resets the
    /// recurrent state itself (<see cref="IModel.ResetSequenceState"/>), so re-forwarding a one-token
    /// prompt at slot 0 restarts the sequence instead of double-advancing it: that shape is no longer
    /// a mutant at all, and <see cref="DraftAndVerify_ReforwardAtSlotZero_RestartsTheSequence"/> pins
    /// it as correct behaviour. This test's sensitivity arm used that slot-0 shape until #2531 and
    /// stopped discriminating (1.5e-8) the moment the hosts reset with a cache.</para>
    /// </remarks>
    [Fact]
    public void DraftAndVerify_PrefillThenRounds_LikeTextGenerator_NextLogitsMatchSerialReplay()
    {
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(
            Path.Combine(_scratch, "qwen35-mtp-gdn-prefill.gguf"), withMtp: true);
        int[] prompt = [1, 3];
        const int totalNewTokens = 12, k = 3;
        const float Bar = 1e-5f;

        var (history, logits) = RunPrefillThenRounds(path, prompt, totalNewTokens, k, doubleForwardLastPromptToken: false);
        float[] serial = SerialNextLogits(path, history);
        Assert.Equal(RunPlainGreedy(path, prompt, history.Count - prompt.Length), history);
        float correctDiff = MaxAbsDiff(serial, logits);
        _output.WriteLine($"history=[{string.Join(",", history)}] correct shape: max |Δlogit| = {correctDiff:E3}");
        Assert.True(correctDiff <= Bar, $"next-token logits drift {correctDiff:E3} > {Bar:E0} from a serial replay.");

        // Sensitivity: the old helper shape (the last prompt token forwarded once before round 1 starts at
        // its own slot) must fail the same bar — otherwise the assertion above proves nothing about GDN
        // double-advance.
        var (mutantHistory, mutantLogits) = RunPrefillThenRounds(path, prompt, totalNewTokens, k, doubleForwardLastPromptToken: true);
        float mutantDiff = MaxAbsDiff(SerialNextLogits(path, mutantHistory), mutantLogits);
        _output.WriteLine($"double-forwarded last prompt token (slot {prompt.Length - 1}): max |Δlogit| = {mutantDiff:E3}");
        Assert.True(mutantDiff > Bar * 10,
            $"a double-forwarded prompt token moved logits by only {mutantDiff:E3}; this test no longer discriminates.");
    }

    /// <summary>
    /// #2531: position 0 is the start of a sequence, with or without a KV cache. A helper that forwards
    /// a one-token prompt at slot 0 and then runs round 1 from slot 0 again re-forwards that token, but
    /// the second forward starts a new sequence: the model-owned GDN state is re-zeroed and the KV row
    /// overwritten together, so the decode equals a serial replay. Under the pre-#2531 predicate
    /// (<c>kvCache is null &amp;&amp; positions[0] == 0</c>) the cached slot-0 forward kept the first
    /// forward's GDN state and this drifts by ~1.6e-3 (the old sensitivity arm's own measurement).
    /// </summary>
    [Fact]
    public void DraftAndVerify_ReforwardAtSlotZero_RestartsTheSequence()
    {
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(
            Path.Combine(_scratch, "qwen35-mtp-gdn-slot0.gguf"), withMtp: true);
        const float Bar = 1e-5f;
        foreach (int startToken in new[] { 1, 3 })
        {
            var (history, logits) = RunPrefillThenRounds(path, [startToken], totalNewTokens: 12, k: 3, doubleForwardLastPromptToken: true);
            float diff = MaxAbsDiff(SerialNextLogits(path, history), logits);
            _output.WriteLine($"start {startToken}: slot-0 re-forward, max |Δlogit| = {diff:E3}");
            Assert.True(diff <= Bar,
                $"start {startToken}: a second forward at position 0 continued the previous GDN state (drift {diff:E3} > {Bar:E0}); " +
                "a position-0 forward on the model-owned state must reset it even with a KV cache (#2531).");
            Assert.Equal(RunPlainGreedy(path, [startToken], history.Count - 1), history);
        }
    }

    /// <summary>
    /// Round-entry invariants of the TextGenerator shape, shared with the Vulkan and CUDA E2E
    /// helpers (issue #475): <paramref name="position"/> is <c>lastToken</c>'s own slot and neither
    /// the trunk nor the MTP head has seen <c>lastToken</c> yet — the verify forward is the first
    /// time it is forwarded. A helper that also forwarded it beforehand (the double forward) trips
    /// the KV check; one that skipped the state on the prefill trips the head check.
    /// </summary>
    internal static void AssertRoundEntryInvariants(DotLLM.Core.Attention.IKvCache kvCache, IMtpState mtpState, int position)
    {
        Assert.True(kvCache.CurrentLength == position,
            $"trunk KV holds {kvCache.CurrentLength} positions at round entry, expected {position}: " +
            "lastToken has already been forwarded, so the verify would forward it twice.");
        Assert.True(mtpState.CurrentLength == position,
            $"MTP head holds {mtpState.CurrentLength} positions at round entry, expected {position}: " +
            "a trunk forward ran without the IMtpState (issue #469).");
    }

    // ── Helpers ──────────────────────────────────────────────────────────────

    private static (List<int> history, float[] nextLogits) RunPrefillThenRounds(
        string path, int[] prompt, int totalNewTokens, int k, bool doubleForwardLastPromptToken)
    {
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        // Checkpoint + replay: a row-0 rejection replays a 1-row forward, the serial reference's own
        // op order (row snapshots would come from inside the K+1-row verify batch).
        var decoder = new MtpSpeculativeDecoder(greedy: true) { UseRecurrentRowSnapshots = false };
        var pipeline = new SamplerPipeline(new DotLLM.Core.Configuration.InferenceOptions { Temperature = 0f });
        using var kvCache = new SimpleKvCache(
            model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, config.MaxSequenceLength);
        using var mtpState = model.CreateMtpState()!;

        var generatedIds = new List<int>(prompt);
        int[] promptPositions = Enumerable.Range(0, prompt.Length).ToArray();
        int position;
        if (doubleForwardLastPromptToken)
        {
            // The pre-#475 GPU helper shape: the last prompt token is forwarded (without the state) before
            // round 1 starts at that token's own slot and forwards it again. The tokens before it are
            // prefilled properly, with the state, so the head covers exactly `position` rows and the only
            // fault in this shape is the second trunk forward of one token.
            position = prompt.Length - 1;
            if (position > 0)
                using (ITensor _ = model.Forward(prompt.AsSpan(0, position), promptPositions.AsSpan(0, position), deviceId: -1, kvCache, adapter: null, mtpState)) { }
            using (ITensor _ = model.Forward([prompt[position]], [position], deviceId: -1, kvCache)) { }
            // The invariant the GPU helpers now assert must reject this shape outright.
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertRoundEntryInvariants(kvCache, mtpState, position));
        }
        else
        {
            using (ITensor prefill = model.Forward(prompt, promptPositions, deviceId: -1, kvCache, adapter: null, mtpState))
                generatedIds.Add(ArgMaxRow(prefill, prefill.Shape[0] - 1, config.VocabSize));
            position = prompt.Length;
            AssertRoundEntryInvariants(kvCache, mtpState, position);
        }

        Span<int> outputBuffer = stackalloc int[k + 1];
        int guard = 0;
        while (generatedIds.Count - prompt.Length < totalNewTokens && guard++ < totalNewTokens * 4)
        {
            if (!doubleForwardLastPromptToken)
                AssertRoundEntryInvariants(kvCache, mtpState, position);
            var result = decoder.DraftAndVerify(
                model, kvCache, mtpState, pipeline, generatedIds,
                constraint: null, position, vocabSize: config.VocabSize, numCandidates: k, outputBuffer);
            Assert.True(result.AcceptedCount > 0);
            for (int i = 0; i < result.AcceptedCount; i++)
                generatedIds.Add(outputBuffer[i]);
            position += result.AcceptedCount;
        }

        // generatedIds[position] is the pending token; forward it against the decoder-managed state.
        using ITensor next = model.Forward([generatedIds[position]], [position], deviceId: -1, kvCache);
        return (generatedIds.Take(position + 1).ToList(), MtpRecurrentRowSnapshotTests.LastRow(next, config.VocabSize));
    }

    private static float[] SerialNextLogits(string path, List<int> history)
    {
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        using var kvCache = new SimpleKvCache(
            model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, config.MaxSequenceLength);
        float[] last = [];
        for (int pos = 0; pos < history.Count; pos++)
        {
            using ITensor logits = model.Forward([history[pos]], [pos], deviceId: -1, kvCache);
            last = MtpRecurrentRowSnapshotTests.LastRow(logits, config.VocabSize);
        }
        return last;
    }

    private static float MaxAbsDiff(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        float max = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"index {i} is not finite ({actual[i]}).");
            max = MathF.Max(max, MathF.Abs(expected[i] - actual[i]));
        }
        return max;
    }

    private static List<int> RunPlainGreedy(string path, int startToken, int totalNewTokens)
        => RunPlainGreedy(path, [startToken], totalNewTokens);

    /// <summary>Serial greedy decode after a multi-token prompt, one token per forward (the prompt too).</summary>
    private static List<int> RunPlainGreedy(string path, int[] prompt, int totalNewTokens)
    {
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        using var kvCache = new SimpleKvCache(
            model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, config.MaxSequenceLength);

        var seq = new List<int>(prompt);
        for (int pos = 0; pos < prompt.Length - 1 + totalNewTokens; pos++)
        {
            using ITensor logits = model.Forward([seq[pos]], [pos], deviceId: -1, kvCache);
            if (pos >= prompt.Length - 1)
                seq.Add(ArgMax(logits, config.VocabSize));
        }
        return seq;
    }

    private (List<int> sequence, int rejectionRounds) RunSpeculative(
        string path, int startToken, int totalNewTokens, int k)
    {
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);

        var decoder = new MtpSpeculativeDecoder(greedy: true);
        var pipeline = new SamplerPipeline(new DotLLM.Core.Configuration.InferenceOptions { Temperature = 0f });

        var generatedIds = new List<int> { startToken };
        using var kvCache = new SimpleKvCache(
            model.AttentionLayerCount, config.NumKvHeads, config.HeadDim, config.MaxSequenceLength);
        using var mtpState = model.CreateMtpState()!;

        // NOTE: deliberately NO manual prefill forward here (unlike MtpSpeculativeDecoderTests'
        // mock-model harness). DraftAndVerify's own "catchup" forward already seeds both the
        // KV-cache and the trunk's hidden state for `lastToken` at `position` on round 1 (see the
        // type remarks) — a real recurrent (GDN) model must not be forwarded through the SAME
        // token/position twice, since unlike the position-indexed KV-cache, GDN state has no
        // position addressing and a second pass would double-advance it. The mock-model test's
        // manual prefill is harmless there only because that mock's logits are a pure function of
        // the input token, independent of any accumulated state.
        int position = 0;
        int rejectionRounds = 0;
        Span<int> outputBuffer = stackalloc int[k + 1];
        int guard = 0;
        while (generatedIds.Count - 1 < totalNewTokens && guard++ < totalNewTokens * 4)
        {
            int kThisRound = Math.Min(k, config.MaxSequenceLength - position - 1);
            if (kThisRound <= 0) break;

            var result = decoder.DraftAndVerify(
                model, kvCache, mtpState, pipeline, generatedIds,
                constraint: null, position, vocabSize: config.VocabSize, numCandidates: kThisRound, outputBuffer);

            Assert.True(result.AcceptedCount > 0, "Every round must accept at least the corrected/bonus token.");
            if (result.AcceptedCount <= result.DraftedCount)
                rejectionRounds++;

            _output.WriteLine(
                $"round @ position={position} k={kThisRound} accepted={result.AcceptedCount} " +
                $"drafted={result.DraftedCount} out=[{string.Join(",", outputBuffer.Slice(0, result.AcceptedCount).ToArray())}]");

            for (int i = 0; i < result.AcceptedCount && generatedIds.Count - 1 < totalNewTokens; i++)
                generatedIds.Add(outputBuffer[i]);

            position += result.AcceptedCount;
        }

        var trimmed = generatedIds.Take(totalNewTokens + 1).ToList();
        return (trimmed, rejectionRounds);
    }

    private static int ArgMaxRow(ITensor tensor, int row, int vocabSize)
    {
        unsafe
        {
            var span = new ReadOnlySpan<float>((float*)tensor.DataPointer + (long)row * vocabSize, vocabSize);
            int best = 0;
            for (int i = 1; i < span.Length; i++)
                if (span[i] > span[best]) best = i;
            return best;
        }
    }

    private static int ArgMax(ITensor tensor, int vocabSize)
    {
        unsafe
        {
            var span = new ReadOnlySpan<float>((void*)tensor.DataPointer, vocabSize);
            int best = 0;
            for (int i = 1; i < span.Length; i++)
                if (span[i] > span[best]) best = i;
            return best;
        }
    }
}
