using DotLLM.Engine;
using Xunit;
using static DotLLM.Tests.Unit.Engine.GenerationSessionFixture;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>#2317: prompt-lookup speculation in a session, asserted on every backend (shared suite).</summary>
public abstract partial class GenerationSessionBackendSuite
{
    /// <summary>
    /// The synthetic models' own output never repeats, so the n-gram index would rarely draft. The seam swaps it for an oracle (the plain run's continuation) with every
    /// third round corrupted at the third draft: the real verify forward, the accept path, the reject path and the pending-logits row are all exercised on this backend.
    /// </summary>
    [SkippableFact]
    public async Task PromptLookup_OracleDrafts_MatchPlainGreedy_OnThisBackend()
    {
        using var fx = Open(Llama);
        var gen = fx.NewGenerator();
        var plainOptions = Greedy(48);

        int[] plainTokens;
        float[] plainLogits;
        int plainPosition;
        await using (var plain = gen.CreateSession(plainOptions, Tag()))
        {
            await plain.PrefillAsync(fx.Prompt);
            var r = await plain.GenerateUntilBoundaryAsync(new StopAfter(40));
            plainTokens = r.TokenIds.ToArray();
            plainLogits = Logits(plain);
            plainPosition = plain.CurrentPosition;
        }

        GenerationSession spec;
        try { spec = gen.CreateSession(Greedy(48), Tag(), promptLookup: PromptLookupOptions.Create(4, 3)); }
        catch (NotSupportedException ex)
        {
            // A backend that cannot return a logit row per verified token refuses, never decodes wrongly (fail closed).
            Assert.True(ex.Message.Contains("last row") || ex.Message.Contains("speculat"), ex.Message);
            Skip.If(true, $"{fx.Backend}: the explicit request was refused, as required ({ex.Message})");
            return;
        }

        await using (spec)
        {
            int rounds = 0;
            spec.LookupDraftOverrideForTest = (history, drafts) =>
            {
                int generated = history.Length - fx.Prompt.Length;   // tokens sampled so far, t0 included
                int n = 0;
                for (; n < drafts.Length && generated + n < plainTokens.Length; n++) drafts[n] = plainTokens[generated + n];
                if (n > 2 && rounds++ % 3 == 2) drafts[2] = (drafts[2] + 1) % spec.VocabSize;   // plant a wrong draft: the third of every third round
                return n;
            };
            await spec.PrefillAsync(fx.Prompt);
            var r = await spec.GenerateUntilBoundaryAsync(new StopAfter(40));

            Assert.Equal(plainTokens, r.TokenIds.ToArray());
            Assert.Equal(plainPosition, spec.CurrentPosition);
            Assert.Equal(spec.CurrentPosition, spec.KvLength);
            var logits = Logits(spec);
            Assert.Equal(ArgMax(plainLogits), ArgMax(logits));
            float max = 0, scale = 1;
            for (int i = 0; i < logits.Length; i++) { max = Math.Max(max, Math.Abs(logits[i] - plainLogits[i])); scale = Math.Max(scale, Math.Abs(plainLogits[i])); }
            Assert.True(max <= 5e-2f * scale, $"{fx.Backend}: pending logits after speculation differ from plain decoding by {max:E3} (scale {scale:F2})");
            Assert.True(spec.LookupAcceptedTokens > 0, "no draft was accepted: the accept path ran nothing");
            Assert.True(spec.LookupAcceptedTokens < spec.LookupDraftedTokens, "no draft was rejected: the reject path ran nothing");

            // the session resumes from that pause exactly as plain decoding would: roll back into the middle, then continue
            spec.RollbackTo(fx.Prompt.Length + 10);
            await spec.AppendObservationTokensAsync(fx.Observation);
            var more = await spec.GenerateUntilBoundaryAsync(new StopAfter(6));
            Assert.Equal(spec.CurrentPosition, spec.KvLength);
            Assert.Equal(6, more.TokenIds.Count);
        }
    }

    private static int ArgMax(float[] v)
    {
        int b = 0;
        for (int i = 1; i < v.Length; i++) if (v[i] > v[b]) b = i;
        return b;
    }

    /// <summary>A recurrent session cannot undo a rejected draft row by row: an explicit request is refused, never silently run.</summary>
    [SkippableTheory]
    [InlineData(HybridDense)]
    [InlineData(MoeHybrid)]
    public void PromptLookup_OnARecurrentModel_IsRefused(string family)
    {
        using var fx = Open(family);
        Assert.Throws<NotSupportedException>(() => fx.NewGenerator().CreateSession(Greedy(), Tag(), promptLookup: PromptLookupOptions.Create(4, 3)));
    }
}
