using DotLLM.Engine.Speculation;
using Xunit;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// The suffix automaton behind suffix drafting (issue #2290), checked against a brute-force reference that scans every (length, end) pair:
/// the longest suffix of the history that occurred earlier, and the latest end position of that suffix.
/// </summary>
public sealed class TokenSuffixAutomatonTests
{
    /// <summary>Longest suffix of <c>h[..n]</c> with an earlier occurrence; ties go to the latest earlier end. (0, -1) when none.</summary>
    internal static (int Length, int End) Reference(int[] h, int n)
    {
        int i = n - 1;
        for (int len = n - 1; len >= 1; len--)
            for (int e = i - 1; e >= len - 1; e--)
            {
                bool eq = true;
                for (int j = 0; j < len && eq; j++) eq = h[e - j] == h[i - j];
                if (eq) return (len, e);
            }
        return (0, -1);
    }

    /// <summary>The wrong drafter the substitution check swaps in: the longest match ANYWHERE earlier, oldest occurrence first, ignoring recency.</summary>
    internal static (int Length, int End) OldestOccurrenceStub(int[] h, int n)
    {
        var (len, _) = Reference(h, n);
        int i = n - 1;
        for (int e = len - 1; e < i; e++)
        {
            bool eq = true;
            for (int j = 0; j < len && eq; j++) eq = h[e - j] == h[i - j];
            if (eq) return (len, e);
        }
        return (0, -1);
    }

    private static int[] RandomHistory(Random rng, int alphabet, int length)
    {
        var h = new int[length];
        for (int i = 0; i < length; i++) h[i] = rng.Next(alphabet);
        return h;
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(40)]
    public void ExactMode_MatchesBruteForce_AtEveryPrefix(int alphabet)
    {
        var rng = new Random(1000 + alphabet);
        for (int trial = 0; trial < 150; trial++)
        {
            int[] h = RandomHistory(rng, alphabet, 1 + rng.Next(60));
            var sam = new TokenSuffixAutomaton(int.MaxValue, initialCapacity: 16);
            for (int n = 1; n <= h.Length; n++)
            {
                sam.Append(h[n - 1]);
                var (len, end) = Reference(h, n);
                Assert.True(len == sam.MatchLength && end == sam.MatchEnd,
                    $"alphabet={alphabet} trial={trial} prefix={n}: expected (len {len}, end {end}) got (len {sam.MatchLength}, end {sam.MatchEnd}) for [{string.Join(",", h[..n])}]");
            }
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(16)]
    public void CappedRefresh_StaysExactInLength_AndNeverProposesAFalseMatch(int cap)
    {
        var rng = new Random(77 + cap);
        for (int trial = 0; trial < 150; trial++)
        {
            int[] h = RandomHistory(rng, 2 + rng.Next(3), 1 + rng.Next(80));
            var sam = new TokenSuffixAutomaton(cap, initialCapacity: 16);
            for (int n = 1; n <= h.Length; n++)
            {
                sam.Append(h[n - 1]);
                var (len, _) = Reference(h, n);
                Assert.Equal(len, sam.MatchLength);
                if (len == 0) { Assert.Equal(-1, sam.MatchEnd); continue; }
                int e = sam.MatchEnd, i = n - 1;
                Assert.InRange(e, len - 1, i - 1);
                for (int j = 0; j < len; j++) Assert.Equal(h[i - j], h[e - j]);   // a real earlier occurrence, though not always the newest
            }
        }
    }

    [Fact]
    public void Draft_ProposesWhatFollowedTheLatestEarlierOccurrence()
    {
        // "7 8 9" occurred twice earlier, followed by 1 then by 2: the newest occurrence's continuation wins.
        int[] h = [7, 8, 9, 1, 1, 7, 8, 9, 2, 2, 5, 7, 8, 9];
        var sam = new TokenSuffixAutomaton(int.MaxValue);
        sam.Append(h);
        Span<int> drafts = stackalloc int[3];
        int n = sam.Draft(drafts, minMatch: 3, out int match);
        Assert.Equal(3, match);
        Assert.Equal(3, n);
        Assert.Equal([2, 2, 5], drafts.ToArray());
    }

    /// <summary>A break token (the image placeholder, #2447) is never drafted and nothing matches through it, also after a <c>Truncate</c> rebuild.</summary>
    [Fact]
    public void BreakToken_IsNeverDrafted_AndNothingMatchesThroughIt()
    {
        static int[] Run(int[] history, bool rebuild, out int match)
        {
            var sam = new TokenSuffixAutomaton(breakToken: 9);
            sam.Append(history);
            if (rebuild) { sam.Append(1); sam.Truncate(history.Length); }
            var buf = new int[4];
            int n = sam.Draft(buf, 2, out match);
            return buf[..n];
        }
        foreach (bool rebuild in new[] { false, true })
        {
            Assert.Equal([5], Run([3, 4, 5, 9, 9, 6, 3, 4], rebuild, out int m));
            Assert.Equal(2, m);
            Assert.Empty(Run([3, 4, 9, 9, 6, 3, 4], rebuild, out m));
            Assert.Equal(0, m);
            Assert.Empty(Run([9, 9, 9, 7, 5, 6, 9, 9, 9, 7], rebuild, out m));
        }
    }

    [Fact]
    public void Draft_BelowMinMatch_ProposesNothing()
    {
        var sam = new TokenSuffixAutomaton(int.MaxValue);
        sam.Append([1, 2, 3, 9, 1, 2, 3]);
        Span<int> drafts = stackalloc int[4];
        Assert.Equal(0, sam.Draft(drafts, minMatch: 4, out int m));
        Assert.Equal(0, m);
        Assert.Equal(4, sam.Draft(drafts, minMatch: 3, out m));
        Assert.Equal(3, m);
    }

    [Fact]
    public void Draft_OnPeriodicHistory_ContinuesThePeriodPastTheEnd()
    {
        var sam = new TokenSuffixAutomaton(int.MaxValue);
        sam.Append([4, 5, 6, 4, 5, 6, 4, 5]);   // match: "4 5" ... actually the longest recurring suffix is "6 4 5 ..." overlapped
        Span<int> drafts = stackalloc int[7];
        int n = sam.Draft(drafts, 1, out int m);
        Assert.True(m >= 5);
        Assert.Equal(7, n);
        Assert.Equal([6, 4, 5, 6, 4, 5, 6], drafts.ToArray());
    }

    [Fact]
    public void EmptyAndTinyHistories_HaveNoMatch()
    {
        var sam = new TokenSuffixAutomaton();
        Assert.Equal(0, sam.MatchLength);
        Assert.Equal(-1, sam.MatchEnd);
        Span<int> drafts = stackalloc int[2];
        Assert.Equal(0, sam.Draft(drafts, 1, out _));
        sam.Append(5);
        Assert.Equal(0, sam.MatchLength);
        sam.Append(5);
        Assert.Equal(1, sam.MatchLength);
        Assert.Equal(0, sam.MatchEnd);
    }

    [Fact]
    public void RealVocabularySizedAlphabet_AndGrowth_StayExact()
    {
        var rng = new Random(5);
        // Large ids (a 150k vocabulary) with a handful repeating: forces the transition table and arrays through several doublings.
        int[] h = new int[3000];
        for (int i = 0; i < h.Length; i++) h[i] = i % 7 == 0 ? rng.Next(150_000) : 150_000 - 1 - rng.Next(6);
        var sam = new TokenSuffixAutomaton(int.MaxValue, initialCapacity: 4);
        for (int n = 1; n <= h.Length; n++)
        {
            sam.Append(h[n - 1]);
            if (n % 97 != 0) continue;
            var (len, end) = Reference(h, n);
            Assert.Equal((len, end), (sam.MatchLength, sam.MatchEnd));
        }
    }

    [Fact]
    public void Truncate_EqualsAFreshAutomatonOverTheKeptPrefix()
    {
        var rng = new Random(9);
        for (int trial = 0; trial < 60; trial++)
        {
            int[] h = RandomHistory(rng, 3, 20 + rng.Next(40));
            int keep = rng.Next(1, h.Length);
            var cut = new TokenSuffixAutomaton(int.MaxValue, initialCapacity: 16);
            cut.Append(h);
            cut.Truncate(keep);
            var fresh = new TokenSuffixAutomaton(int.MaxValue, initialCapacity: 16);
            fresh.Append(h.AsSpan(0, keep));
            Assert.Equal(keep, cut.Count);
            Assert.Equal((fresh.MatchLength, fresh.MatchEnd), (cut.MatchLength, cut.MatchEnd));
            // and it keeps working after the cut
            foreach (int t in h.AsSpan(keep..)) { cut.Append(t); fresh.Append(t); }
            Assert.Equal((fresh.MatchLength, fresh.MatchEnd), (cut.MatchLength, cut.MatchEnd));
            var (len, end) = Reference(h, h.Length);
            Assert.Equal((len, end), (cut.MatchLength, cut.MatchEnd));
        }
    }

    /// <summary>
    /// Substitution check: a fixture whose repeated spans have different continuations, so swapping the automaton for a "longest match, oldest
    /// occurrence" stub changes the drafted ids. A fixture with one occurrence per span could not tell the two apart.
    /// </summary>
    [Fact]
    public void Fixture_WithRepeatedSpansAndDifferentContinuations_DistinguishesNewestFromOldest()
    {
        int[] h = [3, 4, 5, 10, 11, 12, 3, 4, 5, 20, 21, 22, 3, 4, 5, 30, 31, 32, 3, 4, 5];
        var sam = new TokenSuffixAutomaton(int.MaxValue);
        sam.Append(h);
        var (len, end) = Reference(h, h.Length);
        var (stubLen, stubEnd) = OldestOccurrenceStub(h, h.Length);
        Assert.Equal(len, stubLen);
        Assert.NotEqual(end, stubEnd);
        Span<int> drafts = stackalloc int[3];
        sam.Draft(drafts, 3, out _);
        Assert.Equal([30, 31, 32], drafts.ToArray());
        // what the stub would have drafted
        Assert.Equal([10, 11, 12], h.AsSpan(stubEnd + 1, 3).ToArray());
    }
}
