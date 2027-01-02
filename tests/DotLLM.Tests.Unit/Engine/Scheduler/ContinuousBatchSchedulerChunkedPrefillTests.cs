using DotLLM.Engine;
using DotLLM.Engine.Scheduler;
using Xunit;

namespace DotLLM.Tests.Unit.Engine.Scheduler;

public sealed partial class ContinuousBatchSchedulerTests
{
    // #2575: a host that opts in (IModel.SupportsSchedulerChunkedPrefill) has a long prompt prefilled one chunk per step, so the running decodes are not held for the whole prompt.
    private static int NeverEos(int last) => last % 7 + 1;

    private static List<(int State, int Len, int First)> ChunksOf(RecurrentTestFixture fix, int state)
        => fix.Model.Calls.SelectMany(c => c).Where(r => r.State == state && r.Len > 1).ToList();

    [Fact]
    public async Task ChunkedPrefill_LongPrompt_RunsOneChunkPerStep_AndRunningDecodesInterleave()
    {
        using var fix = new RecurrentTestFixture(chunkTokens: 4, emitter: NeverEos);
        var a = fix.Scheduler.Submit(MakeRequest(promptLen: 3, maxTokens: 40));
        fix.Scheduler.Step();                                  // A prefilled (state 1) and decoding
        int before = fix.Model.Calls.Count;
        var b = fix.Scheduler.Submit(MakeRequest(promptLen: 10, maxTokens: 3));   // state 2: 4 + 4 + 2
        for (int step = 0; step < 3; step++)
        {
            int c0 = fix.Model.Calls.Count;
            fix.Scheduler.Step();
            var stepRows = fix.Model.Calls.Skip(c0).SelectMany(c => c).ToList();
            Assert.Contains(stepRows, r => r.State == 2 && r.Len == new[] { 4, 4, 2 }[step] && r.First == 1 + 4 * step);   // B's chunk, contiguous from where the last stopped
            Assert.Contains(stepRows, r => r.State == 1 && r.Len == 1);                                                 // A decoded in the SAME step: not held for B's whole prompt
            Assert.DoesNotContain(stepRows, r => r.Len > 4);
        }
        Assert.True(fix.Scheduler.MaxStepPrefillTokens <= 4, $"a step prefilled {fix.Scheduler.MaxStepPrefillTokens} prompt tokens");
        DriveUntilIdle(fix.Scheduler);
        Assert.Equal(3, (await b.Completion.WaitAsync(TimeSpan.FromSeconds(20))).GeneratedTokenCount);
        Assert.Equal(40, (await a.Completion.WaitAsync(TimeSpan.FromSeconds(20))).GeneratedTokenCount);
        Assert.Equal(2, fix.Model.StateCreateCount);
        Assert.Equal(2, fix.Model.StateDisposeCount);
    }

    [Fact]
    public async Task ChunkedPrefill_ChunkBoundaries_DoNotDependOnWhatElseIsInFlight()
    {
        using var fix = new RecurrentTestFixture(chunkTokens: 4, emitter: NeverEos);
        var a = fix.Scheduler.Submit(MakeRequest(promptLen: 10, maxTokens: 2));
        var b = fix.Scheduler.Submit(MakeRequest(promptLen: 10, maxTokens: 2));
        DriveUntilIdle(fix.Scheduler);
        await a.Completion.WaitAsync(TimeSpan.FromSeconds(20)); await b.Completion.WaitAsync(TimeSpan.FromSeconds(20));
        foreach (int state in new[] { 1, 2 })
            Assert.Equal(new[] { (4, 1), (4, 5), (2, 9) }, ChunksOf(fix, state).Select(r => (r.Len, r.First)).ToArray());
        Assert.Equal(4, fix.Scheduler.MaxStepPrefillTokens);   // the second prompt waited for the first's chunks rather than sharing the step
    }

    [Fact]
    public async Task ChunkedPrefill_ShortPromptsStillShareOneStep()
    {
        using var fix = new RecurrentTestFixture(chunkTokens: 8, emitter: NeverEos);
        var hs = Enumerable.Range(0, 2).Select(_ => fix.Scheduler.Submit(MakeRequest(promptLen: 3, maxTokens: 2))).ToArray();
        fix.Scheduler.Step();
        Assert.Contains(fix.Model.Calls, c => c.Count(r => r.Len == 3) == 2);   // both prompts in the first step's prefill batch
        DriveUntilIdle(fix.Scheduler);
        foreach (var h in hs) await h.Completion.WaitAsync(TimeSpan.FromSeconds(20));
    }

    [Fact]
    public async Task ChunkedPrefill_CancelledBetweenChunks_ReleasesItsStateAndLeavesTheScheduler()
    {
        using var fix = new RecurrentTestFixture(chunkTokens: 4, emitter: NeverEos);
        using var cts = new CancellationTokenSource();
        var h = fix.Scheduler.Submit(MakeRequest(promptLen: 10, maxTokens: 3), cts.Token);
        fix.Scheduler.Step();                                   // first chunk only
        Assert.Equal(1, fix.Scheduler.ActiveCount);             // in the active set, still prefilling
        cts.Cancel();
        DriveUntilIdle(fix.Scheduler);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => h.Completion.WaitAsync(TimeSpan.FromSeconds(20)));
        Assert.Equal(1, fix.Model.StateCreateCount);
        Assert.Equal(1, fix.Model.StateDisposeCount);
        Assert.Single(ChunksOf(fix, 1));                        // nothing after the cancel
    }

    [Fact]
    public async Task ChunkedPrefill_HostThatDoesNotOptIn_PrefillsWhole()
    {
        using var fix = new RecurrentTestFixture(chunkTokens: 0, emitter: NeverEos);
        var h = fix.Scheduler.Submit(MakeRequest(promptLen: 10, maxTokens: 2));
        fix.Scheduler.Step();
        Assert.Equal(0, fix.Scheduler.PrefillChunkTokens);
        Assert.Equal(10, fix.Model.Calls[0][0].Len);
        DriveUntilIdle(fix.Scheduler);
        await h.Completion.WaitAsync(TimeSpan.FromSeconds(20));
    }

    /// <summary>A requested cap is rounded down to a multiple of the host's own split (>= one host chunk), so the scheduler's chunk boundaries are the host's split points (bit-identity with whole-prompt prefill).</summary>
    [Theory]
    [InlineData(3, 8, 8)]
    [InlineData(8, 8, 8)]
    [InlineData(11, 8, 8)]
    [InlineData(16, 8, 16)]
    [InlineData(23, 8, 16)]
    [InlineData(0, 8, 8)]
    public async Task ChunkedPrefill_ExplicitCap_IsAlignedToTheHostSplit(int cap, int host, int expected)
    {
        using var fix = new RecurrentTestFixture(chunkTokens: host, emitter: NeverEos,
            options: new ContinuousBatchSchedulerOptions { MaxPrefillTokensPerStep = cap });
        Assert.Equal(expected, fix.Scheduler.PrefillChunkTokens);
        var h = fix.Scheduler.Submit(MakeRequest(promptLen: 20, maxTokens: 2));
        DriveUntilIdle(fix.Scheduler);
        await h.Completion.WaitAsync(TimeSpan.FromSeconds(20));
        var want = new List<int>(); for (int left = 20; left > 0; left -= expected) want.Add(Math.Min(expected, left));
        Assert.Equal(want.ToArray(), ChunksOf(fix, 1).Select(r => r.Len).ToArray());
    }

    /// <summary>#2575 review: a short prompt that arrives while a long one is mid-prefill is admitted beside the long one's next chunk, not after the whole prompt.</summary>
    [Fact]
    public async Task ChunkedPrefill_ShortPromptArrivingMidLongPrefill_GetsItsFirstTokenBeforeTheLongOneFinishes()
    {
        using var fix = new RecurrentTestFixture(chunkTokens: 4, emitter: NeverEos);
        var lng = fix.Scheduler.Submit(MakeRequest(promptLen: 40, maxTokens: 3));   // state 1: 10 chunks
        fix.Scheduler.Step();
        fix.Scheduler.Step();                                                       // 2 chunks in
        var shortH = fix.Scheduler.Submit(MakeRequest(promptLen: 3, maxTokens: 2)); // state 2
        int c0 = fix.Model.Calls.Count;
        fix.Scheduler.Step();
        var stepRows = fix.Model.Calls.Skip(c0).SelectMany(c => c).ToList();
        Assert.Contains(stepRows, r => r.State == 2 && r.Len == 3);                 // the short prompt prefilled in the very next step ...
        Assert.Contains(stepRows, r => r.State == 1 && r.Len == 4 && r.First == 1 + 4 * 2);   // ... beside the long one's third chunk
        Assert.True(ChunksOf(fix, 1).Count < 10, "the long prompt is still mid-prefill");
        Assert.False(lng.Completion.IsCompleted);
        DriveUntilIdle(fix.Scheduler);
        await shortH.Completion.WaitAsync(TimeSpan.FromSeconds(20));
        Assert.Equal(new[] { 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 }, ChunksOf(fix, 1).Select(r => r.Len).ToArray());
        Assert.Equal(3, (await lng.Completion.WaitAsync(TimeSpan.FromSeconds(20))).GeneratedTokenCount);
    }

    /// <summary>The reverse guarantee: a continuous stream of short arrivals must not starve the long prompt (it advances one chunk every step).</summary>
    [Fact]
    public async Task ChunkedPrefill_LongPromptCompletes_UnderAContinuousStreamOfShortArrivals()
    {
        using var fix = new RecurrentTestFixture(chunkTokens: 8, emitter: NeverEos);
        var lng = fix.Scheduler.Submit(MakeRequest(promptLen: 40, maxTokens: 2));   // 5 chunks of 8
        var shorts = new List<ISchedulerRequest>();
        for (int step = 0; step < 5; step++)
        {
            shorts.Add(fix.Scheduler.Submit(MakeRequest(promptLen: 3, maxTokens: 1)));
            shorts.Add(fix.Scheduler.Submit(MakeRequest(promptLen: 3, maxTokens: 1)));
            int c0 = fix.Model.Calls.Count;
            fix.Scheduler.Step();
            var stepRows = fix.Model.Calls.Skip(c0).SelectMany(c => c).ToList();
            // from the second step on a carried chunk runs beside the new prompts, and BOTH shorts submitted this step are prefilled in it: the carried chunk does not spend the admission budget
            if (step >= 1) Assert.True(stepRows.Count(r => r.State != 1 && r.Len == 3 && r.First == 1) == 2, $"step {step}: {string.Join(' ', stepRows.Select(r => $"[{r.State}:{r.Len}@{r.First}]"))}");
        }
        Assert.Equal(5, ChunksOf(fix, 1).Count);   // all five chunks ran in five steps: one per step, whatever else arrived
        DriveUntilIdle(fix.Scheduler);
        Assert.Equal(2, (await lng.Completion.WaitAsync(TimeSpan.FromSeconds(20))).GeneratedTokenCount);
        foreach (var h in shorts) Assert.Equal(1, (await h.Completion.WaitAsync(TimeSpan.FromSeconds(20))).GeneratedTokenCount);
    }

    /// <summary>Whatever the arrival timing, a request's token stream is what it is alone (chunk boundaries depend only on its own prompt).</summary>
    [Fact]
    public async Task ChunkedPrefill_OutputsDoNotDependOnArrivalTiming()
    {
        int[] Run(int shortArrivesAfterSteps)
        {
            using var fix = new RecurrentTestFixture(chunkTokens: 4, emitter: NeverEos);
            var lng = fix.Scheduler.Submit(MakeRequest(promptLen: 37, maxTokens: 6));
            ISchedulerRequest? sh = null;
            for (int i = 0; i < 20; i++)
            {
                if (i == shortArrivesAfterSteps) sh = fix.Scheduler.Submit(MakeRequest(promptLen: 5, maxTokens: 6));
                fix.Scheduler.Step();
            }
            DriveUntilIdle(fix.Scheduler);
            var l = lng.Completion.WaitAsync(TimeSpan.FromSeconds(20)).GetAwaiter().GetResult();
            var s = sh!.Completion.WaitAsync(TimeSpan.FromSeconds(20)).GetAwaiter().GetResult();
            return [.. l.GeneratedTokenIds.ToArray(), -1, .. s.GeneratedTokenIds.ToArray()];
        }
        var solo = Run(shortArrivesAfterSteps: 19);   // arrives after the long prompt finished
        foreach (int when in new[] { 0, 1, 3, 6 }) Assert.Equal(solo, Run(when));
        await Task.CompletedTask;
    }
}
