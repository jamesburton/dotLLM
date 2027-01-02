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

    [Fact]
    public async Task ChunkedPrefill_ExplicitCap_OverridesTheHostChunk()
    {
        using var fix = new RecurrentTestFixture(chunkTokens: 8, emitter: NeverEos,
            options: new ContinuousBatchSchedulerOptions { MaxPrefillTokensPerStep = 3 });
        var h = fix.Scheduler.Submit(MakeRequest(promptLen: 8, maxTokens: 2));
        DriveUntilIdle(fix.Scheduler);
        await h.Completion.WaitAsync(TimeSpan.FromSeconds(20));
        Assert.Equal(new[] { 3, 3, 2 }, ChunksOf(fix, 1).Select(r => r.Len).ToArray());
    }
}
