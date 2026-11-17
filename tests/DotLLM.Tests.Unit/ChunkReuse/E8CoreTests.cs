using ChunkKvLab;
using DotLLM.ChunkReuse;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>
/// E8 harness checks on the synthetic tiny model (F32, CPU): rows stored under an OLD prefix, moved under a NEW one, are exact
/// when the prefix is unchanged, wrong when it changed (naive), and exact again when every reused token is recomputed. A
/// deliberately wrong shift must be caught (control), and stored rows must be de-rotated to position zero.
/// </summary>
public sealed class E8CoreTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-e8-" + Guid.NewGuid().ToString("N"));
    private readonly ITestOutputHelper _output;

    public E8CoreTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_scratch);
    }

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); }
        catch (IOException) { /* a still-mapped file on Windows */ }
        catch (UnauthorizedAccessException) { }
    }

    private LabModel Load()
    {
        string path = Path.Combine(_scratch, "qwen3.gguf");
        File.WriteAllBytes(path, SyntheticDenseGguf.Build("qwen3"));
        return LabModel.Load(path, 1);
    }

    private static readonly int[] OldPrefix = [4, 9, 21, 33, 2, 17];
    private static readonly int[] NewPrefixSameLength = [40, 12, 6, 29, 8, 25];
    private static readonly int[] NewPrefixLonger = [40, 12, 6, 29, 8, 25, 14, 31, 3];
    private static readonly int[][] Chunks = [[3, 17, 5, 29, 11, 40, 22], [8, 22, 1, 35, 19], [12, 7, 44, 2, 19, 26]];
    private static readonly int[] Query = [9, 14, 38];
    private static readonly int[] Continuation = [20, 11, 36, 7];

    private static E8Case Case(int[] newPrefix) => new("t", OldPrefix, newPrefix, Chunks, Query, Continuation, 2);

    private static E8Arm Find(IReadOnlyList<E8Arm> arms, string arm, int pct) => arms.Single(a => a.Arm == arm && a.Pct == pct);

    [Fact]
    public void UnchangedPrefix_NaiveEqualsFullPrefill()
    {
        using LabModel lab = Load();
        IReadOnlyList<E8Arm> arms = E8Core.Run(lab, Case(OldPrefix), ["naive"], [0], seed: 1);
        E4Command.Eval e = Find(arms, "naive", 0).Eval;
        _output.WriteLine($"control: KL {e.KlCont:E3}, mask NLL {e.MaskNll:F6}");
        Assert.True(e.KlCont < 1e-6, $"unchanged-prefix control differs from full prefill: KL {e.KlCont}");
        Assert.Equal(1.0, e.Top1Cont);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ChangedPrefix_NaiveIsWrong_AndFullRecomputeIsExact(bool longer)
    {
        using LabModel lab = Load();
        E8Case c = Case(longer ? NewPrefixLonger : NewPrefixSameLength);
        IReadOnlyList<E8Arm> arms = E8Core.Run(lab, c, ["naive", "chunk_starts"], [0, 100], seed: 1);
        double naive = Find(arms, "naive", 0).Eval.KlCont;
        double all = Find(arms, "chunk_starts", 100).Eval.KlCont;
        _output.WriteLine($"naive KL {naive:E3}; all-selected KL {all:E3}");
        Assert.True(naive > 1e-4, $"fixture cannot discriminate: naive KL {naive}");
        Assert.True(all < 1e-5, $"selecting every reused token must equal full prefill: KL {all}");
        Assert.Equal(Chunks.Sum(x => x.Length), Find(arms, "chunk_starts", 100).Selected);
    }

    [Fact]
    public void WrongShift_IsDetectedByTheControl()
    {
        using LabModel lab = Load();
        double good = Find(E8Core.Run(lab, Case(OldPrefix), ["naive"], [0], seed: 1), "naive", 0).Eval.KlCont;
        double bad = Find(E8Core.Run(lab, Case(OldPrefix), ["naive"], [0], seed: 1, shiftError: 1), "naive", 0).Eval.KlCont;
        _output.WriteLine($"correct shift KL {good:E3}; shift off by one KL {bad:E3}");
        Assert.True(good < 1e-6);
        Assert.True(bad > 1e-4, $"a one-position shift error was not detected: KL {bad}");
    }

    [Fact]
    public void ExactMatch_IsAgainstTheFullPrefillGreedyOutput_NotTheRecordedTurn()
    {
        using LabModel lab = Load();
        // The recorded continuation is arbitrary: the reference must be what a full prefill generates, and an unchanged-prefix
        // control must reproduce it exactly.
        E8Result ok = E8Core.Run(lab, Case(OldPrefix), ["naive"], [0], seed: 1, generateReference: true, maxReference: 6);
        Assert.NotEmpty(ok.RefContinuation);
        Assert.False(ok.RefContinuation.AsSpan().SequenceEqual(Continuation), "fixture: the reference equals the arbitrary recorded turn");
        Assert.False(ok.RefMatchesRecorded);
        // The reference is self-consistent: teacher-forced on itself, the full prefill's argmax reproduces every reference token.
        Assert.True(Find(ok, "full", 100).Eval.MaskEm);
        Assert.Equal(ok.RefContinuation.Length, Find(ok, "full", 100).Eval.GreedyRun);
        E4Command.Eval control = Find(ok, "naive", 0).Eval;
        Assert.True(control.MaskEm, "unchanged-prefix naive must reproduce the full-prefill greedy output on the mask");
        Assert.Equal(1.0, control.Top1Mask);
        // Failing control: a wrong shift must flip at least one reference token on the mask (EM 0) or at least blow up the KL.
        E4Command.Eval bad = Find(E8Core.Run(lab, Case(OldPrefix), ["naive"], [0], seed: 1, shiftError: 1, generateReference: true, maxReference: 6), "naive", 0).Eval;
        _output.WriteLine($"shift error: EM {bad.MaskEm}, mask top-1 {bad.Top1Mask:F2}, KL mask {bad.KlMask:E3}");
        Assert.True(!bad.MaskEm || bad.KlMask > 1e-4, "a mis-shifted reuse is indistinguishable from exact on the reference-based EM");
    }

    [Fact]
    public void RandomArm_RunsThreeConsecutiveSeeds_AndSplitIsTheBatchingNoiseFloor()
    {
        using LabModel lab = Load();
        E8Result r = E8Core.Run(lab, Case(NewPrefixLonger), ["random", "split"], [50], seed: 5);
        Assert.Equal([5, 6, 7], r.Where(a => a.Arm == "random").Select(a => a.Seed).OrderBy(x => x));
        E8Arm split = r.Single(a => a.Arm == "split");
        Assert.True(split.Eval.KlCont < 1e-6, $"a different prefill split changed the output: KL {split.Eval.KlCont}");
    }

    [Fact]
    public void StoredRows_AreDeRotatedToPositionZero()
    {
        using LabModel lab = Load();
        E8Case c = Case(NewPrefixLonger);
        ChunkKvEntry[] stored = E8Core.StoreFromOldContext(lab, c);
        var encoder = new ChunkEncoder(lab.Fingerprint);
        // Layer 0 keys depend only on the token itself (no attention before them), so de-rotated stored keys equal the keys of the
        // chunk encoded alone at position zero. A wrong sign or a missing de-rotation (old start != 0) breaks this.
        for (int i = 0; i < Chunks.Length; i++)
        {
            ChunkKvEntry alone = encoder.Encode(lab.Model, Chunks[i]);
            Assert.Equal(Chunks[i], stored[i].TokenIds);
            float max = alone.KeysPerLayer[0].Zip(stored[i].KeysPerLayer[0], (a, b) => Math.Abs(a - b)).Max();
            Assert.True(max < 1e-4f, $"chunk {i} layer-0 keys differ from the isolated encode by {max}");
        }
        ChunkKvEntry[] wrong = E8Core.StoreFromOldContext(lab, c, shiftError: 1);
        float wrongMax = encoder.Encode(lab.Model, Chunks[1]).KeysPerLayer[0].Zip(wrong[1].KeysPerLayer[0], (a, b) => Math.Abs(a - b)).Max();
        Assert.True(wrongMax > 1e-3f, "the mis-rotated rows were not distinguishable from the correct ones");
    }
}
