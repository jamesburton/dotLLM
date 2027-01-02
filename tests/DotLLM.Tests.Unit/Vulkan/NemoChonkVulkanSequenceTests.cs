using DotLLM.Core.Tensors;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Engine.Scheduler;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.Bpe;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Per-sequence state of the nemochonk Vulkan host (#2571) on the tiny PARITY file (indexer top_k 8, so the 40-token streams are sparse from position 8):
/// (a) two sequences with different prompts, advanced interleaved through <see cref="IModel.ForwardBatch"/> on their own (KV handle, state) pairs, produce BIT-identical logits to
/// each running alone on the model-owned path (the unchanged single-stream path) - and the same run with both sharing ONE state container does not (the red arm);
/// (c) a finished sequence's slot is reusable: rewind the handle and reset the state and the next sequence is bit-identical to a fresh run, while skipping the reset is not (red arm);
/// a freed-and-recreated pair is too (the descriptor-cache aliasing trap).
/// </summary>
[Collection("VulkanKernels")]
public sealed class NemoChonkVulkanSequenceTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanSequenceTests(ITestOutputHelper output) => _output = output;

    private sealed class Fx : IDisposable
    {
        public required GgufFile File; public required VulkanDevice Device; public required VulkanNemoChonkTransformerModel Vk; public required int[] A, B;
        public int V => Vk.Config.VocabSize;
        public void Dispose() { Vk.Dispose(); Device.Dispose(); File.Dispose(); }
    }

    private const int Len = 40, P = 24;

    private static string Gq8Path => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_PARITY_GQ8")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-parity-gq8", "nemochonk-tiny-parity-gq8.gguf");

    private static string GroupedPath => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_PARITY_GROUPED")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-parity-grouped", "nemochonk-tiny-parity-grouped.gguf");

    private static Fx Open(bool q8Dense = false, bool grouped = false, string? path = null, int chunk = 512)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        bool explicitPath = path is not null;
        path ??= grouped ? GroupedPath : q8Dense ? Gq8Path : NemoChonkVulkanTests.TinyPath;
        Skip.IfNot(System.IO.File.Exists(path), $"tiny nemochonk parity file not generated ({path})");
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir(), new NemoChonkVulkanOptions(NemoChonkVkActivation.F16, chunk, AllowF32Weights: true));
        if (explicitPath)
        {
            // A file with no tokenizer / corpus beside it (the mixed-quant fixture): two seeded random id streams.
            var ra = NemoChonkVulkanQuantModelTests.Ids(Len, vk.Config.VocabSize); var rb = new int[Len]; rb[0] = 1;
            var rng = new Random(7); for (int i = 1; i < Len; i++) rb[i] = rng.Next(vk.Config.VocabSize);
            return new Fx { File = file, Device = dev, Vk = vk, A = ra, B = rb };
        }
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        int[] enc = tok.Encode(System.IO.File.ReadAllText(Path.Combine(Path.GetDirectoryName(NemoChonkVulkanTests.TinyPath)!, "tiny-corpus.txt")));
        int skip = enc[0] == 1 ? 1 : 0, n = enc.Length - skip;
        var a = new int[Len]; var b = new int[Len]; a[0] = 1; b[0] = 1;
        for (int i = 1; i < Len; i++) { a[i] = enc[skip + (i - 1) % n]; b[i] = enc[skip + (i * 7 + 11) % n]; }   // different content, different prefill/decode split below
        return new Fx { File = file, Device = dev, Vk = vk, A = a, B = b };
    }

    /// <summary>The stream alone on the model-owned state (the unchanged single-stream path): the prefill's last row, then one row per teacher-forced decode token.</summary>
    private static float[][] Solo(Fx f, int[] ids, int prefill)
    {
        f.Vk.ResetSequenceState();
        var rows = new List<float[]>();
        using (var r = f.Vk.Forward(ids.AsSpan(0, prefill), Enumerable.Range(0, prefill).ToArray(), -1, null, lastTokenLogitsOnly: true)) rows.Add(NemoChonkVulkanTests.Rows(r, 1, f.V));
        for (int t = prefill; t < ids.Length; t++)
            using (var r = f.Vk.Forward([ids[t]], [t], -1, null, lastTokenLogitsOnly: true)) rows.Add(NemoChonkVulkanTests.Rows(r, 1, f.V));
        f.Vk.ResetSequenceState();
        return [.. rows];
    }

    /// <summary>The streams advanced interleaved through ForwardBatch, each on its own (handle, state) pair from <paramref name="pairs"/> (a pair may be shared between streams on purpose).</summary>
    private static float[][][] Interleaved(Fx f, int[][] ids, int[] prefill, (IKvCache Kv, IRecurrentSequenceState St)[] pairs)
    {
        int S = ids.Length;
        var rows = Enumerable.Range(0, S).Select(_ => new List<float[]>()).ToArray();
        var reqs = new List<SequenceForwardRequest>();
        for (int s = 0; s < S; s++)
            reqs.Add(new SequenceForwardRequest { TokenIds = ids[s].AsMemory(0, prefill[s]), Positions = Enumerable.Range(0, prefill[s]).ToArray(), KvCache = pairs[s].Kv, SsmState = pairs[s].St as ISsmState, LastTokenLogitsOnly = true });
        var res = ((IModel)f.Vk).ForwardBatch(reqs, -1);
        for (int s = 0; s < S; s++) { rows[s].Add(NemoChonkVulkanTests.Rows(res[s], 1, f.V)); res[s].Dispose(); }
        int steps = ids.Max(a => a.Length) - prefill.Min();
        for (int step = 0; step < steps; step++)
        {
            reqs.Clear();
            var live = new List<int>();
            for (int s = 0; s < S; s++)
            {
                int t = prefill[s] + step;
                if (t >= ids[s].Length) continue;
                live.Add(s);
                reqs.Add(new SequenceForwardRequest { TokenIds = ids[s].AsMemory(t, 1), Positions = new[] { t }, KvCache = pairs[s].Kv, SsmState = pairs[s].St as ISsmState, LastTokenLogitsOnly = true });
            }
            if (reqs.Count == 0) break;
            res = ((IModel)f.Vk).ForwardBatch(reqs, -1);
            for (int j = 0; j < live.Count; j++) { rows[live[j]].Add(NemoChonkVulkanTests.Rows(res[j], 1, f.V)); res[j].Dispose(); }
        }
        return rows.Select(r => r.ToArray()).ToArray();
    }

    private static (IKvCache Kv, IRecurrentSequenceState St) NewPair(Fx f) => (f.Vk.CreateKvCacheHandle(4096), f.Vk.CreateSequenceState()!);

    private static int FirstDifference(float[][] a, float[][] b)
    {
        for (int r = 0; r < Math.Min(a.Length, b.Length); r++) if (!a[r].AsSpan().SequenceEqual(b[r])) return r;
        return a.Length == b.Length ? -1 : Math.Min(a.Length, b.Length);
    }

    [SkippableFact]
    public void TwoSequences_InterleavedOnOwnState_AreBitIdenticalToEachAlone()
    {
        using var f = Open();
        int pa = P, pb = 17;   // different prompt lengths: the two rows sit at different positions every step
        var soloA = Solo(f, f.A, pa); var soloB = Solo(f, f.B, pb);
        var pairs = new[] { NewPair(f), NewPair(f) };
        try
        {
            var got = Interleaved(f, [f.A, f.B], [pa, pb], pairs);
            Assert.Equal(-1, FirstDifference(soloA, got[0]));
            Assert.Equal(-1, FirstDifference(soloB, got[1]));
            _output.WriteLine($"rows per stream {got[0].Length}/{got[1].Length}: bit-identical to the model-owned single-stream path");
        }
        finally { foreach (var (k, s) in pairs) { k.Dispose(); s.Dispose(); } }
        // the model-owned path is untouched by the threaded runs
        Assert.Equal(-1, FirstDifference(soloA, Solo(f, f.A, pa)));
    }

    /// <summary>RED ARM of (a): the same interleaved run with both streams on ONE state container is contaminated and must differ from each stream alone.</summary>
    [SkippableFact]
    public void TwoSequences_SharingOneStateContainer_AreContaminated()
    {
        using var f = Open();
        int pa = P, pb = 17;
        var soloA = Solo(f, f.A, pa); var soloB = Solo(f, f.B, pb);
        var shared = f.Vk.CreateSequenceState()!;
        var kA = f.Vk.CreateKvCacheHandle(4096); var kB = f.Vk.CreateKvCacheHandle(4096);
        try
        {
            var got = Interleaved(f, [f.A, f.B], [pa, pb], [(kA, shared), (kB, shared)]);
            int dA = FirstDifference(soloA, got[0]), dB = FirstDifference(soloB, got[1]);
            _output.WriteLine($"shared state: first differing row A {dA}, B {dB}");
            Assert.True(dA >= 0 && dB >= 0, "a shared state container must contaminate both streams (the test can fail)");
        }
        finally { kA.Dispose(); kB.Dispose(); shared.Dispose(); }
    }

    /// <summary>
    /// (c): a finished sequence's (KV handle, state) pair goes back to the model's pool and the next request takes it: the pool count proves the reuse, and the next sequence is
    /// bit-identical to a fresh run (the state was re-zeroed, the KV rewound), also after a second recycle.
    /// </summary>
    [SkippableFact]
    public void FinishedPair_IsPooled_AndTheNextSequenceIsClean()
    {
        using var f = Open();
        var soloB = Solo(f, f.B, 17);
        var (kv, st) = NewPair(f);
        Interleaved(f, [f.A], [P], [(kv, st)]);   // sequence A runs to its end
        kv.Dispose(); st.Dispose();
        Assert.Equal((1, 1), f.Vk.PooledSets);
        for (int round = 0; round < 2; round++)
        {
            var (kv2, st2) = NewPair(f);
            try
            {
                Assert.Equal((0, 0), f.Vk.PooledSets);   // both came from the pool
                Assert.Equal(-1, FirstDifference(soloB, Interleaved(f, [f.B], [17], [(kv2, st2)])[0]));
            }
            finally { kv2.Dispose(); st2.Dispose(); }
            Assert.Equal((1, 1), f.Vk.PooledSets);
        }
    }

    /// <summary>RED ARM of (c): a pooled recurrent state handed out WITHOUT re-zeroing (the SeqPoolSkipRezero mutant) leaks the previous sequence into the next.</summary>
    [SkippableFact]
    public void PooledState_WithoutRezero_LeaksThePreviousSequence()
    {
        using var f = Open();
        var soloB = Solo(f, f.B, 17);
        var (kv, st) = NewPair(f);
        Interleaved(f, [f.A], [P], [(kv, st)]);
        kv.Dispose(); st.Dispose();
        f.Vk.Mutant = NemoChonkVkMutant.SeqPoolSkipRezero;
        var (kv2, st2) = NewPair(f);
        try
        {
            f.Vk.Mutant = NemoChonkVkMutant.None;
            Assert.True(FirstDifference(soloB, Interleaved(f, [f.B], [17], [(kv2, st2)])[0]) >= 0, "a dirty pooled state must change the next sequence's logits (the test can fail)");
        }
        finally { f.Vk.Mutant = NemoChonkVkMutant.None; kv2.Dispose(); st2.Dispose(); }
    }

    [SkippableFact]
    public void SequenceState_BytesAreWhatTheSetHolds()
    {
        using var f = Open();
        var (kv, st) = NewPair(f);
        try
        {
            Interleaved(f, [f.A], [P], [(kv, st)]);
            long held = VulkanNemoChonkTransformerModel.HeldBytes(kv, st);
            _output.WriteLine($"held after a {Len}-token sequence: {held} B; predicted at ctx 1024: {f.Vk.SequenceStateBytes(1024)} B");
            Assert.Equal(f.Vk.SequenceStateBytes(1024), held);   // exact: the initial capacity is 1024 tokens
        }
        finally { kv.Dispose(); st.Dispose(); }
    }

    /// <summary>
    /// The slot count and the admission of a new state / KV growth follow ONE rule: against a free-bytes reading F the slot count is floor((F - reserve) / per-sequence bytes)
    /// (clamped to 1..cap) and an allocation is admitted exactly when it fits in F - reserve; with NO reading it is one slot and allocations are admitted (the allocation is the check),
    /// so the serial path, CLI run/chat and DOTLLM_VK_SCHEDULER=0 keep working instead of refusing every request.
    /// </summary>
    [SkippableFact]
    public void Admission_AndSlotCount_FollowOneRule_AlsoWithoutAReading()
    {
        using var f = Open();
        long per = f.Vk.SequenceStateBytes(1024), reserve = DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DeviceMemoryBudget.ReserveEnvVar));
        try
        {
            f.Vk.FreeBytesProbe = () => reserve + 3 * per + per / 2;
            Assert.Equal(3, f.Vk.AdmissibleSequences(1024, 8));
            Assert.Equal(2, f.Vk.AdmissibleSequences(1024, 2));              // the cap
            f.Vk.FreeBytesProbe = () => reserve + per / 4;
            Assert.Equal(1, f.Vk.AdmissibleSequences(1024, 8));              // never below one
            f.Vk.FreeBytesProbe = () => reserve + 100 * per;
            Assert.Equal(8, f.Vk.AdmissibleSequences(1024, 8));
            // the same reading decides the admission: too little free -> a clean refusal, enough -> created
            f.Vk.FreeBytesProbe = () => reserve + 1;
            Assert.Throws<InvalidOperationException>(() => f.Vk.CreateSequenceState());
            f.Vk.FreeBytesProbe = () => reserve + per;
            f.Vk.CreateSequenceState()!.Dispose();
            // no reading: one slot, and everything is admitted
            f.Vk.FreeBytesProbe = () => null;
            Assert.Equal(1, f.Vk.AdmissibleSequences(1024, 8));
            var (kv, st) = NewPair(f);
            try { Interleaved(f, [f.A], [P], [(kv, st)]); Assert.True(VulkanNemoChonkTransformerModel.HeldBytes(kv, st) > 0); }
            finally { kv.Dispose(); st.Dispose(); }
        }
        finally { f.Vk.FreeBytesProbe = null; }
    }

    /// <summary>--ctx-size bounds every stream: KV growth stops at the served context and at the handle's own max length (no doubling overshoot), and the slot size follows the served context.</summary>
    [SkippableFact]
    public void ServedContext_BoundsEveryStream_AndTheSlotSize()
    {
        using var f = Open();
        Skip.If(f.Vk.NativeMaxSequenceLength < 3100, "the tiny fixture's window is below 3100 tokens");
        long nativeBytes = f.Vk.SequenceStateBytes(int.MaxValue);
        f.Vk.LimitContextLength(3000);
        Assert.Equal(3000, f.Vk.Config.MaxSequenceLength);
        Assert.Equal(f.Vk.SequenceStateBytes(3000), f.Vk.SequenceStateBytes(int.MaxValue));   // the slot size follows the served context
        Assert.True(nativeBytes > f.Vk.SequenceStateBytes(3000));
        var h = f.Vk.CreateKvCacheHandle(int.MaxValue);
        var small = f.Vk.CreateKvCacheHandle(1500);
        try
        {
            Assert.Equal(1024, f.Vk.GrowForTest(h, 1));
            Assert.Equal(2048, f.Vk.GrowForTest(h, 1025));
            Assert.Equal(3000, f.Vk.GrowForTest(h, 2049));                                      // not 4096: the doubling stops at the served context
            Assert.Throws<ArgumentOutOfRangeException>(() => f.Vk.GrowForTest(h, 3001));
            Assert.Equal(1024, f.Vk.GrowForTest(small, 1000));
            Assert.Equal(1500, f.Vk.GrowForTest(small, 1025));                                  // the handle's own max length bounds it below the served context
            Assert.Throws<ArgumentOutOfRangeException>(() => f.Vk.GrowForTest(small, 1501));
        }
        finally { h.Dispose(); small.Dispose(); }
    }

    private static int[] Derived(int[] src, int mul, int add) { var r = new int[src.Length]; r[0] = 1; for (int i = 1; i < r.Length; i++) r[i] = src[1 + (i * mul + add) % (src.Length - 1)]; return r; }

    /// <summary>
    /// (b) Stage 2: four sequences (prompts of 24 / 17 / 5 / 9 tokens: rows that attend densely, rows that take the indexer, at four different positions every step) decoded as ONE
    /// batched forward per step equal each sequence's single-row forward BIT for bit: the batched rows run the same kernels on the same data; the row-independent stages just
    /// see more rows. <c>BatchedForwards</c> proves the batched path ran (it is not the serial fallback).
    /// </summary>
    [SkippableFact]
    public void BatchedDecodeRows_AreBitIdenticalToSingleRows()
    {
        using var f = Open();
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = [P, 17, 5, 9];
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            long before = f.Vk.BatchedForwards;
            var got = Interleaved(f, ids, pre, pairs);
            long batched = f.Vk.BatchedForwards - before;
            _output.WriteLine($"batched forwards {batched}, rows {f.Vk.BatchedRows}");
            Assert.True(batched >= Len - P, "the decode steps must run through the batched forward");
            for (int s = 0; s < ids.Length; s++) Assert.Equal(-1, FirstDifference(solo[s], got[s]));
        }
        finally { foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>
    /// (b) on Q8_0 dense projections (the shipped weight type; the parity file above keeps them F32): the batched rows take the multi-column Q8_0 GEMV tile where a single row takes the
    /// one-column kernel. Measures how close the two are; the criterion is bit identity, and a departure is reported with its KL and argmax agreement.
    /// </summary>
    [SkippableFact]
    public void BatchedDecodeRows_Q8Dense_MatchSingleRows()
    {
        using var f = Open(q8Dense: true);
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE") is not null, "the auto decision is under test");
        Assert.True(f.Vk.BatchDecode, "a Q8_0 / F32 file batches by default");
        Assert.Null(f.Vk.BatchDecodeDecision);
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = [P, 17, 5, 9];
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            long before = f.Vk.BatchedForwards;
            var got = Interleaved(f, ids, pre, pairs);
            Assert.True(f.Vk.BatchedForwards > before);
            int diff = 0, rows = 0, flips = 0; double maxKl = 0;
            for (int s = 0; s < ids.Length; s++)
                for (int r = 0; r < solo[s].Length; r++)
                {
                    rows++;
                    if (!solo[s][r].AsSpan().SequenceEqual(got[s][r])) diff++;
                    maxKl = Math.Max(maxKl, NemoChonkVulkanTests.Kl(solo[s][r], got[s][r]));
                    if (NemoChonkVulkanTests.Argmax(solo[s][r]) != NemoChonkVulkanTests.Argmax(got[s][r])) flips++;
                }
            _output.WriteLine($"Q8 dense: {diff}/{rows} rows differ bitwise, max KL {maxKl:E2}, argmax flips {flips}");
            Assert.Equal(0, diff);
        }
        finally { foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>
    /// Batched decode rows never take the grouped expert GEMM (another summation order: a row's logits would depend on its batch mates). With the grouped threshold forced down to 4 routed
    /// rows, a single 4-row chunk takes it (the control: the seam works) and the batched decode forward still does not.
    /// </summary>
    [SkippableFact]
    public void BatchedDecodeRows_StayOnThePerRowExpertKernels()
    {
        using var f = Open(grouped: true);
        f.Vk.GroupedMinRowsOverride = 4;
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            int[] pre = [P, 17, 12, 9];
            var reqs = new List<SequenceForwardRequest>();
            for (int s = 0; s < 4; s++)
                reqs.Add(new SequenceForwardRequest { TokenIds = ids[s].AsMemory(0, pre[s]), Positions = Enumerable.Range(0, pre[s]).ToArray(), KvCache = pairs[s].Item1, SsmState = pairs[s].Item2 as ISsmState, LastTokenLogitsOnly = true });
            foreach (var t in ((IModel)f.Vk).ForwardBatch(reqs, -1)) t.Dispose();
            reqs.Clear();
            for (int s = 0; s < 4; s++)
                reqs.Add(new SequenceForwardRequest { TokenIds = ids[s].AsMemory(pre[s], 1), Positions = new[] { pre[s] }, KvCache = pairs[s].Item1, SsmState = pairs[s].Item2 as ISsmState, LastTokenLogitsOnly = true });
            long before = f.Vk.BatchedForwards;
            foreach (var t in ((IModel)f.Vk).ForwardBatch(reqs, -1)) t.Dispose();
            Assert.Equal(before + 1, f.Vk.BatchedForwards);
            Assert.Equal(0, f.Vk.GroupedChunksLastForward);   // the batched decode step took no grouped chunk
            f.Vk.ResetSequenceState();
            using (f.Vk.Forward(f.A.AsSpan(0, 8), Enumerable.Range(0, 8).ToArray(), -1, null, lastTokenLogitsOnly: true)) { }
            Assert.True(f.Vk.GroupedChunksLastForward > 0, "control: an 8-row chunk takes the grouped path at this threshold");
        }
        finally { f.Vk.GroupedMinRowsOverride = null; foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    private static SequenceForwardRequest Dec(int[] ids, int t, (IKvCache Kv, IRecurrentSequenceState St) p)
        => new() { TokenIds = ids.AsMemory(t, 1), Positions = new[] { t }, KvCache = p.Kv, SsmState = p.St as ISsmState, LastTokenLogitsOnly = true };

    private static void Prefill(Fx f, int[][] ids, int[] pre, (IKvCache Kv, IRecurrentSequenceState St)[] pairs)
    {
        for (int s = 0; s < ids.Length; s++)
            using (f.Vk.Forward(ids[s].AsSpan(0, pre[s]), Enumerable.Range(0, pre[s]).ToArray(), -1, pairs[s].Kv, pairs[s].St as ISsmState)) { }
    }

    private static float[] Row(Fx f, ITensor t) => NemoChonkVulkanTests.Rows(t, 1, f.V);

    /// <summary>
    /// Fault isolation (#2571 review): in a 4-row batched decode step one row's logits overflow (InjectNonFiniteRow). Only that row fails (its error is set, its result is null); the other
    /// three rows' logits are bit-identical to their solo runs, their counters advanced, and their streams continue on the next step.
    /// </summary>
    [SkippableFact]
    public void BatchedRows_OneRowNonFinite_FailsOnlyThatRow_AndTheOthersContinue()
    {
        using var f = Open();
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = [P, 17, 12, 9];
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            Prefill(f, ids, pre, pairs);
            var errors = new Exception?[4];
            var step0 = f.Vk.ForwardBatchIsolated([.. Enumerable.Range(0, 4).Select(s => Dec(ids[s], pre[s], pairs[s]))], -1, errors);
            Assert.All(errors, e => Assert.Null(e));
            for (int s = 0; s < 4; s++) { Assert.True(solo[s][1].AsSpan().SequenceEqual(Row(f, step0[s]!))); step0[s]!.Dispose(); }

            f.Vk.InjectNonFiniteRow = 1;
            long before = f.Vk.BatchedForwards;
            var step1 = f.Vk.ForwardBatchIsolated([.. Enumerable.Range(0, 4).Select(s => Dec(ids[s], pre[s] + 1, pairs[s]))], -1, errors);
            Assert.Equal(before + 1, f.Vk.BatchedForwards);                   // it was one batched forward
            Assert.Null(f.Vk.InjectNonFiniteRow);                             // the seam fired
            Assert.Contains("non-finite", Assert.IsType<InvalidOperationException>(errors[1]).Message);
            Assert.Null(step1[1]);
            foreach (int s in new[] { 0, 2, 3 })
            {
                Assert.Null(errors[s]);
                Assert.True(solo[s][2].AsSpan().SequenceEqual(Row(f, step1[s]!)), $"row {s} must be untouched by row 1's failure");
                step1[s]!.Dispose();
            }
            for (int s = 0; s < 4; s++) Assert.Equal(pre[s] + 2, pairs[s].Kv.CurrentLength);   // every row that ran advanced, the failing one included (its device state moved)

            // the healthy streams continue (the failing sequence is retired by the caller): a 3-row batched step, still bit-identical to solo
            var live = new[] { 0, 2, 3 };
            var step2 = f.Vk.ForwardBatchIsolated([.. live.Select(s => Dec(ids[s], pre[s] + 2, pairs[s]))], -1, errors);
            Assert.All(errors.Take(3), e => Assert.Null(e));
            for (int j = 0; j < live.Length; j++) { Assert.True(solo[live[j]][3].AsSpan().SequenceEqual(Row(f, step2[j]!))); step2[j]!.Dispose(); }
        }
        finally { f.Vk.InjectNonFiniteRow = null; foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>
    /// Fault isolation, growth: one row crosses its KV capacity (1024 tokens) while the device refuses the growth. Only that row fails, with nothing of its state changed; the others are
    /// bit-identical to solo. Once the growth is admitted the same row proceeds, in ONE batched step with rows at different KV capacities (1024 / 2048), still bit-identical to solo.
    /// </summary>
    [SkippableFact]
    public void BatchedRows_OneGrowthRefused_FailsOnlyThatRow_ThenRowsAtDifferentCapacitiesMatchSolo()
    {
        using var f = Open();
        Skip.If(f.Vk.NativeMaxSequenceLength < 1100, "the tiny fixture's window is below 1100 tokens");
        int[] Long(int n, int mul, int add) { var r = new int[n]; r[0] = 1; for (int i = 1; i < n; i++) r[i] = f.A[1 + (i * mul + add) % (Len - 1)]; return r; }
        int[][] ids = [Long(1040, 5, 3), f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = [1023, 17, 12, 9];   // row 0 sits one token below its 1024-token capacity: the next decode step needs 1025
        var solo = new float[4][][];
        for (int s = 0; s < 4; s++)
        {
            f.Vk.ResetSequenceState();
            var rows = new List<float[]>();
            using (var r = f.Vk.Forward(ids[s].AsSpan(0, pre[s]), Enumerable.Range(0, pre[s]).ToArray(), -1, null, lastTokenLogitsOnly: true)) rows.Add(Row(f, r));
            for (int t = pre[s]; t < Math.Min(ids[s].Length, pre[s] + 3); t++) using (var r = f.Vk.Forward([ids[s][t]], [t], -1, null, lastTokenLogitsOnly: true)) rows.Add(Row(f, r));
            solo[s] = [.. rows];
        }
        f.Vk.ResetSequenceState();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            Prefill(f, ids, pre, pairs);
            var errors = new Exception?[4];
            // step 0: all four rows decode at positions 1023 / 17 / 12 / 9: row 0 fills its capacity exactly (needs 1024)
            var r0 = f.Vk.ForwardBatchIsolated([.. Enumerable.Range(0, 4).Select(s => Dec(ids[s], pre[s], pairs[s]))], -1, errors);
            Assert.All(errors, e => Assert.Null(e));
            for (int s = 0; s < 4; s++) { Assert.True(solo[s][1].AsSpan().SequenceEqual(Row(f, r0[s]!))); r0[s]!.Dispose(); }

            // step 1: row 0 needs 1025 tokens: the growth is refused
            VulkanKvCache.GrowthAdmissionOverride = (_, _) => false;
            IReadOnlyList<ITensor?> r1;
            try { r1 = f.Vk.ForwardBatchIsolated([.. Enumerable.Range(0, 4).Select(s => Dec(ids[s], pre[s] + 1, pairs[s]))], -1, errors); }
            finally { VulkanKvCache.GrowthAdmissionOverride = null; }
            Assert.IsType<InvalidOperationException>(errors[0]);
            Assert.Null(r1[0]);
            Assert.Equal(pre[0] + 1, pairs[0].Kv.CurrentLength);                  // the refused row's state did not move
            for (int s = 1; s < 4; s++)
            {
                Assert.Null(errors[s]);
                Assert.True(solo[s][2].AsSpan().SequenceEqual(Row(f, r1[s]!)), $"row {s} must be untouched by row 0's refused growth");
                r1[s]!.Dispose();
            }

            // step 2: admitted now. Row 0 retries its token (grows to 2048), rows 1..3 take their next: one batched step over capacities 2048 / 1024 / 1024 / 1024
            long before = f.Vk.BatchedForwards;
            var r2 = f.Vk.ForwardBatchIsolated([Dec(ids[0], pre[0] + 1, pairs[0]), .. Enumerable.Range(1, 3).Select(s => Dec(ids[s], pre[s] + 2, pairs[s]))], -1, errors);
            Assert.All(errors.Take(4), e => Assert.Null(e));
            Assert.Equal(before + 1, f.Vk.BatchedForwards);
            Assert.True(solo[0][2].AsSpan().SequenceEqual(Row(f, r2[0]!)), "the retried row 0 (capacity grown to 2048) must equal its solo run");
            for (int s = 1; s < 4; s++) { Assert.True(solo[s][3].AsSpan().SequenceEqual(Row(f, r2[s]!))); }
            foreach (var t in r2) t?.Dispose();
        }
        finally { VulkanKvCache.GrowthAdmissionOverride = null; foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>
    /// With DOTLLM_NEMOCHONK_VK_DENSE_GEMM_MIN_T forced to 2, a B-row chunk would reach the coopmat dense GEMM while a solo row stays on the GEMV (another summation order): the batched
    /// rows must not take it, and stay bit-identical. Control: a plain 8-row chunk does take the GEMM at that threshold.
    /// </summary>
    [SkippableFact]
    public void BatchedRows_DoNotTakeTheDenseGemm()
    {
        using var f = Open(q8Dense: true);
        f.Vk.DenseGemmMinTokensOverride = 2;
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = [P, 17, 12, 9];
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();   // prefill and solo rows at the default threshold; only the batched decode steps run with it lowered
            Prefill(f, ids, pre, pairs);
            f.Vk.DenseGemmMinTokensOverride = 2;
            var errors = new Exception?[4];
            f.Vk.ForwardBatchIsolated([.. Enumerable.Range(0, 4).Select(s => Dec(ids[s], pre[s], pairs[s]))], -1, errors).ToList().ForEach(t => t?.Dispose());
            Assert.Equal(0, f.Vk.DenseGemmCallsLastForward);
            var step = f.Vk.ForwardBatchIsolated([.. Enumerable.Range(0, 4).Select(s => Dec(ids[s], pre[s] + 1, pairs[s]))], -1, errors);
            Assert.Equal(0, f.Vk.DenseGemmCallsLastForward);
            for (int s = 0; s < 4; s++) { Assert.True(solo[s][2].AsSpan().SequenceEqual(Row(f, step[s]!))); step[s]!.Dispose(); }
            f.Vk.ResetSequenceState();
            using (f.Vk.Forward(f.A.AsSpan(0, 8), Enumerable.Range(0, 8).ToArray(), -1, null, lastTokenLogitsOnly: true)) { }
            Skip.IfNot(f.Vk.DenseGemmCallsLastForward > 0, "no coopmat dense GEMM on this device: the gate has nothing to guard");
        }
        finally { f.Vk.DenseGemmMinTokensOverride = null; foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>The batch never carries more rows than the prefill chunk the activation scratch was sized from: with MaxChunk 3, six decoding sequences run as batches of at most 3.</summary>
    [SkippableFact]
    public void BatchedRows_AreCappedAtThePrefillChunk()
    {
        using var f = Open(chunk: 3);
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1), Derived(f.A, 7, 2), Derived(f.B, 5, 4)];
        int[] pre = [P, 17, 12, 9, 6, 8];
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            Prefill(f, ids, pre, pairs);
            long rows0 = f.Vk.BatchedRows, fwd0 = f.Vk.BatchedForwards;
            var errors = new Exception?[6];
            var got = f.Vk.ForwardBatchIsolated([.. Enumerable.Range(0, 6).Select(s => Dec(ids[s], pre[s], pairs[s]))], -1, errors);
            Assert.All(errors, e => Assert.Null(e));
            Assert.Equal(1, f.Vk.BatchedForwards - fwd0);
            Assert.Equal(3, f.Vk.BatchedRows - rows0);   // three rows batched, the other three ran alone
            for (int s = 0; s < 6; s++) { Assert.True(solo[s][1].AsSpan().SequenceEqual(Row(f, got[s]!))); got[s]!.Dispose(); }
        }
        finally { foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>
    /// (b) on the mixed-quant file: dense projections Q6_K / Q5_K / Q4_K / IQ4_XS / BF16 / Q8_0. The K-quant and IQ4_XS GEMV variants go from one column to eight when rows are batched and are
    /// NOT bit-identical to the single-row kernel (measured: 105 of 109 rows differ bitwise, max |dlogit| 0.31 on this random-weight file, KL 4.8e-5): the criterion here is greedy identity
    /// (no argmax flip) and KL below 1e-3. The shipped MXFP4-Q8_0 file has Q8_0 dense projections, which are bit-identical (<see cref="BatchedDecodeRows_Q8Dense_MatchSingleRows"/>).
    /// </summary>
    [SkippableFact]
    public void BatchedDecodeRows_KQuantDense_ForcedOn_MatchSingleRows_WithinKlAndGreedy()
    {
        Skip.IfNot(System.IO.File.Exists(NemoChonkVulkanQuantModelTests.MixedPath), "mixed-quant nemochonk fixture not generated");
        using var f = Open(path: NemoChonkVulkanQuantModelTests.MixedPath);
        f.Vk.BatchDecode = true;   // what DOTLLM_NEMOCHONK_VK_BATCH_DECODE=1 does on such a file
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = [P, 17, 5, 9];
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            long before = f.Vk.BatchedForwards;
            var got = Interleaved(f, ids, pre, pairs);
            Assert.True(f.Vk.BatchedForwards - before >= Len - P);
            int diff = 0, rows = 0; double maxKl = 0;
            int flips = 0; float maxAbs = 0;
            for (int s = 0; s < 4; s++) for (int r = 0; r < solo[s].Length; r++)
            {
                rows++; if (!solo[s][r].AsSpan().SequenceEqual(got[s][r])) diff++;
                maxKl = Math.Max(maxKl, NemoChonkVulkanTests.Kl(solo[s][r], got[s][r]));
                if (NemoChonkVulkanTests.Argmax(solo[s][r]) != NemoChonkVulkanTests.Argmax(got[s][r])) flips++;
                for (int v = 0; v < solo[s][r].Length; v++) maxAbs = Math.Max(maxAbs, Math.Abs(solo[s][r][v] - got[s][r][v]));
            }
            _output.WriteLine($"K-quant dense: {diff}/{rows} rows differ bitwise, max |dlogit| {maxAbs:E2}, max KL {maxKl:E2}, argmax flips {flips}");
            Assert.Equal(0, flips);
            Assert.True(maxKl < 1e-3, $"max KL {maxKl}");
        }
        finally { foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    private static void RunKQuantStreams(Fx f, out int diff, out int rows, out long batched)
    {
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = [P, 17, 5, 9];
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            long before = f.Vk.BatchedForwards;
            var got = Interleaved(f, ids, pre, pairs);
            batched = f.Vk.BatchedForwards - before;
            diff = 0; rows = 0;
            for (int s = 0; s < 4; s++) for (int r = 0; r < solo[s].Length; r++) { rows++; if (!solo[s][r].AsSpan().SequenceEqual(got[s][r])) diff++; }
        }
        finally { foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>
    /// The default decision (#2571): a file with K-quant / IQ dense projections does NOT batch by default (their batched kernels are not bit-identical to the single-row ones), so four
    /// concurrent streams run per-row forwards and are BIT-identical to each alone, and the load-time note names the type. RED ARM: forcing batching on the same file
    /// (<c>BatchDecode = true</c>, i.e. DOTLLM_NEMOCHONK_VK_BATCH_DECODE=1) breaks that identity; a mutant that skips the gate flips the auto decision.
    /// </summary>
    [SkippableFact]
    public void KQuantFile_DefaultsToPerRowForwards_AndStreamsAreBitIdenticalToSolo()
    {
        Skip.IfNot(System.IO.File.Exists(NemoChonkVulkanQuantModelTests.MixedPath), "mixed-quant nemochonk fixture not generated");
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE") is not null, "the auto decision is under test: unset DOTLLM_NEMOCHONK_VK_BATCH_DECODE");
        using (var f = Open(path: NemoChonkVulkanQuantModelTests.MixedPath))
        {
            Assert.False(f.Vk.BatchDecode);
            Assert.NotNull(f.Vk.FirstNonBatchIdenticalProjection());
            Assert.Contains("OFF by default", f.Vk.BatchDecodeDecision);
            Assert.Contains("DOTLLM_NEMOCHONK_VK_BATCH_DECODE=1", f.Vk.BatchDecodeDecision);
            RunKQuantStreams(f, out int diff, out int rows, out long batched);
            _output.WriteLine($"default (auto) on the mixed-quant file: {diff}/{rows} rows differ, batched forwards {batched}");
            Assert.Equal(0, batched);
            Assert.Equal(0, diff);
        }
        using (var f = Open(path: NemoChonkVulkanQuantModelTests.MixedPath))
        {
            f.Vk.BatchDecode = true;
            RunKQuantStreams(f, out int diff, out int rows, out long batched);
            _output.WriteLine($"forced on: {diff}/{rows} rows differ, batched forwards {batched}");
            Assert.True(batched > 0);
            Assert.True(diff > 0, "forcing the batched kernels on a K-quant file must break bit identity (the test can fail)");
        }
        using (var f = Open(path: NemoChonkVulkanQuantModelTests.MixedPath))
        {
            f.Vk.Mutant = NemoChonkVkMutant.SeqAutoTreatAllIdentical;   // the gate skipped: the auto decision flips to "batch"
            Assert.True(f.Vk.BatchDecode, "without the gate the auto decision would batch a K-quant file");
            f.Vk.Mutant = NemoChonkVkMutant.None;
        }
    }

    /// <summary>The environment switch: =1 forces batching on a K-quant file (the note says it is not bit-identical), =0 turns it off on a file that batches by default.</summary>
    [SkippableFact]
    public void BatchDecodeEnvSwitch_ForcesOnAndOff()
    {
        Skip.IfNot(System.IO.File.Exists(NemoChonkVulkanQuantModelTests.MixedPath), "mixed-quant nemochonk fixture not generated");
        string? old = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE");
        try
        {
            Environment.SetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE", "1");
            using (var f = Open(path: NemoChonkVulkanQuantModelTests.MixedPath))
            {
                Assert.True(f.Vk.BatchDecode);
                Assert.Contains("FORCED ON", f.Vk.BatchDecodeDecision);
            }
            Environment.SetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE", "0");
            using (var f = Open(q8Dense: true))
            {
                Assert.False(f.Vk.BatchDecode);
                Assert.Contains("OFF (DOTLLM_NEMOCHONK_VK_BATCH_DECODE=0)", f.Vk.BatchDecodeDecision);
            }
        }
        finally { Environment.SetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE", old); }
    }

    /// <summary>RED ARMS of (b): a per-row state / K-V / position index bug in the batched path changes the logits.</summary>
    [SkippableTheory]
    [InlineData("BatchStateRowShift")]
    [InlineData("BatchKvRowShift")]
    [InlineData("BatchPositionRowShift")]
    public void BatchedDecodeRows_WithAPerRowIndexBug_Differ(string mutantName)
    {
        var mutant = Enum.Parse<NemoChonkVkMutant>(mutantName);
        using var f = Open();
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = [P, 17, 12, 9];   // every row past the dense threshold so the indexer and the attention both see a wrong position
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        f.Vk.Mutant = mutant;
        try
        {
            var got = Interleaved(f, ids, pre, pairs);
            int differing = Enumerable.Range(0, ids.Length).Count(s => FirstDifference(solo[s], got[s]) >= 0);
            _output.WriteLine($"{mutant}: {differing}/{ids.Length} streams differ");
            Assert.True(differing >= 2, $"{mutant} must change the batched rows' logits (the test can fail)");
        }
        finally { f.Vk.Mutant = NemoChonkVkMutant.None; foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>The batched forward off (<c>BatchDecode</c>) is the stage-1 interleaving: same logits, and it really does not batch.</summary>
    [SkippableFact]
    public void BatchDecodeOff_RunsEveryRowAlone_SameLogits()
    {
        using var f = Open();
        int[][] ids = [f.A, f.B];
        int[] pre = [P, 17];
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        f.Vk.BatchDecode = false;
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            long before = f.Vk.BatchedForwards;
            var got = Interleaved(f, ids, pre, pairs);
            Assert.Equal(before, f.Vk.BatchedForwards);
            for (int s = 0; s < ids.Length; s++) Assert.Equal(-1, FirstDifference(solo[s], got[s]));
        }
        finally { f.Vk.BatchDecode = true; foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>
    /// Server path: four concurrent requests through <see cref="ContinuousBatchSchedulerService"/> (no longer clamped to one active sequence) equal the serial
    /// <see cref="TextGenerator"/> greedy tokens, really run concurrently, and release every per-sequence buffer when they finish.
    /// </summary>
    [SkippableFact]
    public async Task Scheduler_ConcurrentRequests_MatchSerialTextGenerator()
    {
        using var f = Open();
        var tok = GgufBpeTokenizerFactory.Load(f.File.Metadata);
        string corpus = System.IO.File.ReadAllText(Path.Combine(Path.GetDirectoryName(NemoChonkVulkanTests.TinyPath)!, "tiny-corpus.txt"));
        string[] prompts = [.. Enumerable.Range(0, 4).Select(i => corpus.Substring(i * 37 % Math.Max(1, corpus.Length - 200), 120 + 13 * i))];
        var opts = new InferenceOptions { Temperature = 0, MaxTokens = 16 };
        Func<DotLLM.Core.Models.ModelConfig, int, IKvCache> factory = (_, size) => f.Vk.CreateKvCacheHandle(size);
        var gen = new TextGenerator(f.Vk, tok, factory, mtpEnabled: false);
        int[][] serial = [.. prompts.Select(p => gen.Generate(p, opts).GeneratedTokenIds)];
        f.Vk.ResetSequenceState();
        Assert.Contains(serial, s => s.Length > 4);

        using var service = new ContinuousBatchSchedulerService(f.Vk, tok, factory, registerTelemetryProviders: false);
        using var cts = new CancellationTokenSource();
        Task loop = service.RunLoopAsync(cts.Token);
        try
        {
            async Task<InferenceResponse[]> Round() => await Task.WhenAll(prompts.Select(p => service.EnqueueAsync(new InferenceRequest { TokenIds = tok.Encode(p), Options = opts }))).WaitAsync(TimeSpan.FromMinutes(2));
            // batching off: the same tokens, and the batched forward is never taken (the control that makes the assertion below mean something)
            f.Vk.BatchDecode = false;
            long off0 = f.Vk.BatchedForwards;
            var unbatched = await Round();
            Assert.Equal(off0, f.Vk.BatchedForwards);
            for (int i = 0; i < prompts.Length; i++) Assert.True(serial[i].AsSpan().SequenceEqual(unbatched[i].GeneratedTokenIds), $"request {i} (batching off) diverged");
            f.Vk.BatchDecode = true;
            long on0 = f.Vk.BatchedForwards;
            var got = await Round();
            Assert.True(f.Vk.BatchedForwards > on0, "the scheduler must carry concurrent decoders through the batched forward");
            for (int i = 0; i < prompts.Length; i++)
                Assert.True(serial[i].AsSpan().SequenceEqual(got[i].GeneratedTokenIds), $"request {i}: scheduler [{string.Join(',', got[i].GeneratedTokenIds)}] != serial [{string.Join(',', serial[i])}]");
            long warm = f.Device.LiveAllocationCount;
            for (int r = 0; r < 2; r++)
            {
                var again = await Round();
                for (int i = 0; i < prompts.Length; i++) Assert.True(serial[i].AsSpan().SequenceEqual(again[i].GeneratedTokenIds), $"round {r} request {i} diverged");
            }
            Assert.Equal(warm, f.Device.LiveAllocationCount);
        }
        finally { cts.Cancel(); try { await loop; } catch (OperationCanceledException) { } }
    }

    /// <summary>
    /// Scheduler-level fault isolation: one of four concurrent decoders gets an overflowing logit row (one-shot seam): exactly that request fails, the other three finish with
    /// the serial generator's tokens. (Before the fix one bad row failed every ready decoder.)
    /// </summary>
    [SkippableFact]
    public async Task Scheduler_OneDecoderOverflows_OnlyThatRequestFails()
    {
        using var f = Open();
        var tok = GgufBpeTokenizerFactory.Load(f.File.Metadata);
        string corpus = System.IO.File.ReadAllText(Path.Combine(Path.GetDirectoryName(NemoChonkVulkanTests.TinyPath)!, "tiny-corpus.txt"));
        string[] prompts = [.. Enumerable.Range(0, 4).Select(i => corpus.Substring(i * 37 % Math.Max(1, corpus.Length - 200), 120 + 13 * i))];
        var opts = new InferenceOptions { Temperature = 0, MaxTokens = 16 };
        Func<DotLLM.Core.Models.ModelConfig, int, IKvCache> factory = (_, size) => f.Vk.CreateKvCacheHandle(size);
        var gen = new TextGenerator(f.Vk, tok, factory, mtpEnabled: false);
        int[][] serial = [.. prompts.Select(p => gen.Generate(p, opts).GeneratedTokenIds)];
        f.Vk.ResetSequenceState();

        using var service = new ContinuousBatchSchedulerService(f.Vk, tok, factory, registerTelemetryProviders: false);
        using var cts = new CancellationTokenSource();
        Task loop = service.RunLoopAsync(cts.Token);
        try
        {
            f.Vk.InjectNonFiniteRow = 1;
            var tasks = prompts.Select(p => service.EnqueueAsync(new InferenceRequest { TokenIds = tok.Encode(p), Options = opts })).ToArray();
            int failed = 0;
            for (int i = 0; i < tasks.Length; i++)
            {
                try
                {
                    var r = await tasks[i].WaitAsync(TimeSpan.FromMinutes(2));
                    Assert.True(serial[i].AsSpan().SequenceEqual(r.GeneratedTokenIds), $"surviving request {i} diverged");
                }
                catch (InvalidOperationException ex) when (ex.Message.Contains("non-finite")) { failed++; }
            }
            Assert.Null(f.Vk.InjectNonFiniteRow);   // the seam fired on a batched step
            Assert.Equal(1, failed);
        }
        finally { f.Vk.InjectNonFiniteRow = null; cts.Cancel(); try { await loop; } catch (OperationCanceledException) { } }
    }

    // ── Batched prefill (#2575): several prompts in one forward ──

    /// <summary>Four prompt lengths, all at least the file's packed-prefill minimum (32 on the tiny parity file, whose top_k 2 x 64 routed-row threshold sets it) and at most the streams' length 40.</summary>
    private static int[] PackableLengths(Fx f) { int m = f.Vk.PrefillBatchMinTokens; Assert.True(m + 4 <= Len, $"packed minimum {m} leaves no room in {Len}-token streams"); return [Len, m + 4, m + 1, m]; }

    private static string K2048Path => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_PARITY_K2048")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-parity-k2048", "nemochonk-tiny-parity-k2048.gguf");

    /// <summary>
    /// Four prompts (each at least the packed-prefill minimum) prefilled in ONE forward, then decoded batched, equal each prompt's solo prefill and decode bit for bit (the tiny file's indexer
    /// top_k is 8, so every segment attends sparsely through the per-segment indexer). <c>BatchedPrefillForwards</c> proves the packed forward ran.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void BatchedPrefill_Segments_AreBitIdenticalToSoloPrefills(bool q8Dense)
    {
        using var f = Open(q8Dense: q8Dense);
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = PackableLengths(f);
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            long before = f.Vk.BatchedPrefillForwards, segs = f.Vk.BatchedPrefillSegments;
            var got = Interleaved(f, ids, pre, pairs);
            Assert.Equal(before + 1, f.Vk.BatchedPrefillForwards);
            Assert.Equal(segs + 4, f.Vk.BatchedPrefillSegments);
            for (int s = 0; s < ids.Length; s++) Assert.Equal(-1, FirstDifference(solo[s], got[s]));
        }
        finally { foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>A prompt below the packed-prefill minimum would take different kernels packed than alone, so it prefills alone beside the packed ones; every stream still equals its solo run.</summary>
    [SkippableFact]
    public void BatchedPrefill_ShortPromptsStayAlone_BesideLongOnes()
    {
        using var f = Open();
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int m = f.Vk.PrefillBatchMinTokens;
        int[] pre = [Len, 5, m + 1, 9];
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            long before = f.Vk.BatchedPrefillSegments;
            var got = Interleaved(f, ids, pre, pairs);
            Assert.Equal(before + 2, f.Vk.BatchedPrefillSegments);   // only the two long prompts were packed
            for (int s = 0; s < ids.Length; s++) Assert.Equal(-1, FirstDifference(solo[s], got[s]));
        }
        finally { foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>The switch off is the #2571 behaviour: every prompt prefills alone, same logits.</summary>
    [SkippableFact]
    public void BatchedPrefill_Off_PrefillsEveryPromptAlone_SameLogits()
    {
        using var f = Open();
        int[][] ids = [f.A, f.B];
        int[] pre = PackableLengths(f)[..2];
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        f.Vk.BatchPrefill = false;
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            long before = f.Vk.BatchedPrefillForwards;
            var got = Interleaved(f, ids, pre, pairs);
            Assert.Equal(before, f.Vk.BatchedPrefillForwards);
            for (int s = 0; s < ids.Length; s++) Assert.Equal(-1, FirstDifference(solo[s], got[s]));
        }
        finally { f.Vk.BatchPrefill = true; foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>RED ARMS of the packed prefill: a per-segment state / K-V / position index bug changes the logits (so the bit-identity test above can fail).</summary>
    [SkippableTheory]
    [InlineData("BatchStateRowShift")]
    [InlineData("BatchKvRowShift")]
    [InlineData("BatchPositionRowShift")]
    public void BatchedPrefill_WithAPerSegmentIndexBug_Differ(string mutantName)
    {
        var mutant = Enum.Parse<NemoChonkVkMutant>(mutantName);
        using var f = Open();
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = PackableLengths(f);
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        f.Vk.Mutant = mutant;
        try
        {
            long before = f.Vk.BatchedPrefillForwards;
            var got = Interleaved(f, ids, pre, pairs);
            Assert.True(f.Vk.BatchedPrefillForwards > before, "the packed prefill must have run");
            int differing = Enumerable.Range(0, ids.Length).Count(s => FirstDifference(solo[s], got[s]) >= 0);
            _output.WriteLine($"{mutant}: {differing}/{ids.Length} streams differ");
            Assert.True(differing >= 1, $"{mutant} must change the packed prefill's logits (the test can fail)");
        }
        finally { f.Vk.Mutant = NemoChonkVkMutant.None; foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>The production indexer shape (top_k 2048): the 32..40 token segments attend DENSELY (no indexer), each per segment on its own K/V; packed prefill equals solo prefill bit for bit.</summary>
    [SkippableFact]
    public void BatchedPrefill_DenseAttentionSegments_AreBitIdenticalToSoloPrefills()
    {
        using var f = Open(path: K2048Path);
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = PackableLengths(f);
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            long before = f.Vk.BatchedPrefillForwards;
            long indexer = f.Vk.SplitIndexerDispatches;
            var got = Interleaved(f, ids, pre, pairs);
            Assert.Equal(before + 1, f.Vk.BatchedPrefillForwards);
            for (int s = 0; s < ids.Length; s++) Assert.Equal(-1, FirstDifference(solo[s], got[s]));
        }
        finally { foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    // ── Review fixes (#2575): packed-prefill gates, isolation, scheduler chunking on the real host ──

    /// <summary>
    /// A file whose batched kernels are NOT proven bit-identical (mixed K-quant / IQ / BF16 dense projections: <c>BatchDecode</c> false) runs NO packed prefill by default, and every stream still
    /// equals its solo run. The control arm forces <c>BatchDecode</c> on with the same inputs and the packed forward then runs, so the zero above could have been non-zero.
    /// </summary>
    [SkippableFact]
    public void BatchedPrefill_OnAFileWithoutBatchIdenticalKernels_RunsNoPackedPrefillByDefault()
    {
        Skip.IfNot(System.IO.File.Exists(NemoChonkVulkanQuantModelTests.MixedPath), "mixed-quant nemochonk fixture not generated");
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE") is not null || Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_PREFILL") is not null, "the auto decision is under test");
        using var f = Open(path: NemoChonkVulkanQuantModelTests.MixedPath);
        Assert.False(f.Vk.BatchDecode, "the mixed-quant file must not batch by default");
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = PackableLengths(f);
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            long before = f.Vk.BatchedPrefillForwards;
            var got = Interleaved(f, ids, pre, pairs);
            Assert.Equal(before, f.Vk.BatchedPrefillForwards);
            for (int s = 0; s < ids.Length; s++) Assert.Equal(-1, FirstDifference(solo[s], got[s]));
        }
        finally { foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }

        var pairs2 = ids.Select(_ => NewPair(f)).ToArray();
        f.Vk.BatchDecode = true;   // the control: what DOTLLM_NEMOCHONK_VK_BATCH_DECODE=1 does
        try
        {
            long before = f.Vk.BatchedPrefillForwards;
            Interleaved(f, ids, pre, pairs2);
            Assert.True(f.Vk.BatchedPrefillForwards > before, "with batching forced on the same four prompts must pack (so the default arm's zero is meaningful)");
        }
        finally { f.Vk.BatchDecode = false; foreach (var (k, st) in pairs2) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>
    /// Per-segment failure isolation (#2575): four prompts are packed, one holds an out-of-range token. Only that segment fails (its error is set, its result null, its state untouched); the other three
    /// still run as ONE packed forward and equal their solo prefill bit for bit.
    /// </summary>
    [SkippableFact]
    public void BatchedPrefill_OneSegmentInvalid_FailsOnlyThatSegment_TheOthersStillPackAndMatchSolo()
    {
        using var f = Open();
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = PackableLengths(f);
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            var bad = (int[])ids[1].Clone(); bad[5] = f.V + 3;
            var reqs = Enumerable.Range(0, 4).Select(s => new SequenceForwardRequest { TokenIds = (s == 1 ? bad : ids[s]).AsMemory(0, pre[s]), Positions = Enumerable.Range(0, pre[s]).ToArray(), KvCache = pairs[s].Kv, SsmState = pairs[s].St as ISsmState, LastTokenLogitsOnly = true }).ToList();
            long fw = f.Vk.BatchedPrefillForwards, sg = f.Vk.BatchedPrefillSegments;
            var errors = new Exception?[4];
            var res = f.Vk.ForwardBatchIsolated(reqs, -1, errors);
            Assert.Equal(fw + 1, f.Vk.BatchedPrefillForwards);
            Assert.Equal(sg + 3, f.Vk.BatchedPrefillSegments);
            Assert.IsType<ArgumentOutOfRangeException>(errors[1]);
            Assert.Null(res[1]);
            Assert.Equal(0, pairs[1].Kv.CurrentLength);   // the failed segment's state did not move
            foreach (int s in new[] { 0, 2, 3 })
            {
                Assert.Null(errors[s]);
                Assert.True(solo[s][0].AsSpan().SequenceEqual(NemoChonkVulkanTests.Rows(res[s]!, 1, f.V)), $"segment {s} must be untouched by segment 1's failure");
                res[s]!.Dispose();
            }
        }
        finally { foreach (var (k, st) in pairs) { k.Dispose(); st.Dispose(); } }
    }

    /// <summary>The prompt of <paramref name="n"/> tokens cycling through the fixture's stream A (BOS first): long enough to span several host chunks.</summary>
    private static int[] LongPrompt(Fx f, int n, int mul, int add) { var r = new int[n]; r[0] = 1; for (int i = 1; i < n; i++) r[i] = f.A[1 + (i * mul + add) % (Len - 1)]; return r; }

    private static ContinuousBatchScheduler NewScheduler(Fx f, ITokenizer tok, ContinuousBatchSchedulerOptions? o = null)
        => new(f.Vk, tok, (_, size) => f.Vk.CreateKvCacheHandle(size), o);

    private static InferenceRequest Req(int[] ids, int max = 6) => new() { TokenIds = ids, Options = new InferenceOptions { Temperature = 0, MaxTokens = max } };

    private static void Drain(ContinuousBatchScheduler s) { for (int i = 0; i < 4000 && !s.IsIdle; i++) s.Step(); Assert.True(s.IsIdle, "the scheduler did not drain"); }

    private static int[] Tokens(ISchedulerRequest h) => h.Completion.WaitAsync(TimeSpan.FromMinutes(2)).GetAwaiter().GetResult().GeneratedTokenIds.ToArray();

    private static int[] SoloTokens(Fx f, ITokenizer tok, int[] prompt, int max = 6)
    {
        using var s = NewScheduler(f, tok);
        var h = s.Submit(Req(prompt, max)); Drain(s);
        return Tokens(h);
    }

    /// <summary>
    /// Scheduler on the REAL nemochonk host with a 128-token host chunk: cancelling one of four concurrent requests (a) while queued beside the others' packed prefill, (b) between the chunks of a
    /// long prompt, and (c) while decoding leaves the other requests' tokens identical to their solo runs and returns every KV / state set to the pool (pool count == sets created, device allocations unchanged).
    /// </summary>
    [SkippableTheory]
    [InlineData("queued")]
    [InlineData("between-chunks")]
    [InlineData("decoding")]
    public void Scheduler_CancelOneRequest_LeavesTheOthersIdenticalToSolo_AndLeaksNoSlot(string when)
    {
        using var f = Open(chunk: 128);
        Skip.If(f.Vk.NativeMaxSequenceLength < 600, "the tiny fixture's window is below 600 tokens");
        var tok = GgufBpeTokenizerFactory.Load(f.File.Metadata);
        int m = f.Vk.PrefillBatchMinTokens;
        Assert.True(3 * (m + 4) <= 128, $"three packable prompts of {m + 4} tokens must fit one 128-token chunk");
        int[][] prompts = [LongPrompt(f, m + 4, 5, 3), LongPrompt(f, m + 2, 3, 1), LongPrompt(f, m + 3, 7, 2), LongPrompt(f, 300, 5, 1)];   // 3 shorts + a 3-chunk long one (128 + 128 + 44)
        var solo = prompts.Select(p => SoloTokens(f, tok, p)).ToArray();
        f.Vk.ResetSequenceState();
        using (var warm = NewScheduler(f, tok))   // control round, nobody cancelled: warms the pool to the four sets a round needs
        {
            var ws = prompts.Select(p => warm.Submit(Req(p))).ToArray(); Drain(warm);
            for (int i = 0; i < ws.Length; i++) Assert.True(solo[i].AsSpan().SequenceEqual(Tokens(ws[i])), $"control request {i} departed from solo");
        }
        var pooled = f.Vk.PooledSets; long allocs = f.Device.LiveAllocationCount;
        using var cts = new CancellationTokenSource();
        int victim = when == "between-chunks" ? 3 : 1;
        using var s = NewScheduler(f, tok);
        var hs = prompts.Select((p, i) => s.Submit(Req(p), i == victim ? cts.Token : default)).ToArray();
        long packed0 = f.Vk.BatchedPrefillForwards;
        if (when == "queued") cts.Cancel();
        s.Step();   // the three shorts prefill (packed unless the victim was cancelled: then two), the long one waits for budget
        if (when == "between-chunks") { s.Step(); cts.Cancel(); }   // the long prompt has run its first chunk(s) and is mid-prefill
        if (when == "decoding") cts.Cancel();
        Drain(s);
        Assert.True(f.Vk.BatchedPrefillForwards > packed0, "the packed prefill must have run");
        for (int i = 0; i < prompts.Length; i++)
        {
            if (i == victim) { Assert.ThrowsAny<OperationCanceledException>(() => hs[i].Completion.WaitAsync(TimeSpan.FromMinutes(2)).GetAwaiter().GetResult()); continue; }
            Assert.True(solo[i].AsSpan().SequenceEqual(Tokens(hs[i])), $"request {i} (cancel {when}) departed from its solo tokens");
        }
        Assert.Equal(0, s.ActiveCount);
        Assert.Equal(pooled, f.Vk.PooledSets);                          // every KV / state set the round took is back in the pool, the cancelled one's included
        Assert.Equal(allocs, f.Device.LiveAllocationCount);            // and nothing was allocated or lost on the way
    }

    /// <summary>
    /// Chunked prefill is BIT-identical to whole-prompt prefill only when the scheduler's chunk boundaries are the host's own split points (#2575 review): the last-row logits of a 1,400-token
    /// prompt prefilled whole vs in chunks of c on one sequence state. Aligned sizes (multiples of the host chunk) must match bitwise; the unaligned ones are MEASURED and reported (their kernel
    /// choice depends on the forward's row count), which is why the scheduler rounds a requested cap down to a multiple.
    /// </summary>
    [SkippableFact]
    public void ChunkedPrefill_AtHostBoundaries_IsBitIdenticalToWholePrompt_UnalignedSizesMeasured()
    {
        using var f = Open(chunk: 128);
        Skip.If(f.Vk.NativeMaxSequenceLength < 1500, "the tiny fixture's window is below 1500 tokens");
        int[] ids = LongPrompt(f, 1400, 5, 3);
        float[] Last(int c)
        {
            f.Vk.ResetSequenceState();
            float[] row = [];
            for (int a = 0; a < ids.Length; a += c)
            {
                int n = Math.Min(c, ids.Length - a);
                using var r = f.Vk.Forward(ids.AsSpan(a, n), Enumerable.Range(a, n).ToArray(), -1, null, lastTokenLogitsOnly: true);
                row = NemoChonkVulkanTests.Rows(r, 1, f.V)[..f.V];
            }
            return row;
        }
        var whole = Last(ids.Length);
        var report = new List<string>();
        foreach (int c in new[] { 100, 128, 200, 256, 300, 384, 512 })
        {
            bool same = whole.AsSpan().SequenceEqual(Last(c));
            report.Add($"{c}{(c % 128 == 0 ? "(aligned)" : "")}:{(same ? "identical" : "DIFFERS")}");
            if (c % 128 == 0) Assert.True(same, $"chunk {c} is a multiple of the host split and must equal the whole-prompt prefill bitwise");
        }
        _output.WriteLine("last-row logits, chunked vs whole-prompt prefill (1400 tokens, host chunk 128): " + string.Join(", ", report));
        f.Vk.ResetSequenceState();
    }

    /// <summary>The scheduler on the real host with an explicit unaligned cap: its chunk is the host's (the adjustment), and its tokens equal the whole-prompt generation.</summary>
    [SkippableFact]
    public void Scheduler_ExplicitUnalignedPrefillCap_IsAlignedAndEqualsWholePromptTokens()
    {
        using var f = Open(chunk: 128);
        Skip.If(f.Vk.NativeMaxSequenceLength < 600, "the tiny fixture's window is below 600 tokens");
        var tok = GgufBpeTokenizerFactory.Load(f.File.Metadata);
        int[] prompt = LongPrompt(f, 500, 5, 3);
        var whole = SoloTokens(f, tok, prompt, 8);   // chunk 128 (the default)
        f.Vk.ResetSequenceState();
        foreach (int cap in new[] { 100, 200, 300 })
        {
            using var s = NewScheduler(f, tok, new ContinuousBatchSchedulerOptions { MaxPrefillTokensPerStep = cap });
            Assert.Equal(cap < 128 ? 128 : cap / 128 * 128, s.PrefillChunkTokens);
            var h = s.Submit(Req(prompt, 8)); Drain(s);
            Assert.True(whole.AsSpan().SequenceEqual(Tokens(h)), $"cap {cap}: tokens differ from the default configuration");
        }
    }

    /// <summary>
    /// A long prompt's FINAL remainder chunk (44 tokens at position 256, after two 128-token chunks) is packed into one forward with a short prompt that arrived meanwhile: its segment does not
    /// start at position 0, and its logits give the long request's first token. Both requests' tokens equal their solo runs, so arrival timing does not change what a long request generates.
    /// </summary>
    [SkippableFact]
    public void Scheduler_FinalRemainderChunk_PacksBesideALateShortPrompt_AndBothEqualSolo()
    {
        using var f = Open(chunk: 128);
        Skip.If(f.Vk.NativeMaxSequenceLength < 600, "the tiny fixture's window is below 600 tokens");
        var tok = GgufBpeTokenizerFactory.Load(f.File.Metadata);
        int m = f.Vk.PrefillBatchMinTokens;
        Assert.True(m <= 44, $"the remainder of 44 tokens must be packable (minimum {m})");
        int[] lng = LongPrompt(f, 300, 5, 1), sh = LongPrompt(f, m + 4, 3, 2);   // 128 + 128 + 44 ; a short
        var soloL = SoloTokens(f, tok, lng); var soloS = SoloTokens(f, tok, sh);
        f.Vk.ResetSequenceState();
        using var s = NewScheduler(f, tok);
        var hl = s.Submit(Req(lng));
        s.Step(); s.Step();                       // chunks 1 and 2 of the long prompt
        var hs = s.Submit(Req(sh));
        long fw = f.Vk.BatchedPrefillForwards, sg = f.Vk.BatchedPrefillSegments;
        s.Step();                                 // the short prompt and the long prompt's 44-token remainder at position 256
        Assert.Equal(fw + 1, f.Vk.BatchedPrefillForwards);
        Assert.Equal(sg + 2, f.Vk.BatchedPrefillSegments);
        Drain(s);
        Assert.True(soloL.AsSpan().SequenceEqual(Tokens(hl)), "the long request departed from its solo tokens");
        Assert.True(soloS.AsSpan().SequenceEqual(Tokens(hs)), "the short request departed from its solo tokens");
    }
}
