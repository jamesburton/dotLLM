using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Engine.Scheduler;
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

    private static Fx Open(bool q8Dense = false, bool grouped = false)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        string path = grouped ? GroupedPath : q8Dense ? Gq8Path : NemoChonkVulkanTests.TinyPath;
        Skip.IfNot(System.IO.File.Exists(path), $"tiny nemochonk parity file not generated ({path})");
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, NemoChonkVulkanTests.SpvDir(), new NemoChonkVulkanOptions(NemoChonkVkActivation.F16, 512, AllowF32Weights: true));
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

    private static (IKvCache, IRecurrentSequenceState) NewPair(Fx f) => (f.Vk.CreateKvCacheHandle(4096), f.Vk.CreateSequenceState()!);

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

    /// <summary>(c): a pooled slot (handle rewound to 0, state reset) carries nothing of the sequence before it.</summary>
    [SkippableFact]
    public void FinishedSlot_IsReusableWithCleanState()
    {
        using var f = Open();
        var soloB = Solo(f, f.B, 17);
        var (kv, st) = NewPair(f);
        try
        {
            Interleaved(f, [f.A], [P], [(kv, st)]);   // sequence A runs to its end on the slot
            kv.Rollback(0); st.Reset();               // what the scheduler does when it recycles a slot
            var got = Interleaved(f, [f.B], [17], [(kv, st)]);
            Assert.Equal(-1, FirstDifference(soloB, got[0]));
        }
        finally { kv.Dispose(); st.Dispose(); }
        // a freed slot's replacement (new buffers, possibly the same Vulkan handles): still clean
        var (kv2, st2) = NewPair(f);
        try { Assert.Equal(-1, FirstDifference(soloB, Interleaved(f, [f.B], [17], [(kv2, st2)])[0])); }
        finally { kv2.Dispose(); st2.Dispose(); }
    }

    /// <summary>RED ARM of (c): recycling the slot WITHOUT resetting its recurrent state leaks the previous sequence into the next.</summary>
    [SkippableFact]
    public void RecycledSlot_WithoutStateReset_LeaksThePreviousSequence()
    {
        using var f = Open();
        var soloB = Solo(f, f.B, 17);
        var (kv, st) = NewPair(f);
        try
        {
            Interleaved(f, [f.A], [P], [(kv, st)]);
            kv.Rollback(0);   // the reset is skipped
            var got = Interleaved(f, [f.B], [17], [(kv, st)]);
            Assert.True(FirstDifference(soloB, got[0]) >= 0, "a dirty recurrent state must change the next sequence's logits (the test can fail)");
        }
        finally { kv.Dispose(); st.Dispose(); }
    }

    [SkippableFact]
    public void SequenceState_BytesAndAdmission()
    {
        using var f = Open();
        var (kv, st) = NewPair(f);
        try
        {
            Interleaved(f, [f.A], [P], [(kv, st)]);
            long held = VulkanNemoChonkTransformerModel.HeldBytes(kv, st);
            _output.WriteLine($"held after a {Len}-token sequence: {held} B; predicted at ctx 1024: {f.Vk.SequenceStateBytes(1024)} B");
            Assert.True(held > 0 && held <= f.Vk.SequenceStateBytes(1024) + 1024, "a sequence inside the initial 1024-token capacity must hold no more than the prediction");
            // admission: a refused growth is a clean error, never a spill
            VulkanKvCache.GrowthAdmissionOverride = (_, _) => false;
            try { Assert.Throws<InvalidOperationException>(() => f.Vk.CreateSequenceState()); }
            finally { VulkanKvCache.GrowthAdmissionOverride = null; }
            Assert.True(f.Vk.AdmissibleSequences(1024, 8) >= 1);
        }
        finally { kv.Dispose(); st.Dispose(); }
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
        int[][] ids = [f.A, f.B, Derived(f.A, 5, 3), Derived(f.B, 3, 1)];
        int[] pre = [P, 17, 5, 9];
        var solo = ids.Select((a, s) => Solo(f, a, pre[s])).ToArray();
        var pairs = ids.Select(_ => NewPair(f)).ToArray();
        try
        {
            var got = Interleaved(f, ids, pre, pairs);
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
            var got = await Round();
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
}
