using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;
using ScratchModel = DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292 on the real host: every buffer a qwen4exp forward allocates is in the prepared list (nothing is allocated once the layers run), across K/V formats, MTP, the CPU-expert
/// leg, an adapter, cached and uncached windows, one-row to multi-chunk forwards and both heads; and on a simulated card of any size a forward runs or is refused with its
/// sequence intact. The card is simulated from the exact live bytes of this process (<see cref="CudaDriverApi.TestLedger"/>), so it does not depend on what the driver reports.
/// </summary>
[Collection(CudaCollection.Name)]
[Trait("Category", "GPU")]
public sealed unsafe class CudaQwen4ExpScratchTests(ITestOutputHelper output) : IDisposable
{
    private static readonly Q4eGeometry Geo = Qwen4ExpRandomGguf.TqQsa with { Context = 2048 };
    private readonly List<IDisposable> _owned = [];
    private readonly List<string> _files = [];

    public void Dispose()
    {
        CudaAdmission.FreeBytesOverride = null;
        CudaDriverApi.TestLedger = null;
        for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose();
        foreach (string f in _files) try { File.Delete(f); } catch (IOException) { }
    }

    private string Write(byte[] gguf)
    {
        string p = Path.Combine(Path.GetTempPath(), "dotllm-q4e-scr-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(p, gguf);
        _files.Add(p);
        return p;
    }

    private string? _trunk, _head;

    private ScratchModel Load(string kv = "f16", bool mtp = false, bool cpuMoe = false, CudaQwen4ExpPrecision precision = CudaQwen4ExpPrecision.Compact)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        _trunk ??= Write(Qwen4ExpRandomGguf.Build(Geo, Q4eQuant.Q8Q51));
        var m = Q4eCudaRig.LoadCuda(_trunk, ptx, precision, out var g, cpuMoe ? new MoeOffloadOptions { CpuMoeLayers = 4, CpuThreads = 4 } : null);
        _owned.Add(g);
        _owned.Add(m);
        if (kv == "q8_0") m.ConfigureKvStorage(true);
        if (kv == "tq4") Assert.True(m.TryPrepareInPlaceTurboQuantKv(new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: 4)));
        if (mtp) m.AttachMtpHead(_head ??= Write(Qwen4ExpRandomGguf.BuildMtpOnly(Geo, Q4eQuant.Q8Q51)));
        return m;
    }

    private static int[] Ids(ScratchModel m, int n) => VulkanQwen4ExpParityTests.Ids(n, m.Config.VocabSize, seed: 71);
    private static int[] Pos(int n, int start = 0) => Enumerable.Range(start, n).ToArray();

    private static float[] LastRow(ITensor t)
    {
        using (t) return Q4eCudaRig.Row(t, t.Shape[0] - 1);
    }

    private static LoraAdapterHandle Adapter(ScratchModel m) => new(m);

    /// <summary>A rank-8 adapter on every layer's output projection, the router and the shared expert (sites of three different widths).</summary>
    private sealed class LoraAdapterHandle : IDisposable
    {
        public DotLLM.Core.Lora.LoraAdapter Value { get; }

        public LoraAdapterHandle(ScratchModel m)
        {
            const int rank = 8;
            int h = m.Config.HiddenSize, sI = Geo.SharedInter;
            var sites = new (string Proj, int In, int Out)[] { ("mlp.gate", h, m.Config.Moe!.NumExperts), ("mlp.shared_expert.gate_proj", h, sI) };
            Value = new DotLLM.Core.Lora.LoraAdapter("scratch", rank, 8f, sites.Select(s => s.Proj).ToList());
            var rng = new Random(5);
            for (int l = 0; l < m.Config.NumLayers; l++)
                foreach (var (proj, i, o) in sites)
                {
                    nint a = DotLLM.Core.Lora.LoraAdapter.AllocAligned(o * rank), b = DotLLM.Core.Lora.LoraAdapter.AllocAligned(rank * i);
                    foreach (ref float x in new Span<float>((void*)a, o * rank)) x = (float)(rng.NextDouble() - 0.5) * 0.1f;
                    foreach (ref float x in new Span<float>((void*)b, rank * i)) x = (float)(rng.NextDouble() - 0.5) * 0.1f;
                    Value.AddLayerWeights(l, proj, new DotLLM.Core.Lora.LoraLayerWeights(a, b, i, o));
                }
        }

        public void Dispose() => Value.Dispose();
    }

    /// <summary>Long prefill, short turns of 1 / 5 / 40 rows, decode, then the all-rows head, all on one sequence: the shapes whose buffers differ.</summary>
    private static void RunSequence(ScratchModel m, bool mtp, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        var kv = m.CreateKvCache(1400);
        using var st = mtp ? m.CreateMtpState(1400) : null;
        int at = 0;
        void Step(int n, bool lastOnly)
        {
            var ids = Ids(m, n);
            var pos = Pos(n, at);
            using var t = st is not null ? m.Forward(ids, pos, -1, kv, null, st, lastOnly)
                : adapter is not null ? m.Forward(ids, pos, -1, kv, adapter) : m.Forward(ids, pos, -1, kv, lastOnly);
            at += n;
        }
        Step(700, true);
        Step(1, true);
        Step(5, false);
        Step(40, true);
        if (st is not null)
        {
            m.ForwardMtpArgMax(st, 3, at);
            Assert.True(m.Q4Scratch.Yield());   // a checkpoint between two draft steps: the next draft allocates all of its scratch again
            m.ForwardMtpArgMax(st, 3, at);
            Assert.True(m.Q4Scratch.Yield(), "the scratch a draft step allocated does not yield");
        }
        Step(1, true);
        Step(600, false);
    }

    [SkippableTheory]
    [InlineData("f16", false, false, false)]
    [InlineData("q8_0", false, false, false)]
    [InlineData("tq4", false, false, false)]
    [InlineData("f16", true, false, false)]
    [InlineData("tq4", true, false, false)]
    [InlineData("f16", false, true, false)]
    [InlineData("f16", false, false, true)]
    [InlineData("q8_0", true, true, false)]
    public void Nothing_is_allocated_once_the_layers_run(string kv, bool mtp, bool cpuMoe, bool lora)
        => Assert.Equal((0, 0L), Late(kv, mtp, cpuMoe, lora, forget: null));

    private (int, long) Late(string kv, bool mtp, bool cpuMoe, bool lora, string? forget)
    {
        // The mutant must be in force while the model loads: the load-time proof (#2357) allocates the rings and row buffers, so setting it afterwards forgets nothing (#2581).
        ScratchModel m;
        ScratchModel.Q4ScratchForgetAtLoad = forget;
        try { m = Load(kv, mtp, cpuMoe); }
        finally { ScratchModel.Q4ScratchForgetAtLoad = null; }
        using var adapter = lora ? Adapter(m) : null;
        RunSequence(m, mtp, adapter?.Value);
        if (!mtp && !lora) using (m.Forward(Ids(m, 620), Pos(620), -1)) { }   // uncached window
        output.WriteLine($"kv={kv} mtp={mtp} cpuMoe={cpuMoe} lora={lora} forget={forget}: chunk {m.Q4AutoChunkChosen}, late {m.Q4LateAllocations}");
        Assert.Equal(2048, m.Q4AutoChunkChosen);
        return m.Q4LateAllocations;
    }

    /// <summary>The list test can fail: dropping any one consumer from the prepared list is seen as a late allocation.</summary>
    [SkippableTheory]
    [InlineData("activations", false, false)]
    [InlineData("ngram", false, false)]
    [InlineData("head", false, false)]
    [InlineData("mtp", true, false)]
    [InlineData("lora", false, true)]
    public void Mutant_a_forgotten_consumer_is_caught(string forget, bool mtp, bool lora)
        => Assert.NotEqual((0, 0L), Late("f16", mtp, cpuMoe: false, lora, forget));

    /// <summary>The same for the expert streaming rings, where the platform can stream at all (ZLUDA cannot page-lock the mapped experts, CUDA error 801).</summary>
    [SkippableFact]
    public void Mutant_forgotten_streaming_rings_are_caught()
    {
        var m = Load(cpuMoe: true);
        RunSequence(m, mtp: false, adapter: null);
        Skip.IfNot(m.Q4HasStreamingRing, "expert streaming is not available on this device");
        Assert.Equal((0, 0L), m.Q4LateAllocations);
        Assert.NotEqual((0, 0L), Late("f16", mtp: false, cpuMoe: true, lora: false, forget: "rings"));
    }

    private static long Live() => CudaDriverApi.TestLedger!.Values.Sum();

    /// <summary>
    /// The same 700-token prefill on cards from "nothing fits" to "everything fits": each either gives the unconstrained card's logits with nothing allocated late and the reserve
    /// never crossed, or is refused with the 40-token sequence before it still intact, so that the same forward succeeds once memory is there.
    /// </summary>
    [SkippableTheory]
    [InlineData("f16", false, false)]
    [InlineData("q8_0", true, false)]
    [InlineData("f16", false, true)]
    public void Any_card_size_runs_or_refuses_with_the_sequence_intact(string kv, bool mtp, bool allRows)
    {
        long reserve = CudaAdmission.ReserveBytes;
        CudaDriverApi.TestLedger = new();

        (float[]? Logits, int Chunk, ScratchModel Model, CudaHybridKvCacheHandle Kv, DotLLM.Core.Models.IMtpState? St) Run(long? scratchBudget, out long scratchUsed)
        {
            var m = Load(kv, mtp);
            var h = m.CreateKvCache(1400);
            var st = mtp ? m.CreateMtpState(1400) : null;
            if (st is not null) _owned.Add((IDisposable)st);
            ITensor Fwd(int n, int at, bool lastOnly) => st is not null ? m.Forward(Ids(m, n), Pos(n, at), -1, h, null, st, lastOnly) : m.Forward(Ids(m, n), Pos(n, at), -1, h, lastOnly);
            using (Fwd(40, 0, true)) { }
            long before = Live();
            long card = scratchBudget is { } b ? before + b : long.MaxValue / 4;
            CudaAdmission.FreeBytesOverride = () => card + reserve - Live();
            float[]? logits = null;
            try
            {
                logits = LastRow(Fwd(700, 40, !allRows));
                Assert.Equal((0, 0L), m.Q4LateAllocations);
                Assert.True(Live() <= card, "the forward went past the simulated card's reserve");
            }
            catch (DeviceMemoryAdmissionException)
            {
                Assert.Equal(40, h.CurrentLength);
                foreach (var ix in m.Q4!.Indexers) if (ix is not null) Assert.Equal(40, ix.TokenCount);
                Assert.True(Live() <= before, $"a refused forward left {Live() - before} bytes of scratch behind");
                CudaAdmission.FreeBytesOverride = null;
                logits = null;
                // Five rows right after the 40: there a lost sequence is far from subtle (the control below), unlike 700 tokens later.
                double err = VulkanQwen4ExpParityTests.Compare(_probe!, LastRow(Fwd(5, 40, true))).RelL2;
                Assert.True(err < Tol, $"the sequence did not survive the refusal ({err:E2})");
            }
            finally { CudaAdmission.FreeBytesOverride = null; }
            scratchUsed = Live() - before;
            return (logits, m.Q4AutoChunkChosen, m, h, st);
        }

        var full = Run(null, out long need);
        _reference = full.Logits!;
        Assert.Equal(2048, full.Chunk);
        // Both comparisons must be able to fail: the same rows without the 40 tokens before them (a lost sequence) are outside the tolerance.
        float[] Rows(int n, bool withPrefix)
        {
            var kvh = full.Model.CreateKvCache(1400);
            if (withPrefix) using (full.Model.Forward(Ids(full.Model, 40), Pos(40), -1, kvh, true)) { }
            int at = withPrefix ? 40 : 0;
            return LastRow(full.Model.Forward(Ids(full.Model, n), Pos(n, at), -1, kvh, true));
        }
        _probe = Rows(5, true);
        double lostLong = VulkanQwen4ExpParityTests.Compare(_reference, Rows(700, false)).RelL2, lostShort = VulkanQwen4ExpParityTests.Compare(_probe, Rows(5, false)).RelL2;
        output.WriteLine($"control: max |logit| {_reference.Max(Math.Abs):E2}; a lost 40-token prefix moves the 700-row forward by {lostLong:E2} and the 5-row probe by {lostShort:E2}");
        Assert.True(lostLong > 2 * Tol && lostShort > 20 * Tol, "the fixture cannot see a lost sequence");
        var chunks = new HashSet<int>();
        int refused = 0;
        const int Steps = 14;
        for (int i = 0; i < Steps; i++)
        {
            var r = Run(i == 0 ? -(8L << 20) : need * i * i / ((Steps - 1L) * (Steps - 1L)), out _);
            if (r.Logits is null) { refused++; continue; }
            chunks.Add(r.Chunk);
            double err = VulkanQwen4ExpParityTests.Compare(_reference, r.Logits).RelL2;
            output.WriteLine($"{kv} mtp={mtp} allRows={allRows} card {i}: chunk {r.Chunk}, head tile {r.Model.Q4HeadTileChosen}, relL2 {err:E2}");
            Assert.True(err < Tol, $"chunk {r.Chunk}: logits differ from the unconstrained card ({err:E3})");
        }
        output.WriteLine($"refused {refused}, chunks {string.Join(",", chunks.Order())}, full scratch {need:N0} B");
        Assert.True(refused > 0 && chunks.Count >= 3, "the sweep must show a refusal and at least three chunk sizes, or it proves nothing");
    }

    private const double Tol = 5e-3;   // chunk sizes differ only in GEMM shapes: bit-identical on ZLUDA, and the controls keep this bound below what a lost sequence does
    private float[]? _probe;
    private float[]? _reference;

    /// <summary>The intact-sequence assertion can fail: resetting recurrent state before the preparation loses it on a refusal.</summary>
    [SkippableFact]
    public void Mutant_state_moved_before_the_preparation_is_caught()
    {
        Assert.True(RefusedForwardKeepsTheSequence(ScratchModel.Q4Mutant.None));
        Assert.False(RefusedForwardKeepsTheSequence(ScratchModel.Q4Mutant.PrepareAfterStateChange));
    }

    private bool RefusedForwardKeepsTheSequence(ScratchModel.Q4Mutant mutant)
    {
        var m = Load();
        var h = m.CreateKvCache(1400);
        using (m.Forward(Ids(m, 40), Pos(40), -1, h, true)) { }
        m.Q4Mutation = mutant;
        CudaAdmission.FreeBytesOverride = () => 0;
        Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(Ids(m, 700), Pos(700, 40), -1, h, true));
        CudaAdmission.FreeBytesOverride = null;
        return m.Q4!.Indexers.All(ix => ix is null || ix.TokenCount == 40) && h.CurrentLength == 40;
    }

    /// <summary>A refused draft step leaves the head's cells as they were, including the speculative ones a successful step at that position would discard.</summary>
    [SkippableFact]
    public void Refused_draft_leaves_the_head_state()
    {
        var m = Load(mtp: true);
        var h = m.CreateKvCache(1400);
        using var st = m.CreateMtpState(1400)!;
        using (m.Forward(Ids(m, 40), Pos(40), -1, h, null, st, true)) { }
        int first = m.ForwardMtpArgMax(st, 3, 40);
        m.ForwardMtpArgMax(st, first, 41);
        int covered = st.CurrentLength;
        Assert.True(covered > 40);
        Assert.True(m.Q4Scratch.Yield());
        CudaAdmission.FreeBytesOverride = () => 0;
        Assert.Throws<DeviceMemoryAdmissionException>(() => m.ForwardMtpArgMax(st, 3, 40));
        CudaAdmission.FreeBytesOverride = null;
        Assert.Equal(covered, st.CurrentLength);
    }

    /// <summary>
    /// The model's K/V storage holds one sequence. A second, larger handle whose forward is refused must leave the first one either exactly as it was or unusable, never silently
    /// attending over storage that was replaced: (1) the K/V itself is refused, (2) the K/V fits and is replaced but the scratch is refused, (3) no new K/V is needed and the scratch
    /// is refused, (4) the second handle runs.
    /// </summary>
    [SkippableTheory]
    [InlineData("f16")]
    [InlineData("q8_0")]
    [InlineData("tq4")]
    public void A_refused_second_handle_leaves_the_first_usable_or_unusable_never_wrong(string kv)
    {
        CudaDriverApi.TestLedger = new();
        long reserve = CudaAdmission.ReserveBytes;
        var m = Load(kv);
        var first = m.CreateKvCache(1400);
        float[] Continue() => LastRow(m.Forward(Ids(m, 5), Pos(5, 40), -1, first, true));
        void Start() { first.Rollback(0); using (m.Forward(Ids(m, 40), Pos(40), -1, first, true)) { } }
        void RefuseSecond(int maxLength) => Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(Ids(m, 700), Pos(700), -1, m.CreateKvCache(maxLength), true));
        void SameAs(float[] want, string what)
        {
            double err = VulkanQwen4ExpParityTests.Compare(want, Continue()).RelL2;
            output.WriteLine($"{kv} {what}: relL2 {err:E2}");
            Assert.True(err < Tol, $"{what}: {err:E2}");
        }
        Start();
        float[] want = Continue();
        Start();

        CudaAdmission.FreeBytesOverride = () => 0;
        RefuseSecond(1800);
        CudaAdmission.FreeBytesOverride = null;
        SameAs(want, "K/V refused");

        Start();
        CudaAdmission.FreeBytesOverride = () => 0;
        RefuseSecond(1400);
        CudaAdmission.FreeBytesOverride = null;
        SameAs(want, "scratch refused, K/V storage shared");

        Start();
        Assert.True(m.Q4Scratch.Yield());
        long before = Live(), card = before + 4096;   // #2299 S2: K/V is paged and admitted page by page, so the card is full as it stands: the second handle's pages (700 rows) do not fit
        CudaAdmission.FreeBytesOverride = () => card + reserve - Live();
        RefuseSecond(1800);
        CudaAdmission.FreeBytesOverride = null;
        Assert.True(Live() - before <= 4096, $"a refused forward left {Live() - before:N0} bytes behind");   // pages are admitted before any is taken; nothing replaced the first handle's K/V
        Start();
        SameAs(want, "restarted");

        Start();
        using (m.Forward(Ids(m, 700), Pos(700), -1, m.CreateKvCache(1400), true)) { }
        Assert.Throws<InvalidOperationException>(() => Continue());
    }

    /// <summary>Preparing a decode step whose scratch is there allocates nothing on the managed heap.</summary>
    [SkippableFact]
    public void Preparing_a_decode_step_allocates_no_managed_memory()
    {
        var m = Load(mtp: true, cpuMoe: true);
        RunSequence(m, mtp: true, adapter: null);
        long Measure(int steps)
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < steps; i++)
            {
                m.Q4Scratch.Prepare(1, 1, 0);
                using var inUse = m.Q4Scratch.Use();
                using var late = m.CountLateAllocations();
            }
            return GC.GetAllocatedBytesForCurrentThread() - before;
        }
        Measure(100);
        Assert.Equal(0, Measure(1000));
    }

    /// <summary>
    /// On a card the prefill scratch has filled, a checkpoint succeeds (the scratch yields to it), a context growth is admitted by shrinking the chunk, and the next long forward
    /// runs at exactly that chunk beside the larger K/V. A growth that cannot fit is refused and changes nothing.
    /// </summary>
    [SkippableFact]
    public void Checkpoint_and_context_growth_take_the_scratch_memory()
    {
        CudaDriverApi.TestLedger = new();
        long reserve = CudaAdmission.ReserveBytes, card = 0;
        var m = Load();
        var h = m.CreateKvCache(1400);
        void Report(string at) => output.WriteLine($"{at}: live {Live():N0} of card {card:N0}, chunk {m.Q4AutoChunkChosen}");
        using (m.Forward(Ids(m, 700), Pos(700), -1, h, true)) { }
        card = Live() + 4096;   // full: the 2048-row scratch of the deciding forward
        CudaAdmission.FreeBytesOverride = () => card + reserve - Live();
        long full = Live();
        using (var cp = m.CheckpointRecurrentState() as IDisposable) { Assert.NotNull(cp); Report("checkpoint held"); Assert.True(Live() < full, "the scratch did not yield"); }
        using (m.Forward(Ids(m, 700), Pos(700, 700), -1, h, true)) { }
        Assert.Equal(2048, m.Q4AutoChunkChosen);

        card = Live() + 4096;   // full again: now with the scratch of a 700-row forward
        Report("second long forward");
        // #2299 S2: growing a handle costs a page table; the K/V itself is admitted page by page as a forward reaches it, so growth is never refused for the K/V's bytes and
        // does not take the scratch's memory. The pages a forward needs are what now competes with the chunk (below).
        Assert.True(h.TryGrowTo(2040));
        Assert.Equal((2040, 2048), (h.MaxLength, m.Q4AutoChunkChosen));
        int chunk = m.Q4AutoChunkChosen;
        Report("growth admitted");
        card += 700L * m.KvBytesPerToken;   // the pages rows 1400..2000 need
        using (m.Forward(Ids(m, 600), Pos(600, 1400), -1, h, true)) { }
        Report("long forward");
        Assert.Equal(chunk, m.Q4AutoChunkChosen);
        Assert.True(Live() <= card);
        Assert.Equal((0, 0L), m.Q4LateAllocations);
    }

    /// <summary>
    /// The promise of the load proof (#2357) holds for the K/V pages, which are allocated lazily (#2299 S2): on a card the prefill scratch has filled, a decode that crosses page edges
    /// later is admitted by handing the scratch back and re-allocating it at a smaller chunk around the page, never refused for lack of K/V. The decode logits equal those of an
    /// unconstrained card. Before the fix the first page edge threw DeviceMemoryAdmissionException mid-generation.
    /// </summary>
    [SkippableTheory]
    [InlineData("f16")]
    [InlineData("tq4")]
    public void A_page_edge_after_the_scratch_filled_the_card_shrinks_the_chunk_instead_of_failing(string kv)
    {
        long reserve = CudaAdmission.ReserveBytes;
        CudaDriverApi.TestLedger = new();

        (List<float[]> Rows, ScratchModel M) Run(bool tightCard)
        {
            var m = Load(kv);
            m.Q4ePageTokens = 256;
            var h = m.CreateKvCache(1400);
            var rows = new List<float[]>();
            using (m.Forward(Ids(m, 700), Pos(700), -1, h, true)) { }
            Assert.Equal(2048, m.Q4AutoChunkChosen);
            Assert.Equal(3, m.KvPagesLive);
            long card = Live() + m.KvBytesPerPage / 2;   // full: the scratch of the deciding forward took everything the K/V pages did not, and less than a page is left
            if (tightCard) CudaAdmission.FreeBytesOverride = () => card + reserve - Live();
            try
            {
                var more = Ids(m, 1030);
                for (int at = 700; at < 1030; at++)   // page edges at 768 and 1024
                {
                    using var t = m.Forward(more.AsSpan(at, 1).ToArray(), new[] { at }, -1, h, true);
                    rows.Add(Q4eCudaRig.Row(t, t.Shape[0] - 1));
                    if (tightCard) Assert.True(Live() <= card, $"position {at}: live {Live():N0} passed the card {card:N0}");
                }
            }
            finally { CudaAdmission.FreeBytesOverride = null; }
            return (rows, m);
        }

        var free = Run(tightCard: false);
        var tight = Run(tightCard: true);
        Assert.Equal(5, tight.M.KvPagesLive);
        Assert.Equal(free.Rows.Count, tight.Rows.Count);
        output.WriteLine($"{kv}: chunk {tight.M.Q4AutoChunkChosen} after {tight.M.Q4ChunkStepDowns} step-downs; {tight.M.KvPagesLive} pages of 256");
        Assert.True(tight.M.Q4ChunkStepDowns >= 1, "the chunk never shrank: the card was not tight enough to prove anything");
        Assert.InRange(tight.M.Q4AutoChunkChosen, ScratchModel.Q4AutoChunkFloor, 1024);
        Assert.Equal((0, 0L), tight.M.Q4LateAllocations);
        for (int i = 0; i < free.Rows.Count; i++)
            Assert.True(VulkanQwen4ExpParityTests.Compare(free.Rows[i], tight.Rows[i]).RelL2 < Tol, $"decode row {i} differs from the unconstrained card");
    }

    /// <summary>Growing a handle is bounded by the model's maximum sequence length and admits its page table: an absurd size is refused, and so is a growth on a card with nothing free.</summary>
    [SkippableFact]
    public void Growing_a_handle_is_bounded_and_admitted()
    {
        CudaDriverApi.TestLedger = new();
        var m = Load();
        var h = m.CreateKvCache(100);
        Assert.False(h.TryGrowTo(100_000_000));
        Assert.False(h.TryGrowTo(m.Config.MaxSequenceLength + 1));
        Assert.Equal(100, h.MaxLength);
        CudaAdmission.FreeBytesOverride = () => CudaAdmission.ReserveBytes;   // nothing above the reserve
        Assert.False(h.TryGrowTo(m.Config.MaxSequenceLength));
        CudaAdmission.FreeBytesOverride = null;
        Assert.Equal(100, h.MaxLength);
        Assert.True(h.TryGrowTo(m.Config.MaxSequenceLength));
        Assert.Equal(m.Config.MaxSequenceLength, h.MaxLength);
    }
}
