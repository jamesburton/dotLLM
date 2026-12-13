using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292: the prefill chunk is chosen by allocating everything a forward touches, before any state changes, and stepping down on a refusal. No GPU: the planner drives a simulated
/// card with the Qwen4-35B-A3B consumers (MiB figures of the 12 GB RTX 3060 runs). Every simulated forward then touches each buffer it needs and fails on one that was not
/// prepared, the failure the old estimate + headroom chooser kept producing. Each guarantee has a mutant of the host that must trip it.
/// </summary>
[Collection(CudaCollection.Name)]
public sealed class PrefillScratchPlannerTests
{
    private const long MiB = 1L << 20, Reserve = 256 * MiB;

    private enum Mutant { None, LeakOnRelease, ForgetRing, ForgetAdapter, ForgetMtp, ForgetHead, RingAfterRows, PrepareAfterMutation }

    private sealed class LateAllocation(string what) : Exception(what);

    /// <summary>A card plus a model on it: named live buffers, a budget, and the state a refused forward must not move.</summary>
    private sealed class Card(long freeMiB, Mutant mutant = Mutant.None) : IPrefillScratchHost
    {
        public readonly Dictionary<string, long> Live = [];
        public readonly PrefillScratchPlanner Planner = null!;
        public readonly List<string> Log = [];
        public long Budget = freeMiB * MiB;
        public int KvLength, Adapter;
        public bool Mtp, RingOff;
        public long Free => Budget - Live.Values.Sum();

        public static Card New(long freeMiB, Mutant mutant = Mutant.None)
        {
            var c = new Card(freeMiB, mutant);
            typeof(Card).GetField(nameof(Planner))!.SetValue(c, new PrefillScratchPlanner(c, 2048, 128, 512, 128, c.Log.Add));
            return c;
        }

        private static readonly string[] Scratch = ["chunk", "sequence", "moe", "activations", "ngram", "dequant", "mtp-rows", "adapter-tmp", "head"];

        // What a forward of `rows` rows needs, per buffer. One list for the preparation and for the forward itself, so a mutant can make them differ.
        private IEnumerable<(string Name, long Bytes)> RowNeeds(int rows)
        {
            yield return ("chunk", rows * 49_152L);
            yield return ("sequence", rows * 245_760L);
            yield return ("moe", rows * 177_000L);
            yield return ("activations", rows * 32_768L);
            yield return ("ngram", rows * 60_000L);
            yield return ("dequant", 32 * MiB);
            if (Mtp) yield return ("mtp-rows", rows * 65_536L);
            if (Adapter > 0) yield return ("adapter-tmp", rows * 2L * Adapter);
        }

        private static long HeadBytes(int tile) => tile * 248_320L * 6 + (tile > 1 ? 32 * MiB : 0);

        public bool Alloc(string name, long bytes, long reserve = Reserve)
        {
            long have = Live.GetValueOrDefault(name);
            if (bytes <= have) return true;
            Live.Remove(name);
            if (Free - bytes < reserve) return false;
            Live[name] = bytes;
            return true;
        }

        private void Must(string name, long bytes)
        {
            if (!Alloc(name, bytes)) throw new DeviceMemoryAdmissionException($"{name} needs {bytes >> 20} MiB, {Free >> 20} free");
        }

        public void EnsureFixed(bool scratchHeld)
        {
            if (mutant is Mutant.ForgetRing or Mutant.RingAfterRows || RingOff) return;
            if (Alloc("ring", 230 * MiB)) return;
            if (scratchHeld) throw new DeviceMemoryAdmissionException("ring");
            RingOff = true;
        }

        public void EnsureRows(int rows)
        {
            foreach (var (name, bytes) in RowNeeds(rows))
            {
                if (name == "adapter-tmp" && mutant == Mutant.ForgetAdapter) continue;
                if (name == "mtp-rows" && mutant == Mutant.ForgetMtp) continue;
                Must(name, bytes);
            }
            Must("head", HeadBytes(1));
            if (mutant == Mutant.RingAfterRows && !RingOff && !Alloc("ring", 230 * MiB)) RingOff = true;
        }

        public void EnsureHeadTile(int tileRows) { if (mutant != Mutant.ForgetHead) Must("head", HeadBytes(tileRows)); }

        public void ReleaseScratch()
        {
            foreach (string n in Scratch)
                if (mutant != Mutant.LeakOnRelease || n != "moe") Live.Remove(n);
        }

        public bool GiveUpOptional() { RingOff = true; return Live.Remove("ring"); }

        /// <summary>One forward in the model's order: K/V capacity, preparation, state, then every chunk's buffers.</summary>
        public int Forward(int tokens, bool allRows = false, int pinned = 0, bool newSequence = false)
        {
            if (mutant == Mutant.PrepareAfterMutation) KvLength += tokens;
            int chunk = Planner.Prepare(tokens, allRows ? tokens : 1, pinned, newSequence);
            if (mutant != Mutant.PrepareAfterMutation) KvLength += tokens;
            using var use = Planner.Use();
            if (!RingOff && tokens > 1) Touch("ring", 230 * MiB);
            foreach (var (name, bytes) in RowNeeds(chunk)) Touch(name, bytes);
            Touch("head", HeadBytes(allRows ? Planner.HeadTileRows : 1));
            if (allRows) Assert.InRange(Planner.HeadTileRows, 1, 128);
            Assert.True(Free >= Reserve, $"the forward left {Free >> 20} MiB, under the reserve");
            return chunk;
        }

        private void Touch(string name, long bytes)
        {
            if (Live.GetValueOrDefault(name) < bytes) throw new LateAllocation($"{name}: {bytes >> 20} MiB allocated inside the forward");
        }

        /// <summary>An allocation between forwards that must succeed (K/V growth, checkpoint): admitted, else it asks the scratch to yield.</summary>
        public bool AllocBetween(string name, long bytes) => Alloc(name, bytes) || (Planner.Yield() && Alloc(name, bytes));
    }

    [Theory]
    [InlineData(4096, 2048)]
    [InlineData(1900, 2048)]
    [InlineData(1100, 1024)]
    [InlineData(936, 512)]    // what the framework card had free at 27 CPU-expert layers, ctx 4096
    [InlineData(640, 128)]
    public void Picks_the_largest_chunk_whose_every_buffer_fits(long freeMiB, int expected)
    {
        var c = Card.New(freeMiB);
        Assert.Equal(expected, c.Forward(2048));
        Assert.Equal(expected, c.Planner.ChosenRows);
        if (expected < 2048)
        {
            // maximal: twice the chunk does not fit this card beside the streaming ring, and pinning it is refused without taking the ring's memory
            var twice = Card.New(freeMiB);
            Assert.Throws<DeviceMemoryAdmissionException>(() => twice.Forward(expected * 2, pinned: expected * 2));
            Assert.False(twice.RingOff);
            Assert.False(c.RingOff);
        }
    }

    /// <summary>At every free size from nothing to plenty, a forward either runs with nothing allocated late and the reserve intact, or is refused with no state moved and no scratch left behind.</summary>
    [Theory]
    [InlineData(false, false, 0)]
    [InlineData(true, false, 0)]
    [InlineData(false, true, 0)]
    [InlineData(false, false, 4096)]
    [InlineData(true, true, 4096)]
    public void Sweep_runs_or_refuses_cleanly(bool allRows, bool mtp, int adapter)
    {
        int refused = 0;
        var chunks = new HashSet<int>();
        for (long free = 200; free <= 2600; free += 7)
        {
            var c = Card.New(free);
            c.Mtp = mtp; c.Adapter = adapter;
            try { chunks.Add(c.Forward(2048, allRows)); Assert.Equal(2048, c.KvLength); }
            catch (DeviceMemoryAdmissionException)
            {
                refused++;
                Assert.Equal(0, c.KvLength);
                Assert.Empty(c.Live);
            }
        }
        Assert.True(refused > 0 && chunks.Count == 5, $"the sweep must show refusals and every chunk 128..2048 (refused {refused}, chunks {string.Join(",", chunks)})");
    }

    /// <summary>The late consumer: an adapter, an MTP head or an all-rows head arrives after the chunk was chosen on a card with no slack.</summary>
    [Theory]
    [InlineData("adapter")]
    [InlineData("mtp")]
    [InlineData("head")]
    public void Late_consumer_steps_down_instead_of_failing_mid_forward(string consumer) => LateConsumer(consumer, Mutant.None);

    private static void LateConsumer(string consumer, Mutant mutant)
    {
        var c = TightAt(1024, mutant);
        if (consumer == "adapter") c.Adapter = 32768;
        if (consumer == "mtp") c.Mtp = true;
        int chunk = c.Forward(2048, allRows: consumer == "head");
        if (consumer == "head")
        {
            Assert.Equal(1024, chunk);   // the head's tile shrinks on its own, never the chunk
            Assert.InRange(c.Planner.HeadTileRows, 1, 64);
        }
        else
        {
            Assert.Equal(512, chunk);
            Assert.Equal(1, c.Planner.StepDowns);
            c.Adapter = 0; c.Mtp = false;
            Assert.Equal(512, c.Forward(2048));   // it only shrinks
        }
    }

    // A card that fits `rows` rows with 5 MiB to spare, after its first long forward.
    private static Card TightAt(int rows, Mutant mutant = Mutant.None, int spareMiB = 5, bool probeMtp = false)
    {
        var probe = Card.New(1 << 20);
        probe.Mtp = probeMtp;
        probe.Forward(2048, pinned: rows);
        var c = Card.New((probe.Live.Values.Sum() + Reserve) / MiB + spareMiB, mutant);
        Assert.Equal(rows, c.Forward(2048));
        return c;
    }

    /// <summary>An all-rows head gets the largest tile that fits, not all or nothing.</summary>
    [Theory]
    [InlineData(5, 1)]
    [InlineData(60, 16)]
    [InlineData(80, 32)]
    [InlineData(125, 64)]
    [InlineData(220, 128)]
    public void Head_tile_is_the_largest_that_fits(int spareMiB, int tile)
    {
        var c = TightAt(1024, spareMiB: spareMiB);
        Assert.Equal(1024, c.Forward(2048, allRows: true));
        Assert.Equal(tile, c.Planner.HeadTileRows);
    }

    /// <summary>Scratch left by a differently shaped forward (here an all-rows head) is dropped before the chunk is made smaller.</summary>
    [Fact]
    public void Old_scratch_goes_before_the_chunk_shrinks()
    {
        var c = TightAt(1024, probeMtp: true);   // fits 1024 rows with an MTP head and a one-row LM head, and little else
        c.Forward(2048, allRows: true);
        Assert.InRange(c.Planner.HeadTileRows, 16, 128);   // the head tile took the MTP rows' memory
        c.Mtp = true;
        Assert.Equal(1024, c.Forward(2048));
        Assert.Equal(0, c.Planner.StepDowns);
    }

    /// <summary>After the scratch yielded, an all-rows forward prepares its head tile again.</summary>
    [Fact]
    public void Head_tile_is_prepared_again_after_a_yield()
    {
        var c = Card.New(4096);
        c.Forward(2048, allRows: true);
        Assert.True(c.Planner.Yield());
        c.Forward(2048, allRows: true);
        Assert.Equal(128, c.Planner.HeadTileRows);
    }

    [Fact]
    public void Scratch_yields_to_growth_between_forwards_but_never_while_in_use()
    {
        var c = TightAt(1024);
        using (c.Planner.Use()) Assert.False(c.AllocBetween("checkpoint", 100 * MiB));
        Assert.Equal(1024, c.Forward(2048));
        Assert.True(c.AllocBetween("checkpoint", 100 * MiB));
        Assert.Equal(512, c.Forward(2048));
    }

    /// <summary>A context growth is answered by allocating the scratch around it: true means the next long forward runs beside the grown K/V.</summary>
    [Fact]
    public void Making_room_for_a_larger_context_is_proven_by_allocation()
    {
        var c = TightAt(2048);
        long kv = 400 * MiB;
        bool Grow(long bytes) => c.Planner.TryMakeRoom(() => c.Free - bytes >= Reserve ? new Held(c, bytes) : null);
        Assert.True(Grow(kv));
        Assert.True(c.Alloc("kv", kv));
        Assert.Equal(c.Planner.ChosenRows, c.Forward(2048));
        Assert.InRange(c.Planner.ChosenRows, 128, 1024);

        int before = c.Planner.ChosenRows;
        Assert.False(Grow(c.Budget - Reserve - c.Live["ring"] - c.Live["kv"] - 8 * MiB));   // fits alone, but leaves no room for any chunk
        Assert.Equal(before, c.Planner.ChosenRows);
        Assert.Equal(before, c.Forward(2048));
    }

    private sealed class Held : IDisposable
    {
        private readonly Card _c; private readonly long _b;
        public Held(Card c, long b) { _c = c; _b = b; c.Budget -= b; }
        public void Dispose() => _c.Budget += _b;
    }

    [Fact]
    public void Pinned_chunk_is_refused_not_shrunk_and_short_forwards_decide_nothing()
    {
        var c = Card.New(936);
        Assert.Throws<DeviceMemoryAdmissionException>(() => c.Forward(2048, pinned: 2048));
        Assert.Equal(0, c.KvLength);
        Assert.Equal(300, c.Forward(300));
        Assert.Equal(1, c.Forward(1));
        Assert.Equal(0, c.Planner.ChosenRows);
    }

    /// <summary>The streaming ring is sized before the chunk (a chunk that takes its memory turns streaming off silently), and is given up only when the smallest chunk needs its memory.</summary>
    [Fact]
    public void Ring_comes_before_the_chunk_and_goes_last()
    {
        Assert.False(AfterForward(936).RingOff);
        var c = Card.New(560);
        c.Forward(2048);
        Assert.True(c.RingOff);
        Assert.Equal(128, c.Planner.ChosenRows);

        // a short first forward must not keep the ring out either
        var s = Card.New(760);
        s.Live["old"] = 0;
        s.RingOff = true; s.Forward(500); s.RingOff = false;
        s.Forward(2048);
        Assert.False(s.RingOff);

        static Card AfterForward(long free) { var x = Card.New(free); x.Forward(2048); return x; }
    }

    // ── the tests above can fail: each wrong host trips one ──

    [Fact]
    public void Mutant_leak_on_release_is_caught()
    {
        var c = Card.New(250, Mutant.LeakOnRelease);
        c.Live["moe"] = 1;
        Assert.Throws<DeviceMemoryAdmissionException>(() => c.Forward(2048));
        Assert.NotEmpty(c.Live);   // Sweep_runs_or_refuses_cleanly asserts Empty

        static int Chunk(long free, Mutant m) { try { return Card.New(free, m).Forward(2048); } catch (DeviceMemoryAdmissionException) { return 0; } }
        Assert.Contains(Enumerable.Range(0, 340).Select(i => 200L + 7 * i), free => Chunk(free, Mutant.LeakOnRelease) < Chunk(free, Mutant.None));   // and it costs chunk size on some cards
    }

    // ── #2343: the chunk grows back after a transient squeeze, by one doubling, only at the start of a new sequence ──

    private const int K = PrefillScratchPlanner.GrowAfterForwards;

    /// <summary>A card that had room, a squeeze that stepped the chunk down, the squeeze gone: the chunk regrows one doubling per new sequence once K forwards ran clean, never inside a sequence.</summary>
    [Fact]
    public void Chunk_recovers_after_a_transient_squeeze_one_doubling_at_a_new_sequence()
    {
        var c = Card.New(4096);
        Assert.Equal(2048, c.Forward(2048, newSequence: true));
        Assert.True(c.Planner.Yield());   // the scratch is idle between forwards, and another process takes the memory it gave back
        c.Budget = 936 * MiB;             // 512 rows is what fits
        Assert.Equal(512, c.Forward(2048, newSequence: true));
        Assert.Equal(1, c.Planner.StepDowns);
        c.Budget = 4096 * MiB;  // and lets go

        for (int i = 0; i < K - 1; i++) Assert.Equal(512, c.Forward(2048, newSequence: i % 2 == 0));   // not yet: the wait is K clean forwards, new sequence or not
        Assert.Equal(512, c.Forward(2048, newSequence: true));
        // K clean forwards ran: a forward that is NOT a new sequence still keeps the chunk, however long the wait was
        Assert.Equal(512, c.Forward(2048, newSequence: false));
        Assert.Equal(512, c.Planner.ChosenRows);
        Assert.Equal(1024, c.Forward(2048, newSequence: true));   // the new sequence takes one doubling...
        Assert.Equal(1024, c.Forward(2048, newSequence: true));   // ...and not another before K more clean forwards
        for (int i = 0; i < K; i++) c.Forward(2048);
        Assert.Equal(1024, c.Planner.ChosenRows);
        Assert.Equal(2048, c.Forward(2048, newSequence: true));
        Assert.Equal(2, c.Planner.Growths);
        Assert.Equal(2048, c.Forward(2048, newSequence: true));   // at the ceiling
        Assert.True(c.Free >= Reserve);
        Assert.False(c.RingOff);
    }

    /// <summary>A short prompt cannot prove the larger chunk, so it neither grows the chunk nor spends the wait.</summary>
    [Fact]
    public void A_forward_that_would_not_use_the_larger_chunk_does_not_grow_it()
    {
        var c = Card.New(936);
        Assert.Equal(512, c.Forward(2048));
        c.Budget = 4096 * MiB;
        for (int i = 0; i < 3 * K; i++) Assert.Equal(512, c.Forward(600, newSequence: true));   // 600 < 1024
        Assert.Equal(0, c.Planner.Growths);
        Assert.Equal(0, c.Planner.FailedGrowths);
        Assert.Equal(1024, c.Forward(2048, newSequence: true));
    }

    /// <summary>A card that stays tight: the attempts back off, the chunk never moves, nothing is left allocated by a failed attempt and the streaming ring is never given up for it.</summary>
    [Fact]
    public void A_permanently_tight_card_does_not_oscillate()
    {
        var c = Card.New(936);   // 512 rows fit, 1024 do not
        Assert.Equal(512, c.Forward(2048, newSequence: true));
        long live = c.Live.Values.Sum();
        for (int seq = 0; seq < 400; seq++)
        {
            Assert.Equal(512, c.Forward(2048, newSequence: true));
            Assert.Equal(512, c.Planner.ChosenRows);
            Assert.Equal(live, c.Live.Values.Sum());   // a failed attempt left exactly the scratch it found
            Assert.False(c.RingOff);
        }
        Assert.Equal(0, c.Planner.Growths);
        Assert.Equal(0, c.Planner.StepDowns);
        Assert.InRange(c.Planner.FailedGrowths, 1, 8);   // 400 forwards: the wait doubles up to 32 x K, so only a handful of attempts
    }

    /// <summary>An explicit chunk is the user's: never grown. A chunk that was never chosen (short prompts) has nothing to grow back.</summary>
    [Fact]
    public void Pinned_or_undecided_chunks_do_not_grow()
    {
        var c = Card.New(4096);
        for (int i = 0; i < 3 * K; i++) Assert.Equal(1024, c.Forward(2048, pinned: 1024, newSequence: true));
        Assert.Equal(0, c.Planner.ChosenRows);
        Assert.Equal(0, c.Planner.Growths);
    }

    [Fact]
    public void Mutant_forgotten_ring_is_caught() => Assert.Throws<LateAllocation>(() => Card.New(936, Mutant.ForgetRing).Forward(2048));

    [Fact]
    public void Mutant_ring_after_the_chunk_turns_streaming_off()
    {
        var c = Card.New(936, Mutant.RingAfterRows);
        c.Forward(2048);
        Assert.True(c.RingOff);   // Ring_comes_before_the_chunk asserts False at this size
    }

    [Fact]
    public void Mutant_forgotten_adapter_is_caught() => Assert.Throws<LateAllocation>(() => LateConsumer("adapter", Mutant.ForgetAdapter));

    [Fact]
    public void Mutant_forgotten_mtp_rows_are_caught() => Assert.Throws<LateAllocation>(() => LateConsumer("mtp", Mutant.ForgetMtp));

    [Fact]
    public void Mutant_forgotten_head_tile_is_caught() => Assert.Throws<LateAllocation>(() => LateConsumer("head", Mutant.ForgetHead));

    [Fact]
    public void Mutant_preparing_after_the_state_moved_is_caught()
    {
        var c = Card.New(200, Mutant.PrepareAfterMutation);
        Assert.Throws<DeviceMemoryAdmissionException>(() => c.Forward(2048));
        Assert.NotEqual(0, c.KvLength);   // the sweep asserts 0 after a refusal
    }
}
