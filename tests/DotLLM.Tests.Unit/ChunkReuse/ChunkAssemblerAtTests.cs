using System.Runtime.InteropServices;
using DotLLM.ChunkReuse;
using DotLLM.ChunkReuse.Applied;
using DotLLM.ChunkReuse.Backends;
using DotLLM.Core.Attention;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>
/// <see cref="ChunkAssembler.AssembleAt(IKvCache, int, ChunkKvEntry, string, ReadOnlySpan{int})"/> (chunks at arbitrary target positions,
/// with holes) and the applied-reuse flow it serves (<see cref="ReuseLayout"/> → assemble → <see cref="SelectiveRecomputer"/> → tail
/// prefill), on the synthetic dense <c>qwen3</c> model (F32, CPU).
/// <para>
/// Oracles: a plain prefill of the whole prompt. On the CPU a prefill is batch-invariant (G0: whole-context vs 5-row blocks is exactly 0
/// on every layer and row), so wherever the flow recomputes rows with exact inputs the result must be <b>bit-identical</b>. Layer 0 K/V
/// depend only on token and position, so there a shifted chunk must equal the model's own row within the RoPE-shift rounding bound, and
/// a recomputed hole must equal it exactly. The bit-exact checks pin the <b>CPU F32 oracle</b> only; storage in a narrower type is judged
/// by tolerance (<see cref="AssembleAt_F16Storage_WithinRounding_BelowReuseFloor"/>, an F16-rounding backend that rounds only chunk-backend
/// writes: the CPU has no F16 KV cache).
/// </para>
/// </summary>
public sealed class ChunkAssemblerAtTests : IDisposable
{
    private const string Fingerprint = "test-fingerprint";

    // prompt = Prefix | G1 | A | G2 | B | G3 | C | Tail; positions: Prefix 0..6, G1 7..8, A 9..14, G2 15, B 16..19, G3 20..21,
    // C 22..26, Tail 27..29 (length 30, fits Context = 64).
    private static readonly int[] Prefix = [12, 7, 44, 2, 19, 31, 26];
    private static readonly int[] G1 = [4, 6];
    private static readonly int[] ChunkA = [3, 17, 5, 29, 11, 40];
    private static readonly int[] G2 = [13];
    private static readonly int[] ChunkB = [8, 22, 1, 35];
    private static readonly int[] G3 = [21, 33];
    private static readonly int[] ChunkC = [27, 36, 15, 42, 18];
    private static readonly int[] Tail = [9, 14, 38];
    private static readonly int[] Prompt = [.. Prefix, .. G1, .. ChunkA, .. G2, .. ChunkB, .. G3, .. ChunkC, .. Tail];
    private const int PosA = 9, PosB = 16, PosC = 22;
    private static readonly ReuseSpan[] Hits = [new(PosA, 6), new(PosB, 4), new(PosC, 5)];

    // A different prompt used to dirty a cache's rows before a test, so an unwritten (hole) row is never accidentally correct.
    private static readonly int[] Dirt = Enumerable.Range(0, 40).Select(i => (i * 11 + 5) % SyntheticDenseGguf.Vocab).ToArray();

    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-assembleat-" + Guid.NewGuid().ToString("N"));
    private readonly ITestOutputHelper _output;

    public ChunkAssemblerAtTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_scratch);
    }

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); }
        catch (IOException) { /* best effort: a still-mapped file on Windows */ }
        catch (UnauthorizedAccessException) { }
    }

    // ---------------------------------------------------------------- AssembleAt: placement

    [Fact]
    public void AssembleAt_LeavesHole_LengthIsEnd()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 5);
        float[][] keysBefore = Snapshot(cache, keys: true, upTo: 20);
        float[][] valuesBefore = Snapshot(cache, keys: false, upTo: 20);

        new ChunkAssembler(tiny.Config).AssembleAt(cache, 12, a, Fingerprint, TokensAt((12, ChunkA)));

        Assert.Equal(12 + ChunkA.Length, cache.CurrentLength);
        int stride = tiny.KvStride;
        for (int l = 0; l < tiny.Config.NumLayers; l++)
        {
            // Rows below the old length and the hole [5, 12) are byte-identical to before.
            Assert.True(Bits(keysBefore[l].AsSpan(0, 12 * stride)).SequenceEqual(Bits(cache.KeysSpan(l)[..(12 * stride)])), $"layer {l} K below 12 changed");
            Assert.True(Bits(valuesBefore[l].AsSpan(0, 12 * stride)).SequenceEqual(Bits(cache.ValuesSpan(l)[..(12 * stride)])), $"layer {l} V below 12 changed");
            // The chunk's rows: V copied, K re-rotated by the target position.
            Assert.Equal(a.ValuesPerLayer[l], cache.ValuesSpan(l)[(12 * stride)..(18 * stride)].ToArray());
            Assert.Equal(Shifted(tiny, a.KeysPerLayer[l], 12), cache.KeysSpan(l)[(12 * stride)..(18 * stride)].ToArray());
        }
    }

    [Fact]
    public void AssembleAt_KeysEqualEncodeAtPosition()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA);
        int stride = tiny.KvStride;
        using var cache = NewCache(tiny);
        new ChunkAssembler(tiny.Config).AssembleAt(cache, PosA, a, Fingerprint, Prompt);
        Assert.Equal(PosA + ChunkA.Length, cache.CurrentLength);

        // Layer 0: the model's own key at PosA.. (it depends only on token and position) within the E1 RoPE bound, 3e-5 of the head norm.
        float[] expected = PrefillRows(tiny, [.. Prefix, .. G1, .. ChunkA], layer: 0, keys: true, from: PosA, count: ChunkA.Length);
        float[] actual = cache.KeysSpan(0)[(PosA * stride)..((PosA + ChunkA.Length) * stride)].ToArray();
        float bound = 3e-5f * MaxHeadNorm(expected, tiny.Config.HeadDim);
        Assert.True(MaxAbsDiff(a.KeysPerLayer[0], expected) > 100 * bound, "fixture cannot discriminate: unshifted keys already match");
        Assert.True(MaxAbsDiff(Shifted(tiny, a.KeysPerLayer[0], PosA + 1), expected) > 100 * bound, "fixture cannot discriminate: off by one");
        float err = MaxAbsDiff(actual, expected);
        _output.WriteLine($"layer-0 |placed K - model K at {PosA}| = {err:E3} (bound {bound:E3})");
        Assert.True(err <= bound, $"placed keys differ from the model's keys at position {PosA} by {err} > {bound}");

        // Every layer: exactly the host RoPE shift of the encoded keys by the target position.
        for (int l = 0; l < tiny.Config.NumLayers; l++)
            Assert.Equal(Shifted(tiny, a.KeysPerLayer[l], PosA), cache.KeysSpan(l)[(PosA * stride)..((PosA + ChunkA.Length) * stride)].ToArray());
    }

    [Fact]
    public void AssembleAt_AtRunningOffsets_EqualsAssemble()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA), b = Encode(tiny, ChunkB);
        var assembler = new ChunkAssembler(tiny.Config);
        using var expected = NewCache(tiny);
        assembler.Assemble(expected, [a, b], Fingerprint);
        using var actual = NewCache(tiny);
        int[] ab = TokensAt((0, ChunkA), (ChunkA.Length, ChunkB));
        assembler.AssembleAt(actual, 0, a, Fingerprint, ab);
        assembler.AssembleAt(actual, ChunkA.Length, b, Fingerprint, ab);
        using var many = NewCache(tiny);
        assembler.AssembleAt(many, [a, b], [0, ChunkA.Length], Fingerprint, ab);
        AssertRowsBitEqual(expected, actual, tiny.Config.NumLayers, expected.CurrentLength);
        AssertRowsBitEqual(expected, many, tiny.Config.NumLayers, expected.CurrentLength);
    }

    [Fact]
    public void AssembleAt_Many_EqualsSingles_WithHoles()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA), b = Encode(tiny, ChunkB), c = Encode(tiny, ChunkC);
        var assembler = new ChunkAssembler(tiny.Config);
        using SimpleKvCache singles = DirtyCache(tiny, keep: 7);
        using SimpleKvCache many = DirtyCache(tiny, keep: 7);
        assembler.AssembleAt(singles, PosA, a, Fingerprint, Prompt);
        assembler.AssembleAt(singles, PosB, b, Fingerprint, Prompt);
        assembler.AssembleAt(singles, PosC, c, Fingerprint, Prompt);
        assembler.AssembleAt(many, [a, b, c], [PosA, PosB, PosC], Fingerprint, Prompt);
        Assert.Equal(PosC + ChunkC.Length, many.CurrentLength);
        AssertRowsBitEqual(singles, many, tiny.Config.NumLayers, many.CurrentLength);
    }

    [Fact]
    public void AssembleAt_Resident_EqualsHostEntry()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        var cpu = new CpuChunkBackend(tiny.Config);
        var encoder = new ChunkEncoder(Fingerprint);
        ChunkKvEntry a = encoder.Encode(tiny.Model, cpu, ChunkA), b = encoder.Encode(tiny.Model, cpu, ChunkB);
        using ResidentChunkKvEntry ra = encoder.EncodeResident(tiny.Model, cpu, ChunkA);
        using ResidentChunkKvEntry rb = encoder.EncodeResident(tiny.Model, cpu, ChunkB);
        var assembler = new ChunkAssembler(tiny.Config, cpu);

        using SimpleKvCache host = DirtyCache(tiny, keep: 7);
        using SimpleKvCache resident = DirtyCache(tiny, keep: 7);
        using SimpleKvCache residentMany = DirtyCache(tiny, keep: 7);
        assembler.AssembleAt(host, [a, b], [PosA, PosB], Fingerprint, Prompt);
        assembler.AssembleAt(resident, PosA, ra, Fingerprint, Prompt);
        assembler.AssembleAt(resident, PosB, rb, Fingerprint, Prompt);
        assembler.AssembleAt(residentMany, [ra, rb], [PosA, PosB], Fingerprint, Prompt);
        AssertRowsBitEqual(host, resident, tiny.Config.NumLayers, host.CurrentLength);
        AssertRowsBitEqual(host, residentMany, tiny.Config.NumLayers, host.CurrentLength);
        // The entries' own caches are untouched (rows still at 0..n-1, unshifted).
        Assert.Equal(a.KeysPerLayer[1], ((SimpleKvCache)ra.Cache).KeysSpan(1)[..(ChunkA.Length * tiny.KvStride)].ToArray());
    }

    // ---------------------------------------------------------------- AssembleAt: refusals leave the destination unchanged

    [Fact]
    public void AssembleAt_BelowCurrentLength_Refused()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA);
        var assembler = new ChunkAssembler(tiny.Config);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 10);
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, 9, a, Fingerprint, TokensAt((9, ChunkA))));
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, -1, a, Fingerprint, Prompt));

        // The boundary (position == CurrentLength) is accepted.
        assembler.AssembleAt(cache, 10, a, Fingerprint, TokensAt((10, ChunkA)));
        Assert.Equal(10 + ChunkA.Length, cache.CurrentLength);
    }

    [Fact]
    public void AssembleAt_WrongFingerprint_NothingWritten()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry other = new ChunkEncoder("other-model").Encode(tiny.Model, ChunkA);
        var assembler = new ChunkAssembler(tiny.Config);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 7);
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, PosA, other, Fingerprint, Prompt));
    }

    [Fact]
    public void AssembleAt_WrongBackendTag_NothingWritten()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA) with { Backend = ChunkBackendTags.Vulkan };
        var assembler = new ChunkAssembler(tiny.Config);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 7);
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, PosA, a, Fingerprint, Prompt));
    }

    [Fact]
    public void AssembleAt_TokensDifferFromPrompt_NothingWritten()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA);
        var assembler = new ChunkAssembler(tiny.Config);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 7);
        // One position off: the prompt holds G1's last token at PosA - 1.
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, PosA - 1, a, Fingerprint, Prompt));
        // The chunk would run past the prompt's tokens.
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, PosA, a, Fingerprint, Prompt.AsSpan(0, PosA + 3)));
        // Many form: the last chunk mismatches; the earlier ones are not written either.
        ChunkKvEntry b = Encode(tiny, ChunkB), c = Encode(tiny, ChunkC);
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, [a, b, c], [PosA, PosB, PosC + 1], Fingerprint, Prompt));
        // Matching tokens are accepted.
        assembler.AssembleAt(cache, PosA, a, Fingerprint, Prompt);
    }

    [Theory]
    [InlineData(-1)] // K/V one float short: the shape check refuses it before any row is read
    [InlineData(+1)] // one float too many
    public void AssembleAt_EntryShapeMismatch_RefusedBeforeReading(int delta)
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA);
        float[][] keys = a.KeysPerLayer.Select(k => (float[])k.Clone()).ToArray();
        keys[2] = new float[keys[2].Length + delta];
        ChunkKvEntry bad = a with { KeysPerLayer = keys };
        var assembler = new ChunkAssembler(tiny.Config);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 7);
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, PosA, bad, Fingerprint, Prompt));
        ChunkKvEntry missingLayer = a with { ValuesPerLayer = a.ValuesPerLayer[..2] };
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, PosA, missingLayer, Fingerprint, Prompt));
    }

    [Fact]
    public void AssembleAt_ResidentShorterThanTokens_Refused()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        var cpu = new CpuChunkBackend(tiny.Config);
        var encoder = new ChunkEncoder(Fingerprint);
        using ResidentChunkKvEntry ra = encoder.EncodeResident(tiny.Model, cpu, ChunkA);
        var assembler = new ChunkAssembler(tiny.Config, cpu);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 7);
        ra.Cache.Rollback(ChunkA.Length - 1); // the entry's cache no longer holds all of its rows
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, PosA, ra, Fingerprint, Prompt));
        ra.Dispose();
        AssertRefusedUnchanged<ObjectDisposedException>(tiny, cache, () => assembler.AssembleAt(cache, PosA, ra, Fingerprint, Prompt));
    }

    [Fact]
    public void AssembleAt_PastCapacity_Refused()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA);
        var assembler = new ChunkAssembler(tiny.Config);
        using var cache = new SimpleKvCache(KvGeometry.FromConfig(tiny.Config, compactSlidingWindows: false), 16);
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, 11, a, Fingerprint, TokensAt((11, ChunkA))));
        assembler.AssembleAt(cache, 10, a, Fingerprint, TokensAt((10, ChunkA))); // ends exactly at capacity
        Assert.Equal(16, cache.CurrentLength);
    }

    [Fact]
    public void AssembleAt_Many_OverlappingOrDescending_Refused()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA), b = Encode(tiny, ChunkB);
        var assembler = new ChunkAssembler(tiny.Config);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 7);
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, [a, b], [PosA, PosA + ChunkA.Length - 1], Fingerprint, Prompt));
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, [b, a], [PosB, PosA], Fingerprint, Prompt));
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, [a, b], [PosA], Fingerprint, Prompt));
        // Adjacent (no hole) is accepted.
        assembler.AssembleAt(cache, [a, b], [PosA, PosA + ChunkA.Length], Fingerprint, TokensAt((PosA, ChunkA), (PosA + ChunkA.Length, ChunkB)));
    }

    [Theory]
    [InlineData(0)]  // first row write of the first chunk
    [InlineData(4)]  // a row write of the second chunk (3 layers per chunk)
    [InlineData(8)]  // the last chunk's last layer
    public void AssembleAt_WriteFailure_RollsBackToStartLength(int failAt)
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA), b = Encode(tiny, ChunkB), c = Encode(tiny, ChunkC);
        var failing = new FailingBackend(new CpuChunkBackend(tiny.Config), failAt);
        var assembler = new ChunkAssembler(tiny.Config, failing);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 7);
        float[][] keysBefore = Snapshot(cache, keys: true, upTo: 7);

        Assert.Throws<IOException>(() => assembler.AssembleAt(cache, [a, b, c], [PosA, PosB, PosC], Fingerprint, Prompt));
        Assert.Equal(7, cache.CurrentLength);
        for (int l = 0; l < tiny.Config.NumLayers; l++)
            Assert.True(Bits(keysBefore[l]).SequenceEqual(Bits(cache.KeysSpan(l))), $"layer {l} rows below the start length changed");

        // Single form, same rule.
        var failingSingle = new FailingBackend(new CpuChunkBackend(tiny.Config), Math.Min(failAt, 2));
        Assert.Throws<IOException>(() => new ChunkAssembler(tiny.Config, failingSingle).AssembleAt(cache, PosA, a, Fingerprint, Prompt));
        Assert.Equal(7, cache.CurrentLength);
    }

    [Fact]
    public void AssembleAt_EmptyPromptTokens_Refused_EveryOverload()
    {
        // The token check is mandatory: placing at explicit positions without the prompt's ids could put a chunk on other text.
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        var cpu = new CpuChunkBackend(tiny.Config);
        ChunkKvEntry a = Encode(tiny, ChunkA);
        using ResidentChunkKvEntry ra = new ChunkEncoder(Fingerprint).EncodeResident(tiny.Model, cpu, ChunkA);
        var assembler = new ChunkAssembler(tiny.Config, cpu);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 7);
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, PosA, a, Fingerprint, ReadOnlySpan<int>.Empty));
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, PosA, ra, Fingerprint, ReadOnlySpan<int>.Empty));
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, [a], [PosA], Fingerprint, ReadOnlySpan<int>.Empty));
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, [ra], [PosA], Fingerprint, ReadOnlySpan<int>.Empty));
        // Assemble (running offsets, no prompt) is unchanged.
        assembler.Assemble(cache, [a], Fingerprint);
        Assert.Equal(7 + ChunkA.Length, cache.CurrentLength);
    }

    [Fact]
    public void AssembleAt_SameLengthPromptWithDifferentIds_Refused()
    {
        // A prompt re-tokenised to the same length but with one different id inside chunk B: a length-only plan cannot see it; placement
        // must refuse it, and nothing is written, not even chunk A before it.
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        ChunkKvEntry a = Encode(tiny, ChunkA), b = Encode(tiny, ChunkB);
        int[] retokenised = (int[])Prompt.Clone();
        retokenised[PosB + 2] = (retokenised[PosB + 2] + 1) % SyntheticDenseGguf.Vocab;
        Assert.Equal(Prompt.Length, retokenised.Length);
        Assert.True(ReuseLayout.Plan(retokenised.Length, 7, Hits, retokenised, 0.2, minPlacedTokens: 1).IsReuse); // length-only plan
        var assembler = new ChunkAssembler(tiny.Config);
        using SimpleKvCache cache = DirtyCache(tiny, keep: 7);
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, [a, b], [PosA, PosB], Fingerprint, retokenised));
        AssertRefusedUnchanged<ArgumentException>(tiny, cache, () => assembler.AssembleAt(cache, PosB, b, Fingerprint, retokenised));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.2)]
    [InlineData(1.0)]
    public void Seeded_NaNFilledCache_HolesAndFutureRowsNeverRead(double budget)
    {
        // Every float of the cache buffers (all layers, K and V, every position up to capacity) is NaN before the flow starts. A read of a
        // hole before its recompute, or of a row past a query's position with zero weight (0 * NaN = NaN), would poison the output.
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        (SimpleKvCache seeded, float[] logits, ReuseLayout layout) = Seed(tiny, restored: 7, budget, nanFill: true);
        using (seeded)
        {
            Assert.True(layout.HoleRows > 0);
            Assert.All(logits, v => Assert.True(float.IsFinite(v), "first-token logits are not finite"));
            int stride = tiny.KvStride;
            for (int l = 0; l < tiny.Config.NumLayers; l++)
            {
                float[] k = seeded.KeysSpan(l)[..(Prompt.Length * stride)].ToArray();
                float[] v = seeded.ValuesSpan(l)[..(Prompt.Length * stride)].ToArray();
                for (int i = 0; i < k.Length; i++)
                {
                    Assert.True(float.IsFinite(k[i]), $"layer {l} K row {i / stride} not finite");
                    Assert.True(float.IsFinite(v[i]), $"layer {l} V row {i / stride} not finite");
                }
            }
        }
    }


    // ---------------------------------------------------------------- the applied flow: plan → AssembleAt → recompute → tail

    [Theory]
    [InlineData(0)]
    [InlineData(7)]
    [InlineData(12)] // the restored prefix cuts chunk A: A is not placed (straddles) and becomes prefill/hole territory
    public void HolesThenRecompute_EqualsFullPrefill_WhenEverythingSelected(int restored)
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        (SimpleKvCache reference, float[] referenceLogits) = FullPrefill(tiny);
        using (reference)
        {
            (SimpleKvCache seeded, float[] logits, ReuseLayout layout) = Seed(tiny, restored, budget: 1.0);
            using (seeded)
            {
                Assert.True(layout.IsReuse);
                Assert.Equal(Enumerable.Range(restored, layout.RegionEnd - restored), layout.Selection);
                Assert.Equal(Prompt.Length, seeded.CurrentLength);
                AssertRowsBitEqual(reference, seeded, tiny.Config.NumLayers, Prompt.Length);
                Assert.True(Bits(referenceLogits).SequenceEqual(Bits(logits)), "first-token logits differ from plain prefill");
            }
        }
    }

    [Fact]
    public void Seeded_NoChunkBudget_HolesRecomputed_RowsBeforeFirstPlacementExact()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        (SimpleKvCache reference, _) = FullPrefill(tiny);
        using (reference)
        {
            (SimpleKvCache seeded, float[] logits, ReuseLayout layout) = Seed(tiny, restored: 7, budget: 0);
            using (seeded)
            {
                Assert.Equal([7, 8, 15, 20, 21], layout.Selection);
                Assert.Equal(PosA, layout.FirstApproxRow);
                int stride = tiny.KvStride;

                // Lineage: every row below FirstApproxRow (restored prefix + the holes before the first chunk) is exact at every layer.
                AssertRowsBitEqual(reference, seeded, tiny.Config.NumLayers, PosA);

                // Every hole was recomputed at its own position with its own token: layer-0 rows equal the plain prefill's exactly.
                foreach (int h in layout.Selection)
                {
                    Assert.True(Bits(reference.KeysSpan(0).Slice(h * stride, stride)).SequenceEqual(Bits(seeded.KeysSpan(0).Slice(h * stride, stride))), $"hole {h} K");
                    Assert.True(Bits(reference.ValuesSpan(0).Slice(h * stride, stride)).SequenceEqual(Bits(seeded.ValuesSpan(0).Slice(h * stride, stride))), $"hole {h} V");
                }

                // Placed chunk rows at layer 0: within the RoPE bound of the model's own keys; values exact.
                foreach (ChunkPlacement p in layout.Placements)
                {
                    float[] expected = reference.KeysSpan(0).Slice(p.Position * stride, p.Length * stride).ToArray();
                    float[] actual = seeded.KeysSpan(0).Slice(p.Position * stride, p.Length * stride).ToArray();
                    Assert.True(MaxAbsDiff(actual, expected) <= 3e-5f * MaxHeadNorm(expected, tiny.Config.HeadDim), $"chunk at {p.Position} layer-0 K");
                    Assert.Equal(reference.ValuesSpan(0).Slice(p.Position * stride, p.Length * stride).ToArray(),
                        seeded.ValuesSpan(0).Slice(p.Position * stride, p.Length * stride).ToArray());
                }

                // Approximate rows do differ from plain prefill above layer 0 (the fixture is not trivially exact).
                Assert.True(MaxAbsDiff(reference.KeysSpan(2).Slice(PosB * stride, stride), seeded.KeysSpan(2).Slice(PosB * stride, stride)) > 1e-3f,
                    "fixture cannot discriminate: chunk B is exact without recompute");
                Assert.All(logits, v => Assert.True(float.IsFinite(v)));
            }
        }
    }


    // ---------------------------------------------------------------- narrower storage (F16) is judged by tolerance, not bits

    [Fact]
    public void AssembleAt_F16Storage_WithinRounding_BelowReuseFloor()
    {
        // The library moves rows only through IChunkBackend, so storage width is the backend's business. An F16-rounding backend (the
        // CPU has no F16 KV cache; Vulkan's F16 VulkanKvCache rounds the same way through IPositionedHostKvCache) must (1) place rows within
        // F16 rounding of the F32 placement, (2) leave no trace after a 100 % recompute, and (3) at a partial budget move the first-token
        // logits by much less than reuse itself does (the storage error sits below the reuse floor).
        // Limit of the simulation: only rows that pass through the chunk backend are rounded; the model's own writes (prefix, holes,
        // recompute, tail) stay F32. Claim (2) is therefore exact here only because recompute writes F32; on a real F16 cache every forward
        // write is F16 too, and the GPU test (B4) must compare with an F16 plain prefill within the G0 / G2b floors, not bits and not F32.
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        var f16 = new F16RoundingBackend(new CpuChunkBackend(tiny.Config), tiny.Config);
        ChunkKvEntry a = Encode(tiny, ChunkA);
        using SimpleKvCache exact = DirtyCache(tiny, keep: 7);
        using SimpleKvCache rounded = DirtyCache(tiny, keep: 7);
        new ChunkAssembler(tiny.Config).AssembleAt(exact, PosA, a, Fingerprint, Prompt);
        new ChunkAssembler(tiny.Config, f16).AssembleAt(rounded, PosA, a, Fingerprint, Prompt);
        int stride = tiny.KvStride;
        for (int l = 0; l < tiny.Config.NumLayers; l++)
        {
            ReadOnlySpan<float> e = exact.KeysSpan(l).Slice(PosA * stride, ChunkA.Length * stride);
            ReadOnlySpan<float> r = rounded.KeysSpan(l).Slice(PosA * stride, ChunkA.Length * stride);
            float scale = 0;
            foreach (float x in e) scale = MathF.Max(scale, MathF.Abs(x));
            float err = MaxAbsDiff(e, r);
            Assert.True(err > 0, $"layer {l}: fixture cannot discriminate, F16 rounding left the keys unchanged");
            Assert.True(err <= scale * MathF.Pow(2, -10), $"layer {l}: F16-stored keys differ by {err} (scale {scale})");
        }

        (SimpleKvCache reference, float[] plainLogits) = FullPrefill(tiny);
        using (reference)
        {
            (SimpleKvCache all, float[] allLogits, _) = Seed(tiny, restored: 7, budget: 1.0, backend: f16);
            using (all)
            {
                AssertRowsBitEqual(reference, all, tiny.Config.NumLayers, Prompt.Length);
                Assert.True(Bits(plainLogits).SequenceEqual(Bits(allLogits)));
            }

            (SimpleKvCache c32, float[] logits32, _) = Seed(tiny, restored: 7, budget: 0.2);
            (SimpleKvCache c16, float[] logits16, _) = Seed(tiny, restored: 7, budget: 0.2, backend: f16);
            using (c32)
            using (c16)
            {
                float reuseError = MaxAbsDiff(logits32, plainLogits);
                float storageError = MaxAbsDiff(logits16, logits32);
                _output.WriteLine($"first-token logits: |F32 reuse - plain| = {reuseError:E3}; |F16 reuse - F32 reuse| = {storageError:E3}");
                Assert.True(reuseError > 1e-3f, "fixture cannot discriminate: 20 % reuse already equals plain prefill");
                Assert.True(storageError <= 0.1f * reuseError, $"F16 storage moved the logits by {storageError}, not well below the reuse error {reuseError}");
            }
        }
    }

    // ---------------------------------------------------------------- helpers

    /// <summary>
    /// The applied flow on a cache dirtied with other tokens: prefill the restored prefix, plan, <see cref="ChunkAssembler.AssembleAt(IKvCache, IReadOnlyList{ChunkKvEntry}, ReadOnlySpan{int}, string, ReadOnlySpan{int})"/>,
    /// recompute the selection (CPU per run), prefill the tail; returns the cache, the last row's logits and the layout.
    /// </summary>
    private static (SimpleKvCache Cache, float[] Logits, ReuseLayout Layout) Seed(BackendSeamTests.TinyModel tiny, int restored, double budget,
        IChunkBackend? backend = null, bool nanFill = false)
    {
        SimpleKvCache cache = DirtyCache(tiny, keep: 0);
        if (nanFill)
            FillNaN(cache);
        if (restored > 0)
            using (ITensor _ = tiny.Model.Forward(Prompt[..restored], Enumerable.Range(0, restored).ToArray(), -1, cache, lastTokenLogitsOnly: true)) { }

        ReuseLayout layout = ReuseLayout.Plan(Prompt.Length, restored, Hits, Prompt, budget, minPlacedTokens: 1);
        var encoder = new ChunkEncoder(Fingerprint);
        var entries = layout.Placements.Select(p => encoder.Encode(tiny.Model, Prompt.AsSpan(p.Position, p.Length))).ToList();
        int[] positions = layout.Placements.Select(p => p.Position).ToArray();
        IChunkBackend cpu = backend ?? new CpuChunkBackend(tiny.Config);
        new ChunkAssembler(tiny.Config, cpu).AssembleAt(cache, entries, positions, Fingerprint, Prompt);
        Assert.Equal(layout.RegionEnd, cache.CurrentLength);
        SelectiveRecomputer.Recompute(tiny.Model, cpu, cache, Prompt.AsSpan(0, layout.RegionEnd), layout.Selection);
        float[] logits = LastRow(tiny, Prompt[layout.RegionEnd..], layout.RegionEnd, cache);
        return (cache, logits, layout);
    }

    /// <summary>Fills every float of every layer's K and V buffer (the whole capacity) with NaN.</summary>
    private static unsafe void FillNaN(SimpleKvCache cache)
    {
        for (int l = 0; l < cache.NumLayers; l++)
        {
            int elems = cache.MaxLength * cache.KvStrideOf(l);
            new Span<float>((void*)cache.GetKeysRef(l).DataPointer, elems).Fill(float.NaN);
            new Span<float>((void*)cache.GetValuesRef(l).DataPointer, elems).Fill(float.NaN);
        }
    }

    /// <summary>A token sequence of the cache's capacity holding <paramref name="parts"/> at their positions (other positions: a filler id).</summary>
    private static int[] TokensAt(params (int Position, int[] Ids)[] parts)
    {
        int[] tokens = Enumerable.Repeat(SyntheticDenseGguf.Vocab - 1, SyntheticDenseGguf.Context).ToArray();
        foreach ((int position, int[] ids) in parts) ids.CopyTo(tokens, position);
        return tokens;
    }


    private static (SimpleKvCache Cache, float[] Logits) FullPrefill(BackendSeamTests.TinyModel tiny)
    {
        SimpleKvCache cache = NewCache(tiny);
        return (cache, LastRow(tiny, Prompt, 0, cache));
    }

    private static unsafe float[] LastRow(BackendSeamTests.TinyModel tiny, int[] ids, int start, IKvCache cache)
    {
        using ITensor logits = tiny.Model.Forward(ids, Enumerable.Range(start, ids.Length).ToArray(), -1, cache, lastTokenLogitsOnly: true);
        int vocab = logits.Shape[1];
        int row = logits.Shape[0] - 1;
        return new ReadOnlySpan<float>((float*)logits.DataPointer + (long)row * vocab, vocab).ToArray();
    }

    private static ChunkKvEntry Encode(BackendSeamTests.TinyModel tiny, int[] ids) => new ChunkEncoder(Fingerprint).Encode(tiny.Model, ids);

    private static SimpleKvCache NewCache(BackendSeamTests.TinyModel tiny)
        => new(KvGeometry.FromConfig(tiny.Config, compactSlidingWindows: false), SyntheticDenseGguf.Context);

    /// <summary>A cache whose rows <c>[0, 40)</c> hold a prefill of other tokens, cut back to <paramref name="keep"/> rows.</summary>
    private static SimpleKvCache DirtyCache(BackendSeamTests.TinyModel tiny, int keep)
    {
        SimpleKvCache cache = NewCache(tiny);
        using (ITensor _ = tiny.Model.Forward(Dirt, Enumerable.Range(0, Dirt.Length).ToArray(), -1, cache, lastTokenLogitsOnly: true)) { }
        cache.Rollback(keep);
        return cache;
    }

    private static float[] PrefillRows(BackendSeamTests.TinyModel tiny, int[] ids, int layer, bool keys, int from, int count)
    {
        using var cache = NewCache(tiny);
        using (ITensor _ = tiny.Model.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, cache, lastTokenLogitsOnly: true)) { }
        ReadOnlySpan<float> all = keys ? cache.KeysSpan(layer) : cache.ValuesSpan(layer);
        return all.Slice(from * tiny.KvStride, count * tiny.KvStride).ToArray();
    }

    private static float[] Shifted(BackendSeamTests.TinyModel tiny, float[] keys, int delta)
    {
        float[] k = (float[])keys.Clone();
        RopeShift.Apply(k, tiny.Config.HeadDim, delta, RopeParameters.FromConfig(tiny.Config));
        return k;
    }

    /// <summary>Raw rows of every layer up to <paramref name="upTo"/> positions (read through the full buffer, not the live length).</summary>
    private static float[][] Snapshot(SimpleKvCache cache, bool keys, int upTo)
    {
        int stride = cache.KvStrideOf(0);
        var rows = new float[cache.NumLayers][];
        for (int l = 0; l < cache.NumLayers; l++)
        {
            TensorRef r = keys ? cache.GetKeysRef(l) : cache.GetValuesRef(l);
            unsafe { rows[l] = new ReadOnlySpan<float>((void*)r.DataPointer, upTo * stride).ToArray(); }
        }
        return rows;
    }

    private static void AssertRefusedUnchanged<TException>(BackendSeamTests.TinyModel tiny, SimpleKvCache cache, Action act)
        where TException : Exception
    {
        int length = cache.CurrentLength;
        float[][] keys = Snapshot(cache, keys: true, upTo: cache.MaxLength);
        float[][] values = Snapshot(cache, keys: false, upTo: cache.MaxLength);
        Assert.ThrowsAny<TException>(act);
        Assert.Equal(length, cache.CurrentLength);
        float[][] keysAfter = Snapshot(cache, keys: true, upTo: cache.MaxLength);
        float[][] valuesAfter = Snapshot(cache, keys: false, upTo: cache.MaxLength);
        for (int l = 0; l < tiny.Config.NumLayers; l++)
        {
            Assert.True(Bits(keys[l]).SequenceEqual(Bits(keysAfter[l])), $"layer {l} K buffer changed by a refused call");
            Assert.True(Bits(values[l]).SequenceEqual(Bits(valuesAfter[l])), $"layer {l} V buffer changed by a refused call");
        }
    }

    private static void AssertRowsBitEqual(SimpleKvCache expected, SimpleKvCache actual, int layers, int rows)
    {
        int stride = expected.KvStrideOf(0);
        for (int l = 0; l < layers; l++)
        {
            Assert.True(Bits(expected.KeysSpan(l)[..(rows * stride)]).SequenceEqual(Bits(actual.KeysSpan(l)[..(rows * stride)])), $"layer {l} K differs");
            Assert.True(Bits(expected.ValuesSpan(l)[..(rows * stride)]).SequenceEqual(Bits(actual.ValuesSpan(l)[..(rows * stride)])), $"layer {l} V differs");
        }
    }

    private static ReadOnlySpan<byte> Bits(ReadOnlySpan<float> f) => MemoryMarshal.AsBytes(f);

    private static float MaxHeadNorm(ReadOnlySpan<float> rows, int headDim)
    {
        float max = 0;
        for (int o = 0; o < rows.Length; o += headDim)
        {
            float s = 0;
            for (int i = 0; i < headDim; i++) s += rows[o + i] * rows[o + i];
            max = MathF.Max(max, MathF.Sqrt(s));
        }
        return max;
    }

    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    /// <summary>
    /// Emulates F16 KV storage on the CPU: every row written, copied or re-rotated through it is rounded to <see cref="Half"/> and back (as
    /// an F16 <c>VulkanKvCache</c> stores what <c>IPositionedHostKvCache.WriteRows</c> hands it). Rows the model's own forward writes stay F32.
    /// </summary>
    private sealed class F16RoundingBackend(CpuChunkBackend inner, DotLLM.Core.Models.ModelConfig config) : IChunkBackend
    {
        public string Tag => inner.Tag;
        public int ForwardDeviceId => inner.ForwardDeviceId;
        public RopeParameters? Rope => inner.Rope;
        public IKvCache CreateCache(int maxSeqLen) => inner.CreateCache(maxSeqLen);
        public void RequireCache(IKvCache cache) => inner.RequireCache(cache);
        public void ReadRows(IKvCache cache, int layer, int startPos, int count, Span<float> k, Span<float> v) => inner.ReadRows(cache, layer, startPos, count, k, v);

        public void WriteRows(IKvCache cache, int layer, int startPos, ReadOnlySpan<float> k, ReadOnlySpan<float> v)
            => inner.WriteRows(cache, layer, startPos, Round(k), Round(v));

        public void CopyRows(IKvCache source, int layer, int srcStart, IKvCache destination, int dstStart, int count)
        {
            int elems = count * ((SimpleKvCache)source).KvStrideOf(layer);
            float[] k = new float[elems], v = new float[elems];
            inner.ReadRows(source, layer, srcStart, count, k, v);
            WriteRows(destination, layer, dstStart, k, v);
        }

        public void ShiftKeys(IKvCache cache, int startPos, int count, int delta, RopeParameters rope)
        {
            inner.ShiftKeys(cache, startPos, count, delta, rope);
            for (int l = 0; l < config.NumLayers; l++)
            {
                if (config.IsNoRopeLayer(l)) continue;
                int elems = count * ((SimpleKvCache)cache).KvStrideOf(l);
                float[] k = new float[elems], v = new float[elems];
                inner.ReadRows(cache, l, startPos, count, k, v);
                inner.WriteRows(cache, l, startPos, Round(k), v);
            }
        }

        private static float[] Round(ReadOnlySpan<float> x)
        {
            float[] r = new float[x.Length];
            for (int i = 0; i < x.Length; i++) r[i] = (float)(Half)x[i];
            return r;
        }
    }

    /// <summary>Delegates to a real backend and throws <see cref="IOException"/> at the given row operation (0-based).</summary>
    private sealed class FailingBackend(IChunkBackend inner, int failAtRowOp) : IChunkBackend
    {
        private int _rowOps;
        public string Tag => inner.Tag;
        public int ForwardDeviceId => inner.ForwardDeviceId;
        public RopeParameters? Rope => inner.Rope;
        public IKvCache CreateCache(int maxSeqLen) => inner.CreateCache(maxSeqLen);
        public void RequireCache(IKvCache cache) => inner.RequireCache(cache);
        public void ReadRows(IKvCache cache, int layer, int startPos, int count, Span<float> k, Span<float> v) => inner.ReadRows(cache, layer, startPos, count, k, v);
        public void ShiftKeys(IKvCache cache, int startPos, int count, int delta, RopeParameters r) => inner.ShiftKeys(cache, startPos, count, delta, r);

        public void WriteRows(IKvCache cache, int layer, int startPos, ReadOnlySpan<float> k, ReadOnlySpan<float> v)
        {
            Tick();
            inner.WriteRows(cache, layer, startPos, k, v);
        }

        public void CopyRows(IKvCache source, int layer, int srcStart, IKvCache destination, int dstStart, int count)
        {
            Tick();
            inner.CopyRows(source, layer, srcStart, destination, dstStart, count);
        }

        private void Tick()
        {
            if (_rowOps++ == failAtRowOp) throw new IOException("injected failure (device lost, allocation)");
        }
    }
}
