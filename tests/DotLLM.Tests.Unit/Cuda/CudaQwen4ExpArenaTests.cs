using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;
using ArenaModel = DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>#2349: the layout of the qwen4exp stage arena, without a GPU, at the widths of Qwen4-35B-A3B.</summary>
public sealed class Q4StageArenaLayoutTests(ITestOutputHelper output)
{
    internal static readonly Q4ArenaShape Real = new(
        Hidden: 2048, Streams: 4, LowRank: 256, Elem: 2, QElems: 4096, KvElems: 512, IdxQ: 512, IdxK: 128, ConvDim: 8192, ConvKernel: 4, GdnK: 2048, GdnV: 4096, GdnHeads: 32,
        Experts: 256, TopK: 8, MoeInter: 512, SharedInter: 512, PleEmb: 2048, PlePacked: 1152, Mtp: false, Sharing: Q4ArenaSharing.None, Mutant: Q4ArenaMutant.None);

    private static double KiBPerRow(Q4ArenaShape s) => (Q4StageArena.Build(s, 2048).Bytes - Q4StageArena.Build(s, 1024).Bytes) / 1024.0 / 1024;

    [Theory]
    [InlineData(Q4ArenaSharing.None, 494.30)]
    [InlineData(Q4ArenaSharing.MoeWithTokenMixers, 317.14)]
    [InlineData(Q4ArenaSharing.TokenMixers, 280.80)]
    [InlineData(Q4ArenaSharing.Stages, 177.16)]
    [InlineData(Q4ArenaSharing.WithinStages, 97.16)]
    public void Bytes_per_row(object sharing, double kib)
    {
        double got = KiBPerRow(Real with { Sharing = (Q4ArenaSharing)sharing });
        output.WriteLine($"{sharing}: {got:F2} KiB per row");
        Assert.Equal(kib, got, 0.02);
    }

    [Fact]
    public void Buffers_that_conflict_never_overlap()
    {
        foreach (var sharing in Enum.GetValues<Q4ArenaSharing>())
            foreach (bool mtp in new[] { false, true })
                foreach (int rows in new[] { 1, 5, 512, 2048 })
                {
                    var a = Q4StageArena.Build(Real with { Sharing = sharing, Mtp = mtp }, rows);
                    var all = a.Placed.ToArray();
                    bool aliased = sharing >= Q4ArenaSharing.WithinStages;
                    Assert.Equal((int)Q4Buf.Count - (mtp ? 0 : 1) - (aliased ? 2 : 0), all.Length);
                    Assert.Equal(aliased, a[Q4Buf.DownBatch].Offset == a[Q4Buf.Gathered].Offset);
                    Assert.Equal(aliased, a[Q4Buf.SiluBatch].Offset == a[Q4Buf.GateBatch].Offset);
                    int shared = 0;
                    for (int i = 0; i < all.Length; i++)
                    {
                        Assert.True(all[i].Offset % 512 == 0 && all[i].End <= a.Bytes);
                        for (int j = 0; j < i; j++)
                        {
                            bool overlap = all[i].Offset < all[j].End && all[j].Offset < all[i].End;
                            if (overlap) { shared++; Assert.False(Q4StageArena.Conflicts(all[i], all[j], sharing), $"{all[i]} over {all[j]}"); }
                        }
                    }
                    Assert.Equal(sharing != Q4ArenaSharing.None, shared > 0);
                }
    }
}

/// <summary>
/// #2349 on the device: buffers that share memory are never live together. The reference runs every buffer in its own memory; the shared layouts must give bit-identical logits with
/// the arena filled with NaN at every stage boundary, over K/V formats, MTP drafts, the CPU-expert leg, an adapter and checkpoints. The mutants show both halves of the check can fail.
/// </summary>
[Collection(CudaCollection.Name)]
[Trait("Category", "GPU")]
public sealed unsafe class CudaQwen4ExpArenaTests(ITestOutputHelper output) : IDisposable
{
    // The routed experts are the widest stage here, as on the 35B (top-6 of 256-wide experts): with a narrower one they would never reach the mixers' later buffers.
    private static readonly Q4eGeometry Geo = Qwen4ExpRandomGguf.TqQsa with { Context = 2048, TopK = 6, MoeInter = 256 };
    private readonly List<IDisposable> _owned = [];
    private readonly List<string> _files = [];
    private string? _trunk, _trunkWide, _head;

    /// <summary>
    /// A GDN wide enough that the fused q/k/v split spans many waves of blocks (#2583): q, k and v tile the fused rows exactly, so a split that writes over its own source is a race between
    /// blocks, and it only shows once later blocks start after earlier ones have written. At the default 2 + 2 + 4 heads of 16 (a 128-wide row, 16K elements in a 128-row chunk) every
    /// block is resident at once, all reads finish before the first write lands, and the overlap changes nothing.
    /// </summary>
    private static readonly Q4eGeometry WideGdn = Geo with { Nk = 4, Nv = 8, DState = 64 };
    private const int WideChunkRows = 512;

    public void Dispose()
    {
        CudaMoeFfn.TestBucketWave = 0;
        for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose();
        foreach (string f in _files) try { File.Delete(f); } catch (IOException) { }
    }

    private string Write(byte[] gguf)
    {
        string p = Path.Combine(Path.GetTempPath(), "dotllm-q4e-arena-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(p, gguf);
        _files.Add(p);
        return p;
    }

    private ArenaModel Load(string kv = "f16", bool mtp = false, bool cpuMoe = false, CudaQwen4ExpPrecision precision = CudaQwen4ExpPrecision.Compact, bool wideGdn = false)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string trunk = wideGdn ? (_trunkWide ??= Write(Qwen4ExpRandomGguf.Build(WideGdn, Q4eQuant.Q8Q51))) : (_trunk ??= Write(Qwen4ExpRandomGguf.Build(Geo, Q4eQuant.Q8Q51)));
        var m = Q4eCudaRig.LoadCuda(trunk, ptx, precision, out GgufFile g, cpuMoe ? new MoeOffloadOptions { CpuMoeLayers = 4, CpuThreads = 4 } : null);
        _owned.Add(g);
        _owned.Add(m);
        if (kv == "q8_0") m.ConfigureKvStorage(true);
        if (kv == "tq4") Assert.True(m.TryPrepareInPlaceTurboQuantKv(new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: 4)));
        if (mtp) m.AttachMtpHead(_head ??= Write(Qwen4ExpRandomGguf.BuildMtpOnly(Geo, Q4eQuant.Q8Q51)));
        return m;
    }

    /// <summary>Prefill in several chunks, short turns, a decode step, draft steps, a checkpoint that is restored, and the all-rows head; every logit of it.</summary>
    private static List<float[]> Run(ArenaModel m, bool mtp, DotLLM.Core.Lora.ILoraAdapter? adapter, Q4ArenaSharing sharing, bool poison, Q4ArenaMutant mutant = Q4ArenaMutant.None, int chunkRows = 128)
    {
        m.Q4Scratch.Yield();
        m.Q4Sharing = sharing;
        m.Q4ArenaMutation = mutant;
        m.Q4PoisonStages = poison;
        m.Q4ChunkRows = chunkRows;
        CudaMoeFfn.TestBucketWave = 3;   // experts in waves, as a streamed layer runs them (streaming itself needs an NVIDIA card)
        long poisoned = m.Q4PoisonedStages;
        var kv = m.CreateKvCache(600);
        using var st = mtp ? m.CreateMtpState(600) : null;
        var got = new List<float[]>();
        int vocab = m.Config.VocabSize, at = 0;
        void Step(int n, bool lastOnly)
        {
            var ids = VulkanQwen4ExpParityTests.Ids(n, vocab, seed: 71);
            var pos = Enumerable.Range(at, n).ToArray();
            using var t = st is not null ? m.Forward(ids, pos, -1, kv, null, st, lastOnly)
                : adapter is not null ? m.Forward(ids, pos, -1, kv, adapter) : m.Forward(ids, pos, -1, kv, lastOnly);
            got.Add(new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * vocab).ToArray());
            at += n;
        }
        Step(300, true);
        Step(1, true);
        if (st is not null)
            for (int i = 0; i < 2; i++)
                got.Add([m.ForwardMtpArgMax(st, 3 + i, at + i)]);
        object checkpoint = m.CheckpointRecurrentState()!;
        int mark = at;
        Step(5, false);
        kv.Rollback(mark);
        st?.Rollback(mark);
        m.RestoreRecurrentState(checkpoint);
        at = mark;
        Step(40, false);
        Step(1, true);
        Assert.Equal(poison, m.Q4PoisonedStages > poisoned);
        (checkpoint as IDisposable)?.Dispose();
        return got;
    }

    /// <summary>Two buffers of one stage that are live together but share memory change the logits, poison or not.</summary>
    [SkippableTheory]
    [InlineData(Q4ArenaMutant.GdnFusedEndsEarly)]
    [InlineData(Q4ArenaMutant.QsaFusedEndsEarly)]
    [InlineData(Q4ArenaMutant.DownOneRowLate)]
    public void Mutant_buffers_live_together_are_caught(object mutant)
    {
        bool wide = (Q4ArenaMutant)mutant == Q4ArenaMutant.GdnFusedEndsEarly;
        int rows = wide ? WideChunkRows : 128;
        var m = Load(wideGdn: wide);
        var want = Run(m, false, null, Q4ArenaSharing.None, poison: false, chunkRows: rows);
        // Control: the same shared layout without the mutant gives the separate-memory logits bit for bit, so the damage below is the mutant and not the wider fixture.
        Assert.Equal(0, Differing(want, Run(m, false, null, Q4StageArena.Default, poison: false, chunkRows: rows)));
        int damaged = Damage(want, m, Q4StageArena.Default, poison: false, (Q4ArenaMutant)mutant, rows);
        output.WriteLine($"{mutant}: {damaged} of {want.Sum(w => w.Length)} values differ");
        Assert.True(damaged > 0);
    }

    /// <summary>Values a mutant changes; a run it ends outright (NaN reaches the next router, which then selects no expert, and the gather of zero rows is refused) counts as all of them.</summary>
    private static int Damage(List<float[]> want, ArenaModel m, Q4ArenaSharing sharing, bool poison, Q4ArenaMutant mutant, int chunkRows = 128)
    {
        try { return Differing(want, Run(m, false, null, sharing, poison, mutant, chunkRows)); }
        catch (DotLLM.Cuda.Interop.CudaException) { return want.Sum(w => w.Length); }
    }

    private static int Differing(List<float[]> a, List<float[]> b)
    {
        Assert.Equal(a.Count, b.Count);
        int n = 0;
        for (int s = 0; s < a.Count; s++)
        {
            Assert.Equal(a[s].Length, b[s].Length);
            for (int i = 0; i < a[s].Length; i++) if (BitConverter.SingleToInt32Bits(a[s][i]) != BitConverter.SingleToInt32Bits(b[s][i])) n++;
        }
        return n;
    }

    [SkippableTheory]
    [InlineData("f16", false, false, false, false)]
    [InlineData("q8_0", false, false, false, false)]
    [InlineData("tq4", true, false, false, false)]
    [InlineData("f16", true, false, false, false)]
    [InlineData("f16", true, true, false, false)]
    [InlineData("f16", false, false, true, false)]
    [InlineData("f16", false, true, true, false)]
    [InlineData("f16", false, false, false, true)]
    public void Shared_memory_gives_the_logits_of_separate_memory(string kv, bool mtp, bool cpuMoe, bool lora, bool reference)
    {
        var m = Load(kv, mtp, cpuMoe, reference ? CudaQwen4ExpPrecision.Reference : CudaQwen4ExpPrecision.Compact);
        using var adapter = lora ? Adapter(m) : null;
        var want = Run(m, mtp, adapter, Q4ArenaSharing.None, poison: false);
        long separate = m.Q4Arena!.Bytes;
        Assert.All(want, w => Assert.All(w, x => Assert.True(float.IsFinite(x))));
        Assert.Equal(0, Differing(want, Run(m, mtp, adapter, Q4ArenaSharing.None, poison: false)));   // the comparison itself is deterministic here
        foreach (var sharing in Enum.GetValues<Q4ArenaSharing>())
        {
            int diff = Differing(want, Run(m, mtp, adapter, sharing, poison: true));
            output.WriteLine($"kv={kv} mtp={mtp} cpuMoe={cpuMoe} lora={lora} reference={reference} {sharing}: {diff} of {want.Sum(w => w.Length)} values differ, arena {m.Q4Arena!.Bytes:N0} of {separate:N0} B");
            Assert.Equal(0, diff);
            if (sharing == Q4ArenaSharing.None) Assert.Equal(separate, m.Q4Arena.Bytes); else Assert.True(m.Q4Arena.Bytes < separate);
        }
    }

    /// <summary>The poison has teeth of its own: with separate memory a value kept in the arena across a stage survives unnoticed, and only the NaN fill finds it. Shared memory loses it outright.</summary>
    [SkippableFact]
    public void Mutant_a_value_kept_across_a_stage_is_caught()
    {
        var m = Load();
        var want = Run(m, false, null, Q4ArenaSharing.None, poison: false);
        Assert.Equal(0, Differing(want, Run(m, false, null, Q4ArenaSharing.None, poison: false, Q4ArenaMutant.SharedInputInArena)));
        int poisoned = Damage(want, m, Q4ArenaSharing.None, poison: true, Q4ArenaMutant.SharedInputInArena);
        int shared = Damage(want, m, Q4StageArena.Default, poison: false, Q4ArenaMutant.SharedInputInArena);
        output.WriteLine($"values that differ: {poisoned} with the poison, {shared} with shared memory, of {want.Sum(w => w.Length)}");
        Assert.True(poisoned > 0 && shared > 0);
    }

    /// <summary>Rank-8 deltas on one site of every stage that uses the arena: gated-residual mixer, GDN, QSA, router, shared expert, and gate / up / down of every routed expert.</summary>
    private static DotLLM.Core.Lora.LoraAdapter Adapter(ArenaModel m)
    {
        const int rank = 8;
        int h = m.Config.HiddenSize, hc = Geo.Streams * h, nE = Geo.Experts;
        int qkv = (2 * Geo.Nk + Geo.Nv) * Geo.DState, v = Geo.Nv * Geo.DState, q = Geo.Heads * Geo.HeadDim;
        var mlp = new List<(string, int, int)> { ("mlp.gate", h, nE), ("mlp.shared_expert.gate_proj", h, Geo.SharedInter), ("mlp.shared_expert.down_proj", Geo.SharedInter, h),
            ("attn_hyper_connection.input_mix_weight_down", hc, Geo.HcLowRank), ("mlp_hyper_connection.input_mix_weight_up", Geo.HcLowRank, hc) };
        for (int e = 0; e < nE; e++) mlp.AddRange([($"mlp.experts.{e}.gate_proj", h, Geo.MoeInter), ($"mlp.experts.{e}.up_proj", h, Geo.MoeInter), ($"mlp.experts.{e}.down_proj", Geo.MoeInter, h)]);
        var gdn = new (string, int, int)[] { ("in_proj_qkv", h, qkv), ("in_proj_z", h, v), ("out_proj", v, h) };
        var qsa = new (string, int, int)[] { ("q_proj", h, 2 * q), ("k_proj", h, Geo.KvHeads * Geo.HeadDim), ("o_proj", q, h) };
        var a = new DotLLM.Core.Lora.LoraAdapter("arena", rank, 8f, mlp.Concat(gdn).Concat(qsa).Select(s => s.Item1).ToList());
        var rng = new Random(5);
        for (int l = 0; l < m.Config.NumLayers; l++)
            foreach (var (proj, i, o) in mlp.Concat((l + 1) % 4 == 0 ? qsa : gdn))
            {
                nint pa = DotLLM.Core.Lora.LoraAdapter.AllocAligned(o * rank), pb = DotLLM.Core.Lora.LoraAdapter.AllocAligned(rank * i);
                foreach (ref float x in new Span<float>((void*)pa, o * rank)) x = (float)(rng.NextDouble() - 0.5) * 0.1f;
                foreach (ref float x in new Span<float>((void*)pb, rank * i)) x = (float)(rng.NextDouble() - 0.5) * 0.1f;
                a.AddLayerWeights(l, proj, new DotLLM.Core.Lora.LoraLayerWeights(pa, pb, i, o));
            }
        return a;
    }
}
