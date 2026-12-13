namespace DotLLM.Cuda.Architectures;

/// <summary>The stages of a qwen4exp layer that use row scratch. They run one after another on one stream, and nothing in the arena outlives the stage that wrote it.</summary>
internal enum Q4ScratchStage : byte
{
    /// <summary>Gated-residual read, and the MTP head's front (which uses the same group-norm and mix rows).</summary>
    Mixer,
    /// <summary>n-gram (PLE) branch.</summary>
    Ple,
    /// <summary>GDN token mixer.</summary>
    Gdn,
    /// <summary>QSA token mixer, and the MTP head's dense attention.</summary>
    Qsa,
    /// <summary>Routing and routed experts (device, streamed and CPU leg).</summary>
    Moe,
    /// <summary>Shared expert, after the routed experts are summed.</summary>
    Shared,
}

/// <summary>The row buffers of <see cref="Q4StageArena"/>.</summary>
internal enum Q4Buf : byte
{
    Xn, Low, Mix, MtpCat,
    PleEmb, PleKey, PleVal, PleNormed, PleGate, PleRows,
    GdnQkv, GdnZ, GdnAlpha, GdnBeta, GdnConvInput, GdnQ, GdnK, GdnV, GdnOut,
    QGate, Q, Gate, K, V, Iq, Ik, AttnOut,
    TopkIdx, TopkWeight, TokenIndices, RowScale, Gathered, GateBatch, UpBatch, SiluBatch, DownBatch, Logits,
    SharedGate, SharedUp, SharedSilu, SharedDown, SharedScale,
    Count,
}

/// <summary>Which buffers of a <see cref="Q4StageArena"/> may share memory. Production uses <see cref="Q4StageArena.Default"/>; the lower levels are the reference of the bit-identity tests and measure each step.</summary>
internal enum Q4ArenaSharing : byte
{
    /// <summary>Every buffer has its own memory.</summary>
    None,
    /// <summary>The routed experts share with both token mixers.</summary>
    MoeWithTokenMixers,
    /// <summary>The two token mixers share too: a layer runs one or the other.</summary>
    TokenMixers,
    /// <summary>All stages share: the gated-residual mixer, the n-gram branch and the shared expert too.</summary>
    Stages,
}

/// <summary>Deliberate layout and liveness mistakes for the aliasing tests (none in production).</summary>
internal enum Q4ArenaMutant : byte
{
    None,
    /// <summary>The shared expert's input is kept in the arena across the routed-expert stage.</summary>
    SharedInputInArena,
}

/// <summary>
/// Per-row widths of everything in the arena. <c>Elem</c>: bytes per element of the mixer and indexer scratch (2 compact, 4 reference arm).
/// <c>PleEmb</c>: n-gram embedding elements per row (0 = no device branch). <c>PlePacked</c>: packed n-gram table bytes per row.
/// </summary>
internal readonly record struct Q4ArenaShape(
    int Hidden, int Streams, int LowRank, int Elem, int QElems, int KvElems, int IdxQ, int IdxK, int ConvDim, int ConvKernel, int GdnK, int GdnV, int GdnHeads,
    int Experts, int TopK, int MoeInter, int SharedInter, int PleEmb, long PlePacked, bool Mtp, Q4ArenaSharing Sharing, Q4ArenaMutant Mutant);

/// <summary>
/// One device allocation for the row scratch of the qwen4exp host (#2349): which buffer lives where. Separate allocations cost ~560 KiB per row at the 35B's widths, so only a 512-row
/// chunk fitted beside 27 CPU-expert layers on a 12 GB card and every chunk uploaded its experts again. Each buffer declares its stage, and buffers whose stages may share are
/// placed over each other, so the sharing follows from the declarations. Pure: no device call, so the layout is tested without a GPU.
/// </summary>
/// <remarks>
/// <b>Adding a buffer:</b> declare it in <see cref="Build"/> in the stage that writes and reads it. One that must outlive its stage does not belong here.
/// <c>CudaQwen4ExpArenaTests</c> fills the arena with NaN at every stage boundary, so a buffer read in a later stage shows up as wrong logits.
/// </remarks>
internal sealed class Q4StageArena
{
    /// <summary>The sharing production runs with.</summary>
    internal const Q4ArenaSharing Default = Q4ArenaSharing.Stages;

    private const long Align = 512;

    /// <summary>One placed buffer.</summary>
    internal readonly record struct Region(Q4Buf Buf, Q4ScratchStage Stage, long Offset, long Bytes)
    {
        public long End => Offset + Bytes;
    }

    private readonly Region[] _regions = new Region[(int)Q4Buf.Count];   // Bytes == 0: not present in this shape
    private readonly List<Q4Buf> _placed = [];

    public Q4ArenaShape Shape { get; }
    public int Rows { get; }
    /// <summary>Size of the allocation.</summary>
    public long Bytes { get; private set; }
    public Region this[Q4Buf buf] => _regions[(int)buf];
    public IEnumerable<Region> Placed => _placed.Select(b => _regions[(int)b]);

    private Q4StageArena(in Q4ArenaShape shape, int rows) { Shape = shape; Rows = rows; }

    /// <summary>Lays out a chunk of <paramref name="rows"/> rows.</summary>
    public static Q4StageArena Build(in Q4ArenaShape s, int rows)
    {
        var a = new Q4StageArena(s, rows);
        const int F = sizeof(float);
        long r = rows, e = s.Elem, streams = (long)s.Streams * s.Hidden;

        // ── GDN ──
        a.Add(Q4Buf.GdnQkv, Q4ScratchStage.Gdn, r * s.ConvDim * F);
        a.Add(Q4Buf.GdnZ, Q4ScratchStage.Gdn, r * s.GdnV * F);
        a.Add(Q4Buf.GdnAlpha, Q4ScratchStage.Gdn, r * s.GdnHeads * F);
        a.Add(Q4Buf.GdnBeta, Q4ScratchStage.Gdn, r * s.GdnHeads * F);
        a.Add(Q4Buf.GdnConvInput, Q4ScratchStage.Gdn, (s.ConvKernel - 1 + r) * s.ConvDim * F);
        a.Add(Q4Buf.GdnQ, Q4ScratchStage.Gdn, r * s.GdnK * F);
        a.Add(Q4Buf.GdnK, Q4ScratchStage.Gdn, r * s.GdnK * F);
        a.Add(Q4Buf.GdnV, Q4ScratchStage.Gdn, r * s.GdnV * F);
        a.Add(Q4Buf.GdnOut, Q4ScratchStage.Gdn, r * s.GdnV * F);

        // ── QSA / MTP attention ──
        a.Add(Q4Buf.QGate, Q4ScratchStage.Qsa, r * 2 * s.QElems * F);
        a.Add(Q4Buf.Q, Q4ScratchStage.Qsa, r * s.QElems * F);
        a.Add(Q4Buf.Gate, Q4ScratchStage.Qsa, r * s.QElems * F);
        a.Add(Q4Buf.K, Q4ScratchStage.Qsa, r * s.KvElems * F);
        a.Add(Q4Buf.V, Q4ScratchStage.Qsa, r * s.KvElems * F);
        a.Add(Q4Buf.Iq, Q4ScratchStage.Qsa, r * s.IdxQ * e);
        a.Add(Q4Buf.Ik, Q4ScratchStage.Qsa, r * s.IdxK * e);
        a.Add(Q4Buf.AttnOut, Q4ScratchStage.Qsa, r * s.QElems * F);

        // ── routed experts: top-k assignments per row ──
        if (s.Experts > 0)
        {
            long n = r * s.TopK;
            a.Add(Q4Buf.TopkIdx, Q4ScratchStage.Moe, n * sizeof(int));
            a.Add(Q4Buf.TopkWeight, Q4ScratchStage.Moe, n * F);
            a.Add(Q4Buf.TokenIndices, Q4ScratchStage.Moe, 2 * n * sizeof(int));
            a.Add(Q4Buf.RowScale, Q4ScratchStage.Moe, n * F);
            a.Add(Q4Buf.Gathered, Q4ScratchStage.Moe, n * s.Hidden * F);
            a.Add(Q4Buf.GateBatch, Q4ScratchStage.Moe, n * s.MoeInter * F);
            a.Add(Q4Buf.UpBatch, Q4ScratchStage.Moe, n * s.MoeInter * F);
            a.Add(Q4Buf.SiluBatch, Q4ScratchStage.Moe, n * s.MoeInter * F);
            a.Add(Q4Buf.DownBatch, Q4ScratchStage.Moe, n * s.Hidden * F);
            a.Add(Q4Buf.Logits, Q4ScratchStage.Moe, r * s.Experts * F);
        }

        // ── gated-residual mixer / MTP front ──
        a.Add(Q4Buf.Xn, Q4ScratchStage.Mixer, r * streams * e);
        a.Add(Q4Buf.Mix, Q4ScratchStage.Mixer, r * streams * e);
        a.Add(Q4Buf.Low, Q4ScratchStage.Mixer, r * s.LowRank * e);
        if (s.Mtp) a.Add(Q4Buf.MtpCat, Q4ScratchStage.Mixer, r * 2 * streams * e);

        // ── n-gram branch ──
        if (s.PleEmb > 0)
        {
            a.Add(Q4Buf.PleEmb, Q4ScratchStage.Ple, r * s.PleEmb * sizeof(ushort));
            a.Add(Q4Buf.PleKey, Q4ScratchStage.Ple, r * streams * sizeof(ushort));
            a.Add(Q4Buf.PleVal, Q4ScratchStage.Ple, r * s.Hidden * sizeof(ushort));
            a.Add(Q4Buf.PleNormed, Q4ScratchStage.Ple, r * streams * F);
            a.Add(Q4Buf.PleGate, Q4ScratchStage.Ple, r * s.Streams * F);
            a.Add(Q4Buf.PleRows, Q4ScratchStage.Ple, r * s.PlePacked);
        }

        // ── shared expert ──
        if (s.SharedInter > 0)
        {
            a.Add(Q4Buf.SharedGate, Q4ScratchStage.Shared, r * s.SharedInter * F);
            a.Add(Q4Buf.SharedUp, Q4ScratchStage.Shared, r * s.SharedInter * F);
            a.Add(Q4Buf.SharedSilu, Q4ScratchStage.Shared, r * s.SharedInter * F);
            a.Add(Q4Buf.SharedDown, Q4ScratchStage.Shared, r * s.Hidden * F);
            a.Add(Q4Buf.SharedScale, Q4ScratchStage.Shared, r * F);
        }
        return a;
    }

    /// <summary>Whether two buffers may be live at the same time, as far as this sharing level exploits it.</summary>
    internal static bool Conflicts(in Region a, in Region b, Q4ArenaSharing sharing)
    {
        static bool TokenMixer(Q4ScratchStage s) => s is Q4ScratchStage.Gdn or Q4ScratchStage.Qsa;
        if (a.Stage == b.Stage || sharing == Q4ArenaSharing.None) return true;
        if (sharing >= Q4ArenaSharing.Stages) return false;
        if (a.Stage == Q4ScratchStage.Moe && TokenMixer(b.Stage) || b.Stage == Q4ScratchStage.Moe && TokenMixer(a.Stage))
            return false;
        return sharing < Q4ArenaSharing.TokenMixers || !(TokenMixer(a.Stage) && TokenMixer(b.Stage));
    }

    /// <summary>Places a buffer at the lowest offset where it overlaps nothing it conflicts with.</summary>
    private void Add(Q4Buf buf, Q4ScratchStage stage, long bytes)
    {
        bytes = (Math.Max(bytes, 1) + Align - 1) / Align * Align;
        var region = new Region(buf, stage, 0, bytes);
        foreach (var other in Placed.OrderBy(p => p.Offset))
            if (Conflicts(region, other, Shape.Sharing) && other.Offset < region.End && other.End > region.Offset)
                region = region with { Offset = other.End };
        _regions[(int)buf] = region;
        _placed.Add(buf);
        Bytes = Math.Max(Bytes, region.End);
    }
}
