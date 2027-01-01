using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;

namespace DotLLM.Models.Neutrino2;

// Vectorised CPU GEMMs of the Neutrino-2 decoders (#2508). Shape shared by all four: the caller rotates the activation once, then
// the output rows are handed out in small chunks to the host's ComputeThreadPool workers (an atomic cursor, so a slow or preempted
// worker does not hold the others back and tiers of different cost balance themselves). A worker decodes one weight row from the
// container bytes into its own cache-resident F32 tile (Neutrino2Kernels, bit-identical to the scalar reference) and dots it with
// every input row before it moves on, with the reference's own dot, so every output has the reference path's exact bits. No weight is stored wider than that one-row tile, and the steady state allocates nothing.

internal sealed unsafe partial class Neutrino2NfLinear
{
    /// <summary>Thread pool and decode tiles; the model's context, or <see cref="Neutrino2Cpu.Serial"/> for a stand-alone decoder.</summary>
    public Neutrino2Cpu Cpu { get; init; } = Neutrino2Cpu.Serial;

    private struct Ctx
    {
        public byte* Pay; public Half* Sc, EA; public float* Xr, Bx, Y, Tiles;
        public int Stride, Bits, Group, K, M, N, Rank, Next;
    }

    private const int Chunk = 16;

    /// <inheritdoc/>
    public void Gemm(float* x, float* y, int n)
    {
        if (Neutrino2Cpu.UseReference || (_bits != 4 && _bits != 5)) { GemmReference(x, y, n); return; }
        int k = In, m = Out, rank = _rank;
        float[] xrA = ArrayPool<float>.Shared.Rent(n * k);
        float[]? bxA = rank > 0 ? ArrayPool<float>.Shared.Rent(n * rank) : null;
        float* tiles = Cpu.RentTiles(k + rank, out int stride);
        try
        {
            fixed (float* xr = xrA) fixed (float* bx = bxA)
            {
                long pt = Neutrino2Prof.T();
                _rot.Rotate(x, xr, n, Cpu);
                pt = Neutrino2Prof.E(Neutrino2Prof.NfRotate, pt, n);
                if (rank > 0)
                {
                    // B·x on the unrotated input (default), B read in place as f16, one rank row per work item
                    var ectx = new EoraCtx { B = (Half*)_eB, X = EoraMode == "rotated" ? xr : x, Bx = bx, Tiles = tiles, Stride = stride, K = k, N = n, Rank = rank };
                    if (Cpu.Pool is { ThreadCount: > 1 } epool) epool.Dispatch((nint)(&ectx), &EoraWorker);
                    else EoraWorker((nint)(&ectx), 0, 1);
                    pt = Neutrino2Prof.E(Neutrino2Prof.NfEora, pt, n);
                }
                var ctx = new Ctx
                {
                    Pay = (byte*)_pay, Sc = (Half*)_sc, EA = (Half*)_eA, Xr = xr, Bx = bx, Y = y, Tiles = tiles, Stride = stride,
                    Bits = _bits, Group = _group, K = k, M = m, N = n, Rank = rank,
                };
                if (Cpu.Pool is { ThreadCount: > 1 } pool) pool.Dispatch((nint)(&ctx), &Worker);
                else Worker((nint)(&ctx), 0, 1);
                Neutrino2Prof.E(Neutrino2Prof.NfGemm, pt, n);
            }
        }
        finally
        {
            Cpu.ReturnTiles(tiles);
            ArrayPool<float>.Shared.Return(xrA);
            if (bxA is not null) ArrayPool<float>.Shared.Return(bxA);
        }
    }

    private struct EoraCtx { public Half* B; public float* X, Bx, Tiles; public int Stride, K, N, Rank, Next; }

    /// <summary>
    /// <c>bx[t, r] = Σ_i B[r, i]·x[t, i]</c>, summed in column order exactly as the reference does (so the whole projection keeps the
    /// reference's bits). A sequential sum cannot be vectorised along <c>i</c>, so the parallelism is across the rank rows: each
    /// worker converts one f16 row of B into its tile once and dots it with every input row.
    /// </summary>
    private static void EoraWorker(nint p, int threadIdx, int threadCount)
    {
        ref EoraCtx c = ref Unsafe.AsRef<EoraCtx>((void*)p);
        int k = c.K, n = c.N, rank = c.Rank;
        float* tile = c.Tiles + (long)threadIdx * c.Stride;
        while (true)
        {
            int r = Interlocked.Increment(ref c.Next) - 1;
            if (r >= rank) return;
            TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(c.B + (long)r * k, k), new Span<float>(tile, k));
            for (int t = 0; t < n; t++)
            {
                float* x = c.X + (long)t * k;
                float s = 0;
                for (int i = 0; i < k; i++) s += tile[i] * x[i];
                c.Bx[(long)t * rank + r] = s;
            }
        }
    }

    private static void Worker(nint p, int threadIdx, int threadCount)
    {
        ref Ctx c = ref Unsafe.AsRef<Ctx>((void*)p);
        int k = c.K, m = c.M, n = c.N, rank = c.Rank;
        float* tile = c.Tiles + (long)threadIdx * c.Stride, ea = tile + k;
        var row = new ReadOnlySpan<float>(tile, k);
        while (true)
        {
            int start = Interlocked.Add(ref c.Next, Chunk) - Chunk;
            if (start >= m) return;
            int end = Math.Min(m, start + Chunk);
            for (int o = start; o < end; o++)
            {
                if (c.Bits == 4) Neutrino2Kernels.DecodeNf4RowMac(c.Pay, c.Sc, c.Group, k, o, tile);
                else Neutrino2Kernels.DecodeNf5RowMac(c.Pay, c.Sc, c.Group, k, o, tile);
                if (rank > 0) TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(c.EA + (long)o * rank, rank), new Span<float>(ea, rank));
                for (int t = 0; t < n; t++)
                {
                    float acc = TensorPrimitives.Dot(row, new ReadOnlySpan<float>(c.Xr + (long)t * k, k));
                    if (rank > 0)
                    {
                        // in rank order, like Neutrino2Codecs.EoraRow: 32 terms, so the reference's exact bits cost nothing measurable
                        float* bx = c.Bx + (long)t * rank;
                        float e = 0;
                        for (int r = 0; r < rank; r++) e += ea[r] * bx[r];
                        acc += e;
                    }
                    c.Y[(long)t * m + o] = acc;
                }
            }
        }
    }
}

internal sealed unsafe partial class Neutrino2Experts
{
    private readonly bool _lutSimdSafe;

    /// <summary>Thread pool and decode tiles; the model's context, or <see cref="Neutrino2Cpu.Serial"/> for a stand-alone decoder.</summary>
    public Neutrino2Cpu Cpu { get; init; } = Neutrino2Cpu.Serial;

    private struct Ctx
    {
        public byte* Pay; public Half* Alpha; public sbyte* Lut; public ushort* Hash; public float* Xr, Y, Tiles;
        public int Stride, Rate, Bpr, Bb, Rows, Cols, N, Next;
        public float GScale; public bool LutSafe; public uint* Comb;
    }

    private const int Chunk = 8;

    private void Run(in Slot slot, int rows, int cols, R51Space rot, float* x, float* y, int n, int profBucket)
    {
        if (Neutrino2Cpu.UseReference || slot.BlocksPerRow * Neutrino2Codecs.TrellisBlockWeights != cols) { RunReference(slot, rows, cols, rot, x, y, n); return; }
        float gscale = _cbNorm * Scale;
        if (gscale == 0f) { new Span<float>(y, n * rows).Clear(); return; }   // matched "experts off" ablation arm (#2498)
        float[] xrA = ArrayPool<float>.Shared.Rent(n * cols);
        float* tiles = Cpu.RentTiles(cols, out int stride);
        try
        {
            fixed (float* xr = xrA)
            {
                long pt = Neutrino2Prof.T();
                rot.Rotate(x, xr, n, Cpu);
                pt = Neutrino2Prof.E(Neutrino2Prof.ExpRotate, pt, n);
                var ctx = new Ctx
                {
                    Pay = (byte*)slot.Pay, Alpha = (Half*)slot.Alpha, Lut = Neutrino2Cpu.Pointer(_lut), Hash = Neutrino2TrellisHash.PaddedPointer,
                    Xr = xr, Y = y, Tiles = tiles, Stride = stride, Rate = slot.Rate, Bpr = slot.BlocksPerRow,
                    Bb = Neutrino2Codecs.TrellisBlockBytes(slot.Rate), Rows = rows, Cols = cols, N = n, GScale = gscale, LutSafe = _lutSimdSafe, Comb = Neutrino2Cpu.CombFor(_lut, _lutSimdSafe),
                };
                if (Cpu.Pool is { ThreadCount: > 1 } pool) pool.Dispatch((nint)(&ctx), &Worker);
                else Worker((nint)(&ctx), 0, 1);
                Neutrino2Prof.E(profBucket, pt, n);
            }
        }
        finally
        {
            Cpu.ReturnTiles(tiles);
            ArrayPool<float>.Shared.Return(xrA);
        }
    }

    // ---- one dispatch for every routed expert of a layer visit (#2508) ----

    private struct BatchCtx
    {
        public Slot* Slots; public int* Active, Start, RowOf; public sbyte* Lut; public ushort* Hash; public float* Xr, Y, Tiles;
        public int Stride, Rows, Cols, ChunksPerExpert, Items, Next;
        public float GScale; public bool LutSafe; public uint* Comb;
    }

    /// <summary>Input rows above which the batched calls would hold too much scratch; the host then runs expert by expert.</summary>
    internal const int MaxBatchRows = 16384;

    /// <summary>True when <see cref="GateUpBatch"/> / <see cref="DownBatch"/> can run (the vectorised path is on and the banks are whole trellis blocks).</summary>
    internal bool CanBatch => !Neutrino2Cpu.UseReference && _hidden % Neutrino2Codecs.TrellisBlockWeights == 0 && _ff % Neutrino2Codecs.TrellisBlockWeights == 0;

    /// <summary>
    /// Gate/up of every routed expert in one dispatch. Bucket entry <c>i</c> in <c>[start[e], start[e + 1])</c> is one (token, expert e)
    /// assignment whose input is row <c>rowOf[i]</c> of <paramref name="x"/>; its output row is <c>y[i]</c> (<c>2·ff</c> floats). The
    /// activation is rotated once per token (all experts of a layer share the gu space), not once per expert.
    /// </summary>
    public void GateUpBatch(ReadOnlySpan<int> start, ReadOnlySpan<int> rowOf, float* x, int nX, float* y)
        => RunBatch(_slotGu, 2 * _ff, _hidden, _gu, start, rowOf, x, nX, y, Neutrino2Prof.ExpGateUp);

    /// <summary>Down of every routed expert in one dispatch: bucket entry <c>i</c> reads row <c>i</c> of <paramref name="a"/> (<c>ff</c> floats) and writes <c>y[i]</c> (<c>H</c> floats).</summary>
    public void DownBatch(ReadOnlySpan<int> start, float* a, int total, float* y)
        => RunBatch(_slotDn, _hidden, _ff, _dn, start, default, a, total, y, Neutrino2Prof.ExpDown);

    private void RunBatch(Slot[] slots, int rows, int cols, R51Space rot, ReadOnlySpan<int> start, ReadOnlySpan<int> rowOf, float* x, int nX, float* y, int profBucket)
    {
        int experts = slots.Length, total = start[experts];
        if (start.Length != experts + 1 || (!rowOf.IsEmpty && rowOf.Length < total)) throw new ArgumentException("bucket table does not match the expert count.");
        float gscale = _cbNorm * Scale;
        if (gscale == 0f) { new Span<float>(y, total * rows).Clear(); return; }   // matched "experts off" ablation arm (#2498)
        int* active = stackalloc int[experts];
        int nActive = 0;
        for (int e = 0; e < experts; e++) if (start[e + 1] > start[e]) active[nActive++] = e;
        if (nActive == 0) return;
        float[] xrA = ArrayPool<float>.Shared.Rent(nX * cols);
        float* tiles = Cpu.RentTiles(cols, out int stride);
        try
        {
            fixed (float* xr = xrA) fixed (Slot* sp = slots) fixed (int* st = start) fixed (int* ro = rowOf)
            {
                long pt = Neutrino2Prof.T();
                rot.Rotate(x, xr, nX, Cpu);
                pt = Neutrino2Prof.E(Neutrino2Prof.ExpRotate, pt, nX);
                int cpe = (rows + Chunk - 1) / Chunk;
                var ctx = new BatchCtx
                {
                    Slots = sp, Active = active, Start = st, RowOf = ro, Lut = Neutrino2Cpu.Pointer(_lut), Hash = Neutrino2TrellisHash.PaddedPointer,
                    Xr = xr, Y = y, Tiles = tiles, Stride = stride, Rows = rows, Cols = cols, ChunksPerExpert = cpe, Items = nActive * cpe,
                    GScale = gscale, LutSafe = _lutSimdSafe, Comb = Neutrino2Cpu.CombFor(_lut, _lutSimdSafe),
                };
                if (Cpu.Pool is { ThreadCount: > 1 } pool) pool.Dispatch((nint)(&ctx), &BatchWorker);
                else BatchWorker((nint)(&ctx), 0, 1);
                Neutrino2Prof.E(profBucket, pt, total);
            }
        }
        finally
        {
            Cpu.ReturnTiles(tiles);
            ArrayPool<float>.Shared.Return(xrA);
        }
    }

    private static void BatchWorker(nint p, int threadIdx, int threadCount)
    {
        ref BatchCtx c = ref Unsafe.AsRef<BatchCtx>((void*)p);
        int rows = c.Rows, cols = c.Cols, cpe = c.ChunksPerExpert;
        float* tile = c.Tiles + (long)threadIdx * c.Stride;
        var w = new ReadOnlySpan<float>(tile, cols);
        while (true)
        {
            int item = Interlocked.Increment(ref c.Next) - 1;
            if (item >= c.Items) return;
            int e = c.Active[item / cpe], r0 = item % cpe * Chunk, r1 = Math.Min(rows, r0 + Chunk);
            ref readonly Slot slot = ref c.Slots[e];
            int bpr = slot.BlocksPerRow, bb = Neutrino2Codecs.TrellisBlockBytes(slot.Rate), i0 = c.Start[e], i1 = c.Start[e + 1];
            Half* alpha = (Half*)slot.Alpha;
            for (int r = r0; r < r1; r++)
            {
                float a = (float)alpha[r] * c.GScale;
                byte* blocks = (byte*)slot.Pay + (long)r * bpr * bb;
                for (int b = 0; b < bpr; b++)
                    Neutrino2Kernels.DecodeTrellisBlock(blocks + b * bb, slot.Rate, c.Lut, c.Hash, a, tile + b * Neutrino2Codecs.TrellisBlockWeights, c.LutSafe, Neutrino2Tier.Auto, c.Comb);
                for (int i = i0; i < i1; i++)
                {
                    float* src = c.Xr + (long)(c.RowOf != null ? c.RowOf[i] : i) * cols;
                    c.Y[(long)i * rows + r] = TensorPrimitives.Dot(w, new ReadOnlySpan<float>(src, cols));
                }
            }
        }
    }

    private static void Worker(nint p, int threadIdx, int threadCount)
    {
        ref Ctx c = ref Unsafe.AsRef<Ctx>((void*)p);
        int rows = c.Rows, cols = c.Cols, n = c.N, bpr = c.Bpr, bb = c.Bb;
        float* tile = c.Tiles + (long)threadIdx * c.Stride;
        var w = new ReadOnlySpan<float>(tile, cols);
        while (true)
        {
            int start = Interlocked.Add(ref c.Next, Chunk) - Chunk;
            if (start >= rows) return;
            int end = Math.Min(rows, start + Chunk);
            for (int r = start; r < end; r++)
            {
                float a = (float)c.Alpha[r] * c.GScale;
                byte* blocks = c.Pay + (long)r * bpr * bb;
                for (int b = 0; b < bpr; b++)
                    Neutrino2Kernels.DecodeTrellisBlock(blocks + b * bb, c.Rate, c.Lut, c.Hash, a, tile + b * Neutrino2Codecs.TrellisBlockWeights, c.LutSafe, Neutrino2Tier.Auto, c.Comb);
                for (int t = 0; t < n; t++)
                    c.Y[(long)t * rows + r] = TensorPrimitives.Dot(w, new ReadOnlySpan<float>(c.Xr + (long)t * cols, cols));
            }
        }
    }
}

internal sealed unsafe partial class Neutrino2Q8Linear
{
    /// <summary>Thread pool and decode tiles; the model's context, or <see cref="Neutrino2Cpu.Serial"/> for a stand-alone decoder.</summary>
    public Neutrino2Cpu Cpu { get; init; } = Neutrino2Cpu.Serial;

    private struct Ctx
    {
        public byte* Q; public Half* Sc; public float* X, Y, Tiles;
        public int Stride, Group, K, M, N, Next;
    }

    private const int Chunk = 16;

    /// <summary>Below this many weights a dispatch costs more than the decode.</summary>
    private const long ParallelMinWeights = 1 << 17;

    /// <inheritdoc/>
    public void Gemm(float* x, float* y, int n)
    {
        if (Neutrino2Cpu.UseReference) { GemmReference(x, y, n); return; }
        int k = In, m = Out;
        long pt = Neutrino2Prof.T();
        float* tiles = Cpu.RentTiles(k, out int stride);
        try
        {
            var ctx = new Ctx { Q = (byte*)_q, Sc = (Half*)_sc, X = x, Y = y, Tiles = tiles, Stride = stride, Group = _group, K = k, M = m, N = n };
            if ((long)m * k >= ParallelMinWeights && Cpu.Pool is { ThreadCount: > 1 } pool) pool.Dispatch((nint)(&ctx), &Worker);
            else Worker((nint)(&ctx), 0, 1);
        }
        finally { Cpu.ReturnTiles(tiles); }
        Neutrino2Prof.E(Neutrino2Prof.Q8Gemm, pt, n);
    }

    private static void Worker(nint p, int threadIdx, int threadCount)
    {
        ref Ctx c = ref Unsafe.AsRef<Ctx>((void*)p);
        int k = c.K, m = c.M, n = c.N, groups = k / c.Group;
        float* tile = c.Tiles + (long)threadIdx * c.Stride;
        var row = new ReadOnlySpan<float>(tile, k);
        while (true)
        {
            int start = Interlocked.Add(ref c.Next, Chunk) - Chunk;
            if (start >= m) return;
            int end = Math.Min(m, start + Chunk);
            for (int o = start; o < end; o++)
            {
                Neutrino2Kernels.DecodeQ8Row(c.Q + (long)o * k, c.Sc + (long)o * groups, c.Group, k, tile);
                for (int t = 0; t < n; t++) c.Y[(long)t * m + o] = TensorPrimitives.Dot(row, new ReadOnlySpan<float>(c.X + (long)t * k, k));
            }
        }
    }
}

internal sealed unsafe partial class Neutrino2Vocab
{
    private readonly bool _lutSimdSafe;

    /// <summary>Thread pool and decode tiles; the model's context, or <see cref="Neutrino2Cpu.Serial"/> for a stand-alone decoder.</summary>
    public Neutrino2Cpu Cpu { get; init; } = Neutrino2Cpu.Serial;

    private struct Ctx
    {
        public byte* T1q, T2q, T3; public Half* T1s, T2s, T3Al, T0; public sbyte* Lut; public ushort* Hash; public int* PInv;
        public float* X, Xr, Y, Tiles;
        public int Stride, C, Nv, N1, N2, N3, Vb, N, Next;
        public float TailScale; public bool LutSafe; public uint* Comb;
    }

    private const int Chunk = 64;

    /// <summary>LM head: <c>logits[t, token]</c> for every token.</summary>
    public void Gemm(float* x, float* y, int n)
    {
        if (Neutrino2Cpu.UseReference) { GemmReference(x, y, n); return; }
        int c = _c;
        float[] xrA = ArrayPool<float>.Shared.Rent(n * c);
        float* tiles = Cpu.RentTiles(c, out int stride);
        try
        {
            fixed (float* xr = xrA) fixed (int* pinv = _pinv)
            {
                long pt = Neutrino2Prof.T();
                _hRot.Rotate(x, xr, n, Cpu);
                pt = Neutrino2Prof.E(Neutrino2Prof.HeadRotate, pt, n);
                byte* blob = (byte*)_hBlob;
                var ctx = new Ctx
                {
                    T1q = blob + _hT1q, T1s = (Half*)(blob + _hT1s), T2q = blob + _hT2q, T2s = (Half*)(blob + _hT2s), T3 = blob + _hT3,
                    T3Al = (Half*)_hT3Al, T0 = (Half*)_hT0, Lut = Neutrino2Cpu.Pointer(_lut), Hash = Neutrino2TrellisHash.PaddedPointer, PInv = pinv,
                    X = x, Xr = xr, Y = y, Tiles = tiles, Stride = stride, C = c, Nv = _nv, N1 = _nH1, N2 = _nH2, N3 = _nH3, Vb = _vb, N = n,
                    TailScale = _tailScale, LutSafe = _lutSimdSafe, Comb = Neutrino2Cpu.CombFor(_lut, _lutSimdSafe),
                };
                if (Cpu.Pool is { ThreadCount: > 1 } pool) pool.Dispatch((nint)(&ctx), &Worker);
                else Worker((nint)(&ctx), 0, 1);
                Neutrino2Prof.E(Neutrino2Prof.HeadGemm, pt, n);
            }
        }
        finally
        {
            Cpu.ReturnTiles(tiles);
            ArrayPool<float>.Shared.Return(xrA);
        }
    }

    private static void Worker(nint ptr, int threadIdx, int threadCount)
    {
        ref Ctx c = ref Unsafe.AsRef<Ctx>((void*)ptr);
        int k = c.C, nv = c.Nv, n = c.N, bpr = k / Neutrino2Codecs.TrellisBlockWeights;
        float* tile = c.Tiles + (long)threadIdx * c.Stride;
        var w = new ReadOnlySpan<float>(tile, k);
        while (true)
        {
            int start = Interlocked.Add(ref c.Next, Chunk) - Chunk;
            if (start >= nv) return;
            int end = Math.Min(nv, start + Chunk);
            for (int p = start; p < end; p++)
            {
                float* src = c.Xr;   // tiers 1-3 are stored rotated
                if (p < c.N1) Neutrino2Kernels.DecodeNf4RowServer(c.T1q, c.T1s, G, k, p, tile);
                else if (p < c.N1 + c.N2) Neutrino2Kernels.DecodeNf3RowServer(c.T2q, c.T2s, G, k, p - c.N1, tile);
                else if (p < c.N1 + c.N2 + c.N3)
                {
                    int r = p - c.N1 - c.N2;
                    float a = (float)c.T3Al[r] * c.TailScale;
                    byte* row = c.T3 + (long)r * bpr * 144;
                    for (int b = 0; b < bpr; b++)
                        Neutrino2Kernels.DecodeTrellisBlock(row + b * 144, 8, c.Lut, c.Hash, a, tile + b * Neutrino2Codecs.TrellisBlockWeights, c.LutSafe, Neutrino2Tier.Auto, c.Comb);
                }
                else
                {
                    TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(c.T0 + (long)(p - c.Vb) * k, k), new Span<float>(tile, k));
                    src = c.X;   // the plain f16 rows dot the unrotated hidden state
                }
                int tok = c.PInv[p];
                for (int t = 0; t < n; t++)
                    c.Y[(long)t * nv + tok] = TensorPrimitives.Dot(w, new ReadOnlySpan<float>(src + (long)t * k, k));
            }
        }
    }
}
