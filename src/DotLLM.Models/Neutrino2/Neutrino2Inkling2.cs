using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace DotLLM.Models.Neutrino2;

/// <summary>Which weight groups of an Inkling 2 host come from Neutrino-2 instead of the GGUF (#2498 gate arms).</summary>
[Flags]
public enum Neutrino2Groups
{
    /// <summary>Everything from the GGUF.</summary>
    None = 0,
    /// <summary>Routed experts (trellis, server container).</summary>
    Experts = 1,
    /// <summary>Attention projections q/k/v/o/gate/rel (nf + EoRA, Mac container).</summary>
    Attention = 2,
    /// <summary>Side tensors: norms, convs, router, sink, clips, loop controllers, depth-mix queries, router bias.</summary>
    Side = 4,
    /// <summary>Token embedding and LM head.</summary>
    Vocab = 8,
    /// <summary>All groups (the full Neutrino-2 model).</summary>
    All = Experts | Attention | Side | Vocab,
}

// Diagnostic environment switches that ship (#2498). All default to the production decode and are read once, at load:
//   - `DOTLLM_N2_EXPERT_SCALE`: global multiplier on decoded expert weights (`0` = the matched "experts off" arm).
//   - `DOTLLM_N2_HASH_BIN`: path of an alternative 65,536 × u16 trellis state→code table.
//   - `DOTLLM_N2_SIDE_SRC=mac`: take the router and loop gates from the Mac container instead of the server q8.
//   - `DOTLLM_N2_ATTN_SITES` / `DOTLLM_N2_ATTN_LAYERS`: limit the attention swap (bisection arms).
//   - `DOTLLM_N2_EORA`: `unrotated` (default), `rotated` or `off`.
// The sweep-only knobs of the gate work (per-site attention scales, nf5 stretch, EoRA scale, per-rate / per-kind expert scales,
// vocab trellis scale, host top-k / route-norm / softcap overrides) were removed once the measured trellis table passed the gate.

/// <summary>A linear projection that is not a plain GGUF matrix: <c>y[t, o] = Σ_i W[o, i]·x[t, i]</c> for <c>n</c> rows.</summary>
internal interface IExternalLinear
{
    int In { get; }
    int Out { get; }
    unsafe void Gemm(float* x, float* y, int n);

    /// <summary>
    /// Row <paramref name="o"/> of the EFFECTIVE weight, in the unrotated input basis and including any low-rank correction the forward adds: <c>Row(o) . x == Gemm(x)[o]</c>.
    /// The DoRA norm pass of Inkling 2 (#2516) streams these one row at a time (no dense copy). Thread-safe.
    /// </summary>
    /// <param name="o">Output feature.</param>
    /// <param name="dst">At least <see cref="In"/> floats.</param>
    void Row(int o, Span<float> dst);
}

/// <summary>Shared r51 rotation of one input space (signs + Q from the Mac container).</summary>
internal sealed class R51Space(float[] signs, float[] q)
{
    public float[] Signs { get; } = signs;
    public float[] Q { get; } = q;
    public int K { get; } = (int)Math.Round(Math.Sqrt(q.Length));
    public int Dim => Signs.Length;

    public static unsafe R51Space FromMac(Neutrino2Weights mac, string prefix, string space)
    {
        float[] sg = MemoryMarshal.Cast<byte, float>(mac.Bytes(mac[$"{prefix}.sg.{space}"])).ToArray();
        float[] q = MemoryMarshal.Cast<byte, float>(mac.Bytes(mac[$"{prefix}.Q.{space}"])).ToArray();
        return new R51Space(sg, q);
    }

    /// <summary>Rotates <paramref name="n"/> rows of <paramref name="x"/> into <paramref name="dst"/> with the scalar reference transform.</summary>
    public unsafe void Rotate(float* x, float[] dst, int n)
    {
        int d = Dim;
        new ReadOnlySpan<float>(x, n * d).CopyTo(dst);
        for (int t = 0; t < n; t++) Neutrino2Codecs.ApplyR51(dst.AsSpan(t * d, d), Signs, Q, K);
    }

    /// <summary>
    /// Rotates <paramref name="n"/> rows of <paramref name="x"/> into <paramref name="dst"/> with the vectorised transform (#2508;
    /// bit-identical to <see cref="Rotate(float*, float[], int)"/>), rows spread over <paramref name="cpu"/>'s workers from 8 rows up.
    /// </summary>
    public unsafe void Rotate(float* x, float* dst, int n, Neutrino2Cpu cpu)
    {
        int d = Dim;
        new ReadOnlySpan<float>(x, n * d).CopyTo(new Span<float>(dst, n * d));
        fixed (float* sg = Signs) fixed (float* q = Q)
        {
            var ctx = new RotateCtx { X = dst, Signs = sg, Q = q, Dim = d, K = K, N = n };
            if (n >= 8 && cpu.Pool is { ThreadCount: > 1 } pool) pool.Dispatch((nint)(&ctx), &RotateWorker);
            else RotateWorker((nint)(&ctx), 0, 1);
        }
    }

    private unsafe struct RotateCtx { public float* X, Signs, Q; public int Dim, K, N, Next; }

    private static unsafe void RotateWorker(nint p, int threadIdx, int threadCount)
    {
        ref RotateCtx c = ref Unsafe.AsRef<RotateCtx>((void*)p);
        var signs = new ReadOnlySpan<float>(c.Signs, c.Dim); var q = new ReadOnlySpan<float>(c.Q, c.K * c.K);
        while (true)
        {
            int start = Interlocked.Add(ref c.Next, 4) - 4;
            if (start >= c.N) return;
            for (int t = start; t < Math.Min(c.N, start + 4); t++) Neutrino2Kernels.ApplyR51(c.X + (long)t * c.Dim, c.Dim, signs, q, c.K);
        }
    }
}

/// <summary>
/// nf (Lloyd-Max) projection read in place from the Mac container: the activation is rotated (r51), each weight row is decoded
/// into a per-thread row tile and dotted with every input row; the optional EoRA term <c>A(Bx)</c> uses the unrotated input.
/// CPU reference: correctness first, scalar decode.
/// </summary>
internal sealed unsafe partial class Neutrino2NfLinear : IExternalLinear
{
    private readonly nint _pay, _sc, _eA, _eB;
    private readonly int _payLen, _scLen, _bits, _group, _rank;
    private readonly R51Space _rot;

    public int In { get; }
    public int Out { get; }

    /// <summary>Diagnostic (#2498 gate arms): <c>DOTLLM_N2_EORA</c> = <c>unrotated</c> (default), <c>rotated</c> or <c>off</c>.</summary>
    internal static string EoraMode { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_N2_EORA") ?? "unrotated";

    public Neutrino2NfLinear(Neutrino2Weights mac, string prefix, int bits, int outDim, int inDim, R51Space rot)
    {
        var pay = mac[prefix + ".pay"]; var sc = mac[prefix + ".sc"];
        _pay = (nint)mac.Pointer(pay); _payLen = checked((int)pay.Bytes);
        _sc = (nint)mac.Pointer(sc); _scLen = checked((int)sc.Bytes);
        _bits = bits; In = inDim; Out = outDim; _rot = rot;
        if (rot.Dim != inDim) throw new InvalidDataException($"{prefix}: rotation dim {rot.Dim} != input {inDim}.");
        _group = Neutrino2Codecs.NfGroupSize(outDim, inDim, _scLen / 2);
        if (EoraMode != "off" && mac.TryGet(prefix + ".eora_A", out var a) && mac.TryGet(prefix + ".eora_B", out var b))
        {
            _rank = Neutrino2Validate.EoraRank(prefix, a.Bytes, b.Bytes, outDim, inDim);
            _eA = (nint)mac.Pointer(a); _eB = (nint)mac.Pointer(b);
        }
    }

    /// <summary>The phase-1 scalar reference (#2498): <c>Parallel.For</c> over scalar row decodes. Kept as the oracle of the vectorised <see cref="Gemm"/>.</summary>
    internal void GemmReference(float* x, float* y, int n)
    {
        int k = In, m = Out, rank = _rank;
        float[] xr = ArrayPool<float>.Shared.Rent(n * k);
        float[]? bx = rank > 0 ? ArrayPool<float>.Shared.Rent(n * rank) : null;
        try
        {
            long pt = Neutrino2Prof.T();
            _rot.Rotate(x, xr, n);
            pt = Neutrino2Prof.E(Neutrino2Prof.NfRotate, pt, n);
            if (bx is not null)
            {
                var bh = new ReadOnlySpan<Half>((void*)_eB, rank * k);
                for (int t = 0; t < n; t++)
                    for (int r = 0; r < rank; r++)
                    {
                        float s = 0; var brow = bh.Slice(r * k, k);
                        if (EoraMode == "rotated") for (int i = 0; i < k; i++) s += (float)brow[i] * xr[t * k + i];
                        else for (int i = 0; i < k; i++) s += (float)brow[i] * x[t * k + i];
                        bx[t * rank + r] = s;
                    }
                pt = Neutrino2Prof.E(Neutrino2Prof.NfEora, pt, n);
            }
            nint yp = (nint)y;
            Parallel.For(0, (m + 31) / 32, () => new float[k], (chunk, _, row) =>
            {
                var pay = new ReadOnlySpan<byte>((void*)_pay, _payLen);
                var sc = new ReadOnlySpan<byte>((void*)_sc, _scLen);
                var ea = rank > 0 ? new ReadOnlySpan<byte>((void*)_eA, m * rank * 2) : default;
                float* yo = (float*)yp;
                for (int o = chunk * 32; o < Math.Min(m, chunk * 32 + 32); o++)
                {
                    Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Mac, pay, sc, _bits, _group, k, o, row);
                    for (int t = 0; t < n; t++)
                    {
                        float acc = Dot(row, xr.AsSpan(t * k, k));
                        if (rank > 0) acc += Neutrino2Codecs.EoraRow(ea, rank, o, bx.AsSpan(t * rank, rank));
                        yo[(long)t * m + o] = acc;
                    }
                }
                return row;
            }, _ => { });
            Neutrino2Prof.E(Neutrino2Prof.NfGemm, pt, n);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xr);
            if (bx is not null) ArrayPool<float>.Shared.Return(bx);
        }
    }

    /// <inheritdoc/>
    public void Row(int o, Span<float> dst)
    {
        int k = In;
        var d = dst.Slice(0, k);
        Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Mac, new ReadOnlySpan<byte>((void*)_pay, _payLen), new ReadOnlySpan<byte>((void*)_sc, _scLen), _bits, _group, k, o, d);
        bool rotatedEora = EoraMode == "rotated";
        if (_rank > 0 && rotatedEora) AddEoraRow(o, d);       // the correction acts on the rotated activation: it joins the row before the inverse rotation
        Neutrino2Codecs.ApplyR51Inverse(d, _rot.Signs, _rot.Q, _rot.K);   // (R^T row) . x == row . (R x)
        if (_rank > 0 && !rotatedEora) AddEoraRow(o, d);      // default: B acts on the UNROTATED activation
    }

    private void AddEoraRow(int o, Span<float> d)
    {
        int k = In, rank = _rank;
        var ea = new ReadOnlySpan<Half>((void*)_eA, Out * rank);
        var bh = new ReadOnlySpan<Half>((void*)_eB, rank * k);
        for (int r = 0; r < rank; r++)
        {
            float a = (float)ea[o * rank + r];
            var br = bh.Slice(r * k, k);
            for (int i = 0; i < k; i++) d[i] += a * (float)br[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b) => System.Numerics.Tensors.TensorPrimitives.Dot(a, b);
}

/// <summary>
/// One layer's routed experts from the server container (trellis, read in place): the input is rotated per bank (r51 gu / dn),
/// each 576-weight block is decoded into a per-thread tile with its row's <c>alpha</c> and the measured state-to-code table, then dotted with every
/// input row.
/// </summary>
internal sealed unsafe partial class Neutrino2Experts
{
    private readonly Neutrino2Weights _srv;
    private readonly int _layer, _hidden, _ff;
    private readonly R51Space _gu, _dn;
    private readonly sbyte[] _lut;
    private readonly float _cbNorm;
    private readonly Slot[] _slotGu, _slotDn;

    /// <summary>One expert's payload and alpha in the mapped server file, resolved once at construction.</summary>
    private readonly record struct Slot(nint Pay, int PayLen, nint Alpha, int Rate, int BlocksPerRow);

    /// <summary>Global multiplier on every decoded expert weight (1 by default; <c>DOTLLM_N2_EXPERT_SCALE</c>, 0 = experts off, #2498).</summary>
    public float Scale { get; set; } = float.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_EXPERT_SCALE"), System.Globalization.CultureInfo.InvariantCulture, out float s) ? s : 1f;

    public Neutrino2Experts(Neutrino2Weights srv, Neutrino2Weights mac, int layer, int hidden, int ff)
    {
        _srv = srv; _layer = layer; _hidden = hidden; _ff = ff;
        _gu = R51Space.FromMac(mac, $"L{layer:00}", "gu");
        _dn = R51Space.FromMac(mac, $"L{layer:00}", "dn");
        _lut = Neutrino2Cpu.PinnedLut(MemoryMarshal.Cast<byte, sbyte>(srv.Bytes(srv["lut/exp_lut_i8"])));
        _lutSimdSafe = Neutrino2Kernels.TrellisLutIsSimdSafe(_lut);
        _cbNorm = Neutrino2Codecs.TrellisCodebookNorm(_lut);
        _slotGu = Slots(srv, layer, "gu", 2 * ff, hidden);
        _slotDn = Slots(srv, layer, "dn", hidden, ff);
    }

    private static Slot[] Slots(Neutrino2Weights srv, int layer, string kind, int rows, int cols)
    {
        int count = srv.Bytes(srv[$"L{layer:00}/{kind}::rates"]).Length;
        var slots = new Slot[count];
        for (int e = 0; e < count; e++)
        {
            var ex = srv.ExpertTrellis(layer, kind, e, rows, cols);   // bounds-checked slices of the entries
            slots[e] = new Slot((nint)Unsafe.AsPointer(ref MemoryMarshal.GetReference(ex.Payload)), ex.Payload.Length,
                (nint)Unsafe.AsPointer(ref MemoryMarshal.GetReference(ex.AlphaF16)), ex.Rate, ex.BlocksPerRow);
        }
        return slots;
    }

    /// <summary>Gate/up of expert <paramref name="e"/>: <c>y[n, 2·ff]</c> from <c>x[n, H]</c>.</summary>
    public void GateUp(int e, float* x, float* y, int n) => Run(_slotGu[e], 2 * _ff, _hidden, _gu, x, y, n, Neutrino2Prof.ExpGateUp);

    /// <summary>Down of expert <paramref name="e"/>: <c>y[n, H]</c> from <c>a[n, ff]</c>.</summary>
    public void Down(int e, float* a, float* y, int n) => Run(_slotDn[e], _hidden, _ff, _dn, a, y, n, Neutrino2Prof.ExpDown);

    /// <summary>Row <paramref name="row"/> (0..2·ff, gate rows first) of expert <paramref name="e"/>'s gate/up bank in the unrotated input basis, with the decoder's global scale applied (#2516).</summary>
    public void GateUpRow(int e, int row, Span<float> dst) => DecodeRow(_slotGu[e], row, _hidden, _gu, dst);

    /// <summary>Row <paramref name="row"/> (0..H) of expert <paramref name="e"/>'s down bank in the unrotated input basis (#2516).</summary>
    public void DownRow(int e, int row, Span<float> dst) => DecodeRow(_slotDn[e], row, _ff, _dn, dst);

    private void DecodeRow(in Slot slot, int r, int cols, R51Space rot, Span<float> dst)
    {
        int bpr = slot.BlocksPerRow, bb = Neutrino2Codecs.TrellisBlockBytes(slot.Rate);
        var p = new ReadOnlySpan<byte>((void*)slot.Pay, slot.PayLen);
        var al = new ReadOnlySpan<byte>((void*)slot.Alpha, (r + 1) * 2);
        float a = Neutrino2Codecs.F16(al, r) * (_cbNorm * Scale);
        for (int b = 0; b < bpr; b++)
            Neutrino2Codecs.DecodeTrellisBlock(p.Slice((r * bpr + b) * bb, bb), slot.Rate, _lut, Neutrino2TrellisHash.Map, a, dst.Slice(b * 576, 576));
        Neutrino2Codecs.ApplyR51Inverse(dst.Slice(0, cols), rot.Signs, rot.Q, rot.K);
    }

    /// <summary>The phase-1 scalar reference (#2498); the oracle of the vectorised <see cref="Run"/>.</summary>
    private void RunReference(in Slot slot, int rows, int cols, R51Space rot, float* x, float* y, int n)
    {
        nint pay = slot.Pay, alpha = slot.Alpha;
        int payLen = slot.PayLen, rate = slot.Rate, bpr = slot.BlocksPerRow, bb = Neutrino2Codecs.TrellisBlockBytes(rate);
        float[] xr = ArrayPool<float>.Shared.Rent(n * cols);
        try
        {
            long pt = Neutrino2Prof.T();
            rot.Rotate(x, xr, n);
            pt = Neutrino2Prof.E(Neutrino2Prof.ExpRotate, pt, n);
            nint yp = (nint)y; float gscale = _cbNorm * Scale;
            sbyte[] lut = _lut;
            if (gscale == 0f) { new Span<float>(y, n * rows).Clear(); return; }   // matched "experts off" ablation arm (#2498)
            Parallel.For(0, (rows + 15) / 16, () => new float[cols], (chunk, _, w) =>
            {
                var p = new ReadOnlySpan<byte>((void*)pay, payLen);
                var al = new ReadOnlySpan<byte>((void*)alpha, rows * 2);
                var hash = Neutrino2TrellisHash.Map;
                float* yo = (float*)yp;
                for (int r = chunk * 16; r < Math.Min(rows, chunk * 16 + 16); r++)
                {
                    float a = Neutrino2Codecs.F16(al, r) * gscale;
                    for (int b = 0; b < bpr; b++)
                        Neutrino2Codecs.DecodeTrellisBlock(p.Slice((r * bpr + b) * bb, bb), rate, lut, hash, a, w.AsSpan(b * 576, 576));
                    for (int t = 0; t < n; t++) yo[(long)t * rows + r] = Neutrino2NfLinear.Dot(w, xr.AsSpan(t * cols, cols));
                }
                return w;
            }, _ => { });
            Neutrino2Prof.E(rows == _hidden && cols == _ff ? Neutrino2Prof.ExpDown : Neutrino2Prof.ExpGateUp, pt, n);
        }
        finally { ArrayPool<float>.Shared.Return(xr); }
    }
}

/// <summary>
/// A server <c>side_v51</c> <c>q8_g64</c> matrix (router, loop message gates), read in place: <c>w = (q − 128) · sc[i / 64]</c> over a
/// row-major <c>[Out, In]</c> code array followed by the f16 group scales. This is what the runtime runs; the Mac container keeps the
/// unquantised f16/f32 originals (#2498).
/// </summary>
internal sealed unsafe partial class Neutrino2Q8Linear : IExternalLinear
{
    private readonly nint _q, _sc;
    private readonly int _group;

    public int In { get; }
    public int Out { get; }

    public Neutrino2Q8Linear(Neutrino2Weights srv, string key, int inDim, int outDim)
    {
        var e = srv[key];
        In = inDim; Out = outDim;
        _group = e.Value is { } d && d.ValueKind == System.Text.Json.JsonValueKind.Object && d.TryGetProperty("gsize", out var gs) ? gs.GetInt32() : 64;
        if (inDim % _group != 0) throw new InvalidDataException($"{key}: in {inDim} is not a multiple of the q8 group {_group}.");
        long qLen = (long)inDim * outDim;
        if (e.Bytes != qLen + qLen / _group * 2) throw new InvalidDataException($"{key}: {e.Bytes} B is not a q8_g64 [{outDim},{inDim}] blob.");
        _q = (nint)srv.Pointer(e); _sc = _q + (nint)qLen;
    }

    /// <inheritdoc/>
    public void Row(int o, Span<float> dst)
    {
        int k = In, g = _group;
        var q = new ReadOnlySpan<byte>((void*)_q, Out * k);
        var sc = new ReadOnlySpan<Half>((void*)_sc, Out * k / g);
        for (int i = 0; i < k; i++) dst[i] = (q[o * k + i] - 128) * (float)sc[(o * k + i) / g];
    }

    /// <summary>The phase-1 scalar reference (#2498); the oracle of the vectorised <see cref="Gemm"/>.</summary>
    internal void GemmReference(float* x, float* y, int n)
    {
        int k = In, m = Out, g = _group;
        nint xp = (nint)x, yp = (nint)y;
        long pt = Neutrino2Prof.T();
        Parallel.For(0, (m + 15) / 16, () => new float[k], (chunk, _, row) =>
        {
            var q = new ReadOnlySpan<byte>((void*)_q, m * k);
            var sc = new ReadOnlySpan<Half>((void*)_sc, m * k / g);
            for (int o = chunk * 16; o < Math.Min(m, chunk * 16 + 16); o++)
            {
                for (int i = 0; i < k; i++) row[i] = (q[o * k + i] - 128) * (float)sc[(o * k + i) / g];
                for (int t = 0; t < n; t++)
                    ((float*)yp)[(long)t * m + o] = Neutrino2NfLinear.Dot(row, new ReadOnlySpan<float>((float*)xp + (long)t * k, k));
            }
            return row;
        }, _ => { });
        Neutrino2Prof.E(Neutrino2Prof.Q8Gemm, pt, n);
    }
}

/// <summary>
/// Neutrino-2 vocabulary (#2498), read in place. Embedding (Mac container): tiers q4 (nf4 g128, row-major), q3 (nf3 g128, LSB-first
/// 3-bit), a trellis tail (rate 7, <c>vocab_lut_i8</c>, per-row <c>tail_al</c>) and 58 plain f32 rows; rotated rows are returned through
/// the inverse r51 (<c>e = Tᵀe'</c>). LM head: tiers by sorted position (<c>inv_perm[token]</c>), t1 nf4 / t2 nf3 / t3 trellis rate 8
/// from the server <c>head/vocab_v51</c> blob (row-major), and 58 f16 rows (Mac <c>head.t0_w</c>) dotted with the unrotated hidden.
/// </summary>
internal sealed unsafe partial class Neutrino2Vocab : IExternalLinear
{
    private const int G = 128;
    private readonly int _c, _nv;
    // embed
    private readonly byte[] _eTier; private readonly uint[] _eRow;
    private readonly nint _eQ4, _eS4, _eQ3, _eS3, _eTail, _eTailAl, _eT0;
    private readonly int _nEq4, _nEq3, _nEt;
    private readonly R51Space _eRot;
    // head
    private readonly int[] _pinv, _posOfTok;
    private readonly nint _hBlob, _hT3Al, _hT0;
    private readonly float _tailScale;   // unit-RMS codebook normalisation
    private readonly long _hT1q, _hT1s, _hT2q, _hT2s, _hT3;
    private readonly int _nH1, _nH2, _nH3, _vb;
    private readonly R51Space _hRot;
    private readonly sbyte[] _lut;

    public int In => _c;
    public int Out => _nv;

    public Neutrino2Vocab(Neutrino2Weights mac, Neutrino2Weights srv)
    {
        var desc = srv["head/vocab_v51"].Value!.Value;
        _c = desc.GetProperty("C").GetInt32(); _nv = desc.GetProperty("NV").GetInt32(); _vb = desc.GetProperty("vb_start").GetInt32();
        _nH1 = desc.GetProperty("n_q4").GetInt32(); _nH2 = desc.GetProperty("n_q3").GetInt32(); _nH3 = desc.GetProperty("n_tail").GetInt32();
        if (desc.GetProperty("tail_r").GetInt32() != 8) throw new InvalidDataException("head tail rate != 8");
        _lut = Neutrino2Cpu.PinnedLut(MemoryMarshal.Cast<byte, sbyte>(mac.Bytes(mac["vocab_lut_i8"])));
        _lutSimdSafe = Neutrino2Kernels.TrellisLutIsSimdSafe(_lut);
        _tailScale = Neutrino2Codecs.TrellisCodebookNorm(_lut);
        _eTier = mac.Bytes(mac["embed.tier_of_tok"]).ToArray();
        _eRow = MemoryMarshal.Cast<byte, uint>(mac.Bytes(mac["embed.row_of_tok"])).ToArray();
        nint P(string n) => (nint)mac.Pointer(mac[n]);
        _eQ4 = P("embed.q4_q"); _eS4 = P("embed.q4_sc"); _eQ3 = P("embed.q3_q"); _eS3 = P("embed.q3_sc");
        _eTail = P("embed.tail_p"); _eTailAl = P("embed.tail_al"); _eT0 = P("embed.t0_w");
        _nEq4 = checked((int)(mac["embed.q4_q"].Bytes / (_c / 2))); _nEq3 = checked((int)(mac["embed.q3_q"].Bytes / (_c * 3 / 8)));
        _nEt = checked((int)(mac["embed.tail_al"].Bytes / 2));
        if (_c <= 0 || _c % 576 != 0 || _c % G != 0) throw new InvalidDataException($"vocab C {_c} is not a multiple of 576 and {G}.");
        if (_nv <= 0 || _vb < 0 || _vb > _nv || _nH1 < 0 || _nH2 < 0 || _nH3 < 0 || (long)_nH1 + _nH2 + _nH3 != _vb)
            throw new InvalidDataException($"head tiers {_nH1}+{_nH2}+{_nH3} != vb_start {_vb} (NV {_nv}).");
        long tailRowBytes = (long)(_c / 576) * Neutrino2Codecs.TrellisBlockBytes(7);
        if (mac["embed.tail_p"].Bytes < _nEt * tailRowBytes)
            throw new InvalidDataException($"embed.tail_p is {mac["embed.tail_p"].Bytes} B; {_nEt} rows need {_nEt * tailRowBytes}.");
        var t0 = mac["embed.t0_w"];
        if (t0.Bytes % ((long)_c * 4) != 0) throw new InvalidDataException($"embed.t0_w is {t0.Bytes} B, not whole f32 rows of {_c}.");
        Neutrino2Validate.TokenRows(_eTier, _eRow, _nv, [_nEq4, _nEq3, _nEt, t0.Bytes / ((long)_c * 4)]);
        _eRot = new R51Space(MemoryMarshal.Cast<byte, float>(mac.Bytes(mac["embed.sg"])).ToArray(), MemoryMarshal.Cast<byte, float>(mac.Bytes(mac["embed.Q"])).ToArray());
        _hRot = new R51Space(MemoryMarshal.Cast<byte, float>(mac.Bytes(mac["head.sg"])).ToArray(), MemoryMarshal.Cast<byte, float>(mac.Bytes(mac["head.Q"])).ToArray());
        var inv = MemoryMarshal.Cast<byte, uint>(mac.Bytes(mac["head.inv_perm"]));
        _pinv = Neutrino2Validate.InvertPermutation(inv, _nv);
        _posOfTok = new int[_nv];
        for (int i = 0; i < _nv; i++) _posOfTok[i] = (int)inv[i];
        Neutrino2Validate.Bytes("head.t3_al", mac["head.t3_al"].Bytes, (long)_nH3 * 2);
        Neutrino2Validate.Bytes("head.t0_w", mac["head.t0_w"].Bytes, (long)(_nv - _vb) * _c * 2);
        _hT3Al = P("head.t3_al"); _hT0 = P("head.t0_w");
        // server head blob: 2-bit tier codes for vb_start tokens, then t1 q/sc, t2 q/sc, t3 payload, t3 alpha, t0 (layout sums verified to the blob size)
        var hb = srv["head/vocab_v51"];
        _hBlob = (nint)srv.Pointer(hb);
        _hT1q = (_vb * 2 + 7) / 8; _hT1s = _hT1q + (long)_nH1 * _c / 2; _hT2q = _hT1s + (long)_nH1 * (_c / G) * 2;
        _hT2s = _hT2q + (long)_nH2 * _c * 3 / 8; _hT3 = _hT2s + (long)_nH2 * (_c / G) * 2;
        long end = _hT3 + (long)_nH3 * (_c / 576) * 144 + (long)_nH3 * 2 + (long)(_nv - _vb) * _c * 2;
        if (end != hb.Bytes) throw new InvalidDataException($"head blob layout {end} != {hb.Bytes}");
    }

    /// <summary>Embedding row of <paramref name="token"/> (unrotated).</summary>
    public void EmbedRow(int token, Span<float> dst)
    {
        int tier = _eTier[token], r = (int)_eRow[token], c = _c;
        switch (tier)
        {
            case 0:
                Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, new ReadOnlySpan<byte>((void*)_eQ4, _nEq4 * c / 2),
                    new ReadOnlySpan<byte>((void*)_eS4, _nEq4 * (c / G) * 2), 4, G, c, r, dst);
                break;
            case 1:
                Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, new ReadOnlySpan<byte>((void*)_eQ3, _nEq3 * c * 3 / 8),
                    new ReadOnlySpan<byte>((void*)_eS3, _nEq3 * (c / G) * 2), 3, G, c, r, dst);
                break;
            case 2:
            {
                int bb = Neutrino2Codecs.TrellisBlockBytes(7), bpr = c / 576;
                var p = new ReadOnlySpan<byte>((void*)(_eTail + (nint)((long)r * bpr * bb)), bpr * bb);
                float a = Neutrino2Codecs.F16(new ReadOnlySpan<byte>((void*)_eTailAl, _nEt * 2), r) * _tailScale;
                for (int b = 0; b < bpr; b++)
                    Neutrino2Codecs.DecodeTrellisBlock(p.Slice(b * bb, bb), 7, _lut, Neutrino2TrellisHash.Map, a, dst.Slice(b * 576, 576));
                break;
            }
            case 3:
                new ReadOnlySpan<float>((void*)(_eT0 + (nint)((long)r * c * 4)), c).CopyTo(dst);
                return;   // stored unrotated
            default: throw new InvalidDataException($"embed tier {tier}");
        }
        Neutrino2Codecs.ApplyR51Inverse(dst.Slice(0, c), _eRot.Signs, _eRot.Q, _eRot.K);
    }

    /// <summary>
    /// The LM-head row of <paramref name="token"/> in the UNROTATED hidden basis (<c>logit = row . h</c>): tiers 1-3 are stored rotated, so the decoded row goes through the inverse r51;
    /// the plain t0 rows are returned as stored. Used by the DoRA norm pass (#2509); rows are decoded one at a time, never as a dense table.
    /// </summary>
    public void HeadRow(int token, Span<float> dst)
    {
        int c = _c, p = _posOfTok[token];
        byte* blob = (byte*)_hBlob;
        if (p < _nH1) Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, new ReadOnlySpan<byte>(blob + _hT1q, _nH1 * c / 2), new ReadOnlySpan<byte>(blob + _hT1s, _nH1 * (c / G) * 2), 4, G, c, p, dst);
        else if (p < _nH1 + _nH2) Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, new ReadOnlySpan<byte>(blob + _hT2q, _nH2 * c * 3 / 8), new ReadOnlySpan<byte>(blob + _hT2s, _nH2 * (c / G) * 2), 3, G, c, p - _nH1, dst);
        else if (p < _nH1 + _nH2 + _nH3)
        {
            int r = p - _nH1 - _nH2, bpr = c / 576;
            float a = Neutrino2Codecs.F16(new ReadOnlySpan<byte>((void*)_hT3Al, _nH3 * 2), r) * _tailScale;
            var row = new ReadOnlySpan<byte>(blob + _hT3 + (long)r * bpr * 144, bpr * 144);
            for (int b = 0; b < bpr; b++)
                Neutrino2Codecs.DecodeTrellisBlock(row.Slice(b * 144, 144), 8, _lut, Neutrino2TrellisHash.Map, a, dst.Slice(b * 576, 576));
        }
        else
        {
            var h = new ReadOnlySpan<Half>((void*)(_hT0 + (nint)((long)(p - _vb) * c * 2)), c);
            for (int i = 0; i < c; i++) dst[i] = (float)h[i];
            return;   // stored unrotated
        }
        Neutrino2Codecs.ApplyR51Inverse(dst.Slice(0, c), _hRot.Signs, _hRot.Q, _hRot.K);
    }

    /// <inheritdoc/>
    public void Row(int o, Span<float> dst) => HeadRow(o, dst);

    /// <summary>The phase-1 scalar reference of the LM head (#2498); the oracle of the vectorised <see cref="Gemm"/>.</summary>
    internal void GemmReference(float* x, float* y, int n)
    {
        int c = _c, nv = _nv;
        float[] xr = ArrayPool<float>.Shared.Rent(n * c);
        try
        {
            long pt = Neutrino2Prof.T();
            _hRot.Rotate(x, xr, n);
            pt = Neutrino2Prof.E(Neutrino2Prof.HeadRotate, pt, n);
            nint yp = (nint)y, xp = (nint)x;   // t0 rows dot the unrotated input in place
            Parallel.For(0, (nv + 255) / 256, () => new float[c], (chunk, _, w) =>
            {
                byte* blob = (byte*)_hBlob; float* yo = (float*)yp;
                var t1q = new ReadOnlySpan<byte>(blob + _hT1q, _nH1 * c / 2); var t1s = new ReadOnlySpan<byte>(blob + _hT1s, _nH1 * (c / G) * 2);
                var t2q = new ReadOnlySpan<byte>(blob + _hT2q, _nH2 * c * 3 / 8); var t2s = new ReadOnlySpan<byte>(blob + _hT2s, _nH2 * (c / G) * 2);
                var al = new ReadOnlySpan<byte>((void*)_hT3Al, _nH3 * 2);
                int bpr = c / 576;
                for (int p = chunk * 256; p < Math.Min(nv, chunk * 256 + 256); p++)
                {
                    int tok = _pinv[p];
                    bool rotated = true;
                    if (p < _nH1) Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, t1q, t1s, 4, G, c, p, w);
                    else if (p < _nH1 + _nH2) Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, t2q, t2s, 3, G, c, p - _nH1, w);
                    else if (p < _nH1 + _nH2 + _nH3)
                    {
                        int r = p - _nH1 - _nH2; float a = Neutrino2Codecs.F16(al, r) * _tailScale;
                        var row = new ReadOnlySpan<byte>(blob + _hT3 + (long)r * bpr * 144, bpr * 144);
                        for (int b = 0; b < bpr; b++)
                            Neutrino2Codecs.DecodeTrellisBlock(row.Slice(b * 144, 144), 8, _lut, Neutrino2TrellisHash.Map, a, w.AsSpan(b * 576, 576));
                    }
                    else
                    {
                        var h = new ReadOnlySpan<Half>((void*)(_hT0 + (nint)((long)(p - _vb) * c * 2)), c);
                        for (int i = 0; i < c; i++) w[i] = (float)h[i];
                        rotated = false;
                    }
                    for (int t = 0; t < n; t++)
                        yo[(long)t * nv + tok] = Neutrino2NfLinear.Dot(w, rotated
                            ? xr.AsSpan(t * c, c)
                            : new ReadOnlySpan<float>((float*)xp + (long)t * c, c));
                }
                return w;
            }, _ => { });
            Neutrino2Prof.E(Neutrino2Prof.HeadGemm, pt, n);
        }
        finally { ArrayPool<float>.Shared.Return(xr); }
    }
}

/// <summary>
/// Checks that metadata-sized views of untrusted Neutrino-2 containers fit the entries' actual byte counts (#2498 review). Each one
/// guards a span or raw pointer built from header metadata, so a crafted header cannot read past an entry.
/// </summary>
internal static class Neutrino2Validate
{
    /// <summary>EoRA rank from <c>A [out, rank]</c> f16; <c>B [rank, in]</c> f16 must match it exactly.</summary>
    public static int EoraRank(string prefix, long aBytes, long bBytes, int outDim, int inDim)
    {
        if (outDim <= 0 || inDim <= 0 || aBytes <= 0 || aBytes % (2L * outDim) != 0)
            throw new InvalidDataException($"{prefix}: eora_A is {aBytes} B, not a whole rank of {outDim} f16 rows.");
        long rank = aBytes / (2L * outDim);
        if (rank > int.MaxValue || bBytes != rank * inDim * 2)
            throw new InvalidDataException($"{prefix}: eora_B is {bBytes} B; rank {rank} × in {inDim} f16 needs {rank * inDim * 2}.");
        return (int)rank;
    }

    /// <summary>Inverts <c>head.inv_perm</c> (token → sorted position), which must be a permutation of <c>0..n-1</c>.</summary>
    public static int[] InvertPermutation(ReadOnlySpan<uint> inv, int n)
    {
        if (inv.Length != n) throw new InvalidDataException($"head.inv_perm has {inv.Length} entries; vocabulary is {n}.");
        var pinv = new int[n];
        pinv.AsSpan().Fill(-1);
        for (int tok = 0; tok < n; tok++)
        {
            uint p = inv[tok];
            if (p >= (uint)n || pinv[p] >= 0) throw new InvalidDataException($"head.inv_perm is not a permutation (token {tok} -> {p}).");
            pinv[p] = tok;
        }
        return pinv;
    }

    /// <summary>
    /// Every token's embed (tier, row) must address an existing row: <paramref name="rowsPerTier"/> holds the row count of tiers 0..3
    /// (q4, q3, tail, t0).
    /// </summary>
    public static void TokenRows(ReadOnlySpan<byte> tier, ReadOnlySpan<uint> row, int nv, ReadOnlySpan<long> rowsPerTier)
    {
        if (tier.Length != nv || row.Length != nv)
            throw new InvalidDataException($"embed tier_of_tok/row_of_tok have {tier.Length}/{row.Length} entries; vocabulary is {nv}.");
        for (int t = 0; t < nv; t++)
        {
            if (tier[t] >= rowsPerTier.Length) throw new InvalidDataException($"embed token {t}: tier {tier[t]}.");
            if (row[t] >= rowsPerTier[tier[t]])
                throw new InvalidDataException($"embed token {t}: row {row[t]} outside tier {tier[t]} ({rowsPerTier[tier[t]]} rows).");
        }
    }

    /// <summary>Exact byte count of an entry.</summary>
    public static void Bytes(string name, long actual, long expected)
    {
        if (actual != expected) throw new InvalidDataException($"{name} is {actual} B; expected {expected}.");
    }

    /// <summary>An f32 view <c>[offset, offset + count)</c> (in floats) must lie inside an entry of <paramref name="bytes"/>.</summary>
    public static int F32Range(string name, long bytes, long offsetFloats, int? count)
    {
        long total = bytes / 4;
        if (bytes % 4 != 0 || offsetFloats < 0 || offsetFloats > total) throw new InvalidDataException($"{name}: f32 view at {offsetFloats} out of range.");
        long n = count ?? total - offsetFloats;
        if (n < 0 || n > total - offsetFloats) throw new InvalidDataException($"{name}: f32 view [{offsetFloats}, +{n}) exceeds {total} floats.");
        return (int)n;
    }
}

/// <summary>Layout changes between Neutrino-2 side tensors and the Inkling 2 GGUF contract (#2498; verified on the real files).</summary>
internal static class Neutrino2SideLayout
{
    /// <summary>Global-layer <c>sconv.static_weight</c> <c>[K][C]</c> → GGUF <c>attn_{k,v}_conv</c> <c>[C][K]</c>, time-reversed.</summary>
    public static float[] StaticConvToGguf(ReadOnlySpan<float> src, int kernel)
    {
        int c = src.Length / kernel;
        var t = new float[src.Length];
        for (int k = 0; k < kernel; k++) for (int i = 0; i < c; i++) t[i * kernel + k] = src[(kernel - 1 - k) * c + i];
        return t;
    }

    /// <summary><c>relative_position_bias.proj</c> <c>[rel][extent]</c> → GGUF <c>attn_rel_bias</c> <c>[extent][rel]</c>.</summary>
    public static float[] RelBiasToGguf(ReadOnlySpan<float> src, int rel)
    {
        int ext = src.Length / rel;
        var t = new float[src.Length];
        for (int r = 0; r < rel; r++) for (int x = 0; x < ext; x++) t[x * rel + r] = src[r * ext + x];
        return t;
    }
}
