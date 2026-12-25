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

/// <summary>A linear projection that is not a plain GGUF matrix: <c>y[t, o] = Σ_i W[o, i]·x[t, i]</c> for <c>n</c> rows.</summary>
internal interface IExternalLinear
{
    int In { get; }
    int Out { get; }
    unsafe void Gemm(float* x, float* y, int n);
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

    /// <summary>Rotates <paramref name="n"/> rows of <paramref name="x"/> into <paramref name="dst"/>.</summary>
    public unsafe void Rotate(float* x, float[] dst, int n)
    {
        int d = Dim;
        new ReadOnlySpan<float>(x, n * d).CopyTo(dst);
        for (int t = 0; t < n; t++) Neutrino2Codecs.ApplyR51(dst.AsSpan(t * d, d), Signs, Q, K);
    }
}

/// <summary>
/// nf (Lloyd-Max) projection read in place from the Mac container: the activation is rotated (r51), each weight row is decoded
/// into a per-thread row tile and dotted with every input row; the optional EoRA term <c>A(Bx)</c> uses the unrotated input.
/// CPU reference: correctness first, scalar decode.
/// </summary>
internal sealed unsafe class Neutrino2NfLinear : IExternalLinear
{
    private readonly nint _pay, _sc, _eA, _eB;
    private readonly int _payLen, _scLen, _bits, _group, _rank;
    private readonly R51Space _rot;

    public int In { get; }
    public int Out { get; }

    public Neutrino2NfLinear(Neutrino2Weights mac, string prefix, int bits, int outDim, int inDim, R51Space rot)
    {
        var pay = mac[prefix + ".pay"]; var sc = mac[prefix + ".sc"];
        _pay = (nint)mac.Pointer(pay); _payLen = checked((int)pay.Bytes);
        _sc = (nint)mac.Pointer(sc); _scLen = checked((int)sc.Bytes);
        _bits = bits; In = inDim; Out = outDim; _rot = rot;
        if (rot.Dim != inDim) throw new InvalidDataException($"{prefix}: rotation dim {rot.Dim} != input {inDim}.");
        _group = Neutrino2Codecs.NfGroupSize(outDim, inDim, _scLen / 2);
        if (mac.TryGet(prefix + ".eora_A", out var a) && mac.TryGet(prefix + ".eora_B", out var b))
        {
            _eA = (nint)mac.Pointer(a); _eB = (nint)mac.Pointer(b);
            _rank = checked((int)(a.Bytes / 2 / outDim));
        }
    }

    public void Gemm(float* x, float* y, int n)
    {
        int k = In, m = Out, rank = _rank;
        float[] xr = ArrayPool<float>.Shared.Rent(n * k);
        float[]? bx = rank > 0 ? ArrayPool<float>.Shared.Rent(n * rank) : null;
        try
        {
            _rot.Rotate(x, xr, n);
            if (bx is not null)
            {
                var bh = new ReadOnlySpan<Half>((void*)_eB, rank * k);
                for (int t = 0; t < n; t++)
                    for (int r = 0; r < rank; r++)
                    {
                        float s = 0; var brow = bh.Slice(r * k, k);
                        for (int i = 0; i < k; i++) s += (float)brow[i] * x[t * k + i];
                        bx[t * rank + r] = s;
                    }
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
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xr);
            if (bx is not null) ArrayPool<float>.Shared.Return(bx);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b) => System.Numerics.Tensors.TensorPrimitives.Dot(a, b);
}

/// <summary>
/// One layer's routed experts from the server container (trellis, read in place): the input is rotated per bank (r51 gu / dn),
/// each 576-weight block is decoded into a per-thread tile with its row's <c>alpha</c> and the fitted hash, then dotted with every
/// input row.
/// </summary>
internal sealed unsafe class Neutrino2Experts
{
    private readonly Neutrino2Weights _srv;
    private readonly int _layer, _hidden, _ff;
    private readonly R51Space _gu, _dn;
    private readonly sbyte[] _lut;

    /// <summary>Global multiplier on every decoded expert weight (1 by default; a refit knob, #2498).</summary>
    public float Scale { get; set; } = 1f;

    public Neutrino2Experts(Neutrino2Weights srv, Neutrino2Weights mac, int layer, int hidden, int ff)
    {
        _srv = srv; _layer = layer; _hidden = hidden; _ff = ff;
        _gu = R51Space.FromMac(mac, $"L{layer:00}", "gu");
        _dn = R51Space.FromMac(mac, $"L{layer:00}", "dn");
        _lut = MemoryMarshal.Cast<byte, sbyte>(srv.Bytes(srv["lut/exp_lut_i8"])).ToArray();
    }

    /// <summary>Gate/up of expert <paramref name="e"/>: <c>y[n, 2·ff]</c> from <c>x[n, H]</c>.</summary>
    public void GateUp(int e, float* x, float* y, int n) => Run("gu", e, 2 * _ff, _hidden, _gu, x, y, n);

    /// <summary>Down of expert <paramref name="e"/>: <c>y[n, H]</c> from <c>a[n, ff]</c>.</summary>
    public void Down(int e, float* a, float* y, int n) => Run("dn", e, _hidden, _ff, _dn, a, y, n);

    private void Run(string kind, int e, int rows, int cols, R51Space rot, float* x, float* y, int n)
    {
        var ex = _srv.ExpertTrellis(_layer, kind, e, rows, cols);
        nint pay = (nint)Unsafe.AsPointer(ref MemoryMarshal.GetReference(ex.Payload));
        nint alpha = (nint)Unsafe.AsPointer(ref MemoryMarshal.GetReference(ex.AlphaF16));
        int payLen = ex.Payload.Length, rate = ex.Rate, bpr = ex.BlocksPerRow, bb = Neutrino2Codecs.TrellisBlockBytes(rate);
        float[] xr = ArrayPool<float>.Shared.Rent(n * cols);
        try
        {
            rot.Rotate(x, xr, n);
            nint yp = (nint)y; float gscale = Scale; sbyte[] lut = _lut;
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
        }
        finally { ArrayPool<float>.Shared.Return(xr); }
    }
}
