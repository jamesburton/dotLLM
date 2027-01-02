using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Engine.KvCache.Codecs;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Server;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>A device buffer with 256 canary bytes (0xA5) on each side: a kernel that writes outside its region trips <see cref="AssertCanary"/>.</summary>
internal sealed unsafe class PaddedBuffer : IDisposable
{
    private const int Pad = 256;
    private readonly nint _base;
    public nint Ptr { get; }
    public long Bytes { get; }

    public PaddedBuffer(long bytes)
    {
        Bytes = bytes;
        CudaDriverApi.cuMemAlloc_v2(out _base, (nuint)(bytes + 2 * Pad)).ThrowOnError();
        CudaDriverApi.cuMemsetD8_v2(_base, 0xA5, (nuint)(bytes + 2 * Pad)).ThrowOnError();
        Ptr = _base + Pad;
    }

    public static PaddedBuffer Of<T>(T[] data) where T : unmanaged
    {
        var b = new PaddedBuffer(data.Length * sizeof(T));
        fixed (T* p = data) CudaDriverApi.cuMemcpyHtoD_v2(b.Ptr, (nint)p, (nuint)b.Bytes).ThrowOnError();
        return b;
    }

    public static PaddedBuffer Zeroed(long bytes)
    {
        var b = new PaddedBuffer(bytes);
        CudaDriverApi.cuMemsetD8_v2(b.Ptr, 0, (nuint)bytes).ThrowOnError();
        return b;
    }

    public T[] Read<T>(long count, long offsetBytes = 0) where T : unmanaged
    {
        var h = new T[count];
        fixed (T* p = h) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, Ptr + (nint)offsetBytes, (nuint)(count * sizeof(T))).ThrowOnError();
        return h;
    }

    /// <summary>Both canary regions are intact (nothing wrote before or after the buffer).</summary>
    public void AssertCanary(string what)
    {
        var lo = new byte[Pad]; var hi = new byte[Pad];
        fixed (byte* l = lo) CudaDriverApi.cuMemcpyDtoH_v2((nint)l, _base, Pad).ThrowOnError();
        fixed (byte* h = hi) CudaDriverApi.cuMemcpyDtoH_v2((nint)h, Ptr + (nint)Bytes, Pad).ThrowOnError();
        Assert.True(lo.All(b => b == 0xA5), $"{what}: a kernel wrote before the buffer");
        Assert.True(hi.All(b => b == 0xA5), $"{what}: a kernel wrote past the end of the buffer");
    }

    public void Dispose() => CudaDriverApi.cuMemFree_v2(_base);
}

/// <summary>
/// TurboQuant K/V in place on the Qwen4-Exp CUDA host (#2299, U1/U2). Kernel tests launch the real kernels over padded buffers (canaries asserted untouched) and compare with a
/// double-precision attention over the CPU codec's DECODED K/V (the scratch-cache oracle); model tests run the fixture <see cref="Qwen4ExpRandomGguf.TqQsa"/> (sparse and dense rows,
/// G = 4) and prove each wrong implementation (host mutants and kernel mutants) moves the output beyond the healthy deviation.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4ExpTqTests(ITestOutputHelper output) : IDisposable
{
    private readonly List<IDisposable> _d = [];
    public void Dispose() { for (int i = _d.Count - 1; i >= 0; i--) _d[i].Dispose(); }

    private static KvCacheConfig Tq(int bits) => new(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: bits);

    // ───────────────────────── kernel level ─────────────────────────

    private sealed record Case(int D, int Bits, int NH, int NKv, int[] Positions, int Bs = 4, int Budget = 8, int Len = 128);

    private static int[] Cycle(int n, params int[] p) => Enumerable.Range(0, n).Select(i => p[i % p.Length]).ToArray();

    // Dense rows (10, 31), sparse rows with tails 1, 3, 2 tokens (60, 90, 101), budget 8 blocks of 4 = 32 keys.
    public static IEnumerable<object[]> Cases()
    {
        yield return [64, 3, 8, 2, 5];     // codes straddle words
        yield return [64, 4, 8, 2, 16];
        yield return [64, 8, 8, 2, 1];
        yield return [256, 4, 16, 2, 5];   // the real head geometry: hd 256, G = 8
        yield return [256, 3, 16, 2, 16];
    }

    private static readonly int[] RowPositions = [10, 31, 60, 90, 101];

    private sealed class Data : IDisposable
    {
        public required Case C { get; init; }
        public required TurboQuantCodec CodecK { get; init; }
        public required TurboQuantCodec CodecV { get; init; }
        public required float[] KDec { get; init; }
        public required float[] VDec { get; init; }
        public required float[] Q { get; init; }
        public required int[] Sel { get; init; }
        public required List<IDisposable> Keep { get; init; }
        public required PaddedBuffer KCodes { get; init; }
        public required PaddedBuffer VCodes { get; init; }
        public required PaddedBuffer KNorm { get; init; }
        public required PaddedBuffer VNorm { get; init; }
        public required PaddedBuffer Centroids { get; init; }
        public required PaddedBuffer SignsK { get; init; }
        public required PaddedBuffer SignsV { get; init; }
        public required PaddedBuffer Sel_ { get; init; }
        public required PaddedBuffer Pos { get; init; }
        public void Dispose() { foreach (var k in Keep) k.Dispose(); }
    }

    private static float[] Rand(int n, int seed, bool varyNorm, int vecLen)
    {
        var rng = new Random(seed);
        var x = new float[n];
        for (int v = 0; v < n / vecLen; v++)
        {
            // Box-Muller; each head vector gets its own scale so the norms differ widely (a dropped or misplaced norm cannot hide behind equal norms).
            float scale = varyNorm ? MathF.Exp((float)(rng.NextDouble() * 2.4 - 1.2)) : 1f;
            for (int i = 0; i < vecLen; i++)
            {
                double u1 = 1 - rng.NextDouble(), u2 = rng.NextDouble();
                x[v * vecLen + i] = scale * (float)(Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
            }
        }
        return x;
    }

    private Data Prepare(CudaKernels k, CudaStream stream, Case c, ulong seed = 0x5DEECE66DUL)
    {
        var codecK = new TurboQuantCodec(c.D, c.Bits, seed);
        var codecV = new TurboQuantCodec(c.D, c.Bits, seed ^ TurboQuantCodec.VSeedMask);
        var layout = new TurboQuantLayout(c.D, c.NKv, c.Bits, TqNormFormat.F16);
        int cuv = layout.CodeUintsPerVec, kvElems = c.NKv * c.D;
        var keep = new List<IDisposable>();
        PaddedBuffer Keep(PaddedBuffer b) { keep.Add(b); return b; }
        var kSrc = Keep(PaddedBuffer.Of(Rand(c.Len * kvElems, 1, true, c.D)));
        var vSrc = Keep(PaddedBuffer.Of(Rand(c.Len * kvElems, 2, true, c.D)));
        var kCodes = Keep(PaddedBuffer.Zeroed(c.Len * c.NKv * cuv * 4L + 4)); var vCodes = Keep(PaddedBuffer.Zeroed(c.Len * c.NKv * cuv * 4L + 4));
        long normBytes = (c.Len * c.NKv * 2L + 3) / 4 * 4;
        var kNorm = Keep(PaddedBuffer.Zeroed(normBytes)); var vNorm = Keep(PaddedBuffer.Zeroed(normBytes));
        var cen = Keep(PaddedBuffer.Of(codecK.Centroids.ToArray()));
        var sK = Keep(PaddedBuffer.Of(codecK.RotationSigns.ToArray())); var sV = Keep(PaddedBuffer.Of(codecV.RotationSigns.ToArray()));
        k.LaunchTurboQuantEncodeF32(kSrc.Ptr, cen.Ptr, sK.Ptr, kCodes.Ptr, kNorm.Ptr, c.Len, c.D, c.NKv, c.Bits, cuv, 1 << c.Bits, 0, codecK.InvSqrtD, stream.Handle, TqNormFormat.F16);
        k.LaunchTurboQuantEncodeF32(vSrc.Ptr, cen.Ptr, sV.Ptr, vCodes.Ptr, vNorm.Ptr, c.Len, c.D, c.NKv, c.Bits, cuv, 1 << c.Bits, 0, codecV.InvSqrtD, stream.Handle, TqNormFormat.F16);
        stream.Synchronize();
        kSrc.AssertCanary("K source"); vSrc.AssertCanary("V source"); kCodes.AssertCanary("K codes"); vCodes.AssertCanary("V codes"); kNorm.AssertCanary("K norms"); vNorm.AssertCanary("V norms");
        float[] Decode(PaddedBuffer codes, PaddedBuffer norms, TurboQuantCodec codec)
        {
            var cb = codes.Read<byte>(c.Len * c.NKv * cuv * 4L); var nb = norms.Read<ushort>(c.Len * c.NKv);
            var dec = new float[c.Len * kvElems];
            int vecBytes = codec.CodeBytesPerVector;
            for (int hv = 0; hv < c.Len * c.NKv; hv++)
                codec.Decode(cb.AsSpan(hv * cuv * 4, vecBytes), (float)BitConverter.UInt16BitsToHalf(nb[hv]), dec.AsSpan(hv * c.D, c.D));
            return dec;
        }
        int rows = c.Positions.Length;
        var q = Rand(rows * c.NH * c.D, 3, false, c.D);
        // Crafted selection: a shuffled (non-ascending, non-prefix) block set per sparse row.
        var sel = new int[rows * c.Budget];
        var rng = new Random(99);
        for (int r = 0; r < rows; r++)
        {
            int nb = (c.Positions[r] + 1) / c.Bs;
            var pool = Enumerable.Range(0, Math.Max(nb, c.Budget)).OrderBy(_ => rng.Next()).Take(c.Budget).ToArray();
            if (nb > c.Budget) Assert.False(pool.OrderBy(x => x).SequenceEqual(Enumerable.Range(0, c.Budget)), "the selection is a prefix: the gather position is unobservable");
            for (int b = 0; b < c.Budget; b++) sel[r * c.Budget + b] = pool[b];
        }
        return new Data
        {
            C = c, CodecK = codecK, CodecV = codecV, KDec = Decode(kCodes, kNorm, codecK), VDec = Decode(vCodes, vNorm, codecV), Q = q, Sel = sel, Keep = keep,
            KCodes = kCodes, VCodes = vCodes, KNorm = kNorm, VNorm = vNorm, Centroids = cen, SignsK = sK, SignsV = sV,
            Sel_ = Keep(PaddedBuffer.Of(sel)), Pos = Keep(PaddedBuffer.Of(c.Positions)),
        };
    }

    private static float[] Reference(Data dt)
    {
        var c = dt.C;
        int kvElems = c.NKv * c.D, G = c.NH / c.NKv, rows = c.Positions.Length;
        var o = new float[rows * c.NH * c.D];
        for (int r = 0; r < rows; r++)
            for (int h = 0; h < c.NH; h++)
            {
                int p = c.Positions[r], nb = (p + 1) / c.Bs, kvh = h / G;
                var keys = new List<int>();
                if (nb <= c.Budget) for (int i = 0; i <= p; i++) keys.Add(i);
                else
                {
                    for (int b = 0; b < c.Budget; b++) for (int j = 0; j < c.Bs; j++) keys.Add(dt.Sel[r * c.Budget + b] * c.Bs + j);
                    for (int i = nb * c.Bs; i <= p; i++) keys.Add(i);
                }
                var s = new double[keys.Count];
                for (int i = 0; i < keys.Count; i++)
                {
                    double dot = 0;
                    for (int x = 0; x < c.D; x++) dot += dt.Q[(r * c.NH + h) * c.D + x] * (double)dt.KDec[keys[i] * kvElems + kvh * c.D + x];
                    s[i] = dot / Math.Sqrt(c.D);
                }
                double mx = s.Max(), sum = 0;
                for (int i = 0; i < s.Length; i++) { s[i] = Math.Exp(s[i] - mx); sum += s[i]; }
                for (int x = 0; x < c.D; x++)
                {
                    double acc = 0;
                    for (int i = 0; i < keys.Count; i++) acc += s[i] * dt.VDec[keys[i] * kvElems + kvh * c.D + x];
                    o[(r * c.NH + h) * c.D + x] = (float)(acc / sum);
                }
            }
        return o;
    }

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)a[i] * a[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    /// <summary>
    /// Loads the test-only mutant PTX (<c>ptx_test/qwen4exp_mutants.ptx</c>: next to the test binary, or <c>native/ptx_test</c> in the tree). Absent = a loud failure, never a silent pass:
    /// a mutant test that cannot launch its mutant has proved nothing.
    /// </summary>
    private static void LoadMutantPtx(CudaKernels k)
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx_test"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx_test") })
        {
            string f = Path.Combine(Path.GetFullPath(d), "qwen4exp_mutants.ptx");
            if (File.Exists(f)) { k.LoadQwen4ExpTestMutants(f); return; }
        }
        throw new Xunit.Sdk.XunitException("ptx_test/qwen4exp_mutants.ptx not found: the grouped-kernel mutant tests cannot run (build native/build_ptx.bat and commit native/ptx_test).");
    }

    /// <summary>Rotate q (K signs) -> code-space gather -> rotate O (V signs) over padded buffers; returns the original-space output and asserts every canary.</summary>
    private float[] Launch(CudaKernels k, CudaStream stream, Data dt, int mutant, bool grouped = false, int slices = 1)
    {
        var c = dt.C;
        int rows = c.Positions.Length;
        using var q = PaddedBuffer.Of(dt.Q);
        long outFloats = (long)rows * c.NH * c.D;
        using var o = PaddedBuffer.Zeroed((outFloats + 2L * c.NH * c.D) * 4);   // two spare rows past the launch: must stay zero
        int cuv = new TurboQuantLayout(c.D, c.NKv, c.Bits, TqNormFormat.F16).CodeUintsPerVec;
        k.LaunchTqRotateQF32(q.Ptr, rows, c.NH, c.D, dt.SignsK.Ptr, stream.Handle);
        k.Qwen4ExpGqaTqSlices = slices;
        long before = k.Qwen4ExpGqaTqLaunches;
        if (grouped && mutant != 0) LoadMutantPtx(k);
        if (grouped)
            k.LaunchQ4eQsaAttentionGqaTq(q.Ptr, Q4ePageTables.Single(dt.KCodes.Ptr), Q4ePageTables.Single(dt.VCodes.Ptr), Q4ePageTables.Single(dt.KNorm.Ptr), Q4ePageTables.Single(dt.VNorm.Ptr), dt.Centroids.Ptr, dt.Sel_.Ptr, dt.Pos.Ptr, o.Ptr, 0, rows,
                c.NH, c.NKv, c.D, c.Bs, c.Budget, 1f / MathF.Sqrt(c.D), c.Bits, cuv, mutant, Q4ePageTables.SingleShift, stream.Handle);
        else
            k.LaunchQ4eQsaAttentionTq(q.Ptr, Q4ePageTables.Single(dt.KCodes.Ptr), Q4ePageTables.Single(dt.VCodes.Ptr), Q4ePageTables.Single(dt.KNorm.Ptr), Q4ePageTables.Single(dt.VNorm.Ptr), dt.Centroids.Ptr, dt.Sel_.Ptr, dt.Pos.Ptr, o.Ptr, 0, rows,
                c.NH, c.NKv, c.D, c.Bs, c.Budget, 1f / MathF.Sqrt(c.D), c.Bits, cuv, mutant, Q4ePageTables.SingleShift, stream.Handle);
        Assert.Equal(grouped ? before + 1 : before, k.Qwen4ExpGqaTqLaunches);
        k.LaunchTqRotateO(o.Ptr, rows, c.NH, c.D, dt.SignsV.Ptr, stream.Handle);
        stream.Synchronize();
        var got = o.Read<float>(outFloats);
        var spare = o.Read<float>(2L * c.NH * c.D, outFloats * 4);
        Assert.True(spare.All(x => x == 0f), "the gather wrote past the rows it was launched for");
        o.AssertCanary("attention output"); q.AssertCanary("rotated q");
        foreach (var (b, n) in new[] { (dt.KCodes, "K codes"), (dt.VCodes, "V codes"), (dt.KNorm, "K norms"), (dt.VNorm, "V norms"), (dt.Centroids, "centroids"), (dt.SignsK, "K signs"), (dt.SignsV, "V signs"), (dt.Sel_, "sel"), (dt.Pos, "positions") })
            b.AssertCanary(n);
        return got;
    }

    private (CudaContext, CudaStream, CudaKernels) Env(string ptx)
    {
        var ctx = CudaContext.Create(0); var stream = CudaStream.Create(); var k = new CudaKernels(ptx);
        _d.Add(ctx); _d.Add(stream); _d.Add(k);
        Skip.IfNot(k.HasQwen4ExpTq, "qwen4exp.ptx / turboquant.ptx / turboquant_rotate.ptx lack the TurboQuant kernels (rebuild native/ptx)");
        return (ctx, stream, k);
    }

    private static Case MakeCase(int d, int bits, int nH, int nKv, int rows) => new(d, bits, nH, nKv, Cycle(rows, RowPositions));

    // Several key tiles: bs 8, budget 24 blocks = 192 sparse keys (3 tiles of 64) plus a tail of up to 7; a dense row of 151 keys (3 tiles) and a short one.
    private static readonly int[] TiledPositions = [10, 150, 300, 401, 500];
    private static Case MakeTiledCase(int d, int bits, int nH, int nKv, int rows)
        => new(d, bits, nH, nKv, Cycle(rows, TiledPositions), Bs: 8, Budget: 24, Len: 512);

    /// <summary>The code-space gather (dense + sparse rows, GQA, F16 norms, straddling codes) equals double-precision attention over the decoded history.</summary>
    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void Attention_MatchesDecodedHistoryOracle(int d, int bits, int nH, int nKv, int rows)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (_, stream, k) = Env(ptx);
        using var dt = Prepare(k, stream, MakeCase(d, bits, nH, nKv, rows));
        var want = Reference(dt);
        var got = Launch(k, stream, dt, 0);
        double rel = RelL2(want, got);
        output.WriteLine($"hd {d} tq{bits} {nH}/{nKv} heads, {rows} rows: relL2 {rel:E3}");
        // Measured on the RTX 3060: worst healthy relL2 2.8e-7 over hd 64/256, tq3/4/8 (fp32 kernel vs double reference). 5e-6 = ~18x margin and ~5 orders below the weakest kernel mutant (relL2 0.9).
        Assert.True(rel < 5e-6, $"relL2 {rel:E3}");
        Assert.True(got.All(float.IsFinite));
    }

    /// <summary>Every kernel-arm mutant moves the output by orders of magnitude more than the healthy deviation (the test can fail).</summary>
    [SkippableTheory]
    [InlineData(1, "K norm dropped")]
    [InlineData(2, "V norm folded into the softmax sum")]
    [InlineData(3, "kv head h % nKV")]
    [InlineData(4, "code bit offset + 1")]
    [InlineData(5, "key position i instead of the selected block")]
    public void KernelMutants_AreDetected(int mutant, string what)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (_, stream, k) = Env(ptx);
        using var dt = Prepare(k, stream, MakeCase(64, 4, 8, 2, 16));
        var want = Reference(dt);
        double healthy = RelL2(want, Launch(k, stream, dt, 0)), bad = RelL2(want, Launch(k, stream, dt, mutant));
        output.WriteLine($"mutant {mutant} ({what}): relL2 {bad:E3} vs healthy {healthy:E3}");
        Assert.True(bad > 1e-2 && bad > 50 * healthy, $"mutant {mutant} ({what}) survives: relL2 {bad:E3}");
    }

    // ───────────────────────── grouped gather (#2299 S1) ─────────────────────────

    /// <summary>nKV >= 2, G >= 2 and G != nKV in every case, so the head mapping h / G and h % nKV differ (an 8/2 group of 4, a 16/2 group of 8, a 6/3 group of 2).</summary>
    public static IEnumerable<object[]> GroupedCases()
    {
        foreach (bool tiled in new[] { false, true })
        {
            yield return [64, 4, 8, 2, 5, tiled];
            yield return [64, 8, 8, 2, 16, tiled];
            yield return [64, 4, 6, 3, 5, tiled];
            yield return [256, 4, 16, 2, 5, tiled];
            yield return [256, 8, 16, 2, 16, tiled];
        }
    }

    private static Case GroupedCase(int d, int bits, int nH, int nKv, int rows, bool tiled) => tiled ? MakeTiledCase(d, bits, nH, nKv, rows) : MakeCase(d, bits, nH, nKv, rows);

    /// <summary>
    /// The grouped gather equals double-precision attention over the decoded history (relL2 &lt; 5e-6, like the scalar twin) on single-tile and multi-tile key lists, and the
    /// comparison with the scalar twin is REPORTED (bit-identical or max |delta|): the online softmax sums in another order, so identity is not expected.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(GroupedCases))]
    public void GroupedAttention_MatchesDecodedHistoryOracle(int d, int bits, int nH, int nKv, int rows, bool tiled)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (_, stream, k) = Env(ptx);
        Skip.IfNot(k.HasQwen4ExpGqaTq(bits, d), "qwen4exp.ptx has no grouped TurboQuant gather (rebuild native/ptx)");
        using var dt = Prepare(k, stream, GroupedCase(d, bits, nH, nKv, rows, tiled));
        Assert.NotEqual(nH / nKv, nKv);
        var want = Reference(dt);
        var scalar = Launch(k, stream, dt, 0);
        var got = Launch(k, stream, dt, 0, grouped: true);
        double rel = RelL2(want, got), relScalar = RelL2(want, scalar);
        double maxDelta = 0; for (int i = 0; i < got.Length; i++) maxDelta = Math.Max(maxDelta, Math.Abs(got[i] - scalar[i]));
        bool identical = got.AsSpan().SequenceEqual(scalar);
        output.WriteLine($"hd {d} tq{bits} {nH}/{nKv} rows {rows} tiled {tiled}: grouped relL2 {rel:E3} (scalar {relScalar:E3}); bit-identical to scalar {identical}, max |delta| {maxDelta:E3}");
        Assert.True(rel < 5e-6, $"grouped relL2 {rel:E3}");
        Assert.True(got.All(float.IsFinite));
    }

    /// <summary>The channel-slice grid (no reduction, K decoded once per slice) matches the oracle at every slice count.</summary>
    [SkippableTheory]
    [InlineData(64, 4, 8, 2)]
    [InlineData(256, 8, 16, 2)]
    [InlineData(64, 8, 8, 2)]
    [InlineData(256, 4, 16, 2)]
    public void GroupedAttention_SlicesMatchTheOracle(int d, int bits, int nH, int nKv)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (_, stream, k) = Env(ptx);
        Skip.IfNot(k.HasQwen4ExpGqaTq(bits, d), "qwen4exp.ptx has no grouped TurboQuant gather (rebuild native/ptx)");
        using var dt = Prepare(k, stream, MakeTiledCase(d, bits, nH, nKv, 5));
        var want = Reference(dt);
        foreach (int slices in new[] { 1, 2, 4, 8 })
        {
            double rel = RelL2(want, Launch(k, stream, dt, 0, grouped: true, slices: slices));
            output.WriteLine($"hd {d} tq{bits} slices {slices}: relL2 {rel:E3}");
            Assert.True(rel < 5e-6, $"slices {slices}: relL2 {rel:E3}");
        }
        k.Qwen4ExpGqaTqSlices = null;
    }

    /// <summary>
    /// Short key lists against the decoded-history oracle: a single-key row (position 0, n = 1), a 2-key row, single-tile sparse rows (n = 33 and 32 keys, under one 64-key tile) next
    /// to multi-tile-free dense rows, at 1 / 2 / 8 slices (a 1-key row with 8 slices leaves most slice blocks nearly idle).
    /// </summary>
    [SkippableTheory]
    [InlineData(64, 4, 8, 2)]
    [InlineData(256, 8, 16, 2)]
    public void GroupedAttention_ShortKeyListsMatchTheOracle(int d, int bits, int nH, int nKv)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (_, stream, k) = Env(ptx);
        Skip.IfNot(k.HasQwen4ExpGqaTq(bits, d), "qwen4exp.ptx has no grouped TurboQuant gather (rebuild native/ptx)");
        using var dt = Prepare(k, stream, new Case(d, bits, nH, nKv, [0, 1, 40, 63, 90]));   // n = 1, 2, 33 (sparse), 32 (sparse), 35 (sparse)
        var want = Reference(dt);
        foreach (int slices in new[] { 1, 2, 8 })
        {
            var got = Launch(k, stream, dt, 0, grouped: true, slices: slices);
            double rel = RelL2(want, got), row0 = RelL2(want.AsSpan(0, nH * d).ToArray(), got.AsSpan(0, nH * d).ToArray());
            output.WriteLine($"hd {d} tq{bits} short rows, slices {slices}: relL2 {rel:E3} (single-key row {row0:E3})");
            Assert.True(rel < 5e-6, $"slices {slices}: relL2 {rel:E3}");
            Assert.True(got.All(float.IsFinite));
        }
        k.Qwen4ExpGqaTqSlices = null;
    }

    /// <summary>
    /// Every grouped-kernel mutant moves the output by orders of magnitude more than the healthy deviation: 1 every query head of a group reads head 0's query, 2 h % nKV
    /// grouping, 3 V norm folded into the softmax sum, 4 the neighbouring row's key list, 5 K norm dropped. Test-only PTX entries at tq4 / hd 64 and tq8 / hd 256.
    /// </summary>
    [SkippableTheory]
    [InlineData(64, 4, 8, 2, 1, "group index dropped (head 0's query for the whole group)")]
    [InlineData(64, 4, 8, 2, 2, "h % nKV grouping")]
    [InlineData(64, 4, 8, 2, 3, "V norm folded into the softmax sum")]
    [InlineData(64, 4, 8, 2, 4, "neighbouring row's key list")]
    [InlineData(64, 4, 8, 2, 5, "K norm dropped")]
    [InlineData(256, 8, 16, 2, 1, "group index dropped (head 0's query for the whole group)")]
    [InlineData(256, 8, 16, 2, 2, "h % nKV grouping")]
    [InlineData(256, 8, 16, 2, 3, "V norm folded into the softmax sum")]
    [InlineData(256, 8, 16, 2, 4, "neighbouring row's key list")]
    [InlineData(256, 8, 16, 2, 5, "K norm dropped")]
    public void GroupedKernelMutants_AreDetected(int d, int bits, int nH, int nKv, int mutant, string what)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (_, stream, k) = Env(ptx);
        Skip.IfNot(k.HasQwen4ExpGqaTq(bits, d), "qwen4exp.ptx has no grouped TurboQuant gather (rebuild native/ptx)");
        using var dt = Prepare(k, stream, MakeTiledCase(d, bits, nH, nKv, 5));
        var want = Reference(dt);
        double healthy = RelL2(want, Launch(k, stream, dt, 0, grouped: true)), bad = RelL2(want, Launch(k, stream, dt, mutant, grouped: true));
        output.WriteLine($"hd {d} tq{bits} grouped mutant {mutant} ({what}): relL2 {bad:E3} vs healthy {healthy:E3}");
        Assert.True(bad > 1e-2 && bad > 50 * healthy, $"grouped mutant {mutant} ({what}) survives: relL2 {bad:E3}");
    }

    /// <summary>
    /// The same K signs on both sides (equal seeds) would hide a K / V sign mix-up: substituting the V signs for the Q rotation must move this fixture's output.
    /// </summary>
    [SkippableFact]
    public void SwappedSigns_MoveTheOutput()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (_, stream, k) = Env(ptx);
        using var dt = Prepare(k, stream, MakeCase(64, 4, 8, 2, 5));
        var want = Reference(dt);
        Assert.False(dt.CodecK.RotationSigns.SequenceEqual(dt.CodecV.RotationSigns), "K and V signs are equal: a sign mix-up would be invisible");
        // Q rotated with V signs: swap the pointers on the same data.
        var swapped = new Data
        {
            C = dt.C, CodecK = dt.CodecK, CodecV = dt.CodecV, KDec = dt.KDec, VDec = dt.VDec, Q = dt.Q, Sel = dt.Sel, Keep = [], KCodes = dt.KCodes, VCodes = dt.VCodes,
            KNorm = dt.KNorm, VNorm = dt.VNorm, Centroids = dt.Centroids, SignsK = dt.SignsV, SignsV = dt.SignsK, Sel_ = dt.Sel_, Pos = dt.Pos,
        };
        double bad = RelL2(want, Launch(k, stream, swapped, 0));
        Assert.True(bad > 1e-2, $"swapped signs relL2 {bad:E3}");
    }

    /// <summary>The F32 query rotation entry equals the CPU codec's rotation (same operation order), and a rotation skipped / applied with the other signs differs.</summary>
    [SkippableFact]
    public void MtpWindowKernel_MatchesDecodedHistoryOracle()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (_, stream, k) = Env(ptx);
        var c = MakeCase(64, 4, 8, 2, 5);
        using var dt = Prepare(k, stream, c);
        int rows = c.Positions.Length, window = 64;
        // Cell positions of the head: dense over the trailing window. Reference = full dense attention over the decoded cells.
        using var q = PaddedBuffer.Of(dt.Q);
        using var o = PaddedBuffer.Zeroed((rows * c.NH * c.D + 2L * c.NH * c.D) * 4);
        int cuv = new TurboQuantLayout(c.D, c.NKv, c.Bits, TqNormFormat.F16).CodeUintsPerVec;
        k.LaunchTqRotateQF32(q.Ptr, rows, c.NH, c.D, dt.SignsK.Ptr, stream.Handle);
        k.LaunchQ4eDenseWindowAttentionTq(q.Ptr, Q4ePageTables.Single(dt.KCodes.Ptr), Q4ePageTables.Single(dt.VCodes.Ptr), Q4ePageTables.Single(dt.KNorm.Ptr), Q4ePageTables.Single(dt.VNorm.Ptr), dt.Centroids.Ptr, dt.Pos.Ptr, o.Ptr, 0, rows, c.NH, c.NKv, c.D, window, 1f / MathF.Sqrt(c.D), c.Bits, cuv, 0, stream.Handle);
        k.LaunchTqRotateO(o.Ptr, rows, c.NH, c.D, dt.SignsV.Ptr, stream.Handle);
        stream.Synchronize();
        var got = o.Read<float>(rows * c.NH * c.D);
        Assert.True(o.Read<float>(2L * c.NH * c.D, rows * c.NH * c.D * 4L).All(x => x == 0f), "the window kernel wrote past its rows");
        o.AssertCanary("window output");
        int kvElems = c.NKv * c.D, G = c.NH / c.NKv;
        var want = new float[got.Length];
        for (int r = 0; r < rows; r++)
            for (int h = 0; h < c.NH; h++)
            {
                int p = c.Positions[r], n = Math.Min(p + 1, window), start = p + 1 - n, kvh = h / G;
                var s = new double[n];
                for (int i = 0; i < n; i++)
                {
                    double dot = 0;
                    for (int x = 0; x < c.D; x++) dot += dt.Q[(r * c.NH + h) * c.D + x] * (double)dt.KDec[(start + i) * kvElems + kvh * c.D + x];
                    s[i] = dot / Math.Sqrt(c.D);
                }
                double mx = s.Max(), sum = 0;
                for (int i = 0; i < n; i++) { s[i] = Math.Exp(s[i] - mx); sum += s[i]; }
                for (int x = 0; x < c.D; x++)
                {
                    double acc = 0;
                    for (int i = 0; i < n; i++) acc += s[i] * dt.VDec[(start + i) * kvElems + kvh * c.D + x];
                    want[(r * c.NH + h) * c.D + x] = (float)(acc / sum);
                }
            }
        double rel = RelL2(want, got);
        output.WriteLine($"MTP window kernel relL2 {rel:E3}");
        Assert.True(rel < 5e-6, $"MTP window relL2 {rel:E3}");   // measured 2.8e-7; mutants >= 0.9
        foreach (var (mut, name) in new[] { (1, "K norm"), (2, "V norm in sum"), (3, "head index"), (4, "bit offset") })
        {
            using var q2 = PaddedBuffer.Of(dt.Q);
            using var o2 = PaddedBuffer.Zeroed(got.Length * 4L);
            k.LaunchTqRotateQF32(q2.Ptr, rows, c.NH, c.D, dt.SignsK.Ptr, stream.Handle);
            k.LaunchQ4eDenseWindowAttentionTq(q2.Ptr, dt.KCodes.Ptr, dt.VCodes.Ptr, dt.KNorm.Ptr, dt.VNorm.Ptr, dt.Centroids.Ptr, dt.Pos.Ptr, o2.Ptr, 0, rows, c.NH, c.NKv, c.D, window, 1f / MathF.Sqrt(c.D), c.Bits, cuv, mut, stream.Handle);
            k.LaunchTqRotateO(o2.Ptr, rows, c.NH, c.D, dt.SignsV.Ptr, stream.Handle);
            stream.Synchronize();
            double bad = RelL2(want, o2.Read<float>(got.Length));
            output.WriteLine($"window mutant {mut} ({name}): relL2 {bad:E3}");
            Assert.True(bad > 1e-2 && bad > 50 * rel, $"window mutant {mut} ({name}) survives: {bad:E3}");
        }
    }

    /// <summary>The device encode is byte-identical with the CPU codec (codes and F16 norm), for K and V seeds, including the zero padding of the last word.</summary>
    [SkippableTheory]
    [InlineData(64, 3)]
    [InlineData(64, 4)]
    [InlineData(256, 4)]
    [InlineData(256, 8)]
    public void Encode_IsByteExactWithTheCpuCodec(int d, int bits)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (_, stream, k) = Env(ptx);
        const int rows = 9, nKv = 2;
        foreach (bool vSide in new[] { false, true })
        {
            ulong seed = 0x5DEECE66DUL ^ (vSide ? TurboQuantCodec.VSeedMask : 0);
            var codec = new TurboQuantCodec(d, bits, seed);
            var layout = new TurboQuantLayout(d, nKv, bits, TqNormFormat.F16);
            int cuv = layout.CodeUintsPerVec;
            var src = Rand(rows * nKv * d, vSide ? 7 : 8, true, d);
            src[3 * nKv * d] = 0; Array.Clear(src, 4 * nKv * d, d);   // an all-zero head vector: norm 0
            using var s = PaddedBuffer.Of(src);
            using var cen = PaddedBuffer.Of(codec.Centroids.ToArray()); using var sg = PaddedBuffer.Of(codec.RotationSigns.ToArray());
            using var codes = PaddedBuffer.Zeroed(rows * nKv * cuv * 4L + 4); using var norms = PaddedBuffer.Zeroed((rows * nKv * 2L + 3) / 4 * 4);
            k.LaunchTurboQuantEncodeF32(s.Ptr, cen.Ptr, sg.Ptr, codes.Ptr, norms.Ptr, rows, d, nKv, bits, cuv, 1 << bits, 0, codec.InvSqrtD, stream.Handle, TqNormFormat.F16);
            stream.Synchronize();
            foreach (var (b, n) in new[] { (s, "src"), (codes, "codes"), (norms, "norms"), (cen, "centroids"), (sg, "signs") }) b.AssertCanary(n);
            var cb = codes.Read<byte>(rows * nKv * cuv * 4L); var nb = norms.Read<ushort>(rows * nKv);
            int vb = codec.CodeBytesPerVector;
            for (int hv = 0; hv < rows * nKv; hv++)
            {
                var cpuCodes = new byte[vb];
                float cpuNorm = codec.Encode(src.AsSpan(hv * d, d), cpuCodes);
                Assert.True(cpuCodes.AsSpan().SequenceEqual(cb.AsSpan(hv * cuv * 4, vb)), $"{(vSide ? "V" : "K")} vector {hv}: codes differ from the CPU codec");
                for (int t = vb; t < cuv * 4; t++) Assert.Equal(0, cb[hv * cuv * 4 + t]);
                Assert.Equal(BitConverter.HalfToUInt16Bits((Half)Math.Min(cpuNorm, 65504f)), nb[hv]);
            }
        }
    }

    // ───────────────────────── model level (fixture TqQsa) ─────────────────────────

    private static byte[] Fixture() => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.TqQsa, Q4eQuant.F32);
    private const int Tokens = 100;

    private CudaQwen3MoeHybridTransformerModel Load(Q4eCudaRig rig, string ptx)
    {
        var m = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var g);
        _d.Add(g); _d.Add(m);
        return m;
    }

    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    /// <summary>Per-row logits of a chunked prefill (chunks of 13 tokens straddling the dense-to-sparse crossing) then 1-token decode, rows from position 40.</summary>
    private static float[][] Run(CudaQwen3MoeHybridTransformerModel m, int vocab, ILoraAdapter? ad = null, int capacity = Tokens + 8)
    {
        var ids = VulkanQwen4ExpParityTests.Ids(Tokens, vocab, seed: 5);
        var kv = m.CreateKvCache(capacity);
        var rows = new List<float[]>();
        int pos = 0;
        while (pos < ids.Length)
        {
            int n = Math.Min(pos < 52 ? 13 : 1, ids.Length - pos);
            var r = Rows(m.Forward(ids.AsSpan(pos, n).ToArray(), Enumerable.Range(pos, n).ToArray(), -1, kv, ad));
            if (pos + n >= 40) rows.Add(r.AsSpan((n - 1) * vocab, vocab).ToArray());
            pos += n;
        }
        return [.. rows];
    }

    private static double MeanRel(float[][] a, float[][] b) => a.Zip(b, (x, y) => RelL2(x, y)).Average();

    /// <summary>
    /// tq8 tracks the F16 cache on the fixture (sparse and dense rows, prefill and decode, G = 4), tq4 is looser, and every host mutant (rotation order, signs, skipped rotations)
    /// moves the logits beyond the healthy tq8 deviation.
    /// </summary>
    [SkippableFact]
    public void Model_Tq8TracksF16_AndHostMutantsMove()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        int V = rig.Config.VocabSize;
        var f16 = Run(Load(rig, ptx), V);
        var tq8m = Load(rig, ptx);
        Skip.IfNot(tq8m.CanRunTurboQuantKv(Tq(8)), "the TurboQuant kernels are not loaded");
        Assert.True(tq8m.ConfigureKvStorageTurboQuant(Tq(8)));
        var tq8 = Run(tq8m, V);
        double healthy = MeanRel(f16, tq8);
        var tq4m = Load(rig, ptx); Assert.True(tq4m.ConfigureKvStorageTurboQuant(Tq(4)));
        double rel4 = MeanRel(f16, Run(tq4m, V));
        output.WriteLine($"mean relL2 vs F16: tq8 {healthy:E3}, tq4 {rel4:E3}");
        // Measured mean relL2 vs F16: tq8 6.4e-4, tq4 8.9e-3. 3e-3 = ~5x over tq8, 15x under the weakest host mutant (O after gate, 4.7e-2).
        Assert.True(healthy < 3e-3, $"tq8 deviates from F16 by {healthy:E3}");
        Assert.True(healthy < rel4, $"tq8 ({healthy:E3}) must beat tq4 ({rel4:E3})");
        Assert.True(tq8m.TqKvAllocatedBytes > 0);
        Assert.True(tq8m.Q4eGqaTqLaunches > 0, "the grouped TurboQuant gather never served the run (the scalar fallback did)");
        // The cache holds codes + norms and nothing else (K/V bytes per token = the layout's, never an F16 figure).
        Assert.Equal(TurboQuantInPlaceSupport.KvBytesPerToken(rig.Config, Tq(8)), tq8m.KvBytesPerToken);
        foreach (var mutant in new[] { CudaQwen3MoeHybridTransformerModel.Q4Mutant.TqRotateOAfterGate, CudaQwen3MoeHybridTransformerModel.Q4Mutant.TqSkipRotateO,
                                       CudaQwen3MoeHybridTransformerModel.Q4Mutant.TqSkipRotateQ, CudaQwen3MoeHybridTransformerModel.Q4Mutant.TqRotateQWithVSigns,
                                       CudaQwen3MoeHybridTransformerModel.Q4Mutant.TqRotateOWithKSigns })
        {
            var m = Load(rig, ptx); Assert.True(m.ConfigureKvStorageTurboQuant(Tq(8)));
            m.Q4Mutation = mutant;
            double bad = MeanRel(f16, Run(m, V));
            output.WriteLine($"{mutant}: mean relL2 vs F16 {bad:E3} (healthy {healthy:E3})");
            Assert.True(bad > 3 * healthy && bad > 2e-2, $"{mutant} survives: {bad:E3} vs healthy {healthy:E3}");
        }
    }

    /// <summary>
    /// The released attention geometry (head_dim 256, 64 rotary dims; the grouped kernel's hd 256 lane mapping and the 48 KiB shared-memory bound are specific to it): the
    /// grouped gather serves the whole run (proved by its launch counter, the scalar twin's run has none), tq8 tracks F16, and grouped vs scalar agree to far below the
    /// codec's own deviation. tq4 is reported.
    /// </summary>
    [SkippableFact]
    public void Model_Hd256_GroupedGather_ServesTheRun_AndTracksScalarAndF16()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.TqQsa with { HeadDim = 256, RopeDim = 64, IdxDim = 64 }, Q4eQuant.F32));
        int V = rig.Config.VocabSize;
        Assert.Equal(256, rig.Config.HeadDim);
        var f16 = Run(Load(rig, ptx), V);
        double tq8Vs16 = 0, groupedVsScalar = 0;
        foreach (int bits in new[] { 8, 4 })
        {
            var grouped = Load(rig, ptx);
            Skip.IfNot(grouped.CanRunTurboQuantKv(Tq(bits)), "the TurboQuant kernels are not loaded");
            Assert.True(grouped.ConfigureKvStorageTurboQuant(Tq(bits)));
            grouped.Q4QsaGqaOverride = true;
            var g = Run(grouped, V);
            Assert.True(grouped.Q4eGqaTqLaunches > 0, $"tq{bits}: the grouped gather never served the run");
            var scalar = Load(rig, ptx); Assert.True(scalar.ConfigureKvStorageTurboQuant(Tq(bits)));
            scalar.Q4QsaGqaOverride = false;
            var s = Run(scalar, V);
            Assert.Equal(0, scalar.Q4eGqaTqLaunches);
            double vs16 = MeanRel(f16, g), vsScalar = MeanRel(s, g), scalarVs16 = MeanRel(f16, s);
            output.WriteLine($"hd 256 tq{bits}: grouped vs F16 {vs16:E3}, scalar vs F16 {scalarVs16:E3}, grouped vs scalar {vsScalar:E3}, grouped launches {grouped.Q4eGqaTqLaunches}");
            if (bits == 8) { tq8Vs16 = vs16; groupedVsScalar = vsScalar; }
        }
        Assert.True(tq8Vs16 < 3e-3, $"hd 256 tq8 grouped deviates from F16 by {tq8Vs16:E3}");
        Assert.True(groupedVsScalar < 1e-4, $"hd 256 tq8 grouped deviates from the scalar twin by {groupedVsScalar:E3}");
    }

    /// <summary>The CPU oracle (F16-free F32 cache) and the tq8 CUDA run agree to the same order as the F16 CUDA run does.</summary>
    [SkippableFact]
    public void Model_Tq8_vs_CpuOracle()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        int V = rig.Config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(Tokens, V, seed: 5);
        rig.Cpu.ResetSequenceState();
        var cpu = new List<float[]>();
        int pos = 0;
        while (pos < ids.Length)
        {
            int n = Math.Min(pos < 52 ? 13 : 1, ids.Length - pos);
            var r = Rows(rig.Cpu.Forward(ids.AsSpan(pos, n).ToArray(), Enumerable.Range(pos, n).ToArray(), -1, kvCache: null, (ILoraAdapter?)null));
            if (pos + n >= 40) cpu.Add(r.AsSpan((n - 1) * V, V).ToArray());
            pos += n;
        }
        var tq8m = Load(rig, ptx);
        Skip.IfNot(tq8m.CanRunTurboQuantKv(Tq(8)), "the TurboQuant kernels are not loaded");
        tq8m.ConfigureKvStorageTurboQuant(Tq(8));
        double rel = MeanRel([.. cpu], Run(tq8m, V));
        double relF16 = MeanRel([.. cpu], Run(Load(rig, ptx), V));
        output.WriteLine($"mean relL2 vs CPU oracle: tq8 {rel:E3}, F16 {relF16:E3}");
        // Measured vs the CPU oracle: tq8 6.4e-4 (F16 1.9e-5). Same 3e-3 bound as the F16 comparison.
        Assert.True(rel < 3e-3, $"tq8 vs CPU oracle {rel:E3}");
    }

    /// <summary>
    /// Idempotent and safe preparation: the same request is a no-op, an ineligible one answers false and changes nothing, a different one after first use throws and leaves the
    /// existing format intact, and the user-facing capability stays false until the flip step.
    /// </summary>
    [SkippableFact]
    public void Prepare_IsIdempotent_AndRefusesAChangeAfterFirstUse()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        var m = Load(rig, ptx);
        Skip.IfNot(m.CanRunTurboQuantKv(Tq(4)), "the TurboQuant kernels are not loaded");
        Assert.False(m.Q4eTqActive);
        Assert.True(m.ConfigureKvStorageTurboQuant(Tq(4)));
        var state = m.Q4eTq;
        Assert.True(m.ConfigureKvStorageTurboQuant(Tq(4)));           // same request: no-op
        Assert.Same(state, m.Q4eTq);
        Assert.False(m.ConfigureKvStorageTurboQuant(new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: 4, TurboQuantUseQjl: true)));   // ineligible (QJL)
        Assert.False(m.ConfigureKvStorageTurboQuant(new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.Q8_0, TurboQuantBits: 4)));                               // mixed pair
        Assert.Same(state, m.Q4eTq);
        Assert.True(m.ConfigureKvStorageTurboQuant(Tq(3)));           // before any storage: replaces the format
        Assert.Equal(3, m.Q4eTq!.Bits);
        Assert.True(m.NeverUsesPagedKv);
        _ = Run(m, rig.Config.VocabSize);                              // first use: storage exists
        var before = m.Q4eTq;
        Assert.True(m.ConfigureKvStorageTurboQuant(Tq(3)));           // same request after first use: still a no-op
        Assert.Throws<InvalidOperationException>(() => m.ConfigureKvStorageTurboQuant(Tq(4)));
        Assert.Same(before, m.Q4eTq);
        Assert.Equal(3, m.Q4eTq!.Bits);
        // The user-facing capability follows the prepared format (F1): the instance holds 3 bits, so a 4-bit request is not served, and after first use it cannot be.
        DotLLM.Core.Models.IModel host = m;
        Assert.True(host.SupportsInPlaceTurboQuant(Tq(3)));
        Assert.True(host.SupportsInPlaceTurboQuantMtp(Tq(3)));
        Assert.False(host.SupportsInPlaceTurboQuant(Tq(4)));
        Assert.Throws<InvalidOperationException>(() => m.TryPrepareInPlaceTurboQuantKv(Tq(4)));
    }

    /// <summary>A Qwen3.5/3.6 hybrid on the same class never takes the TurboQuant or the never-paged path.</summary>
    [SkippableFact]
    public void NonQwen4ExpHybrid_NeverTakesTheTurboQuantOrNeverPagedPath()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-q35-tq-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "q35.gguf");
            File.WriteAllBytes(path, Qwen35MoeOffloadGguf.Build());
            var g = GgufFile.Open(path);
            var cfg = GgufModelConfigExtractor.Extract(g.Metadata);
            using var m = CudaQwen3MoeHybridTransformerModel.LoadFromGguf(g, cfg, 0, ptx, null);
            using var _g = g;
            IModel host = m;
            Assert.False(m.IsQwen4Exp);
            Assert.False(host.NeverUsesPagedKv);
            Assert.False(m.CanRunTurboQuantKv(Tq(4)));
            Assert.False(m.TryPrepareInPlaceTurboQuantKv(Tq(4)));
            Assert.False(m.ConfigureKvStorageTurboQuant(Tq(4)));
            Assert.False(m.Q4eTqActive);
            Assert.False(host.SupportsInPlaceTurboQuant(Tq(4)));
            Assert.NotNull(TurboQuantKv.PostLoadRefusal(Tq(4), null, KvCommand.Run, paged: false, cfg, m, false, false));
            Assert.NotNull(TurboQuantKv.PostLoadRefusal(Tq(4), null, KvCommand.Serve, paged: true, cfg, m, false, false));
            Assert.Throws<NotSupportedException>(() => TurboQuantKv.CreateFactory(m, Tq(4)));
        }
        finally { try { Directory.Delete(dir, true); } catch (IOException) { } }
    }

    /// <summary>
    /// Growth keeps the live rows of codes and norms (and a zero guard word at the new end): a cache grown lazily gives bit-identical logits to one allocated in one step, and no write
    /// reaches the rows or guard word past the live length.
    /// </summary>
    [SkippableFact]
    public void Growth_IsBitIdentical_AndNothingWritesPastTheLiveRows()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        int V = rig.Config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(Tokens, V, seed: 5);
        var one = Load(rig, ptx); Skip.IfNot(one.CanRunTurboQuantKv(Tq(4)), "kernels"); one.ConfigureKvStorageTurboQuant(Tq(4));
        var grown = Load(rig, ptx); grown.ConfigureKvStorageTurboQuant(Tq(4));
        var kvOne = one.CreateKvCache(Tokens + 8);
        var kvGrown = grown.CreateKvCache(48);
        float[] a = [], b = [];
        int pos = 0;
        while (pos < ids.Length)
        {
            int n = Math.Min(pos < 52 ? 13 : 1, ids.Length - pos);
            var chunk = ids.AsSpan(pos, n).ToArray(); var p = Enumerable.Range(pos, n).ToArray();
            if (pos + n > kvGrown.MaxLength) Assert.True(kvGrown.TryGrowTo(Tokens + 8), "growth was refused");
            a = Rows(one.Forward(chunk, p, -1, kvOne, null)); b = Rows(grown.Forward(chunk, p, -1, kvGrown, null));
            Assert.True(a.AsSpan().SequenceEqual(b), $"logits differ after a lazy growth at position {pos}");
            pos += n;
        }
        for (int slot = 0; slot < 2; slot++)
            foreach (bool value in new[] { false, true })
            {
                var (codes, norms) = grown.DebugReadTqKvRowsForTest(slot, Tokens + 8, value);
                var t = grown.Q4eTq!;
                Assert.True(codes.AsSpan((int)(Tokens * t.CodeRowBytes)).ToArray().All(x => x == 0), $"slot {slot} {(value ? "V" : "K")}: codes written past the live rows or into the guard word");
                Assert.True(norms.AsSpan((int)(Tokens * t.NormRowBytes)).ToArray().All(x => x == 0), $"slot {slot} {(value ? "V" : "K")}: norms written past the live rows");
                Assert.Contains(norms, x => x != 0);
            }
    }

    /// <summary>
    /// A verify that rejects rows: rolling the K/V and the recurrent state back and writing different rows gives bit-identical logits to a run that never saw the rejected rows
    /// (rejected codes and norms are overwritten in place, nothing is checkpointed).
    /// </summary>
    [SkippableFact]
    public void TrunkRollback_OverwritesRejectedRowsInPlace()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        int V = rig.Config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(60, V, seed: 5);
        CudaQwen3MoeHybridTransformerModel New() { var m = Load(rig, ptx); Skip.IfNot(m.CanRunTurboQuantKv(Tq(4)), "kernels"); m.ConfigureKvStorageTurboQuant(Tq(4)); return m; }
        var clean = New(); var rolled = New();
        int T = 44;   // past the sparse crossing (35)
        var prompt = ids.AsSpan(0, T).ToArray();
        var kvC = clean.CreateKvCache(80); var kvR = rolled.CreateKvCache(80);
        clean.Forward(prompt, Enumerable.Range(0, T).ToArray(), -1, kvC, null).Dispose();
        rolled.Forward(prompt, Enumerable.Range(0, T).ToArray(), -1, kvR, null).Dispose();
        var good = ids.AsSpan(T, 5).ToArray(); var bad = ids.AsSpan(T + 5, 5).ToArray();
        var ckpt = ((IModel)rolled).CheckpointRecurrentState();
        rolled.Forward(bad, Enumerable.Range(T, 5).ToArray(), -1, kvR, null).Dispose();   // the rejected verify rows
        ((IModel)rolled).RestoreRecurrentState(ckpt);
        kvR.Rollback(T);
        var want = Rows(clean.Forward(good, Enumerable.Range(T, 5).ToArray(), -1, kvC, null));
        var got = Rows(rolled.Forward(good, Enumerable.Range(T, 5).ToArray(), -1, kvR, null));
        Assert.True(want.AsSpan().SequenceEqual(got), "rolling back and rewriting rows is not bit-identical with never having written them");
        var (kc, kn) = clean.DebugReadTqKvRowsForTest(0, T + 5, false); var (kc2, kn2) = rolled.DebugReadTqKvRowsForTest(0, T + 5, false);
        Assert.True(kc.AsSpan().SequenceEqual(kc2) && kn.AsSpan().SequenceEqual(kn2), "the cached codes / norms differ after the rollback");
    }

    // ───────────────────────── LoRA ─────────────────────────

    private ILoraAdapter MakeAdapter(ModelConfig cfg, IEnumerable<string> projs, float scaleA = 0.5f)
    {
        const int rank = 6;
        var rng = new Random(77);
        int hidden = cfg.HiddenSize, nH = cfg.NumAttentionHeads, d = cfg.HeadDim;
        float F16(float v) => (float)(Half)v;
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = F16((float)(rng.NextDouble() * 2 - 1) * s); return a; }
        var list = projs.ToList();
        var ad = new LoraAdapter("tq-lora", rank, 9f, list);
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (cfg.HybridLayout!.LayerKind[l] != HybridLayerKind.Attention) continue;
            int kv = cfg.HybridLayout.HeadCountKv[l] * d;
            foreach (string p in list)
            {
                (int inD, int outD) = p switch { "q_proj" => (hidden, 2 * nH * d), "k_proj" or "v_proj" => (hidden, kv), "o_proj" => (nH * d, hidden), _ => throw new ArgumentException(p) };
                float[] A = R(outD * rank, scaleA), B = R(rank * inD, 0.5f / MathF.Sqrt(inD));
                nint a = LoraAdapter.AllocAligned(A.Length), b = LoraAdapter.AllocAligned(B.Length);
                A.AsSpan().CopyTo(new Span<float>((void*)a, A.Length)); B.AsSpan().CopyTo(new Span<float>((void*)b, B.Length));
                ad.AddLayerWeights(l, p, new LoraLayerWeights(a, b, inD, outD));
            }
        }
        _d.Add(ad);
        return ad;
    }

    /// <summary>
    /// All four attention LoRA sites under tq8: the adapter has a real effect, tq8+adapter tracks F16+adapter as closely as tq8 tracks F16 without it, and encoding K before the k_proj delta
    /// (the mutant) breaks that closeness.
    /// </summary>
    [SkippableFact]
    public void Lora_AllAttentionSites_WorkUnderTq()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        int V = rig.Config.VocabSize;
        var ad = MakeAdapter(rig.Config, ["q_proj", "k_proj", "v_proj", "o_proj"]);
        var f16Base = Run(Load(rig, ptx), V);
        var f16Ad = Run(Load(rig, ptx), V, ad);
        double effect = MeanRel(f16Base, f16Ad);
        CudaQwen3MoeHybridTransformerModel NewTq() { var m = Load(rig, ptx); Skip.IfNot(m.CanRunTurboQuantKv(Tq(8)), "kernels"); m.ConfigureKvStorageTurboQuant(Tq(8)); return m; }
        double noAd = MeanRel(f16Base, Run(NewTq(), V));
        double withAd = MeanRel(f16Ad, Run(NewTq(), V, ad));
        var mut = NewTq(); mut.Q4Mutation = CudaQwen3MoeHybridTransformerModel.Q4Mutant.TqEncodeBeforeKLora;
        double bad = MeanRel(f16Ad, Run(mut, V, ad));
        output.WriteLine($"LoRA effect {effect:E3}; tq8 vs F16 without adapter {noAd:E3}, with adapter {withAd:E3}; encode-before-k_proj-delta {bad:E3}");
        Assert.True(effect > 10 * noAd, $"the adapter's effect {effect:E3} is not visible against the tq8 deviation {noAd:E3}");
        Assert.True(withAd < 3 * noAd + 1e-3, $"tq8 + adapter deviates {withAd:E3} from F16 + adapter");
        Assert.True(bad > 3 * withAd && bad > 1e-2, $"the encode-before-LoRA mutant survives: {bad:E3} vs {withAd:E3}");
    }

    // ───────────────────────── MTP head ─────────────────────────

    private (CudaQwen3MoeHybridTransformerModel M, string Head) NewHeadModel(Q4eCudaRig rig, string ptx, string headPath, int? tqBits)
    {
        var m = Load(rig, ptx);
        if (tqBits is { } b) { Skip.IfNot(m.CanRunTurboQuantKv(Tq(b)), "kernels"); Assert.True(m.ConfigureKvStorageTurboQuant(Tq(b))); }
        m.AttachMtpHead(headPath);
        return (m, headPath);
    }

    /// <summary>
    /// The head's cells hold codes + norms with the trunk's codec: a draft step, a re-seed and a different draft step overwrite the SAME cell in place, and re-running the first draft
    /// reproduces its cell bytes and logits bit for bit (rollback is a length change; nothing keeps an old norm). The tq8 head tracks the F16 head.
    /// </summary>
    [SkippableFact]
    public void MtpHead_RollbackIdentity_AndTracksF16Head()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-tqmtp-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string head = Path.Combine(dir, "head.gguf");
            File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(Qwen4ExpRandomGguf.TqQsa, Q4eQuant.F32));
            int V = rig.Config.VocabSize;
            var ids = VulkanQwen4ExpParityTests.Ids(40, V, seed: 5);

            (float[] LogitsA, float[] LogitsA2, float[] LogitsB, byte[] CellA, byte[] CellA2, byte[] CellB, byte[] NormA, byte[] NormA2, byte[] NormB, int Cells) Round(int? bits, CudaQwen3MoeHybridTransformerModel.Q4Mutant mutant)
            {
                var (m, _) = NewHeadModel(rig, ptx, head, bits);
                if (mutant != CudaQwen3MoeHybridTransformerModel.Q4Mutant.TqMtpKeepOldNorm) m.Q4Mutation = mutant;
                var kv = m.CreateKvCache(64);
                using var st = (CudaQwen4ExpMtpState)m.CreateMtpState(64)!;
                m.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, kv, null, st).Dispose();
                int T = ids.Length;
                int last = st.CapturedTotal - 1;
                float[] Draft(int tok) { st.SeedFromCapturedRow(last); return Rows(m.ForwardMtp(st, tok, T)); }
                (byte[], byte[]) Cell()
                {
                    if (bits is null) return ([], []);
                    var t = m.Q4eTq!;
                    var (c, n) = st.DownloadTqCells(T, false);
                    return (c.AsSpan((int)((T - 1) * t.CodeRowBytes)).ToArray(), n.AsSpan((int)((T - 1) * t.NormRowBytes)).ToArray());
                }
                var la = Draft(3); var (ca, na) = Cell();
                m.Q4Mutation = mutant;   // keep-old-norm only bites once a cell already holds a real norm
                var lb = Draft(11); var (cb, nb) = Cell();
                var la2 = Draft(3); var (ca2, na2) = Cell();
                return (la, la2, lb, ca, ca2, cb, na, na2, nb, st.CellCount);
            }

            var f16 = Round(null, CudaQwen3MoeHybridTransformerModel.Q4Mutant.None);
            var tq = Round(8, CudaQwen3MoeHybridTransformerModel.Q4Mutant.None);
            Assert.True(tq.LogitsA.AsSpan().SequenceEqual(tq.LogitsA2), "re-running a draft after a rollback is not bit-identical");
            Assert.True(tq.CellA.AsSpan().SequenceEqual(tq.CellA2) && tq.NormA.AsSpan().SequenceEqual(tq.NormA2), "the rewritten cell differs from its first write");
            Assert.False(tq.CellA.AsSpan().SequenceEqual(tq.CellB) && tq.NormA.AsSpan().SequenceEqual(tq.NormB), "a different token wrote the same cell: the rollback test is vacuous");
            double healthy = RelL2(f16.LogitsA, tq.LogitsA);
            output.WriteLine($"tq8 head vs F16 head: relL2 {healthy:E3}");
            // Measured 5.8e-4; the K-signs mutant is 3.8e-2.
            Assert.True(healthy < 3e-3, $"the tq8 head deviates from the F16 head by {healthy:E3}");

            // Mutants: a rewritten cell keeping its old norm, and K cells encoded with the V signs.
            var keep = Round(8, CudaQwen3MoeHybridTransformerModel.Q4Mutant.TqMtpKeepOldNorm);
            bool kept = keep.NormB.AsSpan().SequenceEqual(keep.NormA);
            output.WriteLine($"keep-old-norm mutant: the rewritten cell kept the first token's norm = {kept} (the healthy run asserts the opposite)");
            Assert.True(kept, "the keep-old-norm mutant did not keep the old norm: it is inert");
            var ksV = Round(8, CudaQwen3MoeHybridTransformerModel.Q4Mutant.TqMtpHeadKSignsAreV);
            double badSigns = RelL2(f16.LogitsA, ksV.LogitsA);
            output.WriteLine($"K-signs-are-V mutant: relL2 vs F16 head {badSigns:E3}");
            Assert.True(badSigns > 3 * healthy, $"the K-signs mutant survives: {badSigns:E3} vs {healthy:E3}");
        }
        finally { try { Directory.Delete(dir, true); } catch (IOException) { } }
    }

    // ───────────────────────── planner (no device needed) ─────────────────────────

    /// <summary>The planner charges codes + norms for a TurboQuant request (never the F16 figure), so a small cache does not push experts to the CPU.</summary>
    [Fact]
    public void Planner_ChargesTurboQuantBytes_NotF16()
    {
        // The real model: 10 attention layers, 2 KV heads, hd 256: tq4 = 32 * 4 + 2 per vector = 5,200 B/token (design table), F16 20,480.
        var layout = new TurboQuantLayout(256, 2, 4, TurboQuantLayout.DefaultNorm);
        Assert.Equal(5200, layout.KvBytesPerPosition(10));
        Assert.Equal(10320, new TurboQuantLayout(256, 2, 8, TurboQuantLayout.DefaultNorm).KvBytesPerPosition(10));

        var cfg = Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.TqQsa, Q4eQuant.F32);
        string path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-plan-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, cfg);
        try
        {
            var (m, g, c) = DotLLM.Models.ModelLoader.LoadFromGguf(path);
            using var _m = m; using var _g = g;
            int layers = KvGeometry.SlotCount(c);
            const int ctx = 1 << 20;
            long f16 = CudaQwen3MoeHybridTransformerModel.PlannedKvBytes(c, layers, ctx, null, q8: false);
            long tq4 = CudaQwen3MoeHybridTransformerModel.PlannedKvBytes(c, layers, ctx, Tq(4), q8: false);
            Assert.Equal((long)ctx * TurboQuantInPlaceSupport.KvBytesPerToken(c, Tq(4)), tq4);
            Assert.Equal((long)ctx * layers * 2 * c.NumKvHeads * c.HeadDim * 2, f16);
            Assert.True(tq4 < f16 / 3);
            // The consequence: with the same free memory the tq4 reserve keeps fewer expert layers on the CPU.
            var routed = Enumerable.Repeat(100L << 20, 40).ToArray();
            long weights = 4L << 30, free = (49L << 30) / 10, baseReserve = 512L << 20;
            int cpuF16 = CudaTransformerModel.PlanCpuMoeLayers(new MoeOffloadOptions(), routed, true, weights, free, baseReserve + f16);
            int cpuTq = CudaTransformerModel.PlanCpuMoeLayers(new MoeOffloadOptions(), routed, true, weights, free, baseReserve + tq4);
            output.WriteLine($"KV reserve F16 {f16 >> 20} MiB -> {cpuF16} CPU layers; tq4 {tq4 >> 20} MiB -> {cpuTq} CPU layers");
            Assert.True(cpuTq < cpuF16, "charging TurboQuant bytes must keep more experts on the device than charging F16");
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }
}
