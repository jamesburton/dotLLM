using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// #2239 PLE host step: the row-parallel <see cref="Qwen4ExpPleBranch.ApplyProjected"/> and the pooled table gather must be BIT-identical to the
/// single-threaded path (same per-row calls, no reassociation). The shapes are asymmetric on purpose (streams != hidden / heads, row counts that do
/// not divide the thread count, fewer rows than the dilated-conv history on the second chunk) so a wrong row / head / tap offset under the split moves bits.
/// </summary>
public sealed unsafe class Qwen4ExpPleHostParallelTests
{
    private const int Hc = 4, Hidden = 128, Ngram = 3, Hpn = 5, RowDim = 64, Kernel = 4, Eos = 7;

    private static float[] Rand(int n, int seed, float scale = 1f)
    {
        var r = new Random(seed); var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(r.NextDouble() * 2 - 1) * scale;
        return a;
    }

    private static float[] RandPositive(int n, int seed) { var a = Rand(n, seed); for (int i = 0; i < n; i++) a[i] = 0.5f + MathF.Abs(a[i]); return a; }

    private static (Qwen4ExpPleBranch Branch, GCHandle Pin) Build(float[] table, long[] mult, long[] offs, long[] vocab)
    {
        var pin = GCHandle.Alloc(table, GCHandleType.Pinned);
        int row = Hc * Hidden;
        var branch = new Qwen4ExpPleBranch(
            pin.AddrOfPinnedObject(), QuantizationType.F32, table.Length / RowDim, RowDim, Ngram, Hpn, Eos, Kernel, mult, offs, vocab,
            Hc, Hidden, 1e-6f, RandPositive(row, 11), RandPositive(row, 12), RandPositive(row, 13),
            Qwen4ExpPle.TransposeConvWeight(Rand(row * Kernel, 14, 0.5f), row, Kernel),
            (_, _, _) => throw new InvalidOperationException(), (_, _, _) => throw new InvalidOperationException(),
            PleTableOptions.Disabled);
        return (branch, pin);
    }

    private static (long[] Mult, long[] Offs, long[] Vocab, float[] Table) Geometry()
    {
        int heads = (Ngram - 1) * Hpn;
        var vocab = new long[heads]; var offs = new long[heads]; long acc = 0;
        for (int h = 0; h < heads; h++) { vocab[h] = 97 + 13 * h; offs[h] = acc; acc += vocab[h]; }
        return ([1000003, 998244353, 1234567891], offs, vocab, Rand((int)acc * RowDim, 5));
    }

    [Theory]
    [InlineData(70, 4)]    // not a multiple of the thread count
    [InlineData(33, 3)]    // just above the parallel threshold
    [InlineData(257, 7)]
    public void ApplyProjected_Parallel_IsBitIdenticalToSerial_AcrossTwoChunks(int t, int threads)
    {
        var (mult, offs, vocab, table) = Geometry();
        var (branch, pin) = Build(table, mult, offs, vocab);
        var (serial, pin2) = Build(table, mult, offs, vocab);
        var pool = new ComputeThreadPool(threads);
        try
        {
            int row = Hc * Hidden;
            var ids = new int[t + 5];
            var rnd = new Random(3);
            for (int i = 0; i < ids.Length; i++) ids[i] = rnd.Next(0, 200);
            ids[9] = Eos;   // EOS inside the window: the hash cut is exercised
            var stP = branch.CreateState(); var stS = serial.CreateState();
            // chunk 0 = t rows, chunk 1 = 5 rows (fewer than the conv history of (K-1)*ngram = 9 rows -> history straddles both chunks)
            foreach (var (off, n) in new[] { (0, t), (t, 5) })
            {
                var tok = ids.AsSpan(off, n);
                var resP = Rand(n * row, 20 + off); var resS = (float[])resP.Clone();
                var keyP = Rand(n * row, 30 + off); var keyS = (float[])keyP.Clone();
                var val = Rand(n * Hidden, 40 + off);
                serial.ApplyProjectedSerial(tok, stS, resS, keyS, val);
                if (n >= Qwen4ExpPle.ParallelMinRows) branch.ApplyProjectedParallelForTest(pool, tok, stP, resP, keyP, val);
                else branch.ApplyProjectedSerial(tok, stP, resP, keyP, val);
                Assert.Equal(resS, resP);
                Assert.Equal(keyS, keyP);
                Assert.Equal(stS.TokenHistory, stP.TokenHistory);
                Assert.True(stS.ConvHistory.SequenceEqual(stP.ConvHistory), "conv history diverged");
            }
        }
        finally { pool.Dispose(); pin.Free(); pin2.Free(); }
    }

    [Theory]
    [InlineData(2)]
    [InlineData(5)]
    public void GatherRows_Pooled_IsBitIdenticalToSerial(int threads)
    {
        var (_, _, _, table) = Geometry();
        long rows = table.Length / RowDim;
        var idx = new long[1531];   // prime: uneven split
        var rnd = new Random(9);
        for (int i = 0; i < idx.Length; i++) idx[i] = rnd.NextInt64(0, rows);
        var a = new float[idx.Length * RowDim]; var b = new float[idx.Length * RowDim];
        var pool = new ComputeThreadPool(threads);
        fixed (float* tp = table)
        {
            Qwen4ExpPle.GatherRows((nint)tp, QuantizationType.F32, rows, RowDim, idx, a);
            Qwen4ExpPle.GatherRowsParallel(pool, (nint)tp, QuantizationType.F32, rows, RowDim, idx, b);
            Assert.Equal(a, b);
            idx[^1] = rows;   // out-of-range is still rejected on the pooled path (and never reaches a worker)
            nint tbl = (nint)tp;
            Assert.Throws<ArgumentOutOfRangeException>(() => Qwen4ExpPle.GatherRowsParallel(pool, tbl, QuantizationType.F32, rows, RowDim, idx, new float[idx.Length * RowDim]));
        }
        pool.Dispose();
    }

    [Fact]
    public void ApplyProjected_ThroughTheDefaultPool_IsBitIdenticalToSerial()
    {
        var (mult, offs, vocab, table) = Geometry();
        var (branch, pin) = Build(table, mult, offs, vocab);
        var (serial, pin2) = Build(table, mult, offs, vocab);
        try
        {
            int t = 96, row = Hc * Hidden;
            var ids = Enumerable.Range(0, t).Select(i => (i * 31) % 190).ToArray();
            var resP = Rand(t * row, 1); var resS = (float[])resP.Clone();
            var keyP = Rand(t * row, 2); var keyS = (float[])keyP.Clone();
            var val = Rand(t * Hidden, 3);
            serial.ApplyProjectedSerial(ids, serial.CreateState(), resS, keyS, val);
            branch.ApplyProjected(ids, branch.CreateState(), resP, keyP, val);
            Assert.Equal(resS, resP);
        }
        finally { pin.Free(); pin2.Free(); }
    }
}
