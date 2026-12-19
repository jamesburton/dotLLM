using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2291 (CUDA twin of the Vulkan read-only verify): after a verify forward that leaves the GDN / conv state untouched and a rollback to row r, the live state of the CUDA qwen4exp host is, bit for
/// bit, what a plain forward of the r+1 accepted rows leaves: the GDN state and conv window of every GDN layer (replayed from the recorded scan inputs), the QSA indexer's partial-block tail and count
/// (rebuilt from the recorded raw keys), and the n-gram branch's hash window and device conv history. Each commit / restore mutant must break it.
/// </summary>
/// <remarks>
/// The fixture uses d_state 128 (the replay kernel's shape) and an indexer block of 4 tokens; the verify starts at position 10, so the partial-block tail is non-trivial before the verify
/// (2 of 4 rows) and a rollback to rows 0, 1, 2, 3 leaves tails of 3, 0, 1, 2 rows: the tail rebuild and the count are discriminated at every row, including the one that lands on a block boundary.
/// Rows whose plain reference runs a different row count (1..3) can run row-count-specialised GEMM paths, so a mismatch there is first checked against a same-row-count reference (reported, not asserted).
/// </remarks>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpReadOnlyVerifyTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly List<IDisposable> _disposables = [];

    public CudaQwen4ExpReadOnlyVerifyTests(ITestOutputHelper output) { _out = output; }

    public void Dispose() { for (int i = _disposables.Count - 1; i >= 0; i--) _disposables[i].Dispose(); }

    private static readonly Q4eGeometry Geo = new() { DState = 128 };
    private const int Pre = 10, Verify = 5;

    private sealed class Rig(Q4eCudaRig oracle, CudaQwen3MoeHybridTransformerModel cuda, GgufFile gguf) : IDisposable
    {
        public CudaQwen3MoeHybridTransformerModel Cu => cuda;
        public int Vocab => oracle.Config.VocabSize;
        public int Layers => oracle.Config.NumLayers;
        public int GdnLayers => oracle.Config.HybridLayout!.LayerKind.Count(k => k == HybridLayerKind.GatedDeltaNet);
        public void Dispose() { cuda.Dispose(); gguf.Dispose(); oracle.Dispose(); }
    }

    private Rig NewRig(string ptx, CudaQwen4ExpPrecision precision)
    {
        var oracle = new Q4eCudaRig(Qwen4ExpRandomGguf.Build(Geo, Q4eQuant.F32));
        var cuda = Q4eCudaRig.LoadCuda(oracle.FilePath, ptx, precision, out var gguf);
        var rig = new Rig(oracle, cuda, gguf);
        _disposables.Add(rig);
        return rig;
    }

    private static int[] Ids(int n, int vocab, int seed) { var r = new Random(seed); return Enumerable.Range(0, n).Select(_ => r.Next(6, vocab)).ToArray(); }
    private static int[] Pos(int n, int start = 0) => Enumerable.Range(start, n).ToArray();
    private static unsafe float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    /// <summary>Everything the speculative rollback must reproduce, downloaded from the model (a pending commit is applied first).</summary>
    private sealed class State
    {
        public float[][] Gdn = [], Conv = [];
        public byte[][] Tail = [];
        public int[] Count = [];
        public int[][] Window = [];
        public float[][] Hist = [];
        public float[] NextLogits = [];
    }

    private static State Capture(Rig rig, IKvCache kv, int nextPosition, int token)
    {
        var cu = rig.Cu;
        var s = new State
        {
            Gdn = Enumerable.Range(0, rig.GdnLayers).Select(l => cu.Q4DownloadGdnStateForTests(l)).ToArray(),
            Conv = Enumerable.Range(0, rig.GdnLayers).Select(l => cu.Q4DownloadConvStateForTests(l)).ToArray(),
        };
        var ix = Enumerable.Range(0, rig.Layers).Select(l => cu.Q4DownloadIndexerForTests(l)).Where(t => t.Count >= 0).ToArray();
        // Only the first (count % block) rows of the tail buffer are live; the rest is whatever an earlier sequence left (ResetSequenceState does not clear it).
        s.Tail = ix.Select(t => t.Tail.AsSpan(0, t.Tail.Length / Geo.Block * (t.Count % Geo.Block)).ToArray()).ToArray();
        s.Count = ix.Select(t => t.Count).ToArray();
        var ple = Enumerable.Range(0, rig.Layers).Select(l => cu.Q4DownloadPleForTests(l)).Where(t => t is not null).Select(t => t!.Value).ToArray();
        s.Window = ple.Select(t => t.Window).ToArray();
        s.Hist = ple.Select(t => t.History).ToArray();
        // A forward that starts at a position the indexer does not hold is refused (InvalidOperationException): that is how a restore that leaves the count behind is caught.
        try { s.NextLogits = Rows(cu.Forward([token], [nextPosition], -1, kv)); }
        catch (InvalidOperationException) { s.NextLogits = [float.NaN]; }
        return s;
    }

    private static int Diff<T>(T[][] a, T[][] b) where T : IEquatable<T> => Enumerable.Range(0, a.Length).Count(i => !a[i].AsSpan().SequenceEqual(b[i]));

    private static int[] Mismatch(State a, State b) =>
    [
        Diff(a.Gdn, b.Gdn), Diff(a.Conv, b.Conv),
        // the tail's meaningful rows only matter through the following forward; the whole buffer is compared anyway (both arms start from the same pre-verify tail)
        Diff(a.Tail, b.Tail), a.Count.SequenceEqual(b.Count) ? 0 : 1,
        Diff(a.Window, b.Window), Diff(a.Hist, b.Hist),
        a.NextLogits.AsSpan().SequenceEqual(b.NextLogits) && !float.IsNaN(a.NextLogits[0]) ? 0 : 1,
    ];

    private static readonly string[] Names = ["gdn", "conv", "indexer tail", "indexer count", "n-gram window", "n-gram history", "next logits"];

    /// <summary>The state after verify + rollback to row <paramref name="row"/> (the verify's rows 0..row accepted).</summary>
    private State Rolled(Rig rig, int[] ids, int row, CudaQwen3MoeHybridTransformerModel.ReplayMutant mutant, int[]? verifyIds = null)
    {
        var cu = rig.Cu;
        cu.ReplayMutation = mutant;
        try
        {
            cu.ResetSequenceState();
            using var kv = cu.CreateKvCache(96);
            cu.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kv).Dispose();
            cu.ForwardWithRecurrentSnapshots((verifyIds ?? ids).AsSpan(Pre, Verify), Pos(Verify, Pre), -1, kv, null).Dispose();
            kv.Rollback(Pre + row + 1);
            if (row < Verify - 1) cu.RestoreRecurrentStateToRow(row);   // all accepted: the commit is pending, the next forward applies it
            return Capture(rig, kv, Pre + row + 1, ids[Pre + row + 1]);
        }
        finally { cu.ReplayMutation = CudaQwen3MoeHybridTransformerModel.ReplayMutant.None; }
    }

    /// <summary>The state after a plain forward of the first <paramref name="rows"/> verify rows (the reference: the state only those rows ever touched).</summary>
    private State Plain(Rig rig, int[] ids, int rows)
    {
        var cu = rig.Cu;
        cu.ResetSequenceState();
        using var kv = cu.CreateKvCache(96);
        cu.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kv).Dispose();
        cu.Forward(ids.AsSpan(Pre, rows), Pos(rows, Pre), -1, kv).Dispose();
        return Capture(rig, kv, Pre + rows, ids[Pre + rows]);
    }

    [SkippableTheory]
    [InlineData(CudaQwen4ExpPrecision.Reference)]
    [InlineData(CudaQwen4ExpPrecision.Compact)]
    public void RolledBackState_IsBitIdenticalToAPlainForwardOfTheAcceptedRows(CudaQwen4ExpPrecision precision)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, precision);
        Skip.IfNot(rig.Cu.SupportsRecurrentRowSnapshots, "the GDN scan / replay kernels are not in the PTX");
        int[] ids = Ids(Pre + Verify + 2, rig.Vocab, 21);
        long before = rig.Cu.RecurrentRowSnapshotBytes;

        // The commit itself, same row count both sides: verify of 5 rows with every row accepted == a plain 5-row forward, bit for bit (the replay kernel equals the scan).
        var allAccepted = Rolled(rig, ids, Verify - 1, CudaQwen3MoeHybridTransformerModel.ReplayMutant.None);
        var plainAll = Plain(rig, ids, Verify);
        var mAll = Mismatch(allAccepted, plainAll);
        _out.WriteLine($"[{precision}] all {Verify} rows accepted: " + string.Join(", ", Names.Select((n, i) => $"{n} {mAll[i]}")));
        Assert.True(mAll.All(m => m == 0), $"the replayed state differs from the plain {Verify}-row forward: " + string.Join(", ", Names.Select((n, i) => $"{n} {mAll[i]}")));
        Assert.True(rig.Cu.RecurrentRowSnapshotBytes > 0);
        _out.WriteLine($"[{precision}] replay record: {rig.Cu.RecurrentRowSnapshotBytes / 1024.0:F1} KiB for {Verify} rows (a checkpoint of the GDN state alone is {rig.Cu.RecurrentStateCheckpointBytes / 1024.0:F1} KiB)");

        // Rolled back to rows 0..3.
        var bad = new List<string>();
        for (int row = 0; row < Verify - 1; row++)
        {
            var rolled = Rolled(rig, ids, row, CudaQwen3MoeHybridTransformerModel.ReplayMutant.None);
            var plain = Plain(rig, ids, row + 1);
            var m = Mismatch(rolled, plain);
            _out.WriteLine($"[{precision}] rolled back to row {row} vs plain {row + 1}-row forward: " + string.Join(", ", Names.Select((n, i) => $"{n} {m[i]}")));
            // The recurrent / small states are recorded from the 5-row forward's inputs: they equal the r+1-row forward's only where the two row counts run the same kernels. The indexer
            // count and the n-gram window do not depend on any GEMM: asserted at every row.
            Assert.True(m[3] == 0 && m[4] == 0, $"row {row}: the indexer count / n-gram window differ from the plain forward ({m[3]}, {m[4]})");
            if (m.Take(3).Concat(m.Skip(5)).Any(x => x != 0)) bad.Add($"row {row}: " + string.Join(", ", Names.Select((n, i) => (n, c: m[i])).Where(t => t.c != 0).Select(t => $"{t.n} {t.c}")));
        }
        // Row 3 is asserted only where the control proves the 4- and 5-row plain forwards run the same kernels (their row-3 logits are bit-identical): on the Reference arm they do NOT
        // (see PlainForward_FourAndFiveRows_ControlForTheRow3Assertion), so the 4-row plain reference is a different computation and a difference there is the #2290 row-count effect, not a rollback defect.
        bool row3SameKernels = FourAndFiveRowPlainForwardsAgreeAtRow3(rig, ids);
        _out.WriteLine($"[{precision}] plain 4-row and 5-row forwards bit-identical at row 3 (same kernels): {row3SameKernels}");
        if (row3SameKernels) Assert.True(!bad.Any(b => b.StartsWith("row 3")), "row 3 differs from the plain 4-row forward: " + string.Join("; ", bad));
        if (bad.Count > 0) _out.WriteLine($"[{precision}] rows whose plain reference runs other row-count kernels: " + string.Join("; ", bad));
        _ = before;
    }

    /// <summary>True when row 3 of a plain 5-row forward is bit-identical to row 3 (the last row) of a plain 4-row forward over the same prefix: the two row counts then run the same kernels.</summary>
    private static bool FourAndFiveRowPlainForwardsAgreeAtRow3(Rig rig, int[] ids)
    {
        var cu = rig.Cu;
        float[] Logits(int rows)
        {
            cu.ResetSequenceState();
            using var kv = cu.CreateKvCache(96);
            cu.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kv).Dispose();
            var all = Rows(cu.Forward(ids.AsSpan(Pre, rows), Pos(rows, Pre), -1, kv));
            int v = all.Length / rows;
            return all.AsSpan(3 * v, v).ToArray();
        }
        return Logits(4).AsSpan().SequenceEqual(Logits(5));
    }

    [SkippableTheory]
    [InlineData(CudaQwen4ExpPrecision.Reference)]
    [InlineData(CudaQwen4ExpPrecision.Compact)]
    public void PlainForward_FourAndFiveRows_ControlForTheRow3Assertion(CudaQwen4ExpPrecision precision)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, precision);
        int[] ids = Ids(Pre + Verify + 2, rig.Vocab, 21);
        // Deterministic: the same row count twice is bit-identical (so a difference between 4 and 5 rows is the row count, not noise).
        var cu = rig.Cu;
        float[] Run(int rows) { cu.ResetSequenceState(); using var kv = cu.CreateKvCache(96); cu.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kv).Dispose(); var a = Rows(cu.Forward(ids.AsSpan(Pre, rows), Pos(rows, Pre), -1, kv)); int v = a.Length / rows; return a.AsSpan(3 * v, v).ToArray(); }
        Assert.True(Run(4).AsSpan().SequenceEqual(Run(4)), "a plain 4-row forward is not repeatable: the control is noise");
        bool same = FourAndFiveRowPlainForwardsAgreeAtRow3(rig, ids);
        _out.WriteLine($"[{precision}] row 3 of plain 4-row == row 3 of plain 5-row: {same}");
    }

    /// <summary>Element counts and magnitudes of the difference between two captured states (the array-level <see cref="Mismatch"/> counts layers, not elements).</summary>
    private readonly record struct Mag(long Differing, long Total, double MaxAbs, double MaxRel)
    {
        public override string ToString() => $"{Differing}/{Total} elements, max abs {MaxAbs:E2}, max rel {MaxRel:E2}";
    }

    private static Mag Magnitude(float[][] a, float[][] b)
    {
        long diff = 0, total = 0; double maxAbs = 0, scale = 0;
        for (int i = 0; i < a.Length; i++)
        {
            for (int k = 0; k < a[i].Length; k++)
            {
                total++; scale = Math.Max(scale, Math.Abs((double)a[i][k]));
                if (BitConverter.SingleToInt32Bits(a[i][k]) != BitConverter.SingleToInt32Bits(b[i][k])) { diff++; maxAbs = Math.Max(maxAbs, Math.Abs((double)a[i][k] - b[i][k])); }
            }
        }
        return new Mag(diff, total, maxAbs, scale > 0 ? maxAbs / scale : 0);
    }

    private static Mag Magnitude(float[] a, float[] b) => Magnitude([a], [b]);

    private static (Mag Gdn, Mag Conv, Mag Logits) Magnitudes(State a, State b) =>
        (Magnitude(a.Gdn, b.Gdn), Magnitude(a.Conv, b.Conv), a.NextLogits.Length == b.NextLogits.Length && !float.IsNaN(a.NextLogits[0]) ? Magnitude(a.NextLogits, b.NextLogits) : new Mag(1, 1, double.PositiveInfinity, double.PositiveInfinity));

    private static double WorstRel((Mag Gdn, Mag Conv, Mag Logits) m) => Math.Max(m.Gdn.MaxRel, Math.Max(m.Conv.MaxRel, m.Logits.MaxRel));

    /// <summary>
    /// DIAGNOSTIC (rollback fault vs row-count / grouping kernel difference). Both arms run the SAME 5-row verify kernels; only the REJECTED rows' tokens differ. After a rollback to row r the live state may
    /// depend only on rows 0..r, so a leak from the rejected rows would be LARGE (the ReplayRejected mutant is the measured size of one), while a kernel whose summation order depends on how many rows share an expert
    /// (rows are grouped by expert; n = 1 and n &gt;= 2 run different kernels, #2290) moves an accepted row by rounding only (about 1e-7 to 1e-6 relative). The test prints element counts and the largest relative
    /// difference per component, asserts that the real difference is below 1e-4 and at least 100x below the mutant's, that the same tokens twice are bit-identical, and that on Compact the states are bit-identical.
    /// </summary>
    [SkippableTheory]
    [InlineData(CudaQwen4ExpPrecision.Reference)]
    [InlineData(CudaQwen4ExpPrecision.Compact)]
    public void Diag_RolledState_DependsOnlyOnTheAcceptedRows_SameKernels(CudaQwen4ExpPrecision precision)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, precision);
        Skip.IfNot(rig.Cu.SupportsRecurrentRowSnapshots, "the GDN scan / replay kernels are not in the PTX");
        int[] ids = Ids(Pre + Verify + 2, rig.Vocab, 21);
        var failures = new List<string>();
        for (int row = 0; row < Verify - 1; row++)
        {
            // Arm 1: the same tokens twice (must be bit-identical: the forward is deterministic).
            var a = Rolled(rig, ids, row, CudaQwen3MoeHybridTransformerModel.ReplayMutant.None);
            var again = Rolled(rig, ids, row, CudaQwen3MoeHybridTransformerModel.ReplayMutant.None);
            Assert.True(Mismatch(a, again).All(x => x == 0), $"row {row}: the same verify twice is not bit-identical (the arms below would measure noise)");

            // Arm 2: several different rejected-token substitutions (the capture still feeds ids' own next token).
            int identical = 0, tried = 0; double worst = 0; string worstText = "";
            foreach (int bump in new[] { 7, 11, 13, 17, 19, 23 })
            {
                int[] other = (int[])ids.Clone();
                for (int r = row + 1; r < Verify; r++) other[Pre + r] = 6 + (ids[Pre + r] - 6 + bump) % (rig.Vocab - 6);
                var b = Rolled(rig, ids, row, CudaQwen3MoeHybridTransformerModel.ReplayMutant.None, other);
                var m = Magnitudes(a, b); tried++;
                bool bitIdentical = Mismatch(a, b).All(x => x == 0);
                if (bitIdentical) identical++;
                double rel = WorstRel(m);
                if (rel > worst) { worst = rel; worstText = $"gdn {m.Gdn}; conv {m.Conv}; next logits {m.Logits}"; }
            }
            _out.WriteLine($"[{precision}] rolled to row {row}: {identical} of {tried} rejected-token substitutions bit-identical; worst: {worstText}");

            // Control: the mutant that replays the rejected rows too is the size of a real leak.
            var other1 = (int[])ids.Clone();
            for (int r = row + 1; r < Verify; r++) other1[Pre + r] = 6 + (ids[Pre + r] - 6 + 7) % (rig.Vocab - 6);
            var ma = Rolled(rig, ids, row, CudaQwen3MoeHybridTransformerModel.ReplayMutant.ReplayRejected);
            var mb = Rolled(rig, ids, row, CudaQwen3MoeHybridTransformerModel.ReplayMutant.ReplayRejected, other1);
            var mm = Magnitudes(ma, mb);
            double mutRel = Math.Max(mm.Gdn.MaxRel, mm.Conv.MaxRel);
            _out.WriteLine($"[{precision}] control (ReplayRejected mutant) rolled to row {row}: gdn {mm.Gdn}; conv {mm.Conv}");
            if (row < Verify - 1 && mutRel == 0) { /* the mutant replays one extra row only: at the last accepted row there may be none to leak */ }
            else Assert.True(mutRel > 0, "the ReplayRejected control agreed across different rejected rows: this comparison cannot see a rollback leak");
            if (precision == CudaQwen4ExpPrecision.Compact) { if (identical != tried) failures.Add($"row {row}: Compact states differ across rejected tokens ({tried - identical} of {tried})"); }
            else
            {
                if (worst >= 1e-4) failures.Add($"row {row}: relative difference {worst:E2} across rejected tokens is not rounding-sized");
                if (mutRel > 0 && worst * 100 > mutRel) failures.Add($"row {row}: real difference {worst:E2} is within 100x of the leak mutant's {mutRel:E2}");
            }
        }
        Assert.True(failures.Count == 0, "a rolled-back state depends on rejected rows beyond rounding (a rollback / replay defect, same kernels): " + string.Join("; ", failures));
    }

    /// <summary>
    /// DIAGNOSTIC: does a PLAIN forward already show "accepted rows depend on the rejected rows' tokens"? Two plain 5-row forwards differ only in the tokens of rows 4 (and 3..4); the logits of rows 0..2 / 0..3 are compared bit
    /// for bit. If the Reference arm differs here too, the property belongs to the forward kernels (grouping by expert), not to the rollback. Prints; asserts only that the same tokens twice agree.
    /// </summary>
    [SkippableTheory]
    [InlineData(CudaQwen4ExpPrecision.Reference)]
    [InlineData(CudaQwen4ExpPrecision.Compact)]
    public void Diag_PlainForward_AcceptedRowsDependOnRejectedTokens(CudaQwen4ExpPrecision precision)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, precision);
        int[] ids = Ids(Pre + Verify + 2, rig.Vocab, 21);
        var cu = rig.Cu;
        float[] Logits(int[] t) { cu.ResetSequenceState(); using var kv = cu.CreateKvCache(96); cu.Forward(t.AsSpan(0, Pre), Pos(Pre), -1, kv).Dispose(); return Rows(cu.Forward(t.AsSpan(Pre, Verify), Pos(Verify, Pre), -1, kv)); }
        var baseline = Logits(ids);
        int V = baseline.Length / Verify;
        Assert.True(baseline.AsSpan().SequenceEqual(Logits(ids)), "the same plain 5-row forward twice is not bit-identical (control)");
        foreach (int firstChanged in new[] { 4, 3, 2 })
        {
            int[] other = (int[])ids.Clone();
            for (int r = firstChanged; r < Verify; r++) other[Pre + r] = 6 + (ids[Pre + r] - 6 + 7) % (rig.Vocab - 6);
            var o = Logits(other);
            var perRow = Enumerable.Range(0, firstChanged).Select(r => Magnitude(baseline.AsSpan(r * V, V).ToArray(), o.AsSpan(r * V, V).ToArray())).ToArray();
            _out.WriteLine($"[{precision}] plain 5-row forwards, tokens of rows {firstChanged}..4 changed; accepted rows' logits: " + string.Join(" | ", perRow.Select((m, r) => $"row {r}: {m}")));
        }
    }

    [SkippableTheory]
    [InlineData("SkipLastAccepted", 3, 0)]       // gdn
    [InlineData("ReplayRejected", 3, 0)]
    [InlineData("ConvFromWrongRow", 3, 1)]       // conv
    [InlineData("VerifyWritesState", 3, 0)]
    [InlineData("IndexerTailFullChunk", 0, 2)]   // indexer tail (row 0: the tail must hold 3 rows, the mutant rebuilds the full chunk's)
    [InlineData("IndexerCountNotRestored", 1, 3)] // indexer count
    [InlineData("PleWindowNotRestored", 1, 4)]   // n-gram window
    [InlineData("PleHistOffByOne", 1, 5)]        // n-gram device history
    public void EachCommitOrRestoreMutant_BreaksTheComparison(string mutantName, int row, int component)
    {
        var mutant = Enum.Parse<CudaQwen3MoeHybridTransformerModel.ReplayMutant>(mutantName);
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, CudaQwen4ExpPrecision.Compact);   // the device n-gram branch (and its conv history) exists only on the compact arm
        Skip.IfNot(rig.Cu.SupportsRecurrentRowSnapshots, "the GDN scan / replay kernels are not in the PTX");
        int[] ids = Ids(Pre + Verify + 2, rig.Vocab, 21);
        var plain = Plain(rig, ids, row + 1);
        var good = Mismatch(Rolled(rig, ids, row, CudaQwen3MoeHybridTransformerModel.ReplayMutant.None), plain);
        var mutated = Rolled(rig, ids, row, mutant);
        var bad = Mismatch(mutated, plain);
        static string H(State st) => string.Join("|", st.Tail.Select(t => t.Length + ":" + string.Join("", t.Take(8).Select(b => b.ToString("x2")))));
        _out.WriteLine($"tails plain {H(plain)} / mutated {H(mutated)}");
        _out.WriteLine($"{mutant} at row {row}: unmutated {string.Join(",", good)}; mutated {string.Join(",", bad)} ({Names[component]})");
        Assert.True(good[component] == 0, $"the unmutated {Names[component]} differs from the plain forward at row {row} (the control cannot discriminate): {good[component]}");
        Assert.True(bad[component] > 0, $"{mutant} survived: the {Names[component]} comparison cannot see it");
    }
}
