using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Tokenizers;
using DotLLM.Engine;
using DotLLM.Engine.Samplers;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// The Vulkan qwen4exp MTP draft head, per-row recurrent snapshots and verify path (issue #820, stage 2) against the CPU oracle
/// (<c>Qwen4ExpTransformerModel</c> with the same head file). Fixtures are 512-expert / top-10 random checkpoints (the released router class)
/// with a standalone head file shaped like the released <c>mtp-*.gguf</c>.
/// </summary>
/// <remarks>
/// There is no external reference for the head's draft quality (HF ignores <c>mtp.*</c>): these tests pin STRUCTURE and CPU-oracle agreement,
/// and prove by counters that each fast path ran. Speculative decode always emits the verify rows' argmax, so a draft can never change the text.
/// </remarks>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpMtpTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-vkmtp-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _disposables = [];

    public VulkanQwen4ExpMtpTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        foreach (var d in _disposables) d.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static readonly Q4eGeometry Geo = Qwen4ExpRandomGguf.Experts512;

    /// <summary>Trunk + head, loaded on both backends. <paramref name="quant"/> picks the weights' quantisation (the head's Q8_0 projections are the release's).</summary>
    private Q4eRig Rig(string spvDir, Q4eQuant quant, uint headSeed = 0xBEEF01u, Q4eGeometry? geo = null)
    {
        geo ??= Geo;
        var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(geo, quant), spvDir);
        _disposables.Add(rig);
        string head = Path.Combine(_dir, $"mtp-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(geo, quant, headSeed));
        rig.Cpu.AttachMtpHead(head);
        rig.Vk.AttachMtpHead(head);
        return rig;
    }

    private static int Argmax(ReadOnlySpan<float> row) { int b = 0; for (int i = 1; i < row.Length; i++) if (row[i] > row[b]) b = i; return b; }

    private static int[] Prompt(int n, int seed, int vocab) { var r = new Random(seed); return Enumerable.Range(0, n).Select(_ => r.Next(6, vocab)).ToArray(); }

    private static int[] Pos(int n, int start = 0) => Enumerable.Range(start, n).ToArray();

    private static unsafe float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    private static float RelL2(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)a[i] * a[i]; }
        return (float)Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    private static readonly Q4eQuant[] Quants = [Q4eQuant.F32, Q4eQuant.Q8Q51];

    public static IEnumerable<object[]> QuantIndex() { yield return [0]; yield return [1]; }

    [SkippableTheory]
    [MemberData(nameof(QuantIndex))]
    public void AttachAndAbsorb_Prefill_MatchesTheOracleCapturedState(int q)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Quants[q]);
        Assert.True(rig.Vk.SupportsMtp && rig.Vk.HasMtpHead && rig.Vk.SupportsMtpArgMax);
        Assert.Equal(long.MaxValue, rig.Vk.MtpGatePriorBytes);
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(19, 1, V);

        rig.Cpu.ResetSequenceState();
        using var kvC = new DotLLM.Engine.KvCache.SimpleKvCache(DotLLM.Core.Attention.KvGeometry.FromConfig(rig.Config), 96);
        using var stC = (Qwen4ExpMtpState)rig.Cpu.CreateMtpState(96)!;
        var cpuLogits = Rows(rig.Cpu.Forward(ids, Pos(ids.Length), -1, kvC, null, stC));

        rig.Vk.ResetSequenceState();
        using var kvV = rig.Vk.CreateKvCache(96);
        using var stV = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(96)!;
        long absorbedBefore = rig.Vk.AbsorbedCells;
        var vkRows = Rows(rig.Vk.Forward(ids, Pos(ids.Length), -1, kvV, null, stV));   // 19 rows -> all rows (verify-sized batch)

        Assert.Equal(ids.Length, stV.CurrentLength);
        Assert.Equal(ids.Length - 1, stV.CellCount);   // token 0 owns no cell
        Assert.Equal(ids.Length, stV.CapturedRowCount);
        Assert.Equal(ids.Length - 1, rig.Vk.AbsorbedCells - absorbedBefore);   // path counter: every cell went through the absorb path
        // the trunk logits agree with the oracle (the MTP side effects must not move them)
        Assert.Equal(cpuLogits.Length, vkRows.Length);
        float rel = RelL2(cpuLogits.AsSpan((ids.Length - 1) * V, V), vkRows.AsSpan((ids.Length - 1) * V, V));
        _out.WriteLine($"quant {q}: last-row relL2 vs oracle {rel:E3}");
        Assert.True(rel < 0.08f);
        // the captured trunk residual equals the oracle's (it is what the head pairs with)
        var cap = stC.CapturedHiddenRows.Slice((ids.Length - 1) * stC.HiddenSize, stC.HiddenSize).ToArray();
        var capV = stV.DownloadCapturedRow(ids.Length - 1);
        float relCap = RelL2(cap, capV);
        _out.WriteLine($"quant {q}: captured residual relL2 {relCap:E3}");
        Assert.True(relCap < 0.08f);
    }

    [SkippableTheory]
    [MemberData(nameof(QuantIndex))]
    public void DraftChain_MatchesTheCpuOracle(int q)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Quants[q]);
        int V = rig.Config.VocabSize;
        int agree = 0, total = 0;
        double worstRel = 0;
        foreach (int seed in new[] { 3, 4, 5, 6 })
        {
            int[] ids = Prompt(14, seed, V);
            rig.Cpu.ResetSequenceState();
            using var kvC = new DotLLM.Engine.KvCache.SimpleKvCache(DotLLM.Core.Attention.KvGeometry.FromConfig(rig.Config), 96);
            using var stC = (Qwen4ExpMtpState)rig.Cpu.CreateMtpState(96)!;
            rig.Cpu.Forward(ids, Pos(ids.Length), -1, kvC, null, stC).Dispose();

            rig.Vk.ResetSequenceState();
            using var kvV = rig.Vk.CreateKvCache(96);
            using var stV = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(96)!;
            rig.Vk.Forward(ids, Pos(ids.Length), -1, kvV, null, stV).Dispose();

            long stepsBefore = rig.Vk.DraftSteps;
            int token = 9;   // an arbitrary "last committed token" at position 14
            for (int i = 0; i < 4; i++)
            {
                float[] c = Rows(rig.Cpu.ForwardMtp(stC, token, ids.Length + i));
                float[] v = Rows(rig.Vk.ForwardMtp(stV, token, ids.Length + i));
                worstRel = Math.Max(worstRel, RelL2(c, v));
                total++;
                if (Argmax(c) == Argmax(v)) agree++;
                token = Argmax(c);   // teacher-force the oracle's chain so one flipped token does not cascade
            }
            Assert.Equal(4, rig.Vk.DraftSteps - stepsBefore);   // path counter
        }
        _out.WriteLine($"quant {q}: draft argmax agreement {agree}/{total}, worst logits relL2 {worstRel:E3}");
        Assert.True(worstRel < 0.15, $"draft logits off the oracle: {worstRel:E3}");
        Assert.True(agree >= total - 1, $"draft argmax agreement {agree}/{total}");
    }

    [SkippableFact]
    public void DraftStep_WritesTheSameCellAsAbsorbingThatToken_AndDependsOnTheSeed()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.F32);
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(9, 7, V);
        int kvStride = Geo.KvHeads * Geo.HeadDim;

        float[] Cell(VulkanQwen4ExpMtpState s, int cell)
        {
            var all = new float[(cell + 1) * kvStride];
            rig.Device.Download(s.Kv.GetKeysBuffer(0), all);
            return all.AsSpan(cell * kvStride, kvStride).ToArray();
        }

        rig.Vk.ResetSequenceState();
        using var kvA = rig.Vk.CreateKvCache(64);
        using var full = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(64)!;
        rig.Vk.Forward(ids, Pos(9), -1, kvA, null, full).Dispose();      // cells for tokens 1..8

        rig.Vk.ResetSequenceState();
        using var kvB = rig.Vk.CreateKvCache(64);
        using var part = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(64)!;
        rig.Vk.Forward(ids[..8], Pos(8), -1, kvB, null, part).Dispose(); // cells for tokens 1..7, carry = R_7
        Assert.Equal(7, part.CellCount);
        rig.Vk.ForwardMtp(part, ids[8], 8).Dispose();                     // pairs (R_7, token_8): writes cell 7
        Assert.Equal(8, part.CellCount);

        float[] a = Cell(full, 7), b = Cell(part, 7);
        float rel = RelL2(a, b);
        _out.WriteLine($"draft-step cell vs absorbed cell relL2 {rel:E3}");
        Assert.True(rel < 1e-3f, "a draft step must write the cell the absorb path writes for the same pair");

        // sensitivity control: a different captured row as the seed must change the draft (else the pairing check above is blind)
        rig.Vk.ResetSequenceState();
        using var kvC = rig.Vk.CreateKvCache(64);
        using var st = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(64)!;
        rig.Vk.Forward(ids, Pos(9), -1, kvC, null, st).Dispose();
        st.SeedFromCapturedRow(8);
        float[] atLast = Rows(rig.Vk.ForwardMtp(st, 5, 9));
        st.Rollback(9);
        st.SeedFromCapturedRow(7);
        float[] atPrev = Rows(rig.Vk.ForwardMtp(st, 5, 9));
        Assert.True(RelL2(atLast, atPrev) > 1e-3f, "the draft must depend on which trunk residual it is seeded with");
    }

    /// <summary>
    /// #2011: a prefill longer than the planned rows, with an MTP state attached, used to skip the model's own chunking (Edge0's latent scratch then threw).
    /// The planned rows are forced down to 16 so 70 tokens straddle several chunks; the single call must match the same chunks fed by hand
    /// (bit-for-bit: identical command streams), keep the MTP cells / captured rows consistent, and leave a draft step equal to the hand-chunked one.
    /// </summary>
    [SkippableFact]
    public void PrefillLongerThanPlannedRows_WithMtpState_IsChunked_AndMatchesHandChunking()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const string Env = "DOTLLM_VK_PLANNED_ROWS";
        string? old = Environment.GetEnvironmentVariable(Env);
        Environment.SetEnvironmentVariable(Env, "16");
        try
        {
            var rig = Rig(spvDir, Q4eQuant.F32);
            Assert.Equal(16, rig.Vk.MaxRowsPerForward);
            int V = rig.Config.VocabSize, T = 70;
            int[] ids = Prompt(T, 21, V);

            // arm A: one call
            rig.Vk.ResetSequenceState();
            using var kvA = rig.Vk.CreateKvCache(96);
            using var stA = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(96)!;
            long absBefore = rig.Vk.AbsorbedCells;
            float[] lastA = Rows(rig.Vk.Forward(ids, Pos(T), -1, kvA, null, stA, true));
            Assert.Equal(T - 1, rig.Vk.AbsorbedCells - absBefore);   // path counter: every cell was absorbed, once
            Assert.Equal(T, stA.CurrentLength);
            Assert.Equal(T - 1, stA.CellCount);
            float[] draftA = Rows(rig.Vk.ForwardMtp(stA, Argmax(lastA), T));

            // arm B: the same 16-row chunks by hand
            rig.Vk.ResetSequenceState();
            using var kvB = rig.Vk.CreateKvCache(96);
            using var stB = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(96)!;
            float[] lastB = [];
            for (int c = 0; c < T; c += 16)
            {
                int m = Math.Min(16, T - c);
                lastB = Rows(rig.Vk.Forward(ids.AsSpan(c, m), Pos(m, c), -1, kvB, null, stB, true));
            }
            Assert.Equal(lastB, lastA);
            Assert.Equal(T - 1, stB.CellCount);
            float[] draftB = Rows(rig.Vk.ForwardMtp(stB, Argmax(lastB), T));
            Assert.Equal(stB.CellCount, stA.CellCount);
            Assert.Equal(draftB, draftA);

            // sensitivity: a prompt whose first chunk differs must draft differently (the equality above is not blind to the early chunks)
            int[] other = (int[])ids.Clone();
            for (int i = 0; i < 16; i++) other[i] = (other[i] + 7 - 6) % (V - 6) + 6;
            rig.Vk.ResetSequenceState();
            using var kvC = rig.Vk.CreateKvCache(96);
            using var stC = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(96)!;
            using (rig.Vk.Forward(other, Pos(T), -1, kvC, null, stC, true)) { }
            float[] draftC = Rows(rig.Vk.ForwardMtp(stC, Argmax(lastA), T));
            Assert.True(RelL2(draftA, draftC) > 1e-4f, "the draft must depend on the early chunks");
        }
        finally { Environment.SetEnvironmentVariable(Env, old); }
    }

    /// <summary>
    /// #2011 review: the chunked MTP absorption must equal ONE-SHOT absorption (not only hand chunking). Two rigs over the same weights: planned rows 16
    /// (70 tokens -> 5 chunks, the head's carry/seed handed across each boundary) vs planned rows 128 (one forward, one absorb). Same cell count, and the
    /// trunk logits agree to the chunked-prefill class (the GEMM row counts differ, so not bit-for-bit: ~4e-5 on this F32 rig) and the first draft adds no error of its own
    /// on top of that (bounded by 2x the trunk drift; a wrong boundary carry measures far above it).
    /// </summary>
    [SkippableFact]
    public void PrefillLongerThanPlannedRows_WithMtpState_MatchesOneShotAbsorption()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const string Env = "DOTLLM_VK_PLANNED_ROWS";
        string? old = Environment.GetEnvironmentVariable(Env);
        int T = 70;
        (float[] Last, float[] Draft, int Cells) Arm(string rows)
        {
            Environment.SetEnvironmentVariable(Env, rows);
            var rig = Rig(spvDir, Q4eQuant.F32);
            Assert.Equal(int.Parse(rows), rig.Vk.MaxRowsPerForward);
            int[] ids = Prompt(T, 21, rig.Config.VocabSize);
            rig.Vk.ResetSequenceState();
            using var kv = rig.Vk.CreateKvCache(96);
            using var st = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(96)!;
            float[] last = Rows(rig.Vk.Forward(ids, Pos(T), -1, kv, null, st, true));
            int cells = st.CellCount;   // before the draft step adds its own cell
            Assert.Equal(T, st.CapturedRowCount);   // captured rows are indexed over the whole call, not the last chunk
            float[] draft = Rows(rig.Vk.ForwardMtp(st, Argmax(last), T));
            return (last, draft, cells);
        }
        try
        {
            var chunked = Arm("16");
            var oneShot = Arm("128");
            Assert.Equal(T - 1, oneShot.Cells);
            Assert.Equal(oneShot.Cells, chunked.Cells);
            float rl = RelL2(oneShot.Last, chunked.Last), rd = RelL2(oneShot.Draft, chunked.Draft);
            _out.WriteLine($"one-shot vs chunked: last-logits relL2 {rl:E2}, first-draft relL2 {rd:E2}");
            Assert.True(rl < 1e-4f, $"trunk logits: relL2 {rl:E2}");
            Assert.True(rd <= Math.Max(1e-5f, 2 * rl), $"first draft: relL2 {rd:E2} (the head's chunked absorption must equal one-shot)");
        }
        finally { Environment.SetEnvironmentVariable(Env, old); }
    }

    [SkippableFact]
    public void Rollback_DiscardsSpeculativeCells_AndRedoingThemIsDeterministic()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.F32);
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(8, 5, V);
        rig.Vk.ResetSequenceState();
        using var kv = rig.Vk.CreateKvCache(64);
        using var st = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(64)!;
        rig.Vk.Forward(ids, Pos(8), -1, kv, null, st).Dispose();
        st.SeedFromCapturedRow(7);
        float[] first = Rows(rig.Vk.ForwardMtp(st, 6, 8));
        rig.Vk.ForwardMtp(st, 7, 9).Dispose();
        rig.Vk.ForwardMtp(st, 8, 10).Dispose();
        Assert.Equal(11, st.CurrentLength);
        st.Rollback(8);
        Assert.Equal(8, st.CurrentLength);
        Assert.Equal(7, st.CellCount);
        st.SeedFromCapturedRow(7);
        float[] again = Rows(rig.Vk.ForwardMtp(st, 6, 8));
        Assert.Equal(first, again);
        Assert.Throws<InvalidOperationException>(() => rig.Vk.ForwardMtp(st, 6, 12));   // a gap: the head holds no cell 11
    }

    [SkippableFact]
    public void RowSnapshots_RestoreToRow_EqualsAShorterForward()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.Q8Q51);
        Skip.IfNot(rig.Vk.SupportsRecurrentRowSnapshots, "snapshot scan kernel not built");
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(24, 11, V);
        const int Pre = 12;

        // arm A: prefill 12, a 5-row snapshot forward, restore to row r, then the next token
        // arm B: prefill 12, a plain forward of r + 1 rows, then the same next token
        foreach (int r in new[] { 0, 1, 2, 3 })
        {
            rig.Vk.ResetSequenceState();
            using var kvA = rig.Vk.CreateKvCache(64);
            using var stA = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(64)!;
            rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kvA, null, stA).Dispose();
            long restoresBefore = rig.Vk.SnapshotRestores, snapsBefore = rig.Vk.SnapshotForwards;
            rig.Vk.ForwardWithRecurrentSnapshots(ids.AsSpan(Pre, 5), Pos(5, Pre), -1, kvA, stA).Dispose();
            Assert.Equal(1, rig.Vk.SnapshotForwards - snapsBefore);
            rig.Vk.RestoreRecurrentStateToRow(r);
            Assert.Equal(1, rig.Vk.SnapshotRestores - restoresBefore);
            kvA.Rollback(Pre + r + 1);
            stA.Rollback(Pre + r + 1);
            float[] a = Rows(rig.Vk.Forward(ids.AsSpan(Pre + 5, 1), Pos(1, Pre + r + 1), -1, kvA, null, stA, false));

            rig.Vk.ResetSequenceState();
            using var kvB = rig.Vk.CreateKvCache(64);
            using var stB = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(64)!;
            rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kvB, null, stB).Dispose();
            rig.Vk.Forward(ids.AsSpan(Pre, r + 1), Pos(r + 1, Pre), -1, kvB, null, stB).Dispose();
            float[] b = Rows(rig.Vk.Forward(ids.AsSpan(Pre + 5, 1), Pos(1, Pre + r + 1), -1, kvB, null, stB, false));

            float rel = RelL2(b, a);
            _out.WriteLine($"restore to row {r}: next-token logits relL2 vs the shorter forward {rel:E3}, top-1 {(Argmax(a) == Argmax(b) ? "same" : "DIFF")}");
            Assert.True(rel < 0.05f, $"restoring to row {r} left a state that is not the shorter forward's: relL2 {rel:E3}");
        }

        // control: skipping the restore leaves the state after ALL rows, which must be visibly different for r < 4
        rig.Vk.ResetSequenceState();
        using var kvC = rig.Vk.CreateKvCache(64);
        using var stC = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(64)!;
        rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kvC, null, stC).Dispose();
        rig.Vk.ForwardWithRecurrentSnapshots(ids.AsSpan(Pre, 5), Pos(5, Pre), -1, kvC, stC).Dispose();
        Assert.Throws<InvalidOperationException>(() => rig.Vk.RestoreRecurrentStateToRow(9));
        rig.Vk.Forward(ids.AsSpan(Pre + 5, 1), Pos(1, Pre + 5), -1, kvC, null, stC, false).Dispose();
        Assert.Throws<InvalidOperationException>(() => rig.Vk.RestoreRecurrentStateToRow(1));   // a later forward invalidated the snapshots
    }

    /// <summary>
    /// #2239 V3b: a rollback to verify row r is now LAZY (the snapshot-to-live copies are recorded at the head of the next forward instead of their own
    /// submission). Mid-sequence rollback; per r: the lazy arm must equal the immediate (old) arm bit for bit, must not depend on WHICH tokens the
    /// rejected rows carried (two different rejected suffixes give bit-identical continuations: an un-restored state carries them), and must match an
    /// un-speculated reference that never ran the rejected rows. Mutants recorded in the PR (pending copy dropped; copy from row r+1) fail here.
    /// </summary>
    [SkippableFact]
    public void LazyRestore_RollbackMidSequence_EqualsImmediateRestore_AndTheUnspeculatedReference()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.Q8Q51);
        Skip.IfNot(rig.Vk.SupportsRecurrentRowSnapshots, "snapshot scan kernel not built");
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(30, 23, V);
        const int Pre = 12;
        bool old = VulkanQwen4ExpTransformerModel.LazyRestore;
        try
        {
            // the sequence continues for 3 tokens after the rollback, so a wrong state shows in later rows too
            float[] Arm(int r, bool? lazy, int junkSeed = 99)
            {
                rig.Vk.ResetSequenceState();
                using var kv = rig.Vk.CreateKvCache(64);
                using var st = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(64)!;
                rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kv, null, st).Dispose();
                if (lazy is { } lz)
                {
                    VulkanQwen4ExpTransformerModel.LazyRestore = lz;
                    // a speculative verify of 5 rows whose rows r+1.. are rejected (junk tokens the reference never sees)
                    int[] verify = [ids[Pre], .. ids.AsSpan(Pre + 1, r), .. Prompt(4 - r, junkSeed + r, V)];
                    rig.Vk.ForwardWithRecurrentSnapshots(verify, Pos(5, Pre), -1, kv, st).Dispose();
                    long deferred0 = rig.Vk.DeferredRestores;
                    rig.Vk.RestoreRecurrentStateToRow(r);
                    kv.Rollback(Pre + r + 1);
                    st.Rollback(Pre + r + 1);
                    if (lz) Assert.Equal(deferred0, rig.Vk.DeferredRestores);   // marked, not yet applied
                    float[] next = Rows(rig.Vk.Forward(ids.AsSpan(Pre + r + 1, 3), Pos(3, Pre + r + 1), -1, kv, null, st));
                    if (lz) Assert.Equal(deferred0 + 1, rig.Vk.DeferredRestores);   // recorded into that forward
                    return next;
                }
                // reference: the accepted rows only, no speculation, then the same continuation
                rig.Vk.Forward(ids.AsSpan(Pre, r + 1), Pos(r + 1, Pre), -1, kv, null, st).Dispose();
                return Rows(rig.Vk.Forward(ids.AsSpan(Pre + r + 1, 3), Pos(3, Pre + r + 1), -1, kv, null, st));
            }

            foreach (int r in new[] { 0, 1, 2, 3 })
            {
                float[] lazyRows = Arm(r, true), immRows = Arm(r, false), refRows = Arm(r, null), otherJunk = Arm(r, true, junkSeed: 555);
                Assert.True(lazyRows.AsSpan().SequenceEqual(immRows), $"row {r}: the lazy restore is not bit-identical to the immediate one");
                Assert.True(lazyRows.AsSpan().SequenceEqual(otherJunk), $"row {r}: the restored state depends on the rejected rows' tokens");
                float rel = RelL2(refRows, lazyRows);
                _out.WriteLine($"rollback to row {r}: continuation logits relL2 vs the un-speculated reference {rel:E3}");
                Assert.True(rel < 1e-2f, $"rollback to row {r} does not reproduce the un-speculated continuation: relL2 {rel:E3}");
            }
        }
        finally { VulkanQwen4ExpTransformerModel.LazyRestore = old; }
    }

    /// <summary>
    /// #2291 (read-only verify + replay): after a 5-row verify rolled back to row r, the live GDN state AND conv window equal, bit for bit, what a forward of r+1
    /// rows over the same tokens leaves (d_state 128: the decode scan arm). Row 3 is asserted (the 4- and 5-row projection kernels agree bit for bit on this fixture);
    /// rows 1 and 2 are reported only: a 2- or 3-row forward runs other row-count-specialised projection kernels, so their inputs differ. Substitution controls: each
    /// mutant commit (skips the last accepted row; also replays the first rejected row; reads the conv window of the wrong row; the verify scan writes the state) must NOT match at row 3.
    /// </summary>
    [SkippableFact]
    public void RestoredGdnState_IsBitIdenticalToTheShorterForward_UnderReadOnlyVerifyAndReplay()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.Q8Q51, geo: Geo with { DState = 128 });
        Skip.IfNot(rig.Vk.SupportsRecurrentRowSnapshots, "the GDN scan arm cannot run read-only");
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(24, 13, V);
        const int Pre = 12;
        int layers = rig.Config.HybridLayout!.LayerKind.Count(k => k == HybridLayerKind.GatedDeltaNet);
        float[][] Gdn() => Enumerable.Range(0, layers).Select(l => rig.Vk.DownloadGdnStateForTests(l)).ToArray();
        float[][] Conv() => Enumerable.Range(0, layers).Select(l => rig.Vk.DownloadConvStateForTests(l)).ToArray();
        int Mismatching(float[][] a, float[][] b) => Enumerable.Range(0, layers).Count(l => !a[l].AsSpan().SequenceEqual(b[l]));
        var old = rig.Vk.MutantCommit;
        try
        {
            foreach (var mutant in new[] { VulkanQwen4ExpTransformerModel.CommitMutant.None, VulkanQwen4ExpTransformerModel.CommitMutant.SkipLastAccepted,
                                           VulkanQwen4ExpTransformerModel.CommitMutant.ReplayRejected, VulkanQwen4ExpTransformerModel.CommitMutant.ConvFromWrongRow,
                                           VulkanQwen4ExpTransformerModel.CommitMutant.VerifyWritesState })
            {
                rig.Vk.MutantCommit = mutant;
                int badGdn3 = 0, badConv3 = 0;
                foreach (int r in new[] { 1, 2, 3 })
                {
                    rig.Vk.ResetSequenceState();
                    using (var kv = rig.Vk.CreateKvCache(64))
                    {
                        rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kv).Dispose();
                        rig.Vk.ForwardWithRecurrentSnapshots(ids.AsSpan(Pre, 5), Pos(5, Pre), -1, kv, null).Dispose();
                        rig.Vk.RestoreRecurrentStateToRow(r);
                    }
                    var restoredGdn = Gdn(); var restoredConv = Conv();
                    rig.Vk.MutantCommit = VulkanQwen4ExpTransformerModel.CommitMutant.None;   // the reference arm never commits
                    rig.Vk.ResetSequenceState();
                    using (var kv = rig.Vk.CreateKvCache(64))
                    {
                        rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kv).Dispose();
                        rig.Vk.Forward(ids.AsSpan(Pre, r + 1), Pos(r + 1, Pre), -1, kv).Dispose();
                    }
                    int bg = Mismatching(restoredGdn, Gdn()), bc = Mismatching(restoredConv, Conv());
                    rig.Vk.MutantCommit = mutant;
                    _out.WriteLine($"{mutant} row {r}: {bg}/{layers} GDN states and {bc}/{layers} conv windows differ from the shorter forward");
                    if (r == 3) { badGdn3 = bg; badConv3 = bc; }
                }
                if (mutant == VulkanQwen4ExpTransformerModel.CommitMutant.None)
                    Assert.True(badGdn3 == 0 && badConv3 == 0, $"the replayed state (row 3) differs from the 4-row forward: {badGdn3} GDN, {badConv3} conv layers");
                else if (mutant == VulkanQwen4ExpTransformerModel.CommitMutant.ConvFromWrongRow)
                    Assert.True(badConv3 > 0, $"{mutant} survived: the conv window comparison cannot see a wrong source row");
                else
                    Assert.True(badGdn3 > 0, $"{mutant} survived: the GDN state comparison cannot see it");
            }
        }
        finally { rig.Vk.MutantCommit = old; }
    }

    /// <summary>
    /// #2239 V3b: the MTP absorb of a short forward is recorded into the forward's own last submission. It must leave the head's K/V cells, captured rows
    /// and the next draft step bit-identical to the separate submission, over a prefill, a verify window and a rollback.
    /// </summary>
    [SkippableFact]
    public void FoldedAbsorb_IsBitIdenticalToTheSeparateSubmission()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.Q8Q51);
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(24, 31, V);
        int kvStride = Geo.KvHeads * Geo.HeadDim;
        bool old = VulkanQwen4ExpTransformerModel.FoldAbsorb;
        try
        {
            (float[] Draft, float[] Keys, float[] Values, long Folded) Arm(bool fold)
            {
                VulkanQwen4ExpTransformerModel.FoldAbsorb = fold;
                long folded0 = rig.Vk.FoldedAbsorbs;
                rig.Vk.ResetSequenceState();
                using var kv = rig.Vk.CreateKvCache(64);
                using var st = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(64)!;
                rig.Vk.Forward(ids.AsSpan(0, 10), Pos(10), -1, kv, null, st).Dispose();                  // prefill (absorb skips token 0)
                rig.Vk.ForwardWithRecurrentSnapshots(ids.AsSpan(10, 4), Pos(4, 10), -1, kv, st).Dispose();   // a 4-row verify window
                rig.Vk.RestoreRecurrentStateToRow(1);
                kv.Rollback(12); st.Rollback(12);                                                        // two rows rejected
                st.SeedFromCapturedRow(1);
                rig.Vk.Forward(ids.AsSpan(12, 3), Pos(3, 12), -1, kv, null, st).Dispose();               // the next window over the rolled-back cells
                float[] draft = Rows(rig.Vk.ForwardMtp(st, ids[15], 15));
                int cells = st.CellCount;
                var k = new float[cells * kvStride]; var v = new float[cells * kvStride];
                rig.Device.Download(st.Kv.GetKeysBuffer(0), k);
                rig.Device.Download(st.Kv.GetValuesBuffer(0), v);
                return (draft, k, v, rig.Vk.FoldedAbsorbs - folded0);
            }
            var sep = Arm(false);
            var fol = Arm(true);
            Assert.Equal(0, sep.Folded);
            Assert.True(fol.Folded >= 3, $"the folded path ran {fol.Folded} times (expected one per forward)");
            Assert.True(sep.Keys.AsSpan().SequenceEqual(fol.Keys), "head K cells differ between the folded and the separate absorb");
            Assert.True(sep.Values.AsSpan().SequenceEqual(fol.Values), "head V cells differ between the folded and the separate absorb");
            Assert.True(sep.Draft.AsSpan().SequenceEqual(fol.Draft), "the next draft step differs between the folded and the separate absorb");
        }
        finally { VulkanQwen4ExpTransformerModel.FoldAbsorb = old; }
    }

    /// <summary>
    /// #2239 V3b: device argmax for greedy verify rows (decoder <c>UseDeviceGreedyVerify</c>) and for draft steps (<c>DeviceArgMax</c>) must emit exactly the
    /// tokens of the host-argmax round, round for round (same drafts, same accepted counts), and the counters prove the device paths ran.
    /// </summary>
    [SkippableFact]
    public void DeviceArgMax_VerifyAndDraft_EmitTheHostArgmaxRounds()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.Q8Q51);
        Skip.IfNot(rig.Vk.SupportsRecurrentRowSnapshots, "snapshot scan kernel not built");
        int V = rig.Config.VocabSize;
        int[] prompt = Prompt(11, 41, V);
        bool old = VulkanQwen4ExpTransformerModel.DeviceArgMax;
        try
        {
            (List<int> Tokens, List<int> PerRound, int DeviceRounds) Run(bool device)
            {
                VulkanQwen4ExpTransformerModel.DeviceArgMax = device;
                using var kv = rig.Vk.CreateKvCache(96);
                rig.Vk.ResetSequenceState();
                using var st = rig.Vk.CreateMtpState(kv.MaxLength)!;
                var dec = new MtpSpeculativeDecoder(greedy: true) { UseDeviceGreedyVerify = device };
                var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
                var gen = new List<int>();
                float[] first = Rows(rig.Vk.Forward(prompt, Pos(prompt.Length), -1, kv, null, st, true));
                gen.Add(Argmax(first.AsSpan(first.Length - V, V)));
                var buf = new int[4]; var perRound = new List<int>();
                // two zero-draft rounds first (the #906 calibration shape: a 1-row verify), then K = 3 rounds
                for (int z = 0; z < 2; z++)
                {
                    var r0 = dec.DraftAndVerify(rig.Vk, kv, st, pipeline, gen, null, prompt.Length + gen.Count - 1, V, 0, buf, allowZeroDraft: true);
                    Assert.Equal(1, r0.AcceptedCount);
                    perRound.Add(1); gen.Add(buf[0]);
                }
                while (gen.Count < 28)
                {
                    var r = dec.DraftAndVerify(rig.Vk, kv, st, pipeline, gen, null, prompt.Length + gen.Count - 1, V, Math.Min(3, 28 - gen.Count), buf);
                    perRound.Add(r.AcceptedCount);
                    for (int i = 0; i < r.AcceptedCount && gen.Count < 28; i++) gen.Add(buf[i]);
                }
                return (gen, perRound, dec.DeviceGreedyRounds);
            }
            long am0 = rig.Vk.DeviceArgMaxDispatches;
            var host = Run(false);
            Assert.Equal(am0, rig.Vk.DeviceArgMaxDispatches);
            Assert.Equal(0, host.DeviceRounds);
            var dev = Run(true);
            Assert.True(dev.DeviceRounds == dev.PerRound.Count, $"device greedy verify ran in {dev.DeviceRounds} of {dev.PerRound.Count} rounds");
            Assert.True(rig.Vk.DeviceArgMaxDispatches - am0 > dev.PerRound.Count, "the draft steps did not use the device argmax");
            Assert.Equal(host.Tokens, dev.Tokens);
            Assert.Equal(host.PerRound, dev.PerRound);
        }
        finally { VulkanQwen4ExpTransformerModel.DeviceArgMax = old; }
    }

    /// <summary>
    /// #2239 M2: <c>ForwardMtpArgMax(..., out topProb)</c> returns the token the full-logits draft step's host argmax picks, and the softmax probability of that
    /// token (double-precision host reference over the same row), along a chained draft (each step feeds the next its own token).
    /// </summary>
    [SkippableFact]
    public void ForwardMtpArgMax_Confidence_MatchesTheHostSoftmaxOfTheFullLogitsStep()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.Q8Q51);
        int V = rig.Config.VocabSize;
        int[] prompt = Prompt(11, 43, V);
        Assert.True(rig.Vk.SupportsMtpDraftConfidence);

        (int Id, double Prob)[] Chain(bool confidence)
        {
            using var kv = rig.Vk.CreateKvCache(96);
            rig.Vk.ResetSequenceState();
            using var st = rig.Vk.CreateMtpState(kv.MaxLength)!;
            float[] first = Rows(rig.Vk.Forward(prompt, Pos(prompt.Length), -1, kv, null, st, true));
            int tok = Argmax(first.AsSpan(first.Length - V, V));
            var steps = new (int, double)[4];
            for (int i = 0; i < steps.Length; i++)
            {
                int pos = prompt.Length + i;
                if (confidence)
                {
                    int id = rig.Vk.ForwardMtpArgMax(st, tok, pos, out float p);
                    steps[i] = (id, p);
                    tok = id;
                }
                else
                {
                    float[] row = Rows(rig.Vk.ForwardMtp(st, tok, pos));
                    int id = Argmax(row.AsSpan(0, V));
                    double sum = 0;
                    for (int j = 0; j < V; j++) sum += Math.Exp(row[j] - row[id]);
                    steps[i] = (id, 1.0 / sum);
                    tok = id;
                }
            }
            return steps;
        }

        var host = Chain(false);
        var dev = Chain(true);
        for (int i = 0; i < host.Length; i++)
        {
            Assert.Equal(host[i].Id, dev[i].Id);
            Assert.True(Math.Abs(dev[i].Prob - host[i].Prob) <= 2e-3 * host[i].Prob + 1e-9, $"step {i}: device {dev[i].Prob:R}, host {host[i].Prob:R}");
        }
    }

    /// <summary>
    /// #2239 V3b: <see cref="VulkanQwen4ExpTransformerModel.ForwardGreedyArgMax"/> must return, for EVERY row of a verify window (1 and 5 rows, with and
    /// without row snapshots), the host argmax of the logits the plain verify forward returns on the same state. A random-head speculation rejects at row 0
    /// almost always, so the round-level test above cannot see rows >= 1; this one compares every row directly.
    /// </summary>
    [SkippableFact]
    public void ForwardGreedyArgMax_EveryRow_EqualsTheHostArgmaxOfThePlainVerify()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.Q8Q51);
        Skip.IfNot(rig.Vk.SupportsDeviceGreedyVerify, "device argmax unavailable");
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(20, 17, V);
        const int Pre = 12;
        foreach (int rows in new[] { 1, 5 })
        foreach (bool snaps in new[] { false, true })
        {
            int[] Host()
            {
                rig.Vk.ResetSequenceState();
                using var kv = rig.Vk.CreateKvCache(64);
                using var st = rig.Vk.CreateMtpState(64)!;
                rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kv, null, st).Dispose();
                float[] l = Rows(snaps ? rig.Vk.ForwardWithRecurrentSnapshots(ids.AsSpan(Pre, rows), Pos(rows, Pre), -1, kv, st)
                                       : rig.Vk.Forward(ids.AsSpan(Pre, rows), Pos(rows, Pre), -1, kv, null, st));
                return Enumerable.Range(0, rows).Select(r => Argmax(l.AsSpan(r * V, V))).ToArray();
            }
            int[] Device()
            {
                rig.Vk.ResetSequenceState();
                using var kv = rig.Vk.CreateKvCache(64);
                using var st = rig.Vk.CreateMtpState(64)!;
                rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kv, null, st).Dispose();
                var got = new int[rows];
                rig.Vk.ForwardGreedyArgMax(ids.AsSpan(Pre, rows), Pos(rows, Pre), -1, kv, st, snaps, got);
                return got;
            }
            int[] h = Host(), d = Device();
            _out.WriteLine($"rows {rows} snapshots {snaps}: host [{string.Join(",", h)}] device [{string.Join(",", d)}]");
            Assert.Equal(h, d);
            if (rows > 1) Assert.True(h.Distinct().Count() > 1, "every row has the same argmax: the comparison cannot see a row mix-up");
        }
    }

    private (List<int> Tokens, List<int> PerRound) Speculate(IModel model, IKvCache kv, int[] prompt, int n, int k, int vocab)
    {
        model.ResetSequenceState();
        using var st = model.CreateMtpState(kv.MaxLength)!;
        var dec = new MtpSpeculativeDecoder(greedy: true);
        var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
        var gen = new List<int>();
        float[] first = Rows(model.Forward(prompt, Pos(prompt.Length), -1, kv, null, st, true));
        gen.Add(Argmax(first.AsSpan(first.Length - vocab, vocab)));
        var buf = new int[k + 1];
        var perRound = new List<int>();
        while (gen.Count < n)
        {
            int pos = prompt.Length + gen.Count - 1;
            var r = dec.DraftAndVerify(model, kv, st, pipeline, gen, null, pos, vocab, Math.Min(k, n - gen.Count), buf);
            perRound.Add(r.AcceptedCount);
            for (int i = 0; i < r.AcceptedCount && gen.Count < n; i++) gen.Add(buf[i]);
        }
        return (gen, perRound);
    }

    private List<int> PlainGreedy(IModel model, IKvCache kv, int[] prompt, int n, int vocab, List<float[]>? logitsOut = null)
    {
        model.ResetSequenceState();
        var gen = new List<int>();
        var f = Rows(model.Forward(prompt, Pos(prompt.Length), -1, kv, true));
        var row = f.AsSpan(f.Length - vocab, vocab).ToArray();
        logitsOut?.Add(row);
        gen.Add(Argmax(row));
        while (gen.Count < n)
        {
            row = Rows(model.Forward([gen[^1]], [prompt.Length + gen.Count - 1], -1, kv, true));
            logitsOut?.Add(row);
            gen.Add(Argmax(row));
        }
        return gen;
    }

    [SkippableTheory]
    [InlineData(1, 11, 3, 0)]
    [InlineData(2, 9, 4, 1)]
    [InlineData(3, 17, 2, 0)]
    [InlineData(4, 8, 4, 1)]
    public void SpeculativeDecode_EmitsThePlainGreedySequence_ThroughTheSnapshotPath(int seed, int promptLen, int k, int q)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Quants[q]);
        Skip.IfNot(rig.Vk.SupportsRecurrentRowSnapshots, "snapshot scan kernel not built");
        int V = rig.Config.VocabSize;
        int[] prompt = Prompt(promptLen, seed, V);
        const int N = 28;

        using var kvP = rig.Vk.CreateKvCache(96);
        var plainLogits = new List<float[]>();
        var plain = PlainGreedy(rig.Vk, kvP, prompt, N, V, plainLogits);

        long draft0 = rig.Vk.DraftSteps, snap0 = rig.Vk.SnapshotForwards, restore0 = rig.Vk.SnapshotRestores, absorb0 = rig.Vk.AbsorbedCells;
        using var kvS = rig.Vk.CreateKvCache(96);
        var (spec, perRound) = Speculate(rig.Vk, kvS, prompt, N, k, V);
        _out.WriteLine($"seed {seed} k {k} quant {q}: rounds={perRound.Count} tokens/round={(double)(N - 1) / perRound.Count:F2} perRound=[{string.Join(",", perRound)}]; " +
                       $"draftSteps={rig.Vk.DraftSteps - draft0} snapshotForwards={rig.Vk.SnapshotForwards - snap0} restores={rig.Vk.SnapshotRestores - restore0} absorbed={rig.Vk.AbsorbedCells - absorb0}");

        // path counters: the draft head, the snapshot verify and (with a random head: many rejections) the restore all ran
        Assert.True(rig.Vk.DraftSteps - draft0 >= perRound.Count, "the draft head never ran");
        Assert.True(rig.Vk.SnapshotForwards - snap0 >= perRound.Count, "the verify forward never recorded row snapshots");
        Assert.True(rig.Vk.AbsorbedCells - absorb0 > 0, "the head never absorbed a trunk batch");
        Assert.True(rig.Vk.SnapshotRestores - restore0 > 0 || perRound.All(x => x == k + 1), "a rejection must roll back through the recurrent snapshots");

        // the output is the verify path's greedy; on the random tiny model it also equals the 1-row greedy (a near-tie would show here and be reported)
        int firstDiff = Enumerable.Range(0, N).FirstOrDefault(i => plain[i] != spec[i], -1);
        if (firstDiff < 0) _out.WriteLine("identical to 1-row greedy");
        else
        {
            // The verify rows run the multi-row kernels (KL 2e-3..1.4e-2 vs the 1-row path, top-1 usually identical): a divergence is only
            // legitimate when it is a NEAR-TIE of the 1-row logits, i.e. the verify path's token is within numeric noise of the 1-row argmax.
            var l = plainLogits[firstDiff];
            float range = l.Max() - l.Min(), gap = l[plain[firstDiff]] - l[spec[firstDiff]];
            _out.WriteLine($"first divergence from 1-row greedy at token {firstDiff}: 1-row logit gap between its pick and the verify path's pick {gap:E3} (logit range {range:F2}, ratio {gap / range:E2})");
            Assert.True(gap >= 0 && gap < 0.02f * range, $"divergence at token {firstDiff} is not a near-tie: gap {gap:E3} of range {range:F2}");
        }
    }

    [SkippableTheory]
    [InlineData(1, 11, 3)]
    [InlineData(2, 9, 4)]
    public void SpeculativeDecode_BeyondTheDenseLimit_EmitsThePlainGreedySequence(int seed, int promptLen, int k)
    {
        // #819: a 16-token indexer budget makes everything past 19 tokens sparse QSA, so the verify forwards, the recurrent-snapshot
        // restores and the position rewrites after a rejection all run against the sparse indexer cache.
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.F32, geo: Geo with { Budget = 16, Context = 512 });
        Skip.IfNot(rig.Vk.SupportsRecurrentRowSnapshots, "snapshot scan kernel not built");
        int V = rig.Config.VocabSize;
        int[] prompt = Prompt(promptLen, seed, V);
        const int N = 36;
        using var kvP = rig.Vk.CreateKvCache(128);
        var plainLogits = new List<float[]>();
        var plain = PlainGreedy(rig.Vk, kvP, prompt, N, V, plainLogits);
        long restore0 = rig.Vk.SnapshotRestores, sparse0 = rig.Vk.Qsa.SparseLayerRecordings;
        using var kvS = rig.Vk.CreateKvCache(128);
        var (spec, perRound) = Speculate(rig.Vk, kvS, prompt, N, k, V);
        _out.WriteLine($"seed {seed} k {k}: rounds={perRound.Count} perRound=[{string.Join(",", perRound)}] restores={rig.Vk.SnapshotRestores - restore0} sparseLayers={rig.Vk.Qsa.SparseLayerRecordings - sparse0}");
        Assert.True(rig.Vk.Qsa.SparseLayerRecordings > sparse0, "the sparse path never ran");
        Assert.True(rig.Vk.SnapshotRestores - restore0 > 0 || perRound.All(x => x == k + 1), "a rejection must roll back");
        int firstDiff = Enumerable.Range(0, N).FirstOrDefault(i => plain[i] != spec[i], -1);
        if (firstDiff >= 0)
        {
            var l = plainLogits[firstDiff];
            float range = l.Max() - l.Min(), gap = l[plain[firstDiff]] - l[spec[firstDiff]];
            _out.WriteLine($"first divergence at token {firstDiff}: gap {gap:E3} of range {range:F2}");
            Assert.True(gap >= 0 && gap < 0.02f * range, $"divergence at token {firstDiff} is not a near-tie: gap {gap:E3} of range {range:F2}");
        }
    }

    [SkippableFact]
    public void SpeculativeDecode_AcceptanceMatchesTheCpuOracle_WhenTheHeadIsSharp()
    {
        // The oracle's draft chain and the Vulkan one drive the same decoder on the same prompt; per-round accepted counts agree.
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.F32);
        int V = rig.Config.VocabSize;
        int[] prompt = Prompt(13, 21, V);
        const int N = 24, K = 3;
        using var kvC = new DotLLM.Engine.KvCache.SimpleKvCache(DotLLM.Core.Attention.KvGeometry.FromConfig(rig.Config), 96);
        var (cpuGen, cpuRounds) = Speculate(rig.Cpu, kvC, prompt, N, K, V);
        using var kvV = rig.Vk.CreateKvCache(96);
        var (vkGen, vkRounds) = Speculate(rig.Vk, kvV, prompt, N, K, V);
        _out.WriteLine($"cpu rounds [{string.Join(",", cpuRounds)}]; vulkan rounds [{string.Join(",", vkRounds)}]");
        Assert.Equal(cpuGen, vkGen);
        Assert.Equal(cpuRounds, vkRounds);
    }

    [SkippableFact]
    public void NgramPrefetch_IsIssuedForForwardsAndForDraftPrefixes()
    {
        using var hostPle = new PleHostScope();   // #2239: this test pins the host n-gram branch (the device branch is gated by its own tests)
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir, Q4eQuant.F32);
        if (rig.Vk.PleTableStats is null) { _out.WriteLine("prefetch service is off in this environment"); return; }
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(10, 31, V);
        rig.Vk.ResetSequenceState();
        using var kv = rig.Vk.CreateKvCache(64);
        using var st = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(64)!;
        long r0 = rig.Vk.PleTableStats!.Value.Requests;
        rig.Vk.Forward(ids, Pos(10), -1, kv, null, st).Dispose();
        long r1 = rig.Vk.PleTableStats!.Value.Requests;
        Assert.True(r1 > r0, "the forward never asked the table service to prefetch");
        st.SeedFromCapturedRow(9);
        rig.Vk.ForwardMtp(st, 5, 10).Dispose();
        rig.Vk.ForwardMtp(st, 6, 11).Dispose();
        long r2 = rig.Vk.PleTableStats!.Value.Requests;
        Assert.True(r2 > r1, "draft steps never pre-requested the coming verify rows");
    }

    [SkippableFact]
    public void TextGenerator_UsesTheVulkanHead_WhenAttachedThroughTheResolver_AndMatchesNoMtp()
    {
        // The wiring `dotllm run` uses: the resolver attaches the sibling mtp-*.gguf to the loaded Vulkan model, the generator then speculates.
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(Geo, Q4eQuant.Q8Q51), spvDir);
        _disposables.Add(rig);
        File.WriteAllBytes(Path.Combine(Path.GetDirectoryName(rig.FilePath)!, "mtp-syn-Q8_0.gguf"), Qwen4ExpRandomGguf.BuildMtpOnly(Geo, Q4eQuant.Q8Q51));
        Assert.False(rig.Vk.SupportsMtp);
        string? attached = Qwen4ExpMtpHeadResolver.TryAttach(rig.Vk, rig.FilePath);
        Assert.NotNull(attached);
        Assert.True(rig.Vk.SupportsMtp);
        Assert.Null(Qwen4ExpMtpHeadResolver.TryAttach(rig.Vk, rig.FilePath));   // already attached

        using var gguf = GgufFile.Open(rig.FilePath);
        var tokenizer = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        Func<ModelConfig, int, IKvCache> kv = (_, len) => rig.Vk.CreateKvCache(len);
        var opts = new InferenceOptions { Temperature = 0f, MaxTokens = 26 };
        const string prompt = "tok12 tok13 tok14 tok15 tok16 tok17 tok18";

        var plain = new TextGenerator(rig.Vk, tokenizer, kv, mtpEnabled: false).Generate(prompt, opts);
        long d0 = rig.Vk.DraftSteps, s0 = rig.Vk.SnapshotForwards;
        var gen = new TextGenerator(rig.Vk, tokenizer, kv, speculativeCandidates: 3, mtpEnabled: true, mtpAdaptive: false);
        var spec = gen.Generate(prompt, opts);
        _out.WriteLine($"plain: [{string.Join(",", plain.GeneratedTokenIds)}]  spec: [{string.Join(",", spec.GeneratedTokenIds)}]  draftSteps {rig.Vk.DraftSteps - d0}, snapshot verifies {rig.Vk.SnapshotForwards - s0}");
        Assert.True(rig.Vk.DraftSteps - d0 > 0 && rig.Vk.SnapshotForwards - s0 > 0, "the generator never took the MTP path");
        Assert.Equal(plain.GeneratedTokenIds.Length, spec.GeneratedTokenIds.Length);
        // multi-row verify numerics may flip a near-tie (see the decode test); require agreement over a long prefix
        int agree = plain.GeneratedTokenIds.Zip(spec.GeneratedTokenIds).TakeWhile(t => t.First == t.Second).Count();
        Assert.True(agree >= Math.Min(plain.GeneratedTokenIds.Length, 8), $"speculative output diverges from plain after {agree} tokens");
    }
}
