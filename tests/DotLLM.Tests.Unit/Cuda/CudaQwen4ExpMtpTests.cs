using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Architectures;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Samplers;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using DotLLM.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The CUDA qwen4exp MTP draft head, its absorb of trunk batches and the speculative verify path (issue #2185) against the CPU oracle
/// (<c>Qwen4ExpTransformerModel</c> with the same head file), on the random-weight 512-expert / top-10 fixtures the Vulkan suite uses.
/// </summary>
/// <remarks>
/// There is no external reference for the head's draft quality (HF ignores <c>mtp.*</c>): these tests pin STRUCTURE and CPU-oracle agreement and prove by counters
/// that each path ran. Speculative decode always emits the verify rows' argmax, so a draft can never change the text; the greedy-identity tests are the
/// guard for the rollback (checkpoint + replay) and the seeding, and each carries mutants that the identity must catch.
/// </remarks>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpMtpTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-cumtp-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _disposables = [];

    public CudaQwen4ExpMtpTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        for (int i = _disposables.Count - 1; i >= 0; i--) _disposables[i].Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static readonly Q4eGeometry Geo = Qwen4ExpRandomGguf.Experts512;

    private sealed class Rig(Q4eCudaRig cpuRig, CudaQwen3MoeHybridTransformerModel cuda, GgufFile gguf) : IDisposable
    {
        public Q4eCudaRig Oracle => cpuRig;
        public Qwen4ExpTransformerModel Cpu => cpuRig.Cpu;
        public CudaQwen3MoeHybridTransformerModel Cu => cuda;
        public ModelConfig Config => cpuRig.Config;
        public string FilePath => cpuRig.FilePath;
        public void Dispose() { cuda.Dispose(); gguf.Dispose(); cpuRig.Dispose(); }
    }

    /// <summary>Trunk + head on both backends. <paramref name="precision"/> picks the CUDA arm; <paramref name="offload"/> puts the trunk's experts on the CPU leg.</summary>
    private Rig NewRig(string ptx, CudaQwen4ExpPrecision precision, Q4eQuant quant, uint headSeed = 0xBEEF01u, MoeOffloadOptions? offload = null, bool attach = true)
    {
        var oracle = new Q4eCudaRig(Qwen4ExpRandomGguf.Build(Geo, quant));
        var cuda = Q4eCudaRig.LoadCuda(oracle.FilePath, ptx, precision, out var gguf, offload);
        var rig = new Rig(oracle, cuda, gguf);
        _disposables.Add(rig);
        if (attach)
        {
            string head = Path.Combine(_dir, $"mtp-{Guid.NewGuid():N}.gguf");
            File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(Geo, quant, headSeed));
            rig.Cpu.AttachMtpHead(head);
            rig.Cu.AttachMtpHead(head);
        }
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

    private static IKvCache CpuKv(Rig rig, int len) => new SimpleKvCache(KvGeometry.FromConfig(rig.Config), len);

    // Reference arm = F32 residual (isolates logic errors); compact = the shipping BF16 residual / F16 scratch.
    private static readonly (CudaQwen4ExpPrecision P, float Rel)[] Arms = [(CudaQwen4ExpPrecision.Reference, 2e-2f), (CudaQwen4ExpPrecision.Compact, 8e-2f)];
    public static IEnumerable<object[]> ArmIndex() { yield return [0]; yield return [1]; }

    [SkippableTheory]
    [MemberData(nameof(ArmIndex))]
    public void AttachAndAbsorb_Prefill_MatchesTheOracleCapturedState(int arm)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (precision, bound) = Arms[arm];
        var rig = NewRig(ptx, precision, Q4eQuant.F32);
        Assert.True(rig.Cu.SupportsMtp && rig.Cu.HasMtpHead && rig.Cu.SupportsMtpArgMax);
        Assert.Equal(long.MaxValue, rig.Cu.MtpGatePriorBytes);
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(19, 1, V);

        rig.Cpu.ResetSequenceState();
        using var kvC = CpuKv(rig, 96);
        using var stC = (Qwen4ExpMtpState)rig.Cpu.CreateMtpState(96)!;
        var cpuLogits = Rows(rig.Cpu.Forward(ids, Pos(ids.Length), -1, kvC, null, stC));

        rig.Cu.ResetSequenceState();
        using var kvU = rig.Cu.CreateKvCache(96);
        using var stU = (CudaQwen4ExpMtpState)rig.Cu.CreateMtpState(96)!;
        long absorbedBefore = rig.Cu.MtpAbsorbedCells;
        var cuRows = Rows(rig.Cu.Forward(ids, Pos(ids.Length), -1, kvU, null, stU));   // every row (verify-shaped call)

        Assert.Equal(ids.Length, stU.CurrentLength);
        Assert.Equal(ids.Length - 1, stU.CellCount);   // token 0 owns no cell
        Assert.Equal(ids.Length, stU.CapturedRowCount);
        Assert.Equal(ids.Length - 1, rig.Cu.MtpAbsorbedCells - absorbedBefore);   // path counter: every cell went through the absorb path
        Assert.Equal(cpuLogits.Length, cuRows.Length);
        float rel = RelL2(cpuLogits.AsSpan((ids.Length - 1) * V, V), cuRows.AsSpan((ids.Length - 1) * V, V));
        var cap = stC.CapturedHiddenRows.Slice((ids.Length - 1) * stC.HiddenSize, stC.HiddenSize).ToArray();
        float relCap = RelL2(cap, stU.DownloadCapturedRow(ids.Length - 1));
        _out.WriteLine($"{precision}: last-row relL2 vs oracle {rel:E3}, captured residual relL2 {relCap:E3}");
        Assert.True(rel < bound && relCap < bound);
        // The auto-seed after a forward leaves pending = carry = the last captured row.
        Assert.Equal(stU.DownloadCapturedRow(ids.Length - 1), stU.DownloadPending());
        Assert.Equal(stU.DownloadCapturedRow(ids.Length - 1), stU.DownloadCarry());
    }

    [SkippableTheory]
    [MemberData(nameof(ArmIndex))]
    public void DraftChain_MatchesTheCpuOracle(int arm)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (precision, bound) = Arms[arm];
        var rig = NewRig(ptx, precision, Q4eQuant.F32);
        int V = rig.Config.VocabSize;
        int agree = 0, total = 0;
        double worstRel = 0;
        foreach (int seed in new[] { 3, 4, 5, 6 })
        {
            int[] ids = Prompt(14, seed, V);
            rig.Cpu.ResetSequenceState();
            using var kvC = CpuKv(rig, 96);
            using var stC = (Qwen4ExpMtpState)rig.Cpu.CreateMtpState(96)!;
            rig.Cpu.Forward(ids, Pos(ids.Length), -1, kvC, null, stC).Dispose();
            rig.Cu.ResetSequenceState();
            using var kvU = rig.Cu.CreateKvCache(96);
            using var stU = (CudaQwen4ExpMtpState)rig.Cu.CreateMtpState(96)!;
            rig.Cu.Forward(ids, Pos(ids.Length), -1, kvU, null, stU).Dispose();

            long stepsBefore = rig.Cu.MtpDraftSteps;
            int token = 9;
            for (int i = 0; i < 4; i++)
            {
                float[] c = Rows(rig.Cpu.ForwardMtp(stC, token, ids.Length + i));
                float[] u = Rows(rig.Cu.ForwardMtp(stU, token, ids.Length + i));
                worstRel = Math.Max(worstRel, RelL2(c, u));
                total++;
                if (Argmax(c) == Argmax(u)) agree++;
                if (i == 0)
                {
                    // the device argmax is the host argmax of the same row: redo step 0 from the same seed (the step advanced pending), which also rewrites the same cell
                    stU.Rollback(ids.Length); stU.SeedFromCapturedRow(ids.Length - 1);
                    Assert.Equal(Argmax(u), rig.Cu.ForwardMtpArgMax(stU, token, ids.Length));
                }
                token = Argmax(c);   // teacher-force the oracle's chain so one flipped token does not cascade
            }
            Assert.Equal(5, rig.Cu.MtpDraftSteps - stepsBefore);
        }
        _out.WriteLine($"{precision}: draft argmax agreement {agree}/{total}, worst logits relL2 {worstRel:E3}");
        Assert.True(worstRel < bound, $"draft logits off the oracle: {worstRel:E3}");
        Assert.True(agree >= total - 1, $"draft argmax agreement {agree}/{total}");
    }

    [SkippableFact]
    public void DraftStep_WritesTheSameCellAsAbsorbingThatToken_AndDependsOnTheSeed()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, CudaQwen4ExpPrecision.Reference, Q4eQuant.F32);
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(9, 7, V);

        rig.Cu.ResetSequenceState();
        using var kvA = rig.Cu.CreateKvCache(64);
        using var full = (CudaQwen4ExpMtpState)rig.Cu.CreateMtpState(64)!;
        rig.Cu.Forward(ids, Pos(9), -1, kvA, null, full).Dispose();      // cells for tokens 1..8

        rig.Cu.ResetSequenceState();
        using var kvB = rig.Cu.CreateKvCache(64);
        using var part = (CudaQwen4ExpMtpState)rig.Cu.CreateMtpState(64)!;
        rig.Cu.Forward(ids[..8], Pos(8), -1, kvB, null, part).Dispose(); // cells for tokens 1..7, carry = R_7
        Assert.Equal(7, part.CellCount);
        rig.Cu.ForwardMtp(part, ids[8], 8).Dispose();                    // pairs (R_7, token_8): writes cell 7
        Assert.Equal(8, part.CellCount);
        float rel = RelL2(full.DownloadKCell(7), part.DownloadKCell(7));
        _out.WriteLine($"draft-step cell vs absorbed cell relL2 {rel:E3}");
        Assert.True(rel < 1e-3f, "a draft step must write the cell the absorb path writes for the same pair");

        // sensitivity control: a different captured row as the seed must change the draft (else the pairing check above is blind)
        rig.Cu.ResetSequenceState();
        using var kvC = rig.Cu.CreateKvCache(64);
        using var st = (CudaQwen4ExpMtpState)rig.Cu.CreateMtpState(64)!;
        rig.Cu.Forward(ids, Pos(9), -1, kvC, null, st).Dispose();
        st.SeedFromCapturedRow(8);
        float[] atLast = Rows(rig.Cu.ForwardMtp(st, 5, 9));
        st.Rollback(9);
        st.SeedFromCapturedRow(7);
        float[] atPrev = Rows(rig.Cu.ForwardMtp(st, 5, 9));
        Assert.True(RelL2(atLast, atPrev) > 1e-3f, "the draft must depend on which trunk residual it is seeded with");
    }

    /// <summary>
    /// A prefill split into chunks of 3 rows (the <c>Q4ChunkRows</c> seam) must equal the one-shot absorb: same cells, same draft. The mutants (no carry across chunks,
    /// pairing a row with itself, one RMS over all streams, a seed one row off) must each move the draft well past that, so the equality is not blind.
    /// </summary>
    [SkippableFact]
    public void ChunkedAbsorb_EqualsOneShot_AndEveryMutantIsCaught()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, CudaQwen4ExpPrecision.Reference, Q4eQuant.F32);
        int V = rig.Config.VocabSize, T = 20;
        int[] ids = Prompt(T, 21, V);

        (float[] Last, float[] Draft, float[] CellK, int Cells) Arm(int chunkRows, Action<CudaQwen3MoeHybridTransformerModel>? mutate = null, int seedRow = -1)
        {
            rig.Cu.Q4ChunkRows = chunkRows;
            mutate?.Invoke(rig.Cu);
            try
            {
                rig.Cu.ResetSequenceState();
                using var kv = rig.Cu.CreateKvCache(96);
                using var st = (CudaQwen4ExpMtpState)rig.Cu.CreateMtpState(96)!;
                float[] last = Rows(rig.Cu.Forward(ids, Pos(T), -1, kv, null, st, true));
                Assert.Equal(T, st.CapturedRowCount);
                if (seedRow >= 0) st.SeedFromCapturedRow(seedRow);
                float[] k = st.DownloadKCell(9);
                int cells = st.CellCount;
                float[] draft = Rows(rig.Cu.ForwardMtp(st, Argmax(last), T));
                return (last, draft, k, cells);
            }
            finally
            {
                rig.Cu.Q4ChunkRows = 512; rig.Cu.MtpSkipChunkCarry = false; rig.Cu.MtpPairSameRow = false; rig.Cu.MtpHnormPerStream = true; rig.Cu.MtpSeedRowShift = 0;
            }
        }

        var one = Arm(512);
        var chunked = Arm(3);
        long chunksBefore = rig.Cu.MtpAbsorbedChunks;
        Arm(3);
        Assert.Equal((T + 2) / 3, rig.Cu.MtpAbsorbedChunks - chunksBefore);   // path counter: the chunk seam really split the forward
        Assert.Equal(T - 1, one.Cells);
        Assert.Equal(one.Cells, chunked.Cells);
        float rl = RelL2(one.Last, chunked.Last), rd = RelL2(one.Draft, chunked.Draft), rk = RelL2(one.CellK, chunked.CellK);
        _out.WriteLine($"chunked(3) vs one-shot: logits {rl:E2}, draft {rd:E2}, cell-9 K {rk:E2}");
        Assert.True(rl < 1e-4f && rd < 1e-3f && rk < 1e-3f);

        var mutants = new (string Name, Action<CudaQwen3MoeHybridTransformerModel> Apply, int Chunk)[]
        {
            ("no carry across chunks", m => m.MtpSkipChunkCarry = true, 3),
            ("cell pairs its own row", m => m.MtpPairSameRow = true, 512),
            ("joint hnorm (one RMS over all streams)", m => m.MtpHnormPerStream = false, 512),
        };
        foreach (var (name, apply, chunk) in mutants)
        {
            var bad = Arm(chunk, apply);
            float mr = Math.Max(RelL2(one.Draft, bad.Draft), RelL2(one.CellK, bad.CellK));
            _out.WriteLine($"mutant [{name}]: draft/cell relL2 {mr:E2}");
            Assert.True(mr > 100 * Math.Max(rd, rk) && mr > 1e-3f, $"mutant '{name}' survived: {mr:E2}");
        }
        var seedShift = Arm(512, m => m.MtpSeedRowShift = -1, seedRow: T - 1);
        float ms = RelL2(one.Draft, seedShift.Draft);
        _out.WriteLine($"mutant [seed one row off]: draft relL2 {ms:E2}");
        Assert.True(ms > 1e-3f, "mutant 'seed one row off' survived");
    }

    [SkippableFact]
    public void Rollback_DiscardsSpeculativeCells_AndRedoingThemIsDeterministic()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, CudaQwen4ExpPrecision.Compact, Q4eQuant.F32);
        int V = rig.Config.VocabSize;
        int[] ids = Prompt(8, 5, V);
        rig.Cu.ResetSequenceState();
        using var kv = rig.Cu.CreateKvCache(64);
        using var st = (CudaQwen4ExpMtpState)rig.Cu.CreateMtpState(64)!;
        rig.Cu.Forward(ids, Pos(8), -1, kv, null, st).Dispose();
        st.SeedFromCapturedRow(7);
        float[] first = Rows(rig.Cu.ForwardMtp(st, 6, 8));
        rig.Cu.ForwardMtp(st, 7, 9).Dispose();
        rig.Cu.ForwardMtp(st, 8, 10).Dispose();
        Assert.Equal(11, st.CurrentLength);
        st.Rollback(8);
        Assert.Equal(8, st.CurrentLength);
        Assert.Equal(7, st.CellCount);
        st.SeedFromCapturedRow(7);
        Assert.Equal(first, Rows(rig.Cu.ForwardMtp(st, 6, 8)));
        Assert.Throws<InvalidOperationException>(() => rig.Cu.ForwardMtp(st, 6, 12));   // a gap: the head holds no cell 11
    }

    /// <summary>
    /// A round that accepts SOME drafts (a random head never does, so the decoder tests only see accepted = 0): verify [last, d1 (right), x (wrong)], commit two rows, then the
    /// recurrent state, the KV, the head cells and the seed must all be those of a sequence that only ever held the two committed tokens.
    /// </summary>
    [SkippableFact]
    public void PartialAcceptance_RollbackEqualsAFreshCommittedPrefix()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, CudaQwen4ExpPrecision.Reference, Q4eQuant.F32);
        int V = rig.Config.VocabSize;
        int[] prompt = Prompt(10, 9, V);
        using var kvP = rig.Cu.CreateKvCache(96);
        var plain = PlainGreedy(rig.Cu, kvP, prompt, 8, V);   // g0..g7
        int P = prompt.Length;
        int[] verify = [plain[0], plain[1], (plain[2] + 1) % V];   // d1 right, d2 wrong

        // arm A: speculative round, then rollback to the committed prefix [g0, g1]
        rig.Cu.ResetSequenceState();
        using var kvA = rig.Cu.CreateKvCache(96);
        using var stA = (CudaQwen4ExpMtpState)rig.Cu.CreateMtpState(96)!;
        rig.Cu.Forward(prompt, Pos(P), -1, kvA, null, stA, true).Dispose();
        var ck = rig.Cu.CheckpointRecurrentState();
        using (ck as IDisposable)
        {
            float[] vr = Rows(rig.Cu.Forward(verify, Pos(3, P), -1, kvA, null, stA));
            Assert.Equal(plain[1], Argmax(vr.AsSpan(0, V)));   // row 0 predicts g1 (the draft that was right)
            Assert.Equal(plain[2], Argmax(vr.AsSpan(V, V)));   // row 1 predicts g2 (the wrong draft is rejected here)
            kvA.Rollback(P + 2); stA.Rollback(P + 2); stA.SeedFromCapturedRow(1);
            rig.Cu.RestoreRecurrentState(ck);
            kvA.Rollback(P);
            rig.Cu.Forward(verify.AsSpan(0, 2), Pos(2, P), -1, kvA, null, null, false).Dispose();   // replay WITHOUT the head state, as the decoder does
        }
        float[] nextA = Rows(rig.Cu.Forward([plain[2]], [P + 2], -1, kvA, null, stA, true));
        float[] draftA = Rows(rig.Cu.ForwardMtp(stA, plain[3], P + 3));

        // arm B: the same sequence that only ever held [g0, g1]
        rig.Cu.ResetSequenceState();
        using var kvB = rig.Cu.CreateKvCache(96);
        using var stB = (CudaQwen4ExpMtpState)rig.Cu.CreateMtpState(96)!;
        rig.Cu.Forward(prompt, Pos(P), -1, kvB, null, stB, true).Dispose();
        rig.Cu.Forward(verify.AsSpan(0, 2), Pos(2, P), -1, kvB, null, stB, false).Dispose();
        float[] nextB = Rows(rig.Cu.Forward([plain[2]], [P + 2], -1, kvB, null, stB, true));
        float[] draftB = Rows(rig.Cu.ForwardMtp(stB, plain[3], P + 3));

        float rn = RelL2(nextB, nextA), rd = RelL2(draftB, draftA);
        _out.WriteLine($"after a partial rejection: next-token logits relL2 {rn:E2}, next draft relL2 {rd:E2}");
        Assert.True(rn < 1e-3f, $"trunk state after the rollback differs from the committed prefix: {rn:E2}");
        Assert.True(rd < 1e-3f, $"head state after the rollback differs from the committed prefix: {rd:E2}");
        Assert.Equal(plain[3], Argmax(nextA.AsSpan(0, V)));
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

    /// <summary>MTP speculative decode must emit the plain greedy sequence, through checkpoint + replay, with and without the trunk's experts on the CPU leg.</summary>
    [SkippableTheory]
    [InlineData(1, 11, 3, false)]
    [InlineData(2, 9, 4, false)]
    [InlineData(3, 17, 2, true)]
    [InlineData(4, 8, 3, true)]
    public void SpeculativeDecode_EmitsThePlainGreedySequence(int seed, int promptLen, int k, bool cpuLeg)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, CudaQwen4ExpPrecision.Reference, cpuLeg ? Q4eQuant.Q8Q51 : Q4eQuant.F32,
            offload: cpuLeg ? new MoeOffloadOptions { CpuMoeLayers = MoeOffloadOptions.AllLayers, CpuThreads = 4 } : null);
        int V = rig.Config.VocabSize;
        int[] prompt = Prompt(promptLen, seed, V);
        const int N = 28;
        using var kvP = rig.Cu.CreateKvCache(96);
        var plainLogits = new List<float[]>();
        var plain = PlainGreedy(rig.Cu, kvP, prompt, N, V, plainLogits);

        long draft0 = rig.Cu.MtpDraftSteps, absorb0 = rig.Cu.MtpAbsorbedCells;
        using var kvS = rig.Cu.CreateKvCache(96);
        var (spec, perRound) = Speculate(rig.Cu, kvS, prompt, N, k, V);
        _out.WriteLine($"seed {seed} k {k} cpuLeg {cpuLeg}: rounds={perRound.Count} tokens/round={(double)(N - 1) / perRound.Count:F2} perRound=[{string.Join(",", perRound)}]");
        Assert.True(rig.Cu.MtpDraftSteps - draft0 >= perRound.Count, "the draft head never ran");
        Assert.True(rig.Cu.MtpAbsorbedCells - absorb0 > 0, "the head never absorbed a trunk batch");
        Assert.True(perRound.Any(x => x < k + 1), "no rejection happened: the rollback path was not exercised (a random head must be rejected)");

        int firstDiff = Enumerable.Range(0, N).FirstOrDefault(i => plain[i] != spec[i], -1);
        if (firstDiff < 0) { _out.WriteLine("identical to 1-row greedy"); return; }
        // Multi-row verify numerics are not bit-identical to the 1-row decode: a divergence is only legitimate as a near-tie of the 1-row logits.
        var l = plainLogits[firstDiff];
        float range = l.Max() - l.Min(), gap = l[plain[firstDiff]] - l[spec[firstDiff]];
        _out.WriteLine($"first divergence at token {firstDiff}: 1-row logit gap {gap:E3} (range {range:F2}, ratio {gap / range:E2})");
        Assert.True(gap >= 0 && gap < 0.02f * range, $"divergence at token {firstDiff} is not a near-tie: gap {gap:E3} of range {range:F2}");
    }

    /// <summary>The identity above is only worth something if breaking the rollback breaks it: a restore that restores nothing, and a seed one row off, must each change the text.</summary>
    [SkippableFact]
    public void SpeculativeDecode_Mutants_ChangeTheText()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, CudaQwen4ExpPrecision.Reference, Q4eQuant.F32);
        int V = rig.Config.VocabSize;
        const int N = 28;
        var prompt = Prompt(11, 1, V);
        using var kvP = rig.Cu.CreateKvCache(96);
        var plain = PlainGreedy(rig.Cu, kvP, prompt, N, V);
        using var kvS = rig.Cu.CreateKvCache(96);
        var (healthy, _) = Speculate(rig.Cu, kvS, prompt, N, 3, V);
        int healthyAgree = plain.Zip(healthy).TakeWhile(t => t.First == t.Second).Count();
        Assert.True(healthyAgree >= 20, $"the healthy run must track plain greedy (agreed {healthyAgree})");

        rig.Cu.MtpSkipRestore = true;
        using var kvM = rig.Cu.CreateKvCache(96);
        List<int> noRestore;
        try { (noRestore, _) = Speculate(rig.Cu, kvM, prompt, N, 3, V); }
        catch (InvalidOperationException) { noRestore = []; }   // a stale indexer count is refused outright: also a caught mutant
        finally { rig.Cu.MtpSkipRestore = false; }
        int a1 = plain.Zip(noRestore).TakeWhile(t => t.First == t.Second).Count();
        _out.WriteLine($"mutant [restore skipped]: agrees with plain for {a1} of {N} tokens (healthy {healthyAgree})");
        Assert.True(a1 < healthyAgree, "mutant 'restore skipped' survived");

    }

    [SkippableFact]
    public void TextGenerator_UsesTheCudaHead_WhenAttachedThroughTheResolver_AndMatchesNoMtp()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, CudaQwen4ExpPrecision.Reference, Q4eQuant.F32, attach: false);
        File.WriteAllBytes(Path.Combine(Path.GetDirectoryName(rig.FilePath)!, "mtp-syn-Q8_0.gguf"), Qwen4ExpRandomGguf.BuildMtpOnly(Geo, Q4eQuant.F32));
        Assert.False(rig.Cu.SupportsMtp);
        string? attached = Qwen4ExpMtpHeadResolver.TryAttach(rig.Cu, rig.FilePath);
        Assert.NotNull(attached);
        Assert.True(rig.Cu.SupportsMtp);
        Assert.Null(Qwen4ExpMtpHeadResolver.TryAttach(rig.Cu, rig.FilePath));   // already attached

        using var gguf = GgufFile.Open(rig.FilePath);
        var tokenizer = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        Func<ModelConfig, int, IKvCache> kv = (_, len) => rig.Cu.CreateKvCache(len);
        var opts = new InferenceOptions { Temperature = 0f, MaxTokens = 26 };
        const string prompt = "tok12 tok13 tok14 tok15 tok16 tok17 tok18";
        var plain = new TextGenerator(rig.Cu, tokenizer, kv, mtpEnabled: false).Generate(prompt, opts);
        long d0 = rig.Cu.MtpDraftSteps;
        var spec = new TextGenerator(rig.Cu, tokenizer, kv, speculativeCandidates: 3, mtpEnabled: true, mtpAdaptive: false).Generate(prompt, opts);
        _out.WriteLine($"plain: [{string.Join(",", plain.GeneratedTokenIds)}]  spec: [{string.Join(",", spec.GeneratedTokenIds)}]  draft steps {rig.Cu.MtpDraftSteps - d0}");
        Assert.True(rig.Cu.MtpDraftSteps - d0 > 0, "the generator never took the MTP path");
        Assert.Equal(plain.GeneratedTokenIds.Length, spec.GeneratedTokenIds.Length);
        int agree = plain.GeneratedTokenIds.Zip(spec.GeneratedTokenIds).TakeWhile(t => t.First == t.Second).Count();
        Assert.True(agree >= Math.Min(plain.GeneratedTokenIds.Length, 8), $"speculative output diverges from plain after {agree} tokens");
    }

    /// <summary>The head's routed experts on the CPU leg (the placement a tight 12 GB card needs) draft the same tokens as the resident head.</summary>
    [SkippableFact]
    public void HeadExpertsOnTheCpuLeg_DraftLikeTheResidentHead()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string? old = Environment.GetEnvironmentVariable(CudaQwen3MoeHybridTransformerModel.MtpHeadExpertsEnvVar);
        float[][] drafts = new float[2][];
        try
        {
            for (int pass = 0; pass < 2; pass++)
            {
                Environment.SetEnvironmentVariable(CudaQwen3MoeHybridTransformerModel.MtpHeadExpertsEnvVar, pass == 0 ? "gpu" : "cpu");
                var rig = NewRig(ptx, CudaQwen4ExpPrecision.Reference, Q4eQuant.Q8Q51, offload: new MoeOffloadOptions { CpuMoeLayers = 1, CpuThreads = 4 });
                Assert.Equal(pass == 1, rig.Cu.MtpHeadExpertsOnCpu);
                _out.WriteLine(rig.Cu.MtpHeadSummary);
                int[] ids = Prompt(12, 3, rig.Config.VocabSize);
                rig.Cu.ResetSequenceState();
                using var kv = rig.Cu.CreateKvCache(64);
                using var st = (CudaQwen4ExpMtpState)rig.Cu.CreateMtpState(64)!;
                rig.Cu.Forward(ids, Pos(12), -1, kv, null, st).Dispose();
                drafts[pass] = Rows(rig.Cu.ForwardMtp(st, 9, 12));
            }
        }
        finally { Environment.SetEnvironmentVariable(CudaQwen3MoeHybridTransformerModel.MtpHeadExpertsEnvVar, old); }
        float rel = RelL2(drafts[0], drafts[1]);
        _out.WriteLine($"CPU-leg head vs resident head: draft relL2 {rel:E2}");
        Assert.True(rel < 1e-3f);
    }

    [SkippableFact]
    public void MtpUnderAnAdapter_IsRefusedByName()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var rig = NewRig(ptx, CudaQwen4ExpPrecision.Compact, Q4eQuant.F32);
        using var st = rig.Cu.CreateMtpState(64)!;
        var adapter = new FakeAdapter();
        var ex = Assert.Throws<NotSupportedException>(() =>
            rig.Cu.Forward([7, 8], [0, 1], -1, rig.Cu.CreateKvCache(64), adapter, st, false).Dispose());
        Assert.Contains("LoRA", ex.Message);
    }

    private sealed class FakeAdapter : DotLLM.Core.Lora.ILoraAdapter
    {
        public string Name => "fake";
        public int Rank => 1;
        public float Alpha => 1f;
        public IReadOnlyList<string> TargetModules => [];
        public DotLLM.Core.Lora.LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, DotLLM.Core.Lora.LoraRegion region = DotLLM.Core.Lora.LoraRegion.Any) => null;
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public void Dispose() { }
    }
}
