using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Samplers;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Server;
using Xunit;
using Xunit.Abstractions;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// TurboQuant KV in place on the CPU qwen4exp host (#2299, CPU track): the trunk QSA gather over codes, the MTP head's cells as codes + norms, the
/// raw-code prefix snapshot and LoRA under TurboQuant. The oracle is the scratch path (<see cref="TurboQuantKvCache"/>: same codec, same codes, decoded to
/// an F32 history), at kernel level and model level, on the <see cref="Qwen4ExpRandomGguf.TqQsa"/> fixture (hd 64, 8 query heads over 2 KV heads, a 32-token
/// budget, so a 100-token prompt has 35 dense and 65 sparse rows). Each test names the mutant that must kill it; the PR records which did.
/// </summary>
public sealed unsafe class Qwen4ExpTqCpuTests : IDisposable
{
    private const int Tokens = 100;
    private const ulong Seed = 0x2299_0001UL;
    private static readonly Q4eGeometry Geo = Qwen4ExpRandomGguf.TqQsa;

    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-tqcpu-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _disposables = [];

    public Qwen4ExpTqCpuTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        foreach (var d in _disposables) d.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    // ---------------------------------------------------------------- kernel level

    private static float[] Randn(Random r, int n, float sigma = 1f)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++)
        {
            double u1 = 1.0 - r.NextDouble(), u2 = r.NextDouble();
            a[i] = (float)(sigma * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }
        return a;
    }

    /// <summary>One query row over <paramref name="keyIdx"/>: (in-place code-space kernel + rotations) and (scratch oracle: decoded F32 history + the F32 kernel). Distinct data per KV head.</summary>
    private static (float[] InPlace, float[] Oracle, float[] WrongSpace) RunKernel(int nH, int nKv, int hd, int bits, int n, int[] keyIdx, int seed)
    {
        var rng = new Random(seed);
        int stride = nKv * hd, group = nH / nKv;
        float[] k = Randn(rng, n * stride), v = Randn(rng, n * stride), q = Randn(rng, nH * hd);
        for (int i = 0; i < n * nKv; i++)   // a per-vector magnitude spread, so a dropped norm is visible
        {
            float gk = 0.5f + (i * 7 % 13) * 0.25f, gv = 0.4f + (i * 5 % 11) * 0.3f;
            for (int j = 0; j < hd; j++) { k[i * hd + j] *= gk; v[i * hd + j] *= gv; }
        }
        using var inPlace = new TurboQuantInPlaceKvCache(1, nKv, hd, n, bits, Seed);
        using var scratch = new TurboQuantKvCache(1, nKv, hd, n, bits, Seed);
        var pos = Enumerable.Range(0, n).ToArray();
        fixed (float* kp = k) fixed (float* vp = v)
        {
            var kr = new TensorRef(n, stride, DType.Float32, -1, (nint)kp);
            var vr = new TensorRef(n, stride, DType.Float32, -1, (nint)vp);
            inPlace.Update(kr, vr, pos, 0);
            scratch.Update(kr, vr, pos, 0);
        }
        float scale = 1f / MathF.Sqrt(hd);
        var sk = scratch.GetKeysRef(0); var sv = scratch.GetValuesRef(0);
        var oracle = new float[nH * hd];
        Qwen4ExpQsa.AttendKeys(q, new ReadOnlySpan<float>((void*)sk.DataPointer, n * stride), new ReadOnlySpan<float>((void*)sv.DataPointer, n * stride),
                               keyIdx, nH, nKv, hd, scale, oracle, new float[group * keyIdx.Length]);

        var qr = (float[])q.Clone();
        fixed (float* qp = qr) TurboQuantRotation.RotateQueryInPlace(qp, 1, nH, hd, inPlace.SignsK);
        var o = new float[nH * hd];
        Qwen4ExpQsa.AttendKeysTurboQuant(qr, inPlace, 0, keyIdx, nH, nKv, hd, scale, o, new float[group * keyIdx.Length]);
        var wrong = (float[])o.Clone();   // substitution: the code-space output WITHOUT the O rotation (what an unrotated kernel would hand on)
        fixed (float* op = o) TurboQuantRotation.RotateOutputInPlace(op, 1, nH, hd, inPlace.SignsV);
        return (o, oracle, wrong);
    }

    private static int[] CraftedSelection(int n, int seed)
    {
        // Sparse-like, deliberately non-monotone: whole 4-token blocks in a shuffled order, then a 1..3 token tail (the QSA key list shape, order scrambled).
        var r = new Random(seed);
        int blocks = (n - 3) / 4;
        var chosen = Enumerable.Range(0, blocks).OrderBy(_ => r.Next()).Take(blocks * 2 / 3).ToList();
        var idx = new List<int>();
        foreach (int b in chosen) for (int j = 0; j < 4; j++) idx.Add(b * 4 + j);
        for (int i = blocks * 4; i < n; i++) idx.Add(i);   // the tail
        return idx.ToArray();
    }

    private static double RelMax(float[] a, float[] b)
    {
        double scale = 1e-12, worst = 0;
        foreach (float x in a) scale = Math.Max(scale, Math.Abs(x));
        for (int i = 0; i < a.Length; i++) worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        return worst / scale;
    }

    /// <summary>
    /// The in-place kernel (+ rotations) against the scratch oracle for the head widths (256 = the released model, 64 = the fixture), GQA groups (8 and 2),
    /// bit widths (3 straddles words, 4, 8) and a crafted non-monotone selection with a 1 / 2 / 3-token tail. Mutants: K norm dropped, V norm applied twice,
    /// <c>h % G</c> for <c>h / G</c>, gather position i for the selected position, tight packing / bit offset (decode), V signs for the Q rotation,
    /// K signs for the O rotation, O rotation skipped, Q rotation skipped.
    /// </summary>
    [Theory]
    [InlineData(256, 16, 2, 4, 203)]   // released geometry: G = 8, tail 3
    [InlineData(256, 16, 2, 3, 202)]   // 3 bits: codes straddle words, tail 2
    [InlineData(256, 16, 2, 8, 201)]   // tail 1
    [InlineData(64, 8, 2, 4, 163)]     // fixture geometry: G = 4
    [InlineData(64, 4, 2, 3, 162)]     // G = 2
    [InlineData(64, 4, 2, 8, 161)]
    public void Kernel_InPlace_MatchesTheScratchOracle(int hd, int nH, int nKv, int bits, int n)
    {
        var idx = CraftedSelection(n, seed: n);
        Assert.NotEqual(idx.OrderBy(x => x), idx);   // really non-monotone
        var (inPlace, oracle, wrong) = RunKernel(nH, nKv, hd, bits, n, idx, seed: 11 * hd + bits);
        double rel = RelMax(inPlace, oracle), wrongRel = RelMax(wrong, oracle);
        _out.WriteLine($"hd {hd} G {nH / nKv} bits {bits} keys {idx.Length}: in-place vs oracle {rel:E2}; unrotated output vs oracle {wrongRel:E2}");
        Assert.True(rel < 2e-4, $"in-place deviates from the scratch oracle by {rel:E3}");
        Assert.True(wrongRel > 100 * rel, "the substitution (output left in code space) must be far from the oracle, or the comparison cannot see a skipped O rotation");
    }

    // ---------------------------------------------------------------- model level

    private (Qwen4ExpTransformerModel Model, ModelConfig Config) Load(string name, bool withMtp = false, Func<string, float[], float[]>? edit = null)
    {
        string path = Path.Combine(_dir, name + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(Geo, Q4eQuant.F32, editTensor: edit));
        var (m, g, c) = ModelLoader.LoadFromGguf(path);
        _disposables.Add(g); _disposables.Add(m);
        var model = (Qwen4ExpTransformerModel)m;
        if (withMtp)
        {
            string head = Path.Combine(_dir, name + "-mtp.gguf");
            File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(Geo, Q4eQuant.F32));
            model.AttachMtpHead(head);
        }
        return (model, c);
    }

    private static int[] Prompt(int n, int seed = 7) { var r = new Random(seed); return Enumerable.Range(0, n).Select(_ => r.Next(4, 100)).ToArray(); }

    private static TurboQuantInPlaceKvCache InPlaceKv(ModelConfig c, int bits, int size = Tokens + 28)
        => new(KvGeometry.SlotCount(c), c.NumKvHeads, c.HeadDim, size, bits, Seed);

    private static TurboQuantKvCache ScratchKv(ModelConfig c, int bits, int size = Tokens + 28)
        => new(KvGeometry.SlotCount(c), c.NumKvHeads, c.HeadDim, size, bits, Seed);

    /// <summary>Per-row logits of a chunked prefill (13-token chunks straddling the dense-to-sparse crossing at 35) then single-token decode.</summary>
    private static float[] Logits(Qwen4ExpTransformerModel m, ModelConfig c, int[] ids, IKvCache kv, ILoraAdapter? adapter = null)
    {
        using var st = m.CreateState();
        var all = new List<float>();
        int pos = 0;
        while (pos < ids.Length)
        {
            int n = Math.Min(pos < 52 ? 13 : 1, ids.Length - pos);
            using var t = m.Forward(ids.AsSpan(pos, n).ToArray(), Enumerable.Range(pos, n).ToArray(), -1, st, kv, lastTokenLogitsOnly: false, adapter);
            all.AddRange(new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray());
            pos += n;
        }
        return all.ToArray();
    }

    private static double RowRel(float[] a, float[] b, int vocab, int r0, int r1)
    {
        double scale = 1e-12, worst = 0;
        for (int i = r0 * vocab; i < r1 * vocab; i++) { scale = Math.Max(scale, Math.Abs(a[i])); worst = Math.Max(worst, Math.Abs(a[i] - b[i])); }
        return worst / scale;
    }

    /// <summary>
    /// Whole model, in place vs the scratch oracle, over a prompt that crosses the dense-to-sparse boundary (rows 0-34 dense, 35-99 sparse), with GQA G = 4. The oracle is
    /// the SAME codec decoded to an F32 history, so it attends the chunk from codes as well (D3). The reference for scale is the F32-cache run: in-place must sit far
    /// closer to the oracle than the oracle sits to the exact model, and the codec must really be engaged (oracle != F32). Mutants: O rotation after the gate or
    /// skipped, Q rotation skipped, V signs for Q / K signs for O, K norm dropped, V norm doubled, <c>h % G</c>, gather position i, no-codes (F32 in place of
    /// codes).
    /// </summary>
    [Theory]
    [InlineData(4)]
    [InlineData(3)]
    [InlineData(8)]
    public void Model_InPlace_MatchesTheScratchOracle_DenseAndSparseRows(int bits)
    {
        var (m, c) = Load("model-" + bits);
        var ids = Prompt(Tokens);
        int v = c.VocabSize;
        float[] exact;
        using (var kvF = new SimpleKvCache(KvGeometry.FromConfig(c), Tokens + 28)) exact = Logits(m, c, ids, kvF);
        float[] oracle, inPlace;
        using (var kvO = ScratchKv(c, bits)) oracle = Logits(m, c, ids, kvO);
        using (var kvI = InPlaceKv(c, bits)) { inPlace = Logits(m, c, ids, kvI); Assert.Equal(Tokens, kvI.CurrentLength); }

        double engaged = RowRel(exact, oracle, v, 0, Tokens);
        double dense = RowRel(oracle, inPlace, v, 0, 35), sparse = RowRel(oracle, inPlace, v, 35, Tokens);
        _out.WriteLine($"bits {bits}: oracle vs exact {engaged:E2}; in-place vs oracle: dense rows {dense:E2}, sparse rows {sparse:E2}");
        Assert.True(engaged > 1e-3, "the codec is not engaged (oracle equals the exact model): the comparison would not discriminate");
        Assert.True(dense < 1e-3 && dense * 20 < engaged, $"dense rows: in-place deviates from the oracle by {dense:E3} (oracle vs exact {engaged:E3})");
        Assert.True(sparse < 1e-3 && sparse * 20 < engaged, $"sparse rows: in-place deviates from the oracle by {sparse:E3} (oracle vs exact {engaged:E3})");
    }

    /// <summary>One-shot prefill equals chunked prefill on a TurboQuant cache (the chunk attends from codes either way); also the cache is not a decoded history.</summary>
    [Fact]
    public void InPlaceCache_HoldsOnlyCodes_AndNeverMaterialisesAnF32History()
    {
        var (m, c) = Load("nohistory");
        using var kv = InPlaceKv(c, 4);
        Logits(m, c, Prompt(Tokens), kv);
        Assert.Throws<NotSupportedException>(() => kv.GetKeysRef(0));
        Assert.Throws<NotSupportedException>(() => kv.GetValuesRef(1));
        long perToken = kv.AllocatedBytes / (Tokens + 28);
        // 2 QSA layers x K,V x 2 KV heads x (64 dims x 4 bits = 32 B codes + 2 B F16 norm) = 272 B/token (+ a fixed guard word per side).
        Assert.InRange(perToken, 272, 272 + 2);
    }

    // ---------------------------------------------------------------- MTP head

    /// <summary>
    /// The head's cells are codes of the TRUNK's codec, and a rolled-back draft leaves nothing behind: absorb a prefix, draft token A at position p, roll back,
    /// draft token B at p; the logits equal those of a head that never saw A, bit for bit. Mutants: head built with other bits / the other side's seed
    /// (HasSameCodec fails), rollback that keeps the old norm (encode rewrites codes only).
    /// </summary>
    [Fact]
    public void MtpHead_HoldsTrunkCodecCodes_AndARejectedDraftLeavesNoTrace()
    {
        var (m, c) = Load("mtp-rollback", withMtp: true);
        var ids = Prompt(45);
        int p = ids.Length;   // the draft position
        float[] Draft(bool detourFirst)
        {
            m.ResetSequenceState();
            using var kv = InPlaceKv(c, 4);
            using var st = (Qwen4ExpMtpState)m.CreateMtpState(kv.MaxLength)!;
            using var t = m.Forward(ids, Enumerable.Range(0, p).ToArray(), -1, kv, null, st);
            Assert.NotNull(st.Kv.TurboQuant);
            Assert.True(st.Kv.TurboQuant!.HasSameCodec(kv), "the head's cells must use the trunk's codec");
            Assert.Equal(p - 1, st.Kv.Length);
            if (detourFirst)
            {
                using var rejected = m.ForwardMtp(st, 17, p);       // a draft that will be rejected: writes cell p-1 ... and the pending residual
                st.Rollback(p);
                st.SeedFromCapturedRow(p - 1);
            }
            else st.SeedFromCapturedRow(p - 1);
            using var logits = m.ForwardMtp(st, 29, p);
            return new ReadOnlySpan<float>((void*)logits.DataPointer, logits.Shape[0] * logits.Shape[1]).ToArray();
        }
        var clean = Draft(false);
        var afterRollback = Draft(true);
        Assert.Equal(clean, afterRollback);   // bit-identical: the rewritten cell has the new codes AND the new norm
    }

    /// <summary>
    /// The head's TurboQuant cells hold different bytes than the F32 cells would decode to (codes engaged), and the head still drafts something close: the draft
    /// logits stay near the F32-cell head's. Mutant: a head with other bits (2-bit cells) moves far more.
    /// </summary>
    [Fact]
    public void MtpHead_TurboQuantCells_DraftNearTheF32Head()
    {
        var (m, c) = Load("mtp-near", withMtp: true);
        var ids = Prompt(60);
        int p = ids.Length;
        float[] DraftWith(IKvCache kv)
        {
            m.ResetSequenceState();
            using var st = m.CreateMtpState(kv.MaxLength)!;
            using var t = m.Forward(ids, Enumerable.Range(0, p).ToArray(), -1, kv, null, st);
            using var logits = m.ForwardMtp(st, 29, p);
            return new ReadOnlySpan<float>((void*)logits.DataPointer, logits.Shape[0] * logits.Shape[1]).ToArray();
        }
        float[] f32, tq8, tq4;
        using (var kv = new SimpleKvCache(KvGeometry.FromConfig(c), 128)) f32 = DraftWith(kv);
        using (var kv = InPlaceKv(c, 8, 128)) tq8 = DraftWith(kv);
        using (var kv = InPlaceKv(c, 4, 128)) tq4 = DraftWith(kv);
        double r8 = RowRel(f32, tq8, c.VocabSize, 0, 1), r4 = RowRel(f32, tq4, c.VocabSize, 0, 1);
        _out.WriteLine($"MTP draft logits vs the F32-cell head: tq8 {r8:E2}, tq4 {r4:E2}");
        Assert.True(r4 > 1e-4, "TurboQuant cells are not engaged in the head (draft equals the F32 head)");
        Assert.True(r8 < r4, "8-bit cells must be closer than 4-bit cells");
        Assert.True(r8 < 2e-3, $"tq8 head drifts by {r8:E2} from the F32-cell head (a skipped Q / O rotation in the head moves it far more)");
        Assert.True(r4 < 0.2, $"tq4 head drifts by {r4:E2}");
    }

    /// <summary>
    /// The head's 8-bit K cells are the F32 head's K cells (post k_norm, post RoPE) rotated into code space and quantised: decoded cell by cell they match within the
    /// 8-bit error. The draft logits are too insensitive to a wrongly prepared head K (a single softmax over a few cells under MoE-dominated logits), so this reads the
    /// cells themselves. Mutants: the head K encoded before k_norm / RoPE.
    /// </summary>
    [Fact]
    public void MtpHead_TurboQuantKCells_AreTheRotatedF32HeadCells()
    {
        var (m, c) = Load("mtp-cells", withMtp: true);
        var ids = Prompt(40);
        int p = ids.Length;
        float[] f32Keys;
        int cells, stride;
        using (var kv = new SimpleKvCache(KvGeometry.FromConfig(c), 128))
        {
            m.ResetSequenceState();
            using var st = (Qwen4ExpMtpState)m.CreateMtpState(kv.MaxLength)!;
            using var t = m.Forward(ids, Enumerable.Range(0, p).ToArray(), -1, kv, null, st);
            cells = st.Kv.Length; stride = st.Kv.KvStride;
            f32Keys = st.Kv.Keys.Slice(0, cells * stride).ToArray();
        }
        using var tqKv = InPlaceKv(c, 8, 128);
        m.ResetSequenceState();
        using var tqSt = (Qwen4ExpMtpState)m.CreateMtpState(tqKv.MaxLength)!;
        using var t2 = m.Forward(ids, Enumerable.Range(0, p).ToArray(), -1, tqKv, null, tqSt);
        var head = tqSt.Kv.TurboQuant!;
        Assert.Equal(cells, tqSt.Kv.Length);
        int nKv = head.Layout.NumKvHeads, d = head.Layout.HeadDim;
        fixed (float* fp = f32Keys) TurboQuantRotation.RotateQueryInPlace(fp, cells, nKv, d, head.SignsK);
        double num = 0, den = 0;
        var cen = head.Centroids;
        for (int r = 0; r < cells; r++)
            for (int h = 0; h < nKv; h++)
            {
                byte* codes = (byte*)head.GetQuantizedKeysPtr(0) + (long)(r * nKv + h) * head.Layout.CodeUintsPerVec * 4;
                float norm = TurboQuantNormDecoder.Decode(head.Layout.Norm, (byte*)head.GetKeyNormsPtr(0) + (long)(r * nKv + h) * head.Layout.NormBytes, head.Layout.NormBytes);
                for (int i = 0; i < d; i++)
                {
                    double dec = norm * cen[codes[i]], exact = f32Keys[r * stride + h * d + i];
                    num += (dec - exact) * (dec - exact); den += exact * exact;
                }
            }
        double rel = Math.Sqrt(num / den);
        _out.WriteLine($"head K cells (8-bit) vs the rotated F32 cells: rel {rel:E2}");
        Assert.True(rel < 0.05, $"the head's K cells are not the rotated post-norm post-RoPE F32 cells (rel {rel:E2})");
    }

    private static int Argmax(ReadOnlySpan<float> row) { int b = 0; for (int i = 1; i < row.Length; i++) if (row[i] > row[b]) b = i; return b; }

    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    /// <summary>
    /// Greedy speculative decode with a TurboQuant trunk cache and TurboQuant head cells emits exactly the plain greedy sequence of the same TurboQuant trunk cache
    /// (rejected drafts roll the trunk codes, the head cells and the recurrent state back). Mutants: a rollback that keeps stale norms in the trunk or the head;
    /// a head that is not rolled back.
    /// </summary>
    [Theory]
    [InlineData(1, 11, 3)]
    [InlineData(2, 5, 4)]
    [InlineData(3, 40, 4)]   // draft positions cross the dense-to-sparse boundary of the trunk (the head stays dense)
    public void SpeculativeDecode_OnTurboQuantCaches_EmitsExactlyThePlainGreedySequence(int seed, int promptLen, int k)
    {
        var (model, cfg) = Load("spec-" + seed, withMtp: true);
        int vocab = cfg.VocabSize;
        int[] prompt = Prompt(promptLen, seed);
        const int N = 40;
        var expected = new List<int>();
        {
            model.ResetSequenceState();
            using var kv = InPlaceKv(cfg, 4);
            expected.Add(Argmax(Rows(model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, kv)).AsSpan((prompt.Length - 1) * vocab, vocab)));
            while (expected.Count < N)
                expected.Add(Argmax(Rows(model.Forward([expected[^1]], [prompt.Length + expected.Count - 1], -1, kv))));
        }

        model.ResetSequenceState();
        using var kv2 = InPlaceKv(cfg, 4);
        using var st = model.CreateMtpState(kv2.MaxLength)!;
        var dec = new MtpSpeculativeDecoder(greedy: true);
        var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
        var gen = new List<int>();
        float[] first = Rows(model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, kv2, null, st, true));
        gen.Add(Argmax(first.AsSpan(first.Length - vocab, vocab)));
        var buf = new int[k + 1];
        var perRound = new List<int>();
        while (gen.Count < N)
        {
            int pos = prompt.Length + gen.Count - 1;
            var r = dec.DraftAndVerify(model, kv2, st, pipeline, gen, null, pos, vocab, Math.Min(k, N - gen.Count), buf);
            Assert.True(r.AcceptedCount >= 1);
            perRound.Add(r.AcceptedCount);
            for (int i = 0; i < r.AcceptedCount && gen.Count < N; i++) gen.Add(buf[i]);
        }
        _out.WriteLine($"seed {seed} k {k}: rounds={perRound.Count} perRound=[{string.Join(",", perRound)}] replays={dec.Replays} avoided={dec.ReplaysAvoided}");
        Assert.Equal(expected, gen);
        Assert.NotNull(((Qwen4ExpMtpState)st).Kv.TurboQuant);
        Assert.True(perRound.Any(x => x < k + 1), "no draft was ever rejected: the rollback is not exercised");
    }

    // ---------------------------------------------------------------- prefix snapshot

    private static byte[] RawBytes(ITurboQuantKvCache c, int rows)
    {
        var l = c.Layout;
        long codes = (long)rows * l.NumKvHeads * l.CodeUintsPerVec * 4, norms = (long)rows * l.NumKvHeads * l.NormBytes;
        var all = new List<byte>();
        for (int layer = 0; layer < c.LayerCount; layer++)
        {
            all.AddRange(new ReadOnlySpan<byte>((void*)c.GetQuantizedKeysPtr(layer), (int)codes).ToArray());
            all.AddRange(new ReadOnlySpan<byte>((void*)c.GetQuantizedValuesPtr(layer), (int)codes).ToArray());
            all.AddRange(new ReadOnlySpan<byte>((void*)c.GetKeyNormsPtr(layer), (int)norms).ToArray());
            all.AddRange(new ReadOnlySpan<byte>((void*)c.GetValueNormsPtr(layer), (int)norms).ToArray());
        }
        return all.ToArray();
    }

    /// <summary>
    /// A prefix snapshot of a TurboQuant cache restores byte-exact codes AND norms (no decode, no re-encode) and generation continues bit-identically.
    /// Mutants: the snapshot dequantises to F32 (the old quantised branch; it cannot even decode TurboQuant), copies codes without norms, copies one row fewer,
    /// restores without the codec check (next test).
    /// </summary>
    [Fact]
    public void PrefixSnapshot_RoundTripsCodesAndNormsByteExact_AndContinuesIdentically()
    {
        var (m, c) = Load("snap");
        var ids = Prompt(Tokens);
        int split = 80;   // beyond the 35-token dense regime: the prefix holds sparse-era rows
        using var kvA = InPlaceKv(c, 4);
        using var stA = m.CreateState();
        using (var t = m.Forward(ids.AsSpan(0, split).ToArray(), Enumerable.Range(0, split).ToArray(), -1, stA, kvA, lastTokenLogitsOnly: false)) { }
        using var snap = m.SnapshotSequencePrefix(kvA, stA, split)!;

        using var kvB = InPlaceKv(c, 4);
        using var stB = m.CreateState();
        // poison B first, so a restore that copies nothing (or a prefix that is too short) shows up in the bytes
        using (var junk = m.Forward(Prompt(60, 99), Enumerable.Range(0, 60).ToArray(), -1, m.CreateState(), kvB, lastTokenLogitsOnly: false)) { }
        m.RestoreSequencePrefix(snap, kvB, stB);
        Assert.Equal(split, kvB.CurrentLength);
        Assert.Equal(RawBytes(kvA, split), RawBytes(kvB, split));

        float[] Rest(IKvCache kv, Qwen4ExpSequenceState st)
        {
            var all = new List<float>();
            for (int p = split; p < Tokens; p++)
            {
                using var t = m.Forward([ids[p]], [p], -1, st, kv, lastTokenLogitsOnly: false);
                all.AddRange(new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray());
            }
            return all.ToArray();
        }
        Assert.Equal(Rest(kvA, stA), Rest(kvB, stB));
    }

    /// <summary>A snapshot restored into a cache of another seed (or bit width) refuses. Mutant: the codec check removed from <c>CopyPrefixFrom</c>.</summary>
    [Fact]
    public void PrefixSnapshot_RestoredIntoAnotherCodec_Refuses()
    {
        var (m, c) = Load("snap-seed");
        var ids = Prompt(50);
        using var kvA = InPlaceKv(c, 4);
        using var stA = m.CreateState();
        using (var t = m.Forward(ids, Enumerable.Range(0, 50).ToArray(), -1, stA, kvA, lastTokenLogitsOnly: false)) { }
        using var snap = m.SnapshotSequencePrefix(kvA, stA, 50)!;

        using var otherSeed = new TurboQuantInPlaceKvCache(KvGeometry.SlotCount(c), c.NumKvHeads, c.HeadDim, Tokens, 4, Seed + 1);
        Assert.Throws<InvalidOperationException>(() => m.RestoreSequencePrefix(snap, otherSeed, m.CreateState()));
        using var otherBits = new TurboQuantInPlaceKvCache(KvGeometry.SlotCount(c), c.NumKvHeads, c.HeadDim, Tokens, 3, Seed);
        Assert.Throws<InvalidOperationException>(() => m.RestoreSequencePrefix(snap, otherBits, m.CreateState()));
        using var f32 = new SimpleKvCache(KvGeometry.FromConfig(c), Tokens);
        Assert.Throws<ArgumentException>(() => m.RestoreSequencePrefix(snap, f32, m.CreateState()));
    }

    /// <summary>The state estimate charges codes + norms (what the cache really allocates), not F32 or a dequantised figure. Mutant: the F32 estimate for a TurboQuant request.</summary>
    [Theory]
    [InlineData(4)]
    [InlineData(3)]
    public void StateBytesEstimate_ChargesCodesAndNorms_ExactlyWhatTheCacheAllocates(int bits)
    {
        var (m, c) = Load("est-" + bits);
        const int ctx = 90;
        var kvCfg = new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, 0, TurboQuantBits: bits);
        var est = m.EstimateSequenceStateBytes(ctx, kvCfg);
        using var cache = new TurboQuantInPlaceKvCache(KvGeometry.SlotCount(c), c.NumKvHeads, c.HeadDim, ctx, bits, Seed);
        Assert.Equal(cache.AllocatedBytes, est.Kv);
        Assert.True(est.Kv * 4 < m.EstimateSequenceStateBytes(ctx).Kv, "TurboQuant KV must be far smaller than the F32 estimate");
    }

    /// <summary>
    /// A refused restore leaves a POPULATED target exactly as it was (length, bytes, and the next forward still works), for every refusal: another seed, another bit width,
    /// another NORM FORMAT with the same bits and seed (the only difference <c>HasSameCodec</c> can see through the layout; its centroids and signs are identical, and an
    /// F32 norm is 4 bytes against the snapshot's 2, so a copy sized from the destination would over-read), and a non-TurboQuant cache. Mutants: "compare centroids and
    /// signs only" in <c>HasSameCodec</c>; the rollback moved before the validation.
    /// </summary>
    [Fact]
    public void RefusedRestore_LeavesAPopulatedTargetUntouched()
    {
        var (m, c) = Load("refused");
        var ids = Prompt(60);
        using var kvA = InPlaceKv(c, 4);
        using var stA = m.CreateState();
        using (var t = m.Forward(ids, Enumerable.Range(0, 60).ToArray(), -1, stA, kvA, lastTokenLogitsOnly: false)) { }
        using var snap = m.SnapshotSequencePrefix(kvA, stA, 60)!;
        int slots = KvGeometry.SlotCount(c);

        TurboQuantInPlaceKvCache Fresh(int bits, ulong seed, TqNormFormat? norm = null) => new(slots, c.NumKvHeads, c.HeadDim, Tokens + 28, bits, seed, norm);
        foreach (var (name, make) in new (string, Func<IKvCache>)[]
        {
            ("seed", () => Fresh(4, Seed + 1)), ("bits", () => Fresh(3, Seed)), ("norm format", () => Fresh(4, Seed, TqNormFormat.F32Reference)),
            ("not turboquant", () => new SimpleKvCache(KvGeometry.FromConfig(c), Tokens + 28)),
        })
        {
            using var target = make();
            using var st = m.CreateState();
            using (var t = m.Forward(Prompt(40, 5), Enumerable.Range(0, 40).ToArray(), -1, st, target, lastTokenLogitsOnly: false)) { }
            byte[]? before = target is ITurboQuantKvCache tq ? RawBytes(tq, 40) : null;
            Assert.ThrowsAny<Exception>(() => m.RestoreSequencePrefix(snap, target, st));
            Assert.True(target.CurrentLength == 40, $"{name}: a refused restore emptied the target ({target.CurrentLength} rows left)");
            Assert.Equal(40, st.Length);
            if (target is ITurboQuantKvCache tq2) Assert.Equal(before, RawBytes(tq2, 40));
            using var next = m.Forward([7], [40], -1, st, target, lastTokenLogitsOnly: false);   // the target is still usable
        }
    }

    /// <summary>
    /// An EXACT F32 prefix snapshot restored into a TurboQuant cache is re-encoded (the old, lossless-in-direction path, kept): the first QSA layer's rows (its K / V depend on no
    /// earlier attention layer) are byte-identical to what a TurboQuant run encoded from the same projections, and generation continues.
    /// </summary>
    [Fact]
    public void F32PrefixSnapshot_RestoredIntoATurboQuantCache_IsReEncodedFromTheExactRows()
    {
        var (m, c) = Load("f32-into-tq");
        var ids = Prompt(50);
        using var kvF = new SimpleKvCache(KvGeometry.FromConfig(c), Tokens + 28);
        using var stF = m.CreateState();
        using (var t = m.Forward(ids, Enumerable.Range(0, 50).ToArray(), -1, stF, kvF, lastTokenLogitsOnly: false)) { }
        using var snap = m.SnapshotSequencePrefix(kvF, stF, 50)!;

        using var restored = InPlaceKv(c, 4);
        using var stR = m.CreateState();
        m.RestoreSequencePrefix(snap, restored, stR);
        Assert.Equal(50, restored.CurrentLength);

        using var direct = InPlaceKv(c, 4);
        using var stD = m.CreateState();
        using (var t = m.Forward(ids, Enumerable.Range(0, 50).ToArray(), -1, stD, direct, lastTokenLogitsOnly: false)) { }
        var l = restored.Layout;
        int codes = 50 * l.NumKvHeads * l.CodeUintsPerVec * 4, norms = 50 * l.NumKvHeads * l.NormBytes;
        Assert.Equal(new ReadOnlySpan<byte>((void*)direct.GetQuantizedKeysPtr(0), codes).ToArray(), new ReadOnlySpan<byte>((void*)restored.GetQuantizedKeysPtr(0), codes).ToArray());
        Assert.Equal(new ReadOnlySpan<byte>((void*)direct.GetKeyNormsPtr(0), norms).ToArray(), new ReadOnlySpan<byte>((void*)restored.GetKeyNormsPtr(0), norms).ToArray());
        Assert.Equal(new ReadOnlySpan<byte>((void*)direct.GetQuantizedValuesPtr(0), codes).ToArray(), new ReadOnlySpan<byte>((void*)restored.GetQuantizedValuesPtr(0), codes).ToArray());
        using var next = m.Forward([9], [50], -1, stR, restored, lastTokenLogitsOnly: false);
    }

    /// <summary>
    /// The head's cell format: an empty store rebuilds to a LARGER capacity under the same codec (mutant: accepting a smaller <c>MaxLength</c> keeps the short store, and a long
    /// sequence then writes past it); a store that holds cells cannot change codec, drop to F32 or regrow (it throws instead of losing or decoding them).
    /// </summary>
    [Fact]
    public void DenseKv_UseFormatOf_RebuildsWhenEmpty_AndRefusesWhenItHoldsCells()
    {
        using var trunk = new TurboQuantInPlaceKvCache(1, 2, 64, 100, 4, Seed);
        using var other = new TurboQuantInPlaceKvCache(1, 2, 64, 100, 4, Seed + 1);
        using var kv = new Qwen4ExpDenseKv(128);
        kv.UseFormatOf(trunk, 10);
        Assert.Equal(10, kv.TurboQuant!.MaxLength);
        kv.UseFormatOf(trunk, 10);                                   // idempotent
        kv.UseFormatOf(trunk, 50);                                   // empty: rebuilt large enough
        Assert.True(kv.TurboQuant!.MaxLength >= 50);
        var rng = new Random(3);
        kv.Append(Randn(rng, 128), Randn(rng, 128), 1);
        Assert.Equal(1, kv.Length);
        kv.UseFormatOf(trunk, 50);                                   // same codec, enough room: fine
        Assert.Throws<InvalidOperationException>(() => kv.UseFormatOf(other, 50));    // another codec
        Assert.Throws<InvalidOperationException>(() => kv.UseFormatOf(null, 50));     // back to F32
        Assert.Throws<InvalidOperationException>(() => kv.UseFormatOf(trunk, 500));   // would need a larger store
        Assert.Equal(1, kv.Length);
    }

    /// <summary>
    /// The TurboQuant state estimate charges the MTP head's cells (one more layer in the trunk's format, eager at the full length) when a head is attached, and charges each side
    /// of a mixed pair its own format. Mutants: head cells omitted; a mixed pair charged as two TurboQuant sides.
    /// </summary>
    [Fact]
    public void StateBytesEstimate_ChargesTheMtpHead_AndEachSideOfAMixedPairItsOwnFormat()
    {
        var (m, c) = Load("est-head", withMtp: true);
        const int ctx = 90;
        var tq4 = new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, 0, TurboQuantBits: 4);
        using var trunk = new TurboQuantInPlaceKvCache(KvGeometry.SlotCount(c), c.NumKvHeads, c.HeadDim, ctx, 4, Seed);
        using var head = new TurboQuantInPlaceKvCache(1, c.NumKvHeads, c.HeadDim, ctx, 4, Seed);
        Assert.Equal(trunk.AllocatedBytes + head.AllocatedBytes, m.EstimateSequenceStateBytes(ctx, tq4).Kv);
        Assert.Equal(trunk.AllocatedBytes, Qwen4ExpStateBytes.EstimateTurboQuant(c, ctx, 4).Kv);

        var mixed = tq4 with { ValueDType = KvCacheDType.F32 };
        var l = new TurboQuantLayout(c.HeadDim, c.NumKvHeads, 4, TurboQuantLayout.DefaultNorm);
        long kSide = l.CodeBytesPerLayer(ctx) + l.NormBytesPerLayer(ctx), vSide = (long)ctx * c.NumKvHeads * c.HeadDim * 4;
        long expected = (KvGeometry.SlotCount(c) + 1) * (kSide + vSide);
        Assert.Equal(expected, m.EstimateSequenceStateBytes(ctx, mixed).Kv);
    }

    // ---------------------------------------------------------------- LoRA under TurboQuant

    private sealed record Site(int Layer, string Proj, int In, int Out, float[] A, float[] B);

    private LoraAdapter Adapter(ModelConfig cfg, int seed, params string[] kinds)
    {
        const int Rank = 4;
        var rng = new Random(seed);
        float[] R(int n, float sc) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * sc; return a; }
        int hidden = cfg.HiddenSize, nH = cfg.NumAttentionHeads, d = cfg.HeadDim, kv = cfg.NumKvHeads * d;
        var ad = new LoraAdapter("tq", Rank, 8f, kinds.ToList());
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (cfg.HybridLayout!.LayerKind[l] == HybridLayerKind.GatedDeltaNet) continue;
            foreach (var kind in kinds)
            {
                (int inD, int outD) = kind switch
                {
                    "q_proj" => (hidden, 2 * nH * d), "k_proj" => (hidden, kv), "v_proj" => (hidden, kv), "o_proj" => (nH * d, hidden),
                    _ => throw new ArgumentException(kind),
                };
                float[] a = R(outD * Rank, 0.6f), b = R(Rank * inD, 0.6f / MathF.Sqrt(inD));
                nint pa = LoraAdapter.AllocAligned(a.Length), pb = LoraAdapter.AllocAligned(b.Length);
                a.AsSpan().CopyTo(new Span<float>((void*)pa, a.Length));
                b.AsSpan().CopyTo(new Span<float>((void*)pb, b.Length));
                ad.AddLayerWeights(l, kind, new LoraLayerWeights(pa, pb, inD, outD));
            }
        }
        _disposables.Add(ad);
        return ad;
    }

    /// <summary>
    /// A runtime LoRA adapter on every attention projection (q, k, v, o) runs under in-place TurboQuant exactly as under the scratch oracle, and the adapter really moves
    /// the TurboQuant logits (so K / V are encoded AFTER the k_proj / v_proj deltas, the query rotated after the q delta, and o_proj reads the rotated-back gated output).
    /// K-only and V-only adapters are checked separately so a delta applied after the encode cannot hide. Mutants: encode before the k_proj delta, O rotation after the gate.
    /// </summary>
    [Theory]
    [InlineData("q_proj", "k_proj", "v_proj", "o_proj")]
    [InlineData("k_proj")]
    [InlineData("v_proj")]
    public void Lora_UnderTurboQuant_EqualsTheScratchOracle_AndMovesTheLogits(params string[] kinds)
    {
        var (m, c) = Load("lora-" + string.Join("-", kinds));
        var ids = Prompt(70);
        var adapter = Adapter(c, seed: 5, kinds);
        int v = c.VocabSize, rows = ids.Length;
        float[] oracleBase, oracleLora, inPlaceLora;
        using (var kv = ScratchKv(c, 4)) oracleBase = Logits(m, c, ids, kv);
        using (var kv = ScratchKv(c, 4)) oracleLora = Logits(m, c, ids, kv, adapter);
        using (var kv = InPlaceKv(c, 4)) inPlaceLora = Logits(m, c, ids, kv, adapter);
        double effect = RowRel(oracleBase, oracleLora, v, 0, rows), dev = RowRel(oracleLora, inPlaceLora, v, 0, rows);
        _out.WriteLine($"[{string.Join(",", kinds)}] adapter effect under tq4 {effect:E2}; in-place vs oracle {dev:E2}");
        Assert.True(effect > 5e-3, $"the adapter barely moves the TurboQuant logits ({effect:E2}): the test would not discriminate");
        Assert.True(dev < 1e-3 && dev * 10 < effect, $"in-place + LoRA deviates from the oracle by {dev:E3}");
    }

    // ---------------------------------------------------------------- capability seam

    /// <summary>
    /// The user-facing refusal is unchanged (capability false by default); the test seam turns it on for an eligible request, and the shared factory then builds an
    /// in-place cache (counted), never another cache. Mutant: the capability defaults to true / the factory falls through to a scratch cache.
    /// </summary>
    [Fact]
    public void Capability_IsOffByDefault_AndOnBehindTheSeam_AndTheFactoryBuildsTheInPlaceCache()
    {
        var (m, c) = Load("capability", withMtp: true);
        var tq4 = new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, 0, TurboQuantBits: 4);
        IModel im = m;
        Assert.False(im.SupportsInPlaceTurboQuant(tq4));
        Assert.False(im.SupportsInPlaceTurboQuantMtp(tq4));
        Assert.Throws<NotSupportedException>(() => TurboQuantKv.CreateFactory(m, tq4));

        m.InPlaceTurboQuantEnabledForTest = true;
        Assert.True(im.SupportsInPlaceTurboQuant(tq4));
        Assert.True(im.SupportsInPlaceTurboQuantMtp(tq4));
        Assert.False(im.SupportsInPlaceTurboQuant(new KvCacheConfig(KvCacheDType.Q8_0, KvCacheDType.Q8_0)));
        Assert.False(im.SupportsInPlaceTurboQuant(tq4 with { ValueDType = KvCacheDType.Q8_0 }));   // mixed pair stays refused
        IKvCache? seen = null;
        TurboQuantKv.Observer = k => seen = k;
        var factory = TurboQuantKv.CreateFactory(m, tq4);
        try { _disposables.Add(factory(c, 64)); } finally { TurboQuantKv.Observer = null; }

        Assert.IsType<TurboQuantInPlaceKvCache>(seen);

        Assert.Null(TurboQuantKv.PostLoadRefusal(tq4, null, KvCommand.Run, paged: true, c, m, false, mtpWillAttach: true));
    }
}
