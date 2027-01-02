using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Engine.KvCache.Codecs;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2299 S2: the Qwen4-Exp CUDA host keeps K/V in pages that are allocated when a forward reaches them and admitted one by one. Kernel tests launch the real gather kernels over a
/// page table of separate allocations and require the output of the one-page table bit for bit (and the test-only page-index mutant to move it); model tests run the fixture with
/// 16-position pages against the contiguous mode (one page of the whole window: the old layout) for every K/V format: chunked prefill, decode, rollback across a page boundary, lazy
/// growth, admission. The MTP head's cells are a separate store and not paged.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4ExpPagedKvTests(ITestOutputHelper output) : IDisposable
{
    private readonly List<IDisposable> _d = [];
    private readonly List<nint> _allocs = [];

    public void Dispose()
    {
        for (int i = _d.Count - 1; i >= 0; i--) _d[i].Dispose();
        foreach (nint p in _allocs) CudaDriverApi.cuMemFree_v2(p);
    }

    private nint Alloc(long bytes) { CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)Math.Max(bytes, 8)).ThrowOnError(); _allocs.Add(p); return p; }

    private nint Upload<T>(T[] data) where T : unmanaged
    {
        nint p = Alloc(data.Length * sizeof(T));
        fixed (T* s = data) CudaDriverApi.cuMemcpyHtoD_v2(p, (nint)s, (nuint)(data.Length * sizeof(T))).ThrowOnError();
        return p;
    }

    /// <summary>
    /// A device table over <paramref name="all"/> (<paramref name="len"/> rows of <paramref name="rowBytes"/>): one page of every row when <paramref name="pageTokens"/> is 0, else
    /// separate allocations of <paramref name="pageTokens"/> rows each (the last one rounded up to a whole page, as the host allocates it).
    /// </summary>
    private nint Table(byte[] all, long rowBytes, int len, int pageTokens)
    {
        int per = pageTokens == 0 ? len : pageTokens, pages = (len + per - 1) / per;
        var entries = new ulong[pages];
        for (int p = 0; p < pages; p++)
        {
            long bytes = per * rowBytes;
            nint page = Alloc(bytes + 4);
            CudaDriverApi.cuMemsetD8_v2(page, 0, (nuint)(bytes + 4)).ThrowOnError();
            long from = (long)p * per * rowBytes, n = Math.Min(bytes, all.Length - from);
            fixed (byte* s = &all[from]) CudaDriverApi.cuMemcpyHtoD_v2(page, (nint)s, (nuint)n).ThrowOnError();
            entries[p] = (ulong)page;
        }
        return Upload(entries);
    }

    private static void LoadMutantPtx(CudaKernels k)
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx_test"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx_test") })
        {
            string f = Path.Combine(Path.GetFullPath(d), "qwen4exp_mutants.ptx");
            if (File.Exists(f)) { k.LoadQwen4ExpTestMutants(f); return; }
        }
        throw new Xunit.Sdk.XunitException("ptx_test/qwen4exp_mutants.ptx not found: the page-index mutant cannot launch.");
    }

    private static byte[] Bytes<T>(T[] a) where T : unmanaged { var b = new byte[a.Length * sizeof(T)]; Buffer.BlockCopy(a, 0, b, 0, b.Length); return b; }

    private static float[] Out(nint dev, int n) { var h = new float[n]; fixed (float* p = h) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dev, (nuint)(n * 4)).ThrowOnError(); return h; }

    private static int Differing(float[] a, float[] b) { int n = 0; for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) n++; return n; }

    // ───────────────────────── kernel level ─────────────────────────

    /// <summary>
    /// The grouped and scalar TurboQuant gathers over 16-position pages are bit-identical to the same codes in one page. The shuffled block selection puts keys on both sides of every
    /// page edge. The page-index mutant (the last row of every page read from the NEXT page) moves the output on pages and is inert on the one-page table (the control arm: it only
    /// acts at a page edge, so a difference on pages is the edge and not the fixture).
    /// </summary>
    [SkippableTheory]
    [InlineData(4, 64, 8, 2)]
    [InlineData(8, 256, 16, 2)]
    public void Tq_gather_over_pages_equals_one_page_and_the_page_index_mutant_dies(int bits, int D, int NH, int NKv)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var ctx = CudaContext.Create(0); var stream = CudaStream.Create(); var k = new CudaKernels(ptx);
        _d.Add(ctx); _d.Add(stream); _d.Add(k);
        Skip.IfNot(k.HasQwen4ExpTq && k.HasQwen4ExpGqaTq(bits, D), "TurboQuant / grouped kernels not loaded");
        LoadMutantPtx(k);
        const int Bs = 4, Budget = 8, Len = 128, PS = 16, Shift = 4;
        int cuv = new TurboQuantLayout(D, NKv, bits, TqNormFormat.F16).CodeUintsPerVec;
        var rng = new Random(11);
        uint[] Words(int n) { var w = new uint[n]; for (int i = 0; i < n; i++) w[i] = (uint)rng.NextInt64(); return w; }
        var kw = Words(Len * NKv * cuv); var vw = Words(Len * NKv * cuv);
        var kn = new ushort[Len * NKv]; var vn = new ushort[Len * NKv];
        for (int i = 0; i < kn.Length; i++) { kn[i] = BitConverter.HalfToUInt16Bits((Half)(0.25f + 3f * (float)rng.NextDouble())); vn[i] = BitConverter.HalfToUInt16Bits((Half)(0.25f + 3f * (float)rng.NextDouble())); }
        var cen = new float[1 << bits]; for (int i = 0; i < cen.Length; i++) cen[i] = (float)(rng.NextDouble() - 0.5) * 0.2f;
        int[] positions = [60, 90, 101, 127];
        int rows = positions.Length;
        var q = new float[rows * NH * D]; for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() - 0.5);
        var sel = new int[rows * Budget];
        for (int r = 0; r < rows; r++)
        {
            var pool = Enumerable.Range(0, (positions[r] + 1) / Bs).OrderBy(_ => rng.Next()).Take(Budget).ToArray();
            Array.Copy(pool, 0, sel, r * Budget, Budget);
        }
        nint dq = Upload(q), dc = Upload(cen), ds = Upload(sel), dp = Upload(positions);
        nint dout = Alloc((long)rows * NH * D * 4);
        long codeRow = (long)NKv * cuv * 4, normRow = NKv * 2L;
        float[] Run(int pageTokens, bool grouped, int mutant)
        {
            nint tkc = Table(Bytes(kw), codeRow, Len, pageTokens), tvc = Table(Bytes(vw), codeRow, Len, pageTokens);
            nint tkn = Table(Bytes(kn), normRow, Len, pageTokens), tvn = Table(Bytes(vn), normRow, Len, pageTokens);
            int shift = pageTokens == 0 ? Q4ePageTables.SingleShift : Shift;
            CudaDriverApi.cuMemsetD8_v2(dout, 0, (nuint)((long)rows * NH * D * 4)).ThrowOnError();
            if (grouped) k.LaunchQ4eQsaAttentionGqaTq(dq, tkc, tvc, tkn, tvn, dc, ds, dp, dout, 0, rows, NH, NKv, D, Bs, Budget, 1f / MathF.Sqrt(D), bits, cuv, mutant, shift, stream.Handle);
            else k.LaunchQ4eQsaAttentionTq(dq, tkc, tvc, tkn, tvn, dc, ds, dp, dout, 0, rows, NH, NKv, D, Bs, Budget, 1f / MathF.Sqrt(D), bits, cuv, mutant, shift, stream.Handle);
            stream.Synchronize();
            return Out(dout, rows * NH * D);
        }
        foreach (bool grouped in new[] { true, false })
        {
            var one = Run(0, grouped, 0);
            Assert.Contains(one, x => x != 0f);
            int diff = Differing(one, Run(PS, grouped, 0));
            output.WriteLine($"tq{bits} d{D} {(grouped ? "grouped" : "scalar")}: {diff} of {one.Length} values differ between 16-position pages and one page");
            Assert.Equal(0, diff);
        }
        var prod = Run(PS, true, 0);
        int mutantOnPages = Differing(prod, Run(PS, true, 6)), mutantOnOnePage = Differing(prod, Run(0, true, 6));
        output.WriteLine($"page-index mutant: {mutantOnPages} values differ on pages, {mutantOnOnePage} on one page");
        Assert.True(mutantOnPages > 0, "the page-index mutant did not change the output on pages");
        Assert.Equal(0, mutantOnOnePage);
    }

    /// <summary>The F16 grouped gather (head_dim 256) and the F16 / Q8_0 scalar gathers over pages equal the one-page table bit for bit.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Fp_and_q8_gather_over_pages_equals_one_page(bool q8)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var ctx = CudaContext.Create(0); var stream = CudaStream.Create(); var k = new CudaKernels(ptx);
        _d.Add(ctx); _d.Add(stream); _d.Add(k);
        Skip.IfNot(k.HasQwen4ExpQsaGqa && k.HasQwen4ExpQ8Kv, "grouped / Q8_0 kernels not loaded");
        const int D = 256, NH = 16, NKv = 2, Bs = 4, Budget = 8, Len = 128, PS = 16, Shift = 4;
        var rng = new Random(13);
        int kvElems = NKv * D;
        long rowBytes = q8 ? CudaKernels.Q8KvRowBytes(kvElems) : kvElems * 2L;
        byte[] Rows(int seed)
        {
            var r = new Random(seed); var b = new byte[Len * rowBytes];
            if (!q8) for (int i = 0; i < Len * kvElems; i++) BitConverter.TryWriteBytes(b.AsSpan(i * 2), (Half)(float)(r.NextDouble() * 2 - 1));
            else for (long blk = 0; blk < (long)Len * kvElems / 32; blk++)
            {
                BitConverter.TryWriteBytes(b.AsSpan((int)(blk * 34)), (Half)(0.01f + 0.02f * (float)r.NextDouble()));
                for (int i = 0; i < 32; i++) b[blk * 34 + 2 + i] = (byte)(sbyte)r.Next(-127, 128);
            }
            return b;
        }
        byte[] kb = Rows(1), vb = Rows(2);
        int[] positions = [60, 90, 101, 127];
        int rows = positions.Length;
        var qh = new float[rows * NH * D]; for (int i = 0; i < qh.Length; i++) qh[i] = (float)(rng.NextDouble() - 0.5);
        var sel = new int[rows * Budget];
        for (int r = 0; r < rows; r++)
        {
            var pool = Enumerable.Range(0, (positions[r] + 1) / Bs).OrderBy(_ => rng.Next()).Take(Budget).ToArray();
            Array.Copy(pool, 0, sel, r * Budget, Budget);
        }
        nint dq = Upload(qh), ds = Upload(sel), dp = Upload(positions), dout = Alloc((long)rows * NH * D * 4);
        int maxKeys = positions.Max(p => CudaQwen3MoeHybridTransformerModel.Q4QsaKeyCount(p, Bs, Budget));
        nint part = Alloc(CudaKernels.Qwen4ExpGqaPartialBytes(rows, NH, CudaKernels.Qwen4ExpGqaSplits(rows, NKv, maxKeys)));
        float[] Run(int pageTokens, bool grouped)
        {
            nint tk = Table(kb, rowBytes, Len, pageTokens), tv = Table(vb, rowBytes, Len, pageTokens);
            int shift = pageTokens == 0 ? Q4ePageTables.SingleShift : Shift;
            CudaDriverApi.cuMemsetD8_v2(dout, 0, (nuint)((long)rows * NH * D * 4)).ThrowOnError();
            if (q8) k.LaunchQ4eQsaAttentionQ8(dq, tk, tv, ds, dp, dout, 0, rows, NH, NKv, D, Bs, Budget, 1f / MathF.Sqrt(D), 0, shift, stream.Handle);
            else if (grouped) k.LaunchQ4eQsaAttentionGqa(dq, tk, tv, ds, dp, dout, part, 0, rows, NH, NKv, D, Bs, Budget, 1f / MathF.Sqrt(D), maxKeys, shift, stream.Handle);
            else k.LaunchQ4eQsaAttention(dq, tk, tv, ds, dp, dout, 0, rows, NH, NKv, D, Bs, Budget, 1f / MathF.Sqrt(D), shift, stream.Handle);
            stream.Synchronize();
            return Out(dout, rows * NH * D);
        }
        foreach (bool grouped in q8 ? new[] { false } : new[] { false, true })
        {
            var one = Run(0, grouped);
            Assert.Contains(one, x => x != 0f);
            int diff = Differing(one, Run(PS, grouped));
            output.WriteLine($"{(q8 ? "q8_0" : "f16")} {(grouped ? "grouped" : "scalar")}: {diff} of {one.Length} values differ between 16-position pages and one page");
            Assert.Equal(0, diff);
        }
    }

    // ───────────────────────── model level ─────────────────────────

    private static byte[] Fixture() => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.TqQsa, Q4eQuant.F32);
    private const int Window = 200;
    private static KvCacheConfig Tq(int bits) => new(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: bits);

    private CudaQwen3MoeHybridTransformerModel Load(Q4eCudaRig rig, string ptx, string kv, int pageTokens)
    {
        var m = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var g);
        _d.Add(g); _d.Add(m);
        if (kv == "q8_0") m.ConfigureKvStorage(true);
        else if (kv.StartsWith("tq"))
        {
            var cfg = Tq(int.Parse(kv[2..]));
            Skip.IfNot(m.CanRunTurboQuantKv(cfg), "TurboQuant kernels not loaded");
            m.ConfigureKvStorageTurboQuant(cfg);
        }
        m.Q4ePageTokens = pageTokens;
        return m;
    }

    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    /// <summary>
    /// Chunked prefill (13-token chunks across the dense-to-sparse crossing at 131 and several page edges), single-token decode, a verify of 16 rows that crosses the page edge at 160
    /// and is rolled back to 150 (recurrent state restored), the same span rewritten with other tokens, and decode on. Every row's logits.
    /// </summary>
    private static List<float[]> Scenario(CudaQwen3MoeHybridTransformerModel m, int vocab, int capacity, Action<int>? after = null)
    {
        var ids = VulkanQwen4ExpParityTests.Ids(260, vocab, seed: 9);
        var kv = m.CreateKvCache(capacity);
        var got = new List<float[]>();
        int at = 0;
        void Step(int n, int from)
        {
            if (at + n > kv.MaxLength) Assert.True(kv.TryGrowTo(Window), "the handle could not grow");
            got.Add(Rows(m.Forward(ids.AsSpan(from, n).ToArray(), Enumerable.Range(at, n).ToArray(), -1, kv, null)));
            at += n;
            after?.Invoke(at);
        }
        while (at < 144) Step(Math.Min(13, 144 - at), at);
        for (int i = 0; i < 6; i++) Step(1, at);
        var ckpt = ((IModel)m).CheckpointRecurrentState();
        Step(16, 200);   // a verify that crosses the page edge at 160
        ((IModel)m).RestoreRecurrentState(ckpt);
        kv.Rollback(150); at = 150;
        Step(12, 216);   // the span rewritten with other tokens (150..161)
        for (int i = 0; i < 20; i++) Step(1, at);
        return got;
    }

    /// <summary>
    /// 16-position pages give bit-identical logits to the contiguous cache in every K/V format: prefill, decode, a rollback across a page edge, and a cache that starts small and is
    /// grown lazily past several pages. The pages are allocated on demand (not the whole window), and both runs really ran the format they claim.
    /// </summary>
    [SkippableTheory]
    [InlineData("f16")]
    [InlineData("q8_0")]
    [InlineData("tq4")]
    [InlineData("tq8")]
    public void Paged_logits_are_bit_identical_to_contiguous(string kv)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        int vocab = rig.Config.VocabSize;
        var contiguous = Load(rig, ptx, kv, 0);
        var want = Scenario(contiguous, vocab, Window);
        Assert.Equal(1, contiguous.KvPagesLive);
        var paged = Load(rig, ptx, kv, 16);
        int maxAt = 0;
        var got = Scenario(paged, vocab, 48, at =>
        {
            maxAt = Math.Max(maxAt, at);
            Assert.Equal((maxAt + 15) / 16, paged.KvPagesLive);   // exactly the pages the deepest position reached needs, no more (rollback frees nothing, and nothing is allocated ahead)
        });
        Assert.Equal(want.Count, got.Count);
        int differing = 0, total = 0;
        for (int i = 0; i < want.Count; i++) { differing += Differing(want[i], got[i]); total += want[i].Length; }
        output.WriteLine($"{kv}: {differing} of {total} logits differ; {paged.KvPagesLive} pages of 16 live after 182 positions (window {Window}), {paged.Q4ePageChargedBytes:N0} bytes charged, {paged.KvBytesPerPage:N0} B per page");
        Assert.Equal(0, differing);
        Assert.Equal((182 + 15) / 16, paged.KvPagesLive);
        Assert.True(paged.Q4ePagesAllocated < (Window + 15) / 16, "the whole window was allocated");
        Assert.Equal(paged.Q4ePagesAllocated * paged.KvBytesPerPage, paged.Q4ePageChargedBytes);
        if (kv.StartsWith("tq")) Assert.True(paged.Q4eTqActive);
        if (kv == "q8_0") Assert.True(paged.Q8KvQuantLaunches > 0);
    }

    /// <summary>
    /// A page that does not fit is refused at the context depth it is needed, as the host's admission exception, with the pages already held untouched: the sequence can be rolled back
    /// inside them and continued. Admission is charged the page's real bytes in the stored format (three tq4 pages fit a cap of three tq4 pages; F16 bytes per page would not).
    /// </summary>
    [SkippableFact]
    public void A_refused_page_is_a_clean_refusal_at_that_depth()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        int vocab = rig.Config.VocabSize;
        var m = Load(rig, ptx, "tq4", 16);
        m.Q4ePageChargeCap = 3 * m.KvBytesPerPage;
        var ids = VulkanQwen4ExpParityTests.Ids(120, vocab, seed: 3);
        var kv = m.CreateKvCache(Window);
        int at = 0;
        Rows(m.Forward(ids.AsSpan(0, 40).ToArray(), Enumerable.Range(0, 40).ToArray(), -1, kv, null)); at = 40;   // pages 0..2 (48 positions)
        var ex = Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(ids.AsSpan(40, 20).ToArray(), Enumerable.Range(40, 20).ToArray(), -1, kv, null));
        output.WriteLine($"refused at depth {at + 20}: {ex.Message}");
        Assert.Equal(3, m.KvPagesLive);
        Assert.Equal(3 * m.KvBytesPerPage, m.Q4ePageChargedBytes);
        // The rows held are intact and the sequence continues inside the pages it has.
        var ok = Rows(m.Forward(ids.AsSpan(40, 8).ToArray(), Enumerable.Range(40, 8).ToArray(), -1, kv, null));
        Assert.All(ok, x => Assert.True(float.IsFinite(x)));
        Assert.Equal(3, m.KvPagesLive);
    }

    /// <summary>The model-level mutants of the paged store die: norms not carried to a new page, and admission charging F16 bytes for a TurboQuant page.</summary>
    [SkippableFact]
    public void Mutants_norms_not_carried_and_f16_admission_die()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        int vocab = rig.Config.VocabSize;
        var want = Scenario(Load(rig, ptx, "tq4", 0), vocab, Window);

        var norms = Load(rig, ptx, "tq4", 16);
        norms.Q4ePageMutation = Q4ePageMutant.NormsNotCarried;
        var got = Scenario(norms, vocab, Window);
        int differing = 0; for (int i = 0; i < want.Count; i++) differing += Differing(want[i], got[i]);
        output.WriteLine($"norms-not-carried mutant: {differing} logits differ");
        Assert.True(differing > 0, "norms not carried to a new page changed nothing");

        var admit = Load(rig, ptx, "tq4", 16);
        long honest = admit.KvBytesPerPage;
        admit.Q4ePageMutation = Q4ePageMutant.AdmitF16Bytes;
        admit.Q4ePageChargeCap = 3 * honest;
        var ids = VulkanQwen4ExpParityTests.Ids(60, vocab, seed: 3);
        var kv = admit.CreateKvCache(Window);
        Exception? refused = null;
        try { admit.Forward(ids.AsSpan(0, 40).ToArray(), Enumerable.Range(0, 40).ToArray(), -1, kv, null).Dispose(); } catch (DeviceMemoryAdmissionException e) { refused = e; }
        output.WriteLine($"F16-charge mutant: {admit.KvPagesLive} tq4 pages admitted under a cap of three; refused: {refused is not null}");
        Assert.NotNull(refused);   // the honest charge admits the 3 pages of 40 positions (see the refusal test); the mutant's F16 charge does not
        Assert.True(admit.Q4ePageChargedBytes != admit.Q4ePagesAllocated * honest || admit.KvPagesLive < 3);
    }

    /// <summary>
    /// The contiguous fallback (<c>DOTLLM_Q4E_CUDA_KV_PAGE=0</c>, the reference layout) still grows a handle that starts small, as the cache did before paging: the page is replaced by
    /// one of the larger window with its rows copied. Logits of a cache grown 48 to 200 (across the 131 dense-to-sparse crossing, a rollback and a rewrite) equal those of a cache
    /// created at 200; before the fix the second window threw NotSupportedException.
    /// </summary>
    [SkippableTheory]
    [InlineData("f16")]
    [InlineData("q8_0")]
    [InlineData("tq4")]
    public void Contiguous_fallback_grows_a_handle_keeping_its_rows(string kv)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        int vocab = rig.Config.VocabSize;
        var want = Scenario(Load(rig, ptx, kv, 0), vocab, Window);
        var grown = Load(rig, ptx, kv, 0);
        var got = Scenario(grown, vocab, 48);
        Assert.Equal(want.Count, got.Count);
        int differing = 0;
        for (int i = 0; i < want.Count; i++) differing += Differing(want[i], got[i]);
        output.WriteLine($"{kv}: contiguous grown 48 -> {Window}: {differing} logits differ, {grown.KvPagesLive} page");
        Assert.Equal(0, differing);
        Assert.Equal(1, grown.KvPagesLive);
    }

    /// <summary>
    /// A page whose table upload fails leaves the store as it was (no page counted, registered or leaked); retrying the same forward, at two different page edges, then gives the logits of
    /// a run that never failed.
    /// </summary>
    [SkippableTheory]
    [InlineData("f16")]
    [InlineData("tq4")]
    public void A_failed_page_registration_is_rolled_back_and_the_retry_is_clean(string kv)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        int vocab = rig.Config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(260, vocab, seed: 9);
        CudaDriverApi.TestLedger = new();
        try
        {
            long Live() => CudaDriverApi.TestLedger!.Values.Sum();
            List<float[]> Drive(CudaQwen3MoeHybridTransformerModel m, bool failing)
            {
                var h = m.CreateKvCache(48);
                var rows = new List<float[]>();
                var failAt = new Dictionary<int, int> { [1] = 2, [5] = 1 };   // page index -> remaining failures
                if (failing) m.Q4ePageRegisterFault = idx => { if (failAt.TryGetValue(idx, out int left) && left > 0) { failAt[idx] = left - 1; throw new InvalidOperationException("injected page-table upload failure"); } };
                int at = 0, thrown = 0;
                while (at < 144)
                {
                    int n = Math.Min(13, 144 - at);
                    if (at + n > h.MaxLength) Assert.True(h.TryGrowTo(Window));
                    for (;;)
                    {
                        int pages = m.KvPagesLive;
                        long allocated = m.Q4ePagesAllocated, charged = m.Q4ePageChargedBytes, live = Live();
                        try { rows.Add(Rows(m.Forward(ids.AsSpan(at, n).ToArray(), Enumerable.Range(at, n).ToArray(), -1, h, null))); break; }
                        catch (InvalidOperationException) when (failing)
                        {
                            thrown++;
                            Assert.Equal((pages, allocated, charged), (m.KvPagesLive, m.Q4ePagesAllocated, m.Q4ePageChargedBytes));
                            Assert.True(Live() - live < m.KvBytesPerPage, $"a failed registration leaked {Live() - live:N0} bytes");
                        }
                    }
                    at += n;
                }
                if (failing) Assert.Equal(3, thrown);
                Assert.Equal((144 + 15) / 16, m.KvPagesLive);
                return rows;
            }
            var want = Drive(Load(rig, ptx, kv, 16), failing: false);
            var got = Drive(Load(rig, ptx, kv, 16), failing: true);
            int differing = 0;
            for (int i = 0; i < want.Count; i++) differing += Differing(want[i], got[i]);
            Assert.Equal(0, differing);
        }
        finally { CudaDriverApi.TestLedger = null; }
    }

    /// <summary>A bad <c>DOTLLM_Q4E_CUDA_KV_PAGE</c> is refused when the model loads, naming the allowed values; a good one is honoured.</summary>
    [SkippableFact]
    public void A_bad_page_size_in_the_environment_is_refused_at_load()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Fixture());
        string? old = Environment.GetEnvironmentVariable("DOTLLM_Q4E_CUDA_KV_PAGE");
        try
        {
            foreach (string bad in new[] { "1000", "1536", "1", "128", "131072", "abc", "-4" })
            {
                Environment.SetEnvironmentVariable("DOTLLM_Q4E_CUDA_KV_PAGE", bad);
                var ex = Assert.Throws<ArgumentException>(() => Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out _));
                Assert.Contains("DOTLLM_Q4E_CUDA_KV_PAGE", ex.Message);
            }
            Environment.SetEnvironmentVariable("DOTLLM_Q4E_CUDA_KV_PAGE", "512");
            var m = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var g);
            _d.Add(g); _d.Add(m);
            Assert.Equal(512, m.Q4ePageTokens);
        }
        finally { Environment.SetEnvironmentVariable("DOTLLM_Q4E_CUDA_KV_PAGE", old); }
    }

    // ───────────────────────── page-table cost (bench) ─────────────────────────

    private static float TimeUs(CudaStream stream, Action launch, int iters)
    {
        CudaDriverApi.cuEventCreate(out nint a, 0).ThrowOnError(); CudaDriverApi.cuEventCreate(out nint b, 0).ThrowOnError();
        for (int i = 0; i < 20; i++) launch();
        stream.Synchronize();
        CudaDriverApi.cuEventRecord(a, stream.Handle).ThrowOnError();
        for (int i = 0; i < iters; i++) launch();
        CudaDriverApi.cuEventRecord(b, stream.Handle).ThrowOnError();
        CudaDriverApi.cuEventSynchronize(b).ThrowOnError();
        CudaDriverApi.cuEventElapsedTime(out float ms, a, b).ThrowOnError();
        CudaDriverApi.cuEventDestroy_v2(a); CudaDriverApi.cuEventDestroy_v2(b);
        return ms * 1000f / iters;
    }

    /// <summary>
    /// Kernel time of the grouped gather at the real QSA geometry (16 heads over 2 KV heads, head_dim 256, 32 blocks of 64 = 2,111 keys) at depth 4K and 32K, one decode row: K/V as one
    /// page (the contiguous layout) against 1,024-position pages, ABBA in one process. Opt-in: <c>DOTLLM_Q4E_PAGE_BENCH=1</c>.
    /// </summary>
    [SkippableTheory]
    [InlineData("f16", 4096)]
    [InlineData("f16", 32768)]
    [InlineData("tq8", 4096)]
    [InlineData("tq8", 32768)]
    [InlineData("tq4", 4096)]
    [InlineData("tq4", 32768)]
    public void Bench_page_table_cost(string format, int depth)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_Q4E_PAGE_BENCH") == "1", "set DOTLLM_Q4E_PAGE_BENCH=1 to time the kernels");
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var ctx = CudaContext.Create(0); var stream = CudaStream.Create(); var k = new CudaKernels(ptx);
        _d.Add(ctx); _d.Add(stream); _d.Add(k);
        const int D = 256, NH = 16, NKv = 2, Bs = 64, Budget = 32, PS = 1024;
        int bits = format == "tq8" ? 8 : 4;
        bool tq = format != "f16";
        Skip.IfNot(tq ? k.HasQwen4ExpGqaTq(bits, D) : k.HasQwen4ExpQsaGqa, "kernels not loaded");
        int len = (depth + 16 + PS - 1) / PS * PS, kvElems = NKv * D;
        var rng = new Random(7);
        int cuv = tq ? new TurboQuantLayout(D, NKv, bits, TqNormFormat.F16).CodeUintsPerVec : 0;
        long rowBytes = tq ? (long)NKv * cuv * 4 : kvElems * 2L, normRow = NKv * 2L;
        byte[] Rand(long n) { var b = new byte[n]; rng.NextBytes(b); if (!tq) for (long i = 1; i < n; i += 2) b[i] &= 0x3B; return b; }   // F16 rows: exponent bits kept small (finite, |x| < 2)
        byte[] kb = Rand(len * rowBytes), vb = Rand(len * rowBytes);
        var norm = new ushort[len * NKv]; for (int i = 0; i < norm.Length; i++) norm[i] = BitConverter.HalfToUInt16Bits((Half)(0.5f + (float)rng.NextDouble()));
        var cen = new float[1 << bits]; for (int i = 0; i < cen.Length; i++) cen[i] = (float)(rng.NextDouble() - 0.5) * 0.2f;
        var q = new float[NH * D]; for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() - 0.5);
        int[] positions = [depth];
        var sel = Enumerable.Range(0, (depth + 1) / Bs).OrderBy(_ => rng.Next()).Take(Budget).ToArray();
        nint dq = Upload(q), dc = Upload(cen), ds = Upload(sel), dp = Upload(positions), dout = Alloc(NH * D * 4);
        int maxKeys = CudaQwen3MoeHybridTransformerModel.Q4QsaKeyCount(depth, Bs, Budget);
        nint part = Alloc(CudaKernels.Qwen4ExpGqaPartialBytes(1, NH, CudaKernels.Qwen4ExpGqaSplits(1, NKv, maxKeys)));
        Action Arm(int pageTokens)
        {
            nint tk = Table(kb, rowBytes, len, pageTokens), tv = Table(vb, rowBytes, len, pageTokens);
            nint tkn = tq ? Table(Bytes(norm), normRow, len, pageTokens) : 0, tvn = tkn;
            int shift = pageTokens == 0 ? Q4ePageTables.SingleShift : 10;
            return tq
                ? () => k.LaunchQ4eQsaAttentionGqaTq(dq, tk, tv, tkn, tvn, dc, ds, dp, dout, 0, 1, NH, NKv, D, Bs, Budget, 0.0625f, bits, cuv, 0, shift, stream.Handle)
                : () => k.LaunchQ4eQsaAttentionGqa(dq, tk, tv, ds, dp, dout, part, 0, 1, NH, NKv, D, Bs, Budget, 0.0625f, maxKeys, shift, stream.Handle);
        }
        var one = Arm(0); var paged = Arm(PS);
        var one1 = new List<float>(); var pag = new List<float>();
        for (int round = 0; round < 3; round++)
        {
            one1.Add(TimeUs(stream, one, 300)); pag.Add(TimeUs(stream, paged, 300));
            pag.Add(TimeUs(stream, paged, 300)); one1.Add(TimeUs(stream, one, 300));
        }
        output.WriteLine($"{format} depth {depth}: one page {one1.Average():F2} us ({one1.Min():F2}..{one1.Max():F2}), 1,024-position pages {pag.Average():F2} us ({pag.Min():F2}..{pag.Max():F2}), ratio {pag.Average() / one1.Average():F3}");
    }
}
