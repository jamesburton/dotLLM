using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Engine.KvCache.Codecs;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2299 V1/V2: TurboQuant K/V read IN PLACE on the Vulkan qwen4exp host. The gather twin is checked against the scratch oracle (the same codes decoded to
/// F32 in the original space and attended by the unchanged F32 kernel, unrotated query, no output rotation), at kernel level on synthetic tensors (head dim 64
/// and the released 256) and through the whole model on <see cref="Qwen4ExpRandomGguf.TqQsa"/> (sparse rows, GQA group 4, dense-to-sparse crossing, chunked prefill,
/// decode, lazy growth, rollback with DIFFERENT tokens, the MTP head). Needs <c>DOTLLM_GPU_TESTS=1</c> and the <c>gpu</c> ResourceLock.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpTqTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-vktq-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _disposables = [];
    public VulkanQwen4ExpTqTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        foreach (var d in _disposables) d.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private const ulong Seed = 0x2299UL;
    private static byte[] Fixture() => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.TqQsa, Q4eQuant.F32);

    private static (TurboQuantCodec K, TurboQuantCodec V) Codecs(int hd, int bits, ulong seed = Seed)
        => (new TurboQuantCodec(hd, bits, seed), new TurboQuantCodec(hd, bits, seed ^ TurboQuantCodec.VSeedMask));

    private static bool UseTq(VulkanQwen4ExpTransformerModel vk, int bits, ulong seed = Seed)
    {
        var (k, v) = Codecs(vk.Config.HeadDim, bits, seed);
        return vk.TryUseInPlaceTurboQuantKv(k.MseBits, k.Centroids, k.RotationSigns, v.RotationSigns, k.InvSqrtD);
    }

    private Q4eRig Rig(string spvDir, byte[]? gguf = null)
    {
        var rig = new Q4eRig(gguf ?? Fixture(), spvDir);
        _disposables.Add(rig);
        return rig;
    }

    private static double RelL2(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)a[i] * a[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    private static int[] Prompt(int n, int seed, int vocab) { var r = new Random(seed); return Enumerable.Range(0, n).Select(_ => r.Next(6, vocab)).ToArray(); }
    private static int[] Pos(int n, int start = 0) => Enumerable.Range(start, n).ToArray();

    // ── kernel level: the gather twin against the decoded-F32 scratch oracle ──────────────────────────────────────────────────

    /// <summary>
    /// The TurboQuant gather twin over codes (rotated query in, rotated-back output out) against the F32 gather over the SAME codes decoded to F32 (unrotated
    /// query, no output rotation): hd 64 with GQA group 4 and hd 256 (the released width) with group 8, bits 3 (codes straddle words) 4 and 8, distinct K / V
    /// seeds, decode and multi-row queries, a crafted non-prefix block selection. The control arm (query rotated with the V signs) must be far off, or the
    /// comparison is blind to a sign mix-up.
    /// </summary>
    [SkippableTheory]
    [InlineData(64, 8, 3, 1)]
    [InlineData(64, 8, 4, 5)]
    [InlineData(64, 8, 8, 5)]
    [InlineData(256, 16, 3, 1)]
    [InlineData(256, 16, 4, 5)]
    [InlineData(256, 16, 8, 3)]
    public void Gather_InPlace_MatchesTheDecodedF32Oracle(int hd, int heads, int bits, int qCount)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var (rel, ctl, gqa) = RunGather(spvDir, hd, heads, bits, qCount, sparse: true, signMixup: false);
        _out.WriteLine($"hd {hd} heads {heads} bits {bits} q {qCount}: relL2 vs decoded-F32 oracle {rel:E3}; control (V signs on Q) {ctl:E3}; grouped dispatches {gqa}");
        // #2299 V3: hd 256 at 4 / 8 bits and fewer than 16 rows is served by the grouped gather (both runs of the test dispatch it); anything else by the per-head twin.
        bool grouped = hd == 256 && bits is 4 or 8 && qCount < Qwen4ExpQsaKernels.CoopmatMinQueries && Qwen4ExpQsaKernels.GqaGatherTq;
        Assert.True(grouped ? gqa == 2 : gqa == 0, $"grouped TurboQuant gather dispatches: expected {(grouped ? 2 : 0)}, got {gqa}");
        Assert.True(rel < 2e-4, $"in-place gather diverges from the decoded-F32 oracle: {rel:E3}");
        Assert.True(ctl > 20 * rel && ctl > 1e-2, $"the control arm cannot tell the K signs from the V signs: control {ctl:E3} vs {rel:E3}");
    }

    /// <summary>
    /// #2299 V3: the TurboQuant dense flash kernel (codes decoded into the F16 LDS tile, plain f16 QK^T) against the F32 gather over the SAME codes decoded to F32.
    /// The tile rounds K and V (and Q) to F16, so the bound is the F16 flash bound (2.5e-3), not the bit-exact twin bound; the sign-mixup control must be far off.
    /// </summary>
    [SkippableTheory]
    [InlineData(4, 20)]
    [InlineData(8, 20)]
    [InlineData(4, 17)]
    [InlineData(8, 22)]
    public void DenseFlash_InPlace_MatchesTheDecodedF32Oracle(int bits, int qCount)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var (rel, ctl, disp) = RunGather(spvDir, 256, 16, bits, qCount, sparse: false, signMixup: false, flash: true);
        _out.WriteLine($"flash bits {bits} q {qCount}: relL2 vs decoded-F32 oracle {rel:E3}; control {ctl:E3}; flash dispatches {disp}");
        Assert.Equal(2, disp);
        Assert.True(rel < 2.5e-3, $"TurboQuant dense flash diverges from the decoded-F32 oracle: {rel:E3}");
        Assert.True(ctl > 10 * rel && ctl > 1e-2, $"the control arm cannot tell the K signs from the V signs: control {ctl:E3} vs {rel:E3}");
    }

    /// <summary>
    /// #2299 V3: the TurboQuant cooperative-matrix gather (16 or more rows past the QSA budget; codes decoded into the F16 LDS tile) against the F32 gather over the SAME
    /// codes decoded to F32, crafted non-prefix block selection. F16-tile bound (2.5e-3); the sign-mixup control must be far off.
    /// </summary>
    [SkippableTheory]
    [InlineData(4, 16)]
    [InlineData(8, 20)]
    [InlineData(4, 33)]
    public void CoopmatGather_InPlace_MatchesTheDecodedF32Oracle(int bits, int qCount)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var (rel, ctl, disp) = RunGather(spvDir, 256, 16, bits, qCount, sparse: true, signMixup: false);
        _out.WriteLine($"cm bits {bits} q {qCount}: relL2 vs decoded-F32 oracle {rel:E3}; control {ctl:E3}; cm dispatches {disp}");
        Skip.If(disp == 0, "cooperative matrices unavailable on this device");
        Assert.Equal(2, disp);
        Assert.True(rel < 2.5e-3, $"TurboQuant coopmat gather diverges from the decoded-F32 oracle: {rel:E3}");
        Assert.True(ctl > 10 * rel && ctl > 1e-2, $"the control arm cannot tell the K signs from the V signs: control {ctl:E3} vs {rel:E3}");
    }

    private static (double Rel, double Control, long Grouped) RunGather(string spvDir, int hd, int heads, int bits, int qCount, bool sparse, bool signMixup, bool flash = false)
    {
        const int nkv = 2, blockSize = 4, budget = 6, splits = 3;
        int firstPos = flash ? 5 : sparse ? 61 : 17;                  // sparse: 15 complete blocks > budget 6; dense: 4 <= 6
        int P = firstPos + qCount;
        using var dev = VulkanDevice.Create();
        using var k = Qwen4ExpQsaKernels.Create(dev, spvDir);
        var layout = new TurboQuantLayout(hd, nkv, bits, TqNormFormat.F16);
        k.EnableTurboQuant(spvDir, layout);
        if (flash) Skip.IfNot(k.DenseFlashSupported(VulkanKvStorage.Tq), "TurboQuant dense flash needs cooperative matrices and subgroup size 64");
        using var rot = TqRotateKernel.Create(dev, spvDir);
        using var enc = TurboQuantEncodeF32Kernel.Create(dev, spvDir);
        using var deq = TurboQuantDequantF32Kernel.Create(dev, spvDir);
        var (ck, cv) = Codecs(hd, bits);

        var rnd = new Random(77);
        float[] Rand(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1) * s; return a; }
        float[] kh = Rand(P * nkv * hd, 1.0f), vh = Rand(P * nkv * hd, 1.5f), qh = Rand(qCount * heads * hd, 1.0f);
        for (int i = 0; i < kh.Length; i += hd) { kh[i + 1] *= 6f; vh[i + 3] *= 4f; }   // outlier channels: the norms and codes are not uniform

        VulkanDevice.Buffer Dev(float[] h) { var b = dev.AllocateDeviceLocal(Math.Max(16, h.Length * 4L)); dev.Upload(h, b); return b; }
        var cent = Dev(ck.Centroids.ToArray()); var sk = Dev(ck.RotationSigns.ToArray()); var sv = Dev(cv.RotationSigns.ToArray());
        var kSrc = Dev(kh); var vSrc = Dev(vh);
        long codeBytes = layout.CodeBytesPerLayer(P);
        long normBytes = TurboQuantEncodeF32Kernel.NormBufferBytes((long)P * nkv, TqNormFormat.F16);
        var kCodes = dev.AllocateDeviceLocal(codeBytes); var vCodes = dev.AllocateDeviceLocal(codeBytes);
        var kNorm = dev.AllocateDeviceLocal(normBytes); var vNorm = dev.AllocateDeviceLocal(normBytes);
        dev.FillBufferSynchronous(kCodes, 0); dev.FillBufferSynchronous(vCodes, 0);
        enc.Launch(kSrc, cent, sk, kCodes, kNorm, P, hd, nkv, bits, layout.CodeUintsPerVec, 0, ck.InvSqrtD, TqNormFormat.F16);
        enc.Launch(vSrc, cent, sv, vCodes, vNorm, P, hd, nkv, bits, layout.CodeUintsPerVec, 0, cv.InvSqrtD, TqNormFormat.F16);
        var kDec = dev.AllocateDeviceLocal((long)P * nkv * hd * 4); var vDec = dev.AllocateDeviceLocal((long)P * nkv * hd * 4);
        deq.Launch(kCodes, kNorm, cent, sk, kDec, P * nkv, hd, nkv, bits, layout.CodeUintsPerVec, ck.InvSqrtD, TqNormFormat.F16);
        deq.Launch(vCodes, vNorm, cent, sv, vDec, P * nkv, hd, nkv, bits, layout.CodeUintsPerVec, cv.InvSqrtD, TqNormFormat.F16);

        // crafted selection: random distinct blocks, ascending, NOT the first `budget` blocks (a gather that reads position i fails)
        var sel = new int[qCount * budget];
        for (int q = 0; q < qCount; q++)
        {
            int p = firstPos + q, nb = (p + 1) / blockSize;
            if (nb <= budget) continue;
            var pick = Enumerable.Range(0, nb).OrderBy(_ => rnd.Next()).Take(budget).OrderBy(x => x).ToArray();
            for (int j = 0; j < budget; j++) sel[q * budget + j] = pick[j];
        }
        var selBuf = Dev(MemoryMarshal.Cast<int, float>(sel).ToArray());
        long partFloats = (long)qCount * heads * splits;
        var partOut = dev.AllocateDeviceLocal(partFloats * hd * 4); var partMs = dev.AllocateDeviceLocal(partFloats * 2 * 4);
        var qRef = Dev(qh); var oRef = dev.AllocateDeviceLocal((long)qCount * heads * hd * 4);
        var qTq = Dev(qh); var oTq = dev.AllocateDeviceLocal((long)qCount * heads * hd * 4);

        using (var ctx = dev.CreateSubmitContext())
        {
            ctx.Begin();
            k.RecordAttention(ctx.CommandBuffer, qRef, kDec, vDec, selBuf, partOut, partMs, oRef, 0, qCount, firstPos, heads, nkv, hd, blockSize, budget, splits);
            ctx.SubmitAndWait();
        }
        double RunTq(VulkanDevice.Buffer qSigns)
        {
            dev.Upload(qh, qTq);
            rot.LaunchQuery(qTq, qCount, heads, hd, qSigns);
            using (var ctx = dev.CreateSubmitContext())
            {
                ctx.Begin();
                if (flash)
                    k.RecordDenseFlash(ctx.CommandBuffer, qTq, kCodes, vCodes, oTq, 0, qCount, firstPos, heads, nkv, hd, VulkanKvStorage.Tq, 1, new TqKvOperands(kNorm, vNorm, cent));
                else
                    k.RecordAttention(ctx.CommandBuffer, qTq, kCodes, vCodes, selBuf, partOut, partMs, oTq, 0, qCount, firstPos, heads, nkv, hd, blockSize, budget, splits,
                        VulkanKvStorage.Tq, null, new TqKvOperands(kNorm, vNorm, cent));
                ctx.SubmitAndWait();
            }
            rot.LaunchOutput(oTq, qCount, heads, hd, sv);
            var a = new float[qCount * heads * hd]; var b = new float[a.Length];
            dev.Download(oRef, a); dev.Download(oTq, b);
            return RelL2(a, b);
        }
        double good = RunTq(sk);
        double control = RunTq(sv);
        if (hd == 256 && qCount == 1 && bits == 4 && dev.HasShaderInfoAmd)
        {
            var st = dev.GetShaderStatisticsAmd(k.TqPipelineHandle);
            Console.WriteLine($"[tq-vgpr] qsa_attention_kvtq hd{hd} bits{bits}: VGPRs {st.resourceUsage.numUsedVgprs} SGPRs {st.resourceUsage.numUsedSgprs} LDS {st.resourceUsage.ldsUsageSizeInBytes} scratch {st.resourceUsage.scratchMemUsageInBytes}");
        }
        return (good, control, flash ? k.TqDenseFlashDispatches : qCount >= Qwen4ExpQsaKernels.CoopmatMinQueries ? k.TqCoopmatDispatches : k.TqGqaDispatches);
    }

    // ── whole model on the fixture ────────────────────────────────────────────────────────────────────────────────────────────

    private static List<float[]> RunSequence(Q4eRig rig, VulkanDevice.Buffer? unused, int[] ids, VulkanNemotronHKvCache kv, Action<int>? afterChunk = null)
    {
        var rows = new List<float[]>();
        int pos = 0;
        while (pos < ids.Length)
        {
            int n = Math.Min(pos < 52 ? 13 : 1, ids.Length - pos);
            var chunk = ids.AsSpan(pos, n).ToArray();
            using (var t = rig.Vk.Forward(chunk, Pos(n, pos), -1, kv, null, null)) rows.Add(Q4eRig.Row(t, t.Shape[0] - 1));
            pos += n;
            afterChunk?.Invoke(pos);
        }
        return rows;
    }

    /// <summary>
    /// 100 tokens (35 dense, 65 sparse) in 13-row chunks then single decode: the in-place TurboQuant forward against the SAME model's scratch oracle (codes decoded to
    /// F32, F32 kernels, no rotations). Counters prove the twin and the sparse path ran; the baseline F16 run must differ visibly (the codec is exercised); and the
    /// cache really is TurboQuant with the byte cost the layout says.
    /// </summary>
    [SkippableTheory]
    [InlineData(4)]
    [InlineData(8)]
    [InlineData(3)]
    public void Model_InPlace_TracksTheScratchOracle(int bits)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir);
        Assert.True(UseTq(rig.Vk, bits));
        Assert.True(((IModel)rig.Vk).SupportsInPlaceTurboQuant(new DotLLM.Core.Configuration.KvCacheConfig(DotLLM.Core.Configuration.KvCacheDType.TurboQuant, DotLLM.Core.Configuration.KvCacheDType.TurboQuant, TurboQuantBits: bits)),
            "the user-facing capability follows the configured codec (F1)");
        int V = rig.Config.VocabSize;
        var ids = Prompt(100, 5, V);

        rig.Vk.ResetSequenceState();
        using var kv = rig.Vk.CreateKvCache(512);
        Assert.Equal(VulkanKvStorage.Tq, kv.Storage);
        var layout = rig.Vk.TurboQuantLayout!.Value;
        Assert.Equal(2L * 2 * (layout.NumKvHeads * (layout.CodeUintsPerVec * 4L + layout.NormBytes)), kv.BytesPerPosition);   // 2 QSA layers, K and V
        long tq0 = rig.Vk.Qsa.QsaKernels.TqAttentionDispatches, sp0 = rig.Vk.Qsa.SparseLayerRecordings;
        var live = RunSequence(rig, null, ids, kv);
        Assert.True(rig.Vk.Qsa.QsaKernels.TqAttentionDispatches > tq0, "the TurboQuant gather twin never ran");
        Assert.True(rig.Vk.Qsa.SparseLayerRecordings > sp0, "the sparse path never ran");

        using var scratch = new TqScratchOracle(rig, spvDir);
        rig.Vk.ResetSequenceState();
        using var kvO = rig.Vk.CreateKvCache(512);
        scratch.Prepare(kvO);
        rig.Vk.TqOracleDecode = scratch.Decode;
        long tqMid = rig.Vk.Qsa.QsaKernels.TqAttentionDispatches;
        var oracle = RunSequence(rig, null, ids, kvO);
        rig.Vk.TqOracleDecode = null;
        Assert.Equal(tqMid, rig.Vk.Qsa.QsaKernels.TqAttentionDispatches);   // the oracle did not take the twin

        int tight = 0; double worst = 0;
        var errs = new List<double>();
        for (int i = 0; i < live.Count; i++)
        {
            double e = RelL2(oracle[i], live[i]);
            errs.Add(e); worst = Math.Max(worst, e);
            if (e < 1e-3) tight++;
        }
        _out.WriteLine($"bits {bits}: {tight}/{errs.Count} rows within 1e-3 of the scratch oracle, worst {worst:E3}");
        Assert.True(tight >= errs.Count * 95 / 100, $"only {tight}/{errs.Count} rows within 1e-3 (worst {worst:E3})");
        Assert.True(worst < 5e-2, $"worst relL2 {worst:E3}");

        // sensitivity: the TurboQuant codec is not the F16 cache in disguise (low bit widths only; tq8 is close to F16 by design)
        if (bits <= 4)
        {
            using var rig2 = new Q4eRig(Fixture(), spvDir);
            rig2.Vk.ConfigureKvStorage(VulkanKvStorage.F16);
            using var kv16 = rig2.Vk.CreateKvCache(512);
            var f16 = RunSequence(rig2, null, ids, kv16);
            double diff = RelL2(f16[^1], live[^1]);
            _out.WriteLine($"bits {bits}: last row F16 vs TurboQuant relL2 {diff:E3}");
            Assert.True(diff > 1e-3, "TurboQuant and F16 K/V agree to 1e-3: the codec is not visible in this fixture");
        }
    }

    /// <summary>
    /// A lazily grown cache (growth quantum 16: the 100-token sequence crosses it several times, in prefill chunks and in decode) gives bit-identical logits to
    /// the same sequence on an eagerly allocated cache, and the growth really re-created buffers (counter). A stale descriptor set naming a freed code or norm
    /// buffer reads zeros without an error, so a dropped cache invalidation fails here.
    /// </summary>
    [SkippableFact]
    public void LazyGrowth_Crossing_IsBitIdenticalToEagerAllocation()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir);
        Assert.True(UseTq(rig.Vk, 4));
        var ids = Prompt(100, 6, rig.Config.VocabSize);
        int oldQuantum = VulkanNemotronHKvCache.LazyGrowthQuantum;
        bool oldLazy = VulkanQwen4ExpTransformerModel.LazyKv, oldPoison = VulkanDevice.TestPoisonNewBuffers;
        try
        {
            VulkanDevice.TestPoisonNewBuffers = true;   // every new buffer starts as 0xFFFFFFFF (NaN): an unwritten word that is READ shows up
            VulkanQwen4ExpTransformerModel.LazyKv = false;
            rig.Vk.ResetSequenceState();
            using var kvE = rig.Vk.CreateKvCache(512);
            Assert.Equal(512, kvE.AllocatedLength);
            var eager = RunSequence(rig, null, ids, kvE);

            VulkanQwen4ExpTransformerModel.LazyKv = true;
            VulkanNemotronHKvCache.LazyGrowthQuantum = 16;
            rig.Vk.ResetSequenceState();
            using var kvL = rig.Vk.CreateKvCache(512);
            Assert.Equal(0, kvL.AllocatedLength);
            long g0 = rig.Vk.CacheGrowths;
            var lazy = RunSequence(rig, null, ids, kvL);
            long growths = rig.Vk.CacheGrowths - g0;
            _out.WriteLine($"lazy cache growths during the run: {growths}; allocated {kvL.AllocatedLength} positions");
            Assert.True(growths >= 4, "the lazy run did not cross several growth steps");
            Assert.True(kvL.AllocatedLength < 512);
            for (int i = 0; i < eager.Count; i++) Assert.Equal(eager[i], lazy[i]);   // bit-identical

            // the guard word of the grown buffer is zero although new buffers were poisoned (zeroed at the new end, never copied, nothing else filled)
            var l = rig.Vk.TurboQuantLayout!.Value;
            var codes = new uint[kvL.AllocatedLength * l.NumKvHeads * l.CodeUintsPerVec + 1];
            kvL.DownloadTqCodes(3, false, codes);
            Assert.Equal(0u, codes[^1]);
        }
        finally { VulkanNemotronHKvCache.LazyGrowthQuantum = oldQuantum; VulkanQwen4ExpTransformerModel.LazyKv = oldLazy; VulkanDevice.TestPoisonNewBuffers = oldPoison; }
    }

    /// <summary>
    /// Rollback keeps no checkpoint: positions 40..49 are rewritten with DIFFERENT tokens after a rollback to 40 and the logits (and the stored codes and norms of
    /// every kept and rewritten position) are bit-identical to a fresh run of the final sequence. Re-encoding identical values could not fail this; a norm that
    /// survives the rewrite (codes rewritten, norm kept) would.
    /// </summary>
    [SkippableFact]
    public void Rollback_RewritesCodesAndNormsOfTheRolledBackPositions()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir);
        Assert.True(UseTq(rig.Vk, 4));
        int V = rig.Config.VocabSize;
        var first = Prompt(50, 8, V);
        var second = Prompt(50, 9, V);            // different tokens from 40 on
        var final = first[..40].Concat(second[40..]).ToArray();

        float[] Last(VulkanNemotronHKvCache kv, int[] ids, int from, int to)
        {
            using var t = rig.Vk.Forward(ids.AsSpan(from, to - from).ToArray(), Pos(to - from, from), -1, kv, null, null);
            return Q4eRig.Row(t, t.Shape[0] - 1);
        }

        // original run: 50 tokens, positions 40..49 hold the FIRST sequence's rows
        rig.Vk.ResetSequenceState();
        using var kvA = rig.Vk.CreateKvCache(256);
        Last(kvA, first, 0, 50);
        // the rolled-back run on a second cache: the same 50 tokens, then back to position 40 (the model state is replayed to 40, the cache rolls back with it)
        // and DIFFERENT tokens written over positions 40..49
        rig.Vk.ResetSequenceState();
        using var kvR = rig.Vk.CreateKvCache(256);
        Last(kvR, first, 0, 50);
        rig.Vk.ResetSequenceState();
        Last(kvR, final, 0, 40);                       // cache length 50 -> 0 -> 40: the stale rows past 40 are only overwritten by the next writes
        var rolled = Last(kvR, final, 40, 50);

        rig.Vk.ResetSequenceState();
        using var kvF = rig.Vk.CreateKvCache(256);
        Last(kvF, final, 0, 40);
        var fresh = Last(kvF, final, 40, 50);
        Assert.Equal(fresh, rolled);

        var l = rig.Vk.TurboQuantLayout!.Value;
        int n = 50 * l.NumKvHeads;
        for (int layer = 3; layer <= 7; layer += 4)
            foreach (bool values in new[] { false, true })
            {
                var cr = new uint[n * l.CodeUintsPerVec]; var cf = new uint[n * l.CodeUintsPerVec];
                kvR.DownloadTqCodes(layer, values, cr); kvF.DownloadTqCodes(layer, values, cf);
                Assert.Equal(cf, cr);
                var nr = new byte[n * l.NormBytes]; var nf = new byte[n * l.NormBytes];
                kvR.DownloadTqNormBytes(layer, values, nr); kvF.DownloadTqNormBytes(layer, values, nf);
                Assert.Equal(nf, nr);
            }
        // control: the rewritten norms differ from the original run's (the test could tell a kept norm)
        var no = new byte[n * l.NormBytes]; var nrr = new byte[n * l.NormBytes];
        kvA.DownloadTqNormBytes(3, false, no); kvR.DownloadTqNormBytes(3, false, nrr);
        Assert.NotEqual(no.AsSpan(40 * l.NumKvHeads * l.NormBytes).ToArray(), nrr.AsSpan(40 * l.NumKvHeads * l.NormBytes).ToArray());
    }

    /// <summary>
    /// A snapshot restores into a cache of the same codec (codes and norms copied as stored) and is refused by a cache with another seed.
    /// </summary>
    [SkippableFact]
    public void Snapshot_RoundTrips_AndRefusesAnotherSeed()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir);
        Assert.True(UseTq(rig.Vk, 4));
        var ids = Prompt(40, 10, rig.Config.VocabSize);
        rig.Vk.ResetSequenceState();
        using var kv = rig.Vk.CreateKvCache(128);
        rig.Vk.Forward(ids, Pos(40), -1, kv, null, null).Dispose();
        using var snap = kv.SnapshotPrefix(30);
        Assert.Equal(VulkanKvStorage.Tq, snap.Storage);
        using var dst = rig.Vk.CreateKvCache(128);
        dst.RestorePrefixFrom(snap, 30);
        Assert.Equal(30, dst.CurrentLength);
        var l = rig.Vk.TurboQuantLayout!.Value;
        int n = 30 * l.NumKvHeads;
        var a = new uint[n * l.CodeUintsPerVec]; var b = new uint[a.Length];
        kv.DownloadTqCodes(7, true, a); dst.DownloadTqCodes(7, true, b);
        Assert.Equal(a, b);
        var na = new byte[n * l.NormBytes]; var nb = new byte[na.Length];
        kv.DownloadTqNormBytes(7, true, na); dst.DownloadTqNormBytes(7, true, nb);
        Assert.Equal(na, nb);

        using var rig2 = new Q4eRig(Fixture(), spvDir);
        Assert.True(UseTq(rig2.Vk, 4, seed: Seed + 1));
        using var other = rig2.Vk.CreateKvCache(128);
        Assert.Throws<ArgumentException>(() => other.RestorePrefixFrom(snap, 30));   // a cache from another process of the same layout but another seed
    }

    // ── the MTP head ──────────────────────────────────────────────────────────────────────────────────────────────────────────

    private Q4eRig HeadRig(string spvDir, uint headSeed = 0xBEEF01u)
    {
        var rig = Rig(spvDir);
        string head = Path.Combine(_dir, $"mtp-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(Qwen4ExpRandomGguf.TqQsa, Q4eQuant.F32, headSeed));
        rig.Vk.AttachMtpHead(head);
        return rig;
    }

    private static unsafe float[] Rows(DotLLM.Core.Tensors.ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    /// <summary>
    /// D6 (PRECISION.md Q9): without TurboQuant the head's own K/V is F16 (half the bytes of the former F32 default), and its draft logits track the F32 head
    /// (an explicit F32 instance) to F16 rounding. The F32 baseline must really be F32 and differ at the rounding level.
    /// </summary>
    [SkippableFact]
    public void MtpHead_DefaultsToF16Kv_AndTracksTheF32Head()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = HeadRig(spvDir);
        var rig32 = HeadRig(spvDir);
        rig32.Vk.ConfigureKvStorage(VulkanKvStorage.F32);   // the explicit F32 baseline, configured right after the load
        int V = rig.Config.VocabSize;
        var ids = Prompt(60, 11, V);

        float[] Chain(VulkanQwen4ExpTransformerModel vk, out VulkanKvStorage storage, out long bytes)
        {
            vk.ResetSequenceState();
            using var kv = vk.CreateKvCache(128);
            using var st = (VulkanQwen4ExpMtpState)vk.CreateMtpState(128)!;
            vk.Forward(ids, Pos(60), -1, kv, null, st).Dispose();
            storage = st.Kv.Storage; bytes = st.Kv.AllocatedBytes;
            var all = new List<float>();
            int token = 9;
            for (int i = 0; i < 3; i++) { var r = Rows(vk.ForwardMtp(st, token, 60 + i)); all.AddRange(r); token = Array.IndexOf(r, r.Max()); }
            return all.ToArray();
        }

        var f16 = Chain(rig.Vk, out var s16, out long b16);
        Assert.Equal(VulkanKvStorage.F16, s16);
        var f32 = Chain(rig32.Vk, out var s32, out long b32);
        Assert.Equal(VulkanKvStorage.F32, s32);
        _out.WriteLine($"head K/V bytes: F16 {b16}, F32 {b32}; draft logits relL2 F16 head vs F32 head {RelL2(f32, f16):E3}");
        Assert.Equal(b32 / 2, b16);
        Assert.True(RelL2(f32, f16) < 2e-2, "the F16 head cache moved the draft logits beyond F16 rounding");
        Assert.NotEqual(f32, f16);   // a no-op conversion would make the F16 arm the F32 arm
    }

    /// <summary>
    /// The load plan charges TurboQuant its own bytes per token (coordinator finding (a) of #2300): the K/V part per token is <c>layers x 2 x kvHeads x (4 x
    /// CodeUintsPerVec + NormBytes)</c>, below F16's <c>layers x 2 x kvHeads x headDim x 2</c>, and a model built for TurboQuant bits loads and then switches in place.
    /// </summary>
    [SkippableFact]
    public void LoadPlan_ChargesTheTurboQuantBytesPerToken()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = Rig(spvDir);
        var cfg = rig.Config;
        var layout = new TurboQuantLayout(cfg.HeadDim, cfg.NumKvHeads, 4, TqNormFormat.F16);
        long tq = VulkanQwen4ExpTransformerModel.KvBytesPerToken(cfg, VulkanKvStorage.Tq, layout);
        long f16 = VulkanQwen4ExpTransformerModel.KvBytesPerToken(cfg, VulkanKvStorage.F16);
        int qsaLayers = 2;
        long expectDelta = qsaLayers * 2L * cfg.NumKvHeads * (cfg.HeadDim * 2L - (layout.CodeUintsPerVec * 4L + layout.NormBytes));
        _out.WriteLine($"per token: F16 {f16} B, tq4 {tq} B, delta {f16 - tq} (K/V arithmetic {expectDelta})");
        Assert.Equal(expectDelta, f16 - tq);
        using var gguf = DotLLM.Models.Gguf.GgufFile.Open(rig.FilePath);
        using var planned = VulkanQwen4ExpTransformerModel.BuildFromGguf(rig.Device, gguf, DotLLM.Models.Gguf.GgufModelConfigExtractor.Extract(gguf.Metadata), spvDir, 4);
        Assert.True(UseTq(planned, 4));
        Assert.Equal(VulkanKvStorage.Tq, planned.DefaultStateKvStorage);
        Assert.True(UseTq(planned, 4));                                    // an identical repeat is a no-op ...
        using (planned.CreateKvCache(64)) Assert.True(UseTq(planned, 4));  // ... also once a cache is live (the format is locked)
        Assert.Throws<InvalidOperationException>(() => UseTq(planned, 3)); // another width does not slip in behind a live cache
        using var planned4 = VulkanQwen4ExpTransformerModel.BuildFromGguf(rig.Device, gguf, DotLLM.Models.Gguf.GgufModelConfigExtractor.Extract(gguf.Metadata), spvDir, 4);
        var mismatch = Assert.Throws<InvalidOperationException>(() => UseTq(planned4, 3));   // the load plan was sized for 4 bits
        Assert.Contains("sized for TurboQuant 4", mismatch.Message);
    }

    /// <summary>
    /// The TurboQuant head (same codec as the trunk): its draft chain tracks the head's own scratch oracle, the head's cache is TurboQuant at the layout's byte cost,
    /// and a rollback followed by DIFFERENT tokens leaves the draft equal to a fresh state fed the final tokens (codes and norms are position-indexed, nothing is
    /// checkpointed).
    /// </summary>
    [SkippableFact]
    public void MtpHead_TurboQuant_TracksTheOracle_AndRollbackIsIdentity()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rig = HeadRig(spvDir);
        Assert.True(UseTq(rig.Vk, 4));
        int V = rig.Config.VocabSize;
        var ids = Prompt(60, 12, V);
        var l = rig.Vk.TurboQuantLayout!.Value;

        float[] Chain(bool oracle, out VulkanQwen4ExpMtpState? keep)
        {
            using var scratch = oracle ? new TqScratchOracle(rig, spvDir) : null;
            rig.Vk.TqOracleDecode = scratch is null ? null : scratch.Decode;
            rig.Vk.ResetSequenceState();
            var kv = rig.Vk.CreateKvCache(128);
            var st = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(128)!;
            if (scratch is not null) { scratch.Prepare(kv); scratch.Prepare(st.Kv); }
            rig.Vk.Forward(ids, Pos(60), -1, kv, null, st).Dispose();
            if (!oracle) Assert.Equal(VulkanKvStorage.Tq, st.Kv.Storage);
            var all = new List<float>();
            int token = 9;
            for (int i = 0; i < 3; i++) { var r = Rows(rig.Vk.ForwardMtp(st, token, 60 + i)); all.AddRange(r); token = Array.IndexOf(r, r.Max()); }
            rig.Vk.TqOracleDecode = null;
            keep = st; kv.Dispose();
            return all.ToArray();
        }

        var live = Chain(false, out var stLive);
        _disposables.Add(stLive!);
        Assert.Equal(2L * (l.NumKvHeads * (l.CodeUintsPerVec * 4L + l.NormBytes)), stLive!.Kv.BytesPerPosition);
        var oracle = Chain(true, out var stO);
        _disposables.Add(stO!);
        double rel = RelL2(oracle, live);
        _out.WriteLine($"TQ head draft logits vs the head's scratch oracle: relL2 {rel:E3}");
        Assert.True(rel < 5e-3, $"TurboQuant head diverges from its scratch oracle: {rel:E3}");

        // rollback identity: draft at 60 and 61 on tokens A, roll back to 60, draft again with different tokens; compare with a fresh state fed the final tokens
        rig.Vk.ResetSequenceState();
        using var kv1 = rig.Vk.CreateKvCache(128);
        using var st1 = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(128)!;
        rig.Vk.Forward(ids, Pos(60), -1, kv1, null, st1).Dispose();
        rig.Vk.ForwardMtp(st1, 9, 60).Dispose();
        rig.Vk.ForwardMtp(st1, 17, 61).Dispose();
        st1.SeedFromCapturedRow(59);
        st1.Rollback(60);
        var again = Rows(rig.Vk.ForwardMtp(st1, 23, 60));     // a different token at position 60: rewrites cell 59

        rig.Vk.ResetSequenceState();
        using var kv2 = rig.Vk.CreateKvCache(128);
        using var st2 = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(128)!;
        rig.Vk.Forward(ids, Pos(60), -1, kv2, null, st2).Dispose();
        var fresh = Rows(rig.Vk.ForwardMtp(st2, 23, 60));
        Assert.Equal(fresh, again);
        // control: the rewritten cell matters (a different token gives a different draft)
        rig.Vk.ResetSequenceState();
        using var kv3 = rig.Vk.CreateKvCache(128);
        using var st3 = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(128)!;
        rig.Vk.Forward(ids, Pos(60), -1, kv3, null, st3).Dispose();
        var other = Rows(rig.Vk.ForwardMtp(st3, 24, 60));
        Assert.True(RelL2(fresh, other) > 1e-4);
    }

    // ── LoRA under TurboQuant ─────────────────────────────────────────────────────────────────────────────────────────────────

    /// <summary>
    /// A runtime adapter on a TurboQuant cache equals the same deltas merged into the weights, on a TurboQuant cache: the K / V codes are encoded from the projections
    /// AFTER their LoRA delta. k_proj / v_proj alone (so only the codes can carry the effect) and every site together. Encoding K before the k_proj delta (the mutant) leaves the
    /// k_proj-only run equal to the unadapted one and fails the bound; the unadapted run is the control that the adapter matters.
    /// </summary>
    [SkippableTheory]
    [InlineData("k_proj")]
    [InlineData("v_proj")]
    [InlineData("all")]
    public void Lora_UnderTurboQuant_EncodesTheDeltaedProjections(string which)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = new Q4eLoraKit(); _disposables.Add(kit);
        var baseRig = Rig(spvDir);
        Assert.True(UseTq(baseRig.Vk, 8));
        var all = Q4eLoraKit.Sites(baseRig.Config, seed: 3, [1, 5]);
        var subset = which == "all" ? all : all.Where(x => Q4eLoraKit.Kind(x) == which).ToList();
        Assert.NotEmpty(subset);
        var merged = Rig(spvDir, Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.TqQsa, Q4eQuant.F32, editTensor: Q4eLoraKit.Merge(subset)));
        Assert.True(UseTq(merged.Vk, 8));
        var ids = Prompt(45, 21, baseRig.Config.VocabSize);

        float[] Run(Q4eRig r, DotLLM.Core.Lora.ILoraAdapter? ad)
        {
            r.Vk.ResetSequenceState();
            using var kv = r.Vk.CreateKvCache(128);
            using (var t = r.Vk.Forward(ids.AsSpan(0, 41).ToArray(), Pos(41), -1, kv, ad, null)) { }
            float[] last = [];
            for (int i = 41; i < ids.Length; i++)
                using (var t = r.Vk.Forward([ids[i]], [i], -1, kv, ad, null)) last = Q4eRig.Row(t, 0);   // the decode rows READ the delta'd codes of the prefill
            return last;
        }
        var baseline = Run(baseRig, null);
        var want = Run(merged, null);
        var got = Run(baseRig, kit.Adapter("tq-" + which, subset));
        double effect = RelL2(want, baseline), err = RelL2(want, got);
        _out.WriteLine($"{which}: effect {effect:E3} runtime-vs-merged {err:E3}");
        Assert.True(effect > 1e-3, $"{which}: merged equals base ({effect:E3}); the adapter does not reach the TurboQuant codes in this input");
        Assert.True(err < 0.05 * effect, $"{which}: runtime {err:E3} vs effect {effect:E3}");
    }
}

/// <summary>
/// TEST ORACLE ONLY (#2299): decodes a TurboQuant layer's codes back to F32 in the ORIGINAL space into scratch (the full-history expansion production forbids), so the
/// unchanged F32 attention can run on them. Plugged into the model through <c>TqOracleDecode</c>; lives in the test assembly so production carries no expansion code.
/// Allocate with <see cref="Prepare"/> BEFORE a forward records.
/// </summary>
internal sealed class TqScratchOracle : IDisposable
{
    private readonly Q4eRig _rig;
    private readonly TurboQuantDequantF32Kernel _deq;
    private VulkanDevice.Buffer? _k, _v;

    public TqScratchOracle(Q4eRig rig, string spvDir) { _rig = rig; _deq = TurboQuantDequantF32Kernel.Create(rig.Device, spvDir); }

    public void Prepare(VulkanNemotronHKvCache cache)
    {
        var l = cache.TurboQuantLayout!.Value;
        long bytes = (long)cache.MaxLength * l.NumKvHeads * l.HeadDim * sizeof(float);
        if (_k is not null && _k.Size >= bytes) return;
        _k?.Dispose(); _v?.Dispose();
        _k = _rig.Device.AllocateDeviceLocal(bytes); _v = _rig.Device.AllocateDeviceLocal(bytes);
        _rig.Vk.InvalidateCoreCaches();
    }

    public (VulkanDevice.Buffer K, VulkanDevice.Buffer V) Decode(nint cmd, VulkanNemotronHKvCache cache, int layer, int seqKv)
    {
        var l = cache.TurboQuantLayout!.Value;
        if (_k is null || _k.Size < (long)cache.MaxLength * l.NumKvHeads * l.HeadDim * sizeof(float))
            throw new InvalidOperationException("TqScratchOracle.Prepare(cache) must run before the forward records.");
        var ops = cache.TqOperands(layer);
        float inv = cache.TqConstants!.InvSqrtD;
        _deq.Record(cmd, cache.GetKeysBuffer(layer), ops.KeyNorms, ops.Centroids, cache.TqSignsK, _k, seqKv * l.NumKvHeads, l.HeadDim, l.NumKvHeads, l.MseBits, l.CodeUintsPerVec, inv, l.Norm);
        _deq.Record(cmd, cache.GetValuesBuffer(layer), ops.ValueNorms, ops.Centroids, cache.TqSignsV, _v!, seqKv * l.NumKvHeads, l.HeadDim, l.NumKvHeads, l.MseBits, l.CodeUintsPerVec, inv, l.Norm);
        DotLLM.Vulkan.Kernels.KernelSupport.ComputeToComputeBarrier(cmd);
        return (_k, _v!);
    }

    public void Dispose() { _k?.Dispose(); _v?.Dispose(); _deq.Dispose(); _rig.Vk.InvalidateCoreCaches(); }
}
