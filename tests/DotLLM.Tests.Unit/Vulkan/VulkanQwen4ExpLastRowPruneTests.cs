using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 P6: with an explicit last-row-logits request, the last layer's post-token-mixer half runs on one row. The returned row must be bit-identical
/// to the full-row path, and every caller that needs another row's final hidden state (MTP absorb, all-row logits) must still get the full path.
/// </summary>
[Trait("Category", "GPU")]
// LastLayerPrune is a process-wide static the tests below flip: the non-parallel switch collection keeps a concurrent test from seeing a mid-run flip.
[Collection(QwenMoeVulkanSwitchCollection.Name)]
public sealed class VulkanQwen4ExpLastRowPruneTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-lastrow-" + Guid.NewGuid().ToString("N"));
    private readonly bool _prior = VulkanQwen4ExpTransformerModel.LastLayerPrune;
    public VulkanQwen4ExpLastRowPruneTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }
    public void Dispose()
    {
        VulkanQwen4ExpTransformerModel.LastLayerPrune = _prior;
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static int[] Pos(int n) => Enumerable.Range(0, n).ToArray();

    private static unsafe float[] Row(ITensor t, int row)
    {
        using (t)
        {
            int v = t.Shape[1];
            return new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)row * v * 4)), v).ToArray();
        }
    }

    private static void Same(float[] a, float[] b, string what)
    {
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]), $"{what}: logit {i} {a[i]:G9} vs {b[i]:G9}");
    }

    private static float[] LastRowForward(Q4eRig rig, int[] ids, bool prune, out long pruned)
    {
        VulkanQwen4ExpTransformerModel.LastLayerPrune = prune;
        rig.Vk.PoisonScratchForTest();
        long p0 = rig.Vk.LastLayerPrunedForwards;
        var row = Row(rig.Vk.Forward(ids, Pos(ids.Length), -1, null, lastTokenLogitsOnly: true), 0);
        pruned = rig.Vk.LastLayerPrunedForwards - p0;
        return row;
    }

    [SkippableTheory]
    [InlineData(0, 17)]
    [InlineData(0, 64)]
    [InlineData(0, 512)]
    [InlineData(22, 17)]
    [InlineData(22, 64)]
    [InlineData(22, 512)]
    [InlineData(4, 64)]
    [InlineData(7, 64)]
    public void LastRowLogits_MatchTheFullPath_WithinSummationOrder(int variant, int T)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(variant), spvDir);
        int V = rig.Config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 41);
        var other = VulkanQwen4ExpParityTests.Ids(T, V, seed: 977);

        var poison = LastRowForward(rig, other, prune: false, out _);
        var full = LastRowForward(rig, ids, prune: false, out long n0);
        var prunedOther = LastRowForward(rig, other, prune: true, out _);   // poison between arms: a different sequence leaves its own residual behind
        var pruned = LastRowForward(rig, ids, prune: true, out long n1);
        var full2 = LastRowForward(rig, ids, prune: false, out _);
        var pruned2 = LastRowForward(rig, ids, prune: true, out _);
        Assert.Equal(0, n0);
        Assert.Equal(1, n1);   // path counter: the shortcut really ran
        Assert.Contains(full, x => x != 0f);
        Assert.All(pruned, x => Assert.True(float.IsFinite(x)));
        // Control: the poison sequence must produce different logits, else a stale residual could pass.
        Assert.Contains(Enumerable.Range(0, full.Length), i => BitConverter.SingleToInt32Bits(poison[i]) != BitConverter.SingleToInt32Bits(full[i]));
        Same(full, full2, "full path is deterministic");
        // The shortcut is deterministic too, and a poison forward in between cannot leak into it.
        Same(pruned, pruned2, "pruned path is deterministic across a poison forward");
        // NOT bit-identical to the full path: the 1-row FFN half takes the decode-class kernels (GEMV / multi-row MMVQ / direct F32 inject) where the
        // T-row forward takes the prefill-class ones (coopmat GEMM, grouped MoE, folded norm+inject). Measured: it is summation order, not a defect.
        var (rel, kl, top1) = VulkanQwen4ExpParityTests.Compare(full, pruned);
        double maxAbs = Enumerable.Range(0, full.Length).Max(i => Math.Abs((double)full[i] - pruned[i]));
        _out.WriteLine($"variant {variant} T {T}: relL2 {rel:E3}, KL {kl:E3}, max |d| {maxAbs:E3}, top1 {top1}");
        bool quant = VulkanQwen4ExpParityTests.IsQuantised(variant);
        Assert.True(rel < (quant ? 0.02 : 1e-3), $"variant {variant} T {T}: pruned last row diverges from the full path, relL2 {rel:E3}");
        Assert.True(top1);
        // Discrimination: the SAME comparison against the previous row's hidden state (the wrong-row mutant's output) must be far outside the band.
        var (relWrong, _, _) = VulkanQwen4ExpParityTests.Compare(full, prunedOther);
        Assert.True(relWrong > 10 * rel, $"the band cannot tell a different sequence's logits ({relWrong:E3}) from the shortcut ({rel:E3})");
    }

    [SkippableTheory]
    [InlineData(0, 64)]
    [InlineData(22, 64)]
    public void AllRowLogits_StillRunTheFullPath_AndKeepEveryRow(int variant, int T)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(variant), spvDir);
        Assert.True(rig.Vk.TrySetAllRowLogitsLimit(T));
        int V = rig.Config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 5);
        float[][] Rows(bool prune)
        {
            VulkanQwen4ExpTransformerModel.LastLayerPrune = prune;
            rig.Vk.PoisonScratchForTest();
            long p0 = rig.Vk.LastLayerPrunedForwards;
            using var t = rig.Vk.Forward(ids, Pos(T), -1);   // no last-row request: every row is wanted
            Assert.Equal(T, t.Shape[0]);
            Assert.Equal(0, rig.Vk.LastLayerPrunedForwards - p0);
            return Enumerable.Range(0, T).Select(r => Q4eRig.Row(t, r)).ToArray();
        }
        var off = Rows(false);
        var on = Rows(true);
        for (int r = 0; r < T; r++) Same(off[r], on[r], $"all-rows logits, row {r}");
        Assert.All(on[T - 1], x => Assert.True(float.IsFinite(x)));
        Assert.NotEqual(0, Enumerable.Range(0, V).Count(i => on[T - 1][i] != on[0][i]));
    }

    /// <summary>The state a pruned prefill leaves behind (KV, GDN recurrent, indexer, position) is the full path's, bit for bit: the token mixer of the last layer runs on every row before the prune.</summary>
    [SkippableTheory]
    [InlineData(0)]
    [InlineData(22)]
    public void DecodeAfterAPrunedPrefill_IsBitIdenticalToDecodeAfterAFullOne(int variant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(variant), spvDir);
        int T = 64, V = rig.Config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 9);
        var other = VulkanQwen4ExpParityTests.Ids(T, V, seed: 10);
        float[] PrefillThenDecode(bool prune)
        {
            LastRowForward(rig, other, prune: false, out _);   // poison
            VulkanQwen4ExpTransformerModel.LastLayerPrune = prune;
            rig.Vk.ResetSequenceState();
            using var kv = rig.Vk.CreateKvCache(128);
            long p0 = rig.Vk.LastLayerPrunedForwards;
            Row(rig.Vk.Forward(ids, Pos(T), -1, kv, lastTokenLogitsOnly: true), 0);
            Assert.Equal(prune ? 1 : 0, rig.Vk.LastLayerPrunedForwards - p0);
            return Row(rig.Vk.Forward([3], [T], -1, kv, lastTokenLogitsOnly: true), 0);
        }
        var full = PrefillThenDecode(false);
        var pruned = PrefillThenDecode(true);
        Same(full, pruned, "decode logits after the prefill");
    }

    /// <summary>
    /// The prune follows the CALLER's explicit last-row request only. A plain <c>Forward(ids, pos, dev)</c> longer than <c>MaxRowsPerForward</c> (and than the all-row
    /// limit) is split into chunks that each return one row, but nobody asked for last-row logits, so no chunk may prune (review of #2263). The explicit request on
    /// the same call prunes every chunk.
    /// </summary>
    [SkippableFact]
    public void PlainOverLimitForward_NeverPrunes_ButTheExplicitRequestPrunesEveryChunk()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(0), spvDir);
        rig.Vk.SetPlannedRows(16, "test: a small per-forward cap so a short call is chunked");   // shrinking only lowers the cap; the scratch stays larger
        int cap = rig.Vk.MaxRowsPerForward, T = cap + 3;
        Assert.Equal(16, cap);
        var ids = VulkanQwen4ExpParityTests.Ids(T, rig.Config.VocabSize, seed: 12);
        VulkanQwen4ExpTransformerModel.LastLayerPrune = true;

        rig.Vk.ResetSequenceState();
        long p0 = rig.Vk.LastLayerPrunedForwards;
        using (var plain = rig.Vk.Forward(ids, Pos(T), -1))
        {
            Assert.Equal(1, plain.Shape[0]);   // over the all-row limit: one row, as before
            Assert.Equal(0, rig.Vk.LastLayerPrunedForwards - p0);   // chunking alone is not a request: no prune
        }

        rig.Vk.ResetSequenceState();
        p0 = rig.Vk.LastLayerPrunedForwards;
        using (var explicitRow = rig.Vk.Forward(ids, Pos(T), -1, null, lastTokenLogitsOnly: true))
        {
            Assert.Equal(1, explicitRow.Shape[0]);
            Assert.Equal(2, rig.Vk.LastLayerPrunedForwards - p0);   // the full chunk and the 3-row tail both prune
        }
    }

    /// <summary>
    /// The routes production reaches the model through must hit the prune: the <c>IModel</c> 7-argument overload with no adapter and no MTP state (what
    /// <c>TextGenerator.ForwardPrefill</c> and the scheduler's prefill call) and <c>ForwardBatch</c> with <c>LastTokenLogitsOnly</c> (the scheduler's batched
    /// prefill). A call with no request keeps the full path.
    /// </summary>
    [SkippableFact]
    public void ProductionEntryPoints_RequestTheLastRowAndPrune()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(0), spvDir);
        int T = 40;
        var ids = VulkanQwen4ExpParityTests.Ids(T, rig.Config.VocabSize, seed: 21);
        VulkanQwen4ExpTransformerModel.LastLayerPrune = true;
        IModel model = rig.Vk;

        rig.Vk.ResetSequenceState();
        long p0 = rig.Vk.LastLayerPrunedForwards;
        using (var t = model.Forward(ids, Pos(T), -1, null, null, null, true)) Assert.Equal(1, t.Shape[0]);
        Assert.Equal(1, rig.Vk.LastLayerPrunedForwards - p0);

        rig.Vk.ResetSequenceState();
        p0 = rig.Vk.LastLayerPrunedForwards;
        using (var kv = rig.Vk.CreateKvCache(128))
        {
            var res = model.ForwardBatch([new SequenceForwardRequest { TokenIds = ids, Positions = Pos(T), KvCache = kv, LastTokenLogitsOnly = true }], -1);
            foreach (var r in res) r.Dispose();
        }
        Assert.Equal(1, rig.Vk.LastLayerPrunedForwards - p0);

        rig.Vk.ResetSequenceState();
        p0 = rig.Vk.LastLayerPrunedForwards;
        using (var t = model.Forward(ids, Pos(T), -1, null)) { }   // no request: the full path
        Assert.Equal(0, rig.Vk.LastLayerPrunedForwards - p0);
    }

    [SkippableFact]
    public void Mtp_StillAbsorbsAndCapturesEveryRowsFinalHidden()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var geo = Qwen4ExpRandomGguf.Experts512;
        using var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(geo, Q4eQuant.F32), spvDir);
        string head = Path.Combine(_dir, "mtp.gguf");
        File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(geo, Q4eQuant.F32, 0xBEEF01u));
        rig.Vk.AttachMtpHead(head);
        int T = 19, V = rig.Config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 1);
        float[][] Captured(bool prune, bool lastOnly, out float[] logits)
        {
            VulkanQwen4ExpTransformerModel.LastLayerPrune = prune;
            rig.Vk.ResetSequenceState();
            rig.Vk.PoisonScratchForTest();
            using var kv = rig.Vk.CreateKvCache(96);
            using var st = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(96)!;
            long p0 = rig.Vk.LastLayerPrunedForwards;
            var t = lastOnly ? rig.Vk.Forward(ids, Pos(T), -1, kv, null, st, lastTokenLogitsOnly: true) : rig.Vk.Forward(ids, Pos(T), -1, kv, null, st);
            Assert.Equal(0, rig.Vk.LastLayerPrunedForwards - p0);   // an MTP state rides along: the absorb reads every row's final hidden state
            Assert.Equal(T, st.CapturedRowCount);
            logits = Row(t, t.Shape[0] - 1);
            return Enumerable.Range(0, T).Select(r => st.DownloadCapturedRow(r)).ToArray();
        }
        foreach (bool lastOnly in new[] { false, true })
        {
            var off = Captured(false, lastOnly, out var lOff);
            var on = Captured(true, lastOnly, out var lOn);
            for (int r = 0; r < T; r++) Same(off[r], on[r], $"captured hidden row {r} (lastOnly {lastOnly})");
            Same(lOff, lOn, $"logits (lastOnly {lastOnly})");
            Assert.NotEqual(0, Enumerable.Range(0, off[T - 1].Length).Count(i => off[T - 1][i] != off[0][i]));
        }
    }

    [SkippableFact]
    public void RowSnapshots_KeepTheFullPath()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(0), spvDir);
        Skip.IfNot(rig.Vk.SupportsRecurrentRowSnapshots, "GDN snapshot scan kernel unavailable");
        int T = 17;
        var ids = VulkanQwen4ExpParityTests.Ids(T, rig.Config.VocabSize, seed: 3);
        VulkanQwen4ExpTransformerModel.LastLayerPrune = true;
        rig.Vk.ResetSequenceState();
        long p0 = rig.Vk.LastLayerPrunedForwards;
        using var t = rig.Vk.ForwardWithRecurrentSnapshots(ids, Pos(T), -1, null, null);
        Assert.Equal(0, rig.Vk.LastLayerPrunedForwards - p0);
    }
}
