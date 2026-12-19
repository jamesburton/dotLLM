using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// The compact TurboQuant ring (#2430) without a device. <see cref="VulkanKvCache.PlanTqMove"/> is the arithmetic of the four-buffer compaction
/// (K codes, V codes, K norms, V norms, each at its own row width); here its copies are APPLIED to byte arrays that stand in for the device
/// buffers while the real <see cref="SlidingWindowRows"/> planner drives a stream that wraps the ring many times. The assertion is the ring's
/// whole contract: after every append, every position still inside the attention window is readable at row <c>position - base</c> in all four
/// buffers with exactly the bytes written for it. The GPU twin (<c>MuseGlimmerVulkanTests.TqRing_*</c>) checks the same thing through real kernels.
/// </summary>
public sealed class VulkanTqRingPlanTests
{
    // Glimmer's real layout: 2 KV heads x head_dim 128, tq8: 32 code words per head vector, F16 norms.
    private const ulong CodeRow = 2UL * 32 * 4, NormRow = 2UL * 2;
    private const int Window = 4;

    private sealed class Slot
    {
        public byte[][] Buf = new byte[4][];   // 0 K codes, 1 V codes, 2 K norms, 3 V norms
        public int Capacity;
        public static ulong RowOf(int buf) => buf < 2 ? CodeRow : NormRow;
        public void Alloc(int cap)
        {
            Capacity = cap;
            for (int i = 0; i < 4; i++) Buf[i] = new byte[(long)cap * (long)RowOf(i)];
        }
    }

    private static KvGeometry Geometry()
    {
        string path = Path.Combine(Path.GetTempPath(), "dotllm-tqring-" + Guid.NewGuid().ToString("N") + ".gguf");
        try
        {
            MuseGlimmerGgufTests.WriteSyntheticGguf(path);
            using var gguf = GgufFile.Open(path);
            ModelConfig cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
            return KvGeometry.FromConfig(cfg, compactSlidingWindows: true);
        }
        finally { File.Delete(path); }
    }

    /// <summary>The byte pattern of one row of one buffer for one position: distinct per (position, buffer, byte).</summary>
    private static byte Pat(int pos, int buf, int i) => (byte)(pos * 31 + buf * 7 + i * 3 + 1);

    private static void Copy(byte[] src, ulong so, byte[] dst, ulong d, ulong n) => Array.Copy(src, (long)so, dst, (long)d, (long)n);

    private static void ApplyMove(Slot s, WindowMove m, byte[] scratch)
    {
        var plan = VulkanKvCache.PlanTqMove(m, CodeRow, NormRow);
        foreach (var c in plan.ToScratch)
        {
            if (plan.Staged) Copy(s.Buf[c.Buffer], c.SrcOffset, scratch, c.DstOffset, c.Bytes);
            else Copy(s.Buf[c.Buffer], c.SrcOffset, s.Buf[c.Buffer], c.DstOffset, c.Bytes);
        }
        if (plan.Staged)
            foreach (var c in plan.FromScratch) Copy(scratch, c.SrcOffset, s.Buf[c.Buffer], c.DstOffset, c.Bytes);
    }

    /// <summary>One append of <paramref name="n"/> positions starting at <paramref name="pos"/>, in the cache's order: grow first, then compact, then write at row = position - base.</summary>
    private static void Append(SlidingWindowRows rows, Slot s, int layer, int pos, int n, int currentLength, byte[] scratch)
    {
        // EnsureWindowCapacity: a Resize move allocates the bigger buffers and carries the kept rows over, then commits.
        if (rows.TryPlan(layer, pos, pos + n - 1, currentLength, out var g) && g.Resize)
        {
            var old = s.Buf.ToArray();
            s.Alloc(g.Capacity);
            for (int i = 0; i < 4; i++) Copy(old[i], (ulong)g.Shift * Slot.RowOf(i), s.Buf[i], 0, (ulong)g.Keep * Slot.RowOf(i));
            rows.Commit(layer, g);
        }
        // RecordWindowMoveTq
        if (rows.TryPlan(layer, pos, pos + n - 1, currentLength, out var m))
        {
            Assert.False(m.Resize);
            if (m.Shift > 0 && m.Keep > 0) ApplyMove(s, m, scratch);
            rows.Commit(layer, m);
        }
        // the encode writes row = position - base
        int b = rows.BaseOf(layer);
        for (int p = pos; p < pos + n; p++)
            for (int buf = 0; buf < 4; buf++)
                for (int i = 0; i < (int)Slot.RowOf(buf); i++)
                    s.Buf[buf][(long)(p - b) * (long)Slot.RowOf(buf) + i] = Pat(p, buf, i);
    }

    private static void AssertWindowIntact(SlidingWindowRows rows, Slot s, int layer, int length)
    {
        int b = rows.BaseOf(layer), lo = Math.Max(b, length - Window);
        for (int p = lo; p < length; p++)
            for (int buf = 0; buf < 4; buf++)
                for (int i = 0; i < (int)Slot.RowOf(buf); i++)
                    Assert.True(s.Buf[buf][(long)(p - b) * (long)Slot.RowOf(buf) + i] == Pat(p, buf, i),
                        $"position {p} (row {p - b}, base {b}) buffer {buf} byte {i} is not what was written for it");
    }

    [Theory]
    [InlineData(1, 1, 1500, 256)]    // pure decode from the start; the Vulkan alignment (bases move in 256-row steps: direct arm)
    [InlineData(8, 1, 1500, 256)]    // short prefill, then decode
    [InlineData(150, 1, 1500, 256)]  // a chunk longer than the ring's free half (grow), then decode
    [InlineData(64, 64, 1500, 256)]  // chunked prefill all the way
    [InlineData(1, 1, 1500, 1)]      // unaligned bases: small shifts, so the overlapping (staged through the scratch) arm runs too
    [InlineData(150, 1, 1500, 1)]
    [InlineData(64, 64, 1500, 1)]
    public void Ring_StreamThatWrapsManyTimes_KeepsEveryWindowRowReadableInAllFourBuffers(int first, int step, int total, int align)
    {
        KvGeometry g = Geometry();
        var rows = new SlidingWindowRows(g, total, growOnly: true, baseAlignment: align);
        int layer = Enumerable.Range(0, g.LayerCount).First(rows.IsWindowed);
        var slot = new Slot();
        slot.Alloc(rows.CapacityOf(layer));
        var scratch = new byte[(long)rows.MaxKeptRows(layer) * (long)(CodeRow * 2 + NormRow * 2)];
        int pos = 0, kinds = 0;
        for (int n = Math.Min(first, total); pos < total; n = Math.Min(step, total - pos))
        {
            int before = rows.BaseOf(layer);
            bool wouldMove = rows.TryPlan(layer, pos, pos + n - 1, pos, out var peek);
            if (wouldMove && !peek.Resize && peek.Shift > 0 && peek.Keep > 0) kinds |= peek.Shift >= peek.Keep ? 1 : 2;
            Append(rows, slot, layer, pos, n, pos, scratch);
            pos += n;
            AssertWindowIntact(rows, slot, layer, pos);
            Assert.True(rows.BaseOf(layer) >= before);
        }

        Assert.True(rows.BaseOf(layer) > 1000, "the ring never wrapped: the test would not see the base logic");
        Assert.True(kinds != 0, "no compaction ran");
        if (!(align == 1 && step == 64)) Assert.True((kinds & 1) != 0, $"the direct compaction arm never ran; saw mask {kinds}");
        if (align == 1 && step == 64) Assert.True((kinds & 2) != 0, "the overlapping (staged through the scratch) arm never ran");
    }

    [Fact]
    public void PlanTqMove_Overlap_StagesFourDisjointRegionsAtTheirOwnRowWidths()
    {
        var m = new WindowMove(Shift: 3, Keep: 10, NewBase: 3, Capacity: 100, Resize: false);   // Shift < Keep: source and destination overlap
        var plan = VulkanKvCache.PlanTqMove(m, CodeRow, NormRow);
        Assert.True(plan.Staged);
        ulong[] row = [CodeRow, CodeRow, NormRow, NormRow];
        ulong end = 0;
        for (int i = 0; i < 4; i++)
        {
            var c = plan.ToScratch[i];
            Assert.Equal(i, c.Buffer);
            Assert.Equal(3 * row[i], c.SrcOffset);
            Assert.Equal(10 * row[i], c.Bytes);
            Assert.Equal(end, c.DstOffset);            // regions are laid out back to back: no overlap, no gap
            Assert.Equal(0UL, c.DstOffset % 4);        // vkCmdCopyBuffer needs 4-aligned offsets
            end += c.Bytes;
            var b = plan.FromScratch[i];
            Assert.Equal((i, c.DstOffset, 0UL, c.Bytes), (b.Buffer, b.SrcOffset, b.DstOffset, b.Bytes));
        }
    }

    [Fact]
    public void PlanTqMove_NoOverlap_CopiesInPlaceAtTheirOwnRowWidths()
    {
        var m = new WindowMove(Shift: 40, Keep: 10, NewBase: 40, Capacity: 100, Resize: false);
        var plan = VulkanKvCache.PlanTqMove(m, CodeRow, NormRow);
        Assert.False(plan.Staged);
        Assert.Empty(plan.FromScratch);
        ulong[] row = [CodeRow, CodeRow, NormRow, NormRow];
        for (int i = 0; i < 4; i++)
            Assert.Equal((i, 40 * row[i], 0UL, 10 * row[i]), (plan.ToScratch[i].Buffer, plan.ToScratch[i].SrcOffset, plan.ToScratch[i].DstOffset, plan.ToScratch[i].Bytes));
    }
}
