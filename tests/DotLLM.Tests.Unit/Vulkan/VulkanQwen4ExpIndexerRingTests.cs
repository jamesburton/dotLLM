using System.Runtime.InteropServices;
using DotLLM.Cpu.Kernels;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2306: the Vulkan qwen4exp QSA indexer keeps F16 pooled keys plus a small raw-key RING (the incomplete block's rows) instead of a raw row per position.
/// Kernel level: pooling through the ring is bit-identical to pooling the whole key list in one shot for every chunk schedule (decode, ragged prefill, verify,
/// chunks longer than the ring) and agrees with the CPU oracle <see cref="Qwen4ExpIndexerCache"/> to F16 rounding; selection from F16 pooled keys is compared with
/// selection from the F32 oracle. Model level (sparse regime from 20 tokens): a verify-row rollback and a checkpoint restore, both of which re-read the tail rows
/// of an already-pooled block, equal a fresh run.
/// </summary>
[Trait("Category", "GPU")]
[Collection(QwenMoeVulkanSwitchCollection.Name)]
public sealed class VulkanQwen4ExpIndexerRingTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpIndexerRingTests(ITestOutputHelper output) => _out = output;

    private static float[] Rand(Random rng, long n, float scale = 1f)
    {
        var a = new float[n];
        for (long i = 0; i < n; i++) a[i] = scale * (float)(rng.NextDouble() * 2 - 1);
        return a;
    }

    /// <summary>Decodes <paramref name="count"/> F16 values packed two per word.</summary>
    internal static float[] DecodeHalves(uint[] words, int count)
    {
        var r = new float[count];
        for (int i = 0; i < count; i++) r[i] = (float)BitConverter.UInt16BitsToHalf((ushort)(words[i >> 1] >> ((i & 1) * 16)));
        return r;
    }

    /// <summary>
    /// Feeds <paramref name="raw"/> (<c>[tokens, dim]</c>) through the model's record sequence (pool the blocks the chunk completes from ring + chunk, then write the
    /// ring), one submission per chunk, chunk sizes cycling through <paramref name="chunks"/>. Returns the F16 pooled words of the first <paramref name="blocks"/> blocks.
    /// </summary>
    internal static uint[] PoolThroughRing(VulkanDevice device, Qwen4ExpQsaKernels k, float[] raw, float[] gamma, int dim, int ropeDim, int block, float eps, float theta,
        int blocks, int[] chunks)
    {
        int tokens = raw.Length / dim;
        using var ring = device.AllocateDeviceLocal((long)Qwen4ExpQsaKernels.RingRows * dim * 4);
        using var bGamma = device.AllocateDeviceLocal(dim * 4L);
        using var pooled = device.AllocateDeviceLocal(((long)tokens / block + 2) * dim * 2);
        int maxChunk = chunks.Max();
        using var chunk = device.AllocateDeviceLocal((long)maxChunk * dim * 4);
        device.Upload(gamma, bGamma);
        device.Upload(new float[(long)Qwen4ExpQsaKernels.RingRows * dim], ring);   // junk (zero) ring: nothing may be read from a slot that was not written
        int at = 0, ci = 0;
        while (at < tokens)
        {
            int n = Math.Min(chunks[ci++ % chunks.Length], tokens - at);
            device.Upload(raw.AsSpan(at * dim, n * dim).ToArray(), chunk);
            using var ctx = device.CreateSubmitContext();
            ctx.Begin();
            KernelSupport.HostToComputeBarrier(ctx.CommandBuffer);
            int firstBlock = at / block, endBlock = (at + n) / block;
            k.RecordPool(ctx.CommandBuffer, ring, 0, chunk, at, bGamma, pooled, firstBlock, endBlock - firstBlock, dim, ropeDim, block, eps, theta);
            if (n > Qwen4ExpQsaKernels.RingRows - block + 1) KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            k.RecordRingWrite(ctx.CommandBuffer, chunk, ring, 0, at, n, dim);
            KernelSupport.ComputeToHostBarrier(ctx.CommandBuffer);
            ctx.SubmitAndWait();
            at += n;
        }
        var words = new uint[(blocks * dim + 1) / 2];
        var all = new float[((long)tokens / block + 2) * dim / 2];
        device.Download(pooled, all);
        MemoryMarshal.AsBytes<float>(all.AsSpan()).Slice(0, words.Length * 4).CopyTo(MemoryMarshal.AsBytes<uint>(words.AsSpan()));
        return words;
    }

    public static IEnumerable<object[]> Schedules() => new[]
    {
        new object[] { "decode-1", new[] { 1 } },
        new object[] { "ragged", new[] { 3, 5, 7 } },
        new object[] { "verify-5-then-1", new[] { 5, 1, 1, 1 } },
        new object[] { "chunk-64", new[] { 64 } },
        new object[] { "ring-sized-and-longer", new[] { 61, 62, 63, 64, 65, 129 } },
        new object[] { "prefill-then-decode", new[] { 300, 1, 1, 1, 1, 1, 1, 1 } },
    };

    [SkippableTheory]
    [MemberData(nameof(Schedules))]
    public void Pool_ThroughTheRing_IsBitIdenticalToOneShot_AndTracksTheCpuOracle(string name, int[] chunks)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var k = Qwen4ExpQsaKernels.Create(device, spvDir);
        const int Dim = 128, Rope = 64, Block = 4, Tokens = 1203;   // 1203 % 4 = 3: a three-row tail at the end
        float theta = 1.0e7f, eps = 1e-6f;
        var rng = new Random(23);
        var raw = Rand(rng, (long)Tokens * Dim);
        var gamma = Rand(rng, Dim, 0.5f); for (int i = 0; i < Dim; i++) gamma[i] += 1f;
        int blocks = Tokens / Block;

        var oneShot = PoolThroughRing(device, k, raw, gamma, Dim, Rope, Block, eps, theta, blocks, [Tokens]);   // one chunk: every row comes from the chunk, the ring is never read
        var viaRing = PoolThroughRing(device, k, raw, gamma, Dim, Rope, Block, eps, theta, blocks, chunks);
        Assert.Equal(oneShot, viaRing);   // bit-identical F16 words
        Assert.Contains(oneShot, w => w != 0);

        int maxPos = Tokens + 8;
        var cos = new float[(long)maxPos * (Rope / 2)]; var sin = new float[cos.Length];
        RoPE.PrecomputeFrequencyTable(maxPos, Rope, theta, cos, sin);
        using var cache = new Qwen4ExpIndexerCache(Dim, Block);
        cache.Append(raw, Tokens, gamma, eps, cos, sin, Rope);
        var oracle = cache.Pooled.Slice(0, blocks * Dim).ToArray();
        var got = DecodeHalves(viaRing, blocks * Dim);
        double num = 0, den = 0;
        for (int i = 0; i < got.Length; i++) { double d = got[i] - (float)(Half)oracle[i]; num += d * d; den += (double)oracle[i] * oracle[i]; }
        _out.WriteLine($"{name}: relL2 vs the CPU oracle (F16-rounded) {Math.Sqrt(num / den):E3}");
        Assert.True(Math.Sqrt(num / den) < 1e-4, $"{name}: pooled keys diverge from the oracle");
    }

    /// <summary>
    /// Top-k block selection from F16 pooled keys vs from the F32 oracle pooled keys, on keys shaped like the real indexer's (a spread of block scales).
    /// Reports flipped blocks; a flip can only happen at the budget boundary, so the symmetric difference per query is bounded and the total is tiny.
    /// </summary>
    [SkippableFact]
    public void Selection_FromF16PooledKeys_MatchesF32PooledKeys_ExceptBoundaryNoise()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var k = Qwen4ExpQsaKernels.Create(device, spvDir);
        const int Heads = 4, Dim = 128, Rope = 64, Block = 4, Tokens = 8192, Budget = 512, Queries = 48;
        float theta = 1.0e7f, eps = 1e-6f;
        var rng = new Random(31);
        var raw = Rand(rng, (long)Tokens * Dim);
        var gamma = Rand(rng, Dim, 0.5f); for (int i = 0; i < Dim; i++) gamma[i] += 1f;
        int blocks = Tokens / Block;
        var words = PoolThroughRing(device, k, raw, gamma, Dim, Rope, Block, eps, theta, blocks, [128]);
        var pooled16 = DecodeHalves(words, blocks * Dim);

        int maxPos = Tokens + 8;
        var cos = new float[(long)maxPos * (Rope / 2)]; var sin = new float[cos.Length];
        RoPE.PrecomputeFrequencyTable(maxPos, Rope, theta, cos, sin);
        using var cache = new Qwen4ExpIndexerCache(Dim, Block);
        cache.Append(raw, Tokens, gamma, eps, cos, sin, Rope);
        var pooled32 = cache.Pooled.Slice(0, blocks * Dim).ToArray();

        int flips = 0, selected = 0, worstQuery = 0;
        for (int q = 0; q < Queries; q++)
        {
            var iq = Rand(rng, Heads * Dim);
            int nb = blocks - q;
            var s32 = new float[nb]; var s16 = new float[nb];
            Qwen4ExpQsa.ScoreBlocksScalar(iq, Heads, Dim, pooled32, nb, s32);
            Qwen4ExpQsa.ScoreBlocksScalar(iq, Heads, Dim, pooled16, nb, s16);
            var a = TopK(s32, Budget); var b = TopK(s16, Budget);
            int diff = a.Except(b).Count();
            flips += diff; selected += Budget; worstQuery = Math.Max(worstQuery, diff);
        }
        _out.WriteLine($"selection F16-pooled vs F32-pooled over {Queries} queries x {Budget} blocks of {blocks}: {flips} flipped blocks ({100.0 * flips / selected:F3} %), worst query {worstQuery}");
        Assert.True(worstQuery <= 4, $"a query flipped {worstQuery} blocks: F16 pooling moved more than the boundary");
        Assert.True(flips <= selected / 200, $"{flips} of {selected} selected blocks flipped");
    }

    private static int[] TopK(float[] scores, int k)
    {
        var order = Enumerable.Range(0, scores.Length).ToArray();
        Array.Sort(order, (a, b) => { int c = scores[b].CompareTo(scores[a]); return c != 0 ? c : a.CompareTo(b); });
        return order.Take(k).ToArray();
    }

    // ───────────────────────── whole model: the tail rows survive a rollback ─────────────────────────

    private static byte[] SmallBudgetModel() => Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Tiny with { Budget = 16, Context = 512 }, Q4eQuant.F32);

    private static int[] Prompt(int n, int seed, int vocab) { var r = new Random(seed); return Enumerable.Range(0, n).Select(_ => r.Next(6, vocab)).ToArray(); }
    private static int[] Pos(int n, int start = 0) => Enumerable.Range(start, n).ToArray();
    private static unsafe float[] Rows(DotLLM.Core.Tensors.ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    private static double RelL2(float[] a, float[] b)
    {
        double n = 0, d = 0;
        for (int i = 0; i < a.Length; i++) { double x = a[i] - b[i]; n += x * x; d += (double)a[i] * a[i]; }
        return Math.Sqrt(n / Math.Max(d, 1e-30));
    }

    /// <summary>Last-row logits of a forward that returns every row.</summary>
    private static float[] Last(float[] all, int vocab) => all.AsSpan(all.Length - vocab).ToArray();

    [SkippableFact]
    public void CheckpointRestore_RewritesTheTailRows_AfterTheRingWasOverwritten()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(SmallBudgetModel(), spvDir);
        int V = rig.Config.VocabSize;
        var ids = Prompt(26 + 70 + 6, 5, V);   // 26 % 4 = 2: the checkpoint holds a two-row tail; 70 later rows overwrite its ring slots
        const int Pre = 26, Detour = 70, Tail = 6;

        float[] Run(bool detour, VulkanQwen4ExpTransformerModel.CheckpointMutant mutant)
        {
            rig.Vk.ResetSequenceState();
            using var kv = rig.Vk.CreateKvCache(256);
            rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kv).Dispose();
            if (detour)
            {
                var cp = rig.Vk.CheckpointRecurrentState();
                rig.Vk.Forward(ids.AsSpan(Pre, Detour), Pos(Detour, Pre), -1, kv).Dispose();   // a different continuation: the ring slots of rows 24, 25 are overwritten
                rig.Vk.CheckpointMutation = mutant;
                try { rig.Vk.RestoreRecurrentState(cp); } finally { rig.Vk.CheckpointMutation = VulkanQwen4ExpTransformerModel.CheckpointMutant.None; }
                (cp as IDisposable)?.Dispose();
                kv.Rollback(Pre);
            }
            // Same next tokens either way, appended after row 26: rows 26.. complete block 6 from the two tail rows.
            var next = ids.AsSpan(Pre + Detour, Tail).ToArray();
            return Last(Rows(rig.Vk.Forward(next, Pos(Tail, Pre), -1, kv)), V);
        }

        var fresh = Run(false, VulkanQwen4ExpTransformerModel.CheckpointMutant.None);
        var restored = Run(true, VulkanQwen4ExpTransformerModel.CheckpointMutant.None);
        var broken = Run(true, VulkanQwen4ExpTransformerModel.CheckpointMutant.SkipIndexerRing);
        _out.WriteLine($"restored vs fresh relL2 {RelL2(fresh, restored):E3}; ring not restored vs fresh relL2 {RelL2(fresh, broken):E3}");
        Assert.True(RelL2(fresh, restored) < 1e-5, "a restored checkpoint must continue exactly like a fresh run");
        Assert.True(RelL2(fresh, broken) > 100 * Math.Max(RelL2(fresh, restored), 1e-7), "control: skipping the ring restore must be visible");
    }

    [SkippableTheory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void RowRestore_RereadsTheTailRows_OfThePreviouslyPooledBlock(int r)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var geo = Qwen4ExpRandomGguf.Tiny with { Budget = 16, Context = 512 };
        using var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(geo, Q4eQuant.F32), spvDir);
        string head = Path.Combine(Path.GetTempPath(), $"dotllm-q4e-ring-mtp-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(geo, Q4eQuant.F32, 0xBEEF01u));
        try { rig.Vk.AttachMtpHead(head); } finally { try { File.Delete(head); } catch (IOException) { } }
        Skip.IfNot(rig.Vk.SupportsRecurrentRowSnapshots, "snapshot scan kernel not built");
        int V = rig.Config.VocabSize;
        var ids = Prompt(40, 9, V);
        const int Pre = 26;   // sparse from 20 tokens; 26 % 4 = 2

        rig.Vk.ResetSequenceState();
        using var kvA = rig.Vk.CreateKvCache(128);
        using var stA = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(128)!;
        rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kvA, null, stA).Dispose();
        rig.Vk.ForwardWithRecurrentSnapshots(ids.AsSpan(Pre, 5), Pos(5, Pre), -1, kvA, stA).Dispose();   // pools blocks 6 (rows 24..27) and 7 (28..31)
        rig.Vk.RestoreRecurrentStateToRow(r);
        kvA.Rollback(Pre + r + 1); stA.Rollback(Pre + r + 1);
        var a = Rows(rig.Vk.Forward(ids.AsSpan(Pre + 5, 3), Pos(3, Pre + r + 1), -1, kvA, null, stA, false));   // re-completes the rolled-back blocks with different rows

        rig.Vk.ResetSequenceState();
        using var kvB = rig.Vk.CreateKvCache(128);
        using var stB = (VulkanQwen4ExpMtpState)rig.Vk.CreateMtpState(128)!;
        rig.Vk.Forward(ids.AsSpan(0, Pre), Pos(Pre), -1, kvB, null, stB).Dispose();
        rig.Vk.Forward(ids.AsSpan(Pre, r + 1), Pos(r + 1, Pre), -1, kvB, null, stB).Dispose();
        var b = Rows(rig.Vk.Forward(ids.AsSpan(Pre + 5, 3), Pos(3, Pre + r + 1), -1, kvB, null, stB, false));

        double rel = RelL2(b, a);
        _out.WriteLine($"row {r}: logits after the re-completing forward, relL2 vs the shorter forward {rel:E3}");
        Assert.True(rel < 1e-3, $"restoring to row {r}: relL2 {rel:E3}");
    }
}
