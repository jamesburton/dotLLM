using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.PositionEncoding;
using Architecture = DotLLM.Core.Configuration.Architecture;
using DotLLM.Core.Vision;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Kernel-level tests of the Vulkan M-RoPE (<c>rope_mrope_f32.comp</c>) and the image-row injection (<c>embed_inject_f16_f32.comp</c>), issue #2073.
/// The oracle is the CPU <see cref="RoPERotation.ApplyMrope"/> on the Bonsai 2.5 geometry (ropeDim 64, 32 pairs, theta 1e7, sections [11,11,10,0]),
/// with DISTINCT t/y/x axes on a non-square 6x4 grid: equal axes cannot catch an axis-mapping bug.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMropeKernelTests
{
    private const int Heads = 4, KvHeads = 2, HeadDim = 128, RopeDim = 64;
    private const float Theta = 1e7f;
    private readonly ITestOutputHelper _out;
    public VulkanMropeKernelTests(ITestOutputHelper output) => _out = output;

    /// <summary>Two text rows, a 6x4 image (24 rows), three text rows: rows with distinct (t, y, x) from <see cref="MropePositions.Fill"/>.</summary>
    private static (int[] slots, int[] t, int[] y, int[] x) GridRows()
    {
        using var emb = new ImageEmbeddings(6, 4, 4, "h");
        var images = new[] { new ImageSpan(2, emb) };
        int n = 2 + 24 + 3;
        var slots = Enumerable.Range(0, n).ToArray();
        var t = new int[n]; var y = new int[n]; var x = new int[n];
        MropePositions.Fill(slots, images, t, y, x);
        return (slots, t, y, x);
    }

    private static float[] Random(int n, int seed)
    {
        var rng = new Random(seed);
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
        return a;
    }

    private static RoPERotation CpuRope() => new(new RoPEConfig(Theta: Theta, DimensionCount: RopeDim), Architecture.Qwen3HybridDense, RopeDim);

    private static float MaxAbsDiff(float[] a, float[] b)
    {
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    private static (float[] q, float[] k) RunGpu(string spvDir, float[] q0, float[] k0, int[] t, int[] y, int[] x, byte[] axis)
    {
        int n = t.Length;
        var pos3 = new int[3 * n];
        for (int r = 0; r < n; r++) { pos3[3 * r] = t[r]; pos3[3 * r + 1] = y[r]; pos3[3 * r + 2] = x[r]; }
        var axisWords = axis.Select(a => (uint)a).ToArray();
        using var dev = VulkanDevice.Create();
        using var kernel = MropeF32Kernel.Create(dev, spvDir);
        using var bq = dev.Allocate(q0.Length * 4L);
        using var bk = dev.Allocate(k0.Length * 4L);
        using var bp = dev.Allocate(pos3.Length * 4L);
        using var ba = dev.Allocate(axisWords.Length * 4L);
        dev.Upload(q0.AsSpan(), bq); dev.Upload(k0.AsSpan(), bk);
        dev.Upload(MemoryMarshal.AsBytes(pos3.AsSpan()), bp);
        dev.Upload(MemoryMarshal.AsBytes(axisWords.AsSpan()), ba);
        kernel.Launch(bq, bk, bp, ba, n, Heads, KvHeads, HeadDim, RopeDim, Theta);
        var q = new float[q0.Length]; var k = new float[k0.Length];
        dev.Download(bq, q); dev.Download(bk, k);
        return (q, k);
    }

    [SkippableFact]
    public void Mrope_DistinctAxes_MatchCpuApplyMrope_AndTheOracleSeparatesWrongMappings()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var (slots, t, y, x) = GridRows();
        int n = slots.Length;
        var q0 = Random(n * Heads * HeadDim, 1); var k0 = Random(n * KvHeads * HeadDim, 2);
        var axis = MropePositions.AxisPerPair(MropePositions.DefaultSections, RopeDim / 2);

        var cq = (float[])q0.Clone(); var ck = (float[])k0.Clone();
        CpuRope().ApplyMrope(cq, ck, t, y, x, axis, Heads, KvHeads, HeadDim);
        var (gq, gk) = RunGpu(spvDir, q0, k0, t, y, x, axis);
        float dq = MaxAbsDiff(cq, gq), dk = MaxAbsDiff(ck, gk);
        _out.WriteLine($"gpu vs cpu ApplyMrope: max|dq|={dq:E2} max|dk|={dk:E2}");
        Assert.True(dq < 2e-4f && dk < 2e-4f, $"dq={dq} dk={dk}");

        // The fixture must be able to tell the right mapping from the plausible wrong ones (axis swap, sectioned mapping, plain slot rope).
        float swapped = Diff(q0, k0, t, x, y, axis, gq);
        var sectioned = new byte[axis.Length];
        for (int j = 0; j < sectioned.Length; j++) sectioned[j] = (byte)(j < 11 ? 0 : j < 22 ? 1 : 2);
        float sect = Diff(q0, k0, t, y, x, sectioned, gq);
        float plain = Diff(q0, k0, slots, slots, slots, axis, gq);
        _out.WriteLine($"oracle separation from gpu: swapYx={swapped:E2} sectioned={sect:E2} plainSlot={plain:E2}");
        Assert.True(swapped > 1e-2f && sect > 1e-2f && plain > 1e-2f);
    }

    private static float Diff(float[] q0, float[] k0, int[] t, int[] y, int[] x, byte[] axis, float[] gpuQ)
    {
        var q = (float[])q0.Clone(); var k = (float[])k0.Clone();
        CpuRope().ApplyMrope(q, k, t, y, x, axis, Heads, KvHeads, HeadDim);
        return MaxAbsDiff(q, gpuQ);
    }

    [SkippableFact]
    public void Mrope_EqualAxes_IsBitIdenticalToPlainNeoxKernel()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int n = 37;
        var pos = Enumerable.Range(5, n).Select(p => p * 3).ToArray();   // spread, including large angles
        var q0 = Random(n * Heads * HeadDim, 3); var k0 = Random(n * KvHeads * HeadDim, 4);
        var axis = MropePositions.AxisPerPair(MropePositions.DefaultSections, RopeDim / 2);
        var (mq, mk) = RunGpu(spvDir, q0, k0, pos, pos, pos, axis);

        using var dev = VulkanDevice.Create();
        using var plain = RopeF32Kernel.Create(dev, spvDir);
        using var bq = dev.Allocate(q0.Length * 4L); using var bk = dev.Allocate(k0.Length * 4L); using var bp = dev.Allocate(n * 4L);
        dev.Upload(q0.AsSpan(), bq); dev.Upload(k0.AsSpan(), bk); dev.Upload(MemoryMarshal.AsBytes(pos.AsSpan()), bp);
        plain.Launch(bq, bk, bp, n, Heads, KvHeads, HeadDim, RopeDim, Theta, RopeF32Kernel.Variant.NeoX);
        var pq = new float[q0.Length]; var pk = new float[k0.Length];
        dev.Download(bq, pq); dev.Download(bk, pk);

        // The fourth-axis pairs (none with sections [11,11,10,0] over 32 pairs: sum 32, every pair has an axis) rotate at position 0 in M-RoPE, so
        // compare bitwise on every pair whose axis is 0..2 -- here all of them.
        Assert.All(axis, a => Assert.True(a < 3));
        Assert.True(pq.AsSpan().SequenceEqual(mq) && pk.AsSpan().SequenceEqual(mk), "M-RoPE with equal axes must equal the plain NeoX kernel bit for bit.");
    }

    [SkippableFact]
    public void EmbedInject_ReplacesSelectedRowsWithWidenedHalves_AndKeepsTheOthers()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int rows = 7, H = 64, compact = 3;
        var hidden = Random(rows * H, 5);
        var src = new Half[compact * H];
        var rng = new Random(6);
        for (int i = 0; i < src.Length; i++) src[i] = (Half)(float)(rng.NextDouble() * 20 - 10);
        uint keep = EmbedInjectF16Kernel.KeepRow;
        uint[] sel = [keep, 1, 2, keep, 0, keep, keep];

        using var dev = VulkanDevice.Create();
        using var kernel = EmbedInjectF16Kernel.Create(dev, spvDir);
        using var bh = dev.Allocate(hidden.Length * 4L); using var br = dev.Allocate(src.Length * 2L); using var bs = dev.Allocate(sel.Length * 4L);
        dev.Upload(hidden.AsSpan(), bh);
        dev.Upload(MemoryMarshal.AsBytes(src.AsSpan()), br);
        dev.Upload(MemoryMarshal.AsBytes(sel.AsSpan()), bs);
        using (var ctx = dev.CreateSubmitContext())
        {
            ctx.Begin();
            kernel.Record(ctx.CommandBuffer, bh, br, bs, rows, H);
            ctx.SubmitAndWait();
        }
        var got = new float[hidden.Length];
        dev.Download(bh, got);
        for (int r = 0; r < rows; r++)
            for (int i = 0; i < H; i++)
            {
                float want = sel[r] == keep ? hidden[r * H + i] : (float)src[(int)sel[r] * H + i];
                Assert.Equal(want, got[r * H + i]);
            }
    }
}
