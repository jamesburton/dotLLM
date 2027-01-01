using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The CUDA MoE top-k router kernels are total on non-finite scores (#2543), mirroring the CPU rule pinned by <c>MoeRouterNonFiniteSelectionTests</c> and the shared Vulkan route shader:
/// NaN / -inf scores never win a round, and when nothing finite is left the lowest unclaimed expert is taken. The selection is never out of <c>[0, E)</c> and never repeats an expert,
/// and a NaN-scored pick carries a NaN weight so the host's non-finite refusal still fires. Finite input is unchanged. Drives every device router: <c>i2_route</c> (Inkling 2),
/// <c>n2_route_q8g64</c> (Neutrino-2), <c>olala_route</c> (both activation builds), <c>lfm2_sigmoid_topk_f32</c>, <c>moe_sigmoid_topk_f32</c> and <c>moe_softmax_topk_f32</c> (the Qwen / Flint / Gemma 4 MoE hosts).
/// </summary>
[Collection(CudaCollection.Name)]
[Trait("Category", "GPU")]
public sealed unsafe class CudaMoeRouterNonFiniteSelectionTests
{
    private const float NaN = float.NaN, PInf = float.PositiveInfinity, NInf = float.NegativeInfinity;
    private const int H = 64, E = 5, K = 3, T = 2;

    /// <summary>A router input as the bias-ranked routers see it: a NaN router logit per flagged expert (the others 0, so sigmoid = 0.5) plus a selection bias; score = 0.5 + bias.</summary>
    private sealed record Case(string Name, bool[] Nan, float[] Bias, int[] Expected, bool Fallback);

    private static bool[] Mask(params int[] nan) { var m = new bool[E]; foreach (int i in nan) m[i] = true; return m; }
    private static readonly float[] Zero = new float[E];

    private static readonly Case[] Cases =
    [
        new("all NaN", Mask(0, 1, 2, 3, 4), Zero, [0, 1, 2], true),
        new("all -inf", Mask(), [NInf, NInf, NInf, NInf, NInf], [0, 1, 2], true),
        new("one finite", Mask(0, 2, 3, 4), Zero, [1, 0, 2], true),
        new("finite first, then lowest unclaimed", Mask(0, 3), [0f, NInf, -0.25f, 0f, 0.25f], [4, 2, 0], true),
        new("+inf is an ordinary maximum", Mask(), [-0.4f, PInf, -0.2f, PInf, -0.3f], [1, 3, 2], false),
        new("finite control with a tie", Mask(), [0.1f - 0.5f, 0.4f - 0.5f, 0.3f - 0.5f, 0.4f - 0.5f, 0.2f - 0.5f], [1, 3, 2], false),
    ];

    public static IEnumerable<object[]> CaseIds => Enumerable.Range(0, Cases.Length).Select(i => new object[] { i });

    private static string PtxDir() => Path.Combine(AppContext.BaseDirectory, "ptx");

    private static nint Alloc(long bytes, List<nint> mem) { CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)Math.Max(bytes, 16)).ThrowOnError(); mem.Add(p); return p; }

    private static nint Up<TE>(TE[] a, List<nint> mem) where TE : unmanaged
    {
        nint d = Alloc((long)a.Length * sizeof(TE), mem);
        fixed (TE* p = a) CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, (nuint)((long)a.Length * sizeof(TE))).ThrowOnError();
        return d;
    }

    private static TE[] Down<TE>(nint d, int n) where TE : unmanaged
    {
        var r = new TE[n];
        fixed (TE* p = r) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, d, (nuint)((long)n * sizeof(TE))).ThrowOnError();
        return r;
    }

    private static void Free(List<nint> mem) { foreach (nint p in mem) CudaDriverApi.cuMemFree_v2(p); }

    private static void RequireGpu(params string[] ptx)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        foreach (string f in ptx) Skip.IfNot(File.Exists(Path.Combine(PtxDir(), f)), $"{f} not found in {PtxDir()}");
    }

    /// <summary>Every token's picks are in range, distinct, equal <paramref name="c"/>.Expected, and the weights are NaN exactly when the case forced a fallback.</summary>
    private static void AssertSelection(Case c, int[] ids, float[] weights)
    {
        for (int t = 0; t < T; t++)
        {
            int[] got = ids.AsSpan(t * K, K).ToArray();
            Assert.All(got, i => Assert.InRange(i, 0, E - 1));
            Assert.Equal(K, got.Distinct().Count());
            Assert.Equal(c.Expected, got);
            for (int s = 0; s < K; s++)
                Assert.Equal(c.Fallback, float.IsNaN(weights[t * K + s]));
        }
    }

    private static float[] RouterRows(Case c)
    {
        var rw = new float[E * H];
        for (int e = 0; e < E; e++) if (c.Nan[e]) Array.Fill(rw, NaN, e * H, H);   // the input is zero: NaN * 0 = NaN, the others give a logit of exactly 0
        return rw;
    }

    [SkippableTheory]
    [MemberData(nameof(CaseIds))]
    public void Inkling2Route_IsTotal(int id)
    {
        RequireGpu("inkling2.ptx");
        var c = Cases[id];
        using var ctx = CudaContext.Create(0); using var stream = CudaStream.Create();
        using var k = new CudaInkling2Kernels(PtxDir());
        var mem = new List<nint>();
        try
        {
            nint dRw = Up(RouterRows(c), mem), dX = Up(new ushort[T * H], mem), dBias = Up(c.Bias, mem), dSel = Alloc(T * K * 4L, mem), dW = Alloc(T * K * 2L, mem);
            k.Route(dRw, dX, dBias, 0, dSel, dW, H, E, K, 1.5f, T, stream.Handle);
            stream.Synchronize();
            AssertSelection(c, Down<int>(dSel, T * K), Down<ushort>(dW, T * K).Select(b => (float)BitConverter.UInt16BitsToHalf(b)).ToArray());
        }
        finally { Free(mem); }
    }

    [SkippableTheory]
    [MemberData(nameof(CaseIds))]
    public void Neutrino2Route_IsTotal(int id)
    {
        RequireGpu(CudaNeutrino2Kernels.PtxName);
        var c = Cases[id];
        using var ctx = CudaContext.Create(0); using var stream = CudaStream.Create();
        using var k = new CudaNeutrino2Kernels(PtxDir());
        var mem = new List<nint>();
        try
        {
            // q8_g64 router blob: E*H uint8 codes (128 = 0) then one f16 scale per 64 (1.0, or NaN for a NaN-scored expert).
            var blob = new byte[E * H + E * (H / 64) * 2];
            Array.Fill(blob, (byte)128, 0, E * H);
            for (int e = 0; e < E; e++) BitConverter.TryWriteBytes(blob.AsSpan(E * H + e * 2, 2), BitConverter.HalfToUInt16Bits(c.Nan[e] ? Half.NaN : (Half)1f));
            nint dRw = Up(blob, mem), dX = Up(new ushort[T * H], mem), dBias = Up(c.Bias, mem), dSel = Alloc(T * K * 4L, mem), dW = Alloc(T * K * 2L, mem);
            k.Route(dRw, dX, dBias, 0, dSel, dW, H, E, K, 1.5f, T, stream.Handle);
            stream.Synchronize();
            AssertSelection(c, Down<int>(dSel, T * K), Down<ushort>(dW, T * K).Select(b => (float)BitConverter.UInt16BitsToHalf(b)).ToArray());
        }
        finally { Free(mem); }
    }

    [SkippableTheory]
    [InlineData(0, false)] [InlineData(1, false)] [InlineData(2, false)] [InlineData(3, false)] [InlineData(4, false)] [InlineData(5, false)]
    [InlineData(0, true)] [InlineData(3, true)] [InlineData(5, true)]
    public void OlalaRoute_IsTotal(int id, bool f32Activations)
    {
        RequireGpu(f32Activations ? "olala_f32act.ptx" : "olala.ptx");
        var c = Cases[id];
        using var ctx = CudaContext.Create(0); using var stream = CudaStream.Create();
        using var k = new CudaOlalaKernels(PtxDir(), f32Activations);
        var mem = new List<nint>();
        try
        {
            nint dRw = Up(RouterRows(c), mem), dBias = Up(c.Bias, mem), dX = Up(new float[T * H], mem), dIdx = Alloc(T * K * 4L, mem), dW = Alloc(T * K * 4L, mem);
            k.Route(dRw, dBias, dX, dIdx, dW, H, E, K, 1.5f, T, stream.Handle);
            stream.Synchronize();
            AssertSelection(c, Down<int>(dIdx, T * K), Down<float>(dW, T * K));
        }
        finally { Free(mem); }
    }

    [SkippableTheory]
    [MemberData(nameof(CaseIds))]
    public void Lfm2Route_IsTotal(int id)
    {
        RequireGpu("lfm2.ptx");
        var c = Cases[id];
        using var ctx = CudaContext.Create(0); using var stream = CudaStream.Create();
        using var k = new CudaLfm2Kernels(PtxDir());
        var mem = new List<nint>();
        try
        {
            var logits = new float[T * E];
            for (int t = 0; t < T; t++) for (int e = 0; e < E; e++) logits[t * E + e] = c.Nan[e] ? NaN : 0f;
            nint dL = Up(logits, mem), dB = Up(c.Bias, mem), dI = Alloc(T * K * 4L, mem), dW = Alloc(T * K * 4L, mem);
            k.Route(dL, dB, dI, dW, E, K, T, stream.Handle);
            stream.Synchronize();
            int[] ids = Down<int>(dI, T * K); float[] w = Down<float>(dW, T * K);
            for (int t = 0; t < T; t++)
            {
                Assert.Equal(c.Expected, ids.AsSpan(t * K, K).ToArray());
                // This router hands back the unbiased sigmoid, so a weight is NaN exactly when its expert's logit was NaN.
                for (int s = 0; s < K; s++) Assert.Equal(c.Nan[ids[t * K + s]], float.IsNaN(w[t * K + s]));
            }
        }
        finally { Free(mem); }
    }

    // ── the shared MoE kernels (moe_ffn.cu): logits only, no bias ──

    private sealed record LogitCase(string Name, float[] Logits, int[] Expected);

    private static readonly LogitCase[] SigmoidCases =
    [
        new("all NaN", [NaN, NaN, NaN, NaN, NaN], [0, 1, 2]),
        new("one finite", [NaN, 0f, NaN, NaN, NaN], [1, 0, 2]),
        new("finite then lowest unclaimed", [NaN, -1f, 2f, NaN, NaN], [2, 1, 0]),
        new("+inf logits saturate to 1, lower index first", [-2f, PInf, 0f, PInf, 1f], [1, 3, 4]),
        new("finite control", [0f, 1f, 2f, 3f, 4f], [4, 3, 2]),
    ];

    private static readonly LogitCase[] SoftmaxCases =
    [
        new("all NaN", [NaN, NaN, NaN, NaN, NaN], [0, 1, 2]),
        new("one NaN poisons the softmax", [NaN, 0.5f, 0f, 1f, 2f], [0, 1, 2]),
        new("finite control", [0f, 1f, 2f, 3f, 4f], [4, 3, 2]),
        new("finite tie: the lower index wins", [1f, 2f, 3f, 2f, 0f], [2, 1, 3]),
    ];

    public static IEnumerable<object[]> SigmoidIds => Enumerable.Range(0, SigmoidCases.Length).Select(i => new object[] { i });
    public static IEnumerable<object[]> SoftmaxIds => Enumerable.Range(0, SoftmaxCases.Length).Select(i => new object[] { i });

    private static (int[] Ids, float[] W) RunMoeKernel(LogitCase c, bool sigmoid)
    {
        using var ctx = CudaContext.Create(0); using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(PtxDir());
        var mem = new List<nint>();
        try
        {
            var logits = new float[T * E];
            for (int t = 0; t < T; t++) Array.Copy(c.Logits, 0, logits, t * E, E);
            nint dL = Up(logits, mem), dI = Alloc(T * K * 4L, mem), dW = Alloc(T * K * 4L, mem);
            if (sigmoid) kernels.LaunchMoeSigmoidTopk(dL, dI, dW, T, E, K, normalize: false, stream.Handle);
            else kernels.LaunchMoeSoftmaxTopk(dL, dI, dW, T, E, K, stream.Handle);
            stream.Synchronize();
            return (Down<int>(dI, T * K), Down<float>(dW, T * K));
        }
        finally { Free(mem); }
    }

    [SkippableTheory]
    [MemberData(nameof(SigmoidIds))]
    public void MoeSigmoidTopk_IsTotal(int id)
    {
        RequireGpu("moe_ffn.ptx");
        var c = SigmoidCases[id];
        var (ids, w) = RunMoeKernel(c, sigmoid: true);
        for (int t = 0; t < T; t++)
        {
            int[] got = ids.AsSpan(t * K, K).ToArray();
            Assert.All(got, i => Assert.InRange(i, 0, E - 1));
            Assert.Equal(K, got.Distinct().Count());
            Assert.Equal(c.Expected, got);
            // the weight is the selected score itself: NaN exactly for a NaN logit
            for (int s = 0; s < K; s++) Assert.Equal(float.IsNaN(c.Logits[got[s]]), float.IsNaN(w[t * K + s]));
        }
    }

    [SkippableTheory]
    [MemberData(nameof(SoftmaxIds))]
    public void MoeSoftmaxTopk_IsTotal(int id)
    {
        RequireGpu("moe_ffn.ptx");
        var c = SoftmaxCases[id];
        var (ids, w) = RunMoeKernel(c, sigmoid: false);
        bool anyNaN = c.Logits.Any(float.IsNaN);
        for (int t = 0; t < T; t++)
        {
            int[] got = ids.AsSpan(t * K, K).ToArray();
            Assert.All(got, i => Assert.InRange(i, 0, E - 1));
            Assert.Equal(K, got.Distinct().Count());
            Assert.Equal(c.Expected, got);
            for (int s = 0; s < K; s++) Assert.Equal(anyNaN, float.IsNaN(w[t * K + s]));   // one NaN logit turns every probability NaN
        }
    }
}
