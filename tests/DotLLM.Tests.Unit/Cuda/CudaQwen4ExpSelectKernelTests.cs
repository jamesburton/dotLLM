using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The QSA top-k block selection kernel (<c>q4e_qsa_select</c>, #2168) on crafted score rows, against the CPU oracle's rule
/// (<c>Qwen4ExpQsa.SelectBlocks</c>: top <c>budget</c> by score descending, ties by lower index, emitted ascending). Random-weight model fixtures never
/// produce exactly equal non-zero scores, so the whole-model tests cannot see the tie rule: the RTX 3060 run of 2026-12-05 showed the kernel mutant
/// "<c>&gt;= cand</c> to <c>&gt; cand</c>" surviving the sparse model test. These rows put ties exactly at the selection boundary.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4ExpSelectKernelTests
{
    private const int Bs = 4, Budget = 8, Slack = 64;

    public static IEnumerable<object[]> Cases() => [["boundary-tie"], ["all-equal"], ["zero-ties"], ["distinct"], ["tie-above-boundary"]];

    private static float[] Scores(string name)
    {
        int nb = 40;
        var s = new float[nb];
        var rng = new Random(name.Length * 977 + name[0]);
        switch (name)
        {
            case "boundary-tie":   // 5 clear winners, 10 blocks tied at the boundary value, the rest below: 3 of the ties are taken, lowest index first
                for (int b = 0; b < nb; b++) s[b] = 0.5f;
                foreach (int b in new[] { 3, 17, 22, 30, 39 }) s[b] = 2f + b;
                foreach (int b in new[] { 1, 4, 8, 9, 15, 20, 25, 33, 36, 38 }) s[b] = 1.5f;
                break;
            case "all-equal": Array.Fill(s, 0.75f); break;
            case "zero-ties":      // 6 positive, the rest exactly 0 (all heads' dots negative): 2 zeros taken, lowest index first
                foreach (int b in new[] { 2, 11, 19, 27, 31, 35 }) s[b] = 1f + b;
                break;
            case "distinct": for (int b = 0; b < nb; b++) s[b] = (float)rng.NextDouble(); break;
            case "tie-above-boundary":   // ties among the winners, a unique boundary value
                for (int b = 0; b < nb; b++) s[b] = 0.1f * (float)rng.NextDouble();
                foreach (int b in new[] { 5, 6, 7, 21, 22, 23, 24 }) s[b] = 3f;
                s[12] = 2f;
                break;
        }
        return s;
    }

    private static int[] Expected(float[] s, int take)
    {
        var order = Enumerable.Range(0, s.Length).ToArray();
        Array.Sort(order, (a, b) => { int c = s[b].CompareTo(s[a]); return c != 0 ? c : a.CompareTo(b); });
        var sel = order.Take(take).ToArray();
        Array.Sort(sel);
        return sel;
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void Select_FollowsTheCpuTieRule(string name)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        float[] s = Scores(name);
        int nb = s.Length;
        int[] want = Expected(s, Budget);

        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptx);
        Assert.True(kernels.HasQwen4Exp);
        nint dScores = 0, dSel = 0, dPos = 0;
        try
        {
            CudaDriverApi.cuMemAlloc_v2(out dScores, (nuint)(nb * sizeof(float))).ThrowOnError();
            fixed (float* p = s) CudaDriverApi.cuMemcpyHtoD_v2(dScores, (nint)p, (nuint)(nb * sizeof(float))).ThrowOnError();
            int[] pos = [nb * Bs - 1];   // every block complete and visible
            CudaDriverApi.cuMemAlloc_v2(out dPos, sizeof(int)).ThrowOnError();
            fixed (int* p = pos) CudaDriverApi.cuMemcpyHtoD_v2(dPos, (nint)p, sizeof(int)).ThrowOnError();
            var sel = Enumerable.Repeat(-7, Budget + Slack).ToArray();   // slack catches a selection that writes past the budget
            CudaDriverApi.cuMemAlloc_v2(out dSel, (nuint)(sel.Length * sizeof(int))).ThrowOnError();
            fixed (int* p = sel) CudaDriverApi.cuMemcpyHtoD_v2(dSel, (nint)p, (nuint)(sel.Length * sizeof(int))).ThrowOnError();

            kernels.LaunchQ4eQsaSelect(reference: true, dScores, dSel, dPos, row0: 0, rows: 1, Bs, Budget, scoreStride: nb, stream.Handle);
            stream.Synchronize();
            fixed (int* p = sel) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dSel, (nuint)(sel.Length * sizeof(int))).ThrowOnError();

            Assert.Equal(want, sel.Take(Budget).ToArray());
            Assert.All(sel.Skip(Budget), v => Assert.Equal(-7, v));
        }
        finally
        {
            if (dScores != 0) CudaDriverApi.cuMemFree_v2(dScores);
            if (dSel != 0) CudaDriverApi.cuMemFree_v2(dSel);
            if (dPos != 0) CudaDriverApi.cuMemFree_v2(dPos);
        }
    }
}
