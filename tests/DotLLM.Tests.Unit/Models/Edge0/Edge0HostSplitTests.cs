using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Edge0;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Edge0;

/// <summary>
/// The host-split entry points the CUDA Edge0 host drives (#2183): <see cref="Edge0LatentMoe.RouteTokens"/> + <see cref="Edge0LatentMoe.RunRoutedExperts"/> with D, the column
/// scale, the group sums and U performed by the caller must reproduce <see cref="Edge0LatentMoe.ForwardBf16Router"/>. The caller here is a plain CPU loop written the way the CUDA host
/// orders its steps (used groups ascending, per-pair latent rows, z accumulated in expert order, U per used group), so a wrong group index or a missing scale in that composition fails here
/// on any machine, before a GPU is involved. Each arm also runs a mutant of the composition and requires it to differ, so the fixture can tell right from wrong.
/// </summary>
public sealed unsafe class Edge0HostSplitTests
{
    private const int H = SyntheticEdge0Pack.Hidden, K = SyntheticEdge0Pack.TopK;

    private static ushort ToBf16(float v)
    {
        uint b = BitConverter.SingleToUInt32Bits(v);
        return (ushort)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
    }

    private static double RelL2(ReadOnlySpan<float> got, ReadOnlySpan<float> want)
    {
        double num = 0, den = 0;
        for (int i = 0; i < got.Length; i++) { double d = got[i] - want[i]; num += d * d; den += (double)want[i] * want[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    /// <summary>The composition the CUDA host performs, on the CPU. <paramref name="mutant"/>: 0 none, 1 wrong D group, 2 wrong U group, 3 no column scale.</summary>
    private static float[] HostSplit(Edge0Pack pack, int layer, nint router, float[] x, int T, int mutant)
    {
        int L = pack.Latent, G = pack.Groups, V = T * K;
        var assignE = new int[V]; var assignW = new float[V];
        Edge0LatentMoe.RouteTokens(pack, router, K, true, x, assignE, assignW, T);
        var labels = pack.Labels(layer).ToArray();
        var used = new bool[G];
        foreach (int e in assignE) used[labels[e]] = true;
        var groups = Enumerable.Range(0, G).Where(g => used[g]).ToArray();
        var slot = new int[G];
        for (int i = 0; i < groups.Length; i++) slot[groups[i]] = i;

        // D per used group (Q8_0 rows read in place), then the column scale
        var xl = new float[groups.Length][];
        var inv = mutant == 3 ? default : pack.InverseColumnScale(layer);
        for (int u = 0; u < groups.Length; u++)
        {
            int gd = mutant == 1 ? (groups[u] + 1) % G : groups[u];
            xl[u] = new float[T * L];
            fixed (float* xp = x) fixed (float* op = xl[u])
                MatMul.GemmQ8_0((byte*)pack.D(layer, gd), xp, op, L, H, T, null, null);
            if (!inv.IsEmpty)
                for (int t = 0; t < T; t++) TensorPrimitives.Multiply(xl[u].AsSpan(t * L, L), inv, xl[u].AsSpan(t * L, L));
        }
        var lat = new float[V * L]; var yv = new float[V * L];
        for (int v = 0; v < V; v++) xl[slot[labels[assignE[v]]]].AsSpan((v / K) * L, L).CopyTo(lat.AsSpan(v * L, L));
        for (int t0 = 0; t0 < T; t0 += Edge0LatentMoe.MaxHostChunkTokens)   // the host's own chunking: one call accepts at most 64 tokens
        {
            int tc = Math.Min(Edge0LatentMoe.MaxHostChunkTokens, T - t0);
            Edge0LatentMoe.RunRoutedExperts(pack, layer, K, tc, assignE.AsSpan(t0 * K, tc * K), assignW.AsSpan(t0 * K, tc * K),
                lat.AsSpan(t0 * K * L, tc * K * L), yv.AsSpan(t0 * K * L, tc * K * L));
        }
        var z = groups.Select(_ => new float[T * L]).ToArray();
        for (int v = 0; v < V; v++)
        {
            var zr = z[slot[labels[assignE[v]]]].AsSpan((v / K) * L, L);
            TensorPrimitives.Add(zr, yv.AsSpan(v * L, L), zr);
        }
        var y = new float[T * H];
        var tmp = new float[T * H];
        for (int u = 0; u < groups.Length; u++)
        {
            int gu = mutant == 2 ? (groups[u] + 1) % G : groups[u];
            fixed (float* zp = z[u]) fixed (float* tp = tmp)
                MatMul.GemmQ8_0((byte*)pack.U(layer, gu), zp, tp, H, L, T, null, null);
            TensorPrimitives.Add(y, tmp, y);
        }
        return y;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(70)]   // crosses the 64-token chunk of the CPU forward
    public void HostSplit_ReproducesForwardBf16Router_AndEveryMutantDiffers(int T)
    {
        using var syn = new SyntheticEdge0Pack(seed: 21, layerCount: 2, dScale: 0.3f);
        using var pack = syn.Open();
        var rng = new Random(33);
        var routerF32 = new float[SyntheticEdge0Pack.Experts * H];
        for (int i = 0; i < routerF32.Length; i++) routerF32[i] = (float)(rng.NextDouble() * 2 - 1) * 0.6f;
        var x = new float[T * H];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        nint router = (nint)NativeMemory.AlignedAlloc((nuint)(routerF32.Length * 2), 64);
        try
        {
            for (int i = 0; i < routerF32.Length; i++) ((ushort*)router)[i] = ToBf16(routerF32[i]);
            for (int layer = 0; layer < pack.Layers; layer++)
            {
                var want = new float[T * H];
                Edge0LatentMoe.ForwardBf16Router(pack, layer, router, K, true, null, x, want, T);
                var got = HostSplit(pack, layer, router, x, T, mutant: 0);
                double err = RelL2(got, want);
                Assert.True(err < 1e-4, $"T={T} layer {layer}: host split vs ForwardBf16Router rel L2 {err:E3}");
                // The fixture must be able to tell: the column scale is not 1, and the top-k reaches more than one group.
                Assert.True(pack.HasColumnScale && !pack.InverseColumnScale(layer).IsEmpty);
                for (int mutant = 1; mutant <= 3; mutant++)
                {
                    double bad = RelL2(HostSplit(pack, layer, router, x, T, mutant), want);
                    Assert.True(bad > 0.05, $"T={T} layer {layer}: mutant {mutant} is indistinguishable (rel L2 {bad:E3}); the fixture cannot discriminate it");
                }
            }
        }
        finally { NativeMemory.AlignedFree((void*)router); }
    }
}
