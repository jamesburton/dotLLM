using System.Reflection;
using System.Runtime.InteropServices;
using DotLLM.Core.Models;
using DotLLM.Cpu.Threading;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
using DotLLM.Models.Edge0;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Edge0;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// CPU-only guards for the Edge0 CUDA host (#2183 / #2185): the F16 staging of the block input and the host-tier result (precision rule 1) stays within a bound of the F32 staging it
/// replaced, the narrowing refuses out-of-range values by name, and an Edge0 model refuses an MTP head by name (the head's latent MoE has no routed path on this host, #2274).
/// </summary>
public sealed unsafe class CudaQwen4ExpEdge0StagingTests
{
    private const int H = SyntheticEdge0Pack.Hidden, K = SyntheticEdge0Pack.TopK;
    private readonly ITestOutputHelper _out;

    public CudaQwen4ExpEdge0StagingTests(ITestOutputHelper output) => _out = output;

    private static ushort ToBf16(float v)
    {
        uint b = BitConverter.SingleToUInt32Bits(v);
        return (ushort)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
    }

    private static float RoundBf16(float v) => BitConverter.UInt32BitsToSingle((uint)ToBf16(v) << 16);

    private static double RelL2(ReadOnlySpan<float> got, ReadOnlySpan<float> want)
    {
        double num = 0, den = 0;
        for (int i = 0; i < got.Length; i++) { double d = got[i] - want[i]; num += d * d; den += (double)want[i] * want[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    /// <summary>The host tier of ForwardEdge0Routed with a chosen staging format on both link legs (0 = F32 as before, 1 = F16 as shipped, 2 = BF16).</summary>
    private static float[] HostTier(Edge0Pack pack, int layer, nint router, float[] x, int T, int staging)
    {
        var y = new float[T * H];
        var cx = new float[Edge0LatentMoe.MaxHostChunkTokens * H];
        var cy = new float[Edge0LatentMoe.MaxHostChunkTokens * H];
        var hx = new Half[T * H];
        for (int i = 0; i < x.Length; i++) hx[i] = (Half)x[i];
        var hy = new Half[T * H];
        for (int t0 = 0; t0 < T; t0 += Edge0LatentMoe.MaxHostChunkTokens)
        {
            int tc = Math.Min(Edge0LatentMoe.MaxHostChunkTokens, T - t0);
            switch (staging)
            {
                case 0: x.AsSpan(t0 * H, tc * H).CopyTo(cx); break;
                case 1: CudaQwen3MoeHybridTransformerModel.WidenChunk(hx, t0, tc, H, cx, layer); break;
                default: for (int i = 0; i < tc * H; i++) cx[i] = RoundBf16(x[t0 * H + i]); break;
            }
            Edge0LatentMoe.ForwardBf16Router(pack, layer, router, K, true, null, cx.AsSpan(0, tc * H), cy.AsSpan(0, tc * H), tc);
            switch (staging)
            {
                case 0: cy.AsSpan(0, tc * H).CopyTo(y.AsSpan(t0 * H)); break;
                case 1:
                    CudaQwen3MoeHybridTransformerModel.NarrowToF16(cy.AsSpan(0, tc * H), hy.AsSpan(t0 * H, tc * H), layer, "test");
                    for (int i = 0; i < tc * H; i++) y[t0 * H + i] = (float)hy[t0 * H + i];
                    break;
                default: for (int i = 0; i < tc * H; i++) y[t0 * H + i] = RoundBf16(cy[i]); break;
            }
        }
        return y;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(70)]   // crosses the 64-token host chunk
    public void F16Staging_StaysWithinBoundOfF32Staging(int T)
    {
        using var syn = new SyntheticEdge0Pack(seed: 21, layerCount: 2, dScale: 0.3f);
        using var pack = syn.Open();
        var rng = new Random(33);
        var routerF32 = new float[SyntheticEdge0Pack.Experts * H];
        for (int i = 0; i < routerF32.Length; i++) routerF32[i] = (float)(rng.NextDouble() * 2 - 1) * 0.6f;
        // A normed activation: O(1), a few outliers (F16 holds these to 11 bits; BF16 to 8).
        var x = new float[T * H];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * (i % 97 == 0 ? 20f : 1f);
        nint router = (nint)NativeMemory.AlignedAlloc((nuint)(routerF32.Length * 2), 64);
        try
        {
            for (int i = 0; i < routerF32.Length; i++) ((ushort*)router)[i] = ToBf16(routerF32[i]);
            for (int layer = 0; layer < pack.Layers; layer++)
            {
                var f32 = HostTier(pack, layer, router, x, T, 0);
                double f16 = RelL2(HostTier(pack, layer, router, x, T, 1), f32);
                double bf16 = RelL2(HostTier(pack, layer, router, x, T, 2), f32);
                _out.WriteLine($"T={T} layer {layer}: F16 staging rel L2 vs F32 staging {f16:E3}; BF16 staging {bf16:E3}");
                Assert.True(f16 < 4e-2, $"T={T} layer {layer}: F16 staging deviates {f16:E3} from the F32 staging");
                Assert.True(f16 > 0, "the F16 path must actually round (a 0 deviation means the staging was not exercised)");
                // Measured on this fixture (printed above): F16 and BF16 staging both sit at ~1e-2 because a flipped top-k decision on a near-tie dominates the error, not the rounding
                // itself; BF16 is not reliably coarser here, so the format choice rests on F16's range-safe 11 mantissa bits and the existing F16 device kernels (see the CUDA parity bounds).
            }
        }
        finally { NativeMemory.AlignedFree((void*)router); }
    }

    [Fact]
    public void NarrowAndWiden_RefuseOutOfRangeByNameAndLayer()
    {
        var dst = new Half[4];
        var ex = Assert.Throws<InvalidOperationException>(() =>
            CudaQwen3MoeHybridTransformerModel.NarrowToF16([1f, 2f, 70000f, 4f], dst, 7, "host-tier routed output"));
        Assert.Contains("layer 7", ex.Message, StringComparison.Ordinal);
        Assert.Contains("host-tier routed output", ex.Message, StringComparison.Ordinal);
        Assert.Throws<InvalidOperationException>(() => CudaQwen3MoeHybridTransformerModel.NarrowToF16([float.NaN], dst, 1, "x"));

        var inf = new Half[] { (Half)1f, Half.PositiveInfinity };
        ex = Assert.Throws<InvalidOperationException>(() => CudaQwen3MoeHybridTransformerModel.WidenChunk(inf, 0, 1, 2, new float[2], 3));
        Assert.Contains("layer 3", ex.Message, StringComparison.Ordinal);

        ex = Assert.Throws<InvalidOperationException>(() =>
            CudaQwen3MoeHybridTransformerModel.ConvertZToF16([1f, 66000f], new Half[2], 5, 2));
        Assert.Contains("layer 5", ex.Message, StringComparison.Ordinal);
        Assert.Contains("group 2", ex.Message, StringComparison.Ordinal);
        Assert.Contains("65000", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Edge0Model_RefusesMtpHeadByName()
    {
        using var rig = new Edge0ModelRig();
        var (cpu, cpuGguf, config) = rig.LoadCpu();
        using var _g = cpuGguf;
        using var _m = (IDisposable)cpu;
        var (pack, ple) = Edge0Model.OpenSiblings(cpuGguf, config);
        using var pool = new ComputeThreadPool(2);
        // A model that carries Edge0 state, without a device: the refusal must not depend on kernels or on _q4.
        var model = (CudaQwen3MoeHybridTransformerModel)System.Runtime.CompilerServices.RuntimeHelpers.GetUninitializedObject(typeof(CudaQwen3MoeHybridTransformerModel));
        var host = new CudaQwen3MoeHybridTransformerModel.Edge0Host(pack, ple, 0, pool, config.NumLayers);
        typeof(CudaQwen3MoeHybridTransformerModel).GetField("_edge0", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(model, host);
        try
        {
            Assert.False(model.CanAttachMtpHead);
            Assert.Contains("Edge0", model.MtpHeadUnavailableReason, StringComparison.Ordinal);
            Assert.Contains("MTP", model.MtpHeadUnavailableReason, StringComparison.Ordinal);
            var ex = Assert.Throws<NotSupportedException>(() => model.AttachMtpHead(cpuGguf));
            Assert.Contains("Edge0", ex.Message, StringComparison.Ordinal);
            // The resolver turns an explicit --mtp-head into the same named refusal (never a silent no-op).
            var ex2 = Assert.Throws<NotSupportedException>(() => Qwen4ExpMtpHeadResolver.TryAttach(model, rig.SkeletonPath, "mtp-head.gguf"));
            Assert.Contains("Edge0", ex2.Message, StringComparison.Ordinal);
        }
        finally { pack.Dispose(); ple.Dispose(); }
    }
}
