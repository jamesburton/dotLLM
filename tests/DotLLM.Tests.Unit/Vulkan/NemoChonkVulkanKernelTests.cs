using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Kernel-level tests (#2495 review) for nemochonk behaviour that random-weight models cannot exercise: the router's weight-sum floor only binds when every
/// selected sigmoid score is tiny; an indexer tie needs bit-identical scores. Each test builds inputs where the rule decides the output, checks the kernel
/// against a scalar reference, then shows the deliberately wrong form fails on the same inputs: FLOOR_MUT, a zero exp_probs_b, and the tie mutant.
/// F32-activation wrappers, so the comparison is exact up to the kernels' F32 arithmetic.
/// </summary>
public sealed class NemoChonkVulkanKernelTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanKernelTests(ITestOutputHelper output) => _output = output;

    private sealed class Rig : IDisposable
    {
        public readonly VulkanDevice Device = VulkanDevice.Create();
        private readonly List<IDisposable> _owned = new();
        public VulkanDevice.Buffer Buf(ReadOnlySpan<float> data, int minFloats = 0)
        {
            var b = Device.Allocate(Math.Max(16, Math.Max(data.Length, minFloats) * 4L));
            _owned.Add(b);
            var init = new float[Math.Max(data.Length, minFloats)];
            data.CopyTo(init);
            Device.Upload(init, b);
            return b;
        }
        public VulkanDevice.Buffer Words(ReadOnlySpan<uint> data) { var f = new float[data.Length]; for (int i = 0; i < f.Length; i++) f[i] = BitConverter.UInt32BitsToSingle(data[i]); return Buf(f); }
        public void Run(string name, int buffers, int pushWords, uint[] spec, uint[] push, uint gx, params VulkanDevice.Buffer[] bufs)
        {
            using var k = new OlalaKernel(Device, NemoChonkVulkanTests.SpvDir(), name, buffers, pushWords, spec);
            using var sc = Device.CreateSubmitContext();
            sc.Begin();
            KernelSupport.HostToComputeBarrier(sc.CommandBuffer);
            k.Record(sc.CommandBuffer, bufs, push, gx, 1, 1);
            KernelSupport.ComputeToHostBarrier(sc.CommandBuffer);
            sc.SubmitAndWait();
        }
        public float[] Read(VulkanDevice.Buffer b, int n) { var a = new float[n]; Device.Download(b, a); return a; }
        public void Dispose() { foreach (var o in _owned) o.Dispose(); Device.Dispose(); }
    }

    private static float Sig(float x) => 1f / (1f + MathF.Exp(-x));

    /// <summary>
    /// Router (nemochonk_moe_route): token 0 has every logit near -14, so the two selected sigmoid scores sum to ~1.7e-6 and llama.cpp's floor (sum clamped to
    /// 6.1035e-5) sets the weights; token 1 has ordinary logits and an exp_probs_b that reverses the selection. Reference: CPU NemoChonkOps semantics.
    /// </summary>
    [SkippableFact]
    public void Router_WeightSumFloor_AndSelectionBias_MatchReference_AndMutantsFail()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int H = 128, E = 8, K = 2, T = 2;
        const float scale = 3.16f;
        var w = new float[E * H]; var x = new float[T * H]; var bias = new float[E];
        for (int e = 0; e < E; e++) { w[e * H + 0] = -14f - 0.1f * e; w[e * H + 1] = 0.1f * e; }
        x[0 * H + 0] = 1f; x[1 * H + 1] = 1f;
        bias[0] = 1f; bias[1] = 0.9f;

        // Reference: logit = W x; sig; select top-k on sig + bias (lowest index wins ties); weights = sig / max(sum, 6.1035e-5) * scale.
        var refW = new Dictionary<(int T, int E), float>();
        for (int t = 0; t < T; t++)
        {
            var sig = new float[E];
            for (int e = 0; e < E; e++) { float a = 0; for (int h = 0; h < H; h++) a += w[e * H + h] * x[t * H + h]; sig[e] = Sig(a); }
            var chosen = Enumerable.Range(0, E).OrderByDescending(e => sig[e] + bias[e]).ThenBy(e => e).Take(K).ToArray();
            float sum = chosen.Sum(e => sig[e]);
            foreach (int e in chosen) refW[(t, e)] = sig[e] / MathF.Max(sum, 6.103515625e-5f) * scale;
        }
        Assert.True(refW.Keys.Count(k => k.T == 0) == K && refW[(0, 0)] < 0.1f, "token 0 must be floor-bound (weights far below the unfloored ~scale / 2)");
        Assert.True(refW.ContainsKey((1, 0)) && refW.ContainsKey((1, 1)), "token 1 must be bias-selected");

        using var rig = new Rig();
        Dictionary<(int, int), float> Run(uint floorMut, float[] b)
        {
            var bw = rig.Buf(w); var bx = rig.Buf(x); var bb = rig.Buf(b);
            var bsel = rig.Buf([], T * K); var bselw = rig.Buf([], T * K);
            rig.Run("nemochonk_moe_route_f32", 5, 4, [0, floorMut], [H, E, K, BitConverter.SingleToUInt32Bits(scale)], T, bw, bx, bb, bsel, bselw);
            var sel = rig.Read(bsel, T * K); var sw = rig.Read(bselw, T * K);
            var d = new Dictionary<(int, int), float>();
            for (int i = 0; i < T * K; i++) d[(i / K, (int)BitConverter.SingleToUInt32Bits(sel[i]))] = sw[i];
            return d;
        }
        double Err(Dictionary<(int, int), float> got)
        {
            double worst = 0;
            foreach (var (key, v) in refW) worst = Math.Max(worst, got.TryGetValue(key, out var g) ? Math.Abs(g - v) / Math.Max(1e-12, Math.Abs(v)) : double.PositiveInfinity);
            return worst;
        }
        double clean = Err(Run(0, bias)), noFloor = Err(Run(1, bias)), noBias = Err(Run(0, new float[E]));
        _output.WriteLine($"router: clean max rel err {clean:E2}; FLOOR_MUT (raw sum) {noFloor:E2}; zero exp_probs_b {noBias:E2}");
        Assert.True(clean < 1e-4, $"clean router differs from the reference: {clean:E3}");
        Assert.True(noFloor > 1, $"the floor mutant survived: {noFloor:E3}");
        Assert.True(noBias > 1, $"the zero-bias mutant survived: {noBias:E3}");
    }

    /// <summary>
    /// Indexer selection (nemochonk_indexer_select): 16 visible keys, top 4, one key above the threshold and four keys exactly AT it (positions 1, 6, 10, 12).
    /// The rule (CPU NemoChonkOps.IndexerSelect) takes ties in ascending position: {1, 3, 6, 10}. The tie mutant (descending) takes {3, 6, 10, 12}.
    /// This is dotLLM's documented choice, not llama.cpp parity: llama.cpp's top_k is a std::partial_sort (unstable), so it has no order among equal scores.
    /// The CPU side of the same fixture is NemoChonkIndexerTieOrderTests.
    /// </summary>
    [SkippableFact]
    public void IndexerSelect_TiesTakeAscendingPositions_AndTheTieMutantFails()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int heads = 1, dim = 2, topK = 4, visible = 16;
        var keyX = Enumerable.Repeat(1f, visible).ToArray();
        keyX[3] = 9f; keyX[1] = keyX[6] = keyX[10] = keyX[12] = 5f;
        var keys = new uint[visible];
        for (int j = 0; j < visible; j++) keys[j] = BitConverter.HalfToUInt16Bits((Half)keyX[j]);   // (x, 0) as one F16 pair
        using var rig = new Rig();
        uint[] Run(uint mut)
        {
            var bq = rig.Buf([1f, 0f]); var bw = rig.Buf([1f]); var bk = rig.Words(keys);
            var bsel = rig.Buf([], topK); var bcnt = rig.Buf([], 1);
            rig.Run("nemochonk_indexer_select_f32", 5, 8, [], [1, visible - 1, heads, dim, topK, BitConverter.SingleToUInt32Bits(1f), mut, 0], 1, bq, bw, bk, bsel, bcnt);
            uint cnt = BitConverter.SingleToUInt32Bits(rig.Read(bcnt, 1)[0]);
            Assert.Equal((uint)topK, cnt);
            return rig.Read(bsel, topK).Select(BitConverter.SingleToUInt32Bits).ToArray();
        }
        uint[] clean = Run(0), mutant = Run(2);
        _output.WriteLine($"indexer: clean [{string.Join(", ", clean)}]; tie mutant [{string.Join(", ", mutant)}]");
        Assert.Equal(new uint[] { 1, 3, 6, 10 }, clean);
        Assert.NotEqual(clean, mutant);
        Assert.Equal(new uint[] { 3, 6, 10, 12 }, mutant);
    }
}
