using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu;
using DotLLM.Cpu.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Cpu.Kernels;

/// <summary>
/// Router and routed-expert LoRA on the stacked-bank MoE kernel (<see cref="MoeQuantSwiGluMlp"/>: the path gpt-oss and every llama.cpp-format MoE takes, #2143). Banks are F32 here so the
/// oracle is exact: the adapter MERGED into the router / bank rows of an identical call, with the selected experts asserted identical (router adapters can change them).
/// </summary>
[Collection("MoeRoutingProbe")]
public sealed unsafe class MoeQuantSwiGluMlpLoraTests
{
    private const int H = 24, I = 16, E = 6, K = 2, T = 5;

    private sealed class Capture : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    private sealed class Data
    {
        public float[] Hidden = new float[T * H], Router = new float[E * H], RouterBias = new float[E];
        public float[][] Gate = new float[E][], Up = new float[E][], Down = new float[E][];
    }

    private static Data Build()
    {
        var rng = new Random(77);
        float R(float a) => ((float)rng.NextDouble() * 2f - 1f) * a;
        var d = new Data();
        for (int i = 0; i < d.Hidden.Length; i++) d.Hidden[i] = R(1f);
        for (int i = 0; i < d.Router.Length; i++) d.Router[i] = R(0.4f);
        for (int i = 0; i < E; i++) d.RouterBias[i] = R(0.1f);
        for (int e = 0; e < E; e++)
        {
            d.Gate[e] = new float[I * H]; d.Up[e] = new float[I * H]; d.Down[e] = new float[H * I];
            foreach (var m in new[] { d.Gate[e], d.Up[e], d.Down[e] }) for (int i = 0; i < m.Length; i++) m[i] = R(0.25f);
        }
        return d;
    }

    private static LoraAdapter Adapter(IEnumerable<(string Proj, int In, int Out)> sites, float amp, float alpha = 4f)
    {
        var a = new LoraAdapter("kq", 2, alpha, ["x"]);
        foreach (var (proj, inD, outD) in sites)
        {
            var rng = new Random(Math.Abs(proj.Length * 7919 + inD * 31 + outD));
            nint b = LoraAdapter.AllocAligned(2L * inD), aa = LoraAdapter.AllocAligned((long)outD * 2);
            for (int i = 0; i < 2 * inD; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (int i = 0; i < outD * 2; i++) ((float*)aa)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            a.AddLayerWeights(0, proj, new LoraLayerWeights(aa, b, inD, outD));
        }
        return a;
    }

    private static void MergeInto(float[] w, LoraLayerWeights l, float scale)
    {
        float* A = (float*)l.AHandle, B = (float*)l.BHandle;
        for (int o = 0; o < l.OutputDim; o++)
            for (int i = 0; i < l.InputDim; i++)
            {
                double s = 0; for (int r = 0; r < 2; r++) s += (double)A[o * 2 + r] * B[r * l.InputDim + i];
                w[o * l.InputDim + i] += (float)(scale * s);
            }
    }

    private static (float[] Out, List<int[]> Sel) Run(Data d, ILoraAdapter? adapter, bool softmaxAfterTopK)
    {
        var cap = new Capture();
        MoeRoutingProbe.Sink = cap;
        try
        {
            // Stacked banks: expert e at offset e * (rows * rowBytes), contiguous.
            float[] gb = d.Gate.SelectMany(x => x).ToArray(), ub = d.Up.SelectMany(x => x).ToArray(), db = d.Down.SelectMany(x => x).ToArray();
            var o = new float[T * H];
            fixed (float* hp = d.Hidden) fixed (float* op = o) fixed (float* gp = gb) fixed (float* up = ub) fixed (float* dp = db)
                MoeQuantSwiGluMlp.Execute(hp, op, T, d.Router, d.RouterBias, (nint)gp, QuantizationType.F32, (nint)up, QuantizationType.F32, (nint)dp, QuantizationType.F32,
                    default, default, default, E, K, H, I, softmaxAfterTopK, useSwiGluOai: false, pool: null, loraAdapter: adapter, loraLayer: 0);
            return (o, cap.Calls);
        }
        finally { MoeRoutingProbe.Sink = null; }
    }

    private static int Flips(List<int[]> a, List<int[]> b)
    {
        int n = 0;
        for (int c = 0; c < a.Count; c++)
            for (int t = 0; t < a[c].Length; t += K)
                if (!a[c].AsSpan(t, K).ToArray().Order().SequenceEqual(b[c].AsSpan(t, K).ToArray().Order())) n++;
        return n;
    }

    private static float Max(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void RouterAndExperts_MatchMergedBanks_WithTheSameRouting(bool softmaxAfterTopK)
    {
        var sites = new List<(string, int, int)> { ("mlp.gate", H, E), ("mlp.experts.4.gate_proj", H, I), ("mlp.experts.1.up_proj", H, I), ("mlp.experts.3.down_proj", I, H), ("mlp.experts.0.down_proj", I, H) };
        using var ad = Adapter(sites, amp: 0.6f);
        var baseRun = Run(Build(), null, softmaxAfterTopK);
        var hooked = Run(Build(), ad, softmaxAfterTopK);

        var m = Build();
        float s = ad.Alpha / ad.Rank;
        MergeInto(m.Router, ad.GetLayerWeights(0, "mlp.gate")!.Value, s);
        MergeInto(m.Gate[4], ad.GetLayerWeights(0, "mlp.experts.4.gate_proj")!.Value, s);
        MergeInto(m.Up[1], ad.GetLayerWeights(0, "mlp.experts.1.up_proj")!.Value, s);
        MergeInto(m.Down[3], ad.GetLayerWeights(0, "mlp.experts.3.down_proj")!.Value, s);
        MergeInto(m.Down[0], ad.GetLayerWeights(0, "mlp.experts.0.down_proj")!.Value, s);
        var merged = Run(m, null, softmaxAfterTopK);

        Assert.True(Max(baseRun.Out, merged.Out) > 1e-2f, "adapter has no visible effect");
        Assert.Equal(0, Flips(merged.Sel, hooked.Sel));
        Assert.True(Max(merged.Out, hooked.Out) < 1e-4f, $"hook vs merged {Max(merged.Out, hooked.Out):E2}");
        Assert.True(Flips(baseRun.Sel, hooked.Sel) >= 1, "router adapter flipped no selection: 'before top-k' is not discriminated");
    }

    [Fact]
    public void ExpertOnlyAdapter_DoesNotChangeRouting_AndZeroScaleIsBitIdentical()
    {
        using var ad = Adapter([("mlp.experts.2.down_proj", I, H)], 0.5f);
        var b = Run(Build(), null, true); var h = Run(Build(), ad, true);
        Assert.Equal(0, Flips(b.Sel, h.Sel));
        Assert.True(Max(b.Out, h.Out) > 1e-3f);
        using var zero = Adapter([("mlp.gate", H, E), ("mlp.experts.2.down_proj", I, H)], 0.5f, alpha: 0f);
        Assert.Equal(b.Out.Select(BitConverter.SingleToInt32Bits), Run(Build(), zero, true).Out.Select(BitConverter.SingleToInt32Bits));
    }
}
