using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Vulkan.OlalaLoraSyntheticFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// CPU-only checks of the instrument the Vulkan Olala LoRA suite (<c>VulkanOlalaLoraTests</c>) measures against (#2166), so a GPU run cannot pass or fail because the oracle is wrong: the merged
/// GGUF holds exactly <c>W + (alpha / rank) A B</c> in the tensor's type, an alpha-0 merge is byte-identical, the CPU hook equals the CPU F32 merge (the contract), the BF16 merge floor is measured,
/// the CPU-cross-check fixture's router gaps exceed the margin, and every shader the Vulkan host names exists in both activation arms. No GPU.
/// </summary>
public sealed unsafe class OlalaLoraVulkanFixtureCpuTests
{
    private readonly ITestOutputHelper _out;
    public OlalaLoraVulkanFixtureCpuTests(ITestOutputHelper output) => _out = output;

    /// <summary>The router-gap margin the CPU cross-check requires (sigmoid-score units; the BF16 noise of a Vulkan router input is ~1e-3 here).</summary>
    internal const float GapMargin = 5e-3f;

    /// <summary>The adapter of the CPU cross-check: every site, small factors (the routing must stay well separated under it).</summary>
    internal static LoraAdapter CrossCheckAdapter(ModelConfig cfg) => Fx.Build(cfg, Fx.Group("*"), rank: 4, alpha: 8f, seed: 23, mag: 0.04f, name: "vk-olala-crosscheck");

    private static OlalaTransformerModel Cpu(GgufFile f) => Assert.IsType<OlalaTransformerModel>(ModelLoader.CreateCpuModelFromGguf(f, Fx.Config(f)));

    private static float[] Rows(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();

    /// <summary>CPU logits of the prompt (prefill) followed by the decode tokens, under <paramref name="adapter"/>.</summary>
    internal static float[] RunCpu(OlalaTransformerModel m, ILoraAdapter? adapter, Action<string, float[], int, int>? trace = null)
    {
        if (trace is not null) m.Trace = (n, d, r, c) => trace(n, d.ToArray(), r, c);
        try
        {
            m.ResetSequenceState();
            var all = new List<float>();
            IModel im = m;
            using (var t = im.Forward(Fx.Prompt, Enumerable.Range(0, Fx.Prompt.Length).ToArray(), -1, null, adapter)) all.AddRange(Rows(t));
            for (int j = 0; j < Fx.Decode.Length; j++)
                using (var t = im.Forward([Fx.Decode[j]], [Fx.Prompt.Length + j], -1, null, adapter)) all.AddRange(Rows(t));
            return all.ToArray();
        }
        finally { m.Trace = null; }
    }

    [Fact]
    public void AlphaZeroMerge_IsByteIdentical_AndTheMergeIsBasePlusScaledAB()
    {
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var zero = Fx.Build(cfg, Fx.Group("*"), alpha: 0f);
        string p0 = Fx.WriteMerged(f, zero);
        try
        {
            using var m0 = GgufFile.Open(p0);
            foreach (var d in f.TensorsByName.Values)
            {
                var e = m0.TensorsByName[d.Name];
                Assert.Equal(d.QuantizationType, e.QuantizationType);
                long rows = 1; for (int i = 1; i < d.Shape.Rank; i++) rows *= d.Shape[i];
                long n = Dequantize.RowByteSize(d.Shape[0], d.QuantizationType) * rows;
                Assert.True(new ReadOnlySpan<byte>((void*)f.TensorDataPointer(d), (int)n).SequenceEqual(new ReadOnlySpan<byte>((void*)m0.TensorDataPointer(e), (int)n)), $"{d.Name} changed under an alpha-0 merge");
            }
        }
        finally { Fx.TryDelete(p0); }

        // one dense BF16 site, the F32 router and one expert slice
        using var ad = Fx.Build(cfg, (l, s) => (l == 0 && s == OlalaLoraSites.SsmIn) || (l == 1 && s == OlalaLoraSites.Router) || (l == 2 && s == "ffn_up_exps.5"), rank: 3, alpha: 6f);
        string p = Fx.WriteMerged(f, ad);
        try
        {
            using var mf = GgufFile.Open(p);
            float scale = ad.Alpha / ad.Rank;
            foreach (var (layer, site, _, w) in ad.EnumerateWeights()!)
            {
                var (tensor, expert) = Fx.TensorOf(layer, site);
                var src = f.TensorsByName[tensor]; var dst = mf.TensorsByName[tensor];
                Assert.Equal(src.QuantizationType, dst.QuantizationType);
                long inD = src.Shape[0], outD = src.Shape[1], count = inD * outD * (src.Shape.Rank > 2 ? src.Shape[2] : 1);
                var want = new float[count]; var got = new float[count];
                Dequantize.ToFloat32(f.TensorDataPointer(src), count, src.QuantizationType, want);
                Dequantize.ToFloat32(mf.TensorDataPointer(dst), count, dst.QuantizationType, got);
                long lo = Math.Max(expert, 0) * outD * inD, hi = lo + outD * inD;
                float* a = (float*)w.AHandle, b = (float*)w.BHandle;
                int moved = 0;
                for (long i = 0; i < count; i++)
                {
                    double expect = want[i];
                    if (i >= lo && i < hi)
                    {
                        long o = (i - lo) / inD, k = (i - lo) % inD;
                        double acc = 0;
                        for (int r = 0; r < ad.Rank; r++) acc += (double)a[o * ad.Rank + r] * b[r * inD + k];
                        expect += scale * acc;
                    }
                    else Assert.Equal(want[i], got[i]);   // outside the adapted slice nothing moves
                    float rounded = src.QuantizationType == QuantizationType.BF16 ? BitConverter.UInt32BitsToSingle((uint)Fx.Bf16((float)expect) << 16) : (float)expect;
                    Assert.Equal(rounded, got[i]);
                    if (got[i] != want[i]) moved++;
                }
                Assert.True(moved > (hi - lo) / 2, $"{tensor}: only {moved} of {hi - lo} merged weights moved");
                _out.WriteLine($"{tensor} expert {expert} ({src.QuantizationType}): {moved} of {hi - lo} weights moved, every one equal to round(W + scale A B)");
            }
        }
        finally { Fx.TryDelete(p); }
    }

    [Fact]
    public void CpuHook_EqualsCpuF32Merge_AndTheBf16MergeFloorIsMeasured()
    {
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var ad = Fx.Build(cfg, Fx.Group("*"));
        using var cpu = Cpu(f);
        float[] baseRows = RunCpu(cpu, null), hook = RunCpu(cpu, ad);
        string p32 = Fx.WriteMerged(f, ad, asF32: true), p16 = Fx.WriteMerged(f, ad);
        try
        {
            using var f32 = GgufFile.Open(p32); using var f16 = GgufFile.Open(p16);
            using var c32 = Cpu(f32); using var c16 = Cpu(f16);
            float[] m32 = RunCpu(c32, null), m16 = RunCpu(c16, null);
            float effect = Fx.MaxAbs(hook, baseRows), contract = Fx.MaxAbs(hook, m32), floor = Fx.MaxAbs(m32, m16);
            _out.WriteLine($"CPU all-sites rank 4 scale 2: effect max|dlogit| {effect:E3}; hook vs F32 merge {contract:E3} (KL {Fx.WorstKl(m32, hook, Fx.Vocab):E2}); "
                           + $"BF16 merge floor (F32 merge vs BF16 merge) {floor:E3} (KL {Fx.WorstKl(m32, m16, Fx.Vocab):E2})");
            Assert.True(effect > 0.1f, $"the adapter barely moves the CPU logits ({effect:E3}); the fixture cannot tell a dropped site from a working one");
            Assert.True(contract < 1e-3f * Math.Max(1f, effect), $"CPU hook vs CPU F32 merge {contract:E3}: the reference itself disagrees with the merge contract");
        }
        finally { Fx.TryDelete(p32); Fx.TryDelete(p16); }
    }

    /// <summary>The per-token router gaps (k-th minus (k+1)-th biased sigmoid score) of every layer, computed from the traced MoE input, the F32 router and the adapter's router delta.</summary>
    internal static List<float> RouterGaps(GgufFile f, ModelConfig cfg, OlalaTransformerModel m, ILoraAdapter? ad)
    {
        var o = cfg.Olala!;
        int H = cfg.HiddenSize, E = o.ExpertCount, K = o.ExpertUsedCount;
        var inputs = new List<(int Layer, float[] X, int T)>();
        RunCpu(m, ad, (name, data, rows, cols) =>
        {
            if (name.EndsWith(".post_mixer", StringComparison.Ordinal)) inputs.Add((int.Parse(name.Split('.')[1], System.Globalization.CultureInfo.InvariantCulture), data, rows));
        });
        var gaps = new List<float>();
        foreach (var (layer, x, T) in inputs)
        {
            var rw = f.TensorsByName[$"blk.{layer}.ffn_gate_inp.weight"];
            var bias = f.TensorsByName[$"blk.{layer}.exp_probs_b"];
            float* w = (float*)f.TensorDataPointer(rw), bb = (float*)f.TensorDataPointer(bias);
            var lw = ad?.GetLayerWeights(layer, OlalaLoraSites.Router);
            for (int t = 0; t < T; t++)
            {
                var scored = new float[E];
                for (int e = 0; e < E; e++)
                {
                    double logit = 0;
                    for (int k = 0; k < H; k++) logit += (double)w[(long)e * H + k] * x[t * H + k];
                    if (lw is { } l)
                    {
                        float* A = (float*)l.AHandle, B = (float*)l.BHandle;
                        for (int r = 0; r < ad!.Rank; r++)
                        {
                            double bx = 0;
                            for (int k = 0; k < H; k++) bx += (double)B[r * H + k] * x[t * H + k];
                            logit += (double)ad.Alpha / ad.Rank * A[e * ad.Rank + r] * bx;
                        }
                    }
                    scored[e] = (float)(1.0 / (1.0 + Math.Exp(-logit))) + bb[e];
                }
                Array.Sort(scored); Array.Reverse(scored);
                gaps.Add(scored[K - 1] - scored[K]);
            }
        }
        return gaps;
    }

    [Fact]
    public void CrossCheckFixture_RouterGapsExceedTheMargin_BaseAndAdapted()
    {
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var ad = CrossCheckAdapter(cfg);
        using var cpu = Cpu(f);
        var g0 = RouterGaps(f, cfg, cpu, null);
        var g1 = RouterGaps(f, cfg, cpu, ad);
        _out.WriteLine($"router gaps over {g0.Count} (layer, token) selections: base min {g0.Min():E3} median {g0.Order().ElementAt(g0.Count / 2):E3}; adapted min {g1.Min():E3} median {g1.Order().ElementAt(g1.Count / 2):E3}; margin {GapMargin:E1}");
        Assert.Equal(cfg.NumLayers * Fx.Rows, g0.Count);
        Assert.True(g0.Min() > GapMargin, $"base router gap {g0.Min():E3} <= margin {GapMargin:E1}: a BF16 rounding could flip a selection, so a CPU-vs-Vulkan comparison on this fixture would be meaningless");
        Assert.True(g1.Min() > GapMargin, $"adapted router gap {g1.Min():E3} <= margin {GapMargin:E1}");
    }

    [Fact]
    public void LoraTmpEnv_ParsesBf16DefaultAndF32_RejectsTheRest()
    {
        Assert.False(DotLLM.Vulkan.VulkanOlalaTransformerModel.ParseLoraTmpEnv(null));
        Assert.False(DotLLM.Vulkan.VulkanOlalaTransformerModel.ParseLoraTmpEnv(""));
        Assert.False(DotLLM.Vulkan.VulkanOlalaTransformerModel.ParseLoraTmpEnv("BF16"));
        Assert.True(DotLLM.Vulkan.VulkanOlalaTransformerModel.ParseLoraTmpEnv("f32"));
        Assert.Throws<ArgumentException>(() => DotLLM.Vulkan.VulkanOlalaTransformerModel.ParseLoraTmpEnv("f16"));
    }

    [Fact]
    public void EveryLoraShaderTheHostNames_ExistsInBothActivationArms()
    {
        string dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
        if (!Directory.Exists(dir) || Directory.GetFiles(dir, "olala_*.spv").Length == 0)
            dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
        string[] names = ["olala_lora_b", "olala_lora_a", "olala_moe_route_lora", "olala_moe_up_preact_q8_0", "olala_moe_up_preact_q6_k", "olala_moe_up_preact_bf16",
                          "olala_moe_up_preact_f32", "olala_gemv_f32", "olala_moe_up_f32", "olala_moe_down_f32"];   // the last four: the test-only F32-weight oracle
        foreach (string n in names)
            foreach (string arm in new[] { "", "_f32act" })
            {
                string p = Path.Combine(dir, n + arm + ".spv");
                Assert.True(File.Exists(p) && new FileInfo(p).Length > 100, $"missing or empty SPIR-V: {p}");
            }
    }
}
