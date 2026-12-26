using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using Xunit;
using Xunit.Abstractions;
using Architecture = DotLLM.Core.Configuration.Architecture;
using F = DotLLM.Tests.Unit.Models.Mellum.MellumTinyFixture;

namespace DotLLM.Tests.Unit.Models.Mellum;

/// <summary>
/// Mellum 2.1 (#2504) on the CPU host against an INDEPENDENT double-precision reference written in this file (RMSNorm, GQA with per-head QK-norm, NeoX RoPE with
/// a per-layer-kind table, causal + sliding-window attention, softmax-top-k MoE with renormalisation, no shared expert). The reference follows llama.cpp's
/// <c>mellum.cpp</c> / ggml rope: full-attention layers use YaRN (ggml_rope_yarn_corr_dims ramp, freq_scale 1/factor, cos/sin x (1 + 0.1 ln factor)), windowed
/// layers plain RoPE at the SWA theta, window mask <c>pos - j &lt; window</c>.
/// The mutant arms (<see cref="Mutants_AreAllObservable"/>) rebuild the model with a plausible wrong configuration and require the logits to leave the
/// reference by orders of magnitude more than the clean model does: a mutant that cannot be seen would mean the fixture cannot guard that mechanism.
/// </summary>
public sealed class MellumTinyForwardTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-mellum-" + Guid.NewGuid().ToString("N"));
    public MellumTinyForwardTests(ITestOutputHelper o) { _out = o; Directory.CreateDirectory(_dir); }
    public void Dispose() { try { Directory.Delete(_dir, true); } catch { /* best effort */ } }

    private static readonly int[] Tokens = Enumerable.Range(0, F.SeqLen).Select(i => (i * 7 + 3) % F.Vocab).ToArray();

    private static unsafe float[] Run(string path, ModelConfig cfg)
    {
        using var sf = SafetensorsFile.Open(path);
        using var model = TransformerModel.LoadFromSafetensors(sf, cfg);
        using ITensor t = model.Forward(Tokens, Enumerable.Range(0, Tokens.Length).ToArray(), -1);
        var r = new float[Tokens.Length * F.Vocab];
        new ReadOnlySpan<float>((void*)t.DataPointer, r.Length).CopyTo(r);
        return r;
    }

    // ───────────────────────── independent reference ─────────────────────────

    private static double[] InvFreq(double theta, bool yarn)
    {
        int half = F.HeadDim / 2;
        var inv = new double[half];
        for (int i = 0; i < half; i++) inv[i] = Math.Pow(theta, -2.0 * i / F.HeadDim);
        if (!yarn) return inv;
        double CorrDim(double beta) => F.HeadDim * Math.Log(F.YarnOrigCtx / (beta * 2 * Math.PI)) / (2 * Math.Log(theta));
        double low = Math.Max(0, Math.Floor(CorrDim(32))), high = Math.Min(F.HeadDim - 1, Math.Ceiling(CorrDim(1)));
        for (int i = 0; i < half; i++)
        {
            double ramp = 1 - Math.Clamp((i - low) / Math.Max(0.001, high - low), 0, 1);   // 1 = extrapolate (keep original frequency)
            inv[i] = inv[i] / F.YarnFactor * (1 - ramp) + inv[i] * ramp;
        }
        return inv;
    }

    private double[] Reference(MellumTinyFixture fx)
    {
        int T = Tokens.Length, H = F.Hidden, hd = F.HeadDim, half = hd / 2, group = F.Heads / F.KvHeads;
        double Mscale = 1 + 0.1 * Math.Log(F.YarnFactor);
        double[][] RmsNorm(double[][] x, float[] w) => x.Select(row =>
        {
            double ss = row.Sum(v => v * v) / row.Length, s = 1 / Math.Sqrt(ss + F.Eps);
            return row.Select((v, i) => v * s * w[i]).ToArray();
        }).ToArray();
        double[][] MatMul(double[][] x, float[] w, int outDim, int inDim) => x.Select(row =>
        {
            var o = new double[outDim];
            for (int r = 0; r < outDim; r++) { double a = 0; for (int c = 0; c < inDim; c++) a += w[r * inDim + c] * row[c]; o[r] = a; }
            return o;
        }).ToArray();

        var x = Tokens.Select(t => Enumerable.Range(0, H).Select(c => (double)fx.W["model.embed_tokens.weight"][t * H + c]).ToArray()).ToArray();
        for (int l = 0; l < F.Layers; l++)
        {
            string p = $"model.layers.{l}";
            bool full = l % 4 == 3;
            var inv = InvFreq(full ? F.GlobalTheta : F.LocalTheta, yarn: full);
            double ms = full ? Mscale : 1.0;
            var hN = RmsNorm(x, fx.W[$"{p}.input_layernorm.weight"]);
            var q = MatMul(hN, fx.W[$"{p}.self_attn.q_proj.weight"], F.Heads * hd, H);
            var k = MatMul(hN, fx.W[$"{p}.self_attn.k_proj.weight"], F.KvHeads * hd, H);
            var v = MatMul(hN, fx.W[$"{p}.self_attn.v_proj.weight"], F.KvHeads * hd, H);
            void HeadNormRope(double[][] m, int heads, float[] w)
            {
                for (int t = 0; t < T; t++)
                    for (int h = 0; h < heads; h++)
                    {
                        var seg = m[t].AsSpan(h * hd, hd);
                        double s = 1 / Math.Sqrt(seg.ToArray().Sum(a => a * a) / hd + F.Eps);
                        for (int i = 0; i < hd; i++) seg[i] = seg[i] * s * w[i];
                        for (int i = 0; i < half; i++)
                        {
                            double c = Math.Cos(t * inv[i]) * ms, sn = Math.Sin(t * inv[i]) * ms, a = seg[i], b = seg[i + half];
                            seg[i] = a * c - b * sn; seg[i + half] = a * sn + b * c;
                        }
                    }
            }
            HeadNormRope(q, F.Heads, fx.W[$"{p}.self_attn.q_norm.weight"]);
            HeadNormRope(k, F.KvHeads, fx.W[$"{p}.self_attn.k_norm.weight"]);
            var ctx = new double[T][];
            for (int t = 0; t < T; t++)
            {
                ctx[t] = new double[F.Heads * hd];
                for (int h = 0; h < F.Heads; h++)
                {
                    int kvh = h / group;
                    int lo = full ? 0 : Math.Max(0, t - F.Window + 1);
                    var sc = new double[t - lo + 1];
                    for (int j = lo; j <= t; j++)
                    {
                        double d = 0; for (int i = 0; i < hd; i++) d += q[t][h * hd + i] * k[j][kvh * hd + i];
                        sc[j - lo] = d / Math.Sqrt(hd);
                    }
                    double mx = sc.Max(), z = sc.Sum(s => Math.Exp(s - mx));
                    for (int j = lo; j <= t; j++)
                    {
                        double pr = Math.Exp(sc[j - lo] - mx) / z;
                        for (int i = 0; i < hd; i++) ctx[t][h * hd + i] += pr * v[j][kvh * hd + i];
                    }
                }
            }
            var o = MatMul(ctx, fx.W[$"{p}.self_attn.o_proj.weight"], H, F.Heads * hd);
            for (int t = 0; t < T; t++) for (int c = 0; c < H; c++) x[t][c] += o[t][c];

            var h2 = RmsNorm(x, fx.W[$"{p}.post_attention_layernorm.weight"]);
            var router = MatMul(h2, fx.W[$"{p}.mlp.gate.weight"], F.Experts, H);
            for (int t = 0; t < T; t++)
            {
                double mx = router[t].Max(), z = router[t].Sum(a => Math.Exp(a - mx));
                var pr = router[t].Select(a => Math.Exp(a - mx) / z).ToArray();
                int[] top = Enumerable.Range(0, F.Experts).OrderByDescending(e => pr[e]).Take(F.TopK).ToArray();
                double norm = top.Sum(e => pr[e]);
                var acc = new double[H];
                foreach (int e in top)
                {
                    var g = MatMul([h2[t]], fx.W[$"{p}.mlp.experts.{e}.gate_proj.weight"], F.MoeInter, H)[0];
                    var u = MatMul([h2[t]], fx.W[$"{p}.mlp.experts.{e}.up_proj.weight"], F.MoeInter, H)[0];
                    var act = g.Select((a, i) => a / (1 + Math.Exp(-a)) * u[i]).ToArray();
                    var dn = MatMul([act], fx.W[$"{p}.mlp.experts.{e}.down_proj.weight"], H, F.MoeInter)[0];
                    for (int c = 0; c < H; c++) acc[c] += pr[e] / norm * dn[c];
                }
                for (int c = 0; c < H; c++) x[t][c] += acc[c];
            }
        }
        var fin = RmsNorm(x, fx.W["model.norm.weight"]);
        var logits = MatMul(fin, fx.W["lm_head.weight"], F.Vocab, H);
        return logits.SelectMany(r => r).ToArray();
    }

    private static double MaxAbsDiff(float[] a, double[] b) { double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }

    // ───────────────────────── tests ─────────────────────────

    [Fact]
    public void HfConfig_MapsMellum_PerLayerWindowAndSplitRope()
    {
        var c = F.Config();
        Assert.Equal(Architecture.Mellum, c.Architecture);
        Assert.Equal(new int?[] { F.Window, F.Window, F.Window, null }, c.PerLayerSlidingWindow);
        Assert.False(c.IsFullAttentionLayer(0)); Assert.True(c.IsFullAttentionLayer(3));
        Assert.Equal(RoPEScalingType.None, c.RoPEConfig!.Value.ScalingType);
        Assert.Equal(F.LocalTheta, c.RoPEConfig.Value.Theta);
        var g = c.GlobalRoPEConfig!.Value;
        Assert.True(g.IsDenseYarnActive);
        Assert.Equal((F.GlobalTheta, F.YarnFactor, F.YarnOrigCtx), (g.Theta, g.ScalingFactor, g.OrigMaxSeqLen));
        Assert.Equal(1.0f, g.AttnFactor);                                   // HF attention_factor == the default 1 + 0.1 ln f: not applied twice
        Assert.Equal(1 + 0.1f * MathF.Log(F.YarnFactor), g.ComputeYarnMscaleMultiplier(Architecture.Mellum), 5);
        Assert.NotNull(c.Moe); Assert.Equal((F.Experts, F.TopK, true), (c.Moe!.NumExperts, c.Moe.NumExpertsPerTok, c.Moe.NormTopKProb));
        Assert.Null(c.Moe.SharedExpertIntermediateSize);
    }

    [Theory]
    [InlineData("full_attention")]
    [InlineData("sliding_attention")]
    public void HfConfig_MissingRopeParametersBlock_IsRefused_NotRunOnOneTable(string drop)
    {
        var node = System.Text.Json.Nodes.JsonNode.Parse(F.ConfigJson)!.AsObject();
        Assert.True(node["rope_parameters"]!.AsObject().Remove(drop));
        var ex = Assert.Throws<InvalidDataException>(() => HfConfigExtractor.Extract(node.ToJsonString()));
        Assert.Contains("rope_parameters", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void HfConfig_WithoutLayerTypes_FallsBackToLlamaCppsThreeToOnePattern()
    {
        // 8 layers so the second cycle is visible: windowed il % 4 < 3, full il % 4 == 3.
        var node = System.Text.Json.Nodes.JsonNode.Parse(F.ConfigJson)!.AsObject();
        node["num_hidden_layers"] = 8;
        node.Remove("layer_types"); node.Remove("mlp_layer_types");
        string json = node.ToJsonString();
        Assert.DoesNotContain("layer_types", json);
        var c = HfConfigExtractor.Extract(json);
        for (int l = 0; l < 8; l++) Assert.Equal(l % 4 == 3, c.IsFullAttentionLayer(l));
    }

    [Fact]
    public void Forward_MatchesIndependentReference()
    {
        var fx = MellumTinyFixture.Build();
        string path = Path.Combine(_dir, "mellum.safetensors"); fx.Write(path);
        double diff = MaxAbsDiff(Run(path, F.Config()), Reference(fx));
        _out.WriteLine($"clean max|diff| = {diff:E3}");
        Assert.True(diff < 2e-4, $"max |logit diff| {diff:E3}");
    }

    /// <summary>Each plausible wrong implementation must move the logits by far more than the clean model's error (observability = the fixture can fail).</summary>
    [Fact]
    public void Mutants_AreAllObservable()
    {
        var fx = MellumTinyFixture.Build();
        string path = Path.Combine(_dir, "mellum.safetensors"); fx.Write(path);
        string noQk = Path.Combine(_dir, "mellum-noqk.safetensors"); fx.Write(noQk, withQkNorm: false);
        var good = F.Config();
        var refLogits = Reference(fx);
        double clean = MaxAbsDiff(Run(path, good), refLogits);
        var yarn = good.GlobalRoPEConfig!.Value;
        var mutants = new Dictionary<string, (string Path, ModelConfig Cfg)>
        {
            ["yarn_on_all_layers"] = (path, good with { RoPEConfig = yarn with { Theta = F.LocalTheta } }),
            ["yarn_on_swa_only"] = (path, good with { RoPEConfig = yarn, GlobalRoPEConfig = good.RoPEConfig }),
            ["swa_theta_for_all"] = (path, good with { GlobalRoPEConfig = good.RoPEConfig }),
            ["window_pattern_shifted"] = (path, good with { PerLayerSlidingWindow = new int?[] { null, F.Window, F.Window, F.Window } }),
            ["window_off_by_one"] = (path, good with { PerLayerSlidingWindow = new int?[] { F.Window + 1, F.Window + 1, F.Window + 1, null } }),
            ["all_layers_full"] = (path, good with { PerLayerSlidingWindow = new int?[] { null, null, null, null } }),
            ["yarn_mscale_applied_twice"] = (path, good with { GlobalRoPEConfig = yarn with { AttnFactor = 1 + 0.1f * MathF.Log(F.YarnFactor) } }),
            ["yarn_without_mscale_arch"] = (path, good with { Architecture = Architecture.QwenMoe }),
            ["no_qk_norm"] = (noQk, good),
            ["router_not_renormalised"] = (path, good with { Moe = good.Moe! with { NormTopKProb = false } }),
        };
        var survivors = new List<string>();
        foreach (var (name, (p, cfg)) in mutants)
        {
            double d = MaxAbsDiff(Run(p, cfg), refLogits);
            _out.WriteLine($"{name}: max|diff| {d:E3} (clean {clean:E3})");
            if (!(d > 1e-2 && d > 100 * clean)) survivors.Add($"{name} ({d:E2})");
        }
        Assert.True(survivors.Count == 0, "mutants the fixture cannot see: " + string.Join(", ", survivors));
    }
}
