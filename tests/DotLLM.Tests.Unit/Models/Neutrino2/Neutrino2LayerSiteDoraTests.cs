using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Models.Neutrino2;
using DotLLM.Tests.Unit.Models.Neutrino2;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Neutrino2;

/// <summary>
/// Layer-site DoRA on the real Inkling-2-Mini weights, GGUF and Neutrino-2 (#2516). Skips without the model and the containers (CI never downloads them); HEAVY (page-cache the 5 GB containers).
/// <list type="bullet">
/// <item><see cref="RowReaders_ReproduceTheirGemm"/>: the norm pass reads each Neutrino-2 site through <c>Row(o)</c> (unrotated input basis, EoRA folded in), which must equal the
/// forward's own GEMM row: <c>Row(o) . x == Gemm(x)[o]</c>. A row of the wrong output (substitution) must not, so the probe can fail.</item>
/// <item><see cref="GgufAndNeutrino2_GAgree_WithinQuantisation"/>: the same adapter's g formed from the GGUF weights and from the Neutrino-2 decoders must agree to the quantisation noise of two
/// different compressions of one checkpoint (they are independent decoders of independent bytes).</item>
/// </list>
/// </summary>
public sealed unsafe class Neutrino2LayerSiteDoraTests
{
    private readonly ITestOutputHelper _out;
    public Neutrino2LayerSiteDoraTests(ITestOutputHelper output) => _out = output;

    private static readonly string[] DenseSites = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_attn", "attn_sink_proj", "rel_proj", "k_conv_proj", "v_conv_proj", Inkling2Lora.Router,
                                                    "controllers.attn.down_weight", "controllers.attn.gain_weight", "controllers.mlp.forget_weight"];

    private static (double Worst, int Rows, double SubstitutionDiffers) CheckRows(Func<int, float[]> row, Action<float[], float[]> gemm, int rows, int cols, int seed)
    {
        var x = new float[cols]; var rnd = new Random(seed);
        for (int i = 0; i < cols; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1);
        var y = new float[rows];
        gemm(x, y);
        double xn = Math.Sqrt(x.Sum(v => (double)v * v)), worst = 0; int missed = 0;
        int step = Math.Max(1, rows / 96), probed = 0;
        for (int o = 0; o < rows; o += step, probed++)
        {
            var r = row(o);
            double dot = 0, rn = 0; for (int i = 0; i < cols; i++) { dot += (double)r[i] * x[i]; rn += (double)r[i] * r[i]; }
            double scale = Math.Sqrt(rn) * xn + 1e-9;
            worst = Math.Max(worst, Math.Abs(dot - y[o]) / scale);
            // substitution: the neighbouring output's row must NOT reproduce this output (relative to the row's own scale)
            var other = row((o + 1) % rows);
            double dOther = 0; for (int i = 0; i < cols; i++) dOther += (double)other[i] * x[i];
            if (Math.Abs(dOther - y[o]) / scale > 5e-4) missed++;
        }
        return (worst, probed, (double)missed / probed);
    }

    [SkippableFact]
    public void RowReaders_ReproduceTheirGemm()
    {
        using var n2 = Neutrino2Oracle.Load(Neutrino2Groups.All);
        var model = n2.Model;
        var cfg = model.Config.Inkling2!;
        int[] layers = [0, Enumerable.Range(0, model.Config.NumLayers).First(l => !cfg.IsLocalLayer[l]), cfg.LoopStart];
        int checkedSites = 0, minSubstitutions = int.MaxValue;
        double worstAll = 0;
        foreach (int layer in layers.Distinct())
        {
            foreach (string site in DenseSites)
            {
                if (model.ExternalLinearOf(layer, site) is not { } ext) continue;
                var (worst, rows, miss) = CheckRows(o => { var d = new float[ext.In]; ext.Row(o, d); return d; },
                    (x, y) => { fixed (float* xp = x) fixed (float* yp = y) ext.Gemm(xp, yp, 1); }, ext.Out, ext.In, 31 + layer);
                _out.WriteLine($"layer {layer} {site} [{ext.Out}x{ext.In}] ({ext.GetType().Name}): worst relative row error {worst:E2} over {rows} rows; wrong-row substitution differs on {miss:P0} of rows");
                Assert.True(worst < 5e-4, $"layer {layer} {site}: Row(o) . x differs from the GEMM by {worst:E2}");
                if (ext.Out > 1) minSubstitutions = Math.Min(minSubstitutions, miss > 0.9 ? 1 : 0);
                worstAll = Math.Max(worstAll, worst); checkedSites++;
            }
            if (model.ExpertDecoderOf(layer) is { } ex)
            {
                int ff = cfg.ExpertFfLength, H = model.Config.HiddenSize;
                foreach (int e in new[] { 0, 7, cfg.ExpertCount - 1 })
                {
                    var (w1, r1, m1) = CheckRows(o => { var d = new float[H]; ex.GateUpRow(e, o, d); return d; }, (x, y) => { fixed (float* xp = x) fixed (float* yp = y) ex.GateUp(e, xp, yp, 1); }, 2 * ff, H, 5 + e);
                    var (w2, r2, m2) = CheckRows(o => { var d = new float[ff]; ex.DownRow(e, o, d); return d; }, (x, y) => { fixed (float* xp = x) fixed (float* yp = y) ex.Down(e, xp, yp, 1); }, H, ff, 9 + e);
                    _out.WriteLine($"layer {layer} expert {e}: gate_up worst {w1:E2} ({r1} rows, substitution differs on {m1:P0}), down worst {w2:E2} ({r2} rows, differs on {m2:P0})");
                    Assert.True(w1 < 5e-4 && w2 < 5e-4, $"layer {layer} expert {e}: expert row differs from its GEMM (gate_up {w1:E2}, down {w2:E2})");
                    Assert.True(m1 > 0.9 && m2 > 0.9, "the wrong-row substitution still matched: the probe cannot discriminate");
                    checkedSites += 2;
                }
            }
        }
        Assert.True(checkedSites >= 20, $"only {checkedSites} sites were Neutrino-2 decoders: the groups were not applied");
        Assert.True(minSubstitutions >= 1, "the wrong-row substitution matched on a dense site: the probe cannot discriminate");
    }

    /// <summary>A rank-4 adapter over the sites below (amplitude chosen from the base rows so that s dW is ~30% of the row RMS), magnitudes 1: g = 1 / ||K W0 + s dW|| is compared between the two sources.</summary>
    private static LoraAdapter BuildAdapter(Inkling2TransformerModel model, IEnumerable<(int Layer, string Proj)> sites, out List<(int, string)> list)
    {
        const int rank = 4; const float alpha = 16f;
        var ad = new LoraAdapter("n2-dora-g", rank, alpha, ["fixture"]);
        list = [];
        var rng = new Random(2516);
        foreach (var (layer, proj) in sites)
        {
            var site = model.ResolveDoraBase(layer, proj) ?? throw new InvalidOperationException($"no base for layer {layer} {proj}");
            int outD = site.OutputDim, inD = site.InputDim;
            var row = new float[inD];
            double rms = 0; int probe = Math.Min(outD, 8);
            for (int o = 0; o < probe; o++)
            {
                if (site.Reader is { } rd) rd(o, row); else DotLLM.Cpu.Kernels.Dequantize.ToFloat32(site.Weight + (nint)(o * DotLLM.Cpu.Kernels.Dequantize.RowByteSize(inD, site.QuantType)), inD, site.QuantType, row);
                rms += row.Sum(v => (double)v * v * site.BaseScale * site.BaseScale) / inD;
            }
            rms = Math.Sqrt(rms / probe);
            float s = alpha / rank;
            float amp = (float)Math.Sqrt(0.3 * rms * 3 / (s * Math.Sqrt(rank)));   // sd(dW) = a^2 sqrt(rank)/3, so s * sd = 0.3 rms
            nint b = LoraAdapter.AllocAligned((long)rank * inD), a = LoraAdapter.AllocAligned((long)outD * rank), m = LoraAdapter.AllocAligned(outD * 4L);
            for (long i = 0; i < (long)rank * inD; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long i = 0; i < (long)outD * rank; i++) ((float*)a)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long i = 0; i < outD; i++) ((float*)m)[i] = 1f;
            ad.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inD, outD, MagnitudeHandle: m));
            list.Add((layer, proj));
        }
        return ad;
    }

    [SkippableFact]
    public void GgufAndNeutrino2_GAgree_WithinQuantisation()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_N2_DORA_PARITY") != "0", "disabled");
        using var gguf = Neutrino2Oracle.Load(Neutrino2Groups.None);
        using var n2 = Neutrino2Oracle.Load(Neutrino2Groups.All);
        var cfg = gguf.Model.Config.Inkling2!;
        int glob = Enumerable.Range(0, gguf.Model.Config.NumLayers).First(l => !cfg.IsLocalLayer[l]);
        var sites = new List<(int, string)>();
        foreach (int l in new[] { 1, glob, cfg.LoopStart })
            foreach (string p in new[] { "q_proj", "k_proj", "v_proj", "o_proj", "gate_attn", "rel_proj", Inkling2Lora.Router })
                if (gguf.Model.ResolveDoraBase(l, p) is not null) sites.Add((l, p));
        foreach (int e in new[] { 0, 3 })
            foreach (string k in new[] { "gate_proj", "up_proj", "down_proj" }) sites.Add((cfg.LoopStart, $"mlp.experts.{e}.{k}"));
        using var adapter = BuildAdapter(gguf.Model, sites, out _);

        double worstMedian = 0, worstP99 = 0, worstExpertMedian = 0;
        foreach (var (layer, proj) in sites)
        {
            var g1 = Stored(gguf.Model, adapter, layer, proj);
            var g2 = Stored(n2.Model, adapter, layer, proj);
            var ratios = g1.Zip(g2, (a, b) => (double)b / a).OrderBy(r => r).ToArray();
            double med = ratios[ratios.Length / 2], p01 = ratios[ratios.Length / 100], p99 = ratios[ratios.Length - 1 - ratios.Length / 100];
            _out.WriteLine($"layer {layer} {proj}: g(N2)/g(GGUF) median {med:F4}, 1%..99% {p01:F3}..{p99:F3}");
            bool expert = proj.StartsWith("mlp.experts.", StringComparison.Ordinal);
            if (expert) { worstExpertMedian = Math.Max(worstExpertMedian, Math.Abs(med - 1)); continue; }   // the trellis experts are a much lower-rate compression: their norm differs systematically
            worstMedian = Math.Max(worstMedian, Math.Abs(med - 1));
            worstP99 = Math.Max(worstP99, Math.Max(Math.Abs(p01 - 1), Math.Abs(p99 - 1)));
        }
        _out.WriteLine($"worst |median - 1| {worstMedian:F4}, worst 1%/99% deviation {worstP99:F3}");
        _out.WriteLine($"experts: worst |median - 1| {worstExpertMedian:F4}");
        // measured 2026-12-30: attention / router median within 0.5% and 1%..99% within 6%; the trellis experts 0-13% (2-3 bit codes shrink the row norm)
        Assert.True(worstMedian < 0.02, $"the g of the two weight sources disagrees by {worstMedian:P1} at the median on a dense site: one decoder reads the wrong weights");
        Assert.True(worstP99 < 0.10, $"g(N2)/g(GGUF) leaves 1 +- {worstP99:P0} at the tails on a dense site");
        Assert.True(worstExpertMedian < 0.25, $"expert g differs by {worstExpertMedian:P1} at the median");
    }

    private static float[] Stored(Inkling2TransformerModel model, ILoraAdapter adapter, int layer, string proj)
    {
        model.RequireAdapterAcceptable(adapter);
        var w = adapter.GetLayerWeights(layer, proj)!.Value;
        return model.DoraStore.Snapshot(adapter, layer, proj, w.OutputDim)!.Select(h => (float)h).ToArray();
    }
}
