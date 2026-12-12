using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using Xunit;
using BN = DotLLM.Tests.Unit.Models.Architectures.BitNetMoeLoraTests;
using Fx = DotLLM.Tests.Unit.Models.Architectures.DenseMoeLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// CPU-only guard for the fixtures of <c>CudaTransformerModelMoeMultiSharedBitNetLoraTests</c> (#2143): in EVERY scenario that suite compares across hosts (or against a merged-weights model), with the
/// adapter, without it and merged, the smallest gap between the last selected and the first unselected router logit is at least <see cref="MinGap"/>, far above the CPU-vs-CUDA base drift (~1e-3),
/// so no top-k near-tie can be resolved differently by the two hosts. The seeds and router scales below were chosen by <see cref="Scan"/> (a CPU scan; router adapters are fresh draws, so scenarios were
/// scanned, not guessed). <see cref="TheGuard_CanFail"/> shows the check is not vacuous.
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe sinks are process-global
public sealed class MultiSharedBitNetFixtureMarginTests : IDisposable
{
    /// <summary>Dense multi-shared fixture seed / router scale, BitNet fixture seed / router scale, and the margin the CUDA suite asserts per CPU run.</summary>
    internal const int DenseSeed = 21, BitNetSeed = 2;   // chosen by Scan (seeds 1-40 x scales 1,2,4,8,12): smallest gap over every scenario, base / adapter / merged = 0.104
    internal const float DenseScale = 12f, BitNetScale = 4f, MinGap = 0.05f, TargetGap = 0.1f;
    internal const int NShared = 3;

    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-margin-{Guid.NewGuid():N}");
    public MultiSharedBitNetFixtureMarginTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    internal static LoraAdapter Fused(string name, IEnumerable<(int Layer, string Proj)> sites, float amp = 0.3f, int n = NShared)
        => Fx.BuildAdapter(name, sites, 3, 6f, amplitude: amp, narrowToF16: true, sharedExperts: n);

    private static IEnumerable<(int Layer, string Proj)> AllFused()
    {
        for (int l = 0; l < Fx.NumLayers; l++) { yield return (l, Fx.FusedGate); yield return (l, Fx.FusedUp); yield return (l, Fx.FusedDown); }
    }

    /// <summary>Routed experts of <paramref name="layer"/> that the CPU prefill selects for at least 2 tokens, most-selected first (adapter sites on experts are only live if the expert is routed to).</summary>
    internal static int[] LiveExperts(List<int[]> selectionsPerLayer, int layer, int minTokens = 2)
        => selectionsPerLayer[layer].GroupBy(x => x).Where(g => g.Count() >= minTokens).OrderByDescending(g => g.Count()).ThenBy(g => g.Key).Select(g => g.Key).ToArray();

    /// <summary>Every dense scenario of the CUDA suite: (name, shared-expert count, adapter, decode). The routed experts the mixed adapter names are taken from the actual CPU selections at (seed, scale).</summary>
    internal static List<(string Name, int N, LoraAdapter Adapter, bool Decode)> DenseScenarios(int seed = DenseSeed, float scale = DenseScale)
    {
        var scratch = Path.Combine(Path.GetTempPath(), $"dotllm-live-sel-{Guid.NewGuid():N}");
        Directory.CreateDirectory(scratch);
        List<int[]> sel;
        try { DenseMoeMargin.MeasureWithSelections(Fx.Build(seed, true, true, scale, NShared), null, false, scratch, out sel); }
        finally { try { Directory.Delete(scratch, true); } catch { } }
        int Pick(int layer, int i) { var l = LiveExperts(sel, layer); return l.Length == 0 ? 0 : l[i % l.Length]; }
        var r = new List<(string, int, LoraAdapter, bool)>();
        for (int l = 0; l < Fx.NumLayers; l++)
            foreach (string site in new[] { Fx.FusedGate, Fx.FusedUp, Fx.FusedDown })
                r.Add(($"site {l}/{site}", NShared, Fused($"f-{l}-{site}", [(l, site)]), false));
        var mix = new List<(int, string)>(AllFused())
        {
            (1, Fx.RouterSite), (3, Fx.RouterSite),
            (2, $"mlp.experts.{Pick(2, 0)}.gate_proj"), (2, $"mlp.experts.{Pick(2, 1)}.up_proj"), (0, $"mlp.experts.{Pick(0, 0)}.down_proj"), (3, $"mlp.experts.{Pick(3, 0)}.up_proj"),
        };
        foreach (bool decode in new[] { false, true }) r.Add(($"mix decode={decode}", NShared, Fused("mix", mix, 0.25f), decode));
        r.Add(("plural-on-one", 1, Fx.BuildAdapter("plural-on-one", AllFused(), 3, 6f, amplitude: 0.2f, narrowToF16: true, sharedExperts: 1), false));
        foreach (string site in new[] { Fx.FusedGate, Fx.FusedUp, Fx.FusedDown }) r.Add(($"mutant {site}", NShared, Fused($"m-{site}", [(1, site)], 0.4f), false));
        return r;
    }

    /// <summary>BitNet adapter sites on layer 1; the routed experts named are taken from the actual CPU selections of the base model at (seed, scale) (each selected for at least 2 tokens when the fixture allows).</summary>
    internal static List<(int, string, int, int)> BitNetSites(bool router, bool experts, int seed = BitNetSeed, float scale = BitNetScale)
    {
        var sites = new List<(int, string, int, int)>();
        if (router) sites.Add((1, "mlp.gate", BN.MHidden, BN.MExperts));
        if (!experts) return sites;
        var scratch = Path.Combine(Path.GetTempPath(), $"dotllm-live-bn-{Guid.NewGuid():N}");
        Directory.CreateDirectory(scratch);
        var tap = new Sel();
        try
        {
            string path = BN.BuildModelFile(scratch, null, seed, scale);
            MoeRoutingProbe.Sink = tap;
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, BN.ModelConfig());
            using ITensor t = m.Forward(BN.Tok, BN.Pos, -1, null, null);
        }
        finally { MoeRoutingProbe.Sink = null; try { Directory.Delete(scratch, true); } catch { } }
        var live = LiveExperts(tap.Calls, 0);
        if (live.Length == 0) live = [0];
        int x0 = live[0], x1 = live[1 % live.Length];
        sites.Add((1, $"mlp.experts.{x0}.gate_proj", BN.MHidden, BN.MInter)); sites.Add((1, $"mlp.experts.{x1}.up_proj", BN.MHidden, BN.MInter));
        sites.Add((1, $"mlp.experts.{x0}.down_proj", BN.MInter, BN.MHidden));
        if (x1 != x0) sites.Add((1, $"mlp.experts.{x1}.down_proj", BN.MInter, BN.MHidden));
        return sites;
    }

    /// <summary>
    /// BitNet adapter of the CUDA suite. Expert-only adapters use a SMALL amplitude and alpha/rank = 8: a large delta (amp 0.5, alpha/rank 2) dominates the pre-norm activation, so the per-expert Sub-LN
    /// and the final RMSNorm normalise its scale away and a dropped alpha/rank moves the logits by only ~5% of the effect (the DropScale mutant survived on the 3060). At amp 0.03 / alpha 32 the
    /// delta stays comparable to the base and DropScale deviates by ~90% of the effect on the CPU (asserted by <see cref="MultiSharedBitNetLiveCaseTests"/>). Adapters with a router keep the large router
    /// amplitude (the router needs to flip selections) and a moderate expert amplitude.
    /// </summary>
    internal static LoraAdapter BitNetAdapter(string name, bool router, bool experts, float? alpha = null, bool downOnly = false)
    {
        var sites = BitNetSites(router, experts);
        if (downOnly) sites = sites.Where(x => x.Item2 == "mlp.gate" || x.Item2.EndsWith("down_proj")).ToList();
        return !router
            ? BN.MakeAdapter(name, sites, amp: ExpertAmp, alpha: alpha ?? ExpertAlpha, narrowToF16: true)
            : BN.MakeAdapter(name, sites, amp: experts ? 0.1f : 0.4f, alpha: alpha ?? 8f, routerAmp: BitNetRouterAmp, narrowToF16: true);
    }

    internal const float ExpertAmp = 0.03f, ExpertAlpha = 32f;

    /// <summary>Every BitNet scenario of the CUDA suite: (name, adapter-or-null, router-merged file?).</summary>
    internal static List<(string Name, LoraAdapter? Adapter, bool MergedRouter)> BitNetScenarios(int seed = BitNetSeed, float scale = BitNetScale)
    {
        var r = new List<(string, LoraAdapter?, bool)> { ("base", null, false) };
        foreach (var (router, experts) in new[] { (true, false), (false, true), (true, true) })
            r.Add(($"hook router={router} experts={experts}", BitNetAdapter("bn", router, experts), false));
        var rt = BN.MakeAdapter("router", BitNetSites(true, false), amp: 0.4f, routerAmp: BitNetRouterAmp, narrowToF16: true);
        r.Add(("router vs merged", rt, true));
        foreach (string what in new[] { "experts", "router" })
            r.Add(($"mutant {what}", BitNetAdapter("bn-mut", what == "router", what == "experts"), false));
        return r;
    }

    private sealed class Sel : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    internal static float MeasureBitNet(string path, ILoraAdapter? adapter)
    {
        var gap = new DenseMoeMargin.GapSink();
        MoeRoutingProbe.LogitsSink = gap;
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, BN.ModelConfig());
            using ITensor t = m.Forward(BN.Tok, BN.Pos, -1, null, adapter);
        }
        finally { MoeRoutingProbe.LogitsSink = null; }
        return gap.MinGap;
    }

    private (float Gap, string Where) DenseMin(int seed, float scale)
    {
        float min = float.PositiveInfinity; string where = "";
        var sc = DenseScenarios(seed, scale);
        try
        {
            foreach (var (name, n, ad, decode) in sc)
            {
                var b = Fx.Build(seed, true, true, scale, n);
                var merged = Fx.Build(seed, true, true, scale, n); merged.Merge(ad);
                foreach (var (what, fx, a) in new (string, Fx, ILoraAdapter?)[] { ("base", b, null), ("adapter", b, ad), ("merged", merged, null) })
                {
                    float g = DenseMoeMargin.Measure(fx, a, decode, _scratch).MinGap;
                    if (g < min) { min = g; where = $"{name} ({what})"; }
                }
            }
        }
        finally { foreach (var s in sc) s.Adapter.Dispose(); }
        return (min, where);
    }

    private unsafe float BitNetRouterEffect(int seed, float scale)
    {
        string path = BN.BuildModelFile(_scratch, null, seed, scale);
        using var ad = BN.MakeAdapter("router", BitNetSites(true, false), amp: 0.4f, routerAmp: BitNetRouterAmp, narrowToF16: true);
        float[] Run(ILoraAdapter? a)
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, BN.ModelConfig());
            using ITensor t = m.Forward(BN.Tok, BN.Pos, -1, null, a);
            return new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * BN.MVocab, BN.MVocab).ToArray();
        }
        float[] b = Run(null), h = Run(ad); float e = 0;
        for (int i = 0; i < b.Length; i++) e = MathF.Max(e, MathF.Abs(b[i] - h[i]));
        return e;
    }

    private int BitNetLive(int seed, float scale)
    {
        var tap = new Sel();
        string path = BN.BuildModelFile(_scratch, null, seed, scale);
        MoeRoutingProbe.Sink = tap;
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, BN.ModelConfig());
            using ITensor t = m.Forward(BN.Tok, BN.Pos, -1, null, null);
        }
        finally { MoeRoutingProbe.Sink = null; }
        return LiveExperts(tap.Calls, 0).Length;
    }

    private (float Gap, string Where) BitNetMin(int seed, float scale)
    {
        float min = float.PositiveInfinity; string where = "";
        var sc = BitNetScenarios(seed, scale);
        try
        {
            string basePath = BN.BuildModelFile(_scratch, null, seed, scale);
            foreach (var (name, ad, mergedRouter) in sc)
            {
                var runs = new List<(string, string, ILoraAdapter?)> { ("adapter", basePath, ad) };
                if (mergedRouter) runs.Add(("merged", BN.BuildModelFile(_scratch, g => MergeRouter(g, ad!), seed, scale), null));
                if (ad is not null) runs.Add(("base", basePath, null));
                foreach (var (what, path, a) in runs)
                {
                    float g = MeasureBitNet(path, a);
                    if (g < min) { min = g; where = $"{name} ({what})"; }
                }
            }
        }
        finally { foreach (var s in sc) s.Adapter?.Dispose(); }
        return (min, where);
    }

    private static unsafe float[] MergeRouter(float[] gate, ILoraAdapter ad)
    {
        var r = (float[])gate.Clone();
        var w = ad.GetLayerWeights(1, "mlp.gate")!.Value;
        float scale = ad.Alpha / ad.Rank;
        float* A = (float*)w.AHandle, B = (float*)w.BHandle;
        for (int e = 0; e < w.OutputDim; e++)
            for (int i = 0; i < w.InputDim; i++)
            {
                double d = 0; for (int k = 0; k < ad.Rank; k++) d += (double)A[e * ad.Rank + k] * B[k * w.InputDim + i];
                r[e * w.InputDim + i] += (float)(scale * d);
            }
        return r;
    }

    /// <summary>The chosen dense fixture (seed / router scale) has a smallest router top-k gap >= <see cref="TargetGap"/> in every scenario, base / adapter / merged.</summary>
    [Fact]
    public void DenseMultiSharedScenarios_HaveNoTopKNearTie()
    {
        var (gap, where) = DenseMin(DenseSeed, DenseScale);
        Assert.True(gap >= TargetGap, $"smallest router gap {gap:E3} at {where} < {TargetGap}: re-run Scan and update DenseSeed / DenseScale");
    }

    /// <summary>The chosen BitNet fixture has a smallest router gap >= <see cref="TargetGap"/> in every scenario (the CPU runs its oracle uses).</summary>
    [Fact]
    public void BitNetScenarios_HaveNoTopKNearTie()
    {
        var (gap, where) = BitNetMin(BitNetSeed, BitNetScale);
        Assert.True(gap >= TargetGap, $"smallest router gap {gap:E3} at {where} < {TargetGap}: re-run Scan and update BitNetSeed / BitNetScale");
    }

    private sealed class FlipSink : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    /// <summary>At the chosen router scale the BitNet router adapter of the CUDA suite still flips at least one selection (otherwise 'applied after top-k' could pass there).</summary>
    [Fact]
    public void BitNetRouterAdapter_StillFlipsSelections_AtTheChosenScale()
    {
        string path = BN.BuildModelFile(_scratch, null, BitNetSeed, BitNetScale);
        using var ad = BN.MakeAdapter("router", BitNetSites(true, false), amp: 0.4f, routerAmp: BitNetRouterAmp, narrowToF16: true);
        int Flips()
        {
            List<int[]> Run(ILoraAdapter? a)
            {
                var sink = new FlipSink(); MoeRoutingProbe.Sink = sink;
                try
                {
                    using var sf = SafetensorsFile.Open(path);
                    using var m = TransformerModel.LoadFromSafetensors(sf, BN.ModelConfig());
                    using ITensor t = m.Forward(BN.Tok, BN.Pos, -1, null, a);
                }
                finally { MoeRoutingProbe.Sink = null; }
                return sink.Calls;
            }
            var b = Run(null); var h = Run(ad);
            int n = 0; for (int c = 0; c < b.Count; c++) for (int i = 0; i < b[c].Length; i++) if (b[c][i] != h[c][i]) n++;
            return n;
        }
        Assert.True(Flips() >= 1, "the router adapter flips no selection at this router scale");
    }

    /// <summary>Router adapter amplitude of the BitNet scenarios (scaled with the router so the adapter stays visible).</summary>
    internal const float BitNetRouterAmp = 0.9f * BitNetScale;

    /// <summary>The guard can fail: a router scale of 0 makes every router logit equal (gap 0), which the same measurement reports.</summary>
    [Fact]
    public void TheGuard_CanFail()
    {
        // seed 1 / scale 1 genuinely near-ties (a scan found smallest gaps of 7e-5 there): the same measurement must report it, and the margin test above would fail on it
        Assert.True(DenseMin(1, 1f).Gap < MinGap, "the near-tie seed no longer near-ties: pick another control seed from the scan");
    }

    /// <summary>Scan (set DOTLLM_MARGIN_SCAN=1): prints the smallest gap per seed x router scale for both fixtures; the winners were copied into the constants above.</summary>
    [Fact]
    public void Scan()
    {
        if (Environment.GetEnvironmentVariable("DOTLLM_MARGIN_SCAN") != "1") return;
        string out_ = Environment.GetEnvironmentVariable("DOTLLM_MARGIN_SCAN_OUT") ?? Path.Combine(_scratch, "scan.txt");
        int lo = int.Parse(Environment.GetEnvironmentVariable("DOTLLM_MARGIN_LO") ?? "1"), hi = int.Parse(Environment.GetEnvironmentVariable("DOTLLM_MARGIN_HI") ?? "10");
        foreach (float scale in (Environment.GetEnvironmentVariable("DOTLLM_MARGIN_SCALES") ?? "1,2,3,4").Split(',').Select(float.Parse))
            for (int seed = lo; seed <= hi; seed++)
            {
                string kind = Environment.GetEnvironmentVariable("DOTLLM_MARGIN_KIND") ?? "both";
                if (kind != "bitnet") File.AppendAllText(out_, $"dense seed {seed} scale {scale}: {DenseMin(seed, scale)}" + Environment.NewLine);
                if (kind != "dense") File.AppendAllText(out_, $"bitnet seed {seed} scale {scale}: {BitNetMin(seed, scale)} live={BitNetLive(seed, scale)} routerEffect={BitNetRouterEffect(seed, scale)}" + Environment.NewLine);
            }
    }
}
