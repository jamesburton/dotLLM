using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.NemotronHLoraGpuFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// DoRA scale vectors over the quantized bases a Nemotron-H model carries that the default <see cref="DoraScaleCache"/> refuses (#2375): MXFP4 routed-expert banks (the Vulkan expert kernels
/// cannot load them yet, #402 / #1038, so the per-expert slab addressing is proved here on the shared resolver both hosts use) and NVFP4 SSM projections with a per-tensor scale K != 1.
/// Oracles are independent: the MXFP4 case recomputes <c>m / ||W0_e + s B A||</c> in double from the bank bytes; the NVFP4 case compares against the same dequantized values stored F32
/// (the fixture's own twin), where K is the only thing that differs from a plain F32 base. Both can fail: the wrong-expert resolver and the K-less norm are applied as mutants.
/// </summary>
public sealed unsafe class NemotronHDoraQuantizedBaseTests
{
    private const int Hidden = 64, Experts = 4, Inter = 8, Rank = 2;

    private static NemotronHLayerWeights[] MxfpBankLayer(List<nint> allocs, out nint upBank, out nint downBank, out long upPer, out long downPer)
    {
        // up: Inter rows of Hidden (K = 64: 2 blocks of 17 B), down: Hidden rows of K = 32 (1 block). Block = [E8M0 scale | 16 nibble bytes]; scales near 2^0, every nibble code is a valid E2M1 value.
        var rng = new Random(2375);
        long upRow = Dequantize.RowByteSize(Hidden, QuantizationType.MXFP4), downRow = Dequantize.RowByteSize(32, QuantizationType.MXFP4);
        upPer = Inter * upRow; downPer = Hidden * downRow;
        upBank = Bank(Experts * upPer, 17); downBank = Bank(Experts * downPer, 17);
        nint Bank(long bytes, int block)
        {
            nint p = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)bytes, 64); allocs.Add(p);
            var span = new Span<byte>((void*)p, (int)bytes);
            for (int i = 0; i < span.Length; i++) span[i] = i % block == 0 ? (byte)(124 + rng.Next(0, 6)) : (byte)rng.Next(0, 256);
            return p;
        }
        return
        [
            new NemotronHLayerWeights
            {
                AttnNormWeight = new float[Hidden],
                Moe = new NemotronHMoeWeights
                {
                    GateInpWeight = 0, GateInpQuantType = QuantizationType.F32, SelectionBias = new float[Experts],
                    UpExpsWeight = upBank, UpExpsQuantType = QuantizationType.MXFP4, UpPerExpertBytes = upPer,
                    DownExpsWeight = downBank, DownExpsQuantType = QuantizationType.MXFP4, DownPerExpertBytes = downPer,
                    UpShexpWeight = 0, UpShexpQuantType = QuantizationType.F32, DownShexpWeight = 0, DownShexpQuantType = QuantizationType.F32,
                    NumExperts = Experts, NumExpertsPerTok = 2, MoeIntermediateSize = Inter, SharedIntermediateSize = 8, NormalizeWeights = true, WeightsScale = 1f,
                },
            },
        ];
    }

    /// <summary>A DoRA adapter on every (expert, kind) site: random factors, magnitudes 0.5..1.5 x 1 (arbitrary, not tied to the norm: the test checks g = m / norm, not g near 1).</summary>
    private static LoraAdapter ExpertAdapter(List<nint> allocs, out Dictionary<string, (nint A, nint B, float[] M, int In, int Out)> factors)
    {
        var rng = new Random(11);
        var ad = new LoraAdapter("mxfp4-dora", Rank, 4f, ["fixture"]);
        factors = new();
        foreach (var kind in new[] { "up_proj", "down_proj" })
        {
            int inD = kind == "up_proj" ? Hidden : Inter, outD = kind == "up_proj" ? Inter : Hidden;
            // down_proj: K = Inter (up output width) for the adapter; the BANK row length for down is 32, so Inter must equal it for the shapes to agree
            if (kind == "down_proj") inD = 32;
            for (int e = 0; e < Experts; e++)
            {
                nint a = LoraAdapter.AllocAligned((long)outD * Rank), b = LoraAdapter.AllocAligned((long)Rank * inD), mh = LoraAdapter.AllocAligned(outD);
                var m = new float[outD];
                for (int i = 0; i < outD * Rank; i++) ((float*)a)[i] = (float)(rng.NextDouble() - 0.5);
                for (int i = 0; i < Rank * inD; i++) ((float*)b)[i] = (float)(rng.NextDouble() - 0.5);
                for (int i = 0; i < outD; i++) ((float*)mh)[i] = m[i] = 0.5f + (float)rng.NextDouble();
                string site = $"mlp.experts.{e}.{kind}";
                ad.AddLayerWeights(0, site, new LoraLayerWeights(a, b, inD, outD, MagnitudeHandle: mh));
                factors[site] = (a, b, m, inD, outD);
            }
        }
        return ad;
    }

    [Fact]
    public void Mxfp4Experts_GIsComputedPerExpertSlab_AndAWrongExpertResolverIsCaught()
    {
        var allocs = new List<nint>();
        try
        {
            // down_proj K must equal the up output width for a consistent bank; use Inter = 8 rows up, and give the down bank K = 32 (the adapter's inD above)
            var layers = MxfpBankLayer(allocs, out nint upBank, out nint downBank, out long upPer, out long downPer);
            using var ad = ExpertAdapter(allocs, out var f);
            DoraBaseSite? Good(int l, string p) => NemotronHDoraBase.Resolve(layers, Hidden, l, p);
            // down_proj of this synthetic layer is Hidden x 32 per expert: the resolver derives K from MoeIntermediateSize, so size it to the bank (32) for the down check
            var moe = layers[0].Moe!;
            var layersDown = new[] { new NemotronHLayerWeights { AttnNormWeight = layers[0].AttnNormWeight, Moe = new NemotronHMoeWeights
            {
                GateInpWeight = 0, GateInpQuantType = QuantizationType.F32, SelectionBias = moe.SelectionBias,
                UpExpsWeight = upBank, UpExpsQuantType = QuantizationType.MXFP4, UpPerExpertBytes = upPer,
                DownExpsWeight = downBank, DownExpsQuantType = QuantizationType.MXFP4, DownPerExpertBytes = downPer,
                UpShexpWeight = 0, UpShexpQuantType = QuantizationType.F32, DownShexpWeight = 0, DownShexpQuantType = QuantizationType.F32,
                NumExperts = Experts, NumExpertsPerTok = 2, MoeIntermediateSize = 32, SharedIntermediateSize = 8, NormalizeWeights = true, WeightsScale = 1f,
            } } };
            DoraBaseSite? GoodDown(int l, string p) => NemotronHDoraBase.Resolve(layersDown, Hidden, l, p);

            // The default cache refuses MXFP4 and names it
            var ex = Assert.Throws<LoraNotSupportedException>(() => new DoraScaleCache(null).Ensure(ad, "test", Good, layerSitesOnly: true));
            Assert.Contains("MXFP4", ex.Message);

            // up_proj: per-expert g against the double-precision reference over each expert's own slab
            var cache = new DoraScaleCache(null, allowMxfp4: true);
            cache.Ensure(ad, "test", (l, p) => p.EndsWith("up_proj", StringComparison.Ordinal) ? Good(l, p) : GoodDown(l, p), layerSitesOnly: true);
            double worst = 0;
            foreach (var (site, fac) in f)
            {
                var b = site.EndsWith("up_proj", StringComparison.Ordinal) ? Good(0, site)!.Value : GoodDown(0, site)!.Value;
                var g = cache.Snapshot(ad, 0, site, fac.Out)!;
                var row = new float[fac.In];
                float s = ((ILoraAdapter)ad).ScaleFor(ad.GetLayerWeights(0, site)!.Value);
                for (int r = 0; r < fac.Out; r++)
                {
                    Dequantize.ToFloat32(b.Weight + (nint)(r * Dequantize.RowByteSize(fac.In, QuantizationType.MXFP4)), fac.In, QuantizationType.MXFP4, row);
                    double ss = 0;
                    for (int c = 0; c < fac.In; c++)
                    {
                        double d = 0; for (int k = 0; k < Rank; k++) d += (double)((float*)fac.A)[r * Rank + k] * ((float*)fac.B)[k * fac.In + c];
                        double e = row[c] + s * d; ss += e * e;
                    }
                    double want = fac.M[r] / Math.Sqrt(ss);
                    worst = Math.Max(worst, Math.Abs((double)(float)g[r] - want) / want);
                }
            }
            Assert.True(worst < 2e-3, $"g differs from the per-slab reference by {worst:P3} (F16 storage is ~1e-3)");

            // Mutant: the resolver hands out expert e + 1's slab for expert e (and a slab stride of the wrong expert): g must leave the reference by far more than F16 rounding
            var wrong = new DoraScaleCache(null, allowMxfp4: true);
            DoraBaseSite? Shifted(int l, string p)
            {
                if (!NemotronHLora.TryParseExpertSite(p, out int e, out string kind)) return null;
                return (kind == "up_proj" ? Good(l, $"mlp.experts.{(e + 1) % Experts}.up_proj") : GoodDown(l, $"mlp.experts.{(e + 1) % Experts}.down_proj"));
            }
            using var ad2 = ExpertAdapter(allocs, out _);
            wrong.Ensure(ad2, "test", Shifted, layerSitesOnly: true);
            double maxDev = 0;
            foreach (var site in f.Keys)
            {
                int outD = f[site].Out;
                var g0 = cache.Snapshot(ad, 0, site, outD)!; var g1 = wrong.Snapshot(ad2, 0, site, outD)!;
                for (int r = 0; r < outD; r++) maxDev = Math.Max(maxDev, Math.Abs((double)(float)g0[r] - (float)g1[r]) / (float)g0[r]);
            }
            Assert.True(maxDev > 0.05, $"a wrong-expert slab resolver moves g by only {maxDev:P2}: the fixture cannot see the slab addressing");
        }
        finally { foreach (nint p in allocs) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p); }
    }

    [Fact]
    public void Nvfp4SsmProjections_GKeepsThePerTensorScale_AndMatchesTheF32Twin()
    {
        using var nv = new Fx(ssm: Fx.SsmStorage.Nvfp4Scaled);
        using var twin = new Fx(ssm: Fx.SsmStorage.Nvfp4AsF32Scaled);
        int layer = Fx.Group("in_proj").First().Layer;
        var sites = new[] { (layer, "in_proj"), (Fx.Group("out_proj").First().Layer, "out_proj") };
        using var plain = Fx.RandomAdapter("nv", sites);
        // the adapter with a magnitude per output row (fixed, 0.6..1.6): g = m / ||K W0 + s B A||
        var ad = new LoraAdapter("nv-dora", plain.Rank, plain.Alpha, ["fixture"]);
        var rng = new Random(5);
        var all = new List<nint>();
        try
        {
            foreach (var (l, proj, _, w) in plain.EnumerateWeights()!)
            {
                nint mh = LoraAdapter.AllocAligned(w.OutputDim);
                for (int i = 0; i < w.OutputDim; i++) ((float*)mh)[i] = 0.6f + (float)rng.NextDouble();
                ad.AddLayerWeights(l, proj, new LoraLayerWeights(w.AHandle, w.BHandle, w.InputDim, w.OutputDim, MagnitudeHandle: mh, SiteRank: w.SiteRank, SiteScale: w.SiteScale));
            }
            DoraBaseSite? Nv(int l, string p) => NemotronHDoraBase.Resolve(nv.Layers, Fx.Hidden, l, p);
            DoraBaseSite? Tw(int l, string p) => NemotronHDoraBase.Resolve(twin.Layers, Fx.Hidden, l, p);

            Assert.Contains("NVFP4", Assert.Throws<LoraNotSupportedException>(() => new DoraScaleCache(null).Ensure(ad, "test", Nv, layerSitesOnly: true)).Message);
            Assert.NotEqual(1f, Nv(sites[0].Item1, "in_proj")!.Value.BaseScale);   // K != 1 on this fixture

            var cNv = new DoraScaleCache(null, allowNvfp4: true); cNv.Ensure(ad, "test", Nv, layerSitesOnly: true);
            var cTw = new DoraScaleCache(null); cTw.Ensure(ad, "test", Tw, layerSitesOnly: true);
            var cNoK = new DoraScaleCache(null, allowNvfp4: true) { Mutant = DoraScaleCache.DoraMutant.DropBaseScale };
            var adNoK = Clone(ad);   // shares the factor handles of `plain` (which owns them): never disposed
            cNoK.Ensure(adNoK, "test", Nv, layerSitesOnly: true);
            foreach (var (l, proj, _, w) in plain.EnumerateWeights()!)
            {
                var a = cNv.Snapshot(ad, l, proj, w.OutputDim)!; var b = cTw.Snapshot(ad, l, proj, w.OutputDim)!; var c = cNoK.Snapshot(adNoK, l, proj, w.OutputDim)!;
                for (int i = 0; i < a.Length; i++) Assert.True(a[i] == b[i], $"{proj}[{i}]: NVFP4 g {(float)a[i]} differs from its F32 twin's {(float)b[i]}");
                double dev = 0; for (int i = 0; i < a.Length; i++) dev = Math.Max(dev, Math.Abs((double)(float)a[i] - (float)c[i]) / (float)a[i]);
                Assert.True(dev > 0.1, $"{proj}: dropping K moves g by only {dev:P1}: K is not exercised");
            }
        }
        finally { }
    }

    private static LoraAdapter Clone(LoraAdapter src)
    {
        var c = new LoraAdapter(src.Name + "-nok", src.Rank, src.Alpha, ["fixture"]);
        foreach (var (l, p, _, w) in src.EnumerateWeights()!) c.AddLayerWeights(l, p, w);
        return c;
    }
}
