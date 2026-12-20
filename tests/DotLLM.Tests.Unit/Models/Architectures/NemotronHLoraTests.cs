using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Runtime LoRA on the CPU Nemotron-H / Nemotron-H MoE model (#2143). Oracle: the adapter MERGED into the F32 weights of an identical synthetic model (<c>W' = W + (alpha / rank) A B</c>; a site behind a
/// per-tensor output scale or a per-expert path gets the delta divided by that scale). The fixture has two layers of every kind (a wrong-layer bug cannot hide as "skip"): Mamba2, attention, dense FFN and
/// LatentMoE (layer 3 with a latent, layer 7 without), with every dimension distinct and non-square (hidden 16, SSM inner 24, projections 59 / 24, attention 20 / 10, FFN 28, experts 12, shared 14, latent 6),
/// and non-trivial <c>ssm_in.scale</c> / <c>ssm_out.scale</c>. Rank 5, alpha 7 (scale 1.4). Seeds are FNV-1a over the site name.
/// </summary>
[Collection("NemotronHMoeStatics")]
public sealed unsafe partial class NemotronHLoraTests : IDisposable
{
    private const int Vocab = 16, Hidden = 16, Heads = 2, KvHeads = 1, HeadDim = 10, FfnInter = 28, Experts = 4, TopK = 2, MoeInter = 12, SharedInter = 14, Latent = 6;
    private const int DConv = 4, DInner = 24, DState = 4, NGroup = 1, NHead = 3;
    private const int InProj = 2 * DInner + 2 * NGroup * DState + NHead, QOut = Heads * HeadDim, KvOut = KvHeads * HeadDim;
    private const int Rank = 5;
    private const float Alpha = 7f, InScale = 0.7f, OutScale = 1.3f;
    private static readonly HybridLayerKind[] Kinds =
    [
        HybridLayerKind.Ssm, HybridLayerKind.Attention, HybridLayerKind.Ffn, HybridLayerKind.Ffn,   // 3 = MoE with latent
        HybridLayerKind.Ssm, HybridLayerKind.Attention, HybridLayerKind.Ffn, HybridLayerKind.Ffn,   // 6 = dense FFN, 7 = MoE without latent
    ];
    private static bool IsMoe(int l) => l == 3 || l == 7;
    private static bool HasLatent(int l) => l == 3;
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4];

    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    public NemotronHLoraTests(ITestOutputHelper output) => _output = output;
    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    // ───────────────────────────── fixture ─────────────────────────────

    private sealed class Fx : IDisposable
    {
        private readonly List<nint> _allocs = [];
        public readonly Dictionary<(int Layer, string Name), (nint Ptr, int Count)> Mats = new();
        public ModelConfig Config = null!;
        public NemotronHLayerWeights[] Layers = null!;
        public float[] OutNorm = null!;
        public nint Embed, Output;
        public readonly float[][] SelBias = new float[Kinds.Length][];

        public static uint Seed(int seed, string name, int salt = 0)
        {
            uint h = 2166136261u;
            foreach (char c in name) h = (h ^ c) * 16777619u;
            h = (h ^ (uint)seed) * 16777619u;
            h = (h ^ (uint)salt) * 16777619u;
            return h & 0x7FFFFFFF;
        }

        private nint Mat(int layer, string name, int count, float amp, int seed)
        {
            nint p = (nint)NativeMemory.AlignedAlloc((nuint)(count * sizeof(float)), 64);
            _allocs.Add(p);
            var rng = new Random((int)Seed(seed, name, layer));
            var d = new Span<float>((void*)p, count);
            for (int i = 0; i < count; i++) d[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            Mats[(layer, name)] = (p, count);
            return p;
        }

        private static float[] Vec(string name, int layer, int n, float amp, float off, int seed)
        {
            var rng = new Random((int)Seed(seed, name, layer));
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = off + ((float)rng.NextDouble() * 2f - 1f) * amp;
            return a;
        }

        public Fx(int seed = 4, QuantizationType qProjType = QuantizationType.F32)
        {
            var layout = new HybridLayerLayout
            {
                LayerKind = Kinds,
                HeadCountKv = Kinds.Select(k => k == HybridLayerKind.Attention ? KvHeads : 0).ToArray(),
                FeedForwardLength = Kinds.Select((k, l) => k == HybridLayerKind.Ffn ? (IsMoe(l) ? MoeInter : FfnInter) : 0).ToArray(),
            };
            Config = new ModelConfig
            {
                Architecture = Architecture.NemotronHMoe, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = FfnInter, NumLayers = Kinds.Length,
                NumAttentionHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim, MaxSequenceLength = 32, AttentionType = AttentionType.GQA,
                PositionEncodingType = PositionEncodingType.None, ActivationFunction = ActivationFunction.ReluSquared, NormType = NormType.RMSNorm, NormEpsilon = 1e-5f,
                TiedEmbeddings = false, HybridLayout = layout, SsmConfig = new MambaSsmConfig(DConv: DConv, DInner: DInner, DState: DState, NGroup: NGroup, NHead: NHead), ChatTemplate = null,
            };
            Embed = Mat(-1, "embed", Vocab * Hidden, 0.4f, seed);
            Output = Mat(-1, "output", Vocab * Hidden, 0.5f, seed);
            OutNorm = Vec("outnorm", -1, Hidden, 0.05f, 1f, seed);
            Layers = new NemotronHLayerWeights[Kinds.Length];
            for (int l = 0; l < Kinds.Length; l++)
            {
                float[] norm = Vec("norm", l, Hidden, 0.05f, 1f, seed);
                switch (Kinds[l])
                {
                    case HybridLayerKind.Ssm:
                        {
                            var a = new float[NHead];
                            for (int i = 0; i < a.Length; i++) a[i] = -(0.05f + 0.1f * (float)new Random((int)Seed(seed, "a", l * 10 + i)).NextDouble());
                            Layers[l] = new NemotronHLayerWeights
                            {
                                AttnNormWeight = norm,
                                Ssm = new NemotronHSsmWeights
                                {
                                    InWeight = Mat(l, "in_proj", InProj * Hidden, 0.45f, seed), InQuantType = QuantizationType.F32, InInputDim = Hidden, InOutputDim = InProj, InScale = InScale,
                                    Conv1dWeight = Vec("conv", l, DConv * (DInner + 2 * NGroup * DState), 0.3f, 0f, seed), Conv1dBias = Vec("convb", l, DInner + 2 * NGroup * DState, 0.1f, 0f, seed),
                                    A = a, D = Vec("d", l, NHead, 0.1f, 0f, seed), DtBias = Vec("dtb", l, NHead, 0.1f, 0f, seed), NormWeight = Vec("ssmnorm", l, DInner, 0.05f, 1f, seed),
                                    OutWeight = Mat(l, "out_proj", Hidden * DInner, 0.4f, seed), OutQuantType = QuantizationType.F32, OutInputDim = DInner, OutOutputDim = Hidden, OutScale = OutScale,
                                },
                            };
                            break;
                        }
                    case HybridLayerKind.Attention:
                        Layers[l] = new NemotronHLayerWeights
                        {
                            AttnNormWeight = norm,
                            Attention = new NemotronHAttentionWeights
                            {
                                QWeight = Mat(l, "q_proj", QOut * Hidden, 0.5f, seed), QQuantType = qProjType, QInputDim = Hidden, QOutputDim = QOut,
                                KWeight = Mat(l, "k_proj", KvOut * Hidden, 0.5f, seed), KQuantType = QuantizationType.F32, KInputDim = Hidden, KOutputDim = KvOut,
                                VWeight = Mat(l, "v_proj", KvOut * Hidden, 0.5f, seed), VQuantType = QuantizationType.F32, VInputDim = Hidden, VOutputDim = KvOut,
                                OWeight = Mat(l, "o_proj", Hidden * QOut, 0.5f, seed), OQuantType = QuantizationType.F32, OInputDim = QOut, OOutputDim = Hidden,
                                NumKvHeads = KvHeads,
                            },
                        };
                        break;
                    case HybridLayerKind.Ffn when !IsMoe(l):
                        Layers[l] = new NemotronHLayerWeights
                        {
                            AttnNormWeight = norm,
                            Ffn = new NemotronHFfnWeights
                            {
                                UpWeight = Mat(l, "up_proj", FfnInter * Hidden, 0.5f, seed), UpQuantType = QuantizationType.F32, UpInputDim = Hidden, UpOutputDim = FfnInter,
                                DownWeight = Mat(l, "down_proj", Hidden * FfnInter, 0.4f, seed), DownQuantType = QuantizationType.F32, DownInputDim = FfnInter, DownOutputDim = Hidden,
                                IntermediateSize = FfnInter,
                            },
                        };
                        break;
                    case HybridLayerKind.Ffn:
                        {
                            int ed = HasLatent(l) ? Latent : Hidden;
                            SelBias[l] = Vec("selbias", l, Experts, 0.3f, 0f, seed);
                            Layers[l] = new NemotronHLayerWeights
                            {
                                AttnNormWeight = norm,
                                Moe = new NemotronHMoeWeights
                                {
                                    GateInpWeight = Mat(l, "mlp.gate", Experts * Hidden, 1.5f, seed), GateInpQuantType = QuantizationType.F32, SelectionBias = SelBias[l],
                                    UpExpsWeight = Mat(l, "experts_up", Experts * MoeInter * ed, 0.6f, seed), UpExpsQuantType = QuantizationType.F32, UpPerExpertBytes = (long)MoeInter * ed * 4,
                                    DownExpsWeight = Mat(l, "experts_down", Experts * ed * MoeInter, 0.5f, seed), DownExpsQuantType = QuantizationType.F32, DownPerExpertBytes = (long)ed * MoeInter * 4,
                                    UpShexpWeight = Mat(l, "mlp.shared_expert.up_proj", SharedInter * Hidden, 0.5f, seed), UpShexpQuantType = QuantizationType.F32,
                                    DownShexpWeight = Mat(l, "mlp.shared_expert.down_proj", Hidden * SharedInter, 0.4f, seed), DownShexpQuantType = QuantizationType.F32,
                                    NumExperts = Experts, NumExpertsPerTok = TopK, MoeIntermediateSize = MoeInter, SharedIntermediateSize = SharedInter, NormalizeWeights = true, WeightsScale = 2.5f,
                                    LatentSize = HasLatent(l) ? Latent : 0,
                                    LatentDownWeight = HasLatent(l) ? Mat(l, "mlp.latent_down", Latent * Hidden, 0.5f, seed) : 0, LatentDownQuantType = QuantizationType.F32,
                                    LatentUpWeight = HasLatent(l) ? Mat(l, "mlp.latent_up", Hidden * Latent, 0.5f, seed) : 0, LatentUpQuantType = QuantizationType.F32,
                                },
                            };
                            break;
                        }
                }
            }
        }

        public void Dispose() { foreach (nint p in _allocs) NativeMemory.AlignedFree((void*)p); _allocs.Clear(); }
    }

    public static IEnumerable<(string Proj, int In, int Out)> SitesOf(int l)
    {
        switch (Kinds[l])
        {
            case HybridLayerKind.Ssm: yield return ("in_proj", Hidden, InProj); yield return ("out_proj", DInner, Hidden); break;
            case HybridLayerKind.Attention:
                yield return ("q_proj", Hidden, QOut); yield return ("k_proj", Hidden, KvOut); yield return ("v_proj", Hidden, KvOut); yield return ("o_proj", QOut, Hidden); break;
            case HybridLayerKind.Ffn when !IsMoe(l): yield return ("up_proj", Hidden, FfnInter); yield return ("down_proj", FfnInter, Hidden); break;
            case HybridLayerKind.Ffn:
                int ed = HasLatent(l) ? Latent : Hidden;
                yield return ("mlp.gate", Hidden, Experts);
                for (int e = 0; e < Experts; e++) { yield return ($"mlp.experts.{e}.up_proj", ed, MoeInter); yield return ($"mlp.experts.{e}.down_proj", MoeInter, ed); }
                yield return ("mlp.shared_expert.up_proj", Hidden, SharedInter); yield return ("mlp.shared_expert.down_proj", SharedInter, Hidden);
                if (HasLatent(l)) { yield return ("mlp.latent_down", Hidden, Latent); yield return ("mlp.latent_up", Latent, Hidden); }
                break;
        }
    }

    private static IEnumerable<(int Layer, string Proj)> AllSites() { for (int l = 0; l < Kinds.Length; l++) foreach (var s in SitesOf(l)) yield return (l, s.Proj); }

    private static (int In, int Out) Dims(int l, string proj) { foreach (var s in SitesOf(l)) if (s.Proj == proj) return (s.In, s.Out); throw new ArgumentException($"{l} {proj}"); }

    private static LoraAdapter Adapter(string name, IEnumerable<(int Layer, string Proj)> sites, float alpha = Alpha, int seed = 11, float amp = 0.3f)
    {
        var ad = new LoraAdapter(name, Rank, alpha, ["x"]);
        foreach (var (l, proj) in sites)
        {
            var (i, o) = Dims(l, proj);
            var rng = new Random((int)Fx.Seed(seed, proj, l));
            nint b = LoraAdapter.AllocAligned((long)Rank * i), a = LoraAdapter.AllocAligned((long)o * Rank);
            for (long k = 0; k < (long)Rank * i; k++) ((float*)b)[k] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long k = 0; k < (long)o * Rank; k++) ((float*)a)[k] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            ad.AddLayerWeights(l, proj, new LoraLayerWeights(a, b, i, o));
        }
        return ad;
    }

    /// <summary>Merges into the fixture's F32 weights (no hook code involved). Scaled sites (ssm in/out) divide the delta by the scale the model multiplies the base product by.</summary>
    private static void Merge(Fx fx, ILoraAdapter ad)
    {
        float s = ad.Alpha / ad.Rank;
        foreach (var (l, proj, _, w) in ad.EnumerateWeights()!)
        {
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;
            nint basePtr; long rowOff = 0; float div = 1f;
            if (NemotronHLora.TryParseExpertSite(proj, out int e, out string kind))
            {
                int ed = HasLatent(l) ? Latent : Hidden;
                basePtr = fx.Mats[(l, kind == "up_proj" ? "experts_up" : "experts_down")].Ptr;
                rowOff = (long)e * (kind == "up_proj" ? MoeInter : ed);
            }
            else
            {
                basePtr = fx.Mats[(l, proj)].Ptr;
                if (proj == "in_proj") div = InScale; else if (proj == "out_proj") div = OutScale;
            }
            float* W = (float*)basePtr;
            for (int o = 0; o < w.OutputDim; o++)
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0;
                    for (int r = 0; r < ad.Rank; r++) d += (double)A[o * ad.Rank + r] * B[r * w.InputDim + i];
                    W[(rowOff + o) * w.InputDim + i] += (float)(s * d / div);
                }
        }
    }

    private NemotronHTransformerModel Model(Fx fx)
    {
        _owned.Add(fx);
        var m = NemotronHTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutNorm, fx.Embed, QuantizationType.F32, fx.Output, QuantizationType.F32, Vocab, Hidden);
        _owned.Add(m);
        return m;
    }

    private static float[] Run(NemotronHTransformerModel m, ILoraAdapter? ad, bool grouped = true)
    {
        bool saved = NemotronHTransformerModel.GroupedMoePrefill;
        NemotronHTransformerModel.GroupedMoePrefill = grouped;
        try
        {
            m.ResetSequenceState();
            using var r = ((IModel)m).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, ad);
            return new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray();
        }
        finally { NemotronHTransformerModel.GroupedMoePrefill = saved; }
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { Assert.True(float.IsFinite(a[i]) && float.IsFinite(b[i])); m = Math.Max(m, Math.Abs(a[i] - b[i])); }
        return m;
    }

    private const float Tol = 1e-4f, MinEffect = 0.02f;   // measured runtime-vs-merged error is 1e-6 to 3e-6; the smallest mutant moves the logits by 0.17

    public static IEnumerable<object[]> Groups() => new[] { "in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "mlp.gate",
        "experts:up_proj", "experts:down_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "mlp.latent_down", "mlp.latent_up" }.Select(g => new object[] { g });

    private static IEnumerable<(int, string)> Group(string g) => AllSites().Where(s => g.StartsWith("experts:", StringComparison.Ordinal)
        ? s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) && s.Proj.EndsWith(g["experts:".Length..], StringComparison.Ordinal) : s.Proj == g);

    [Theory]
    [MemberData(nameof(Groups))]
    public void SiteGroup_MatchesTheMergedOracle_GroupedAndPerTokenMoe(string group)
    {
        var model = Model(new Fx());
        using var ad = Adapter("g", Group(group));
        var ofx = new Fx();
        Merge(ofx, ad);
        var oracle = Model(ofx);
        foreach (bool grouped in new[] { true, false })
        {
            float[] b = Run(model, null, grouped), a = Run(model, ad, grouped), o = Run(oracle, null, grouped);
            float effect = MaxDiff(a, b), err = MaxDiff(a, o);
            _output.WriteLine($"{group} grouped={grouped}: effect {effect:G4}, runtime-vs-merged {err:G3}");
            Assert.True(effect > MinEffect, $"{group}: the adapter must move the logits (effect {effect})");
            Assert.True(err < Tol, $"{group} (grouped={grouped}): runtime LoRA differs from the merged oracle by {err}");
        }
    }

    [Fact]
    public void AllSites_MatchTheMergedOracle()
    {
        var model = Model(new Fx());
        using var ad = Adapter("all", AllSites(), amp: 0.2f);
        var ofx = new Fx();
        Merge(ofx, ad);
        var oracle = Model(ofx);
        float effect = MaxDiff(Run(model, ad), Run(model, null)), err = MaxDiff(Run(model, ad), Run(oracle, null));
        _output.WriteLine($"all sites: effect {effect:G4}, runtime-vs-merged {err:G3}");
        Assert.True(effect > MinEffect);
        Assert.True(err < Tol);
    }

    [Fact]
    public void NullAdapter_AndZeroScale_AreBitIdentical_AndTheBaseIsUntouched()
    {
        var model = Model(new Fx());
        float[] b = Run(model, null);
        using var zero = Adapter("z", AllSites(), alpha: 0f);
        float[] z = Run(model, zero);
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], z[i]);
        using var live = Adapter("l", AllSites());
        Assert.True(MaxDiff(Run(model, live), b) > MinEffect);
        float[] again = Run(model, null);
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], again[i]);
    }

    public static IEnumerable<object[]> Mutants() =>
    [
        ["SkipSite", "in_proj"], ["SkipSite", "out_proj"], ["SkipSite", "q_proj"], ["SkipSite", "k_proj"], ["SkipSite", "v_proj"], ["SkipSite", "o_proj"],
        ["SkipSite", "up_proj"], ["SkipSite", "down_proj"], ["SkipSite", "mlp.gate"], ["SkipSite", "mlp.experts.*"], ["SkipSite", "mlp.shared_expert.*"], ["SkipSite", "mlp.latent_*"],
        ["WrongLayer", null!], ["SsmDeltaBeforeScale", null!],
    ];

    [Theory]
    [MemberData(nameof(Mutants))]
    public void Mutant_ChangesTheLogits_SoTheOracleTestsCanFail(string mutantName, string? site)
    {
        var model = Model(new Fx());
        using var ad = Adapter("m", AllSites(), amp: 0.2f);
        float[] good = Run(model, ad);
        model.LoraMutant = Enum.Parse<NemotronHLoraMutant>(mutantName); model.LoraMutantSite = site;
        float[] bad = Run(model, ad);
        model.LoraMutant = NemotronHLoraMutant.None; model.LoraMutantSite = null;
        float moved = MaxDiff(good, bad);
        _output.WriteLine($"{mutantName} {site}: mutant moves the logits by {moved:G4}");
        Assert.True(moved > 10 * Tol, $"{mutantName} {site} survived (moved {moved})");
    }

    [Fact]
    public void Admission_AcceptsEverySite_AndRefusesWhatCannotBeAppliedWhole()
    {
        var model = Model(new Fx());
        using var ok = Adapter("ok", AllSites());
        model.RequireAdapterAcceptable(ok);

        LoraAdapter One(int layer, string proj, int i, int o)
        {
            var ad = new LoraAdapter("one", Rank, Alpha, ["x"]);
            ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)o * Rank), LoraAdapter.AllocAligned((long)Rank * i), i, o));
            return ad;
        }
        using var norm = One(1, "norm", Hidden, Hidden);
        Assert.Contains("norm", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(norm)).Message);
        using var wrongKind = One(1, "in_proj", Hidden, InProj);                           // layer 1 is attention
        Assert.Contains("in_proj", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(wrongKind)).Message);
        using var noLatent = One(7, "mlp.latent_down", Hidden, Latent);                    // layer 7 has no latent
        Assert.Contains("latent", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(noLatent)).Message);
        using var badExpert = One(3, $"mlp.experts.{Experts}.up_proj", Latent, MoeInter);
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(badExpert));
        using var shape = One(1, "q_proj", Hidden, QOut - 1);
        Assert.Contains("shape", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(shape)).Message);
        using var layerOut = One(Kinds.Length, "q_proj", Hidden, QOut);
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(layerOut));
    }

    [Fact]
    public void ForwardBatch_And_TheMtpOverloads_CarryTheAdapter()
    {
        var model = Model(new Fx());
        using var ad = Adapter("fb", AllSites(), amp: 0.2f);
        var ofx = new Fx();
        Merge(ofx, ad);
        var oracle = Model(ofx);
        float[] oAll = Run(oracle, null);
        int v = Vocab;
        Assert.True(((IModel)model).SupportsRuntimeLora);
        model.ResetSequenceState();
        var req = new SequenceForwardRequest { TokenIds = Prompt, Positions = Enumerable.Range(0, Prompt.Length).ToArray(), KvCache = null!, Adapter = ad, LastTokenLogitsOnly = true };
        var outs = ((IModel)model).ForwardBatch([req], -1);
        try
        {
            float[] last = new ReadOnlySpan<float>((float*)outs[0].DataPointer + (long)(outs[0].Shape[0] - 1) * v, v).ToArray();
            Assert.True(MaxDiff(last, oAll[^v..]) < Tol, "ForwardBatch dropped or mis-applied the adapter");
            Assert.True(MaxDiff(last, Run(model, null)[^v..]) > MinEffect);
        }
        finally { foreach (var t in outs) t.Dispose(); }
        model.ResetSequenceState();
        using var r = ((IModel)model).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, ad, (IMtpState?)null, false);
        Assert.True(MaxDiff(new ReadOnlySpan<float>((void*)r.DataPointer, oAll.Length).ToArray(), oAll) < Tol);
    }

    // ───────────────────────────── loaders ─────────────────────────────

    private string TempPath(string suffix)
    {
        string p = Path.Combine(Path.GetTempPath(), $"dotllm-nemlora-{Environment.ProcessId}-{Guid.NewGuid():N}{suffix}");
        _owned.Add(new TempCleanup(p));
        return p;
    }

    private sealed class TempCleanup(string path) : IDisposable
    {
        public void Dispose() { try { if (Directory.Exists(path)) Directory.Delete(path, true); else File.Delete(path); } catch (IOException) { } }
    }

    [Fact]
    public void Peft_HfMixerNames_MapToRuntimeSites_AndAdmit()
    {
        var fx = new Fx();
        _owned.Add(fx);
        var model = Model(new Fx());
        string p = "base_model.model.backbone.layers.";
        (string Name, int Out, int In)[] mods =
        [
            (p + "0.mixer.in_proj", InProj, Hidden), (p + "0.mixer.out_proj", Hidden, DInner), (p + "1.mixer.q_proj", QOut, Hidden), (p + "1.mixer.o_proj", Hidden, QOut),
            (p + "2.mixer.up_proj", FfnInter, Hidden), (p + "2.mixer.down_proj", Hidden, FfnInter), (p + "3.mixer.gate", Experts, Hidden),
            (p + "3.mixer.experts.2.up_proj", MoeInter, Latent), (p + "3.mixer.experts.2.down_proj", Latent, MoeInter),
            (p + "3.mixer.shared_experts.up_proj", SharedInter, Hidden), (p + "3.mixer.shared_experts.down_proj", Hidden, SharedInter),
            (p + "3.mixer.fc1_latent_proj", Latent, Hidden), (p + "3.mixer.fc2_latent_proj", Hidden, Latent),
        ];
        string dir = TempPath("");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), $"{{\"r\":{Rank},\"lora_alpha\":{Rank + 2},\"peft_type\":\"LORA\",\"target_modules\":[\"x\"],\"target_parameters\":[\"backbone.layers.3.mixer.gate.weight\"]}}");   // the router is a raw parameter (NemotronHTopkRouter), adapted through peft target_parameters
        var header = new Dictionary<string, object>();
        var blobs = new List<byte[]>();
        long at = 0;
        foreach (var (name, o, i) in mods)
            foreach (var (which, shape) in new[] { ("A", new[] { Rank, i }), ("B", new[] { o, Rank }) })
            {
                string key = $"{name}.lora_{which}.weight";
                byte[] bytes = new byte[shape[0] * shape[1] * 4];
                var rng = new Random((int)Fx.Seed(5, key));
                for (int k = 0; k < shape[0] * shape[1]; k++) BitConverter.TryWriteBytes(bytes.AsSpan(k * 4), ((float)rng.NextDouble() - 0.5f) * 0.2f);
                header[key] = new { dtype = "F32", shape, data_offsets = new[] { at, at + bytes.Length } };
                blobs.Add(bytes); at += bytes.Length;
            }
        byte[] json = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(header));
        using (var fs = File.Create(Path.Combine(dir, "adapter_model.safetensors")))
        {
            fs.Write(BitConverter.GetBytes((long)json.Length)); fs.Write(json);
            foreach (var b in blobs) fs.Write(b);
        }
        using var ad = PeftAdapterLoader.LoadFromDirectory("nem", dir);
        var sites = ad.EnumerateWeights()!.Select(e => (e.Layer, e.Proj)).OrderBy(x => x.Layer).ThenBy(x => x.Proj, StringComparer.Ordinal).ToArray();
        (int, string)[] expected =
        [
            (0, "in_proj"), (0, "out_proj"), (1, "o_proj"), (1, "q_proj"), (2, "down_proj"), (2, "up_proj"),
            (3, "mlp.experts.2.down_proj"), (3, "mlp.experts.2.up_proj"), (3, "mlp.gate"), (3, "mlp.latent_down"), (3, "mlp.latent_up"),
            (3, "mlp.shared_expert.down_proj"), (3, "mlp.shared_expert.up_proj"),
        ];
        Assert.Equal(expected.OrderBy(x => x.Item1).ThenBy(x => x.Item2, StringComparer.Ordinal).ToArray(), sites);
        model.RequireAdapterAcceptable(ad);   // every mapped name is a site of the model with the right shape
    }

    [Theory]
    [InlineData("ssm_in", "in_proj", Hidden, InProj)]
    [InlineData("ssm_out", "out_proj", DInner, Hidden)]
    [InlineData("attn_q", "q_proj", Hidden, QOut)]
    [InlineData("ffn_gate_inp", "mlp.gate", Hidden, Experts)]
    [InlineData("ffn_up_shexp", "mlp.shared_expert.up_proj", Hidden, SharedInter)]
    [InlineData("ffn_latent_down", "mlp.latent_down", Hidden, Latent)]
    public void Gguf_LlamaCppNames_MapToRuntimeSites_WithTheNemotronConfig(string ggufSite, string expected, int inDim, int outDim)
    {
        var fx = new Fx();
        _owned.Add(fx);
        var w = new GgufWriter();
        w.AddString("general.architecture", "nemotron_h_moe"); w.AddString("general.type", "adapter"); w.AddString("adapter.type", "lora"); w.AddFloat32("adapter.lora.alpha", Rank + 2);
        string n = $"blk.3.{ggufSite}.weight";
        byte[] Bytes(int count) { var b = new byte[count * 4]; for (int i = 0; i < count; i++) BitConverter.TryWriteBytes(b.AsSpan(i * 4), 0.01f * (i % 7)); return b; }
        w.AddTensor(n + ".lora_a", [inDim, Rank], (uint)QuantizationType.F32, Bytes(inDim * Rank));
        w.AddTensor(n + ".lora_b", [Rank, outDim], (uint)QuantizationType.F32, Bytes(Rank * outDim));
        string path = TempPath(".gguf");
        File.WriteAllBytes(path, w.Build());
        using var ad = GgufLoraAdapterLoader.Load("g", path, fx.Config);
        var e = Assert.Single(ad.EnumerateWeights()!);
        Assert.Equal((3, expected), (e.Layer, e.Proj));
        // The family comes from the adapter file's general.architecture (#2167: the server loads adapters with no base config), so no config maps the same.
        using (var noCfg = GgufLoraAdapterLoader.Load("g1", path, baseConfig: null))
            Assert.Equal((3, expected), (Assert.Single(noCfg.EnumerateWeights()!).Layer, Assert.Single(noCfg.EnumerateWeights()!).Proj));
        // Under another family (and no Nemotron config) the generic names apply, where ssm_in has no site: the mapping is by family, never a collision.
        if (ggufSite == "ssm_in")
        {
            var w2 = new GgufWriter();
            w2.AddString("general.architecture", "qwen35moe"); w2.AddString("general.type", "adapter"); w2.AddString("adapter.type", "lora"); w2.AddFloat32("adapter.lora.alpha", Rank + 2);
            w2.AddTensor(n + ".lora_a", [inDim, Rank], (uint)QuantizationType.F32, Bytes(inDim * Rank));
            w2.AddTensor(n + ".lora_b", [Rank, outDim], (uint)QuantizationType.F32, Bytes(Rank * outDim));
            string path2 = TempPath(".gguf");
            File.WriteAllBytes(path2, w2.Build());
            Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("g2", path2, baseConfig: null));
        }
    }
}
