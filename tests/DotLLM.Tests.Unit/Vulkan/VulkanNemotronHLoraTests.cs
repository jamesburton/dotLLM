using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Nemotron-H / Nemotron-H MoE model (#2143). Oracles (the ones the other Vulkan LoRA suites use):
/// <list type="bullet">
/// <item><b>Same-backend merged oracle</b> for every site stored as F32 (Mamba2 in / out, attention, dense FFN, router, shared expert, latent projections): the adapter merged into the F32 weights of an
/// identical model built on the SAME Vulkan device (same kernels, only the delta differs), the routed experts' selections asserted identical first.</item>
/// <item>The routed experts' banks are Q8_0 on this backend (it has no F32 expert kernel), so a merged copy would re-quantize; those sites are checked against the CPU model running the same adapter
/// on a fixture whose routing is separated by construction (a selection bias spaced wider than the sigmoid range, so the top-k is data independent and cannot flip), after the base parity of that fixture is
/// shown to be tight. No cross-backend comparison is made on a random model.</item>
/// </list>
/// Mutants (skipped site per class, wrong layer) must each move the output; admission and the interface surface are checked without a GPU.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanNemotronHLoraTests : IDisposable
{
    private const int Vocab = 16, Hidden = 64, Heads = 4, KvHeads = 2, HeadDim = 8, FfnInter = 96, Experts = 4, TopK = 2, MoeInter = 64, SharedInter = 48, Latent = 32;
    private const int DConv = 4, DInner = 64, DState = 8, NGroup = 2, NHead = 4;
    private const int InProj = 2 * DInner + 2 * NGroup * DState + NHead, QOut = Heads * HeadDim, KvOut = KvHeads * HeadDim;
    private const int Rank = 5;
    private const float Alpha = 7f;
    private static readonly HybridLayerKind[] Kinds =
    [
        HybridLayerKind.Ssm, HybridLayerKind.Attention, HybridLayerKind.Ffn, HybridLayerKind.Ffn,
        HybridLayerKind.Ssm, HybridLayerKind.Attention, HybridLayerKind.Ffn, HybridLayerKind.Ffn,
    ];
    private static bool IsMoe(int l) => l == 3 || l == 7;
    private static bool HasLatent(int l) => l == 3;
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4];

    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    private VulkanDevice? _dev;
    private string _spv = "";
    public VulkanNemotronHLoraTests(ITestOutputHelper output) => _output = output;
    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); _dev?.Dispose(); }

    private sealed class Fx : IDisposable
    {
        private readonly List<nint> _allocs = [];
        public readonly Dictionary<(int Layer, string Name), nint> Mats = new();
        public ModelConfig Config = null!;
        public NemotronHLayerWeights[] Layers = null!;
        public float[] OutNorm = null!;
        public nint Embed, Output;

        public static uint Seed(int seed, string name, int salt = 0)
        {
            uint h = 2166136261u;
            foreach (char c in name) h = (h ^ c) * 16777619u;
            h = (h ^ (uint)seed) * 16777619u;
            h = (h ^ (uint)salt) * 16777619u;
            return h & 0x7FFFFFFF;
        }

        private float[] Rnd(string name, int layer, int n, float amp, float off, int seed)
        {
            var rng = new Random((int)Seed(seed, name, layer));
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = off + ((float)rng.NextDouble() * 2f - 1f) * amp;
            return a;
        }

        private nint Native(float[] data)
        {
            nint p = (nint)NativeMemory.AlignedAlloc((nuint)(data.Length * sizeof(float)), 64);
            _allocs.Add(p);
            data.CopyTo(new Span<float>((void*)p, data.Length));
            return p;
        }

        private nint Mat(int layer, string name, int count, float amp, int seed)
        {
            nint p = Native(Rnd(name, layer, count, amp, 0f, seed));
            Mats[(layer, name)] = p;
            return p;
        }

        /// <summary>A Q8_0 expert bank [Experts, rows, k] (k a multiple of 32), returned with its per-expert byte stride.</summary>
        private (nint Ptr, long PerExpert) Q8Bank(int layer, string name, int rows, int k, float amp, int seed)
        {
            long per = (long)rows * (k / 32) * 34;
            nint p = (nint)NativeMemory.AlignedAlloc((nuint)(per * Experts), 64);
            _allocs.Add(p);
            for (int e = 0; e < Experts; e++)
            {
                byte[] q = Quantize.FromFloat32(Rnd(name + e, layer, rows * k, amp, 0f, seed), rows * k, QuantizationType.Q8_0);
                q.CopyTo(new Span<byte>((byte*)p + e * per, (int)per));
            }
            return (p, per);
        }

        public Fx(int seed = 4)
        {
            Config = new ModelConfig
            {
                Architecture = Architecture.NemotronHMoe, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = FfnInter, NumLayers = Kinds.Length,
                NumAttentionHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim, MaxSequenceLength = 32, AttentionType = AttentionType.GQA,
                PositionEncodingType = PositionEncodingType.None, ActivationFunction = ActivationFunction.ReluSquared, NormType = NormType.RMSNorm, NormEpsilon = 1e-5f,
                TiedEmbeddings = false,
                HybridLayout = new HybridLayerLayout
                {
                    LayerKind = Kinds,
                    HeadCountKv = Kinds.Select(k => k == HybridLayerKind.Attention ? KvHeads : 0).ToArray(),
                    FeedForwardLength = Kinds.Select((k, l) => k == HybridLayerKind.Ffn ? (IsMoe(l) ? MoeInter : FfnInter) : 0).ToArray(),
                },
                SsmConfig = new MambaSsmConfig(DConv: DConv, DInner: DInner, DState: DState, NGroup: NGroup, NHead: NHead), ChatTemplate = null,
            };
            Embed = Native(Rnd("embed", -1, Vocab * Hidden, 0.5f, 0f, seed));
            Output = Native(Rnd("output", -1, Vocab * Hidden, 0.4f, 0f, seed));
            OutNorm = Rnd("outnorm", -1, Hidden, 0.05f, 1f, seed);
            Layers = new NemotronHLayerWeights[Kinds.Length];
            for (int l = 0; l < Kinds.Length; l++)
            {
                float[] norm = Rnd("norm", l, Hidden, 0.05f, 1f, seed);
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
                                    InWeight = Mat(l, "in_proj", InProj * Hidden, 0.2f, seed), InQuantType = QuantizationType.F32, InInputDim = Hidden, InOutputDim = InProj,
                                    Conv1dWeight = Rnd("conv", l, DConv * (DInner + 2 * NGroup * DState), 0.3f, 0f, seed), Conv1dBias = Rnd("convb", l, DInner + 2 * NGroup * DState, 0.1f, 0f, seed),
                                    A = a, D = Rnd("d", l, NHead, 0.1f, 0f, seed), DtBias = Rnd("dtb", l, NHead, 0.1f, 0f, seed), NormWeight = Rnd("ssmnorm", l, DInner, 0.05f, 1f, seed),
                                    OutWeight = Mat(l, "out_proj", Hidden * DInner, 0.2f, seed), OutQuantType = QuantizationType.F32, OutInputDim = DInner, OutOutputDim = Hidden,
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
                                QWeight = Mat(l, "q_proj", QOut * Hidden, 0.25f, seed), QQuantType = QuantizationType.F32, QInputDim = Hidden, QOutputDim = QOut,
                                KWeight = Mat(l, "k_proj", KvOut * Hidden, 0.25f, seed), KQuantType = QuantizationType.F32, KInputDim = Hidden, KOutputDim = KvOut,
                                VWeight = Mat(l, "v_proj", KvOut * Hidden, 0.25f, seed), VQuantType = QuantizationType.F32, VInputDim = Hidden, VOutputDim = KvOut,
                                OWeight = Mat(l, "o_proj", Hidden * QOut, 0.25f, seed), OQuantType = QuantizationType.F32, OInputDim = QOut, OOutputDim = Hidden,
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
                                UpWeight = Mat(l, "up_proj", FfnInter * Hidden, 0.25f, seed), UpQuantType = QuantizationType.F32, UpInputDim = Hidden, UpOutputDim = FfnInter,
                                DownWeight = Mat(l, "down_proj", Hidden * FfnInter, 0.2f, seed), DownQuantType = QuantizationType.F32, DownInputDim = FfnInter, DownOutputDim = Hidden,
                                IntermediateSize = FfnInter,
                            },
                        };
                        break;
                    default:
                        {
                            int ed = HasLatent(l) ? Latent : Hidden;
                            var up = Q8Bank(l, "experts_up", MoeInter, ed, 0.3f, seed);
                            var down = Q8Bank(l, "experts_down", ed, MoeInter, 0.25f, seed);
                            Layers[l] = new NemotronHLayerWeights
                            {
                                AttnNormWeight = norm,
                                Moe = new NemotronHMoeWeights
                                {
                                    GateInpWeight = Mat(l, "mlp.gate", Experts * Hidden, 0.4f, seed), GateInpQuantType = QuantizationType.F32,
                                    // Spaced wider than the sigmoid's (0, 1) range: experts 3 and 2 win for every token whatever the router says, so the top-k cannot flip.
                                    SelectionBias = [0f, 3f, 6f, 9f],
                                    UpExpsWeight = up.Ptr, UpExpsQuantType = QuantizationType.Q8_0, UpPerExpertBytes = up.PerExpert,
                                    DownExpsWeight = down.Ptr, DownExpsQuantType = QuantizationType.Q8_0, DownPerExpertBytes = down.PerExpert,
                                    UpShexpWeight = Mat(l, "mlp.shared_expert.up_proj", SharedInter * Hidden, 0.25f, seed), UpShexpQuantType = QuantizationType.F32,
                                    DownShexpWeight = Mat(l, "mlp.shared_expert.down_proj", Hidden * SharedInter, 0.25f, seed), DownShexpQuantType = QuantizationType.F32,
                                    NumExperts = Experts, NumExpertsPerTok = TopK, MoeIntermediateSize = MoeInter, SharedIntermediateSize = SharedInter, NormalizeWeights = true, WeightsScale = 2.5f,
                                    LatentSize = HasLatent(l) ? Latent : 0,
                                    LatentDownWeight = HasLatent(l) ? Mat(l, "mlp.latent_down", Latent * Hidden, 0.3f, seed) : 0, LatentDownQuantType = QuantizationType.F32,
                                    LatentUpWeight = HasLatent(l) ? Mat(l, "mlp.latent_up", Hidden * Latent, 0.3f, seed) : 0, LatentUpQuantType = QuantizationType.F32,
                                },
                            };
                            break;
                        }
                }
            }
        }

        public void Dispose() { foreach (nint p in _allocs) NativeMemory.AlignedFree((void*)p); _allocs.Clear(); }
    }

    private static IEnumerable<(string Proj, int In, int Out)> SitesOf(int l)
    {
        switch (Kinds[l])
        {
            case HybridLayerKind.Ssm: yield return ("in_proj", Hidden, InProj); yield return ("out_proj", DInner, Hidden); break;
            case HybridLayerKind.Attention:
                yield return ("q_proj", Hidden, QOut); yield return ("k_proj", Hidden, KvOut); yield return ("v_proj", Hidden, KvOut); yield return ("o_proj", QOut, Hidden); break;
            case HybridLayerKind.Ffn when !IsMoe(l): yield return ("up_proj", Hidden, FfnInter); yield return ("down_proj", FfnInter, Hidden); break;
            default:
                int ed = HasLatent(l) ? Latent : Hidden;
                yield return ("mlp.gate", Hidden, Experts);
                for (int e = 0; e < Experts; e++) { yield return ($"mlp.experts.{e}.up_proj", ed, MoeInter); yield return ($"mlp.experts.{e}.down_proj", MoeInter, ed); }
                yield return ("mlp.shared_expert.up_proj", Hidden, SharedInter); yield return ("mlp.shared_expert.down_proj", SharedInter, Hidden);
                if (HasLatent(l)) { yield return ("mlp.latent_down", Hidden, Latent); yield return ("mlp.latent_up", Latent, Hidden); }
                break;
        }
    }

    private static IEnumerable<(int Layer, string Proj)> AllSites() { for (int l = 0; l < Kinds.Length; l++) foreach (var s in SitesOf(l)) yield return (l, s.Proj); }
    private static (int In, int Out) Dims(int l, string p) { foreach (var s in SitesOf(l)) if (s.Proj == p) return (s.In, s.Out); throw new ArgumentException($"{l} {p}"); }

    private static LoraAdapter Adapter(string name, IEnumerable<(int Layer, string Proj)> sites, float alpha = Alpha, int seed = 11, float amp = 0.2f)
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

    private static void MergeF32(Fx fx, ILoraAdapter ad)
    {
        float s = ad.Alpha / ad.Rank;
        foreach (var (l, proj, _, w) in ad.EnumerateWeights()!)
        {
            float* A = (float*)w.AHandle, B = (float*)w.BHandle, W = (float*)fx.Mats[(l, proj)];   // only F32-stored sites merge exactly
            for (int o = 0; o < w.OutputDim; o++)
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0;
                    for (int r = 0; r < ad.Rank; r++) d += (double)A[o * ad.Rank + r] * B[r * w.InputDim + i];
                    W[(long)o * w.InputDim + i] += (float)(s * d);
                }
        }
    }

    private static bool IsF32Site(string proj) => !proj.StartsWith("mlp.experts.", StringComparison.Ordinal);

    private (VulkanNemotronHTransformerModel Vk, NemotronHTransformerModel Cpu) Models(Fx fx)
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _spv);
        _owned.Add(fx);
        _dev ??= VulkanDevice.Create();
        var vk = VulkanNemotronHTransformerModel.BuildFromPrebuiltWeights(_dev, fx.Config, fx.Layers, fx.OutNorm, fx.Output, QuantizationType.F32, Vocab, Hidden, fx.Embed, QuantizationType.F32, _spv);
        _owned.Add(vk);
        var cpu = NemotronHTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutNorm, fx.Embed, QuantizationType.F32, fx.Output, QuantizationType.F32, Vocab, Hidden);
        _owned.Add(cpu);
        return (vk, cpu);
    }

    private static float[] Run(IModel m, ILoraAdapter? ad)
    {
        m.ResetSequenceState();
        using var r = m.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, ad);
        return new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray();
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { Assert.True(float.IsFinite(a[i]) && float.IsFinite(b[i])); m = Math.Max(m, Math.Abs(a[i] - b[i])); }
        return m;
    }

    private const float MinEffect = 0.02f;

    public static IEnumerable<object[]> Groups() => new[] { "in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "mlp.gate",
        "experts:up_proj", "experts:down_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "mlp.latent_down", "mlp.latent_up" }.Select(g => new object[] { g });

    private static IEnumerable<(int, string)> Group(string g) => AllSites().Where(s => g.StartsWith("experts:", StringComparison.Ordinal)
        ? s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) && s.Proj.EndsWith(g["experts:".Length..], StringComparison.Ordinal) : s.Proj == g);

    [SkippableTheory]
    [MemberData(nameof(Groups))]
    public void SiteGroup_MatchesTheOracle(string group)
    {
        var (vk, cpu) = Models(new Fx());
        using var ad = Adapter("g", Group(group));
        float[] vb = Run(vk, null), va = Run(vk, ad), cb = Run(cpu, null), ca = Run(cpu, ad);
        float effect = MaxDiff(va, vb), floor = MaxDiff(vb, cb);
        _output.WriteLine($"{group}: Vulkan effect {effect:G4}, CPU effect {MaxDiff(ca, cb):G4}, base Vulkan-vs-CPU floor {floor:G3}");
        Assert.True(effect > MinEffect, $"{group}: the adapter must move the Vulkan logits (effect {effect})");
        if (IsF32Site(group))
        {
            // Same-backend merged oracle: an identical Vulkan model whose F32 weights carry the adapter.
            var mfx = new Fx();
            MergeF32(mfx, ad);
            var (mvk, _) = Models(mfx);
            float[] oracle = Run(mvk, null);
            float err = MaxDiff(va, oracle);
            _output.WriteLine($"{group}: runtime-vs-merged (same backend) {err:G3}");
            Assert.True(err < 2e-3f + 0.002f * effect, $"{group}: Vulkan runtime LoRA differs from the same-backend merged oracle by {err} (effect {effect})");
        }
        // CPU cross-check, valid because the routing is separated by construction: the base logits of the two backends must agree tightly first, then the adapted ones.
        Assert.True(floor < 0.05f, $"fixture is not a valid cross-backend instrument: base Vulkan-vs-CPU floor {floor}");
        float cross = MaxDiff(va, ca);
        Assert.True(cross < 3f * floor + 0.02f + 0.02f * effect, $"{group}: Vulkan adapted logits differ from the CPU's by {cross} (base floor {floor}, effect {effect})");
    }

    public static IEnumerable<object[]> Mutants() =>
    [
        ["SkipSite", "in_proj"], ["SkipSite", "out_proj"], ["SkipSite", "q_proj"], ["SkipSite", "k_proj"], ["SkipSite", "v_proj"], ["SkipSite", "o_proj"],
        ["SkipSite", "up_proj"], ["SkipSite", "down_proj"], ["SkipSite", "mlp.gate"], ["SkipSite", "mlp.experts.*"], ["SkipSite", "mlp.shared_expert.*"], ["SkipSite", "mlp.latent_*"],
        ["WrongLayer", null!],
    ];

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_MovesTheOutput_SoTheOracleTestsCanFail(string mutantName, string? site)
    {
        var (vk, _) = Models(new Fx());
        using var ad = Adapter("m", AllSites());
        float[] good = Run(vk, ad);
        vk.LoraMut = Enum.Parse<VulkanNemotronHTransformerModel.LoraMutantVk>(mutantName); vk.LoraMutSite = site;
        float[] bad = Run(vk, ad);
        vk.LoraMut = VulkanNemotronHTransformerModel.LoraMutantVk.None; vk.LoraMutSite = null;
        float moved = MaxDiff(good, bad);
        _output.WriteLine($"{mutantName} {site}: moves the logits by {moved:G4}");
        Assert.True(moved > 0.05f, $"{mutantName} {site} survived (moved {moved})");
    }

    [SkippableFact]
    public void NullAdapter_AndZeroScale_AreBitIdentical_AndDispatchesRan()
    {
        var (vk, _) = Models(new Fx());
        float[] b = Run(vk, null);
        using var zero = Adapter("z", AllSites(), alpha: 0f);
        float[] z = Run(vk, zero);
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], z[i]);
        using var live = Adapter("l", AllSites());
        Assert.True(MaxDiff(Run(vk, live), b) > MinEffect);
        Assert.True(vk.LoraSiteDispatches > 0 && vk.LoraExpertDispatches > 0, "token-level and expert hooks must both have run");
        float[] again = Run(vk, null);
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], again[i]);
    }

    [SkippableFact]
    public void ForwardBatch_And_TheMtpOverload_CarryTheAdapter_AndAdmissionRefusesWhole()
    {
        var (vk, _) = Models(new Fx());
        using var ad = Adapter("fb", AllSites());
        Assert.True(((IModel)vk).SupportsRuntimeLora);
        float[] direct = Run(vk, ad), baseLogits = Run(vk, null);
        int v = Vocab;
        vk.ResetSequenceState();
        var req = new SequenceForwardRequest { TokenIds = Prompt, Positions = Enumerable.Range(0, Prompt.Length).ToArray(), KvCache = null!, Adapter = ad, LastTokenLogitsOnly = true };
        var outs = ((IModel)vk).ForwardBatch([req], -1);
        try
        {
            float[] last = new ReadOnlySpan<float>((float*)outs[0].DataPointer + (long)(outs[0].Shape[0] - 1) * v, v).ToArray();
            Assert.True(MaxDiff(last, direct[^v..]) < 1e-4f, "ForwardBatch did not apply the adapter like Forward");
            Assert.True(MaxDiff(last, baseLogits[^v..]) > MinEffect);
        }
        finally { foreach (var t in outs) t.Dispose(); }
        var bad = new LoraAdapter("bad", Rank, Alpha, ["x"]);
        bad.AddLayerWeights(0, "norm", new LoraLayerWeights(LoraAdapter.AllocAligned(Hidden * Rank), LoraAdapter.AllocAligned(Rank * Hidden), Hidden, Hidden));
        Assert.Contains("norm", Assert.Throws<LoraNotSupportedException>(() => ((IModel)vk).RequireAdapterAcceptable(bad)).Message);
        bad.Dispose();
    }
}
