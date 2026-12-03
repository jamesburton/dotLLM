using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Models.Architectures;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Synthetic F32 qwen35moe fixture for the non-expert LoRA tests (#2121), shared by the CPU and CUDA suites: 4 layers (GDN, GDN, attention, attention) so that every site exists
/// on TWO layers of its kind (a wrong-layer bug cannot hide as "skip"), a shared expert, and pairwise-distinct widths (hidden 32, MoE intermediate 48, shared intermediate 40,
/// 3 GDN value heads, 3 query heads x 16 = 48 against 16 K/V) so that no site is square and a swapped in/out dim is detectable. Every projection weight is a plain F32 matrix the
/// oracle can merge an adapter into: <c>W' = W + (alpha / rank) A B</c>, which is mathematically the runtime delta <c>y += (alpha / rank) (x B^T) A^T</c>.
/// </summary>
internal sealed unsafe class Qwen3MoeHybridLoraFixture : IDisposable
{
    public const int VocabSize = 8, Hidden = 32, NumHeads = 3, NumKvHeads = 1, HeadDim = 16, RopeDim = 8, MaxSeqLen = 8;
    public const int MoeInter = 48, SharedInter = 40, NumExperts = 4, TopK = 2;
    public const int NVHead = 3, NKHead = 1, DState = 8, DConv = 4;
    public const int NumLayers = 4;
    public static readonly HybridLayerKind[] Kinds = [HybridLayerKind.GatedDeltaNet, HybridLayerKind.GatedDeltaNet, HybridLayerKind.Attention, HybridLayerKind.Attention];

    private readonly List<nint> _allocs = [];
    private readonly Dictionary<(int Layer, string Proj), nint> _weights = [];

    public ModelConfig Config = null!;
    public Qwen3MoeLayerWeights[] Layers = null!;
    public float[] OutputNormWeight = null!;
    public nint TokenEmbedPtr, OutputWeightPtr;

    /// <summary>Base-projection (input, output) dims of every adaptable site on <paramref name="layer"/> (expert sites are listed per expert).</summary>
    public static IEnumerable<(string Proj, int In, int Out)> SitesOf(int layer, int numExperts = NumExperts)
    {
        int vDim = NVHead * DState, kDim = NKHead * DState, qkv = 2 * kDim + vDim, qElems = NumHeads * HeadDim, kv = NumKvHeads * HeadDim;
        if (Kinds[layer] == HybridLayerKind.GatedDeltaNet)
        {
            yield return ("in_proj_qkv", Hidden, qkv);
            yield return ("in_proj_z", Hidden, vDim);
            yield return ("in_proj_a", Hidden, NVHead);
            yield return ("in_proj_b", Hidden, NVHead);
            yield return ("out_proj", vDim, Hidden);
        }
        else
        {
            yield return ("q_proj", Hidden, 2 * qElems);
            yield return ("k_proj", Hidden, kv);
            yield return ("v_proj", Hidden, kv);
            yield return ("o_proj", qElems, Hidden);
        }
        yield return (Qwen3MoeHybridLora.SharedGateProj, Hidden, SharedInter);
        yield return (Qwen3MoeHybridLora.SharedUpProj, Hidden, SharedInter);
        yield return (Qwen3MoeHybridLora.SharedDownProj, SharedInter, Hidden);
        for (int e = 0; e < numExperts; e++)
        {
            yield return ($"mlp.experts.{e}.gate_proj", Hidden, MoeInter);
            yield return ($"mlp.experts.{e}.up_proj", Hidden, MoeInter);
            yield return ($"mlp.experts.{e}.down_proj", MoeInter, Hidden);
        }
    }

    /// <summary>The routing sites of every layer (#2131): the router <c>mlp.gate</c> (hidden -> experts) and the shared-expert gate vector (hidden -> 1).</summary>
    public static IEnumerable<(int Layer, string Proj)> RoutingSites()
    {
        for (int l = 0; l < NumLayers; l++)
        {
            yield return (l, Qwen3MoeHybridLora.RouterSite);
            yield return (l, Qwen3MoeHybridLora.SharedGateVectorSite);
        }
    }

    /// <summary>The adaptable (input, output) dims of one site on one layer.</summary>
    public static (int In, int Out) DimsOf(int layer, string proj)
    {
        if (proj == Qwen3MoeHybridLora.RouterSite) return (Hidden, NumExperts);
        if (proj == Qwen3MoeHybridLora.SharedGateVectorSite) return (Hidden, 1);
        if (proj.StartsWith("mlp.experts.", StringComparison.Ordinal))   // any expert index (a many-expert fixture), by projection kind
            return proj.EndsWith("down_proj", StringComparison.Ordinal) ? (MoeInter, Hidden) : (Hidden, MoeInter);
        foreach (var s in SitesOf(layer)) if (s.Proj == proj) return (s.In, s.Out);
        throw new ArgumentException($"layer {layer} has no site '{proj}'");
    }

    // Amplitude matters for the GPU suites, not for the sites: a large adapter (0.3-0.5) moves the router inputs so far that a perturbation of 0.1-0.5% of the effect (F16 factor narrowing,
    // BF16 stage-1 tmp, summation order) sometimes crosses a top-k near tie, and one flipped expert shifts a logit by 0.06-0.3 (measured: CUDA BF16-tmp decode 0.062, Vulkan BF16-tmp decode 0.27 on
    // one draw of six, CPU F16 narrowing tail to 4% of the effect). At 0.1-0.15 the effect is still ~1 logit (500x the floor) and no draw in 36 / 12 flipped, so the defaults are small.
    /// <summary>
    /// An adapter over <paramref name="sites"/> with distinct random factors per (layer, site) (B = [rank, in], A = [out, rank]); the seed mixes the layer and name so that the same
    /// site on two layers gets different factors.
    /// </summary>
    public static LoraAdapter BuildAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, int rank, float alpha, int seed = 11, float amplitude = 0.15f, bool narrowToF16 = false,
                                           Func<int, string, (int Rank, float Scale)>? perSite = null)
    {
        // perSite (#2172): a site's OWN rank and scale (rank <= the adapter's rank, which is then the maximum). A site whose rank and scale equal the adapter's carries no override.
        var adapter = new LoraAdapter(name, rank, alpha, ["fixture"]);
        foreach (var (layer, proj) in sites)
        {
            var (inDim, outDim) = DimsOf(layer, proj);
            int siteRank = rank; float siteScale = float.NaN;
            if (perSite is not null)
            {
                var (r, sc) = perSite(layer, proj);
                if (r > rank) throw new ArgumentException($"site rank {r} exceeds the adapter rank {rank}");
                siteRank = r;
                if (r != rank || sc != alpha / rank) siteScale = sc;
            }
            var rng = new Random(StableSeed(seed, layer, proj));
            nint b = LoraAdapter.AllocAligned((long)siteRank * inDim), a = LoraAdapter.AllocAligned((long)outDim * siteRank);
            for (long i = 0; i < (long)siteRank * inDim; i++) ((float*)b)[i] = Narrow(((float)rng.NextDouble() * 2f - 1f) * amplitude, narrowToF16);
            for (long i = 0; i < (long)outDim * siteRank; i++) ((float*)a)[i] = Narrow(((float)rng.NextDouble() * 2f - 1f) * amplitude, narrowToF16);
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim, SiteRank: siteRank == rank ? 0 : siteRank, SiteScale: siteScale));
        }
        return adapter;
    }

    private static float Narrow(float v, bool f16) => f16 ? (float)(Half)v : v;

    /// <summary>
    /// A seed that is the same in every process: FNV-1a over the site name mixed with the seed and layer. <c>string.GetHashCode</c> (and so <c>HashCode.Combine</c> over a string) is
    /// randomised per process in .NET, which made the adapter, and so every parity margin measured against it, differ from run to run.
    /// </summary>
    public static int StableSeed(int seed, int layer, string proj)
    {
        uint h = 2166136261u;
        foreach (char c in proj) h = (h ^ c) * 16777619u;
        h = (h ^ (uint)seed) * 16777619u;
        h = (h ^ (uint)layer) * 16777619u;
        return (int)(h & 0x7FFFFFFF);
    }

    /// <summary>Every site on every layer, except the routed experts (which the existing expert suites cover) when <paramref name="withExperts"/> is false.</summary>
    public static IEnumerable<(int Layer, string Proj)> AllSites(bool withExperts, int numExperts = NumExperts)
    {
        for (int l = 0; l < NumLayers; l++)
            foreach (var s in SitesOf(l, numExperts))
                if (withExperts || !s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) yield return (l, s.Proj);
    }

    /// <summary>Merges <paramref name="adapter"/> into the F32 weights in place: <c>W[o, i] += (alpha / rank) sum_r A[o, r] B[r, i]</c>. The independent oracle: no hook code involved.</summary>
    public void Merge(ILoraAdapter adapter)
    {
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
        {
            float scale = adapter.ScaleFor(in w);   // this site's own scale and rank (#2172); a blend weight is inside ScaleFor
            int rank = adapter.RankFor(in w);
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;
            if (proj == Qwen3MoeHybridLora.RouterSite || proj == Qwen3MoeHybridLora.SharedGateVectorSite)
            {
                // The router and the shared gate vector are managed F32 arrays on the layer, not native weights.
                var moe = Layers[layer].Moe;
                var dst = proj == Qwen3MoeHybridLora.RouterSite
                    ? System.Runtime.InteropServices.MemoryMarshal.CreateSpan(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(moe.Gate), moe.Gate.Length)
                    : moe.SharedExpertGate!.AsSpan();
                for (int o = 0; o < w.OutputDim; o++)
                    for (int i = 0; i < w.InputDim; i++)
                    {
                        double d = 0;
                        for (int r = 0; r < rank; r++) d += (double)A[o * rank + r] * B[r * w.InputDim + i];
                        dst[o * w.InputDim + i] += (float)(scale * d);
                    }
                continue;
            }
            float* W = (float*)_weights[(layer, proj)];
            for (int o = 0; o < w.OutputDim; o++)
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0;
                    for (int r = 0; r < rank; r++) d += (double)A[o * rank + r] * B[r * w.InputDim + i];
                    W[(long)o * w.InputDim + i] += (float)(scale * d);
                }
        }
    }

    /// <summary>Clears the low 16 bits of every GDN alpha/beta gate so each value is exactly a BF16 widened by a shift (the precondition of the CUDA BF16 gate narrowing, #2089).</summary>
    public void MaskGatesToExactBf16()
    {
        foreach (var layer in Layers)
        {
            if (layer.Gdn is not { } g) continue;
            uint* a = (uint*)g.AlphaWeight, b = (uint*)g.BetaWeight;
            for (int i = 0; i < g.AlphaInputDim * g.AlphaOutputDim; i++) a[i] &= 0xFFFF0000u;
            for (int i = 0; i < g.BetaInputDim * g.BetaOutputDim; i++) b[i] &= 0xFFFF0000u;
        }
    }

    private int _numExperts = NumExperts;

    /// <summary>Builds the fixture; <paramref name="numExperts"/> raises the routed-expert count (a real model has 256: the descriptor-set budget of the per-expert LoRA path scales with it).</summary>
    public static Qwen3MoeHybridLoraFixture Build(int seed, int numExperts = NumExperts)
    {
        var f = new Qwen3MoeHybridLoraFixture { _numExperts = numExperts };
        f.BuildInternal(seed);
        return f;
    }

    private void BuildInternal(int seed)
    {
        var rng = new Random(seed);
        var layout = new HybridLayerLayout { LayerKind = Kinds, HeadCountKv = [0, 0, NumKvHeads, NumKvHeads], FeedForwardLength = [0, 0, 0, 0] };
        Config = new ModelConfig
        {
            Architecture = Architecture.Qwen3MoeHybrid,
            VocabSize = VocabSize,
            HiddenSize = Hidden,
            IntermediateSize = 0,
            NumLayers = NumLayers,
            NumAttentionHeads = NumHeads,
            NumKvHeads = NumKvHeads,
            HeadDim = HeadDim,
            MaxSequenceLength = MaxSeqLen,
            AttentionType = AttentionType.GQA,
            PositionEncodingType = PositionEncodingType.RoPE,
            RoPEConfig = new RoPEConfig(Theta: 10000.0f, DimensionCount: RopeDim, Type: RoPEType.NeoX),
            ActivationFunction = ActivationFunction.SiLU,
            NormType = NormType.RMSNorm,
            NormEpsilon = 1e-5f,
            TiedEmbeddings = false,
            HybridLayout = layout,
            GdnConfig = new GatedDeltaNetConfig(FullAttnInterval: 3, NVHead: NVHead, NKHead: NKHead, DState: DState, DInner: NVHead * DState, DConv: DConv),
            Moe = new MoeConfig
            {
                NumExperts = _numExperts, NumExpertsPerTok = TopK, MoeIntermediateSize = MoeInter, NormTopKProb = true,
                SharedExpertIntermediateSize = SharedInter, NumSharedExperts = 1, HasSharedExpertGate = true, DecoderSparseStep = 1,
            },
            ChatTemplate = null,
        };
        TokenEmbedPtr = Alloc(VocabSize * Hidden, rng, 0.2f);
        OutputNormWeight = Norm(Hidden, rng);
        OutputWeightPtr = Alloc(VocabSize * Hidden, rng, 0.2f);
        Layers = new Qwen3MoeLayerWeights[NumLayers];
        for (int l = 0; l < NumLayers; l++)
        {
            bool gdn = Kinds[l] == HybridLayerKind.GatedDeltaNet;
            Layers[l] = new Qwen3MoeLayerWeights
            {
                AttnNormWeight = Norm(Hidden, rng),
                PostAttnNormWeight = Norm(Hidden, rng),
                Gdn = gdn ? BuildGdn(l, rng) : null,
                FullAttn = gdn ? null : BuildAttn(l, rng),
                Moe = BuildMoe(l, rng),
            };
        }
    }

    private nint Weight(int layer, string proj, int count, Random rng, float amp)
    {
        nint p = Alloc(count, rng, amp);
        _weights[(layer, proj)] = p;
        return p;
    }

    private GdnTokenMixingWeights BuildGdn(int l, Random rng)
    {
        int convDim = (2 * NKHead + NVHead) * DState, vDim = NVHead * DState, qkv = 2 * NKHead * DState + vDim;
        return new GdnTokenMixingWeights
        {
            QkvWeight = Weight(l, "in_proj_qkv", Hidden * qkv, rng, 0.2f), QkvQuantType = QuantizationType.F32, QkvInputDim = Hidden, QkvOutputDim = qkv,
            GateWeight = Weight(l, "in_proj_z", Hidden * vDim, rng, 0.2f), GateQuantType = QuantizationType.F32, GateInputDim = Hidden, GateOutputDim = vDim,
            A = Negative(NVHead, rng),
            AlphaWeight = Weight(l, "in_proj_a", Hidden * NVHead, rng, 0.2f), AlphaQuantType = QuantizationType.F32, AlphaInputDim = Hidden, AlphaOutputDim = NVHead,
            BetaWeight = Weight(l, "in_proj_b", Hidden * NVHead, rng, 0.2f), BetaQuantType = QuantizationType.F32, BetaInputDim = Hidden, BetaOutputDim = NVHead,
            Conv1dWeight = Fill(DConv * convDim, rng, 0.1f), Conv1dBias = new float[convDim], DtBias = Fill(NVHead, rng, 0.1f), SsmNormWeight = Norm(DState, rng),
            OutWeight = Weight(l, "out_proj", vDim * Hidden, rng, 0.2f), OutQuantType = QuantizationType.F32, OutInputDim = vDim, OutOutputDim = Hidden,
        };
    }

    private Qwen3FullAttnWeights BuildAttn(int l, Random rng)
    {
        int qOut = 2 * NumHeads * HeadDim, kv = NumKvHeads * HeadDim, oIn = NumHeads * HeadDim;
        return new Qwen3FullAttnWeights
        {
            QWeight = Weight(l, "q_proj", Hidden * qOut, rng, 0.2f), QQuantType = QuantizationType.F32, QInputDim = Hidden, QOutputDim = qOut,
            KWeight = Weight(l, "k_proj", Hidden * kv, rng, 0.2f), KQuantType = QuantizationType.F32, KInputDim = Hidden, KOutputDim = kv,
            VWeight = Weight(l, "v_proj", Hidden * kv, rng, 0.2f), VQuantType = QuantizationType.F32, VInputDim = Hidden, VOutputDim = kv,
            OWeight = Weight(l, "o_proj", oIn * Hidden, rng, 0.2f), OQuantType = QuantizationType.F32, OInputDim = oIn, OOutputDim = Hidden,
            NumKvHeads = NumKvHeads, QNormWeight = Norm(HeadDim, rng), KNormWeight = Norm(HeadDim, rng),
        };
    }

    private MoeLayerWeights BuildMoe(int l, Random rng)
    {
        var w1 = new nint[_numExperts]; var w2 = new nint[_numExperts]; var w3 = new nint[_numExperts];
        for (int e = 0; e < _numExperts; e++)
        {
            w1[e] = Weight(l, $"mlp.experts.{e}.gate_proj", MoeInter * Hidden, rng, 0.2f);
            w3[e] = Weight(l, $"mlp.experts.{e}.up_proj", MoeInter * Hidden, rng, 0.2f);
            w2[e] = Weight(l, $"mlp.experts.{e}.down_proj", Hidden * MoeInter, rng, 0.2f);
        }
        return new MoeLayerWeights(
            gate: Fill(_numExperts * Hidden, rng, 0.3f), w1: w1, w2: w2, w3: w3, numExperts: _numExperts, numExpertsPerTok: TopK, hiddenSize: Hidden,
            intermediateSize: MoeInter, normTopKProb: true,
            sharedGateProj: [Weight(l, Qwen3MoeHybridLora.SharedGateProj, SharedInter * Hidden, rng, 0.2f)],
            sharedUpProj: [Weight(l, Qwen3MoeHybridLora.SharedUpProj, SharedInter * Hidden, rng, 0.2f)],
            sharedDownProj: [Weight(l, Qwen3MoeHybridLora.SharedDownProj, Hidden * SharedInter, rng, 0.2f)],
            sharedIntermediateSize: SharedInter, sharedExpertGate: Fill(Hidden, rng, 0.3f));
    }

    private nint Alloc(int count, Random rng, float amp)
    {
        nint p = (nint)NativeMemory.AlignedAlloc((nuint)((long)count * sizeof(float)), 64);
        _allocs.Add(p);
        for (int i = 0; i < count; i++) ((float*)p)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
        return p;
    }

    private static float[] Fill(int n, Random rng, float amp) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = ((float)rng.NextDouble() * 2f - 1f) * amp; return a; }
    private static float[] Norm(int n, Random rng) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = 1f + ((float)rng.NextDouble() * 2f - 1f) * 0.05f; return a; }
    private static float[] Negative(int n, Random rng) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = -((float)rng.NextDouble() * 0.5f + 0.1f); return a; }

    public void Dispose()
    {
        foreach (nint p in _allocs) NativeMemory.AlignedFree((void*)p);
        _allocs.Clear();
    }
}
