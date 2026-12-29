using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Synthetic F32 dense-MoE fixture (Qwen2/3-MoE tensor naming, the dense <c>TransformerModel</c> / <c>VulkanTransformerModel</c> / <c>CudaTransformerModel</c> MoE path) for the
/// router / shared-gate / routed-expert LoRA suites (#2143), shared by the CPU, Vulkan and CUDA tests. It is written as a safetensors file so every host loads the SAME bytes, and the
/// oracle is the adapter MERGED into the F32 tensors before writing a second file: <c>W' = W + (alpha / rank) A B</c>, which is mathematically the runtime delta <c>y += (alpha / rank) (x B^T) A^T</c>.
/// <para>
/// Shapes are pairwise distinct so no site is square and a swapped in/out dim is detectable: hidden 32, experts 6 (router is 32 -> 6), routed intermediate 24, shared intermediate 20,
/// 2 query heads x 16 = 32 against 16 K/V. Four layers so every site exists on several layers (a wrong-layer bug cannot hide as "skip"). Values are deterministic arithmetic
/// (a seeded <see cref="Random"/>, never <c>HashCode</c> or <c>string.GetHashCode</c>, which are randomised per process).
/// </para>
/// </summary>
internal sealed unsafe class DenseMoeLoraFixture
{
    public const int Vocab = 16, Hidden = 32, NumHeads = 2, NumKvHeads = 1, HeadDim = 16, NumLayers = 4, NumExperts = 6, TopK = 2, MoeInter = 24, SharedInter = 20, MaxSeqLen = 16;

    public const string RouterSite = "mlp.gate", SharedGateVectorSite = "mlp.shared_expert_gate";

    /// <summary>The fused HF DeepSeek sites (#2143): ONE factor pair per projection of width n * <see cref="SharedInter"/> (gate/up output rows, down input columns); expert k owns slice k.</summary>
    public const string FusedGate = "mlp.shared_experts.gate_proj", FusedUp = "mlp.shared_experts.up_proj", FusedDown = "mlp.shared_experts.down_proj";

    /// <summary>Number of shared experts (0 none, 1 the Qwen1.5 style gated expert, more = DeepSeek-style indexed shared experts, ungated).</summary>
    public int SharedExperts { get; private set; }

    private readonly Dictionary<string, (int[] Shape, float[] Data)> _tensors = [];
    private readonly List<string> _order = [];

    /// <summary>Model config matching the tensors.</summary>
    public ModelConfig Config { get; private set; } = null!;

    /// <summary>True when the model has the single sigmoid-gated shared expert.</summary>
    public bool Shared { get; private set; }

    /// <summary>True renormalises the selected top-k probabilities (Mixtral / Qwen3-MoE); false keeps the raw softmax (Qwen1.5-MoE / OLMoE).</summary>
    public bool NormTopK { get; private set; }

    /// <summary>Builds the fixture. <paramref name="shared"/> adds the shared expert and its gate vector; <paramref name="normTopK"/> picks the top-k renormalisation.</summary>
    /// <param name="routerScale">Multiplies the router weights' amplitude: larger logits spread the experts' router scores apart so top-k near-ties (which two hosts with a base drift of ~1e-3 resolve differently) become rare. Default 1.</param>
    /// <param name="sharedExperts">Number of shared experts (#2143): 1 = the gated Qwen1.5 style expert, more = DeepSeek-style indexed shared experts (ungated, fused adapter sites).</param>
    public static DenseMoeLoraFixture Build(int seed, bool shared = true, bool normTopK = true, float routerScale = 1f, int sharedExperts = 1)
    {
        if (sharedExperts < 1) throw new ArgumentOutOfRangeException(nameof(sharedExperts));
        var f = new DenseMoeLoraFixture { Shared = shared, NormTopK = normTopK, _routerScale = routerScale, SharedExperts = shared ? sharedExperts : 0 };
        f.BuildInternal(seed);
        return f;
    }

    private float _routerScale = 1f;

    private void BuildInternal(int seed)
    {
        var rng = new Random(seed);
        Config = new ModelConfig
        {
            Architecture = Architecture.QwenMoe,
            VocabSize = Vocab,
            HiddenSize = Hidden,
            IntermediateSize = MoeInter,
            NumLayers = NumLayers,
            NumAttentionHeads = NumHeads,
            NumKvHeads = NumKvHeads,
            HeadDim = HeadDim,
            MaxSequenceLength = MaxSeqLen,
            AttentionType = AttentionType.GQA,
            PositionEncodingType = PositionEncodingType.RoPE,
            RoPEConfig = new RoPEConfig(Theta: 10000.0f, DimensionCount: HeadDim, Type: RoPEType.Norm),
            ActivationFunction = ActivationFunction.SiLU,
            NormType = NormType.RMSNorm,
            NormEpsilon = 1e-5f,
            TiedEmbeddings = false,
            Moe = new MoeConfig
            {
                NumExperts = NumExperts, NumExpertsPerTok = TopK, MoeIntermediateSize = MoeInter, NormTopKProb = NormTopK, DecoderSparseStep = 1,
                SharedExpertIntermediateSize = Shared ? SharedInter : null, NumSharedExperts = SharedExperts, HasSharedExpertGate = Shared && SharedExperts == 1,
            },
            ChatTemplate = null,
        };
        Add("model.embed_tokens.weight", [Vocab, Hidden], rng, 0.3f);
        AddNorm("model.norm.weight", Hidden, rng);
        Add("lm_head.weight", [Vocab, Hidden], rng, 0.3f);
        for (int l = 0; l < NumLayers; l++)
        {
            string p = $"model.layers.{l}";
            AddNorm($"{p}.input_layernorm.weight", Hidden, rng);
            AddNorm($"{p}.post_attention_layernorm.weight", Hidden, rng);
            Add($"{p}.self_attn.q_proj.weight", [NumHeads * HeadDim, Hidden], rng, 0.2f);
            Add($"{p}.self_attn.k_proj.weight", [NumKvHeads * HeadDim, Hidden], rng, 0.2f);
            Add($"{p}.self_attn.v_proj.weight", [NumKvHeads * HeadDim, Hidden], rng, 0.2f);
            Add($"{p}.self_attn.o_proj.weight", [Hidden, NumHeads * HeadDim], rng, 0.2f);
            Add($"{p}.mlp.gate.weight", [NumExperts, Hidden], rng, 0.4f * _routerScale);
            for (int e = 0; e < NumExperts; e++)
            {
                Add($"{p}.mlp.experts.{e}.gate_proj.weight", [MoeInter, Hidden], rng, 0.2f);
                Add($"{p}.mlp.experts.{e}.up_proj.weight", [MoeInter, Hidden], rng, 0.2f);
                Add($"{p}.mlp.experts.{e}.down_proj.weight", [Hidden, MoeInter], rng, 0.2f);
            }
            if (Shared && SharedExperts > 1)
            {
                for (int k = 0; k < SharedExperts; k++)   // indexed-plural layout: one dense SwiGLU MLP per shared expert, summed ungated
                {
                    Add($"{p}.mlp.shared_experts.{k}.gate_proj.weight", [SharedInter, Hidden], rng, 0.2f);
                    Add($"{p}.mlp.shared_experts.{k}.up_proj.weight", [SharedInter, Hidden], rng, 0.2f);
                    Add($"{p}.mlp.shared_experts.{k}.down_proj.weight", [Hidden, SharedInter], rng, 0.2f);
                }
            }
            else if (Shared)
            {
                Add($"{p}.mlp.shared_expert.gate_proj.weight", [SharedInter, Hidden], rng, 0.2f);
                Add($"{p}.mlp.shared_expert.up_proj.weight", [SharedInter, Hidden], rng, 0.2f);
                Add($"{p}.mlp.shared_expert.down_proj.weight", [Hidden, SharedInter], rng, 0.2f);
                Add($"{p}.mlp.shared_expert_gate.weight", [Hidden], rng, 0.4f);
            }
        }
    }

    private void Add(string name, int[] shape, Random rng, float amp)
    {
        long n = 1; foreach (int d in shape) n *= d;
        var a = new float[n];
        for (long i = 0; i < n; i++) a[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
        _tensors[name] = (shape, a); _order.Add(name);
    }

    private void AddNorm(string name, int n, Random rng)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = 1f + ((float)rng.NextDouble() * 2f - 1f) * 0.05f;
        _tensors[name] = ([n], a); _order.Add(name);
    }

    /// <summary>Writes the (possibly merged) tensors as a safetensors file.</summary>
    public void WriteTo(string path)
    {
        var b = new SafetensorsFixtureBuilder();
        foreach (string n in _order) b.AddFloat32(n, _tensors[n].Shape, _tensors[n].Data);
        b.WriteTo(path);
    }

    /// <summary>The tensor an adapter site addresses (the router and the shared-gate vector are managed arrays here too).</summary>
    private float[] TensorOf(int layer, string proj)
    {
        if (proj is FusedGate or FusedUp or FusedDown)
            throw new InvalidOperationException("the fused shared-experts sites are merged per expert slice by Merge");
        string p = $"model.layers.{layer}";
        string name = proj switch
        {
            "q_proj" or "k_proj" or "v_proj" or "o_proj" => $"{p}.self_attn.{proj}.weight",
            RouterSite => $"{p}.mlp.gate.weight",
            SharedGateVectorSite => $"{p}.mlp.shared_expert_gate.weight",
            _ => $"{p}.{proj}.weight",   // mlp.shared_expert.X_proj, mlp.experts.{e}.X_proj
        };
        return _tensors[name].Data;
    }

    /// <summary>Base-projection (input, output) dims of every site of <paramref name="layer"/> the fixture supports.</summary>
    public static IEnumerable<(string Proj, int In, int Out)> SitesOf(bool shared = true)
    {
        yield return ("q_proj", Hidden, NumHeads * HeadDim);
        yield return ("k_proj", Hidden, NumKvHeads * HeadDim);
        yield return ("v_proj", Hidden, NumKvHeads * HeadDim);
        yield return ("o_proj", NumHeads * HeadDim, Hidden);
        yield return (RouterSite, Hidden, NumExperts);
        if (shared)
        {
            yield return (SharedGateVectorSite, Hidden, 1);
            yield return ("mlp.shared_expert.gate_proj", Hidden, SharedInter);
            yield return ("mlp.shared_expert.up_proj", Hidden, SharedInter);
            yield return ("mlp.shared_expert.down_proj", SharedInter, Hidden);
        }
        for (int e = 0; e < NumExperts; e++)
        {
            yield return ($"mlp.experts.{e}.gate_proj", Hidden, MoeInter);
            yield return ($"mlp.experts.{e}.up_proj", Hidden, MoeInter);
            yield return ($"mlp.experts.{e}.down_proj", MoeInter, Hidden);
        }
    }

    /// <summary>The (input, output) dims of one site. The fused <c>mlp.shared_experts.*</c> sites are n * <see cref="SharedInter"/> wide (<paramref name="sharedExperts"/> = n).</summary>
    public static (int In, int Out) DimsOf(string proj, int sharedExperts = 1)
    {
        int width = sharedExperts * SharedInter;
        switch (proj)
        {
            case FusedGate or FusedUp: return (Hidden, width);
            case FusedDown: return (width, Hidden);
        }
        foreach (var s in SitesOf()) if (s.Proj == proj) return (s.In, s.Out);
        throw new ArgumentException($"unknown site '{proj}'");
    }

    /// <summary>
    /// An adapter over <paramref name="sites"/> with distinct random factors per (layer, site) (B = [rank, in], A = [out, rank]); the seed mixes the layer and name (stable FNV-1a) so the same
    /// site on two layers gets different factors. <paramref name="narrowToF16"/> rounds every factor through F16 so a GPU suite that stores F16 factors compares against the same numbers.
    /// </summary>
    public static LoraAdapter BuildAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, int rank, float alpha, int seed = 11, float amplitude = 0.15f, bool narrowToF16 = false, int sharedExperts = 1,
                                           Func<int, string, (int Rank, float Scale)>? perSite = null)
    {
        var adapter = new LoraAdapter(name, rank, alpha, ["fixture"]);
        foreach (var (layer, proj) in sites)
        {
            var (inDim, outDim) = DimsOf(proj, sharedExperts);
            // perSite (#2172): this site's OWN rank (<= the adapter rank, which is then the maximum) and scale; a site equal to the adapter's carries no override.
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

    /// <summary>A seed that is the same in every process: FNV-1a over the site name mixed with the seed and layer (string hash codes are randomised per process).</summary>
    public static int StableSeed(int seed, int layer, string proj)
    {
        uint h = 2166136261u;
        foreach (char c in proj) h = (h ^ c) * 16777619u;
        h = (h ^ (uint)seed) * 16777619u;
        h = (h ^ (uint)layer) * 16777619u;
        return (int)(h & 0x7FFFFFFF);
    }

    /// <summary>Every site on every layer.</summary>
    public static IEnumerable<(int Layer, string Proj)> AllSites(bool shared = true, Func<string, bool>? filter = null)
    {
        for (int l = 0; l < NumLayers; l++)
            foreach (var s in SitesOf(shared))
                if (filter is null || filter(s.Proj)) yield return (l, s.Proj);
    }

    /// <summary>The router sites of every layer.</summary>
    public static IEnumerable<(int Layer, string Proj)> RouterSites() { for (int l = 0; l < NumLayers; l++) yield return (l, RouterSite); }

    /// <summary>
    /// Merges one fused shared-experts site into the per-expert tensors: with several shared experts, gate/up output rows [k*sI,(k+1)*sI) go to expert k's [sI, hidden] tensor and down input columns
    /// [k*sI,(k+1)*sI) to expert k's [hidden, sI] tensor; with one shared expert the fused site is that expert's own projection (the singular tensor).
    /// </summary>
    private void MergeFused(int layer, string proj, float* A, float* B, LoraLayerWeights w, int rank, float scale)
    {
        string p = $"model.layers.{layer}.mlp";
        string kind = proj == FusedGate ? "gate_proj" : proj == FusedUp ? "up_proj" : "down_proj";
        for (int o = 0; o < w.OutputDim; o++)
            for (int i = 0; i < w.InputDim; i++)
            {
                double d = 0;
                for (int r = 0; r < rank; r++) d += (double)A[o * rank + r] * B[r * w.InputDim + i];
                float delta = (float)(scale * d);
                if (SharedExperts == 1) { _tensors[$"{p}.shared_expert.{kind}.weight"].Data[(long)o * w.InputDim + i] += delta; continue; }
                int k, row, col, width;
                if (kind == "down_proj") { k = i / SharedInter; row = o; col = i % SharedInter; width = SharedInter; }
                else { k = o / SharedInter; row = o % SharedInter; col = i; width = Hidden; }
                _tensors[$"{p}.shared_experts.{k}.{kind}.weight"].Data[(long)row * width + col] += delta;
            }
    }

    /// <summary>Merges <paramref name="adapter"/> into the F32 tensors in place: <c>W[o, i] += (alpha / rank) sum_r A[o, r] B[r, i]</c>. The independent oracle: no hook code involved.</summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="renameSite">Optional: merge each entry into the tensor of the site <c>renameSite(proj)</c> instead (builds the "adapter applied to the wrong expert" model a mutant test must differ from).</param>
    public void Merge(ILoraAdapter adapter, Func<string, string>? renameSite = null)
    {
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
        {
            float scale = adapter.ScaleFor(in w);   // this site's own scale and rank (#2172); a blend weight is inside ScaleFor
            int rank = adapter.RankFor(in w);
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;
            if (proj is FusedGate or FusedUp or FusedDown)
            {
                MergeFused(layer, proj, A, B, w, rank, scale);
                continue;
            }
            float[] dst = TensorOf(layer, renameSite is null ? proj : renameSite(proj));
            for (int o = 0; o < w.OutputDim; o++)
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0;
                    for (int r = 0; r < rank; r++) d += (double)A[o * rank + r] * B[r * w.InputDim + i];
                    dst[(long)o * w.InputDim + i] += (float)(scale * d);
                }
        }
    }
}
