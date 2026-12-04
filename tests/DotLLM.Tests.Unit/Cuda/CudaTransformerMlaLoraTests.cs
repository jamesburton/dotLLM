using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Synthetic DeepSeek-V2-style MLA checkpoint and runtime LoRA adapters for the CUDA MLA LoRA suites (#2143). Deliberately non-square: hidden 24, 3 heads, qk_nope 6, qk_rope 4,
/// v_head 6, kv_lora 12, q_lora 10 (factorised) or monolithic Q, dense FFN 28, vocab 12; so q is 24 -> 30, kv_a 24 -> 16, kv_b 12 -> 36, o 18 -> 24 and no two sites share an
/// (in, out) pair. Weights are large enough that the logits are O(1) and an adapter's effect stands well clear of F16 noise. Every seed is a stable arithmetic one.
/// </summary>
internal static unsafe class MlaLoraFixture
{
    public const int Hidden = 24, NumLayers = 2, NumHeads = 3, Vocab = 12, QkNope = 6, QkRope = 4, VHead = 6, KvLora = 12, QLora = 10, Inter = 28;
    public const int QTotal = NumHeads * (QkNope + QkRope), KvA = KvLora + QkRope, KvB = NumHeads * (QkNope + VHead), OIn = NumHeads * VHead;
    public static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    // Base-weight choices that make EVERY site matter (#2143 review: the first fixture's factorised layer 1 moved the logits by 6% of scale at its weakest site). Found by a sweep
    // over the seed and the q_b weight amplitude: with these, each single-site adapter moves the CPU logits by at least 15% of the logit scale (asserted in
    // CudaMlaLoraCpuOracleTests), where the GPU hook-vs-merged bound is 0.6%. The factorised Q path needs a sharper q_b (3.2) for the layer-1 scores to depend on Q at all.
    public const float QbWeightAmp = 3.2f;
    // The Q-latent RMSNorm must NOT be close to identity (gains 0.3 .. 2.5 here), or a delta fed the un-normed latent is indistinguishable from the right one.
    public const float QaNormCenter = 1.4f, QaNormJitter = 1.1f;
    public static int BaseSeed(bool factorised) => factorised ? 9 : 8;
    public const float WeightGrid = 128f;   // matrices are multiples of 2^-7
    // Adapter factors are multiples of 2^-3 by default. With alpha = 2 * rank (every adapter of the suites) dW = 2 sum_r A B is then a multiple of 2^-5, W + dW a multiple of 2^-7,
    // and it is exact in F16 as long as |W + dW| < 16, which the CPU class asserts for every adapter the GPU parity checks use (the merged checkpoint rounded to F16 gives the same
    // logits bit for bit). So the CUDA hook and the CUDA merged model always hold the same weights. 0 = off the grid (the control).
    public const float FactorGrid = 1f / 8f;
    public const int DecodeTok = 5, DecodePos = 5;

    /// <summary>Every adaptable site of one layer of the variant (factorised or monolithic Q), the dense FFN included.</summary>
    public static string[] AttentionSites(bool factorised)
        => factorised ? ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"] : ["q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"];

    public static readonly string[] FfnSites = ["gate_proj", "up_proj", "down_proj"];

    /// <summary>(in, out) of a site, which is also the shape of its adapter factors.</summary>
    public static (int In, int Out) Dims(string proj) => proj switch
    {
        "q_a_proj" => (Hidden, QLora),
        "q_b_proj" => (QLora, QTotal),
        "q_proj" => (Hidden, QTotal),
        "kv_a_proj_with_mqa" => (Hidden, KvA),
        "kv_b_proj" => (KvLora, KvB),
        "o_proj" => (OIn, Hidden),
        "gate_proj" or "up_proj" => (Hidden, Inter),
        "down_proj" => (Inter, Hidden),
        _ => throw new ArgumentException(proj),
    };

    private static string WeightName(int layer, string proj)
        => Array.IndexOf(FfnSites, proj) >= 0 ? $"model.layers.{layer}.mlp.{proj}.weight" : $"model.layers.{layer}.self_attn.{proj}.weight";

    public static ModelConfig Config(bool factorised) => new()
    {
        Architecture = Architecture.DeepSeekV2,
        VocabSize = Vocab,
        HiddenSize = Hidden,
        IntermediateSize = Inter,
        NumLayers = NumLayers,
        NumAttentionHeads = NumHeads,
        NumKvHeads = NumHeads,
        HeadDim = QkNope + QkRope,
        MaxSequenceLength = 16,
        AttentionType = AttentionType.MLA,
        PositionEncodingType = PositionEncodingType.RoPE,
        RoPEConfig = new RoPEConfig(Theta: 10000.0f, DimensionCount: QkNope + QkRope, Type: RoPEType.Norm),
        ActivationFunction = ActivationFunction.SiLU,
        NormType = NormType.RMSNorm,
        NormEpsilon = 1e-6f,
        TiedEmbeddings = false,
        MlaConfig = new MlaConfig { KvLoraRank = KvLora, QLoraRank = factorised ? QLora : 0, QkNopeHeadDim = QkNope, QkRopeHeadDim = QkRope, VHeadDim = VHead, RopeTheta = 10000.0f },
        Moe = null,
        ChatTemplate = null,
    };

    /// <summary>All the checkpoint tensors, in write order, as (name, shape, values).</summary>
    public static List<(string Name, int[] Shape, float[] Values)> Weights(bool factorised)
    {
        int seed = BaseSeed(factorised);
        var w = new List<(string, int[], float[])>();
        void Add(string name, int[] shape, float amp, int s, float center = 0f, float jitter = 0f)
        {
            long n = 1; foreach (int d in shape) n *= d;
            var v = new float[n];
            for (long i = 0; i < n; i++)
            {
                float cos = MathF.Cos(0.61803398875f * (i + 1) + s * 0.37f);
                v[i] = jitter > 0f ? center + jitter * cos : amp * cos;
                // Matrices sit on a 2^-7 grid: exact in F16 (|w| < 16), so the CUDA model's F16 weights ARE the checkpoint, and W + dW of a grid adapter (AllSitesAdapter) is exact too.
                if (shape.Length == 2) v[i] = MathF.Round(v[i] * WeightGrid) / WeightGrid;
            }
            w.Add((name, shape, v));
        }
        Add("model.embed_tokens.weight", [Vocab, Hidden], 1.0f, seed);
        Add("model.norm.weight", [Hidden], 0f, seed + 1, 1f, 0.05f);
        Add("lm_head.weight", [Vocab, Hidden], 0.6f, seed + 2);
        for (int l = 0; l < NumLayers; l++)
        {
            int s = seed + 10 * (l + 1);
            string p = $"model.layers.{l}";
            Add($"{p}.input_layernorm.weight", [Hidden], 0f, s, 1f, 0.05f);
            Add($"{p}.post_attention_layernorm.weight", [Hidden], 0f, s + 1, 1f, 0.05f);
            if (factorised)
            {
                Add($"{p}.self_attn.q_a_proj.weight", [QLora, Hidden], 0.8f, s + 2);
                Add($"{p}.self_attn.q_a_layernorm.weight", [QLora], 0f, s + 3, QaNormCenter, QaNormJitter);
                Add($"{p}.self_attn.q_b_proj.weight", [QTotal, QLora], QbWeightAmp, s + 4);
            }
            else Add($"{p}.self_attn.q_proj.weight", [QTotal, Hidden], 0.8f, s + 2);
            Add($"{p}.self_attn.kv_a_proj_with_mqa.weight", [KvA, Hidden], 0.8f, s + 5);
            Add($"{p}.self_attn.kv_a_layernorm.weight", [KvLora], 0f, s + 6, 1f, 0.05f);
            Add($"{p}.self_attn.kv_b_proj.weight", [KvB, KvLora], 0.8f, s + 7);
            Add($"{p}.self_attn.o_proj.weight", [Hidden, OIn], 0.8f, s + 8);
            Add($"{p}.mlp.gate_proj.weight", [Inter, Hidden], 0.3f, s + 9);
            Add($"{p}.mlp.up_proj.weight", [Inter, Hidden], 0.3f, s + 10);
            Add($"{p}.mlp.down_proj.weight", [Hidden, Inter], 0.3f, s + 11);
        }
        return w;
    }

    /// <summary>Writes the checkpoint; with <paramref name="merge"/> the adapter is folded into the F32 weights first (<c>W[o,i] += (alpha/rank) sum_r A[o,r] B[r,i]</c>): the independent oracle.</summary>
    public static void Write(string path, bool factorised, ILoraAdapter? merge = null, bool roundToF16 = false)
    {
        var weights = Weights(factorised);
        if (merge is not null)
        {
            float scale = merge.Alpha / merge.Rank; int rank = merge.Rank;
            foreach (var (layer, proj, _, lw) in merge.EnumerateWeights()!)
            {
                int idx = weights.FindIndex(t => t.Name == WeightName(layer, proj));
                Assert.True(idx >= 0, $"no checkpoint tensor for layer {layer} '{proj}'");
                float[] W = weights[idx].Values; float* A = (float*)lw.AHandle, B = (float*)lw.BHandle;
                for (int o = 0; o < lw.OutputDim; o++)
                    for (int i = 0; i < lw.InputDim; i++)
                    {
                        float acc = 0f;
                        for (int r = 0; r < rank; r++) acc += A[o * rank + r] * B[r * lw.InputDim + i];
                        W[(long)o * lw.InputDim + i] += scale * acc;
                    }
            }
        }
        // roundToF16: the matrices as the CUDA model holds them (F16, rounded AFTER the merge), so a CPU run sees the same weight rounding the two CUDA models differ by.
        if (roundToF16)
            foreach (var (_, shape, values) in weights)
                if (shape.Length == 2) for (int i = 0; i < values.Length; i++) values[i] = (float)(Half)values[i];
        var b = new SafetensorsFixtureBuilder();
        foreach (var (name, shape, values) in weights) b.AddFloat32(name, shape, values);
        b.WriteTo(path);
    }

    /// <summary>An adapter over <paramref name="sites"/> with deterministic factors (FNV seed per site and layer), rounded to F16 when <paramref name="narrowToF16"/> so the device holds exactly the oracle's values.</summary>
    public static LoraAdapter BuildAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, int rank, float alpha, int seed = 11, float? amplitude = null, bool narrowToF16 = true, bool swapLayers = false, float grid = FactorGrid)
    {
        var adapter = new LoraAdapter(name, rank, alpha, ["fixture"]);
        foreach (var (layer, proj) in sites)
        {
            var (inDim, outDim) = Dims(proj);
            float amp = amplitude ?? DefaultAmplitude(proj);
            var rng = new Random(Qwen3MoeHybridLoraFixture.StableSeed(seed, swapLayers ? layer ^ 1 : layer, proj));   // swapLayers: each layer carries the OTHER layer's factors (the WrongLayer mutant, as an adapter)
            nint b = LoraAdapter.AllocAligned((long)rank * inDim), a = LoraAdapter.AllocAligned((long)outDim * rank);
            float Value() { float v = ((float)rng.NextDouble() * 2f - 1f) * amp; return Narrow(grid > 0f ? MathF.Round(v / grid) * grid : v, narrowToF16); }
            for (long i = 0; i < (long)rank * inDim; i++) ((float*)b)[i] = Value();
            for (long i = 0; i < (long)outDim * rank; i++) ((float*)a)[i] = Value();
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
        }
        return adapter;
    }

    /// <summary>
    /// The all-sites adapter (attention and dense FFN, every layer) whose merge is EXACT in F16: factors on a 2^-4 grid (amplitude 0.2) and alpha = 2 * rank, so
    /// <c>dW = 2 sum_r A B</c> is a multiple of 2^-7 like the base matrices, and <c>|W + dW| &lt; 16</c> keeps it within F16's 11 significant bits. Why it matters: a merged checkpoint
    /// whose <c>W + dW</c> is NOT F16-exact is rounded differently from <c>W</c> in every element of every adapted matrix. On the fixture of 37e2d354 that alone put the CPU hook 2.8e-2
    /// from the CPU merged model (both on F16-rounded weights, F32 activations); the RTX 3060 measured 3.0e-2 for hook vs merged and the test failed. That is the oracle's noise, not the hook's. With an exact
    /// merge the CUDA hook and the CUDA merged model hold the same weights, and what is left between them is activation rounding and the stage-1 tmp.
    /// </summary>
    public static LoraAdapter AllSitesAdapter(bool factorised, int rank)
        => BuildAdapter("all", AllSites(factorised, withFfn: true), rank: rank, alpha: 2f * rank, amplitude: 0.2f, grid: 1f / 16f);

    /// <summary>The single-site adapter of the per-site cases.</summary>
    public static LoraAdapter SingleSiteAdapter(int layer, string site) => BuildAdapter($"one-{layer}-{site}", [(layer, site)], rank: 3, alpha: 6f);

    /// <summary>CPU model with the kernel's test seams: BF16 stage-1 tmp for every MLA LoRA delta, and / or the two F16 stores of the CUDA hook at each adapted site.</summary>
    public static float[] CpuSeams(string path, bool factorised, ILoraAdapter adapter, bool decode, bool bf16Tmp, bool f16SiteStores)
    {
        try
        {
            DotLLM.Cpu.Kernels.MlaAttention.t_diagLoraTmpBf16 = bf16Tmp; DotLLM.Cpu.Kernels.MlaAttention.t_diagLoraF16Store = f16SiteStores;
            return Cpu(path, factorised, adapter, decode);
        }
        finally { DotLLM.Cpu.Kernels.MlaAttention.t_diagLoraTmpBf16 = false; DotLLM.Cpu.Kernels.MlaAttention.t_diagLoraF16Store = false; }
    }

    /// <summary>
    /// CPU prediction of what the BF16 stage-1 tmp costs against the F32 tmp, as max |dlogit|, two ways: with exact (F32) activations, and with the hook's F16 stores at the adapted
    /// sites emulated. The second matters: a tmp change of a few 1e-3 is re-rounded at every F16 store after it, which on this fixture can triple it (monolithic all sites, rank 2:
    /// 4.4e-3 exact, 1.4e-2 with the stores; the RTX 3060 measured 2.3e-2, its activations being F16 everywhere and not only at the sites). The prediction used is the larger.
    /// </summary>
    public static (float Exact, float WithF16Stores, float Predicted) CpuTmpPrediction(string path, bool factorised, ILoraAdapter adapter, bool decode = true)
    {
        float exact = MaxDiff(Cpu(path, factorised, adapter, decode), CpuSeams(path, factorised, adapter, decode, bf16Tmp: true, f16SiteStores: false));
        float stores = MaxDiff(CpuSeams(path, factorised, adapter, decode, bf16Tmp: false, f16SiteStores: true), CpuSeams(path, factorised, adapter, decode, bf16Tmp: true, f16SiteStores: true));
        return (exact, stores, MathF.Max(exact, stores));
    }

    /// <summary>True when merging <paramref name="adapter"/> is exact in F16: the merged checkpoint with its matrices rounded to F16 gives the CPU the same logits bit for bit.</summary>
    public static bool MergeIsExactInF16(string scratch, bool factorised, ILoraAdapter adapter)
    {
        string m32 = Path.Combine(scratch, $"x32-{Guid.NewGuid():N}.safetensors"), m16 = Path.Combine(scratch, $"x16-{Guid.NewGuid():N}.safetensors");
        Write(m32, factorised, merge: adapter);
        Write(m16, factorised, merge: adapter, roundToF16: true);
        bool same = Cpu(m32, factorised, null, true).AsSpan().SequenceEqual(Cpu(m16, factorised, null, true));
        File.Delete(m32); File.Delete(m16);
        return same;
    }

    /// <summary>Per-site factor amplitude, chosen so each site's effect on the logits stands clear of F16 noise: the Q sites act only through the attention scores (and q_a through an RMSNorm), so they need a much larger delta than the sites on the value path.</summary>
    public static float DefaultAmplitude(string proj) => proj switch
    {
        "q_a_proj" => 1.5f,   // its delta passes through the Q-latent RMSNorm, which removes its magnitude: only the direction change survives (3.0 would push |W + dW| past 16, off the F16-exact grid)
        "q_b_proj" or "q_proj" => 1.5f,
        "kv_b_proj" => 1.0f,
        "kv_a_proj_with_mqa" => 0.8f,
        "o_proj" => 1.5f,
        _ => 1.0f,
    };

    private static float Narrow(float v, bool f16) => f16 ? (float)(Half)v : v;

    // Bounds of the GPU suite, here so the CPU class can prove the fixture clears them. Both CUDA runs are F16, so hook-vs-merged differs only by where the F16 rounding falls and by the
    // accumulation order: MergedRel of the logit scale plus 1% of the effect. A mutant must miss the oracle by MutantFrac of the effect of the adapter it is run with.
    // Hook vs merged with the F32 tmp and an exact merge: the two CUDA models hold the same weights and differ only by where the F16 activation stores fall. MergedRel of the logit
    // scale plus MergedEffectFrac of the effect. The BF16 tmp is checked separately, against CpuTmpPrediction.
    public const float MergedRel = 0.006f, MergedEffectFrac = 0.01f, CpuEffectFrac = 0.05f, MutantFrac = 0.2f;

    /// <summary>The sites the adapter of a mutant run covers: only the sites the mutant gets wrong, so "a fraction of the effect" is a fraction of what the mutant can change.</summary>
    public static IEnumerable<(int Layer, string Proj)> MutantSites(CudaMlaLoraHook.Mutant mutant, bool factorised)
    {
        string[] sites = mutant switch
        {
            CudaMlaLoraHook.Mutant.SkipKvB => ["kv_b_proj"],
            CudaMlaLoraHook.Mutant.DropQaQb => ["q_a_proj", "q_b_proj"],
            CudaMlaLoraHook.Mutant.QbUnnormedInput => ["q_b_proj"],
            CudaMlaLoraHook.Mutant.KpeDropped or CudaMlaLoraHook.Mutant.KvAAfterNorm => ["kv_a_proj_with_mqa"],
            _ => AttentionSites(factorised),
        };
        for (int l = 0; l < NumLayers; l++) foreach (string s in sites) yield return (l, s);
    }

    /// <summary>Every (mutant, Q variant) the suites run; the factorised-Q mutants only exist on the factorised variant.</summary>
    public static IEnumerable<object[]> MutantCases()
    {
        foreach (CudaMlaLoraHook.Mutant m in Enum.GetValues<CudaMlaLoraHook.Mutant>())
        {
            if (m == CudaMlaLoraHook.Mutant.None) continue;
            yield return [m, true];
            if (m is not (CudaMlaLoraHook.Mutant.DropQaQb or CudaMlaLoraHook.Mutant.QbUnnormedInput)) yield return [m, false];
        }
    }

    /// <summary>The adapter a mutant run uses.</summary>
    /// <remarks>
    /// The wrong-input mutant gets a SMALL q_b delta (amplitude 0.45, not 1.5): a large Q delta saturates the attention pattern, and a saturated pattern does not change when the delta is
    /// rescaled or skewed, which is what feeding it the un-normed latent does. With the first fixture that mistake moved the logits by 0.3% of scale and the mutant survived on the RTX 3060
    /// (CPU probe: 1% of the effect at amplitude 1.5, 97% at 0.45).
    /// </remarks>
    public static LoraAdapter MutantAdapter(CudaMlaLoraHook.Mutant mutant, bool factorised)
        => BuildAdapter("mut", MutantSites(mutant, factorised), rank: 3, alpha: 6f, amplitude: mutant == CudaMlaLoraHook.Mutant.QbUnnormedInput ? 0.45f : null, seed: MutantSeed(mutant));

    /// <summary>Factor seed of a mutant's adapter. The kv_a mutants use 13: with the default 11 the K_pe columns carried only 21% of the factorised adapter's effect (63% and 71% with 13).</summary>
    public static int MutantSeed(CudaMlaLoraHook.Mutant mutant) => mutant is CudaMlaLoraHook.Mutant.KpeDropped or CudaMlaLoraHook.Mutant.KvAAfterNorm ? 13 : 11;

    /// <summary>
    /// The adapter whose CORRECT application equals what <paramref name="mutant"/> computes from <see cref="MutantAdapter"/> (null: no adapter at all), when the mistake can be written as
    /// one: a skipped site is an adapter without it, the wrong layer is the layers' factors swapped, a dropped scale is alpha = rank, a K_pe drop is the K_pe rows of A zeroed. A wrong input
    /// (<see cref="CudaMlaLoraHook.Mutant.QbUnnormedInput"/>) and a wrong place (<see cref="CudaMlaLoraHook.Mutant.KvAAfterNorm"/>) are not linear in the right input, so they are not
    /// expressible and are judged on the GPU only.
    /// </summary>
    public static bool TryMutantEquivalent(CudaMlaLoraHook.Mutant mutant, bool factorised, out LoraAdapter? equivalent)
    {
        equivalent = null;
        var sites = MutantSites(mutant, factorised);
        switch (mutant)
        {
            case CudaMlaLoraHook.Mutant.SkipAll or CudaMlaLoraHook.Mutant.SkipKvB or CudaMlaLoraHook.Mutant.DropQaQb:
                return true;   // every site of the mutant's adapter is skipped: the base model
            case CudaMlaLoraHook.Mutant.WrongLayer:
                equivalent = BuildAdapter("mut-eq", sites, rank: 3, alpha: 6f, swapLayers: true); return true;
            case CudaMlaLoraHook.Mutant.DropScale:
                equivalent = BuildAdapter("mut-eq", sites, rank: 3, alpha: 3f); return true;
            case CudaMlaLoraHook.Mutant.KpeDropped:
                equivalent = BuildAdapter("mut-eq", sites, rank: 3, alpha: 6f, seed: MutantSeed(mutant));
                foreach (var (layer, proj) in sites)
                {
                    var w = equivalent.GetLayerWeights(layer, proj)!.Value;
                    new Span<float>((float*)w.AHandle + KvLora * 3, (KvA - KvLora) * 3).Clear();   // A is [out, rank]: rows KvLora.. are the K_pe outputs
                }
                return true;
            default:
                return false;
        }
    }

    /// <summary>Every attention site of the variant on every layer, plus the dense FFN projections when asked.</summary>
    public static IEnumerable<(int Layer, string Proj)> AllSites(bool factorised, bool withFfn)
    {
        for (int l = 0; l < NumLayers; l++)
        {
            foreach (string s in AttentionSites(factorised)) yield return (l, s);
            if (withFfn) foreach (string s in FfnSites) yield return (l, s);
        }
    }

    public static float[] Row(ITensor t, int row)
    {
        int cols = t.Shape.Rank == 1 ? t.Shape[0] : t.Shape[1];
        return new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)row * cols * sizeof(float))), cols).ToArray();
    }

    /// <summary>CPU model on the checkpoint at <paramref name="path"/>: the last prefill row, then (when asked) the decode row at position 5.</summary>
    public static float[] Cpu(string path, bool factorised, ILoraAdapter? adapter, bool decode)
    {
        using var sf = SafetensorsFile.Open(path);
        using var m = TransformerModel.LoadFromSafetensors(sf, Config(factorised));
        using ITensor p = m.Forward(Tok, Pos, -1, null, adapter);
        float[] r = Row(p, Tok.Length - 1);
        if (!decode) return r;
        using ITensor d = m.Forward([DecodeTok], [DecodePos], -1, null, adapter);
        return r.Concat(Row(d, 0)).ToArray();
    }

    public static float MaxDiff(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }
    public static float MaxAbs(float[] a) { float m = 0; foreach (float v in a) m = MathF.Max(m, MathF.Abs(v)); return m; }
}

/// <summary>
/// CPU-only checks that DO run on the dev host: the synthetic fixture, the adapter builder and the merge oracle are sound (the CPU model with the adapter equals the CPU model on the merged
/// weights, per site, and every site moves the logits well clear of F16 noise), the CUDA admission rules, and the site names the CUDA hook applies. They make the GPU suite below meaningful
/// before it ever runs: a GPU parity check against an oracle that does not move, or a merge that does not equal the CPU hook, would be vacuous.
/// </summary>
public sealed class CudaMlaLoraCpuOracleTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-mla-lora-cpu-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;
    public CudaMlaLoraCpuOracleTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }
    public void Dispose() { try { Directory.Delete(_scratch, true); } catch { /* best effort */ } }

    public static IEnumerable<object[]> SiteCases()
    {
        foreach (bool f in new[] { true, false })
            for (int l = 0; l < MlaLoraFixture.NumLayers; l++)
                foreach (string s in MlaLoraFixture.AttentionSites(f).Concat(MlaLoraFixture.FfnSites))
                    yield return [f, l, s];
    }

    /// <summary>The CPU hook equals folding the adapter into the weights, for every site on every layer (the oracle the CUDA suite uses), and the site really moves the logits.</summary>
    [Theory]
    [MemberData(nameof(SiteCases))]
    public void CpuHook_EqualsMergedWeights_AndMovesTheLogits(bool factorised, int layer, string site)
    {
        string basePath = Path.Combine(_scratch, $"b{factorised}.safetensors"), mergedPath = Path.Combine(_scratch, $"m{factorised}-{layer}-{site}.safetensors");
        if (!File.Exists(basePath)) MlaLoraFixture.Write(basePath, factorised);
        using var adapter = MlaLoraFixture.SingleSiteAdapter(layer, site);
        Assert.True(MlaLoraFixture.MergeIsExactInF16(_scratch, factorised, adapter), "this adapter's merge is not exact in F16: the GPU hook-vs-merged check would measure the oracle's weight rounding");
        MlaLoraFixture.Write(mergedPath, factorised, merge: adapter);
        float[] b = MlaLoraFixture.Cpu(basePath, factorised, null, true), h = MlaLoraFixture.Cpu(basePath, factorised, adapter, true), m = MlaLoraFixture.Cpu(mergedPath, factorised, null, false);
        float[] m2 = MlaLoraFixture.Cpu(mergedPath, factorised, null, true);
        float effect = MlaLoraFixture.MaxDiff(b, h), scale = MlaLoraFixture.MaxAbs(b);
        _out.WriteLine($"{(factorised ? "factorised" : "monolithic")} layer {layer} '{site}': logit scale {scale:F3}, effect {effect:F4}, hook-vs-merged {MlaLoraFixture.MaxDiff(h, m2):E2}");
        // 15% of the logit scale: 25 times the GPU suite's hook-vs-merged bound (MergedRel = 0.6% of scale), so a site that is dropped or misplaced cannot hide inside it.
        Assert.True(effect > MinSiteEffect * scale, $"the adapter barely moves the CPU logits ({effect:E3} against scale {scale:F3}, need {MinSiteEffect:P0}); a parity check against it would be thin");
        Assert.True(MlaLoraFixture.MaxDiff(h, m2) < 2e-4f * scale + 1e-5f, $"the CPU hook differs from the merged-weights oracle by {MlaLoraFixture.MaxDiff(h, m2):E3}");
        Assert.Equal(m.Length, h.Length / 2);
    }

    private const float MinSiteEffect = 0.15f;

    public static IEnumerable<object[]> MutantCases() => MlaLoraFixture.MutantCases();

    /// <summary>
    /// The fixture is strong enough for the GPU mutants: for each mutant that can be written as an adapter, the CPU model with that adapter misses the CPU model with the real one by at least
    /// TWICE the fraction of the effect the GPU test demands and FIVE times its hook-vs-merged bound. The adapter of every mutant (expressible or not) moves the logits by 15% of scale.
    /// </summary>
    [Theory]
    [MemberData(nameof(MutantCases))]
    public void MutantEquivalentAdapter_MissesTheRealOne_WellAboveTheGpuBounds(CudaMlaLoraHook.Mutant mutant, bool factorised)
    {
        string basePath = Path.Combine(_scratch, $"mb{factorised}.safetensors");
        if (!File.Exists(basePath)) MlaLoraFixture.Write(basePath, factorised);
        using var adapter = MlaLoraFixture.MutantAdapter(mutant, factorised);
        Assert.True(MlaLoraFixture.MergeIsExactInF16(_scratch, factorised, adapter), "this mutant's adapter does not merge exactly in F16: the GPU control arm would measure the oracle's weight rounding");
        var tmp = MlaLoraFixture.CpuTmpPrediction(basePath, factorised, adapter);
        _out.WriteLine($"{mutant} ({(factorised ? "factorised" : "monolithic")}): BF16-vs-F32 tmp on this adapter, CPU: {tmp.Exact:E2} exact activations, {tmp.WithF16Stores:E2} with F16 site stores (the GPU mutant arms run the F32 tmp)");
        float[] b = MlaLoraFixture.Cpu(basePath, factorised, null, true), real = MlaLoraFixture.Cpu(basePath, factorised, adapter, true);
        float scale = MlaLoraFixture.MaxAbs(b), effect = MlaLoraFixture.MaxDiff(b, real);
        Assert.True(effect > MinSiteEffect * scale, $"{mutant}: its adapter moves the logits by only {effect:E3} (scale {scale:F3})");
        float[] bad;
        if (mutant == CudaMlaLoraHook.Mutant.QbUnnormedInput)
        {
            // Not an adapter, but the CPU kernel has the same mistake as a thread-static test seam: the q_b delta reads the un-normed Q latent. (The first fixture's q_a norm was
            // close to identity, so this mistake moved the logits by 0.3% of scale and the GPU mutant survived on the RTX 3060; the bound below is what would have caught that here.)
            try { DotLLM.Cpu.Kernels.MlaAttention.t_diagQbDeltaFromUnnormedLatent = true; bad = MlaLoraFixture.Cpu(basePath, factorised, adapter, true); }
            finally { DotLLM.Cpu.Kernels.MlaAttention.t_diagQbDeltaFromUnnormedLatent = false; }
        }
        else if (!MlaLoraFixture.TryMutantEquivalent(mutant, factorised, out LoraAdapter? eq))
        {
            _out.WriteLine($"{mutant} ({(factorised ? "factorised" : "monolithic")}): effect {effect:F4} of scale {scale:F3}; not expressible as an adapter, judged on the GPU only");
            return;
        }
        else
        {
            bad = eq is null ? b : MlaLoraFixture.Cpu(basePath, factorised, eq, true);
            eq?.Dispose();
        }
        float miss = MlaLoraFixture.MaxDiff(real, bad), gpuBound = MlaLoraFixture.MergedRel * scale + MlaLoraFixture.MergedEffectFrac * effect;
        _out.WriteLine($"{mutant} ({(factorised ? "factorised" : "monolithic")}): effect {effect:F4} of scale {scale:F3}, mutant miss {miss:F4} = {miss / effect:P0} of the effect, GPU bound {gpuBound:F4}");
        Assert.True(miss > 2f * MlaLoraFixture.MutantFrac * effect, $"{mutant}: the mistake moves the logits by only {miss / effect:P0} of the effect; the GPU test needs {MlaLoraFixture.MutantFrac:P0}");
        Assert.True(miss > 5f * gpuBound, $"{mutant}: the mistake ({miss:E3}) is within 5x of the GPU hook-vs-merged bound ({gpuBound:E3})");
    }

    /// <summary>
    /// All sites together (FFN included), prefill and decode, with the adapter the GPU all-sites cases use: the hook equals merged weights; the merge is exact in F16 (rounding the base
    /// and the merged matrices to F16 changes no logit bit, so the two CUDA models differ by no weight rounding); the adapter moves the logits by at least 15% of their scale; and the
    /// BF16 stage-1 tmp costs what is printed, which the GPU test uses as its prediction.
    /// </summary>
    [Theory]
    [InlineData(true, 2)]
    [InlineData(false, 2)]
    [InlineData(true, 48)]
    [InlineData(false, 3)]
    public void CpuHook_AllSites_EqualsMergedWeights_AndTheMergeIsExactInF16(bool factorised, int rank)
    {
        string basePath = Path.Combine(_scratch, $"ab{factorised}{rank}.safetensors"), mergedPath = Path.Combine(_scratch, $"am{factorised}{rank}.safetensors");
        string base16 = Path.Combine(_scratch, $"ab16{factorised}{rank}.safetensors"), merged16 = Path.Combine(_scratch, $"am16{factorised}{rank}.safetensors");
        using var adapter = MlaLoraFixture.AllSitesAdapter(factorised, rank);
        MlaLoraFixture.Write(basePath, factorised);
        MlaLoraFixture.Write(mergedPath, factorised, merge: adapter);
        MlaLoraFixture.Write(base16, factorised, roundToF16: true);
        MlaLoraFixture.Write(merged16, factorised, merge: adapter, roundToF16: true);
        float[] b = MlaLoraFixture.Cpu(basePath, factorised, null, true), h = MlaLoraFixture.Cpu(basePath, factorised, adapter, true), m = MlaLoraFixture.Cpu(mergedPath, factorised, null, true);
        float[] bf = MlaLoraFixture.CpuSeams(basePath, factorised, adapter, true, bf16Tmp: true, f16SiteStores: false);
        var tmp = MlaLoraFixture.CpuTmpPrediction(basePath, factorised, adapter);
        float scale = MlaLoraFixture.MaxAbs(b), effect = MlaLoraFixture.MaxDiff(b, h);
        _out.WriteLine($"rank {rank}: scale {scale:F3}, effect {effect:F4} ({effect / scale:P0} of scale), hook-vs-merged {MlaLoraFixture.MaxDiff(h, m):E2}, BF16-vs-F32 tmp {tmp.Exact:E2} exact activations / {tmp.WithF16Stores:E2} with F16 site stores");
        Assert.True(effect > MinSiteEffect * scale, $"the all-sites adapter moves the logits by only {effect / scale:P0} of scale");
        Assert.True(MlaLoraFixture.MaxDiff(h, m) < 2e-4f * scale + 1e-5f);
        Assert.Equal(b, MlaLoraFixture.Cpu(base16, factorised, null, true));     // the base matrices are F16-exact
        Assert.Equal(m, MlaLoraFixture.Cpu(merged16, factorised, null, true));   // and so is W + dW
        Assert.NotEqual(h, bf);                                                  // the BF16-tmp seam really changes something
    }

    /// <summary>
    /// Why the all-sites adapter is on a grid, and the control that the exactness assertions above can fail: the same adapter OFF the grid makes a merged checkpoint whose F16 rounding
    /// changes the logits. How much depends strongly on the case (this fixture's attention is sharp): 3e-3 here, and 2.8e-2 for hook vs merged with F16-rounded weights on the fixture
    /// of 37e2d354, whose base matrices were off the grid as well; the RTX 3060 measured 3.0e-2 there against a bound of 2.7e-2.
    /// </summary>
    [Fact]
    public void AnOffGridAllSitesAdapter_MakesTheMergedOracleNoisyInF16()
    {
        const bool factorised = true;
        string merged32 = Path.Combine(_scratch, "og-m32.safetensors"), merged16 = Path.Combine(_scratch, "og-m16.safetensors"), basePath = Path.Combine(_scratch, "og-b.safetensors");
        using var adapter = MlaLoraFixture.BuildAdapter("all", MlaLoraFixture.AllSites(factorised, withFfn: true), rank: 2, alpha: 4f, amplitude: 0.2f, grid: 0f);
        Assert.False(MlaLoraFixture.MergeIsExactInF16(_scratch, factorised, adapter));
        MlaLoraFixture.Write(basePath, factorised);
        MlaLoraFixture.Write(merged32, factorised, merge: adapter);
        MlaLoraFixture.Write(merged16, factorised, merge: adapter, roundToF16: true);
        float[] b = MlaLoraFixture.Cpu(basePath, factorised, null, true), m32 = MlaLoraFixture.Cpu(merged32, factorised, null, true), m16 = MlaLoraFixture.Cpu(merged16, factorised, null, true);
        float scale = MlaLoraFixture.MaxAbs(b), effect = MlaLoraFixture.MaxDiff(b, m32), noise = MlaLoraFixture.MaxDiff(m32, m16);
        _out.WriteLine($"off-grid all sites, rank 2: scale {scale:F3}, effect {effect:F4}, F16 rounding of the merged weights alone moves the logits by {noise:E2} (GPU bound would be {MlaLoraFixture.MergedRel * scale + MlaLoraFixture.MergedEffectFrac * effect:E2})");
        Assert.NotEqual(m32, m16);
        Assert.True(noise > 0f);
    }

    /// <summary>The CUDA admission rule: a site the layer has, with the right shape, is applied; a Q factorisation the layer lacks, k / v (MLA has no such projection) and a misfit shape are refused by name.</summary>
    [Theory]
    [InlineData("q_a_proj", MlaLoraFixture.Hidden, MlaLoraFixture.QLora, MlaLoraFixture.QLora, true)]
    [InlineData("q_b_proj", MlaLoraFixture.QLora, MlaLoraFixture.QTotal, MlaLoraFixture.QLora, true)]
    [InlineData("q_proj", MlaLoraFixture.Hidden, MlaLoraFixture.QTotal, 0, true)]
    [InlineData("kv_a_proj_with_mqa", MlaLoraFixture.Hidden, MlaLoraFixture.KvA, 0, true)]
    [InlineData("kv_b_proj", MlaLoraFixture.KvLora, MlaLoraFixture.KvB, MlaLoraFixture.QLora, true)]
    [InlineData("o_proj", MlaLoraFixture.OIn, MlaLoraFixture.Hidden, 0, true)]
    [InlineData("q_proj", MlaLoraFixture.Hidden, MlaLoraFixture.QTotal, MlaLoraFixture.QLora, false)]   // q_proj on a factorised-Q layer
    [InlineData("q_a_proj", MlaLoraFixture.Hidden, MlaLoraFixture.QLora, 0, false)]                      // q_a on a monolithic-Q layer
    [InlineData("q_b_proj", MlaLoraFixture.QLora, MlaLoraFixture.QTotal, 0, false)]
    [InlineData("k_proj", MlaLoraFixture.Hidden, MlaLoraFixture.QTotal, 0, false)]
    [InlineData("v_proj", MlaLoraFixture.Hidden, MlaLoraFixture.QTotal, 0, false)]
    [InlineData("o_proj", MlaLoraFixture.Hidden, MlaLoraFixture.OIn, 0, false)]                          // swapped dims
    [InlineData("kv_b_proj", MlaLoraFixture.KvLora, MlaLoraFixture.KvB + 1, 0, false)]
    [InlineData("kv_a_proj_with_mqa", MlaLoraFixture.Hidden + 1, MlaLoraFixture.KvA, 0, false)]
    public void SiteRefusal_AcceptsTheLayersSites_AndNamesTheRest(string proj, int inDim, int outDim, int qLoraRank, bool accepted)
    {
        string? why = CudaMlaLoraHook.SiteRefusal(proj, inDim, outDim, MlaLoraFixture.Hidden, qLoraRank, MlaLoraFixture.QTotal, MlaLoraFixture.KvLora, MlaLoraFixture.KvA, MlaLoraFixture.KvB, MlaLoraFixture.OIn);
        if (accepted) Assert.Null(why); else Assert.False(string.IsNullOrEmpty(why));
    }

    /// <summary>The CPU model no longer drops silently what MLA has no site for: k / v (no such projection) and a q_proj on a factorised-Q model are refused by name, as the CUDA host does.</summary>
    [Theory]
    [InlineData(true, "k_proj", MlaLoraFixture.Hidden, MlaLoraFixture.QTotal)]
    [InlineData(true, "v_proj", MlaLoraFixture.Hidden, MlaLoraFixture.QTotal)]
    [InlineData(true, "q_proj", MlaLoraFixture.Hidden, MlaLoraFixture.QTotal)]
    [InlineData(false, "q_a_proj", MlaLoraFixture.Hidden, MlaLoraFixture.QLora)]     // a factorised site on a monolithic-Q model
    [InlineData(false, "q_b_proj", MlaLoraFixture.QLora, MlaLoraFixture.QTotal)]
    public void CpuModel_RefusesWhatMlaHasNoSiteFor(bool factorised, string proj, int inDim, int outDim)
    {
        string path = Path.Combine(_scratch, $"refuse{factorised}.safetensors");
        MlaLoraFixture.Write(path, factorised);
        using var sf = SafetensorsFile.Open(path);
        using var m = TransformerModel.LoadFromSafetensors(sf, MlaLoraFixture.Config(factorised));
        using var adapter = new LoraAdapter("probe", 2, 4f, ["fixture"]);
        adapter.AddLayerWeights(0, proj, new LoraLayerWeights(LoraAdapter.AllocAligned(outDim * 2L), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(adapter));
        Assert.Contains($"layer 0 '{proj}'", ex.Message);
        // The forward refuses with the SAME exception type (the server maps it to 400 lora_not_supported); a q_a / q_b entry on a monolithic-Q model used to pass admission and fail here
        // as a generic InvalidOperationException (HTTP 500).
        Assert.Throws<LoraNotSupportedException>(() => m.Forward(MlaLoraFixture.Tok, MlaLoraFixture.Pos, -1, null, adapter).Dispose());
        Assert.Throws<LoraNotSupportedException>(() => DotLLM.Core.Lora.LoraAdmission.EnsureSupported(m, adapter));
    }

    /// <summary>The CPU model accepts every MLA site name, so the two hosts agree on the vocabulary, and the CUDA hook's site list is exactly the CPU's.</summary>
    [Fact]
    public void SiteNames_AreTheCpuNames()
    {
        Assert.Equal(["q_a_proj", "q_b_proj", "q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"], CudaMlaLoraHook.SiteNames);
        foreach (bool f in new[] { true, false })
        {
            string path = Path.Combine(_scratch, $"names{f}.safetensors");
            MlaLoraFixture.Write(path, f);
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, MlaLoraFixture.Config(f));
            using var adapter = MlaLoraFixture.BuildAdapter("names", MlaLoraFixture.AllSites(f, withFfn: true), rank: 2, alpha: 4f);
            m.RequireAdapterAcceptable(adapter);   // does not throw
            foreach (string s in MlaLoraFixture.AttentionSites(f)) Assert.True(CudaMlaLoraHook.IsSite(s), s);
        }
    }
}

/// <summary>
/// Runtime LoRA on the CUDA MLA attention (#2143): q_a / q_b (factorised Q) or q (monolithic Q), kv_a_proj_with_mqa, kv_b_proj and o_proj, on every layer, plus the dense FFN of the same model. The
/// CPU model (itself proven equal to merged weights by <see cref="CudaMlaLoraCpuOracleTests"/>) and the CUDA model on a checkpoint with the adapter folded into the F32 weights are the oracles,
/// on the same non-square synthetic checkpoint. Each site is run alone on each layer, then all sites (prefill and prefill + a KV decode step, so a kv_b delta must have reached the cache),
/// with null / zero-scale identity, refusal tests, the scratch / staging byte counts, and the hook mutants (skipped sites, wrong layer, dropped scale, wrong q_b input, K_pe drop, kv_a delta after
/// the latent norm) which must each fail the parity check.
/// <b>Not run on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaTransformerMlaLoraTests : IDisposable
{
    // Both CUDA runs here are F16 (cuBLAS HGEMM), so hook-vs-merged differs only by where the F16 rounding falls (the merged weights round W + dW once; the hook rounds the base output, then the
    // output plus the F32-accumulated delta) and by the accumulation order. The CPU oracle is F32 throughout, so the adapter's EFFECT is compared (the base drift cancels). A mutant must clear
    // MutantFrac of the effect of an adapter that covers only the sites the mutant gets wrong; CudaMlaLoraCpuOracleTests proves on the CPU that each expressible mistake clears twice that.
    private const float MergedRel = MlaLoraFixture.MergedRel, CpuEffectFrac = MlaLoraFixture.CpuEffectFrac, MutantFrac = MlaLoraFixture.MutantFrac;

    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-mla-lora-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;
    public CudaTransformerMlaLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }
    public void Dispose() { try { Directory.Delete(_scratch, true); } catch { /* best effort */ } }

    private static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    private string BasePath(bool factorised)
    {
        string p = Path.Combine(_scratch, $"base-{factorised}.safetensors");
        if (!File.Exists(p)) MlaLoraFixture.Write(p, factorised);
        return p;
    }

    private static float[] Gpu(string path, bool factorised, string ptx, ILoraAdapter? adapter, bool decode, CudaMlaLoraHook.Mutant mutant = CudaMlaLoraHook.Mutant.None, Action<CudaTransformerModel>? inspect = null, bool? tmpBf16 = null)
    {
        using var sf = SafetensorsFile.Open(path);
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, MlaLoraFixture.Config(factorised), deviceId: 0, ptxDir: ptx);
        m.MlaLoraMutation = mutant;
        m.MlaLoraTmpBf16Override = tmpBf16;
        using ITensor p = m.Forward(MlaLoraFixture.Tok, MlaLoraFixture.Pos, 0, null, adapter);   // the CUDA model returns the last row only
        float[] r = MlaLoraFixture.Row(p, 0);
        if (decode) { using ITensor d = m.Forward([MlaLoraFixture.DecodeTok], [MlaLoraFixture.DecodePos], 0, null, adapter); r = r.Concat(MlaLoraFixture.Row(d, 0)).ToArray(); }
        inspect?.Invoke(m);
        return r;
    }

    private void AssertNear(float[] expected, float[] actual, float tol, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{what}: non-finite CUDA logit at {i}");
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= tol, $"{what}: col {i} expected={expected[i]:F5} cuda={actual[i]:F5} |diff|={MathF.Abs(expected[i] - actual[i]):E3} > {tol:E3}");
        }
    }

    /// <summary>
    /// The parity check of every adapter case, split so that no bound rests on a guess about rounding. The adapter's merge is exact in F16 (asserted on the CPU for each adapter used
    /// here), so the CUDA hook and the CUDA model on merged weights hold the same weights.
    /// (1) F32 tmp vs merged: only the placement of the F16 activation stores differs (the hook stores the base output, then output + delta; the merged GEMM stores once): 0.6% of the
    ///     logit scale + 1% of the effect.
    /// (2) BF16 tmp (the default) vs F32 tmp: against the CPU prediction of exactly that (<see cref="MlaLoraFixture.CpuTmpPrediction"/>, the larger of the exact-activation and the
    ///     F16-site-store emulation), twice it plus bound (1): the two runs also differ by where every later F16 store falls, which is what (1) allows for.
    /// (3) the default vs merged: at most (1) + (2).
    /// Then the adapter's effect against the CPU effect (the base model's F16 drift cancels), that the effect is real, and that the hook ran. Every figure is printed.
    /// </summary>
    private float CheckAdapter(bool factorised, string ptx, LoraAdapter adapter, string what, long minApplied = 1)
    {
        string basePath = BasePath(factorised), mergedPath = Path.Combine(_scratch, $"merged-{Guid.NewGuid():N}.safetensors");
        MlaLoraFixture.Write(mergedPath, factorised, merge: adapter);
        float[] baseline = Gpu(basePath, factorised, ptx, null, true), merged = Gpu(mergedPath, factorised, ptx, null, true);
        long applied = 0;
        float[] f32 = Gpu(basePath, factorised, ptx, adapter, true, tmpBf16: false), bf = Gpu(basePath, factorised, ptx, adapter, true, inspect: m => applied = m.MlaLoraHook?.AppliedSites ?? 0);
        float[] cpuBase = MlaLoraFixture.Cpu(basePath, factorised, null, true), cpu = MlaLoraFixture.Cpu(basePath, factorised, adapter, true);
        var tmp = MlaLoraFixture.CpuTmpPrediction(basePath, factorised, adapter);
        float scale = MlaLoraFixture.MaxAbs(baseline), effect = MlaLoraFixture.MaxDiff(baseline, merged);
        float f32VsMerged = MlaLoraFixture.MaxDiff(f32, merged), bfVsF32 = MlaLoraFixture.MaxDiff(bf, f32), bfVsMerged = MlaLoraFixture.MaxDiff(bf, merged);
        float boundF32 = MergedRel * scale + MlaLoraFixture.MergedEffectFrac * effect, boundTmp = 2f * tmp.Predicted + boundF32;
        _out.WriteLine($"{what}: scale {scale:F3}, effect {effect:F4}, applied {applied} | (1) F32 tmp vs merged {f32VsMerged:E2} (bound {boundF32:E2}) | "
            + $"(2) BF16 vs F32 tmp {bfVsF32:E2} (CPU predicts {tmp.Exact:E2} exact / {tmp.WithF16Stores:E2} with F16 site stores, bound {boundTmp:E2}) | "
            + $"(3) BF16 tmp vs merged {bfVsMerged:E2} (bound {boundF32 + boundTmp:E2}) | base cpu/cuda drift {MlaLoraFixture.MaxDiff(cpuBase, baseline):E2}");
        Assert.True(effect > 0.05f * scale, $"{what}: the adapter barely moves the CUDA logits ({effect:E3}); parity would be vacuous");
        Assert.True(applied >= minApplied, $"{what}: the CUDA MLA hook ran {applied} sites, expected at least {minApplied}");
        AssertNear(merged, f32, boundF32, $"{what}: (1) F32 tmp vs CUDA on merged weights");
        AssertNear(f32, bf, boundTmp, $"{what}: (2) BF16 tmp vs F32 tmp");
        AssertNear(merged, bf, boundF32 + boundTmp, $"{what}: (3) default BF16 tmp vs CUDA on merged weights");
        float[] cpuEffect = cpu.Zip(cpuBase, (x, y) => x - y).ToArray(), gpuEffect = bf.Zip(baseline, (x, y) => x - y).ToArray();
        AssertNear(cpuEffect, gpuEffect, 0.01f * scale + CpuEffectFrac * effect + boundTmp, $"{what}: adapter effect vs CPU effect");
        return effect;
    }

    public static IEnumerable<object[]> SiteCases()
    {
        foreach (bool f in new[] { true, false })
            for (int l = 0; l < MlaLoraFixture.NumLayers; l++)
                foreach (string s in MlaLoraFixture.AttentionSites(f).Concat(MlaLoraFixture.FfnSites))
                    yield return [f, l, s];
    }

    /// <summary>One site on one layer, alone (prefill + a decode step): CUDA matches the merged-weights CUDA model and the CPU model, the adapter has a real effect, and the hook ran at the site (the FFN sites run through the existing dense path).</summary>
    [SkippableTheory]
    [MemberData(nameof(SiteCases))]
    public void SingleSite_MatchesMergedWeightsAndCpu(bool factorised, int layer, string site)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = MlaLoraFixture.SingleSiteAdapter(layer, site);
        bool ffn = Array.IndexOf(MlaLoraFixture.FfnSites, site) >= 0;
        CheckAdapter(factorised, ptx!, adapter, $"{(factorised ? "factorised" : "monolithic")} layer {layer} '{site}'", minApplied: ffn ? 0 : 1);
    }

    /// <summary>
    /// Every attention site on every layer plus the dense FFN, in both Q variants, prefill + decode (the split check of <see cref="CheckAdapter"/>). Rank 48 is above the old 32 cap
    /// (no rank limit).
    /// </summary>
    [SkippableTheory]
    [InlineData(true, 2)]
    [InlineData(false, 2)]
    [InlineData(true, 48)]
    [InlineData(false, 3)]
    public void AllSites_MatchMergedWeightsAndCpu(bool factorised, int rank)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = MlaLoraFixture.AllSitesAdapter(factorised, rank);
        CheckAdapter(factorised, ptx!, adapter, $"all sites, rank {rank} ({(factorised ? "factorised" : "monolithic")})", minApplied: 2 * MlaLoraFixture.AttentionSites(factorised).Length);
    }

    /// <summary>A kv_b delta changes what is CACHED (the expanded K_nope / V rows): prefill with the adapter and decode WITHOUT it must still differ from an adapter-free run, because only the cached rows carry the delta.</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void KvBDelta_ReachesTheCache(bool factorised)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = MlaLoraFixture.BuildAdapter("kvb", [(0, "kv_b_proj"), (1, "kv_b_proj")], rank: 3, alpha: 6f);
        float[] Run(string path, ILoraAdapter? prefillAdapter)
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = CudaTransformerModel.LoadFromSafetensors(sf, MlaLoraFixture.Config(factorised), deviceId: 0, ptxDir: ptx);
            using ITensor p = m.Forward(MlaLoraFixture.Tok, MlaLoraFixture.Pos, 0, null, prefillAdapter);
            using ITensor d = m.Forward([MlaLoraFixture.DecodeTok], [MlaLoraFixture.DecodePos], 0, null, null);   // decode WITHOUT the adapter: only the cached K_nope / V rows carry it
            return MlaLoraFixture.Row(d, 0);
        }
        float[] hooked = Run(BasePath(factorised), adapter), baseline = Run(BasePath(factorised), null);
        float scale = MlaLoraFixture.MaxAbs(baseline), effect = MlaLoraFixture.MaxDiff(baseline, hooked);
        _out.WriteLine($"decode-without-adapter effect of a prefill-only kv_b adapter: {effect:F4} (scale {scale:F3})");
        Assert.True(effect > 0.02f * scale, "a kv_b adapter applied at prefill did not reach the KV cache");
    }

    /// <summary>A scale-0 adapter leaves every logit bit-identical to the base run (the launches are skipped); a live one does not.</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void NullAndZeroScale_AreBitIdenticalToBase(bool factorised)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var zero = MlaLoraFixture.BuildAdapter("zero", MlaLoraFixture.AllSites(factorised, true), rank: 2, alpha: 0f);
        using var live = MlaLoraFixture.BuildAdapter("live", MlaLoraFixture.AllSites(factorised, true), rank: 2, alpha: 4f, amplitude: 0.2f);
        float[] b = Gpu(BasePath(factorised), factorised, ptx!, null, true);
        Assert.Equal(b, Gpu(BasePath(factorised), factorised, ptx!, zero, true));
        Assert.True(MlaLoraFixture.MaxDiff(b, Gpu(BasePath(factorised), factorised, ptx!, live, true)) > 0.05f * MlaLoraFixture.MaxAbs(b));
    }

    /// <summary>The adapter is per call: a forward without one after a forward with one is bit-identical to the base (no state leaks into the next request).</summary>
    [SkippableFact]
    public void AdapterDoesNotLeakIntoTheNextForward()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = MlaLoraFixture.BuildAdapter("leak", MlaLoraFixture.AllSites(true, true), rank: 2, alpha: 4f, amplitude: 0.2f);
        using var sf = SafetensorsFile.Open(BasePath(true));
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, MlaLoraFixture.Config(true), deviceId: 0, ptxDir: ptx);
        using ITensor a = m.Forward(MlaLoraFixture.Tok, MlaLoraFixture.Pos, 0, null, null);
        float[] before = MlaLoraFixture.Row(a, 0);
        using ITensor with = m.Forward(MlaLoraFixture.Tok, MlaLoraFixture.Pos, 0, null, adapter);
        using ITensor c = m.Forward(MlaLoraFixture.Tok, MlaLoraFixture.Pos, 0, null, null);
        Assert.Equal(before, MlaLoraFixture.Row(c, 0));
        Assert.True(MlaLoraFixture.MaxDiff(before, MlaLoraFixture.Row(with, 0)) > 0.05f * MlaLoraFixture.MaxAbs(before));
    }

    public static IEnumerable<object[]> MutantCases() => MlaLoraFixture.MutantCases();

    /// <summary>
    /// Each deliberate mistake must fail the parity the real implementation passes, by a fifth of the effect of an adapter that covers only the sites the mistake touches (so a mistake on one
    /// site is not diluted by the others): skipped sites (all, kv_b, the factorised-Q pair), the other layer's factors, a dropped scale, a q_b delta read from the un-normed Q latent, a kv_a
    /// delta that misses the K_pe columns, and a kv_a delta added after the latent RMSNorm.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(MutantCases))]
    public void Mutants_AreCaughtByTheMergedWeightsParityCheck(CudaMlaLoraHook.Mutant mutant, bool factorised)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = MlaLoraFixture.MutantAdapter(mutant, factorised);
        string mergedPath = Path.Combine(_scratch, $"merged-mut-{Guid.NewGuid():N}.safetensors");
        MlaLoraFixture.Write(mergedPath, factorised, merge: adapter);
        // Both arms run the F32 tmp and the merge is exact in F16, so the control differs from the oracle only by where the F16 activation stores fall: the tmp mode is not what a
        // placement mutant is about, and with the BF16 tmp this control was 0.18 from the oracle on the monolithic all-attention adapter (CPU: 0.16 of it the BF16 tmp, 0.02 the
        // off-grid merge's weight rounding).
        float[] merged = Gpu(mergedPath, factorised, ptx!, null, true), real = Gpu(BasePath(factorised), factorised, ptx!, adapter, true, tmpBf16: false);
        float[] baseline = Gpu(BasePath(factorised), factorised, ptx!, null, true);
        float scale = MlaLoraFixture.MaxAbs(baseline), effect = MlaLoraFixture.MaxDiff(baseline, merged);
        float bound = MergedRel * scale + MlaLoraFixture.MergedEffectFrac * effect, control = MlaLoraFixture.MaxDiff(merged, real);
        float[] bad = Gpu(BasePath(factorised), factorised, ptx!, adapter, true, mutant, tmpBf16: false);
        float miss = MlaLoraFixture.MaxDiff(merged, bad);
        _out.WriteLine($"{mutant} ({(factorised ? "factorised" : "monolithic")}): control {control:E2}, mutant {miss:F4} from the oracle (scale {scale:F3}, effect {effect:F4}, bound {bound:F4}, F32 tmp)");
        AssertNear(merged, real, bound, "control (real implementation, F32 tmp)");
        Assert.True(miss > MutantFrac * effect && miss > bound, $"{mutant} survived: it stays within {miss:E3} of the merged-weights oracle (effect {effect:E3})");
    }

    /// <summary>
    /// No F32 copy of any activation: the hook's whole scratch is the stage-1 tmp (rows rounded up to a power of two x rank x 4 bytes, or x 2 as BF16), its resident factors are the MLA
    /// attention sites only, as F16, and the dense path staged only the FFN sites (no q_proj / o_proj factor is resident twice).
    /// </summary>
    [SkippableTheory]
    [InlineData(true, null)]
    [InlineData(false, null)]
    [InlineData(true, false)]
    public void Scratch_IsTheStage1TmpOnly_AndEachFactorIsStagedOnce(bool factorised, bool? tmpBf16)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        const int rank = 3;
        using var adapter = MlaLoraFixture.BuildAdapter("bytes", MlaLoraFixture.AllSites(factorised, withFfn: true), rank: rank, alpha: 6f, amplitude: 0.2f);
        long scratch = -1, factors = -1; int dense = -1;
        Gpu(BasePath(factorised), factorised, ptx!, adapter, decode: true, tmpBf16: tmpBf16,
            inspect: m => { scratch = m.MlaLoraHook!.ScratchBytes; factors = m.MlaLoraHook.DeviceBytes; dense = m.DenseLoraSiteCount; });
        long wantFactors = 0;
        foreach (var (_, proj) in MlaLoraFixture.AllSites(factorised, withFfn: false)) { var (i, o) = MlaLoraFixture.Dims(proj); wantFactors += (long)rank * (i + o) * sizeof(ushort); }
        _out.WriteLine($"scratch {scratch} B, MLA factors {factors} B, dense sites {dense}");
        Assert.Equal(CudaMlaLoraHook.TmpBytesFor(MlaLoraFixture.Tok.Length, rank, tmpBf16 ?? true), scratch);   // default BF16: 8 rows x rank 3 x 2 = 48 B (96 B with the F32 opt-out); the decode step reuses it
        Assert.Equal(wantFactors, factors);
        Assert.Equal(MlaLoraFixture.NumLayers * MlaLoraFixture.FfnSites.Length, dense);
    }

    /// <summary>Adapters that alternate keep their staging (the hook cache holds the last four): four forwards over two adapters stage twice, and each adapter's output repeats bit for bit.</summary>
    [SkippableFact]
    public void AlternatingAdapters_ReuseTheirStaging()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var a = MlaLoraFixture.BuildAdapter("a", MlaLoraFixture.AllSites(true, false), rank: 3, alpha: 6f, seed: 11);
        using var b = MlaLoraFixture.BuildAdapter("b", MlaLoraFixture.AllSites(true, false), rank: 2, alpha: 4f, seed: 23);
        using var sf = SafetensorsFile.Open(BasePath(true));
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, MlaLoraFixture.Config(true), deviceId: 0, ptxDir: ptx);
        float[] Run(ILoraAdapter? ad) { using ITensor t = m.Forward(MlaLoraFixture.Tok, MlaLoraFixture.Pos, 0, null, ad); return MlaLoraFixture.Row(t, 0); }
        float[] a1 = Run(a), b1 = Run(b), a2 = Run(a), b2 = Run(b), none = Run(null);
        Assert.Equal(2, m.MlaLoraStagings);
        Assert.Equal(a1, a2);
        Assert.Equal(b1, b2);
        Assert.True(MlaLoraFixture.MaxDiff(a1, b1) > 0.05f * MlaLoraFixture.MaxAbs(none), "the two adapters give the same logits: a stale hook would be invisible");
        Assert.True(MlaLoraFixture.MaxDiff(a1, none) > 0.05f * MlaLoraFixture.MaxAbs(none));
    }

    /// <summary>Entries the model has no site for, or whose shape misfits, are refused by name before any device work; the sites it has are accepted and the dense FFN of the same model stays accepted.</summary>
    [SkippableTheory]
    [InlineData(true, "k_proj", 0, MlaLoraFixture.Hidden, MlaLoraFixture.QTotal)]
    [InlineData(true, "v_proj", 1, MlaLoraFixture.Hidden, MlaLoraFixture.QTotal)]
    [InlineData(true, "q_proj", 0, MlaLoraFixture.Hidden, MlaLoraFixture.QTotal)]   // a monolithic site on a factorised-Q model
    [InlineData(false, "q_a_proj", 0, MlaLoraFixture.Hidden, MlaLoraFixture.QLora)]
    [InlineData(false, "q_b_proj", 1, MlaLoraFixture.QLora, MlaLoraFixture.QTotal)]
    [InlineData(true, "o_proj", 0, MlaLoraFixture.Hidden, MlaLoraFixture.OIn)]       // swapped dims
    [InlineData(true, "kv_b_proj", 1, MlaLoraFixture.KvLora, MlaLoraFixture.KvB + 2)]
    [InlineData(true, "kv_a_proj_with_mqa", 7, MlaLoraFixture.Hidden, MlaLoraFixture.KvA)]   // no such layer
    [InlineData(true, "not_a_proj", 0, MlaLoraFixture.Hidden, MlaLoraFixture.Hidden)]
    public void AnUnhookedOrMisfitSite_IsRefusedByName(bool factorised, string proj, int layer, int inDim, int outDim)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = new LoraAdapter("probe", 2, 4f, ["fixture"]);
        adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned(outDim * 2L), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
        using var sf = SafetensorsFile.Open(BasePath(factorised));
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, MlaLoraFixture.Config(factorised), deviceId: 0, ptxDir: ptx);
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(adapter));
        Assert.Contains(proj, ex.Message);
    }

    /// <summary>Every site of every layer, FFN included, is accepted (the pre-#2143 admission refused all of q/k/v/o on MLA).</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void EverySiteTheModelHas_IsAccepted(bool factorised)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = MlaLoraFixture.BuildAdapter("accept", MlaLoraFixture.AllSites(factorised, withFfn: true), rank: 2, alpha: 4f);
        using var sf = SafetensorsFile.Open(BasePath(factorised));
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, MlaLoraFixture.Config(factorised), deviceId: 0, ptxDir: ptx);
        m.RequireAdapterAcceptable(adapter);
    }
}
