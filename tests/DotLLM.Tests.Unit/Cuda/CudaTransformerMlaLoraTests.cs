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
    public static List<(string Name, int[] Shape, float[] Values)> Weights(bool factorised, int seed)
    {
        var w = new List<(string, int[], float[])>();
        void Add(string name, int[] shape, float amp, int s, float center = 0f, float jitter = 0f)
        {
            long n = 1; foreach (int d in shape) n *= d;
            var v = new float[n];
            for (long i = 0; i < n; i++)
            {
                float cos = MathF.Cos(0.61803398875f * (i + 1) + s * 0.37f);
                v[i] = jitter > 0f ? center + jitter * cos : amp * cos;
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
                Add($"{p}.self_attn.q_a_layernorm.weight", [QLora], 0f, s + 3, 1f, 0.05f);
                Add($"{p}.self_attn.q_b_proj.weight", [QTotal, QLora], 0.8f, s + 4);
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
    public static void Write(string path, bool factorised, int seed, ILoraAdapter? merge = null)
    {
        var weights = Weights(factorised, seed);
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
        var b = new SafetensorsFixtureBuilder();
        foreach (var (name, shape, values) in weights) b.AddFloat32(name, shape, values);
        b.WriteTo(path);
    }

    /// <summary>An adapter over <paramref name="sites"/> with deterministic factors (FNV seed per site and layer), rounded to F16 when <paramref name="narrowToF16"/> so the device holds exactly the oracle's values.</summary>
    public static LoraAdapter BuildAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, int rank, float alpha, int seed = 11, float? amplitude = null, bool narrowToF16 = true)
    {
        var adapter = new LoraAdapter(name, rank, alpha, ["fixture"]);
        foreach (var (layer, proj) in sites)
        {
            var (inDim, outDim) = Dims(proj);
            float amp = amplitude ?? DefaultAmplitude(proj);
            var rng = new Random(Qwen3MoeHybridLoraFixture.StableSeed(seed, layer, proj));
            nint b = LoraAdapter.AllocAligned((long)rank * inDim), a = LoraAdapter.AllocAligned((long)outDim * rank);
            for (long i = 0; i < (long)rank * inDim; i++) ((float*)b)[i] = Narrow(((float)rng.NextDouble() * 2f - 1f) * amp, narrowToF16);
            for (long i = 0; i < (long)outDim * rank; i++) ((float*)a)[i] = Narrow(((float)rng.NextDouble() * 2f - 1f) * amp, narrowToF16);
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
        }
        return adapter;
    }

    /// <summary>Per-site factor amplitude, chosen so each site's effect on the logits stands clear of F16 noise: the Q sites act only through the attention scores (and q_a through an RMSNorm), so they need a much larger delta than the sites on the value path.</summary>
    public static float DefaultAmplitude(string proj) => proj switch
    {
        "q_a_proj" or "q_b_proj" or "q_proj" => 1.5f,
        "kv_b_proj" => 1.0f,
        "kv_a_proj_with_mqa" => 0.8f,
        "o_proj" => 1.5f,
        _ => 1.0f,
    };

    private static float Narrow(float v, bool f16) => f16 ? (float)(Half)v : v;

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
        if (!File.Exists(basePath)) MlaLoraFixture.Write(basePath, factorised, seed: 5);
        using var adapter = MlaLoraFixture.BuildAdapter($"one-{layer}-{site}", [(layer, site)], rank: 3, alpha: 6f);
        MlaLoraFixture.Write(mergedPath, factorised, seed: 5, merge: adapter);
        float[] b = MlaLoraFixture.Cpu(basePath, factorised, null, true), h = MlaLoraFixture.Cpu(basePath, factorised, adapter, true), m = MlaLoraFixture.Cpu(mergedPath, factorised, null, false);
        float[] m2 = MlaLoraFixture.Cpu(mergedPath, factorised, null, true);
        float effect = MlaLoraFixture.MaxDiff(b, h), scale = MlaLoraFixture.MaxAbs(b);
        _out.WriteLine($"{(factorised ? "factorised" : "monolithic")} layer {layer} '{site}': logit scale {scale:F3}, effect {effect:F4}, hook-vs-merged {MlaLoraFixture.MaxDiff(h, m2):E2}");
        Assert.True(effect > 0.05f * scale, $"the adapter barely moves the CPU logits ({effect:E3} against scale {scale:F3}); a parity check against it would be vacuous");
        Assert.True(MlaLoraFixture.MaxDiff(h, m2) < 2e-4f * scale + 1e-5f, $"the CPU hook differs from the merged-weights oracle by {MlaLoraFixture.MaxDiff(h, m2):E3}");
        Assert.Equal(m.Length, h.Length / 2);
    }

    /// <summary>All sites together (FFN included): prefill and decode, hook against merged weights.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CpuHook_AllSites_EqualsMergedWeights(bool factorised)
    {
        string basePath = Path.Combine(_scratch, $"ab{factorised}.safetensors"), mergedPath = Path.Combine(_scratch, $"am{factorised}.safetensors");
        MlaLoraFixture.Write(basePath, factorised, seed: 5);
        using var adapter = MlaLoraFixture.BuildAdapter("all", MlaLoraFixture.AllSites(factorised, withFfn: true), rank: 2, alpha: 4f, amplitude: 0.2f);
        MlaLoraFixture.Write(mergedPath, factorised, seed: 5, merge: adapter);
        float[] b = MlaLoraFixture.Cpu(basePath, factorised, null, true), h = MlaLoraFixture.Cpu(basePath, factorised, adapter, true), m = MlaLoraFixture.Cpu(mergedPath, factorised, null, true);
        float scale = MlaLoraFixture.MaxAbs(b);
        _out.WriteLine($"scale {scale:F3}, effect {MlaLoraFixture.MaxDiff(b, h):F4}, hook-vs-merged {MlaLoraFixture.MaxDiff(h, m):E2}");
        Assert.True(MlaLoraFixture.MaxDiff(b, h) > 0.05f * scale);
        Assert.True(MlaLoraFixture.MaxDiff(h, m) < 2e-4f * scale + 1e-5f);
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
    public void CpuModel_RefusesWhatMlaHasNoSiteFor(bool factorised, string proj, int inDim, int outDim)
    {
        string path = Path.Combine(_scratch, $"refuse{factorised}.safetensors");
        MlaLoraFixture.Write(path, factorised, seed: 5);
        using var sf = SafetensorsFile.Open(path);
        using var m = TransformerModel.LoadFromSafetensors(sf, MlaLoraFixture.Config(factorised));
        using var adapter = new LoraAdapter("probe", 2, 4f, ["fixture"]);
        adapter.AddLayerWeights(0, proj, new LoraLayerWeights(LoraAdapter.AllocAligned(outDim * 2L), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(adapter));
        Assert.Contains($"layer 0 '{proj}'", ex.Message);
    }

    /// <summary>The CPU model accepts every MLA site name, so the two hosts agree on the vocabulary, and the CUDA hook's site list is exactly the CPU's.</summary>
    [Fact]
    public void SiteNames_AreTheCpuNames()
    {
        Assert.Equal(["q_a_proj", "q_b_proj", "q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"], CudaMlaLoraHook.SiteNames);
        foreach (bool f in new[] { true, false })
        {
            string path = Path.Combine(_scratch, $"names{f}.safetensors");
            MlaLoraFixture.Write(path, f, seed: 5);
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
/// with null / zero-scale identity, refusal tests and the hook mutants (skipped site, wrong layer, dropped scale, q_a for q_b) which must each fail the parity check.
/// <b>Not run on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaTransformerMlaLoraTests : IDisposable
{
    // Both CUDA runs here are F16 (cuBLAS HGEMM), so hook-vs-merged differs only by where the F16 rounding falls (the merged weights round W + dW once; the hook rounds the base output and adds the F32 delta)
    // and by the accumulation order. The CPU oracle is F32 throughout, so it carries the whole F16 drift of the model as well: its bound is the measured BASE drift (cpu vs cuda, no adapter) plus a small
    // fraction of the effect. A mutant must clear MutantFrac of the effect (well above both bounds), and every effect is asserted large in CudaMlaLoraCpuOracleTests.
    private const float MergedRel = 0.006f, CpuEffectFrac = 0.05f, MutantFrac = 0.2f;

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
        if (!File.Exists(p)) MlaLoraFixture.Write(p, factorised, seed: 5);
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
    /// Runs one adapter against both oracles and returns (effect on CUDA, hook-vs-merged tolerance used). The CUDA hook must match the CUDA model on the merged weights tightly and the CPU model with the
    /// adapter within the base CPU/CUDA drift plus a fraction of the effect; the effect must be real and the hook must have run.
    /// </summary>
    private float CheckAdapter(bool factorised, string ptx, LoraAdapter adapter, string what, bool decode = true, long minApplied = 1)
    {
        string basePath = BasePath(factorised), mergedPath = Path.Combine(_scratch, $"merged-{Guid.NewGuid():N}.safetensors");
        MlaLoraFixture.Write(mergedPath, factorised, seed: 5, merge: adapter);
        float[] gpuBase = Gpu(basePath, factorised, ptx, null, decode), cpuBase = MlaLoraFixture.Cpu(basePath, factorised, null, decode);
        long applied = 0;
        float[] gpu = Gpu(basePath, factorised, ptx, adapter, decode, inspect: m => applied = m.MlaLoraHook?.AppliedSites ?? 0);
        float[] merged = Gpu(mergedPath, factorised, ptx, null, decode), cpu = MlaLoraFixture.Cpu(basePath, factorised, adapter, decode);
        float scale = MlaLoraFixture.MaxAbs(gpuBase), effect = MlaLoraFixture.MaxDiff(gpuBase, gpu), drift = MlaLoraFixture.MaxDiff(cpuBase, gpuBase);
        _out.WriteLine($"{what}: logit scale {scale:F3}, effect {effect:F4}, base cpu/cuda drift {drift:E2}, applied {applied}, hook-vs-merged {MlaLoraFixture.MaxDiff(gpu, merged):E2}, hook-vs-cpu {MlaLoraFixture.MaxDiff(gpu, cpu):E2}");
        Assert.True(effect > 0.05f * scale, $"{what}: the adapter barely moves the CUDA logits ({effect:E3}); parity would be vacuous");
        Assert.True(applied >= minApplied, $"{what}: the CUDA MLA hook ran {applied} sites, expected at least {minApplied}");
        AssertNear(merged, gpu, MergedRel * scale + 0.01f * effect, $"{what} vs CUDA on merged weights");
        // CPU hosts return every prompt row and CUDA the last: both helpers here already take the LAST row (Row(p, Tok.Length - 1) vs Row(p, 0)). Compare the adapter's EFFECT (with minus without), so the F16 drift of the
        // base model cancels instead of widening the bound.
        float[] cpuEffect = cpu.Zip(cpuBase, (x, y) => x - y).ToArray(), gpuEffect = gpu.Zip(gpuBase, (x, y) => x - y).ToArray();
        AssertNear(cpuEffect, gpuEffect, 0.01f * scale + CpuEffectFrac * effect, $"{what} effect vs CPU effect");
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
        using var adapter = MlaLoraFixture.BuildAdapter($"one-{layer}-{site}", [(layer, site)], rank: 3, alpha: 6f);
        bool ffn = Array.IndexOf(MlaLoraFixture.FfnSites, site) >= 0;
        CheckAdapter(factorised, ptx!, adapter, $"{(factorised ? "factorised" : "monolithic")} layer {layer} '{site}'", minApplied: ffn ? 0 : 1);
    }

    /// <summary>Every attention site on every layer plus the dense FFN, in both Q variants, prefill + decode; also a rank above the old 32 cap (no rank limit) and the opt-in BF16 stage-1 tmp.</summary>
    [SkippableTheory]
    [InlineData(true, 2, null)]
    [InlineData(false, 2, null)]
    [InlineData(true, 48, null)]
    [InlineData(false, 3, true)]
    public void AllSites_MatchMergedWeightsAndCpu(bool factorised, int rank, bool? tmpBf16)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = MlaLoraFixture.BuildAdapter("all", MlaLoraFixture.AllSites(factorised, withFfn: true), rank: rank, alpha: 2f * rank, amplitude: rank > 8 ? 0.1f : 0.2f);
        if (tmpBf16 is null) { CheckAdapter(factorised, ptx!, adapter, $"all sites, rank {rank}", minApplied: 2 * MlaLoraFixture.AttentionSites(factorised).Length); return; }
        // BF16 stage-1 tmp rounds the rank-sum to 2^-9: a looser merged bound, same oracle.
        string mergedPath = Path.Combine(_scratch, $"merged-bf-{Guid.NewGuid():N}.safetensors");
        MlaLoraFixture.Write(mergedPath, factorised, seed: 5, merge: adapter);
        float[] merged = Gpu(mergedPath, factorised, ptx!, null, true);
        float[] gpu = Gpu(BasePath(factorised), factorised, ptx!, adapter, true, tmpBf16: true);
        float scale = MlaLoraFixture.MaxAbs(merged);
        AssertNear(merged, gpu, 0.06f * scale, "BF16 tmp vs merged weights");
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

    /// <summary>Each deliberate mistake must fail the parity the real implementation passes, and must change the output so it cannot pass by being inert.</summary>
    [SkippableTheory]
    [InlineData(CudaMlaLoraHook.Mutant.SkipAll, true)]
    [InlineData(CudaMlaLoraHook.Mutant.SkipKvB, true)]
    [InlineData(CudaMlaLoraHook.Mutant.SkipKvB, false)]
    [InlineData(CudaMlaLoraHook.Mutant.WrongLayer, true)]
    [InlineData(CudaMlaLoraHook.Mutant.WrongLayer, false)]
    [InlineData(CudaMlaLoraHook.Mutant.DropScale, true)]
    [InlineData(CudaMlaLoraHook.Mutant.DropScale, false)]
    [InlineData(CudaMlaLoraHook.Mutant.SwapQaQb, true)]
    public void Mutants_AreCaughtByTheMergedWeightsParityCheck(CudaMlaLoraHook.Mutant mutant, bool factorised)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var adapter = MlaLoraFixture.BuildAdapter("mut", MlaLoraFixture.AllSites(factorised, withFfn: false), rank: 3, alpha: 6f);
        string mergedPath = Path.Combine(_scratch, $"merged-mut-{Guid.NewGuid():N}.safetensors");
        MlaLoraFixture.Write(mergedPath, factorised, seed: 5, merge: adapter);
        float[] merged = Gpu(mergedPath, factorised, ptx!, null, true), real = Gpu(BasePath(factorised), factorised, ptx!, adapter, true);
        float[] baseline = Gpu(BasePath(factorised), factorised, ptx!, null, true);
        float scale = MlaLoraFixture.MaxAbs(baseline), effect = MlaLoraFixture.MaxDiff(baseline, merged);
        AssertNear(merged, real, MergedRel * scale + 0.01f * effect, "control (real implementation)");
        float[] bad = Gpu(BasePath(factorised), factorised, ptx!, adapter, true, mutant);
        float miss = MlaLoraFixture.MaxDiff(merged, bad);
        _out.WriteLine($"{mutant} ({(factorised ? "factorised" : "monolithic")}): {miss:F4} from the oracle (effect {effect:F4}, bound {MergedRel * scale + 0.01f * effect:F4})");
        Assert.True(miss > MutantFrac * effect && miss > MergedRel * scale + 0.01f * effect, $"{mutant} survived: it stays within {miss:E3} of the merged-weights oracle (effect {effect:E3})");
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
