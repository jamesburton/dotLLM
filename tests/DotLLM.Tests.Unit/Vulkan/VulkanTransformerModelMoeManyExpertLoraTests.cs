using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Per-expert runtime LoRA on the dense Vulkan host with a REAL expert count (#2131): 256 experts x 3 projections x 2 layers, every expert adapted. The first per-expert implementation gave each
/// adapted expert projection its own buffer pair and so its own descriptor set (768 per layer; the kernel's cache holds 1024 and threw <c>DescriptorSetCache overflow</c> mid-forward on the second
/// adapted layer). Each (layer, projection) is now ONE packed factor buffer plus an expert-to-slot table and one dispatch.
/// <para>
/// Oracle: the adapter MERGED into the F32 expert weights of an otherwise identical Vulkan model (the router is untouched by an expert adapter, so routing is identical and the comparison is tight).
/// The core tests use only the public Forward API (so they run unchanged against the previous implementation, where they fail with the overflow); the counter / seam tests are separate. Adapter entries
/// are inserted in a shuffled order, so the packed slot of an expert is NOT its index (a slot-table bug is observable).
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanTransformerModelMoeManyExpertLoraTests : IDisposable
{
    private const int Hidden = 16, Layers = 2, Heads = 2, HeadDim = 8, Vocab = 8, Inter = 8, Experts = 256, TopK = 8, Rank = 2;
    private const float Alpha = 4f, Amp = 0.2f;
    private const float MergeTol = 2e-3f;
    private static readonly int[] Tok = [0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 7, 2, 4, 6, 0];

    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-moe-many-lora-{Guid.NewGuid():N}");

    private readonly Xunit.Abstractions.ITestOutputHelper _out;

    public VulkanTransformerModelMoeManyExpertLoraTests(Xunit.Abstractions.ITestOutputHelper output)
    {
        _out = output;
        Directory.CreateDirectory(_scratch);
    }

    private readonly List<SafetensorsFile> _files = new();

    public void Dispose()
    {
        foreach (var f in _files) f.Dispose();
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    /// <summary>One adapted expert projection: factors in host F32 (B [rank, in], A [out, rank]).</summary>
    private sealed record Site(int Layer, int Expert, string Kind, float[] B, float[] A);

    private static (int In, int Out) Dims(string kind) => kind == "down_proj" ? (Inter, Hidden) : (Hidden, Inter);

    private static float Hash(int seed, long i) => MathF.Sin(0.61803398875f * (i + 1) + seed * 0.37f);

    /// <summary>Adapter sites for <paramref name="experts"/> (per layer, in the order given) on <paramref name="layers"/>; every site gets its own deterministic factors.</summary>
    private static List<Site> BuildSites(IReadOnlyList<int> layers, Func<int, IReadOnlyList<int>> experts, int seed, int rank = Rank)
    {
        var sites = new List<Site>();
        foreach (int l in layers)
            foreach (int e in experts(l))
                foreach (string kind in new[] { "gate_proj", "up_proj", "down_proj" })
                {
                    var (inD, outD) = Dims(kind);
                    int s = seed + l * 100003 + e * 31 + (kind == "gate_proj" ? 1 : kind == "up_proj" ? 2 : 3) * 7919;   // distinct per kind: gate and up must NOT share factors (a swap would be invisible)
                    var b = new float[rank * inD]; for (int i = 0; i < b.Length; i++) b[i] = Amp * Hash(s, i);
                    var a = new float[outD * rank]; for (int i = 0; i < a.Length; i++) a[i] = Amp * Hash(s + 17, i);
                    sites.Add(new Site(l, e, kind, b, a));
                }
        return sites;
    }

    private static unsafe LoraAdapter ToAdapter(string name, IReadOnlyList<Site> sites, int rank = Rank, float alpha = Alpha)
    {
        var adapter = new LoraAdapter(name, rank, alpha, ["fixture"]);
        foreach (var s in sites)
        {
            var (inD, outD) = Dims(s.Kind);
            nint b = LoraAdapter.AllocAligned((long)rank * inD), a = LoraAdapter.AllocAligned((long)outD * rank);
            s.B.CopyTo(new Span<float>((void*)b, s.B.Length));
            s.A.CopyTo(new Span<float>((void*)a, s.A.Length));
            adapter.AddLayerWeights(s.Layer, $"mlp.experts.{s.Expert}.{s.Kind}", new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: inD, OutputDim: outD));
        }
        return adapter;
    }

    /// <summary>Deterministic shuffle: the same permutation every run, and not the identity (so slot != expert).</summary>
    private static int[] Shuffled(IEnumerable<int> src, int seed)
    {
        var a = src.ToArray();
        var rng = new Random(seed);
        for (int i = a.Length - 1; i > 0; i--) { int j = rng.Next(i + 1); (a[i], a[j]) = (a[j], a[i]); }
        return a;
    }

    private static ModelConfig Config() => new()
    {
        Architecture = Architecture.Mixtral, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = Inter, NumLayers = Layers,
        NumAttentionHeads = Heads, NumKvHeads = Heads, HeadDim = HeadDim, MaxSequenceLength = 32,
        AttentionType = AttentionType.GQA, PositionEncodingType = PositionEncodingType.RoPE,
        RoPEConfig = new RoPEConfig(Theta: 1_000_000.0f, DimensionCount: HeadDim, Type: RoPEType.Norm),
        ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm, NormEpsilon = 1e-5f, TiedEmbeddings = false,
        Moe = new MoeConfig { NumExperts = Experts, NumExpertsPerTok = TopK, MoeIntermediateSize = Inter },
        ChatTemplate = null,
    };

    private static void AddRand(SafetensorsFixtureBuilder b, string name, int[] shape, float amp, int seed, float center = 0f, float jitter = 0f)
    {
        long n = 1; foreach (int d in shape) n *= d;
        var v = new float[n];
        for (long i = 0; i < n; i++) v[i] = jitter > 0f ? center + jitter * Hash(seed, i) : amp * Hash(seed, i);
        b.AddFloat32(name, shape, v);
    }

    /// <summary>Writes the Mixtral-convention fixture; <paramref name="merge"/> folds an adapter into the expert weights (gate = w1, down = w2, up = w3): <c>W += (alpha / rank) A B</c>.</summary>
    private string WriteFixture(string file, IReadOnlyList<Site>? merge = null, int rank = Rank, float alpha = Alpha)
    {
        string path = Path.Combine(_scratch, file);
        var byKey = merge?.ToDictionary(s => (s.Layer, s.Expert, s.Kind));
        var b = new SafetensorsFixtureBuilder();
        AddRand(b, "model.embed_tokens.weight", [Vocab, Hidden], 0.5f, 1);
        AddRand(b, "model.norm.weight", [Hidden], 1f, 2, center: 1f, jitter: 0.05f);
        AddRand(b, "lm_head.weight", [Vocab, Hidden], 0.5f, 3);
        for (int l = 0; l < Layers; l++)
        {
            int s = 1000 * (l + 1);
            string p = $"model.layers.{l}";
            AddRand(b, $"{p}.input_layernorm.weight", [Hidden], 0f, s, center: 1f, jitter: 0.05f);
            AddRand(b, $"{p}.post_attention_layernorm.weight", [Hidden], 0f, s + 1, center: 1f, jitter: 0.05f);
            AddRand(b, $"{p}.self_attn.q_proj.weight", [Heads * HeadDim, Hidden], 0.2f, s + 2);
            AddRand(b, $"{p}.self_attn.k_proj.weight", [Heads * HeadDim, Hidden], 0.2f, s + 3);
            AddRand(b, $"{p}.self_attn.v_proj.weight", [Heads * HeadDim, Hidden], 0.2f, s + 4);
            AddRand(b, $"{p}.self_attn.o_proj.weight", [Hidden, Heads * HeadDim], 0.2f, s + 5);
            AddRand(b, $"{p}.block_sparse_moe.gate.weight", [Experts, Hidden], 0.5f, s + 6);
            for (int e = 0; e < Experts; e++)
            {
                foreach (var (name, kind, shape, seedOff) in new[]
                {
                    ("w1", "gate_proj", new[] { Inter, Hidden }, 10), ("w2", "down_proj", new[] { Hidden, Inter }, 11), ("w3", "up_proj", new[] { Inter, Hidden }, 12),
                })
                {
                    long n = (long)shape[0] * shape[1];
                    var w = new float[n];
                    for (long i = 0; i < n; i++) w[i] = 0.2f * Hash(s + seedOff + e * 3, i);
                    if (byKey is not null && byKey.TryGetValue((l, e, kind), out var site))
                    {
                        int outD = shape[0], inD = shape[1];
                        float scale = alpha / rank;
                        for (int o = 0; o < outD; o++)
                            for (int i = 0; i < inD; i++)
                            {
                                float d = 0;
                                for (int r = 0; r < rank; r++) d += site.A[o * rank + r] * site.B[r * inD + i];
                                w[o * inD + i] += scale * d;
                            }
                    }
                    b.AddFloat32($"{p}.block_sparse_moe.experts.{e}.{name}.weight", shape, w);
                }
            }
        }
        b.WriteTo(path);
        return path;
    }

    private static unsafe float[] Copy(ITensor t)
    {
        int n = checked(t.Shape[0] * t.Shape[1]);
        var f = new float[n];
        new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(f);
        return f;
    }

    private static float[] Run(VulkanTransformerModel m, ILoraAdapter? adapter, int n = 16)
    {
        int[] pos = Enumerable.Range(0, n).ToArray();
        using ITensor t = m.Forward(Tok.AsSpan(0, n), pos, -1, null, adapter);
        return Copy(t);
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    private VulkanTransformerModel Load(string path, string spv)
    {
        var sf = SafetensorsFile.Open(path);
        _files.Add(sf);
        return VulkanTransformerModel.LoadFromSafetensors(sf, Config(), spv);
    }

    /// <summary>Adapter vs the same adapter merged into the weights (and vs base, so the adapter's effect is large against the tolerance).</summary>
    private void AssertMatchesMerged(IReadOnlyList<Site> sites, string tag)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string basePath = WriteFixture($"{tag}-base.safetensors"), mergedPath = WriteFixture($"{tag}-merged.safetensors", sites);
        float[] merged, baseline, withAdapter;
        using (var m = Load(mergedPath, spv)) merged = Run(m, null);
        using (var m = Load(basePath, spv))
        using (var adapter = ToAdapter(tag, sites))
        {
            baseline = Run(m, null);
            withAdapter = Run(m, adapter);
        }
        float effect = MaxDiff(merged, baseline);
        // The fixture must tell gate from up: the same factors merged onto the OTHER projection give clearly different logits (else a gate<->up swap in the host could not be seen).
        var swapped = sites.Select(x => x with { Kind = x.Kind switch { "gate_proj" => "up_proj", "up_proj" => "gate_proj", _ => x.Kind } }).ToList();
        float[] swappedMerged;
        using (var m = Load(WriteFixture($"{tag}-swapped.safetensors", swapped), spv)) swappedMerged = Run(m, null);
        Assert.True(MaxDiff(merged, swappedMerged) > 5 * MergeTol, $"{tag}: a gate<->up swap changes the logits by only {MaxDiff(merged, swappedMerged):E2}; the fixture cannot detect it");
        Assert.True(effect > 10 * MergeTol, $"{tag}: the adapter's effect {effect:E2} is not large against the tolerance {MergeTol:E1}");
        float diff = MaxDiff(merged, withAdapter);
        Assert.True(diff <= MergeTol, $"{tag}: adapter vs merged-weights oracle max|diff| = {diff:E3} (> {MergeTol:E1}; effect {effect:E2})");
    }

    /// <summary>
    /// 256 experts, all three projections of every one adapted on both layers, entries inserted in a shuffled order. Public API only: against the per-expert implementation this throws
    /// <c>DescriptorSetCache overflow</c> on the second adapted layer (1536 sets for a 1024-set cache).
    /// </summary>
    [SkippableFact]
    public void AllExpertsAdapted_BothLayers_MatchesTheMergedWeightsOracle()
    {
        var all = Shuffled(Enumerable.Range(0, Experts), 5);
        AssertMatchesMerged(BuildSites([0, 1], _ => all, seed: 11), "all");
    }

    /// <summary>
    /// A sparse, shuffled subset that differs per layer (so <c>slot != expert</c>, <c>numExperts != adapted count</c>, unadapted experts sit between adapted ones and rows routed to them must be
    /// untouched). A model that adapts every expert in index order makes the slot table the identity and hides all of that.
    /// </summary>
    [SkippableFact]
    public void SparseShuffledSubset_DifferentPerLayer_MatchesTheMergedWeightsOracle()
    {
        var l0 = Shuffled(Enumerable.Range(0, Experts).Where(e => e % 3 == 0), 7);
        var l1 = Shuffled(Enumerable.Range(0, Experts).Where(e => e % 5 != 0 && e < 200), 9);
        AssertMatchesMerged(BuildSites([0, 1], l => l == 0 ? l0 : l1, seed: 23), "sparse");
    }

    /// <summary>
    /// #2219 (with #2140's packed experts on the dense host): every packed expert group the dense host staged is read (<c>GetExperts</c>) by a 16-token forward AND, on its own,
    /// by a one-token forward (red arm: <c>VulkanLoraReadTracking.AssertRedArm</c>).
    /// </summary>
    [SkippableFact]
    public void EveryStagedPackedExpertGroup_IsReadByEachForward()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = WriteFixture("reads.safetensors");
        using var adapter = ToAdapter("reads", BuildSites([0, 1], _ => Shuffled(Enumerable.Range(0, Experts), 5), seed: 11));
        using var tracker = new DotLLM.Tests.Unit.Vulkan.Lora.VulkanLoraReadTracking(_out.WriteLine);
        {
            using var m = Load(path, spv);
            Run(m, adapter);
            tracker.Check("16-token forward");
            Run(m, adapter, n: 1);
            tracker.Check("1-token forward");
        }
        tracker.AssertRedArm();
    }

    /// <summary>Seam test: one packed dispatch per (layer, projection) however many experts are adapted, and the descriptor caches stay bounded by the sites, not by the experts.</summary>
    [SkippableFact]
    public void ManyExperts_RecordOnePackedDispatchPerLayerProjection()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = WriteFixture("seam.safetensors");
        var sites = BuildSites([0, 1], _ => Shuffled(Enumerable.Range(0, Experts), 5), seed: 11);
        using var m = Load(path, spv);
        using var adapter = ToAdapter("seam", sites);
        Run(m, adapter);
        Assert.Equal(Layers * 3, m.LoraExpertDispatches);
        Assert.True(m.LoraCachedSets <= Layers * 3, $"cached sets {m.LoraCachedSets} should be bounded by (layer, projection) groups, not by experts");
        Run(m, adapter);
        Assert.Equal(2 * Layers * 3, m.LoraExpertDispatches);
    }

    /// <summary>A, then B, then A on ONE model: each result equals a fresh-model run, and an adapter switch leaves only the new adapter's descriptor sets (the caches never evict).</summary>
    [SkippableFact]
    public void AdapterSwitch_EachAdapterMatchesAFreshModel_AndTheCachesAreReset()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = WriteFixture("switch.safetensors");
        using var a = ToAdapter("A", BuildSites([0, 1], _ => Shuffled(Enumerable.Range(0, Experts), 5), seed: 11));
        using var b = ToAdapter("B", BuildSites([0], _ => Shuffled(Enumerable.Range(0, Experts).Where(e => e % 2 == 0), 3), seed: 41));
        float[] fa, fb; int setsA, setsB;
        using (var m = Load(path, spv)) { fa = Run(m, a); setsA = m.LoraCachedSets; }
        using (var m = Load(path, spv)) { fb = Run(m, b); setsB = m.LoraCachedSets; }
        Assert.NotEqual(setsA, setsB);
        using var model = Load(path, spv);
        float[] a1 = Run(model, a); Assert.Equal(setsA, model.LoraCachedSets);
        float[] b1 = Run(model, b); Assert.Equal(setsB, model.LoraCachedSets);
        float[] a2 = Run(model, a); Assert.Equal(setsA, model.LoraCachedSets);
        Assert.Equal(2, model.LoraCacheSwitchResets);
        Assert.True(MaxDiff(a1, fa) < 1e-4f && MaxDiff(b1, fb) < 1e-4f && MaxDiff(a2, fa) < 1e-4f, "an adapter's output after a switch differs from a fresh model's");
        Assert.True(MaxDiff(a1, b1) > 10 * MergeTol);
    }

    /// <summary>Mutant: the host drops every expert delta; the adapter is then silently the base model and the oracle comparison must fail (so the oracle tests can fail).</summary>
    [SkippableFact]
    public void Mutant_SkipExperts_FailsTheMergedOracle()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var sites = BuildSites([0, 1], _ => Shuffled(Enumerable.Range(0, Experts).Where(e => e % 3 == 0), 7), seed: 23);
        string basePath = WriteFixture("mut-base.safetensors"), mergedPath = WriteFixture("mut-merged.safetensors", sites);
        float[] merged;
        using (var m = Load(mergedPath, spv)) merged = Run(m, null);
        using var model = Load(basePath, spv);
        using var adapter = ToAdapter("mut", sites);
        model.LoraMutExperts = VulkanTransformerModel.LoraMutantMoe.SkipExperts;
        Assert.True(MaxDiff(merged, Run(model, adapter)) > 5 * MergeTol, "the skip-experts mutant survived the merged-weights oracle");
    }
}
