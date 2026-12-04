using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.Lora;
using DotLLM.Tests.Unit.Models.SafeTensors;
using DotLLM.Vulkan;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// No LoRA rank cap on any Vulkan host (#2143): the dense <see cref="VulkanTransformerModel"/> (token sites q/k/v/o AND the packed routed experts), the Qwen3.5 dense hybrid and the Qwen3.5 MoE
/// hybrid, at ranks 1, 32, 33, 64 and 128 (and an odd 97), with the CPU model as the reference (the qwen35moe host against the adapter MERGED into an identical Vulkan model, the tight oracle of its
/// own suite). Those cross-backend tolerances are noise-aware and cannot see one dropped rank, so every case also runs the SAME-BACKEND arms on the Vulkan host (#2143 review): the adapter
/// zero-padded to twice its rank (alpha / rank kept) must equal the adapter to ~1e-6, and above rank 32 the rank-32 truncation must differ by far more than that, so a cap or a short tmp
/// stride cannot pass. <c>LoraAnyRankHarnessCpuTests</c> runs the same arms on the CPU reference.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanLoraAnyRankHostTests : IDisposable
{
    public static readonly int[] Ranks = [1, 32, 33, 64, 97, 128];
    public static IEnumerable<object[]> RankCases() => Ranks.Select(r => new object[] { r });

    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-anyrank-{Guid.NewGuid():N}");
    private readonly List<SafetensorsFile> _files = new();
    public VulkanLoraAnyRankHostTests() => Directory.CreateDirectory(_scratch);
    public void Dispose()
    {
        foreach (var f in _files) f.Dispose();
        try { Directory.Delete(_scratch, true); } catch { /* best-effort */ }
    }

    internal static float Hash(int seed, long i) => MathF.Sin(0.61803398875f * (i + 1) + seed * 0.37f);
    internal static unsafe float[] Copy(ITensor t) { int n = checked((int)t.Shape.ElementCount); var f = new float[n]; new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(f); return f; }
    internal static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    /// <summary>Host factors of one site: B [rank, in], A [out, rank] row-major, F16-representable (what the Vulkan model stores by default).</summary>
    internal sealed record SiteF(int Layer, string Proj, int In, int Out, float[] B, float[] A);

    internal static List<SiteF> MakeSites(IEnumerable<(int Layer, string Proj, int In, int Out)> sites, int rank, int seed, float amp)
    {
        var list = new List<SiteF>();
        foreach (var (layer, proj, inD, outD) in sites)
        {
            int s = seed + layer * 1009 + proj.Aggregate(17, (h, c) => h * 31 + c);
            var b = new float[rank * inD]; for (int i = 0; i < b.Length; i++) b[i] = (float)(Half)(amp * Hash(s, i));
            var a = new float[outD * rank]; for (int i = 0; i < a.Length; i++) a[i] = (float)(Half)(amp * Hash(s + 17, i));
            list.Add(new SiteF(layer, proj, inD, outD, b, a));
        }
        return list;
    }

    /// <summary>
    /// The adapter over <paramref name="sites"/> (rank <paramref name="rank"/>, alpha <paramref name="alpha"/>): its first <paramref name="keep"/> ranks (a truncation) zero-padded to
    /// <paramref name="padTo"/> stored ranks (0 = none). Alpha is scaled with the stored rank, so alpha / rank (the scale) is the same in every arm.
    /// </summary>
    internal static LoraAdapter ToAdapter(string name, IReadOnlyList<SiteF> sites, int rank, float alpha, int keep = int.MaxValue, int padTo = 0)
    {
        int live = Math.Min(rank, keep), r = Math.Max(live, padTo);
        var adapter = new LoraAdapter(name, r, alpha * r / rank, ["fixture"]);
        foreach (var s in sites)
        {
            nint b = LoraAdapter.AllocAligned((long)r * s.In), a = LoraAdapter.AllocAligned((long)s.Out * r);
            for (int k = 0; k < r; k++) for (int i = 0; i < s.In; i++) ((float*)b)[k * s.In + i] = k < live ? s.B[k * s.In + i] : 0f;   // the first rows of B, then zero rows
            for (int m = 0; m < s.Out; m++) for (int k = 0; k < r; k++) ((float*)a)[m * r + k] = k < live ? s.A[m * rank + k] : 0f;       // the first columns of A, then zero columns
            adapter.AddLayerWeights(s.Layer, s.Proj, new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: s.In, OutputDim: s.Out));
        }
        return adapter;
    }

    /// <summary>
    /// The same-backend check (#2143 review): the adapter zero-padded to twice its rank must give the adapter's own logits (to ~1e-6: the padded terms are exact zeros on every kernel), and
    /// above rank 32 its rank-32 truncation must differ by far more than that. Cross-backend tolerances are noise-aware and cannot see one dropped rank; this can.
    /// </summary>
    private static string AssertSameBackendArms(int rank, float[] full, float[] padded, float[]? truncated32, string who)
    {
        float padDiff = MaxDiff(full, padded);
        string m = $"{who} rank {rank}: same-backend padded-to-{2 * rank} {padDiff:E3}";
        if (truncated32 is not null)
        {
            float trunc = MaxDiff(full, truncated32);
            m += $", rank-32 truncation {trunc:E3}";
            Assert.True(trunc > 50f * Math.Max(padDiff, 1e-6f), m + " (the truncation is not clearly different: a rank cap would pass)");
        }
        Assert.True(padDiff <= 1e-5f, m + " (zero-padding the rank changed the result)");
        return m;
    }

    // ───────────────────────── dense host: Mixtral-convention MoE (token sites + packed experts) ─────────────────────────

    internal const int H = 16, Layers = 2, Heads = 2, HD = 8, V = 8, Inter = 24, E = 4, TopK = 2;

    internal static ModelConfig MixtralConfig() => new()
    {
        Architecture = Architecture.Mixtral, VocabSize = V, HiddenSize = H, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads, HeadDim = HD,
        MaxSequenceLength = 16, AttentionType = AttentionType.GQA, PositionEncodingType = PositionEncodingType.RoPE,
        RoPEConfig = new RoPEConfig(Theta: 1_000_000.0f, DimensionCount: HD, Type: RoPEType.Norm), ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm,
        NormEpsilon = 1e-5f, TiedEmbeddings = false, Moe = new MoeConfig { NumExperts = E, NumExpertsPerTok = TopK, MoeIntermediateSize = Inter }, ChatTemplate = null,
    };

    private string WriteMixtral() => WriteMixtral(_scratch);

    internal static string WriteMixtral(string dir)
    {
        string path = Path.Combine(dir, $"mixtral-{Guid.NewGuid():N}.safetensors");
        var b = new SafetensorsFixtureBuilder();
        void Add(string name, int[] shape, float amp, int seed, float center = 0f, float jitter = 0f)
        {
            long n = 1; foreach (int d in shape) n *= d;
            var v = new float[n];
            for (long i = 0; i < n; i++) v[i] = jitter > 0 ? center + jitter * Hash(seed, i) : amp * Hash(seed, i);
            b.AddFloat32(name, shape, v);
        }
        Add("model.embed_tokens.weight", [V, H], 0.3f, 1);
        Add("model.norm.weight", [H], 1f, 2, 1f, 0.05f);
        Add("lm_head.weight", [V, H], 0.3f, 3);
        for (int l = 0; l < Layers; l++)
        {
            int s = 100 * (l + 1); string p = $"model.layers.{l}";
            Add($"{p}.input_layernorm.weight", [H], 0, s, 1f, 0.05f);
            Add($"{p}.post_attention_layernorm.weight", [H], 0, s + 1, 1f, 0.05f);
            Add($"{p}.self_attn.q_proj.weight", [Heads * HD, H], 0.2f, s + 2);
            Add($"{p}.self_attn.k_proj.weight", [Heads * HD, H], 0.2f, s + 3);
            Add($"{p}.self_attn.v_proj.weight", [Heads * HD, H], 0.2f, s + 4);
            Add($"{p}.self_attn.o_proj.weight", [H, Heads * HD], 0.2f, s + 5);
            Add($"{p}.block_sparse_moe.gate.weight", [E, H], 0.3f, s + 6);
            for (int e = 0; e < E; e++)
            {
                Add($"{p}.block_sparse_moe.experts.{e}.w1.weight", [Inter, H], 0.2f, s + 10 + e * 3);
                Add($"{p}.block_sparse_moe.experts.{e}.w2.weight", [H, Inter], 0.2f, s + 11 + e * 3);
                Add($"{p}.block_sparse_moe.experts.{e}.w3.weight", [Inter, H], 0.2f, s + 12 + e * 3);
            }
        }
        b.WriteTo(path);
        return path;
    }

    internal static IEnumerable<(int, string, int, int)> DenseSites()
    {
        for (int l = 0; l < Layers; l++)
        {
            yield return (l, "q_proj", H, Heads * HD); yield return (l, "k_proj", H, Heads * HD); yield return (l, "v_proj", H, Heads * HD); yield return (l, "o_proj", Heads * HD, H);
            for (int e = 0; e < E; e++)
            {
                yield return (l, $"mlp.experts.{e}.gate_proj", H, Inter); yield return (l, $"mlp.experts.{e}.up_proj", H, Inter); yield return (l, $"mlp.experts.{e}.down_proj", Inter, H);
            }
        }
    }

    internal static readonly int[] DenseIds = [0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 7];

    /// <summary>The dense host fixture's adapter sites at <paramref name="rank"/> (amp ~ r^-1/4 keeps the weight delta ~ amp^2 sqrt(r) rank-independent).</summary>
    internal static List<SiteF> DenseAdapterSites(int rank) => MakeSites(DenseSites(), rank, seed: 2143, amp: 0.35f / MathF.Pow(rank, 0.25f));

    /// <summary>The CPU dense host's LAST row for <paramref name="adapter"/> (the Vulkan dense host returns the last row only).</summary>
    internal static float[] CpuDenseLastRow(string path, ILoraAdapter? adapter)
    {
        using var sf = SafetensorsFile.Open(path);
        using var m = TransformerModel.LoadFromSafetensors(sf, MixtralConfig());
        using ITensor t = m.Forward(DenseIds, Enumerable.Range(0, DenseIds.Length).ToArray(), -1, null, adapter);
        return Copy(t)[^V..];
    }

    /// <summary>
    /// The dense Vulkan host (q/k/v/o through the fused token-site kernel, every expert through the packed kernel) equals the CPU model at every rank (cross-backend, noise-aware), and on the
    /// Vulkan host itself the zero-padded adapter equals the adapter while its rank-32 truncation does not (same-backend, sharp).
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(RankCases))]
    public void DenseHost_TokenSitesAndPackedExperts_AnyRank_MatchTheCpuModel(int rank)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = WriteMixtral();
        var cfg = MixtralConfig();
        int[] ids = DenseIds, pos = Enumerable.Range(0, ids.Length).ToArray();
        var sites = DenseAdapterSites(rank);
        float alpha = 2f * rank;   // scale 2 at every rank

        using var ad = ToAdapter("r", sites, rank, alpha);
        using var adPad = ToAdapter("pad", sites, rank, alpha, padTo: 2 * rank);
        using var ad32 = rank > 32 ? ToAdapter("r32", sites, rank, alpha, keep: 32) : null;
        float[] cpuBase = CpuDenseLastRow(path, null), cpu = CpuDenseLastRow(path, ad);
        float[] vkBase, vk, vkPad, vk32 = [];
        using (var sf = SafetensorsFile.Open(path))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, cfg, spv))
        {
            using (ITensor t = m.Forward(ids, pos, -1, null, null)) vkBase = Copy(t);
            using (ITensor t = m.Forward(ids, pos, -1, null, ad)) vk = Copy(t);
            using (ITensor t = m.Forward(ids, pos, -1, null, adPad)) vkPad = Copy(t);
            if (ad32 is not null) { using ITensor t = m.Forward(ids, pos, -1, null, ad32); vk32 = Copy(t); }
        }
        Assert.Equal(V, vk.Length);   // the Vulkan dense host returns the last row only
        float effect = MaxDiff(cpuBase, cpu);
        Assert.True(effect > 0.02f, $"rank {rank}: the adapter barely moves the CPU logits ({effect:E2})");
        string same = AssertSameBackendArms(rank, vk, vkPad, ad32 is null ? null : vk32, "Vulkan dense host");
        float tol = 5e-3f + 0.005f * effect;
        string m2 = $"{same}; base CPU vs Vulkan {MaxDiff(cpuBase, vkBase):E3}; adapter CPU vs Vulkan {MaxDiff(cpu, vk):E3} (tol {tol:E2}, effect {effect:E3})";
        Console.WriteLine(m2);
        Assert.True(MaxDiff(cpuBase, vkBase) < 5e-3f, m2);
        Assert.True(MaxDiff(cpu, vk) < tol, m2);
    }

    /// <summary>
    /// A packed expert group split across several buffers (#2143: a group past <c>maxStorageBufferRange</c>; forced here with <see cref="VulkanLoraAdapter.PackedRangeOverride"/> to one expert per
    /// buffer) gives the same logits, bit for bit, as one buffer per group (each routed row is touched by exactly one dispatch), with one dispatch per buffer.
    /// </summary>
    [SkippableFact]
    public void DenseHost_PackedExpertsSplitAcrossBuffers_IsBitIdentical()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        const int rank = 33;
        string path = WriteMixtral();
        var cfg = MixtralConfig();
        int[] ids = DenseIds, pos = Enumerable.Range(0, ids.Length).ToArray();
        var sites = DenseAdapterSites(rank);
        (float[] Logits, long Dispatches) Run(ulong? range)
        {
            using var ad = ToAdapter("r", sites, rank, 2f * rank);   // a fresh adapter per run: the upload (and its split) is cached per adapter instance
            using var sf = SafetensorsFile.Open(path);
            using var m = VulkanTransformerModel.LoadFromSafetensors(sf, cfg, spv);
            VulkanLoraAdapter.PackedRangeOverride = range;
            try
            {
                using ITensor t = m.Forward(ids, pos, -1, null, ad);
                return (Copy(t), m.LoraExpertDispatches);
            }
            finally { VulkanLoraAdapter.PackedRangeOverride = null; }
        }
        var whole = Run(null);
        ulong oneExpert = (ulong)(Math.Max((long)rank * H, (long)Inter * rank) * sizeof(float)) + 4;   // F32 factors on the dense host: exactly one expert per buffer
        var split = Run(oneExpert);
        Console.WriteLine($"packed split: dispatches {whole.Dispatches} -> {split.Dispatches}, max diff {MaxDiff(whole.Logits, split.Logits):E3}");
        Assert.Equal(whole.Dispatches * E, split.Dispatches);
        Assert.Equal(whole.Logits.Select(BitConverter.SingleToInt32Bits), split.Logits.Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>
    /// #2131 review: the adapter-upload cache never evicted, so with upload admission an accumulating cache turned into hard refusals. Under memory pressure (admission seam: only
    /// room for one adapter's upload beside the reserve) a second adapter's upload evicts the least recently used one; both adapters still give their own logits (the first is
    /// re-uploaded on its next use, and the descriptor caches are dropped when the cache epoch moves).
    /// </summary>
    [SkippableFact]
    public void DenseHost_UploadCache_EvictsTheLeastRecentlyUsedUnderPressure()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = WriteMixtral();
        var cfg = MixtralConfig();
        int[] ids = DenseIds, pos = Enumerable.Range(0, ids.Length).ToArray();
        using var a = ToAdapter("a", DenseAdapterSites(8), 8, 16f);
        using var b = ToAdapter("b", MakeSites(DenseSites(), 8, seed: 77, amp: 0.2f), 8, 16f);
        float[] Run(VulkanTransformerModel m, ILoraAdapter ad) { using ITensor t = m.Forward(ids, pos, -1, null, ad); return Copy(t); }
        float[] refA, refB;
        using (var sf = SafetensorsFile.Open(path))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, cfg, spv)) { refA = Run(m, a); refB = Run(m, b); }

        using var sf2 = SafetensorsFile.Open(path);
        using var m2 = VulkanTransformerModel.LoadFromSafetensors(sf2, cfg, spv);
        var cache = m2.LoraUploadCacheForTests;
        float[] gotA = Run(m2, a);
        long oneUpload = VulkanLoraAdapter.PlannedDeviceBytes(b, VulkanLoraAdapter.FactorFormat.F32, packExperts: true, uint.MaxValue);
        long reserve = DotLLM.Core.Configuration.DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DotLLM.Core.Configuration.DeviceMemoryBudget.ReserveEnvVar));
        // Free memory as admission sees it: room for one upload only until something is evicted, then room for it.
        VulkanLoraAdmission.FreeBytesOverride = () => reserve + (cache.Evictions > 0 ? 2 * oneUpload : oneUpload / 2);
        float[] gotB;
        try { gotB = Run(m2, b); }
        finally { VulkanLoraAdmission.FreeBytesOverride = null; }
        Assert.Equal(1, cache.Evictions);
        Assert.Equal(1, cache.Count);
        float[] gotA2 = Run(m2, a);   // re-uploaded
        Console.WriteLine($"upload cache: evictions {cache.Evictions}, one upload {oneUpload} B; a {MaxDiff(refA, gotA):E3}, b {MaxDiff(refB, gotB):E3}, a again {MaxDiff(refA, gotA2):E3}");
        Assert.Equal(refA.Select(BitConverter.SingleToInt32Bits), gotA.Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(refB.Select(BitConverter.SingleToInt32Bits), gotB.Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(refA.Select(BitConverter.SingleToInt32Bits), gotA2.Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>
    /// The qwen35moe twin of the packed-split test (#2131 review), with the host's default F16 factors: one expert per buffer (forced by <see cref="VulkanLoraAdapter.PackedRangeOverride"/>)
    /// gives the same logits, bit for bit, as one buffer per group, with one dispatch per buffer.
    /// </summary>
    [SkippableFact]
    public void Qwen35MoeHost_PackedExpertsSplitAcrossBuffers_F16_IsBitIdentical()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        const int rank = 33;
        using var fx = Fx.Build(5);
        (float[] Logits, long Dispatches) Run(ulong? range)
        {
            using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank, 2f * rank, amplitude: 0.18f / MathF.Pow(rank, 0.25f), narrowToF16: true);
            using var device = VulkanDevice.Create();
            using var m = VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(device, fx.Config, fx.Layers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.F32,
                Fx.VocabSize, Fx.Hidden, fx.TokenEmbedPtr, QuantizationType.F32, spv, 0);
            m.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F16;
            VulkanLoraAdapter.PackedRangeOverride = range;
            try
            {
                using var kv = m.CreateKvCache(Fx.MaxSeqLen);
                using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
                return (Copy(p), m.LoraExpertDispatches);
            }
            finally { VulkanLoraAdapter.PackedRangeOverride = null; }
        }
        var whole = Run(null);
        // F16 factors: the largest expert factor is max(rank x in, out x rank) halves; + 4 bytes of word padding = exactly one expert per buffer.
        int maxElems = Math.Max(rank * Fx.Hidden, Math.Max(Fx.MoeInter * rank, rank * Fx.MoeInter));
        var split = Run((ulong)(maxElems * sizeof(ushort)) + 4);
        Console.WriteLine($"qwen35moe packed split (F16): dispatches {whole.Dispatches} -> {split.Dispatches}, max diff {MaxDiff(whole.Logits, split.Logits):E3}");
        Assert.True(split.Dispatches > whole.Dispatches, "the split never happened");
        Assert.Equal(whole.Logits.Select(BitConverter.SingleToInt32Bits), split.Logits.Select(BitConverter.SingleToInt32Bits));
    }

    // ───────────────────────── Qwen3.5 dense hybrid (Bonsai) vs the CPU dense hybrid ─────────────────────────

    internal const int HybridHidden = 256, HybridVocab = 8, HybridKvHeads = 2, HybridHeadDim = 64, HybridMaxSeq = 16;
    internal static readonly int[] HybridIds = [3, 1, 4], HybridPos = [0, 1, 2];

    internal static IEnumerable<(int, string, int, int)> HybridSites(VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture fx)
    {
        for (int l = 0; l < fx.DenseLayers.Length; l++)
        {
            var lw = fx.DenseLayers[l];
            if (lw.Gdn is { } g)
            {
                yield return (l, "in_proj_qkv", g.QkvInputDim, g.QkvOutputDim); yield return (l, "in_proj_z", g.GateInputDim, g.GateOutputDim);
                yield return (l, "in_proj_a", g.AlphaInputDim, g.AlphaOutputDim); yield return (l, "in_proj_b", g.BetaInputDim, g.BetaOutputDim);
                yield return (l, "out_proj", g.OutInputDim, g.OutOutputDim);
            }
            if (lw.FullAttn is { } a)
            {
                yield return (l, "q_proj", a.QInputDim, a.QOutputDim); yield return (l, "k_proj", a.KInputDim, a.KOutputDim);
                yield return (l, "v_proj", a.VInputDim, a.VOutputDim); yield return (l, "o_proj", a.OInputDim, a.OOutputDim);
            }
            yield return (l, "gate_proj", lw.GateInputDim, lw.GateOutputDim); yield return (l, "up_proj", lw.UpInputDim, lw.UpOutputDim); yield return (l, "down_proj", lw.DownInputDim, lw.DownOutputDim);
        }
    }

    /// <summary>The dense hybrid fixture's adapter sites at <paramref name="rank"/>.</summary>
    internal static List<SiteF> HybridAdapterSites(VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture fx, int rank) => MakeSites(HybridSites(fx), rank, seed: 31, amp: 0.12f / MathF.Pow(rank, 0.25f));

    /// <summary>The CPU dense hybrid (Q4_0 projections) on the fixture.</summary>
    internal static float[] CpuHybrid(VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture fx, ILoraAdapter? ad)
    {
        using var m = Qwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.Q4_0, HybridVocab, HybridHidden);
        using var kv = new SimpleKvCache(m.AttentionLayerCount, HybridKvHeads, HybridHeadDim, HybridMaxSeq);
        using ITensor t = m.Forward(HybridIds, HybridPos, -1, kv, ad);
        return Copy(t);
    }

    /// <summary>
    /// The Vulkan dense hybrid vs the CPU dense hybrid on Q4_0 projections: the two bases are measured against each other (asserted and printed: the cross-backend tolerance assumes they
    /// differ by kernel arithmetic only), the ADAPTER's effect (adapted minus base, per backend) is compared across backends, and the same-backend padded / truncated arms are checked on Vulkan.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(RankCases))]
    public void DenseHybrid_AnyRank_AdapterEffectMatchesTheCpuModel(int rank)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Skip.If(!VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled, "DOTLLM_VK_Q4_0_NATIVE=0");
        using var fx = VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture.Build(seed: 2143, QuantizationType.Q4_0);
        var sites = HybridAdapterSites(fx, rank);
        float alpha = 2f * rank;

        float[] Vk(ILoraAdapter? ad)
        {
            using var device = VulkanDevice.Create();
            using var m = VulkanQwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(device, fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.Q4_0,
                HybridVocab, HybridHidden, fx.TokenEmbedPtr, QuantizationType.F32, spv);
            using var kv = m.CreateKvCache(HybridMaxSeq);
            using ITensor t = m.Forward(HybridIds, HybridPos, -1, kv, ad);
            return Copy(t);
        }
        using var adapter = ToAdapter("r", sites, rank, alpha);
        using var adPad = ToAdapter("pad", sites, rank, alpha, padTo: 2 * rank);
        using var ad32 = rank > 32 ? ToAdapter("r32", sites, rank, alpha, keep: 32) : null;
        float[] cpuBase = CpuHybrid(fx, null), cpuAd = CpuHybrid(fx, adapter), vkBase = Vk(null), vkAd = Vk(adapter), vkPad = Vk(adPad);
        float[]? vk32 = ad32 is null ? null : Vk(ad32);
        float[] eCpu = cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray(), eVk = vkAd.Zip(vkBase, (a, b) => a - b).ToArray();
        float effect = eCpu.Max(MathF.Abs), baseDiff = MaxDiff(cpuBase, vkBase), baseMax = cpuBase.Max(MathF.Abs);
        Assert.True(effect > 0.02f, $"rank {rank}: the adapter barely moves the CPU logits ({effect:E2})");
        string same = AssertSameBackendArms(rank, vkAd, vkPad, vk32, "Vulkan dense hybrid");
        float tol = 0.12f * effect + 3e-3f;
        string m2 = $"{same}; base CPU vs Vulkan {baseDiff:E3} (max |logit| {baseMax:E3}); adapter effect CPU vs Vulkan {MaxDiff(eCpu, eVk):E3} (effect {effect:E3}, tol {tol:E2})";
        Console.WriteLine(m2);
        // The bases are the same Q4_0 weights; they differ only by kernel arithmetic (activation quantisation, reduction order). Bound it, so the effect tolerance below is not hiding a base bug.
        Assert.True(baseDiff < 0.05f * baseMax + 5e-3f, m2 + " (the two base models disagree)");
        Assert.True(MaxDiff(eCpu, eVk) < tol, m2);
    }

    // ───────────────────────── Qwen3.5 MoE hybrid: experts (packed), GDN, attention, shared expert, vs the merged oracle ─────────────────────────

    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    private static float[] Gpu(Fx fx, string spv, ILoraAdapter? adapter, bool? tmpBf16 = null)
    {
        using var device = VulkanDevice.Create();
        using var m = VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(device, fx.Config, fx.Layers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.F32,
            Fx.VocabSize, Fx.Hidden, fx.TokenEmbedPtr, QuantizationType.F32, spv, 0);
        m.LoraTmpBf16Override = tmpBf16;   // null = the host's default (BF16 since #2126)
        using var kv = m.CreateKvCache(Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        return Copy(p);
    }

    /// <summary>
    /// Every site of the qwen35moe host (experts through the packed kernel, the rest through the fused token-site kernel) at every rank vs the adapter merged into an identical Vulkan model,
    /// plus the same-backend padded / truncated arms of the runtime adapter.
    /// <para>
    /// The adapter is the one whose router top-k gap is asserted on the CPU at every rank here (<c>LoraAnyRankRouterMarginTests.VulkanQwen35MoeFixture_HasNoRouterNearTie</c>,
    /// >= 0.015). The former default seed had a gap of 8.3e-6 at rank 128: once the stage-1 tmp became BF16 by default (#2126) the runtime arm picked a different expert there
    /// (3.5e-1 on the Radeon 8060S at a58aa79b) while every other rank stayed at 2e-3..7e-3. Two runtime arms are compared with the merged weights: the default tmp (BF16) at the
    /// tolerance a 2^-9 relative tmp allows, and the F32 tmp control at a tight bound, which is the one that would show a dropped low-effect site.
    /// </para>
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(RankCases))]
    public void Qwen35MoeHost_AllSites_AnyRank_MatchTheMergedWeights(int rank)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Qwen3MoeHybridLoraAnyRankRoutingMarginTests.VulkanAdapter(rank);
        using var padded = LoraRankArms.Pad(adapter, rank, 2 * rank);
        using var ad32 = rank > 32 ? LoraRankArms.Truncate(adapter, rank, 32) : null;
        float[] baseLogits = Gpu(fx, spv, null);
        float[] merged;
        using (var fxm = Fx.Build(5)) { fxm.Merge(adapter); merged = Gpu(fxm, spv, null); }
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > 4e-3f, $"rank {rank}: effect {effect:E2}");
        float[] adapted = Gpu(fx, spv, adapter), adaptedPad = Gpu(fx, spv, padded);
        float[]? adapted32 = ad32 is null ? null : Gpu(fx, spv, ad32);
        string same = AssertSameBackendArms(rank, adapted, adaptedPad, adapted32, "Vulkan qwen35moe");
        float[] adaptedF32Tmp = Gpu(fx, spv, adapter, tmpBf16: false);
        float dDefault = MaxDiff(merged, adapted), dF32Tmp = MaxDiff(merged, adaptedF32Tmp);
        string m2 = $"{same}; runtime delta vs merged weights {dDefault:E3} (default tmp), {dF32Tmp:E3} (F32 tmp) (effect {effect:E3})";
        Console.WriteLine(m2);
        Assert.True(dDefault < 2e-3f + 0.01f * effect, m2);
        Assert.True(dF32Tmp < 1e-3f + 1e-3f * effect, m2 + " (F32 tmp control)");
    }
}
