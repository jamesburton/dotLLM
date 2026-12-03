using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using DotLLM.Vulkan;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// No LoRA rank cap on any Vulkan host (#2143): the dense <see cref="VulkanTransformerModel"/> (token sites q/k/v/o AND the packed routed experts), the Qwen3.5 dense hybrid and the Qwen3.5 MoE
/// hybrid, at ranks 1, 32, 33, 64 and 128 (and an odd 97), with the CPU model as the reference (the qwen35moe host against the adapter MERGED into an identical Vulkan model, the tight oracle of its
/// own suite). Every adapter above rank 32 is also run TRUNCATED to its first 32 ranks on the CPU reference: that run must be clearly different, which is what a rank-32 mutant would produce, so the
/// ranks above 32 are observable.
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

    private static float Hash(int seed, long i) => MathF.Sin(0.61803398875f * (i + 1) + seed * 0.37f);
    private static unsafe float[] Copy(ITensor t) { int n = checked((int)t.Shape.ElementCount); var f = new float[n]; new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(f); return f; }
    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    /// <summary>Host factors of one site: B [rank, in], A [out, rank] row-major, F16-representable (what the Vulkan model stores by default).</summary>
    private sealed record SiteF(int Layer, string Proj, int In, int Out, float[] B, float[] A);

    private static List<SiteF> MakeSites(IEnumerable<(int Layer, string Proj, int In, int Out)> sites, int rank, int seed, float amp)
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

    private static LoraAdapter ToAdapter(string name, IReadOnlyList<SiteF> sites, int rank, float alpha, int keep = int.MaxValue)
    {
        int r = Math.Min(rank, keep);
        var adapter = new LoraAdapter(name, r, alpha, ["fixture"]);
        foreach (var s in sites)
        {
            nint b = LoraAdapter.AllocAligned((long)r * s.In), a = LoraAdapter.AllocAligned((long)s.Out * r);
            for (int k = 0; k < r; k++) for (int i = 0; i < s.In; i++) ((float*)b)[k * s.In + i] = s.B[k * s.In + i];      // the first r rows of B
            for (int m = 0; m < s.Out; m++) for (int k = 0; k < r; k++) ((float*)a)[m * r + k] = s.A[m * rank + k];       // the first r columns of A
            adapter.AddLayerWeights(s.Layer, s.Proj, new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: s.In, OutputDim: s.Out));
        }
        return adapter;
    }

    // ───────────────────────── dense host: Mixtral-convention MoE (token sites + packed experts) ─────────────────────────

    private const int H = 16, Layers = 2, Heads = 2, HD = 8, V = 8, Inter = 24, E = 4, TopK = 2;

    private static ModelConfig MixtralConfig() => new()
    {
        Architecture = Architecture.Mixtral, VocabSize = V, HiddenSize = H, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads, HeadDim = HD,
        MaxSequenceLength = 16, AttentionType = AttentionType.GQA, PositionEncodingType = PositionEncodingType.RoPE,
        RoPEConfig = new RoPEConfig(Theta: 1_000_000.0f, DimensionCount: HD, Type: RoPEType.Norm), ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm,
        NormEpsilon = 1e-5f, TiedEmbeddings = false, Moe = new MoeConfig { NumExperts = E, NumExpertsPerTok = TopK, MoeIntermediateSize = Inter }, ChatTemplate = null,
    };

    private string WriteMixtral()
    {
        string path = Path.Combine(_scratch, "mixtral.safetensors");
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

    private static IEnumerable<(int, string, int, int)> DenseSites()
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

    /// <summary>The dense Vulkan host (q/k/v/o through the fused token-site kernel, every expert through the packed kernel) equals the CPU model at every rank, and rank 33+ is not a rank-32 run.</summary>
    [SkippableTheory]
    [MemberData(nameof(RankCases))]
    public void DenseHost_TokenSitesAndPackedExperts_AnyRank_MatchTheCpuModel(int rank)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = WriteMixtral();
        var cfg = MixtralConfig();
        int[] ids = [0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 7], pos = Enumerable.Range(0, ids.Length).ToArray();
        var sites = MakeSites(DenseSites(), rank, seed: 2143, amp: 0.35f / MathF.Pow(rank, 0.25f));   // amp ~ r^-1/4 keeps the weight delta ~ amp^2 sqrt(r) rank-independent
        float alpha = 2f * rank;   // scale 2 at every rank

        float[] cpuBase, cpu, cpu32 = [], vkBase, vk;
        using (var sf = SafetensorsFile.Open(path))
        using (var m = TransformerModel.LoadFromSafetensors(sf, cfg))
        {
            using var ad = ToAdapter("r", sites, rank, alpha);
            using (ITensor t = m.Forward(ids, pos, -1, null, null)) cpuBase = Copy(t);
            using (ITensor t = m.Forward(ids, pos, -1, null, ad)) cpu = Copy(t);
            if (rank > 32) { using var ad32 = ToAdapter("r32", sites, rank, alpha, keep: 32); using ITensor t = m.Forward(ids, pos, -1, null, ad32); cpu32 = Copy(t); }
        }
        using (var sf = SafetensorsFile.Open(path))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, cfg, spv))
        {
            using var ad = ToAdapter("r", sites, rank, alpha);
            using (ITensor t = m.Forward(ids, pos, -1, null, null)) vkBase = Copy(t);
            using (ITensor t = m.Forward(ids, pos, -1, null, ad)) vk = Copy(t);
        }
        // The Vulkan dense host returns the last row only: compare the CPU model's last row.
        cpuBase = cpuBase[^V..]; cpu = cpu[^V..]; if (cpu32.Length > 0) cpu32 = cpu32[^V..];
        float effect = MaxDiff(cpuBase, cpu);
        Assert.True(effect > 0.02f, $"rank {rank}: the adapter barely moves the CPU logits ({effect:E2})");
        float tol = 5e-3f + 0.005f * effect;   // F32 kernels on both sides: the tolerance must stay below what dropping a SINGLE rank (rank 33) does
        if (rank > 32) Assert.True(MaxDiff(cpu, cpu32) > 1.2f * tol, $"rank {rank}: a rank-32 truncation moves the logits by only {MaxDiff(cpu, cpu32):E2} (tol {tol:E2}, effect {effect:E2}); the case cannot see a cap");
        Assert.True(MaxDiff(cpuBase, vkBase) < 5e-3f, $"base models disagree by {MaxDiff(cpuBase, vkBase):E2}");
        Assert.True(MaxDiff(cpu, vk) < tol, $"rank {rank}: Vulkan vs CPU adapter {MaxDiff(cpu, vk):E2} (tol {tol:E2}, effect {effect:E2})");
    }

    // ───────────────────────── Qwen3.5 dense hybrid (Bonsai) vs the CPU dense hybrid ─────────────────────────

    private const int HybridHidden = 256, HybridVocab = 8, HybridKvHeads = 2, HybridHeadDim = 64, HybridMaxSeq = 16;

    private static IEnumerable<(int, string, int, int)> HybridSites(VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture fx)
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

    /// <summary>
    /// The Vulkan dense hybrid vs the CPU dense hybrid on Q4_0 projections. The two backends differ in base-model kernel arithmetic (activation quantisation), so the ADAPTER's effect
    /// (adapted minus base, per backend) is compared, not the raw logits.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(RankCases))]
    public void DenseHybrid_AnyRank_AdapterEffectMatchesTheCpuModel(int rank)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Skip.If(!VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled, "DOTLLM_VK_Q4_0_NATIVE=0");
        using var fx = VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture.Build(seed: 2143, QuantizationType.Q4_0);
        var sites = MakeSites(HybridSites(fx), rank, seed: 31, amp: 0.12f / MathF.Pow(rank, 0.25f));
        float alpha = 2f * rank;
        int[] ids = [3, 1, 4], pos = [0, 1, 2];

        float[] Cpu(ILoraAdapter? ad)
        {
            using var m = Qwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
                fx.OutputWeightPtr, QuantizationType.Q4_0, HybridVocab, HybridHidden);
            using var kv = new SimpleKvCache(m.AttentionLayerCount, HybridKvHeads, HybridHeadDim, HybridMaxSeq);
            using ITensor t = m.Forward(ids, pos, -1, kv, ad);
            return Copy(t);
        }
        float[] Vk(ILoraAdapter? ad)
        {
            using var device = VulkanDevice.Create();
            using var m = VulkanQwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(device, fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.Q4_0,
                HybridVocab, HybridHidden, fx.TokenEmbedPtr, QuantizationType.F32, spv);
            using var kv = m.CreateKvCache(HybridMaxSeq);
            using ITensor t = m.Forward(ids, pos, -1, kv, ad);
            return Copy(t);
        }
        using var adapter = ToAdapter("r", sites, rank, alpha);
        float[] cpuBase = Cpu(null), cpuAd = Cpu(adapter), vkBase = Vk(null), vkAd = Vk(adapter);
        float[] eCpu = cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray(), eVk = vkAd.Zip(vkBase, (a, b) => a - b).ToArray();
        float effect = eCpu.Max(MathF.Abs);
        Assert.True(effect > 0.02f, $"rank {rank}: the adapter barely moves the CPU logits ({effect:E2})");
        if (rank > 32)
        {
            using var ad32 = ToAdapter("r32", sites, rank, alpha, keep: 32);
            float[] eCpu32 = Cpu(ad32).Zip(cpuBase, (a, b) => a - b).ToArray();
            Assert.True(MaxDiff(eCpu, eCpu32) > 0.05f * effect, $"rank {rank}: a rank-32 truncation changes the effect by only {MaxDiff(eCpu, eCpu32):E2} (effect {effect:E2})");
        }
        // The Q4_0 base models differ between backends (activation quantisation) and the difference rides through the adapter's nonlinear path: 5-8% of the effect measured at ranks 33 / 128.
        float tol = 0.12f * effect + 3e-3f;
        Assert.True(MaxDiff(eCpu, eVk) < tol, $"rank {rank}: adapter effect differs between CPU and Vulkan by {MaxDiff(eCpu, eVk):E2} (effect {effect:E2}, tol {tol:E2})");
        if (rank >= 64)
        {
            // a Vulkan host that stopped at 32 ranks would sit at roughly |full - truncated| from the CPU effect: that must be well outside the tolerance
            using var ad32 = ToAdapter("r32b", sites, rank, alpha, keep: 32);
            float[] eCpu32 = Cpu(ad32).Zip(cpuBase, (a, b) => a - b).ToArray();
            Assert.True(MaxDiff(eCpu, eCpu32) > 1.5f * tol, $"rank {rank}: a rank-32 host would differ from the CPU effect by only {MaxDiff(eCpu, eCpu32):E2} against tol {tol:E2}");
        }
    }

    // ───────────────────────── Qwen3.5 MoE hybrid: experts (packed), GDN, attention, shared expert, vs the merged oracle ─────────────────────────

    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    private static float[] Gpu(Fx fx, string spv, ILoraAdapter? adapter)
    {
        using var device = VulkanDevice.Create();
        using var m = VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(device, fx.Config, fx.Layers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.F32,
            Fx.VocabSize, Fx.Hidden, fx.TokenEmbedPtr, QuantizationType.F32, spv, 0);
        using var kv = m.CreateKvCache(Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        return Copy(p);
    }

    /// <summary>Every site of the qwen35moe host (experts through the packed kernel, the rest through the fused token-site kernel) at every rank vs the adapter merged into an identical Vulkan model.</summary>
    [SkippableTheory]
    [MemberData(nameof(RankCases))]
    public void Qwen35MoeHost_AllSites_AnyRank_MatchTheMergedWeights(int rank)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        float alpha = 2f * rank;
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank, alpha, amplitude: 0.18f / MathF.Pow(rank, 0.25f), narrowToF16: true);
        float[] baseLogits = Gpu(fx, spv, null);
        float[] merged;
        using (var fxm = Fx.Build(5)) { fxm.Merge(adapter); merged = Gpu(fxm, spv, null); }
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > 4e-3f, $"rank {rank}: effect {effect:E2}");
        if (rank > 32)
        {
            // the merged-weights oracle of the rank-32-truncated adapter must differ clearly
            var sites = Fx.AllSites(withExperts: true).ToList();
            using var ad32 = TruncatedFixtureAdapter(adapter, rank, 32);
            float[] merged32;
            using (var fxm = Fx.Build(5)) { fxm.Merge(ad32); merged32 = Gpu(fxm, spv, null); }
            Assert.True(MaxDiff(merged, merged32) > 0.05f * effect, $"rank {rank}: a rank-32 truncation moves the merged logits by only {MaxDiff(merged, merged32):E2} (effect {effect:E2})");
        }
        float[] adapted = Gpu(fx, spv, adapter);
        Assert.True(MaxDiff(merged, adapted) < 2e-3f + 0.01f * effect, $"rank {rank}: runtime delta vs merged weights {MaxDiff(merged, adapted):E2} (effect {effect:E2})");
    }

    /// <summary>The first <paramref name="keep"/> ranks of <paramref name="full"/> (alpha scaled so alpha / rank is unchanged), for the truncation check.</summary>
    private static LoraAdapter TruncatedFixtureAdapter(LoraAdapter full, int rank, int keep)
    {
        var t = new LoraAdapter("trunc", keep, full.Alpha * keep / rank, ["fixture"]);
        foreach (var (layer, proj, _, w) in full.EnumerateWeights()!)
        {
            nint b = LoraAdapter.AllocAligned((long)keep * w.InputDim), a = LoraAdapter.AllocAligned((long)w.OutputDim * keep);
            for (int k = 0; k < keep; k++) for (int i = 0; i < w.InputDim; i++) ((float*)b)[k * w.InputDim + i] = ((float*)w.BHandle)[k * w.InputDim + i];
            for (int m = 0; m < w.OutputDim; m++) for (int k = 0; k < keep; k++) ((float*)a)[m * keep + k] = ((float*)w.AHandle)[m * rank + k];
            t.AddLayerWeights(layer, proj, new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: w.InputDim, OutputDim: w.OutputDim));
        }
        return t;
    }
}
