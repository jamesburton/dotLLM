using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Adapter sites of a random-weight qwen4exp checkpoint, shared by the LoRA tests (#2161): the CPU model's site set (QSA q / k / v / o, Gated-DeltaNet projections, routed experts),
/// non-square, with distinct factors per site, and the merged-weights tensor edit (<c>W' = W + (alpha / rank) A B</c>) that writes the same adapter into an identical checkpoint.
/// </summary>
internal sealed unsafe class Q4eLoraKit : IDisposable
{
    public const int Rank = 6;
    public const float Alpha = 9f;   // scale 1.5

    private static readonly Dictionary<string, string> TensorOf = new()
    {
        ["q_proj"] = "attn_q.weight", ["k_proj"] = "attn_k.weight", ["v_proj"] = "attn_v.weight", ["o_proj"] = "attn_output.weight",
        ["in_proj_qkv"] = "attn_qkv.weight", ["in_proj_z"] = "attn_gate.weight", ["in_proj_a"] = "ssm_alpha.weight",
        ["in_proj_b"] = "ssm_beta.weight", ["out_proj"] = "ssm_out.weight",
    };

    /// <summary>One adapter entry: A is [out, rank], B is [rank, in].</summary>
    public sealed record Site(int Layer, string Proj, int In, int Out, float[] A, float[] B);

    private readonly List<IDisposable> _owned = [];

    /// <summary>The family a site is grouped under in the per-kind tests.</summary>
    public static string Kind(Site s)
        => s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) ? "experts." + s.Proj[(s.Proj.LastIndexOf('.') + 1)..] : s.Proj;

    /// <summary>
    /// Sites over every layer of <paramref name="cfg"/> (all attention / GDN projections) plus, when <paramref name="expertLayers"/> names layers, every expert's gate / up / down there
    /// (so a token's top-k always meets an adapted expert).
    /// </summary>
    public static List<Site> Sites(ModelConfig cfg, int seed, IReadOnlyCollection<int>? expertLayers = null, float factorScale = 0.5f, int rank = Rank)
    {
        var rng = new Random(seed);
        int hidden = cfg.HiddenSize, nH = cfg.NumAttentionHeads, d = cfg.HeadDim;
        var gdn = cfg.GdnConfig!.Value;
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState, vDim = gdn.NVHead * gdn.DState;
        var sites = new List<Site>();
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }
        void Add(int layer, string proj, int inDim, int outDim)
            => sites.Add(new Site(layer, proj, inDim, outDim, R(outDim * rank, factorScale), R(rank * inDim, factorScale / MathF.Sqrt(inDim))));
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (cfg.HybridLayout!.LayerKind[l] == HybridLayerKind.GatedDeltaNet)
            {
                Add(l, "in_proj_qkv", hidden, convDim); Add(l, "in_proj_z", hidden, vDim);
                Add(l, "in_proj_a", hidden, gdn.NVHead); Add(l, "in_proj_b", hidden, gdn.NVHead); Add(l, "out_proj", vDim, hidden);
            }
            else
            {
                int kv = cfg.HybridLayout.HeadCountKv[l] * d;
                Add(l, "q_proj", hidden, 2 * nH * d); Add(l, "k_proj", hidden, kv); Add(l, "v_proj", hidden, kv); Add(l, "o_proj", nH * d, hidden);
            }
        }
        if (expertLayers is not null)
        {
            int inter = cfg.Moe!.MoeIntermediateSize;
            foreach (int l in expertLayers)
                for (int e = 0; e < cfg.Moe.NumExperts; e++)
                {
                    Add(l, $"mlp.experts.{e}.gate_proj", hidden, inter); Add(l, $"mlp.experts.{e}.up_proj", hidden, inter); Add(l, $"mlp.experts.{e}.down_proj", inter, hidden);
                }
        }
        return sites;
    }

    /// <summary>The #2252 sites of kind <paramref name="kind"/> on every layer (the head mixer once, at the model-level layer): shared expert, router, shared-expert gate, gated-residual mixers.</summary>
    public static List<Site> NewSites(ModelConfig cfg, int seed, string kind, float gain = 1f, int rank = Rank)
    {
        var rng = new Random(seed);
        float[] R(int n, float sc) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * sc; return a; }
        var (inDim, outDim) = Qwen4ExpLoraSites.Shape(cfg, kind)!.Value;
        var layers = kind.StartsWith("hyper_connection_mixer.", StringComparison.Ordinal) ? [Qwen4ExpLoraSites.HeadLayer] : Enumerable.Range(0, cfg.NumLayers).ToArray();
        return layers.Select(l => new Site(l, kind, inDim, outDim, R(outDim * rank, 0.5f * gain), R(rank * inDim, 0.5f * gain / MathF.Sqrt(inDim)))).ToList();
    }

    public LoraAdapter Adapter(string name, IEnumerable<Site> sites, float alpha = Alpha, int rank = Rank)
    {
        var list = sites.ToList();
        var ad = new LoraAdapter(name, rank, alpha, list.Select(s => s.Proj).Distinct().ToList());
        foreach (var s in list)
        {
            nint a = LoraAdapter.AllocAligned(s.A.Length), b = LoraAdapter.AllocAligned(s.B.Length);
            s.A.AsSpan().CopyTo(new Span<float>((void*)a, s.A.Length));
            s.B.AsSpan().CopyTo(new Span<float>((void*)b, s.B.Length));
            ad.AddLayerWeights(s.Layer, s.Proj, new LoraLayerWeights(a, b, s.In, s.Out));
        }
        _owned.Add(ad);
        return ad;
    }

    /// <summary>The checkpoint tensor edit that merges <paramref name="sites"/> into the F32 weights.</summary>
    public static Func<string, float[], float[]> Merge(IEnumerable<Site> sites, float alpha = Alpha, int rank = Rank)
    {
        var byTensor = new Dictionary<string, List<(Site S, int Expert)>>();
        foreach (var s in sites)
        {
            string tensor; int expert = -1;
            if (s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal))
            {
                var parts = s.Proj.Split('.');   // mlp.experts.{j}.{proj}
                expert = int.Parse(parts[2]);
                tensor = parts[3] switch { "gate_proj" => "ffn_gate_exps.weight", "up_proj" => "ffn_up_exps.weight", _ => "ffn_down_exps.weight" };
            }
            else tensor = TensorOf.TryGetValue(s.Proj, out var known) ? known : Qwen4ExpLoraTests.ExtraTensorOf(s.Proj);
            string key = s.Layer == Qwen4ExpLoraSites.HeadLayer ? tensor : $"blk.{s.Layer}.{tensor}";
            if (!byTensor.TryGetValue(key, out var list)) byTensor[key] = list = [];
            list.Add((s, expert));
        }
        return (name, data) =>
        {
            if (!byTensor.TryGetValue(name, out var list)) return data;
            var w = (float[])data.Clone();
            float scale = alpha / rank;
            foreach (var (s, expert) in list)
            {
                long baseOff = expert < 0 ? 0 : (long)expert * s.Out * s.In;
                for (int o = 0; o < s.Out; o++)
                    for (int i = 0; i < s.In; i++)
                    {
                        float acc = 0;
                        for (int r = 0; r < rank; r++) acc += s.A[o * rank + r] * s.B[r * s.In + i];
                        w[baseOff + (long)o * s.In + i] += scale * acc;
                    }
            }
            return w;
        };
    }

    public void Dispose() { foreach (var o in _owned) o.Dispose(); }
}

/// <summary>
/// #2161: runtime LoRA on the Vulkan qwen4exp model (it was "CPU only, #845"). The adapter is applied after the base projection of every site the CPU model applies (QSA q / k / v / o with
/// the sparse QSA attention core between them, Gated-DeltaNet projections, routed experts), through the Qwen3.5 MoE hybrid's delta kernels, never merged and never expanding the
/// quantized banks. References: the SAME checkpoint with the adapter merged into its F32 weights (<c>Merge</c>, loaded as its own Vulkan model: the exact statement about the wiring)
/// and the CPU model with the same adapter. Every site class has a mutant that must be caught.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpLoraTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly List<IDisposable> _d = [];

    public VulkanQwen4ExpLoraTests(ITestOutputHelper output) => _out = output;

    public void Dispose() { for (int i = _d.Count - 1; i >= 0; i--) _d[i].Dispose(); }

    /// <summary>Eight layers: GDN 0-2 / QSA 3 / GDN 4-6 / QSA 7, so a same-kind wrong-layer mutant (layer + 4) exists for every site class.</summary>
    private static readonly Q4eGeometry Geo8 = Qwen4ExpRandomGguf.Tiny with { Layers = 8 };

    private static readonly int[] ExpertLayers = [1, 5];

    private Q4eRig Rig(string spvDir, Func<string, float[], float[]>? edit = null, Q4eGeometry? geo = null, Q4eQuant? quant = null)
    {
        var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(geo ?? Geo8, quant ?? Q4eQuant.F32, editTensor: edit), spvDir);
        _d.Add(rig);
        return rig;
    }

    private Q4eLoraKit Kit() { var k = new Q4eLoraKit(); _d.Add(k); return k; }

    private static int[] Ids(int n, int vocab, int seed = 7) => Enumerable.Range(0, n).Select(_ => 0).Select((_, i) => new Random(seed * 1000 + i).Next(6, vocab)).ToArray();
    private static int[] Pos(int n, int start = 0) => Enumerable.Range(start, n).ToArray();

    private static unsafe float[] LastRow(ITensor t)
    {
        using (t) { int v = t.Shape[1]; return new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)(t.Shape[0] - 1) * v * 4)), v).ToArray(); }
    }

    private static float RelL2(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)a[i] * a[i]; }
        return (float)Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    private static float[] Vk(Q4eRig r, int[] ids, int start, ILoraAdapter? ad) => LastRow(r.Vk.Forward(ids, Pos(ids.Length, start), -1, (IKvCache?)null, ad));

    /// <summary>Prefill then <paramref name="steps"/> single-token decodes; one logits row per call (the prefill's last row, then each decode row).</summary>
    private static List<float[]> Trajectory(Q4eRig r, int[] prompt, int steps, ILoraAdapter? ad, int[] forced)
    {
        var rows = new List<float[]> { Vk(r, prompt, 0, ad) };
        for (int i = 0; i < steps; i++) rows.Add(Vk(r, [forced[i]], prompt.Length + i, ad));
        return rows;
    }

    // ─────────────────────────────── merged-weights oracle ───────────────────────────────

    [SkippableFact]
    public void Runtime_EqualsMergedWeights_AllSites_PrefillAndDecode()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var baseRig = Rig(spvDir);
        var sites = Q4eLoraKit.Sites(baseRig.Config, seed: 3, ExpertLayers);
        var ad = kit.Adapter("all", sites);
        using var merged = Rig(spvDir, Q4eLoraKit.Merge(sites));
        var ids = Ids(40, baseRig.Config.VocabSize);
        int[] forced = Enumerable.Range(0, 6).Select(i => 10 + 7 * i).ToArray();

        var baseline = Trajectory(baseRig, ids, 6, null, forced);
        var runtime = Trajectory(baseRig, ids, 6, ad, forced);
        var reference = Trajectory(merged, ids, 6, null, forced);
        long sd = baseRig.Vk.LoraSiteDispatches, ed = baseRig.Vk.LoraExpertDispatches;
        for (int i = 0; i < runtime.Count; i++)
        {
            float err = RelL2(reference[i], runtime[i]), effect = RelL2(reference[i], baseline[i]);
            _out.WriteLine($"{(i == 0 ? "prefill" : "decode " + i)}: runtime-vs-merged relL2 {err:E3}, adapter effect {effect:E3}");
            Assert.True(effect > 0.05f, $"step {i}: the adapter barely changes the logits ({effect:E3}); the comparison would not discriminate");
            Assert.True(err < 0.02f * effect, $"step {i}: runtime vs merged {err:E3} (effect {effect:E3})");
        }
        Assert.True(sd > 0 && ed > 0, $"the delta hooks never ran (token sites {sd}, expert sites {ed})");
    }

    [SkippableFact]
    public void EachSiteKind_IsWiredIndependently()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var baseRig = Rig(spvDir);
        var all = Q4eLoraKit.Sites(baseRig.Config, seed: 4, ExpertLayers);
        var ids = Ids(24, baseRig.Config.VocabSize);
        var baseline = Vk(baseRig, ids, 0, null);
        foreach (string kind in all.Select(Q4eLoraKit.Kind).Distinct())
        {
            var subset = all.Where(s => Q4eLoraKit.Kind(s) == kind).ToList();
            using var merged = Rig(spvDir, Q4eLoraKit.Merge(subset));
            var want = Vk(merged, ids, 0, null);
            var got = Vk(baseRig, ids, 0, kit.Adapter("one-" + kind, subset));
            float effect = RelL2(want, baseline), err = RelL2(want, got);
            _out.WriteLine($"{kind,-22} effect {effect:E3}  runtime-vs-merged {err:E3}");
            Assert.True(effect > 1e-3f, $"{kind}: merged equals base ({effect:E3}); the site is not exercised by this input");
            Assert.True(err < 0.02f * effect, $"{kind}: runtime {err:E3} vs effect {effect:E3}");
        }
    }

    [SkippableFact]
    public void Runtime_MatchesTheCpuModel_WithTheSameAdapter()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir);
        var ad = kit.Adapter("cpu-parity", Q4eLoraKit.Sites(rig.Config, seed: 5, ExpertLayers));
        var ids = Ids(40, rig.Config.VocabSize);
        int T = ids.Length;
        var cpuBase = LastRow(rig.Cpu.Forward(ids, Pos(T), -1));
        var cpu = LastRow(rig.Cpu.Forward(ids, Pos(T), -1, (IKvCache?)null, ad));
        var vkBase = Vk(rig, ids, 0, null);
        var vk = Vk(rig, ids, 0, ad);
        float err = RelL2(cpu, vk), effect = RelL2(cpu, cpuBase), baseGap = RelL2(cpuBase, vkBase);
        _out.WriteLine($"vk-vs-cpu with adapter {err:E3}; vk-vs-cpu base {baseGap:E3}; adapter effect {effect:E3}");
        Assert.True(effect > 0.05f);
        Assert.True(err < 0.02f * effect + 2 * baseGap, $"vulkan vs cpu with the adapter: {err:E3} (effect {effect:E3}, base gap {baseGap:E3})");
    }

    // ─────────────────────────────── #2252: shared expert, router, shared-expert gate, gated-residual mixers ───────────────────────────────

    public static IEnumerable<object[]> NewKindData() => Qwen4ExpLoraTests.NewKinds.Select(k => new object[] { k });

    /// <summary>One new site kind at a time (every layer): the Vulkan runtime adapter equals the same checkpoint with that kind's delta merged into its F32 tensor, and differs from the base.</summary>
    [SkippableTheory]
    [MemberData(nameof(NewKindData))]
    public void NewSite_RuntimeEqualsMergedWeights(string kind)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var baseRig = Rig(spvDir);
        var sites = Q4eLoraKit.NewSites(baseRig.Config, seed: 21, kind, gain: kind == "mlp.gate" ? 3f : 1f);
        using var merged = Rig(spvDir, Q4eLoraKit.Merge(sites));
        var ids = Ids(24, baseRig.Config.VocabSize);
        var baseline = Vk(baseRig, ids, 0, null);
        var want = Vk(merged, ids, 0, null);
        long before = baseRig.Vk.LoraSiteDispatches;
        var got = Vk(baseRig, ids, 0, kit.Adapter("one-" + kind, sites));
        float effect = RelL2(want, baseline), err = RelL2(want, got);
        _out.WriteLine($"{kind,-48} effect {effect:E3}  runtime-vs-merged {err:E3}  token-site dispatches {baseRig.Vk.LoraSiteDispatches - before}");
        Assert.True(effect > 1e-3f, $"{kind}: merged equals base ({effect:E3}); the site is not exercised by this input");
        Assert.True(baseRig.Vk.LoraSiteDispatches > before, $"{kind}: the Vulkan delta hook never ran");
        Assert.True(err < 0.02f * effect, $"{kind}: runtime {err:E3} vs effect {effect:E3}");
    }

    /// <summary>The same adapter on the CPU model and on Vulkan: cross-device parity per new site kind (the effect of the adapter, base-to-adapted, must agree).</summary>
    [SkippableTheory]
    [MemberData(nameof(NewKindData))]
    public void NewSite_MatchesTheCpuModel(string kind)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir);
        var ad = kit.Adapter("cpu-" + kind, Q4eLoraKit.NewSites(rig.Config, seed: 22, kind, gain: kind == "mlp.gate" ? 3f : 1f));
        var ids = Ids(24, rig.Config.VocabSize);
        int T = ids.Length;
        var cpuBase = LastRow(rig.Cpu.Forward(ids, Pos(T), -1));
        var cpu = LastRow(rig.Cpu.Forward(ids, Pos(T), -1, (IKvCache?)null, ad));
        var vkBase = Vk(rig, ids, 0, null);
        var vk = Vk(rig, ids, 0, ad);
        float err = RelL2(cpu, vk), effect = RelL2(cpu, cpuBase), baseGap = RelL2(cpuBase, vkBase);
        _out.WriteLine($"{kind,-48} vk-vs-cpu {err:E3}; base gap {baseGap:E3}; effect {effect:E3}");
        Assert.True(effect > 1e-3f, $"{kind}: the adapter barely moves the CPU logits ({effect:E3})");
        Assert.True(err < 0.05f * effect + 2 * baseGap, $"{kind}: vulkan vs cpu {err:E3} (effect {effect:E3}, base gap {baseGap:E3})");
    }

    /// <summary>Every new site together with the old ones: merged-weights oracle over a prefill and decode steps (the decode steps take the single-token routes).</summary>
    [SkippableFact]
    public void EveryNewSite_WithTheOldOnes_EqualsMergedWeights_PrefillAndDecode()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var baseRig = Rig(spvDir);
        var sites = Q4eLoraKit.Sites(baseRig.Config, seed: 31, ExpertLayers);
        int k = 0;
        foreach (var kind in Qwen4ExpLoraTests.NewKinds) sites.AddRange(Q4eLoraKit.NewSites(baseRig.Config, seed: 40 + k++, kind, gain: 0.4f));
        var ad = kit.Adapter("everything", sites);
        using var merged = Rig(spvDir, Q4eLoraKit.Merge(sites));
        var ids = Ids(40, baseRig.Config.VocabSize);
        int[] forced = Enumerable.Range(0, 6).Select(i => 10 + 7 * i).ToArray();
        var baseline = Trajectory(baseRig, ids, 6, null, forced);
        var runtime = Trajectory(baseRig, ids, 6, ad, forced);
        var reference = Trajectory(merged, ids, 6, null, forced);
        for (int i = 0; i < runtime.Count; i++)
        {
            float err = RelL2(reference[i], runtime[i]), effect = RelL2(reference[i], baseline[i]);
            _out.WriteLine($"{(i == 0 ? "prefill" : "decode " + i)}: runtime-vs-merged relL2 {err:E3}, adapter effect {effect:E3}");
            Assert.True(effect > 0.05f, $"step {i}: the adapter barely changes the logits ({effect:E3})");
            Assert.True(err < 0.02f * effect, $"step {i}: runtime vs merged {err:E3} (effect {effect:E3})");
        }
    }

    public static IEnumerable<object[]> NewMutants() =>
    [
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipShared, new[] { "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj" }],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipSharedGateVector, new[] { "mlp.shared_expert_gate" }],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipRouter, new[] { "mlp.gate" }],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipHcDown, new[] { "attn_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.input_mix_weight_down", "hyper_connection_mixer.input_mix_weight_down" }],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipHcUp, new[] { "attn_hyper_connection.input_mix_weight_up", "mlp_hyper_connection.input_mix_weight_up", "hyper_connection_mixer.input_mix_weight_up" }],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipHcInject, new[] { "attn_hyper_connection.block_inject_weight", "mlp_hyper_connection.block_inject_weight" }],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipHeadMixer, new[] { "hyper_connection_mixer.input_mix_weight_down", "hyper_connection_mixer.input_mix_weight_up" }],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipAttnHc, new[] { "attn_hyper_connection.input_mix_weight_down", "attn_hyper_connection.input_mix_weight_up", "attn_hyper_connection.block_inject_weight" }],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipMlpHc, new[] { "mlp_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.input_mix_weight_up", "mlp_hyper_connection.block_inject_weight" }],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.ApplyTwice, new[] { "mlp.shared_expert.down_proj", "mlp.gate", "attn_hyper_connection.input_mix_weight_up", "hyper_connection_mixer.input_mix_weight_down" }],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.WrongLayerStride4, new[] { "mlp.shared_expert.up_proj", "mlp.gate", "mlp_hyper_connection.input_mix_weight_up" }],
    ];

    /// <summary>Each deliberate defect at the new sites leaves the runtime result far from the merged oracle of an adapter carrying exactly those sites.</summary>
    [SkippableTheory]
    [MemberData(nameof(NewMutants))]
    public void NewSiteMutant_IsCaughtByTheMergedOracle(int mutantId, string[] kinds)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var baseRig = Rig(spvDir);
        var mutant = (VulkanQwen3MoeHybridTransformerModel.LoraMutantVk)mutantId;
        var sites = new List<Q4eLoraKit.Site>();
        int k = 0;
        foreach (var kind in kinds) sites.AddRange(Q4eLoraKit.NewSites(baseRig.Config, seed: 60 + k++, kind, gain: kind == "mlp.gate" ? 3f : 1f));
        var ad = kit.Adapter("mut-new", sites);
        using var merged = Rig(spvDir, Q4eLoraKit.Merge(sites));
        var ids = Ids(40, baseRig.Config.VocabSize);
        var want = Vk(merged, ids, 0, null);
        float effect = RelL2(want, Vk(baseRig, ids, 0, null));
        float healthy = RelL2(want, Vk(baseRig, ids, 0, ad));
        baseRig.Vk.LoraMut = mutant;
        float broken;
        try { broken = RelL2(want, Vk(baseRig, ids, 0, ad)); }
        finally { baseRig.Vk.LoraMut = VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.None; }
        _out.WriteLine($"{mutant} on [{string.Join(", ", kinds)}]: healthy {healthy:E3}, mutant {broken:E3}, effect {effect:E3}");
        Assert.True(effect > 1e-3f);
        Assert.True(healthy < 0.02f * effect);
        Assert.True(broken > 0.05f * effect, $"{mutant} was not caught: {broken:E3} vs effect {effect:E3}");
    }

    [SkippableFact]
    public void NewSites_WrongShape_AreRefusedWithTheSite()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir);
        LoraAdapter One(int layer, string proj, int i, int o) => kit.Adapter("bad", [new Q4eLoraKit.Site(layer, proj, i, o, new float[o * Q4eLoraKit.Rank], new float[Q4eLoraKit.Rank * i])]);
        var (dIn, dOut) = Qwen4ExpLoraSites.Shape(rig.Config, "attn_hyper_connection.input_mix_weight_down")!.Value;
        Assert.Contains("'attn_hyper_connection.input_mix_weight_down'", Assert.Throws<LoraNotSupportedException>(() => rig.Vk.RequireAdapterAcceptable(One(0, "attn_hyper_connection.input_mix_weight_down", dIn, dOut + 1))).Message);
        Assert.Contains("'mlp.gate'", Assert.Throws<LoraNotSupportedException>(() => rig.Vk.RequireAdapterAcceptable(One(1, "mlp.gate", rig.Config.HiddenSize, rig.Config.Moe!.NumExperts + 1))).Message);
        Assert.Contains("model-level", Assert.Throws<LoraNotSupportedException>(() => rig.Vk.RequireAdapterAcceptable(One(0, "hyper_connection_mixer.input_mix_weight_up", dOut, dIn))).Message);
    }

    // ─────────────────────────────── identity ───────────────────────────────

    [SkippableFact]
    public void NullAdapter_AndZeroScaleAdapter_AreBitIdenticalToTheBase()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir);
        var ids = Ids(32, rig.Config.VocabSize);
        var zero = kit.Adapter("zero", Q4eLoraKit.Sites(rig.Config, seed: 6, ExpertLayers), alpha: 0f);
        var live = kit.Adapter("live", Q4eLoraKit.Sites(rig.Config, seed: 6, ExpertLayers));

        var plain = Vk(rig, ids, 0, null);
        Assert.Equal(plain, LastRow(rig.Vk.Forward(ids, Pos(ids.Length), -1, (IKvCache?)null, (ILoraAdapter?)null)));   // null adapter: the base path
        Assert.Equal(plain, Vk(rig, ids, 0, zero));                                                                      // alpha 0: every delta is exactly 0
        Assert.NotEqual(plain, Vk(rig, ids, 0, live));
        Assert.Equal(plain, Vk(rig, ids, 0, null));                                                                      // nothing leaked into the model afterwards
    }

    [SkippableFact]
    public void AdapterSwitch_A_B_A_LeavesNoTrace()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir);
        var a = kit.Adapter("a", Q4eLoraKit.Sites(rig.Config, seed: 11, ExpertLayers));
        var b = kit.Adapter("b", Q4eLoraKit.Sites(rig.Config, seed: 12, ExpertLayers));
        var ids = Ids(28, rig.Config.VocabSize);
        var a1 = Vk(rig, ids, 0, a); var b1 = Vk(rig, ids, 0, b); var a2 = Vk(rig, ids, 0, a); var plain = Vk(rig, ids, 0, null);
        Assert.Equal(a1, a2);
        Assert.NotEqual(a1, b1);
        Assert.NotEqual(plain, b1);
    }

    // ─────────────────────────────── routes ───────────────────────────────

    [SkippableFact]
    public void ChunkedPrefill_AppliesTheAdapterInEveryChunk()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir);
        var ad = kit.Adapter("chunk", Q4eLoraKit.Sites(rig.Config, seed: 13, ExpertLayers));
        var ids = Ids(40, rig.Config.VocabSize);
        var whole = Vk(rig, ids, 0, ad);
        var baseWhole = Vk(rig, ids, 0, null);
        int planned = rig.Vk.MaxRowsPerForward;
        try
        {
            rig.Vk.SetPlannedRows(16, "test");   // 16 + 16 + 8
            var chunked = Vk(rig, ids, 0, ad);
            float err = RelL2(whole, chunked), effect = RelL2(whole, baseWhole);
            _out.WriteLine($"chunked(16) vs whole with adapter {err:E3}; effect {effect:E3}");
            Assert.True(err < 0.01f * effect, $"chunked {err:E3} effect {effect:E3}");
        }
        finally { rig.Vk.SetPlannedRows(planned, "restore"); }
    }

    [SkippableFact]
    public void ForwardBatch_AppliesEachRequestsOwnAdapter()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir);
        var a1 = kit.Adapter("b1", Q4eLoraKit.Sites(rig.Config, seed: 21, ExpertLayers)); var a2 = kit.Adapter("b2", Q4eLoraKit.Sites(rig.Config, seed: 22, ExpertLayers));
        var ids1 = Ids(14, rig.Config.VocabSize, 1); var ids2 = Ids(14, rig.Config.VocabSize, 2);
        float[] Solo(int[] ids, ILoraAdapter? ad) => Vk(rig, ids, 0, ad);
        var want1 = Solo(ids1, a1); var want2 = Solo(ids2, a2); var plain1 = Solo(ids1, null);
        using var s1 = (VulkanQwen4ExpSequenceState)rig.Vk.CreateSequenceState()!;
        using var s2 = (VulkanQwen4ExpSequenceState)rig.Vk.CreateSequenceState()!;
        var res = rig.Vk.ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = ids1, Positions = Pos(ids1.Length), KvCache = null!, GdnState = s1, Adapter = a1 },
            new SequenceForwardRequest { TokenIds = ids2, Positions = Pos(ids2.Length), KvCache = null!, GdnState = s2, Adapter = a2 },
        ], -1);
        Assert.Equal(want1, LastRow(res[0])); Assert.Equal(want2, LastRow(res[1]));
        Assert.NotEqual(want1, plain1);
    }

    /// <summary>The Q4_K 256-wide geometry takes the fused single-token MoE decode chain, which has no delta hooks: with an adapter it must take the indexed chain instead.</summary>
    [SkippableFact]
    public void FusedSingleTokenMoeDecode_IsBypassedNotSkipped_WhileAnAdapterIsActive()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir, geo: Qwen4ExpRandomGguf.KQuant256 with { Layers = 8 }, quant: Q4eQuant.KQuant);
        var ad = kit.Adapter("fused", Q4eLoraKit.Sites(rig.Config, seed: 31, ExpertLayers));
        var ids = Ids(24, rig.Config.VocabSize);
        int[] forced = Enumerable.Range(0, 4).Select(i => 12 + 5 * i).ToArray();

        var baseTraj = Trajectory(rig, ids, 4, null, forced);
        long fusedAfterBase = rig.Vk.MoeFusedLayers;
        Assert.True(fusedAfterBase > 0, "the base decode never took the fused MoE chain on this fixture: the bypass below is not exercised");

        // CPU trajectories on this checkpoint: base, then with the adapter (a prefill from position 0 restarts the model-owned state)
        List<float[]> Cpu(ILoraAdapter? a)
        {
            var rows = new List<float[]> { LastRow(rig.Cpu.Forward(ids, Pos(ids.Length), -1, (IKvCache?)null, a)) };
            for (int i = 0; i < 4; i++) rows.Add(LastRow(rig.Cpu.Forward([forced[i]], Pos(1, ids.Length + i), -1, (IKvCache?)null, a)));
            return rows;
        }
        var cpuBase = Cpu(null);
        var cpuAd = Cpu(ad);

        long bypassBefore = rig.Vk.LoraSingleTokenMoeBypasses;
        var adTraj = Trajectory(rig, ids, 4, ad, forced);
        Assert.True(rig.Vk.LoraSingleTokenMoeBypasses - bypassBefore > 0, "the adapter decode never reached the bypass of the fused MoE chain");
        Assert.Equal(fusedAfterBase, rig.Vk.MoeFusedLayers);   // not a single fused layer ran with the adapter active
        for (int i = 1; i < adTraj.Count; i++)
        {
            // adapter EFFECT (adapter minus base) must agree between the backends: the quantised bases differ, the delta must not
            float effectCpu = RelL2(cpuAd[i], cpuBase[i]), effectVk = RelL2(adTraj[i], baseTraj[i]);
            _out.WriteLine($"decode {i}: effect cpu {effectCpu:E3} vk {effectVk:E3}; vk-vs-cpu with adapter {RelL2(cpuAd[i], adTraj[i]):E3} base {RelL2(cpuBase[i], baseTraj[i]):E3}");
            Assert.True(effectVk > 0.02f && Math.Abs(effectVk - effectCpu) < 0.25f * effectCpu, $"decode {i}: adapter effect vk {effectVk:E3} vs cpu {effectCpu:E3}");
        }
    }

    /// <summary>
    /// Decode throughput with and without an adapter on the synthetic Q4_K 256-wide checkpoint (the fused single-token MoE chain is bypassed while an adapter is active, so this is the
    /// cost of that bypass plus the delta dispatches). Reports only: a synthetic 8-layer model is launch-bound, so the ratio is an upper bound on the relative cost, not a model figure.
    /// </summary>
    [SkippableFact]
    public void DecodeThroughput_WithAndWithoutAnAdapter_IsReported()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir, geo: Qwen4ExpRandomGguf.KQuant256 with { Layers = 8 }, quant: Q4eQuant.KQuant);
        var ad = kit.Adapter("bench", Q4eLoraKit.Sites(rig.Config, seed: 51, ExpertLayers));
        var ids = Ids(16, rig.Config.VocabSize);
        double Run(ILoraAdapter? a, int steps)
        {
            Vk(rig, ids, 0, a);
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < steps; i++) Vk(rig, [12 + i % 50], ids.Length + i, a);
            return steps / sw.Elapsed.TotalSeconds;
        }
        Run(null, 8); Run(ad, 8);   // warm both routes
        double b1 = Run(null, 64), a1 = Run(ad, 64), b2 = Run(null, 64), a2 = Run(ad, 64);
        _out.WriteLine($"decode tok/s base {b1:F1} / {b2:F1}, adapter {a1:F1} / {a2:F1} (ratio {(a1 + a2) / (b1 + b2):F2})");
        Assert.True(a1 > 0 && a2 > 0);
    }

    // ─────────────────────────────── mutants ───────────────────────────────

    public static IEnumerable<object[]> Mutants() =>
    [
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipNonExpert],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipExperts],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.WrongLayerStride4],
        [(int)VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SwapGateUp],
    ];

    /// <summary>Each deliberate defect leaves the runtime result far from the merged oracle (a test that could not fail would pass these too).</summary>
    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_IsCaughtByTheMergedOracle(int mutantId)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var baseRig = Rig(spvDir);
        var sites = Q4eLoraKit.Sites(baseRig.Config, seed: 3, ExpertLayers);
        var mutant = (VulkanQwen3MoeHybridTransformerModel.LoraMutantVk)mutantId;
        var ad = kit.Adapter("mut", sites);
        using var merged = Rig(spvDir, Q4eLoraKit.Merge(sites));
        var ids = Ids(40, baseRig.Config.VocabSize);
        var want = Vk(merged, ids, 0, null);
        float effect = RelL2(want, Vk(baseRig, ids, 0, null));
        float healthy = RelL2(want, Vk(baseRig, ids, 0, ad));
        baseRig.Vk.LoraMut = mutant;
        float broken;
        try { broken = RelL2(want, Vk(baseRig, ids, 0, ad)); }
        finally { baseRig.Vk.LoraMut = VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.None; }
        _out.WriteLine($"{mutant}: healthy {healthy:E3}, mutant {broken:E3}, effect {effect:E3}");
        Assert.True(healthy < 0.02f * effect);
        Assert.True(broken > 0.05f * effect, $"{mutant} was not caught: {broken:E3} vs effect {effect:E3}");
    }

    /// <summary>Wrong expert: the factors of expert 3 sitting on expert 4 must not equal the merged expert 3 (substitution on real data).</summary>
    [SkippableFact]
    public void WrongExpertFactors_AreCaughtByTheMergedOracle()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir);
        var truth = Q4eLoraKit.Sites(rig.Config, seed: 8, ExpertLayers).Where(s => s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal)).ToList();
        using var merged = Rig(spvDir, Q4eLoraKit.Merge(truth));
        var ids = Ids(40, rig.Config.VocabSize);
        var want = Vk(merged, ids, 0, null);
        float effect = RelL2(want, Vk(rig, ids, 0, null));
        float healthy = RelL2(want, Vk(rig, ids, 0, kit.Adapter("right", truth)));
        // rotate every expert's factors to the next expert
        var wrong = truth.Select(s =>
        {
            var p = s.Proj.Split('.');
            int e = (int.Parse(p[2]) + 1) % rig.Config.Moe!.NumExperts;
            return s with { Proj = $"mlp.experts.{e}.{p[3]}" };
        }).ToList();
        float broken = RelL2(want, Vk(rig, ids, 0, kit.Adapter("rotated", wrong)));
        _out.WriteLine($"wrong-expert: healthy {healthy:E3}, rotated {broken:E3}, effect {effect:E3}");
        Assert.True(healthy < 0.02f * effect);
        Assert.True(broken > 0.2f * effect);
    }

    // ─────────────────────────────── admission ───────────────────────────────

    [SkippableTheory]
    [InlineData("attn_hyper_connection.input_mix_weight_gate")]   // not a mixer projection
    [InlineData("shared_expert.up_proj")]
    [InlineData("indexer.q_proj")]
    [InlineData("gate_proj")]
    [InlineData("mlp.experts.99.gate_proj")]
    [InlineData("lm_head")]
    public void UnsupportedTargets_AreRefusedByName_BeforeAnyDeviceWork(string proj)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir);
        var bad = kit.Adapter("bad", [new Q4eLoraKit.Site(0, proj, rig.Config.HiddenSize, 32, new float[32 * Q4eLoraKit.Rank], new float[Q4eLoraKit.Rank * rig.Config.HiddenSize])]);
        var ids = Ids(8, rig.Config.VocabSize);
        var before = Vk(rig, ids, 0, null);
        Assert.True(rig.Vk.SupportsRuntimeLora);
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(rig.Vk, bad));
        Assert.Contains(proj, ex.Message);
        Assert.Throws<LoraNotSupportedException>(() => rig.Vk.Forward(ids, Pos(ids.Length), -1, (IKvCache?)null, bad));
        Assert.Equal(before, Vk(rig, ids, 0, null));   // the refused call advanced nothing
    }

    [SkippableFact]
    public void WrongLayerKind_AndWrongShape_AreRefusedWithTheSite()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        using var rig = Rig(spvDir);
        int hidden = rig.Config.HiddenSize;
        var ids = Ids(6, rig.Config.VocabSize);
        LoraAdapter One(int layer, string proj, int i, int o) => kit.Adapter("bad", [new Q4eLoraKit.Site(layer, proj, i, o, new float[o * Q4eLoraKit.Rank], new float[Q4eLoraKit.Rank * i])]);
        var qsaOnGdn = One(0, "q_proj", hidden, 2 * rig.Config.NumAttentionHeads * rig.Config.HeadDim);
        Assert.Contains("Gated-DeltaNet layer", Assert.Throws<LoraNotSupportedException>(() => rig.Vk.RequireAdapterAcceptable(qsaOnGdn)).Message);
        var unfused = One(3, "q_proj", hidden, rig.Config.NumAttentionHeads * rig.Config.HeadDim);   // the QSA q_proj is the FUSED q|gate projection
        Assert.Contains("does not match", Assert.Throws<LoraNotSupportedException>(() => rig.Vk.Forward(ids, Pos(ids.Length), -1, (IKvCache?)null, unfused)).Message);
        var oob = One(rig.Config.NumLayers, "o_proj", rig.Config.NumAttentionHeads * rig.Config.HeadDim, hidden);
        Assert.Contains("layers", Assert.Throws<LoraNotSupportedException>(() => rig.Vk.RequireAdapterAcceptable(oob)).Message);
    }

    // ─────────────────────────────── MTP overloads ───────────────────────────────

    [SkippableFact]
    public void MtpVerifyOverloads_ApplyTheAdapter_AndTheDraftHeadStaysBase()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var kit = Kit();
        var geo = Qwen4ExpRandomGguf.Experts512 with { Layers = 8 };
        using var rig = Rig(spvDir, geo: geo);
        string head = Path.Combine(Path.GetTempPath(), $"dotllm-q4e-lora-mtp-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(geo, Q4eQuant.F32));
        try
        {
            rig.Cpu.AttachMtpHead(head);
            rig.Vk.AttachMtpHead(head);
            var ad = kit.Adapter("mtp", Q4eLoraKit.Sites(rig.Config, seed: 41, [1, 5], factorScale: 0.3f));
            var ids = Ids(24, rig.Config.VocabSize);
            int T = ids.Length;

            var noMtp = Vk(rig, ids, 0, ad);
            var plain = Vk(rig, ids, 0, null);
            using var st = rig.Vk.CreateMtpState()!;
            var withMtp = LastRow(rig.Vk.Forward(ids, Pos(T), -1, (IKvCache?)null, ad, st));
            float mtpGap = RelL2(noMtp, withMtp);   // the 6-argument overload applies the adapter (it used to refuse); the head absorb leaves the logits within ULP-level noise
            _out.WriteLine($"logits with vs without the MTP absorb under the adapter: {mtpGap:E3}");
            Assert.True(mtpGap < 1e-5f, $"MTP absorb moved the adapter logits by {mtpGap:E3}");
            Assert.NotEqual(plain, withMtp);

            // the draft head is the base model's on both backends: same draft logits after the same adapter-applied trunk
            using var cst = rig.Cpu.CreateMtpState()!;
            rig.Cpu.Forward(ids, Pos(T), -1, (IKvCache?)null, ad, cst).Dispose();
            int tok = 9;
            var cpuDraft = LastRow(rig.Cpu.ForwardMtp(cst, tok, T));
            var vkDraft = LastRow(rig.Vk.ForwardMtp(st, tok, T));
            float gap = RelL2(cpuDraft, vkDraft);
            _out.WriteLine($"draft logits vk-vs-cpu after an adapter-applied trunk: {gap:E3}");
            Assert.True(gap < 0.02f, $"draft head diverged between backends: {gap:E3}");
        }
        finally { try { File.Delete(head); } catch (IOException) { } }
    }
}
