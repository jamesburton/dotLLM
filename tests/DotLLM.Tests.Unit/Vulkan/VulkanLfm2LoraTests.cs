using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using DotLLM.Tests.Unit.Models.Lfm2Moe;
using Xunit;
using Xunit.Abstractions;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan LFM2 / LFM2.5-MoE model, non-MoE sites (#2167, epic #2143). The fixture is the synthetic 3-layer model of
/// <see cref="VulkanLfm2PackedParityTests"/>, extended to five layers so every site kind occurs twice or more (a cross-layer mix-up is visible): 0 = short-conv + dense FFN, 1 = attention + dense FFN, 2 = short-conv + MoE, 3 = attention + MoE, 4 = short-conv + MoE.
/// Projections are F32 (oracle arms) or Q4_0 / Q8_0 (the packed-base arm); routed banks are Q4_0 (the only bank type the Vulkan LFM2 loader accepts).
/// Oracle: the same adapter MERGED into the F32 projection weights of an identical Vulkan model (factors rounded to F16 exactly as the device stores them, so only accumulation order differs).
/// <para>
/// Where the oracle is exact: the Q4_0 routed-expert kernels quantise their input activations to q8_1, so a last-bit accumulation-order difference upstream of a MoE layer
/// can tip one int8 rounding step and move the final logits by ~1e-4 (measured: out_proj seed 23, 4.8e-4 on the Radeon 8060S; the CPU model shows the same on this fixture
/// and none with F32 banks). The per-site checks are therefore made at the adapted projection's own output (<see cref="VulkanLfm2MoeTransformerModel.ProbesForTest"/>) and at the
/// end of the adapted layer's operator / dense FFN, where nothing quantised lies between the hook and the comparison; the final-logit comparison through the MoE layers is kept
/// as a separate, looser, measured bound (<see cref="QuantTol"/>).
/// </para>
/// </summary>
[Collection("VulkanKernels")]
[Trait("Category", "GPU")]
public sealed unsafe class VulkanLfm2LoraTests(ITestOutputHelper output) : IDisposable
{
    private readonly List<IDisposable> _owned = [];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-vk-lfm2-lora-" + Guid.NewGuid().ToString("N"));
    private string? _spvDir;
    private VulkanDevice? _device;

    public void Dispose()
    {
        foreach (var d in Enumerable.Reverse(_owned)) d.Dispose();
        _device?.Dispose();
        if (Directory.Exists(_dir)) Directory.Delete(_dir, true);
    }

    // proj -> (GGUF tensor, in, out, layers that have it)
    internal static readonly (string Proj, string Tensor, int In, int Out, int[] Layers)[] SiteTable =
    [
        ("in_proj", "shortconv.in_proj", 32, 96, [0, 2, 4]),
        ("out_proj", "shortconv.out_proj", 32, 32, [0, 2, 4]),
        ("q_proj", "attn_q", 32, 32, [1, 3]),
        ("k_proj", "attn_k", 32, 16, [1, 3]),
        ("v_proj", "attn_v", 32, 16, [1, 3]),
        ("o_proj", "attn_output", 32, 32, [1, 3]),
        ("gate_proj", "ffn_gate", 32, 64, [0, 1]),
        ("up_proj", "ffn_up", 32, 64, [0, 1]),
        ("down_proj", "ffn_down", 64, 32, [0, 1]),
    ];

    public static IEnumerable<object[]> SiteRank()
        => SiteTable.SelectMany(s => new[] { 3, 17 }.Select(r => new object[] { s.Proj, r }));

    private static Func<int, string, bool> OnlySite(string proj) => (_, p) => p == proj;

    /// <summary>One F16-exact adapter: for each selected site, factors from a seeded RNG; <paramref name="alpha"/> / rank is the runtime scale.</summary>
    private LoraAdapter MakeAdapter(int rank, float alpha, Func<int, string, bool> select, int seed = 2167)
    {
        var ad = new LoraAdapter("vk-lfm2-test", rank, alpha, SiteTable.Select(s => s.Proj).ToArray());
        foreach (var s in SiteTable)
            foreach (int layer in s.Layers)
            {
                if (!select(layer, s.Proj)) continue;
                var rng = new Random(seed + layer * 101 + s.Proj.Sum(c => (int)c) % 997);
                nint a = LoraAdapter.AllocAligned((long)s.Out * rank), b = LoraAdapter.AllocAligned((long)rank * s.In);
                for (int i = 0; i < s.Out * rank; i++) ((float*)a)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.35f;
                for (int i = 0; i < rank * s.In; i++) ((float*)b)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.35f;
                ad.AddLayerWeights(layer, s.Proj, new LoraLayerWeights(a, b, s.In, s.Out));
            }
        _owned.Add(ad);
        return ad;
    }

    private static float RoundHalf(float v) => (float)(Half)v;

    /// <summary>The merged-weights edit: W += sum_r A16[o,r] * Half(B[r,i] * alpha/rank) for every adapted site (exactly the factors the device holds).</summary>
    private static Func<string, float[], float[]> MergeEdit(LoraAdapter ad)
    {
        float scale = ad.Alpha / ad.Rank;
        return (name, values) =>
        {
            foreach (var s in SiteTable)
                foreach (int layer in s.Layers)
                {
                    if (name != $"blk.{layer}.{s.Tensor}.weight" || ad.GetLayerWeights(layer, s.Proj) is not { } w) continue;
                    float* a = (float*)w.AHandle, b = (float*)w.BHandle;
                    for (int o = 0; o < s.Out; o++)
                        for (int i = 0; i < s.In; i++)
                        {
                            float acc = 0;
                            for (int r = 0; r < ad.Rank; r++) acc += RoundHalf(a[o * ad.Rank + r]) * RoundHalf(b[r * s.In + i] * scale);
                            values[o * s.In + i] += acc;
                        }
                }
            return values;
        };
    }

    internal static ModelConfig Config => new()
    {
        Architecture = Architecture.Lfm2Moe, HiddenSize = 32, VocabSize = 48, IntermediateSize = 64,
        NumLayers = 5, NumAttentionHeads = 4, NumKvHeads = 2, HeadDim = 8, MaxSequenceLength = 32,
        ShortConvCacheLength = 3,
        HybridLayout = new()
        {
            LayerKind = [HybridLayerKind.ShortConv, HybridLayerKind.Attention, HybridLayerKind.ShortConv, HybridLayerKind.Attention, HybridLayerKind.ShortConv],
            HeadCountKv = [0, 2, 0, 2, 0], FeedForwardLength = [64, 64, 0, 0, 0],
        },
        Moe = new() { NumExperts = 4, NumExpertsPerTok = 2, MoeIntermediateSize = 64, MlpOnlyLayers = [0, 1], SigmoidGating = true, NormTopKProb = true, NormalizeExpertWeights = true, HasSelectionBias = true },
    };

    /// <summary>The PackedParity fixture with F32 projections, Q4_0 routed banks, and an optional edit of the F32 tensors (rng consumption is identical with or without the edit).</summary>
    /// <param name="edit">Optional edit of the F32 tensors (rng consumption is identical with or without it).</param>
    /// <param name="projQuant">Q4_0 / Q8_0 base projections instead of F32.</param>
    /// <param name="bankScale">The F16 block scale of the Q4_0 routed banks (0.012 by default; a large one drives the SwiGLU rows past the packed-down F16 guard).</param>
    internal static byte[] Build(Func<string, float[], float[]>? edit = null, QuantizationType? projQuant = null, float bankScale = 0.012f, bool untiedHead = false)
    {
        var w = new GgufWriter();
        var rng = new Random(1030);
        void Add(string name, int[] shape, bool norm = false)
        {
            int n = shape.Aggregate(1, (x, y) => x * y);
            if (projQuant is { } pq && edit is null && shape.Length == 2 && !name.Contains("embd") && !name.Contains("conv.weight") && !name.Contains("gate_inp"))
            {
                int blockBytes = pq == QuantizationType.Q4_0 ? 18 : 34, blocks = n / 32;
                byte[] q = new byte[blocks * blockBytes];
                rng.NextBytes(q);
                for (int i = 0; i < blocks; i++) BitConverter.TryWriteBytes(q.AsSpan(i * blockBytes, 2), BitConverter.HalfToInt16Bits((Half)(pq == QuantizationType.Q4_0 ? 0.012f : 0.0015f)));
                w.AddTensor(name, shape, (uint)pq, q);
                return;
            }
            float[] values = Enumerable.Range(0, n).Select(_ => norm ? 1f : (float)(rng.NextDouble() * 2 - 1) * 0.12f).ToArray();
            if (edit is not null) values = edit(name, values);
            w.AddTensor(name, shape, (uint)QuantizationType.F32, MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
        }
        void Bank(string name, int[] shape)
        {
            int blocks = shape.Aggregate(1, (x, y) => x * y) / 32;
            byte[] bytes = new byte[blocks * 18];
            rng.NextBytes(bytes);
            for (int i = 0; i < blocks; i++) BitConverter.TryWriteBytes(bytes.AsSpan(i * 18, 2), BitConverter.HalfToInt16Bits((Half)bankScale));
            w.AddTensor(name, shape, (uint)QuantizationType.Q4_0, bytes);
        }
        Add("token_embd.weight", [32, 48]); Add("token_embd_norm.weight", [32], true);
        for (int l = 0; l < 5; l++)
        {
            string p = $"blk.{l}.";
            Add(p + "attn_norm.weight", [32], true); Add(p + "ffn_norm.weight", [32], true);
            if (l % 2 == 0) { Add(p + "shortconv.in_proj.weight", [32, 96]); Add(p + "shortconv.out_proj.weight", [32, 32]); Add(p + "shortconv.conv.weight", [3, 32]); }
            else { Add(p + "attn_q.weight", [32, 32]); Add(p + "attn_k.weight", [32, 16]); Add(p + "attn_v.weight", [32, 16]); Add(p + "attn_output.weight", [32, 32]); Add(p + "attn_q_norm.weight", [8], true); Add(p + "attn_k_norm.weight", [8], true); }
            if (l <= 1) { Add(p + "ffn_gate.weight", [32, 64]); Add(p + "ffn_up.weight", [32, 64]); Add(p + "ffn_down.weight", [64, 32]); }
            else { Add(p + "ffn_gate_inp.weight", [32, 4]); Add(p + "exp_probs_b.bias", [4]); Bank(p + "ffn_gate_exps.weight", [32, 64, 4]); Bank(p + "ffn_up_exps.weight", [32, 64, 4]); Bank(p + "ffn_down_exps.weight", [64, 32, 4]); }
        }
        if (untiedHead) Add("output.weight", [32, 48]);   // #2333: last, so the rng stream of every other tensor equals the tied fixture's
        return w.Build();
    }

    private VulkanLfm2MoeTransformerModel Load(string name, Func<string, float[], float[]>? edit = null, QuantizationType? projQuant = null)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        _spvDir = spvDir;
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, Build(edit, projQuant));
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        _device ??= VulkanDevice.Create();
        var (loaded, _) = VulkanModelLoader.CreateFromGguf(_device, gguf, Config, spvDir);
        var model = Assert.IsType<VulkanLfm2MoeTransformerModel>(loaded);
        Assert.True(model.TrySetAllRowLogitsLimit(3));
        model.LoraTmpBf16Override = false;   // the merged oracle is exact for the F32 stage-1 tmp only (independent of a DOTLLM_LORA_TMP default change)
        _owned.Add(model);
        return model;
    }

    private Lfm2MoeTransformerModel LoadCpu(string name, QuantizationType? projQuant = null)
    {
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, Build(null, projQuant));
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        var m = Lfm2MoeTransformerModel.LoadFromGguf(gguf, Config);
        _owned.Add(m);
        return m;
    }

    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }

    /// <summary>Cached prefill (3 rows) then one decode token, on a fresh KV cache and a reset state; all logits concatenated.</summary>
    private static float[] Run(VulkanLfm2MoeTransformerModel m, ILoraAdapter? adapter)
    {
        m.ResetSequenceState();
        using var kv = m.CreateKvCache(16);
        var p = Rows(((IModel)m).Forward([1, 4, 7], [0, 1, 2], -1, kv, adapter));
        var d = Rows(((IModel)m).Forward([3], [3], -1, kv, adapter));
        return [.. p, .. d];
    }

    private static float MaxAbs(float[] a) => a.Max(MathF.Abs);
    private static float MaxDiff(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();

    // Tolerance from measured error: runtime delta (F16 factors, F32 accumulate) vs the merged F32 weight differ only by accumulation order (~1e-6 relative of the logit scale).
    // Exact only where no quantised kernel lies between the hook and the comparison (see the class remarks); the mutants below are >100x this bound.
    private static float Tol(float[] reference) => 2e-5f + 4e-5f * MaxAbs(reference);

    /// <summary>At the adapted projection's own output: the same GEMM inputs on both sides, so only the accumulation order differs (expected ~1e-7 relative).</summary>
    private static float SiteTol(float[] reference) => 5e-6f + 1e-5f * MaxAbs(reference);

    /// <summary>At the end of the adapted layer's operator / dense FFN (norms, conv, attention and residual on top of the site): still exact, a few more roundings.</summary>
    private static float LayerTol(float[] reference) => 1e-5f + 2e-5f * MaxAbs(reference);

    /// <summary>
    /// Final logits THROUGH the Q4_0 routed-expert layers: an accumulation-order difference upstream can tip one q8_1 activation step there, so this bound is measured, not derived:
    /// worst seen 4.8e-4 at a logit scale of 1.08 (Radeon 8060S, out_proj seed 23) and 7e-4 on the CPU model of this fixture; ~3x headroom on that. A dropped site of the smallest effect
    /// here (out_proj, ~1e-2) is still ~5x this bound, and the per-site checks above are the exact gate.
    /// </summary>
    private static float QuantTol(float[] reference) => Tol(reference) + 2e-3f * MaxAbs(reference);

    /// <summary><see cref="Run"/> with the given probe points captured; each point's rows are the prefill rows followed by the decode row.</summary>
    private static (float[] Logits, Dictionary<(int Layer, string Point), float[]> Probes) RunProbed(VulkanLfm2MoeTransformerModel m, ILoraAdapter? adapter, params (int Layer, string Point)[] points)
    {
        m.ProbesForTest = points;
        m.ProbeRows.Clear();
        try
        {
            float[] logits = Run(m, adapter);
            var probes = m.ProbeRows.ToDictionary(kv => kv.Key, kv => kv.Value.SelectMany(r => r).ToArray());
            foreach (var p in points) Assert.True(probes.ContainsKey(p), $"probe {p} was never reached");
            return (logits, probes);
        }
        finally
        {
            m.ProbesForTest = null;
            m.ProbeRows.Clear();
        }
    }

    /// <summary>The exact layer-level point for a site at <paramref name="layer"/>: the operator output for conv / attention sites, the FFN output for dense FFN sites.</summary>
    private static (int Layer, string Point) LayerPoint(int layer, string proj) => (layer, proj is "gate_proj" or "up_proj" or "down_proj" ? "ffn" : "operator");

    /// <summary>One site at one layer against the merged model: the projection output and the layer-level output (both exact), and the final logits (through the MoE layers, <see cref="QuantTol"/>).</summary>
    private (float SiteErr, float SiteTolV, float SiteEffect, float LayerErr, float LayerTolV, float LogitErr, float LogitTolV, float LogitEffect) CompareOneLayer(
        VulkanLfm2MoeTransformerModel model, string proj, int layer, int rank, float alpha, int seed)
    {
        var ad = MakeAdapter(rank, alpha, (l, p) => l == layer && p == proj, seed);
        var merged = Load($"merged-{proj}-{layer}-{rank}-{seed}.gguf", MergeEdit(ad));
        try
        {
            (int, string) site = (layer, proj);
            var lp = LayerPoint(layer, proj);
            var b = RunProbed(model, null, site, lp);
            var r = RunProbed(model, ad, site, lp);
            var e = RunProbed(merged, null, site, lp);
            return (MaxDiff(e.Probes[site], r.Probes[site]), SiteTol(e.Probes[site]), MaxDiff(e.Probes[site], b.Probes[site]),
                    MaxDiff(e.Probes[lp], r.Probes[lp]), LayerTol(e.Probes[lp]),
                    MaxDiff(e.Logits, r.Logits), QuantTol(e.Logits), MaxDiff(e.Logits, b.Logits));
        }
        finally
        {
            merged.Dispose(); _owned.Remove(merged);
        }
    }

    /// <summary>
    /// Every site at every layer that has it, ranks 3 and 17, prefill + decode: the adapted projection's output and the end of its operator / dense FFN match the merged model
    /// exactly; the final logits (through the Q4_0 MoE layers) within <see cref="QuantTol"/>.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(SiteRank))]
    public void RuntimeMatchesMergedWeights_PrefillAndDecode(string proj, int rank)
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        foreach (int layer in SiteTable.First(s => s.Proj == proj).Layers)
        {
            var c = CompareOneLayer(model, proj, layer, rank, rank * 0.5f, 2167);
            output.WriteLine($"{proj} layer {layer} rank {rank}: site error {c.SiteErr:E3} (tol {c.SiteTolV:E3}, effect {c.SiteEffect:E3}); layer error {c.LayerErr:E3} (tol {c.LayerTolV:E3}); "
                + $"logits error {c.LogitErr:E3} (quantised-downstream bound {c.LogitTolV:E3}, effect {c.LogitEffect:E3})");
            Assert.True(c.SiteEffect > 100 * c.SiteTolV, $"{proj} layer {layer} has no measurable effect at the site ({c.SiteEffect:E3}); the oracle could not fail");
            Assert.True(c.SiteErr < c.SiteTolV, $"{proj} layer {layer}: site output runtime vs merged {c.SiteErr:E3} >= {c.SiteTolV:E3}");
            Assert.True(c.LayerErr < c.LayerTolV, $"{proj} layer {layer}: layer output runtime vs merged {c.LayerErr:E3} >= {c.LayerTolV:E3}");
            Assert.True(c.LogitErr < c.LogitTolV, $"{proj} layer {layer}: final logits runtime vs merged {c.LogitErr:E3} >= {c.LogitTolV:E3}");
        }
        Assert.Equal(baseline, Run(model, null));   // the adapters left nothing behind
    }

    /// <summary>
    /// Any rank (#2143): ranks above the former fused-kernel limit of 32 run through the same merged-weights oracle as <see cref="RuntimeMatchesMergedWeights_PrefillAndDecode"/>
    /// (this host refused them at admission until the #2140 merge removed the cap), one site of each kind.
    /// </summary>
    [SkippableTheory]
    [InlineData("in_proj", 40)]
    [InlineData("q_proj", 40)]
    [InlineData("down_proj", 97)]
    public void RankAboveTheFormerFusedLimit_MatchesMergedWeights(string proj, int rank)
    {
        var model = Load("base.gguf");
        int layer = SiteTable.First(s => s.Proj == proj).Layers[0];
        var c = CompareOneLayer(model, proj, layer, rank, rank * 0.5f, 2167);
        output.WriteLine($"{proj} layer {layer} rank {rank}: site error {c.SiteErr:E3} (tol {c.SiteTolV:E3}, effect {c.SiteEffect:E3}); layer error {c.LayerErr:E3} (tol {c.LayerTolV:E3}); "
            + $"logits error {c.LogitErr:E3} (quantised-downstream bound {c.LogitTolV:E3}, effect {c.LogitEffect:E3})");
        Assert.True(c.SiteEffect > 100 * c.SiteTolV, $"{proj} layer {layer} has no measurable effect at the site ({c.SiteEffect:E3}); the oracle could not fail");
        Assert.True(c.SiteErr < c.SiteTolV, $"{proj} layer {layer} rank {rank}: site output runtime vs merged {c.SiteErr:E3} >= {c.SiteTolV:E3}");
        Assert.True(c.LayerErr < c.LayerTolV, $"{proj} layer {layer} rank {rank}: layer output runtime vs merged {c.LayerErr:E3} >= {c.LayerTolV:E3}");
        Assert.True(c.LogitErr < c.LogitTolV, $"{proj} layer {layer} rank {rank}: final logits runtime vs merged {c.LogitErr:E3} >= {c.LogitTolV:E3}");
    }

    /// <summary>The layer-2 operator output: every site kind is upstream of it (conv + dense layer 0, attention + dense layer 1, conv layer 2) and nothing quantised is.</summary>
    private static readonly (int Layer, string Point) AllKindsProbe = (2, "operator");

    /// <summary>All sites at once: exact at <see cref="AllKindsProbe"/>, final logits within <see cref="QuantTol"/>, and every hook dispatched.</summary>
    [SkippableFact]
    public void AllSitesTogether_MatchMerged_AndHooksRan()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(5, 7.5f, (_, _) => true);
        var merged = Load("merged.gguf", MergeEdit(ad));
        var probe = AllKindsProbe;
        var baseline = RunProbed(model, null, probe);
        var expected = RunProbed(merged, null, probe);
        long before = model.LoraSiteDispatches;
        var runtime = RunProbed(model, ad, probe);
        long dispatches = model.LoraSiteDispatches - before;
        float err = MaxDiff(expected.Probes[probe], runtime.Probes[probe]), tol = LayerTol(expected.Probes[probe]), effect = MaxDiff(expected.Probes[probe], baseline.Probes[probe]);
        float logitErr = MaxDiff(expected.Logits, runtime.Logits);
        output.WriteLine($"all sites: layer-2 operator error {err:E3} (tol {tol:E3}, effect {effect:E3}); "
            + $"logits error {logitErr:E3} (quantised-downstream bound {QuantTol(expected.Logits):E3}, effect {MaxDiff(expected.Logits, baseline.Logits):E3}); site dispatches {dispatches}");
        Assert.Equal(2 * (3 * 2 + 2 * 4 + 2 * 3), dispatches);   // prefill + decode: 3 conv layers x 2 + 2 attention layers x 4 + 2 dense layers x 3
        Assert.True(effect > 100 * tol, $"no measurable effect at the probe ({effect:E3})");
        Assert.True(err < tol, $"layer-2 operator error {err:E3}");
        Assert.True(logitErr < QuantTol(expected.Logits), $"logits error {logitErr:E3}");
    }

    [SkippableFact]
    public void AdapterEffectMatchesTheCpuModel()
    {
        var vk = Load("base.gguf");
        var cpu = LoadCpu("cpu.gguf");
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        // Uncached on both sides: the CPU model and the Vulkan model agree on the base to the Q4_0 tier; the ADAPTER effect must agree much more tightly.
        Rows2(vk, null, out float[] vkBase); Rows2(vk, ad, out float[] vkAd);
        float[] cpuBase = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, null)); cpu.ResetSequenceState();
        float[] cpuAd = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        float[] vkEffect = vkAd.Zip(vkBase, (a, b) => a - b).ToArray(), cpuEffect = cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray();
        float err = MaxDiff(vkEffect, cpuEffect);
        output.WriteLine($"effect scale {MaxAbs(cpuEffect):E3}, vulkan-vs-cpu effect error {err:E3}, base vulkan-vs-cpu {MaxDiff(vkBase, cpuBase):E3}");
        Assert.True(MaxAbs(cpuEffect) > 1e-3f, $"cpu adapter effect {MaxAbs(cpuEffect):E3} is not > 1e-3");
        Assert.True(err < 0.02f * MaxAbs(cpuEffect) + 1e-4f, $"effect error {err:E3} vs scale {MaxAbs(cpuEffect):E3}");

        static void Rows2(VulkanLfm2MoeTransformerModel m, ILoraAdapter? a, out float[] r)
        {
            m.ResetSequenceState();
            r = Rows(((IModel)m).Forward([1, 4, 7], [0, 1, 2], -1, null, a));
        }
    }

    [SkippableFact]
    public void NullAndZeroScaleAdaptersAreBitIdenticalToBase()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        var zero = MakeAdapter(6, 0f, (_, _) => true);
        float[] withZero = Run(model, zero);
        Assert.Equal(baseline, withZero);   // alpha 0 folds into B: the delta is exactly +0
        Assert.Equal(baseline, Run(model, null));
        // A non-zero adapter then base again: bit-identical to the first base run (no residue in scratch, tmp or descriptor caches).
        var live = MakeAdapter(6, 9f, (_, _) => true, seed: 99);
        Assert.NotEqual(baseline, Run(model, live));
        Assert.Equal(baseline, Run(model, null));
    }

    [SkippableFact]
    public void SwitchingAdaptersIsStableAndIsolated()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1);
        var b = MakeAdapter(4, 6f, (_, _) => true, seed: 2);
        float[] ra = Run(model, a), rb = Run(model, b), baseline = Run(model, null);
        Assert.True(MaxDiff(ra, rb) > 1e-3f && MaxDiff(ra, baseline) > 1e-3f);
        Assert.Equal(ra, Run(model, a));
        Assert.Equal(rb, Run(model, b));
        Assert.Equal(baseline, Run(model, null));
    }

    [SkippableFact]
    public void ForwardBatch_AppliesEachRequestsOwnAdapter()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        float[] withAd = Rows(((IModel)model).Forward([1, 4], [0, 1], -1, null, ad));
        float[] baseline = Rows(((IModel)model).Forward([1, 4], [0, 1], -1, null, null));
        using var s1 = model.CreateSequenceState(); using var s2 = model.CreateSequenceState();
        using var kv1 = model.CreateKvCache(8); using var kv2 = model.CreateKvCache(8);
        var rows = model.ForwardBatch(
        [
            new() { TokenIds = new[] { 1, 4 }, Positions = new[] { 0, 1 }, KvCache = kv1, SsmState = (ISsmState)s1!, Adapter = ad },
            new() { TokenIds = new[] { 1, 4 }, Positions = new[] { 0, 1 }, KvCache = kv2, SsmState = (ISsmState)s2! },
        ], -1);
        float[] r0 = Rows(rows[0]), r1 = Rows(rows[1]);
        Assert.True(MaxDiff(withAd, r0) < 1e-3f);
        Assert.True(MaxDiff(baseline, r1) < 1e-3f);
        Assert.True(MaxDiff(r0, r1) > 1e-3f);
    }

    [SkippableFact]
    public void StateAndKvAreNeverSharedAcrossAdaptersOrBase()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1);
        var b = MakeAdapter(4, 6f, (_, _) => true, seed: 2);
        // Same adapter continues fine and equals the one-shot run.
        float[] oneShot = Run(model, a);
        // base prefill, then continue under an adapter: refused (state and KV hold base history).
        model.ResetSequenceState();
        using (var kv = model.CreateKvCache(16))
        {
            Rows(((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, kv, null));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, kv, a));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, kv, b));
            // ... and the base continuation still works after the refusal (nothing was advanced).
            Rows(((IModel)model).Forward([3], [3], -1, kv, null));
        }
        // adapter prefill, then continue under base / another adapter: refused.
        model.ResetSequenceState();
        using (var kv = model.CreateKvCache(16))
        {
            Rows(((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, kv, a));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, kv, null));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [3], -1, kv, b));
            Assert.Equal(oneShot.Skip(3 * 48).ToArray(), Rows(((IModel)model).Forward([3], [3], -1, kv, a)));
        }
        // A caller-threaded state is guarded the same way, independently of the KV cache.
        using (var s = model.CreateSequenceState()!)
        {
            var ss = (ISsmState)s;
            using var kv = model.CreateKvCache(16);
            Rows(model.ForwardBatch([new() { TokenIds = new[] { 1, 4, 7 }, Positions = new[] { 0, 1, 2 }, KvCache = kv, SsmState = ss, Adapter = a }], -1)[0]);
            using var freshKv = model.CreateKvCache(16);   // a fresh KV isolates the state guard
            Assert.Throws<LoraStateConflictException>(() => model.ForwardBatch([new() { TokenIds = new[] { 3 }, Positions = new[] { 3 }, KvCache = freshKv, SsmState = ss, Adapter = b }], -1));
            // A new sequence (position 0) under another adapter drops the stale history and equals a run on a fresh state.
            using var kv2 = model.CreateKvCache(16);
            float[] restarted = Rows(model.ForwardBatch([new() { TokenIds = new[] { 1, 4, 7 }, Positions = new[] { 0, 1, 2 }, KvCache = kv2, SsmState = ss, Adapter = b }], -1)[0]);
            using var s3 = model.CreateSequenceState()!; using var kv3 = model.CreateKvCache(16);
            float[] fresh = Rows(model.ForwardBatch([new() { TokenIds = new[] { 1, 4, 7 }, Positions = new[] { 0, 1, 2 }, KvCache = kv3, SsmState = (ISsmState)s3, Adapter = b }], -1)[0]);
            Assert.Equal(fresh, restarted);
        }
    }

    [SkippableFact]
    public void StateGuardMutant_IsDetected()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true);
        model.LoraMut = VulkanLfm2MoeTransformerModel.LoraMutantVk.NoStateGuard;
        model.ResetSequenceState();
        using var kv = model.CreateKvCache(16);
        Rows(((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, kv, null));
        // With the guard removed the base history is silently continued under the adapter: the very defect the real guard refuses.
        var ex = Record.Exception(() => ((IModel)model).Forward([3], [3], -1, kv, a));
        Assert.Null(ex);
    }

    /// <summary>Each site mutant must fail the exact oracle at <see cref="AllKindsProbe"/> (the control, the real implementation, passes it on the same fixture).</summary>
    [SkippableTheory]
    [InlineData("SkipConv")]
    [InlineData("SkipAttention")]
    [InlineData("SkipDense")]
    [InlineData("WrongLayer")]
    public void Mutants_MustFailTheMergedOracle(string mutantName)
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(5, 7.5f, (_, _) => true);
        var merged = Load("merged.gguf", MergeEdit(ad));
        var probe = AllKindsProbe;
        float[] expected = RunProbed(merged, null, probe).Probes[probe];
        float tol = LayerTol(expected);
        float control = MaxDiff(expected, RunProbed(model, ad, probe).Probes[probe]);
        Assert.True(control < tol, $"control (real implementation) {control:E3} >= {tol:E3}");
        var mutant = Enum.Parse<VulkanLfm2MoeTransformerModel.LoraMutantVk>(mutantName);
        model.LoraMut = mutant;
        float err = MaxDiff(expected, RunProbed(model, ad, probe).Probes[probe]);
        output.WriteLine($"{mutant}: layer-2 operator error {err:E3} vs tol {tol:E3} (control {control:E3})");
        Assert.True(err > 10 * tol, $"mutant {mutant} survived: error {err:E3}");
    }

    /// <summary>
    /// Per-site sweep over three seeds (rank 3). Exact gate: each layer's site alone, at the projection output and at the end of its operator / dense FFN. Separately, the original
    /// all-layers adapter at the final logits, through the Q4_0 MoE layers, against <see cref="QuantTol"/>; rows above the exact tier are marked so the digitised ones are visible.
    /// Every row is printed before any assertion.
    /// </summary>
    [SkippableFact]
    public void ErrorSweep_PerSiteAndSeed_StaysUnderTheTolerance()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        var failures = new List<string>();
        var worst = new Dictionary<string, (float Site, float Layer, float Logit)>();
        foreach (var site in SiteTable)
            foreach (int seed in new[] { 11, 23, 37 })
            {
                float wSite = 0, wLayer = 0;
                foreach (int layer in site.Layers)
                {
                    var c = CompareOneLayer(model, site.Proj, layer, 3, 1.5f, seed);
                    output.WriteLine($"sweep {site.Proj} seed {seed} layer {layer}: site error {c.SiteErr:E3} (tol {c.SiteTolV:E3}, effect {c.SiteEffect:E3}); layer error {c.LayerErr:E3} (tol {c.LayerTolV:E3})");
                    if (!(c.SiteEffect > 100 * c.SiteTolV)) failures.Add($"{site.Proj} seed {seed} layer {layer}: site effect {c.SiteEffect:E3} too small to test");
                    if (!(c.SiteErr < c.SiteTolV)) failures.Add($"{site.Proj} seed {seed} layer {layer}: site {c.SiteErr:E3}");
                    if (!(c.LayerErr < c.LayerTolV)) failures.Add($"{site.Proj} seed {seed} layer {layer}: layer {c.LayerErr:E3}");
                    wSite = Math.Max(wSite, c.SiteErr); wLayer = Math.Max(wLayer, c.LayerErr);
                }
                var ad = MakeAdapter(3, 1.5f, OnlySite(site.Proj), seed);
                var merged = Load($"merged-{site.Proj}-{seed}.gguf", MergeEdit(ad));
                float[] expected = Run(merged, null), runtime = Run(model, ad);
                float err = MaxDiff(expected, runtime);
                output.WriteLine($"sweep {site.Proj} seed {seed} all layers: logits error {err:E3}, effect {MaxDiff(expected, baseline):E3}, quantised-downstream bound {QuantTol(expected):E3}"
                    + (err >= Tol(expected) ? $"  (above the exact tier {Tol(expected):E3}: digitised downstream)" : ""));
                if (!(err < QuantTol(expected))) failures.Add($"{site.Proj} seed {seed} all layers: logits {err:E3}");
                worst[site.Proj] = (Math.Max(worst.GetValueOrDefault(site.Proj).Site, wSite), Math.Max(worst.GetValueOrDefault(site.Proj).Layer, wLayer), Math.Max(worst.GetValueOrDefault(site.Proj).Logit, err));
                merged.Dispose(); _owned.Remove(merged);
            }
        output.WriteLine("worst per site (site / layer / logits): " + string.Join(", ", worst.Select(kv => $"{kv.Key}={kv.Value.Site:E2}/{kv.Value.Layer:E2}/{kv.Value.Logit:E2}")));
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>
    /// The failing row of the first Radeon run (out_proj, seed 23, all three conv layers adapted: logits error 4.8e-4), stage by stage. Every point with no Q4_0 routed bank upstream
    /// must be exact; the first point above its tolerance, if any, must be the FFN output of a MoE layer (the q8_1 activation step). A per-site bug in the conv out_proj hook would
    /// instead show at that layer's out_proj or operator output, which this test refuses.
    /// </summary>
    [SkippableFact]
    public void OutProjSeed23_FirstDivergenceIsAtAQuantisedMoeLayer()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(3, 1.5f, OnlySite("out_proj"), 23);
        var merged = Load("merged-out_proj-23.gguf", MergeEdit(ad));
        var moe = Config.Moe!;
        var points = new List<(int Layer, string Point)>();
        for (int l = 0; l < Config.NumLayers; l++)
        {
            if (Config.HybridLayout!.LayerKind[l] == HybridLayerKind.ShortConv) points.Add((l, "out_proj"));
            points.Add((l, "operator"));
            points.Add((l, "ffn"));
        }
        var b = RunProbed(model, null, [.. points]);
        var r = RunProbed(model, ad, [.. points]);
        var e = RunProbed(merged, null, [.. points]);
        (int Layer, string Point)? first = null;
        var exactFailures = new List<string>();
        var moeFfnErrors = new List<string>();
        foreach (var p in points)
        {
            float err = MaxDiff(e.Probes[p], r.Probes[p]);
            float tol = p.Point == "out_proj" ? SiteTol(e.Probes[p]) : LayerTol(e.Probes[p]);
            bool bankUpstream = Enumerable.Range(0, p.Layer).Any(moe.IsMoeLayer) || (p.Point == "ffn" && moe.IsMoeLayer(p.Layer));
            output.WriteLine($"layer {p.Layer} {p.Point,-8}: error {err:E3}, tol {tol:E3}, effect {MaxDiff(e.Probes[p], b.Probes[p]):E3}"
                + (bankUpstream ? "  [Q4_0 bank upstream]" : "") + (err >= tol ? "  ABOVE" : ""));
            if (err >= tol) first ??= p;
            if (p.Point == "ffn" && moe.IsMoeLayer(p.Layer)) moeFfnErrors.Add($"layer {p.Layer} ffn {err:E3} (tol {tol:E3})");
            if (!bankUpstream && !(err < tol)) exactFailures.Add($"layer {p.Layer} {p.Point}: {err:E3} >= {tol:E3}");
        }
        float logitErr = MaxDiff(e.Logits, r.Logits);
        output.WriteLine($"final logits: error {logitErr:E3}, exact tier {Tol(e.Logits):E3}, quantised-downstream bound {QuantTol(e.Logits):E3}; first point above its tolerance: {(first is { } f0 ? $"layer {f0.Layer} {f0.Point}" : "none")}");
        Assert.True(exactFailures.Count == 0, "not exact with no quantised layer upstream (a per-site bug): " + string.Join("; ", exactFailures));
        if (first is { } f)
            Assert.True(f.Point == "ffn" && moe.IsMoeLayer(f.Layer), $"first divergence at layer {f.Layer} {f.Point}, which is not a Q4_0 MoE FFN output; "
                + $"the MoE FFN outputs were {string.Join(", ", moeFfnErrors)} (a sub-tolerance flip there that a later operator amplifies lands here too: compare with the bank-free points, which passed)");
        Assert.True(logitErr < QuantTol(e.Logits), $"logits {logitErr:E3}");
    }

    /// <summary>F16 factor bytes of <paramref name="ad"/>: <c>2 * rank * (in + out)</c> per adapted (layer, site).</summary>
    private static long F16FactorBytes(LoraAdapter ad)
        => SiteTable.Sum(s => s.Layers.Count(l => ad.GetLayerWeights(l, s.Proj) is not null) * 2L * ad.Rank * (s.In + s.Out));

    /// <summary>
    /// Runs the footprint protocol on a packed-base model: a base forward and a warm-up adapter forward (same rank and rows, so the delta kernels and the stage-1 tmp exist), then the
    /// measured adapter forward. Returns the device live-byte growth over the measured forward and the adapter factors' allocated bytes, and asserts the model's own footprint and the
    /// resident projection types did not move.
    /// </summary>
    private (float[] Base, float[] Adapted, long Growth, long FactorAllocated) PackedFootprint(VulkanLfm2MoeTransformerModel vk, LoraAdapter ad, string quant)
    {
        vk.ResetSequenceState();
        float[] vkBase = Rows(((IModel)vk).Forward([1, 4, 7], [0, 1, 2], -1, null, null));
        var warm = MakeAdapter(ad.Rank, 1f, OnlySite("q_proj"), seed: 5);
        Rows(((IModel)vk).Forward([1, 4, 7], [0, 1, 2], -1, null, warm));
        long weights0 = vk.DeviceWeightBytes, model0 = vk.ComputeMemoryBytes, live0 = vk.DeviceForTest.TotalLiveBytes(), count0 = vk.DeviceForTest.LiveAllocationCount;
        var types0 = vk.ProjectionStorageTypes;
        float[] vkAd = Rows(((IModel)vk).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        long growth = vk.DeviceForTest.TotalLiveBytes() - live0, newAllocs = vk.DeviceForTest.LiveAllocationCount - count0;
        int siteLayers = SiteTable.Sum(s => s.Layers.Count(l => ad.GetLayerWeights(l, s.Proj) is not null));
        output.WriteLine($"{quant} base: projection storage {string.Join(",", types0.SelectMany(t => t).Where(t => t is not null).Distinct())}; weight bytes {weights0} -> {vk.DeviceWeightBytes}; "
            + $"model bytes {model0} -> {vk.ComputeMemoryBytes}; device live growth over the adapter forward {growth} B; adapter factors {vk.LastLoraDeviceBytes} B requested "
            + $"(F16 expected {F16FactorBytes(ad)}), {vk.LastLoraAllocatedBytes} B allocated; new live allocations {newAllocs} (expected {2 * siteLayers}: A and B per adapted site)");
        Assert.Equal(weights0, vk.DeviceWeightBytes);
        Assert.Equal(model0, vk.ComputeMemoryBytes);
        Assert.Equal(types0.SelectMany(t => t), vk.ProjectionStorageTypes.SelectMany(t => t));
        Assert.All(types0.SelectMany(t => t).Where(t => t is not null), t => Assert.True(t is QuantizationType.Q4_0 or QuantizationType.Q8_0, $"a {quant} projection is resident as {t}"));
        Assert.Equal(F16FactorBytes(ad), vk.LastLoraDeviceBytes);   // the factors themselves are F16, never widened
        return (vkBase, vkAd, growth, vk.LastLoraAllocatedBytes);
    }

    /// <summary>
    /// Real LFM2.5 checkpoints are quantized: Q4_0 / Q8_0 base projections plus a delta, with no merged oracle for packed weights.
    /// Footprint: over the adapter forward the device gains exactly the adapter's own F16 factor buffers (no widened copy of any packed projection, no new scratch), the model's
    /// weight and scratch bytes do not move, and every projection stays resident as Q4_0 / Q8_0 (precision rule 2).
    /// Effect: the adapter EFFECT (adapted minus base, per backend) is compared with the CPU model on the same GGUF. The base itself differs between the backends by the measured
    /// base distance (activation quantisation on both), and the effect difference is the difference of two such distances, so the bound is twice the base distance (+1e-3).
    /// </summary>
    [SkippableTheory]
    [InlineData("Q4_0")]
    [InlineData("Q8_0")]
    public void PackedBaseProjections_AdapterEffectMatchesTheCpuModel(string quant)
    {
        var pq = Enum.Parse<QuantizationType>(quant);
        var vk = Load($"{quant}.gguf", projQuant: pq);
        var cpu = LoadCpu($"cpu-{quant}.gguf", pq);
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        var (vkBase, vkAd, growth, factorAllocated) = PackedFootprint(vk, ad, quant);
        Assert.Equal(factorAllocated, growth);

        float[] cpuBase = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, null)); cpu.ResetSequenceState();
        float[] cpuAd = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        float[] vkEffect = vkAd.Zip(vkBase, (a, b) => a - b).ToArray(), cpuEffect = cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray();
        float err = MaxDiff(vkEffect, cpuEffect), effect = MaxAbs(cpuEffect);
        float baseDist = MaxDiff(vkBase, cpuBase), adaptedDist = MaxDiff(vkAd, cpuAd), bound = 2 * baseDist + 1e-3f;
        output.WriteLine($"{quant} base: effect scale {effect:E3}, vulkan-vs-cpu effect error {err:E3}, bound {bound:E3} (= 2 x base vulkan-vs-cpu {baseDist:E3} + 1e-3); adapted vulkan-vs-cpu {adaptedDist:E3}");
        Assert.True(bound < 0.1f * effect, $"bound {bound:E3} is not below a tenth of the effect {effect:E3}: the arm could not see a dropped adapter");
        Assert.True(err < bound, $"effect error {err:E3} vs bound {bound:E3}");

        // Steady state: a second forward with the same adapter allocates nothing at all.
        long live1 = vk.DeviceForTest.TotalLiveBytes();
        Rows(((IModel)vk).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        Assert.Equal(live1, vk.DeviceForTest.TotalLiveBytes());
    }

    /// <summary>The footprint check of <see cref="PackedBaseProjections_AdapterEffectMatchesTheCpuModel"/> can fail: a mutant that keeps a widened F16 copy of each adapted base projection is caught.</summary>
    [SkippableFact]
    public void PackedBaseFootprint_ExpansionMutantIsDetected()
    {
        var vk = Load("Q4_0-mut.gguf", projQuant: QuantizationType.Q4_0);
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        vk.LoraMut = VulkanLfm2MoeTransformerModel.LoraMutantVk.ExpandBase;
        var (_, _, growth, factorAllocated) = PackedFootprint(vk, ad, "Q4_0 ExpandBase mutant");
        long widened = SiteTable.Sum(s => (long)s.Layers.Length * s.In * s.Out * sizeof(ushort));
        output.WriteLine($"ExpandBase: growth {growth} B vs factors {factorAllocated} B (excess {growth - factorAllocated} B; F16 copies of the projections {widened} B)");
        Assert.True(growth - factorAllocated >= widened, $"the expansion was not visible in the live bytes: excess {growth - factorAllocated} B");
    }

    [SkippableFact]
    public void Admission_RefusesRoutedExpertsRouterRankAndWrongShapeBeforeAnyStateChange()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);

        // Router and routed experts apply now (#2210); what stays refused is a site that does not exist: a router or an expert on a DENSE layer, an expert outside the model, a wrong shape.
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(0, "mlp.gate", 32, 4)));
        Assert.Contains("layer 0 projection 'mlp.gate'", ex.Message);
        ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(2, "mlp.experts.9.gate_proj", 32, 64)));
        Assert.Contains("mlp.experts.9.gate_proj", ex.Message);
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(0, "mlp.experts.1.gate_proj", 32, 64)));   // layer 0 is dense
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(2, "mlp.gate", 32, 3)));                       // 4 experts, not 3
        Assert.Throws<LoraNotSupportedException>(() => ((IModel)model).Forward([1], [0], -1, null, MakeAdapterAt(2, "mlp.experts.1.down_proj", 64, 31)));

        // Wrong layer kind / wrong shape: ArgumentException from the shared validator.
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(0, "q_proj", 32, 32)));
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(MakeAdapterAt(0, "in_proj", 31, 96)));

        // No rank cap (#2143): a rank above the former fused-kernel limit (32) is admitted. RankAboveTheFormerFusedLimit_MatchesMergedWeights runs one.
        model.RequireAdapterAcceptable(MakeAdapter(40, 1f, OnlySite("q_proj")));

        // Nothing above touched the state: the base run is bit-identical, and the model-owned state was never bound to an adapter.
        Assert.Equal(baseline, Run(model, null));
        Assert.Null(model.DefaultStateOwnerForTest.Owner);
    }

    // ── router and routed experts (#2210) ────────────────────────────────────────────────────────────

    private static readonly int[] MoeLayers = [2, 3, 4];

    /// <summary>An adapter on the MoE layers: the router (32 -> 4) and/or routed experts <paramref name="experts"/> (gate / up 32 -> 64, down 64 -> 32), seeded factors.</summary>
    private LoraAdapter MakeMoeAdapter(int rank, float alpha, bool router, string[] expertKinds, int[] experts, int seed = 2210)
    {
        var ad = new LoraAdapter("vk-lfm2-moe", rank, alpha, ["mlp.gate", "mlp.experts"]);
        foreach (int layer in MoeLayers)
        {
            void Add(string proj, int inDim, int outDim)
            {
                var rng = new Random(seed + layer * 101 + proj.Sum(c => (int)c) % 997);
                nint af = LoraAdapter.AllocAligned((long)outDim * rank), bf = LoraAdapter.AllocAligned((long)rank * inDim);
                for (int i = 0; i < outDim * rank; i++) ((float*)af)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.35f;
                for (int i = 0; i < rank * inDim; i++) ((float*)bf)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.35f;
                ad.AddLayerWeights(layer, proj, new LoraLayerWeights(af, bf, inDim, outDim));
            }
            if (router) Add("mlp.gate", 32, 4);
            foreach (int e in experts)
                foreach (string kind in expertKinds)
                    Add($"mlp.experts.{e}.{kind}", kind == "down_proj" ? 64 : 32, kind == "down_proj" ? 32 : 64);
        }
        _owned.Add(ad);
        return ad;
    }

    private sealed class RoutingTap : DotLLM.Cpu.MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    /// <summary>CPU model effect (adapter minus base) and Vulkan model effect on the same GGUF and the same uncached prompt; Vulkan routes through the adapter-aware MoE path.</summary>
    private (float[] Vk, float[] Cpu, float Base) Effects(VulkanLfm2MoeTransformerModel vk, Lfm2MoeTransformerModel cpu, ILoraAdapter ad)
    {
        vk.ResetSequenceState();
        float[] vkBase = Rows(((IModel)vk).Forward([1, 4, 7], [0, 1, 2], -1, null, null));
        vk.ResetSequenceState();
        float[] vkAd = Rows(((IModel)vk).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        cpu.ResetSequenceState();
        float[] cpuBase = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, null));
        cpu.ResetSequenceState();
        float[] cpuAd = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, null, ad));
        return (vkAd.Zip(vkBase, (a, b) => a - b).ToArray(), cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray(), MaxDiff(vkBase, cpuBase));
    }

    public static IEnumerable<object[]> MoeSiteClasses() =>
    [
        ["router", true, new[] { "gate_proj" }, Array.Empty<int>()],       // router only (expert list empty: no expert sites)
        ["gate", false, new[] { "gate_proj" }, new[] { 1, 3 }],
        ["up", false, new[] { "up_proj" }, new[] { 1, 3 }],
        ["down", false, new[] { "down_proj" }, new[] { 1, 3 }],
        ["all", true, new[] { "gate_proj", "up_proj", "down_proj" }, new[] { 0, 1, 2, 3 }],
    ];

    [SkippableTheory]
    [MemberData(nameof(MoeSiteClasses))]
    public void RouterAndRoutedExperts_EffectMatchesTheCpuModel(string label, bool router, string[] kinds, int[] experts)
    {
        var vk = Load("base.gguf");
        var cpu = LoadCpu("cpu.gguf");
        var ad = SafeMoeAdapter(cpu, 6f, router, kinds, experts);
        var (vkEffect, cpuEffect, baseDiff) = Effects(vk, cpu, ad);
        float err = MaxDiff(vkEffect, cpuEffect), scale = MaxAbs(cpuEffect);
        output.WriteLine($"{label}: effect scale {scale:E3}, vulkan-vs-cpu effect error {err:E3} ({err / scale:P2}), base vulkan-vs-cpu {baseDiff:E3}, expert dispatches so far {vk.LoraExpertDispatches}");
        Assert.True(scale > 1e-2f, $"{label}: the adapter has no measurable effect on the CPU reference");
        Assert.True(err < 0.03f * scale + 1e-3f, $"{label}: effect error {err:E3} vs scale {scale:E3}");
        if (experts.Length > 0) Assert.True(vk.LoraExpertDispatches > 0, "the expert hooks never ran");
    }

    private Dictionary<int, float[]>? _biases;

    /// <summary>The fixture's per-layer selection bias, for <see cref="Lfm2RouterMargin"/>.</summary>
    private Dictionary<int, float[]> Biases() => _biases ??= Lfm2RouterMargin.Biases(Build(), _dir, MoeLayers, Config.Moe!.NumExperts);

    /// <summary>A margin-safe MoE adapter (<see cref="Lfm2RouterMargin.Pick"/>): the first seed from 2210 whose base and adapted CPU runs keep every selection gap above the margin.</summary>
    private LoraAdapter SafeMoeAdapter(Lfm2MoeTransformerModel cpu, float alpha, bool router, string[] kinds, int[] experts, bool decode = false, bool requireMoved = false)
        => Lfm2RouterMargin.Pick(seed => MakeMoeAdapter(4, alpha, router, kinds, experts, seed), 2210, cpu, Biases(), decode, requireMoved, output.WriteLine);

    /// <summary>
    /// The router delta joins the logits BEFORE the top-k: with 4 experts / top-2 it must be able to change the SELECTION, not only the weights. The adapter is the first
    /// seed (CPU-asserted, deterministic) that moves at least one selection while every base and adapted selection keeps a gap of <see cref="Lfm2RouterMargin.Margin"/>
    /// (the first Radeon run, 9f5a2000, failed with seed 2210 at an adapted gap of 8.3e-5); then the Vulkan model must follow the CPU model's effect.
    /// </summary>
    [SkippableFact]
    public void Router_ChangesTheSelectedExperts_AsOnTheCpuModel()
    {
        var cpu = LoadCpu("cpu.gguf");
        var ad = SafeMoeAdapter(cpu, 12f, router: true, [], [], requireMoved: true);
        var vk = Load("base.gguf");
        var (vkEffect, cpuEffect, baseDist) = Effects(vk, cpu, ad);
        float err = MaxDiff(vkEffect, cpuEffect), scale = MaxAbs(cpuEffect), bound = 0.03f * scale + 1e-3f;
        output.WriteLine($"selection-moving router: effect scale {scale:E3}, error {err:E3} ({err / scale:P2}), bound {bound:E3}, base vulkan-vs-cpu {baseDist:E3}");
        Assert.True(err < bound, $"router effect vulkan vs cpu {err:E3} >= bound {bound:E3} (effect scale {scale:E3}, base vulkan-vs-cpu {baseDist:E3})");
    }

    /// <summary>Cached prefill (3 rows) then one decode token on each backend (fresh KV and state), base and adapted: the adapter effect over all four rows.</summary>
    private (float[] Vk, float[] Cpu) CachedEffects(VulkanLfm2MoeTransformerModel vk, Lfm2MoeTransformerModel cpu, ILoraAdapter ad)
    {
        float[] vkEffect = Run(vk, ad).Zip(Run(vk, null), (a, b) => a - b).ToArray();
        float[] CpuRun(ILoraAdapter? a)
        {
            cpu.ResetSequenceState();
            using var kv = new DotLLM.Engine.KvCache.SimpleKvCache(cpu.AttentionLayerCount, 2, 8, 32);
            var p = Rows(((IModel)cpu).Forward([1, 4, 7], [0, 1, 2], -1, kv, a));
            var d = Rows(((IModel)cpu).Forward([3], [3], -1, kv, a));
            return [.. p, .. d];
        }
        return (vkEffect, CpuRun(ad).Zip(CpuRun(null), (a, b) => a - b).ToArray());
    }

    /// <summary>
    /// Router and routed-expert LoRA through a cached DECODE step (seqLen 1 on a filled KV and conv state, the single-token MoE routes), not only the uncached prefill:
    /// the Vulkan effect over the prefill rows and the decode row follows the CPU model's. Margin-safe adapters over the prefill and the decode token.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(MoeSiteClasses))]
    public void Decode_RouterAndRoutedExperts_EffectMatchesTheCpuModel(string label, bool router, string[] kinds, int[] experts)
    {
        var cpu = LoadCpu("cpu.gguf");
        var ad = SafeMoeAdapter(cpu, 6f, router, kinds, experts, decode: true);
        var vk = Load("base.gguf");
        var (vkEffect, cpuEffect) = CachedEffects(vk, cpu, ad);
        float err = MaxDiff(vkEffect, cpuEffect), scale = MaxAbs(cpuEffect), bound = 0.03f * scale + 1e-3f;
        float decodeErr = MaxDiff(vkEffect[^48..], cpuEffect[^48..]), decodeScale = MaxAbs(cpuEffect[^48..]);
        output.WriteLine($"{label} (prefill + decode): effect scale {scale:E3}, vulkan-vs-cpu error {err:E3}, bound {bound:E3}; decode row alone: effect {decodeScale:E3}, error {decodeErr:E3}");
        Assert.True(decodeScale > 1e-3f, $"{label}: the adapter has no measurable effect on the decode row ({decodeScale:E3})");
        Assert.True(err < bound, $"{label}: prefill + decode effect error {err:E3} >= bound {bound:E3} (decode row {decodeErr:E3})");
    }

    [SkippableTheory]
    [InlineData("SkipRouter", true, "gate_proj,up_proj,down_proj")]
    [InlineData("SkipExperts", false, "gate_proj,up_proj,down_proj")]
    [InlineData("SkipExpertDown", false, "down_proj")]
    public void MoeMutants_MustFailTheCpuEffectParity(string mutantName, bool router, string kindList)
    {
        var vk = Load("base.gguf");
        var cpu = LoadCpu("cpu.gguf");
        var ad = SafeMoeAdapter(cpu, 6f, router, kindList.Split(','), router ? [] : [1, 3]);
        var (vkOk, cpuEffect, _) = Effects(vk, cpu, ad);
        float tol = 0.03f * MaxAbs(cpuEffect) + 1e-3f;
        float control = MaxDiff(vkOk, cpuEffect);
        Assert.True(control < tol, $"control (real implementation) vulkan-vs-cpu effect error {control:E3} >= tolerance {tol:E3}");
        vk.LoraMut = Enum.Parse<VulkanLfm2MoeTransformerModel.LoraMutantVk>(mutantName);
        var (vkMut, _, _) = Effects(vk, cpu, ad);
        float err = MaxDiff(vkMut, cpuEffect);
        output.WriteLine($"{mutantName}: error {err:E3} vs tolerance {tol:E3} (control {control:E3})");
        Assert.True(err > 3 * tol, $"mutant {mutantName} survived: error {err:E3} is not > 3 x tolerance {tol:E3}");
    }

    /// <summary>A zero-scale MoE adapter takes the zero-scale shortcut (#2140): it runs the base forward, bit-identically; switching back from a live adapter is exact too.</summary>
    [SkippableFact]
    public void MoeAdapter_ZeroScale_IsBitIdenticalToBase_AndSwitchingBackIsExact()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        var zero = MakeMoeAdapter(4, 0f, router: true, ["gate_proj", "up_proj", "down_proj"], [0, 1, 2, 3]);
        Assert.Equal(baseline, Run(model, zero));
        var live = MakeMoeAdapter(4, 6f, router: true, ["gate_proj", "up_proj", "down_proj"], [1, 3]);
        Assert.NotEqual(baseline, Run(model, live));
        Assert.Equal(baseline, Run(model, null));   // nothing left behind: the base routes are bit-identical again
    }

    /// <summary>
    /// A LIVE scale with all-zero B factors: the shortcut does not apply, so the adapter-aware MoE routes run (indexed kernels instead of the grouped coopmat ones, no fused
    /// single-token layer) and every delta is exactly zero; the result may differ from the base routes by kernel noise only.
    /// </summary>
    [SkippableFact]
    public void MoeAdapter_ZeroFactors_LiveScale_StaysWithinNoiseOfBase()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        var ad = MakeMoeAdapter(4, 6f, router: true, ["gate_proj", "up_proj", "down_proj"], [0, 1, 2, 3]);
        foreach (var (_, _, _, w) in ad.EnumerateWeights()!)
            new Span<float>((void*)w.BHandle, w.InputDim * ad.Rank).Clear();
        long before = model.LoraExpertDispatches;
        float[] zeroDelta = Run(model, ad);
        float d = MaxDiff(baseline, zeroDelta);
        output.WriteLine($"live-scale zero-factor MoE adapter vs base: max difference {d:E3} (tol {Tol(baseline):E3}), expert dispatches {model.LoraExpertDispatches - before}");
        Assert.True(model.LoraExpertDispatches > before, "the adapter-aware expert routes did not run (the shortcut must not apply to a live scale)");
        Assert.True(d < Tol(baseline), $"zero-factor MoE adapter vs base {d:E3} >= {Tol(baseline):E3}");
    }

    /// <summary>
    /// The upload (and its device-memory admission) runs before the conv state is reset or bound: a refused upload leaves the state, its history and its owner as they were,
    /// so the base sequence it interrupted continues and equals the uninterrupted run.
    /// </summary>
    [SkippableFact]
    public void RefusedUpload_LeavesStateAndOwnerUnchanged_AndBaseContinues()
    {
        var model = Load("base.gguf");
        float[] oneShot = Run(model, null);
        var ad = MakeAdapter(4, 6f, (_, _) => true, seed: 7);
        model.ResetSequenceState();
        using var kv = model.CreateKvCache(16);
        Rows(((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, kv, null));
        var ownerBefore = model.DefaultStateOwnerForTest;
        Exception? refused;
        VulkanLoraAdmission.FreeBytesOverride = () => 0;
        try
        {
            using var kv2 = model.CreateKvCache(16);
            refused = Record.Exception(() => ((IModel)model).Forward([1, 4, 7], [0, 1, 2], -1, kv2, ad));   // a new sequence on the model-owned state, refused at upload
        }
        finally { VulkanLoraAdmission.FreeBytesOverride = null; }
        output.WriteLine($"refused: {refused?.GetType().Name}: {refused?.Message}");
        Assert.True(refused is not null, "the upload was not refused with no free device memory");
        Assert.True(model.DefaultStateOwnerForTest == ownerBefore, $"the state owner moved from {ownerBefore} to {model.DefaultStateOwnerForTest} on a refused upload");
        float[] next = Rows(((IModel)model).Forward([3], [3], -1, kv, null));
        Assert.Equal(oneShot.Skip(3 * 48).ToArray(), next);
    }

    /// <summary>An adapter that gains an entry after it was admitted (and uploaded) is refused, typed, instead of running its stale cached upload.</summary>
    [SkippableFact]
    public void AnAdapterChangedAfterAdmission_IsRefused()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(4, 6f, OnlySite("q_proj"));
        Run(model, ad);
        ad.AddLayerWeights(1, "k_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(16 * 4), LoraAdapter.AllocAligned(4 * 32), 32, 16));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Run(model, ad));
        Assert.Contains("changed after it was first admitted", ex.Message);
    }

    private LoraAdapter MakeAdapterAt(int layer, string proj, int inDim, int outDim)
    {
        var ad = new LoraAdapter("bad", 2, 2f, [proj]);
        ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)outDim * 2), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
        _owned.Add(ad);
        return ad;
    }

    [SkippableFact]
    public void SupportsRuntimeLora_IsTrue() => Assert.True(Load("base.gguf").SupportsRuntimeLora);
}
