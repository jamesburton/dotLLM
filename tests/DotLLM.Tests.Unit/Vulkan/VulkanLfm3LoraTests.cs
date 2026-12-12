using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Lfm3;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan LFM3 model (#2204): the shared contract <see cref="Lfm3LoraSites"/> on the synthetic 4-layer fixture of <see cref="Lfm3LoraTests"/> (conv, sliding attention, conv, global attention with a partial
/// rotary, sandwich norms, attn_gate). Oracle: the adapter merged into the F32 weights of an identical Vulkan model (factors rounded to F16 as the device stores them); a Q8_0-base arm compares the adapter effect with the CPU model.
/// </summary>
[Collection("VulkanKernels")]
[Trait("Category", "GPU")]
public sealed unsafe class VulkanLfm3LoraTests(ITestOutputHelper output) : IDisposable
{
    private readonly List<IDisposable> _owned = [];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-vk-lfm3-lora-" + Guid.NewGuid().ToString("N"));
    private VulkanDevice? _device;

    public void Dispose()
    {
        foreach (var d in Enumerable.Reverse(_owned)) d.Dispose();
        _device?.Dispose();
        if (Directory.Exists(_dir)) Directory.Delete(_dir, true);
    }

    private static readonly (string Proj, string Tensor, int In, int Out, int[] Layers)[] SiteTable = Lfm3LoraTests.SiteTable;
    public static IEnumerable<object[]> SiteRank() => SiteTable.SelectMany(s => new[] { 3, 17 }.Select(r => new object[] { s.Proj, r }));
    private static Func<int, string, bool> OnlySite(string proj) => (_, p) => p == proj;

    private LoraAdapter MakeAdapter(int rank, float alpha, Func<int, string, bool> select, int seed = 2204)
    {
        var ad = new LoraAdapter("vk-lfm3-test", rank, alpha, SiteTable.Select(s => s.Proj).ToArray());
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

    private VulkanLfm3TransformerModel Load(string name, Func<string, float[], float[]>? edit = null, bool q8 = false)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, Lfm3LoraTests.Build(edit, q8));
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        _device ??= VulkanDevice.Create();
        var (loaded, _) = VulkanModelLoader.CreateFromGguf(_device, gguf, Lfm3LoraTests.Config, spvDir);
        var model = Assert.IsType<VulkanLfm3TransformerModel>(loaded);
        Assert.True(model.TrySetAllRowLogitsLimit(5));
        model.LoraTmpBf16Override = false;   // the merged oracle and its tolerance are for the F32 stage-1 tmp (BF16 is the default since #2142)
        _owned.Add(model);
        return model;
    }

    private static float[] Rows(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray(); }
    private static float MaxAbs(float[] a) => a.Max(MathF.Abs);
    private static float MaxDiff(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();
    private static float Tol(float[] reference) => 2e-5f + 4e-5f * MaxAbs(reference);

    /// <summary>At the adapted projection's own output: the same GEMM inputs on both sides, only the accumulation order differs (expected ~1e-7 relative).</summary>
    private static float SiteTol(float[] reference) => 5e-6f + 1e-5f * MaxAbs(reference);

    /// <summary>At the end of the adapted layer's operator / dense FFN, where nothing between the site and the point rounds below F32.</summary>
    private static float LayerTol(float[] reference) => 1e-5f + 2e-5f * MaxAbs(reference);

    /// <summary>
    /// Final logits, which pass through the attention layers. The prefill attention kernel (GQA flash, cooperative matrix) rounds Q (and K / V) to F16 by default, so a
    /// last-bit accumulation-order difference upstream of an attention layer can tip one F16 rounding step. Measured, not derived: Radeon run at 0cb705c0, out_proj rank 3
    /// 4.4e-4 and up_proj rank 3 2.3e-4 at a logit scale of ~1.8; a CPU emulation of this fixture with F16-rounded Q/K/V gave 5 of 120 (site, rank, seed) rows above the
    /// exact tier (worst 5.0e-4, out_proj rank 3 seed 2204) and 0 of 120 with F32 attention. About 4x headroom; the smallest site effect here (~0.2) is ~30x this bound.
    /// </summary>
    private static float AttnTol(float[] reference) => Tol(reference) + 2e-3f * MaxAbs(reference);

    /// <summary><see cref="Run"/> with probe points captured; each point's rows are the prefill rows followed by the decode row.</summary>
    private static (float[] Logits, Dictionary<(int Layer, string Point), float[]> Probes) RunProbed(VulkanLfm3TransformerModel m, ILoraAdapter? adapter, params (int Layer, string Point)[] points)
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

    /// <summary>
    /// The exact layer-level point for a site, or null: conv sites at the operator output, dense sites at the FFN output, attn_gate and o_proj at the operator output (the
    /// attention core's inputs are the base model's). q / k / v feed the F16-rounding attention kernel themselves, so their layer output is not an exact comparison.
    /// </summary>
    private static (int Layer, string Point)? LayerPoint(int layer, string proj) => proj switch
    {
        Lfm3LoraSites.QProj or Lfm3LoraSites.KProj or Lfm3LoraSites.VProj => null,
        Lfm3LoraSites.GateProj or Lfm3LoraSites.UpProj or Lfm3LoraSites.DownProj => (layer, "ffn"),
        _ => (layer, "operator"),
    };

    private static readonly int[] Prompt = [1, 4, 7, 2, 9];
    private static readonly int[] PromptPos = [0, 1, 2, 3, 4];
    private const int V = Lfm3LoraTests.V;

    /// <summary>Cached prefill (5 rows, crosses the sliding window of 4) then one decode token; all logits concatenated.</summary>
    private static float[] Run(VulkanLfm3TransformerModel m, ILoraAdapter? adapter)
    {
        m.ResetSequenceState();
        using var kv = m.CreateKvCache(16);
        var p = Rows(((IModel)m).Forward(Prompt, PromptPos, -1, kv, adapter));
        var d = Rows(((IModel)m).Forward([3], [5], -1, kv, adapter));
        return [.. p, .. d];
    }

    /// <summary>
    /// Every site at every layer that has it, ranks 3 and 17, prefill + decode, one layer's site at a time: the projection output and (where exact, <see cref="LayerPoint"/>)
    /// the layer output match the merged model to the accumulation-order tier; the final logits within <see cref="AttnTol"/>. Every row is printed before any assertion.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(SiteRank))]
    public void RuntimeMatchesMergedWeights_PrefillAndDecode(string proj, int rank)
    {
        var model = Load("base.gguf");
        float[] baselineLogits = Run(model, null);
        var failures = new List<string>();
        foreach (int layer in SiteTable.First(t => t.Proj == proj).Layers)
        {
            var ad = MakeAdapter(rank, rank * 0.5f, (l, p) => l == layer && p == proj);
            var merged = Load($"merged-{proj}-{layer}-{rank}.gguf", MergeEdit(ad));
            (int, string) site = (layer, proj);
            var lp = LayerPoint(layer, proj);
            (int, string)[] points = lp is { } l2 ? [site, l2] : [site];
            var b = RunProbed(model, null, points);
            var r = RunProbed(model, ad, points);
            var e = RunProbed(merged, null, points);
            float siteErr = MaxDiff(e.Probes[site], r.Probes[site]), siteTol = SiteTol(e.Probes[site]), siteEffect = MaxDiff(e.Probes[site], b.Probes[site]);
            float logitErr = MaxDiff(e.Logits, r.Logits), logitTol = AttnTol(e.Logits), logitEffect = MaxDiff(e.Logits, b.Logits);
            string layerText = "layer output: not exact (feeds the F16-rounding attention)";
            if (lp is { } lpt)
            {
                float layerErr = MaxDiff(e.Probes[lpt], r.Probes[lpt]), layerTol = LayerTol(e.Probes[lpt]);
                layerText = $"{lpt.Point} error {layerErr:E3} (tol {layerTol:E3})";
                if (!(layerErr < layerTol)) failures.Add($"{proj} layer {layer} rank {rank}: {lpt.Point} output runtime vs merged {layerErr:E3} >= {layerTol:E3}");
            }
            output.WriteLine($"{proj} layer {layer} rank {rank}: site error {siteErr:E3} (tol {siteTol:E3}, effect {siteEffect:E3}); {layerText}; "
                + $"logits error {logitErr:E3} (bound {logitTol:E3}, exact tier {Tol(e.Logits):E3}, effect {logitEffect:E3})");
            if (!(siteEffect > 100 * siteTol)) failures.Add($"{proj} layer {layer} rank {rank}: site effect {siteEffect:E3} is not > 100 x tol {siteTol:E3} (the oracle could not fail)");
            if (!(siteErr < siteTol)) failures.Add($"{proj} layer {layer} rank {rank}: site output runtime vs merged {siteErr:E3} >= {siteTol:E3}");
            if (!(logitErr < logitTol)) failures.Add($"{proj} layer {layer} rank {rank}: logits runtime vs merged {logitErr:E3} >= {logitTol:E3}");
            merged.Dispose(); _owned.Remove(merged);
        }
        float[] after = Run(model, null);
        if (!after.SequenceEqual(baselineLogits)) failures.Add($"the adapters left a residue: base logits moved by {MaxDiff(after, baselineLogits):E3}");
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>
    /// All sites at once: exact at the end of layer 0's FFN (its conv and dense sites, nothing rounding below F32 upstream), final logits within <see cref="AttnTol"/>, and
    /// every hook dispatched.
    /// </summary>
    [SkippableFact]
    public void AllSitesTogether_MatchMerged_AndHooksRan()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(5, 7.5f, (_, _) => true);
        var merged = Load("merged.gguf", MergeEdit(ad));
        (int, string) probe = (0, "ffn");
        var baseline = RunProbed(model, null, probe);
        var expected = RunProbed(merged, null, probe);
        long before = model.LoraSiteDispatches;
        var runtime = RunProbed(model, ad, probe);
        long dispatches = model.LoraSiteDispatches - before;
        float layerErr = MaxDiff(expected.Probes[probe], runtime.Probes[probe]), layerTol = LayerTol(expected.Probes[probe]), layerEffect = MaxDiff(expected.Probes[probe], baseline.Probes[probe]);
        float logitErr = MaxDiff(expected.Logits, runtime.Logits), logitTol = AttnTol(expected.Logits);
        const long expectedDispatches = 2 * (2 * 2 + 2 * 5 + 4 * 3);   // 2 forwards x (2 conv layers x 2 + 2 attention layers x 5 + 4 dense layers x 3)
        output.WriteLine($"all sites: layer-0 ffn error {layerErr:E3} (tol {layerTol:E3}, effect {layerEffect:E3}); logits error {logitErr:E3} (bound {logitTol:E3}, effect {MaxDiff(expected.Logits, baseline.Logits):E3}); "
            + $"dispatches {dispatches} (expected {expectedDispatches})");
        Assert.True(dispatches == expectedDispatches, $"site dispatches {dispatches}, expected {expectedDispatches}");
        Assert.True(layerEffect > 100 * layerTol, $"no measurable effect at layer 0's FFN output ({layerEffect:E3} vs tol {layerTol:E3})");
        Assert.True(layerErr < layerTol, $"layer-0 ffn output runtime vs merged {layerErr:E3} >= {layerTol:E3}");
        Assert.True(logitErr < logitTol, $"logits runtime vs merged {logitErr:E3} >= {logitTol:E3}");
    }

    /// <summary>F16 factor bytes of <paramref name="ad"/>: <c>2 * rank * (in + out)</c> per adapted (layer, site).</summary>
    private static long F16FactorBytes(LoraAdapter ad)
        => SiteTable.Sum(s => s.Layers.Count(l => ad.GetLayerWeights(l, s.Proj) is not null) * 2L * ad.Rank * (s.In + s.Out));

    /// <summary>
    /// Footprint protocol on the Q8_0-base model (the #2198 fix: reading the model bytes before the first forward measured lazily grown scratch, not expansion): a base forward and a
    /// warm-up adapter forward (same rank and rows, so the delta kernels and the stage-1 tmp exist), then the measured adapter forward. Asserts the model's weight and scratch bytes and
    /// the resident projection types do not move and the factors are F16; returns the device live-byte growth over the measured forward and the factors' allocated bytes.
    /// </summary>
    private (float[] Base, float[] Adapted, long Growth, long FactorAllocated) Q8Footprint(VulkanLfm3TransformerModel vk, LoraAdapter ad, string label)
    {
        vk.ResetSequenceState();
        float[] vkBase = Rows(((IModel)vk).Forward(Prompt, PromptPos, -1, null, null));
        var warm = MakeAdapter(ad.Rank, 1f, OnlySite(Lfm3LoraSites.QProj), seed: 5);
        Rows(((IModel)vk).Forward(Prompt, PromptPos, -1, null, warm));
        long weights0 = vk.DeviceWeightBytes, model0 = vk.ComputeMemoryBytes, live0 = vk.DeviceForTest.TotalLiveBytes(), count0 = vk.DeviceForTest.LiveAllocationCount;
        var types0 = vk.ProjectionStorageTypes;
        float[] vkAd = Rows(((IModel)vk).Forward(Prompt, PromptPos, -1, null, ad));
        long growth = vk.DeviceForTest.TotalLiveBytes() - live0, newAllocs = vk.DeviceForTest.LiveAllocationCount - count0;
        int siteLayers = SiteTable.Sum(s => s.Layers.Count(l => ad.GetLayerWeights(l, s.Proj) is not null));
        output.WriteLine($"{label}: projection storage {string.Join(",", types0.SelectMany(t => t).Where(t => t is not null).Distinct())}; weight bytes {weights0} -> {vk.DeviceWeightBytes}; "
            + $"model bytes {model0} -> {vk.ComputeMemoryBytes}; device live growth over the adapter forward {growth} B; adapter factors {vk.LastLoraDeviceBytes} B requested "
            + $"(F16 expected {F16FactorBytes(ad)}), {vk.LastLoraAllocatedBytes} B allocated; new live allocations {newAllocs} (expected {2 * siteLayers}: A and B per adapted site)");
        Assert.True(weights0 == vk.DeviceWeightBytes, $"{label}: weight bytes moved {weights0} -> {vk.DeviceWeightBytes}");
        Assert.True(model0 == vk.ComputeMemoryBytes, $"{label}: model bytes moved {model0} -> {vk.ComputeMemoryBytes}");
        Assert.True(types0.SelectMany(t => t).SequenceEqual(vk.ProjectionStorageTypes.SelectMany(t => t)), $"{label}: resident projection types changed");
        Assert.All(types0.SelectMany(t => t).Where(t => t is not null), t => Assert.True(t == QuantizationType.Q8_0, $"a Q8_0 projection is resident as {t}"));
        Assert.True(F16FactorBytes(ad) == vk.LastLoraDeviceBytes,   // the factors themselves are F16, never widened, and every site was uploaded
            $"{label}: adapter factors {vk.LastLoraDeviceBytes} B, expected {F16FactorBytes(ad)} B (F16, all {siteLayers} adapted sites); new allocations {newAllocs}, expected {2 * siteLayers}");
        return (vkBase, vkAd, growth, vk.LastLoraAllocatedBytes);
    }

    /// <summary>
    /// Q8_0 base projections plus a delta (no merged oracle for packed weights). Footprint: over the adapter forward the device gains exactly the adapter's own F16 factor buffers (no
    /// widened copy of a packed projection, no new scratch); a second forward allocates nothing. Effect: adapted minus base per backend against the CPU model, bound twice the measured
    /// base vulkan-vs-cpu distance + 1e-3 (the effect difference is the difference of two such distances), required below a tenth of the effect.
    /// </summary>
    [SkippableFact]
    public void QuantizedBase_AdapterEffectMatchesTheCpuModel_WithoutExpandingWeights()
    {
        var vk = Load("q8.gguf", q8: true);
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, "cpu-q8.gguf");
        File.WriteAllBytes(path, Lfm3LoraTests.Build(null, true));
        var gguf = GgufFile.Open(path); _owned.Add(gguf);
        var cpu = Lfm3TransformerModel.LoadFromGguf(gguf, Lfm3LoraTests.Config); _owned.Add(cpu);
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        var (vkBase, vkAd, growth, factorAllocated) = Q8Footprint(vk, ad, "Q8_0 base");
        Assert.True(factorAllocated == growth, $"device live growth over the adapter forward {growth} B, expected exactly the factor allocations {factorAllocated} B (excess {growth - factorAllocated} B)");

        float[] cpuBase = Rows(((IModel)cpu).Forward(Prompt, PromptPos, -1, null, null)); cpu.ResetSequenceState();
        float[] cpuAd = Rows(((IModel)cpu).Forward(Prompt, PromptPos, -1, null, ad));
        float[] vkEffect = vkAd.Zip(vkBase, (a, b) => a - b).ToArray(), cpuEffect = cpuAd.Zip(cpuBase, (a, b) => a - b).ToArray();
        float err = MaxDiff(vkEffect, cpuEffect), effect = MaxAbs(cpuEffect);
        float baseDist = MaxDiff(vkBase, cpuBase), bound = 2 * baseDist + 1e-3f;
        output.WriteLine($"Q8_0 base: effect scale {effect:E3}, vulkan-vs-cpu effect error {err:E3}, bound {bound:E3} (= 2 x base vulkan-vs-cpu {baseDist:E3} + 1e-3); adapted vulkan-vs-cpu {MaxDiff(vkAd, cpuAd):E3}");
        Assert.True(bound < 0.1f * effect, $"bound {bound:E3} is not below a tenth of the effect {effect:E3}: the arm could not see a dropped adapter");
        Assert.True(err < bound, $"effect error {err:E3} vs bound {bound:E3}");

        long live1 = vk.DeviceForTest.TotalLiveBytes();
        Rows(((IModel)vk).Forward(Prompt, PromptPos, -1, null, ad));
        long live2 = vk.DeviceForTest.TotalLiveBytes();
        Assert.True(live1 == live2, $"a second adapter forward allocated {live2 - live1} B (steady state must allocate nothing)");
    }

    /// <summary>The footprint check can fail: a mutant that keeps a widened F16 copy of each adapted base projection is caught.</summary>
    [SkippableFact]
    public void QuantizedBaseFootprint_ExpansionMutantIsDetected()
    {
        var vk = Load("q8-mut.gguf", q8: true);
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        vk.LoraMut = VulkanLfm3TransformerModel.LoraMutantVk.ExpandBase;
        var (_, _, growth, factorAllocated) = Q8Footprint(vk, ad, "Q8_0 ExpandBase mutant");
        long widened = SiteTable.Sum(s => (long)s.Layers.Length * s.In * s.Out * sizeof(ushort));
        output.WriteLine($"ExpandBase: growth {growth} B vs factors {factorAllocated} B (excess {growth - factorAllocated} B; F16 copies of the projections {widened} B)");
        Assert.True(growth - factorAllocated >= widened, $"the expansion was not visible in the live bytes: excess {growth - factorAllocated} B");
    }

    [SkippableFact]
    public void NullAndZeroScaleAdaptersAreBitIdenticalToBase_AndSwitchingIsIsolated()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        Assert.Equal(baseline, Run(model, MakeAdapter(6, 0f, (_, _) => true)));
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1);
        var b = MakeAdapter(4, 6f, (_, _) => true, seed: 2);
        float[] ra = Run(model, a), rb = Run(model, b);
        Assert.True(MaxDiff(ra, rb) > 1e-3f && MaxDiff(ra, baseline) > 1e-3f, $"adapters must differ from each other ({MaxDiff(ra, rb):E3}) and from base ({MaxDiff(ra, baseline):E3}) by > 1e-3");
        Assert.Equal(ra, Run(model, a));
        Assert.Equal(rb, Run(model, b));
        Assert.Equal(baseline, Run(model, null));
    }

    [SkippableFact]
    public void ForwardBatch_AppliesEachRequestsOwnAdapter()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(4, 6f, (_, _) => true);
        float[] withAd = Rows(((IModel)model).Forward(Prompt, PromptPos, -1, null, ad));
        model.ResetSequenceState();
        float[] baseline = Rows(((IModel)model).Forward(Prompt, PromptPos, -1, null, null));
        using var s1 = model.CreateSequenceState()!; using var s2 = model.CreateSequenceState()!;
        using var kv1 = model.CreateKvCache(16); using var kv2 = model.CreateKvCache(16);
        var rows = model.ForwardBatch(
        [
            new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv1, SsmState = (ISsmState)s1, Adapter = ad },
            new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv2, SsmState = (ISsmState)s2 },
        ], -1);
        float[] r0 = Rows(rows[0]), r1 = Rows(rows[1]);
        Assert.True(MaxDiff(withAd, r0) < 1e-3f && MaxDiff(baseline, r1) < 1e-3f && MaxDiff(r0, r1) > 1e-3f,
            $"batch row 0 vs its single run {MaxDiff(withAd, r0):E3} (< 1e-3), row 1 vs base {MaxDiff(baseline, r1):E3} (< 1e-3), rows apart {MaxDiff(r0, r1):E3} (> 1e-3)");
    }

    [SkippableFact]
    public void StateAndKvAreNeverSharedAcrossAdaptersOrBase()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true, seed: 1);
        var b = MakeAdapter(4, 6f, (_, _) => true, seed: 2);
        float[] oneShot = Run(model, a);
        model.ResetSequenceState();
        using (var kv = model.CreateKvCache(16))
        {
            Rows(((IModel)model).Forward(Prompt, PromptPos, -1, kv, null));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [5], -1, kv, a));
            Rows(((IModel)model).Forward([3], [5], -1, kv, null));
        }
        model.ResetSequenceState();
        using (var kv = model.CreateKvCache(16))
        {
            Rows(((IModel)model).Forward(Prompt, PromptPos, -1, kv, a));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [5], -1, kv, null));
            Assert.Throws<LoraStateConflictException>(() => ((IModel)model).Forward([3], [5], -1, kv, b));
            Assert.Equal(oneShot.Skip(5 * V).ToArray(), Rows(((IModel)model).Forward([3], [5], -1, kv, a)));
        }
        using var s = model.CreateSequenceState()!;
        var ss = (ISsmState)s;
        using (var kv = model.CreateKvCache(16))
            Rows(model.ForwardBatch([new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv, SsmState = ss, Adapter = a }], -1)[0]);
        using (var freshKv = model.CreateKvCache(16))
            Assert.Throws<LoraStateConflictException>(() => model.ForwardBatch([new() { TokenIds = new[] { 3 }, Positions = new[] { 5 }, KvCache = freshKv, SsmState = ss, Adapter = b }], -1));
        using var kv2 = model.CreateKvCache(16);
        float[] restarted = Rows(model.ForwardBatch([new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv2, SsmState = ss, Adapter = b }], -1)[0]);
        using var s3 = model.CreateSequenceState()!; using var kv3 = model.CreateKvCache(16);
        float[] fresh = Rows(model.ForwardBatch([new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv3, SsmState = (ISsmState)s3, Adapter = b }], -1)[0]);
        Assert.Equal(fresh, restarted);
    }

    [SkippableFact]
    public void StateGuardMutant_IsDetected()
    {
        var model = Load("base.gguf");
        var a = MakeAdapter(4, 6f, (_, _) => true);
        model.LoraMut = VulkanLfm3TransformerModel.LoraMutantVk.NoStateGuard;
        model.ResetSequenceState();
        using var kv = model.CreateKvCache(16);
        Rows(((IModel)model).Forward(Prompt, PromptPos, -1, kv, null));
        Assert.Null(Record.Exception(() => ((IModel)model).Forward([3], [5], -1, kv, a)));   // the real guard refuses exactly this
    }

    /// <summary>Each site mutant must fail the merged oracle at the final logits by far more than <see cref="AttnTol"/>; the control (the real implementation) passes it on the same fixture.</summary>
    [SkippableTheory]
    [InlineData("SkipConv")]
    [InlineData("SkipAttention")]
    [InlineData("SkipAttnGate")]
    [InlineData("SkipDense")]
    [InlineData("WrongLayer")]
    public void Mutants_MustFailTheMergedOracle(string mutantName)
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(5, 7.5f, (_, _) => true);
        var merged = Load("merged.gguf", MergeEdit(ad));
        float[] expected = Run(merged, null);
        float tol = AttnTol(expected);
        float control = MaxDiff(expected, Run(model, ad));
        output.WriteLine($"control: error {control:E3} vs bound {tol:E3}");
        Assert.True(control < tol, $"control (real implementation) runtime vs merged {control:E3} >= bound {tol:E3}");
        model.LoraMut = Enum.Parse<VulkanLfm3TransformerModel.LoraMutantVk>(mutantName);
        float err = MaxDiff(expected, Run(model, ad));
        output.WriteLine($"{mutantName}: error {err:E3} vs bound {tol:E3} (control {control:E3})");
        Assert.True(err > 10 * tol, $"mutant {mutantName} survived: error {err:E3} is not > 10 x bound {tol:E3}");
    }

    [SkippableFact]
    public void Admission_RefusesBeforeAnyStateChange()
    {
        var model = Load("base.gguf");
        float[] baseline = Run(model, null);
        LoraAdapter One(int layer, string proj, int inDim, int outDim, int rank = 2)
        {
            var ad = new LoraAdapter("bad", rank, 2f, [proj]);
            ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)outDim * rank), LoraAdapter.AllocAligned((long)rank * inDim), inDim, outDim));
            _owned.Add(ad);
            return ad;
        }
        foreach (var (ad, names) in new (LoraAdapter, string)[]
        {
            (One(0, "q_proj", 32, 32), "layer 0 'q_proj'"), (One(1, "in_proj", 32, 96), "layer 1 'in_proj'"), (One(1, "q_proj", 31, 32), "factors"),
            (One(0, "mlp.experts.0.gate_proj", 32, 64), "no such site"),
        })
        {
            var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(ad));
            Assert.Contains(names, ex.Message);
            Assert.Throws<LoraNotSupportedException>(() => ((IModel)model).Forward([1], [0], -1, null, ad));
        }
        Assert.Equal(baseline, Run(model, null));
        Assert.Null(model.DefaultStateOwnerForTest.Owner);
        Assert.True(model.SupportsRuntimeLora);
    }

    /// <summary>Any rank (#2140 removed the Vulkan delta-kernel rank limit): a rank-40 q_proj adapter is admitted and matches the merged model at the site output.</summary>
    [SkippableFact]
    public void AnyRank_Rank40_MatchesMergedAtTheSite()
    {
        var model = Load("base.gguf");
        var ad = MakeAdapter(40, 20f, (l, p) => l == 1 && p == Lfm3LoraSites.QProj);
        model.RequireAdapterAcceptable(ad);
        var merged = Load("merged-rank40.gguf", MergeEdit(ad));
        (int, string) site = (1, Lfm3LoraSites.QProj);
        var b = RunProbed(model, null, site);
        var r = RunProbed(model, ad, site);
        var e = RunProbed(merged, null, site);
        float err = MaxDiff(e.Probes[site], r.Probes[site]), tol = SiteTol(e.Probes[site]), effect = MaxDiff(e.Probes[site], b.Probes[site]);
        output.WriteLine($"rank 40 q_proj: site error {err:E3} (tol {tol:E3}, effect {effect:E3})");
        Assert.True(effect > 100 * tol, $"rank-40 adapter has no measurable effect at the site ({effect:E3} vs tol {tol:E3})");
        Assert.True(err < tol, $"rank-40 site output runtime vs merged {err:E3} >= {tol:E3}");
    }

    /// <summary>
    /// The upload (and its device-memory admission) runs before the conv state is reset or bound (#2212): a refused upload leaves the state, its history and its owner as they
    /// were, so the base sequence it interrupted continues and equals the uninterrupted run. The refused call is an uncached position-0 forward, which resets the model-owned state
    /// when it gets that far, so the history check discriminates the old order as well as the owner check.
    /// </summary>
    [SkippableFact]
    public void RefusedUpload_LeavesStateAndOwnerUnchanged_AndBaseContinues()
    {
        var model = Load("base.gguf");
        float[] oneShot = Run(model, null);
        var ad = MakeAdapter(4, 6f, (_, _) => true, seed: 7);
        model.ResetSequenceState();
        using var kv = model.CreateKvCache(16);
        Rows(((IModel)model).Forward(Prompt, PromptPos, -1, kv, null));
        var ownerBefore = model.DefaultStateOwnerForTest;
        Exception? refused;
        VulkanLoraAdmission.FreeBytesOverride = () => 0;
        try { refused = Record.Exception(() => ((IModel)model).Forward(Prompt, PromptPos, -1, null, ad)); }   // a new uncached sequence on the model-owned state, refused at upload
        finally { VulkanLoraAdmission.FreeBytesOverride = null; }
        output.WriteLine($"refused: {refused?.GetType().Name}: {refused?.Message}");
        Assert.True(refused is not null, "the upload was not refused with no free device memory");
        Assert.True(model.DefaultStateOwnerForTest == ownerBefore, $"the state owner moved from {ownerBefore} to {model.DefaultStateOwnerForTest} on a refused upload");
        float[] next = Rows(((IModel)model).Forward([3], [5], -1, kv, null));
        float diff = MaxDiff(oneShot.Skip(Prompt.Length * 48).ToArray(), next);
        Assert.True(diff == 0f, $"the base sequence did not continue after the refused upload: decode row differs from the uninterrupted run by {diff:E3}");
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

    /// <summary>
    /// Batch admission (#2140): an unappliable adapter anywhere in a batch is refused before ANY request of it runs, so a request ahead of it in the batch has not advanced
    /// its KV cache or conv state.
    /// </summary>
    [SkippableFact]
    public void ForwardBatch_RefusesTheWholeBatchBeforeAnyRequestRuns()
    {
        var model = Load("base.gguf");
        var bad = new LoraAdapter("bad", 2, 2f, ["q_proj"]);
        bad.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(32 * 2), LoraAdapter.AllocAligned(2 * 32), 32, 32));   // layer 0 is a conv layer
        _owned.Add(bad);
        using var s1 = model.CreateSequenceState()!; using var s2 = model.CreateSequenceState()!;
        using var kv1 = model.CreateKvCache(16); using var kv2 = model.CreateKvCache(16);
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.ForwardBatch(
        [
            new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv1, SsmState = (ISsmState)s1 },
            new() { TokenIds = Prompt, Positions = PromptPos, KvCache = kv2, SsmState = (ISsmState)s2, Adapter = bad },
        ], -1));
        output.WriteLine($"refused: {ex.Message}");
        Assert.True(kv1.CurrentLength == 0, $"the first request ran before the batch was refused: its KV holds {kv1.CurrentLength} positions");
    }
}
