using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Flint;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Router and routed-expert LoRA on the dense Vulkan MoE host WITH QUANTIZED BANKS (#2143): the Flint fixture (4 MoE layers) takes the fast expert arms
/// (grouped Q4_1 v2 prefill, indexed MMVQ, the fused single-token layer). A router-only adapter must keep them; an adapter with routed-expert sites bypasses the
/// grouped arms for the layers that carry them and runs whichever indexed arm serves the bank (MMVQ, or the in-place scalar kernel) WITH the indexed deltas,
/// proven per arm by the expert-delta hit counters.
/// <para>
/// Oracles. Primary, same backend: the same adapter through a second Vulkan arm that reads the SAME packed weights (MMVQ vs the scalar indexed kernel by the MMVQ
/// switch; the in-place F16 kernel vs the F32 kernel over the exact F16 values), with the grouped arms OFF in both so the base runs take the same arms as the adapted
/// ones, bounded by k times the base runs' own distance between those arms. Secondary: the CPU model with the same adapter on the same GGUF, compared on the DELTA the
/// adapter makes, bounded by k times the measured base CPU-vs-Vulkan distance. Prefill rows (20) and decode rows (3) are measured and bounded SEPARATELY, since an arm
/// can run in one phase only (Q8_0: scalar prefill, MMVQ decode). Mutants must destroy both agreements.
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanTransformerModelMoeFastArmLoraTests
{
    private readonly ITestOutputHelper _output;
    public VulkanTransformerModelMoeFastArmLoraTests(ITestOutputHelper output) => _output = output;

    internal const int Prefill = 20, Decode = 3, Rank = 4;
    internal static readonly int[] MoeLayers = [2, 3, 4, 5];
    private static readonly int[] AdaptedExperts = [5, 1, 6, 2];
    /// <summary>MoE layer-forwards of one <see cref="VkRows"/> pass: every MoE layer of the prefill and of each decode step.</summary>
    private static readonly int LayerForwards = MoeLayers.Length * (1 + Decode);

    /// <summary>The Flint fixture with the routed banks in <paramref name="routed"/> (Q4_1 / Q4_0: xDiv MMVQ arm; Q8_0: the non-xDiv arm that materialises the expanded input; F16: coopmat grouped arm / in-place F16 kernel).</summary>
    internal static SyntheticFlintGguf.Options Opts(QuantizationType routed) => FlintVulkanParityTests.Q41(window: 4) with { RoutedQuant = routed };

    internal static unsafe LoraAdapter Adapter(string name, bool router, int[]? experts, float amp, float alpha = 8f)
    {
        var a = new LoraAdapter(name, Rank, alpha, ["fixture"]);
        int hidden = 256, ff = 256;
        void Add(int layer, string proj, int inDim, int outDim, int salt)
        {
            var rng = new Random(layer * 100003 + salt * 131 + 7);
            nint b = LoraAdapter.AllocAligned((long)Rank * inDim), f = LoraAdapter.AllocAligned((long)outDim * Rank);
            for (long i = 0; i < (long)Rank * inDim; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long i = 0; i < (long)outDim * Rank; i++) ((float*)f)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            a.AddLayerWeights(layer, proj, new LoraLayerWeights(f, b, inDim, outDim));
        }
        foreach (int l in MoeLayers)
        {
            if (router) Add(l, "mlp.gate", hidden, SyntheticFlintGguf.Experts, 1);
            if (experts is not null)
                foreach (int e in experts)
                {
                    Add(l, $"mlp.experts.{e}.gate_proj", hidden, ff, 10 + e * 3);
                    Add(l, $"mlp.experts.{e}.up_proj", hidden, ff, 11 + e * 3);
                    Add(l, $"mlp.experts.{e}.down_proj", ff, hidden, 12 + e * 3);
                }
        }
        return a;
    }

    internal static LoraAdapter ExpertAdapter() => Adapter("experts", router: false, experts: AdaptedExperts, amp: 0.35f);

    /// <summary>Loads through the Vulkan loader; an unexpected exception is rethrown with its full stack in the message (the runner's log shows messages, not stacks).</summary>
    private static VulkanTransformerModel Load(DotLLM.Models.Gguf.GgufFile gguf, DotLLM.Core.Models.ModelConfig config, string spv)
    {
        try { return VulkanTransformerModel.LoadFromGguf(gguf, config, spv); }
        catch (Exception ex) when (ex is not Xunit.Sdk.XunitException and not SkipException) { throw new Xunit.Sdk.XunitException($"Vulkan load failed: {ex}"); }
    }

    private static float[] VkRows(VulkanTransformerModel vk, int[] ids, ILoraAdapter? adapter, int prefill = Prefill)
    {
        try { return VkRowsCore(vk, ids, adapter, prefill); }
        catch (Exception ex) when (ex is not Xunit.Sdk.XunitException and not SkipException) { throw new Xunit.Sdk.XunitException($"Vulkan forward failed (adapter {adapter?.Name ?? "none"}): {ex}"); }
    }

    private static float[] VkRowsCore(VulkanTransformerModel vk, int[] ids, ILoraAdapter? adapter, int prefill)
    {
        int[] pos = Enumerable.Range(0, ids.Length).ToArray();
        using var cache = vk.CreateKvCache(128);
        var all = new List<float>();
        vk.TrySetAllRowLogitsLimit(prefill + 1);
        using (ITensor t = vk.Forward(ids.AsSpan(0, prefill), pos.AsSpan(0, prefill), deviceId: 0, cache, adapter))
            all.AddRange(FlintVulkanParityTests.Copy(t));
        for (int i = prefill; i < ids.Length; i++)
            using (ITensor t = vk.Forward(ids.AsSpan(i, 1), pos.AsSpan(i, 1), deviceId: 0, cache, adapter))
                all.AddRange(FlintVulkanParityTests.Copy(t));
        Assert.Equal(ids.Length * SyntheticFlintGguf.Vocab, all.Count);
        return all.ToArray();
    }

    internal static float[] CpuRows(FlintVulkanParityTests.Fixture fx, int[] ids, ILoraAdapter? adapter)
    {
        using var cpu = TransformerModel.LoadFromGguf(fx.Gguf, fx.Config, DotLLM.Core.Configuration.ThreadingConfig.SingleThreaded);
        using ITensor t = cpu.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), deviceId: -1, kvCache: null, adapter);
        var rows = FlintVulkanParityTests.Copy(t);
        Assert.Equal(ids.Length * fx.Config.VocabSize, rows.Length);   // CPU hosts return ALL rows ([tokens, vocab]); the Vulkan helper above collects every row too
        return rows;
    }

    internal static float[] Sub(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        var d = new float[a.Length];
        for (int i = 0; i < d.Length; i++) d[i] = a[i] - b[i];
        return d;
    }

    private enum Phase { All, Prefill, Decode }

    private static (int From, int To) RowsOf(Phase phase) => phase switch
    {
        Phase.Prefill => (0, Prefill),
        Phase.Decode => (Prefill, Prefill + Decode),
        _ => (0, Prefill + Decode),
    };

    /// <summary>Median over the rows of <paramref name="phase"/> of max|a - b| / max|scale| (the scale is the reference adapter delta, or the reference logits, of that row).</summary>
    private double Rel(string tag, float[] a, float[] b, float[] scale, Phase phase = Phase.All)
    {
        int vocab = SyntheticFlintGguf.Vocab;
        Assert.Equal(scale.Length, a.Length);
        Assert.Equal(scale.Length, b.Length);
        var (from, to) = RowsOf(phase);
        var rel = new double[to - from];
        for (int r = from; r < to; r++)
        {
            float num = 0, den = 0;
            for (int c = 0; c < vocab; c++)
            {
                num = MathF.Max(num, MathF.Abs(a[r * vocab + c] - b[r * vocab + c]));
                den = MathF.Max(den, MathF.Abs(scale[r * vocab + c]));
            }
            rel[r - from] = num / MathF.Max(den, 1e-9f);
        }
        double median = rel.OrderBy(x => x).ElementAt(rel.Length / 2);
        // Diagnostics for an outlier row: its own scale against the median row scale (a small-scale row inflates a per-row relative measure) and the same error
        // measured against the MEDIAN row scale instead (scale-normalised: large only when the error itself is large).
        var scales = new double[to - from];
        var nums = new double[to - from];
        for (int r = from; r < to; r++)
        {
            float num = 0, den = 0;
            for (int c = 0; c < vocab; c++) { num = MathF.Max(num, MathF.Abs(a[r * vocab + c] - b[r * vocab + c])); den = MathF.Max(den, MathF.Abs(scale[r * vocab + c])); }
            scales[r - from] = den; nums[r - from] = num;
        }
        double medScale = scales.OrderBy(x => x).ElementAt(scales.Length / 2);
        int worst = Array.IndexOf(rel, rel.Max());
        double maxNormalised = nums.Max() / Math.Max(medScale, 1e-9);
        _output.WriteLine($"[{tag} {phase}] rows={rel.Length} median rel={median:E2} max rel={rel.Max():E2} (row {from + worst}: row scale {scales[worst]:E2} vs median scale {medScale:E2}); "
            + $"max error / median scale={maxNormalised:E2}");
        return median;
    }

    /// <summary>The loader keeps Q4_x banks packed only on an integer-dot device (else it widens them to F32 and the F32 scalar arm serves them): skip the packed-bank checks there.</summary>
    private static void SkipUnlessPacked(VulkanTransformerModel vk, QuantizationType routed)
        => Skip.IfNot(vk.RoutedBankDeviceQuantTypeForTest(MoeLayers[0]) == routed, $"this device does not keep {routed} routed banks packed");

    internal static float Effect(float[] delta) => delta.Max(MathF.Abs);

    /// <summary>A derived bound is k times the measured base distance plus a floor; a bound this large or larger could not tell a mutant (~1.0) from the hook.</summary>
    private const double BoundK = 3.0, CpuFloor = 0.02, SameBackendFloor = 2e-3, MutantFloor = 0.6, BoundCeiling = 0.4;
    internal const float EffectMin = 0.05f;
    /// <summary>Base logits through two kernels over the same packed banks (MMVQ: Q8_1 activations; scalar: F32), relative to the logits' own magnitude: a wrong dequant is O(1).</summary>
    private const double KernelAgree = 0.05;
    /// <summary>
    /// MAX per-row delta error between two Vulkan arms over the same packed weights, on rows whose selections match (decode rows measured 1.6e-2 to 2.4e-2 at 6b545524;
    /// every mutant is 1.0 or more): a fixed cap, not derived, so one bad row cannot hide behind a median.
    /// </summary>
    private const double SameBackendMax = 0.1;

    private double DerivedBound(string tag, double baseDistance, double floor)
    {
        double bound = BoundK * baseDistance + floor;
        _output.WriteLine($"[{tag}] base distance {baseDistance:E2} -> bound {bound:E2}");
        Assert.True(bound < BoundCeiling, $"[{tag}] the base distance ({baseDistance:E2}) is too large for the bound ({bound:E2}) to discriminate a mutant");
        return bound;
    }

    /// <summary>
    /// Asserts, for prefill and decode rows separately, that the delta <paramref name="aAdapted"/> - <paramref name="aBase"/> matches the reference delta within k times the
    /// base distance of that phase; returns the all-rows median (for mutant checks).
    /// </summary>
    private double AssertDeltaAgrees(string tag, float[] aBase, float[] aAdapted, float[] refBase, float[] refAdapted, double floor)
    {
        float[] refDelta = Sub(refAdapted, refBase), delta = Sub(aAdapted, aBase);
        foreach (var phase in new[] { Phase.Prefill, Phase.Decode })
        {
            double bound = DerivedBound($"{tag} {phase}", Rel($"{tag} base", aBase, refBase, refDelta, phase), floor);
            double d = Rel($"{tag} delta", delta, refDelta, refDelta, phase);
            Assert.True(d < bound, $"[{tag} {phase}] the adapter delta disagrees with the reference (median {d:E2}, bound {bound:E2})");
        }
        return Rel($"{tag} delta", delta, refDelta, refDelta);
    }

    /// <summary>Secondary oracle: the CPU hook's delta, per phase within k times that phase's base CPU-vs-Vulkan distance.</summary>
    private double AssertCpuAgrees(string tag, FlintVulkanParityTests.Fixture fx, int[] ids, ILoraAdapter adapter, float[] vkBase, float[] vkAdapted)
    {
        float[] cpuBase = CpuRows(fx, ids, null), cpuAdapted = CpuRows(fx, ids, adapter);
        float effect = Effect(Sub(cpuAdapted, cpuBase));
        _output.WriteLine($"[{tag}] CPU effect {effect:E2}");
        Assert.True(effect > EffectMin, $"[{tag}] the adapter barely moves the CPU logits ({effect:E2})");
        return AssertDeltaAgrees($"{tag} cpu-vs-vk", vkBase, vkAdapted, cpuBase, cpuAdapted, CpuFloor);
    }

    /// <summary>The all-rows median CPU disagreement, unasserted (for the mutant side of a mutant test).</summary>
    private double CpuDisagreement(string tag, FlintVulkanParityTests.Fixture fx, int[] ids, ILoraAdapter adapter, float[] vkBase, float[] vkAdapted)
    {
        float[] cpuDelta = Sub(CpuRows(fx, ids, adapter), CpuRows(fx, ids, null));
        return Rel($"{tag} delta cpu-vs-vk", Sub(vkAdapted, vkBase), cpuDelta, cpuDelta);
    }

    private void AssertExpertArm(Dictionary<string, int> hits, string arm, int expected)
    {
        foreach (var p in new[] { "gate_proj", "up_proj", "down_proj" })
            Assert.True(hits.GetValueOrDefault($"experts.{p}@{arm}") == expected,
                $"expert {p} deltas rode the {arm} arm {hits.GetValueOrDefault($"experts.{p}@{arm}")} times (expected {expected}); hits: {string.Join(", ", hits.Select(kv => $"{kv.Key}={kv.Value}"))}");
    }

    /// <summary>Logits of one <see cref="VkRows"/> pass and its per-forward, per-MoE-layer expert selections (routing tap).</summary>
    private static float[] VkRowsSel(VulkanTransformerModel vk, int[] ids, ILoraAdapter? adapter, out List<(int Layer, int[] Sel)> sel)
    {
        var taps = new List<(int, int[])>();
        vk.RoutingTap = (l, s) => taps.Add((l, s));
        try { var rows = VkRows(vk, ids, adapter); sel = taps; return rows; }
        finally { vk.RoutingTap = null; }
    }

    /// <summary>
    /// Per token row: true when both passes selected the same top-k expert SET at every MoE layer. A row whose selection differs mixes other experts on one
    /// side, so its logits differ by O(their scale) with every kernel correct; such rows are excluded from the MAX bound (and counted and printed).
    /// </summary>
    private bool[] SameSelectionRows(string tag, List<(int Layer, int[] Sel)> a, List<(int Layer, int[] Sel)> b)
    {
        int topK = SyntheticFlintGguf.TopK, forward = -1, tokenBase = 0, lastLayer = int.MaxValue;
        Assert.Equal(MoeLayers.Length * (1 + Decode), a.Count);   // every MoE layer of the prefill and of each decode step was tapped
        Assert.Equal(a.Count, b.Count);
        var same = Enumerable.Repeat(true, Prefill + Decode).ToArray();
        for (int i = 0; i < a.Count; i++)
        {
            Assert.Equal(a[i].Layer, b[i].Layer);
            if (a[i].Layer <= lastLayer) { forward++; tokenBase = forward == 0 ? 0 : Prefill + forward - 1; }
            lastLayer = a[i].Layer;
            for (int t = 0; t < a[i].Sel.Length / topK; t++)
                if (!a[i].Sel.AsSpan(t * topK, topK).ToArray().Order().SequenceEqual(b[i].Sel.AsSpan(t * topK, topK).ToArray().Order()))
                {
                    same[tokenBase + t] = false;
                    _output.WriteLine($"[{tag}] selection differs: layer {a[i].Layer} row {tokenBase + t}: [{string.Join(",", a[i].Sel.AsSpan(t * topK, topK).ToArray())}] vs [{string.Join(",", b[i].Sel.AsSpan(t * topK, topK).ToArray())}]");
                }
        }
        _output.WriteLine($"[{tag}] rows with differing selections: {same.Count(s => !s)} ({string.Join(",", Enumerable.Range(0, same.Length).Where(r => !same[r]))})");
        return same;
    }

    /// <summary>Largest per-row max|a - b| / max|scale| over the rows of <paramref name="phase"/> that <paramref name="use"/> keeps.</summary>
    private double MaxRel(string tag, float[] a, float[] b, float[] scale, bool[] use, Phase phase)
    {
        int vocab = SyntheticFlintGguf.Vocab;
        var (from, to) = RowsOf(phase);
        double worst = 0; int worstRow = -1, used = 0;
        for (int r = from; r < to; r++)
        {
            if (!use[r]) continue;
            used++;
            float num = 0, den = 0;
            for (int c = 0; c < vocab; c++) { num = MathF.Max(num, MathF.Abs(a[r * vocab + c] - b[r * vocab + c])); den = MathF.Max(den, MathF.Abs(scale[r * vocab + c])); }
            double rel = num / Math.Max(den, 1e-9);
            if (rel > worst) { worst = rel; worstRow = r; }
        }
        _output.WriteLine($"[{tag} {phase}] matched rows={used}/{to - from} MAX rel={worst:E2} (row {worstRow})");
        Assert.True(used > 0, $"[{tag} {phase}] no row has the same selections on both sides: the comparison would be vacuous");
        return worst;
    }

    /// <summary>
    /// Same-backend gate (#2143 review): over the rows whose selections match on both sides in BOTH the base and the adapted runs, the MAX per-row delta error
    /// (relative to the reference delta's row scale) must stay under <see cref="SameBackendMax"/> in each phase, so an arm-specific fault on a single row is caught.
    /// </summary>
    private void AssertDeltaAgreesOnMatchedRows(string tag, float[] aBase, float[] aAdapted, float[] refBase, float[] refAdapted,
        List<(int Layer, int[] Sel)> aBaseSel, List<(int Layer, int[] Sel)> aAdaptedSel, List<(int Layer, int[] Sel)> refBaseSel, List<(int Layer, int[] Sel)> refAdaptedSel)
    {
        bool[] baseSame = SameSelectionRows($"{tag} base", aBaseSel, refBaseSel), adaptedSame = SameSelectionRows($"{tag} adapted", aAdaptedSel, refAdaptedSel);
        bool[] use = baseSame.Zip(adaptedSame, (x, y) => x && y).ToArray();
        float[] refDelta = Sub(refAdapted, refBase), delta = Sub(aAdapted, aBase);
        foreach (var phase in new[] { Phase.Prefill, Phase.Decode })
        {
            double baseMax = MaxRel($"{tag} base", aBase, refBase, refDelta, use, phase);
            double d = MaxRel($"{tag} delta", delta, refDelta, refDelta, use, phase);
            Assert.True(d < SameBackendMax, $"[{tag} {phase}] the adapter delta disagrees with the same-backend reference on a matched row (MAX {d:E2} >= {SameBackendMax:E2}; base MAX {baseMax:E2})");
        }
    }

    /// <summary>The per-forward, per-MoE-layer expert selections of one <see cref="VkRows"/> pass (via the routing tap).</summary>
    private static List<(int Layer, int[] Sel)> Selections(VulkanTransformerModel vk, int[] ids, ILoraAdapter? adapter)
    {
        var taps = new List<(int, int[])>();
        vk.RoutingTap = (l, s) => taps.Add((l, s));
        try { VkRows(vk, ids, adapter); }
        finally { vk.RoutingTap = null; }
        return taps;
    }

    /// <summary>
    /// Prints every (layer, token) whose top-k expert SET differs between two passes: a router near-tie flipped by a tiny upstream difference (Q8_1 activations vs F32)
    /// changes which experts a token mixes, so that row's delta can differ by O(its scale) with every kernel correct. Diagnostic only.
    /// </summary>
    private void PrintSelectionFlips(string tag, List<(int Layer, int[] Sel)> a, List<(int Layer, int[] Sel)> b)
    {
        int topK = SyntheticFlintGguf.TopK, flips = 0, forward = -1, tokenBase = 0, lastLayer = int.MaxValue;
        var rows = new SortedSet<int>();
        for (int i = 0; i < Math.Min(a.Count, b.Count); i++)
        {
            if (a[i].Layer <= lastLayer) { forward++; tokenBase = forward == 0 ? 0 : Prefill + forward - 1; }
            lastLayer = a[i].Layer;
            for (int t = 0; t < a[i].Sel.Length / topK; t++)
                if (!a[i].Sel.AsSpan(t * topK, topK).ToArray().Order().SequenceEqual(b[i].Sel.AsSpan(t * topK, topK).ToArray().Order()))
                {
                    flips++;
                    rows.Add(tokenBase + t);
                    _output.WriteLine($"[{tag}] selection differs: layer {a[i].Layer} row {tokenBase + t}: [{string.Join(",", a[i].Sel.AsSpan(t * topK, topK).ToArray())}] vs [{string.Join(",", b[i].Sel.AsSpan(t * topK, topK).ToArray())}]");
                }
        }
        _output.WriteLine($"[{tag}] {flips} (layer, row) selection differences; rows {(rows.Count == 0 ? "none" : string.Join(",", rows))} (taps {a.Count} vs {b.Count})");
    }

    private void ReportSelectionFlips(VulkanTransformerModel vk, int[] ids, ILoraAdapter adapter, string tag)
    {
        bool sw = vk.GenericMoeMmvqEnabled;
        try
        {
            vk.GenericMoeMmvqEnabled = true;
            var fast = Selections(vk, ids, adapter);
            vk.GenericMoeMmvqEnabled = false;
            PrintSelectionFlips(tag, fast, Selections(vk, ids, adapter));
        }
        finally { vk.GenericMoeMmvqEnabled = sw; }
    }

    private static bool IsQ4(QuantizationType qt) => qt is QuantizationType.Q4_0 or QuantizationType.Q4_1;

    /// <summary>A router-only adapter keeps the fast arms: the fused single-token layer at decode and (where the device has the grouped kernels) the grouped Q4_1 v2 prefill; the answer matches the CPU hook.</summary>
    [SkippableTheory]
    [InlineData(QuantizationType.Q4_1)]
    [InlineData(QuantizationType.Q8_0)]
    public void RouterOnlyAdapter_KeepsTheFastArms_AndMatchesTheCpuHook(QuantizationType routed)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = new FlintVulkanParityTests.Fixture(Opts(routed));
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = Adapter("router", router: true, experts: null, amp: 0.35f);

        using var vk = Load(fx.Gguf, fx.Config, spv);
        float[] baseRows = VkRows(vk, ids, null);
        long fusedBase = vk.GenericMoeDecodeFusedCount, groupedBase = vk.GroupedMoeQ4_1V2DispatchCount, mmvqBase = vk.GenericMoeMmvqLayerCount;
        var hits = new Dictionary<string, int>();
        vk.LoraSiteHits = hits;
        float[] adapted = VkRows(vk, ids, adapter);
        long fused = vk.GenericMoeDecodeFusedCount - fusedBase, grouped = vk.GroupedMoeQ4_1V2DispatchCount - groupedBase, mmvq = vk.GenericMoeMmvqLayerCount - mmvqBase;
        _output.WriteLine($"fast arms under the adapter: fusedDecode={fused} (base run {fusedBase}) groupedQ4_1v2={grouped} (base run {groupedBase}) mmvq={mmvq} (base run {mmvqBase}); router hits={hits.GetValueOrDefault("mlp.gate")}");

        Assert.True(hits.GetValueOrDefault("mlp.gate") >= LayerForwards, "the router hook did not reach every MoE layer of every forward (fused decode included)");
        if (fusedBase > 0) Assert.True(fused > 0, "the fused single-token MoE layer was bypassed by a router-only adapter");
        if (groupedBase > 0) Assert.True(grouped > 0, "the grouped Q4_1 v2 prefill arm was bypassed by a router-only adapter");
        if (mmvqBase > 0) Assert.True(mmvq > 0, "the MMVQ arm was bypassed by a router-only adapter");
        Assert.True(fusedBase + groupedBase + mmvqBase > 0, "no fast arm ran in the base run: this test would be vacuous");

        // Per phase: the decode rows are where the fused single-token layer carries the router delta.
        AssertCpuAgrees($"router-only {routed}", fx, ids, adapter, baseRows, adapted);
    }

    /// <summary>
    /// An adapter with routed-expert sites, MMVQ switch ON. Q4_x banks (the MMVQ-family arm serves them at any row count) run the MMVQ arm for the 20-row prefill AND each
    /// decode step; Q8_0 banks (which have a scalar kernel) take MMVQ for the decode steps and the scalar indexed arm above 15 rows (the prefill). The grouped arms stay at 0;
    /// each arm that ran carried the deltas (per-arm hit counters). Then, with the grouped arms OFF so base and adapted runs take the same arms: primary oracle, the same adapter
    /// through the scalar indexed arm (MMVQ switch OFF) on the same packed banks, per phase (Q8_0: the decode rows are the MMVQ-vs-scalar comparison); secondary, the CPU hook.
    /// </summary>
    [SkippableTheory]
    [InlineData(QuantizationType.Q4_1)]
    [InlineData(QuantizationType.Q4_0)]
    [InlineData(QuantizationType.Q8_0)]
    public void ExpertAdapter_RunsTheIndexedArmsWithDeltas_AndMatchesTheScalarArmAndTheCpuHook(QuantizationType routed)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = new FlintVulkanParityTests.Fixture(Opts(routed));
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = ExpertAdapter();

        using var vk = Load(fx.Gguf, fx.Config, spv);
        Skip.IfNot(vk.GenericMoeMmvqAvailable, "no generic MoE MMVQ kernels on this device (no integer dot product): the MMVQ arm is not on its path");
        SkipUnlessPacked(vk, routed);
        long grouped0 = vk.GroupedMoeDispatchCount, mmvq0 = vk.GenericMoeMmvqLayerCount, scalar0 = vk.GenericMoeScalarLayerCount;
        var hits = new Dictionary<string, int>();
        vk.LoraSiteHits = hits;
        _ = VkRows(vk, ids, adapter);   // arm routing with every fast arm enabled
        vk.LoraSiteHits = null;
        long grouped = vk.GroupedMoeDispatchCount - grouped0, mmvq = vk.GenericMoeMmvqLayerCount - mmvq0, scalar = vk.GenericMoeScalarLayerCount - scalar0;
        _output.WriteLine($"expert adapter, {routed}: grouped={grouped} mmvq={mmvq} scalar={scalar}; hits: {string.Join(", ", hits.Select(kv => $"{kv.Key}={kv.Value}"))}");
        Assert.Equal(0, grouped);   // the grouped arms cannot take the indexed delta: bypassed for these layers
        int mmvqForwards = IsQ4(routed) ? LayerForwards : MoeLayers.Length * Decode;
        int scalarForwards = LayerForwards - mmvqForwards;
        Assert.Equal(mmvqForwards, mmvq);
        Assert.Equal(scalarForwards, scalar);
        AssertExpertArm(hits, "mmvq", mmvqForwards);
        AssertExpertArm(hits, "scalar", scalarForwards);

        // Oracles with the grouped arms off: the base runs take the same expert arms as the adapted runs.
        vk.GroupedMoeEnabled = false;
        float[] baseFast = VkRowsSel(vk, ids, null, out var baseFastSel), adaptedFast = VkRowsSel(vk, ids, adapter, out var adaptedFastSel);
        vk.GenericMoeMmvqEnabled = false;
        float[] baseSlow = VkRowsSel(vk, ids, null, out var baseSlowSel);
        long mmvqS0 = vk.GenericMoeMmvqLayerCount, scalarS0 = vk.GenericMoeScalarLayerCount, q4S0 = vk.MoeIndexedLegacy4BitDispatchCount;
        float[] adaptedSlow = VkRowsSel(vk, ids, adapter, out var adaptedSlowSel);
        Assert.Equal(0, vk.GenericMoeMmvqLayerCount - mmvqS0);
        Assert.Equal(LayerForwards, vk.GenericMoeScalarLayerCount - scalarS0);
        if (IsQ4(routed)) Assert.Equal(LayerForwards * 3, vk.MoeIndexedLegacy4BitDispatchCount - q4S0);
        Assert.True(Effect(Sub(adaptedSlow, baseSlow)) > EffectMin, "the expert adapter barely moves the Vulkan logits");


        // The scalar kernel itself (no adapter) agrees with the MMVQ kernel on the same packed banks, in the phase(s) where they differ (MMVQ's Q8_1 activations are the
        // only difference). Q4_x: every row; Q8_0: the decode rows (its prefill is scalar on both sides).
        Phase differing = IsQ4(routed) ? Phase.All : Phase.Decode;
        double kernel = Rel($"{routed} base logits mmvq-vs-scalar (vs base magnitude)", baseFast, baseSlow, baseFast, differing);
        Assert.True(kernel < KernelAgree, $"the scalar indexed kernel's base logits differ from the MMVQ kernel's (median {kernel:E2})");
        if (!IsQ4(routed)) Assert.True(Rel($"{routed} base logits, both scalar", baseFast, baseSlow, baseFast, Phase.Prefill) < 1e-6, "Q8_0 prefill rows run the scalar arm on both sides and must match");   // control rows

        AssertDeltaAgrees($"{routed} mmvq-vs-scalar", baseFast, adaptedFast, baseSlow, adaptedSlow, SameBackendFloor);
        AssertDeltaAgreesOnMatchedRows($"{routed} mmvq-vs-scalar", baseFast, adaptedFast, baseSlow, adaptedSlow, baseFastSel, adaptedFastSel, baseSlowSel, adaptedSlowSel);
        AssertCpuAgrees($"experts {routed}", fx, ids, adapter, baseFast, adaptedFast);
    }

    /// <summary>
    /// MMVQ UNAVAILABLE (the kernels dropped, as with <c>DOTLLM_VK_MOE_MMVQ=0</c>; the banks stay packed): Q4_x and Q8_0 banks run the in-place scalar indexed kernels for
    /// every row, base and adapted, with the deltas, and agree with the same adapter on a model that has the MMVQ arm (grouped arms off in both).
    /// </summary>
    [SkippableTheory]
    [InlineData(QuantizationType.Q4_1)]
    [InlineData(QuantizationType.Q4_0)]
    [InlineData(QuantizationType.Q8_0)]
    public void MmvqUnavailable_ExpertAdapterRunsTheInPlaceScalarArm(QuantizationType routed)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = new FlintVulkanParityTests.Fixture(Opts(routed));
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = ExpertAdapter();

        float[] refBase, refAdapted;
        List<(int Layer, int[] Sel)> refBaseSel, refAdaptedSel;
        using (var withMmvq = Load(fx.Gguf, fx.Config, spv))
        {
            SkipUnlessPacked(withMmvq, routed);
            Skip.IfNot(withMmvq.GenericMoeMmvqAvailable, "no generic MoE MMVQ kernels on this device: there is no MMVQ reference");
            withMmvq.GroupedMoeEnabled = false;
            refBase = VkRowsSel(withMmvq, ids, null, out refBaseSel);
            refAdapted = VkRowsSel(withMmvq, ids, adapter, out refAdaptedSel);
        }

        using var vk = Load(fx.Gguf, fx.Config, spv);
        vk.DropGenericMoeMmvqKernelsForTest();
        Assert.False(vk.GenericMoeMmvqAvailable);
        vk.GroupedMoeEnabled = false;
        long scalarB0 = vk.GenericMoeScalarLayerCount;
        float[] baseRows = VkRowsSel(vk, ids, null, out var baseSel);   // no-adapter control: the bank runs without MMVQ
        Assert.Equal(LayerForwards, vk.GenericMoeScalarLayerCount - scalarB0);
        Phase differing = IsQ4(routed) ? Phase.All : Phase.Decode;
        double kernel = Rel($"{routed} base logits no-mmvq-vs-mmvq model (vs base magnitude)", baseRows, refBase, refBase, differing);
        Assert.True(kernel < KernelAgree, $"without MMVQ the base logits differ from the MMVQ model's (median {kernel:E2})");

        long mmvq0 = vk.GenericMoeMmvqLayerCount, scalar0 = vk.GenericMoeScalarLayerCount, q40 = vk.MoeIndexedLegacy4BitDispatchCount;
        var hits = new Dictionary<string, int>();
        vk.LoraSiteHits = hits;
        float[] adapted = VkRowsSel(vk, ids, adapter, out var adaptedSel);
        _output.WriteLine($"mmvq unavailable, {routed}: scalar layers={vk.GenericMoeScalarLayerCount - scalar0} q4 dispatches={vk.MoeIndexedLegacy4BitDispatchCount - q40}; hits: {string.Join(", ", hits.Select(kv => $"{kv.Key}={kv.Value}"))}");
        Assert.Equal(0, vk.GenericMoeMmvqLayerCount - mmvq0);
        Assert.Equal(LayerForwards, vk.GenericMoeScalarLayerCount - scalar0);
        if (IsQ4(routed)) Assert.Equal(LayerForwards * 3, vk.MoeIndexedLegacy4BitDispatchCount - q40);
        AssertExpertArm(hits, "scalar", LayerForwards);
        AssertExpertArm(hits, "mmvq", 0);

        vk.LoraSiteHits = null;
        AssertDeltaAgrees($"{routed} scalar(no mmvq)-vs-mmvq model", baseRows, adapted, refBase, refAdapted, SameBackendFloor);
        AssertDeltaAgreesOnMatchedRows($"{routed} scalar(no mmvq)-vs-mmvq model", baseRows, adapted, refBase, refAdapted, baseSel, adaptedSel, refBaseSel, refAdaptedSel);
        AssertCpuAgrees($"mmvq-unavailable {routed}", fx, ids, adapter, baseRows, adapted);
    }

    /// <summary>
    /// The no-kernel case (the position of a codebook IQ / Q3_K / Q2_0 bank whose MMVQ kernel is unavailable), emulated on Q4_1 by also dropping its scalar kernel. Without an
    /// adapter the model still PREFILLS on the grouped arm (where the device has it) but cannot DECODE (no MMVQ, no scalar kernel): a generation gap of that configuration with
    /// or without LoRA. An expert adapter cannot ride the grouped arm, so it is REFUSED AT ADMISSION naming the bank type (a LoRA refusal for prefill-only use of this
    /// configuration, reported as such), not left to fail mid-forward. Each message names its condition.
    /// </summary>
    [SkippableFact]
    public void NoMmvqAndNoScalarKernel_DecodeFailsWithoutAnAdapter_AndAnExpertAdapterIsRefusedAtAdmission()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = new FlintVulkanParityTests.Fixture(Opts(QuantizationType.Q4_1));
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        int[] pos = Enumerable.Range(0, ids.Length).ToArray();
        using var adapter = ExpertAdapter();
        using var vk = Load(fx.Gguf, fx.Config, spv);
        SkipUnlessPacked(vk, QuantizationType.Q4_1);
        vk.DropGenericMoeMmvqKernelsForTest(alsoLegacy4BitScalar: true);

        // Admission first: no device work is recorded for a refused adapter.
        var refused = Assert.Throws<LoraNotSupportedException>(() => vk.RequireAdapterAcceptable(adapter));
        _output.WriteLine($"expert adapter: {refused.Message}");
        Assert.Contains("routed experts (Q4_1", refused.Message, StringComparison.Ordinal);
        Assert.Contains("no indexed MMVQ kernel", refused.Message, StringComparison.Ordinal);
        using var routerOnly = Adapter("router", router: true, experts: null, amp: 0.35f);
        vk.RequireAdapterAcceptable(routerOnly);   // control: an adapter without expert sites is not refused

        // No-adapter control, per phase.
        using var cache = vk.CreateKvCache(128);
        if (vk.GroupedMoeKernelsBuilt)
            using (vk.Forward(ids.AsSpan(0, Prefill), pos.AsSpan(0, Prefill), deviceId: 0, cache)) { }   // the grouped arm serves the 20-row prefill
        else
            _output.WriteLine("no grouped MoE kernels on this device: the no-adapter prefill has no path either");
        var decode = Assert.Throws<NotSupportedException>(() =>
        {
            using var c = vk.CreateKvCache(128);
            using (vk.Forward(ids.AsSpan(0, 1), pos.AsSpan(0, 1), deviceId: 0, c)) { }
        });
        _output.WriteLine($"no-adapter decode: {decode.Message}");
        Assert.Contains("Q4_1", decode.Message, StringComparison.Ordinal);
        Assert.Contains("no indexed MMVQ kernel", decode.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// The MMVQ enable switch is a perf knob: OFF, Q8_0 and Q4_x banks (all have a scalar kernel) take the scalar indexed arm for the base AND the adapter run (it used to
    /// strand Q4_1 at decode even without an adapter), and the expert deltas ride that arm.
    /// </summary>
    [SkippableTheory]
    [InlineData(QuantizationType.Q8_0)]
    [InlineData(QuantizationType.Q4_1)]
    [InlineData(QuantizationType.Q4_0)]
    public void MmvqSwitchOff_BaseAndExpertAdapter_RunTheScalarArm(QuantizationType routed)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = new FlintVulkanParityTests.Fixture(Opts(routed));
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = ExpertAdapter();
        using var vk = Load(fx.Gguf, fx.Config, spv);
        SkipUnlessPacked(vk, routed);
        vk.GenericMoeMmvqEnabled = false;
        long mmvqB0 = vk.GenericMoeMmvqLayerCount, scalarDecB0 = vk.GenericMoeScalarDecodeLayerCount;
        float[] baseRows = VkRows(vk, ids, null);
        Assert.Equal(0, vk.GenericMoeMmvqLayerCount - mmvqB0);
        Assert.Equal(MoeLayers.Length * Decode, vk.GenericMoeScalarDecodeLayerCount - scalarDecB0);   // no-adapter control: the switch strands nothing
        long mmvq0 = vk.GenericMoeMmvqLayerCount, scalar0 = vk.GenericMoeScalarLayerCount;
        var hits = new Dictionary<string, int>();
        vk.LoraSiteHits = hits;
        float[] adapted = VkRows(vk, ids, adapter);
        _output.WriteLine($"mmvq switch off, {routed}: mmvq={vk.GenericMoeMmvqLayerCount - mmvq0} scalar={vk.GenericMoeScalarLayerCount - scalar0}");
        Assert.Equal(0, vk.GenericMoeMmvqLayerCount - mmvq0);
        Assert.Equal(LayerForwards, vk.GenericMoeScalarLayerCount - scalar0);
        AssertExpertArm(hits, "scalar", LayerForwards);
        // The base prefill may take a grouped arm while the adapted one cannot: compare with the grouped arms off so both take the scalar arm.
        vk.GroupedMoeEnabled = false;
        AssertCpuAgrees($"mmvq-off {routed}", fx, ids, adapter, VkRows(vk, ids, null), VkRows(vk, ids, adapter));
    }

    internal static SyntheticFlintGguf.Options F16Opts() => Opts(QuantizationType.F16) with { DenseQuant = QuantizationType.F32, SharedQuant = QuantizationType.F32 };

    /// <summary>
    /// F16 routed banks (kept raw only on a cooperative-matrix device): an expert adapter bypasses the grouped coopmat arm and runs the in-place F16 indexed kernel
    /// (no widened copy), proven by its dispatch counter. Primary oracle: the same GGUF with the routed banks stored as F32 holding the exact F16 values (and F32
    /// dense / shared weights in both), run through the F32 indexed kernel: same weights, same F32 activations, F32 accumulate, so the ADAPTED logits must agree
    /// almost exactly. Secondary: the CPU hook.
    /// </summary>
    [SkippableFact]
    public void F16Bank_ExpertAdapter_RunsTheIndexedF16Kernel_AndMatchesTheF32Kernel()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var opts = F16Opts();
        using var fx = new FlintVulkanParityTests.Fixture(opts);
        using var fxF32 = new FlintVulkanParityTests.Fixture(opts with { F32Roundtrip = true });
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = ExpertAdapter();

        using var vk = Load(fx.Gguf, fx.Config, spv);
        var bankQt = vk.RoutedBankDeviceQuantTypeForTest(MoeLayers[0]);
        Skip.If(bankQt == QuantizationType.F32, "this device widens F16 routed banks to F32 (no cooperative matrix): the F16 indexed kernel is not on its path");
        Assert.Equal(QuantizationType.F16, bankQt);

        float[] refBase, refAdapted;
        using (var vk32 = Load(fxF32.Gguf, fxF32.Config, spv))
        {
            Assert.Equal(QuantizationType.F32, vk32.RoutedBankDeviceQuantTypeForTest(MoeLayers[0]));
            refBase = VkRows(vk32, ids, null);
            refAdapted = VkRows(vk32, ids, adapter);
            Assert.Equal(0, vk32.MoeIndexedF16DispatchCount);
        }

        float[] baseRows = VkRows(vk, ids, null);
        long f160 = vk.MoeIndexedF16DispatchCount;
        var hits = new Dictionary<string, int>();
        vk.LoraSiteHits = hits;
        float[] adapted = VkRows(vk, ids, adapter);
        long f16 = vk.MoeIndexedF16DispatchCount - f160;
        _output.WriteLine($"F16 bank: indexed F16 dispatches under the adapter = {f16}; hits: {string.Join(", ", hits.Select(kv => $"{kv.Key}={kv.Value}"))}");
        Assert.Equal(LayerForwards * 3, f16);   // gate, up and down of every MoE layer of every forward
        AssertExpertArm(hits, "scalar", LayerForwards);

        float[] refDelta = Sub(refAdapted, refBase);
        Assert.True(Effect(refDelta) > EffectMin);
        foreach (var phase in new[] { Phase.Prefill, Phase.Decode })
        {
            double same = Rel("f16 kernel vs f32 kernel, adapted logits", adapted, refAdapted, refDelta, phase);
            Assert.True(same < 1e-3, $"[{phase}] the in-place F16 kernel's adapted logits differ from the F32 kernel's over the same values (median {same:E2})");
        }

        AssertCpuAgrees("f16 experts", fx, ids, adapter, baseRows, adapted);
    }

    /// <summary>
    /// Alternating adapters (#2143): each switch resets the kernels' descriptor caches once (a repeat of the same adapter, and the forwards inside one pass, do not),
    /// so the previous adapter's tuples never accumulate; and after the switches each adapter reproduces its own logits exactly as on its first pass.
    /// </summary>
    [SkippableTheory]
    [InlineData(QuantizationType.Q4_1)]
    [InlineData(QuantizationType.Q8_0)]
    public void AlternatingAdapters_ResetTheCachesOncePerSwitch_AndReproduceEachAdaptersLogits(QuantizationType routed)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = new FlintVulkanParityTests.Fixture(Opts(routed));
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var experts = ExpertAdapter();
        using var router = Adapter("router", router: true, experts: [3], amp: 0.35f);

        using var vk = Load(fx.Gguf, fx.Config, spv);
        float[] baseRows = VkRows(vk, ids, null);
        int r0 = vk.LoraCacheSwitchResets;
        float[] e1 = VkRows(vk, ids, experts);
        Assert.Equal(r0 + 1, vk.LoraCacheSwitchResets);            // first adapter: one reset for the whole pass (prefill + 3 decode forwards)
        float[] e2 = VkRows(vk, ids, experts);
        Assert.Equal(r0 + 1, vk.LoraCacheSwitchResets);            // same adapter again: no reset
        _ = VkRows(vk, ids, null);                          // a base pass in between does not count as a switch
        float[] r1 = VkRows(vk, ids, router);
        Assert.Equal(r0 + 2, vk.LoraCacheSwitchResets);
        float[] e3 = VkRows(vk, ids, experts);
        Assert.Equal(r0 + 3, vk.LoraCacheSwitchResets);
        float[] r2 = VkRows(vk, ids, router);
        Assert.Equal(r0 + 4, vk.LoraCacheSwitchResets);

        float[] eDelta = Sub(e1, baseRows), rDelta = Sub(r1, baseRows);
        Assert.True(Effect(eDelta) > EffectMin && Effect(rDelta) > EffectMin, "an adapter barely moves the logits: the reproduction check would be vacuous");
        Assert.True(Effect(Sub(e1, r1)) > EffectMin, "the two adapters give the same logits: a switch that kept the first adapter's sets could not be seen");
        foreach (var (tag, a, b, scale) in new[] { ("experts repeat", e2, e1, eDelta), ("experts after switches", e3, e1, eDelta), ("router after switches", r2, r1, rDelta) })
        {
            float worst = 0;
            for (int i = 0; i < a.Length; i++) worst = MathF.Max(worst, MathF.Abs(a[i] - b[i]));
            _output.WriteLine($"[{routed} {tag}] max |diff| {worst:E2} (adapter effect {Effect(scale):E2})");
            Assert.True(worst <= 1e-4f * Effect(scale), $"[{routed} {tag}] the logits moved after adapter switches (max |diff| {worst:E2}, effect {Effect(scale):E2})");
        }
    }

    /// <summary>The CPU agreement must be destroyed by each mutant (so the tests above can fail).</summary>
    [SkippableTheory]
    [InlineData("SkipExperts", false)]
    [InlineData("WrongExpert", false)]
    [InlineData("WrongLayer", false)]
    [InlineData("SkipRouting", true)]
    [InlineData("WrongLayer", true)]
    [InlineData("RouterAfterTopk", true)]
    public void Mutants_DestroyTheAgreementWithTheCpuHook(string mutantName, bool routerAdapter)
    {
        var mutant = Enum.Parse<VulkanTransformerModel.LoraMutantVk>(mutantName);
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = new FlintVulkanParityTests.Fixture(FlintVulkanParityTests.Q41(window: 4));
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = routerAdapter ? Adapter("router", true, null, 0.35f) : ExpertAdapter();
        using var vk = Load(fx.Gguf, fx.Config, spv);
        if (!routerAdapter) vk.GroupedMoeEnabled = false;   // base and adapted runs on the same expert arm
        float[] baseRows = VkRows(vk, ids, null);
        AssertCpuAgrees("unmutated", fx, ids, adapter, baseRows, VkRows(vk, ids, adapter));
        vk.LoraMut = mutant;
        double bad = CpuDisagreement($"mutant {mutantName}", fx, ids, adapter, baseRows, VkRows(vk, ids, adapter));
        Assert.True(bad > MutantFloor, $"mutant {mutantName} survived (median disagreement {bad:E2})");
    }

    /// <summary>
    /// The same-backend oracles must catch a wrong delta too: a mutant applied to ONE side only (the scalar arm of the MMVQ-vs-scalar comparison, the F16 kernel of the
    /// F16-vs-F32 comparison) must push the disagreement past the mutant floor.
    /// </summary>
    [SkippableTheory]
    [InlineData("SkipExperts", QuantizationType.Q4_1)]
    [InlineData("WrongExpert", QuantizationType.Q4_1)]
    [InlineData("SkipExperts", QuantizationType.Q8_0)]
    [InlineData("WrongExpert", QuantizationType.F16)]
    public void Mutants_DestroyTheSameBackendAgreement(string mutantName, QuantizationType routed)
    {
        var mutant = Enum.Parse<VulkanTransformerModel.LoraMutantVk>(mutantName);
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = ExpertAdapter();
        double bad;
        if (routed == QuantizationType.F16)
        {
            var opts = F16Opts();
            using var fx = new FlintVulkanParityTests.Fixture(opts);
            using var fxF32 = new FlintVulkanParityTests.Fixture(opts with { F32Roundtrip = true });
            using var vk = Load(fx.Gguf, fx.Config, spv);
            Skip.IfNot(vk.RoutedBankDeviceQuantTypeForTest(MoeLayers[0]) == QuantizationType.F16, "this device widens F16 routed banks");
            float[] refBase, refAdapted;
            using (var vk32 = Load(fxF32.Gguf, fxF32.Config, spv))
            {
                refBase = VkRows(vk32, ids, null);
                refAdapted = VkRows(vk32, ids, adapter);
            }
            vk.LoraMut = mutant;
            bad = Rel($"mutant {mutantName} f16 vs f32", VkRows(vk, ids, adapter), refAdapted, Sub(refAdapted, refBase));
        }
        else
        {
            using var fx = new FlintVulkanParityTests.Fixture(Opts(routed));
            using var vk = Load(fx.Gguf, fx.Config, spv);
            Skip.IfNot(vk.GenericMoeMmvqAvailable, "no generic MoE MMVQ kernels on this device");
            SkipUnlessPacked(vk, routed);
            vk.GroupedMoeEnabled = false;
            float[] baseFast = VkRows(vk, ids, null), adaptedFast = VkRows(vk, ids, adapter);
            vk.GenericMoeMmvqEnabled = false;
            float[] baseSlow = VkRows(vk, ids, null);
            vk.LoraMut = mutant;
            float[] adaptedSlow = VkRows(vk, ids, adapter);
            float[] fastDelta = Sub(adaptedFast, baseFast);
            // Q8_0's prefill runs the scalar arm on both sides, so the mutant shows on every row; Q4_1's differs on every row too.
            bad = Rel($"mutant {mutantName} {routed} mmvq vs scalar", Sub(adaptedSlow, baseSlow), fastDelta, fastDelta);
        }
        Assert.True(bad > MutantFloor, $"mutant {mutantName} ({routed}) survived the same-backend oracle (median disagreement {bad:E2})");
    }
}
