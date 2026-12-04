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
/// switch / with the MMVQ kernels dropped; the in-place F16 kernel vs the F32 kernel over the exact F16 values), bounded by k times the base runs' own distance
/// between those arms. Secondary: the CPU model with the same adapter on the same GGUF, compared on the DELTA the adapter makes, bounded by k times the measured
/// base CPU-vs-Vulkan distance (quantised activations make that distance a few percent; it is printed). Mutants must destroy both agreements.
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanTransformerModelMoeFastArmLoraTests
{
    private readonly ITestOutputHelper _output;
    public VulkanTransformerModelMoeFastArmLoraTests(ITestOutputHelper output) => _output = output;

    private const int Prefill = 20, Decode = 3, Rank = 4;
    private static readonly int[] MoeLayers = [2, 3, 4, 5];
    private static readonly int[] AdaptedExperts = [5, 1, 6, 2];
    /// <summary>MoE layer-forwards of one <see cref="VkRows"/> pass: every MoE layer of the prefill and of each decode step.</summary>
    private static readonly int LayerForwards = MoeLayers.Length * (1 + Decode);

    /// <summary>The Flint fixture with the routed banks in <paramref name="routed"/> (Q4_1: xDiv MMVQ arm; Q8_0: the non-xDiv arm that materialises the expanded input; F16: coopmat grouped arm / in-place F16 kernel).</summary>
    private static SyntheticFlintGguf.Options Opts(QuantizationType routed) => FlintVulkanParityTests.Q41(window: 4) with { RoutedQuant = routed };

    private static unsafe LoraAdapter Adapter(string name, bool router, int[]? experts, float amp, float alpha = 8f)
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

    private static LoraAdapter ExpertAdapter() => Adapter("experts", router: false, experts: AdaptedExperts, amp: 0.35f);

    private static float[] VkRows(VulkanTransformerModel vk, int[] ids, ILoraAdapter? adapter)
    {
        int[] pos = Enumerable.Range(0, ids.Length).ToArray();
        using var cache = vk.CreateKvCache(128);
        var all = new List<float>();
        vk.TrySetAllRowLogitsLimit(Prefill + 1);
        using (ITensor t = vk.Forward(ids.AsSpan(0, Prefill), pos.AsSpan(0, Prefill), deviceId: 0, cache, adapter))
            all.AddRange(FlintVulkanParityTests.Copy(t));
        for (int i = Prefill; i < ids.Length; i++)
            using (ITensor t = vk.Forward(ids.AsSpan(i, 1), pos.AsSpan(i, 1), deviceId: 0, cache, adapter))
                all.AddRange(FlintVulkanParityTests.Copy(t));
        Assert.Equal(ids.Length * SyntheticFlintGguf.Vocab, all.Count);
        return all.ToArray();
    }

    private static float[] CpuRows(FlintVulkanParityTests.Fixture fx, int[] ids, ILoraAdapter? adapter)
    {
        using var cpu = TransformerModel.LoadFromGguf(fx.Gguf, fx.Config, DotLLM.Core.Configuration.ThreadingConfig.SingleThreaded);
        using ITensor t = cpu.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), deviceId: -1, kvCache: null, adapter);
        var rows = FlintVulkanParityTests.Copy(t);
        Assert.Equal(ids.Length * fx.Config.VocabSize, rows.Length);   // CPU hosts return ALL rows ([tokens, vocab]); the Vulkan helper above collects every row too
        return rows;
    }

    private static float[] Sub(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        var d = new float[a.Length];
        for (int i = 0; i < d.Length; i++) d[i] = a[i] - b[i];
        return d;
    }

    /// <summary>Median over rows of max|a - b| / max|scale| (the scale is the reference adapter delta of that row).</summary>
    private double Rel(string tag, float[] a, float[] b, float[] scale)
    {
        int vocab = SyntheticFlintGguf.Vocab, rows = scale.Length / vocab;
        Assert.Equal(scale.Length, a.Length);
        Assert.Equal(scale.Length, b.Length);
        var rel = new double[rows];
        for (int r = 0; r < rows; r++)
        {
            float num = 0, den = 0;
            for (int c = 0; c < vocab; c++)
            {
                num = MathF.Max(num, MathF.Abs(a[r * vocab + c] - b[r * vocab + c]));
                den = MathF.Max(den, MathF.Abs(scale[r * vocab + c]));
            }
            rel[r] = num / MathF.Max(den, 1e-9f);
        }
        double median = rel.OrderBy(x => x).ElementAt(rows / 2);
        _output.WriteLine($"[{tag}] rows={rows} median rel={median:E2} max rel={rel.Max():E2}");
        return median;
    }

    /// <summary>The loader keeps Q4_1 banks packed only on an integer-dot device (else it widens them to F32 and the F32 scalar arm serves them): skip the packed-bank checks there.</summary>
    private static void SkipUnlessPacked(VulkanTransformerModel vk, QuantizationType routed)
        => Skip.IfNot(vk.RoutedBankDeviceQuantTypeForTest(MoeLayers[0]) == routed, $"this device does not keep {routed} routed banks packed");

    private static float Effect(float[] delta) => delta.Max(MathF.Abs);

    /// <summary>A derived bound is k times the measured base distance plus a floor; a bound this large or larger could not tell a mutant (~1.0) from the hook.</summary>
    private const double BoundK = 3.0, CpuFloor = 0.02, SameBackendFloor = 2e-3, MutantFloor = 0.6, BoundCeiling = 0.4;
    private const float EffectMin = 0.05f;
    /// <summary>Base logits through two kernels over the same packed banks (MMVQ: Q8_1 activations; scalar: F32), relative to the logits' own magnitude: a wrong dequant is O(1).</summary>
    private const double KernelAgree = 0.05;

    private double DerivedBound(string tag, double baseDistance, double floor)
    {
        double bound = BoundK * baseDistance + floor;
        _output.WriteLine($"[{tag}] base distance {baseDistance:E2} -> bound {bound:E2}");
        Assert.True(bound < BoundCeiling, $"[{tag}] the base distance ({baseDistance:E2}) is too large for the bound ({bound:E2}) to discriminate a mutant");
        return bound;
    }

    /// <summary>Secondary oracle: the CPU hook's delta, within k times the base CPU-vs-Vulkan distance.</summary>
    private double CpuAgreement(string tag, FlintVulkanParityTests.Fixture fx, int[] ids, ILoraAdapter adapter, float[] vkBase, float[] vkAdapted, out double bound)
    {
        float[] cpuBase = CpuRows(fx, ids, null), cpuDelta = Sub(CpuRows(fx, ids, adapter), cpuBase);
        Assert.True(Effect(cpuDelta) > EffectMin, $"[{tag}] the adapter barely moves the CPU logits ({Effect(cpuDelta):E2})");
        _output.WriteLine($"[{tag}] CPU effect {Effect(cpuDelta):E2}");
        bound = DerivedBound($"{tag} cpu", Rel($"{tag} base cpu-vs-vk", vkBase, cpuBase, cpuDelta), CpuFloor);
        return Rel($"{tag} delta cpu-vs-vk", Sub(vkAdapted, vkBase), cpuDelta, cpuDelta);
    }

    private void AssertExpertArm(Dictionary<string, int> hits, string arm, int expected)
    {
        foreach (var p in new[] { "gate_proj", "up_proj", "down_proj" })
            Assert.True(hits.GetValueOrDefault($"experts.{p}@{arm}") == expected,
                $"expert {p} deltas rode the {arm} arm {hits.GetValueOrDefault($"experts.{p}@{arm}")} times (expected {expected}); hits: {string.Join(", ", hits.Select(kv => $"{kv.Key}={kv.Value}"))}");
    }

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

        using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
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

        double d = CpuAgreement($"router-only {routed}", fx, ids, adapter, baseRows, adapted, out double bound);
        Assert.True(d < bound, $"Vulkan router delta disagrees with the CPU hook (median {d:E2}, bound {bound:E2})");
    }

    /// <summary>
    /// An adapter with routed-expert sites, MMVQ switch ON. Q4_1 banks (no grouped arm can take the delta, MMVQ at any row count for MMVQ-family banks) run the MMVQ arm
    /// for the 20-row prefill AND each decode step; Q8_0 banks (which have a scalar kernel) take MMVQ for the decode steps and the scalar indexed arm above 15 rows (the
    /// prefill). Each arm that ran carried the deltas (per-arm hit counters). Primary oracle: the same adapter through the scalar indexed arm (MMVQ switch OFF) on the
    /// same packed banks; secondary: the CPU hook.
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

        using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
        Skip.IfNot(vk.GenericMoeMmvqAvailable, "no generic MoE MMVQ kernels on this device (no integer dot product): the MMVQ arm is not on its path");
        float[] baseFast = VkRows(vk, ids, null);
        long grouped0 = vk.GroupedMoeDispatchCount, mmvq0 = vk.GenericMoeMmvqLayerCount, scalar0 = vk.GenericMoeScalarLayerCount;
        var hits = new Dictionary<string, int>();
        vk.LoraSiteHits = hits;
        float[] adaptedFast = VkRows(vk, ids, adapter);
        vk.LoraSiteHits = null;
        long grouped = vk.GroupedMoeDispatchCount - grouped0, mmvq = vk.GenericMoeMmvqLayerCount - mmvq0, scalar = vk.GenericMoeScalarLayerCount - scalar0;
        _output.WriteLine($"expert adapter, {routed}: grouped={grouped} mmvq={mmvq} scalar={scalar}; hits: {string.Join(", ", hits.Select(kv => $"{kv.Key}={kv.Value}"))}");
        Assert.Equal(0, grouped);   // the grouped arms cannot take the indexed delta: bypassed for these layers
        int mmvqForwards = routed is QuantizationType.Q4_0 or QuantizationType.Q4_1 ? LayerForwards : MoeLayers.Length * Decode;
        int scalarForwards = LayerForwards - mmvqForwards;
        Assert.Equal(mmvqForwards, mmvq);
        Assert.Equal(scalarForwards, scalar);
        AssertExpertArm(hits, "mmvq", mmvqForwards);
        AssertExpertArm(hits, "scalar", scalarForwards);

        // Primary: the scalar indexed arm on the same packed banks (Q4_1: the in-place Q4_1 kernel; Q8_0: the Q8_0 kernel).
        vk.GenericMoeMmvqEnabled = false;
        float[] baseSlow = VkRows(vk, ids, null);
        long mmvqS0 = vk.GenericMoeMmvqLayerCount, scalarS0 = vk.GenericMoeScalarLayerCount, q4S0 = vk.MoeIndexedLegacy4BitDispatchCount;
        float[] adaptedSlow = VkRows(vk, ids, adapter);
        Assert.Equal(0, vk.GenericMoeMmvqLayerCount - mmvqS0);
        Assert.Equal(LayerForwards, vk.GenericMoeScalarLayerCount - scalarS0);
        if (routed is QuantizationType.Q4_0 or QuantizationType.Q4_1) Assert.Equal(LayerForwards * 3, vk.MoeIndexedLegacy4BitDispatchCount - q4S0);

        float[] deltaSlow = Sub(adaptedSlow, baseSlow);
        // The scalar kernel itself (no adapter) must agree with the MMVQ kernel on the same packed banks: MMVQ's Q8_1 activations are the only difference.
        double kernel = Rel($"{routed} base logits mmvq-vs-scalar (vs base magnitude)", baseFast, baseSlow, baseFast);
        Assert.True(kernel < KernelAgree, $"the scalar indexed kernel's base logits differ from the MMVQ kernel's (median {kernel:E2})");
        Assert.True(Effect(deltaSlow) > EffectMin, $"the expert adapter barely moves the Vulkan logits ({Effect(deltaSlow):E2})");
        double sameBound = DerivedBound($"{routed} mmvq-vs-scalar", Rel($"{routed} base mmvq-vs-scalar", baseFast, baseSlow, deltaSlow), SameBackendFloor);
        double same = Rel($"{routed} delta mmvq-vs-scalar", Sub(adaptedFast, baseFast), deltaSlow, deltaSlow);
        Assert.True(same < sameBound, $"the MMVQ arm's expert delta disagrees with the scalar arm's on the same banks (median {same:E2}, bound {sameBound:E2})");

        double cpu = CpuAgreement($"experts {routed}", fx, ids, adapter, baseFast, adaptedFast, out double cpuBound);
        Assert.True(cpu < cpuBound, $"Vulkan expert delta disagrees with the CPU hook (median {cpu:E2}, bound {cpuBound:E2})");
    }

    /// <summary>
    /// MMVQ UNAVAILABLE (the kernels dropped, as with <c>DOTLLM_VK_MOE_MMVQ=0</c>; the banks stay packed): Q4_1 and Q8_0 banks run the in-place scalar indexed kernels
    /// for every row, with the deltas, and agree with the same adapter on a model that has the MMVQ arm.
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

        float[] refDelta, refBase;
        using (var withMmvq = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv))
        {
            refBase = VkRows(withMmvq, ids, null);
            refDelta = Sub(VkRows(withMmvq, ids, adapter), refBase);
        }

        using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
        SkipUnlessPacked(vk, routed);
        vk.DropGenericMoeMmvqKernelsForTest();
        Assert.False(vk.GenericMoeMmvqAvailable);
        float[] baseRows = VkRows(vk, ids, null);   // no-adapter control: the bank runs without MMVQ (grouped or scalar prefill, scalar decode)
        double kernel = Rel($"{routed} base logits no-mmvq-vs-mmvq model (vs base magnitude)", baseRows, refBase, refBase);
        Assert.True(kernel < KernelAgree, $"without MMVQ the base logits differ from the MMVQ model's (median {kernel:E2})");
        long mmvq0 = vk.GenericMoeMmvqLayerCount, scalar0 = vk.GenericMoeScalarLayerCount, q40 = vk.MoeIndexedLegacy4BitDispatchCount;
        var hits = new Dictionary<string, int>();
        vk.LoraSiteHits = hits;
        float[] adapted = VkRows(vk, ids, adapter);
        _output.WriteLine($"mmvq unavailable, {routed}: scalar layers={vk.GenericMoeScalarLayerCount - scalar0} q4 dispatches={vk.MoeIndexedLegacy4BitDispatchCount - q40}; hits: {string.Join(", ", hits.Select(kv => $"{kv.Key}={kv.Value}"))}");
        Assert.Equal(0, vk.GenericMoeMmvqLayerCount - mmvq0);
        Assert.Equal(LayerForwards, vk.GenericMoeScalarLayerCount - scalar0);
        if (routed is QuantizationType.Q4_0 or QuantizationType.Q4_1) Assert.Equal(LayerForwards * 3, vk.MoeIndexedLegacy4BitDispatchCount - q40);
        AssertExpertArm(hits, "scalar", LayerForwards);
        AssertExpertArm(hits, "mmvq", 0);

        float[] delta = Sub(adapted, baseRows);
        Assert.True(Effect(delta) > EffectMin);
        // Bounded by the reference model's own MMVQ-vs-scalar base distance is not available here (two models); the same-model test above holds that bound. Here the
        // scalar arm's delta must agree with the MMVQ model's delta within the CPU-derived bound and far inside the mutant floor.
        double same = Rel($"{routed} delta scalar(no mmvq)-vs-mmvq model", delta, refDelta, refDelta);
        double cpu = CpuAgreement($"mmvq-unavailable {routed}", fx, ids, adapter, baseRows, adapted, out double cpuBound);
        Assert.True(same < cpuBound, $"the scalar arm's delta disagrees with the MMVQ model's (median {same:E2}, bound {cpuBound:E2})");
        Assert.True(cpu < cpuBound, $"median disagreement with the CPU hook {cpu:E2} (bound {cpuBound:E2})");
    }

    /// <summary>
    /// The no-scalar-kernel case (the position of the codebook IQ formats, Q3_K and Q2_0 when their MMVQ kernel is unavailable), emulated on Q4_1 by also dropping its
    /// scalar kernel: the NO-ADAPTER control fails too (at decode), with the same message, so this is a whole-model gap of that configuration, not a LoRA refusal.
    /// The message names the condition (no MMVQ kernel), distinct from "MMVQ not selected".
    /// </summary>
    [SkippableFact]
    public void NoMmvqAndNoScalarKernel_FailsWithoutAnAdapterToo_NotALoraRefusal()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = new FlintVulkanParityTests.Fixture(Opts(QuantizationType.Q4_1));
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = ExpertAdapter();

        NotSupportedException Run(ILoraAdapter? a)
        {
            using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
            SkipUnlessPacked(vk, QuantizationType.Q4_1);
            vk.DropGenericMoeMmvqKernelsForTest(alsoLegacy4BitScalar: true);
            return Assert.Throws<NotSupportedException>(() => VkRows(vk, ids, a));
        }
        var control = Run(null);
        var withAdapter = Run(adapter);
        _output.WriteLine($"no-adapter control: {control.Message}");
        _output.WriteLine($"expert adapter:     {withAdapter.Message}");
        foreach (var e in new[] { control, withAdapter })
        {
            Assert.Contains("Q4_1", e.Message);
            Assert.Contains("no indexed MMVQ kernel", e.Message);
        }
    }

    /// <summary>
    /// The MMVQ enable switch is a perf knob: OFF, Q8_0 and Q4_1 banks (both have a scalar kernel) take the scalar indexed arm for the base AND the adapter run (it
    /// used to strand Q4_1 at decode even without an adapter), and the expert deltas ride that arm.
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
        using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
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
        double d = CpuAgreement($"mmvq-off {routed}", fx, ids, adapter, baseRows, adapted, out double bound);
        Assert.True(d < bound, $"median disagreement {d:E2} (bound {bound:E2})");
    }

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
        var opts = Opts(QuantizationType.F16) with { DenseQuant = QuantizationType.F32, SharedQuant = QuantizationType.F32 };
        using var fx = new FlintVulkanParityTests.Fixture(opts);
        using var fxF32 = new FlintVulkanParityTests.Fixture(opts with { F32Roundtrip = true });
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = ExpertAdapter();

        float[] refBase, refAdapted;
        using (var vk32 = VulkanTransformerModel.LoadFromGguf(fxF32.Gguf, fxF32.Config, spv))
        {
            refBase = VkRows(vk32, ids, null);
            refAdapted = VkRows(vk32, ids, adapter);
            Assert.Equal(0, vk32.MoeIndexedF16DispatchCount);
        }

        using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
        var bankQt = vk.RoutedBankDeviceQuantTypeForTest(MoeLayers[0]);
        Skip.If(bankQt == QuantizationType.F32, "this device widens F16 routed banks to F32 (no cooperative matrix): the F16 indexed kernel is not on its path");
        Assert.Equal(QuantizationType.F16, bankQt);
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
        double same = Rel("f16 kernel vs f32 kernel, adapted logits", adapted, refAdapted, refDelta);
        Assert.True(same < 1e-3, $"the in-place F16 kernel's adapted logits differ from the F32 kernel's over the same values (median {same:E2})");

        double cpu = CpuAgreement("f16 experts", fx, ids, adapter, baseRows, adapted, out double cpuBound);
        Assert.True(cpu < cpuBound, $"median disagreement with the CPU hook {cpu:E2} (bound {cpuBound:E2})");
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
        using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
        float[] baseRows = VkRows(vk, ids, null);
        double good = CpuAgreement("unmutated", fx, ids, adapter, baseRows, VkRows(vk, ids, adapter), out double bound);
        Assert.True(good < bound, $"the unmutated hook must agree first (median {good:E2}, bound {bound:E2})");
        vk.LoraMut = mutant;
        double bad = CpuAgreement($"mutant {mutantName}", fx, ids, adapter, baseRows, VkRows(vk, ids, adapter), out _);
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
            var opts = Opts(QuantizationType.F16) with { DenseQuant = QuantizationType.F32, SharedQuant = QuantizationType.F32 };
            using var fx = new FlintVulkanParityTests.Fixture(opts);
            using var fxF32 = new FlintVulkanParityTests.Fixture(opts with { F32Roundtrip = true });
            float[] refBase, refAdapted;
            using (var vk32 = VulkanTransformerModel.LoadFromGguf(fxF32.Gguf, fxF32.Config, spv))
            {
                refBase = VkRows(vk32, ids, null);
                refAdapted = VkRows(vk32, ids, adapter);
            }
            using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
            vk.LoraMut = mutant;
            bad = Rel($"mutant {mutantName} f16 vs f32", VkRows(vk, ids, adapter), refAdapted, Sub(refAdapted, refBase));
        }
        else
        {
            using var fx = new FlintVulkanParityTests.Fixture(Opts(routed));
            using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
            Skip.IfNot(vk.GenericMoeMmvqAvailable, "no generic MoE MMVQ kernels on this device");
            float[] baseFast = VkRows(vk, ids, null), adaptedFast = VkRows(vk, ids, adapter);
            vk.GenericMoeMmvqEnabled = false;
            float[] baseSlow = VkRows(vk, ids, null);
            vk.LoraMut = mutant;
            float[] adaptedSlow = VkRows(vk, ids, adapter);
            bad = Rel($"mutant {mutantName} {routed} mmvq vs scalar", Sub(adaptedSlow, baseSlow), Sub(adaptedFast, baseFast), Sub(adaptedFast, baseFast));
        }
        Assert.True(bad > MutantFloor, $"mutant {mutantName} ({routed}) survived the same-backend oracle (median disagreement {bad:E2})");
    }
}
