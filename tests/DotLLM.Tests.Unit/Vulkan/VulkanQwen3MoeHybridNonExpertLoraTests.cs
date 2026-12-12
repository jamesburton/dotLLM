using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Qwen3.5 / 3.6 MoE hybrid (#2121): the Vulkan mirror of <c>Qwen3MoeHybridNonExpertLoraTests</c>, on the same non-square 4-layer fixture (GDN, GDN,
/// attention, attention; shared expert; hidden 32, MoE 48, shared 40). Two oracles: the adapter MERGED into the F32 weights of an identical Vulkan model (tight: same kernels, only the
/// delta differs) and the CPU model running the adapter (looser: top-k routing on a random fixture can flip on rounding). Covers each site alone on each layer of its kind, all sites with
/// and without a KV-cache decode step, null / zero-scale identity, the F32 / BF16 factor and BF16 tmp controls, the CPU-placed MoE layer route, refusals, and mutants (skip non-expert,
/// wrong layer, fused-path drop, expert drop, shared drop) that must each fail parity. The fused single-token decode bypass is shown by its counters.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanQwen3MoeHybridNonExpertLoraTests
{

    /// <summary>
    /// #2219: every site the Qwen3.5 MoE hybrid staged (GDN, attention, shared expert, packed routed-expert groups) is looked up by a prefill + decode forward (red arm
    /// inside <c>VulkanLoraReadTracking</c>).
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryStagedSite_IsReadByTheForward(bool dropGateVectorApply)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        // Every site incl. routing (router + shared-expert gate vector), so the gate-vector path (probed with the non-counting Has, applied through Get) is covered.
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true).Concat(Fx.RoutingSites()).Distinct(), rank: 2, alpha: 4f, amplitude: 0.1f);
        if (dropGateVectorApply)
        {
            // Red arm for M1 (#2219 review): the decomposed gate path is chosen but its apply is dropped. With a counting probe this stayed green; now the check must name the site.
            var ex = Record.Exception(() => RunTracked(fx, spv, adapter, VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipGateVectorApply));
            _out.WriteLine($"SkipGateVectorApply mutant: {ex?.Message ?? "no failure (SURVIVED)"}");
            Assert.True(ex is not null && ex.Message.Contains(Qwen3MoeHybridLora.SharedGateVectorSite), "dropping the gate-vector apply was not caught by the read check");
            return;
        }
        RunTracked(fx, spv, adapter, VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.None);
    }

    private void RunTracked(Fx fx, string spv, ILoraAdapter adapter, VulkanQwen3MoeHybridTransformerModel.LoraMutantVk mutant)
    {
        using var tracker = new DotLLM.Tests.Unit.Vulkan.Lora.VulkanLoraReadTracking(_out.WriteLine);
        {
            using var device = VulkanDevice.Create();
            using var m = Build(fx, device, spv);
            m.LoraTmpBf16Override = false;
            m.LoraMut = mutant;
            using var kv = m.CreateKvCache(Fx.MaxSeqLen);
            using (m.Forward(Tok, Pos, -1, kv, adapter)) { }
            tracker.Check("prefill");
            using (m.Forward([5], [Tok.Length], -1, kv, adapter)) { }   // seqLen == 1 decode (the fused single-command-buffer path)
            tracker.Check("decode");
        }
        tracker.AssertRedArm();
    }

    // F16 factor narrowing moves the logits in proportion to the adapter's effect (calibrated CPU-side over 36 draws: median 0.1-0.3% of the effect, the draws used here at 0.16-0.30%), so the
    // merged-oracle bound is a fixed floor plus 1% of the effect, and a mutant must clear 5% of it (5x the bound; the fused-path drop only loses the decode row, 10% of the effect).
    private const float MergeTol = 2e-3f, EffectFrac = 0.01f, Bf16EffectFrac = 0.03f, MutantFrac = 0.05f;   // BF16 (8 mantissa bits) is bounded at 3% of the effect, under the 5% a mutant must clear
    private const float CpuTol = 8e-3f;
    private const float EffectMin = 4e-3f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    /// <summary>Runs <paramref name="body"/> with <c>DOTLLM_VK_MOE_RESIDENT=1</c> so the synthetic fixture keeps resident expert banks and takes the single-command-buffer fused decode (the collection runs serially).</summary>
    private static T WithResidentMoe<T>(Func<T> body)
    {
        string? old = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_RESIDENT");
        Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_RESIDENT", "1");
        try { return body(); }
        finally { Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_RESIDENT", old); }
    }

    private static float[] CopyAll(ITensor t)
    {
        int n = checked(t.Shape[0] * t.Shape[1]);
        var a = new float[n];
        new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(a);
        return a;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (!float.IsFinite(d)) return float.PositiveInfinity;
            m = MathF.Max(m, d);
        }
        return m;
    }

    private static VulkanQwen3MoeHybridTransformerModel Build(Fx fx, VulkanDevice device, string spv, int nCpuMoe = 0)
        => VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(device, fx.Config, fx.Layers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.F32,
            Fx.VocabSize, Fx.Hidden, fx.TokenEmbedPtr, QuantizationType.F32, spv, nCpuMoe);

    /// <summary>Prefill (and optionally one decode token) on a fresh Vulkan model; <paramref name="configure"/> runs on the model before the forwards (mutants, formats, counters).</summary>
    private static float[] Gpu(Fx fx, string spv, ILoraAdapter? adapter, bool decode, int nCpuMoe = 0, Action<VulkanQwen3MoeHybridTransformerModel>? configure = null,
        Action<VulkanQwen3MoeHybridTransformerModel>? inspect = null, bool pinF32Tmp = true)
    {
        using var device = VulkanDevice.Create();
        using var m = Build(fx, device, spv, nCpuMoe);
        // The product default is BF16 tmp since 2026-12-03 (#2126); the 1% (EffectFrac) bounds in this file are F32-tmp bounds, so they run with F32 tmp pinned here and the BF16 default is
        // covered by the 3% (Bf16EffectFrac) arms and DefaultTmp_IsBf16 below. A test that sets LoraTmpBf16Override in `configure` overrides this pin.
        if (pinF32Tmp) m.LoraTmpBf16Override = false;
        configure?.Invoke(m);
        using var kv = m.CreateKvCache(Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = CopyAll(p);
        if (decode)
        {
            using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);
            r = r.Concat(CopyAll(d)).ToArray();
        }
        inspect?.Invoke(m);
        return r;
    }

    private static float[] Cpu(Fx fx, ILoraAdapter? adapter, bool decode)
    {
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
        using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = CopyAll(p);
        if (!decode) return r;
        using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);
        return r.Concat(CopyAll(d)).ToArray();
    }

    private static float[] GpuMerged(ILoraAdapter adapter, string spv, bool decode, int nCpuMoe = 0)
    {
        using var fx = Fx.Build(5);
        fx.Merge(adapter);
        return Gpu(fx, spv, null, decode, nCpuMoe);
    }

    private static IEnumerable<(int Layer, string Proj)> Group(int layer, string site)
        => site.StartsWith("experts.", StringComparison.Ordinal)
            ? Enumerable.Range(0, Fx.NumExperts).Select(e => (layer, $"mlp.experts.{e}.{site["experts.".Length..]}"))
            : [(layer, site)];

    public static IEnumerable<object[]> SiteCases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            bool gdn = Fx.Kinds[l] == DotLLM.Core.Models.HybridLayerKind.GatedDeltaNet;
            string[] own = gdn ? ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"] : ["q_proj", "k_proj", "v_proj", "o_proj"];
            foreach (string s in own.Concat(["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
                                             "experts.gate_proj", "experts.up_proj", "experts.down_proj"]))
                yield return [l, s];
        }
    }

    /// <summary>The Vulkan base model (no adapter) matches the CPU base model on this fixture, so the adapter parity below measures the delta and not routing noise.</summary>
    /// <summary>
    /// #2143: an adapter the registry released is freed by BASE-only traffic (no adapter forward follows) and by the server's idle drain
    /// (<see cref="IModel.DrainReleasedLoraAdapters"/>), also when the model staged a VIEW of it (a scaled adapter: the registry releases the inner instance).
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AReleasedAdapter_IsFreed_ByBaseOnlyTraffic_AndByAnIdleDrain(bool stagedThroughAView)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var device = VulkanDevice.Create();
        using var m = Build(fx, device, spv);
        using var a = Fx.BuildAdapter("released-a", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f);
        using var b = Fx.BuildAdapter("released-b", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f);
        ILoraAdapter View(ILoraAdapter x) => stagedThroughAView ? new ScaledLoraAdapter(x, 1f) : x;

        using (var kv = m.CreateKvCache(Fx.MaxSeqLen)) using (m.Forward(Tok, Pos, -1, kv, View(a))) { }
        Assert.True(m.LoraCachedUploads > 0, "the adapter forward must have uploaded the factors");
        LoraAdapterLifetime.NotifyReleased(a);                                   // the registry releases its own instance, never the view
        using (var kv = m.CreateKvCache(Fx.MaxSeqLen)) using (m.Forward(Tok, Pos, -1, kv)) { }   // base-only traffic
        Assert.Equal(0, m.LoraCachedUploads);

        using (var kv = m.CreateKvCache(Fx.MaxSeqLen)) using (m.Forward(Tok, Pos, -1, kv, View(b))) { }
        Assert.True(m.LoraCachedUploads > 0);
        LoraAdapterLifetime.NotifyReleased(b);
        m.DrainReleasedLoraAdapters();                                           // an idle model: the server's drain, under its gate
        Assert.Equal(0, m.LoraCachedUploads);
    }

    [SkippableFact]
    public void TheFixture_BaseVulkanMatchesCpu()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        float d = MaxDiff(Cpu(fx, null, false), Gpu(fx, spv, null, false));
        Assert.True(d < CpuTol, $"base Vulkan vs CPU {d:E2}: the fixture is routing-unstable, adapter parity cannot be judged on it");
    }

    /// <summary>One site on one layer, alone: runtime delta == merged weights (Vulkan vs Vulkan), CPU adapter within its band, and a real effect.</summary>
    [SkippableTheory]
    [MemberData(nameof(SiteCases))]
    public void SingleSite_MatchesMergedWeightsAndCpu_AndMovesTheLogits(int layer, string site)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter($"one-{layer}-{site}", Group(layer, site), rank: 3, alpha: 6f);
        float[] gpuBase = Gpu(fx, spv, null, false);
        float[] merged = GpuMerged(adapter, spv, false);
        float effect = MaxDiff(gpuBase, merged);
        Assert.True(effect > EffectMin, $"layer {layer} '{site}': the adapter barely moves the merged Vulkan logits ({effect:E2}); parity would be vacuous");
        long dispatches = 0;
        float[] adapted = Gpu(fx, spv, adapter, false, inspect: m => dispatches = m.LoraSiteDispatches + m.LoraExpertDispatches);
        Assert.True(dispatches >= 1, "the Vulkan hook never reached the site");
        float diff = MaxDiff(merged, adapted);
        Assert.True(diff < MergeTol + EffectFrac * effect, $"layer {layer} '{site}': runtime delta differs from the merged weights by {diff:E2} (effect {effect:E2})");
        float cpuDiff = MaxDiff(Cpu(fx, adapter, false), adapted);
        Assert.True(cpuDiff < CpuTol + EffectFrac * effect, $"layer {layer} '{site}': Vulkan vs CPU adapter {cpuDiff:E2}");
    }

    /// <summary>Every site on every layer, experts included: prefill, and prefill + a decode step through the KV cache (the decode step is the single-token fused-route bypass).</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllSites_MatchMergedWeightsAndCpu(bool decode)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f);
        float[] baseLogits = Gpu(fx, spv, null, decode);
        float[] merged = GpuMerged(adapter, spv, decode);
        float[] adapted = Gpu(fx, spv, adapter, decode);
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > EffectMin);
        Assert.True(MaxDiff(merged, adapted) < MergeTol + EffectFrac * effect, $"all-sites vs merged {MaxDiff(merged, adapted):E2} (effect {effect:E2})");
        Assert.True(MaxDiff(Cpu(fx, adapter, decode), adapted) < CpuTol + EffectFrac * effect, $"all-sites vs CPU {MaxDiff(Cpu(fx, adapter, decode), adapted):E2}");
    }

    /// <summary>The same adapter through every factor / tmp control: F32 factors, BF16 factors, BF16 tmp (when the device has storageBuffer16BitAccess), all within the merged band.</summary>
    [SkippableTheory]
    [InlineData(-1, false)]   // F32 factors (the measurement control)
    [InlineData(1, false)]    // BF16 factors
    [InlineData(0, true)]     // F16 factors, BF16 tmp
    public void FactorFormatsAndTmpModes_MatchTheMergedOracle(int formatId, bool bf16Tmp)
    {
        var format = (VulkanLoraAdapter.FactorFormat)formatId;
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f);
        float[] merged = GpuMerged(adapter, spv, false);
        float[] adapted = Gpu(fx, spv, adapter, false, configure: m => { m.FactorFormatOverride = format; m.LoraTmpBf16Override = bf16Tmp; });
        // BF16 keeps 8 mantissa bits (and the BF16 tmp rounds the stage-1 sum): bound the error against the size of the effect, not a fixed number.
        float effect = MaxDiff(Gpu(fx, spv, null, false), merged);
        float tol = bf16Tmp || format == VulkanLoraAdapter.FactorFormat.BF16 ? MergeTol + Bf16EffectFrac * effect : MergeTol + EffectFrac * effect;
        Assert.True(effect > EffectMin);
        Assert.True(MaxDiff(merged, adapted) < tol, $"{format} bf16tmp={bf16Tmp}: {MaxDiff(merged, adapted):E2} (effect {effect:E2})");
    }

    /// <summary>With no override and no <c>DOTLLM_LORA_TMP</c> the delta stores tmp as BF16 (bit-identical to the explicit BF16 arm, different from F32): the product default is the 3% arm (#2126).</summary>
    [SkippableFact]
    public void DefaultTmp_IsBf16()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP") is not null, "DOTLLM_LORA_TMP is set");
        using (var probe = VulkanDevice.Create()) Skip.IfNot(probe.NumericFeatures.StorageBuffer16BitAccess, "no storageBuffer16BitAccess: BF16 tmp is not available");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        float[] def = Gpu(fx, spv, adapter, true, pinF32Tmp: false);
        float[] bf = Gpu(fx, spv, adapter, true, configure: m => m.LoraTmpBf16Override = true);
        float[] f32 = Gpu(fx, spv, adapter, true, configure: m => m.LoraTmpBf16Override = false);
        Assert.True(MaxDiff(bf, f32) > 0, "fixture control: BF16 and F32 tmp must differ for this test to tell the default apart");
        Assert.Equal(bf, def);
    }

    private readonly Xunit.Abstractions.ITestOutputHelper _out;
    public VulkanQwen3MoeHybridNonExpertLoraTests(Xunit.Abstractions.ITestOutputHelper output) => _out = output;

    /// <summary>
    /// Isolates the BF16-stage-1-tmp-at-decode question the CUDA suite raised (one 0.062 logit error against a 6.5e-3 bound, F32 tmp and BF16 prefill both fine): the same adapter through
    /// the BF16 tmp and the F32 tmp on Vulkan, prefill + decode, over several fixture seeds and two amplitudes. BF16 rounds the stage-1 sum (2^-9 relative), a perturbation like the F16
    /// factor narrowing; it must stay a small fraction of the effect in every draw, and the larger draws (a top-k flip on a near tie) are reported, not hidden. Skips without 16-bit storage access.
    /// </summary>
    [SkippableFact]
    public void Bf16Tmp_AtDecode_StaysAFractionOfTheEffect_OverSeeds()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using (var probe = VulkanDevice.Create()) Skip.IfNot(probe.NumericFeatures.StorageBuffer16BitAccess, "no storageBuffer16BitAccess: BF16 tmp is not available");
        var ratios = new List<double>();
        var small = new List<double>();
        foreach (float amp in new[] { 0.3f, 0.1f })
            for (int fxSeed = 1; fxSeed <= 6; fxSeed++)
            {
                using var fx = Fx.Build(fxSeed);
                using var adapter = Fx.BuildAdapter("all", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: amp, narrowToF16: true);
                float[] baseL = Gpu(fx, spv, null, true);
                float[] f32 = Gpu(fx, spv, adapter, true, configure: m => m.LoraTmpBf16Override = false);
                float[] bf = Gpu(fx, spv, adapter, true, configure: m => m.LoraTmpBf16Override = true);
                float effect = MaxDiff(baseL, f32), err = MaxDiff(f32, bf);
                ratios.Add(err / effect);
                if (amp < 0.2f) small.Add(err / effect);
                _out.WriteLine($"amp {amp} fx={fxSeed}: effect {effect:E2}, BF16-tmp vs F32-tmp error {err:E2} ({err / effect:P2} of the effect)");
            }
        ratios.Sort();
        _out.WriteLine($"median {ratios[ratios.Count / 2]:P2}, max {ratios[^1]:P2}");
        // The suite's own amplitude (0.1) must show no flip; the 0.3 draws document the tail (one of six flips at 12% of the effect, an implementation-independent near-tie crossing).
        Assert.True(small.Max() < 0.02, $"BF16-tmp decode error at the suite's amplitude reaches {small.Max():P2} of the effect");
        Assert.True(ratios[ratios.Count / 2] < 0.01, $"median BF16-tmp error {ratios[ratios.Count / 2]:P2} of the effect");
    }

    /// <summary>
    /// A real model has 256 experts. The per-expert path gave every adapted expert projection its own descriptor set (768 per layer, 1024 per kernel cache), so the SECOND layer overflowed the
    /// cache mid-forward, after the recurrent state advanced. The packed path costs one set and one dispatch per (layer, projection): this adapts all 256 experts of every layer and runs prefill
    /// and decode, against the merged oracle, and pins the dispatch count to (layers x 3) per forward. Fails on the per-expert implementation (descriptor overflow).
    /// </summary>
    [SkippableFact]
    public void ManyExperts_AllAdapted_OnePackedDispatchPerLayerProjection_NoDescriptorOverflow()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        const int Experts = 256;
        using var fx = Fx.Build(5, Experts);
        using var adapter = Fx.BuildAdapter("many", Fx.AllSites(withExperts: true, numExperts: Experts), rank: 1, alpha: 2f, amplitude: 0.1f, narrowToF16: true);
        long dispatches = 0;
        float[] adapted = Gpu(fx, spv, adapter, true, inspect: m => dispatches = m.LoraExpertDispatches);
        float[] baseLogits = Gpu(fx, spv, null, true);
        using var merged = Fx.Build(5, Experts);
        merged.Merge(adapter);
        float[] mergedLogits = Gpu(merged, spv, null, true);
        float effect = MaxDiff(baseLogits, mergedLogits);
        Assert.True(effect > EffectMin, $"effect {effect:E2}");
        Assert.True(MaxDiff(mergedLogits, adapted) < MergeTol + EffectFrac * effect, $"256-expert adapter vs merged {MaxDiff(mergedLogits, adapted):E2} (effect {effect:E2})");
        // prefill + one decode step, each: 4 layers x (gate, up, down) packed dispatches (the per-expert path recorded up to 256 x 3 x 4 per forward)
        Assert.Equal(2 * Fx.NumLayers * 3, dispatches);
    }

    /// <summary>
    /// A sparse adapted-expert subset in a non-index order through the whole model (slot != expert, unadapted experts between the adapted ones, numExperts below the model's expert count):
    /// experts {3, 0} of the 4-expert fixture on layers 0 and 2, against the merged oracle. The kernel-level twin (<c>VulkanMoeIndexedLoraDeltaPackedKernelTests</c>) pins the slot table with
    /// shader mutants; the all-experts model tests cannot see it (their slot table is the identity).
    /// </summary>
    [SkippableFact]
    public void SparseExpertSubset_NonIndexOrder_MatchesTheMergedOracle()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        var sites = new List<(int, string)>();
        foreach (int layer in new[] { 0, 2 })
            foreach (int e in new[] { 3, 0 })   // 3 first
                foreach (string k in new[] { "gate_proj", "up_proj", "down_proj" }) sites.Add((layer, $"mlp.experts.{e}.{k}"));
        using var adapter = Fx.BuildAdapter("sparse", sites, rank: 2, alpha: 4f, amplitude: 0.15f, narrowToF16: true);
        float[] baseLogits = Gpu(fx, spv, null, true);
        float[] merged = GpuMerged(adapter, spv, true);
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > EffectMin, $"effect {effect:E2}");
        Assert.True(MaxDiff(merged, Gpu(fx, spv, adapter, true)) < MergeTol + EffectFrac * effect);
    }

    /// <summary>
    /// A, then B, then A again on ONE model: each result equals a fresh-model run of that adapter, and the delta kernels' descriptor caches are reset by each switch (after B they hold only B's
    /// sets, never A's plus B's: the caches never evict, so ~4 cached adapters used to overflow them).
    /// </summary>
    [SkippableFact]
    public void AdapterSwitch_ResetsTheDeltaKernelCaches_AndEachAdapterMatchesAFreshModel()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var a = Fx.BuildAdapter("A", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        using var b = Fx.BuildAdapter("B", Fx.AllSites(false).Where(x => x.Layer < 2), rank: 3, alpha: 6f, seed: 31, amplitude: 0.15f, narrowToF16: true);
        int freshB = 0, freshA = 0;
        float[] fa = Gpu(fx, spv, a, false, inspect: m => freshA = m.LoraCachedSets);
        float[] fb = Gpu(fx, spv, b, false, inspect: m => freshB = m.LoraCachedSets);
        Assert.NotEqual(freshA, freshB);   // the two adapters need different numbers of sets, so "only B's" is observable
        using var device = VulkanDevice.Create();
        using var model = Build(fx, device, spv);
        model.LoraTmpBf16Override = false;   // same tmp mode as the Gpu(...) reference this is compared with at 1e-4 (Gpu pins F32 tmp; the product default is BF16)
        float[] Run(ILoraAdapter ad) { using ITensor t = model.Forward(Tok, Pos, -1, null, ad); return CopyAll(t); }
        float[] a1 = Run(a);
        Assert.Equal(freshA, model.LoraCachedSets);
        float[] b1 = Run(b);
        Assert.Equal(freshB, model.LoraCachedSets);   // A's sets were dropped by the switch, not kept next to B's
        float[] a2 = Run(a);
        Assert.Equal(freshA, model.LoraCachedSets);
        Assert.Equal(2, model.LoraCacheSwitchResets);
        Assert.True(MaxDiff(a1, fa) < 1e-4f && MaxDiff(b1, fb) < 1e-4f && MaxDiff(a2, fa) < 1e-4f, "an adapter's output after a switch differs from a fresh model's");
        Assert.True(MaxDiff(a1, b1) > EffectMin);
    }

    /// <summary>An adapter with more sites than one delta kernel's descriptor cache holds is refused at admission (nothing run), never failed mid-forward.</summary>
    [SkippableFact]
    public void AnAdapterBeyondTheDescriptorBudget_IsRefusedAtAdmission()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var device = VulkanDevice.Create();
        using var model = Build(fx, device, spv);
        var adapter = new LoraAdapter("huge", 1, 2f, ["fixture"]);
        nint a = LoraAdapter.AllocAligned(4), b = LoraAdapter.AllocAligned(4);
        string[] names = ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj"];
        for (int layer = 0; layer < 130; layer++)
            foreach (string n in names) adapter.AddLayerWeights(layer, n, new LoraLayerWeights(a, b, 2, 2));   // 1170 token-level sites; shapes are never reached
        // Not disposed: every entry shares the same two tiny handles (disposing would free them 1170 times).
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, adapter));
        Assert.Contains("descriptor sets", ex.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// The route decisions an adapter forces. Each fused / grouped route only exists on resident quantized banks (not reachable from the F32 synthetic fixture), and none has a delta hook, so each
    /// predicate must say "not this route" while an adapter is active; removing the adapter term from any of them fails here.
    /// </summary>
    [Fact]
    public void LoraRoutes_RefuseEveryRouteWithoutADeltaHook_WhileAnAdapterIsActive()
    {
        // grouped coopmat experts: only without an adapter, and only from the token threshold
        Assert.True(VulkanQwen3MoeHybridTransformerModel.LoraRoutes.GroupedExperts(seqLen: 64, groupedMinTokens: 16, adapterBypass: false));
        Assert.False(VulkanQwen3MoeHybridTransformerModel.LoraRoutes.GroupedExperts(seqLen: 64, groupedMinTokens: 16, adapterBypass: true));
        Assert.False(VulkanQwen3MoeHybridTransformerModel.LoraRoutes.GroupedExperts(seqLen: 8, groupedMinTokens: 16, adapterBypass: false));
        // overlapped shared-expert chain
        Assert.True(VulkanQwen3MoeHybridTransformerModel.LoraRoutes.OverlappedShared(adapterBypass: false));
        Assert.False(VulkanQwen3MoeHybridTransformerModel.LoraRoutes.OverlappedShared(adapterBypass: true));
        // fused single-token MoE layer and single-command-buffer decode
        Assert.True(VulkanQwen3MoeHybridTransformerModel.LoraRoutes.FusedSingleToken(adapterBypass: false));
        Assert.False(VulkanQwen3MoeHybridTransformerModel.LoraRoutes.FusedSingleToken(adapterBypass: true));
    }

    /// <summary>
    /// One batch of two requests, the first with an adapter and the second without, each with its own recurrent state and KV cache: each result must equal the single-request forward of that request.
    /// Passing the wrong adapter (or null) for a request fails the first; applying it to both fails the second.
    /// </summary>
    [SkippableFact]
    public void ForwardBatch_MixedAdapterAndNullRequests_EachGetsItsOwn()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        float[] withAdapter = Gpu(fx, spv, adapter, false);
        float[] without = Gpu(fx, spv, null, false);
        Assert.True(MaxDiff(withAdapter, without) > EffectMin);
        using var device = VulkanDevice.Create();
        using var model = Build(fx, device, spv);
        model.LoraTmpBf16Override = false;   // same tmp mode as the Gpu(...) reference this is compared with at 1e-4 (Gpu pins F32 tmp; the product default is BF16)
        using var kv0 = model.CreateKvCache(Fx.MaxSeqLen);
        using var kv1 = model.CreateKvCache(Fx.MaxSeqLen);
        var reqs = new[]
        {
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv0, Adapter = adapter, GdnState = model.CreateGdnStateCache() },
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv1, Adapter = null, GdnState = model.CreateGdnStateCache() },
        };
        var results = model.ForwardBatch(reqs, -1);
        try
        {
            Assert.True(MaxDiff(CopyAll(results[0]), withAdapter) < 1e-4f, "request 0 did not get its adapter");
            Assert.True(MaxDiff(CopyAll(results[1]), without) < 1e-4f, "request 1 (no adapter) was given one");
        }
        finally { foreach (var r in results) r.Dispose(); }
    }

    /// <summary>
    /// The shared-expert gate vector alone on CPU-placed MoE layers, with an amplitude that gives the dropped-delta mutant a comfortable margin (the combined test above clears its
    /// mutant bound by only ~2x for this site): the delta must reach the CPU kernel's gate logit before the sigmoid.
    /// </summary>
    [SkippableFact]
    public void CpuPlacedMoeLayers_ApplyTheSharedGateVectorAdapter_WithMargin()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("gates", Fx.RoutingSites().Where(s => s.Proj == Qwen3MoeHybridLora.SharedGateVectorSite), rank: 3, alpha: 6f, amplitude: 0.6f);
        float[] baseLogits = Gpu(fx, spv, null, false, nCpuMoe: Fx.NumLayers);
        float[] merged = GpuMerged(adapter, spv, false, nCpuMoe: Fx.NumLayers);
        float[] adapted = Gpu(fx, spv, adapter, false, nCpuMoe: Fx.NumLayers);
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > 10 * (MergeTol + EffectFrac * effect) || effect > 0.1f, $"effect {effect:E2} leaves the dropped-delta mutant too little margin");
        Assert.True(MaxDiff(merged, adapted) < MergeTol + EffectFrac * effect, $"cpu-placed gate vector vs merged {MaxDiff(merged, adapted):E2} (effect {effect:E2})");
        Assert.True(MaxDiff(baseLogits, adapted) > 10 * (MergeTol + EffectFrac * effect) || MaxDiff(baseLogits, adapted) > 0.1f, "the adapted run is too close to the base (the delta was dropped)");
    }

    /// <summary>With every MoE layer CPU-placed the routed experts and the shared expert run through the CPU kernel, which now applies the adapter (it used to drop it silently).</summary>
    [SkippableFact]
    public void CpuPlacedMoeLayers_ApplyTheAdapter()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true).Concat(Fx.RoutingSites()), rank: 2, alpha: 4f, amplitude: 0.1f);   // routing sites (#2131) reach CPU-placed layers through MoeSwiGluMlp.Route / Execute
        float[] baseLogits = Gpu(fx, spv, null, false, nCpuMoe: Fx.NumLayers);
        float[] merged = GpuMerged(adapter, spv, false, nCpuMoe: Fx.NumLayers);
        float[] adapted = Gpu(fx, spv, adapter, false, nCpuMoe: Fx.NumLayers);
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > EffectMin);
        Assert.True(MaxDiff(merged, adapted) < MergeTol + EffectFrac * effect, $"cpu-placed MoE vs merged {MaxDiff(merged, adapted):E2} (effect {effect:E2})");
    }

    /// <summary>A zero-scale adapter leaves every logit bit-identical to the base run; a live one does not.</summary>
    [SkippableFact]
    public void NullAndZeroScale_AreBitIdenticalToTheBaseModel()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var zero = Fx.BuildAdapter("zero", Fx.AllSites(true).Concat(Fx.RoutingSites()), rank: 2, alpha: 0f);   // routing sites included (#2131): a zero-scale gate-vector adapter must keep the fused gate path
        using var live = Fx.BuildAdapter("live", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.1f);
        float[] b = Gpu(fx, spv, null, true);
        Assert.Equal(b.Select(BitConverter.SingleToInt32Bits), Gpu(fx, spv, zero, true).Select(BitConverter.SingleToInt32Bits));
        Assert.True(MaxDiff(b, Gpu(fx, spv, live, true)) > EffectMin);
    }

    /// <summary>
    /// A zero-scale adapter runs the BASE forward (#2131 review): nothing is uploaded, no delta is dispatched and no fused route is bypassed, which is what makes it bit-identical on every route
    /// (a dispatched zero delta turns -0 into +0, and a bypassed fused route is a different reduction). Sensitive control: with the early return disabled (<c>ZeroScaleRunsBase = false</c>, the
    /// pre-fix behaviour) the same adapter dispatches deltas, so the counters can see the regression even where the logits happen to agree.
    /// </summary>
    [SkippableFact]
    public void ZeroScale_RunsTheBaseForward_NoUploadNoDispatch()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var zero = Fx.BuildAdapter("zero", Fx.AllSites(true).Concat(Fx.RoutingSites()), rank: 2, alpha: 0f);
        long sites = -1, experts = -1, bypasses = -1, bytes = -1;
        float[] b = Gpu(fx, spv, null, true);
        float[] z = Gpu(fx, spv, zero, true, inspect: m => { sites = m.LoraSiteDispatches; experts = m.LoraExpertDispatches; bypasses = m.LoraFusedDecodeBypasses; bytes = m.LastLoraDeviceBytes; });
        Assert.Equal(b.Select(BitConverter.SingleToInt32Bits), z.Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(0, sites);
        Assert.Equal(0, experts);
        Assert.Equal(0, bypasses);
        Assert.Equal(0, bytes);
        long mutantSites = 0;
        Gpu(fx, spv, zero, true, configure: m => m.ZeroScaleRunsBase = false, inspect: m => mutantSites = m.LoraSiteDispatches + m.LoraExpertDispatches);
        Assert.True(mutantSites > 0, "control: with the zero-scale early return disabled the adapter dispatched nothing, so this test could not see the regression");
    }

    /// <summary>
    /// The zero-scale route on the single-command-buffer fused decode (#2131 review: the synthetic fixture only takes it with resident banks on some devices, so this skips elsewhere; the real-model
    /// twin is <c>Qwen36ZeroScaleLoraFusedDecodeTests</c> in the integration suite): a zero-scale adapter keeps the fused decode (counter moves, no bypass) and is bit-identical to the base.
    /// </summary>
    [SkippableFact]
    public void ZeroScale_KeepsTheFusedDecode_BitIdentical()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var zero = Fx.BuildAdapter("zero", Fx.AllSites(true).Concat(Fx.RoutingSites()), rank: 2, alpha: 0f);
        long fusedBase = 0, fusedZero = 0, bypass = -1, bypassMutant = 0;
        float[] b = WithResidentMoe(() => Gpu(fx, spv, null, true, inspect: m => fusedBase = m.FusedDecodeForwards));
        Skip.If(fusedBase == 0, "the synthetic MoE fixture does not take the fused decode path on this device");
        float[] z = WithResidentMoe(() => Gpu(fx, spv, zero, true, inspect: m => { fusedZero = m.FusedDecodeForwards; bypass = m.LoraFusedDecodeBypasses; }));
        Assert.Equal(fusedBase, fusedZero);
        Assert.Equal(0, bypass);
        Assert.Equal(b.Select(BitConverter.SingleToInt32Bits), z.Select(BitConverter.SingleToInt32Bits));
        WithResidentMoe(() => Gpu(fx, spv, zero, true, configure: m => m.ZeroScaleRunsBase = false, inspect: m => bypassMutant = m.LoraFusedDecodeBypasses));
        Assert.True(bypassMutant > 0, "control: without the zero-scale early return the fused decode is bypassed");
    }

    /// <summary>
    /// The single-token fused decode (one command buffer, no delta hooks) is bypassed while an adapter is active: the control run takes it (counter), the adapter run does not (bypass
    /// counter) and still matches the merged oracle. Skips when the synthetic fixture does not take the fused path on this device (as the tap test does).
    /// </summary>
    [SkippableFact]
    public void FusedSingleTokenDecode_IsBypassedUnderAnAdapter_AndStillApplied()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.1f);
        long fusedBase = 0;
        WithResidentMoe(() => Gpu(fx, spv, null, true, inspect: m => fusedBase = m.FusedDecodeForwards));
        Skip.If(fusedBase == 0, "the synthetic MoE fixture does not take the fused decode path on this device");
        long fusedLora = -1, bypass = 0;
        float[] adapted = WithResidentMoe(() => Gpu(fx, spv, adapter, true, inspect: m => { fusedLora = m.FusedDecodeForwards; bypass = m.LoraFusedDecodeBypasses; }));
        Assert.Equal(0, fusedLora);
        Assert.True(bypass >= 1, "the adapter forward never reached the bypass");
        float[] merged = WithResidentMoe(() => GpuMerged(adapter, spv, true));
        Assert.True(MaxDiff(merged, adapted) < MergeTol + EffectFrac * MaxDiff(WithResidentMoe(() => Gpu(fx, spv, null, true)), merged), $"fused-route adapter vs merged {MaxDiff(merged, adapted):E2}");
    }

    /// <summary>Each deliberate mistake must fail the merged-oracle parity the real implementation passes, and must change the output so it cannot pass by being inert.</summary>
    [SkippableTheory]
    [InlineData(1, false)]   // SkipNonExpert
    [InlineData(2, false)]   // WrongLayer
    [InlineData(3, false)]   // SkipExperts
    [InlineData(5, false)]   // SkipShared
    [InlineData(4, true)]    // FusedPathDrop
    public void Mutants_AreCaughtByTheMergedOracle(int mutantId, bool decode)
    {
        var mutant = (VulkanQwen3MoeHybridTransformerModel.LoraMutantVk)mutantId;
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.1f);
        // The fused-path mutant runs with resident banks (the only configuration that takes the single-command-buffer decode); every other mutant runs the default.
        bool resident = mutant == VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.FusedPathDrop;
        T Run<T>(Func<T> f) => resident ? WithResidentMoe(f) : f();
        float[] merged = Run(() => GpuMerged(adapter, spv, decode));
        float effect = MaxDiff(Run(() => Gpu(fx, spv, null, decode)), merged);
        Assert.True(MaxDiff(merged, Run(() => Gpu(fx, spv, adapter, decode))) < MergeTol + EffectFrac * effect, "control (real implementation)");
        float[] bad = Run(() => Gpu(fx, spv, adapter, decode, configure: m => m.LoraMut = mutant));
        Assert.True(MaxDiff(merged, bad) > MutantFrac * effect, $"{mutant} survived: it stays within {MaxDiff(merged, bad):E3} of the merged oracle (effect {effect:E3}, needs > {MutantFrac * effect:E3})");
    }

    // ─────────── admission ───────────

    private static LoraAdapter OneEntry(string proj, int layer, int inDim, int outDim, int rank = 2)
    {
        var a = new LoraAdapter("probe", rank, 4f, ["fixture"]);
        a.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned(outDim * (long)rank), LoraAdapter.AllocAligned((long)rank * inDim), inDim, outDim));
        return a;
    }

    [SkippableTheory]
    [InlineData("mlp.gate", 0, 32, 5, 2)]   // wrong width (#2131: the router is hooked, shape-checked)
    [InlineData("mlp.shared_expert_gate", 0, 32, 2, 2)]   // wrong width (#2131)
    [InlineData("gate_proj", 0, 32, 48, 2)]
    [InlineData("q_proj", 0, 32, 96, 2)]
    [InlineData("in_proj_qkv", 2, 32, 40, 2)]
    [InlineData("q_proj", 2, 96, 32, 2)]
    [InlineData("mlp.shared_expert.down_proj", 0, 40, 33, 2)]
    [InlineData("mlp.experts.9.gate_proj", 0, 32, 48, 2)]
    public void AnUnhookedMisfitOrOverRankSite_IsRefusedBeforeAnyDeviceWork(string proj, int layer, int inDim, int outDim, int rank)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var device = VulkanDevice.Create();
        using var model = Build(fx, device, spv);
        using var adapter = OneEntry(proj, layer, inDim, outDim, rank);
        using var kv = model.CreateKvCache(Fx.MaxSeqLen);
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.Forward(Tok, Pos, -1, kv, adapter));
        Assert.True(ex.Message.Contains(proj, StringComparison.Ordinal) || rank > 32, ex.Message);
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, adapter));
        // The refusal ran no compute: the next adapter-less forward equals a fresh baseline.
        using ITensor after = model.Forward(Tok, Pos, -1, kv);
        Assert.Equal(Gpu(fx, spv, null, false).Select(BitConverter.SingleToInt32Bits), CopyAll(after).Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>MTP with an adapter is refused (the verify forwards carry none), and a batched request carrying an adapter is applied per request, never dropped.</summary>
    [SkippableFact]
    public void ForwardBatch_AppliesEachRequestsOwnAdapter()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.1f);
        using var device = VulkanDevice.Create();
        using var model = Build(fx, device, spv);
        model.LoraTmpBf16Override = false;   // same tmp mode as the Gpu(...) reference this is compared with at 1e-4 (Gpu pins F32 tmp; the product default is BF16)
        using var kv = model.CreateKvCache(Fx.MaxSeqLen);
        var req = new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv, Adapter = adapter, GdnState = model.CreateGdnStateCache() };
        var results = model.ForwardBatch([req], -1);
        try
        {
            float[] viaBatch = CopyAll(results[0]);
            float[] viaForward = Gpu(fx, spv, adapter, false);
            Assert.True(MaxDiff(viaBatch, viaForward) < 1e-4f, "ForwardBatch did not apply the request's adapter");
            Assert.True(MaxDiff(viaBatch, Gpu(fx, spv, null, false)) > EffectMin);
        }
        finally { foreach (var r in results) r.Dispose(); }
    }
}
