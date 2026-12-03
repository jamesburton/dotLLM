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
    private const float MergeTol = 2e-3f;   // F16 factors: the merged F32 oracle differs by the factor narrowing (~1e-3 relative on a delta)
    private const float CpuTol = 8e-3f;
    private const float EffectMin = 4e-3f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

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
        Action<VulkanQwen3MoeHybridTransformerModel>? inspect = null)
    {
        using var device = VulkanDevice.Create();
        using var m = Build(fx, device, spv, nCpuMoe);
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
        Assert.True(diff < MergeTol, $"layer {layer} '{site}': runtime delta differs from the merged weights by {diff:E2} (effect {effect:E2})");
        float cpuDiff = MaxDiff(Cpu(fx, adapter, false), adapted);
        Assert.True(cpuDiff < CpuTol, $"layer {layer} '{site}': Vulkan vs CPU adapter {cpuDiff:E2}");
    }

    /// <summary>Every site on every layer, experts included: prefill, and prefill + a decode step through the KV cache (the decode step is the single-token fused-route bypass).</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllSites_MatchMergedWeightsAndCpu(bool decode)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.3f);
        float[] baseLogits = Gpu(fx, spv, null, decode);
        float[] merged = GpuMerged(adapter, spv, decode);
        float[] adapted = Gpu(fx, spv, adapter, decode);
        Assert.True(MaxDiff(baseLogits, merged) > EffectMin);
        Assert.True(MaxDiff(merged, adapted) < MergeTol * 2, $"all-sites vs merged {MaxDiff(merged, adapted):E2}");
        Assert.True(MaxDiff(Cpu(fx, adapter, decode), adapted) < CpuTol * 2, $"all-sites vs CPU {MaxDiff(Cpu(fx, adapter, decode), adapted):E2}");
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
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.3f);
        float[] merged = GpuMerged(adapter, spv, false);
        float[] adapted = Gpu(fx, spv, adapter, false, configure: m => { m.FactorFormatOverride = format; m.LoraTmpBf16Override = bf16Tmp; });
        float tol = bf16Tmp || format == VulkanLoraAdapter.FactorFormat.BF16 ? MergeTol * 6 : MergeTol * 2;
        Assert.True(MaxDiff(merged, adapted) < tol, $"{format} bf16tmp={bf16Tmp}: {MaxDiff(merged, adapted):E2}");
    }

    /// <summary>With every MoE layer CPU-placed the routed experts and the shared expert run through the CPU kernel, which now applies the adapter (it used to drop it silently).</summary>
    [SkippableFact]
    public void CpuPlacedMoeLayers_ApplyTheAdapter()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.3f);
        float[] baseLogits = Gpu(fx, spv, null, false, nCpuMoe: Fx.NumLayers);
        float[] merged = GpuMerged(adapter, spv, false, nCpuMoe: Fx.NumLayers);
        float[] adapted = Gpu(fx, spv, adapter, false, nCpuMoe: Fx.NumLayers);
        Assert.True(MaxDiff(baseLogits, merged) > EffectMin);
        Assert.True(MaxDiff(merged, adapted) < MergeTol * 2, $"cpu-placed MoE vs merged {MaxDiff(merged, adapted):E2}");
    }

    /// <summary>A zero-scale adapter leaves every logit bit-identical to the base run; a live one does not.</summary>
    [SkippableFact]
    public void NullAndZeroScale_AreBitIdenticalToTheBaseModel()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var zero = Fx.BuildAdapter("zero", Fx.AllSites(true), rank: 2, alpha: 0f);
        using var live = Fx.BuildAdapter("live", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.3f);
        float[] b = Gpu(fx, spv, null, true);
        Assert.Equal(b.Select(BitConverter.SingleToInt32Bits), Gpu(fx, spv, zero, true).Select(BitConverter.SingleToInt32Bits));
        Assert.True(MaxDiff(b, Gpu(fx, spv, live, true)) > EffectMin);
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
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.3f);
        long fusedBase = 0;
        Gpu(fx, spv, null, true, inspect: m => fusedBase = m.FusedDecodeForwards);
        Skip.If(fusedBase == 0, "the synthetic MoE fixture does not take the fused decode path on this device");
        long fusedLora = -1, bypass = 0;
        float[] adapted = Gpu(fx, spv, adapter, true, inspect: m => { fusedLora = m.FusedDecodeForwards; bypass = m.LoraFusedDecodeBypasses; });
        Assert.Equal(0, fusedLora);
        Assert.True(bypass >= 1, "the adapter forward never reached the bypass");
        Assert.True(MaxDiff(GpuMerged(adapter, spv, true), adapted) < MergeTol * 2);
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
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.3f);
        float[] merged = GpuMerged(adapter, spv, decode);
        Assert.True(MaxDiff(merged, Gpu(fx, spv, adapter, decode)) < MergeTol * 2, "control (real implementation)");
        float[] bad = Gpu(fx, spv, adapter, decode, configure: m => m.LoraMut = mutant);
        if (mutant == VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.FusedPathDrop)
        {
            // The fused path is only taken when the fixture can take it; if it cannot, the mutant is equivalent here (reported by the bypass test's skip).
            long fused = 0;
            Gpu(fx, spv, null, true, inspect: m => fused = m.FusedDecodeForwards);
            Skip.If(fused == 0, "the fused decode path is not taken on this fixture/device, so a fused-path drop is not observable here");
        }
        Assert.True(MaxDiff(merged, bad) > MergeTol * 2 + 1e-3f, $"{mutant} survived: it stays within {MaxDiff(merged, bad):E3} of the merged oracle");
    }

    // ─────────── admission ───────────

    private static LoraAdapter OneEntry(string proj, int layer, int inDim, int outDim, int rank = 2)
    {
        var a = new LoraAdapter("probe", rank, 4f, ["fixture"]);
        a.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned(outDim * (long)rank), LoraAdapter.AllocAligned((long)rank * inDim), inDim, outDim));
        return a;
    }

    [SkippableTheory]
    [InlineData("mlp.gate", 0, 32, 4, 2)]
    [InlineData("mlp.shared_expert_gate", 0, 32, 1, 2)]
    [InlineData("gate_proj", 0, 32, 48, 2)]
    [InlineData("q_proj", 0, 32, 96, 2)]
    [InlineData("in_proj_qkv", 2, 32, 40, 2)]
    [InlineData("q_proj", 2, 96, 32, 2)]
    [InlineData("mlp.shared_expert.down_proj", 0, 40, 33, 2)]
    [InlineData("mlp.experts.9.gate_proj", 0, 32, 48, 2)]
    [InlineData("o_proj", 2, 48, 32, 33)]   // rank above the Vulkan limit of 32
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
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.3f);
        using var device = VulkanDevice.Create();
        using var model = Build(fx, device, spv);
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
