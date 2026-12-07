using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Router (<c>mlp.gate</c>) and shared-expert gate vector (<c>mlp.shared_expert_gate</c>) LoRA on the Vulkan Qwen3.5 / 3.6 MoE hybrid (#2131): the Vulkan mirror of
/// <c>Qwen3MoeHybridRoutingLoraTests</c>. The router delta joins the raw logits before the top-k, the gate-vector delta the gate logit before the sigmoid (the fused gate-logit + sigmoid + add
/// is replaced by logit GEMV + delta + sigmoid-gated add while the adapter targets the site).
/// <para>
/// Oracle: the adapter MERGED into the F32 router / gate vector of an identical Vulkan model. A router adapter can move the routing, so every comparison first asserts that the hook model and the merged
/// model selected the SAME experts at every layer (<see cref="VulkanQwen3MoeHybridTransformerModel.RoutingTap"/>, prefill), and a separate test asserts the adapter flips selections against the base model
/// (otherwise a delta applied after the top-k would pass). Mutants: skip routing, router delta after the top-k, wrong layer.
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanQwen3MoeHybridRoutingLoraTests
{
    private const float MergeTol = 2e-3f, EffectFrac = 0.01f, MutantFrac = 0.05f, EffectMin = 2e-3f;
    private const float RouterAmp = 0.5f, GateAmp = 0.5f;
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
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    private static int SelectionDiffs(List<(int Layer, int[] Picked)> a, List<(int Layer, int[] Picked)> b)
    {
        Assert.Equal(a.Count, b.Count);
        int diffs = 0;
        for (int c = 0; c < a.Count; c++)
        {
            Assert.Equal(a[c].Layer, b[c].Layer);
            for (int t = 0; t < a[c].Picked.Length; t += Fx.TopK)
                if (!a[c].Picked.AsSpan(t, Fx.TopK).ToArray().Order().SequenceEqual(b[c].Picked.AsSpan(t, Fx.TopK).ToArray().Order())) diffs++;
        }
        return diffs;
    }

    private static (float[] Logits, List<(int Layer, int[] Picked)> Sel) Gpu(Fx fx, string spv, ILoraAdapter? adapter, bool decode = false,
        Action<VulkanQwen3MoeHybridTransformerModel>? configure = null, Action<VulkanQwen3MoeHybridTransformerModel>? inspect = null)
    {
        using var device = VulkanDevice.Create();
        using var m = VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(device, fx.Config, fx.Layers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.F32,
            Fx.VocabSize, Fx.Hidden, fx.TokenEmbedPtr, QuantizationType.F32, spv, 0);
        configure?.Invoke(m);
        var sel = new List<(int, int[])>();
        m.RoutingTap = (layer, picked) => sel.Add((layer, picked));
        using var kv = m.CreateKvCache(Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = CopyAll(p);
        m.RoutingTap = null;   // the selection of the prefill only: the base decode step takes the fused single-token layer, which has no tap
        if (decode)
        {
            using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);
            r = r.Concat(CopyAll(d)).ToArray();
        }
        inspect?.Invoke(m);
        return (r, sel);
    }

    private static (float[] Logits, List<(int Layer, int[] Picked)> Sel) Merged(ILoraAdapter adapter, string spv, bool decode = false)
    {
        using var fx = Fx.Build(5);
        fx.Merge(adapter);
        return Gpu(fx, spv, null, decode);
    }

    public static IEnumerable<object[]> Cases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            yield return [l, Qwen3MoeHybridLora.RouterSite];
            yield return [l, Qwen3MoeHybridLora.SharedGateVectorSite];
        }
    }

    /// <summary>One routing site on one layer, alone: hook == merged weights with IDENTICAL selections at every layer, the hook ran, and the adapter moves the logits.</summary>
    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void SingleRoutingSite_MatchesMergedWeights_WithTheSameRouting(int layer, string site)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter($"r-{layer}-{site}", [(layer, site)], rank: 3, alpha: 6f, amplitude: site == Qwen3MoeHybridLora.RouterSite ? RouterAmp : GateAmp, narrowToF16: true);
        var baseRun = Gpu(fx, spv, null);
        var merged = Merged(adapter, spv);
        float effect = MaxDiff(baseRun.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"layer {layer} '{site}': the adapter barely moves the merged logits ({effect:E2}); parity would be vacuous");
        long dispatches = 0;
        var hooked = Gpu(fx, spv, adapter, inspect: m => dispatches = m.LoraSiteDispatches);
        Assert.True(dispatches >= 1, "the Vulkan hook never reached the site");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        float diff = MaxDiff(merged.Logits, hooked.Logits);
        Assert.True(diff < MergeTol + EffectFrac * effect, $"layer {layer} '{site}': hook differs from merged weights by {diff:E2} (effect {effect:E2})");
    }

    /// <summary>Precondition: the router adapter really flips selections against the base model (so 'applied after top-k' cannot pass).</summary>
    [SkippableFact]
    public void RouterAdapter_ChangesTheSelectedExperts()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("routers", Fx.RoutingSites().Where(s => s.Proj == Qwen3MoeHybridLora.RouterSite), rank: 3, alpha: 6f, amplitude: RouterAmp, narrowToF16: true);
        int flips = SelectionDiffs(Gpu(fx, spv, null).Sel, Gpu(fx, spv, adapter).Sel);
        Assert.True(flips >= 3, $"only {flips} selections flipped: the router tests could not tell 'applied before top-k' from 'applied after'");
    }

    /// <summary>
    /// #2143: the same adapter written as a Hugging Face PEFT directory (GDN, shared expert, attention, experts, router, shared gate), loaded by <c>PeftAdapterLoader</c> and run on Vulkan, equals the
    /// merged-weights Vulkan model with identical routing and the in-memory adapter's run. (This fixture has NKHead 1, so the value-head permutation is the identity here; the device receives the factors
    /// the loader produced, the permutation itself is pinned by the CPU loader suite.)
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void PeftLoadedAdapter_AllSites_MatchesMergedWeightsAndInMemoryAdapter(bool decode)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var source = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true).Concat(Fx.RoutingSites()), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        string dir = Qwen3MoeHybridPeftLoadLoraTests.WritePeft(Path.Combine(Path.GetTempPath(), $"dotllm-peft-vk-{Guid.NewGuid():N}"), source);
        try
        {
            using var loaded = DotLLM.Models.Architectures.PeftAdapterLoader.LoadFromDirectory("hf", dir, fx.Config);
            var baseRun = Gpu(fx, spv, null, decode);
            var merged = Merged(source, spv, decode);
            var fromMemory = Gpu(fx, spv, source, decode);
            long dispatches = 0;
            var fromDisk = Gpu(fx, spv, loaded, decode, inspect: m => dispatches = m.LoraSiteDispatches);
            float effect = MaxDiff(baseRun.Logits, merged.Logits);
            Assert.True(effect > EffectMin, $"the adapter barely moves the merged logits ({effect:E2})");
            Assert.True(dispatches >= 1, "the Vulkan hook never ran for the PEFT-loaded adapter");
            Assert.Equal(0, SelectionDiffs(merged.Sel, fromDisk.Sel));
            float vsMemory = MaxDiff(fromMemory.Logits, fromDisk.Logits);
            Assert.True(vsMemory < 1e-6f, $"PEFT-loaded vs in-memory adapter on Vulkan: {vsMemory:E2}");
            float vsMerged = MaxDiff(merged.Logits, fromDisk.Logits);
            Assert.True(vsMerged < MergeTol + EffectFrac * effect, $"PEFT-loaded vs merged on Vulkan: {vsMerged:E2} (effect {effect:E2})");
        }
        finally { try { Directory.Delete(dir, recursive: true); } catch { } }
    }

    /// <summary>Every site, routing included, prefill and prefill + a decode step (the single-token fused-route bypass).</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllSitesIncludingRouting_MatchMergedWeights(bool decode)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true).Concat(Fx.RoutingSites()), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        var baseRun = Gpu(fx, spv, null, decode);
        var merged = Merged(adapter, spv, decode);
        var hooked = Gpu(fx, spv, adapter, decode);
        float effect = MaxDiff(baseRun.Logits, merged.Logits);
        Assert.True(effect > EffectMin);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(MaxDiff(merged.Logits, hooked.Logits) < MergeTol + EffectFrac * effect, $"all-sites vs merged {MaxDiff(merged.Logits, hooked.Logits):E2} (effect {effect:E2})");
    }

    /// <summary>Each mutant must fail the merged oracle (so the tests above can fail): routing dropped, router delta after the top-k, delta of the other layer of the pair.</summary>
    [SkippableTheory]
    [InlineData("SkipRouting")]
    [InlineData("RouterAfterTopk")]
    [InlineData("WrongLayer")]
    public void Mutants_AreCaughtByTheMergedOracle(string mutantName)
    {
        var mutant = Enum.Parse<VulkanQwen3MoeHybridTransformerModel.LoraMutantVk>(mutantName);
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("routing", Fx.RoutingSites(), rank: 3, alpha: 6f, amplitude: 0.4f, narrowToF16: true);
        var baseRun = Gpu(fx, spv, null);
        var merged = Merged(adapter, spv);
        float effect = MaxDiff(baseRun.Logits, merged.Logits);
        Assert.True(effect > EffectMin);
        var good = Gpu(fx, spv, adapter);
        Assert.True(MaxDiff(merged.Logits, good.Logits) < MergeTol + EffectFrac * effect, "the unmutated hook must pass first");
        var bad = Gpu(fx, spv, adapter, configure: m => m.LoraMut = mutant);
        Assert.True(MaxDiff(merged.Logits, bad.Logits) > MutantFrac * effect, $"mutant {mutant} survived the merged-weights oracle (diff {MaxDiff(merged.Logits, bad.Logits):E2}, effect {effect:E2})");
    }

    /// <summary>Admission: the routing sites are accepted and count as token-level sites; a wrong width is refused whole.</summary>
    [SkippableFact]
    public void Admission_AcceptsTheRoutingSites_AndChecksTheirShape()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var device = VulkanDevice.Create();
        using var m = VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(device, fx.Config, fx.Layers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.F32,
            Fx.VocabSize, Fx.Hidden, fx.TokenEmbedPtr, QuantizationType.F32, spv, 0);
        using var ok = Fx.BuildAdapter("ok", Fx.RoutingSites(), 2, 4f);
        m.RequireAdapterAcceptable(ok);
        var bad = new LoraAdapter("bad", 2, 4f, ["fixture"]);
        bad.AddLayerWeights(0, "mlp.gate", new LoraLayerWeights(LoraAdapter.AllocAligned(2L * 5), LoraAdapter.AllocAligned(2L * Fx.Hidden), Fx.Hidden, 5));
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(bad));
        Assert.Contains("mlp.gate", ex.Message, StringComparison.Ordinal);
    }
}
