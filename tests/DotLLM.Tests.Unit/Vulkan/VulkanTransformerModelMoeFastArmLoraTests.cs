using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Flint;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Router and routed-expert LoRA on the dense Vulkan MoE host WITH QUANTIZED BANKS (#2143): the Flint fixture (Q4_1 routed banks, 4 MoE layers) takes the fast expert arms
/// (grouped Q4_1 v2 prefill, indexed MMVQ, the fused single-token layer). A router-only adapter must keep them (its delta rides on the logits, which every arm reads after the top-k);
/// an adapter with routed-expert sites bypasses the grouped arms for the layers that carry them and runs the MMVQ arm with the indexed deltas (it used to fail loudly, or answer from the
/// scalar kernel that has no Q4_1 path). Oracle: the CPU model with the same adapter on the same GGUF, compared on the DELTA the adapter makes (adapted minus base logits per row) so the
/// engines' own Q4_1 noise cancels; the mutants (expert dropped, expert shifted, router dropped) must destroy that agreement.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanTransformerModelMoeFastArmLoraTests
{
    private readonly ITestOutputHelper _output;
    public VulkanTransformerModelMoeFastArmLoraTests(ITestOutputHelper output) => _output = output;

    private const int Prefill = 20, Decode = 3, Rank = 4;
    private static readonly int[] MoeLayers = [2, 3, 4, 5];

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
        return all.ToArray();
    }

    private static float[] CpuRows(FlintVulkanParityTests.Fixture fx, int[] ids, ILoraAdapter? adapter)
    {
        using var cpu = TransformerModel.LoadFromGguf(fx.Gguf, fx.Config, DotLLM.Core.Configuration.ThreadingConfig.SingleThreaded);
        using ITensor t = cpu.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), deviceId: -1, kvCache: null, adapter);
        return FlintVulkanParityTests.Copy(t);
    }

    private static float[] Sub(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        var d = new float[a.Length];
        for (int i = 0; i < d.Length; i++) d[i] = a[i] - b[i];
        return d;
    }

    /// <summary>Median over rows of max|vkDelta - cpuDelta| / max|cpuDelta| (0 = the Vulkan adapter does what the CPU adapter does).</summary>
    private double Disagreement(string tag, float[] vkDelta, float[] cpuDelta, int vocab, out float effect)
    {
        int rows = cpuDelta.Length / vocab;
        var rel = new double[rows];
        effect = 0;
        for (int r = 0; r < rows; r++)
        {
            float num = 0, den = 0;
            for (int c = 0; c < vocab; c++)
            {
                num = MathF.Max(num, MathF.Abs(vkDelta[r * vocab + c] - cpuDelta[r * vocab + c]));
                den = MathF.Max(den, MathF.Abs(cpuDelta[r * vocab + c]));
            }
            effect = MathF.Max(effect, den);
            rel[r] = num / MathF.Max(den, 1e-9f);
        }
        double median = rel.OrderBy(x => x).ElementAt(rows / 2);
        _output.WriteLine($"[{tag}] rows={rows} effect={effect:E2} median rel disagreement={median:E2}");
        return median;
    }

    private const double AgreeLimit = 0.35, MutantFloor = 0.6;
    private const float EffectMin = 0.05f;

    /// <summary>A router-only adapter keeps the fast arms: the fused single-token layer at decode and (where the device has the grouped kernels) the grouped Q4_1 v2 prefill; the answer matches the CPU hook.</summary>
    [SkippableFact]
    public void RouterOnlyAdapter_KeepsTheFastArms_AndMatchesTheCpuHook()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = new FlintVulkanParityTests.Fixture(FlintVulkanParityTests.Q41(window: 4));
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = Adapter("router", router: true, experts: null, amp: 0.35f);
        float[] cpuDelta = Sub(CpuRows(fx, ids, adapter), CpuRows(fx, ids, null));

        using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
        float[] baseRows = VkRows(vk, ids, null);
        long fusedBase = vk.GenericMoeDecodeFusedCount, groupedBase = vk.GroupedMoeQ4_1V2DispatchCount, mmvqBase = vk.GenericMoeMmvqLayerCount;
        var hits = new Dictionary<string, int>();
        vk.LoraSiteHits = hits;
        float[] vkDelta = Sub(VkRows(vk, ids, adapter), baseRows);
        long fused = vk.GenericMoeDecodeFusedCount - fusedBase, grouped = vk.GroupedMoeQ4_1V2DispatchCount - groupedBase, mmvq = vk.GenericMoeMmvqLayerCount - mmvqBase;
        _output.WriteLine($"fast arms under the adapter: fusedDecode={fused} (base run {fusedBase}) groupedQ4_1v2={grouped} (base run {groupedBase}) mmvq={mmvq} (base run {mmvqBase}); router hits={hits.GetValueOrDefault("mlp.gate")}");

        Assert.True(hits.GetValueOrDefault("mlp.gate") >= MoeLayers.Length * (1 + Decode), "the router hook did not reach every MoE layer of every forward (fused decode included)");
        // Whatever fast arm the base run took, the adapter run must take it too (the device decides which exist).
        if (fusedBase > 0) Assert.True(fused > 0, "the fused single-token MoE layer was bypassed by a router-only adapter");
        if (groupedBase > 0) Assert.True(grouped > 0, "the grouped Q4_1 v2 prefill arm was bypassed by a router-only adapter");
        if (mmvqBase > 0) Assert.True(mmvq > 0, "the MMVQ arm was bypassed by a router-only adapter");
        Assert.True(fusedBase + groupedBase + mmvqBase > 0, "no fast arm ran in the base run: this test would be vacuous");

        double d = Disagreement("router-only", vkDelta, cpuDelta, fx.Config.VocabSize, out float effect);
        Assert.True(effect > EffectMin, $"the router adapter barely moves the CPU logits ({effect:E2})");
        Assert.True(d < AgreeLimit, $"Vulkan router delta disagrees with the CPU hook (median {d:E2})");
    }

    /// <summary>An adapter with routed-expert sites runs through the MMVQ arm (decode AND the 20-row prefill, where the grouped arms are bypassed), applies the indexed deltas, and matches the CPU hook.</summary>
    [SkippableFact]
    public void ExpertAdapter_RunsTheMmvqArmWithDeltas_AndMatchesTheCpuHook()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = new FlintVulkanParityTests.Fixture(FlintVulkanParityTests.Q41(window: 4));
        int[] ids = FlintVulkanParityTests.Ids(Prefill + Decode);
        using var adapter = Adapter("experts", router: false, experts: [5, 1, 6, 2], amp: 0.35f);
        float[] cpuDelta = Sub(CpuRows(fx, ids, adapter), CpuRows(fx, ids, null));

        using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
        float[] baseRows = VkRows(vk, ids, null);
        long groupedBase = vk.GroupedMoeDispatchCount, mmvqBase = vk.GenericMoeMmvqLayerCount;
        var hits = new Dictionary<string, int>();
        vk.LoraSiteHits = hits;
        float[] vkDelta = Sub(VkRows(vk, ids, adapter), baseRows);
        long grouped = vk.GroupedMoeDispatchCount - groupedBase, mmvq = vk.GenericMoeMmvqLayerCount - mmvqBase;
        _output.WriteLine($"expert adapter: grouped={grouped} mmvq={mmvq}");
        Assert.Equal(0, grouped);   // the grouped arms cannot take the indexed delta: bypassed for these layers
        Assert.True(mmvq >= MoeLayers.Length * (1 + Decode), $"the MMVQ arm ran {mmvq} layer-forwards (expected every MoE layer of every forward)");
        double d = Disagreement("experts", vkDelta, cpuDelta, fx.Config.VocabSize, out float effect);
        Assert.True(effect > EffectMin, $"the expert adapter barely moves the CPU logits ({effect:E2})");
        Assert.True(d < AgreeLimit, $"Vulkan expert delta disagrees with the CPU hook (median {d:E2})");
    }

    /// <summary>The same agreement must be destroyed by each mutant (so the two tests above can fail).</summary>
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
        using var adapter = routerAdapter ? Adapter("router", true, null, 0.35f) : Adapter("experts", false, [5, 1, 6, 2], 0.35f);
        float[] cpuDelta = Sub(CpuRows(fx, ids, adapter), CpuRows(fx, ids, null));
        using var vk = VulkanTransformerModel.LoadFromGguf(fx.Gguf, fx.Config, spv);
        float[] baseRows = VkRows(vk, ids, null);
        double good = Disagreement("unmutated", Sub(VkRows(vk, ids, adapter), baseRows), cpuDelta, fx.Config.VocabSize, out float effect);
        Assert.True(good < AgreeLimit && effect > EffectMin, "the unmutated hook must agree first");
        vk.LoraMut = mutant;
        double bad = Disagreement($"mutant {mutantName}", Sub(VkRows(vk, ids, adapter), baseRows), cpuDelta, fx.Config.VocabSize, out _);
        Assert.True(bad > MutantFloor, $"mutant {mutantName} survived (median disagreement {bad:E2})");
    }
}
