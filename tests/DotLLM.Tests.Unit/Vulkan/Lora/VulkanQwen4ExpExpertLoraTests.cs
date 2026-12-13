using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Edge0;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan.Lora;

/// <summary>
/// #2162: routed-expert LoRA on the two expert layouts the generic Vulkan Qwen3.5 MoE host used to refuse - Edge0 latent-MoE layers (experts at the latent width, D/U groups, strata
/// pack) and tiered routed experts (slot-rewritten ids) - driven through the qwen4exp composition's expert-adapter seam. The reference is the CPU qwen4exp model with the same
/// adapter (the CPU applies the stock site contract; for Edge0 the latent-width one added in this change, itself checked against a merged-weights float64 oracle in
/// <c>Edge0LoraTests</c>). Mutants (<see cref="VulkanQwen3MoeHybridTransformerModel"/>'s <c>LoraMut</c> seam) must each move the result far outside the measured agreement.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpExpertLoraTests(ITestOutputHelper output)
{
    private static unsafe float[] LastRow(ITensor t)
    {
        int v = t.Shape[1], rows = t.Shape[0];
        return new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)(rows - 1) * v * 4)), v).ToArray();
    }

    private static float[] Cpu(Qwen4ExpTransformerModel m, int[] ids, ILoraAdapter? ad)
    {
        m.ResetSequenceState();
        var pos = Enumerable.Range(0, ids.Length).ToArray();
        using var t = ad is null ? m.Forward(ids, pos, -1) : m.Forward(ids, pos, -1, null, ad);
        return LastRow(t);
    }

    private static float[] Vk(VulkanQwen4ExpTransformerModel m, int[] ids, ILoraAdapter? ad)
    {
        m.ResetSequenceState();
        var pos = Enumerable.Range(0, ids.Length).ToArray();
        using var t = ad is null ? m.Forward(ids, pos, -1) : m.Forward(ids, pos, -1, null, ad);
        return LastRow(t);
    }

    private static float[] VkWithMutant(VulkanQwen4ExpTransformerModel m, int[] ids, ILoraAdapter ad, VulkanQwen3MoeHybridTransformerModel.LoraMutantVk mut)
    {
        m.LoraMut = mut;
        try { return Vk(m, ids, ad); }
        finally { m.LoraMut = VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.None; }
    }

    private static int[] Bits(float[] a) => a.Select(BitConverter.SingleToInt32Bits).ToArray();

    // ───────────────────────────── Edge0 latent-MoE layers ─────────────────────────────

    private sealed class Edge0Rig : IDisposable
    {
        public readonly SyntheticEdge0Model Files = new();
        public readonly Qwen4ExpTransformerModel Cpu;
        public readonly VulkanQwen4ExpTransformerModel Vulkan;
        public readonly int Layers;
        private readonly GgufFile _cpuGguf, _vkGguf;
        private readonly VulkanDevice _device;

        public Edge0Rig(string spvDir)
        {
            var (m, g, c) = ModelLoader.LoadFromGguf(Files.SkeletonPath);
            Cpu = (Qwen4ExpTransformerModel)m; _cpuGguf = g; Layers = c.NumLayers;
            _vkGguf = GgufFile.Open(Files.SkeletonPath);
            _device = VulkanDevice.Create();
            Vulkan = VulkanQwen4ExpTransformerModel.BuildFromGguf(_device, _vkGguf, GgufModelConfigExtractor.Extract(_vkGguf.Metadata), spvDir);
        }

        public void Dispose() { Vulkan.Dispose(); _device.Dispose(); Cpu.Dispose(); _cpuGguf.Dispose(); _vkGguf.Dispose(); Files.Dispose(); }
    }

    private static readonly int[] Prompt24 = Enumerable.Range(0, 24).Select(i => (i * 7 + 3) % 97).ToArray();

    [SkippableTheory]
    [InlineData(1)]    // decode: indexed expert kernels
    [InlineData(5)]    // small-row verify shape
    [InlineData(24)]   // above the grouped-coopmat threshold: the grouped route has no delta hook and must be bypassed
    public void Edge0_ExpertAdapter_MatchesTheCpuModel(int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Edge0Rig(spvDir);
        var ids = Prompt24[..rows];
        var sites = ExpertLoraFixture.ExpertSites(rig.Layers, SyntheticEdge0Pack.Experts, SyntheticEdge0Pack.Latent, SyntheticEdge0Pack.Ff, seed: 21, gain: 1.5f);
        using var ad = ExpertLoraFixture.Build("e0-vk", sites);

        var cpuBase = Cpu(rig.Cpu, ids, null);
        var cpuAd = Cpu(rig.Cpu, ids, ad);
        var vkBase = Vk(rig.Vulkan, ids, null);
        long before = rig.Vulkan.LoraExpertDispatches;
        var vkAd = Vk(rig.Vulkan, ids, ad);
        long dispatches = rig.Vulkan.LoraExpertDispatches - before;

        double noise = ExpertLoraFixture.RelL2(vkBase, cpuBase), agree = ExpertLoraFixture.RelL2(vkAd, cpuAd), effect = ExpertLoraFixture.RelL2(cpuAd, cpuBase);
        output.WriteLine($"rows {rows}: base vulkan-vs-cpu {noise:E2}; adapter vulkan-vs-cpu {agree:E2}; adapter effect {effect:E2}; expert-delta dispatches {dispatches}");
        Assert.True(effect > 0.1, $"the adapter must move the CPU logits (effect {effect:E2})");
        Assert.True(dispatches >= 3 * rig.Layers, $"the expert hooks must have run (dispatches {dispatches})");
        Assert.True(agree < Math.Max(3 * noise, 0.02), $"adapter parity {agree:E2} vs base parity {noise:E2}");
        Assert.True(ExpertLoraFixture.RelL2(vkAd, vkBase) > 0.5 * effect, "the adapter must reach the Vulkan logits");
    }

    [SkippableFact]
    public void Edge0_NullAndZeroScale_AreBitIdenticalToNoAdapter_AndSwitchingAdaptersLeavesNoResidue()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Edge0Rig(spvDir);
        var ids = Prompt24[..1];
        var sites = ExpertLoraFixture.ExpertSites(rig.Layers, SyntheticEdge0Pack.Experts, SyntheticEdge0Pack.Latent, SyntheticEdge0Pack.Ff, seed: 21, gain: 1.5f);
        using var a = ExpertLoraFixture.Build("a", sites);
        using var b = ExpertLoraFixture.Build("b", ExpertLoraFixture.ExpertSites(rig.Layers, SyntheticEdge0Pack.Experts, SyntheticEdge0Pack.Latent, SyntheticEdge0Pack.Ff, seed: 22, gain: 1.5f));
        using var zero = ExpertLoraFixture.Build("zero", sites, alpha: 0f);
        var baseLogits = Vk(rig.Vulkan, ids, null);
        Assert.Equal(Bits(baseLogits), Bits(Vk(rig.Vulkan, ids, zero)));   // decode: the same indexed kernels with or without the (zero) delta
        var la = Vk(rig.Vulkan, ids, a);
        var lb = Vk(rig.Vulkan, ids, b);
        Assert.NotEqual(Bits(la), Bits(lb));
        Assert.Equal(Bits(la), Bits(Vk(rig.Vulkan, ids, a)));              // A -> B -> A reproduces A exactly
        Assert.Equal(Bits(baseLogits), Bits(Vk(rig.Vulkan, ids, null)));   // and the base afterwards
    }

    [SkippableTheory]
    [InlineData("Edge0Skip", 1)]
    [InlineData("SkipExperts", 1)]
    [InlineData("Edge0WrongLayer", 1)]
    [InlineData("Edge0SwapGateUp", 1)]
    [InlineData("FusedPathDrop", 24)]   // the grouped route taken as if no adapter were active
    public void Edge0_Mutants_AreFarFromTheCpuReference(string mutantName, int rows)
    {
        var mutant = Enum.Parse<VulkanQwen3MoeHybridTransformerModel.LoraMutantVk>(mutantName);
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Edge0Rig(spvDir);
        var ids = Prompt24[..rows];
        var sites = ExpertLoraFixture.ExpertSites(rig.Layers, SyntheticEdge0Pack.Experts, SyntheticEdge0Pack.Latent, SyntheticEdge0Pack.Ff, seed: 21, gain: 1.5f);
        using var ad = ExpertLoraFixture.Build("e0-mut", sites);
        var cpuAd = Cpu(rig.Cpu, ids, ad);
        double good = ExpertLoraFixture.RelL2(Vk(rig.Vulkan, ids, ad), cpuAd);
        double bad = ExpertLoraFixture.RelL2(VkWithMutant(rig.Vulkan, ids, ad, mutant), cpuAd);
        output.WriteLine($"{mutant} rows {rows}: real {good:E2}, mutant {bad:E2} (x{bad / good:F1})");
        Assert.True(bad > 4 * good && bad > 0.1, $"{mutant} must be far from the CPU reference (mutant {bad:E2}, real {good:E2})");
    }


    [SkippableTheory]
    [InlineData(1)]
    [InlineData(24)]
    public void Edge0_PerSiteRankAndScale_MatchTheCpuModel_AndDifferFromTheUniformAdapter(int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Edge0Rig(spvDir);
        var ids = Prompt24[..rows];
        var sites = ExpertLoraFixture.ExpertSites(rig.Layers, SyntheticEdge0Pack.Experts, SyntheticEdge0Pack.Latent, SyntheticEdge0Pack.Ff, seed: 21, gain: 1.5f);
        using var uniform = ExpertLoraFixture.Build("uniform", sites);
        using var perSite = ExpertLoraFixture.BuildPerSite("per-site", sites);
        var cpuU = Cpu(rig.Cpu, ids, uniform); var cpuP = Cpu(rig.Cpu, ids, perSite);
        var vkU = Vk(rig.Vulkan, ids, uniform); var vkP = Vk(rig.Vulkan, ids, perSite);
        double agree = ExpertLoraFixture.RelL2(vkP, cpuP), control = ExpertLoraFixture.RelL2(cpuP, cpuU), vkControl = ExpertLoraFixture.RelL2(vkP, vkU);
        output.WriteLine($"rows {rows}: per-site vulkan-vs-cpu {agree:E2}; per-site vs uniform on CPU {control:E2}, on Vulkan {vkControl:E2}");
        Assert.True(control > 0.1 && vkControl > 0.1, "the per-site adapter must differ from the uniform one (the control must be able to fail)");
        Assert.True(agree < Math.Max(0.1, 0.5 * control), $"per-site parity {agree:E2}");
    }
    [SkippableFact]
    public void Edge0_Admission_RefusesWhatItCannotApply_BeforeAnyDeviceWork()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Edge0Rig(spvDir);
        int E = SyntheticEdge0Pack.Experts, L = SyntheticEdge0Pack.Latent, F = SyntheticEdge0Pack.Ff, H = SyntheticEdge0Pack.Hidden;
        using var hiddenWidth = ExpertLoraFixture.Build("hw", ExpertLoraFixture.ExpertSites(rig.Layers, E, H, F, seed: 1, pick: (l, e) => l == 0 && e == 0));
        var ex = Assert.Throws<LoraNotSupportedException>(() => rig.Vulkan.RequireAdapterAcceptable(hiddenWidth));
        Assert.Contains("does not match the base projection", ex.Message);
        using var oob = ExpertLoraFixture.Build("oob", ExpertLoraFixture.ExpertSites(rig.Layers, E + 1, L, F, seed: 1, pick: (l, e) => e == E));
        Assert.Throws<LoraNotSupportedException>(() => rig.Vulkan.RequireAdapterAcceptable(oob));
    }

    // ───────────────────────────── tiered routed experts ─────────────────────────────

    private sealed class TierRig : IDisposable
    {
        public readonly Q4eRig Rig;
        public readonly VulkanQwen4ExpTransformerModel Tiered;
        public readonly ModelConfig Config;
        private readonly GgufFile _gguf;

        public TierRig(string spvDir, int slots)
        {
            Rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(11), spvDir);   // 512 experts, Q4_K gate/up + Q5_1 down: the fused single-token chain is available
            _gguf = GgufFile.Open(Rig.FilePath);
            Config = GgufModelConfigExtractor.Extract(_gguf.Metadata);
            Tiered = VulkanQwen4ExpTransformerModel.BuildFromGguf(Rig.Device, _gguf, Config, spvDir, null, null, expertSlots: slots);
        }

        public void Dispose() { Tiered.Dispose(); _gguf.Dispose(); Rig.Dispose(); }
    }

    private static float[][] Steps(Func<int, float[]> step, int count) => Enumerable.Range(0, count).Select(step).ToArray();

    [SkippableFact]
    public void Tiered_ExpertAdapter_EqualsTheResidentModel_AndMatchesTheCpuModel()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var tr = new TierRig(spvDir, slots: 24);
        var cfg = tr.Config;
        Assert.True(tr.Tiered.ExpertsTiered);
        var sites = ExpertLoraFixture.ExpertSites(cfg.NumLayers, cfg.Moe!.NumExperts, cfg.HiddenSize, cfg.Moe.MoeIntermediateSize, seed: 33, gain: 1.5f);
        using var ad = ExpertLoraFixture.Build("tier", sites);
        var ids = VulkanQwen4ExpParityTests.Ids(8, cfg.VocabSize, seed: 91);

        // decode token by token (tiered experts are single-row): every step's logits, resident vs tiered, both with the adapter
        double worstEq = 0, worstCpu = 0, worstNoise = 0, worstEffect = 1e9;
        tr.Rig.Cpu.ResetSequenceState();
        tr.Rig.Vk.ResetSequenceState(); tr.Tiered.ResetSequenceState();
        
        var cpuAdLogits = new List<float[]>(); var cpuBaseLogits = new List<float[]>();
        tr.Rig.Cpu.ResetSequenceState();
        for (int i = 0; i < ids.Length; i++) { using var t = tr.Rig.Cpu.Forward([ids[i]], [i], -1, null, ad); cpuAdLogits.Add(LastRow(t)); }
        tr.Rig.Cpu.ResetSequenceState();
        for (int i = 0; i < ids.Length; i++) { using var t = tr.Rig.Cpu.Forward([ids[i]], [i], -1); cpuBaseLogits.Add(LastRow(t)); }
        long before = tr.Tiered.LoraExpertDispatches;
        for (int i = 0; i < ids.Length; i++)
        {
            float[] r, t2;
            using (var a = tr.Rig.Vk.Forward([ids[i]], [i], -1, null, ad)) r = LastRow(a);
            using (var b = tr.Tiered.Forward([ids[i]], [i], -1, null, ad)) t2 = LastRow(b);
            worstEq = Math.Max(worstEq, ExpertLoraFixture.RelL2(t2, r));
            worstCpu = Math.Max(worstCpu, ExpertLoraFixture.RelL2(t2, cpuAdLogits[i]));
            worstEffect = Math.Min(worstEffect, ExpertLoraFixture.RelL2(cpuAdLogits[i], cpuBaseLogits[i]));
            Assert.Equal(Bits(r), Bits(t2));   // same kernels and bytes, only slot numbers differ: bit-identical
        }

        long dispatches = tr.Tiered.LoraExpertDispatches - before;
        var tier = tr.Tiered.ExpertTier!;
        output.WriteLine($"tiered vs resident (adapter) worst rel L2 {worstEq:E2}; tiered vs CPU (adapter) worst {worstCpu:E2}; smallest adapter effect {worstEffect:E2}; dispatches {dispatches}; {tr.Tiered.ExpertTierSummary}");
        Assert.True(worstEffect > 0.02, $"the adapter must move the CPU logits (smallest effect {worstEffect:E2})");
        Assert.True(worstCpu < 0.02 + worstNoise, $"tiered adapter vs CPU adapter {worstCpu:E2}");
        Assert.True(tier.Misses > 0 && tier.Evictions > 0, "the tier must have loaded and evicted experts");
        Assert.True(dispatches >= 3 * cfg.NumLayers * ids.Length, $"expert hooks must run on every tiered layer of every step (dispatches {dispatches})");
    }

    [SkippableTheory]
    [InlineData("TierSlotIds")]      // the packed delta reads the slot numbers as expert ids
    [InlineData("SkipExperts")]
    [InlineData("FusedPathDrop")]    // the fused single-token chain taken as if no adapter were active
    public void Tiered_Mutants_AreFarFromTheCpuReference(string mutantName)
    {
        var mutant = Enum.Parse<VulkanQwen3MoeHybridTransformerModel.LoraMutantVk>(mutantName);
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var tr = new TierRig(spvDir, slots: 24);
        var cfg = tr.Config;
        var sites = ExpertLoraFixture.ExpertSites(cfg.NumLayers, cfg.Moe!.NumExperts, cfg.HiddenSize, cfg.Moe.MoeIntermediateSize, seed: 33, gain: 1.5f);
        using var ad = ExpertLoraFixture.Build("tier-mut", sites);
        var ids = VulkanQwen4ExpParityTests.Ids(4, cfg.VocabSize, seed: 91);
        tr.Rig.Cpu.ResetSequenceState();
        float[] cpuAd = [];
        for (int i = 0; i < ids.Length; i++) { using var t = tr.Rig.Cpu.Forward([ids[i]], [i], -1, null, ad); cpuAd = LastRow(t); }

        float[] Run(VulkanQwen3MoeHybridTransformerModel.LoraMutantVk m)
        {
            tr.Tiered.LoraMut = m; tr.Tiered.ResetSequenceState();
            try
            {
                
                float[] last = [];
                for (int i = 0; i < ids.Length; i++) { using var t = tr.Tiered.Forward([ids[i]], [i], -1, null, ad); last = LastRow(t); }
                return last;
            }
            finally { tr.Tiered.LoraMut = VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.None; }
        }
        double good = ExpertLoraFixture.RelL2(Run(VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.None), cpuAd);
        double bad = ExpertLoraFixture.RelL2(Run(mutant), cpuAd);
        output.WriteLine($"{mutant}: real {good:E2}, mutant {bad:E2} (x{bad / good:F1})");
        Assert.True(bad > 4 * good && bad > 0.05, $"{mutant} must be far from the CPU reference (mutant {bad:E2}, real {good:E2})");
    }
}
