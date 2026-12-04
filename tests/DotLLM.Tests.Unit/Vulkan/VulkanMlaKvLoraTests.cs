using DotLLM.Core.Attention;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2158: Vulkan runtime LoRA on the MLA <c>kv_a_proj_with_mqa</c> (expanded split path and absorbed fused path) and <c>kv_b_proj</c> (absorbed path, applied on the
/// absorbed product's inputs / outputs, never materialised). Each case compares the Vulkan model under the adapter with (1) the CPU model under the same adapter and
/// (2) the CPU model with the adapter merged into F32 weights, on a non-square two-layer fixture where every layer has its own factors, over a prefill and several
/// KV-cache decode steps. Mutants (skip a site or one half of it, wrong layer, doubled delta) must each be caught; <see cref="MlaKvLoraMutantMarginTests"/> shows on the
/// CPU that each of them moves the logits far outside the bound used here. Needs <c>DOTLLM_GPU_TESTS=1</c> (the GPU-test guard).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMlaKvLoraTests(ITestOutputHelper output)
{
    // Vulkan-vs-CPU bound with F32 intermediates. The first runs measured 7e-5 worst (logit scale ~0.5); the fixture now has a random (not rank-2) base and logits of order 1-5, so
    // the bound is relative-heavy; the runner's measured errors set it (every mutant moves the logits by >= 7e-2, see MlaKvLoraMutantMarginTests).
    private const float AbsTol = 1e-3f;
    private const float RelTol = 5e-4f;

    // The BF16 stage-1 intermediate of the absorbed kv_b chains (the default, DOTLLM_LORA_TMP) is checked against a CPU emulation of that exact rounding
    // (MlaKvLoraBf16TmpPredictionTests): the Vulkan BF16 arm may sit at most PredictionSlack x the predicted shift from the F32 arm (and from the CPU / merged references).

    public static IEnumerable<object[]> Cases()
    {
        foreach (var shape in new[] { MlaKvLoraShape.Expanded, MlaKvLoraShape.Absorbed })
            foreach (int rank in new[] { 5, 40 })   // 40 > the fused kernel's rank 32: the un-fused chain / any-rank shader must carry it too
                foreach ((bool a, bool b) in new[] { (true, false), (false, true), (true, true) })
                    yield return [shape.Name, rank, a, b, "f32"];
        // BF16 intermediate (the production default) on every absorbed case that has a kv_b site.
        foreach (int rank in new[] { 5, 40 })
            foreach ((bool a, bool b) in new[] { (false, true), (true, true) })
                yield return ["absorbed", rank, a, b, "bf16"];
    }

    private static bool Close(float[] cpu, float[] vk, float extra, out float worst)
    {
        worst = 0; bool ok = true;
        for (int i = 0; i < cpu.Length; i++)
        {
            float d = MathF.Abs(cpu[i] - vk[i]);
            worst = MathF.Max(worst, d);
            ok &= d <= AbsTol + RelTol * MathF.Abs(cpu[i]) + extra;
        }
        return ok;
    }

    private static float[] Vk(string path, string spvDir, MlaKvLoraShape s, int[] prefill, int decodeSteps, DotLLM.Core.Lora.ILoraAdapter? adapter, out bool absorbed)
    {
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var device = VulkanDevice.Create();
        var (vk, kvFactory) = VulkanModelLoader.CreateFromGguf(device, gguf, config, spvDir);
        using var _ = (IDisposable)vk;
        absorbed = ((VulkanTransformerModel)vk).MlaAbsorbed;
        using IKvCache kv = kvFactory(16);
        var rows = new List<float>();
        var seq = new List<int>(prefill);
        using (ITensor l = vk.Forward(prefill, Enumerable.Range(0, prefill.Length).ToArray(), -1, kv, adapter)) rows.AddRange(MlaKvLoraFixture.Copy(l));
        for (int step = 0; step < decodeSteps; step++)
        {
            seq.Add((step * 3 + 2) % s.Vocab);
            using ITensor l = vk.Forward([seq[^1]], [seq.Count - 1], -1, kv, adapter);
            rows.AddRange(MlaKvLoraFixture.Copy(l));
        }
        return rows.ToArray();
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void VulkanAdapter_MatchesCpuAdapter_AndMergedF32(string shapeName, int rank, bool kvA, bool kvB, string tmp)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var s = MlaKvLoraCpuMergedTests.ShapeOf(shapeName);
        float alpha = rank * 2f;
        var sites = MlaKvLoraFixture.Sites(s, rank, kvA, kvB);
        int[] prefill = [1, 3, 5];
        const int steps = 3;
        string basePath = MlaKvLoraFixture.Write(s);
        string mergedPath = MlaKvLoraFixture.Write(s, (sites, rank, alpha));
        bool bf = tmp == "bf16";
        VulkanTransformerModel.MlaLoraHeadTmpBf16Override = bf;
        try
        {
            using var adapter = MlaKvLoraFixture.Adapter(sites, rank, alpha);
            long before = MlaAbsorbedKernelBase.TotalDispatches;
            float[] vk = Vk(basePath, spvDir, s, prefill, steps, adapter, out bool absorbed);
            float predicted = 0f, vkF32Shift = 0f;
            if (bf)
            {
                predicted = MlaKvLoraBf16TmpPredictionTests.Predict(rank, kvA, kvB, out _);
                VulkanTransformerModel.MlaLoraHeadTmpBf16Override = false;
                float[] vkF32 = Vk(basePath, spvDir, s, prefill, steps, adapter, out _);
                VulkanTransformerModel.MlaLoraHeadTmpBf16Override = true;
                vkF32Shift = MlaKvLoraFixture.MaxAbsDiff(vkF32, vk);
            }
            Assert.Equal(s.Q8KvB, absorbed);   // the absorbed fixture really takes the absorbed path, the expanded one the legacy one
            if (absorbed) Assert.True(MlaAbsorbedKernelBase.TotalDispatches > before, "the absorbed MLA kernels did not run");
            float[] cpuAdapter = MlaKvLoraFixture.CpuStream(basePath, s, prefill, steps, adapter);
            float[] cpuBase = MlaKvLoraFixture.CpuStream(basePath, s, prefill, steps, null);
            float[] cpuMerged = MlaKvLoraFixture.CpuStream(mergedPath, s, prefill, steps, null);

            float control = MlaKvLoraFixture.MaxAbsDiff(cpuBase, cpuAdapter);
            float extra = MlaKvLoraBf16TmpPredictionTests.PredictionSlack * predicted;
            bool okCpu = Close(cpuAdapter, vk, extra, out float errCpu);
            bool okMerged = Close(cpuMerged, vk, extra, out float errMerged);
            output.WriteLine($"{shapeName} rank={rank} kvA={kvA} kvB={kvB} tmp={tmp} absorbed={absorbed}: control={control:E3} vulkan-vs-cpu-adapter={errCpu:E3} vulkan-vs-cpu-merged={errMerged:E3} predicted-bf16-shift={predicted:E3} vulkan-bf16-vs-f32-shift={vkF32Shift:E3}");
            if (bf) Assert.True(vkF32Shift <= MlaKvLoraBf16TmpPredictionTests.PredictionSlack * predicted + AbsTol, $"the BF16-intermediate arm moved by {vkF32Shift:E3} vs the F32 arm; the CPU emulation of the rounding predicts {predicted:E3}");
            Assert.True(control > MlaKvLoraFixture.ControlFloor, $"adapter did not move the CPU outputs ({control:E3})");
            Assert.True(okCpu, $"Vulkan differs from the CPU adapter run by {errCpu:E3} (control {control:E3})");
            Assert.True(okMerged, $"Vulkan differs from the adapter merged into F32 weights by {errMerged:E3} (control {control:E3})");
        }
        finally { VulkanTransformerModel.MlaLoraHeadTmpBf16Override = null; File.Delete(basePath); File.Delete(mergedPath); }
    }

    /// <summary>Mutants of the hooks: each must push the Vulkan logits well outside the bound the real hooks meet (F32 intermediates, the tightest bound).</summary>
    [SkippableTheory]
    [InlineData("expanded", "SkipKvA", true, false)]
    [InlineData("expanded", "SkipKvARope", true, false)]
    [InlineData("expanded", "WrongLayer", true, false)]
    [InlineData("expanded", "ScaleX2", true, false)]
    [InlineData("absorbed", "SkipKvA", true, false)]
    [InlineData("absorbed", "WrongLayer", true, false)]
    [InlineData("absorbed", "ScaleX2", true, false)]
    [InlineData("absorbed", "SkipKvBQ", false, true)]
    [InlineData("absorbed", "SkipKvBV", false, true)]
    [InlineData("absorbed", "WrongLayer", false, true)]
    [InlineData("absorbed", "ScaleX2", false, true)]
    public void Mutant_IsCaught(string shapeName, string mutantName, bool kvA, bool kvB)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var s = MlaKvLoraCpuMergedTests.ShapeOf(shapeName);
        const int rank = 5; const float alpha = 10f;
        var sites = MlaKvLoraFixture.Sites(s, rank, kvA, kvB);
        int[] prefill = [1, 3, 5];
        string basePath = MlaKvLoraFixture.Write(s);
        VulkanTransformerModel.MlaLoraHeadTmpBf16Override = false;
        try
        {
            using var adapter = MlaKvLoraFixture.Adapter(sites, rank, alpha);
            float[] cpuAdapter = MlaKvLoraFixture.CpuStream(basePath, s, prefill, 2, adapter);
            float[] good = Vk(basePath, spvDir, s, prefill, 2, adapter, out _);
            Assert.True(Close(cpuAdapter, good, 0f, out float goodErr), $"unmutated Vulkan already off by {goodErr:E3}");
            float[] bad;
            var mutant = Enum.Parse<VulkanTransformerModel.MlaLoraMutantKind>(mutantName);
            VulkanTransformerModel.MlaLoraMutant = mutant;
            try { bad = Vk(basePath, spvDir, s, prefill, 2, adapter, out _); }
            finally { VulkanTransformerModel.MlaLoraMutant = VulkanTransformerModel.MlaLoraMutantKind.None; }
            bool caught = !Close(cpuAdapter, bad, 0f, out float badErr);
            output.WriteLine($"{shapeName} {mutant} kvA={kvA} kvB={kvB}: good err={goodErr:E3}, mutant err={badErr:E3}, caught={caught}");
            Assert.True(caught, $"mutant {mutant} was NOT caught (err {badErr:E3} within the bound)");
            Assert.True(badErr > 10 * goodErr, $"mutant {mutant} err {badErr:E3} is not separated from the real error {goodErr:E3}");
        }
        finally { VulkanTransformerModel.MlaLoraHeadTmpBf16Override = null; File.Delete(basePath); }
    }
}
