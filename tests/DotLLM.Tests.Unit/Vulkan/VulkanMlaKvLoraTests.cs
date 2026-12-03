using DotLLM.Core.Attention;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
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
/// KV-cache decode steps. Mutants (skip a site, wrong layer, doubled delta) must each be caught.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMlaKvLoraTests(ITestOutputHelper output)
{
    // Bound from the measured Vulkan-vs-CPU error: worst 7.1e-5 over every case (rank 40 absorbed); the weakest mutants (doubled kv_a delta, wrong-layer kv_a) miss by 6.9e-4 / 1.8e-3.
    private const float AbsTol = 3e-4f;
    private const float RelTol = 1e-4f;

    public static IEnumerable<object[]> Cases()
    {
        foreach (var shape in new[] { MlaKvLoraShape.Expanded, MlaKvLoraShape.Absorbed })
            foreach (int rank in new[] { 5, 40 })   // 40 > the fused kernel's rank 32: the un-fused chain / any-rank shader must carry it too
                foreach ((bool a, bool b) in new[] { (true, false), (false, true), (true, true) })
                    yield return [shape.Name, rank, a, b];
    }

    private static bool Close(float[] cpu, float[] vk, out float worst)
    {
        worst = 0; bool ok = true;
        for (int i = 0; i < cpu.Length; i++)
        {
            float d = MathF.Abs(cpu[i] - vk[i]);
            worst = MathF.Max(worst, d);
            ok &= d <= AbsTol + RelTol * MathF.Abs(cpu[i]);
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
            int next = (step * 3 + 2) % s.Vocab;
            seq.Add(next);
            using ITensor l = vk.Forward([next], [seq.Count - 1], -1, kv, adapter);
            rows.AddRange(MlaKvLoraFixture.Copy(l));
        }
        return rows.ToArray();
    }

    /// <summary>The CPU oracle for the same token stream: a full recompute of the prefix (no cache) at the prefill and after every decode token, last row each time.</summary>
    private static float[] Cpu(string path, MlaKvLoraShape s, int[] prefill, int decodeSteps, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = TransformerModel.LoadFromGguf(gguf, config);
        var seq = new List<int>(prefill);
        var rows = new List<float>();
        for (int step = 0; step <= decodeSteps; step++)
        {
            if (step > 0) seq.Add(((step - 1) * 3 + 2) % s.Vocab);
            int[] t = seq.ToArray();
            using ITensor l = model.Forward(t, Enumerable.Range(0, t.Length).ToArray(), deviceId: -1, kvCache: null, adapter);
            float[] all = MlaKvLoraFixture.Copy(l);
            rows.AddRange(all[((t.Length - 1) * s.Vocab)..]);
        }
        return rows.ToArray();
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void VulkanAdapter_MatchesCpuAdapter_AndMergedF32(string shapeName, int rank, bool kvA, bool kvB)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var s = MlaKvLoraCpuMergedTests.ShapeOf(shapeName);
        float alpha = rank * 2f;
        var sites = MlaKvLoraFixture.Sites(s, rank, kvA, kvB);
        int[] prefill = [1, 3, 5];
        const int steps = 3;
        string basePath = MlaKvLoraFixture.Write(s);
        string mergedPath = MlaKvLoraFixture.Write(s, (sites, rank, alpha));
        try
        {
            using var adapter = MlaKvLoraFixture.Adapter(sites, rank, alpha);
            long before = MlaAbsorbedKernelBase.TotalDispatches;
            float[] vk = Vk(basePath, spvDir, s, prefill, steps, adapter, out bool absorbed);
            Assert.Equal(s.Q8KvB, absorbed);   // the absorbed fixture really takes the absorbed path, the expanded one the legacy one
            if (absorbed) Assert.True(MlaAbsorbedKernelBase.TotalDispatches > before, "the absorbed MLA kernels did not run");
            float[] cpuAdapter = Cpu(basePath, s, prefill, steps, adapter);
            float[] cpuBase = Cpu(basePath, s, prefill, steps, null);
            float[] cpuMerged = Cpu(mergedPath, s, prefill, steps, null);

            float control = MlaKvLoraFixture.MaxAbsDiff(cpuBase, cpuAdapter);
            bool okCpu = Close(cpuAdapter, vk, out float errCpu);
            bool okMerged = Close(cpuMerged, vk, out float errMerged);
            output.WriteLine($"{shapeName} rank={rank} kvA={kvA} kvB={kvB} absorbed={absorbed}: control={control:E3} vulkan-vs-cpu-adapter={errCpu:E3} vulkan-vs-cpu-merged={errMerged:E3}");
            Assert.True(control > MlaKvLoraFixture.ControlFloor, $"adapter did not move the CPU logits ({control:E3})");
            Assert.True(okCpu, $"Vulkan differs from the CPU adapter run by {errCpu:E3} (control {control:E3})");
            Assert.True(okMerged, $"Vulkan differs from the adapter merged into F32 weights by {errMerged:E3} (control {control:E3})");
        }
        finally { File.Delete(basePath); File.Delete(mergedPath); }
    }

    /// <summary>Mutants of the hooks: each must push the Vulkan logits well outside the bound the real hooks meet.</summary>
    [SkippableTheory]
    [InlineData("expanded", "SkipKvA", true, false)]
    [InlineData("expanded", "WrongLayer", true, false)]
    [InlineData("expanded", "ScaleX2", true, false)]
    [InlineData("absorbed", "SkipKvA", true, false)]
    [InlineData("absorbed", "WrongLayer", true, false)]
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
        try
        {
            using var adapter = MlaKvLoraFixture.Adapter(sites, rank, alpha);
            float[] cpuAdapter = Cpu(basePath, s, prefill, 2, adapter);
            float[] good = Vk(basePath, spvDir, s, prefill, 2, adapter, out _);
            Assert.True(Close(cpuAdapter, good, out float goodErr), $"unmutated Vulkan already off by {goodErr:E3}");
            float[] bad;
            var mutant = Enum.Parse<VulkanTransformerModel.MlaLoraMutantKind>(mutantName);
            VulkanTransformerModel.MlaLoraMutant = mutant;
            try { bad = Vk(basePath, spvDir, s, prefill, 2, adapter, out _); }
            finally { VulkanTransformerModel.MlaLoraMutant = VulkanTransformerModel.MlaLoraMutantKind.None; }
            bool caught = !Close(cpuAdapter, bad, out float badErr);
            output.WriteLine($"{shapeName} {mutant} kvA={kvA} kvB={kvB}: good err={goodErr:E3}, mutant err={badErr:E3}, caught={caught}");
            Assert.True(caught, $"mutant {mutant} was NOT caught (err {badErr:E3} within the bound)");
            Assert.True(badErr > 10 * goodErr, $"mutant {mutant} err {badErr:E3} is not separated from the real error {goodErr:E3}");
        }
        finally { File.Delete(basePath); }
    }
}
