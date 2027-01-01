using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Model-level tests of the nemochonk Vulkan forward on a tiny MIXED-QUANT file (#2525, <c>generate_nemochonk_tiny_kq.py</c>): the tensor types of the unsloth UD
/// files on every role (dense projections Q6_K / Q5_K / Q4_K / IQ4_XS / BF16 / Q8_0, a Q5_K embedding, a Q6_K output head, routed-expert banks IQ3_S / IQ3_XXS /
/// Q3_K / Q2_K / IQ2_S / IQ2_XS / IQ2_XXS / IQ1_S / MXFP4). The reference is the CPU host on the F32-DECODED CONTROL of the same file (every quantized matrix
/// replaced by its decoded F32 values, written by gguf-py's decoder): the CPU host is exact there, so the Vulkan in-place kernels, their dispatch, the codebook
/// bindings and the role checks are compared with no activation-quantization noise in the reference.
/// Skipped unless <c>~/.dotllm/test-cache/nemochonk-tiny-kq/</c> holds the pair (or <c>DOTLLM_NEMOCHONK_TINY_KQ_DIR</c> names its directory).
/// </summary>
public sealed class NemoChonkVulkanQuantModelTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanQuantModelTests(ITestOutputHelper output) => _output = output;

    internal static string Dir => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_KQ_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-kq");
    internal static string MixedPath => Path.Combine(Dir, "nemochonk-tiny-kq.gguf");
    internal static string TwinPath => Path.Combine(Dir, "nemochonk-tiny-kq-f32.gguf");

    internal static int[] Ids(int n, int vocab)
    {
        var rng = new Random(2525);
        var ids = new int[n];
        ids[0] = 1;
        for (int i = 1; i < n; i++) ids[i] = rng.Next(vocab);
        return ids;
    }

    internal static float[] Prefill(IModel m, int[] ids, int sub)
    {
        int V = m.Config.VocabSize;
        var all = new float[ids.Length * V];
        m.ResetSequenceState();
        for (int at = 0; at < ids.Length; at += sub)
        {
            int len = Math.Min(sub, ids.Length - at);
            using var t = m.Forward(ids.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
            NemoChonkVulkanTests.Rows(t, len, V).CopyTo(all, at * V);
        }
        return all;
    }

    private sealed class Fixture : IDisposable
    {
        public required GgufFile Mixed, Twin;
        public required VulkanDevice Device;
        public required VulkanNemoChonkTransformerModel Vk;
        public required NemoChonkTransformerModel CpuTwin;
        public required int[] Ids;
        public int Vocab => CpuTwin.Config.VocabSize;
        public void Dispose() { Vk.Dispose(); CpuTwin.Dispose(); Device.Dispose(); Mixed.Dispose(); Twin.Dispose(); }
    }

    private static Fixture Open(NemoChonkVkActivation act, int n = 64)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        Skip.IfNot(File.Exists(MixedPath) && File.Exists(TwinPath), $"tiny mixed-quant nemochonk pair not generated ({Dir}); see generate_nemochonk_tiny_kq.py");
        var mixed = GgufFile.Open(MixedPath); var twin = GgufFile.Open(TwinPath);
        var cfg = GgufModelConfigExtractor.Extract(mixed.Metadata);
        var dev = VulkanDevice.Create();
        // AllowF32Weights stays false: the mixed file is loaded exactly as a real UD file would be.
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, mixed, cfg, NemoChonkVulkanTests.SpvDir(), new NemoChonkVulkanOptions(act));
        var cpu = NemoChonkTransformerModel.LoadFromGguf(twin, GgufModelConfigExtractor.Extract(twin.Metadata), ThreadingConfig.Auto);
        return new Fixture { Mixed = mixed, Twin = twin, Device = dev, Vk = vk, CpuTwin = cpu, Ids = Ids(n, cfg.VocabSize) };
    }

    /// <summary>
    /// Gates from measurement (PR for #2525): the F32-activation arm differs from the CPU host on the decoded twin by reduction order only; the F16 default arm
    /// adds F16 activation storage on this deliberately large-activation model (the same order as the MXFP4 parity file's F16 gate).
    /// Measured: F32 max 4.4e-10 / mean 7.3e-11 (prefill), 2.0e-10 / 4.2e-11 (decode); F16 max 4.8e-4 / mean 1.2e-5 (prefill), 8.5e-6 / 2.2e-6 (decode).
    /// </summary>
    private static (double MaxKl, double MeanKl) Gate(NemoChonkVkActivation act) => act == NemoChonkVkActivation.F32 ? (1e-7, 1e-8) : (2e-2, 1e-3);

    /// <summary>The file really carries every type under test, each on the role the forward dispatches by, and it is held as stored (no widened copy).</summary>
    [SkippableFact]
    public void MixedFile_LoadsEveryTypeInPlace()
    {
        using var f = Open(NemoChonkVkActivation.F32, 8);
        var counts = f.Vk.WeightTypeCounts;
        _output.WriteLine("types read: " + string.Join(", ", counts.OrderBy(kv => kv.Key.ToString()).Select(kv => $"{kv.Key} {kv.Value}")));
        foreach (var qt in VulkanNemoChonkTransformerModel.DenseTypes.Concat(VulkanNemoChonkTransformerModel.ExpertTypes).Distinct())
            Assert.True(counts.ContainsKey(qt), $"the mixed file has no {qt} tensor");
        long fileBytes = new FileInfo(MixedPath).Length, twinBytes = new FileInfo(TwinPath).Length;
        _output.WriteLine($"weight bytes on the device {f.Vk.WeightBytes}; mixed file {fileBytes} bytes; F32-decoded twin {twinBytes} bytes");
        // In place: the device weights are the file's tensor bytes (the file adds headers and alignment padding); a widened copy would approach the twin's size.
        Assert.InRange(f.Vk.WeightBytes, (long)(0.9 * fileBytes), fileBytes);
        Assert.True(twinBytes > 5 * fileBytes, "the decoded twin must be far larger than the mixed file for the byte check to mean anything");
    }

    [SkippableTheory]
    [InlineData(NemoChonkVkActivation.F32)]
    [InlineData(NemoChonkVkActivation.F16)]
    public void MixedFile_Prefill_MatchesCpuHostOnDecodedTwin(NemoChonkVkActivation act)
    {
        using var f = Open(act);
        var cpu = Prefill(f.CpuTwin, f.Ids, f.Ids.Length);
        var vk = Prefill(f.Vk, f.Ids, f.Ids.Length);
        var s = NemoChonkVulkanTests.Compare(cpu, vk, f.Ids.Length, f.Vocab);
        _output.WriteLine($"{act} prefill 64: max KL {s.MaxKl:E3}, mean KL {s.MeanKl:E3}, max |dlogit| {s.MaxAbs:E3}, top-1 flips {s.Top1Flips}/{f.Ids.Length}; dense GEMM calls {f.Vk.DenseGemmCallsLastForward}");
        var g = Gate(act);
        Assert.True(s.MaxKl < g.MaxKl && s.MeanKl < g.MeanKl, $"{act}: max KL {s.MaxKl:E3} (gate {g.MaxKl}), mean {s.MeanKl:E3} (gate {g.MeanKl})");
        if (act != NemoChonkVkActivation.F16) { Assert.Equal(0, f.Vk.DenseGemmCallsLastForward); return; }
        // The shipped arm at 64 tokens: every dense format with a coopmat kernel took the GEMM (in place), IQ4_XS kept the GEMV.
        var by = f.Vk.DenseGemmCallsByTypeLastForward;
        _output.WriteLine("dense GEMM calls by weight type: " + string.Join(", ", by.OrderBy(kv => kv.Key.ToString()).Select(kv => $"{kv.Key} {kv.Value}")));
        if (f.Device.HasCooperativeMatrix && f.Device.SubgroupSize == 64)
            foreach (var qt in new[] { QuantizationType.Q8_0, QuantizationType.Q6_K, QuantizationType.Q5_K, QuantizationType.Q4_K, QuantizationType.BF16 })
                Assert.True(by.GetValueOrDefault(qt) > 0, $"no {qt} projection took the dense GEMM");
        Assert.False(by.ContainsKey(QuantizationType.IQ4_XS));
    }

    /// <summary>
    /// The dense GEMM path of the mixed file against its own GEMV path (same model, F16 arm), and the proof it can fail: with the GEMM's last token row
    /// dropped (<see cref="NemoChonkVkMutant.DenseGemmDropLastRow"/>) the comparison with the decoded twin misses the gate.
    /// </summary>
    [SkippableFact]
    public void MixedFile_DenseGemm_MatchesGemv_AndMutantFails()
    {
        using var f = Open(NemoChonkVkActivation.F16);
        Skip.IfNot(f.Device.HasCooperativeMatrix && f.Device.SubgroupSize == 64, "no wave64 cooperative-matrix device");
        var cpu = Prefill(f.CpuTwin, f.Ids, f.Ids.Length);
        var gemm = Prefill(f.Vk, f.Ids, f.Ids.Length);
        int calls = f.Vk.DenseGemmCallsLastForward;
        f.Vk.DenseGemmMinTokensOverride = 0;
        var gemv = Prefill(f.Vk, f.Ids, f.Ids.Length);
        Assert.Equal(0, f.Vk.DenseGemmCallsLastForward);
        f.Vk.DenseGemmMinTokensOverride = null;
        f.Vk.Mutant = NemoChonkVkMutant.DenseGemmDropLastRow;
        var mut = Prefill(f.Vk, f.Ids, f.Ids.Length);
        f.Vk.Mutant = NemoChonkVkMutant.None;
        var a = NemoChonkVulkanTests.Compare(gemv, gemm, f.Ids.Length, f.Vocab);
        var b = NemoChonkVulkanTests.Compare(cpu, gemv, f.Ids.Length, f.Vocab);
        var m = NemoChonkVulkanTests.Compare(cpu, mut, f.Ids.Length, f.Vocab);
        _output.WriteLine($"GEMM ({calls} projections) vs GEMV: max KL {a.MaxKl:E3}, mean {a.MeanKl:E3}; GEMV vs decoded twin: max {b.MaxKl:E3}, mean {b.MeanKl:E3}; drop-last-row mutant vs twin: max {m.MaxKl:E3}");
        var g2 = Gate(NemoChonkVkActivation.F16);
        Assert.True(a.MaxKl < g2.MaxKl && a.MeanKl < g2.MeanKl, $"GEMM vs GEMV: max KL {a.MaxKl:E3}, mean {a.MeanKl:E3}");
        Assert.True(b.MaxKl < g2.MaxKl && b.MeanKl < g2.MeanKl, $"GEMV vs twin: max KL {b.MaxKl:E3}, mean {b.MeanKl:E3}");
        Assert.True(m.MaxKl > 10 * g2.MaxKl, $"DenseGemmDropLastRow survived: max KL {m.MaxKl:E3}");
    }

    /// <summary>One token per forward: the decode kernels (one column, the split router, the sparse indexer from position 8) on every type.</summary>
    [SkippableTheory]
    [InlineData(NemoChonkVkActivation.F32)]
    [InlineData(NemoChonkVkActivation.F16)]
    public void MixedFile_Decode_MatchesCpuHostOnDecodedTwin(NemoChonkVkActivation act)
    {
        using var f = Open(act, 32);
        var cpu = Prefill(f.CpuTwin, f.Ids, f.Ids.Length);
        var vk = Prefill(f.Vk, f.Ids, 1);
        var s = NemoChonkVulkanTests.Compare(cpu, vk, f.Ids.Length, f.Vocab);
        _output.WriteLine($"{act} decode 32 x 1: max KL {s.MaxKl:E3}, mean KL {s.MeanKl:E3}, max |dlogit| {s.MaxAbs:E3}, top-1 flips {s.Top1Flips}/{f.Ids.Length}");
        var g = Gate(act);
        Assert.True(s.MaxKl < g.MaxKl && s.MeanKl < g.MeanKl, $"{act}: decode max KL {s.MaxKl:E3} (gate {g.MaxKl}), mean {s.MeanKl:E3} (gate {g.MeanKl})");
    }

    /// <summary>
    /// Prove the model-level test can fail (CLAUDE.md): with the K-quant / IQ kernels' mutants on (last 8-element chunk dropped; quads swapped), the same
    /// comparison must miss its gate by orders of magnitude, at prefill and at decode.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void MixedFile_KernelMutantsFailTheGate(bool swapQuads)
    {
        var mutant = swapQuads ? NemoChonkVkMutant.KqSwapQuads : NemoChonkVkMutant.KqDropLastChunk;
        using var f = Open(NemoChonkVkActivation.F32, 32);
        var cpu = Prefill(f.CpuTwin, f.Ids, f.Ids.Length);
        f.Vk.Mutant = mutant;
        var pre = NemoChonkVulkanTests.Compare(cpu, Prefill(f.Vk, f.Ids, f.Ids.Length), f.Ids.Length, f.Vocab);
        var dec = NemoChonkVulkanTests.Compare(cpu, Prefill(f.Vk, f.Ids, 1), f.Ids.Length, f.Vocab);
        _output.WriteLine($"{mutant}: prefill max KL {pre.MaxKl:E3} / mean {pre.MeanKl:E3}; decode max KL {dec.MaxKl:E3} / mean {dec.MeanKl:E3}");
        var g = Gate(NemoChonkVkActivation.F32);
        Assert.True(pre.MeanKl > 1000 * g.MeanKl && dec.MeanKl > 1000 * g.MeanKl, $"{mutant} survived: mean KL {pre.MeanKl:E3} / {dec.MeanKl:E3}");
    }
}

/// <summary>
/// The CPU host on the same mixed-quant file (#2525): its in-place Q2_K / Q3_K / IQ4_XS / IQ-codebook / K-quant arms run a whole model, compared with the CPU host on
/// the F32-decoded twin. The gap is the packed kernels' Q8_K activation rounding (as llama.cpp's CPU), so the gate is a measured KL, not an exact one. No GPU.
/// </summary>
public sealed class NemoChonkQuantMixedCpuTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkQuantMixedCpuTests(ITestOutputHelper output) => _output = output;

    [SkippableFact]
    public void MixedFile_CpuHostInPlace_TracksDecodedTwin()
    {
        Skip.IfNot(File.Exists(NemoChonkVulkanQuantModelTests.MixedPath) && File.Exists(NemoChonkVulkanQuantModelTests.TwinPath), "tiny mixed-quant nemochonk pair not generated; see generate_nemochonk_tiny_kq.py");
        using var mixed = GgufFile.Open(NemoChonkVulkanQuantModelTests.MixedPath); using var twin = GgufFile.Open(NemoChonkVulkanQuantModelTests.TwinPath);
        var cfg = GgufModelConfigExtractor.Extract(mixed.Metadata);
        Assert.Null(NemoChonkTransformerModel.FallbackNotice(mixed.TensorsByName.Select(kv => (kv.Key, kv.Value.QuantizationType))));   // every type has an in-place CPU arm
        using var a = NemoChonkTransformerModel.LoadFromGguf(mixed, cfg, ThreadingConfig.Auto);
        using var b = NemoChonkTransformerModel.LoadFromGguf(twin, GgufModelConfigExtractor.Extract(twin.Metadata), ThreadingConfig.Auto);
        int[] ids = NemoChonkVulkanQuantModelTests.Ids(48, cfg.VocabSize);
        var s = NemoChonkVulkanTests.Compare(NemoChonkVulkanQuantModelTests.Prefill(b, ids, ids.Length), NemoChonkVulkanQuantModelTests.Prefill(a, ids, ids.Length), ids.Length, cfg.VocabSize);
        _output.WriteLine($"CPU in-place vs decoded twin: max KL {s.MaxKl:E3}, mean KL {s.MeanKl:E3}, top-1 flips {s.Top1Flips}/{ids.Length}");
        // Measured 2.7e-4 mean / 2.6e-3 max (48 tokens); a wrong decode or a tensor on the wrong arm is orders of magnitude above this.
        Assert.True(s.MeanKl < 5e-3, $"CPU host on the mixed file departs from the decoded twin: mean KL {s.MeanKl:E3}");
    }
}
