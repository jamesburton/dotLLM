using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2425: the Muse Glimmer performance paths on the dense Vulkan host, on a synthetic file whose shapes reach them (hidden 256, FFN 6144,
/// every projection Q4_K; see <see cref="MuseGlimmerGgufTests.WriteQ4KLargeFfnGguf"/>). Each test compares the fast path against the path
/// it replaces in the same process, asserts that the fast path actually ran (a dispatch counter), and asserts the expected relation:
/// bit-identical where the arithmetic is unchanged, a bounded relative difference where an F16 rounding is introduced.
/// </summary>
[Trait("Category", "GPU")]
public sealed class MuseGlimmerVulkanPerfPathTests : IDisposable
{
    private const int Layers = 4;
    private readonly ITestOutputHelper _output;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-museglimmer-perf-" + Guid.NewGuid().ToString("N"));

    public MuseGlimmerVulkanPerfPathTests(ITestOutputHelper output) { _output = output; Directory.CreateDirectory(_scratch); }
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { } }

    private static unsafe float[] Last(ITensor t)
    {
        int rows = t.Shape[0], v = t.Shape[1];
        var r = new float[v];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)(rows - 1) * v, v).CopyTo(r);
        return r;
    }

    private static string SpvDir()
    {
        string dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
        if (!Directory.Exists(dir) || Directory.GetFiles(dir, "*.spv").Length == 0)
            dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
        return dir;
    }

    private (VulkanTransformerModel Model, GgufFile Gguf) Load()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        string path = Path.Combine(_scratch, $"muse-q4k-{Guid.NewGuid():N}.gguf");
        MuseGlimmerGgufTests.WriteQ4KLargeFfnGguf(path);
        var gguf = GgufFile.Open(path);
        ModelConfig config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        Assert.Equal(Layers, config.NumLayers);
        return (VulkanTransformerModel.LoadFromGguf(gguf, config, SpvDir()), gguf);
    }

    private static int[] Tokens(int n, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => rng.Next(3, 96)).ToArray();
    }

    /// <summary>
    /// Lever 2: at 384 prefill rows the Q4_K ffn-down (k = 6144) runs on the F16-activation GEMM fed by the F16-output SwiGLU, and the
    /// attention (q/k/v/gate) and FFN gate/up groups read an F16-output RMSNorm (their k is the fixture's hidden 256, so the test lowers
    /// the model's minimum-K hook to reach them; the down projection is at the production threshold). Against the F32
    /// path of the same model the logits must move (the activation is rounded to F16 once, so they cannot be bit-identical: a bit-identical
    /// result means the path did not run) and must stay within 1e-5 of the logit range (Strix: 8e-7). A wrong half order, a wrong element count or a wrong
    /// input buffer moves them by O(1).
    /// </summary>
    [SkippableFact]
    public void F16ActivationDown_Runs_AndStaysWithinF16RoundingOfTheF32Path()
    {
        var (model, gguf) = Load();
        using (gguf) using (model)
        {
            Skip.IfNot(model.HasF16ActivationDownKernels, "F16-activation GEMM / F16-out SwiGLU not available on this device.");
            model.F16ActivationMinK = 256;
            int[] toks = Tokens(384, 7);
            int[] pos = Enumerable.Range(0, toks.Length).ToArray();

            model.F16ActivationDownEnabled = false;
            long c0 = model.F16ActivationDownCount, g0 = model.F16ActivationGroupCount;
            float[] f32;
            using (ITensor l = model.Forward(toks, pos, -1, kvCache: null)) f32 = Last(l);
            Assert.Equal(c0, model.F16ActivationDownCount);
            Assert.Equal(g0, model.F16ActivationGroupCount);

            model.F16ActivationDownEnabled = true;
            float[] f16;
            using (ITensor l = model.Forward(toks, pos, -1, kvCache: null)) f16 = Last(l);
            Assert.Equal(c0 + Layers, model.F16ActivationDownCount);
            Assert.Equal(g0 + 2 * Layers, model.F16ActivationGroupCount);   // attn q/k/v/gate and ffn gate/up, every layer

            // Below the row threshold the path must not fire.
            using (model.Forward(toks[..64], pos[..64], -1, kvCache: null)) { }
            Assert.Equal(c0 + Layers, model.F16ActivationDownCount);

            double range = f32.Max() - f32.Min(), maxAbs = 0;
            for (int i = 0; i < f32.Length; i++) maxAbs = Math.Max(maxAbs, Math.Abs(f32[i] - f16[i]));
            _output.WriteLine($"logit range {range:F4}, max |F16 - F32| {maxAbs:E3} ({maxAbs / range:E3} of range)");
            Assert.True(range > 0.5, $"logit range {range} too small for the comparison to mean anything");
            Assert.True(maxAbs > 0, "F16 and F32 paths are bit-identical: the F16-activation path did not change the arithmetic (did it run?)");
            Assert.True(maxAbs < 1e-5 * range, $"F16-activation down differs from the F32 path by {maxAbs:E3} ({maxAbs / range:P2} of the logit range)");
        }
    }

    /// <summary>
    /// Lever 3 (opt-in): at 384 prefill rows every Q4_K projection runs on the int8-coopmat GEMM over Q8_1 activations (8 per layer:
    /// q/k/v/gate, o, gate/up, down). Against the F16-staged path the logits must move (int8 rounding; bit-identical means it did not run)
    /// and stay within 1e-3 of the logit range (Strix: 1.1e-4).
    /// </summary>
    [SkippableFact]
    public void Int8CoopmatPrefill_Runs_AndStaysWithinQ8_1RoundingOfTheF16Path()
    {
        string? old = Environment.GetEnvironmentVariable(VulkanTransformerModel.Q4KPrefillQ8_1EnvVar);
        Environment.SetEnvironmentVariable(VulkanTransformerModel.Q4KPrefillQ8_1EnvVar, "1");
        VulkanTransformerModel model; GgufFile gguf;
        try { (model, gguf) = Load(); } finally { Environment.SetEnvironmentVariable(VulkanTransformerModel.Q4KPrefillQ8_1EnvVar, old); }
        using (gguf) using (model)
        {
            Skip.IfNot(model.Q4KPrefillQ8_1, "int8-coopmat Q4_K GEMM unavailable on this device.");
            int[] toks = Tokens(384, 7);
            int[] pos = Enumerable.Range(0, toks.Length).ToArray();
            float[] Run(bool int8)
            {
                model.Q4KPrefillQ8_1 = int8;
                using ITensor l = model.Forward(toks, pos, -1, kvCache: null);
                return Last(l);
            }
            float[] f16 = Run(false);
            Assert.Equal(0, model.Q4KCm1DispatchCount);
            float[] i8 = Run(true);
            Assert.Equal(8L * Layers, model.Q4KCm1DispatchCount);
            double range = f16.Max() - f16.Min(), maxAbs = 0;
            for (int i = 0; i < f16.Length; i++) maxAbs = Math.Max(maxAbs, Math.Abs(f16[i] - i8[i]));
            _output.WriteLine($"logit range {range:F4}, max |int8 - F16| {maxAbs:E3} ({maxAbs / range:E3} of range)");
            Assert.True(range > 0.5, $"logit range {range} too small");
            Assert.True(maxAbs > 0, "bit-identical: the int8 path did not run");
            Assert.True(maxAbs < 1e-3 * range, $"int8 prefill differs from the F16 path by {maxAbs:E3} ({maxAbs / range:P2} of the logit range)");
        }
    }

    /// <summary>
    /// Runtime LoRA on the int8 prefill: with an adapter on every site, the int8 path must fire (the F16 paths refuse LoRA, this one does not)
    /// and match the same adapter on the F32-activation path; a dropped site would move the logits by far more than the int8 rounding.
    /// </summary>
    [SkippableTheory]
    [InlineData("q_proj")]
    [InlineData("attn_gate")]
    [InlineData("o_proj")]
    [InlineData("up_proj")]
    [InlineData("down_proj")]
    public void Int8CoopmatPrefill_AppliesLora(string site)
    {
        string? old = Environment.GetEnvironmentVariable(VulkanTransformerModel.Q4KPrefillQ8_1EnvVar);
        Environment.SetEnvironmentVariable(VulkanTransformerModel.Q4KPrefillQ8_1EnvVar, "1");
        VulkanTransformerModel model; GgufFile gguf;
        try { (model, gguf) = Load(); } finally { Environment.SetEnvironmentVariable(VulkanTransformerModel.Q4KPrefillQ8_1EnvVar, old); }
        using (gguf) using (model)
        {
            Skip.IfNot(model.Q4KPrefillQ8_1, "int8-coopmat Q4_K GEMM unavailable on this device.");
            var cfg = new MuseGlimmerGgufTests.Cfg { Hidden = 256, Heads = 2, KvHeads = 1, HeadDim = 128, Ffn = 6144 };
            using var ad = MuseGlimmerLoraKit.BuildAdapter(MuseGlimmerLoraKit.MakeFactors(cfg, [site], Enumerable.Range(0, Layers), seed: 11, amplitude: 3f), cfg);
            int[] toks = Tokens(384, 7);
            int[] pos = Enumerable.Range(0, toks.Length).ToArray();
            float[] Run(bool int8, bool lora)
            {
                model.Q4KPrefillQ8_1 = int8;
                using ITensor l = model.Forward(toks, pos, -1, null, lora ? ad : null);
                return Last(l);
            }
            double Dist(float[] a, float[] b) => a.Zip(b, (x, y) => (double)Math.Abs(x - y)).Max();
            float[] reference = Run(false, true);
            Assert.Equal(0, model.Q4KCm1DispatchCount);
            float[] int8Lora = Run(true, true);
            Assert.Equal(8L * Layers, model.Q4KCm1DispatchCount);
            double match = Dist(int8Lora, reference), drop = Dist(Run(true, false), reference);
            _output.WriteLine($"{site}: |int8 - F32 path| = {match:E3}, adapter dropped = {drop:E3}");
            Assert.True(drop > 1e-2, $"{site}: the fixture cannot see the adapter ({drop:E3})");
            Assert.True(match < 0.1 * drop, $"{site}: int8 path with LoRA differs by {match:E3}; dropping the adapter moves {drop:E3}");
        }
    }

    /// <summary>
    /// Decode lever D1: the attention-gate GEMV joins the shared Q/K/V group, reading the same Q8_1 row as Q/K/V. Same quantised bits, same
    /// kernel: decode logits must be bit-identical to the standalone gate, and the counter proves the grouped gate ran.
    /// </summary>
    [SkippableFact]
    public void GateInQkvGroup_DecodeIsBitIdentical()
    {
        var (model, gguf) = Load();
        using (gguf) using (model)
        {
            int[] toks = Tokens(14, 3);
            float[][] Run(bool grouped)
            {
                model.GateInQkvGroupEnabled = grouped;
                using var cache = model.CreateKvCache(toks.Length + 1, false, VulkanKvStorage.F16);
                using (model.Forward(toks[..8], Enumerable.Range(0, 8).ToArray(), -1, cache)) { }
                var outs = new List<float[]>();
                for (int t = 8; t < toks.Length; t++)
                {
                    using ITensor lg = model.Forward(toks.AsSpan(t, 1), [t], -1, cache);
                    outs.Add(Last(lg));
                }
                return outs.ToArray();
            }

            long c0 = model.GateInQkvGroupCount;
            float[][] standalone = Run(false);
            Assert.Equal(c0, model.GateInQkvGroupCount);
            float[][] grouped = Run(true);
            Assert.Equal(c0 + Layers * (1 + toks.Length - 8), model.GateInQkvGroupCount);

            double range = standalone[^1].Max() - standalone[^1].Min();
            Assert.True(range > 0.5, $"logit range {range} too small");
            for (int s = 0; s < standalone.Length; s++)
                Assert.Equal(standalone[s], grouped[s]);
        }
    }

    /// <summary>
    /// Decode lever D2: the sandwich tail (post-norm with eps 1e-8, then the residual add) as one fused pass. Same reduction and the same
    /// rounding of the normed value before the add, so prefill and decode logits must be bit-identical to the two-pass form; the counter
    /// proves the fused pass ran (two tails per layer per forward). Uses the tiny-sublayer file too, where the 1e-8 epsilon is observable.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void NormResidualTail_IsBitIdenticalToTheTwoPassForm(bool tinySublayers)
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        if (tinySublayers) MuseGlimmerGgufTests.WriteTinySublayerGguf(path); else MuseGlimmerGgufTests.WriteQ4KLargeFfnGguf(path);
        using var gguf = GgufFile.Open(path);
        using var model = VulkanTransformerModel.LoadFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), SpvDir());
        Skip.IfNot(model.HasNormResidualTailKernel, "fused norm + residual kernel unavailable on this device");
        int[] toks = Tokens(70, 5);
        float[][] Run(bool fused)
        {
            model.NormResidualTailEnabled = fused;
            using var cache = model.CreateKvCache(toks.Length + 1, false, VulkanKvStorage.F16);
            var outs = new List<float[]>();
            using (ITensor lg = model.Forward(toks[..64], Enumerable.Range(0, 64).ToArray(), -1, cache)) outs.Add(Last(lg));
            for (int t = 64; t < toks.Length; t++)
            {
                using ITensor lg = model.Forward(toks.AsSpan(t, 1), [t], -1, cache);
                outs.Add(Last(lg));
            }
            return outs.ToArray();
        }
        long c0 = model.NormResidualTailCount;
        float[][] twoPass = Run(false);
        Assert.Equal(c0, model.NormResidualTailCount);
        float[][] fused = Run(true);
        Assert.Equal(c0 + 2L * Layers * (1 + toks.Length - 64), model.NormResidualTailCount);
        Assert.True(twoPass[^1].Max() - twoPass[^1].Min() > 0.1, "logit range too small");
        for (int s = 0; s < twoPass.Length; s++)
            Assert.Equal(twoPass[s], fused[s]);
    }
}
