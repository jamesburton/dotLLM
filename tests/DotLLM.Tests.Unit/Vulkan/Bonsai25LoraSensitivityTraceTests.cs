using DotLLM.Core.Diagnostics;
using DotLLM.Core.Lora;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers.Bpe;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2126 diagnostic: why is Vulkan ~1000x less sensitive than CPU / CUDA to the BF16 rounding of the LoRA stage-1 tmp? A controlled perturbation (the real adapter's layer-0 out_proj delta scaled by
/// 1 + eta) is pushed through layers 0..7 on both backends and the relative last-row change per layer is reported. Vulkan (float activations into the PQ2_0 kernels) passes it on linearly; the CPU
/// (W2A8, int8 activations) digitises it to a noise floor of about 1.5e-3 whatever eta is. See docs/PRECISION.md E22. Report only: the CPU floor is the measurement, not a bound.
/// </summary>
[Trait("Category", "RealModel")]
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class Bonsai25LoraSensitivityTraceTests
{
    private readonly ITestOutputHelper _out;
    public Bonsai25LoraSensitivityTraceTests(ITestOutputHelper output) => _out = output;

    private static double Rel(float[] a, float[] b)
    {
        double d = 0, n = 0;
        for (int i = 0; i < a.Length; i++) { double x = a[i] - b[i]; d += x * x; n += (double)b[i] * b[i]; }
        return Math.Sqrt(d / Math.Max(n, 1e-30));
    }

    private sealed class SiteFilterAdapter(ILoraAdapter inner, Func<int, string, bool> keep, float alphaMul = 1f) : ILoraAdapter
    {
        public string Name => inner.Name + "/filtered";
        public int Rank => inner.Rank;
        public float Alpha => inner.Alpha * alphaMul;
        public IReadOnlyList<string> TargetModules => inner.TargetModules;
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => keep(layerIndex, projName) ? inner.GetLayerWeights(layerIndex, projName, region) : null;
        public bool IsCompatible(DotLLM.Core.Models.ModelConfig baseConfig) => inner.IsCompatible(baseConfig);
        public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights()
            => inner.EnumerateWeights()?.Where(e => keep(e.Layer, e.Proj)).ToList();
        public void Dispose() { }
    }

    /// <summary>Forward that stops after layer <paramref name="stopAt"/> (abortable tap) and returns the last-row hidden state of layers 0..stopAt.</summary>
    private static float[][] RunPrefix(IHiddenStateTapHost host, Func<int[], int[], bool> tryForward, int stopAt, int[] text)
    {
        var rows = new float[stopAt + 1][];
        using var sub = host.RegisterAbortableTap(new HiddenStateTapSubscription(Enumerable.Range(0, stopAt + 1).ToArray(), [HookPoint.PostLayer], TapRows.Last),
            s => { rows[s.LayerIndex] = s.Data.ToArray(); return s.LayerIndex == stopAt ? HookResult.AbortForward : HookResult.Continue; });
        tryForward(text, Enumerable.Range(0, text.Length).ToArray());
        return rows;
    }

    /// <summary>
    /// #2126 causal control: a controlled perturbation of the layer-0 residual, made with the real adapter's own layer-0 out_proj site by scaling its alpha by (1 + eta). The residual changes by
    /// eta * delta (smooth, deterministic, F32 tmp, identical on both backends). Reports the relative last-row change after layers 0..7. A float-activation network passes the perturbation on
    /// linearly (gain about 1 per layer); a network that digitises its activations (the CPU W2A8 reads Q8 activations) shows a gain far above 1 that grows as eta shrinks (output about sqrt(eta * step)).
    /// </summary>
    [SkippableFact]
    public void Perturbation_Gain_CpuVsVulkan()
    {
        var fx = new Bonsai25ImageLoraTests.Fixture();
        Skip.If(fx.Path is null || fx.AdapterPath is null, "checkpoint or adapter not found");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var gguf = GgufFile.Open(fx.Path!);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        int[] text = tok.Encode("<|im_start|>user\n<|vision_start|>").Concat(tok.Encode("<|vision_end|>Describe.<|im_end|>\n<|im_start|>assistant\n")).ToArray();
        using var adapter = GgufLoraAdapterLoader.Load("bonsai25-uncensored", fx.AdapterPath!, config);
        const int Stop = 7;
        float[] etas = [1e-3f, 1e-2f, 1e-1f, 1f, 10f];
        bool Keep(int l, string p) => l == 0 && p == "out_proj";
        string Line(float[][] a, float[][] b) => string.Join(" ", Enumerable.Range(0, Stop + 1).Select(l => $"L{l}:{Rel(a[l], b[l]):E1}"));

        using (var cpu = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config))
        {
            float[][] Go(float mul)
            {
                cpu.ResetSequenceState();
                using var kv = new SimpleKvCache(cpu.AttentionLayerCount, config.NumKvHeads, config.HeadDim, 256);
                var a = new SiteFilterAdapter(adapter, Keep, mul);
                return RunPrefix(cpu, (t, p) => { try { using var r = cpu.Forward(t, p, -1, kv, a); } catch (ForwardAbortedException) { } return true; }, Stop, text);
            }
            var b0 = Go(1f);
            _out.WriteLine("CPU rerun (eta=0): " + Line(Go(1f), b0));
            foreach (float eta in etas) _out.WriteLine($"CPU eta={eta:E0}: " + Line(Go(1f + eta), b0));
        }
        using (var dev = VulkanDevice.Create())
        using (var vk = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(dev, gguf, config, spv))
        {
            float[][] Go(float mul)
            {
                vk.LoraTmpBf16Override = false; vk.ResetSequenceState();   // F32 tmp: the eta = 1e-3 perturbation is below half a BF16 step of a rank-1 tmp (the product default is BF16)
                using var kv = vk.CreateKvCache(256);
                var a = new SiteFilterAdapter(adapter, Keep, mul);
                return RunPrefix(vk, (t, p) => { try { using var r = vk.Forward(t, p, -1, kv, a); } catch (ForwardAbortedException) { } return true; }, Stop, text);
            }
            var b0 = Go(1f);
            _out.WriteLine("VK  rerun (eta=0): " + Line(Go(1f), b0));
            foreach (float eta in etas) _out.WriteLine($"VK  eta={eta:E0}: " + Line(Go(1f + eta), b0));
        }
    }
}
