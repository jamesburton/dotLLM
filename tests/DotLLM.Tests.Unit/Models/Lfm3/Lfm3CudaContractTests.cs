using System.Runtime.CompilerServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Architectures;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lfm3;

/// <summary>
/// CPU-only guards for the CUDA LFM3 host (#2169), runnable on a machine without a GPU: the synthetic fixture really exercises what the GPU tests claim it does (substitution on the CPU
/// oracle: the window, the global RoPE table and the sandwich norms each change its output), the host's speculation and LoRA contracts hold without touching a device, and the layer kinds
/// meet the "two or more of each" bar.
/// </summary>
public sealed unsafe class Lfm3CudaContractTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-lfm3-contract-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _d = [];
    public Lfm3CudaContractTests() => Directory.CreateDirectory(_dir);
    public void Dispose() { foreach (var x in _d) x.Dispose(); try { Directory.Delete(_dir, true); } catch (IOException) { } }

    private Lfm3TransformerModel Load(Lfm3Geometry g, string name, QuantizationType qt = QuantizationType.F32)
    {
        string path = Path.Combine(_dir, name + ".gguf");
        File.WriteAllBytes(path, SyntheticLfm3Gguf.Build(g, qt));
        var gguf = GgufFile.Open(path); _d.Add(gguf);
        var m = Lfm3TransformerModel.LoadFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata)); _d.Add(m);
        return m;
    }

    private static float[] Logits(Lfm3TransformerModel m, int[] ids)
    {
        using var kv = new SimpleKvCache(m.AttentionLayerCount, m.Config.NumKvHeads, m.Config.HeadDim, ids.Length + 4);
        using var state = m.CreateSequenceState()!;
        using var t = m.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, kv, (ISsmState)state);
        return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();
    }

    private static float MaxRelDiff(float[] a, float[] b)
    {
        float worst = 0, scale = 1e-12f;
        foreach (float v in a) scale = MathF.Max(scale, MathF.Abs(v));
        for (int i = 0; i < a.Length; i++) worst = MathF.Max(worst, MathF.Abs(a[i] - b[i]));
        return worst / scale;
    }

    [Fact]
    public void Fixture_HasTwoOrMoreOfEachLayerKind_AndFiniteCpuLogits()
    {
        var m = Load(SyntheticLfm3Gguf.Tiny, "tiny");
        var cfg = m.Config;
        var kinds = cfg.HybridLayout!.LayerKind;
        int conv = kinds.Count(k => k == HybridLayerKind.ShortConv);
        int sliding = Enumerable.Range(0, cfg.NumLayers).Count(i => kinds[i] == HybridLayerKind.Attention && cfg.PerLayerSlidingWindow![i] is not null);
        int global = Enumerable.Range(0, cfg.NumLayers).Count(i => kinds[i] == HybridLayerKind.Attention && cfg.PerLayerSlidingWindow![i] is null);
        Assert.True(conv >= 2 && sliding >= 2 && global >= 2, $"conv {conv}, sliding {sliding}, global {global}");
        Assert.Equal(8, cfg.PerLayerSlidingWindow!.First(w => w is not null));
        Assert.Equal(10_000f, cfg.RoPEConfig!.Value.Theta);
        Assert.Equal(1_000_000f, cfg.GlobalRoPEConfig!.Value.Theta);
        var ids = Enumerable.Range(0, 45).Select(i => (i * 7 + 3) % cfg.VocabSize).ToArray();
        Assert.All(Logits(m, ids), v => Assert.True(float.IsFinite(v)));
    }

    /// <summary>Substitution: the discriminating knobs of the GPU mutants each move the CPU oracle's logits, so a GPU run that ignores them cannot agree with it.</summary>
    [Fact]
    public void Fixture_IsSensitiveToTheWindow_TheGlobalRopeTable_AndTheCpuStaysDeterministic()
    {
        var ids = Enumerable.Range(0, 45).Select(i => (i * 7 + 3) % 100).ToArray();
        var baseline = Logits(Load(SyntheticLfm3Gguf.Tiny, "base"), ids);
        Assert.Equal(baseline, Logits(Load(SyntheticLfm3Gguf.Tiny, "base2"), ids));                                    // deterministic
        float noWindow = MaxRelDiff(baseline, Logits(Load(SyntheticLfm3Gguf.Tiny with { Window = 4096 }, "nowindow"), ids));
        float allRotate = MaxRelDiff(baseline, Logits(Load(SyntheticLfm3Gguf.Tiny with { RotatedPairs = SyntheticLfm3Gguf.Tiny.HeadDim / 2 }, "allrotate"), ids));
        Assert.True(noWindow > 1e-2f, $"the 8-token window barely changes the logits ({noWindow:E3}): the sliding-window mutant could not be caught");
        Assert.True(allRotate > 1e-3f, $"the partial global rotation barely changes the logits ({allRotate:E3}): the global-RoPE mutant could not be caught");
    }

    [Fact]
    public void CudaHost_ReportsACheckpoint_SoSpeculationIsNotBlocked_WhileCpuAndVulkanStillAre()
    {
        var cuda = (IModel)RuntimeHelpers.GetUninitializedObject(typeof(CudaLfm3TransformerModel));
        Assert.True(cuda.RequiresPerSequenceState);
        Assert.True(cuda.SupportsRecurrentStateCheckpoint);
        Assert.Null(SpeculationSupport.TargetBlocker(cuda));
        var cpu = Load(SyntheticLfm3Gguf.Tiny, "cpu-blocker");
        Assert.NotNull(SpeculationSupport.TargetBlocker(cpu));                                                       // #2032 remains open on CPU (and Vulkan); not this PR's scope
    }

    /// <summary>
    /// The host applies LoRA through the shared contract (#2169, #2199): <c>SupportsRuntimeLora</c> is true, and an adapter with a site the layer does not have is refused whole, naming it, through
    /// <c>RequireAdapterAcceptable</c>, the adapter-aware <c>Forward</c> (both overloads) and <c>ForwardBatch</c>, all before any device state is touched (an uninitialised host with only its config set).
    /// </summary>
    [Fact]
    public void CudaHost_AdmitsThroughTheSharedContract_BeforeTouchingAnyDevice()
    {
        var cpu = Load(SyntheticLfm3Gguf.Tiny, "cpu-config");
        var cuda = (CudaLfm3TransformerModel)RuntimeHelpers.GetUninitializedObject(typeof(CudaLfm3TransformerModel));
        typeof(CudaLfm3TransformerModel).GetField("<Config>k__BackingField", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.SetValue(cuda, cpu.Config);
        Assert.True(((IModel)cuda).SupportsRuntimeLora);
        using var adapter = new DotLLM.Core.Lora.LoraAdapter("x", 2, 4f, ["q_proj"]);
        adapter.AddLayerWeights(0, "q_proj", new LoraLayerWeights(DotLLM.Core.Lora.LoraAdapter.AllocAligned(2L * 128), DotLLM.Core.Lora.LoraAdapter.AllocAligned(2L * 64), 64, 128));   // layer 0 is a conv layer
        var ex = Assert.Throws<LoraNotSupportedException>(() => cuda.RequireAdapterAcceptable(adapter));
        Assert.Contains("layer 0 'q_proj'", ex.Message);
        Assert.Throws<LoraNotSupportedException>(() => cuda.Forward([1], [0], 0, null, adapter));
        Assert.Throws<LoraNotSupportedException>(() => cuda.Forward([1], [0], 0, null, adapter, null, true));
        Assert.Throws<LoraNotSupportedException>(() => ((IModel)cuda).Forward([1], [0], 0, null, adapter, DotLLM.Core.Attention.AttentionMaskSpec.Causal));
        var req = new SequenceForwardRequest { TokenIds = new[] { 1 }, Positions = new[] { 0 }, KvCache = null!, Adapter = adapter };
        Assert.Throws<LoraNotSupportedException>(() => cuda.ForwardBatch([req], 0));
    }
}
