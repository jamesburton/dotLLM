using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Edge0;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Edge0;

/// <summary>
/// CPU-only checks of the synthetic Edge0 model folder the CUDA suite compares against (#2183): it loads through the standard loader as the Edge0 CPU model, produces finite
/// logits, and the routed latent MoE matters (the pack's column scale changes the logits: a CUDA host that dropped it would be visible, so the fixture can discriminate).
/// </summary>
public sealed class Edge0ModelRigTests(ITestOutputHelper output)
{
    [Fact]
    public void Folder_LoadsAsTheEdge0CpuModel_AndTheColumnScaleMovesTheLogits()
    {
        using var rig = new Edge0ModelRig();
        var (model, gguf, config) = rig.LoadCpu();
        using var _ = gguf;
        using var m = (IDisposable)model;
        Assert.IsType<Qwen4ExpTransformerModel>(model);
        Assert.True(Edge0Model.IsSkeleton(gguf));
        int T = 23, V = config.VocabSize;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 11);
        var pos = Enumerable.Range(0, T).ToArray();
        using var baseLogits = model.Forward(ids, pos, -1);
        var good = Last(baseLogits, V);
        foreach (float v in good) Assert.True(float.IsFinite(v));

        // Same folder layout, the column scale dropped at the pack (the diagnostic arm the loader reads from the environment): the logits must move materially.
        Environment.SetEnvironmentVariable(Edge0Model.ColumnScaleEnv, "none");
        try
        {
            using var rig3 = new Edge0ModelRig();
            var (model3, gguf3, _) = rig3.LoadCpu();
            using var _3 = gguf3;
            using var m3 = (IDisposable)model3;
            using var noScale = model3.Forward(ids, pos, -1);
            var (rel, kl, _) = VulkanQwen4ExpParityTests.Compare(good, Last(noScale, V));
            output.WriteLine($"colscale none vs inverse: relL2 {rel:E3}, KL {kl:E3}");
            Assert.True(rel > 0.05, $"the column scale does not move the logits (relL2 {rel:E3}): the fixture cannot detect a host that drops it");
        }
        finally { Environment.SetEnvironmentVariable(Edge0Model.ColumnScaleEnv, null); }
    }

    private static unsafe float[] Last(DotLLM.Core.Tensors.ITensor t, int vocab)
    {
        int rows = t.Shape[0];
        return new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)(rows - 1) * vocab * 4)), vocab).ToArray();
    }
}
