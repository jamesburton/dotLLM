using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Lfm2Moe;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanLfm2SnapshotsTests
{
    [SkippableFact]
    public void CheckpointAndPrefix_RestoreTheSameContinuation()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var fixture = new Lfm2TestFixture();
        using var gguf = GgufFile.Open(fixture.Path);
        using var device = VulkanDevice.Create();
        using var model = VulkanLfm2MoeTransformerModel.BuildFromGguf(device, gguf, fixture.Config with { Moe = fixture.Config.Moe! with { NumExperts = 4, NumExpertsPerTok = 4 } }, spvDir);
        IModel api = model;
        using var initial = Assert.IsAssignableFrom<IDisposable>(api.CheckpointRecurrentState());
        using var kv = model.CreateKvCache(16);
        model.Forward([1, 2, 3], [0, 1, 2], 0, kv).Dispose();
        var checkpoint = api.CheckpointRecurrentState();
        Assert.NotNull(checkpoint);
        using var owned = Assert.IsAssignableFrom<IDisposable>(checkpoint);
        float[] expected = Forward(model, kv, 4, 3);
        model.Forward([6, 5], [4, 5], 0, kv).Dispose();
        api.RestoreRecurrentState(checkpoint); kv.Rollback(3);
        Assert.Equal(expected, Forward(model, kv, 4, 3));

        using var source = api.CreateSequenceState();
        using var target = api.CreateSequenceState();
        using var sourceKv = model.CreateKvCache(16);
        using var targetKv = model.CreateKvCache(16);
        model.Forward([1, 2, 3], [0, 1, 2], 0, sourceKv, (ISsmState)source!).Dispose();
        using var snapshot = api.SnapshotSequencePrefix(sourceKv, source, 3);
        Assert.NotNull(snapshot);
        expected = Forward(model, sourceKv, 4, 3, source);
        model.Forward([6, 5], [0, 1], 0, targetKv, (ISsmState)target!).Dispose();
        source!.Reset(); sourceKv.Rollback(0);
        api.RestoreSequencePrefix(snapshot, targetKv, target);
        Assert.Equal(3, targetKv.CurrentLength);
        Assert.Equal(expected, Forward(model, targetKv, 4, 3, target));
        api.RestoreSequencePrefix(snapshot, sourceKv, source);
        Assert.Equal(expected, Forward(model, sourceKv, 4, 3, source));
    }

    private static float[] Forward(VulkanLfm2MoeTransformerModel model, VulkanNemotronHKvCache kv, int token, int pos, IRecurrentSequenceState? state = null)
    {
        using var logits = state is null ? model.Forward([token], [pos], 0, kv)
            : model.Forward([token], [pos], 0, kv, (ISsmState)state);
        return new ReadOnlySpan<float>((void*)logits.DataPointer, (int)logits.ElementCount).ToArray();
    }
}


