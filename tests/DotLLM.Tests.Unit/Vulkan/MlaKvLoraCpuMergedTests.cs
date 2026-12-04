using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2158 oracle check, CPU only: the CPU model applying the runtime kv_a_proj_with_mqa / kv_b_proj adapter equals the same network with the adapter merged into F32 weights,
/// and the adapter visibly moves the logits (the control that makes the Vulkan comparison able to fail). Both fixtures are checked, so the GGUF merge helper
/// (k_b / v_b layout, row-major kv_a) is itself validated before the GPU tests rely on it.
/// </summary>
public sealed class MlaKvLoraCpuMergedTests(ITestOutputHelper output)
{
    public static IEnumerable<object[]> Cases()
    {
        foreach (var shape in new[] { MlaKvLoraShape.Expanded, MlaKvLoraShape.Absorbed })
            foreach ((bool a, bool b) in new[] { (true, false), (false, true), (true, true) })
                yield return [shape.Name, a, b];
    }

    internal static MlaKvLoraShape ShapeOf(string name) => name == "absorbed" ? MlaKvLoraShape.Absorbed : MlaKvLoraShape.Expanded;

    internal static float[] CpuLast(string path, int[] tokens, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = TransformerModel.LoadFromGguf(gguf, config);
        int[] pos = Enumerable.Range(0, tokens.Length).ToArray();
        using ITensor l = adapter is null ? model.Forward(tokens, pos, deviceId: -1) : model.Forward(tokens, pos, deviceId: -1, kvCache: null, adapter);
        float[] all = MlaKvLoraFixture.Copy(l);
        int vocab = l.Shape[1];
        return all[((tokens.Length - 1) * vocab)..];
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void RuntimeAdapter_EqualsMergedF32Weights_AndMovesLogits(string shapeName, bool kvA, bool kvB)
    {
        var s = ShapeOf(shapeName);
        const int rank = 5; const float alpha = 10f;
        var sites = MlaKvLoraFixture.Sites(s, rank, kvA, kvB);
        int[] tokens = [1, 3, 5, 2];
        string basePath = MlaKvLoraFixture.Write(s);
        string mergedPath = MlaKvLoraFixture.Write(s, (sites, rank, alpha));
        try
        {
            using var adapter = MlaKvLoraFixture.Adapter(sites, rank, alpha);
            float[] baseLogits = CpuLast(basePath, tokens, null);
            float[] withAdapter = CpuLast(basePath, tokens, adapter);
            float[] merged = CpuLast(mergedPath, tokens, null);
            float control = MlaKvLoraFixture.MaxAbsDiff(baseLogits, withAdapter);
            float err = MlaKvLoraFixture.MaxAbsDiff(withAdapter, merged);
            output.WriteLine($"{shapeName} kvA={kvA} kvB={kvB}: control (adapter moves logits) = {control:E3}, runtime-vs-merged = {err:E3}");
            Assert.True(control > MlaKvLoraFixture.ControlFloor, $"adapter did not move the logits ({control:E3}); the test could not fail");
            Assert.True(err <= 1e-4f + 1e-4f * control, $"CPU runtime adapter differs from the merged-weights model by {err:E3} (control {control:E3})");
        }
        finally { File.Delete(basePath); File.Delete(mergedPath); }
    }
}
