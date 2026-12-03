using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// The CPU reference has no LoRA rank cap either (#2143): every qwen35moe site (experts, GDN, attention, shared expert) at ranks 1, 32, 33, 64, 97, 128 and 300 equals the adapter merged into the F32 weights
/// (the independent oracle of <c>Qwen3MoeHybridNonExpertLoraTests</c>), prefill and decode. Above rank 32 the rank-32 truncation of the same adapter must be clearly different, so the test could fail on a
/// cap or a tile bug.
/// </summary>
public sealed unsafe class Qwen3MoeHybridLoraAnyRankCpuTests
{
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];
    public static IEnumerable<object[]> Ranks() => new[] { 1, 32, 33, 64, 97, 128, 300 }.Select(r => new object[] { r });   // 300: above the old CUDA 256 cap

    private static float[] Run(Fx fx, ILoraAdapter? adapter)
    {
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
        using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = Copy(p);
        using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);
        return r.Concat(Copy(d)).ToArray();
    }

    private static float[] Copy(ITensor t) { int n = checked(t.Shape[0] * t.Shape[1]); var a = new float[n]; new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(a); return a; }
    private static float MaxDiff(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    private static LoraAdapter Truncate(LoraAdapter full, int rank, int keep)
    {
        var t = new LoraAdapter("trunc", keep, full.Alpha * keep / rank, ["fixture"]);
        foreach (var (layer, proj, _, w) in full.EnumerateWeights()!)
        {
            nint b = LoraAdapter.AllocAligned((long)keep * w.InputDim), a = LoraAdapter.AllocAligned((long)w.OutputDim * keep);
            for (int k = 0; k < keep; k++) for (int i = 0; i < w.InputDim; i++) ((float*)b)[k * w.InputDim + i] = ((float*)w.BHandle)[k * w.InputDim + i];
            for (int m = 0; m < w.OutputDim; m++) for (int k = 0; k < keep; k++) ((float*)a)[m * keep + k] = ((float*)w.AHandle)[m * rank + k];
            t.AddLayerWeights(layer, proj, new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: w.InputDim, OutputDim: w.OutputDim));
        }
        return t;
    }

    [Theory]
    [MemberData(nameof(Ranks))]
    public void AllSites_AnyRank_MatchTheMergedWeights(int rank)
    {
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank, 2f * rank, amplitude: 0.18f / MathF.Pow(rank, 0.25f));
        float[] baseLogits = Run(fx, null);
        float[] merged;
        using (var fxm = Fx.Build(5)) { fxm.Merge(adapter); merged = Run(fxm, null); }
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > 4e-3f, $"rank {rank}: effect {effect:E2}");
        if (rank > 32)
        {
            using var a32 = Truncate(adapter, rank, 32);
            float[] merged32;
            using (var fxm = Fx.Build(5)) { fxm.Merge(a32); merged32 = Run(fxm, null); }
            Assert.True(MaxDiff(merged, merged32) > 0.05f * effect, $"rank {rank}: a rank-32 truncation moves the merged logits by only {MaxDiff(merged, merged32):E2} (effect {effect:E2})");
        }
        float diff = MaxDiff(merged, Run(fx, adapter));
        Assert.True(diff < 3e-4f + 0.002f * effect, $"rank {rank}: runtime delta vs merged weights {diff:E2} (effect {effect:E2})");
    }
}
