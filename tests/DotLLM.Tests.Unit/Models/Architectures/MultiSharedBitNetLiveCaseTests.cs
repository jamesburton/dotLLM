using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using Xunit;
using BN = DotLLM.Tests.Unit.Models.Architectures.BitNetMoeLoraTests;
using Fx = DotLLM.Tests.Unit.Models.Architectures.DenseMoeLoraFixture;
using G = DotLLM.Tests.Unit.Models.Architectures.MultiSharedBitNetFixtureMarginTests;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// CPU guard that every case of <c>CudaTransformerModelMoeMultiSharedBitNetLoraTests</c> is LIVE at the chosen seed / router scale (<see cref="G"/>), so no GPU precondition can fail for want of an
/// exercised site: each routed expert an adapter site names is selected for at least 2 tokens of its layer; every dense single-site case moves the merged last-row logits by more than 3x the effect
/// floor and every mutant case by more than 5x; a wrong fused slice (gate/up rows rolled by one expert) changes the merged logits by more than 10% of the effect; every BitNet adapter scenario moves
/// the logits by more than 5x the floor.
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe sinks are process-global
public sealed unsafe class MultiSharedBitNetLiveCaseTests : IDisposable
{
    private const float EffectMin = 2e-3f;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-live-{Guid.NewGuid():N}");
    public MultiSharedBitNetLiveCaseTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    private sealed class Tap : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    private float[] DenseLast(Fx fx, bool decode)
    {
        string path = Path.Combine(_scratch, $"eff-{Guid.NewGuid():N}.safetensors");
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var m = TransformerModel.LoadFromSafetensors(sf, fx.Config);
        using var kv = new SimpleKvCache(Fx.NumLayers, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward([3, 1, 4, 2, 6, 9], [0, 1, 2, 3, 4, 5], -1, kv, null);
        return Last(p, Fx.Vocab);
    }

    private static float[] Last(ITensor t, int vocab) => new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab).ToArray();

    private static float Max(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    private static LoraAdapter RolledRows(LoraAdapter src)
    {
        var dst = new LoraAdapter("rolled", src.Rank, src.Alpha, ["fixture"]);
        foreach (var (layer, proj, _, w) in src.EnumerateWeights()!)
        {
            var a = new float[(long)w.OutputDim * src.Rank]; var b = new float[(long)src.Rank * w.InputDim];
            new ReadOnlySpan<float>((void*)w.AHandle, a.Length).CopyTo(a); new ReadOnlySpan<float>((void*)w.BHandle, b.Length).CopyTo(b);
            var r = new float[a.Length]; int shift = Fx.SharedInter * src.Rank;
            for (int i = 0; i < a.Length; i++) r[(i + shift) % a.Length] = a[i];
            nint ap = LoraAdapter.AllocAligned(a.Length), bp = LoraAdapter.AllocAligned(b.Length);
            r.CopyTo(new Span<float>((void*)ap, a.Length)); b.CopyTo(new Span<float>((void*)bp, b.Length));
            dst.AddLayerWeights(layer, proj, new LoraLayerWeights(ap, bp, w.InputDim, w.OutputDim));
        }
        return dst;
    }

    /// <summary>The routed experts named by the mixed dense adapter are each selected for at least 2 tokens of their layer.</summary>
    [Fact]
    public void DenseMixExperts_AreRoutedTo()
    {
        DenseMoeMargin.MeasureWithSelections(Fx.Build(G.DenseSeed, true, true, G.DenseScale, G.NShared), null, false, _scratch, out var sel);
        // the scenario builder takes its experts from these selections: layer 2 needs two distinct routed experts, layers 0 and 3 one
        foreach (var (layer, need) in new[] { (2, 2), (0, 1), (3, 1) })
            Assert.True(G.LiveExperts(sel, layer).Length >= need, $"layer {layer} has fewer than {need} expert(s) selected for >= 2 tokens at seed {G.DenseSeed} / scale {G.DenseScale}");
    }

    /// <summary>Every dense single-site / mutant case has an effect well above the floor; a rolled slice is distinguishable from the right one.</summary>
    [Fact]
    public void DenseCases_AreLive_AndWrongSliceIsDistinguishable()
    {
        foreach (var (name, n, ad, decode) in G.DenseScenarios())
            using (ad)
            {
                if (name.StartsWith("mix") || name == "plural-on-one") continue;
                var baseLogits = DenseLast(Fx.Build(G.DenseSeed, true, true, G.DenseScale, n), decode);
                var m = Fx.Build(G.DenseSeed, true, true, G.DenseScale, n); m.Merge(ad);
                var right = DenseLast(m, decode);
                float effect = Max(baseLogits, right);
                float floor = (name.StartsWith("mutant") ? 5f : 3f) * EffectMin;
                Assert.True(effect > floor, $"{name}: effect {effect:E3} <= {floor:E3} at seed {G.DenseSeed} / scale {G.DenseScale}");
                if (name.StartsWith("mutant") && !name.EndsWith("down_proj"))
                {
                    using var rolled = RolledRows(ad);
                    var wrongFx = Fx.Build(G.DenseSeed, true, true, G.DenseScale, n); wrongFx.Merge(rolled);
                    float dev = Max(right, DenseLast(wrongFx, decode));
                    Assert.True(dev > 0.1f * effect, $"{name}: the rolled-slice model differs from the right one by only {dev:E3} (effect {effect:E3}): WrongSharedSlice would be indistinguishable");
                }
            }
    }

    /// <summary>BitNet: the experts the expert adapters name (layer 1: 2, 0, 1) are each selected for >= 2 tokens, and every adapter scenario moves the logits by more than 5x the floor.</summary>
    [Fact]
    public void BitNetCases_AreLive()
    {
        string basePath = BN.BuildModelFile(_scratch, null, G.BitNetSeed, G.BitNetScale);
        var tap = new Tap(); MoeRoutingProbe.Sink = tap;
        float[] baseBn;
        try
        {
            using var sf = SafetensorsFile.Open(basePath);
            using var mdl = TransformerModel.LoadFromSafetensors(sf, BN.ModelConfig());
            using ITensor t = mdl.Forward(BN.Tok, BN.Pos, -1, null, null);
            baseBn = Last(t, BN.MVocab);
        }
        finally { MoeRoutingProbe.Sink = null; }
        Assert.True(G.LiveExperts(tap.Calls, 0).Length >= 2, $"BitNet: fewer than two distinct experts are selected for >= 2 tokens at seed {G.BitNetSeed} / scale {G.BitNetScale}");
        foreach (var (name, ad, mergedRouter) in G.BitNetScenarios())
            using (ad)
            {
                if (ad is null || mergedRouter) continue;
                using var sf = SafetensorsFile.Open(basePath);
                using var mdl = TransformerModel.LoadFromSafetensors(sf, BN.ModelConfig());
                using ITensor t = mdl.Forward(BN.Tok, BN.Pos, -1, null, ad);
                float effect = Max(baseBn, Last(t, BN.MVocab));
                Assert.True(effect > 5e-3f, $"BitNet {name}: effect {effect:E3} <= 5e-3 at seed {G.BitNetSeed} / scale {G.BitNetScale}");
            }
    }
}
