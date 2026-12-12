using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Router (<c>mlp.gate</c>) and shared-expert gate vector (<c>mlp.shared_expert_gate</c>) LoRA on the CPU Qwen3.5 / 3.6 MoE hybrid (#2131), the llama.cpp placement: the router delta joins the raw
/// logits BEFORE softmax / top-k (so it can change which experts are selected), the shared-gate delta joins the gate logit BEFORE the sigmoid.
/// <para>
/// Oracle: the adapter MERGED into the F32 router / gate vector of an identical model. Because a router adapter can move the routing, the oracle must make the SAME routing decisions as the hook:
/// every test records the selected experts of every (layer, token) through <see cref="MoeRoutingProbe"/> and asserts hook == merged selections before it compares logits, and a separate test asserts the
/// router adapter really flips selections against the base model (without that, a hook applied AFTER top-k would pass).
/// </para>
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe is process-global
public sealed unsafe class Qwen3MoeHybridRoutingLoraTests
{
    private const float ParityTol = 1e-4f, EffectMin = 2e-3f;
    private const float RouterAmp = 0.5f, GateAmp = 0.5f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    private sealed class Capture : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    private static (float[] Logits, List<int[]> Sel) Run(Fx fx, ILoraAdapter? adapter, bool withKv = false, bool decode = false)
    {
        var cap = new Capture();
        MoeRoutingProbe.Sink = cap;
        try
        {
            using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
                fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
            using var kv = withKv ? new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen) : null;
            using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
            float[] r = Copy(p);
            if (decode)
            {
                using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);
                r = r.Concat(Copy(d)).ToArray();
            }
            return (r, cap.Calls);
        }
        finally { MoeRoutingProbe.Sink = null; }
    }

    private static float[] Copy(ITensor t)
    {
        int n = checked(t.Shape[0] * t.Shape[1]);
        var a = new float[n];
        new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(a);
        return a;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    /// <summary>Number of (call, token) selections whose expert SET differs (order inside the top-k is irrelevant).</summary>
    private static int SelectionDiffs(List<int[]> a, List<int[]> b)
    {
        Assert.Equal(a.Count, b.Count);
        int diffs = 0;
        for (int c = 0; c < a.Count; c++)
        {
            Assert.Equal(a[c].Length, b[c].Length);
            for (int t = 0; t < a[c].Length; t += Fx.TopK)
                if (!a[c].AsSpan(t, Fx.TopK).ToArray().Order().SequenceEqual(b[c].AsSpan(t, Fx.TopK).ToArray().Order())) diffs++;
        }
        return diffs;
    }

    private static (float[] Logits, List<int[]> Sel) Base(bool withKv = false, bool decode = false) { using var fx = Fx.Build(5); return Run(fx, null, withKv, decode); }
    private static (float[] Logits, List<int[]> Sel) Merged(ILoraAdapter ad, bool withKv = false, bool decode = false) { using var fx = Fx.Build(5); fx.Merge(ad); return Run(fx, null, withKv, decode); }
    private static (float[] Logits, List<int[]> Sel) Adapted(ILoraAdapter ad, bool withKv = false, bool decode = false) { using var fx = Fx.Build(5); return Run(fx, ad, withKv, decode); }

    public static IEnumerable<object[]> Cases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            yield return [l, Qwen3MoeHybridLora.RouterSite];
            yield return [l, Qwen3MoeHybridLora.SharedGateVectorSite];
        }
    }

    /// <summary>One routing site on one layer, alone: hook == merged weights, with IDENTICAL expert selections, and the adapter visibly moves the logits.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void SingleRoutingSite_MatchesMergedWeights_WithTheSameRouting(int layer, string site)
    {
        var b = Base();
        using var adapter = Fx.BuildAdapter($"r-{layer}-{site}", [(layer, site)], rank: 3, alpha: 6f, amplitude: site == Qwen3MoeHybridLora.RouterSite ? RouterAmp : GateAmp);
        var merged = Merged(adapter);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"layer {layer} '{site}': the adapter barely moves the merged logits ({effect:E2}); parity would be vacuous.");
        var hooked = Adapted(adapter);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));   // the oracle makes the same routing decisions as the hook
        float diff = MaxDiff(merged.Logits, hooked.Logits);
        Assert.True(diff < ParityTol, $"layer {layer} '{site}': hook differs from merged weights by {diff:E2} (effect {effect:E2}).");
    }

    /// <summary>Precondition that makes the router tests discriminating: the router adapter really changes which experts are selected (an application after top-k would not).</summary>
    [Fact]
    public void RouterAdapter_ChangesTheSelectedExperts()
    {
        using var adapter = Fx.BuildAdapter("routers", Fx.RoutingSites().Where(s => s.Proj == Qwen3MoeHybridLora.RouterSite), rank: 3, alpha: 6f, amplitude: RouterAmp);
        int flips = SelectionDiffs(Base().Sel, Adapted(adapter).Sel);
        Assert.True(flips >= 3, $"only {flips} selections flipped: the router tests could not tell 'applied before top-k' from 'applied after'");
    }

    /// <summary>The shared gate vector does not touch ITS layer's routing (only the shared expert's scale): on the last layer nothing downstream consumes it, so every selection is unchanged.</summary>
    [Fact]
    public void SharedGateAdapter_OnTheLastLayer_DoesNotChangeAnySelection()
    {
        using var adapter = Fx.BuildAdapter("gate", [(Fx.NumLayers - 1, Qwen3MoeHybridLora.SharedGateVectorSite)], rank: 3, alpha: 6f, amplitude: GateAmp);
        Assert.Equal(0, SelectionDiffs(Base().Sel, Adapted(adapter).Sel));
    }

    /// <summary>Every site of every kind in one adapter (routing sites included), prefill, and prefill + a KV decode step.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void AllSitesIncludingRouting_MatchesMergedWeights(bool withKv, bool decode)
    {
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true).Concat(Fx.RoutingSites()), rank: 2, alpha: 4f, amplitude: 0.1f);
        var b = Base(withKv, decode); var merged = Merged(adapter, withKv, decode); var hooked = Adapted(adapter, withKv, decode);
        Assert.True(MaxDiff(b.Logits, merged.Logits) > EffectMin);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(MaxDiff(merged.Logits, hooked.Logits) < ParityTol * 3, $"all-sites parity {MaxDiff(merged.Logits, hooked.Logits):E2}");
    }

    /// <summary>The same routing site on two layers gives different answers: a wrong-layer hook cannot hide as 'skip'.</summary>
    [Theory]
    [InlineData("mlp.gate")]
    [InlineData("mlp.shared_expert_gate")]
    public void TheSameRoutingSiteOnTwoLayers_IsNotInterchangeable(string site)
    {
        using var a = Fx.BuildAdapter("a", [(0, site)], 3, 6f, amplitude: 0.5f);
        using var b = Fx.BuildAdapter("b", [(1, site)], 3, 6f, amplitude: 0.5f);
        Assert.True(MaxDiff(Merged(a).Logits, Merged(b).Logits) > EffectMin);
        Assert.True(MaxDiff(Adapted(a).Logits, Merged(a).Logits) < ParityTol);
        Assert.True(MaxDiff(Adapted(a).Logits, Merged(b).Logits) > EffectMin);
    }

    /// <summary>Zero scale is bit-identical to the base on the routing sites too (nothing added, not even a -0).</summary>
    [Fact]
    public void ZeroScaleRoutingAdapter_IsBitIdenticalToTheBase()
    {
        using var zero = Fx.BuildAdapter("zero", Fx.RoutingSites(), rank: 2, alpha: 0f);
        Assert.Equal(Base().Logits.Select(BitConverter.SingleToInt32Bits), Adapted(zero).Logits.Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>The routing sites are admitted (and shape-checked) by the model and by the shared admission surface.</summary>
    [Fact]
    public void Admission_AcceptsTheRoutingSites()
    {
        using var fx = Fx.Build(5);
        using var model = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
        using var ok = Fx.BuildAdapter("ok", Fx.RoutingSites(), 2, 4f);
        LoraAdmission.EnsureSupported(model, ok);
        model.RequireAdapterAcceptable(ok);
    }
}
