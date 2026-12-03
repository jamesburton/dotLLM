using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.DenseMoeLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Router (<c>mlp.gate</c>), shared-expert gate vector (<c>mlp.shared_expert_gate</c>), single shared expert and routed-expert LoRA on the CPU dense MoE host
/// (<see cref="TransformerModel"/>: Mixtral / Qwen-MoE / OLMoE style, #2143), llama.cpp placement: the router delta joins the raw logits BEFORE softmax / top-k (so it can change which
/// experts are selected), the shared-gate delta joins the gate logit BEFORE the sigmoid.
/// <para>
/// Oracle: the adapter MERGED into the F32 tensors of an identical model (a second safetensors file). Because a router adapter can move the routing, every comparison first asserts that the
/// hook model and the merged model selected the SAME experts at every (MoE layer, token) through <see cref="MoeRoutingProbe"/>, and a separate test asserts that the router adapter really flips
/// selections against the base model (without it, a hook applied AFTER top-k could pass).
/// </para>
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe is process-global
public sealed unsafe class TransformerModelMoeRoutingLoraTests : IDisposable
{
    private const float ParityTol = 2e-4f, EffectMin = 2e-3f;
    private const float RouterAmp = 0.6f, GateAmp = 0.6f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6, 9], Pos = [0, 1, 2, 3, 4, 5];

    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-densemoe-lora-{Guid.NewGuid():N}");

    public TransformerModelMoeRoutingLoraTests() => Directory.CreateDirectory(_scratch);

    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    private sealed class Capture : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    private (float[] Logits, List<int[]> Sel) Run(Fx fx, ILoraAdapter? adapter, bool withKv = false, bool decode = false)
    {
        string path = Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.safetensors");
        fx.WriteTo(path);
        var cap = new Capture();
        MoeRoutingProbe.Sink = cap;
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, fx.Config);
            using var kv = withKv ? new SimpleKvCache(Fx.NumLayers, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen) : null;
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

    internal static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    /// <summary>Number of (call, token) selections whose expert SET differs (order inside the top-k is irrelevant).</summary>
    internal static int SelectionDiffs(List<int[]> a, List<int[]> b)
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

    private (float[] Logits, List<int[]> Sel) Base(bool shared = true, bool norm = true, bool withKv = false, bool decode = false) => Run(Fx.Build(5, shared, norm), null, withKv, decode);
    private (float[] Logits, List<int[]> Sel) Merged(ILoraAdapter ad, bool shared = true, bool norm = true, bool withKv = false, bool decode = false) { var fx = Fx.Build(5, shared, norm); fx.Merge(ad); return Run(fx, null, withKv, decode); }
    private (float[] Logits, List<int[]> Sel) Adapted(ILoraAdapter ad, bool shared = true, bool norm = true, bool withKv = false, bool decode = false) => Run(Fx.Build(5, shared, norm), ad, withKv, decode);

    public static IEnumerable<object[]> RoutingCases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            yield return [l, Fx.RouterSite];
            yield return [l, Fx.SharedGateVectorSite];
            yield return [l, "mlp.shared_expert.gate_proj"];
            yield return [l, "mlp.shared_expert.up_proj"];
            yield return [l, "mlp.shared_expert.down_proj"];
        }
    }

    private static float AmpOf(string site) => site == Fx.RouterSite ? RouterAmp : site == Fx.SharedGateVectorSite ? GateAmp : 0.3f;

    /// <summary>One routing / shared site on one layer, alone: hook == merged weights with IDENTICAL expert selections, and the adapter visibly moves the logits.</summary>
    [Theory]
    [MemberData(nameof(RoutingCases))]
    public void SingleSite_MatchesMergedWeights_WithTheSameRouting(int layer, string site)
    {
        var b = Base();
        using var adapter = Fx.BuildAdapter($"r-{layer}-{site}", [(layer, site)], rank: 3, alpha: 6f, amplitude: AmpOf(site));
        var merged = Merged(adapter);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"layer {layer} '{site}': the adapter barely moves the merged logits ({effect:E2}); parity would be vacuous.");
        var hooked = Adapted(adapter);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        float diff = MaxDiff(merged.Logits, hooked.Logits);
        Assert.True(diff < ParityTol, $"layer {layer} '{site}': hook differs from merged weights by {diff:E2} (effect {effect:E2}).");
    }

    /// <summary>The router also works with the raw-softmax gating (no top-k renormalisation) and with no shared expert at all (Mixtral / OLMoE shape).</summary>
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void Router_MatchesMergedWeights_AcrossGatingVariants(bool shared, bool norm)
    {
        var b = Base(shared, norm);
        using var adapter = Fx.BuildAdapter("router", Fx.RouterSites(), rank: 2, alpha: 4f, amplitude: RouterAmp);
        var merged = Merged(adapter, shared, norm);
        Assert.True(MaxDiff(b.Logits, merged.Logits) > EffectMin);
        var hooked = Adapted(adapter, shared, norm);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(MaxDiff(merged.Logits, hooked.Logits) < ParityTol, $"shared={shared} norm={norm}: {MaxDiff(merged.Logits, hooked.Logits):E2}");
    }

    /// <summary>Sparse, out-of-order routed-expert subsets (slot != index) on several layers: only the targeted experts change, each by ITS OWN factors.</summary>
    [Fact]
    public void SparseOutOfOrderExpertSubsets_MatchMergedWeights()
    {
        var sites = new List<(int, string)>
        {
            (2, "mlp.experts.4.gate_proj"), (2, "mlp.experts.1.up_proj"), (2, "mlp.experts.5.down_proj"),
            (0, "mlp.experts.3.down_proj"), (0, "mlp.experts.0.gate_proj"),
            (3, "mlp.experts.2.up_proj"), (3, "mlp.experts.4.up_proj"), (3, "mlp.experts.1.down_proj"),
        };
        using var adapter = Fx.BuildAdapter("experts", sites, rank: 3, alpha: 6f, amplitude: 0.4f);
        var b = Base(); var merged = Merged(adapter); var hooked = Adapted(adapter);
        Assert.True(MaxDiff(b.Logits, merged.Logits) > EffectMin, "expert adapter barely visible");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        float diff = MaxDiff(merged.Logits, hooked.Logits);
        Assert.True(diff < ParityTol, $"sparse expert subset: {diff:E2}");
    }

    /// <summary>Precondition that makes the router tests discriminating: the router adapter really changes which experts are selected (an application after top-k would not).</summary>
    [Fact]
    public void RouterAdapter_ChangesTheSelectedExperts()
    {
        using var adapter = Fx.BuildAdapter("routers", Fx.RouterSites(), rank: 3, alpha: 6f, amplitude: RouterAmp);
        int flips = SelectionDiffs(Base().Sel, Adapted(adapter).Sel);
        Assert.True(flips >= 3, $"only {flips} selections flipped: the router tests could not tell 'applied before top-k' from 'applied after'");
    }

    /// <summary>The shared gate vector does not touch ITS layer's routing: on the last layer nothing downstream consumes it, so every selection is unchanged.</summary>
    [Fact]
    public void SharedGateAdapter_OnTheLastLayer_DoesNotChangeAnySelection()
    {
        using var adapter = Fx.BuildAdapter("gate", [(Fx.NumLayers - 1, Fx.SharedGateVectorSite)], rank: 3, alpha: 6f, amplitude: GateAmp);
        Assert.Equal(0, SelectionDiffs(Base().Sel, Adapted(adapter).Sel));
    }

    /// <summary>Every site of every kind in one adapter, prefill, and prefill + a KV decode step.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void AllSites_MatchMergedWeights(bool withKv, bool decode)
    {
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(), rank: 2, alpha: 4f, amplitude: 0.12f);
        var b = Base(withKv: withKv, decode: decode); var merged = Merged(adapter, withKv: withKv, decode: decode); var hooked = Adapted(adapter, withKv: withKv, decode: decode);
        Assert.True(MaxDiff(b.Logits, merged.Logits) > EffectMin);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(MaxDiff(merged.Logits, hooked.Logits) < ParityTol * 3, $"all-sites parity {MaxDiff(merged.Logits, hooked.Logits):E2}");
    }

    /// <summary>The same site on two layers gives different answers: a wrong-layer hook cannot hide as 'skip'.</summary>
    [Theory]
    [InlineData("mlp.gate")]
    [InlineData("mlp.shared_expert_gate")]
    [InlineData("mlp.experts.2.down_proj")]
    public void TheSameSiteOnTwoLayers_IsNotInterchangeable(string site)
    {
        using var a = Fx.BuildAdapter("a", [(0, site)], 3, 6f, amplitude: 0.5f);
        using var b = Fx.BuildAdapter("b", [(1, site)], 3, 6f, amplitude: 0.5f);
        Assert.True(MaxDiff(Merged(a).Logits, Merged(b).Logits) > EffectMin);
        Assert.True(MaxDiff(Adapted(a).Logits, Merged(a).Logits) < ParityTol);
        Assert.True(MaxDiff(Adapted(a).Logits, Merged(b).Logits) > EffectMin);
    }

    /// <summary>Zero scale is bit-identical to the base on every MoE site too (nothing added, not even a -0).</summary>
    [Fact]
    public void ZeroScaleAdapter_IsBitIdenticalToTheBase()
    {
        using var zero = Fx.BuildAdapter("zero", Fx.AllSites(), rank: 2, alpha: 0f);
        Assert.Equal(Base().Logits.Select(BitConverter.SingleToInt32Bits), Adapted(zero).Logits.Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>The sites are admitted by the model and by the shared admission surface; a shared site on a model that has no shared expert is refused by name, never dropped.</summary>
    [Fact]
    public void Admission_AcceptsTheSites_AndRefusesSitesTheModelDoesNotHave()
    {
        string path = Path.Combine(_scratch, "adm.safetensors");
        Fx.Build(5).WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var model = TransformerModel.LoadFromSafetensors(sf, Fx.Build(5).Config);
        using var ok = Fx.BuildAdapter("ok", Fx.AllSites(), 2, 4f);
        LoraAdmission.EnsureSupported(model, ok);
        model.RequireAdapterAcceptable(ok);

        string path2 = Path.Combine(_scratch, "adm2.safetensors");
        var noShared = Fx.Build(5, shared: false);
        noShared.WriteTo(path2);
        using var sf2 = SafetensorsFile.Open(path2);
        using var model2 = TransformerModel.LoadFromSafetensors(sf2, noShared.Config);
        foreach (string site in new[] { Fx.SharedGateVectorSite, "mlp.shared_expert.up_proj" })
        {
            using var bad = Fx.BuildAdapter("bad", [(1, site)], 2, 4f);
            var ex = Assert.Throws<LoraNotSupportedException>(() => model2.RequireAdapterAcceptable(bad));
            Assert.Contains(site, ex.Message);
        }
    }

    /// <summary>
    /// A bare dense <c>gate_proj</c> / <c>up_proj</c> / <c>down_proj</c> entry on a MoE layer has no apply site (the MoE branch replaces the dense FFN; HF / llama.cpp name the experts
    /// <c>mlp.experts.{j}.*</c> and the shared expert <c>mlp.shared_expert.*</c>): it used to pass admission and be silently dropped (logit difference exactly 0). It is refused by name, like on CUDA and Vulkan.
    /// </summary>
    [Theory]
    [InlineData("gate_proj", Fx.Hidden, Fx.MoeInter)]
    [InlineData("up_proj", Fx.Hidden, Fx.MoeInter)]
    [InlineData("down_proj", Fx.MoeInter, Fx.Hidden)]
    public void DenseFfnNameOnAMoeLayer_IsRefusedByName_NotSilentlyDropped(string proj, int inDim, int outDim)
    {
        string path = Path.Combine(_scratch, "dense-name.safetensors");
        var fx = Fx.Build(5);
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var model = TransformerModel.LoadFromSafetensors(sf, fx.Config);
        using var adapter = new LoraAdapter("dense-on-moe", 2, 4f, ["fixture"]);
        adapter.AddLayerWeights(1, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)outDim * 2), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(adapter));
        Assert.Contains($"layer 1 '{proj}'", ex.Message);
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, adapter));
    }

    /// <summary>A router factor of the wrong width is rejected before any compute, not read out of bounds.</summary>
    [Fact]
    public void WrongWidthRouterFactor_IsRejectedBeforeCompute()
    {
        string path = Path.Combine(_scratch, "wrong.safetensors");
        var fx = Fx.Build(5);
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var model = TransformerModel.LoadFromSafetensors(sf, fx.Config);
        using var adapter = new LoraAdapter("wrong", 2, 4f, ["fixture"]);
        adapter.AddLayerWeights(1, Fx.RouterSite, new LoraLayerWeights(LoraAdapter.AllocAligned((long)(Fx.NumExperts + 1) * 2), LoraAdapter.AllocAligned(2L * Fx.Hidden), Fx.Hidden, Fx.NumExperts + 1));
        Assert.ThrowsAny<Exception>(() => model.Forward(Tok, Pos, -1, null, adapter));
    }
}
