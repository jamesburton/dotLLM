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
/// LoRA on a DeepSeek-style MoE layer with SEVERAL shared experts on the CPU dense MoE host (#2143). The adapter addresses them through the HF module names
/// <c>mlp.shared_experts.{gate,up,down}_proj</c> as ONE fused site per projection of width n*sI: expert k owns output rows [k*sI,(k+1)*sI) of the gate / up factor and input columns
/// [k*sI,(k+1)*sI) of the down factor, so the fused delta equals the per-expert deltas summed.
/// <para>
/// Oracle: the adapter MERGED into the per-expert F32 tensors of an identical model (a second safetensors file; the merge slices the fused delta per expert, no hook code involved), with the
/// expert selections of the hooked and merged forwards asserted identical through <see cref="MoeRoutingProbe"/>. Shapes are non-square and pairwise distinct (see <see cref="Fx"/>). The wrong-slice /
/// wrong-layer / skipped-site mutants are shown to die as substitutions on real data: the merged oracle of the MUTATED adapter must differ from the hooked output.
/// </para>
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe is process-global
public sealed unsafe class TransformerModelMoeMultiSharedLoraTests : IDisposable
{
    private const float ParityTol = 2e-4f, EffectMin = 2e-3f;
    private const int NShared = 3;
    private static readonly int[] Tok = [3, 1, 4, 2, 6, 9], Pos = [0, 1, 2, 3, 4, 5];

    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-multishared-lora-{Guid.NewGuid():N}");

    public TransformerModelMoeMultiSharedLoraTests() => Directory.CreateDirectory(_scratch);

    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    private sealed class Capture : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    private (float[] Logits, List<int[]> Sel) Run(Fx fx, ILoraAdapter? adapter, bool decode)
    {
        string path = Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.safetensors");
        fx.WriteTo(path);
        var cap = new Capture();
        MoeRoutingProbe.Sink = cap;
        try
        {
            using var sf = SafetensorsFile.Open(path);
            using var m = TransformerModel.LoadFromSafetensors(sf, fx.Config);
            using var kv = decode ? new SimpleKvCache(Fx.NumLayers, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen) : null;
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

    private static float MaxDiff(float[] a, float[] b) => TransformerModelMoeRoutingLoraTests.MaxDiff(a, b);

    private (float[] Logits, List<int[]> Sel) Base(int n = NShared, bool decode = false) => Run(Fx.Build(5, true, true, sharedExperts: n), null, decode);
    private (float[] Logits, List<int[]> Sel) Merged(ILoraAdapter ad, int n = NShared, bool decode = false) { var fx = Fx.Build(5, true, true, sharedExperts: n); fx.Merge(ad); return Run(fx, null, decode); }
    private (float[] Logits, List<int[]> Sel) Adapted(ILoraAdapter ad, int n = NShared, bool decode = false) => Run(Fx.Build(5, true, true, sharedExperts: n), ad, decode);

    private static LoraAdapter Adapter(string name, IEnumerable<(int Layer, string Proj)> sites, int n = NShared, float amp = 0.3f, int rank = 3, float alpha = 6f)
        => Fx.BuildAdapter(name, sites, rank, alpha, amplitude: amp, sharedExperts: n);

    public static IEnumerable<object[]> FusedCases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            yield return [l, Fx.FusedGate];
            yield return [l, Fx.FusedUp];
            yield return [l, Fx.FusedDown];
        }
    }

    /// <summary>One fused site on one layer, alone: the hook equals the per-expert merged weights, the expert selections are identical, and the adapter visibly moves the logits.</summary>
    [Theory]
    [MemberData(nameof(FusedCases))]
    public void SingleFusedSite_MatchesPerExpertMergedWeights(int layer, string site)
    {
        var b = Base();
        using var adapter = Adapter($"s-{layer}-{site}", [(layer, site)]);
        var merged = Merged(adapter);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"layer {layer} '{site}': the adapter barely moves the merged logits ({effect:E2}); parity would be vacuous.");
        var hooked = Adapted(adapter);
        Assert.Equal(0, TransformerModelMoeRoutingLoraTests.SelectionDiffs(merged.Sel, hooked.Sel));
        float diff = MaxDiff(merged.Logits, hooked.Logits);
        Assert.True(diff < ParityTol, $"layer {layer} '{site}': hook differs from merged weights by {diff:E2} (effect {effect:E2}).");
    }

    /// <summary>A different expert count (2) exercises another slice width/offset layout.</summary>
    [Fact]
    public void TwoSharedExperts_MatchMergedWeights()
    {
        using var adapter = Adapter("two", AllFused(), n: 2);
        var b = Base(2); var merged = Merged(adapter, 2); var hooked = Adapted(adapter, 2);
        Assert.True(MaxDiff(b.Logits, merged.Logits) > EffectMin);
        Assert.Equal(0, TransformerModelMoeRoutingLoraTests.SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(MaxDiff(merged.Logits, hooked.Logits) < ParityTol * 3, $"{MaxDiff(merged.Logits, hooked.Logits):E2}");
    }

    private static IEnumerable<(int Layer, string Proj)> AllFused()
    {
        for (int l = 0; l < Fx.NumLayers; l++) { yield return (l, Fx.FusedGate); yield return (l, Fx.FusedUp); yield return (l, Fx.FusedDown); }
    }

    /// <summary>Fused shared sites + the router + sparse out-of-order routed experts in one adapter, prefill and prefill + a KV decode step.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FusedSharedRouterAndSparseExperts_Together_MatchMergedWeights(bool decode)
    {
        var sites = new List<(int, string)>(AllFused())
        {
            (1, Fx.RouterSite), (3, Fx.RouterSite),
            (2, "mlp.experts.4.gate_proj"), (2, "mlp.experts.1.up_proj"), (0, "mlp.experts.3.down_proj"), (3, "mlp.experts.2.up_proj"),
        };
        using var adapter = Adapter("mix", sites, amp: 0.25f);
        var b = Base(decode: decode); var merged = Merged(adapter, decode: decode); var hooked = Adapted(adapter, decode: decode);
        Assert.True(MaxDiff(b.Logits, merged.Logits) > EffectMin);
        Assert.Equal(0, TransformerModelMoeRoutingLoraTests.SelectionDiffs(merged.Sel, hooked.Sel));
        float diff = MaxDiff(merged.Logits, hooked.Logits);
        Assert.True(diff < ParityTol * 3, $"mixed parity {diff:E2}");
    }

    /// <summary>
    /// The HF DeepSeek name on a model whose loader already fused the shared experts into ONE expert (n = 1, sI = the total): the plural site is that expert's own projection and must
    /// match the merged singular tensor. (A real DeepSeek-V2/V3 checkpoint loads this way.)
    /// </summary>
    [Fact]
    public void PluralName_OnAnAlreadyFusedSingleSharedExpert_MatchesMergedWeights()
    {
        using var adapter = Adapter("plural-on-one", AllFused(), n: 1);
        var b = Base(1); var merged = Merged(adapter, 1); var hooked = Adapted(adapter, 1);
        Assert.True(MaxDiff(b.Logits, merged.Logits) > EffectMin);
        Assert.Equal(0, TransformerModelMoeRoutingLoraTests.SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(MaxDiff(merged.Logits, hooked.Logits) < ParityTol * 3, $"{MaxDiff(merged.Logits, hooked.Logits):E2}");
    }

    /// <summary>Wrong slice (expert k takes slice k+1 of the fused rows / columns), wrong layer, and a skipped site each visibly break the merged oracle: the parity tests above can fail.</summary>
    [Theory]
    [InlineData(Fx.FusedGate, "rows")]
    [InlineData(Fx.FusedUp, "rows")]
    [InlineData(Fx.FusedDown, "cols")]
    public void WrongSliceMutant_IsCaughtByTheMergedOracle(string site, string axis)
    {
        using var good = Adapter("good", AllFused().Where(s => s.Proj == site), amp: 0.4f);
        // rotate the slices by one expert: the hooked result of the correct adapter is compared with the merged result of the rotated adapter.
        using var rolled = RollAdapter(good, axis);
        var hooked = Adapted(good);
        float dev = MaxDiff(hooked.Logits, Merged(rolled).Logits);
        float effect = MaxDiff(Base().Logits, hooked.Logits);
        Assert.True(dev > 0.2f * effect, $"wrong-slice mutant on '{site}' survives: deviation {dev:E2} vs effect {effect:E2}");
    }

    private static float[] Roll(float[] a, int shift) { var r = new float[a.Length]; for (int i = 0; i < a.Length; i++) r[(i + shift) % a.Length] = a[i]; return r; }

    private static float[] RollColumns(float[] b, int rank, int inDim, int sI)
    {
        var r = new float[b.Length];
        for (int row = 0; row < rank; row++)
            for (int c = 0; c < inDim; c++) r[row * inDim + (c + sI) % inDim] = b[row * inDim + c];
        return r;
    }

    private static LoraAdapter RollAdapter(LoraAdapter src, string axis)
    {
        var dst = new LoraAdapter("rolled", src.Rank, src.Alpha, ["fixture"]);
        foreach (var (layer, proj, _, w) in src.EnumerateWeights()!)
        {
            var a = new float[(long)w.OutputDim * src.Rank]; var b = new float[(long)src.Rank * w.InputDim];
            new ReadOnlySpan<float>((void*)w.AHandle, a.Length).CopyTo(a);
            new ReadOnlySpan<float>((void*)w.BHandle, b.Length).CopyTo(b);
            if (axis == "rows") a = Roll(a, Fx.SharedInter * src.Rank); else b = RollColumns(b, src.Rank, w.InputDim, Fx.SharedInter);
            nint ap = LoraAdapter.AllocAligned(a.Length), bp = LoraAdapter.AllocAligned(b.Length);
            a.CopyTo(new Span<float>((void*)ap, a.Length)); b.CopyTo(new Span<float>((void*)bp, b.Length));
            dst.AddLayerWeights(layer, proj, new LoraLayerWeights(ap, bp, w.InputDim, w.OutputDim));
        }
        return dst;
    }

    /// <summary>The same fused site on two layers gives different answers (a wrong-layer hook cannot hide as 'skip'), and a skipped site is the base model.</summary>
    [Theory]
    [InlineData(Fx.FusedGate)]
    [InlineData(Fx.FusedUp)]
    [InlineData(Fx.FusedDown)]
    public void WrongLayerAndSkipMutants_AreCaughtByTheMergedOracle(string site)
    {
        using var a = Adapter("a", [(0, site)], amp: 0.5f);
        using var b = Adapter("b", [(1, site)], amp: 0.5f);
        Assert.True(MaxDiff(Merged(a).Logits, Merged(b).Logits) > EffectMin);
        Assert.True(MaxDiff(Adapted(a).Logits, Merged(a).Logits) < ParityTol);
        Assert.True(MaxDiff(Adapted(a).Logits, Merged(b).Logits) > EffectMin, "wrong-layer mutant survives");
        Assert.True(MaxDiff(Adapted(a).Logits, Base().Logits) > EffectMin, "skip mutant survives");
    }

    /// <summary>Zero scale is bit-identical to the base on every fused site (nothing added, not even a -0).</summary>
    [Fact]
    public void ZeroScaleAdapter_IsBitIdenticalToTheBase()
    {
        using var zero = Adapter("zero", AllFused(), alpha: 0f);
        Assert.Equal(Base().Logits.Select(BitConverter.SingleToInt32Bits), Adapted(zero).Logits.Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>Admission: the fused sites are accepted on a several-shared layer; the singular names, the gate vector and wrong widths are refused by name, never dropped or partly applied.</summary>
    [Fact]
    public void Admission_AcceptsFusedSites_AndRefusesSingularNamesAndWrongWidths()
    {
        var fx = Fx.Build(5, true, true, sharedExperts: NShared);
        string path = Path.Combine(_scratch, "adm.safetensors");
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var model = TransformerModel.LoadFromSafetensors(sf, fx.Config);
        using var ok = Adapter("ok", AllFused());
        LoraAdmission.EnsureSupported(model, ok);
        model.RequireAdapterAcceptable(ok);
        Assert.True(ok.IsCompatible(fx.Config));

        foreach (string site in new[] { "mlp.shared_expert.up_proj", Fx.SharedGateVectorSite })
        {
            using var bad = Fx.BuildAdapter("bad", [(1, site)], 2, 4f);
            var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(bad));
            Assert.Contains(site, ex.Message);
        }

        // a factor sized for 2 shared experts on a 3-expert layer is refused AT ADMISSION (a 400 lora_not_supported, never a mid-request failure)
        using var wrong = Adapter("wrong", [(1, Fx.FusedGate)], n: 2);
        Assert.False(wrong.IsCompatible(fx.Config));
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(wrong));
        // a width-sI factor (the single fused expert's width) passes the config-level IsCompatible (the fused-total convention) but not the LOADED layer's 3 x sI: admission refuses it too
        foreach (string site in new[] { Fx.FusedGate, Fx.FusedUp, Fx.FusedDown })
        {
            using var narrow = Adapter("narrow", [(1, site)], n: 1);
            Assert.True(narrow.IsCompatible(fx.Config));
            var nex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(narrow));
            Assert.Contains(site, nex.Message);
            Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, narrow));
        }

        // and a model without any shared expert refuses the fused sites by name
        var none = Fx.Build(5, shared: false);
        string path2 = Path.Combine(_scratch, "adm2.safetensors");
        none.WriteTo(path2);
        using var sf2 = SafetensorsFile.Open(path2);
        using var model2 = TransformerModel.LoadFromSafetensors(sf2, none.Config);
        using var noSh = Adapter("nosh", [(1, Fx.FusedUp)], n: 1);
        var ex2 = Assert.Throws<LoraNotSupportedException>(() => model2.RequireAdapterAcceptable(noSh));
        Assert.Contains(Fx.FusedUp, ex2.Message);
    }

    /// <summary>
    /// HF / GGUF DeepSeek configs carry the fused TOTAL width as <c>SharedExpertIntermediateSize</c> (the loader makes ONE fused shared expert) with n &gt; 1: a fused site of that total width,
    /// and the single-expert names of the same width, pass the shape check (the loaded layer then decides which name it serves); a width matching neither convention does not.
    /// </summary>
    [Fact]
    public void ShapeCheck_AcceptsTheFusedTotalWidthConvention()
    {
        var cfg = Fx.Build(5, true, true, sharedExperts: 1).Config;
        cfg = cfg with { Moe = cfg.Moe! with { NumSharedExperts = 2, SharedExpertIntermediateSize = 2 * Fx.SharedInter } };   // 2 shared experts fused on disk: total width 40
        using var fusedTotal = Fx.BuildAdapter("total", [(1, Fx.FusedGate), (1, Fx.FusedUp), (1, Fx.FusedDown)], 2, 4f, sharedExperts: 2);
        Assert.True(fusedTotal.IsCompatible(cfg));
        using var wrong = Fx.BuildAdapter("wrong", [(1, Fx.FusedGate)], 2, 4f, sharedExperts: 3);
        Assert.False(wrong.IsCompatible(cfg));
    }

    /// <summary>On a one-shared-expert layer both spellings of the SAME projection (mlp.shared_expert.X and mlp.shared_experts.X) would stack two deltas on one weight: refused by name; either alone is admitted.</summary>
    [Theory]
    [InlineData("up_proj")]
    [InlineData("gate_proj")]
    [InlineData("down_proj")]
    public void BothSpellingsOfTheSameSharedProjection_AreRefused(string kind)
    {
        var fx = Fx.Build(5, true, true, sharedExperts: 1);
        string path = Path.Combine(_scratch, $"both-{kind}.safetensors"); fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var model = TransformerModel.LoadFromSafetensors(sf, fx.Config);
        string singular = $"mlp.shared_expert.{kind}", plural = $"mlp.shared_experts.{kind}";
        using var one = Fx.BuildAdapter("one", [(1, singular)], 2, 4f);
        model.RequireAdapterAcceptable(one);
        using var other = Fx.BuildAdapter("other", [(1, plural)], 2, 4f, sharedExperts: 1);
        model.RequireAdapterAcceptable(other);
        using var both = Fx.BuildAdapter("both", [(1, singular), (1, plural)], 2, 4f, sharedExperts: 1);
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(both));
        Assert.Contains(singular, ex.Message); Assert.Contains(plural, ex.Message);
        // different layers are different weights: both spellings on different layers are fine
        using var apart = Fx.BuildAdapter("apart", [(1, singular), (2, plural)], 2, 4f, sharedExperts: 1);
        model.RequireAdapterAcceptable(apart);
    }
}
