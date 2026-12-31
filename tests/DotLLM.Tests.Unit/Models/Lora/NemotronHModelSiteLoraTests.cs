using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using Xunit;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Architectures;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>Embedding + LM-head LoRA on the CPU Nemotron-H host (#2334). Hidden 64, vocabulary 301, the 8-layer hybrid fixture of the GPU suites (SSM / attention / FFN / MoE). A tied checkpoint aliases the head onto the lookup table's pointer.</summary>
public sealed unsafe class NemotronHModelSiteLoraTests : ModelSiteLoraHostSuite
{
    private static readonly int[] Prompt = [3, 300, 7, 299, 1, 4, 9];
    protected override int Hidden => NemotronHLoraGpuFixture.Hidden;
    protected override float TableAmp => 0.45f;
    protected override bool RefusesModelSiteDora => false;   // the CPU host applies DoRA at both sites (#2375): the DoRA tests below replace the refusal test

    private sealed class Pins(List<nint> ptrs) : IDisposable { public void Dispose() { foreach (nint p in ptrs) NativeMemory.AlignedFree((void*)p); } }

    private static nint Pin(List<nint> ptrs, float[] data)
    {
        nint p = (nint)NativeMemory.AlignedAlloc((nuint)(data.Length * 4), 64);
        data.CopyTo(new Span<float>((void*)p, data.Length));
        ptrs.Add(p);
        return p;
    }

    protected override object Build(SiteTables t)
    {
        var fx = new NemotronHLoraGpuFixture();
        Owned.Add(fx);
        var ptrs = new List<nint>();
        Owned.Add(new Pins(ptrs));
        nint emb = Pin(ptrs, t.Emb), head = t.Head is null ? emb : Pin(ptrs, t.Head);
        var m = NemotronHTransformerModel.BuildFromPrebuiltWeights(fx.Config with { VocabSize = t.Vocab }, fx.Layers, fx.OutNorm, emb, QuantizationType.F32, head, QuantizationType.F32, t.Vocab, Hidden);
        Owned.Add(m);
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (NemotronHTransformerModel)model;
        ((IModel)m).ResetSequenceState();
        using var r = ((IModel)m).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, r.Shape[0] * r.Shape[1]).ToArray();
    }

    private float[] EmbT => ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 11);
    private float[] HeadT => ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 12);

    /// <summary>DoRA at both model sites on the Nemotron-H host (#2375) against the merged-DoRA tables (double, independent of the kernels), with the g-dropped mutant and a plain-LoRA substitution.</summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void DoraAtTheModelSites_MatchesTheMergedDoraWeights_AndTheMutantsDie(bool embed, bool head)
    {
        using var kit = new ModelSiteLoraKit(V, Hidden, embed, head, dora: true);
        float[] mergedEmb = embed ? kit.DoraMergeEmbedding(EmbT, V, Hidden, halfG: true) : EmbT, mergedHead = head ? kit.DoraMergeHead(HeadT, V, Hidden, halfG: true) : HeadT;
        float[] expected = Run(Build(new SiteTables(V, mergedEmb, mergedHead)), null);
        object rt = Build(new SiteTables(V, EmbT, HeadT));
        float[] baseline = Run(rt, null), actual = Run(rt, kit.Adapter);
        float tol = 2e-3f * Math.Max(1f, ModelSiteLoraKit.Peak(expected));   // g is stored F16
        Assert.True(ModelSiteLoraKit.Worst(expected, baseline) > 20 * tol, "fixture: DoRA must move the logits");
        float err = ModelSiteLoraKit.Worst(expected, actual);
        Assert.True(err <= tol, $"DoRA runtime vs merged: {err:E3} > {tol:E2}");
        float[] noG = ModelSiteLoraKit.WithMutant(ModelSiteLora.SiteMutant.DropDoraScale, () => Run(rt, kit.Adapter));
        Assert.True(ModelSiteLoraKit.Worst(expected, noG) > 20 * tol, $"DropDoraScale mutant survived: {ModelSiteLoraKit.Worst(expected, noG):E3}");
        float[] plain = Run(Build(new SiteTables(V, ModelSiteLoraKit.Merge(EmbT, kit.EmbDelta), ModelSiteLoraKit.Merge(HeadT, kit.HeadDelta))), null);
        Assert.True(ModelSiteLoraKit.Worst(expected, plain) > 20 * tol, "fixture: DoRA and plain LoRA must differ");
    }
}
