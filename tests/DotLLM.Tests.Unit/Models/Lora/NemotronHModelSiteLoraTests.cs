using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Architectures;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>Embedding + LM-head LoRA on the CPU Nemotron-H host (#2334). Hidden 64, vocabulary 301, the 8-layer hybrid fixture of the GPU suites (SSM / attention / FFN / MoE). A tied checkpoint aliases the head onto the lookup table's pointer.</summary>
public sealed unsafe class NemotronHModelSiteLoraTests : ModelSiteLoraHostSuite
{
    private static readonly int[] Prompt = [3, 300, 7, 299, 1, 4, 9];
    protected override int Hidden => NemotronHLoraGpuFixture.Hidden;
    protected override float TableAmp => 0.45f;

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
}
