using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>Embedding + LM-head LoRA on the CPU Inkling 2 host (#2334). The embedding delta joins BEFORE the token-embedding norm; the head delta joins before the final softcap (30), so a delta applied after the cap is a different function and the merged oracle catches it.</summary>
public sealed unsafe class Inkling2ModelSiteLoraTests : ModelSiteLoraHostSuite
{
    private static readonly int[] Prompt = [3, 300, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
    protected override int Hidden => Inkling2LoraFixture.Hidden;
    protected override bool SupportsTied => false;   // output.weight is always written
    protected override float TableAmp => 0.5f;
    protected override bool RefusesModelSiteDora => false;   // this host applies DoRA at both model sites (#2515): the refusal test only ever passed when uninitialised factor memory happened to give a non-finite norm

    protected override object Build(SiteTables t)
    {
        var fx = new Inkling2LoraFixture { VocabOverride = t.Vocab };
        Owned.Add(fx);
        fx.Tensors["token_embd.weight"] = ([Hidden, t.Vocab], t.Emb);
        fx.Tensors["output.weight"] = ([Hidden, t.Vocab], t.Head ?? t.Emb);
        var file = GgufFile.Open(fx.WriteGguf(q8: false));
        Owned.Add(file);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var model = Inkling2TransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.SingleThreaded, new Inkling2Options(LoopController: QuantizationType.F32, ConvState: Inkling2ConvStateStorage.F32));
        Owned.Add(model);
        return model;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (Inkling2TransformerModel)model;
        using var st = m.CreateState();
        using var r = m.ForwardWithState(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, st, lastTokenLogitsOnly: false, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray();
    }
}
