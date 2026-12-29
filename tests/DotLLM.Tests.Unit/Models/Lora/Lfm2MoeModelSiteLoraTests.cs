using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Lfm2Moe;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>Embedding + LM-head LoRA on the CPU LFM2-MoE host (#2334). Hidden 32, vocabulary 301. The fixture checkpoint is tied (no output.weight) unless the suite asks for a separate head.</summary>
public sealed unsafe class Lfm2MoeModelSiteLoraTests : ModelSiteLoraHostSuite
{
    protected override int Hidden => 32;
    protected override float TableAmp => 0.25f;

    protected override object Build(SiteTables t)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-lfm2site-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Lfm2LoraTests.Build((name, values) => name switch
        {
            "token_embd.weight" => t.Emb,
            "output.weight" => t.Head!,
            _ => values,
        }, t.Vocab, withHead: t.Head is not null));
        var gguf = GgufFile.Open(path);
        Owned.Add(new TempFile(path));
        var m = Lfm2MoeTransformerModel.LoadFromGguf(gguf, Lfm2LoraTests.ConfigFor(t.Vocab));
        Owned.Add(m); Owned.Add(gguf);
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (Lfm2MoeTransformerModel)model;
        m.ResetSequenceState();
        using var r = ((IModel)m).Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, r.Shape[0] * r.Shape[1]).ToArray();
    }

    private sealed class TempFile(string path) : IDisposable { public void Dispose() { try { File.Delete(path); } catch (IOException) { } } }
}
