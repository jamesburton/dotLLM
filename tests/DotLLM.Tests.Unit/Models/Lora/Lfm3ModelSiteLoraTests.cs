using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Lfm3;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>Embedding + LM-head LoRA on the CPU LFM3 host (#2334). Hidden 32, vocabulary 301; the fixture checkpoint is tied unless a separate head is written.</summary>
public sealed unsafe class Lfm3ModelSiteLoraTests : ModelSiteLoraHostSuite
{
    protected override int Hidden => Lfm3LoraTests.H;
    protected override float TableAmp => 0.25f;

    protected override object Build(SiteTables t)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-lfm3site-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Lfm3LoraTests.Build((name, values) => name switch
        {
            "token_embd.weight" => t.Emb,
            "output.weight" => t.Head!,
            _ => values,
        }, vocab: t.Vocab, withHead: t.Head is not null));
        var gguf = GgufFile.Open(path);
        Owned.Add(new TempFile(path));
        var m = Lfm3TransformerModel.LoadFromGguf(gguf, Lfm3LoraTests.ConfigFor(t.Vocab));
        Owned.Add(m); Owned.Add(gguf);
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (Lfm3TransformerModel)model;
        m.ResetSequenceState();
        using var r = ((IModel)m).Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, r.Shape[0] * r.Shape[1]).ToArray();
    }

    private sealed class TempFile(string path) : IDisposable { public void Dispose() { try { File.Delete(path); } catch (IOException) { } } }
}
