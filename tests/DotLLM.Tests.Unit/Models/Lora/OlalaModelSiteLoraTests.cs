using DotLLM.Models;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Core.Lora;
using DotLLM.Tests.Unit.Models.Architectures;
using F = DotLLM.Tests.Unit.Models.Architectures.OlalaLoraFixture;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>Embedding + LM-head LoRA on the CPU Olala host (#2334). The embedding delta joins BEFORE the per-row L2 normalisation, the head delta reads the final residual rows.</summary>
public sealed unsafe class OlalaModelSiteLoraTests : ModelSiteLoraHostSuite
{
    protected override int Hidden => F.Hidden;
    protected override bool SupportsTied => false;   // Olala GGUFs always carry output.weight

    protected override object Build(SiteTables t)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-olalasite-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        F.WriteGguf(path, null, t);
        var gguf = GgufFile.Open(path);
        Owned.Add(gguf);
        Owned.Add(new TempFile(path));
        var m = (OlalaTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata));
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (OlalaTransformerModel)model;
        m.ResetSequenceState();
        using var r = ((IModel)m).Forward(F.Prompt, Enumerable.Range(0, F.Prompt.Length).ToArray(), -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }

    private sealed class TempFile(string path) : IDisposable { public void Dispose() { try { File.Delete(path); } catch (IOException) { } } }
}
