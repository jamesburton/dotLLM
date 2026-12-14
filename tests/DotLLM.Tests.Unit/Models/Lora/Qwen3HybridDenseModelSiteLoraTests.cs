using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Embedding + LM-head LoRA on the CPU Qwen3.5 dense hybrid host (the Bonsai trunk; #2334). Vocabulary 301, the synthetic F32 fixture; tied and untied checkpoints. The MTP head is deliberately adapter-blind
/// (its API carries no adapter): the trunk verifier carries exactness.
/// </summary>
public sealed unsafe class Qwen3HybridDenseModelSiteLoraTests : ModelSiteLoraHostSuite
{
    protected override int Hidden => SyntheticQwen35HybridDenseMtpGguf.HiddenSize;
    protected override float TableAmp => 0.1f;

    protected override object Build(SiteTables t)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-q35site-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, SyntheticQwen35HybridDenseMtpGguf.Build(withMtp: false, tiedOutput: t.Head is null, vocabOverride: t.Vocab, editTensor: (name, values) => name switch
        {
            "token_embd.weight" => t.Emb,
            "output.weight" => t.Head!,
            _ => values,
        }));
        var gguf = GgufFile.Open(path);
        Owned.Add(new TempFile(path));
        var m = Qwen3HybridDenseTransformerModel.LoadFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), ThreadingConfig.SingleThreaded);
        Owned.Add(m); Owned.Add(gguf);
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (Qwen3HybridDenseTransformerModel)model;
        m.ResetSequenceState();
        using var r = ((IModel)m).Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, r.Shape[0] * r.Shape[1]).ToArray();
    }

    private sealed class TempFile(string path) : IDisposable { public void Dispose() { try { File.Delete(path); } catch (IOException) { } } }
}
