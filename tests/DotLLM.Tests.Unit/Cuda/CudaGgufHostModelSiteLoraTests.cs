using Xunit;
using DotLLM.Core.Lora;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Core.Models;
using DotLLM.Tests.Unit.Models.Lfm3;
using DotLLM.Tests.Unit.Models.Lora;

namespace DotLLM.Tests.Unit.Cuda;

internal sealed class TempFileDisposer(string path) : IDisposable { public void Dispose() { try { File.Delete(path); } catch (IOException) { } } }

/// <summary>CUDA LFM3 host (#2332): hidden 32, vocabulary 301, tied checkpoint unless a head is written.</summary>
public sealed unsafe class CudaLfm3ModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override int Hidden => Lfm3LoraTests.H;
    protected override float TableAmp => 0.25f;

    protected override object Build(SiteTables t, string ptx)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-lfm3site-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Lfm3LoraTests.Build((name, values) => name switch { "token_embd.weight" => t.Emb, "output.weight" => t.Head!, _ => values }, vocab: t.Vocab, withHead: t.Head is not null));
        Owned.Add(new TempFileDisposer(path));
        var gguf = GgufFile.Open(path);
        var host = CudaLfm3TransformerModel.LoadFromGguf(gguf, Lfm3LoraTests.ConfigFor(t.Vocab), 0, ptx);
        Owned.Add(gguf);
        Owned.Add(host);
        host.LoraTmpBf16Override = false;
        return host;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaLfm3TransformerModel)model;
        using var kv = m.CreateKvCache(16);
        using var r = m.Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], -1, kv, adapter, null, false);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}

/// <summary>CUDA LFM2-MoE host (#2332): hidden 32, vocabulary 301, tied checkpoint unless a head is written.</summary>
public sealed unsafe class CudaLfm2MoeModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override int Hidden => 32;
    protected override float TableAmp => 0.25f;

    protected override object Build(SiteTables t, string ptx)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-lfm2site-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, DotLLM.Tests.Unit.Models.Lfm2Moe.Lfm2LoraTests.Build((name, values) => name switch { "token_embd.weight" => t.Emb, "output.weight" => t.Head!, _ => values }, t.Vocab, withHead: t.Head is not null));
        Owned.Add(new TempFileDisposer(path));
        var gguf = GgufFile.Open(path);
        var host = CudaLfm2MoeTransformerModel.LoadFromGguf(gguf, DotLLM.Tests.Unit.Models.Lfm2Moe.Lfm2LoraTests.ConfigFor(t.Vocab), 0, ptx);
        Owned.Add(gguf);
        Owned.Add(host);
        host.LoraTmpBf16Override = false;
        return host;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaLfm2MoeTransformerModel)model;
        using var kv = m.CreateKvCache(16);
        using var r = ((IModel)m).Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], -1, kv, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}

/// <summary>CUDA Qwen3.5 dense hybrid host (the Bonsai trunk; #2332): vocabulary 301, the synthetic F32 fixture, tied and untied checkpoints. The embedding delta is added to the host rows, the head delta on the device.</summary>
public sealed unsafe class CudaQwen3HybridDenseModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override bool EmbeddingOnHost => true;
    protected override int Hidden => DotLLM.Models.Gguf.SyntheticQwen35HybridDenseMtpGguf.HiddenSize;
    protected override float TableAmp => 0.1f;

    protected override object Build(SiteTables t, string ptx)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-q35site-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, SyntheticQwen35HybridDenseMtpGguf.Build(withMtp: false, tiedOutput: t.Head is null, vocabOverride: t.Vocab, editTensor: (name, values) => name switch
        {
            "token_embd.weight" => t.Emb,
            "output.weight" => t.Head!,
            _ => values,
        }));
        Owned.Add(new TempFileDisposer(path));
        var gguf = GgufFile.Open(path);
        var host = CudaQwen3HybridDenseTransformerModel.LoadFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), 0, ptx);
        Owned.Add(gguf); Owned.Add(host);
        host.LoraTmpBf16Override = false;
        return host;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaQwen3HybridDenseTransformerModel)model;
        using var kv = m.CreateKvCache(16);
        using var r = m.Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], -1, kv, adapter, null, false);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}
