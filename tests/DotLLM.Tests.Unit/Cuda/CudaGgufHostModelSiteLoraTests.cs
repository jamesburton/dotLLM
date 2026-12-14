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
        var (m, _) = CudaModelLoader.CreateFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), 0, ptx);
        Owned.Add(gguf);
        var host = (CudaLfm3TransformerModel)m;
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
        var (m, _) = CudaModelLoader.CreateFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), 0, ptx);
        Owned.Add(gguf);
        var host = (CudaLfm2MoeTransformerModel)m;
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

/// <summary>CUDA Olala host (#2332): the embedding delta joins BEFORE the per-row L2 normalisation, the head delta reads the final residual rows; BF16 activations, so a looser tolerance; no tied checkpoint.</summary>
public sealed unsafe class CudaOlalaModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override int Hidden => DotLLM.Tests.Unit.Models.Architectures.OlalaLoraFixture.Hidden;
    protected override bool SupportsTied => false;   // Olala GGUFs always carry output.weight
    protected override float RelTol => 3e-2f;        // BF16 residual stream
    protected override IEnumerable<string> InertMutants => ["EmbeddingWrongToken", "EmbeddingRowMajor", "DropEmbedding", "DropHead", "HeadWrongARank", "ScaleIgnored", "ApplyTwice"];   // Olala has its own kernels and mutants (CudaOlalaLoraMutant), covered by Olala_OwnMutants_AreCaught

    protected override object Build(SiteTables t, string ptx)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-olalasite-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        DotLLM.Tests.Unit.Models.Architectures.OlalaLoraFixture.WriteGguf(path, null, t);
        Owned.Add(new TempFileDisposer(path));
        var gguf = GgufFile.Open(path);
        var host = CudaOlalaTransformerModel.LoadFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), 0, ptx);
        Owned.Add(gguf); Owned.Add(host);
        return host;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaOlalaTransformerModel)model;
        int[] p = DotLLM.Tests.Unit.Models.Architectures.OlalaLoraFixture.Prompt;
        using var r = m.Forward(p, Enumerable.Range(0, p.Length).ToArray(), -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }

    /// <summary>Olala applies its own kernels, so its own mutants: every wrong implementation must move the logits away from the merged oracle (and the unmutated run must not).</summary>
    [SkippableFact]
    public void Olala_OwnMutants_AreCaught()
    {
        string ptx = Ready();
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true);
        float[] emb = ModelSiteLoraKit.RandomTable(V, Hidden, 0.4f, 11), head = ModelSiteLoraKit.RandomTable(V, Hidden, 0.4f, 12);
        var expected = Run(Track(Build(new SiteTables(V, ModelSiteLoraKit.Merge(emb, kit.EmbDelta), ModelSiteLoraKit.Merge(head, kit.HeadDelta)), ptx)), null);
        var host = (CudaOlalaTransformerModel)Track(Build(new SiteTables(V, emb, head), ptx));
        float tol = RelTol * Math.Max(1f, ModelSiteLoraKit.Peak(expected));
        float good = ModelSiteLoraKit.Worst(expected, Run(host, kit.Adapter));
        Assert.True(good <= tol, $"unmutated {good:E3} > {tol:E2}");
        foreach (var m in new[] { CudaOlalaLoraMutant.SkipEmbedding, CudaOlalaLoraMutant.SkipHead, CudaOlalaLoraMutant.EmbeddingWrongToken, CudaOlalaLoraMutant.EmbeddingRowMajor, CudaOlalaLoraMutant.ApplyTwice })
        {
            host.LoraMutant = m;
            float err = ModelSiteLoraKit.Worst(expected, Run(host, kit.Adapter));
            host.LoraMutant = CudaOlalaLoraMutant.None;
            Console.WriteLine($"Olala mutant {m}: deviates {err:E3} (tolerance {tol:E2}, unmutated {good:E3})");
            Assert.True(err > 5 * tol, $"Olala mutant {m} survived: deviates only {err:E2} (tolerance {tol:E2})");
        }
    }
}
