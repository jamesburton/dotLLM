using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using DotLLM.Core.Lora;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Core.Models;
using DotLLM.Core.Configuration;
using DotLLM.Tests.Unit.Models.Lfm3;
using DotLLM.Tests.Unit.Models.Lora;

namespace DotLLM.Tests.Unit.Cuda;

internal sealed class TempFileDisposer(string path) : IDisposable { public void Dispose() { try { File.Delete(path); } catch (IOException) { } } }

/// <summary>CUDA LFM3 host (#2332): the tri-hybrid of the CUDA parity tests (hidden 64), vocabulary 301, tied checkpoint unless a head is written.</summary>
public sealed unsafe class CudaLfm3ModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override int Hidden => SyntheticLfm3Gguf.Tiny.Hidden;
    protected override float TableAmp => 0.25f;

    protected override object Build(SiteTables t, string ptx)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-lfm3site-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, SyntheticLfm3Gguf.Build(SyntheticLfm3Gguf.Tiny with { Vocab = t.Vocab, UntiedHead = t.Head is not null }, QuantizationType.F32, edit: (name, values) => name switch
        {
            "token_embd.weight" => t.Emb,
            "output.weight" => t.Head!,
            _ => values,
        }));
        Owned.Add(new TempFileDisposer(path));
        var gguf = GgufFile.Open(path);
        var host = CudaLfm3TransformerModel.LoadFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), 0, ptx);
        Owned.Add(gguf); Owned.Add(host);
        host.LoraTmpBf16Override = false;
        return host;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaLfm3TransformerModel)model;
        m.ResetSequenceState();
        using var kv = m.CreateKvCache(16);
        using var r = m.Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], -1, kv, adapter, null, false);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}

/// <summary>CUDA LFM2-MoE host (#2332): the PackedParity fixture (hidden 32, 5 layers, Q4_0 routed banks) with a vocabulary of 301 and an optional separate head.</summary>
public sealed unsafe class CudaLfm2MoeModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override int Hidden => 32;
    protected override float TableAmp => 0.25f;

    private static byte[] Fixture(SiteTables t)
    {
        var w = new GgufWriter();
        var rng = new Random(1030);
        void Add(string name, int[] shape, bool norm = false)
        {
            int n = shape.Aggregate(1, (x, y) => x * y);
            float[] values = Enumerable.Range(0, n).Select(_ => norm ? 1f : (float)(rng.NextDouble() * 2 - 1) * 0.12f).ToArray();
            if (name == "token_embd.weight") values = t.Emb;
            else if (name == "output.weight") values = t.Head!;
            w.AddTensor(name, shape, (uint)QuantizationType.F32, System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
        }
        void Bank(string name, int[] shape)
        {
            int blocks = shape.Aggregate(1, (x, y) => x * y) / 32;
            byte[] bytes = new byte[blocks * 18];
            rng.NextBytes(bytes);
            for (int i = 0; i < blocks; i++) BitConverter.TryWriteBytes(bytes.AsSpan(i * 18, 2), BitConverter.HalfToInt16Bits((Half)0.012f));
            w.AddTensor(name, shape, (uint)QuantizationType.Q4_0, bytes);
        }
        Add("token_embd.weight", [32, t.Vocab]); Add("token_embd_norm.weight", [32], true);
        for (int l = 0; l < 5; l++)
        {
            string p = $"blk.{l}.";
            Add(p + "attn_norm.weight", [32], true); Add(p + "ffn_norm.weight", [32], true);
            if (l % 2 == 0) { Add(p + "shortconv.in_proj.weight", [32, 96]); Add(p + "shortconv.out_proj.weight", [32, 32]); Add(p + "shortconv.conv.weight", [3, 32]); }
            else { Add(p + "attn_q.weight", [32, 32]); Add(p + "attn_k.weight", [32, 16]); Add(p + "attn_v.weight", [32, 16]); Add(p + "attn_output.weight", [32, 32]); Add(p + "attn_q_norm.weight", [8], true); Add(p + "attn_k_norm.weight", [8], true); }
            if (l <= 1) { Add(p + "ffn_gate.weight", [32, 64]); Add(p + "ffn_up.weight", [32, 64]); Add(p + "ffn_down.weight", [64, 32]); }
            else { Add(p + "ffn_gate_inp.weight", [32, 4]); Add(p + "exp_probs_b.bias", [4]); Bank(p + "ffn_gate_exps.weight", [32, 64, 4]); Bank(p + "ffn_up_exps.weight", [32, 64, 4]); Bank(p + "ffn_down_exps.weight", [64, 32, 4]); }
        }
        if (t.Head is not null) Add("output.weight", [32, t.Vocab]);   // last: the random stream of every other tensor is the same with and without it
        return w.Build();
    }

    protected override object Build(SiteTables t, string ptx)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-lfm2site-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Fixture(t));
        Owned.Add(new TempFileDisposer(path));
        var gguf = GgufFile.Open(path);
        var (m, _) = CudaModelLoader.CreateFromGguf(gguf, DotLLM.Tests.Unit.Vulkan.VulkanLfm2LoraTests.Config with { VocabSize = t.Vocab }, 0, ptx);
        var host = (CudaLfm2MoeTransformerModel)m;
        Owned.Add(gguf); Owned.Add(host);
        host.TrySetAllRowLogitsLimit(8);
        host.LoraTmpBf16Override = false;
        return host;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaLfm2MoeTransformerModel)model;
        m.ResetSequenceState();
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
        m.ResetSequenceState();
        using var kv = m.CreateKvCache(16);
        using var r = m.Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], -1, kv, adapter, null, false);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}

/// <summary>CUDA Qwen4-Exp host (#2332): the tiny reference checkpoint (vocab 100, hidden 64, untied, Reference precision). The head input is the head-mixer output; the host returns every row.</summary>
public sealed unsafe class CudaQwen4ExpModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    private static readonly Qwen4ExpReferenceFixture Fx = Qwen4ExpReferenceFixture.Load("tiny_model.json");
    protected override int V => Fx.Int("vocab");
    protected override int Hidden => 64;
    protected override bool SupportsTied => false;
    protected override float TableAmp => 0.3f;

    protected override object Build(SiteTables t, string ptx)
    {
        string q4ePtx = Q4eCudaEnv.Ptx() ?? throw new SkipException("qwen4exp.ptx not found (rebuild native/ptx)");
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-q4esite-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Qwen4ExpTinyGguf.Build(Fx, editTensor: (name, values) => name switch
        {
            "token_embd.weight" => t.Emb,
            "output.weight" => t.Head ?? t.Emb,
            _ => values,
        }));
        Owned.Add(new TempFileDisposer(path));
        var m = Q4eCudaRig.LoadCuda(path, q4ePtx, CudaQwen4ExpPrecision.Reference, out var g);
        Owned.Add(g); Owned.Add(m);
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaQwen3MoeHybridTransformerModel)model;
        m.ResetSequenceState();
        using var kv = m.CreateKvCache(Fx.Int("seq_len") + 8);
        using var r = ((IModel)m).Forward([1, 20, 7, 99, 4], [0, 1, 2, 3, 4], -1, kv, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}

/// <summary>CUDA Nemotron-H host (#2332): the 8-layer SSM / attention / FFN / MoE fixture of the GPU LoRA suites, vocabulary 301. The embedding delta joins on the host rows; the head on the device logits.</summary>
public sealed unsafe class CudaNemotronHModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override int Hidden => NemotronHLoraGpuFixture.Hidden;
    protected override float TableAmp => 0.45f;
    protected override bool EmbeddingOnHost => true;

    private sealed class Pins(List<nint> ptrs) : IDisposable { public void Dispose() { foreach (nint p in ptrs) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p); } }

    private static nint Pin(List<nint> ptrs, float[] data)
    {
        nint p = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(data.Length * 4), 64);
        data.CopyTo(new Span<float>((void*)p, data.Length));
        ptrs.Add(p);
        return p;
    }

    protected override object Build(SiteTables t, string ptx)
    {
        var fx = new NemotronHLoraGpuFixture();
        Owned.Add(fx);
        var ptrs = new List<nint>();
        Owned.Add(new Pins(ptrs));
        nint emb = Pin(ptrs, t.Emb), head = t.Head is null ? emb : Pin(ptrs, t.Head);
        var m = CudaNemotronHTransformerModel.BuildFromPrebuiltWeights(fx.Config with { VocabSize = t.Vocab }, fx.Layers, fx.OutNorm, head, QuantizationType.F32, t.Vocab, Hidden, emb, QuantizationType.F32,
            deviceId: 0, ptx, new DotLLM.Core.Moe.MoeOffloadOptions { Mode = DotLLM.Core.Moe.MoeOffloadMode.Off });
        Owned.Add(m);
        m.LoraTmpBf16Override = false;
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaNemotronHTransformerModel)model;
        ((IModel)m).ResetSequenceState();
        using var r = ((IModel)m).Forward([3, 300, 7, 299, 1, 4, 9], Enumerable.Range(0, 7).ToArray(), -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}
