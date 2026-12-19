using DotLLM.Engine.KvCache;
using DotLLM.Cpu.Kernels;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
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
    protected override bool ValidatesLayerSites => true;   // #2401
    protected override bool SupportsDora => true;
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
    protected override bool ValidatesLayerSites => true;   // #2401
    protected override bool SupportsDora => true;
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
    protected override bool SupportsDora => true;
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
    protected override bool ValidatesLayerSites => true;   // #2401
    protected override bool SupportsDora => true;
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
    protected override bool ValidatesLayerSites => true;   // #2401
    protected override bool SupportsDora => true;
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

/// <summary>CUDA Mamba-3 host (#2344, #2332), SISO shape (hidden 7): the fixture checkpoint written with vocabulary-301 tables (the CPU suite swaps handles after loading; the CUDA loader reads the file itself). The head always reads a separate tensor, so no tied case.</summary>
public unsafe class CudaMamba3SisoModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override bool ValidatesLayerSites => true;   // #2401
    protected override bool SupportsDora => true;
    protected virtual bool Mimo => false;
    protected override float RelTol => 1e-3f;   // the 7-wide / 6-wide hidden gives small logits: the measured runtime-vs-merged error is 5e-5, the smallest effect 4e-2
    protected override int Hidden => Mamba3LoraFixture.S(Mimo).Hidden;
    protected override bool SupportsTied => false;
    protected override float TableAmp => 0.5f;

    private static void Ramp(SafetensorsFixtureBuilder b, string name, int[] shape, float amp, int seed)
    {
        long n = 1; foreach (int d in shape) n *= d;
        var v = new float[n];
        for (long i = 0; i < n; i++) v[i] = amp * MathF.Cos(0.61803398875f * (i + 1) + seed * 0.37f);
        b.AddFloat32(name, shape, v);
    }

    /// <summary>The fixture's checkpoint with the lookup table and head replaced (same layer tensors, same ramps as <see cref="Mamba3LoraFixture.WriteFixture"/>).</summary>
    private static void Write(Mamba3LoraFixture.Shape s, string path, SiteTables t)
    {
        var b = new SafetensorsFixtureBuilder();
        int r = s.Mimo ? s.MimoRank : 1;
        b.AddFloat32(Mamba3TensorMapping.TokenEmbedding, [t.Vocab, s.Hidden], t.Emb);
        Ramp(b, Mamba3TensorMapping.FinalNorm, [s.Hidden], 0.5f, 1);
        b.AddFloat32(Mamba3TensorMapping.LmHead, [t.Vocab, s.Hidden], t.Head ?? t.Emb);
        for (int i = 0; i < Mamba3LoraFixture.Layers; i++)
        {
            int sb = 10 * (i + 1);
            Ramp(b, Mamba3TensorMapping.LayerNorm(i), [s.Hidden], 0.5f, sb);
            Ramp(b, Mamba3TensorMapping.InProj(i), [s.InProj, s.Hidden], 0.1f, sb + 1);
            Ramp(b, Mamba3TensorMapping.OutProj(i), [s.Hidden, s.DInner], 1.0f, sb + 2);
            Ramp(b, Mamba3TensorMapping.BNorm(i), [s.State], 0.5f, sb + 3);
            Ramp(b, Mamba3TensorMapping.CNorm(i), [s.State], 0.5f, sb + 4);
            Ramp(b, Mamba3TensorMapping.BBias(i), [s.Heads, r, s.State], 0.02f, sb + 5);
            Ramp(b, Mamba3TensorMapping.CBias(i), [s.Heads, r, s.State], 0.02f, sb + 6);
            Ramp(b, Mamba3TensorMapping.D(i), [s.Heads], 0.1f, sb + 7);
            Ramp(b, Mamba3TensorMapping.DtBias(i), [s.Heads], 0.02f, sb + 8);
            if (s.Mimo)
            {
                Ramp(b, Mamba3TensorMapping.MimoX(i), [s.Heads, s.MimoRank, s.HeadDim], 1.0f, sb + 9);
                Ramp(b, Mamba3TensorMapping.MimoZ(i), [s.Heads, s.MimoRank, s.HeadDim], 1.0f, sb + 10);
                Ramp(b, Mamba3TensorMapping.MimoO(i), [s.Heads, s.MimoRank, s.HeadDim], 1.0f, sb + 11);
            }
        }
        b.WriteTo(path);
    }

    protected override object Build(SiteTables t, string ptx)
    {
        var s = Mamba3LoraFixture.S(Mimo);
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-m3site-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        Write(s, path, t);
        Owned.Add(new TempFileDisposer(path));
        var sf = SafetensorsFile.Open(path);
        Owned.Add(sf);
        var m = CudaMamba3TransformerModel.LoadFromSafetensors(sf, Mamba3LoraFixture.Config(s) with { VocabSize = t.Vocab }, 0, ptx);
        Owned.Add(m);
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaMamba3TransformerModel)model;
        int[] prompt = [3, 300, 7, 2, 299, 1, 4];
        using var r = ((IModel)m).Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}

/// <summary>CUDA Mamba-3 host, MIMO shape (hidden 6).</summary>
public sealed class CudaMamba3MimoModelSiteLoraTests : CudaMamba3SisoModelSiteLoraTests
{
    protected override bool Mimo => true;
}

/// <summary>
/// CUDA Olala host (#2332): <c>SyntheticOlalaGguf</c> (hidden 64, BF16 weights, every row block aligned) with the lookup and head tables rewritten to F32 vocabulary-301 tables. The device kernels here are Olala's own
/// (<c>olala_lora_embed_gather</c>, <c>olala_lora_a_apply_f32y</c>), so the shared <see cref="CudaModelSiteLora.Mutant"/> seam is inert and the host's own <c>CudaOlalaLoraMutant</c> arms run instead.
/// </summary>
public unsafe class CudaOlalaModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override bool ValidatesLayerSites => true;   // #2401
    protected override int Hidden => SyntheticOlalaGguf.Hidden;
    protected override bool SupportsTied => false;   // Olala GGUFs always carry output.weight
    protected override bool SupportsDora => true;
    protected override bool DoraMutantsAreHostOwned => true;
    protected override float TableAmp => 0.5f;
    /// <summary>The F32-activation control arm (<c>olala_f32act.ptx</c>) gates the LOGIC at float-rounding level; the shipped BF16 arm is checked by <see cref="Bf16_ShippedArm_IsCloserToTheMergedOracleThanToTheBase"/> (a random 5-layer network amplifies BF16 rounding).</summary>
    private bool _f32Control = true;
    private bool F32Control => _f32Control;
    protected override float RelTol => 3e-3f;
    protected override IEnumerable<string> InertMutants => Enum.GetNames<CudaModelSiteLora.Mutant>();

    private static void CopyMeta(GgufWriter w, string key, GgufMetadataValue v)
    {
        switch (v.Value)
        {
            case string s: w.AddString(key, s); break;
            case uint u: w.AddUInt32(key, u); break;
            case int i: w.AddInt32(key, i); break;
            case ushort us: w.AddUInt16(key, us); break;
            case float f: w.AddFloat32(key, f); break;
            case bool b: w.AddBool(key, b); break;
            case string[] sa: w.AddStringArray(key, sa); break;
            case float[] fa: w.AddFloat32Array(key, fa); break;
            case int[] ia: w.AddInt32Array(key, ia); break;
            case bool[] ba: w.AddBoolArray(key, ba); break;
            case ulong[] ua: w.AddUInt64Array(key, ua); break;
            case ulong ul: w.AddMetadata(key, GgufValueType.UInt64, bw => bw.Write(ul)); break;
            default: throw new NotSupportedException($"metadata {key}: {v.Value?.GetType().Name}");
        }
    }

    private static long Pad32(long n) => (n + 31) / 32 * 32;

    private static byte[] Rewrite(byte[] baseBytes, SiteTables t)
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-olalabase-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(tmp, baseBytes);
        try
        {
            using var src = GgufFile.Open(tmp);
            var gw = new GgufWriter();
            foreach (string key in src.Metadata.Keys.OrderBy(k => k, StringComparer.Ordinal))
            {
                if (key == "general.alignment") continue;
                src.Metadata.TryGetValue(key, out var v);
                if (key == "tokenizer.ggml.tokens") { gw.AddStringArray(key, Enumerable.Range(0, t.Vocab).Select(i => $"t{i}").ToArray()); continue; }
                CopyMeta(gw, key, v);
            }
            foreach (var d in src.TensorsByName.Values)
            {
                var dims = new int[d.Shape.Rank];
                for (int i = 0; i < dims.Length; i++) dims[i] = (int)d.Shape[i];
                float[]? repl = d.Name == "token_embd.weight" ? t.Emb : d.Name == "output.weight" ? (t.Head ?? t.Emb) : null;
                if (repl is not null)
                {
                    dims = [Hidden_, t.Vocab];
                    var bytes = new byte[Pad32(repl.Length * 4L)];
                    Buffer.BlockCopy(repl, 0, bytes, 0, repl.Length * 4);
                    gw.AddTensor(d.Name, dims, (uint)QuantizationType.F32, bytes);
                    continue;
                }
                long rows = 1;
                for (int i = 1; i < d.Shape.Rank; i++) rows *= d.Shape[i];
                long n = Dequantize.RowByteSize(d.Shape[0], d.QuantizationType) * rows;
                var raw = new byte[Pad32(n)];
                System.Runtime.InteropServices.Marshal.Copy(src.TensorDataPointer(d), raw, 0, (int)n);
                gw.AddTensor(d.Name, dims, (uint)(int)d.QuantizationType, raw);
            }
            return gw.Build();
        }
        finally { try { File.Delete(tmp); } catch (IOException) { } }
    }

    private const int Hidden_ = SyntheticOlalaGguf.Hidden;

    protected override object Build(SiteTables t, string ptx)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-olalasite-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Rewrite(SyntheticOlalaGguf.Build(), t));
        Owned.Add(new TempFileDisposer(path));
        var gguf = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var host = F32Control ? CudaOlalaTransformerModel.LoadF32ActivationControl(gguf, cfg, 0, ptx) : CudaOlalaTransformerModel.LoadFromGguf(gguf, cfg, 0, ptx);
        Owned.Add(gguf); Owned.Add(host);
        return host;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaOlalaTransformerModel)model;
        m.ResetSequenceState();
        int[] prompt = [3, 300, 7, 299, 1, 4, 9];
        using var r = ((IModel)m).Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }

    [SkippableFact]
    public void Olala_OwnMutants_AreCaught()
    {
        string ptx = Ready();
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true);
        float[] expected = Run(B(ptx, ModelSiteLoraKit.Merge(ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 11), kit.EmbDelta), ModelSiteLoraKit.Merge(ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 12), kit.HeadDelta)), null);
        var host = (CudaOlalaTransformerModel)B(ptx, ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 11), ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 12));
        float tol = RelTol * Math.Max(1f, ModelSiteLoraKit.Peak(expected));
        Assert.True(ModelSiteLoraKit.Worst(expected, Run(host, kit.Adapter)) <= tol, "unmutated run is out of tolerance");
        foreach (var mutant in new[] { CudaOlalaLoraMutant.SkipEmbedding, CudaOlalaLoraMutant.SkipHead, CudaOlalaLoraMutant.EmbeddingWrongToken, CudaOlalaLoraMutant.EmbeddingRowMajor, CudaOlalaLoraMutant.ApplyTwice, CudaOlalaLoraMutant.DropScale, CudaOlalaLoraMutant.RankOffByOne })
        {
            host.LoraMutant = mutant;
            float err;
            try { err = ModelSiteLoraKit.Worst(expected, Run(host, kit.Adapter)); }
            finally { host.LoraMutant = CudaOlalaLoraMutant.None; }
            Console.WriteLine($"CudaOlalaModelSiteLoraTests own mutant {mutant}: deviates {err:E3} (tolerance {tol:E2})");
            Assert.True(err > 20 * tol, $"Olala mutant {mutant} survived: deviates only {err:E2} (tolerance {tol:E2})");
        }
    }

    [SkippableFact]
    public void Olala_DoraOwnMutants_AreCaught()
    {
        string ptx = Ready();
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true, dora: true);
        float[] emb = ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 11), head = ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 12);
        float[] expected = Run(B(ptx, kit.DoraMergeEmbedding(emb, V, Hidden), kit.DoraMergeHead(head, V, Hidden)), null);
        var host = (CudaOlalaTransformerModel)B(ptx, emb, head);
        float tol = RelTol * Math.Max(1f, ModelSiteLoraKit.Peak(expected));
        Assert.True(ModelSiteLoraKit.Worst(expected, Run(host, kit.Adapter)) <= tol, "unmutated DoRA run is out of tolerance");
        foreach (var mutant in new[] { CudaOlalaLoraMutant.DropDoraScale, CudaOlalaLoraMutant.DoraShiftedG, CudaOlalaLoraMutant.DoraReversedG })
        {
            host.LoraMutant = mutant;
            float err;
            try { err = ModelSiteLoraKit.Worst(expected, Run(host, kit.Adapter)); }
            finally { host.LoraMutant = CudaOlalaLoraMutant.None; }
            Console.WriteLine($"CudaOlalaModelSiteLoraTests DoRA own mutant {mutant}: deviates {err:E3} (tolerance {tol:E2})");
            Assert.True(err > 20 * tol, $"Olala DoRA mutant {mutant} survived: deviates only {err:E2} (tolerance {tol:E2})");
        }
    }

    [SkippableFact]
    public void Bf16_ShippedArm_IsCloserToTheMergedOracleThanToTheBase()
    {
        string ptx = Ready();
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true);
        float[] emb = ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 11), head = ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 12);
        _f32Control = false;
        {
            float[] expected = Run(B(ptx, ModelSiteLoraKit.Merge(emb, kit.EmbDelta), ModelSiteLoraKit.Merge(head, kit.HeadDelta)), null);
            object m = B(ptx, emb, head);
            float[] baseline = Run(m, null), actual = Run(m, kit.Adapter);
            float toBase = ModelSiteLoraKit.Worst(expected, baseline), toOracle = ModelSiteLoraKit.Worst(expected, actual);
            Console.WriteLine($"CudaOlalaModelSiteLoraTests BF16 shipped arm: effect {toBase:E3}, runtime-vs-merged {toOracle:E3}");
            Assert.True(toOracle < 0.8f * toBase, $"BF16 arm: the adapter run ({toOracle:E3} from the merged oracle) is not closer than the base ({toBase:E3})");
        }
    }
}

/// <summary>CUDA Qwen3.5 / 3.6 MoE hybrid host (#2332): the CPU suite's fixture (hidden 32, 4 layers, 5 experts) with vocabulary-301 tables; the head reads a separate pointer (or the lookup table's when tied).</summary>
public sealed unsafe class CudaQwen3MoeHybridModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override bool SupportsDora => true;
    protected override int Hidden => Qwen3MoeHybridLoraFixture.Hidden;
    protected override float TableAmp => 0.2f;

    private sealed class Pins(List<nint> ptrs) : IDisposable { public void Dispose() { foreach (nint p in ptrs) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p); } }

    private static nint Pin(List<nint> ptrs, float[] data)
    {
        nint p = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(data.Length * 4), 64);
        data.CopyTo(new Span<float>((void*)p, data.Length));
        ptrs.Add(p);
        return p;
    }

    private sealed class Holder(CudaQwen3MoeHybridTransformerModel model, ModelConfig cfg) : IDisposable
    {
        public CudaQwen3MoeHybridTransformerModel Model { get; } = model;
        public ModelConfig Config { get; } = cfg;
        public void Dispose() => Model.Dispose();
    }

    protected override object Build(SiteTables t, string ptx)
    {
        var fx = Qwen3MoeHybridLoraFixture.Build(5);
        Owned.Add(fx);
        var ptrs = new List<nint>();
        Owned.Add(new Pins(ptrs));
        nint emb = Pin(ptrs, t.Emb), head = t.Head is null ? emb : Pin(ptrs, t.Head);
        var cfg = fx.Config with { VocabSize = t.Vocab };
        var m = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(cfg, fx.Layers, fx.OutputNormWeight, emb, QuantizationType.F32, head, QuantizationType.F32, t.Vocab, Hidden, 0, ptx);
        m.LoraTmpBf16Override = false;
        return new Holder(m, cfg);
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var h = (Holder)model;
        h.Model.ResetSequenceState();   // the GDN recurrent state belongs to the model, not the KV cache
        int[] tokens = [7, 300, 0, 150, 7, 299];
        using var kv = new SimpleKvCache(h.Model.AttentionLayerCount, h.Config.NumKvHeads, h.Config.HeadDim, h.Config.MaxSequenceLength);
        using var r = ((IModel)h.Model).Forward(tokens, Enumerable.Range(0, tokens.Length).ToArray(), -1, kv, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}

/// <summary>
/// The Qwen3.5 dense hybrid split across the GPU head half and the CPU tail (#2332): one layer on the GPU. Window 0 owns the embedding (host rows after the Hadamard inverse), the last window owns the head,
/// so the head delta is the CPU tail's (<c>ModelSiteLora.ApplyHead</c>). The split returns every row.
/// </summary>
public sealed unsafe class CudaHybridQwen3HybridDenseModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override bool SupportsDora => true;   // #2333: embedding g on the GPU head's host rows, LM-head g on the CPU tail (ModelSiteLora.ApplyHead with the host g)
    protected override bool DoraMutantsAreHostOwned => true;   // both sites are host-applied: the shifted / reversed g mutants act on the host g; a dropped g is the CPU seam's DropDoraScale arm
    protected override IEnumerable<string> InertMutants => [nameof(CudaModelSiteLora.Mutant.DropDoraScale)];
    protected override bool EmbeddingOnHost => true;
    protected override bool HeadOnHost => true;
    protected override int Hidden => DotLLM.Models.Gguf.SyntheticQwen35HybridDenseMtpGguf.HiddenSize;
    protected override float TableAmp => 0.1f;

    protected override object Build(SiteTables t, string ptx)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-q35split-{Environment.ProcessId}-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, SyntheticQwen35HybridDenseMtpGguf.Build(withMtp: false, tiedOutput: t.Head is null, vocabOverride: t.Vocab, editTensor: (name, values) => name switch
        {
            "token_embd.weight" => t.Emb,
            "output.weight" => t.Head!,
            _ => values,
        }));
        Owned.Add(new TempFileDisposer(path));
        var gguf = GgufFile.Open(path);
        var host = HybridQwen3HybridDenseTransformerModel.LoadFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), numGpuLayers: 1, deviceId: 0, ThreadingConfig.SingleThreaded);
        Owned.Add(gguf); Owned.Add(host);
        var head = (CudaQwen3HybridDenseTransformerModel)typeof(HybridQwen3HybridDenseTransformerModel)
            .GetField("_headModel", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(host)!;
        head.LoraTmpBf16Override = false;
        return host;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (HybridQwen3HybridDenseTransformerModel)model;
        m.ResetSequenceState();
        using var r = m.Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}

/// <summary>Four-layer dense Llama-style fixture over caller-supplied vocabulary-sized tables (shared by the split-host and pipeline model-site suites).</summary>
internal sealed unsafe class CudaDenseSiteFixture : IDisposable
{
    public const int Hid = 32, Heads = 2, KvHeads = 1, HeadDim = 16, Inter = 32, Layers = 4, MaxSeq = 16;

    private readonly List<nint> _allocs = [];
    public ModelConfig Config = null!;
    public TransformerWeights Weights = null!;

    private nint Alloc(float[] data)
    {
        nint p = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)((long)data.Length * 4), 64);
        _allocs.Add(p);
        data.CopyTo(new Span<float>((void*)p, data.Length));
        return p;
    }

    public CudaDenseSiteFixture(SiteTables t)
    {
        var rng = new Random(17);
        float[] Uni(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = ((float)rng.NextDouble() * 2f - 1f) * 0.05f; return a; }
        float[] Norm(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = 1f + ((float)rng.NextDouble() * 2f - 1f) * 0.05f; return a; }
        Config = new ModelConfig
        {
            Architecture = Architecture.Llama, VocabSize = t.Vocab, HiddenSize = Hid, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim,
            MaxSequenceLength = MaxSeq, AttentionType = AttentionType.GQA, PositionEncodingType = PositionEncodingType.RoPE,
            RoPEConfig = new DotLLM.Core.PositionEncoding.RoPEConfig(Theta: 10000f, DimensionCount: HeadDim, Type: RoPEType.NeoX),
            ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm, NormEpsilon = 1e-5f, TiedEmbeddings = false,
        };
        nint emb = Alloc(t.Emb), output = Alloc(t.Head ?? t.Emb);
        float[] outNorm = Norm(Hid);
        int qOut = Heads * HeadDim, kvOut = KvHeads * HeadDim;
        var layers = new TransformerLayerWeights[Layers];
        for (int i = 0; i < Layers; i++)
        {
            float[] an = Norm(Hid), fn = Norm(Hid);
            layers[i] = new TransformerLayerWeights(
                attnNormWeight: an,
                qWeight: Alloc(Uni(qOut * Hid)), qQuantType: QuantizationType.F32, qOutputDim: qOut, qInputDim: Hid,
                kWeight: Alloc(Uni(kvOut * Hid)), kQuantType: QuantizationType.F32, kOutputDim: kvOut, kInputDim: Hid,
                vWeight: Alloc(Uni(kvOut * Hid)), vQuantType: QuantizationType.F32, vOutputDim: kvOut, vInputDim: Hid,
                oWeight: Alloc(Uni(Hid * qOut)), oQuantType: QuantizationType.F32, oOutputDim: Hid, oInputDim: qOut,
                ffnNormWeight: fn,
                gateWeight: Alloc(Uni(Inter * Hid)), gateQuantType: QuantizationType.F32, gateOutputDim: Inter, gateInputDim: Hid,
                upWeight: Alloc(Uni(Inter * Hid)), upQuantType: QuantizationType.F32, upOutputDim: Inter, upInputDim: Hid,
                downWeight: Alloc(Uni(Hid * Inter)), downQuantType: QuantizationType.F32, downOutputDim: Hid, downInputDim: Inter);
        }
        Weights = TransformerWeights.CreateFromSafetensors(emb, QuantizationType.F32, t.Vocab, Hid, layers, outNorm, output, QuantizationType.F32, t.Vocab, Hid, new List<nint>());
    }

    public void Dispose()
    {
        Weights?.Dispose();
        foreach (var p in _allocs) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p);
        _allocs.Clear();
    }
}

/// <summary>The llama-style CPU/GPU partial-offload split (#2332): two of four dense layers on the GPU (F16 hidden state), the CPU half produces the LM head and returns the last row only. The embedding delta joins on the GPU rows, the head delta on the CPU.</summary>
public sealed unsafe class CudaHybridTransformerModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override int Hidden => CudaDenseSiteFixture.Hid;
    protected override bool HeadOnHost => true;
    protected override bool SupportsDora => true;
    protected override float RelTol => 3e-3f;   // measured runtime-vs-merged 1.2e-3 (the F16 hidden-state stream); the head-scale mutant deviates 0.23
    protected override float TableAmp => 0.2f;

    protected override object Build(SiteTables t, string ptx)
    {
        var fx = new CudaDenseSiteFixture(t);
        Owned.Add(fx);
        var m = HybridTransformerModel.BuildFromPrebuiltWeights(fx.Weights, fx.Config, numGpuLayers: 2, deviceId: 0, threading: ThreadingConfig.SingleThreaded, ptxDir: ptx);
        Owned.Add(m);
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (HybridTransformerModel)model;
        using var r = ((IModel)m).Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}

/// <summary>The CUDA pipeline-parallel host (#2332), both stages on device 0, split after layer 2: stage 0 owns the embedding gather, the last stage the head (both through <c>CudaWindowLora</c>); the model returns the last row.</summary>
public sealed unsafe class CudaPipelineModelSiteLoraTests : CudaModelSiteLoraHostSuite
{
    protected override bool SupportsDora => true;
    protected override int Hidden => CudaDenseSiteFixture.Hid;
    protected override float TableAmp => 0.2f;
    protected override float RelTol => 3e-3f;

    protected override object Build(SiteTables t, string ptx)
    {
        var fx = new CudaDenseSiteFixture(t);
        Owned.Add(fx);
        var m = CudaPipelineTransformerModel.BuildFromPrebuiltWeights(fx.Weights, fx.Config, 2, 0, 0, ptx);
        Owned.Add(m);
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (CudaPipelineTransformerModel)model;
        using var r = ((IModel)m).Forward([1, 300, 7, 299, 4], [0, 1, 2, 3, 4], 0, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }
}

/// <summary>
/// The Vulkan + CUDA split (#2332), CUDA half: the LM-head site runs on the CUDA half over the last window (the model returns the last row). The embedding site belongs to the VULKAN half
/// (window 0): it is applied by the Vulkan agent's host or refused by name by the Vulkan half, and this test accepts exactly those two outcomes (a silent drop is the third and fails it).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaHybridVulkanCudaModelSiteLoraTests : IDisposable
{
    private readonly List<IDisposable> _owned = [];
    private static readonly int[] Ids = [1, 300, 7, 299, 4];
    private const int V = ModelSiteLoraKit.Vocab, Hid = CudaDenseSiteFixture.Hid;
    private float[] Emb => ModelSiteLoraKit.RandomTable(V, Hid, 0.2f, 11);
    private float[] Head => ModelSiteLoraKit.RandomTable(V, Hid, 0.2f, 12);

    public void Dispose() { CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None; for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    private (HybridVulkanCudaTransformerModel Model, string Ptx) Build(float[] emb, float[] head)
    {
        string lib = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows) ? "nvcuda.dll" : "libcuda.so.1";
        bool ok = System.Runtime.InteropServices.NativeLibrary.TryLoad(lib, out nint h);
        if (ok) System.Runtime.InteropServices.NativeLibrary.Free(h);
        Skip.IfNot(ok && CudaDevice.IsAvailable(), "No CUDA GPU");
        DotLLM.Tests.Unit.Vulkan.VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string? ptx = new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") }
            .Select(Path.GetFullPath).FirstOrDefault(d => File.Exists(Path.Combine(d, "lora_embed_gather.ptx")));
        Skip.If(ptx is null, "lora_embed_gather.ptx not found (rebuild native/ptx)");
        CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None;
        var fx = new CudaDenseSiteFixture(new SiteTables(V, emb, head));
        _owned.Add(fx);
        var device = DotLLM.Vulkan.VulkanDevice.Create();
        _owned.Add(device);
        var m = HybridVulkanCudaTransformerModel.BuildFromPrebuiltWeights(fx.Weights, fx.Config, numVulkanLayers: 2, vulkanDevice: device, cudaDeviceId: 0, spvDir: spvDir, ptxDir: ptx);
        _owned.Add(m);
        return (m, ptx!);
    }

    private static float[] Run(HybridVulkanCudaTransformerModel m, ILoraAdapter? adapter)
    {
        using var r = ((IModel)m).Forward(Ids, [0, 1, 2, 3, 4], 0, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }

    private static float Tol(float[] e) => 6e-3f * Math.Max(1f, ModelSiteLoraKit.Peak(e));

    [SkippableFact]
    public void HeadSite_MatchesMergedWeights_AndEveryHeadMutantDies()
    {
        using var kit = new ModelSiteLoraKit(V, Hid, false, true);
        float[] expected = Run(Build(Emb, ModelSiteLoraKit.Merge(Head, kit.HeadDelta)).Model, null);
        var (rt, _) = Build(Emb, Head);
        float[] baseline = Run(rt, null), actual = Run(rt, kit.Adapter);
        float moved = ModelSiteLoraKit.Worst(expected, baseline), err = ModelSiteLoraKit.Worst(expected, actual);
        Console.WriteLine($"CudaHybridVulkanCudaModelSiteLoraTests head only: effect {moved:E3}, runtime-vs-merged {err:E3}, tolerance {Tol(expected):E2}");
        Assert.True(moved > 20 * Tol(expected), $"fixture too weak: {moved:E2}");
        Assert.True(err <= Tol(expected), $"runtime vs merged {err:E3}");
        foreach (var mutant in new[] { CudaModelSiteLora.Mutant.DropHead, CudaModelSiteLora.Mutant.ScaleIgnored, CudaModelSiteLora.Mutant.HeadWrongARank, CudaModelSiteLora.Mutant.ApplyTwice })
        {
            CudaModelSiteLora.TestOverride = mutant;
            float e;
            try { e = ModelSiteLoraKit.Worst(expected, Run(rt, kit.Adapter)); } finally { CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None; }
            Console.WriteLine($"CudaHybridVulkanCudaModelSiteLoraTests mutant {mutant}: deviates {e:E3} (tolerance {Tol(expected):E2})");
            Assert.True(e > 20 * Tol(expected), $"mutant {mutant} survived: deviates only {e:E2}");
        }
    }

    [SkippableFact]
    public void ScaleZeroHeadSite_IsBitIdenticalToNoAdapter_EvenWithPoisonedFactors()
    {
        using var kit = new ModelSiteLoraKit(V, Hid, true, true, embScale: 0f, headScale: 0f);
        foreach (var site in new[] { LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite })
        {
            var w = kit.Adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)!.Value;
            int n = site == LoraAdapter.EmbedTokensSite ? ModelSiteLoraKit.EmbRank * V : ModelSiteLoraKit.HeadRank * Hid;
            for (int i = 0; i < n; i++) ((float*)w.BHandle)[i] = float.NaN;
        }
        var (m, _) = Build(Emb, Head);
        float[] baseline = Run(m, null);
        float[] actual = Run(m, kit.Adapter);   // both halves apply the model sites (#2333): a refusal is a fault, not an allowed outcome
        Assert.True(baseline.AsSpan().SequenceEqual(actual), "scale 0 on both model sites must be bit identical to no adapter");
    }

    [SkippableFact]
    public void EmbeddingSite_IsApplied_NeverRefusedOrSilentlyDropped()
    {
        using var kit = new ModelSiteLoraKit(V, Hid, true, false);
        float[] expected = Run(Build(ModelSiteLoraKit.Merge(Emb, kit.EmbDelta), Head).Model, null);
        var (rt, _) = Build(Emb, Head);
        float[] baseline = Run(rt, null);
        Assert.True(ModelSiteLoraKit.Worst(expected, baseline) > 20 * Tol(expected), "fixture too weak");
        float[] actual = Run(rt, kit.Adapter);   // the Vulkan half applies the embedding site (#2333): a refusal fails the test
        Assert.True(ModelSiteLoraKit.Worst(expected, actual) <= Tol(expected), $"embedding silently wrong or dropped: {ModelSiteLoraKit.Worst(expected, actual):E3}");
    }

    // ---- DoRA at the two model sites (#2333 phase 2): the Vulkan half applies the embedding g, the CUDA half the LM-head g. Oracle: the SAME split on a model whose tables are rebuilt as g (.) (W + dW) in double.
    private (ModelSiteLoraKit Kit, float[] Expected, float[] Baseline, HybridVulkanCudaTransformerModel Runtime) DoraRig(bool embed, bool head, float embScale = 1.5f, float headScale = 0.75f)
    {
        var kit = new ModelSiteLoraKit(V, Hid, embed, head, embRank: 5, embScale: embScale, headRank: 3, headScale: headScale, amp: 0.3f, seed: 11, dora: true);
        _owned.Add(kit);
        float[] e = embed ? kit.DoraMergeEmbedding(Emb, V, Hid) : Emb, h = head ? kit.DoraMergeHead(Head, V, Hid) : Head;
        float[] expected = Run(Build(e, h).Model, null);
        var (rt, _) = Build(Emb, Head);
        return (kit, expected, Run(rt, null), rt);
    }

    private void AssertDoraMatchesMerged(bool embed, bool head, string tag, float embScale = 1.5f, float headScale = 0.75f)
    {
        var (kit, expected, baseline, rt) = DoraRig(embed, head, embScale, headScale);
        float[] actual = Run(rt, kit.Adapter);
        float moved = ModelSiteLoraKit.Worst(expected, baseline), err = ModelSiteLoraKit.Worst(expected, actual);
        Console.WriteLine($"CudaHybridVulkanCudaModelSiteLoraTests {tag}: effect {moved:E3}, runtime-vs-merged-DoRA {err:E3}, tolerance {Tol(expected):E2}");
        Assert.True(moved > 20 * Tol(expected), $"fixture too weak: {moved:E2}");
        Assert.True(err <= Tol(expected), $"{tag}: runtime vs merged DoRA {err:E3}");
        var (vkEmb, vkHead) = rt.VulkanHalfForTest.ModelSiteDoraApplied;
        Assert.Equal(embed, vkEmb > 0);   // the Vulkan half applied (only) the embedding g; the head g is the CUDA half's, never the Vulkan half's
        Assert.Equal(0L, vkHead);
    }

    [SkippableFact] public void Dora_EmbeddingAndHead_MatchMergedDoraWeights() => AssertDoraMatchesMerged(true, true, "DoRA both");
    [SkippableFact] public void Dora_EmbeddingOnly_MatchesMergedDoraWeights() => AssertDoraMatchesMerged(true, false, "DoRA embedding only");
    [SkippableFact] public void Dora_HeadOnly_MatchesMergedDoraWeights() => AssertDoraMatchesMerged(false, true, "DoRA head only");
    [SkippableFact] public void Dora_AtScaleZero_StillRescalesByMagnitudeOverNorm() => AssertDoraMatchesMerged(true, true, "DoRA scale 0", embScale: 0f, headScale: 0f);

    /// <summary>A wrong g is caught on each half: the CUDA half's head g (dropped, shifted, reversed) and the Vulkan half's embedding g (dropped, shifted).</summary>
    [SkippableTheory]
    [InlineData("DropDoraScale")]
    [InlineData("DoraShiftedG")]
    [InlineData("DoraReversedG")]
    [InlineData("VulkanDoraDropG")]
    [InlineData("VulkanDoraShiftedG")]
    public void Dora_Mutants_AreCaught(string mutantName)
    {
        bool vk = mutantName.StartsWith("Vulkan", StringComparison.Ordinal);
        var (kit, expected, _, rt) = DoraRig(vk, !vk);
        float[] ok = Run(rt, kit.Adapter);
        Assert.True(ModelSiteLoraKit.Worst(expected, ok) <= Tol(expected), "control arm: the unmutated run must match the merged DoRA oracle");
        try
        {
            if (vk) rt.VulkanHalfForTest.ModelSiteMutant = Enum.Parse<DotLLM.Vulkan.ModelSiteLoraMutant>(mutantName["Vulkan".Length..]);
            else CudaModelSiteLora.TestOverride = Enum.Parse<CudaModelSiteLora.Mutant>(mutantName);
            float e = ModelSiteLoraKit.Worst(expected, Run(rt, kit.Adapter));
            Console.WriteLine($"CudaHybridVulkanCudaModelSiteLoraTests DoRA mutant {mutantName}: deviates {e:E3} (tolerance {Tol(expected):E2})");
            Assert.True(e > 20 * Tol(expected), $"mutant {mutantName} survived: deviates only {e:E2}");
        }
        finally { CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None; rt.VulkanHalfForTest.ModelSiteMutant = default; }
    }

    /// <summary>A magnitude on a layer site is still refused by name (layer-site DoRA is #2375), next to clean model-site DoRA.</summary>
    [SkippableFact]
    public void Dora_LayerSiteMagnitude_IsStillRefusedByName()
    {
        var (m, _) = Build(Emb, Head);
        using var kit = new ModelSiteLoraKit(V, Hid, true, true, dora: true);
        kit.Adapter.AddLayerWeights(0, "self_attn.q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(Hid * 2), LoraAdapter.AllocAligned(2 * Hid), Hid, Hid, MagnitudeHandle: LoraAdapter.AllocAligned(Hid)));
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(kit.Adapter));
        Assert.Contains("DoRA", ex.Message, StringComparison.OrdinalIgnoreCase);
    }
}
