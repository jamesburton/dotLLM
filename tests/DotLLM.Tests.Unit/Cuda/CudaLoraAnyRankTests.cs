using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// No LoRA rank cap on CUDA (#2143). The fused F16-factor kernel (<c>lora_delta_f16.cu</c>) has no static rank limit (its kernel suite gains ranks 33 / 97 / 128 / 300), but the dense hosts
/// (<see cref="CudaTransformerModel"/>, <c>HybridTransformerModel</c>) sized their FP16 stage-1 scratch at capacity x 256 and threw <c>LoRA rank N exceeds the device delta rank cap</c> mid-forward: the scratch now
/// grows to the staged adapter's rank (<c>CudaForwardState.EnsureLoraRank</c>). These tests run the dense CUDA host at ranks 1, 33, 64, 128 and 300 (above that old 256) and the qwen35moe CUDA host at 33 / 64 / 128 against
/// the CPU model, and require the rank-32 truncation of the same adapter to be clearly different on the CPU (so the ranks above 32 are observable).
/// <b>Not run on the dev host (no NVIDIA GPU; the RTX 3060 box is shared): listed in the PR for its owner to route.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaLoraAnyRankTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-anyrank-{Guid.NewGuid():N}");
    private readonly List<SafetensorsFile> _files = new();
    public CudaLoraAnyRankTests() => Directory.CreateDirectory(_scratch);
    public void Dispose()
    {
        foreach (var f in _files) f.Dispose();
        try { Directory.Delete(_scratch, true); } catch { /* best-effort */ }
    }

    private static bool Cuda() => OperatingSystem.IsWindows()
        ? NativeLibrary.TryLoad("nvcuda.dll", out nint h) && Free(h) && DeviceOk()
        : NativeLibrary.TryLoad("libcuda.so.1", out nint h2) && Free(h2) && DeviceOk();
    private static bool Free(nint h) { NativeLibrary.Free(h); return true; }
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool DeviceOk() => CudaDevice.IsAvailable();

    private static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    private static float Hash(int seed, long i) => MathF.Sin(0.61803398875f * (i + 1) + seed * 0.37f);
    private static float[] Rows(ITensor t) { int n = checked((int)t.Shape.ElementCount); var f = new float[n]; new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(f); return f; }
    private static float MaxDiff(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    // ───────────────────────── dense host (CudaTransformerModel): attention sites at any rank ─────────────────────────

    private const int H = 16, Layers = 2, Heads = 2, HD = 8, V = 8, Inter = 24, E = 4;

    private static ModelConfig Config() => new()
    {
        Architecture = Architecture.Mixtral, VocabSize = V, HiddenSize = H, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads, HeadDim = HD,
        MaxSequenceLength = 16, AttentionType = AttentionType.GQA, PositionEncodingType = PositionEncodingType.RoPE,
        RoPEConfig = new RoPEConfig(Theta: 1_000_000.0f, DimensionCount: HD, Type: RoPEType.Norm), ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm,
        NormEpsilon = 1e-5f, TiedEmbeddings = false, Moe = new MoeConfig { NumExperts = E, NumExpertsPerTok = 2, MoeIntermediateSize = Inter }, ChatTemplate = null,
    };

    private string WriteMixtral()
    {
        string path = Path.Combine(_scratch, "mixtral.safetensors");
        var b = new SafetensorsFixtureBuilder();
        void Add(string name, int[] shape, float amp, int seed, float center = 0f, float jitter = 0f)
        {
            long n = 1; foreach (int d in shape) n *= d;
            var v = new float[n];
            for (long i = 0; i < n; i++) v[i] = jitter > 0 ? center + jitter * Hash(seed, i) : amp * Hash(seed, i);
            b.AddFloat32(name, shape, v);
        }
        Add("model.embed_tokens.weight", [V, H], 0.3f, 1); Add("model.norm.weight", [H], 1f, 2, 1f, 0.05f); Add("lm_head.weight", [V, H], 0.3f, 3);
        for (int l = 0; l < Layers; l++)
        {
            int s = 100 * (l + 1); string p = $"model.layers.{l}";
            Add($"{p}.input_layernorm.weight", [H], 0, s, 1f, 0.05f); Add($"{p}.post_attention_layernorm.weight", [H], 0, s + 1, 1f, 0.05f);
            Add($"{p}.self_attn.q_proj.weight", [Heads * HD, H], 0.2f, s + 2); Add($"{p}.self_attn.k_proj.weight", [Heads * HD, H], 0.2f, s + 3);
            Add($"{p}.self_attn.v_proj.weight", [Heads * HD, H], 0.2f, s + 4); Add($"{p}.self_attn.o_proj.weight", [H, Heads * HD], 0.2f, s + 5);
            Add($"{p}.block_sparse_moe.gate.weight", [E, H], 0.3f, s + 6);
            for (int e = 0; e < E; e++)
            {
                Add($"{p}.block_sparse_moe.experts.{e}.w1.weight", [Inter, H], 0.2f, s + 10 + e * 3);
                Add($"{p}.block_sparse_moe.experts.{e}.w2.weight", [H, Inter], 0.2f, s + 11 + e * 3);
                Add($"{p}.block_sparse_moe.experts.{e}.w3.weight", [Inter, H], 0.2f, s + 12 + e * 3);
            }
        }
        b.WriteTo(path);
        return path;
    }

    private static LoraAdapter AttentionAdapter(int rank, int keep = int.MaxValue)
    {
        int r = Math.Min(rank, keep);
        var ad = new LoraAdapter("attn", r, 2f * r, ["q_proj", "k_proj", "v_proj", "o_proj"]);
        float amp = 0.35f / MathF.Pow(rank, 0.25f);
        for (int l = 0; l < Layers; l++)
            foreach (var (proj, inD, outD) in new[] { ("q_proj", H, Heads * HD), ("k_proj", H, Heads * HD), ("v_proj", H, Heads * HD), ("o_proj", Heads * HD, H) })
            {
                int s = 77 + l * 1009 + proj[0];
                nint b = LoraAdapter.AllocAligned((long)r * inD), a = LoraAdapter.AllocAligned((long)outD * r);
                for (int k = 0; k < r; k++) for (int i = 0; i < inD; i++) ((float*)b)[k * inD + i] = (float)(Half)(amp * Hash(s, (long)k * inD + i));
                for (int m = 0; m < outD; m++) for (int k = 0; k < r; k++) ((float*)a)[m * r + k] = (float)(Half)(amp * Hash(s + 17, (long)m * rank + k));
                ad.AddLayerWeights(l, proj, new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: inD, OutputDim: outD));
            }
        return ad;
    }

    /// <summary>Dense CUDA host, attention sites (the sites CUDA applies on an MoE model), at any rank including above the old 256-column stage-1 scratch.</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(128)]
    [InlineData(300)]
    public void DenseHost_AttentionSites_AnyRank_MatchTheCpuModel(int rank)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string path = WriteMixtral();
        var cfg = Config();
        int[] ids = [0, 1, 2, 3, 4, 5, 6, 7], pos = Enumerable.Range(0, ids.Length).ToArray();
        float[] cpuBase, cpu, cpu32 = [], gpuBase, gpu;
        using (var sf = SafetensorsFile.Open(path))
        using (var m = TransformerModel.LoadFromSafetensors(sf, cfg))
        {
            using var ad = AttentionAdapter(rank);
            using (ITensor t = m.Forward(ids, pos, -1, null, null)) cpuBase = Rows(t);
            using (ITensor t = m.Forward(ids, pos, -1, null, ad)) cpu = Rows(t);
            if (rank > 32) { using var a32 = AttentionAdapter(rank, keep: 32); using ITensor t = m.Forward(ids, pos, -1, null, a32); cpu32 = Rows(t); }
        }
        using (var sf = SafetensorsFile.Open(path))
        using (var m = CudaTransformerModel.LoadFromSafetensors(sf, cfg, 0, ptx))
        {
            using var ad = AttentionAdapter(rank);
            using var kv = m.CreateKvCache(16);
            using (ITensor t = m.Forward(ids, pos, -1, kv, null)) gpuBase = Rows(t);
            using var kv2 = m.CreateKvCache(16);
            using (ITensor t = m.Forward(ids, pos, -1, kv2, ad)) gpu = Rows(t);   // rank 300 used to throw "exceeds the device delta rank cap (256)" here
        }
        float effect = MaxDiff(cpuBase, cpu);
        Assert.True(effect > 0.02f, $"rank {rank}: effect {effect:E2}");
        if (rank > 32) Assert.True(MaxDiff(cpu, cpu32) > 0.05f * effect, $"rank {rank}: a rank-32 truncation moves the CPU logits by only {MaxDiff(cpu, cpu32):E2}");
        float[] eCpu = cpu.Zip(cpuBase, (a, b) => a - b).ToArray(), eGpu = gpu.Zip(gpuBase, (a, b) => a - b).ToArray();
        Assert.True(MaxDiff(eCpu, eGpu) < 0.1f * effect + 5e-3f, $"rank {rank}: adapter effect differs between CPU and CUDA by {MaxDiff(eCpu, eGpu):E2} (effect {effect:E2})");
    }

    // ───────────────────────── qwen35moe host: every site at any rank ─────────────────────────

    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    private static float[] Cpu(Fx fx, ILoraAdapter? adapter)
    {
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
        using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        return Rows(p);
    }

    private static float[] Gpu(Fx fx, string ptx, ILoraAdapter? adapter)
    {
        using var m = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden, deviceId: 0, ptxDir: ptx);
        using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        return Rows(p);
    }

    /// <summary>The first <paramref name="keep"/> ranks of <paramref name="full"/> with alpha / rank unchanged.</summary>
    private static LoraAdapter Truncate(LoraAdapter full, int rank, int keep)
    {
        var t = new LoraAdapter("trunc", keep, full.Alpha * keep / rank, ["fixture"]);
        foreach (var (layer, proj, _, w) in full.EnumerateWeights()!)
        {
            nint b = LoraAdapter.AllocAligned((long)keep * w.InputDim), a = LoraAdapter.AllocAligned((long)w.OutputDim * keep);
            for (int k = 0; k < keep; k++) for (int i = 0; i < w.InputDim; i++) ((float*)b)[k * w.InputDim + i] = ((float*)w.BHandle)[k * w.InputDim + i];
            for (int m = 0; m < w.OutputDim; m++) for (int k = 0; k < keep; k++) ((float*)a)[m * keep + k] = ((float*)w.AHandle)[m * rank + k];
            t.AddLayerWeights(layer, proj, new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: w.InputDim, OutputDim: w.OutputDim));
        }
        return t;
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(128)]
    public void Qwen35MoeHost_AllSites_AnyRank_MatchTheCpuModel(int rank)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank, 2f * rank, amplitude: 0.18f / MathF.Pow(rank, 0.25f), narrowToF16: true);
        float[] cpuBase = Cpu(fx, null), cpu = Cpu(fx, adapter);
        float effect = MaxDiff(cpuBase, cpu);
        Assert.True(effect > 4e-3f, $"rank {rank}: effect {effect:E2}");
        if (rank > 32)
        {
            using var a32 = Truncate(adapter, rank, 32);
            Assert.True(MaxDiff(cpu, Cpu(fx, a32)) > 0.05f * effect, $"rank {rank}: a rank-32 truncation barely changes the CPU logits");
        }
        float[] gpu = Gpu(fx, ptx!, adapter);
        Assert.True(MaxDiff(cpu, gpu) < 2e-3f + 0.02f * effect + 5e-3f * cpu.Max(MathF.Abs), $"rank {rank}: CUDA vs CPU {MaxDiff(cpu, gpu):E2} (effect {effect:E2})");
    }
}
