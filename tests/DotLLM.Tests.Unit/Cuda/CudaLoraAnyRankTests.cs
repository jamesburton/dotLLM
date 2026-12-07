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
using DotLLM.Tests.Unit.Models.Lora;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// No LoRA rank cap on CUDA (#2143). The fused F16-factor kernel (<c>lora_delta_f16.cu</c>) has no static rank limit (its kernel suite gains ranks 33 / 97 / 128 / 300), but the dense hosts
/// (<see cref="CudaTransformerModel"/>, <c>HybridTransformerModel</c>) sized their FP16 stage-1 scratch at capacity x 256 and threw <c>LoRA rank N exceeds the device delta rank cap</c> mid-forward: the scratch now
/// grows to the staged adapter's rank (<c>CudaForwardState.EnsureLoraRank</c>). These tests run the dense CUDA host at ranks 1, 33, 64, 128 and 300 (above that old 256), cold (rank 300 as the
/// first forward) and after a larger adapter, and the qwen35moe CUDA host at 1 / 33 / 64 / 128, against the CPU model AND against the same adapter zero-padded on the same backend; above rank 32 the rank-32
/// truncation must be clearly different (so the ranks above 32 are observable).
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

    /// <summary>
    /// The LAST row of a logits tensor, after asserting its shape: the CPU dense host returns every prompt row (<c>[tokens, vocab]</c>), the CUDA dense host the last row only (<c>[1, vocab]</c>), so
    /// comparing whole tensors indexed past the shorter one (the first RTX 3060 run: IndexOutOfRangeException in MaxDiff).
    /// </summary>
    internal static float[] LastRow(ITensor t, int tokens, int vocab, string who)
    {
        Assert.True(t.Shape.Rank == 2 && t.Shape[1] == vocab && (t.Shape[0] == tokens || t.Shape[0] == 1),
            $"{who}: logits shape [{string.Join(", ", Enumerable.Range(0, t.Shape.Rank).Select(i => t.Shape[i]))}], expected [{tokens} or 1, {vocab}]");
        var f = new float[vocab];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab).CopyTo(f);
        return f;
    }

    internal static float MaxDiff(float[] a, float[] b)
    {
        Assert.True(a.Length == b.Length, $"MaxDiff over different lengths {a.Length} vs {b.Length}");
        float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m;
    }

    // ───────────────────────── dense host (CudaTransformerModel): attention sites at any rank ─────────────────────────

    private const int H = 16, Layers = 2, Heads = 2, HD = 8, V = 8, Inter = 24, E = 4;

    private static ModelConfig Config() => new()
    {
        Architecture = Architecture.Mixtral, VocabSize = V, HiddenSize = H, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads, HeadDim = HD,
        MaxSequenceLength = 16, AttentionType = AttentionType.GQA, PositionEncodingType = PositionEncodingType.RoPE,
        RoPEConfig = new RoPEConfig(Theta: 1_000_000.0f, DimensionCount: HD, Type: RoPEType.Norm), ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm,
        NormEpsilon = 1e-5f, TiedEmbeddings = false, Moe = new MoeConfig { NumExperts = E, NumExpertsPerTok = 2, MoeIntermediateSize = Inter }, ChatTemplate = null,
    };

    private string WriteMixtral() => WriteMixtral(_scratch);

    internal static string WriteMixtral(string dir)
    {
        string path = Path.Combine(dir, $"mixtral-{Guid.NewGuid():N}.safetensors");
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

    /// <summary>
    /// The attention adapter of logical rank <paramref name="rank"/>: its first <paramref name="keep"/> ranks (a truncation), zero-padded to <paramref name="padTo"/> stored ranks (0 = no padding). Alpha is 2 x the
    /// stored rank, so the scale is exactly 2 in every arm: a padded arm adds exact zeros, a truncated arm drops the ranks from <paramref name="keep"/> on (factor values are indexed by the LOGICAL rank).
    /// </summary>
    internal static LoraAdapter AttentionAdapter(int rank, int keep = int.MaxValue, int padTo = 0)
    {
        int live = Math.Min(rank, keep), r = Math.Max(live, padTo);
        var ad = new LoraAdapter("attn", r, 2f * r, ["q_proj", "k_proj", "v_proj", "o_proj"]);
        float amp = 0.6f / MathF.Pow(rank, 0.25f);
        for (int l = 0; l < Layers; l++)
            foreach (var (proj, inD, outD) in new[] { ("q_proj", H, Heads * HD), ("k_proj", H, Heads * HD), ("v_proj", H, Heads * HD), ("o_proj", Heads * HD, H) })
            {
                int s = 77 + l * 1009 + proj[0];
                nint b = LoraAdapter.AllocAligned((long)r * inD), a = LoraAdapter.AllocAligned((long)outD * r);
                for (int k = 0; k < r; k++) for (int i = 0; i < inD; i++) ((float*)b)[k * inD + i] = k < live ? (float)(Half)(amp * Hash(s, (long)k * inD + i)) : 0f;
                for (int m = 0; m < outD; m++) for (int k = 0; k < r; k++) ((float*)a)[m * r + k] = k < live ? (float)(Half)(amp * Hash(s + 17, (long)m * rank + k)) : 0f;
                ad.AddLayerWeights(l, proj, new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: inD, OutputDim: outD));
            }
        return ad;
    }

    private static readonly int[] DenseIds = [0, 1, 2, 3, 4, 5, 6, 7];
    private static int[] DensePos => Enumerable.Range(0, DenseIds.Length).ToArray();

    internal static float[] CpuDense(string path, ILoraAdapter? adapter)
    {
        using var sf = SafetensorsFile.Open(path);
        using var m = TransformerModel.LoadFromSafetensors(sf, Config());
        using ITensor t = m.Forward(DenseIds, DensePos, -1, null, adapter);
        return LastRow(t, DenseIds.Length, V, "CPU dense host");
    }

    /// <summary>Runs <paramref name="adapters"/> in order on ONE CUDA model (a fresh KV cache each), with NO base forward first unless an entry is null; returns each last row.</summary>
    private static List<float[]> GpuDense(string path, string ptx, params ILoraAdapter?[] adapters)
    {
        using var sf = SafetensorsFile.Open(path);
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, Config(), 0, ptx);
        var rows = new List<float[]>();
        foreach (var ad in adapters)
        {
            using var kv = m.CreateKvCache(16);
            using ITensor t = m.Forward(DenseIds, DensePos, -1, kv, ad);
            rows.Add(LastRow(t, DenseIds.Length, V, "CUDA dense host"));
        }
        return rows;
    }

    /// <summary>
    /// Dense CUDA host, attention sites (the sites CUDA applies on an MoE model), at any rank including above the old 256-column stage-1 scratch. Cross-backend: the adapter EFFECT (last row) against the CPU
    /// model. Same-backend (the sharp check): the adapter zero-padded to the next power of two above its rank (same scale) must agree with it far more tightly than its rank-32 truncation does.
    /// </summary>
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
        using var ad = AttentionAdapter(rank);
        int padTo = (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)rank + 1);
        using var padded = AttentionAdapter(rank, padTo: padTo);
        using var a32 = rank > 32 ? AttentionAdapter(rank, keep: 32) : null;
        float[] cpuBase = CpuDense(path, null), cpu = CpuDense(path, ad);
        var g = GpuDense(path, ptx!, null, ad, padded, a32);
        float[] gpuBase = g[0], gpu = g[1], gpuPad = g[2];

        float effect = MaxDiff(cpuBase, cpu), baseDiff = MaxDiff(cpuBase, gpuBase);
        Assert.True(effect > 0.02f, $"rank {rank}: effect {effect:E2}");
        float[] eCpu = cpu.Zip(cpuBase, (a, b) => a - b).ToArray(), eGpu = gpu.Zip(gpuBase, (a, b) => a - b).ToArray();
        float effectDiff = MaxDiff(eCpu, eGpu), padDiff = MaxDiff(gpu, gpuPad);
        string measured = $"rank {rank}: effect {effect:E3}, base CPU vs CUDA {baseDiff:E3}, effect CPU vs CUDA {effectDiff:E3}, CUDA rank {rank} vs zero-padded to {padTo} {padDiff:E3}";
        if (rank > 32)
        {
            float truncDiff = MaxDiff(gpu, g[3]);
            measured += $", CUDA vs its rank-32 truncation {truncDiff:E3}";
            Assert.True(truncDiff > 50f * Math.Max(padDiff, 1e-6f), measured + " (the truncation is not clearly different)");
        }
        // The padded arm adds exact zeros; the RTX 3060 measured it at exactly 0 at every rank (8b040f81), so it is bounded absolutely: a kernel dropping ONE rank column moves the
        // result by about effect / rank (1.5e-4 at rank 300), which a bound relative to the truncation (0.02 x 9.6e-2 = 1.9e-3) could not see.
        Assert.True(padDiff <= 1e-5f, measured + " (zero-padding the rank changed the CUDA result)");
        Console.WriteLine(measured);
        Assert.True(effectDiff < 0.1f * effect + 5e-3f, measured);
    }

    /// <summary>
    /// Cold start (#2143 review): an adapter above the default 256 stage-1 columns as the model's VERY FIRST forward (every other case runs a base forward first). The scratch must be sized from the staged
    /// rank, and the result must equal a warm model's.
    /// </summary>
    [SkippableFact]
    public void DenseHost_Rank300_AsTheFirstForward_MatchesAWarmModel()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string path = WriteMixtral();
        using var ad = AttentionAdapter(300);
        float[] cold = GpuDense(path, ptx!, ad)[0];
        var warm = GpuDense(path, ptx!, null, ad);
        float d = MaxDiff(cold, warm[1]), effect = MaxDiff(warm[0], warm[1]);
        Console.WriteLine($"cold vs warm rank 300: {d:E3} (effect {effect:E3})");
        Assert.True(effect > 0.02f, $"effect {effect:E2}");
        Assert.True(d <= 1e-6f, $"cold-start rank-300 forward differs from the warm model's by {d:E3}");
    }

    /// <summary>
    /// A large adapter then a small one on the same model (#2143 review): the stage-1 scratch grown to 300 columns must still serve rank 8 correctly (its row stride is the adapter's rank, not the capacity),
    /// and the result must equal a fresh model's rank-8 forward.
    /// </summary>
    [SkippableFact]
    public void DenseHost_Rank300ThenRank8_MatchesAFreshModel()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string path = WriteMixtral();
        using var big = AttentionAdapter(300);
        using var small = AttentionAdapter(8);
        var seq = GpuDense(path, ptx!, big, small, null);
        var fresh = GpuDense(path, ptx!, small);
        float d = MaxDiff(seq[1], fresh[0]), effect = MaxDiff(seq[2], fresh[0]);
        Console.WriteLine($"rank 8 after rank 300 vs fresh rank 8: {d:E3} (effect {effect:E3})");
        Assert.True(effect > 0.02f, $"effect {effect:E2}");
        Assert.True(d <= 1e-6f, $"rank 8 after rank 300 differs from a fresh model's rank 8 by {d:E3}");
    }

    /// <summary>
    /// #2131 review: a REFUSED large adapter must not size the next regrow, and must leave no device memory behind. The refusal comes from the admission seam (a fake free-bytes
    /// reading installed around the adapter forward only), never from real exhaustion, so the test does not depend on how much VRAM the runner has free. Two entry states:
    /// <paramref name="warm"/> = sequence buffers already allocated (the rank-4096 scratch growth is what is refused, in <c>EnsureLoraRank</c>), and cold = nothing allocated
    /// yet (the rank is only recorded, and the factor staging is what is refused). In both, the scratch accounting after the refusal equals the accounting before it, and the
    /// following base-only forward that regrows the sequence buffers allocates the default 256 columns and is not refused itself.
    /// </summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void DenseHost_RefusedLargeAdapter_DoesNotSizeTheNextBaseRegrow(bool warm)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string path = WriteMixtral();
        using var big = AttentionAdapter(4096);
        using var sf = SafetensorsFile.Open(path);
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, Config(), 0, ptx);
        var state = m.ForwardStateForTests;
        if (warm)
        {
            using var kv0 = m.CreateKvCache(16);
            using (m.Forward([0, 1], [0, 1], -1, kv0, null)) { }   // 2-token sequence buffers exist: the adapter's scratch growth is a real reallocation
        }
        // Everything the refused forward needs besides the adapter is allocated BEFORE the seam is installed (the first RTX 3060 run failed here: the KV cache was created
        // under the seam and was itself refused, so the adapter forward never ran).
        using var kv = m.CreateKvCache(16);
        long allocatedBefore = state.AllocatedBytes, sequenceBefore = state.SequenceBytes;
        var generationBefore = state.Generation;
        long refusalsBefore = CudaAdmission.RefusalCount;
        Assert.Equal(CudaForwardState.DefaultLoraRank, state.LoraRankCapacity);
        CudaAdmission.FreeBytesOverride = () => CudaAdmission.ReserveBytes;   // nothing above the reserve: every admission is refused
        try
        {
            var ex = Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(DenseIds, DensePos, -1, kv, big));
            Assert.Contains("LoRA", ex.Message);   // the adapter's scratch or factors were refused, not some other allocation
        }
        finally { CudaAdmission.FreeBytesOverride = null; }
        Assert.True(CudaAdmission.RefusalCount > refusalsBefore, "the seam refused nothing");
        // Accounting: a refused adapter left the forward scratch exactly as it was (no buffer swapped, grown or leaked), and no adapter rank is pending.
        Assert.Equal(allocatedBefore, state.AllocatedBytes);
        Assert.Equal(sequenceBefore, state.SequenceBytes);
        Assert.Equal(generationBefore, state.Generation);
        Assert.Equal(CudaForwardState.DefaultLoraRank, state.LoraRankCapacity);
        Assert.Equal(0, state.ActiveLoraRank);
        using var kv2 = m.CreateKvCache(16);
        using (m.Forward(DenseIds, DensePos, -1, kv2, null)) { }   // regrows to 8 tokens: must size 256 columns, not 4096, and must not be refused
        Assert.Equal(CudaForwardState.DefaultLoraRank, state.LoraRankCapacity);
        Assert.Equal(0, state.ActiveLoraRank);
    }

    /// <summary>#2131 review: after a large adapter, base-only traffic gives the columns back at the next regrow (the active rank resets when a forward has no adapter).</summary>
    [SkippableFact]
    public void DenseHost_LargeAdapterThenBase_GivesTheColumnsBackAtTheNextRegrow()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string path = WriteMixtral();
        using var big = AttentionAdapter(2048);
        using var sf = SafetensorsFile.Open(path);
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, Config(), 0, ptx);
        var state = m.ForwardStateForTests;
        using (var kv = m.CreateKvCache(16)) using (m.Forward([0, 1], [0, 1], -1, kv, big)) { }
        Assert.Equal(2048, state.LoraRankCapacity);
        using (var kv = m.CreateKvCache(16)) using (m.Forward(DenseIds, DensePos, -1, kv, null)) { }   // base, regrows to 8 tokens
        Assert.Equal(0, state.ActiveLoraRank);
        Assert.Equal(CudaForwardState.DefaultLoraRank, state.LoraRankCapacity);
    }

    // ───────────────────────── qwen35moe host: every site at any rank ─────────────────────────

    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    internal static float[] Cpu(Fx fx, ILoraAdapter? adapter)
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

    /// <summary>
    /// qwen35moe CUDA host, every site (experts, router, shared gate, GDN, attention, shared expert) at any rank, against the CPU model. The adapter (<see cref="Qwen3MoeHybridLoraAnyRankRoutingMarginTests.Adapter"/>)
    /// is pinned to one whose expert selections survive +-3% of its scale on the CPU at every rank here, so a cross-backend difference is not an expert flip at a near-tie (the first RTX 3060 run's rank-128
    /// failure, 3.5e-1 on an effect of 1.72, used the default seed, which that class measures as a near-tie at rank 128). Same-backend (the sharp check): the adapter zero-padded to twice its rank (alpha / rank
    /// kept) must equal it to ~1e-6 on CUDA (the fused kernel walks the rank in ascending order and the padded terms are exact zeros), and its rank-32 truncation must differ clearly.
    /// </summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(128)]
    public void Qwen35MoeHost_AllSites_AnyRank_MatchTheCpuModel(int rank)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Qwen3MoeHybridLoraAnyRankRoutingMarginTests.Adapter(rank);
        using var padded = LoraRankArms.Pad(adapter, rank, 2 * rank);
        float[] cpuBase = Cpu(fx, null), cpu = Cpu(fx, adapter);
        float effect = MaxDiff(cpuBase, cpu);
        Assert.True(effect > 4e-3f, $"rank {rank}: effect {effect:E2}");
        float[] gpu = Gpu(fx, ptx!, adapter), gpuPad = Gpu(fx, ptx!, padded), gpuBase = Gpu(fx, ptx!, null);
        float cross = MaxDiff(cpu, gpu), padDiff = MaxDiff(gpu, gpuPad), baseDiff = MaxDiff(cpuBase, gpuBase);
        string measured = $"rank {rank}: effect {effect:E3}, base CPU vs CUDA {baseDiff:E3}, CUDA vs CPU {cross:E3}, CUDA rank {rank} vs zero-padded to {2 * rank} {padDiff:E3}";
        if (rank > 32)
        {
            using var a32 = LoraRankArms.Truncate(adapter, rank, 32);
            float truncCpu = MaxDiff(cpu, Cpu(fx, a32)), truncGpu = MaxDiff(gpu, Gpu(fx, ptx!, a32));
            measured += $", rank-32 truncation moves CPU {truncCpu:E3} / CUDA {truncGpu:E3}";
            Assert.True(truncCpu > 0.05f * effect, measured + " (the truncation barely changes the CPU logits)");
            Assert.True(truncGpu > 1000f * Math.Max(padDiff, 1e-7f), measured + " (on CUDA the padded arm is not far tighter than the truncation)");
        }
        Console.WriteLine(measured);
        Assert.True(padDiff <= 1e-5f, measured + " (zero-padding the rank changed the CUDA result)");
        Assert.True(cross < 2e-3f + 0.02f * effect + 5e-3f * cpu.Max(MathF.Abs), measured);
    }
}
