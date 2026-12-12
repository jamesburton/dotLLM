using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Fixture = DotLLM.Tests.Unit.Cuda.CudaQwen3MoeHybridParityTests.CudaQwen3MoeHybridFixture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Per-expert runtime LoRA on the CUDA Qwen3.5 / 3.6 MoE hybrid (#2108): the CUDA mirror of <c>Qwen3MoeHybridLoraTests</c>. CPU is the oracle (same synthetic fixture
/// as <see cref="CudaQwen3MoeHybridParityTests"/>: hidden 32, 4 experts, 2 layers, F32, a few hundred KB, fits any card). Covers CPU parity (prefill and decode),
/// null / zero-scale identity, the effect-size guard that stops parity from being vacuous, and mutants (wrong expert, scale dropped, delta skipped) that must each
/// FAIL the parity check. Tolerance is looser than the base parity bound because the CUDA factors are narrowed to F16 (the #2101 staging) while the CPU's are F32.
/// <b>Not run on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen3MoeHybridLoraTests
{
    private const int VocabSize = 8, HiddenSize = 32, NumExperts = 4, Rank = 4;
    // The default stage-1 tmp is F32 (#2110), so the factors' F16 narrowing is the only deviation from the F32-factor CPU oracle: the tight bound. The opt-in BF16 tmp rounds the stage-1
    // result as well and gets its own, looser bound. The effect-size guard is a fixed floor, not a multiple of the tolerance.
    private const float AbsTol = 2e-3f, RelTol = 5e-3f, BfAbsTol = 5e-3f, BfRelTol = 1e-2f, EffectMin = 0.14f;
    private readonly ITestOutputHelper _out;
    public CudaQwen3MoeHybridLoraTests(ITestOutputHelper output) => _out = output;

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

    /// <summary>An adapter over EVERY routed expert of every layer, distinct random factors per site (B = [rank, in], A = [out, rank]).</summary>
    private static LoraAdapter ExpertAdapter(ModelConfig cfg, float alpha, int seed = 7, float amplitude = 0.4f)
    {
        var adapter = new LoraAdapter("moe-lora", Rank, alpha, ["experts.gate_proj", "experts.up_proj", "experts.down_proj"]);
        var rng = new Random(seed);
        int hidden = cfg.HiddenSize, inter = cfg.Moe!.MoeIntermediateSize;
        for (int layer = 0; layer < cfg.NumLayers; layer++)
            for (int e = 0; e < NumExperts; e++)
                foreach (var (kind, inDim, outDim) in new[] { ("gate_proj", hidden, inter), ("up_proj", hidden, inter), ("down_proj", inter, hidden) })
                {
                    nint b = LoraAdapter.AllocAligned((long)Rank * inDim);
                    nint a = LoraAdapter.AllocAligned((long)outDim * Rank);
                    Fill((float*)b, Rank * inDim, rng, amplitude);
                    Fill((float*)a, outDim * Rank, rng, amplitude);
                    adapter.AddLayerWeights(layer, $"mlp.experts.{e}.{kind}", new LoraLayerWeights(a, b, inDim, outDim));
                }
        return adapter;
    }

    private static void Fill(float* p, int n, Random rng, float amp) { for (int i = 0; i < n; i++) p[i] = ((float)rng.NextDouble() * 2f - 1f) * amp; }

    private static float[] Last(ITensor t, int seq)
    {
        Assert.Equal(seq, t.Shape[0]);
        return new ReadOnlySpan<float>((void*)t.DataPointer, seq * VocabSize).Slice((seq - 1) * VocabSize, VocabSize).ToArray();
    }

    private static float MaxDiff(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    private static float[] Cpu(Fixture fx, int[] tok, int[] pos, ILoraAdapter? adapter, int[]? decodeTok = null, int[]? decodePos = null)
    {
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, VocabSize, HiddenSize);
        using var kv = new SimpleKvCache(m.AttentionLayerCount, fx.Config.NumKvHeads, fx.Config.HeadDim, fx.Config.MaxSequenceLength);
        using ITensor p = m.Forward(tok, pos, -1, kv, adapter);
        if (decodeTok is null) return Last(p, tok.Length);
        using ITensor d = m.Forward(decodeTok, decodePos!, -1, kv, adapter);
        return Last(d, decodeTok.Length);
    }

    private static float[] Gpu(Fixture fx, string ptx, int[] tok, int[] pos, ILoraAdapter? adapter, CudaMoeLoraHook.Mutant mutant = CudaMoeLoraHook.Mutant.None,
        int[]? decodeTok = null, int[]? decodePos = null, Action<CudaQwen3MoeHybridTransformerModel>? inspect = null, bool? tmpBf16 = false)   // F32 tmp pinned for the tight-bound and mutant tests (the product default is BF16 since 2026-12-03, #2126); null = the product default
    {
        using var m = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, VocabSize, HiddenSize, deviceId: 0, ptxDir: ptx);
        m.LoraMutation = mutant;
        m.LoraTmpBf16Override = tmpBf16;
        using var kv = new SimpleKvCache(m.AttentionLayerCount, fx.Config.NumKvHeads, fx.Config.HeadDim, fx.Config.MaxSequenceLength);
        using ITensor p = m.Forward(tok, pos, -1, kv, adapter);
        float[] result;
        if (decodeTok is null) result = Last(p, tok.Length);
        else { using ITensor d = m.Forward(decodeTok, decodePos!, -1, kv, adapter); result = Last(d, decodeTok.Length); }
        inspect?.Invoke(m);
        return result;
    }

    private void AssertClose(float[] cpu, float[] gpu, string what, float absTol = AbsTol, float relTol = RelTol)
    {
        for (int i = 0; i < cpu.Length; i++)
        {
            Assert.True(float.IsFinite(gpu[i]), $"{what}: non-finite CUDA logit at {i}");
            float bar = absTol + relTol * MathF.Abs(cpu[i]);
            Assert.True(MathF.Abs(cpu[i] - gpu[i]) <= bar, $"{what}: col {i} cpu={cpu[i]:F6} cuda={gpu[i]:F6} |diff|={MathF.Abs(cpu[i] - gpu[i]):E3} > {bar:E3}");
        }
    }

    private static readonly int[] Tok = [3, 1, 4, 2], Pos = [0, 1, 2, 3];

    /// <summary>#2228: the q8_0 stage-1 tmp is Qwen4-Exp only; on the Qwen3.5 / 3.6 MoE hybrid host <c>DOTLLM_LORA_TMP=q8_0</c> is ignored (BF16, one-time warning), never an error and never q8_0.</summary>
    [SkippableFact]
    public void Env_Q8_0_IsIgnored_OnTheQwen35HybridHost()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fixture.Build(seed: 11, moeIntermediate: 32);
        using var adapter = ExpertAdapter(fx.Config, alpha: 8f);
        float[] defaultRun = Gpu(fx, ptx!, Tok, Pos, adapter, tmpBf16: null);
        float[] q8Run = [];
        CudaMoeLoraHook.TmpStorage storage = default; bool allow = true; long applied = 0;
        using (new LoraTmpEnvScope("q8_0"))
            q8Run = Gpu(fx, ptx!, Tok, Pos, adapter, tmpBf16: null, inspect: m => { storage = m.StagedLoraHook!.StorageEffective; allow = m.StagedLoraHook.AllowQ8Tmp; applied = m.StagedLoraHook.AppliedSites; });
        Assert.False(allow);
        Assert.Equal(CudaMoeLoraHook.TmpStorage.Bf16, storage);
        Assert.True(applied > 0);
        Assert.Equal(1, CudaMoeLoraHook.Q8IgnoredWarnings);
        Assert.Equal(defaultRun, q8Run);   // ignored means the default arm, bit for bit
    }

    /// <summary>Prefill parity against the CPU oracle, with proof the adapter did something (effect size) and the hook ran on every expert it was routed to.</summary>
    [SkippableTheory]
    [InlineData(32)]   // hidden == MoE intermediate
    [InlineData(48)]   // non-square: a swapped in/out dim is detectable
    public void Prefill_WithExpertLora_MatchesCpu_AndTheAdapterHasARealEffect(int moeI)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fixture.Build(seed: 11, moeIntermediate: moeI);
        using var adapter = ExpertAdapter(fx.Config, alpha: 8f);
        float[] cpuBase = Cpu(fx, Tok, Pos, null), cpuLora = Cpu(fx, Tok, Pos, adapter);
        long applied = 0;
        float[] gpuBase = Gpu(fx, ptx!, Tok, Pos, null);
        float[] gpuLora = Gpu(fx, ptx!, Tok, Pos, adapter, inspect: m => applied = m.StagedLoraHook!.AppliedSites);
        float effect = MaxDiff(cpuBase, cpuLora);
        _out.WriteLine($"CPU effect {effect:E3}, CUDA effect {MaxDiff(gpuBase, gpuLora):E3}, applied sites {applied}");
        Assert.True(effect > EffectMin, $"the adapter barely moves the CPU logits ({effect:E3}); parity would be vacuous");
        Assert.True(MaxDiff(gpuBase, gpuLora) > EffectMin, "the adapter barely moves the CUDA logits");
        Assert.True(applied >= 3, $"the hook ran on only {applied} expert projections");
        AssertClose(cpuBase, gpuBase, "base");
        AssertClose(cpuLora, gpuLora, "adapted prefill");
    }

    /// <summary>The F32 tmp (<c>DOTLLM_LORA_TMP=f32</c>) matches the CPU oracle within the tight bound and the BF16 tmp (the default since 2026-12-03) within its own looser one; the two differ only by the tmp rounding.</summary>
    [SkippableTheory]
    [InlineData(32)]
    [InlineData(48)]
    public void Prefill_WithExpertLora_BothTmpModesMatchCpu(int moeI)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fixture.Build(seed: 11, moeIntermediate: moeI);
        using var adapter = ExpertAdapter(fx.Config, alpha: 8f);
        float[] cpu = Cpu(fx, Tok, Pos, adapter);
        float[] bf = Gpu(fx, ptx!, Tok, Pos, adapter, tmpBf16: true);
        float[] f32 = Gpu(fx, ptx!, Tok, Pos, adapter, tmpBf16: false);
        AssertClose(cpu, f32, "F32 tmp (the opt-out)");
        AssertClose(cpu, bf, "BF16 tmp (the default)", BfAbsTol, BfRelTol);
        _out.WriteLine($"BF16 vs F32 tmp max |dlogit| {MaxDiff(bf, f32):E3}");
    }

    /// <summary>With no override and no <c>DOTLLM_LORA_TMP</c> the routed-expert delta stores tmp as BF16 (bit-identical to the explicit BF16 arm, and different from F32), so the product default is the loose-bound arm above (#2126).</summary>
    [SkippableFact]
    public void DefaultTmp_IsBf16()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP") is not null, "DOTLLM_LORA_TMP is set");
        using var fx = Fixture.Build(seed: 11, moeIntermediate: 32);
        using var adapter = ExpertAdapter(fx.Config, alpha: 8f);
        float[] def = Gpu(fx, ptx!, Tok, Pos, adapter, tmpBf16: null);
        float[] bf = Gpu(fx, ptx!, Tok, Pos, adapter, tmpBf16: true);
        float[] f32 = Gpu(fx, ptx!, Tok, Pos, adapter, tmpBf16: false);
        Assert.True(MaxDiff(bf, f32) > 0, "fixture control: BF16 and F32 tmp must differ for this test to tell the default apart");
        Assert.Equal(bf, def);
    }

    /// <summary>Decode (one token, the path that used to take the device-routed / grouped GEMV bodies) with the adapter, after an adapted prefill.</summary>
    [SkippableTheory]
    [InlineData(32)]
    [InlineData(48)]
    public void PrefillThenDecode_WithExpertLora_MatchesCpu(int moeI)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fixture.Build(seed: 31, moeIntermediate: moeI);
        using var adapter = ExpertAdapter(fx.Config, alpha: 8f, seed: 3);
        int[] pt = [5, 0, 3], pp = [0, 1, 2], dt = [7], dp = [3];
        AssertClose(Cpu(fx, pt, pp, adapter, dt, dp), Gpu(fx, ptx!, pt, pp, adapter, decodeTok: dt, decodePos: dp), "adapted decode");
    }

    /// <summary>Null adapter is the base path bit for bit; a scale-0 adapter leaves every logit bit-identical (cuBLAS beta=1, alpha=0).</summary>
    [SkippableTheory]
    [InlineData(32)]
    [InlineData(48)]
    public void NullAndZeroScaleAdapter_AreBitIdenticalToBase(int moeI)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fixture.Build(seed: 11, moeIntermediate: moeI);
        using var zero = ExpertAdapter(fx.Config, alpha: 0f);
        float[] b = Gpu(fx, ptx!, Tok, Pos, null);
        Assert.Equal(b, Gpu(fx, ptx!, Tok, Pos, zero));
    }

    /// <summary>Each deliberate mistake must fail the parity check the real implementation passes (and must change the output, so it cannot pass by being inert).</summary>
    [SkippableTheory]
    [InlineData(CudaMoeLoraHook.Mutant.WrongExpert, 32)]
    [InlineData(CudaMoeLoraHook.Mutant.WrongExpert, 48)]
    [InlineData(CudaMoeLoraHook.Mutant.DropScale, 32)]
    [InlineData(CudaMoeLoraHook.Mutant.DropScale, 48)]
    [InlineData(CudaMoeLoraHook.Mutant.SkipAll, 32)]
    [InlineData(CudaMoeLoraHook.Mutant.SkipAll, 48)]
    [InlineData(CudaMoeLoraHook.Mutant.SwapDims, 48)]   // only the non-square fixture can see a swapped in/out dim
    public void Mutants_AreCaughtByTheCpuParityCheck(CudaMoeLoraHook.Mutant mutant, int moeI)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fixture.Build(seed: 11, moeIntermediate: moeI);
        using var adapter = ExpertAdapter(fx.Config, alpha: 8f);
        float[] cpu = Cpu(fx, Tok, Pos, adapter);
        AssertClose(cpu, Gpu(fx, ptx!, Tok, Pos, adapter), "control (real implementation)");
        float[] bad = Gpu(fx, ptx!, Tok, Pos, adapter, mutant);
        Assert.True(MaxDiff(cpu, bad) > AbsTol + RelTol * 5, $"{mutant} survived: it stays within {MaxDiff(cpu, bad):E3} of the CPU oracle");
    }

    /// <summary>
    /// Documents why the non-square fixture exists: with hidden == MoE intermediate the SwapDims mutant is EQUIVALENT (it still matches the CPU oracle), so the
    /// square fixture alone could never catch a swapped in/out dim in the expert delta.
    /// </summary>
    [SkippableFact]
    public void SwapDims_IsInvisibleOnTheSquareFixture()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fixture.Build(seed: 11, moeIntermediate: 32);
        using var adapter = ExpertAdapter(fx.Config, alpha: 8f);
        AssertClose(Cpu(fx, Tok, Pos, adapter), Gpu(fx, ptx!, Tok, Pos, adapter, CudaMoeLoraHook.Mutant.SwapDims), "SwapDims on a square fixture");
    }

    /// <summary>On the non-square fixture an adapter whose expert factors are declared with swapped in/out dims is refused before any compute, naming the site.</summary>
    [SkippableFact]
    public void SwappedInOutDims_AreRefusedOnTheNonSquareFixture()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fixture.Build(seed: 11, moeIntermediate: 48);
        int hidden = fx.Config.HiddenSize, inter = fx.Config.Moe!.MoeIntermediateSize;
        Assert.NotEqual(hidden, inter);
        using var adapter = new LoraAdapter("swapped", Rank, 8f, ["experts.gate_proj"]);
        nint b = LoraAdapter.AllocAligned((long)Rank * inter), a = LoraAdapter.AllocAligned((long)hidden * Rank);
        Fill((float*)b, Rank * inter, new Random(1), 0.1f); Fill((float*)a, hidden * Rank, new Random(2), 0.1f);
        adapter.AddLayerWeights(0, "mlp.experts.0.gate_proj", new LoraLayerWeights(a, b, inter, hidden));   // gate is hidden -> inter; this is inter -> hidden
        var ex = Assert.Throws<LoraNotSupportedException>(() => Gpu(fx, ptx!, Tok, Pos, adapter));
        Assert.Contains("mlp.experts.0.gate_proj", ex.Message);
        Assert.Contains("shape", ex.Message);
    }

    /// <summary>An adapter with a target that has no hook (an unknown projection) is refused whole, naming the site, before anything runs (#2121 hooked the other non-expert targets, #2131 the router).</summary>
    [SkippableFact]
    public void AdapterWithAnUnhookedTarget_IsRefusedWhole()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fixture.Build(seed: 11);
        using var adapter = ExpertAdapter(fx.Config, alpha: 8f);
        nint b = LoraAdapter.AllocAligned((long)Rank * HiddenSize), a = LoraAdapter.AllocAligned((long)HiddenSize * Rank);
        Fill((float*)b, Rank * HiddenSize, new Random(1), 0.1f); Fill((float*)a, HiddenSize * Rank, new Random(2), 0.1f);
        adapter.AddLayerWeights(0, "ssm_alpha_proj", new LoraLayerWeights(a, b, HiddenSize, HiddenSize));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Gpu(fx, ptx!, Tok, Pos, adapter));
        Assert.Contains("ssm_alpha_proj", ex.Message);
    }
}
