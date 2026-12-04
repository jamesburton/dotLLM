using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Router (<c>mlp.gate</c>) and shared-expert gate vector (<c>mlp.shared_expert_gate</c>) LoRA on the CUDA Qwen3.5 / 3.6 MoE hybrid (#2131): the CUDA mirror of
/// <c>Qwen3MoeHybridRoutingLoraTests</c> (CPU, itself checked against merged weights with identical expert selections). The CPU model with the adapter is the oracle; the router delta joins the logits
/// before softmax / top-k in <c>CudaMoeFfn</c>, the gate-vector delta the gate logit before the sigmoid (while the adapter targets the site the fused logit+sigmoid kernel is replaced by a GEMV, the delta
/// and an in-place sigmoid). A router adapter can move the routing, so the CPU oracle runs the same adapter and the adapter is shown (CPU-side, in the CPU suite) to flip selections; here the
/// <see cref="CudaMoeLoraHook.Mutant.SkipRouting"/> / wrong-layer mutants must fail the parity check.
/// <b>Not run on the dev host (no NVIDIA GPU, and the RTX 3060 box is shared): the CUDA test list in the PR is for the box owner to route.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen3MoeHybridRoutingLoraTests
{
    private const float AbsTol = 2e-3f, RelTol = 5e-3f, EffectFrac = 0.003f, MutantFrac = 0.05f, EffectMin = 2e-3f;
    private const float RouterAmp = 0.5f, GateAmp = 0.5f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];
    private readonly ITestOutputHelper _out;
    public CudaQwen3MoeHybridRoutingLoraTests(ITestOutputHelper output) => _out = output;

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

    private static float[] Rows(ITensor t, int seq)
    {
        Assert.Equal(seq, t.Shape[0]);
        return new ReadOnlySpan<float>((void*)t.DataPointer, seq * Fx.VocabSize).ToArray();
    }

    private static float MaxDiff(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    private static float[] Cpu(Fx fx, ILoraAdapter? adapter, bool decode)
    {
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
        using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = Rows(p, Tok.Length);
        if (!decode) return r;
        using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);
        return r.Concat(Rows(d, 1)).ToArray();
    }

    private static float[] Gpu(Fx fx, string ptx, ILoraAdapter? adapter, bool decode, CudaMoeLoraHook.Mutant mutant = CudaMoeLoraHook.Mutant.None, Action<CudaQwen3MoeHybridTransformerModel>? inspect = null)
    {
        using var m = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden, deviceId: 0, ptxDir: ptx);
        m.LoraMutation = mutant;
        using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = Rows(p, Tok.Length);
        if (decode) { using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter); r = r.Concat(Rows(d, 1)).ToArray(); }
        inspect?.Invoke(m);
        return r;
    }

    private void AssertClose(float[] cpu, float[] gpu, string what, float effect)
    {
        Assert.Equal(cpu.Length, gpu.Length);
        for (int i = 0; i < cpu.Length; i++)
        {
            Assert.True(float.IsFinite(gpu[i]), $"{what}: non-finite CUDA logit at {i}");
            float bar = AbsTol + RelTol * MathF.Abs(cpu[i]) + EffectFrac * effect;
            Assert.True(MathF.Abs(cpu[i] - gpu[i]) <= bar, $"{what}: col {i} cpu={cpu[i]:F6} cuda={gpu[i]:F6} |diff|={MathF.Abs(cpu[i] - gpu[i]):E3} > {bar:E3}");
        }
    }

    public static IEnumerable<object[]> Cases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            yield return [l, Qwen3MoeHybridLora.RouterSite];
            yield return [l, Qwen3MoeHybridLora.SharedGateVectorSite];
        }
    }

    /// <summary>One routing site on one layer, alone: CUDA matches the CPU oracle, the adapter has a real effect, and the hook ran at the site.</summary>
    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void SingleRoutingSite_MatchesCpu_AndHasARealEffect(int layer, string site)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter($"r-{layer}-{site}", [(layer, site)], rank: 3, alpha: 6f, amplitude: site == Qwen3MoeHybridLora.RouterSite ? RouterAmp : GateAmp, narrowToF16: true);
        float[] cpuBase = Cpu(fx, null, false), cpu = Cpu(fx, adapter, false);
        long applied = 0;
        float[] gpu = Gpu(fx, ptx!, adapter, false, inspect: m => applied = m.StagedLoraHook!.AppliedSites);
        float effect = MaxDiff(cpuBase, cpu);
        _out.WriteLine($"layer {layer} '{site}': CPU effect {effect:E3}, applied {applied}");
        Assert.True(effect > EffectMin, $"the adapter barely moves the CPU logits ({effect:E3}); parity would be vacuous");
        Assert.True(applied >= 1, "the CUDA hook never reached the site");
        AssertClose(cpu, gpu, $"layer {layer} '{site}'", effect);
    }

    /// <summary>Every site (experts and routing included) in one adapter: prefill, and prefill + a decode step through the KV cache.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllSitesIncludingRouting_MatchCpu(bool decode)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true).Concat(Fx.RoutingSites()), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        float[] cpuBase = Cpu(fx, null, decode), cpu = Cpu(fx, adapter, decode);
        float effect = MaxDiff(cpuBase, cpu);
        Assert.True(effect > EffectMin);
        AssertClose(cpu, Gpu(fx, ptx!, adapter, decode), "all sites", effect);
    }

    /// <summary>A zero-scale routing adapter leaves the logits bit-identical to the base (the decomposed gate path is not taken at scale 0).</summary>
    [SkippableFact]
    public void ZeroScaleRoutingAdapter_IsBitIdenticalToBase()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var zero = Fx.BuildAdapter("zero", Fx.RoutingSites(), rank: 2, alpha: 0f, narrowToF16: true);
        Assert.Equal(Gpu(fx, ptx!, null, true).Select(BitConverter.SingleToInt32Bits), Gpu(fx, ptx!, zero, true).Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>Mutants must fail the CPU parity check: routing sites dropped, delta of the other layer of the pair.</summary>
    [SkippableTheory]
    [InlineData(CudaMoeLoraHook.Mutant.SkipRouting)]
    [InlineData(CudaMoeLoraHook.Mutant.WrongLayer)]
    [InlineData(CudaMoeLoraHook.Mutant.DropScale)]
    public void Mutants_AreCaughtByTheCpuParityCheck(CudaMoeLoraHook.Mutant mutant)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("routing", Fx.RoutingSites(), rank: 3, alpha: 6f, amplitude: 0.4f, narrowToF16: true);
        float[] cpuBase = Cpu(fx, null, false), cpu = Cpu(fx, adapter, false);
        float effect = MaxDiff(cpuBase, cpu);
        Assert.True(effect > EffectMin);
        AssertClose(cpu, Gpu(fx, ptx!, adapter, false), "unmutated", effect);
        Assert.True(MaxDiff(cpu, Gpu(fx, ptx!, adapter, false, mutant)) > MutantFrac * effect, $"mutant {mutant} survived the CPU parity check");
    }
}
