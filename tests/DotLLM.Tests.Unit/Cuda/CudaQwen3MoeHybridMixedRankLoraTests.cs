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
using Mixed = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridMixedRankLoraTests;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// CUDA mirror of <c>Qwen3MoeHybridMixedRankLoraTests</c> (#2172): an adapter whose every site has its own rank (1..5) and scale, so the staged F16 factors (<c>CudaLoraWeightsF16</c>:
/// per-site rank and scale out of <c>TryGet</c>) and each fused-kernel launch (rank per call, tmp sized from the adapter's maximum rank) are exercised with a rank that differs from the
/// adapter's. The CPU model (itself checked against merged weights) is the oracle, with F16-rounded factors so both run the same values.
/// <b>Not run on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen3MoeHybridMixedRankLoraTests
{
    private const float AbsTol = 2e-3f, RelTol = 5e-3f, EffectFrac = 0.003f, BfEffectFrac = 0.02f, EffectMin = 2e-3f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];
    private readonly ITestOutputHelper _out;
    public CudaQwen3MoeHybridMixedRankLoraTests(ITestOutputHelper output) => _out = output;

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

    private static float[] Gpu(Fx fx, string ptx, ILoraAdapter? adapter, bool decode, bool? tmpBf16 = null)
    {
        using var m = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden, deviceId: 0, ptxDir: ptx);
        m.LoraTmpBf16Override = tmpBf16;
        using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = Rows(p, Tok.Length);
        if (decode) { using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter); r = r.Concat(Rows(d, 1)).ToArray(); }
        return r;
    }

    private static void AssertClose(float[] cpu, float[] gpu, string what, float effect, float effectFrac = EffectFrac)
    {
        Assert.Equal(cpu.Length, gpu.Length);
        for (int i = 0; i < cpu.Length; i++)
        {
            Assert.True(float.IsFinite(gpu[i]), $"{what}: non-finite CUDA logit at {i}");
            float bar = AbsTol + RelTol * MathF.Abs(cpu[i]) + effectFrac * effect;
            Assert.True(MathF.Abs(cpu[i] - gpu[i]) <= bar, $"{what}: col {i} cpu={cpu[i]:F6} cuda={gpu[i]:F6} |diff|={MathF.Abs(cpu[i] - gpu[i]):E3} > {bar:E3}");
        }
    }

    private static LoraAdapter Build(IEnumerable<(int Layer, string Proj)> sites)
        => Fx.BuildAdapter("mixed", sites, Mixed.MaxRank, Mixed.DefaultAlpha, amplitude: 0.1f, narrowToF16: true, perSite: Mixed.PerSite);

    /// <summary>Every site (experts included) at its own rank and scale: prefill, and prefill + a decode step, F32 tmp and BF16 tmp.</summary>
    [SkippableTheory]
    [InlineData(false, null)]
    [InlineData(true, null)]
    [InlineData(true, true)]
    public void AllSites_MixedRankAndScale_MatchCpu(bool decode, bool? tmpBf16)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Build(Fx.AllSites(withExperts: true));
        float[] cpu = Cpu(fx, adapter, decode);
        float effect = MaxDiff(Cpu(fx, null, decode), cpu);
        _out.WriteLine($"effect {effect:E3}");
        Assert.True(effect > EffectMin, $"the adapter barely moves the CPU logits ({effect:E3}); parity would be vacuous");
        AssertClose(cpu, Gpu(fx, ptx!, adapter, decode, tmpBf16), tmpBf16 == true ? "BF16 tmp" : "F32 tmp", effect, tmpBf16 == true ? BfEffectFrac : EffectFrac);
    }

    /// <summary>Each non-expert site type alone on the GDN layers (a site whose rank is not the adapter's maximum), and a blend weight over the whole adapter.</summary>
    [SkippableTheory]
    [InlineData("in_proj_qkv")] [InlineData("in_proj_z")] [InlineData("in_proj_a")] [InlineData("in_proj_b")] [InlineData("out_proj")]
    [InlineData("mlp.shared_expert.up_proj")] [InlineData("mlp.shared_expert.down_proj")]
    public void SingleSite_MixedRank_MatchesCpu(string site)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Build([(0, site), (1, site)]);
        float[] cpu = Cpu(fx, adapter, false);
        float effect = MaxDiff(Cpu(fx, null, false), cpu);
        Assert.True(effect > EffectMin, $"'{site}' barely moves the CPU logits ({effect:E3})");
        AssertClose(cpu, Gpu(fx, ptx!, adapter, false), $"'{site}'", effect);
    }

    [SkippableFact]
    public void BlendWeight_OverAMixedRankAdapter_MatchesCpu()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Build(Fx.AllSites(withExperts: true));
        var view = new ScaledLoraAdapter(adapter, 0.5f);
        float[] cpu = Cpu(fx, view, false);
        float effect = MaxDiff(Cpu(fx, null, false), cpu);
        Assert.True(effect > EffectMin);
        AssertClose(cpu, Gpu(fx, ptx!, view, false), "weighted", effect);
    }
}
