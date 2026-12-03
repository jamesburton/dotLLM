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
/// Runtime LoRA on the NON-expert targets of the CUDA Qwen3.5 / 3.6 MoE hybrid (#2121): the CUDA mirror of <c>Qwen3MoeHybridNonExpertLoraTests</c>. The CPU model (itself checked against
/// merged weights by that suite) is the oracle, on the same non-square 4-layer fixture (GDN, GDN, attention, attention; hidden 32, MoE 48, shared 40). Each site is run alone on each of its
/// two layers, then all sites together (prefill, and prefill + decode through a KV cache), with the BF16 gate-narrowing route, both stage-1 tmp modes, null / zero-scale identity, and the
/// hook mutants (skip non-expert sites, wrong layer, dropped scale) which must each fail the parity check.
/// <b>Not run on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen3MoeHybridNonExpertLoraTests
{
    // The CUDA factors are narrowed to F16 (the #2101 staging) while the CPU's are F32. That narrowing moves the logits in proportion to the adapter's effect (these adapters shift logits by
    // ~2), not by a fixed amount, so the bound scales with the effect: a fixed absolute bound tuned to one draw fails on the next (the 5.6e-3 vs 4.9e-3 near-misses). Calibrated CPU-side in
    // Qwen3MoeHybridNonExpertLoraTests.F16FactorNarrowing_ErrorIsSmallAgainstTheEffect_OverManySeeds: median error 0.1-0.3% of the effect over 36 draws, the draws these tests use (fixture
    // seed 5, adapter seed 11) at 0.16-0.30%, a heavy tail to 4% from top-k routing flips on other draws. The bound is 1% of the effect (F32 tmp) / 3% (opt-in BF16 tmp, which also rounds
    // the stage-1 sum to 2^-9), plus the fixed floor below. A mutant must clear 10% of the effect, ten times the bound, so a near-bound control cannot hide one.
    private const float AbsTol = 2e-3f, RelTol = 5e-3f, EffectFrac = 0.01f, BfEffectFrac = 0.03f, MutantFrac = 0.10f, EffectMin = 2e-3f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];
    private readonly ITestOutputHelper _out;
    public CudaQwen3MoeHybridNonExpertLoraTests(ITestOutputHelper output) => _out = output;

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

    private static float[] Gpu(Fx fx, string ptx, ILoraAdapter? adapter, bool decode, CudaMoeLoraHook.Mutant mutant = CudaMoeLoraHook.Mutant.None, bool? tmpBf16 = null,
        Action<CudaQwen3MoeHybridTransformerModel>? inspect = null)
    {
        using var m = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden, deviceId: 0, ptxDir: ptx);
        m.LoraMutation = mutant;
        m.LoraTmpBf16Override = tmpBf16;
        using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = Rows(p, Tok.Length);
        if (decode) { using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter); r = r.Concat(Rows(d, 1)).ToArray(); }
        inspect?.Invoke(m);
        return r;
    }

    private void AssertClose(float[] cpu, float[] gpu, string what, float effect, float effectFrac = EffectFrac)
    {
        Assert.Equal(cpu.Length, gpu.Length);
        for (int i = 0; i < cpu.Length; i++)
        {
            Assert.True(float.IsFinite(gpu[i]), $"{what}: non-finite CUDA logit at {i}");
            float bar = AbsTol + RelTol * MathF.Abs(cpu[i]) + effectFrac * effect;
            Assert.True(MathF.Abs(cpu[i] - gpu[i]) <= bar, $"{what}: col {i} cpu={cpu[i]:F6} cuda={gpu[i]:F6} |diff|={MathF.Abs(cpu[i] - gpu[i]):E3} > {bar:E3}");
        }
    }

    private static IEnumerable<(int Layer, string Proj)> Group(int layer, string site)
        => site.StartsWith("experts.", StringComparison.Ordinal)
            ? Enumerable.Range(0, Fx.NumExperts).Select(e => (layer, $"mlp.experts.{e}.{site["experts.".Length..]}"))
            : [(layer, site)];

    public static IEnumerable<object[]> SiteCases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            bool gdn = Fx.Kinds[l] == DotLLM.Core.Models.HybridLayerKind.GatedDeltaNet;
            string[] own = gdn ? ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"] : ["q_proj", "k_proj", "v_proj", "o_proj"];
            foreach (string s in own.Concat(["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"]))
                yield return [l, s];
        }
    }

    /// <summary>One non-expert site on one layer, alone: CUDA matches the CPU oracle, the adapter has a real effect, and the hook ran at the site.</summary>
    [SkippableTheory]
    [MemberData(nameof(SiteCases))]
    public void SingleSite_MatchesCpu_AndHasARealEffect(int layer, string site)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter($"one-{layer}-{site}", Group(layer, site), rank: 3, alpha: 6f);
        float[] cpuBase = Cpu(fx, null, false), cpu = Cpu(fx, adapter, false);
        long applied = 0;
        float[] gpu = Gpu(fx, ptx!, adapter, false, inspect: m => applied = m.StagedLoraHook!.AppliedSites);
        float effect = MaxDiff(cpuBase, cpu);
        _out.WriteLine($"layer {layer} '{site}': CPU effect {effect:E3}, applied {applied}");
        Assert.True(effect > EffectMin, $"the adapter barely moves the CPU logits ({effect:E3}); parity would be vacuous");
        Assert.True(applied >= 1, "the CUDA hook never reached the site");
        AssertClose(cpu, gpu, $"layer {layer} '{site}'", effect);
    }

    /// <summary>Every site (experts included) in one adapter: prefill, and prefill + a decode step through the KV cache, in both stage-1 tmp modes (BF16 against its looser bound).</summary>
    [SkippableTheory]
    [InlineData(false, null)]
    [InlineData(true, null)]
    [InlineData(true, true)]
    public void AllSites_MatchCpu(bool decode, bool? tmpBf16)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.3f);
        float[] cpu = Cpu(fx, adapter, decode);
        float[] gpu = Gpu(fx, ptx!, adapter, decode, tmpBf16: tmpBf16);
        float effect = MaxDiff(Cpu(fx, null, decode), cpu);
        Assert.True(effect > EffectMin);
        if (tmpBf16 == true) AssertClose(cpu, gpu, "BF16 tmp", effect, BfEffectFrac); else AssertClose(cpu, gpu, "F32 tmp", effect);
    }

    /// <summary>The BF16-narrowed GDN gate route (#2089; alpha/beta run through a different GEMM) carries the in_proj_a / in_proj_b delta too.</summary>
    [SkippableFact]
    public void BF16NarrowedGdnGates_StillCarryTheirDelta()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        bool saved = CudaQwen3MoeHybridTransformerModel.GdnGateBf16NarrowEnabled;
        try
        {
            CudaQwen3MoeHybridTransformerModel.GdnGateBf16NarrowEnabled = true;
            using var fx = Fx.Build(5);
            fx.MaskGatesToExactBf16();
            using var adapter = Fx.BuildAdapter("gates", [(0, "in_proj_a"), (0, "in_proj_b"), (1, "in_proj_a"), (1, "in_proj_b")], rank: 3, alpha: 6f);
            float[] cpuBase = Cpu(fx, null, false), cpu = Cpu(fx, adapter, false);
            float effect = MaxDiff(cpuBase, cpu);
            Assert.True(effect > EffectMin);
            AssertClose(cpu, Gpu(fx, ptx!, adapter, false), "BF16-narrowed gates + LoRA", effect);
        }
        finally { CudaQwen3MoeHybridTransformerModel.GdnGateBf16NarrowEnabled = saved; }
    }

    /// <summary>A scale-0 adapter leaves every logit bit-identical to the base run (the launch is skipped); a live one does not.</summary>
    [SkippableFact]
    public void NullAndZeroScale_AreBitIdenticalToBase()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var zero = Fx.BuildAdapter("zero", Fx.AllSites(true), rank: 2, alpha: 0f);
        using var live = Fx.BuildAdapter("live", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.3f);
        float[] b = Gpu(fx, ptx!, null, true);
        Assert.Equal(b, Gpu(fx, ptx!, zero, true));
        Assert.True(MaxDiff(b, Gpu(fx, ptx!, live, true)) > EffectMin);
    }

    /// <summary>Each deliberate mistake must fail the CPU parity the real implementation passes, and must change the output so it cannot pass by being inert.</summary>
    [SkippableTheory]
    [InlineData(CudaMoeLoraHook.Mutant.SkipNonExpert)]
    [InlineData(CudaMoeLoraHook.Mutant.WrongLayer)]
    [InlineData(CudaMoeLoraHook.Mutant.DropScale)]
    [InlineData(CudaMoeLoraHook.Mutant.SkipAll)]
    public void Mutants_AreCaughtByTheCpuParityCheck(CudaMoeLoraHook.Mutant mutant)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("nonexpert", Fx.AllSites(withExperts: false), rank: 3, alpha: 6f);
        float[] cpu = Cpu(fx, adapter, false);
        float effect = MaxDiff(Cpu(fx, null, false), cpu);
        AssertClose(cpu, Gpu(fx, ptx!, adapter, false), "control (real implementation)", effect);
        float[] bad = Gpu(fx, ptx!, adapter, false, mutant);
        Assert.True(MaxDiff(cpu, bad) > MutantFrac * effect, $"{mutant} survived: it stays within {MaxDiff(cpu, bad):E3} of the CPU oracle (effect {effect:E3}, needs > {MutantFrac * effect:E3})");
    }

    /// <summary>The non-expert sites are applied on top of the expert sites: dropping them (the pre-#2121 behaviour) is visible against an adapter that also targets them.</summary>
    [SkippableFact]
    public void SkippingTheNonExpertSites_IsVisibleOnAnAdapterThatTargetsThem()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.3f);
        float[] cpu = Cpu(fx, adapter, false);
        float effect = MaxDiff(Cpu(fx, null, false), cpu);
        AssertClose(cpu, Gpu(fx, ptx!, adapter, false), "control", effect);
        Assert.True(MaxDiff(cpu, Gpu(fx, ptx!, adapter, false, CudaMoeLoraHook.Mutant.SkipNonExpert)) > MutantFrac * effect);
    }

    /// <summary>Hooks without a site, a site on the wrong layer kind and a misfit shape are refused before any device work, as on the CPU.</summary>
    [SkippableTheory]
    [InlineData("mlp.gate", 0, 32, 4)]
    [InlineData("mlp.shared_expert_gate", 0, 32, 1)]
    [InlineData("q_proj", 0, 32, 96)]            // an attention site on a GDN layer
    [InlineData("in_proj_qkv", 2, 32, 40)]       // a GDN site on an attention layer
    [InlineData("q_proj", 2, 96, 32)]            // swapped in/out dims
    [InlineData("mlp.shared_expert.down_proj", 0, 40, 33)]
    public void AnUnhookedOrMisfitSite_IsRefusedBeforeAnyDeviceWork(string proj, int layer, int inDim, int outDim)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = new LoraAdapter("probe", 2, 4f, ["fixture"]);
        adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned(outDim * 2L), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Gpu(fx, ptx!, adapter, false));
        Assert.Contains(proj, ex.Message);
    }
}
