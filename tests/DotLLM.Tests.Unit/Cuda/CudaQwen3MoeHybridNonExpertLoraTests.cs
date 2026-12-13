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
    // These tests measure the IMPLEMENTATION, not the storage format: every adapter is built with factors already rounded to F16 (narrowToF16), which is exactly what the device holds, so the
    // F32 CPU oracle and the F16-staged CUDA model run the SAME values and differ only by accumulation order (CUDA itself is deterministic: the same adapter in a fresh model differs by 0).
    // The F16-vs-F32 factor storage effect is reported separately, CPU-side, in Qwen3MoeHybridNonExpertLoraTests.F16FactorNarrowing_ErrorIsSmallAgainstTheEffect_OverManySeeds (median
    // 0.16% of the effect, a tail to 4% from top-k routing flips). Remaining bound: a fixed floor plus a small fraction of the effect for order of summation (and for the opt-in BF16 tmp, which
    // rounds the stage-1 sum to 2^-9, a larger fraction). A mutant must clear 5% of the effect (16x this bound), so a near-bound control cannot hide one.
    private const float AbsTol = 2e-3f, RelTol = 5e-3f, EffectFrac = 0.003f, BfEffectFrac = 0.02f, MutantFrac = 0.05f, EffectMin = 2e-3f;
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

    private static float[] Gpu(Fx fx, string ptx, ILoraAdapter? adapter, bool decode, CudaMoeLoraHook.Mutant mutant = CudaMoeLoraHook.Mutant.None, bool? tmpBf16 = false,   // F32 tmp pinned for the tight-bound and mutant tests (the product default is BF16 since 2026-12-03, #2126); null = the product default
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
        using var adapter = Fx.BuildAdapter($"one-{layer}-{site}", Group(layer, site), rank: 3, alpha: 6f, narrowToF16: true);
        float[] cpuBase = Cpu(fx, null, false), cpu = Cpu(fx, adapter, false);
        long applied = 0;
        float[] gpu = Gpu(fx, ptx!, adapter, false, inspect: m => applied = m.StagedLoraHook!.AppliedSites);
        float effect = MaxDiff(cpuBase, cpu);
        _out.WriteLine($"layer {layer} '{site}': CPU effect {effect:E3}, applied {applied}");
        Assert.True(effect > EffectMin, $"the adapter barely moves the CPU logits ({effect:E3}); parity would be vacuous");
        Assert.True(applied >= 1, "the CUDA hook never reached the site");
        AssertClose(cpu, gpu, $"layer {layer} '{site}'", effect);
    }

    /// <summary>With no override and no <c>DOTLLM_LORA_TMP</c> every site stores tmp as BF16 (bit-identical to the explicit BF16 arm, different from F32), so the product default is covered by the BF16 bound in <see cref="AllSites_MatchCpu"/> (#2126).</summary>
    /// <summary>
    /// #2143: an adapter the registry released is freed by BASE-only traffic (no adapter forward follows) and by the server's idle drain
    /// (<see cref="DotLLM.Core.Models.IModel.DrainReleasedLoraAdapters"/>), also when the model staged a VIEW of it (the registry releases the inner instance).
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AReleasedAdapter_IsFreed_ByBaseOnlyTraffic_AndByAnIdleDrain(bool stagedThroughAView)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var a = Fx.BuildAdapter("released-a", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        using var b = Fx.BuildAdapter("released-b", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        ILoraAdapter View(ILoraAdapter x) => stagedThroughAView ? new ScaledLoraAdapter(x, 1f) : x;
        using var m = CudaQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden, deviceId: 0, ptxDir: ptx);

        using (var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen)) using (m.Forward(Tok, Pos, -1, kv, View(a))) { }
        Assert.NotNull(m.StagedLoraHook);
        LoraAdapterLifetime.NotifyReleased(a);                                   // the registry releases its own instance, never the view
        using (var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen)) using (m.Forward(Tok, Pos, -1, kv)) { }   // base-only traffic
        Assert.Null(m.StagedLoraHook);

        using (var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen)) using (m.Forward(Tok, Pos, -1, kv, View(b))) { }
        Assert.NotNull(m.StagedLoraHook);
        LoraAdapterLifetime.NotifyReleased(b);
        m.DrainReleasedLoraAdapters();                                           // an idle model: the server's drain, under its gate
        Assert.Null(m.StagedLoraHook);
    }

    [SkippableFact]
    public void DefaultTmp_IsBf16()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP") is not null, "DOTLLM_LORA_TMP is set");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        float[] def = Gpu(fx, ptx!, adapter, true, tmpBf16: null);
        float[] bf = Gpu(fx, ptx!, adapter, true, tmpBf16: true);
        Assert.True(MaxDiff(bf, Gpu(fx, ptx!, adapter, true, tmpBf16: false)) > 0, "fixture control: BF16 and F32 tmp must differ for this test to tell the default apart");
        Assert.Equal(bf, def);
    }

    /// <summary>Every site (experts included) in one adapter: prefill, and prefill + a decode step through the KV cache, in both stage-1 tmp modes (BF16 against its looser bound).</summary>
    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void AllSites_MatchCpu(bool decode, bool? tmpBf16)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        float[] cpu = Cpu(fx, adapter, decode);
        float[] gpu = Gpu(fx, ptx!, adapter, decode, tmpBf16: tmpBf16);
        float effect = MaxDiff(Cpu(fx, null, decode), cpu);
        Assert.True(effect > EffectMin);
        if (tmpBf16 == true) AssertClose(cpu, gpu, "BF16 tmp", effect, BfEffectFrac); else AssertClose(cpu, gpu, "F32 tmp", effect);
    }

    /// <summary>
    /// Isolates BF16 stage-1 tmp at a decode step, one site at a time (the all-sites BF16 + decode arm once showed one 0.062 logit error that Vulkan reproduced as a top-k near-tie flip on a
    /// large adapter, 12% of the effect on one draw of six): a defect in the BF16 tmp path at seqLen = 1 (tmp sizing / stride, a stale buffer, a wrong mode flag) would show on a single site here
    /// too, against the CPU model on the same F16-rounded factors, with the F32-tmp run as the control.
    /// </summary>
    [SkippableTheory]
    [InlineData(0, "in_proj_qkv")]
    [InlineData(1, "out_proj")]
    [InlineData(2, "q_proj")]
    [InlineData(3, "o_proj")]
    [InlineData(1, "mlp.shared_expert.down_proj")]
    [InlineData(2, "experts.down_proj")]
    public void Bf16Tmp_AtDecode_SingleSite_MatchesCpu_AndTheF32TmpControl(int layer, string site)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter($"bf16-{layer}-{site}", Group(layer, site), rank: 3, alpha: 6f, narrowToF16: true);
        float[] cpu = Cpu(fx, adapter, true);
        float effect = MaxDiff(Cpu(fx, null, true), cpu);
        Assert.True(effect > EffectMin);
        AssertClose(cpu, Gpu(fx, ptx!, adapter, true, tmpBf16: false), $"F32 tmp, decode, layer {layer} '{site}'", effect);
        AssertClose(cpu, Gpu(fx, ptx!, adapter, true, tmpBf16: true), $"BF16 tmp, decode, layer {layer} '{site}'", effect, BfEffectFrac);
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
            using var adapter = Fx.BuildAdapter("gates", [(0, "in_proj_a"), (0, "in_proj_b"), (1, "in_proj_a"), (1, "in_proj_b")], rank: 3, alpha: 6f, narrowToF16: true);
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
        using var zero = Fx.BuildAdapter("zero", Fx.AllSites(true), rank: 2, alpha: 0f, narrowToF16: true);
        using var live = Fx.BuildAdapter("live", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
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
        using var adapter = Fx.BuildAdapter("nonexpert", Fx.AllSites(withExperts: false), rank: 3, alpha: 6f, narrowToF16: true);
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
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f, narrowToF16: true);
        float[] cpu = Cpu(fx, adapter, false);
        float effect = MaxDiff(Cpu(fx, null, false), cpu);
        AssertClose(cpu, Gpu(fx, ptx!, adapter, false), "control", effect);
        Assert.True(MaxDiff(cpu, Gpu(fx, ptx!, adapter, false, CudaMoeLoraHook.Mutant.SkipNonExpert)) > MutantFrac * effect);
    }

    /// <summary>Hooks without a site, a site on the wrong layer kind and a misfit shape are refused before any device work, as on the CPU.</summary>
    [SkippableTheory]
    [InlineData("mlp.gate", 0, 32, 5)]   // wrong width (#2131: the router is hooked, shape-checked)
    [InlineData("mlp.shared_expert_gate", 0, 32, 2)]   // wrong width (#2131)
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
