using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;
using Kit = DotLLM.Tests.Unit.Models.Architectures.Gemma4LoraKit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA Gemma 4 / DiffusionGemma forward (#2159): q/k/v/o and the dense (shared) gate/up/down after the base GEMM of the F32 forward, F16 factors through the fused
/// <c>lora_delta_f16</c> kernel (F32 accumulate, any rank). Oracles: the CPU model under the same adapter, and the adapter MERGED into the F32 weights of an identical CUDA model (the
/// merged weights are narrowed to F16 on upload). Since #2142 the stage-1 tmp is BF16 by default, which moves the Gemma 4 logits by a few percent of the adapter's effect (the attention sites
/// amplify a relative 2^-9 rounding through QK-norm and a sharp softmax): that shift is PREDICTED on the CPU (<c>Gemma4LoraBf16PredictionCpuTests</c>, the BF16 round-to-nearest-even of tmp at the
/// kernel's store point) and asserted, never absorbed into a bound. The tight comparisons pin an F32 tmp; the BF16 default is asserted against the CPU emulation of BF16 and against the F32
/// run with a stated margin (3x the predicted shift). Bounds: a floor plus 3x the measured CUDA-vs-CPU drift of the BASE model plus a fraction of the effect. Mutants must each clear 5% of the effect. <b>13/13 passed on the RTX 3060 runner at PR head 7aee0349; the host-rule tests (batch admission, refused switch, tmp at staging, zero scale) were added after that run; their first runner run (88f711cc) failed on the arrange step (cached forward on the cacheless MoE model, an admission seam that could not express the tmp-only refusal), they were rewritten and are build-verified here until the runner reruns. The cacheless MoE forward is tracked in #2238.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaGemma4LoraTests : IDisposable
{
    private const float Floor = 2e-3f, DriftMult = 3f, EffectFrac = 0.02f, MutantFrac = 0.05f, EffectMin = 0.3f;
    private static readonly int[] Tok = [2, 5, 9, 13, 20, 21, 33, 40, 51, 60, 61], Pos = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    private const uint Seed = 0xC0FFEEu;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-cudag4lora-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;

    public CudaGemma4LoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ } }

    private static bool Cuda() => OperatingSystem.IsWindows()
        ? NativeLibrary.TryLoad("nvcuda.dll", out nint h) && Free(h) && DeviceOk()
        : NativeLibrary.TryLoad("libcuda.so.1", out nint h2) && Free(h2) && DeviceOk();
    private static bool Free(nint h) { NativeLibrary.Free(h); return true; }
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static bool DeviceOk() => CudaDevice.IsAvailable();

    private string Write(byte[] bytes) { string p = Path.Combine(_dir, $"{Guid.NewGuid():N}.gguf"); File.WriteAllBytes(p, bytes); return p; }

    private static byte[] Build(SyntheticGemma4Config cfg, bool diffusion) => diffusion ? SyntheticGemma4Gguf.BuildDiffusionGemma(cfg, Seed) : SyntheticGemma4Gguf.BuildGemma4(cfg, Seed);

    private static float[] Last(float[] flat, int vocab) => flat[^vocab..];

    private static float[] Cpu(string path, ILoraAdapter? adapter, int[] ids, int[] pos)
    {
        var (model, gguf, cfg) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
        {
            using ITensor t = model.Forward(ids, pos, -1, null, adapter, DotLLM.Core.Attention.AttentionMaskSpec.Causal);
            return Last(Kit.Flat(t), cfg.VocabSize);
        }
    }

    private static T Cu<T>(string path, Func<CudaTransformerModel, T> body)
    {
        using var gguf = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = CudaTransformerModel.LoadFromGguf(gguf, cfg, deviceId: 0);
        return body(model);
    }

    private static string s_lastVariant = "";   // which stage-1 tmp format and how many sites the last CuRun arm used (diagnostic print)

    private static float[] CuRun(string path, ILoraAdapter? adapter, Action<CudaTransformerModel>? configure = null, int[]? ids = null, int[]? pos = null)
        => Cu(path, m =>
        {
            m.Gemma4LoraTmpBf16Override = false;   // the tight comparisons pin an F32 stage-1 tmp; a test opts into BF16 through configure
            configure?.Invoke(m);
            using ITensor t = m.Forward(ids ?? Tok, pos ?? Pos, -1, null, adapter);
            s_lastVariant = adapter is null ? "no adapter" : $"lora_delta_f16 tmp={(m.Gemma4LoraLastTmpBf16 is true ? "BF16" : "F32")}, {m.Gemma4LoraAppliedSites} sites applied";
            return Last(Kit.Flat(t), m.Config.VocabSize);
        });

    /// <summary>Allowed distance between the device BF16-tmp arm and the CPU BF16 emulation (#2412): floor + 3 x CUDA-vs-CPU drift + 2 x the single-rounding shift (two independent roundings).</summary>
    private static float Bf16EmulationBound(float drift, float pTmp) => Floor + DriftMult * drift + 2f * pTmp;

    /// <summary>
    /// Mutant for <see cref="Bf16EmulationBound"/> (CPU only): the "device" arm is the CPU BF16 run of an adapter whose scale is wrong. The bound, computed with a drift
    /// 7x the 1.36e-3 measured on ZLUDA, must reject a half-scale, a 0.8-scale and a 0.95-scale arm (measured distances 0.78, 0.59, 0.15 against a bound of 0.062: the fixture amplifies a scale error ~3x).
    /// </summary>
    [Theory]
    [InlineData(0.5f, true)]
    [InlineData(0.8f, true)]
    [InlineData(0.95f, true)]
    public void Bf16EmulationBound_RejectsAWrongScaleArm(float scaleFactor, bool mustReject)
    {
        var cfg = Kit.MoeCfg; var spec = new Kit.Spec(Ffn: false);
        string basePath = Write(Build(cfg, false));
        using var adapter = Kit.BuildAdapter("bf16-bound-mutant", cfg, spec);
        using var wrong = Kit.BuildAdapter("bf16-bound-mutant-wrong", cfg, spec with { Alpha = spec.Alpha * scaleFactor });
        float[] cpuAd = Cpu(basePath, adapter, Tok, Pos);
        float[] emu = Kit.CpuRun(basePath, adapter, false, Tok, Pos, bf16Tmp: true);
        float[] wrongArm = Kit.CpuRun(basePath, wrong, false, Tok, Pos, bf16Tmp: true);
        float pTmp = Kit.MaxDiff(cpuAd, emu), bound = Bf16EmulationBound(1e-2f, pTmp), dist = Kit.MaxDiff(wrongArm, emu);
        _out.WriteLine($"scale x{scaleFactor}: wrong-arm distance {dist:E3} vs bound {bound:E3} (pTmp {pTmp:E3})");
        if (mustReject) Assert.True(dist > bound, $"a x{scaleFactor} scale arm ({dist:E3}) is admitted by the bound {bound:E3}");
    }

    private sealed record Arms(float[] CuBase, float[] CuAd, float[] CuMerged, float[] CpuBase, float[] CpuAd, float Effect, float Drift, float Bound);

    private Arms Compare(SyntheticGemma4Config cfg, bool diffusion, Kit.Spec spec, string what)
    {
        // CUDA runs the DiffusionGemma file through its autoregressive Gemma 4 forward (no region embed / self-conditioning), which the CPU's diffusion architecture does NOT compute even with
        // a causal mask (measured: base drift 0.78): the CPU oracle therefore runs the SAME tensors labelled gemma4 (SyntheticGemma4Gguf.BuildDiffusionTensorsAsGemma4).
        string basePath = Write(Build(cfg, diffusion)), mergedPath = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec));
        string cpuBasePath = diffusion ? Write(SyntheticGemma4Gguf.BuildDiffusionTensorsAsGemma4(cfg, Seed)) : basePath;
        string mergedF16Path = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec, roundWeightsF16: true, diffusionAsGemma4Ar: diffusion));
        string mergedF16ProjPath = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec, roundWeightsF16: true, diffusionAsGemma4Ar: diffusion, scope: Kit.F16Scope.AllProjections));
        string mergedF16AllPath = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec, roundWeightsF16: true, diffusionAsGemma4Ar: diffusion, scope: Kit.F16Scope.EveryMatrix));
        using var adapter = Kit.BuildAdapter("cu-g4-" + what, cfg, spec);
        float[] cuBase = CuRun(basePath, null), cuAd = CuRun(basePath, adapter); string variantF32 = s_lastVariant;
        float[] cuMerged = CuRun(mergedPath, null);
        float[] cuAdBf16 = CuRun(basePath, adapter, m => m.Gemma4LoraTmpBf16Override = true); string variantBf16 = s_lastVariant;
        float[] cpuBase = Cpu(cpuBasePath, null, Tok, Pos), cpuAd = Cpu(cpuBasePath, adapter, Tok, Pos);
        float[] cpuEmuBf16 = Kit.CpuRun(cpuBasePath, adapter, false, Tok, Pos, bf16Tmp: true);   // CPU with the stage-1 tmp rounded to BF16 (RNE): the prediction
        float[] cpuMergedF16 = Kit.CpuRun(mergedF16Path, null, false, Tok, Pos);                  // CPU with the merged weights narrowed to F16: the merged-oracle prediction
        // The device holds EVERY weight as F16: the faithful prediction narrows every matrix, not only the merged ones (the merged-only one is printed for comparison).
        float[] cpuMergedF16Proj = Kit.CpuRun(mergedF16ProjPath, null, false, Tok, Pos), cpuMergedF16All = Kit.CpuRun(mergedF16AllPath, null, false, Tok, Pos);
        float oracleMergedOnly = Kit.MaxDiff(cuMerged, cpuMergedF16), oracleProj = Kit.MaxDiff(cuMerged, cpuMergedF16Proj);
        float mergedOracle = Kit.MaxDiff(cuMerged, cpuMergedF16All);
        _out.WriteLine($"{what}: merged oracle vs CPU prediction narrowing: merged-only={oracleMergedOnly:E3} all-projections={oracleProj:E3} every-matrix={mergedOracle:E3} (cuda adapter vs cuda merged {Kit.MaxDiff(cuAd, cuMerged):E3}; cuda merged vs cuda base {Kit.MaxDiff(cuMerged, cuBase):E3})");
        float effect = Kit.MaxDiff(cuBase, cuAd), drift = Kit.MaxDiff(cuBase, cpuBase);
        float bound = Floor + DriftMult * drift + EffectFrac * effect;
        float pTmp = Kit.MaxDiff(cpuAd, cpuEmuBf16), pW = Kit.MaxDiff(cpuAd, cpuMergedF16All);
        float vsCpu = Kit.MaxDiff(cuAd, cpuAd), vsMerged = Kit.MaxDiff(cuAd, cuMerged);
        float bfVsEmu = Kit.MaxDiff(cuAdBf16, cpuEmuBf16), bfVsF32 = Kit.MaxDiff(cuAdBf16, cuAd);
        _out.WriteLine($"{what}: arms: F32 arm = [{variantF32}]; BF16 arm = [{variantBf16}]; merged-weights oracle: CUDA(merged) vs CPU(merged, F16-narrowed) = {mergedOracle:E3}");
        _out.WriteLine($"{what}: effect={effect:E3} base-drift(cuda vs cpu)={drift:E3} bound={bound:E3} | F32 tmp: vs-cpu={vsCpu:E3} vs-merged={vsMerged:E3} (merged bound {bound + 2 * pW:E3}, predicted F16-weight shift {pW:E3}) "
            + $"| BF16 tmp: vs-cpu-emulated-bf16={bfVsEmu:E3} vs-cuda-f32={bfVsF32:E3} (predicted BF16-tmp shift {pTmp:E3} = {pTmp / effect:P2} of effect; margin 3x = {3 * pTmp + Floor:E3}) vs-cpu-f32={Kit.MaxDiff(cuAdBf16, cpuAd):E3}");
        Assert.True(effect > EffectMin, $"{what}: the adapter must visibly move the CUDA logits ({effect:E3})");
        Assert.True(vsCpu <= bound, $"{what}: CUDA adapter (F32 tmp) vs CPU adapter {vsCpu:E3} > {bound:E3}");
        // NOT asserted: on this F32 fixture the CUDA loader narrows every merged weight to F16 and the merged model is chaotic enough (attention-only: 4.3e-2 = 6% of the effect) that a merged-weights allowance
        // wide enough to pass would hide a dropped site of that size. The merged-weights gate is Gemma4Moe_ExactGrid_HookEqualsMergedTightly (F16-exact merge grid, tight bound); the figures above stay printed.
        Assert.True(float.IsFinite(mergedOracle) && float.IsFinite(vsMerged) && float.IsFinite(pW));
        // #2412: this compares TWO independent BF16 roundings of the stage-1 tmp (the device's and the CPU emulation's), each within one rounding shift pTmp of the common F32 result, so by the
        // triangle inequality they can differ by up to 2 x pTmp (plus the F32-arm CUDA-vs-CPU disagreement already bounded by `bound`). The former bound (Floor + drift + 2% of the effect) allowed
        // only ~1 x pTmp (pTmp measured 1.52e-2 = 2.04% of the effect on the attention-only fixture, 2.6e-2 measured against a 2.09e-2 bound, 1.23x over): wrong by construction, not tight.
        // Mutant: Bf16EmulationBound_RejectsAWrongScaleArm (half, 0.8 and 0.95 scale arms are all rejected by this bound). The two assertions below pin BF16 != F32 and BF16-vs-F32 <= 3 x pTmp.
        float bf16Bound = Bf16EmulationBound(drift, pTmp);
        Assert.True(bfVsEmu <= bf16Bound, $"{what}: CUDA BF16-tmp adapter vs the CPU BF16-tmp emulation {bfVsEmu:E3} > {bf16Bound:E3} (2 x predicted rounding shift {pTmp:E3} + floor + drift): the shift is not the predicted rounding");
        Assert.True(bfVsF32 <= 3 * pTmp + Floor, $"{what}: BF16 vs F32 tmp on CUDA moved the logits by {bfVsF32:E3} > 3 x predicted {pTmp:E3}");
        Assert.True(bfVsF32 > 0f, $"{what}: the BF16 tmp arm must differ from the F32 arm, else the override is not live");
        return new Arms(cuBase, cuAd, cuMerged, cpuBase, cpuAd, effect, drift, bound);
    }

    /// <summary>Every hooked site on every layer of the MoE-shaped fixture; the sites ran (counter), and each mutant clears 5% of the effect.</summary>
    [SkippableFact]
    public void Gemma4Moe_AllSites_MatchCpuAndMerged_AndMutantsFail()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec();
        var a = Compare(cfg, false, spec, "cuda-gemma4-moe-all");
        string basePath = Write(Build(cfg, false));
        using (var adapter = Kit.BuildAdapter("cu-g4-count", cfg, spec))
        {
            long ran = Cu(basePath, m => { using ITensor t = m.Forward(Tok, Pos, -1, null, adapter); return m.Gemma4LoraAppliedSites; });
            long expected = Kit.Sites(cfg, spec).Count();
            Assert.Equal(expected, ran);   // every site ran exactly once
        }
        foreach (var mutant in new[] { CudaMoeLoraHook.Mutant.SkipAll, CudaMoeLoraHook.Mutant.SkipNonExpert, CudaMoeLoraHook.Mutant.DropScale })
        {
            using var adapter = Kit.BuildAdapter("cu-g4-mut", cfg, spec);
            float d = Kit.MaxDiff(CuRun(basePath, adapter, m => m.Gemma4LoraMutation = mutant), a.CpuAd);
            _out.WriteLine($"mutant {mutant}: |mutant - cpu adapter| = {d:E3} (must exceed {MutantFrac * a.Effect:E3})");
            Assert.True(d > MutantFrac * a.Effect, $"mutant {mutant} was not detected");
        }
    }

    /// <summary>WrongLayer applies layer ^ 1: layers 0 and 1 are both sliding with the same shapes, so adapt only those and the mutant must change the logits.</summary>
    [SkippableFact]
    public void Gemma4Moe_WrongLayerMutant_IsDetected()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Layers: [0, 1]);
        var a = Compare(cfg, false, spec, "cuda-gemma4-moe-l01");
        string basePath = Write(Build(cfg, false));
        using var adapter = Kit.BuildAdapter("cu-g4-wl", cfg, spec);
        float d = Kit.MaxDiff(CuRun(basePath, adapter, m => m.Gemma4LoraMutation = CudaMoeLoraHook.Mutant.WrongLayer), a.CpuAd);
        _out.WriteLine($"mutant WrongLayer: {d:E3} (must exceed {MutantFrac * a.Effect:E3})");
        Assert.True(d > MutantFrac * a.Effect, "the wrong-layer mutant was not detected");
    }

    /// <summary>
    /// Localising diagnostic for an attention-only mismatch (#2159): each attention site kind alone on the sliding and on the global layers, then each layer alone with all its attention sites. For every
    /// case it prints the hook (F32 tmp) vs the CPU adapter, the hook vs the CUDA merged-weights model, the merged model vs its own CPU F16-narrowed prediction, and the predicted F16 weight shift,
    /// so one run says whether a site, a layer kind, a layer, or only the merged oracle deviates. Asserted: the hook matches the CPU adapter in every case (the hook is correct). The merged-vs-prediction
    /// figure is PRINTED only (cases over the bound are listed): on this F32 fixture the merged model is chaotic under F16 narrowing (the layers 0..3 union moves 4.6e-2 while every single site and layer
    /// agrees), so asserting it would gate on the oracle this test diagnoses. The merged-weights gate is <c>Gemma4Moe_ExactGrid_HookEqualsMergedTightly</c>, where the merged weights are F16-exact.
    /// </summary>
    [SkippableFact]
    public void Gemma4Moe_PerSite_HookVsMergedDiagnostics()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        var cfg = Kit.MoeCfg;
        string basePath = Write(Build(cfg, false));
        float[] cuBase = CuRun(basePath, null), cpuBase = Cpu(basePath, null, Tok, Pos);
        float drift = Kit.MaxDiff(cuBase, cpuBase);
        int[] sliding = [0, 1, 2, 4, 5, 6], global = [3, 7];
        var cases = new List<(string Name, Kit.Spec Spec)>();
        foreach (string proj in new[] { "q_proj", "k_proj", "v_proj", "o_proj" })
        {
            cases.Add(($"{proj} on sliding layers", new Kit.Spec(Ffn: false, Projs: [proj], Layers: sliding)));
            if (proj is "q_proj" or "o_proj") cases.Add(($"{proj} on global layers", new Kit.Spec(Ffn: false, Projs: [proj], Layers: global)));
        }
        for (int l = 0; l < cfg.BlockCount; l++) cases.Add(($"layer {l} ({(cfg.IsGlobalLayer(l) ? "global" : "sliding")}) all attention sites", new Kit.Spec(Ffn: false, Layers: [l])));
        // Cumulative layers 0..k: the union fails while every single layer passes, so this prints where the merged-model deviation GROWS (linear accumulation vs a jump at one layer).
        for (int k = 1; k < cfg.BlockCount; k++) cases.Add(($"layers 0..{k} all attention sites", new Kit.Spec(Ffn: false, Layers: Enumerable.Range(0, k + 1).ToArray())));

        var hookBad = new List<string>(); var oracleBad = new List<string>();
        foreach (var (name, spec) in cases)
        {
            string mergedPath = Write(Kit.BuildMerged(cfg, false, Seed, spec)), mergedF16Path = Write(Kit.BuildMerged(cfg, false, Seed, spec, roundWeightsF16: true, scope: Kit.F16Scope.EveryMatrix));
            using var adapter = Kit.BuildAdapter("cu-g4-site", cfg, spec);
            float[] cuAd = CuRun(basePath, adapter); string variant = s_lastVariant;
            float[] cuMerged = CuRun(mergedPath, null), cpuAd = Cpu(basePath, adapter, Tok, Pos), cpuMergedF16 = Kit.CpuRun(mergedF16Path, null, false, Tok, Pos);
            float effect = Kit.MaxDiff(cuBase, cuAd), hookVsCpu = Kit.MaxDiff(cuAd, cpuAd), hookVsMerged = Kit.MaxDiff(cuAd, cuMerged);
            float oracle = Kit.MaxDiff(cuMerged, cpuMergedF16), pW = Kit.MaxDiff(cpuAd, cpuMergedF16);
            float bound = Floor + DriftMult * drift + EffectFrac * effect;
            _out.WriteLine($"[{name}] {variant}: effect={effect:E3} hook-vs-cpu={hookVsCpu:E3} hook-vs-merged={hookVsMerged:E3} merged-vs-its-CPU-F16-prediction={oracle:E3} predicted F16-weight shift={pW:E3} (bound {bound:E3})");
            if (effect > 1e-4f && hookVsCpu > bound) hookBad.Add($"{name}: hook-vs-cpu {hookVsCpu:E3}");
            if (oracle > bound) oracleBad.Add($"{name}: merged oracle {oracle:E3}");
        }
        Assert.True(hookBad.Count == 0, "the hook deviates from the CPU adapter at: " + string.Join("; ", hookBad));
        _out.WriteLine(oracleBad.Count == 0 ? "merged oracle within its CPU F16 prediction in every case" : "merged oracle over its CPU F16 prediction (printed, not asserted; the exact-grid test is the gate) at: " + string.Join("; ", oracleBad));
    }

    [SkippableFact]
    public void Gemma4Moe_AttentionOnly_MatchesCpuAndMerged()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        Compare(Kit.MoeCfg, false, new Kit.Spec(Ffn: false), "cuda-gemma4-moe-attn");
    }

    /// <summary>
    /// The TIGHT merged-weights gate (#2159): the exact-merge grid (<c>Spec.Grid</c>: base weights on a 2^-9 grid, factors on 2^-3 / 2^-6, scale 4) makes every merged weight exactly F16-representable, so the
    /// CUDA loader's F32-to-F16 narrowing of EVERY weight (base and merged alike) is a no-op and the CUDA merged model IS the merged model. The hook arm, the merged arm and both CPU models then agree to
    /// accumulation order (floor + 3x the CUDA-vs-CPU base drift, no effect fraction, no predicted narrowing shift), so a dropped site of a few percent of the effect cannot hide in the allowance. A subset
    /// adapter (layers 0..3 only, merged into the full model) must fall OUTSIDE that bound.
    /// </summary>
    [SkippableTheory]
    [InlineData("attn", false, true)]
    [InlineData("all", true, true)]
    [InlineData("ffn", true, false)]
    public void Gemma4Moe_ExactGrid_HookEqualsMergedTightly(string name, bool ffn, bool attention)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Ffn: ffn, Attention: attention, Grid: true);
        string basePath = Write(Kit.GridBase(cfg, false, Seed)), mergedPath = Write(Kit.BuildMerged(cfg, false, Seed, spec));
        using var adapter = Kit.BuildAdapter("cu-g4-grid-" + name, cfg, spec);
        using var partial = Kit.BuildAdapter("cu-g4-grid-part-" + name, cfg, spec with { Layers = [0, 1, 2, 3] });
        float[] cuBase = CuRun(basePath, null), cuAd = CuRun(basePath, adapter), cuMerged = CuRun(mergedPath, null), cuPartial = CuRun(basePath, partial);
        float[] cpuBase = Cpu(basePath, null, Tok, Pos), cpuAd = Cpu(basePath, adapter, Tok, Pos), cpuMerged = Cpu(mergedPath, null, Tok, Pos);
        float effect = Kit.MaxDiff(cuBase, cuAd), drift = Kit.MaxDiff(cuBase, cpuBase);
        float bound = Floor + DriftMult * drift;
        float hookVsMerged = Kit.MaxDiff(cuAd, cuMerged), mergedVsCpu = Kit.MaxDiff(cuMerged, cpuMerged), hookVsCpu = Kit.MaxDiff(cuAd, cpuAd), partialVsMerged = Kit.MaxDiff(cuPartial, cuMerged);
        _out.WriteLine($"[grid {name}] effect={effect:E3} base-drift={drift:E3} bound={bound:E3} | hook-vs-cuda-merged={hookVsMerged:E3} cuda-merged-vs-cpu-merged={mergedVsCpu:E3} hook-vs-cpu-hook={hookVsCpu:E3} | subset-adapter-vs-merged={partialVsMerged:E3} ({partialVsMerged / effect:P1} of effect)");
        Assert.True(effect > EffectMin, $"grid {name}: the adapter must visibly move the CUDA logits ({effect:E3})");
        Assert.True(hookVsMerged <= bound, $"grid {name}: CUDA hook vs CUDA merged weights {hookVsMerged:E3} > {bound:E3}: the merged weights are F16-exact, so this is a hook error");
        Assert.True(mergedVsCpu <= bound, $"grid {name}: CUDA merged model vs the CPU merged model {mergedVsCpu:E3} > {bound:E3}");
        Assert.True(hookVsCpu <= bound, $"grid {name}: CUDA hook vs CPU hook {hookVsCpu:E3} > {bound:E3}");
        Assert.True(partialVsMerged > 3 * bound, $"grid {name}: an adapter missing layers 4..7 must fall outside the tight bound ({partialVsMerged:E3} vs {bound:E3})");
    }

    [SkippableFact]
    public void Gemma4Moe_DenseFfnOnly_MatchesCpuAndMerged()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        Compare(Kit.MoeCfg, false, new Kit.Spec(Attention: false), "cuda-gemma4-moe-ffn");
    }

    /// <summary>Any rank: the fused kernel loops, there is no rank cap on this path.</summary>
    [SkippableFact]
    public void Gemma4Moe_Rank40AndRank1_MatchCpuAndMerged()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        Compare(Kit.MoeCfg, false, new Kit.Spec(Rank: 40, Alpha: 40f, Layers: [0, 1, 3, 7]), "cuda-gemma4-rank40");
        Compare(Kit.MoeCfg, false, new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9), "cuda-gemma4-rank1");
    }

    /// <summary>The k_proj delta on a V-less layer must not reach V (the CPU copies V from the raw K before the delta).</summary>
    [SkippableFact]
    public void Gemma4Moe_KProjOnVLessLayers_MatchesCpu()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(KOnVLessLayers: true, Ffn: false, Layers: [3, 7]);
        string basePath = Write(Build(cfg, false));
        using var adapter = Kit.BuildAdapter("cu-g4-kvless", cfg, spec);
        float[] cuBase = CuRun(basePath, null), cuAd = CuRun(basePath, adapter);
        float[] cpuBase = Cpu(basePath, null, Tok, Pos), cpuAd = Cpu(basePath, adapter, Tok, Pos);
        float effect = Kit.MaxDiff(cuBase, cuAd), bound = Floor + DriftMult * Kit.MaxDiff(cuBase, cpuBase) + EffectFrac * effect;
        _out.WriteLine($"k on V-less layers: effect={effect:E3} vs-cpu={Kit.MaxDiff(cuAd, cpuAd):E3} bound={bound:E3}");
        Assert.True(effect > EffectMin);
        Assert.True(Kit.MaxDiff(cuAd, cpuAd) <= bound);
    }

    /// <summary>The dense-PLE tower (shared-KV layers carry no k/v sites), cacheless and through the FP16 KV cache (prefill then decode).</summary>
    [SkippableFact]
    public void Gemma4DensePleSharedKv_AllSites_MatchCpu_Cacheless_AndCachedDecode()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        var cfg = Kit.DenseCfg;
        var spec = new Kit.Spec();
        var a = Compare(cfg, false, spec, "cuda-gemma4-dense-ple");
        string basePath = Write(Build(cfg, false));
        using var adapter = Kit.BuildAdapter("cu-g4-kv", cfg, spec);
        float[] cached = Cu(basePath, m =>
        {
            m.Gemma4LoraTmpBf16Override = false;
            using var kv = m.CreateKvCache(maxSeqLen: 16);
            int last = Tok.Length - 1;
            using (m.Forward(Tok.AsSpan(0, last), Pos.AsSpan(0, last), -1, kv, adapter)) { }
            using ITensor t = m.Forward(Tok.AsSpan(last, 1), Pos.AsSpan(last, 1), -1, kv, adapter);
            return Last(Kit.Flat(t), m.Config.VocabSize);
        });
        float vsCpu = Kit.MaxDiff(cached, a.CpuAd);
        _out.WriteLine($"cached decode vs cpu adapter: {vsCpu:E3} (bound {a.Bound:E3})");
        Assert.True(vsCpu <= a.Bound + 0.02f * a.Effect);
        foreach (var mutant in new[] { CudaMoeLoraHook.Mutant.SkipAll, CudaMoeLoraHook.Mutant.DropScale })
        {
            using var ad2 = Kit.BuildAdapter("cu-g4d-mut", cfg, spec);
            float d = Kit.MaxDiff(CuRun(basePath, ad2, m => m.Gemma4LoraMutation = mutant), a.CpuAd);
            Assert.True(d > MutantFrac * a.Effect, $"dense mutant {mutant} was not detected ({d:E3})");
        }
    }

    /// <summary>DiffusionGemma on CUDA runs the autoregressive forward (no canvas / region split): the adapter matches the CPU's autoregressive result.</summary>
    [SkippableFact]
    public void DiffusionGemma_AutoregressiveForward_MatchesCpuAndMerged()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        Compare(Kit.MoeCfg, true, new Kit.Spec(), "cuda-diffusion-gemma-ar");
    }

    /// <summary>Hookless sites are refused by name, before any compute.</summary>
    [SkippableFact]
    public void Gemma4_RefusesTheUnhookedSites_ByName()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        string path = Write(Build(Kit.MoeCfg, true));
        Cu(path, m =>
        {
            Assert.True(m.SupportsRuntimeLora);
            var a = new LoraAdapter("sites", rank: 1, alpha: 1f, targetModules: ["x"]);
            nint f = LoraAdapter.AllocAligned(4);
            a.AddLayerWeights(0, "q_proj", new LoraLayerWeights(f, f, 4, 4));
            a.AddLayerWeights(0, "mlp.experts.1.down_proj", new LoraLayerWeights(f, f, 4, 4));
            a.AddLayerWeights(3, "v_proj", new LoraLayerWeights(f, f, 4, 4));
            a.AddLayerWeights(1, "o_proj", new LoraLayerWeights(f, f, 4, 4), LoraRegion.Decoder);
            var ex = Assert.Throws<LoraNotSupportedException>(() => ((IModel)m).RequireAdapterAcceptable(a));
            Assert.Contains("layer 0 'mlp.experts.1.down_proj'", ex.Message);
            Assert.Contains("layer 3 'v_proj'", ex.Message);
            Assert.Contains("region-scoped", ex.Message);
            Assert.DoesNotContain("layer 0 'q_proj' (", ex.Message);
            Assert.Throws<LoraNotSupportedException>(() => m.Forward(Tok, Pos, -1, null, a));
            return 0;
        });
    }

    // ---- Host rules shared with the F32 dense forward (#2143 review of #2188): admission before compute, stage-then-release, tmp sized at staging ----------------------------------------

    private static void Refusing(long extraBytes, Action body) => RefusingSequence(() => extraBytes, body);

    /// <summary>
    /// Runs <paramref name="body"/> with the admission seam answering <c>ReserveBytes + next()</c> on every free-memory query (one query per admission check, in call order). A constant answer
    /// cannot express "the factors fit, the tmp after them does not": the fake free figure does not shrink when the factors are allocated, so a sequence is needed.
    /// </summary>
    private static void RefusingSequence(Func<long> next, Action body)
    {
        CudaAdmission.FreeBytesOverride = () => CudaAdmission.ReserveBytes + next();
        try { body(); }
        finally { CudaAdmission.FreeBytesOverride = null; }
    }

    /// <summary>
    /// A batch whose LATER adapter cannot be admitted is refused whole, before request 0 runs. Uses the dense (E4B-like) Gemma 4 forward because it is the Gemma 4 variant that takes a real
    /// <see cref="CudaKvCache"/> (the MoE forward is cacheless and a batch request's KvCache is a required non-null field), so "request 0 untouched" is observable on its KV length as well as on the
    /// staged adapter and the site counter. The refusal must come from the BATCH admission (its message names the adapter batch), not from request 1's own staging after request 0 ran. The model is
    /// warmed up with a full-length base forward first so the forward's scratch is already sized: otherwise the fake free figure would refuse the scratch growth of request 0 and mask the mutant.
    /// With the memory restored the same batch runs (a control that could have disagreed). Mutant (runner): drop <c>if (_isGemma4) AdmitBatchGemma4Lora(requests);</c> from ForwardBatch; request 0
    /// then runs (KV advances, adapter staged) and request 1 is refused by its own factor staging, so the message and KV assertions fail.
    /// </summary>
    [SkippableFact]
    public void Gemma4_Batch_LaterAdapterNotAdmitted_LeavesRequestZeroUntouched()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        var cfg = Kit.DenseCfg;
        string path = Write(Build(cfg, false));
        using var small = Kit.BuildAdapter("cu-g4-adm-small", cfg, new Kit.Spec(Rank: 4));
        using var big = Kit.BuildAdapter("cu-g4-adm-big", cfg, new Kit.Spec(Rank: 16, Seed: 2));
        Cu(path, m =>
        {
            m.Gemma4LoraTmpBf16Override = false;
            using (m.Forward(Tok, Pos, -1, null)) { }   // warm-up: scratch sized for the full row count, no adapter staged
            using var kv0 = m.CreateKvCache(16); using var kv1 = m.CreateKvCache(16);
            var batch = new[]
            {
                new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv0, Adapter = small },
                new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv1, Adapter = big },
            };
            long rows = Tok.Length, tmpSmall = rows * 4 * sizeof(float);
            long smallBytes = CudaLoraWeightsF16.PlannedBytes(small), bigBytes = CudaLoraWeightsF16.PlannedBytes(big), tmpBig = rows * 16 * sizeof(float);
            long free = smallBytes + tmpSmall + (bigBytes + tmpBig) / 2;   // request 0 alone fits; the batch's peak (small resident while big stages) does not
            Assert.True(free < smallBytes + tmpSmall + bigBytes + tmpBig && free >= smallBytes + tmpSmall);
            Assert.Null(m.Gemma4LoraStagedSource);
            long refusals = CudaAdmission.RefusalCount, entries = m.Gemma4LoraSiteEntries;
            DeviceMemoryAdmissionException? refused = null;
            Refusing(free, () => refused = Assert.Throws<DeviceMemoryAdmissionException>(() => m.ForwardBatch(batch, -1)));
            Assert.True(CudaAdmission.RefusalCount > refusals, "the seam refused nothing");
            Assert.True(refused!.Message.Contains("adapter batch", StringComparison.Ordinal),
                $"the refusal must come from the batch admission before any request ran, not from a later request's own staging: {refused.Message}");
            Assert.True(kv0.CurrentLength == 0, $"request 0 ran before the later adapter was refused: its KV advanced to {kv0.CurrentLength}");
            Assert.Equal(0, kv1.CurrentLength);
            Assert.True(m.Gemma4LoraSiteEntries == entries, "a LoRA site was entered although the batch was refused");
            Assert.True(m.Gemma4LoraStagedSource is null, "an adapter was staged although the batch was refused");
            var results = m.ForwardBatch(batch, -1);   // control: with the memory back the same batch runs
            foreach (var t in results) t.Dispose();
            Assert.Equal(Tok.Length, kv0.CurrentLength);
            Assert.Equal(Tok.Length, kv1.CurrentLength);
            Assert.True(m.Gemma4LoraSiteEntries > entries, "the control batch applied no adapter site");
            return 0;
        });
    }

    /// <summary>
    /// A refused adapter switch keeps the previous adapter staged and usable (the new one is staged before the old is released). Two refusals are forced through the admission seam: one at the
    /// new adapter's F16 factors, and one where the factors are admitted but the stage-1 tmp after them is not (a sequence: the fake free figure does not shrink when the factors are allocated,
    /// so a constant cannot express it); each refusal is identified by its message. Mutant (runner): restore <c>_g4Lora?.Dispose(); _g4Lora = null;</c> before staging in <c>StageGemma4Lora</c>
    /// (as the reviewed head did): the staged source is then null after the first refusal and the "previous adapter still staged" assertion fails.
    /// </summary>
    [SkippableFact]
    public void Gemma4_RefusedAdapterSwitch_KeepsThePreviousAdapterStagedAndUsable()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        string path = Write(Build(Kit.MoeCfg, false));
        using var a = Kit.BuildAdapter("cu-g4-sw-a", Kit.MoeCfg, new Kit.Spec(Rank: 4));
        using var b = Kit.BuildAdapter("cu-g4-sw-b", Kit.MoeCfg, new Kit.Spec(Rank: 40, Seed: 2));
        Cu(path, m =>
        {
            m.Gemma4LoraTmpBf16Override = false;
            float[] first; using (ITensor t = m.Forward(Tok, Pos, -1, null, a)) first = Last(Kit.Flat(t), m.Config.VocabSize);
            Assert.Same(a, m.Gemma4LoraStagedSource);
            long tmpBefore = m.Gemma4LoraTmpCapacityBytes, planned = CudaLoraWeightsF16.PlannedBytes(b);
            Assert.True(planned > 1024, "the new adapter's factors must be far larger than the stage-1 tmp for the second arm to isolate the tmp refusal");

            // Arm 1: the new adapter's factors are refused.
            DeviceMemoryAdmissionException? e1 = null;
            Refusing(planned / 4, () => e1 = Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(Tok, Pos, -1, null, b)));
            Assert.Contains("F16 factors", e1!.Message);
            Assert.True(ReferenceEquals(a, m.Gemma4LoraStagedSource), "the refused switch released the previous adapter (it is no longer staged)");
            Assert.Equal(tmpBefore, m.Gemma4LoraTmpCapacityBytes);

            // Arm 2: the factors are admitted (first free-memory query), the tmp is not (every later query): the half-built hook is disposed and the previous one stays.
            int queries = 0;
            DeviceMemoryAdmissionException? e2 = null;
            RefusingSequence(() => queries++ == 0 ? planned + 16 : 16, () => e2 = Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(Tok, Pos, -1, null, b)));
            Assert.Contains("stage-1 scratch", e2!.Message);
            Assert.True(ReferenceEquals(a, m.Gemma4LoraStagedSource), "the tmp-refused switch released the previous adapter (it is no longer staged)");
            Assert.Equal(tmpBefore, m.Gemma4LoraTmpCapacityBytes);

            float[] again; using (ITensor t = m.Forward(Tok, Pos, -1, null, a)) again = Last(Kit.Flat(t), m.Config.VocabSize);
            Assert.Equal(0f, Kit.MaxDiff(first, again));               // same adapter, same logits, bit for bit
            return 0;
        });
    }

    /// <summary>
    /// The stage-1 tmp is sized and admitted at staging for the forward's row count: a long prefill after a short one is refused before any site is entered (the reviewed head grew the tmp
    /// inside the first site, after the embedding and norm were enqueued), and admitted once the memory is there. Cacheless (the MoE Gemma 4 forward takes no KV cache), so "nothing ran" is the
    /// site counter, the staged tmp size and the staged adapter. A full-length base forward warms the scratch up first so the forward's own scratch growth is not what the fake free figure refuses.
    /// Mutant (runner): remove the <c>.ReserveTmp(rows)</c> calls in <c>StageGemma4Lora</c>; the tmp is then grown inside the first site (after the site counter moved), so the site-entry assertion fails.
    /// </summary>
    [SkippableFact]
    public void Gemma4_LongPrefillAfterShort_TmpAdmittedAtStaging_NotMidForward()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        const int Rank = 40;
        string path = Write(Build(Kit.MoeCfg, false));
        using var ad = Kit.BuildAdapter("cu-g4-tmp", Kit.MoeCfg, new Kit.Spec(Rank: Rank));
        Cu(path, m =>
        {
            m.Gemma4LoraTmpBf16Override = false;
            using (m.Forward(Tok, Pos, -1, null)) { }   // warm-up: scratch sized for the full row count, no adapter staged
            using (m.Forward(Tok.AsSpan(0, 2), Pos.AsSpan(0, 2), -1, null, ad)) { }   // short: tmp sized for 2 rows
            long shortBytes = m.Gemma4LoraTmpCapacityBytes, entries = m.Gemma4LoraSiteEntries;
            Assert.Equal(2L * Rank * sizeof(float), shortBytes);
            Assert.True(entries > 0, "the short forward applied no adapter site");
            DeviceMemoryAdmissionException? refused = null;
            Refusing(256, () => refused = Assert.Throws<DeviceMemoryAdmissionException>(() => m.Forward(Tok, Pos, -1, null, ad)));   // growth is 11 rows x 40 x 4 B = 1760 B > 256 B
            Assert.Contains("stage-1 scratch", refused!.Message);
            Assert.True(m.Gemma4LoraSiteEntries == entries, "a LoRA site was entered although the tmp growth was refused: the tmp is being sized mid-forward, not at staging");
            Assert.Equal(shortBytes, m.Gemma4LoraTmpCapacityBytes);
            Assert.True(ReferenceEquals(ad, m.Gemma4LoraStagedSource));
            using (m.Forward(Tok, Pos, -1, null, ad)) { }       // admitted with the memory back
            Assert.Equal((long)Tok.Length * Rank * sizeof(float), m.Gemma4LoraTmpCapacityBytes);
            Assert.True(m.Gemma4LoraSiteEntries > entries);
            return 0;
        });
    }

    /// <summary>A zero-scale adapter on the Gemma 4 and diffusion entry points returns the base logits bit for bit (no site runs, nothing is staged).</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma4_ZeroScaleAdapter_IsBitIdenticalToBase(bool diffusion)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        string path = Write(Build(Kit.MoeCfg, diffusion));
        using var zero = Kit.BuildAdapter("cu-g4-zero", Kit.MoeCfg, new Kit.Spec(Alpha: 0f));
        using var live = Kit.BuildAdapter("cu-g4-zero-ctl", Kit.MoeCfg, new Kit.Spec());
        float[] baseLogits = CuRun(path, null), zeroLogits = CuRun(path, zero), liveLogits = CuRun(path, live);
        Assert.Equal(0f, Kit.MaxDiff(baseLogits, zeroLogits));
        Assert.True(Kit.MaxDiff(baseLogits, liveLogits) > EffectMin, "the control adapter must move the logits, else the zero-scale arm proves nothing");
    }
}
