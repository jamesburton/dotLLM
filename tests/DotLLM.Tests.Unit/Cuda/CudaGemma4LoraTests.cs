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
/// merged weights are narrowed to F16 on upload, so that arm carries the F16 weight rounding and is bounded by the measured base-model drift). The bounds are adaptive: a multiple of the
/// measured CUDA-vs-CPU drift of the BASE model plus a fraction of the adapter's effect, so they follow the fixture instead of a guessed constant. Mutants (skip all, wrong layer, dropped scale,
/// skip) must each clear 5% of the effect. <b>Build-verified only on the dev host (no NVIDIA GPU); these classes run on the RTX 3060 runner.</b>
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

    private static float[] CuRun(string path, ILoraAdapter? adapter, Action<CudaTransformerModel>? configure = null, int[]? ids = null, int[]? pos = null)
        => Cu(path, m =>
        {
            configure?.Invoke(m);
            using ITensor t = m.Forward(ids ?? Tok, pos ?? Pos, -1, null, adapter);
            return Last(Kit.Flat(t), m.Config.VocabSize);
        });

    private sealed record Arms(float[] CuBase, float[] CuAd, float[] CuMerged, float[] CpuBase, float[] CpuAd, float Effect, float Drift, float Bound);

    private Arms Compare(SyntheticGemma4Config cfg, bool diffusion, Kit.Spec spec, string what)
    {
        string basePath = Write(Build(cfg, diffusion)), mergedPath = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec));
        using var adapter = Kit.BuildAdapter("cu-g4-" + what, cfg, spec);
        float[] cuBase = CuRun(basePath, null), cuAd = CuRun(basePath, adapter), cuMerged = CuRun(mergedPath, null);
        float[] cpuBase = Cpu(basePath, null, Tok, Pos), cpuAd = Cpu(basePath, adapter, Tok, Pos);
        float effect = Kit.MaxDiff(cuBase, cuAd), drift = Kit.MaxDiff(cuBase, cpuBase);
        float bound = Floor + DriftMult * drift + EffectFrac * effect;
        float vsCpu = Kit.MaxDiff(cuAd, cpuAd), vsMerged = Kit.MaxDiff(cuAd, cuMerged);
        _out.WriteLine($"{what}: effect={effect:E3} base-drift(cuda vs cpu)={drift:E3} adapter-vs-cpu={vsCpu:E3} adapter-vs-merged={vsMerged:E3} bound={bound:E3}");
        Assert.True(effect > EffectMin, $"{what}: the adapter must visibly move the CUDA logits ({effect:E3})");
        Assert.True(vsCpu <= bound, $"{what}: CUDA adapter vs CPU adapter {vsCpu:E3} > {bound:E3}");
        Assert.True(vsMerged <= bound, $"{what}: CUDA adapter vs merged weights {vsMerged:E3} > {bound:E3}");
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

    [SkippableFact]
    public void Gemma4Moe_AttentionOnly_MatchesCpuAndMerged()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        Compare(Kit.MoeCfg, false, new Kit.Spec(Ffn: false), "cuda-gemma4-moe-attn");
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

    /// <summary>The opt-in BF16 stage-1 tmp (DOTLLM_LORA_TMP=bf16) stays within a looser fraction of the effect.</summary>
    [SkippableFact]
    public void Gemma4Moe_Bf16Tmp_StaysWithinItsBound()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU");
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec();
        var a = Compare(cfg, false, spec, "cuda-gemma4-moe-tmp");
        string basePath = Write(Build(cfg, false));
        using var adapter = Kit.BuildAdapter("cu-g4-bf", cfg, spec);
        float d = Kit.MaxDiff(CuRun(basePath, adapter, m => m.Gemma4LoraTmpBf16Override = true), a.CpuAd);
        float bar = Floor + DriftMult * a.Drift + 0.03f * a.Effect;
        _out.WriteLine($"BF16 tmp vs cpu: {d:E3} (bound {bar:E3})");
        Assert.True(d <= bar);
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
}
