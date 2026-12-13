using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA F32 dense forward (#2160): Gemma 1 / 2 / 3, OLMo 2, SmolLM3 and Granite with non-foldable scalars. Each fixture is a synthetic F32 GGUF written
/// from known weights, so there are two oracles on the SAME values: the CPU model run under the adapter, and the CPU model of a second GGUF with the adapter merged
/// (<c>W' = W + scale * A B</c>, F32) into the weights. Adapters hit all seven sites on every layer with non-square dims (hidden != q / kv / ffn widths), alpha != rank, and factors
/// already rounded to F16 (what the device holds), so the arms differ by accumulation order, the F16 weight upload and the F16 KV store, not by storage. Hook mutants (skip all sites,
/// skip o_proj, wrong layer, dropped scale) must each move the logits by at least 5% of the adapter's effect.
/// <b>Not run on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(GpuCollection.Name)]
public sealed unsafe class CudaF32DenseLoraTests
{
    private static readonly int[] Ids = [2, 17, 5, 44, 9, 71, 30, 8, 55, 12, 63, 21];
    private const int PrefillLen = 9;      // then 3 single-token decode steps through the FP16 KV cache
    private const float Abs = 0.05f;       // same bar as Gemma2GpuParityTests (F16 weights, F16 logits head, F16 KV)
    private const float MutantFrac = 0.05f;
    internal const float MinEffect = 0.2f;
    private readonly ITestOutputHelper _out;
    public CudaF32DenseLoraTests(ITestOutputHelper output) => _out = output;

    public static IEnumerable<object[]> Fixtures()
    {
        yield return new object[] { "gemma2" };
        yield return new object[] { "gemma3" };
        yield return new object[] { "gemma1" };
        yield return new object[] { "olmo2" };
        yield return new object[] { "smollm3" };
        yield return new object[] { "granite-non-foldable" };
    }

    private static SyntheticGemma2Config Gem(string arch) => arch switch
    {
        "gemma2" => new SyntheticGemma2Config { Layers = 4, SlidingWindow = 3 },
        "gemma3" => new SyntheticGemma2Config { Arch = "gemma3", Layers = 4, HeadDim = 16 },
        _ => new SyntheticGemma2Config { Arch = "gemma", Layers = 4, KvHeads = 1, HeadDim = 16 },
    };

    private static SyntheticGraniteConfig Gra(string name) => name switch
    {
        "olmo2" => new SyntheticGraniteConfig { Arch = "olmo2", Layers = 4, EmbeddingScale = 0, AttentionScale = 0, ResidualScale = 0, LogitScale = 0 },
        "smollm3" => new SyntheticGraniteConfig { Arch = "smollm3", Layers = 4, EmbeddingScale = 0, AttentionScale = 0, ResidualScale = 0, LogitScale = 0 },
        _ => new SyntheticGraniteConfig { Arch = "granite", Layers = 3 },   // embedding / residual / logit scalars set: not foldable into RoPE
    };

    private static bool IsGemma(string n) => n.StartsWith("gemma", StringComparison.Ordinal);

    /// <summary>(layers, [name, in, out] of the seven sites) of a fixture, read from its config.</summary>
    private static (int Layers, (string Proj, int In, int Out)[] Sites) Shape(string n)
    {
        if (IsGemma(n))
        {
            var c = Gem(n);
            int q = c.Heads * c.HeadDim, kv = c.KvHeads * c.HeadDim;
            return (c.Layers, [("q_proj", c.Hidden, q), ("k_proj", c.Hidden, kv), ("v_proj", c.Hidden, kv), ("o_proj", q, c.Hidden),
                ("gate_proj", c.Hidden, c.FeedForward), ("up_proj", c.Hidden, c.FeedForward), ("down_proj", c.FeedForward, c.Hidden)]);
        }
        var g = Gra(n);
        int gq = g.Heads * g.HeadDim, gkv = g.KvHeads * g.HeadDim;
        return (g.Layers, [("q_proj", g.Hidden, gq), ("k_proj", g.Hidden, gkv), ("v_proj", g.Hidden, gkv), ("o_proj", gq, g.Hidden),
            ("gate_proj", g.Hidden, g.FeedForward), ("up_proj", g.Hidden, g.FeedForward), ("down_proj", g.FeedForward, g.Hidden)]);
    }

    /// <summary>Every site on every layer; factors rounded to F16 (host F32 values the device will hold exactly). <paramref name="effect"/> sizes the delta against the base weights.</summary>
    internal static LoraAdapter BuildAdapter(string n, int rank, float alpha, int seed, float effect = 0.15f)
    {
        var (layers, sites) = Shape(n);
        var a = new LoraAdapter("f32dense", rank, alpha, sites.Select(s => s.Proj).ToArray());
        var rng = new Random(seed);
        for (int l = 0; l < layers; l++)
            foreach (var (proj, inD, outD) in sites)
            {
                nint bH = LoraAdapter.AllocAligned((long)rank * inD), aH = LoraAdapter.AllocAligned((long)outD * rank);
                for (long i = 0; i < (long)rank * inD; i++) ((float*)bH)[i] = (float)(Half)(float)((rng.NextDouble() * 2 - 1) * effect);
                for (long i = 0; i < (long)outD * rank; i++) ((float*)aH)[i] = (float)(Half)(float)((rng.NextDouble() * 2 - 1) * effect);
                a.AddLayerWeights(l, proj, new LoraLayerWeights(aH, bH, inD, outD));
            }
        return a;
    }

    /// <summary>w' = w + scale * A B for a row-major [out, in] weight.</summary>
    private static float[] Merge(float[] w, LoraAdapter ad, int layer, string proj)
    {
        if (ad.GetLayerWeights(layer, proj) is not { } lw) return w;
        int rank = ad.Rank, inD = lw.InputDim, outD = lw.OutputDim;
        float scale = ad.Alpha / rank;
        var r = (float[])w.Clone();
        float* A = (float*)lw.AHandle, B = (float*)lw.BHandle;
        for (int o = 0; o < outD; o++)
            for (int i = 0; i < inD; i++)
            {
                double s = 0;
                for (int k = 0; k < rank; k++) s += (double)A[(long)o * rank + k] * B[(long)k * inD + i];
                r[(long)o * inD + i] = (float)(w[(long)o * inD + i] + scale * s);
            }
        return r;
    }

    /// <summary>Writes the fixture (optionally with the adapter merged into its F32 weights) and returns the path.</summary>
    internal static string Write(string n, LoraAdapter? merge)
    {
        string path = Path.Combine(Path.GetTempPath(), $"syn_f32dense_lora_{Guid.NewGuid():N}.gguf");
        if (IsGemma(n))
        {
            var w = SyntheticGemma2Gguf.BuildWeights(Gem(n));
            if (merge is not null)
            {
                var ls = w.Layers.Select((L, i) => new SyntheticGemma2Gguf.Layer
                {
                    AttnNorm = L.AttnNorm, QNorm = L.QNorm, KNorm = L.KNorm, PostAttnNorm = L.PostAttnNorm, FfnNorm = L.FfnNorm, PostFfnNorm = L.PostFfnNorm,
                    Q = Merge(L.Q, merge, i, "q_proj"), K = Merge(L.K, merge, i, "k_proj"), V = Merge(L.V, merge, i, "v_proj"), O = Merge(L.O, merge, i, "o_proj"),
                    Gate = Merge(L.Gate, merge, i, "gate_proj"), Up = Merge(L.Up, merge, i, "up_proj"), Down = Merge(L.Down, merge, i, "down_proj"),
                }).ToArray();
                w = new SyntheticGemma2Gguf.Weights { Config = w.Config, TokenEmbd = w.TokenEmbd, OutputNorm = w.OutputNorm, Layers = ls };
            }
            File.WriteAllBytes(path, SyntheticGemma2Gguf.Serialize(w));
        }
        else
        {
            var w = SyntheticGraniteGguf.BuildWeights(Gra(n));
            if (merge is not null)
            {
                var ls = w.Layers.Select((L, i) => new SyntheticGraniteGguf.Layer
                {
                    AttnNorm = L.AttnNorm, FfnNorm = L.FfnNorm, QNorm = L.QNorm, KNorm = L.KNorm, PostAttnNorm = L.PostAttnNorm, PostFfnNorm = L.PostFfnNorm,
                    Q = Merge(L.Q, merge, i, "q_proj"), K = Merge(L.K, merge, i, "k_proj"), V = Merge(L.V, merge, i, "v_proj"), O = Merge(L.O, merge, i, "o_proj"),
                    Gate = Merge(L.Gate!, merge, i, "gate_proj"), Up = Merge(L.Up!, merge, i, "up_proj"), Down = Merge(L.Down!, merge, i, "down_proj"),
                }).ToArray();
                w = new SyntheticGraniteGguf.Weights { Config = w.Config, TokenEmbd = w.TokenEmbd, OutputNorm = w.OutputNorm, Output = w.Output, Layers = ls };
            }
            File.WriteAllBytes(path, SyntheticGraniteGguf.Serialize(w));
        }
        return path;
    }

    internal static float[][] CpuRows(string path, ILoraAdapter? adapter)
    {
        var (model, gguf, cfg) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        using (gguf)
        using (model)
        {
            int[] pos = Enumerable.Range(0, Ids.Length).ToArray();
            using ITensor logits = model.Forward(Ids, pos, -1, kvCache: null, adapter);
            int vocab = cfg.VocabSize;
            var all = new ReadOnlySpan<float>((void*)logits.DataPointer, Ids.Length * vocab).ToArray();
            return Enumerable.Range(0, Ids.Length).Select(t => all.AsSpan(t * vocab, vocab).ToArray()).ToArray();
        }
    }

    private static float[] Last(ITensor l, int vocab)
    {
        int rows = l.Shape[0];
        return new ReadOnlySpan<float>((float*)l.DataPointer + (long)(rows - 1) * vocab, vocab).ToArray();
    }

    /// <summary>CUDA last-token logits at the final prefill row and each decode step: [PrefillLen-1, PrefillLen, ...].</summary>
    private static float[][] CudaRows(string path, ILoraAdapter? adapter, Action<CudaTransformerModel>? tweak = null, bool batch = false)
    {
        var (model, gguf, cfg) = CudaModelLoader.LoadFromGguf(path, deviceId: 0);
        using (gguf)
        using (model)
        {
            tweak?.Invoke(model);
            int vocab = cfg.VocabSize;
            var rows = new List<float[]>();
            using var cache = model.CreateKvCache(maxSeqLen: Ids.Length + 1);
            using (ITensor l = model.Forward(Ids.AsSpan(0, PrefillLen).ToArray(), Enumerable.Range(0, PrefillLen).ToArray(), -1, cache, adapter))
                rows.Add(Last(l, vocab));
            for (int t = PrefillLen; t < Ids.Length; t++)
            {
                using ITensor l = model.Forward([Ids[t]], [t], -1, cache, adapter);
                rows.Add(Last(l, vocab));
            }
            return rows.ToArray();
        }
    }

    internal static float MaxDiff(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    private static float WorstVsCpu(float[][] cuda, float[][] cpu)
    {
        float w = 0;
        for (int i = 0; i < cuda.Length; i++) w = MathF.Max(w, MaxDiff(cuda[i], cpu[PrefillLen - 1 + i]));
        return w;
    }

    private void Parity(string n, int rank, float alpha, bool? tmpBf16 = null)
    {
        using var adapter = BuildAdapter(n, rank, alpha, seed: 11 + rank);
        string basePath = Write(n, null), mergedPath = Write(n, adapter);
        try
        {
            float[][] cpuBase = CpuRows(basePath, null), cpuAd = CpuRows(basePath, adapter), cpuMerged = CpuRows(mergedPath, null);
            float effect = 0;
            for (int t = 0; t < cpuBase.Length; t++) effect = MathF.Max(effect, MaxDiff(cpuBase[t], cpuAd[t]));
            float cpuVsMerged = 0;
            for (int t = 0; t < cpuBase.Length; t++) cpuVsMerged = MathF.Max(cpuVsMerged, MaxDiff(cpuAd[t], cpuMerged[t]));
            Assert.True(effect > MinEffect, $"{n}: the adapter must move the logits visibly (effect {effect:E3}); a weak fixture cannot tell right from wrong");

            float[][] cuda = CudaRows(basePath, adapter, m => m.LoraTmpBf16DenseOverride = tmpBf16 ?? false);   // the default arms pin the F32 tmp (the bound below is the F32 one); the BF16 arm opts in
            float vsAdapter = WorstVsCpu(cuda, cpuAd), vsMerged = WorstVsCpu(cuda, cpuMerged);
            // The bf16 stage-1 tmp rounds the rank-sized sum to 2^-9 relative: a larger fraction of the effect than the F32 arm.
            float mag = cpuAd.Max(r => r.Max(MathF.Abs));   // the F16 logits head and F16 KV store scale with the logit magnitude
            float bound = Abs + 5e-3f * mag + (tmpBf16 == true ? 0.02f : 0.003f) * effect;
            _out.WriteLine($"{n} rank {rank} tmpBf16={tmpBf16}: effect {effect:E3}; CPU adapter vs CPU merged {cpuVsMerged:E3}; CUDA vs CPU adapter {vsAdapter:E3}; CUDA vs CPU merged {vsMerged:E3}; bound {bound:E3}");
            Assert.True(vsAdapter <= bound, $"{n}: CUDA vs CPU-with-adapter {vsAdapter:E3} > {bound:E3}");
            Assert.True(vsMerged <= bound, $"{n}: CUDA vs CPU-with-merged-weights {vsMerged:E3} > {bound:E3}");
            // The CUDA base (no adapter) must differ from the adapted run by about the effect: the hook really ran.
            float[][] cudaBase = CudaRows(basePath, null);
            float moved = 0;
            for (int i = 0; i < cuda.Length; i++) moved = MathF.Max(moved, MaxDiff(cuda[i], cudaBase[i]));
            Assert.True(moved > 0.5f * effect, $"{n}: the CUDA adapter moved the logits by {moved:E3}, the CPU effect is {effect:E3}");
        }
        finally { foreach (var p in new[] { basePath, mergedPath }) try { File.Delete(p); } catch { } }
    }

    [SkippableTheory]
    [MemberData(nameof(Fixtures))]
    public void Cuda_AppliesAdapter_MatchesCpuAndMergedWeights(string n)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA device/driver on this host.");
        Parity(n, rank: 5, alpha: 12f);
    }

    /// <summary>Any rank: 40 is above the former Vulkan fused cap (32); 300 is above the former CUDA F16-activation cap (256). Both caps are gone (#2143).</summary>
    [SkippableTheory]
    [InlineData("gemma2", 40)]
    [InlineData("olmo2", 300)]
    [InlineData("smollm3", 1)]
    public void Cuda_AnyRank(string n, int rank)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA device/driver on this host.");
        Parity(n, rank, alpha: rank * 0.5f + 1f);
    }

    [SkippableTheory]
    [InlineData("gemma3")]
    [InlineData("olmo2")]
    public void Cuda_Bf16Stage1Tmp_StaysWithinItsBound(string n)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA device/driver on this host.");
        Parity(n, rank: 8, alpha: 16f, tmpBf16: true);
    }

    /// <summary>Zero scale (alpha 0) is bit-identical to no adapter: the delta is skipped, not added as +0.</summary>
    [SkippableTheory]
    [MemberData(nameof(Fixtures))]
    public void Cuda_ZeroScale_IsIdentity(string n)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA device/driver on this host.");
        using var adapter = BuildAdapter(n, rank: 4, alpha: 0f, seed: 3);
        string path = Write(n, null);
        try
        {
            float[][] a = CudaRows(path, adapter), b = CudaRows(path, null);
            for (int i = 0; i < a.Length; i++) Assert.Equal(0f, MaxDiff(a[i], b[i]));
        }
        finally { try { File.Delete(path); } catch { } }
    }

    /// <summary>Each hook mutant must clear 5% of the adapter's effect against the CPU oracle (the unmutated arm is inside 0.3% + the absolute bar).</summary>
    [SkippableTheory]
    [InlineData("gemma2", "SkipAll")]
    [InlineData("gemma2", "SkipOProj")]
    [InlineData("gemma2", "WrongLayer")]
    [InlineData("gemma2", "DropScale")]
    [InlineData("olmo2", "SkipAll")]
    [InlineData("olmo2", "SkipOProj")]
    [InlineData("olmo2", "WrongLayer")]
    [InlineData("olmo2", "DropScale")]
    [InlineData("granite-non-foldable", "WrongLayer")]
    [InlineData("granite-non-foldable", "DropScale")]
    public void Cuda_HookMutants_AreCaught(string n, string mutantName)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA device/driver on this host.");
        var mutant = Enum.Parse<CudaTransformerModel.LoraMutantF32Dense>(mutantName);
        using var adapter = BuildAdapter(n, rank: 5, alpha: 12f, seed: 21);
        string path = Write(n, null);
        try
        {
            float[][] cpuBase = CpuRows(path, null), cpuAd = CpuRows(path, adapter);
            float effect = 0;
            for (int t = 0; t < cpuBase.Length; t++) effect = MathF.Max(effect, MaxDiff(cpuBase[t], cpuAd[t]));
            float worst = WorstVsCpu(CudaRows(path, adapter, m => m.LoraMutF32Dense = mutant), cpuAd);
            _out.WriteLine($"{n} mutant {mutant}: worst diff {worst:E3} vs effect {effect:E3} (needs > {MutantFrac * effect:E3})");
            Assert.True(worst > MutantFrac * effect, $"{n}: mutant {mutant} was not caught (diff {worst:E3}, effect {effect:E3})");
        }
        finally { try { File.Delete(path); } catch { } }
    }

    /// <summary>The adapter is switchable: a second adapter replaces the first (the previous factors are freed) and a null adapter returns to the base model.</summary>
    [SkippableFact]
    public void Cuda_AdapterSwitch_ReplacesFactorsAndNullReturnsToBase()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA device/driver on this host.");
        const string n = "gemma2";
        using var a1 = BuildAdapter(n, 5, 12f, seed: 1);
        using var a2 = BuildAdapter(n, 7, 9f, seed: 2);
        string path = Write(n, null);
        try
        {
            var (model, gguf, cfg) = CudaModelLoader.LoadFromGguf(path, deviceId: 0);
            using (gguf)
            using (model)
            {
                float[] Run(ILoraAdapter? ad)
                {
                    using ITensor l = model.Forward(Ids, Enumerable.Range(0, Ids.Length).ToArray(), -1, null, ad);
                    return Last(l, cfg.VocabSize);
                }
                float[] b0 = Run(null), r1 = Run(a1), r2 = Run(a2), r1b = Run(a1), b1 = Run(null);
                Assert.True(MaxDiff(b0, r1) > 0.1f && MaxDiff(r1, r2) > 0.1f);
                Assert.Equal(0f, MaxDiff(r1, r1b));
                Assert.Equal(0f, MaxDiff(b0, b1));
            }
        }
        finally { try { File.Delete(path); } catch { } }
    }
}

/// <summary>
/// CPU-only half of <see cref="CudaF32DenseLoraTests"/> (runs on every host): the fixtures must be able to tell right from wrong. The CPU model under the adapter must agree with the CPU model
/// of the adapter merged into the F32 weights (so the oracles are the same function), and the adapter must move the logits by more than <see cref="CudaF32DenseLoraTests.MinEffect"/>.
/// </summary>
[Collection(GpuCollection.Name)]   // CPU-only, but the GPU-collection guard (#483) keys on the Cuda namespace
public sealed class CudaF32DenseLoraCpuOracleTests
{
    private readonly ITestOutputHelper _out;
    public CudaF32DenseLoraCpuOracleTests(ITestOutputHelper output) => _out = output;

    [Theory]
    [MemberData(nameof(CudaF32DenseLoraTests.Fixtures), MemberType = typeof(CudaF32DenseLoraTests))]
    public void CpuAdapter_EqualsCpuMergedWeights_AndTheEffectIsLarge(string n)
    {
        using var adapter = CudaF32DenseLoraTests.BuildAdapter(n, rank: 5, alpha: 12f, seed: 16);
        string basePath = CudaF32DenseLoraTests.Write(n, null), mergedPath = CudaF32DenseLoraTests.Write(n, adapter);
        try
        {
            float[][] b = CudaF32DenseLoraTests.CpuRows(basePath, null), a = CudaF32DenseLoraTests.CpuRows(basePath, adapter), m = CudaF32DenseLoraTests.CpuRows(mergedPath, null);
            float effect = 0, gap = 0;
            for (int t = 0; t < b.Length; t++)
            {
                effect = MathF.Max(effect, CudaF32DenseLoraTests.MaxDiff(b[t], a[t]));
                gap = MathF.Max(gap, CudaF32DenseLoraTests.MaxDiff(a[t], m[t]));
            }
            _out.WriteLine($"{n}: effect {effect:E3}, adapter vs merged {gap:E3}");
            Assert.True(effect > CudaF32DenseLoraTests.MinEffect, $"{n}: effect {effect:E3}");
            Assert.True(gap < 1e-3f + 1e-3f * effect, $"{n}: CPU adapter vs CPU merged {gap:E3}");
        }
        finally { foreach (var p in new[] { basePath, mergedPath }) try { File.Delete(p); } catch { } }
    }
}
