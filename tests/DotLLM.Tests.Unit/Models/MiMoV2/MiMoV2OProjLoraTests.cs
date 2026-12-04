using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Vulkan;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.MiMoV2;

/// <summary>
/// An <c>o_proj</c> adapter on a model whose V head dim differs from its Q/K head dim (the synthetic MiMo-V2: 8 heads, K 48, V 32, #2143). <c>LoraAdapter.IsCompatible</c> accepts the
/// V-width input (8 x 32 = 256) and refuses the K-width one (384), so every backend that applies it must read the attention output at the V width, AFTER the zero pad columns of the
/// padded V heads are compacted away. The oracle is the same model with the adapter folded into <c>attn_output.weight</c>.
/// </summary>
internal static unsafe class MiMoV2OProjLoraFixture
{
    public const int Heads = SyntheticMiMoV2Gguf.Heads, VDim = SyntheticMiMoV2Gguf.VDim, KDim = SyntheticMiMoV2Gguf.KDim, Hidden = SyntheticMiMoV2Gguf.Hidden;
    public const int OIn = Heads * VDim, OInKeyWidth = Heads * KDim, Rank = 3;
    public const float Alpha = 6f;
    public static readonly int[] Ids = MiMoV2SyntheticGoldenTests.Ids;

    /// <summary>An o_proj adapter (V-width input) on <paramref name="layers"/> with deterministic, F16-exact factors.</summary>
    public static LoraAdapter Adapter(int[] layers, float amp = 0.5f, int seed = 31)
    {
        var adapter = new LoraAdapter("mimo-o", Rank, Alpha, ["fixture"]);
        foreach (int layer in layers)
        {
            var rng = new Random(seed * 7919 + layer);
            nint b = LoraAdapter.AllocAligned((long)Rank * OIn), a = LoraAdapter.AllocAligned((long)Hidden * Rank);
            for (int i = 0; i < Rank * OIn; i++) ((float*)b)[i] = (float)(Half)(((float)rng.NextDouble() * 2f - 1f) * amp);
            for (int i = 0; i < Hidden * Rank; i++) ((float*)a)[i] = (float)(Half)(((float)rng.NextDouble() * 2f - 1f) * amp);
            adapter.AddLayerWeights(layer, "o_proj", new LoraLayerWeights(a, b, OIn, Hidden));
        }
        return adapter;
    }

    /// <summary>
    /// The adapter a backend would effectively apply if it read the K-PADDED attention output (each head 48 wide: 32 V columns then 16 zeros) at the V width: input column
    /// <c>j = 48 h + d</c> of the padded row is V column <c>32 h + d</c> when <c>d &lt; 32</c> and zero otherwise, so the wrong read equals the right read of B with its columns remapped.
    /// The substitution that shows the oracle tells the two widths apart.
    /// </summary>
    public static LoraAdapter KeyWidthReadEquivalent(LoraAdapter real, int[] layers)
    {
        var adapter = new LoraAdapter("mimo-o-keywidth", Rank, Alpha, ["fixture"]);
        foreach (int layer in layers)
        {
            var w = real.GetLayerWeights(layer, "o_proj")!.Value;
            nint b = LoraAdapter.AllocAligned((long)Rank * OIn), a = LoraAdapter.AllocAligned((long)Hidden * Rank);
            new Span<float>((void*)b, Rank * OIn).Clear();
            new ReadOnlySpan<float>((void*)w.AHandle, Hidden * Rank).CopyTo(new Span<float>((void*)a, Hidden * Rank));
            for (int r = 0; r < Rank; r++)
                for (int j = 0; j < OIn; j++)                // j: the position the wrong read takes its input from, in the padded row
                {
                    int h = j / KDim, d = j % KDim;
                    if (d < VDim) ((float*)b)[r * OIn + h * VDim + d] += ((float*)w.BHandle)[r * OIn + j];
                }
            adapter.AddLayerWeights(layer, "o_proj", new LoraLayerWeights(a, b, OIn, Hidden));
        }
        return adapter;
    }

    /// <summary>The synthetic GGUF, with <paramref name="merge"/> folded into each targeted layer's <c>attn_output.weight</c> (<c>W[o, i] += (alpha / rank) sum_r A[o, r] B[r, i]</c>).</summary>
    /// <remarks>
    /// <paramref name="q8Banks"/>: the routed expert banks as Q8_0 with the router std the Vulkan MiMo-V2 suite uses (<c>MiMoV2VulkanParityTests.Q80</c>). The Vulkan model has no F32 routed
    /// bank (it refuses one at load: "null host matrix"), so every Vulkan run of this fixture needs it; the CPU runs both.
    /// </remarks>
    public static byte[] Gguf(LoraAdapter? merge = null, bool q8Banks = false) => SyntheticMiMoV2Gguf.Build(new SyntheticMiMoV2Gguf.Options
    {
        GateUpQuant = q8Banks ? QuantizationType.Q8_0 : QuantizationType.F32,
        DownQuant = q8Banks ? QuantizationType.Q8_0 : QuantizationType.F32,
        RouterStd = q8Banks ? 0.3f : 0.6f,
        PatchAttnOutput = merge is null ? null : (name, f) =>
        {
            int layer = int.Parse(name.Split('.')[1]);
            if (merge.GetLayerWeights(layer, "o_proj") is not { } w) return;
            float scale = merge.Alpha / merge.Rank;
            float* a = (float*)w.AHandle, b = (float*)w.BHandle;
            for (int o = 0; o < Hidden; o++)
                for (int i = 0; i < OIn; i++)
                {
                    float acc = 0f;
                    for (int r = 0; r < Rank; r++) acc += a[o * Rank + r] * b[r * OIn + i];
                    f[o * OIn + i] += scale * acc;
                }
        },
    });

    public static float[] Copy(ITensor t)
    {
        var f = new float[checked((int)t.Shape.ElementCount)];
        new ReadOnlySpan<float>((void*)t.DataPointer, f.Length).CopyTo(f);
        return f;
    }

    public static float[] Cpu(string path, ILoraAdapter? adapter)
    {
        using var gguf = GgufFile.Open(path);
        ModelConfig cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = TransformerModel.LoadFromGguf(gguf, cfg, ThreadingConfig.SingleThreaded);
        int[] pos = Enumerable.Range(0, Ids.Length).ToArray();
        using ITensor t = model.Forward(Ids, pos, -1, null, adapter);
        return Copy(t);
    }

    public static float MaxAbs(float[] a) { float m = 0; foreach (float v in a) m = MathF.Max(m, MathF.Abs(v)); return m; }

    /// <summary>Per-row max |a - b| (rows of <see cref="SyntheticMiMoV2Gguf.Vocab"/> logits).</summary>
    public static float[] RowDiffs(float[] a, float[] b)
    {
        int vocab = SyntheticMiMoV2Gguf.Vocab, rows = a.Length / vocab;
        var d = new float[rows];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < vocab; c++) d[r] = MathF.Max(d[r], MathF.Abs(a[r * vocab + c] - b[r * vocab + c]));
        return d;
    }

    /// <summary>The Vulkan class's hook-vs-merged bound on the median row: 0.6% of the logit scale plus 2% of the effect.</summary>
    public static float VulkanBound(float scale, float effect) => 0.006f * scale + 0.02f * effect;

    public static float Median(float[] v) { var s = v.OrderBy(x => x).ToArray(); return s[s.Length / 2]; }
}

/// <summary>Device-free part: admission, the CPU apply against merged weights, the wrong-width substitution, and the CUDA load refusal.</summary>
public sealed class MiMoV2OProjLoraTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-mimo2-oproj-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;
    public MiMoV2OProjLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }
    public void Dispose() { try { Directory.Delete(_scratch, true); } catch { /* best effort */ } }

    private string Write(string name, LoraAdapter? merge = null)
    {
        string p = Path.Combine(_scratch, name + ".gguf");
        File.WriteAllBytes(p, MiMoV2OProjLoraFixture.Gguf(merge));
        return p;
    }

    private ModelConfig Config()
    {
        using var gguf = GgufFile.Open(Write("cfg"));
        return GgufModelConfigExtractor.Extract(gguf.Metadata);
    }

    /// <summary>The config really has distinct widths, and admission takes the V width only.</summary>
    [Fact]
    public unsafe void IsCompatible_AcceptsTheValueWidth_AndRefusesTheKeyWidth()
    {
        ModelConfig cfg = Config();
        Assert.True(cfg.HasDistinctValueHeadDim);
        Assert.Equal(MiMoV2OProjLoraFixture.VDim, cfg.GetValueHeadDim());
        Assert.Equal(MiMoV2OProjLoraFixture.KDim, cfg.HeadDim);
        using var good = MiMoV2OProjLoraFixture.Adapter([0, 1]);
        Assert.True(good.IsCompatible(cfg));
        using var keyWidth = new LoraAdapter("k", 2, 4f, ["fixture"]);
        keyWidth.AddLayerWeights(0, "o_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(MiMoV2OProjLoraFixture.Hidden * 2L), LoraAdapter.AllocAligned(2L * MiMoV2OProjLoraFixture.OInKeyWidth),
            MiMoV2OProjLoraFixture.OInKeyWidth, MiMoV2OProjLoraFixture.Hidden));
        Assert.False(keyWidth.IsCompatible(cfg));
    }

    /// <summary>
    /// CPU: the o_proj hook equals the adapter folded into attn_output.weight, on a dense global layer (0), a sliding MoE layer (1), a global MoE layer (4) and all trunk layers together; the
    /// adapter moves the logits; and reading the K-padded rows at the V width (as an adapter, see the fixture) lands far from the oracle, so the check can tell the widths apart.
    /// </summary>
    [Theory]
    [InlineData(new[] { 0 })]
    [InlineData(new[] { 1 })]
    [InlineData(new[] { 4 })]
    [InlineData(new[] { 0, 1, 2, 3, 4, 5 })]
    public void CpuOProjHook_ReadsTheValueWidth_EqualsMergedWeights(int[] layers)
    {
        string tag = string.Join("", layers);
        using var adapter = MiMoV2OProjLoraFixture.Adapter(layers);
        using var wrong = MiMoV2OProjLoraFixture.KeyWidthReadEquivalent(adapter, layers);
        string basePath = Write("base"), mergedPath = Write("merged-" + tag, adapter);
        float[] b = MiMoV2OProjLoraFixture.Cpu(basePath, null), hook = MiMoV2OProjLoraFixture.Cpu(basePath, adapter), merged = MiMoV2OProjLoraFixture.Cpu(mergedPath, null);
        float[] bad = MiMoV2OProjLoraFixture.Cpu(basePath, wrong);
        float scale = MiMoV2OProjLoraFixture.MaxAbs(b);
        float effect = MiMoV2OProjLoraFixture.Median(MiMoV2OProjLoraFixture.RowDiffs(b, hook));
        float miss = MiMoV2OProjLoraFixture.Median(MiMoV2OProjLoraFixture.RowDiffs(hook, merged)), worst = MiMoV2OProjLoraFixture.RowDiffs(hook, merged).Max();
        float wrongMiss = MiMoV2OProjLoraFixture.Median(MiMoV2OProjLoraFixture.RowDiffs(bad, merged));
        _out.WriteLine($"layers [{tag}]: logit scale {scale:F3}, median row effect {effect:F4}, hook-vs-merged median {miss:E2} worst {worst:E2}, key-width read vs merged median {wrongMiss:F4}");
        Assert.True(effect > 0.05f * scale, $"the adapter barely moves the logits ({effect:E3} of {scale:F3})");
        Assert.True(worst < 2e-4f * scale + 1e-5f, $"the CPU o_proj hook differs from the merged-weights oracle by {worst:E3}");
        Assert.True(wrongMiss > 0.2f * effect && wrongMiss > 100f * (2e-4f * scale + 1e-5f), $"a key-width read would be indistinguishable from the right one here ({wrongMiss:E3}, effect {effect:E3})");
    }

    /// <summary>
    /// The fixture the Vulkan class runs (Q8_0 routed banks; Vulkan has no F32 bank), on the CPU, with the Vulkan class's own statistics and bound: median row, hook vs merged within
    /// 0.6% of scale + 2% of the effect, the key-width read far outside it. So the Vulkan comparison is known to be meaningful before a GPU sees it. (The first version of the Vulkan class
    /// built F32 banks and failed at model construction on the Radeon 8060S.)
    /// </summary>
    [Theory]
    [InlineData(new[] { 0 })]
    [InlineData(new[] { 1 })]
    [InlineData(new[] { 4 })]
    [InlineData(new[] { 0, 1, 2, 3, 4, 5 })]
    public void CpuOProjHook_OnTheVulkanFixture_MeetsTheVulkanBound(int[] layers)
    {
        string tag = string.Join("", layers);
        using var adapter = MiMoV2OProjLoraFixture.Adapter(layers);
        using var wrong = MiMoV2OProjLoraFixture.KeyWidthReadEquivalent(adapter, layers);
        string basePath = Path.Combine(_scratch, "q8-base.gguf"), mergedPath = Path.Combine(_scratch, $"q8-merged-{tag}.gguf");
        File.WriteAllBytes(basePath, MiMoV2OProjLoraFixture.Gguf(q8Banks: true));
        File.WriteAllBytes(mergedPath, MiMoV2OProjLoraFixture.Gguf(adapter, q8Banks: true));
        float[] b = MiMoV2OProjLoraFixture.Cpu(basePath, null), hook = MiMoV2OProjLoraFixture.Cpu(basePath, adapter), merged = MiMoV2OProjLoraFixture.Cpu(mergedPath, null);
        float[] bad = MiMoV2OProjLoraFixture.Cpu(basePath, wrong);
        float scale = MiMoV2OProjLoraFixture.MaxAbs(b), effect = MiMoV2OProjLoraFixture.Median(MiMoV2OProjLoraFixture.RowDiffs(b, hook));
        float miss = MiMoV2OProjLoraFixture.Median(MiMoV2OProjLoraFixture.RowDiffs(hook, merged)), worst = MiMoV2OProjLoraFixture.RowDiffs(hook, merged).Max();
        float wrongMiss = MiMoV2OProjLoraFixture.Median(MiMoV2OProjLoraFixture.RowDiffs(bad, merged));
        float bound = MiMoV2OProjLoraFixture.VulkanBound(scale, effect);
        _out.WriteLine($"Q8_0 banks, layers [{tag}]: logit scale {scale:F3}, median row effect {effect:F4}, hook-vs-merged median {miss:E2} worst {worst:E2} (bound {bound:E2}), key-width read vs merged median {wrongMiss:F4}");
        Assert.True(effect > 0.05f * scale, $"the adapter barely moves the logits ({effect:E3} of {scale:F3})");
        Assert.True(miss <= bound, $"CPU o_proj hook is {miss:E3} from the merged-weights oracle on the Q8_0-bank fixture (bound {bound:E3})");
        Assert.True(wrongMiss > 0.2f * effect && wrongMiss > 5f * bound, $"a key-width read would be indistinguishable here ({wrongMiss:E3}, effect {effect:E3})");
    }

    /// <summary>CUDA has no o_proj apply on a distinct-V model at all: the loader refuses the architecture (so an adapter can never reach a wrong-width read there).</summary>
    [Fact]
    public void Cuda_RefusesTheArchitectureAtLoad()
    {
        ModelConfig cfg = Config();
        Assert.Equal(Architecture.MiMoV2, cfg.Architecture);
        var ex = Assert.Throws<NotSupportedException>(() => CudaTransformerModel.RejectUnsupportedArchitecture(cfg));
        Assert.Contains("CUDA", ex.Message);
    }
}

/// <summary>
/// Vulkan: the o_proj hook reads the compacted (V-width) attention output. Against the Vulkan model on merged weights and against the CPU effect; the key-width-read adapter is the
/// control that the bound discriminates. Random-weight MoE layers can flip one expert choice on a near-tie between two runs, which wrecks that row only, so the check is on the median row.
/// <b>GPU test: not run on the dev host in this PR (take the GPU lock first).</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class MiMoV2OProjLoraVulkanTests
{
    private readonly ITestOutputHelper _out;
    public MiMoV2OProjLoraVulkanTests(ITestOutputHelper output) => _out = output;

    private static float[] Vk(string path, string spvDir, ILoraAdapter? adapter)
    {
        using var gguf = GgufFile.Open(path);
        ModelConfig cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var vk = VulkanTransformerModel.LoadFromGguf(gguf, cfg, spvDir);
        vk.TrySetAllRowLogitsLimit(MiMoV2OProjLoraFixture.Ids.Length + 1);
        int[] pos = Enumerable.Range(0, MiMoV2OProjLoraFixture.Ids.Length).ToArray();
        using ITensor t = adapter is null ? vk.Forward(MiMoV2OProjLoraFixture.Ids, pos, deviceId: 0) : ((IModel)vk).Forward(MiMoV2OProjLoraFixture.Ids, pos, 0, null, adapter);
        return MiMoV2OProjLoraFixture.Copy(t);
    }

    [SkippableTheory]
    [InlineData(new[] { 0 })]
    [InlineData(new[] { 1 })]
    [InlineData(new[] { 4 })]
    [InlineData(new[] { 0, 1, 2, 3, 4, 5 })]
    public void VulkanOProjHook_ReadsTheValueWidth_EqualsMergedWeightsAndCpuEffect(int[] layers)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string dir = Path.Combine(Path.GetTempPath(), $"dotllm-mimo2-oproj-vk-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            using var adapter = MiMoV2OProjLoraFixture.Adapter(layers);
            using var wrong = MiMoV2OProjLoraFixture.KeyWidthReadEquivalent(adapter, layers);
            string basePath = Path.Combine(dir, "base.gguf"), mergedPath = Path.Combine(dir, "merged.gguf");
            File.WriteAllBytes(basePath, MiMoV2OProjLoraFixture.Gguf(q8Banks: true));   // Vulkan has no F32 routed bank: the Q8_0 banks of MiMoV2VulkanParityTests
            File.WriteAllBytes(mergedPath, MiMoV2OProjLoraFixture.Gguf(adapter, q8Banks: true));
            float[] vkBase = Vk(basePath, spvDir, null), vkHook = Vk(basePath, spvDir, adapter), vkMerged = Vk(mergedPath, spvDir, null), vkWrong = Vk(basePath, spvDir, wrong);
            float[] cpuBase = MiMoV2OProjLoraFixture.Cpu(basePath, null), cpuHook = MiMoV2OProjLoraFixture.Cpu(basePath, adapter);
            Assert.Equal(cpuBase.Length, vkBase.Length);
            float scale = MiMoV2OProjLoraFixture.MaxAbs(vkBase);
            float effect = MiMoV2OProjLoraFixture.Median(MiMoV2OProjLoraFixture.RowDiffs(vkBase, vkHook));
            float miss = MiMoV2OProjLoraFixture.Median(MiMoV2OProjLoraFixture.RowDiffs(vkHook, vkMerged));
            float wrongMiss = MiMoV2OProjLoraFixture.Median(MiMoV2OProjLoraFixture.RowDiffs(vkWrong, vkMerged));
            float[] cpuEffect = cpuHook.Zip(cpuBase, (x, y) => x - y).ToArray(), vkEffect = vkHook.Zip(vkBase, (x, y) => x - y).ToArray();
            float effectMiss = MiMoV2OProjLoraFixture.Median(MiMoV2OProjLoraFixture.RowDiffs(cpuEffect, vkEffect));
            float bound = MiMoV2OProjLoraFixture.VulkanBound(scale, effect);
            _out.WriteLine($"layers [{string.Join("", layers)}]: scale {scale:F3}, median row effect {effect:F4}, hook-vs-merged {miss:E2} (bound {bound:E2}), effect vs CPU effect {effectMiss:E2}, key-width read vs merged {wrongMiss:F4}");
            Assert.True(effect > 0.05f * scale, $"the adapter barely moves the Vulkan logits ({effect:E3})");
            Assert.True(miss <= bound, $"Vulkan o_proj hook is {miss:E3} from the Vulkan model on merged weights (bound {bound:E3})");
            Assert.True(effectMiss <= 0.01f * scale + 0.05f * effect, $"Vulkan adapter effect is {effectMiss:E3} from the CPU effect");
            Assert.True(wrongMiss > 0.2f * effect && wrongMiss > 5f * bound, $"control: a key-width read stays within {wrongMiss:E3} of the oracle (effect {effect:E3}); the bound cannot tell the widths apart");
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { /* best effort */ }
        }
    }
}
