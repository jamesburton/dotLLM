using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Cuda;

/// <summary>
/// CPU-only checks of the instrument the CUDA Olala LoRA suite (<see cref="CudaOlalaLoraTests"/>) measures against, so a GPU run cannot fail (or pass) because the oracle is wrong (#1984): the synthetic model
/// runs on the CPU, the merged-weights GGUF carries exactly <c>W + (alpha / rank) A B</c>, an alpha-0 merge reproduces the base forward, and every adapter site is observable (moves the CPU logits). No GPU.
/// </summary>
[Collection(GpuCollection.Name)]   // CPU-only, but it lives in the Cuda namespace: GpuCollectionGuardTests wants every class there serialized
public sealed unsafe class OlalaLoraMergedOracleCpuTests
{
    private readonly ITestOutputHelper _out;
    public OlalaLoraMergedOracleCpuTests(ITestOutputHelper output) => _out = output;

    private static readonly int[] Ids = [5, 17, 3, 42, 8, 71, 20, 9, 33, 64, 12, 50];
    private static readonly int[] Dec = [7, 31, 4, 88];
    private const int Vocab = SyntheticOlalaGguf.Vocab;

    private static (GgufFile File, ModelConfig Config) Open()
    {
        var f = GgufFile.Open(OlalaLoraTestSupport.SyntheticPath());
        return (f, GgufModelConfigExtractor.Extract(f.Metadata));
    }

    private static float[] Cpu(GgufFile f, ModelConfig cfg)
    {
        using var cpu = Assert.IsType<OlalaTransformerModel>(ModelLoader.CreateCpuModelFromGguf(f, cfg));
        var all = new List<float>();
        using (var t = cpu.Forward(Ids, Enumerable.Range(0, Ids.Length).ToArray(), -1)) all.AddRange(OlalaOracleData.Rows(t, Ids.Length, Vocab));
        for (int j = 0; j < Dec.Length; j++)
            using (var t = cpu.Forward([Dec[j]], [Ids.Length + j], -1)) all.AddRange(OlalaOracleData.Rows(t, 1, Vocab));
        return all.ToArray();
    }

    private static float[] CpuMergedOf(GgufFile f, ModelConfig cfg, ILoraAdapter adapter)
    {
        string path = OlalaLoraTestSupport.WriteMerged(f, cfg, adapter);
        try
        {
            using var mf = GgufFile.Open(path);
            return Cpu(mf, cfg);
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    private static int Rows => Ids.Length + Dec.Length;

    [Fact]
    public void SyntheticModel_RunsOnTheCpu_FiniteDeterministicAndLively()
    {
        var (f, cfg) = Open();
        using var _ = f;
        Assert.Equal("MVMMV", cfg.Olala!.LayerTypes);
        Assert.Equal(Vocab, cfg.VocabSize);
        float[] a = Cpu(f, cfg), b = Cpu(f, cfg);
        Assert.All(a, v => Assert.True(float.IsFinite(v)));
        Assert.True(OlalaLoraTestSupport.BitIdentical(a, b));
        // not degenerate: rows differ from each other and the distribution is not flat
        Assert.True(OlalaOracleData.Kl(a.AsSpan(0, Vocab), a.AsSpan(5 * Vocab, Vocab)) > 1e-3);
        Assert.True(a.Take(Vocab).Max() - a.Take(Vocab).Min() > 0.5f);
    }

    [Fact]
    public void ZeroAlphaMerge_ReproducesTheBaseForward()
    {
        var (f, cfg) = Open();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 4, alpha: 0f, seed: 5);
        float[] baseRows = Cpu(f, cfg), merged = CpuMergedOf(f, cfg, ad);
        var (kl, ab) = OlalaLoraTestSupport.Worst(baseRows, merged, Rows, Vocab);
        _out.WriteLine($"alpha 0 merge vs base: KL {kl:E2}, |dlogit| {ab:E2}");
        Assert.True(kl < 1e-8 && ab < 1e-3, "the merge machinery (GGUF rewrite, F32 tensors) must not move the forward by itself");
    }

    [Fact]
    public void MergedTensors_AreBasePlusScaledAB_AndOnlyTheAdaptedExpertSliceMoves()
    {
        var (f, cfg) = Open();
        using var _ = f;
        // one dense site (layer 0 ssm_in) and one expert slice (layer 1, expert 3, up)
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 3, alpha: 6, seed: 9,
            include: (l, s) => (l == 0 && s == OlalaLoraSites.SsmIn) || (l == 1 && s == "ffn_up_exps.3"));
        string path = OlalaLoraTestSupport.WriteMerged(f, cfg, ad);
        try
        {
            using var mf = GgufFile.Open(path);
            float scale = ad.Alpha / ad.Rank;
            foreach (var (layer, site, _, w) in ad.EnumerateWeights()!)
            {
                var (tensor, expert) = OlalaLoraTestSupport.TensorOf(layer, site);
                var src = f.TensorsByName[tensor]; var dst = mf.TensorsByName[tensor];
                Assert.Equal(QuantizationType.F32, dst.QuantizationType);
                long inD = src.Shape[0], outD = src.Shape[1], count = inD * outD * (src.Shape.Rank > 2 ? src.Shape[2] : 1);
                var want = new float[count]; var got = new float[count];
                Dequantize.ToFloat32(f.TensorDataPointer(src), count, src.QuantizationType, want);
                Dequantize.ToFloat32(mf.TensorDataPointer(dst), count, dst.QuantizationType, got);
                long lo = Math.Max(expert, 0) * outD * inD, hi = lo + outD * inD;
                float* a = (float*)w.AHandle, b = (float*)w.BHandle;
                double worst = 0;
                for (long i = 0; i < count; i++)
                {
                    double expect = want[i];
                    if (i >= lo && i < hi)
                    {
                        long o = (i - lo) / inD, k = (i - lo) % inD;
                        double acc = 0;
                        for (int r = 0; r < ad.Rank; r++) acc += (double)a[o * ad.Rank + r] * b[r * inD + k];
                        expect += scale * acc;
                    }
                    worst = Math.Max(worst, Math.Abs(got[i] - expect));
                }
                _out.WriteLine($"{tensor} expert {expert}: worst |merged - (W + scale A B)| = {worst:E2}");
                Assert.True(worst < 1e-5, $"{tensor}: merged weights differ from W + scale * A B by {worst:E2}");
            }
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    [Fact]
    public void SyntheticAdapterFactors_AreF16Exact()
    {
        var (f, cfg) = Open();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 5, alpha: 5, seed: 3);
        foreach (var (_, _, _, w) in ad.EnumerateWeights()!)
        {
            for (long i = 0; i < 5L * w.InputDim; i++) { float v = ((float*)w.BHandle)[i]; Assert.Equal(v, (float)(Half)v); }
            for (long i = 0; i < 5L * w.OutputDim; i++) { float v = ((float*)w.AHandle)[i]; Assert.Equal(v, (float)(Half)v); }
        }
    }

    /// <summary>Every adapter site, alone, must move the CPU logits: a site the model cannot see could never be caught by a skip-mutant on the GPU either.</summary>
    [Theory]
    [InlineData("ssm_in")]
    [InlineData("ssm_in_dyn")]
    [InlineData("attn_output")]
    [InlineData("attn_q")]
    [InlineData("attn_wa_k")]
    [InlineData("attn_wa_v")]
    [InlineData("attn_wb_k")]
    [InlineData("attn_wb_v")]
    [InlineData("attn_shift_k")]
    [InlineData("attn_shift_v")]
    [InlineData("attn_lambda")]
    [InlineData("attn_gate")]
    [InlineData("ffn_gate_inp")]
    [InlineData("ffn_latent_down")]
    [InlineData("ffn_latent_up")]
    [InlineData("ffn_up_shexp")]
    [InlineData("ffn_down_shexp")]
    [InlineData("ffn_up_exps.*")]
    [InlineData("ffn_down_exps.*")]
    public void EverySite_IsObservableOnTheSyntheticModel(string site)
    {
        var (f, cfg) = Open();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 4, alpha: 8, seed: 21, include: OlalaLoraTestSupport.OnlySite(site));
        Assert.NotEmpty(ad.EnumerateWeights()!);
        float[] baseRows = Cpu(f, cfg), merged = CpuMergedOf(f, cfg, ad);
        var (kl, ab) = OlalaLoraTestSupport.Worst(baseRows, merged, Rows, Vocab);
        _out.WriteLine($"{site}: merged vs base KL {kl:E2}, |dlogit| {ab:E2}");
        Assert.True(kl > 1e-8, $"{site} is not observable (KL {kl:E2}): raise the factor magnitude");
    }

    /// <summary>The all-sites adapter used by the GPU suite must move the logits visibly, and a different seed must give a different result (the oracle is sensitive to the adapter's content).</summary>
    [Fact]
    public void AllSitesAdapter_MovesTheLogits_AndDependsOnItsContent()
    {
        var (f, cfg) = Open();
        using var _ = f;
        using var a = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 11);
        using var b = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 12);
        float[] baseRows = Cpu(f, cfg), ma = CpuMergedOf(f, cfg, a), mb = CpuMergedOf(f, cfg, b);
        var (klBase, _) = OlalaLoraTestSupport.Worst(baseRows, ma, Rows, Vocab);
        var (klAb, _) = OlalaLoraTestSupport.Worst(ma, mb, Rows, Vocab);
        _out.WriteLine($"all sites: KL(base, A) {klBase:E2}; KL(A, B) {klAb:E2}");
        Assert.True(klBase > 1e-6);
        Assert.True(klAb > 1e-6);
    }
}
