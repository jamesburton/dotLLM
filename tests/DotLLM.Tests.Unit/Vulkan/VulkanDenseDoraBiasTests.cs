using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using DotLLM.Vulkan;
using Xunit;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// DoRA on the Vulkan dense host over projections that CARRY A BIAS (Qwen2-style q/k/v biases, plus whatever else the loader reads), #2375: peft keeps the bias outside the scale
/// (<c>y = g (W0 x + s B A x) + b</c>), which the host reaches as <c>g y + (1 - g) b</c> after the delta. Oracle: the same device running a model whose weights are
/// <c>g (.) (W0 + s B A)</c> (double, F16-rounded g) with the SAME biases. The no-bias Muse Glimmer fixture cannot see a misplaced bias term; this one can.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanDenseDoraBiasTests : IDisposable
{
    private const int Vocab = 61, Hidden = 32, Heads = 2, HeadDim = 16, Inter = 48, Layers = 2, Rank = 3;
    private const float Alpha = 6f;
    private static readonly int[] Tokens = [1, 5, 9, 5, 60, 59, 8, 3];
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-vk-dorabias-{Guid.NewGuid():N}");
    public VulkanDenseDoraBiasTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { } }

    private static ModelConfig Config() => new()
    {
        Architecture = Architecture.Llama, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads,
        HeadDim = HeadDim, MaxSequenceLength = 64, NormEpsilon = 1e-5f, TiedEmbeddings = false,
        RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: HeadDim, Type: RoPEType.Norm),
    };

    private static readonly (string Name, string Site, int Out, int In)[] Sites =
    [
        ("self_attn.q_proj", "q_proj", Heads * HeadDim, Hidden), ("self_attn.k_proj", "k_proj", Heads * HeadDim, Hidden), ("self_attn.v_proj", "v_proj", Heads * HeadDim, Hidden),
        ("self_attn.o_proj", "o_proj", Hidden, Heads * HeadDim), ("mlp.gate_proj", "gate_proj", Inter, Hidden), ("mlp.up_proj", "up_proj", Inter, Hidden), ("mlp.down_proj", "down_proj", Hidden, Inter),
    ];

    private static float[] Rnd(Random r, int n, float amp) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = ((float)r.NextDouble() * 2f - 1f) * amp; return a; }

    /// <summary>Writes the model; <paramref name="dora"/> merges <c>g (.) (W + s B A)</c> into the listed sites' weights (biases untouched).</summary>
    private string Write(Dictionary<(int, string), (float[] A, float[] B, float[] M)>? dora, HashSet<string> only)
    {
        var rng = new Random(42);
        var b = new SafetensorsFixtureBuilder();
        b.AddFloat32("model.embed_tokens.weight", [Vocab, Hidden], Rnd(rng, Vocab * Hidden, 0.3f));
        b.AddFloat32("model.norm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
        for (int l = 0; l < Layers; l++)
        {
            b.AddFloat32($"model.layers.{l}.input_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            b.AddFloat32($"model.layers.{l}.post_attention_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            foreach (var (n, site, o, i) in Sites)
            {
                float[] w = Rnd(rng, o * i, 0.15f), bias = Rnd(rng, o, 1.5f);   // a large bias: a misplaced (1 - g) b term cannot hide
                if (dora is not null && dora.TryGetValue((l, site), out var d))
                {
                    float s = Alpha / Rank;
                    for (int r = 0; r < o; r++)
                    {
                        var eff = new double[i]; double ss = 0;
                        for (int c = 0; c < i; c++)
                        {
                            double dl = 0; for (int k = 0; k < Rank; k++) dl += (double)d.A[r * Rank + k] * d.B[k * i + c];
                            eff[c] = w[r * i + c] + s * dl; ss += eff[c] * eff[c];
                        }
                        double g = (double)(Half)(float)(d.M[r] / Math.Sqrt(ss));
                        for (int c = 0; c < i; c++) w[r * i + c] = (float)(g * eff[c]);
                    }
                }
                b.AddFloat32($"model.layers.{l}.{n}.weight", [o, i], w);
                if (only.Contains(site)) b.AddFloat32($"model.layers.{l}.{n}.bias", [o], bias);
            }
        }
        b.AddFloat32("lm_head.weight", [Vocab, Hidden], Rnd(rng, Vocab * Hidden, 0.3f));
        string path = Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.safetensors");
        b.WriteTo(path);
        return path;
    }

    private static float[] Run(VulkanTransformerModel m, ILoraAdapter? ad)
    {
        using ITensor t = m.Forward(Tokens, Enumerable.Range(0, Tokens.Length).ToArray(), -1, null, ad);
        return new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.Shape.ElementCount).ToArray();
    }

    private static double Dist(float[] a, float[] b) { double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }

    [SkippableFact]
    public void Dora_OverBiasedProjections_MatchesTheMergedModel_AndTheBiasMutantsFail()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var rng = new Random(5);
        var dora = new Dictionary<(int, string), (float[], float[], float[])>();
        var ad = new LoraAdapter("bias-dora", Rank, Alpha, ["x"]);
        // the base weights come from the SAME generator the writer uses, so the magnitudes are drawn against the true norm: rebuild them by writing the base once and reading it back
        string basePath = Write(null, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]);
        using (var sf = SafetensorsFile.Open(basePath))
        {
            for (int l = 0; l < Layers; l++)
                foreach (var (n, site, o, i) in Sites)
                {
                    float[] A = Rnd(rng, o * Rank, 0.3f), B = Rnd(rng, Rank * i, 0.3f);
                    float[] w = ReadWeight(sf, $"model.layers.{l}.{n}.weight", o * i);
                    var M = new float[o];
                    for (int r = 0; r < o; r++)
                    {
                        double ss = 0;
                        for (int c = 0; c < i; c++) { double dl = 0; for (int k = 0; k < Rank; k++) dl += (double)A[r * Rank + k] * B[k * i + c]; double e = w[r * i + c] + (Alpha / Rank) * dl; ss += e * e; }
                        M[r] = (float)(Math.Sqrt(ss) * (0.5 + 1.5 * rng.NextDouble()));
                    }
                    dora[(l, site)] = (A, B, M);
                    nint ah = LoraAdapter.AllocAligned(A.Length), bh = LoraAdapter.AllocAligned(B.Length), mh = LoraAdapter.AllocAligned(M.Length);
                    A.CopyTo(new Span<float>((void*)ah, A.Length)); B.CopyTo(new Span<float>((void*)bh, B.Length)); M.CopyTo(new Span<float>((void*)mh, M.Length));
                    ad.AddLayerWeights(l, site, new LoraLayerWeights(ah, bh, i, o, MagnitudeHandle: mh));
                }
        }
        var all = new HashSet<string>(Sites.Select(s => s.Site));
        string mergedPath = Write(dora, all);
        float[] merged, runtime, mutDropBias, mutDropEpi, plain;
        using (var sf = SafetensorsFile.Open(mergedPath))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(), spv)) merged = Run(m, null);
        using (var sf = SafetensorsFile.Open(basePath))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(), spv))
        {
            runtime = Run(m, ad);
            Assert.True(m.DoraEpilogueRecords > 0);
            m.DoraMutation = VulkanTransformerModel.DoraMutantVk.DropBiasTerm; mutDropBias = Run(m, ad);
            m.DoraMutation = VulkanTransformerModel.DoraMutantVk.DropEpilogue; mutDropEpi = Run(m, ad);
            m.DoraMutation = VulkanTransformerModel.DoraMutantVk.None;
            plain = Run(m, null);
        }
        double err = Dist(runtime, merged), dropBias = Dist(mutDropBias, merged), dropEpi = Dist(mutDropEpi, merged), baseDist = Dist(plain, merged);
        Console.WriteLine($"bias DoRA: runtime vs merged {err:E3}; mutants: drop (1-g)b term {dropBias:E3}, drop epilogue {dropEpi:E3}; base {baseDist:E3}");
        double scale = Math.Max(1.0, merged.Max(MathF.Abs));
        Assert.True(err < 3e-3 * scale, $"runtime DoRA over biased projections differs from the merged model ({err:E3})");
        Assert.True(dropBias > 20 * err + 1e-2 * scale, $"the bias term is not observable ({dropBias:E3} vs {err:E3})");
        Assert.True(dropEpi > 20 * err + 1e-2 * scale, $"the epilogue is not observable ({dropEpi:E3})");
    }

    private static float[] ReadWeight(SafetensorsFile sf, string name, int n)
    {
        return new ReadOnlySpan<float>((void*)sf.GetTensorPointer(name), n).ToArray();
    }
}
