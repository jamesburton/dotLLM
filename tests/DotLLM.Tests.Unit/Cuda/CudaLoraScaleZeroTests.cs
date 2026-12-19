using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2422: on the dense CUDA host a LoRA site at scale 0 never reads its factors, on the fused delta route (at most 64 rows) and on the cuBLAS GEMM / GEMV routes. Sites carry NaN
/// factors; the output must be bit-identical to the adapter that omits them, and a scale-1 control with the same NaN must go non-finite. Mutants (measured, Strix ZLUDA): removing
/// the fused-route guard fails the fused arm; removing the cuBLAS-route guard does NOT fail the cuBLAS arm, because BLAS alpha = 0 is a quick return that never reads A or x (so the
/// guard there only saves two launches; it is not a leak fix), which is why this arm is a regression guard for the route, not proof of the guard.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaLoraScaleZeroTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-scalezero-{Guid.NewGuid():N}");
    public CudaLoraScaleZeroTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, true); } catch { /* best-effort */ } }

    private const int H = 16, Layers = 2, Heads = 2, HD = 8, V = 8, Inter = 24, Rank = 4;

    private static ModelConfig Config() => new()
    {
        Architecture = Architecture.Llama, VocabSize = V, HiddenSize = H, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads, HeadDim = HD,
        MaxSequenceLength = 16, AttentionType = AttentionType.GQA, PositionEncodingType = PositionEncodingType.RoPE,
        RoPEConfig = new RoPEConfig(Theta: 1_000_000.0f, DimensionCount: HD, Type: RoPEType.Norm), ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm,
        NormEpsilon = 1e-5f, TiedEmbeddings = false, ChatTemplate = null,
    };

    private static bool CudaPresent() { try { return CudaDevice.IsAvailable(); } catch { return false; } }

    private static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    private static string WriteDense(string dir)
    {
        string path = Path.Combine(dir, $"dense-{Guid.NewGuid():N}.safetensors");
        var b = new SafetensorsFixtureBuilder();
        void Add(string name, int[] shape, float amp, int seed, float center = 0f, float jitter = 0f)
        {
            long n = 1; foreach (int d in shape) n *= d;
            var v = new float[n];
            for (long i = 0; i < n; i++) v[i] = jitter > 0 ? center + jitter * Hash(seed, i) : amp * Hash(seed, i);
            b.AddFloat32(name, shape, v);
        }
        Add("model.embed_tokens.weight", [V, H], 0.3f, 1); Add("model.norm.weight", [H], 1f, 2, 1f, 0.05f); Add("lm_head.weight", [V, H], 0.3f, 3);
        for (int l = 0; l < Layers; l++)
        {
            int s = 100 * (l + 1); string p = $"model.layers.{l}";
            Add($"{p}.input_layernorm.weight", [H], 0, s, 1f, 0.05f); Add($"{p}.post_attention_layernorm.weight", [H], 0, s + 1, 1f, 0.05f);
            Add($"{p}.self_attn.q_proj.weight", [Heads * HD, H], 0.2f, s + 2); Add($"{p}.self_attn.k_proj.weight", [Heads * HD, H], 0.2f, s + 3);
            Add($"{p}.self_attn.v_proj.weight", [Heads * HD, H], 0.2f, s + 4); Add($"{p}.self_attn.o_proj.weight", [H, Heads * HD], 0.2f, s + 5);
            Add($"{p}.mlp.gate_proj.weight", [Inter, H], 0.2f, s + 6); Add($"{p}.mlp.up_proj.weight", [Inter, H], 0.2f, s + 7); Add($"{p}.mlp.down_proj.weight", [H, Inter], 0.2f, s + 8);
        }
        b.WriteTo(path);
        return path;
    }

    private static float Hash(int seed, long i) => MathF.Sin(0.61803398875f * (i + 1) + seed * 0.37f);

    private static readonly (string Proj, int In, int Out)[] Sites = [("q_proj", H, Heads * HD), ("k_proj", H, Heads * HD), ("v_proj", H, Heads * HD), ("o_proj", Heads * HD, H)];

    /// <summary>The attention adapter; <paramref name="poison"/> picks the (layer, proj) sites whose factors are NaN, those carry scale <paramref name="poisonScale"/>; <paramref name="omit"/> drops sites.</summary>
    private static LoraAdapter Adapter(Func<int, string, bool> poison, float poisonScale, Func<int, string, bool>? omit = null)
    {
        var ad = new LoraAdapter("sz", Rank, 2f * Rank, ["q_proj", "k_proj", "v_proj", "o_proj"]);
        for (int l = 0; l < Layers; l++)
            foreach (var (proj, inD, outD) in Sites)
            {
                if (omit is not null && omit(l, proj)) continue;
                bool bad = poison(l, proj);
                int s = 77 + l * 1009 + proj[0];
                nint b = LoraAdapter.AllocAligned((long)Rank * inD), a = LoraAdapter.AllocAligned((long)outD * Rank);
                for (int i = 0; i < Rank * inD; i++) ((float*)b)[i] = bad ? float.NaN : 0.4f * Hash(s, i);
                for (int i = 0; i < outD * Rank; i++) ((float*)a)[i] = bad ? float.NaN : 0.4f * Hash(s + 17, i);
                ad.AddLayerWeights(l, proj, bad ? new LoraLayerWeights(a, b, inD, outD, SiteRank: Rank, SiteScale: poisonScale) : new LoraLayerWeights(a, b, inD, outD));
            }
        return ad;
    }

    /// <summary>Prefill of 8 tokens, then one decode token; both last rows.</summary>
    private static (float[] Prefill, float[] Decode) Run(string path, string ptx, ILoraAdapter ad)
    {
        using var sf = SafetensorsFile.Open(path);
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, Config(), 0, ptx);
        int[] ids = [0, 1, 2, 3, 4, 5, 6, 7];
        using var kv = m.CreateKvCache(16);
        float[] pre, dec;
        using (ITensor t = m.Forward(ids, Enumerable.Range(0, 8).ToArray(), -1, kv, ad)) pre = Last(t);
        using (ITensor t = m.Forward([3], [8], -1, kv, ad)) dec = Last(t);
        return (pre, dec);
    }

    private static float[] Last(ITensor t)
    {
        int rows = t.Shape[0], v = t.Shape[1]; var r = new float[v];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)(rows - 1) * v, v).CopyTo(r); return r;
    }

    private static void Bits(float[] expected, float[] actual, string what)
        => Assert.True(expected.Select(BitConverter.SingleToInt32Bits).SequenceEqual(actual.Select(BitConverter.SingleToInt32Bits)), $"{what}: a scale-0 site with NaN factors changed the output");

    [SkippableTheory]
    [InlineData(false)]   // fused F16-act delta kernel (default for at most 64 rows)
    [InlineData(true)]    // cuBLAS GEMM (prefill) and GEMV (decode)
    public void ScaleZeroSite_NeverReadsItsFactors_OnEveryRoute(bool cublas)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU"); string? ptx = Ptx(); Skip.If(ptx is null, "PTX not found");
        string path = WriteDense(_scratch);
        bool saved = CudaTransformerModel.CublasLoraDelta;
        CudaTransformerModel.CublasLoraDelta = cublas;
        try
        {
            static bool Zeroed(int l, string p) => (l == 0 && p == "q_proj") || (l == 1 && p == "o_proj");
            using var withZero = Adapter(Zeroed, poisonScale: 0f);
            using var omitted = Adapter((_, _) => false, 0f, omit: Zeroed);
            var z = Run(path, ptx!, withZero); var o = Run(path, ptx!, omitted);
            string route = cublas ? "cuBLAS" : "fused";
            Bits(o.Prefill, z.Prefill, $"{route} prefill"); Bits(o.Decode, z.Decode, $"{route} decode");

            // control: the same NaN factors at the default scale reach the output on this route
            using var live = Adapter(Zeroed, poisonScale: float.NaN);
            var l2 = Run(path, ptx!, live);
            Assert.Contains(l2.Prefill, v => !float.IsFinite(v));
        }
        finally { CudaTransformerModel.CublasLoraDelta = saved; }
    }
}
