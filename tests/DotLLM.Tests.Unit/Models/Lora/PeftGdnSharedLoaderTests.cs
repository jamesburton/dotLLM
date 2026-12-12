using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// PEFT loader coverage of the Qwen3.5 / 3.6 hybrid sites (#2143): Gated-DeltaNet <c>linear_attn.*</c> (with the HF grouped to GGUF tiled value-head permutation),
/// the shared expert, the router <c>mlp.gate</c> and <c>mlp.shared_expert_gate</c>.
/// <para>
/// Oracle (merged weights): for every site the loaded factors' dense delta <c>s * A' B'</c> must equal the HF delta <c>s * B_hf A_hf</c> converted the way llama.cpp's
/// <c>convert_hf_to_gguf</c> converts the BASE weight (<c>_reorder_v_heads</c>, the non-LoRA branch: reshape <c>[nk, r, hd]</c>, swap the first two axes). The conversion is linear, so
/// <c>convert(W + dW) = convert(W) + convert(dW)</c>: checking the delta is checking the merged weight. The test's conversion is written as an explicit scatter over (k, j, d), the
/// loader's as a gather index (llama.cpp's LoRA branch), so they share no code. Fixture: NKHead = 2, NVHead = 6 (r = 3, so nk != r: a gather/scatter direction bug is visible),
/// hidden 20 != nv * dv = 24, and every projection non-square.
/// </para>
/// </summary>
public sealed unsafe class PeftGdnSharedLoaderTests : IDisposable
{
    private const int Hidden = 20, NK = 2, NV = 6, DState = 4, Rank = 3, Experts = 5, SharedInter = 12, NumLayers = 2;
    private const float Alpha = 6f;
    private const float Tol = 2e-5f;
    private const int R = NV / NK, VDim = NV * DState, Qkv = (2 * NK + NV) * DState;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-peft-gdn-{Guid.NewGuid():N}");

    public PeftGdnSharedLoaderTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { } }

    private static ModelConfig Config() => new()
    {
        Architecture = Architecture.Qwen3MoeHybrid,
        VocabSize = 16,
        HiddenSize = Hidden,
        IntermediateSize = 0,
        NumLayers = NumLayers,
        NumAttentionHeads = 2,
        NumKvHeads = 1,
        HeadDim = 8,
        MaxSequenceLength = 16,
        RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: 4, Type: RoPEType.NeoX),
        HybridLayout = new HybridLayerLayout { LayerKind = [HybridLayerKind.GatedDeltaNet, HybridLayerKind.Attention], HeadCountKv = [0, 1], FeedForwardLength = [0, 0] },
        GdnConfig = new GatedDeltaNetConfig(FullAttnInterval: 2, NVHead: NV, NKHead: NK, DState: DState, DInner: VDim, DConv: 4),
        Moe = new MoeConfig { NumExperts = Experts, NumExpertsPerTok = 2, MoeIntermediateSize = 24, SharedExpertIntermediateSize = SharedInter, HasSharedExpertGate = true },
    };

    /// <summary>One PEFT site: HF tensor name stem under layers.N, and its (input, output) dims.</summary>
    private static readonly (int Layer, string Hf, string Site, int In, int Out)[] Sites =
    [
        (0, "linear_attn.in_proj_qkv", "in_proj_qkv", Hidden, Qkv),
        (0, "linear_attn.in_proj_z", "in_proj_z", Hidden, VDim),
        (0, "linear_attn.in_proj_a", "in_proj_a", Hidden, NV),
        (0, "linear_attn.in_proj_b", "in_proj_b", Hidden, NV),
        (0, "linear_attn.out_proj", "out_proj", VDim, Hidden),
        (0, "mlp.shared_expert.gate_proj", "mlp.shared_expert.gate_proj", Hidden, SharedInter),
        (0, "mlp.shared_expert.up_proj", "mlp.shared_expert.up_proj", Hidden, SharedInter),
        (1, "mlp.shared_expert.down_proj", "mlp.shared_expert.down_proj", SharedInter, Hidden),
        (0, "mlp.gate", "mlp.gate", Hidden, Experts),
        (1, "mlp.gate", "mlp.gate", Hidden, Experts),
        (1, "mlp.shared_expert_gate", "mlp.shared_expert_gate", Hidden, 1),
    ];

    private sealed record Hf(float[] A, float[] B, int In, int Out);   // PEFT lora_A [r, in], lora_B [out, r]

    private static Hf Random(int seed, int inDim, int outDim)
    {
        var rng = new System.Random(seed);
        float[] Fill(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = ((float)rng.NextDouble() * 2f - 1f) * 0.3f; return a; }
        return new Hf(Fill(Rank * inDim), Fill(outDim * Rank), inDim, outDim);
    }

    /// <summary>Dense HF delta <c>s * B_hf A_hf</c>, row-major [out, in].</summary>
    private static float[] Delta(Hf h)
    {
        float s = Alpha / Rank;
        var d = new float[h.Out * h.In];
        for (int o = 0; o < h.Out; o++)
            for (int i = 0; i < h.In; i++)
            {
                double acc = 0;
                for (int r = 0; r < Rank; r++) acc += (double)h.B[o * Rank + r] * h.A[r * h.In + i];
                d[o * h.In + i] = (float)(s * acc);
            }
        return d;
    }

    /// <summary>Delta of the LOADED factors (dotLLM A [out, r], B [r, in]): <c>s * A B</c>.</summary>
    private static float[] LoadedDelta(LoraLayerWeights w, float scale)
    {
        float* a = (float*)w.AHandle, b = (float*)w.BHandle;
        var d = new float[w.OutputDim * w.InputDim];
        for (int o = 0; o < w.OutputDim; o++)
            for (int i = 0; i < w.InputDim; i++)
            {
                double acc = 0;
                for (int r = 0; r < Rank; r++) acc += (double)a[o * Rank + r] * b[r * w.InputDim + i];
                d[o * w.InputDim + i] = (float)(scale * acc);
            }
        return d;
    }

    /// <summary>llama.cpp <c>_reorder_v_heads</c> (non-LoRA branch) on a dense [rows, cols] matrix along <paramref name="dim"/> (0 rows, 1 cols), rows <c>[first, first + nk*r*hd)</c> only for dim 0.</summary>
    private static float[] ReorderV(float[] m, int rows, int cols, int dim, int nk, int r, int hd, int first = 0, bool inverse = false)
    {
        var o = (float[])m.Clone();
        if (dim == 0)
            for (int k = 0; k < nk; k++)
                for (int j = 0; j < r; j++)
                    for (int d = 0; d < hd; d++)
                    {
                        int grouped = first + (k * r + j) * hd + d, tiled = first + (j * nk + k) * hd + d;
                        int src = inverse ? tiled : grouped, dst = inverse ? grouped : tiled;
                        for (int c = 0; c < cols; c++) o[dst * cols + c] = m[src * cols + c];
                    }
        else
            for (int k = 0; k < nk; k++)
                for (int j = 0; j < r; j++)
                    for (int d = 0; d < hd; d++)
                    {
                        int grouped = (k * r + j) * hd + d, tiled = (j * nk + k) * hd + d;
                        int src = inverse ? tiled : grouped, dst = inverse ? grouped : tiled;
                        for (int row = 0; row < rows; row++) o[row * cols + dst] = m[row * cols + src];
                    }
        return o;
    }

    /// <summary>The GGUF-layout delta llama.cpp's converter would produce for the HF delta of <paramref name="site"/>.</summary>
    private static float[] Converted(string site, float[] dW, int inDim, int outDim, int nk = NK, int r = R, bool inverse = false, int qkvFirst = 2 * NK * DState)
        => site switch
        {
            "in_proj_qkv" => ReorderV(dW, outDim, inDim, 0, nk, r, DState, qkvFirst, inverse),
            "in_proj_z" => ReorderV(dW, outDim, inDim, 0, nk, r, DState, 0, inverse),
            "in_proj_a" or "in_proj_b" => ReorderV(dW, outDim, inDim, 0, nk, r, 1, 0, inverse),
            "out_proj" => ReorderV(dW, outDim, inDim, 1, nk, r, DState, 0, inverse),
            _ => dW,
        };

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    private string Write(Dictionary<(int Layer, string Hf), Hf> factors, string prefix = "base_model.model.model.language_model.", string suffix = "")
    {
        string dir = Path.Combine(_scratch, $"ad-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"),
            JsonSerializer.Serialize(new { r = Rank, lora_alpha = Alpha, target_modules = new[] { "q_proj" }, task_type = "CAUSAL_LM", use_rslora = false, use_dora = false }));
        var b = new SafetensorsFixtureBuilder();
        foreach (var ((layer, hf), h) in factors)
        {
            b.AddFloat32($"{prefix}layers.{layer}.{hf}.lora_A{suffix}.weight", [Rank, h.In], h.A);
            b.AddFloat32($"{prefix}layers.{layer}.{hf}.lora_B{suffix}.weight", [h.Out, Rank], h.B);
        }
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static Dictionary<(int, string), Hf> AllFactors()
    {
        var f = new Dictionary<(int, string), Hf>();
        foreach (var s in Sites) f[(s.Layer, s.Hf)] = Random(1000 + s.Layer * 37 + s.Hf.Length, s.In, s.Out);
        return f;
    }

    public static IEnumerable<object[]> SiteCases() => Sites.Select((s, i) => new object[] { i });

    /// <summary>The merged-weights oracle, per site: loaded delta == convert(HF delta), exactly (to fp32 summation order).</summary>
    [Theory]
    [MemberData(nameof(SiteCases))]
    public void LoadedFactors_EqualTheConvertedHfDelta(int index)
    {
        var (layer, hf, site, inDim, outDim) = Sites[index];
        var factors = AllFactors();
        using var adapter = PeftAdapterLoader.LoadFromDirectory("t", Write(factors), Config());
        var w = adapter.GetLayerWeights(layer, site)!.Value;
        Assert.Equal((inDim, outDim), (w.InputDim, w.OutputDim));
        float[] loaded = LoadedDelta(w, adapter.Alpha / adapter.Rank);
        float[] expected = Converted(site, Delta(factors[(layer, hf)]), inDim, outDim);
        Assert.True(MaxDiff(loaded, expected) < Tol, $"{site}: loaded delta differs from the converted HF delta by {MaxDiff(loaded, expected):E2}");
    }

    /// <summary>Substitution control: on this fixture every wrong conversion differs from the right one by far more than <see cref="Tol"/>, so the test above can fail.</summary>
    [Theory]
    [MemberData(nameof(SiteCases))]
    public void WrongConversions_AreDistinguishable(int index)
    {
        var (layer, hf, site, inDim, outDim) = Sites[index];
        if (site is not ("in_proj_qkv" or "in_proj_z" or "in_proj_a" or "in_proj_b" or "out_proj")) return;
        float[] dW = Delta(AllFactors()[(layer, hf)]);
        float[] right = Converted(site, dW, inDim, outDim);
        float floor = 100 * Tol;
        Assert.True(MaxDiff(right, dW) > floor, $"{site}: no-permutation mutant is indistinguishable");
        Assert.True(MaxDiff(right, Converted(site, dW, inDim, outDim, inverse: true)) > floor, $"{site}: inverse-direction mutant is indistinguishable");
        Assert.True(MaxDiff(right, Converted(site, dW, inDim, outDim, nk: R, r: NK)) > floor, $"{site}: nk/r swapped mutant is indistinguishable");
        if (site == "in_proj_qkv")
        {
            Assert.True(MaxDiff(right, Converted(site, dW, inDim, outDim, qkvFirst: 0)) > floor, "qkv permuted from row 0 is indistinguishable");
            Assert.True(MaxDiff(right, Converted(site, dW, inDim, outDim, qkvFirst: DState * NK)) > floor, "qkv wrong split offset is indistinguishable");
        }
    }

    /// <summary>The sites the converter does not touch load verbatim (shared expert, router, shared gate): delta equals the HF delta.</summary>
    [Fact]
    public void SharedExpertRouterAndSharedGate_LoadVerbatim_AndFitTheModel()
    {
        var cfg = Config();
        var factors = AllFactors();
        using var adapter = PeftAdapterLoader.LoadFromDirectory("t", Write(factors), cfg);
        Assert.True(adapter.IsCompatible(cfg));
        int seen = 0;
        foreach (var (layer, hf, site, _, _) in Sites.Where(s => s.Site.StartsWith("mlp.", StringComparison.Ordinal)))
        {
            var w = adapter.GetLayerWeights(layer, site)!.Value;
            Assert.True(MaxDiff(LoadedDelta(w, Alpha / Rank), Delta(factors[(layer, hf)])) < Tol, $"{site} on layer {layer}");
            seen++;
        }
        Assert.Equal(6, seen);
        Assert.Equal(Sites.Length, adapter.EnumerateWeights()!.Count());
    }

    /// <summary>F16 source tensors are stored verbatim (<c>preserveSourceDType</c>), so the 2-byte branch of the value-head permutation runs: the loaded F16 factors' delta equals the converted delta of the F16-rounded HF factors.</summary>
    [Theory]
    [MemberData(nameof(SiteCases))]
    public void F16Factors_AreKeptAndPermutedOnTheTwoByteBranch(int index)
    {
        var (layer, hf, site, inDim, outDim) = Sites[index];
        var h32 = Random(2000 + index, inDim, outDim);
        var h = new Hf(h32.A.Select(v => (float)(Half)v).ToArray(), h32.B.Select(v => (float)(Half)v).ToArray(), inDim, outDim);   // exactly F16-representable
        string dir = Path.Combine(_scratch, $"f16-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"),
            JsonSerializer.Serialize(new { r = Rank, lora_alpha = Alpha, target_modules = new[] { "q_proj" }, task_type = "CAUSAL_LM", use_rslora = false, use_dora = false }));
        byte[] Bytes(float[] v) { var raw = new byte[v.Length * 2]; for (int i = 0; i < v.Length; i++) BitConverter.TryWriteBytes(raw.AsSpan(i * 2), (Half)v[i]); return raw; }
        string stem = $"base_model.model.model.language_model.layers.{layer}.{hf}";
        new SafetensorsFixtureBuilder()
            .AddRaw($"{stem}.lora_A.weight", "F16", [Rank, inDim], Bytes(h.A))
            .AddRaw($"{stem}.lora_B.weight", "F16", [outDim, Rank], Bytes(h.B))
            .WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        using var adapter = PeftAdapterLoader.LoadFromDirectory("t", dir, Config(), preserveSourceDType: true);
        var w = adapter.GetLayerWeights(layer, site)!.Value;
        Assert.Equal(LoraWeightDType.F16, w.WeightDType);
        var a = new ReadOnlySpan<Half>((void*)w.AHandle, outDim * Rank);
        var bh = new ReadOnlySpan<Half>((void*)w.BHandle, Rank * inDim);
        var loaded = new float[outDim * inDim];
        for (int o = 0; o < outDim; o++)
            for (int i = 0; i < inDim; i++)
            {
                double acc = 0;
                for (int r = 0; r < Rank; r++) acc += (double)(float)a[o * Rank + r] * (float)bh[r * inDim + i];
                loaded[o * inDim + i] = (float)(Alpha / Rank * acc);
            }
        float[] expected = Converted(site, Delta(h), inDim, outDim);
        Assert.True(MaxDiff(loaded, expected) < Tol, $"{site}: F16 loaded delta differs from the converted HF delta by {MaxDiff(loaded, expected):E2}");
    }

    /// <summary>A model whose GDN weights stay in the HF value-head order (safetensors / Mach1, #2196) with NKHead != NVHead refuses GDN sites by name; other sites still load.</summary>
    [Fact]
    public void HfGroupedBase_WithUnequalHeadCounts_RefusesGdnSites_ButNotOthers()
    {
        var cfg = Config() with { GdnValueHeadsHfGrouped = true };
        var gdn = new Dictionary<(int, string), Hf> { [(0, "linear_attn.in_proj_z")] = Random(1, Hidden, VDim) };
        var e = Assert.Throws<NotSupportedException>(() => PeftAdapterLoader.LoadFromDirectory("t", Write(gdn), cfg));
        Assert.Contains("#2196", e.Message, StringComparison.Ordinal);
        var other = new Dictionary<(int, string), Hf> { [(0, "mlp.gate")] = Random(2, Hidden, Experts) };
        using var a = PeftAdapterLoader.LoadFromDirectory("t", Write(other), cfg);
        Assert.Single(a.EnumerateWeights()!);
    }

    /// <summary>A DoRA adapter with a Gated-DeltaNet site is refused by name (its per-output-row magnitude vector would need the value-head permutation); DoRA on a non-GDN site still loads.</summary>
    [Fact]
    public void DoraWithGdnSite_IsRefusedByName_DoraOnOtherSitesLoads()
    {
        string Make(string hf, int inDim, int outDim)
        {
            string dir = Path.Combine(_scratch, $"dora-{Guid.NewGuid():N}");
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, "adapter_config.json"),
                JsonSerializer.Serialize(new { r = Rank, lora_alpha = Alpha, target_modules = new[] { "q_proj" }, task_type = "CAUSAL_LM", use_rslora = false, use_dora = true }));
            var h = Random(5, inDim, outDim);
            string stem = $"base_model.model.model.language_model.layers.0.{hf}";
            new SafetensorsFixtureBuilder()
                .AddFloat32($"{stem}.lora_A.weight", [Rank, inDim], h.A)
                .AddFloat32($"{stem}.lora_B.weight", [outDim, Rank], h.B)
                .AddFloat32($"{stem}.lora_magnitude_vector", [outDim], Enumerable.Range(0, outDim).Select(i => 1f + i).ToArray())
                .WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
            return dir;
        }
        var e = Assert.Throws<NotSupportedException>(() => PeftAdapterLoader.LoadFromDirectory("t", Make("linear_attn.in_proj_z", Hidden, VDim), Config()));
        Assert.Contains("DoRA", e.Message, StringComparison.Ordinal);
        Assert.Contains("in_proj_z", e.Message, StringComparison.Ordinal);
        using var ok = PeftAdapterLoader.LoadFromDirectory("t", Make("mlp.shared_expert.up_proj", Hidden, SharedInter), Config());
        Assert.Single(ok.EnumerateWeights()!);
    }

    /// <summary>The prefix without <c>language_model.</c>, the <c>.default</c> adapter suffix and F16 tensors all load.</summary>
    [Fact]
    public void PrefixVariants_Load()
    {
        var factors = AllFactors();
        foreach (var (prefix, suffix) in new[] { ("base_model.model.model.", ""), ("base_model.model.model.language_model.", ".default"), ("model.language_model.", "") })
        {
            using var a = PeftAdapterLoader.LoadFromDirectory("t", Write(factors, prefix, suffix), Config());
            Assert.Equal(Sites.Length, a.EnumerateWeights()!.Count());
        }
    }

    /// <summary>A GDN adapter without the base config is refused (never loaded unpermuted); one on an attention layer or with a wrong shape is refused too.</summary>
    [Fact]
    public void GdnWithoutConfig_WrongLayerKind_OrWrongShape_AreRefused()
    {
        var factors = new Dictionary<(int, string), Hf> { [(0, "linear_attn.in_proj_z")] = Random(1, Hidden, VDim) };
        string dir = Write(factors);
        var e = Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("t", dir, baseConfig: null));
        Assert.Contains("ModelConfig", e.Message);

        var onAttention = new Dictionary<(int, string), Hf> { [(1, "linear_attn.in_proj_z")] = Random(1, Hidden, VDim) };
        Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("t", Write(onAttention), Config()));

        var wrongShape = new Dictionary<(int, string), Hf> { [(0, "linear_attn.in_proj_z")] = Random(1, Hidden, VDim + 4) };
        Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("t", Write(wrongShape), Config()));
    }

    /// <summary>A router / shared-gate / shared-expert adapter needs no config to load (no permutation).</summary>
    [Fact]
    public void NonGdnSites_LoadWithoutConfig()
    {
        var factors = new Dictionary<(int, string), Hf> { [(0, "mlp.gate")] = Random(2, Hidden, Experts), [(0, "mlp.shared_expert_gate")] = Random(3, Hidden, 1) };
        using var a = PeftAdapterLoader.LoadFromDirectory("t", Write(factors), baseConfig: null);
        Assert.Equal(2, a.EnumerateWeights()!.Count());
    }

    /// <summary><c>mlp.gate</c> must not swallow <c>mlp.gate_proj</c>, and the fused Qwen3-Next projections are refused with a reason.</summary>
    [Fact]
    public void NameAnchoring_AndFusedQwen3NextRefusal()
    {
        var plain = new Dictionary<(int, string), Hf> { [(0, "mlp.gate_proj")] = Random(4, Hidden, 8) };
        using (var a = PeftAdapterLoader.LoadFromDirectory("t", Write(plain), baseConfig: null))
            Assert.Equal("gate_proj", a.EnumerateWeights()!.Single().Proj);

        var fused = new Dictionary<(int, string), Hf> { [(0, "linear_attn.in_proj_qkvz")] = Random(5, Hidden, 8) };
        var e = Assert.Throws<NotSupportedException>(() => PeftAdapterLoader.LoadFromDirectory("t", Write(fused), Config()));
        Assert.Contains("Qwen3-Next", e.Message);
    }
}
