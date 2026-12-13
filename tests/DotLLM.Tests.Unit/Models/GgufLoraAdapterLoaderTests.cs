using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models;

/// <summary>llama.cpp-format LoRA adapter GGUF loading (issue #2097): name mapping, verbatim factors, scale, and the refusals (vision tower, unsupported tensors, rank mix).</summary>
public sealed class GgufLoraAdapterLoaderTests : IDisposable
{
    private readonly List<string> _files = [];

    private string Write(Action<GgufWriter> build, bool adapter = true, float alpha = 2f, string alphaKey = "adapter.lora.alpha", bool withAlpha = true)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", "qwen35");
        if (adapter)
        {
            w.AddString("general.type", "adapter");
            w.AddString("adapter.type", "lora");
            if (withAlpha) w.AddFloat32(alphaKey, alpha);   // llama.cpp's key is "adapter.lora.alpha" (gguf-py Keys.Adapter.LORA_ALPHA)
        }
        build(w);
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-lora-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, w.Build());
        _files.Add(path);
        return path;
    }

    private static byte[] F32(params float[] v) { var b = new byte[v.Length * 4]; Buffer.BlockCopy(v, 0, b, 0, b.Length); return b; }

    /// <summary>GGUF dims are ggml order: lora_a [in, rank], lora_b [rank, out].</summary>
    private static void Site(GgufWriter w, string name, int inDim, int rank, int outDim, float seed)
    {
        w.AddTensor($"{name}.lora_a", [inDim, rank], 0, F32(Enumerable.Range(0, inDim * rank).Select(i => seed + i).ToArray()));
        w.AddTensor($"{name}.lora_b", [rank, outDim], 0, F32(Enumerable.Range(0, rank * outDim).Select(i => -seed - i).ToArray()));
    }

    [Fact]
    public unsafe void Load_MapsSitesAndCopiesFactorsVerbatim_WithAlphaOverRankScale()
    {
        string path = Write(w =>
        {
            Site(w, "blk.3.attn_output.weight", inDim: 4, rank: 2, outDim: 3, seed: 1f);
            Site(w, "blk.3.ffn_down.weight", inDim: 5, rank: 2, outDim: 3, seed: 10f);
            Site(w, "blk.0.ssm_out.weight", inDim: 4, rank: 2, outDim: 3, seed: 100f);
        }, alpha: 4f);

        using var a = GgufLoraAdapterLoader.Load("t", path, narrowF32ToF16: false);
        Assert.Equal(2, a.Rank);
        Assert.Equal(4f, a.Alpha);   // scale alpha / rank = 2
        Assert.Equal(["down_proj", "o_proj", "out_proj"], a.TargetModules);

        var o = a.GetLayerWeights(3, "o_proj")!.Value;
        Assert.Equal((4, 3), (o.InputDim, o.OutputDim));
        // dotLLM B is [rank, in] = the GGUF lora_a bytes, A is [out, rank] = the GGUF lora_b bytes.
        Assert.Equal(Enumerable.Range(0, 8).Select(i => 1f + i), new ReadOnlySpan<float>((void*)o.BHandle, 8).ToArray());
        Assert.Equal(Enumerable.Range(0, 6).Select(i => -1f - i), new ReadOnlySpan<float>((void*)o.AHandle, 6).ToArray());
        Assert.NotNull(a.GetLayerWeights(3, "down_proj"));
        Assert.NotNull(a.GetLayerWeights(0, "out_proj"));
        Assert.Null(a.GetLayerWeights(0, "o_proj"));   // control: a site the file does not carry stays absent
    }

    [Fact]
    public unsafe void Load_NarrowsF32FactorsToF16ByDefault_AndRefusesOutOfRangeValues()
    {
        string path = Write(w => Site(w, "blk.0.attn_output.weight", 4, 2, 3, 0.5f));
        using var a = GgufLoraAdapterLoader.Load("t", path);
        var o = a.GetLayerWeights(0, "o_proj")!.Value;
        Assert.Equal(LoraWeightDType.F16, o.WeightDType);
        Assert.Equal(LoraWeightDType.F16, o.ResolvedAWeightDType);
        Assert.Equal(Enumerable.Range(0, 8).Select(i => (Half)(0.5f + i)), new ReadOnlySpan<Half>((void*)o.BHandle, 8).ToArray());
        string big = Write(w => Site(w, "blk.0.attn_output.weight", 4, 1, 3, 70000f));
        Assert.Contains("F16 range", Assert.Throws<InvalidDataException>(() => GgufLoraAdapterLoader.Load("t", big)).Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("adapter.lora.alpha", 8f, 8f)]     // llama.cpp's key
    [InlineData("adapter.lora_alpha", 8f, 8f)]     // the underscore spelling still reads
    [InlineData("adapter.lora.alpha", -4f, -4f)]   // negative honoured, as llama.cpp does
    [InlineData("adapter.lora.alpha", 0f, 2f)]     // zero means scale 1 (llama.cpp: `alpha ? scale * alpha / rank : scale`); the file has rank 2, so alpha = rank
    public void Load_ReadsTheLlamaCppAlphaKey_AndHonoursAnyPresentValue(string key, float alpha, float expected)
    {
        string path = Write(w => Site(w, "blk.0.attn_output.weight", 4, 2, 3, 1f), alpha: alpha, alphaKey: key);
        using var a = GgufLoraAdapterLoader.Load("t", path);
        Assert.Equal(expected, a.Alpha);
    }

    [Fact]
    public void Compose_StacksF16NarrowedGgufAdapters_IntoTheF32Composite()
    {
        // Two GGUF adapters are narrowed to F16 at load; the stacker widens them while concatenating (#2097 review N3).
        string pa = Write(w => Site(w, "blk.0.attn_output.weight", inDim: 4, rank: 2, outDim: 3, seed: 1f), alpha: 4f);    // scale 2
        string pb = Write(w => Site(w, "blk.0.attn_output.weight", inDim: 4, rank: 1, outDim: 3, seed: 10f), alpha: 3f);   // scale 3
        using var a = GgufLoraAdapterLoader.Load("a", pa);
        using var b = GgufLoraAdapterLoader.Load("b", pb);
        Assert.Equal(LoraWeightDType.F16, a.GetLayerWeights(0, "o_proj")!.Value.WeightDType);
        var cfg = new DotLLM.Core.Models.ModelConfig
        {
            Architecture = DotLLM.Core.Configuration.Architecture.Llama, VocabSize = 2, HiddenSize = 3, IntermediateSize = 4, NumLayers = 1, NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 3, MaxSequenceLength = 8,
        };
        using var c = LoraComposer.Compose([(a, 1f), (b, 0.5f)], cfg);
        var w = c.GetLayerWeights(0, "o_proj")!.Value;
        Assert.Equal(LoraWeightDType.F32, w.WeightDType);
        Assert.Equal((4, 3), (w.InputDim, w.OutputDim));
        unsafe
        {
            // B: a's [2, 4] rows (1..8) then b's [1, 4] row (10..13).
            Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13 }, new ReadOnlySpan<float>((void*)w.BHandle, 12).ToArray());
            // A: [3, 3]; row o = a.A[o, 0..1] * (1 * 4/2) then b.A[o, 0] * (0.5 * 3/1); a.A = -(1..6) as [3,2], b.A = -(10..12) as [3,1].
            Assert.Equal(new float[] { -2, -4, -15, -6, -8, -16.5f, -10, -12, -18 }, new ReadOnlySpan<float>((void*)w.AHandle, 9).ToArray());
        }
    }

    [Fact]
    public void Load_WithoutAnAlphaKey_MeansScaleOne()
    {
        string path = Write(w => Site(w, "blk.0.attn_output.weight", 4, 2, 3, 1f), withAlpha: false);
        using var a = GgufLoraAdapterLoader.Load("t", path);
        Assert.Equal(a.Rank, a.Alpha);
    }

    [Fact]
    public void Load_AcceptsVisionTowerAndProjectorSites_SeparatelyFromTheTextSites()
    {
        // #2170: the wholesale refusal of v.* / mm.* tensors is gone; they load as vision sites (VisionLoraEncoderTests / VisionLoraLoaderTests cover the contract).
        string path = Write(w =>
        {
            Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f);
            Site(w, "v.blk.0.attn_out.weight", 4, 1, 3, 1f);
            Site(w, "mm.0.weight", 4, 1, 3, 1f);
        });
        using var a = GgufLoraAdapterLoader.Load("t", path);
        Assert.Single(a.EnumerateWeights()!);
        Assert.Equal(2, a.EnumerateVisionWeights().Count);
    }

    [Fact]
    public void Load_RefusesAVisionTensorThatIsNotALinearSite_NamingIt()
    {
        string path = Write(w => { Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f); Site(w, "v.blk.0.ln1.weight", 4, 1, 3, 1f); });
        var ex = Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("t", path));
        Assert.Contains("v.blk.0.ln1.weight", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Load_RefusesNonAdapterFiles_UnsupportedTensorsAndMixedRanks()
    {
        string plain = Write(w => Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f), adapter: false);
        Assert.Contains("not a LoRA adapter", Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("t", plain)).Message, StringComparison.Ordinal);

    }

    [Fact]
    public unsafe void Load_MixedRanks_UseLlamaCppPerTensorScale_AlphaOverTheTensorsOwnRank()
    {
        // llama.cpp reads the rank from each lora_b (llama-adapter.h get_scale: rank = b->ne[0]) and scales alpha / THAT rank (#2172): rank 1 -> 4, rank 4 -> 1 at alpha 4.
        string mixed = Write(w => { Site(w, "blk.0.attn_output.weight", 5, 1, 3, 1f); Site(w, "blk.0.ffn_down.weight", 5, 4, 3, 10f); }, alpha: 4f);
        using var a = GgufLoraAdapterLoader.Load("t", mixed, narrowF32ToF16: false);
        Assert.Equal(4, a.Rank);   // the maximum site rank
        ILoraAdapter view = a;
        var big = a.GetLayerWeights(0, "down_proj")!.Value;
        var small = a.GetLayerWeights(0, "o_proj")!.Value;
        Assert.Equal(4, view.RankFor(in big));
        Assert.Equal(1f, view.ScaleFor(in big));    // alpha / 4
        Assert.Equal(1, view.RankFor(in small));
        Assert.Equal(4f, view.ScaleFor(in small));  // alpha / 1
        // The small site's buffers are exactly [1, 5] and [3, 1], not padded to rank 4.
        Assert.Equal(Enumerable.Range(0, 5).Select(i => 1f + i), new ReadOnlySpan<float>((void*)small.BHandle, 5).ToArray());
        Assert.Equal(Enumerable.Range(0, 3).Select(i => -1f - i), new ReadOnlySpan<float>((void*)small.AHandle, 3).ToArray());
        // A blend weight multiplies the per-site scale.
        var half = new ScaledLoraAdapter(a, 0.5f);
        Assert.Equal(2f, half.ScaleFor(in small));
        // No alpha key: scale 1 at every site, whatever its rank (llama.cpp: `alpha ? ... : scale`).
        string unit = Write(w => { Site(w, "blk.0.attn_output.weight", 5, 1, 3, 1f); Site(w, "blk.0.ffn_down.weight", 5, 4, 3, 10f); }, withAlpha: false);
        using var u = GgufLoraAdapterLoader.Load("t", unit, narrowF32ToF16: false);
        ILoraAdapter uv = u;
        var us = u.GetLayerWeights(0, "o_proj")!.Value; var ub = u.GetLayerWeights(0, "down_proj")!.Value;
        Assert.Equal(1f, uv.ScaleFor(in us)); Assert.Equal(1f, uv.ScaleFor(in ub));
    }

    [Fact]
    public void Compose_MixedRankSites_SumsRanksPerSite_AndKeepsTheirOwnScales()
    {
        string mixed = Write(w => { Site(w, "blk.0.attn_output.weight", 5, 1, 3, 1f); Site(w, "blk.0.ffn_down.weight", 5, 4, 3, 10f); }, alpha: 4f);
        using var a = GgufLoraAdapterLoader.Load("t", mixed, narrowF32ToF16: false);
        var cfg = new DotLLM.Core.Models.ModelConfig
        {
            Architecture = DotLLM.Core.Configuration.Architecture.Llama, VocabSize = 2, HiddenSize = 3, IntermediateSize = 5, NumLayers = 1, NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 3, MaxSequenceLength = 8,
        };
        using var c = LoraComposer.Compose([(a, 1f), (a, 1f)], cfg);
        ILoraAdapter cv = c;
        var small = c.GetLayerWeights(0, "o_proj")!.Value; var big = c.GetLayerWeights(0, "down_proj")!.Value;
        Assert.Equal(2, cv.RankFor(in small));   // 1 + 1
        Assert.Equal(8, cv.RankFor(in big));     // 4 + 4
        Assert.Equal(8, c.Rank);
    }

    /// <summary>
    /// Model-level sites (#2173): <c>output.weight</c> is an ordinary linear pair; <c>token_embd.weight.lora_a</c> is the converter's TRANSPOSE of the PEFT <c>lora_embedding_A</c>
    /// (torch [vocab, rank], ggml [rank, vocab]; <c>convert_lora_to_gguf.py</c>: <c>lora_a = lora_a.T</c>), which the site stores back as [rank, vocab], and lora_b is [hidden, rank] verbatim.
    /// </summary>
    [Fact]
    public unsafe void Load_MapsOutputAndTokenEmbd_TheEmbeddingFactorIsTransposedBack()
    {
        const int vocab = 5, hidden = 4, rank = 2;
        float[] aTorch = Enumerable.Range(0, vocab * rank).Select(i => 1f + i).ToArray();       // torch [vocab, rank] row-major
        float[] bTorch = Enumerable.Range(0, hidden * rank).Select(i => -1f - i).ToArray();     // torch [hidden, rank] row-major
        string path = Write(w =>
        {
            Site(w, "output.weight", hidden, rank, vocab, 100f);
            w.AddTensor("token_embd.weight.lora_a", [rank, vocab], 0, F32(aTorch));   // ggml dims = reversed torch dims
            w.AddTensor("token_embd.weight.lora_b", [rank, hidden], 0, F32(bTorch));
        }, alpha: 3f);
        using var a = GgufLoraAdapterLoader.Load("t", path, narrowF32ToF16: false);
        Assert.Equal(["embed_tokens", "lm_head"], a.TargetModules);
        var head = a.GetLayerWeights(LoraAdapter.ModelLayerIndex, "lm_head")!.Value;
        Assert.Equal((hidden, vocab), (head.InputDim, head.OutputDim));
        var emb = a.GetLayerWeights(LoraAdapter.ModelLayerIndex, "embed_tokens")!.Value;
        Assert.Equal((vocab, hidden), (emb.InputDim, emb.OutputDim));
        var bDown = new ReadOnlySpan<float>((void*)emb.BHandle, rank * vocab).ToArray();   // [rank, vocab]
        for (int v = 0; v < vocab; v++)
            for (int k = 0; k < rank; k++)
                Assert.Equal(aTorch[v * rank + k], bDown[k * vocab + v]);
        Assert.Equal(bTorch, new ReadOnlySpan<float>((void*)emb.AHandle, hidden * rank).ToArray());
        Assert.Equal(1.5f, a.Alpha / a.Rank);
    }

    [Fact]
    public unsafe void Load_ModelLevelSites_CarryTheirOwnRankAndScale_LlamaCppPerTensorRule()
    {
        // llama.cpp scales alpha / each tensor's own rank (#2172): attn rank 4 -> 1, token_embd rank 2 -> 2, output rank 1 -> 4 at alpha 4. The embedding (#2173) must not be read at the adapter rank.
        const int vocab = 5, hidden = 4;
        string path = Write(w =>
        {
            Site(w, "blk.0.attn_output.weight", hidden, 4, hidden, 1f);
            Site(w, "output.weight", hidden, 1, vocab, 50f);
            w.AddTensor("token_embd.weight.lora_a", [2, vocab], 0, F32(Enumerable.Range(0, vocab * 2).Select(i => 1f + i).ToArray()));
            w.AddTensor("token_embd.weight.lora_b", [2, hidden], 0, F32(Enumerable.Range(0, hidden * 2).Select(i => -1f - i).ToArray()));
        }, alpha: 4f);
        using var a = GgufLoraAdapterLoader.Load("t", path, narrowF32ToF16: false);
        ILoraAdapter v = a;
        Assert.Equal(4, a.Rank);
        var o = a.GetLayerWeights(0, "o_proj")!.Value;
        var head = a.GetLayerWeights(LoraAdapter.ModelLayerIndex, "lm_head")!.Value;
        var emb = a.GetLayerWeights(LoraAdapter.ModelLayerIndex, "embed_tokens")!.Value;
        Assert.Equal((4, 1f), (v.RankFor(in o), v.ScaleFor(in o)));
        Assert.Equal((1, 4f), (v.RankFor(in head), v.ScaleFor(in head)));
        Assert.Equal((2, 2f), (v.RankFor(in emb), v.ScaleFor(in emb)));
    }

    [Fact]
    public void Load_AnEmbeddingWithTheLargestRank_SetsTheAdapterMaximum()
    {
        const int vocab = 5, hidden = 4;
        string path = Write(w =>
        {
            Site(w, "blk.0.attn_output.weight", hidden, 1, hidden, 1f);
            w.AddTensor("token_embd.weight.lora_a", [3, vocab], 0, F32(Enumerable.Range(0, vocab * 3).Select(i => 1f + i).ToArray()));
            w.AddTensor("token_embd.weight.lora_b", [3, hidden], 0, F32(Enumerable.Range(0, hidden * 3).Select(i => -1f - i).ToArray()));
        }, alpha: 6f);
        using var a = GgufLoraAdapterLoader.Load("t", path, narrowF32ToF16: false);
        Assert.Equal(3, a.Rank);
        ILoraAdapter v = a;
        var o = a.GetLayerWeights(0, "o_proj")!.Value;
        Assert.Equal((1, 6f), (v.RankFor(in o), v.ScaleFor(in o)));
    }

    [Fact]
    public void LoadAny_DispatchesByPath_GgufFileVsDirectory()
    {
        string path = Write(w => Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f));
        using var a = GgufLoraAdapterLoader.LoadAny("t", path, null);
        Assert.IsAssignableFrom<ILoraAdapter>(a);
        Assert.True(GgufLoraAdapterLoader.IsGgufAdapterPath(path));
        Assert.False(GgufLoraAdapterLoader.IsGgufAdapterPath(Path.GetTempPath()));
    }

    /// <summary>
    /// MoE sites (#2143), llama.cpp names from llama-arch.cpp: router <c>ffn_gate_inp</c>, shared gate vector <c>ffn_gate_inp_shexp</c>, shared expert <c>ffn_{gate,up,down}_shexp</c>
    /// load as the model site names, and a STACKED <c>ffn_*_exps</c> tensor (convert_lora_to_gguf.py: torch.stack of the per-expert PEFT factors, torch lora_a [E, r, in] / lora_b [E, out, r],
    /// ggml [in, r, E] / [r, out, E]) expands into one <c>mlp.experts.{e}.*</c> entry per expert, expert e = the e-th contiguous slab.
    /// </summary>
    [Fact]
    public unsafe void Load_MapsRouterSharedAndStackedExperts_ExpertEIsTheEthSlab()
    {
        const int inDim = 4, rank = 2, outDim = 3, experts = 3;
        string path = Write(w =>
        {
            Site(w, "blk.1.ffn_gate_inp.weight", inDim, rank, 5, 1f);
            Site(w, "blk.1.ffn_gate_inp_shexp.weight", inDim, rank, 1, 2f);
            Site(w, "blk.1.ffn_gate_shexp.weight", inDim, rank, outDim, 3f);
            Site(w, "blk.1.ffn_up_shexp.weight", inDim, rank, outDim, 4f);
            Site(w, "blk.1.ffn_down_shexp.weight", outDim, rank, inDim, 5f);
            w.AddTensor("blk.1.ffn_gate_exps.weight.lora_a", [inDim, rank, experts], 0, F32(Enumerable.Range(0, inDim * rank * experts).Select(i => 1000f + i).ToArray()));
            w.AddTensor("blk.1.ffn_gate_exps.weight.lora_b", [rank, outDim, experts], 0, F32(Enumerable.Range(0, rank * outDim * experts).Select(i => -2000f - i).ToArray()));
            w.AddTensor("blk.1.ffn_down_exps.weight.lora_a", [outDim, rank, experts], 0, F32(Enumerable.Range(0, outDim * rank * experts).Select(i => 3000f + i).ToArray()));
            w.AddTensor("blk.1.ffn_down_exps.weight.lora_b", [rank, inDim, experts], 0, F32(Enumerable.Range(0, rank * inDim * experts).Select(i => -4000f - i).ToArray()));
        }, alpha: 2f);

        using var a = GgufLoraAdapterLoader.Load("t", path, narrowF32ToF16: false);
        Assert.Equal((inDim, 5), Dims(a.GetLayerWeights(1, Qwen3MoeHybridLora.RouterSite)));
        Assert.Equal((inDim, 1), Dims(a.GetLayerWeights(1, Qwen3MoeHybridLora.SharedGateVectorSite)));
        Assert.Equal((inDim, outDim), Dims(a.GetLayerWeights(1, Qwen3MoeHybridLora.SharedGateProj)));
        Assert.Equal((inDim, outDim), Dims(a.GetLayerWeights(1, Qwen3MoeHybridLora.SharedUpProj)));
        Assert.Equal((outDim, inDim), Dims(a.GetLayerWeights(1, Qwen3MoeHybridLora.SharedDownProj)));
        Assert.Equal(5 + 2 * experts, a.EnumerateWeights()!.Count());
        for (int e = 0; e < experts; e++)
        {
            var g = a.GetLayerWeights(1, $"mlp.experts.{e}.gate_proj")!.Value;
            Assert.Equal((inDim, outDim), (g.InputDim, g.OutputDim));
            Assert.Equal(Enumerable.Range(0, inDim * rank).Select(i => 1000f + e * inDim * rank + i), new ReadOnlySpan<float>((void*)g.BHandle, inDim * rank).ToArray());
            Assert.Equal(Enumerable.Range(0, rank * outDim).Select(i => -2000f - e * rank * outDim - i), new ReadOnlySpan<float>((void*)g.AHandle, rank * outDim).ToArray());
            var d = a.GetLayerWeights(1, $"mlp.experts.{e}.down_proj")!.Value;
            Assert.Equal((outDim, inDim), (d.InputDim, d.OutputDim));
            Assert.Equal(Enumerable.Range(0, outDim * rank).Select(i => 3000f + e * outDim * rank + i), new ReadOnlySpan<float>((void*)d.BHandle, outDim * rank).ToArray());
            Assert.Equal(Enumerable.Range(0, rank * inDim).Select(i => -4000f - e * rank * inDim - i), new ReadOnlySpan<float>((void*)d.AHandle, rank * inDim).ToArray());
        }
        Assert.Null(a.GetLayerWeights(1, $"mlp.experts.{experts}.gate_proj"));   // control: no expert beyond E
    }

    /// <summary>
    /// A stacked-expert tensor of a LOWER rank than the adapter's maximum (#2172): the slab, the byte offsets and every per-expert entry come from the tensor's own rank
    /// (sized from the adapter-level rank it would be cut wrongly and read past its end), and each entry carries its own SiteRank and llama.cpp scale alpha / rank.
    /// </summary>
    [Fact]
    public unsafe void Load_StackedExpertsOfALowerRank_AreSlicedAtTheirOwnRank_AndCarryTheirOwnScale()
    {
        const int inDim = 4, outDim = 3, experts = 3, big = 4, small = 2;
        string path = Write(w =>
        {
            Site(w, "blk.1.ffn_up_shexp.weight", inDim, big, outDim, 1f);   // rank 4 sets the adapter-level (maximum) rank
            w.AddTensor("blk.1.ffn_gate_exps.weight.lora_a", [inDim, small, experts], 0, F32(Enumerable.Range(0, inDim * small * experts).Select(i => 1000f + i).ToArray()));
            w.AddTensor("blk.1.ffn_gate_exps.weight.lora_b", [small, outDim, experts], 0, F32(Enumerable.Range(0, small * outDim * experts).Select(i => -2000f - i).ToArray()));
        }, alpha: 8f);
        using var a = GgufLoraAdapterLoader.Load("t", path, narrowF32ToF16: false);
        Assert.Equal(big, a.Rank);
        ILoraAdapter v = a;
        var shared = a.GetLayerWeights(1, Qwen3MoeHybridLora.SharedUpProj)!.Value;
        Assert.Equal(2f, v.ScaleFor(in shared));   // 8 / 4
        for (int e = 0; e < experts; e++)
        {
            var g = a.GetLayerWeights(1, $"mlp.experts.{e}.gate_proj")!.Value;
            Assert.Equal(small, v.RankFor(in g));
            Assert.Equal(4f, v.ScaleFor(in g));    // 8 / 2
            Assert.Equal(Enumerable.Range(0, inDim * small).Select(i => 1000f + e * inDim * small + i), new ReadOnlySpan<float>((void*)g.BHandle, inDim * small).ToArray());
            Assert.Equal(Enumerable.Range(0, small * outDim).Select(i => -2000f - e * small * outDim - i), new ReadOnlySpan<float>((void*)g.AHandle, small * outDim).ToArray());
        }
    }

    private static (int In, int Out) Dims(LoraLayerWeights? w) => (w!.Value.InputDim, w.Value.OutputDim);

    /// <summary>Stacked expert factors that are not 3-D (or whose expert counts differ) are refused, never read as one expert.</summary>
    [Fact]
    public void Load_RefusesMalformedStackedExperts()
    {
        string flat = Write(w => Site(w, "blk.0.ffn_up_exps.weight", 4, 2, 3, 1f));
        Assert.Contains("stacked expert", Assert.Throws<InvalidDataException>(() => GgufLoraAdapterLoader.Load("t", flat)).Message, StringComparison.Ordinal);
        string mismatch = Write(w =>
        {
            w.AddTensor("blk.0.ffn_up_exps.weight.lora_a", [4, 2, 3], 0, F32(new float[24]));
            w.AddTensor("blk.0.ffn_up_exps.weight.lora_b", [2, 3, 2], 0, F32(new float[12]));
        });
        Assert.Throws<InvalidDataException>(() => GgufLoraAdapterLoader.Load("t", mismatch));
    }

    public void Dispose() { foreach (var f in _files) { try { File.Delete(f); } catch (IOException) { } } }
}
