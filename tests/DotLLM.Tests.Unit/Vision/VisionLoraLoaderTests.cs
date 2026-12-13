using System.Text.Json;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>Vision-tower / projector LoRA loading (issue #2170): GGUF names by analogy with the mmproj tensors, PEFT Qwen3-VL names, per-site named refusals, admission.</summary>
public sealed class VisionLoraLoaderTests : IDisposable
{
    private readonly List<string> _paths = [];

    public void Dispose()
    {
        foreach (var p in _paths) { if (File.Exists(p)) File.Delete(p); else if (Directory.Exists(p)) Directory.Delete(p, true); }
    }

    private static byte[] F32(float[] v) { var b = new byte[v.Length * 4]; Buffer.BlockCopy(v, 0, b, 0, b.Length); return b; }

    private static void Site(GgufWriter w, string name, int inDim, int rank, int outDim, float seed)
    {
        w.AddTensor($"{name}.lora_a", [inDim, rank], 0, F32(Enumerable.Range(0, inDim * rank).Select(i => seed + i).ToArray()));
        w.AddTensor($"{name}.lora_b", [rank, outDim], 0, F32(Enumerable.Range(0, rank * outDim).Select(i => -seed - i).ToArray()));
    }

    private string WriteGguf(Action<GgufWriter> build, float alpha = 4f)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", "qwen35");
        w.AddString("general.type", "adapter");
        w.AddString("adapter.type", "lora");
        w.AddFloat32("adapter.lora.alpha", alpha);
        build(w);
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-vlora-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, w.Build());
        _paths.Add(path);
        return path;
    }

    [Fact]
    public unsafe void Gguf_MapsEveryVisionSiteByMmprojName_NextToTextSites_AndKeepsFactorsVerbatim()
    {
        string path = WriteGguf(w =>
        {
            Site(w, "blk.3.attn_output.weight", 4, 2, 3, 1f);                   // a text site rides along
            Site(w, "v.blk.5.attn_qkv.weight", 6, 2, 9, 10f);
            Site(w, "v.blk.5.attn_out.weight", 6, 2, 6, 20f);
            Site(w, "v.blk.0.ffn_up.weight", 6, 2, 5, 30f);
            Site(w, "v.blk.0.ffn_down.weight", 5, 2, 6, 40f);
            Site(w, "v.blk.2.attn_q.weight", 6, 2, 6, 50f);
            Site(w, "mm.0.weight", 24, 2, 7, 60f);
            Site(w, "mm.1.weight", 24, 2, 7, 70f);
            Site(w, "mm.2.weight", 7, 2, 8, 80f);
            Site(w, "v.patch_embd.weight", 12, 2, 6, 90f);
            Site(w, "v.patch_embd.weight.1", 12, 2, 6, 95f);
        }, alpha: 4f);
        using var a = GgufLoraAdapterLoader.Load("vl", path, narrowF32ToF16: false);
        Assert.Equal(2, a.Rank);
        Assert.NotNull(a.GetLayerWeights(3, "o_proj"));
        Assert.Single(a.EnumerateWeights()!);   // vision entries never appear among the text entries
        var got = a.EnumerateVisionWeights().Select(e => (e.Index, e.Site)).OrderBy(e => e.Site, StringComparer.Ordinal).ThenBy(e => e.Index).ToArray();
        Assert.Equal(new (int, string)[]
        {
            (2, "attn_q"), (5, "attn_out"), (5, "attn_qkv"), (0, "ffn_down"), (0, "ffn_up"), (0, "mm.0"), (0, "mm.1"), (0, "mm.2"), (0, "patch_embd"), (0, "patch_embd.1"),
        }.OrderBy(e => e.Item2, StringComparer.Ordinal).ThenBy(e => e.Item1).ToArray(), got);
        var qkv = a.GetVisionWeights(5, VisionLoraSites.AttnQkv)!.Value;
        Assert.Equal((6, 9), (qkv.InputDim, qkv.OutputDim));
        Assert.Equal(Enumerable.Range(0, 12).Select(i => 10f + i), new ReadOnlySpan<float>((void*)qkv.BHandle, 12).ToArray());   // lora_a = dotLLM B [rank, in]
        Assert.Equal(Enumerable.Range(0, 18).Select(i => -10f - i), new ReadOnlySpan<float>((void*)qkv.AHandle, 18).ToArray());  // lora_b = dotLLM A [out, rank]
        Assert.Null(a.GetVisionWeights(0, VisionLoraSites.AttnQkv));
    }

    [Fact]
    public void Gguf_AVisionOnlyAdapterLoads()
    {
        string path = WriteGguf(w => Site(w, "mm.2.weight", 7, 3, 8, 1f));
        using var a = GgufLoraAdapterLoader.Load("vl", path);
        Assert.Empty(a.EnumerateWeights()!);
        Assert.Single(a.EnumerateVisionWeights());
        Assert.True(VisionLoraSites.HasVision(a));
    }

    [Theory]
    [InlineData("v.position_embd.weight")]
    [InlineData("v.blk.0.ln1.weight")]
    [InlineData("v.blk.0.attn_qkv.bias")]
    [InlineData("v.class_embd")]
    [InlineData("mm.input_norm.weight")]
    [InlineData("v.post_ln.weight")]
    public void Gguf_StillRefusesVisionTensorsThatAreNotLinearSites_NamingThem(string tensor)
    {
        string path = WriteGguf(w => { Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f); Site(w, tensor, 4, 1, 3, 1f); });
        var ex = Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("t", path));
        Assert.Contains(tensor, ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Gguf_VisionAndTextSitesCarryTheirOwnRank_AndHalvesMustPair()
    {
        // Per-site rank (#2172): a vision site of another rank than the text site is loaded with its own rank and alpha / ITS rank, not refused.
        string mixed = WriteGguf(w => { Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f); Site(w, "mm.2.weight", 4, 2, 3, 1f); }, alpha: 4f);
        using (var a0 = GgufLoraAdapterLoader.Load("t", mixed))
        {
            ILoraAdapter a = a0;
            Assert.Equal(2, a.Rank);                                   // the maximum site rank
            var v = a.GetVisionWeights(0, VisionLoraSites.Mm2)!.Value;
            Assert.Equal(2, a.RankFor(in v));
            Assert.Equal(2f, a.ScaleFor(in v));                       // alpha 4 / rank 2
            var t = a.GetLayerWeights(0, "o_proj")!.Value;
            Assert.Equal(1, a.RankFor(in t));
            Assert.Equal(4f, a.ScaleFor(in t));                       // alpha 4 / rank 1
        }
        string half = WriteGguf(w => w.AddTensor("mm.2.weight.lora_a", [4, 1], 0, F32([1, 2, 3, 4])));
        Assert.Contains("only one of lora_a / lora_b", Assert.Throws<InvalidDataException>(() => GgufLoraAdapterLoader.Load("t", half)).Message, StringComparison.Ordinal);
    }

    // ───────────── PEFT ─────────────

    private string WritePeft(Action<SafetensorsFixtureBuilder> build, int rank = 2, float alpha = 4f)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"dotllm-vpeft-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        _paths.Add(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new
        {
            peft_type = "LORA", r = rank, lora_alpha = alpha, target_modules = new[] { "qkv" }, lora_dropout = 0.0, bias = "none", task_type = "CAUSAL_LM",
            use_rslora = false, use_dora = false,
        }));
        var b = new SafetensorsFixtureBuilder();
        build(b);
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static float[] Seq(int n, float start) => Enumerable.Range(0, n).Select(i => start + i * 0.5f).ToArray();

    [Fact]
    public unsafe void Peft_MapsQwen3VlModuleNamesToSites_AndFoldsTheConv3dPatchEmbedOverTime()
    {
        const int r = 2, c = 3, t = 2, k = 2;   // conv kernel [r, C, T, kh, kw]
        string dir = WritePeft(b =>
        {
            string v = "base_model.model.model.visual";
            b.AddFloat32($"{v}.blocks.1.attn.qkv.lora_A.weight", [r, 6], Seq(r * 6, 1f));
            b.AddFloat32($"{v}.blocks.1.attn.qkv.lora_B.weight", [9, r], Seq(9 * r, -1f));
            b.AddFloat32($"{v}.blocks.1.attn.proj.lora_A.weight", [r, 6], Seq(r * 6, 2f));
            b.AddFloat32($"{v}.blocks.1.attn.proj.lora_B.weight", [6, r], Seq(6 * r, -2f));
            b.AddFloat32($"{v}.blocks.0.mlp.linear_fc1.lora_A.weight", [r, 6], Seq(r * 6, 3f));
            b.AddFloat32($"{v}.blocks.0.mlp.linear_fc1.lora_B.weight", [5, r], Seq(5 * r, -3f));
            b.AddFloat32($"{v}.blocks.0.mlp.linear_fc2.lora_A.weight", [r, 5], Seq(r * 5, 4f));
            b.AddFloat32($"{v}.blocks.0.mlp.linear_fc2.lora_B.weight", [6, r], Seq(6 * r, -4f));
            b.AddFloat32($"{v}.merger.linear_fc1.lora_A.weight", [r, 24], Seq(r * 24, 5f));
            b.AddFloat32($"{v}.merger.linear_fc1.lora_B.weight", [7, r], Seq(7 * r, -5f));
            b.AddFloat32($"{v}.merger.linear_fc2.lora_A.weight", [r, 7], Seq(r * 7, 6f));
            b.AddFloat32($"{v}.merger.linear_fc2.lora_B.weight", [8, r], Seq(8 * r, -6f));
            b.AddFloat32($"{v}.patch_embed.proj.lora_A.weight", [r, c, t, k, k], Seq(r * c * t * k * k, 7f));
            b.AddFloat32($"{v}.patch_embed.proj.lora_B.weight", [6, r, 1, 1, 1], Seq(6 * r, -7f));
        });
        using var a0 = PeftAdapterLoader.LoadFromDirectory("vl", dir);
        ILoraAdapter a = a0;
        Assert.Equal(2, a.Rank);
        Assert.Equal(4f, a.Alpha);
        Assert.Empty(a.EnumerateWeights()!);
        var sites = a.EnumerateVisionWeights().Select(e => (e.Index, e.Site)).ToHashSet();
        Assert.Equal(new HashSet<(int, string)>
        {
            (1, "attn_qkv"), (1, "attn_out"), (0, "ffn_up"), (0, "ffn_down"), (0, "mm.0"), (0, "mm.2"), (0, "patch_embd"),
        }, sites);
        var qkv = a.GetVisionWeights(1, "attn_qkv")!.Value;
        Assert.Equal((6, 9), (qkv.InputDim, qkv.OutputDim));
        Assert.Equal(Seq(r * 6, 1f), new ReadOnlySpan<float>((void*)qkv.BHandle, r * 6).ToArray());    // PEFT lora_A = dotLLM B
        Assert.Equal(Seq(9 * r, -1f), new ReadOnlySpan<float>((void*)qkv.AHandle, 9 * r).ToArray());   // PEFT lora_B = dotLLM A
        // Conv3d: B_fold[r][c][ky][kx] = sum over t of A[r][c][t][ky][kx] (a still image feeds both temporal slices the same frame)
        var patch = a.GetVisionWeights(0, "patch_embd")!.Value;
        Assert.Equal((c * k * k, 6), (patch.InputDim, patch.OutputDim));
        var src = Seq(r * c * t * k * k, 7f);
        var folded = new float[r * c * k * k];
        for (int ri = 0; ri < r; ri++) for (int ci = 0; ci < c; ci++) for (int ti = 0; ti < t; ti++) for (int j = 0; j < k * k; j++)
            folded[(ri * c + ci) * k * k + j] += src[(((ri * c + ci) * t + ti) * k * k) + j];
        Assert.Equal(folded, new ReadOnlySpan<float>((void*)patch.BHandle, folded.Length).ToArray());
        Assert.NotEqual(src.Take(folded.Length), folded);   // the fold is not a truncation of the first slice
    }

    [Theory]
    [InlineData("visual.merger.norm.lora_A.weight")]
    [InlineData("visual.deepstack_merger_list.0.linear_fc1.lora_A.weight")]
    [InlineData("visual.blocks.0.norm1.lora_A.weight")]
    public void Peft_RefusesVisionModulesWithNoSite_NamingThem(string tensor)
    {
        string dir = WritePeft(b => b.AddFloat32("base_model.model.model." + tensor, [2, 6], Seq(12, 1f)));
        var ex = Assert.Throws<NotSupportedException>(() => PeftAdapterLoader.LoadFromDirectory("vl", dir));
        Assert.Contains(tensor, ex.Message, StringComparison.Ordinal);
    }

    // ───────────── admission ─────────────

    [Fact]
    public void Admission_RefusesAVisionAdapterOnAModelWithoutAdapterAwareImageInput_NamingTheSite()
    {
        string path = WriteGguf(w => { Site(w, "mm.2.weight", 4, 1, 3, 1f); Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f); });
        using var a = GgufLoraAdapterLoader.Load("vl", path);
        var model = new NoImageModel();
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, a));
        Assert.Contains("mm.2", ex.Message, StringComparison.Ordinal);
        // control: a text-only adapter is not affected by the vision rule
        using var textOnly = new LoraAdapter("t", 1, 1, ["q_proj"]);
        LoraAdmission.EnsureSupported(model, textOnly);
    }

    [Fact]
    public void Admission_VisionOnlyAdapter_NeedsOnlyImageInput_ButAMixedAdapterNeedsTextLoraToo()
    {
        string visionOnlyPath = WriteGguf(w => Site(w, "mm.2.weight", 4, 1, 3, 1f));
        string mixedPath = WriteGguf(w => { Site(w, "mm.2.weight", 4, 1, 3, 1f); Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f); });
        using var visionOnly = GgufLoraAdapterLoader.Load("vo", visionOnlyPath);
        using var mixed = GgufLoraAdapterLoader.Load("mx", mixedPath);
        var imageModelWithoutTextLora = new ImageOnlyModel();   // like Inkling 2 before its text LoRA lands
        LoraAdmission.EnsureSupported(imageModelWithoutTextLora, visionOnly);
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(imageModelWithoutTextLora, mixed));
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(new NoImageModel(), visionOnly));
    }

    // Admission reads the config (q/k row order, #2200) before the per-model checks, so a stub model needs a real, minimal one.
    private static readonly DotLLM.Core.Models.ModelConfig StubConfig = new()
    {
        NumLayers = 1, HiddenSize = 8, IntermediateSize = 8, NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 8, VocabSize = 8, MaxSequenceLength = 8,
        Architecture = DotLLM.Core.Configuration.Architecture.Llama, AttentionType = DotLLM.Core.Configuration.AttentionType.GQA,
        PositionEncodingType = DotLLM.Core.Configuration.PositionEncodingType.RoPE,
        RoPEConfig = new DotLLM.Core.PositionEncoding.RoPEConfig(Theta: 10000.0f, DimensionCount: 8, Type: DotLLM.Core.Configuration.RoPEType.NeoX),
        ActivationFunction = DotLLM.Core.Configuration.ActivationFunction.SiLU, NormType = DotLLM.Core.Configuration.NormType.RMSNorm, NormEpsilon = 1e-5f, TiedEmbeddings = false,
    };

    private sealed class ImageOnlyModel : DotLLM.Core.Models.IModel, DotLLM.Core.Vision.IImageInputModel
    {
        public DotLLM.Core.Models.ModelConfig Config => StubConfig;
        public long ComputeMemoryBytes => 0;
        public DotLLM.Core.Tensors.ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public DotLLM.Core.Tensors.ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, DotLLM.Core.Attention.IKvCache? kv) => throw new NotSupportedException();
        public DotLLM.Core.Tensors.ITensor ForwardWithImages(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IReadOnlyList<DotLLM.Core.Vision.ImageSpan> i, DotLLM.Core.Attention.IKvCache? kv, bool last) => throw new NotSupportedException();
        public void Dispose() { }
    }

    private sealed class NoImageModel : DotLLM.Core.Models.IModel
    {
        public DotLLM.Core.Models.ModelConfig Config => StubConfig;
        public long ComputeMemoryBytes => 0;
        public bool SupportsRuntimeLora => true;
        public DotLLM.Core.Tensors.ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public DotLLM.Core.Tensors.ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, DotLLM.Core.Attention.IKvCache? kv) => throw new NotSupportedException();
        public void Dispose() { }
    }

    [Fact]
    public unsafe void Digest_CoversVisionFactors_AndLeavesATextOnlyDigestUnchanged()
    {
        using var textOnly = new LoraAdapter("t", 1, 1, ["q_proj"]);
        textOnly.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(4), LoraAdapter.AllocAligned(4), 4, 4));
        string before = DotLLM.Core.Identity.ModifierSetDigest.OfLora(textOnly);
        using var withVision = new LoraAdapter("t2", 1, 1, ["q_proj"]);
        withVision.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(4), LoraAdapter.AllocAligned(4), 4, 4));
        withVision.AddVisionWeights(0, VisionLoraSites.Mm2, new LoraLayerWeights(LoraAdapter.AllocAligned(4), LoraAdapter.AllocAligned(4), 4, 4));
        Assert.NotEqual(before, DotLLM.Core.Identity.ModifierSetDigest.OfLora(withVision));
        // one vision factor flipped -> another digest (a digest that skipped vision bytes would not change)
        using var other = new LoraAdapter("t3", 1, 1, ["q_proj"]);
        other.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(4), LoraAdapter.AllocAligned(4), 4, 4));
        var w = new LoraLayerWeights(LoraAdapter.AllocAligned(4), LoraAdapter.AllocAligned(4), 4, 4);
        ((float*)w.AHandle)[0] = 1f;
        other.AddVisionWeights(0, VisionLoraSites.Mm2, w);
        Assert.NotEqual(DotLLM.Core.Identity.ModifierSetDigest.OfLora(withVision), DotLLM.Core.Identity.ModifierSetDigest.OfLora(other));
    }
}
