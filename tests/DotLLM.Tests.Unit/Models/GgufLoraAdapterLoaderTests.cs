using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models;

/// <summary>llama.cpp-format LoRA adapter GGUF loading (issue #2097): name mapping, verbatim factors, scale, and the refusals (vision tower, unsupported tensors, rank mix).</summary>
public sealed class GgufLoraAdapterLoaderTests : IDisposable
{
    private readonly List<string> _files = [];

    private string Write(Action<GgufWriter> build, bool adapter = true, float alpha = 2f)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", "qwen35");
        if (adapter)
        {
            w.AddString("general.type", "adapter");
            w.AddString("adapter.type", "lora");
            w.AddFloat32("adapter.lora_alpha", alpha);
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

        using var a = GgufLoraAdapterLoader.Load("t", path);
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
    public void Load_RefusesAnAdapterTargetingTheVisionTower()
    {
        string path = Write(w =>
        {
            Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f);
            Site(w, "v.blk.0.attn_out.weight", 4, 1, 3, 1f);
        });
        var ex = Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("t", path));
        Assert.Contains("vision tower", ex.Message, StringComparison.Ordinal);
        Assert.Contains("v.blk.0.attn_out.weight", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Load_RefusesTheMultimodalProjector()
    {
        string path = Write(w => Site(w, "mm.0.weight", 4, 1, 3, 1f));
        Assert.Contains("vision tower", Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("t", path)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Load_RefusesNonAdapterFiles_UnsupportedTensorsAndMixedRanks()
    {
        string plain = Write(w => Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f), adapter: false);
        Assert.Contains("not a LoRA adapter", Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("t", plain)).Message, StringComparison.Ordinal);

        string emb = Write(w => Site(w, "token_embd.weight", 4, 1, 3, 1f));
        Assert.Contains("token_embd", Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("t", emb)).Message, StringComparison.Ordinal);

        string mixed = Write(w => { Site(w, "blk.0.attn_output.weight", 4, 1, 3, 1f); Site(w, "blk.0.ffn_down.weight", 4, 2, 3, 1f); });
        Assert.Contains("mixes ranks", Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("t", mixed)).Message, StringComparison.Ordinal);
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

    public void Dispose() { foreach (var f in _files) { try { File.Delete(f); } catch (IOException) { } } }
}
