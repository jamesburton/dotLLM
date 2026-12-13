using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;
using DotLLM.Core.Vision;
using DotLLM.Engine;
using DotLLM.Models.Vision;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tests.Unit.Vision;
using DotLLM.Tests.Unit.Vulkan;
using DotLLM.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// An image request with a VISION-ONLY LoRA adapter on the real Bonsai 2.5 27B PQ2_0 checkpoint on the CUDA Qwen3.5 hybrid (issue #2170), for the RTX 3060 runner (12 GB). CUDA has no vision encoder:
/// the real Qwen3-VL mmproj runs on the CPU tower, which applies the adapter, and the CUDA text model serves the embeddings. The engine strips a vision-only adapter from the text graph, so the CUDA
/// model never sees it (it has no text site). The adapter is synthetic (random factors over the real mmproj geometry, 27 blocks), because no real adapter with vision sites exists.
/// <para>Reuses the CUDA fixture and path resolution of <see cref="CudaBonsai25ImageLoraTests"/> / <see cref="Bonsai25ImageLoraTests.Fixture"/> (the CPU reference runs are NOT built here).</para>
/// </summary>
[Trait("Category", "GPU")]
[Trait("Category", "RealModel")]
[Collection(CudaCollection.Name)]
public sealed class CudaBonsai25VisionLoraTests : IClassFixture<Bonsai25ImageLoraTests.Fixture>, IClassFixture<CudaBonsai25ImageLoraTests.CudaFixture>
{
    private const int Placeholder = 7;
    private readonly Bonsai25ImageLoraTests.Fixture _fx;
    private readonly CudaBonsai25ImageLoraTests.CudaFixture _cu;
    private readonly ITestOutputHelper _out;

    public CudaBonsai25VisionLoraTests(Bonsai25ImageLoraTests.Fixture fx, CudaBonsai25ImageLoraTests.CudaFixture cu, ITestOutputHelper output) { _fx = fx; _cu = cu; _out = output; }

    private sealed class WordTokenizer(int vocab) : ITokenizer
    {
        public int[] Encode(string text) => text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
        public string Decode(ReadOnlySpan<int> ids) => string.Join(' ', ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool strip) => Decode(ids);
        public string DecodeToken(int id) => id.ToString();
        public int BosTokenId => 1;
        public int EosTokenId => -1;
        public int VocabSize => vocab;
        public int CountTokens(string text) => Encode(text).Length;
    }

    /// <summary>Random factors over every adaptable linear of the real Qwen3-VL mmproj (hidden 1152, ff 4304, 27 blocks, mm.0 4608x4608, mm.2 4608 -> the text hidden size).</summary>
    private static unsafe LoraAdapter RealGeometryAdapter(int seed, int rank, float strength, int textHidden)
    {
        var sites = new List<(int Index, string Site, int In, int Out)> { (0, VisionLoraSites.PatchEmbd, 768, 1152) };
        for (int il = 0; il < 27; il++)
        {
            sites.Add((il, VisionLoraSites.AttnQkv, 1152, 3456)); sites.Add((il, VisionLoraSites.AttnOut, 1152, 1152));
            sites.Add((il, VisionLoraSites.FfnUp, 1152, 4304)); sites.Add((il, VisionLoraSites.FfnDown, 4304, 1152));
        }
        sites.Add((0, VisionLoraSites.Mm0, 4608, 4608)); sites.Add((0, VisionLoraSites.Mm2, 4608, textHidden));
        var rng = new Random(seed);
        var ad = new LoraAdapter("cuda-vl-" + seed, rank, rank, sites.Select(s => s.Site).Distinct().ToArray());
        foreach (var (index, site, inDim, outDim) in sites)
        {
            nint bH = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)((long)rank * inDim * 2), 64);
            nint aH = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)((long)outDim * rank * 2), 64);
            for (long i = 0; i < (long)rank * inDim; i++) ((Half*)bH)[i] = (Half)(float)((rng.NextDouble() * 2 - 1) / Math.Sqrt(inDim));
            for (long i = 0; i < (long)outDim * rank; i++) ((Half*)aH)[i] = (Half)(float)((rng.NextDouble() * 2 - 1) * strength);
            ad.AddVisionWeights(index, site, new LoraLayerWeights(aH, bH, inDim, outDim, LoraWeightDType.F16));
        }
        return ad;
    }

    private static InferenceOptions Options(ImageEmbeddings emb) => new() { MaxTokens = 6, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = Placeholder };

    private static bool Differs(ImageEmbeddings x, ImageEmbeddings y)
    {
        var a = x.Rows; var b = y.Rows;
        for (int i = 0; i < a.Length; i++) if (a[i] != b[i]) return true;
        return false;
    }

    /// <summary>The last prompt row's logits of an image prefill (<paramref name="prompt"/> holds one placeholder) over <paramref name="emb"/>; a fresh KV cache each call.</summary>
    private static unsafe float[] LastRowLogits(IImageInputModel model, Func<IKvCache> newKv, Action reset, ImageEmbeddings emb)
    {
        var (ids, starts) = ImagePlaceholders.Expand([3, Placeholder, 4], Placeholder, [emb.Tokens]);
        using var kv = newKv();
        reset();
        using var t = model.ForwardWithImages(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, [new ImageSpan(starts[0], emb)], kv, lastTokenLogitsOnly: true);
        long n = t.Shape[t.Shape.Rank - 1], rows = t.Shape.ElementCount / n;
        return new ReadOnlySpan<float>((float*)t.DataPointer + (rows - 1) * n, (int)n).ToArray();
    }

    private static float MaxAbsDiff(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

    /// <summary>
    /// The logit-level check shared by the CUDA and Vulkan tests. Measured on the real model (#2187, Vulkan, same tower and adapter, last-row logits of the 9-row image prompt): the strength-0.05 adapter moves
    /// the image embeddings by 16.6% (relative L2) and the logits by 0.416 (max |logit| 13.7), strength 0.4 by 2.355, yet the greedy continuation is "17 15 4 17 15 4" for BOTH, because the base top-1/top-2 gap
    /// is only 0.227 and the loop is an attractor. Greedy text is therefore blind to this adapter; the logits are the measurement. The floor is a fraction of the measured effect; base-vs-base must be bit-identical.
    /// </summary>
    private void AssertAdapterMovesTheLogits(IImageInputModel model, Func<IKvCache> newKv, Action reset, ImageEmbeddings baseEmb, ImageEmbeddings adaptedEmb, ImageEmbeddings? adaptedArm = null)
    {
        float[] b1 = LastRowLogits(model, newKv, reset, baseEmb), b2 = LastRowLogits(model, newKv, reset, baseEmb), a = LastRowLogits(model, newKv, reset, adaptedArm ?? adaptedEmb);
        float noise = MaxAbsDiff(b1, b2), effect = MaxAbsDiff(b1, a);
        int nan = a.Count(float.IsNaN);
        _out.WriteLine($"last-row logits: base-vs-base {noise:G4}, base-vs-adapted {effect:G4} (floor {MinLogitEffect}), NaN {nan}");
        Assert.Equal(0f, noise);
        Assert.Equal(0, nan);
        Assert.True(effect > MinLogitEffect, $"the vision-side adapter moved the last-row logits by only {effect}: the adapted embeddings did not reach the text model");
    }

    /// <summary>0.416 measured at strength 0.05 (Vulkan); 0.1 leaves 4x margin and is far above F16 / accumulation noise (base-vs-base is 0).</summary>
    private const float MinLogitEffect = 0.1f;

    [SkippableFact]
    public void Cuda_ImageRequest_ChangesOnlyBecauseOfAVisionSideAdapter_AndTextOnlyUnderItIsBase()
    {
        var f = TestFixtureResolver.ResolveFile("DOTLLM_BONSAI25_MMPROJ_GGUF", "prism-ml", "Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf");
        Skip.IfNot(f.Found, f.SkipMessage("Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"));
        var model = _cu.Get(_fx.Path);
        int hidden = model.Config.HiddenSize;

        using var encoder = QwenVlVisionEncoder.Load(f.Path!, ThreadingConfig.Auto);
        Assert.Equal(hidden, encoder.EmbeddingDimension);
        using var adapter = RealGeometryAdapter(5, rank: 4, strength: 0.05f, hidden);
        Assert.Empty(adapter.EnumerateWeights()!);
        var image = SyntheticVisionTower.Image(64, 64);
        using var baseEmb = encoder.Encode(image);
        using var adaptedEmb = encoder.Encode(image, adapter);
        Assert.True(Differs(baseEmb, adaptedEmb), "the adapter did not move the real tower's image embeddings");

        var gen = new TextGenerator(model, new WordTokenizer(model.Config.VocabSize), kvCacheFactory: (cfg, size) => model.CreateKvCache(size));
        model.ResetSequenceState();
        var baseOut = gen.Generate("3 7 4", Options(baseEmb));
        model.ResetSequenceState();
        var baseAgain = gen.Generate("3 7 4", Options(baseEmb));
        model.ResetSequenceState();
        var adapted = gen.Generate("3 7 4", Options(adaptedEmb), adapter: adapter);
        _out.WriteLine($"base: {baseOut.Text}   adapted: {adapted.Text}");
        Assert.Equal(baseOut.GeneratedTokenIds, baseAgain.GeneratedTokenIds);
        // NOT Assert.NotEqual on the greedy ids: this adapter moves the logits by 0.4 yet leaves the greedy loop unchanged (see AssertAdapterMovesTheLogits). Judge by the last-row logits.
        AssertAdapterMovesTheLogits(model, () => model.CreateKvCache(64), model.ResetSequenceState, baseEmb, adaptedEmb);

        model.ResetSequenceState();
        var textBase = gen.Generate("3 4 5", new InferenceOptions { MaxTokens = 4, Temperature = 0 });
        model.ResetSequenceState();
        var textUnder = gen.Generate("3 4 5", new InferenceOptions { MaxTokens = 4, Temperature = 0 }, adapter: adapter);
        Assert.Equal(textBase.GeneratedTokenIds, textUnder.GeneratedTokenIds);

        // cache-isolation guard on the real CUDA model
        Assert.Throws<InvalidOperationException>(() => gen.Generate("3 7 4", Options(baseEmb), adapter: adapter));
        Assert.Throws<InvalidOperationException>(() => gen.Generate("3 7 4", Options(adaptedEmb)));
    }

    /// <summary>The same logit check on the real Vulkan model (runs on this dev box; the CUDA test needs the RTX 3060). Filter: <c>FullyQualifiedName~CudaBonsai25VisionLoraTests.Vulkan_</c>.</summary>
    [SkippableFact]
    public void Vulkan_RealModel_VisionSideAdapter_MovesTheImageLogits()
    {
        var f = TestFixtureResolver.ResolveFile("DOTLLM_BONSAI25_MMPROJ_GGUF", "prism-ml", "Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf");
        Skip.IfNot(f.Found, f.SkipMessage("Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"));
        _fx.EnsureVulkanOnly(_out);
        var vk = _fx.Vk!;
        using var encoder = QwenVlVisionEncoder.Load(f.Path!, ThreadingConfig.Auto);
        using var adapter = RealGeometryAdapter(5, rank: 4, strength: 0.05f, vk.Config.HiddenSize);
        var image = SyntheticVisionTower.Image(64, 64);
        using var baseEmb = encoder.Encode(image);
        using var adaptedEmb = encoder.Encode(image, adapter);
        Assert.True(Differs(baseEmb, adaptedEmb));
        AssertAdapterMovesTheLogits(vk, () => vk.CreateKvCache(64), vk.ResetSequenceState, baseEmb, adaptedEmb);
    }
}
