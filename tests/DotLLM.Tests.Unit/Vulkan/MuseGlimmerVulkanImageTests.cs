using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Cuda;
using DotLLM.Tests.Unit.Models;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using W = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.W;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Image rows on the Vulkan Muse Glimmer host (#2447) against the independent double-precision reference of <see cref="MuseGlimmerGgufTests"/>. The reference has no image path: it runs a
/// file whose token table holds the image vectors at ids the prompt uses only for image positions, which is what "image rows replace the token rows, then take the embedding norm" means.
/// The device runs the ORIGINAL file with the placeholder id at those positions, so a dropped, misplaced or un-normed row is visible.
/// </summary>
[Trait("Category", "GPU")]
public sealed class MuseGlimmerVulkanImageTests : IDisposable
{
    private const double TwinTol = 1e-4, F16Tol = 3e-2, Separation = 1e-1;
    private const int Placeholder = 7, FirstImageId = 50, DistinctRows = 40;   // prompt text ids stay below 50
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-museglimmer-vkimg-" + Guid.NewGuid().ToString("N"));

    public MuseGlimmerVulkanImageTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { } }

    private static void RequireVulkan()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
    }

    private static string SpvDir()
    {
        string dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
        return Directory.Exists(dir) && Directory.GetFiles(dir, "*.spv").Length > 0
            ? dir : Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
    }

    private static unsafe float[] Last(ITensor t)
    {
        int rows = t.Shape[0], v = t.Shape[1];
        var r = new float[v];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)(rows - 1) * v, v).CopyTo(r);
        return r;
    }

    private static double Max(float[] a, double[] b) { double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }

    /// <summary>One prompt with images: the device ids (placeholders), the reference ids, the spans, and the image vectors (exactly F16-representable).</summary>
    private sealed class Case : IDisposable
    {
        public required int[] Ids, ReferenceIds;
        public required List<ImageSpan> Spans;
        public required float[][] Vectors;
        public void Dispose() { foreach (var s in Spans) s.Embeddings.Dispose(); }
    }

    /// <summary>Text runs of <paramref name="text"/> lengths around images of <paramref name="images"/> rows. Row scales run from 5 to about 600, the range of the real projector output (162..796).</summary>
    private static Case Build(int hidden, int[] text, int[] images, int seed)
    {
        var rng = new Random(seed);
        var vectors = new float[DistinctRows][];
        for (int i = 0; i < DistinctRows; i++)
        {
            double scale = 5 * Math.Pow(120, i / (double)(DistinctRows - 1));
            vectors[i] = new float[hidden];
            for (int j = 0; j < hidden; j++) vectors[i][j] = (float)(Half)(float)((rng.NextDouble() * 2 - 1) * scale);
        }
        var ids = new List<int>(); var refIds = new List<int>(); var spans = new List<ImageSpan>();
        for (int part = 0; part < text.Length; part++)
        {
            for (int i = 0; i < text[part]; i++) { int id = rng.Next(1, FirstImageId); ids.Add(id); refIds.Add(id); }
            if (part >= images.Length) continue;
            var emb = new ImageEmbeddings(images[part], 1, hidden, $"img{part}");
            for (int r = 0; r < images[part]; r++)
            {
                int v = rng.Next(DistinctRows);
                for (int j = 0; j < hidden; j++) emb.Rows[r * hidden + j] = (Half)vectors[v][j];
                if (r == 0) spans.Add(new ImageSpan(ids.Count, emb));
                ids.Add(Placeholder); refIds.Add(FirstImageId + v);
            }
        }
        return new Case { Ids = ids.ToArray(), ReferenceIds = refIds.ToArray(), Spans = spans, Vectors = vectors };
    }

    /// <summary>The weights whose token table holds the image vectors at the image ids; the rest of the table is <paramref name="embd"/> (default: unchanged).</summary>
    private static W WithImageRows(W w, float[][] vectors, float[]? embd = null)
    {
        var table = (float[])(embd ?? w.Embd).Clone();
        for (int v = 0; v < vectors.Length; v++) vectors[v].CopyTo(table.AsSpan((FirstImageId + v) * w.C.Hidden));
        return new W { C = w.C, Embd = table, OutNorm = w.OutNorm, Output = w.Output, Layers = w.Layers };
    }

    private static double[] Reference(W w, int[] ids) => MuseGlimmerGgufTests.Forward(w, ids, new MuseGlimmerGgufTests.Ref());

    private (VulkanTransformerModel Model, GgufFile Gguf) Load(W w)
    {
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(w));
        var gguf = GgufFile.Open(path);
        return (VulkanTransformerModel.LoadFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), SpvDir()), gguf);
    }

    /// <summary>Prefills <paramref name="prefill"/> positions in chunks through <c>ForwardWithImages</c> and decodes the rest one text token at a time through the plain forward.</summary>
    private static (float[] Last, int RowBase) Run(VulkanTransformerModel model, Case c, VulkanKvStorage storage, int chunk, int prefill, ILoraAdapter? adapter = null)
    {
        using var kv = model.CreateKvCache(c.Ids.Length + 1, model.SupportsCompactSlidingKv, storage);
        float[] last = [];
        for (int at = 0; at < prefill; at += chunk)
        {
            int len = Math.Min(chunk, prefill - at);
            using var t = model.ForwardWithImages(c.Ids.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1, c.Spans, kv, true, adapter);
            last = Last(t);
        }
        for (int p = prefill; p < c.Ids.Length; p++)
        {
            using var t = model.Forward(c.Ids.AsSpan(p, 1), [p], -1, kv, adapter);
            last = Last(t);
        }
        return (last, kv.RowBaseOf(0));
    }

    [SkippableFact]
    public void TwoImages_MatchTheReference_AndTheInjectionMutantsAreKilled()
    {
        RequireVulkan();
        var w = MuseGlimmerGgufTests.BuildWeights(new Cfg());
        using var c = Build(w.C.Hidden, [3, 2, 4], [6, 5], seed: 3);
        double[] reference = Reference(WithImageRows(w, c.Vectors), c.ReferenceIds);
        var (model, gguf) = Load(w);
        using (gguf) using (model)
        {
            double good = Max(Run(model, c, VulkanKvStorage.F16, 64, c.Ids.Length).Last, reference);
            _out.WriteLine($"two images, one chunk: vs reference {good:E3}");
            Assert.True(good < F16Tol, $"image prompt vs reference {good:E3}");
            foreach (var mutant in new[] { VulkanTransformerModel.ImageInjectMutant.NoInject, VulkanTransformerModel.ImageInjectMutant.AfterNorm })
            {
                model.ImageMutant = mutant;
                double bad = Max(Run(model, c, VulkanKvStorage.F16, 64, c.Ids.Length).Last, reference);
                _out.WriteLine($"mutant {mutant}: vs reference {bad:E3}");
                Assert.True(bad > Separation, $"mutant {mutant} survives ({bad:E3})");
            }
            // The spans are cleared after the image forward: a plain forward over the same ids is the placeholder prompt again.
            model.ImageMutant = VulkanTransformerModel.ImageInjectMutant.None;
            using var plain = model.Forward(c.Ids, Enumerable.Range(0, c.Ids.Length).ToArray(), -1, kvCache: null);
            double text = Max(Last(plain), Reference(w, c.Ids));
            Assert.True(text < F16Tol, $"a text forward after an image request vs the text reference {text:E3}");
        }
    }

    /// <summary>
    /// A 420-row image in a 470-position prompt: longer than every chunk and longer than the 389-row ring of the window-4 layers, so the ring compacts inside the image. Chunk 17 ends on
    /// a short tail, chunk 1 drives the decode path over image rows. Two oracles: the double reference (bounded by the device's multi-row prefill numerics, the same for text: 7e-3 on the
    /// cacheless text prefill), and the TEXT TWIN, the same device running the reference's token ids on the file that holds the image vectors in its token table with the same chunks and cache.
    /// The twin differs from the image run only in how the rows reach the hidden stream, so it must agree almost exactly.
    /// </summary>
    [SkippableTheory]
    [InlineData(VulkanKvStorage.F16, 512)]
    [InlineData(VulkanKvStorage.F16, 128)]
    [InlineData(VulkanKvStorage.F16, 50)]
    [InlineData(VulkanKvStorage.F16, 17)]
    [InlineData(VulkanKvStorage.F16, 1)]
    [InlineData(VulkanKvStorage.F32, 50)]
    public void ImageLongerThanTheChunkAndTheRing_MatchesTheReference_ThenDecodes(VulkanKvStorage storage, int chunk)
    {
        RequireVulkan();
        var w = MuseGlimmerGgufTests.BuildWeights(new Cfg());
        using var c = Build(w.C.Hidden, [12, 38], [420], seed: 5);
        int imageEnd = c.Spans[0].End;
        double[] reference = Reference(WithImageRows(w, c.Vectors), c.ReferenceIds);
        double[] atImageEnd = Reference(WithImageRows(w, c.Vectors), c.ReferenceIds[..imageEnd]);
        const double tol = F16Tol;
        float[] twin;
        using (var tc = new Case { Ids = c.ReferenceIds, ReferenceIds = [], Spans = [], Vectors = [] })
        {
            var (tm, tg) = Load(WithImageRows(w, c.Vectors));
            using (tg) using (tm) twin = Run(tm, tc, storage, chunk, tc.Ids.Length - 20).Last;
        }
        var (model, gguf) = Load(w);
        using (gguf) using (model)
        {
            using (var prefix = new Case { Ids = c.Ids[..imageEnd], ReferenceIds = [], Spans = [], Vectors = [] })
            {
                prefix.Spans.AddRange(c.Spans);
                double dImage = Max(Run(model, prefix, storage, chunk, imageEnd).Last, atImageEnd);
                prefix.Spans.Clear();   // owned by c
                _out.WriteLine($"{storage} chunk {chunk}: last image row vs reference {dImage:E3}");
                Assert.True(dImage < tol, $"last image row vs reference {dImage:E3}");
            }
            var (last, rowBase) = Run(model, c, storage, chunk, c.Ids.Length - 20);
            double d = Max(last, reference);
            _out.WriteLine($"{storage} chunk {chunk}: after 20 decoded tokens vs reference {d:E3}, ring base {rowBase}");
            double dTwin = Max(last, Array.ConvertAll(twin, x => (double)x));
            _out.WriteLine($"{storage} chunk {chunk}: image path vs text twin on the device {dTwin:E3}");
            Assert.True(dTwin < TwinTol, $"image path vs the text twin on the same device {dTwin:E3}");
            Assert.True(d < tol, $"after the image vs reference {d:E3}");
            Assert.True(rowBase > 0, "the ring never compacted: the test would not see the image rows move");
        }
    }

    /// <summary>A text + vision adapter on an image prompt: the text sites apply to image rows and text rows alike (equal to the merged weights), in the prefill and in the decode after it.</summary>
    [SkippableFact]
    public void TextAndVisionAdapter_OnAnImagePrompt_MatchesTheMergedWeights_AndADroppedAdapterDoesNot()
    {
        RequireVulkan();
        var cfg = new Cfg(); var w = MuseGlimmerGgufTests.BuildWeights(cfg);
        using var c = Build(cfg.Hidden, [4, 8], [30], seed: 7);
        var factors = MuseGlimmerLoraKit.MakeFactors(cfg, MuseGlimmerLoraKit.AllSites, Enumerable.Range(0, cfg.Layers), seed: 77, amplitude: 0.25f);
        double[] merged = Reference(WithImageRows(MuseGlimmerLoraKit.Merge(w, factors), c.Vectors), c.ReferenceIds);
        using var adapter = MuseGlimmerLoraKit.BuildAdapter(factors, cfg);
        AddVisionSite(adapter);
        var (model, gguf) = Load(w);
        using (gguf) using (model)
        {
            LoraAdmission.EnsureSupported(model, adapter);
            foreach (int prefill in new[] { c.Ids.Length, c.Ids.Length - 4 })
            {
                double with = Max(Run(model, c, VulkanKvStorage.F16, 11, prefill, adapter).Last, merged);
                double dropped = Max(Run(model, c, VulkanKvStorage.F16, 11, prefill).Last, merged);
                _out.WriteLine($"prefill {prefill}/{c.Ids.Length}: adapter vs merged {with:E3}, dropped {dropped:E3}");
                Assert.True(with < F16Tol, $"adapter on an image prompt vs merged weights {with:E3}");
                Assert.True(dropped > Separation, $"a dropped adapter survives ({dropped:E3})");
            }
        }
    }

    /// <summary>An embed_tokens adapter moves every token row, the placeholder's included, but never an image row (peft adapts the lookup; the image features are scattered over it).</summary>
    [SkippableFact]
    public void EmbeddingAdapter_DoesNotTouchImageRows()
    {
        RequireVulkan();
        var cfg = new Cfg(); var w = MuseGlimmerGgufTests.BuildWeights(cfg);
        using var c = Build(cfg.Hidden, [4, 5], [9], seed: 9);
        using var adapter = ModelSiteLoraFixture.Build("emb", cfg.Vocab, cfg.Hidden, embed: true, head: false, amp: 1.5f);
        double[] merged = Reference(WithImageRows(w, c.Vectors, MergedTable(w, adapter)), c.ReferenceIds);
        var (model, gguf) = Load(w);
        using (gguf) using (model)
        {
            double good = Max(Run(model, c, VulkanKvStorage.F16, 64, c.Ids.Length, adapter).Last, merged);
            model.ImageMutant = VulkanTransformerModel.ImageInjectMutant.BeforeEmbedLora;
            double bad = Max(Run(model, c, VulkanKvStorage.F16, 64, c.Ids.Length, adapter).Last, merged);
            model.ImageMutant = VulkanTransformerModel.ImageInjectMutant.None;
            double dropped = Max(Run(model, c, VulkanKvStorage.F16, 64, c.Ids.Length).Last, merged);
            _out.WriteLine($"embedding adapter: vs merged {good:E3}; mutant BeforeEmbedLora {bad:E3}; dropped {dropped:E3}");
            Assert.True(good < F16Tol, $"embedding adapter with an image vs merged {good:E3}");
            Assert.True(bad > F16Tol * 2, $"the placeholder's delta on image rows survives ({bad:E3})");
            Assert.True(dropped > F16Tol * 2, $"a dropped embedding adapter survives ({dropped:E3})");
        }
    }

    [SkippableFact]
    public void GlimmerHost_AcceptsImagesAndVisionOnlyAdapters_AndRefusesAWrongWidth()
    {
        RequireVulkan();
        var (model, gguf) = Load(MuseGlimmerGgufTests.BuildWeights(new Cfg()));
        using (gguf) using (model)
        {
            model.EnsureImagesSupported();
            using var adapter = new LoraAdapter("vision-only", 2, 2, [VisionLoraSites.Mm2]);
            AddVisionSite(adapter);
            Assert.True(VisionLoraSites.IsVisionOnly(adapter));
            LoraAdmission.EnsureSupported(model, adapter);
            using var wide = new ImageEmbeddings(1, 1, model.Config.HiddenSize * 2, "wide");
            Assert.Throws<ArgumentException>(() => model.ForwardWithImages([1, 7], [0, 1], -1, [new ImageSpan(1, wide)], null, true));
        }
    }

    private static unsafe void AddVisionSite(LoraAdapter ad)
    {
        nint b = LoraAdapter.AllocAligned(2 * 8), a = LoraAdapter.AllocAligned(6 * 2);
        new Span<float>((void*)b, 16).Fill(0.1f); new Span<float>((void*)a, 12).Fill(0.1f);
        ad.AddVisionWeights(0, VisionLoraSites.Mm2, new LoraLayerWeights(a, b, 8, 6, LoraWeightDType.F32));
    }

    private static unsafe float[] MergedTable(W w, LoraAdapter adapter)
    {
        var f = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite)!.Value;
        ILoraAdapter ia = adapter; int r = ia.RankFor(in f), vocab = w.C.Vocab, hidden = w.C.Hidden; float s = ia.ScaleFor(in f);
        float* A = (float*)f.AHandle, B = (float*)f.BHandle;   // A [hidden, r], B [r, vocab]
        var table = (float[])w.Embd.Clone();
        for (int v = 0; v < vocab; v++)
            for (int o = 0; o < hidden; o++)
            {
                double acc = 0; for (int k = 0; k < r; k++) acc += (double)A[o * r + k] * B[k * vocab + v];
                table[v * hidden + o] = (float)(table[v * hidden + o] + acc * s);
            }
        return table;
    }
}
