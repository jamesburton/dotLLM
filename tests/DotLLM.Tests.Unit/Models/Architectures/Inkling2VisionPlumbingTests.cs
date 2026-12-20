using System.IO.Compression;
using System.Text.Json;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.PromptCache;
using DotLLM.Engine.Speculation;
using DotLLM.Models.Vision;
using DotLLM.Server.Models;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.ChatTemplates;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>Model-free tests of the image input plumbing (issue #2035): preprocessing, decoding, placeholders, chat content parts, engine hand-off.</summary>
public sealed class Inkling2VisionPlumbingTests
{
    private readonly ITestOutputHelper _output;
    public Inkling2VisionPlumbingTests(ITestOutputHelper output) => _output = output;

    // ───────────── preprocessing ─────────────

    [Theory]
    [InlineData(190, 110, 200, 120, 15)]    // padded up to a multiple of 40
    [InlineData(640, 640, 640, 640, 256)]
    [InlineData(80, 80, 80, 80, 4)]
    [InlineData(1, 1, 40, 40, 1)]
    [InlineData(41, 40, 80, 40, 2)]
    public void PlanSize_AlignsToPatchTimesMerge_AndCountsMergedTokens(int w, int h, int pw, int ph, int tokens)
    {
        var (W, H, _, _) = Inkling2ImagePreprocessor.PlanSize(w, h);
        Assert.Equal((pw, ph), (W, H));
        Assert.Equal(tokens, Inkling2ImagePreprocessor.CountTokens(w, h));
    }

    [Fact]
    public void PlanSize_BoundsOversizedImagesToTheTokenLimit()
    {
        foreach (var (w, h) in new[] { (4000, 4000), (8000, 600), (600, 9000) })
        {
            int tokens = Inkling2ImagePreprocessor.CountTokens(w, h, ImageOverLimit.Downscale);   // refuse is the default since the 2026-11-27 ruling
            Assert.InRange(tokens, 1, Inkling2ImagePreprocessor.MaxTokens);
        }
        // below the limit nothing is resized: 2500 x 2500 is 63 x 63 = 3969 tokens
        Assert.Equal(63 * 63, Inkling2ImagePreprocessor.CountTokens(2500, 2500));
    }

    [Fact]
    public void Normalize_UsesHalfMeanStd_AndPadsAtMinusOneRaw()
    {
        // 2x1 image padded to 40x40: pixel (0,0) = 255 -> +1, pixel (1,0) = 0 -> -1, the padding is (-1 - 127.5) / 127.5 = -1.0078 (the reference's quirk).
        var img = new DecodedImage(2, 1, [255, 255, 255, 0, 0, 0]);
        var buf = new float[40 * 40 * 3];
        var (w, h) = Inkling2ImagePreprocessor.Normalize(img, buf);
        Assert.Equal((40, 40), (w, h));
        Assert.Equal(1f, buf[0]); Assert.Equal(1f, buf[2]);
        Assert.Equal(-1f, buf[3]); Assert.Equal(-1f, buf[5]);
        float pad = (-1f - 127.5f) / 127.5f;
        Assert.Equal(pad, buf[6]);                       // (2, 0)
        Assert.Equal(pad, buf[40 * 3 + 0]);              // (0, 1)
        Assert.NotEqual(-1f, pad);
        // channel order is kept (R, G, B interleaved)
        var rgb = new DecodedImage(1, 1, [255, 0, 51]);
        Inkling2ImagePreprocessor.Normalize(rgb, buf);
        Assert.Equal((255f - 127.5f) / 127.5f, buf[0]); Assert.Equal(-1f, buf[1]); Assert.Equal((51f - 127.5f) / 127.5f, buf[2]);
    }

    // ───────────── decoding ─────────────

    private static byte[] MakePng(int w, int h, byte[] rgb, int ctype = 2, Func<int, int>? filterFor = null)
    {
        int channels = ctype == 6 ? 4 : 3;
        var raw = new List<byte>();
        var prev = new byte[w * channels];
        for (int y = 0; y < h; y++)
        {
            var line = new byte[w * channels];
            for (int x = 0; x < w; x++)
            {
                for (int c = 0; c < 3; c++) line[x * channels + c] = rgb[(y * w + x) * 3 + c];
                if (channels == 4) line[x * 4 + 3] = 200;   // alpha is dropped by the decoder
            }
            int f = filterFor?.Invoke(y) ?? 0;
            raw.Add((byte)f);
            for (int i = 0; i < line.Length; i++)
            {
                int a = i >= channels ? line[i - channels] : 0, b = prev[i], c = i >= channels ? prev[i - channels] : 0;
                int pred = f switch
                {
                    0 => 0, 1 => a, 2 => b, 3 => (a + b) >> 1,
                    _ => PaethRef(a, b, c),
                };
                raw.Add((byte)(line[i] - pred));
            }
            prev = line;
        }
        using var ms = new MemoryStream();
        using (var z = new ZLibStream(ms, CompressionLevel.Fastest, leaveOpen: true)) z.Write(raw.ToArray());
        var idat = ms.ToArray();
        var png = new List<byte> { 0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A };
        void Chunk(string type, byte[] body)
        {
            png.AddRange(BitConverter.GetBytes(System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(body.Length)));
            png.AddRange(System.Text.Encoding.ASCII.GetBytes(type)); png.AddRange(body); png.AddRange(new byte[4]);   // CRC not checked
        }
        var ihdr = new List<byte>();
        ihdr.AddRange(BitConverter.GetBytes(System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(w)));
        ihdr.AddRange(BitConverter.GetBytes(System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(h)));
        ihdr.AddRange(new byte[] { 8, (byte)ctype, 0, 0, 0 });
        Chunk("IHDR", ihdr.ToArray()); Chunk("IDAT", idat); Chunk("IEND", []);
        return png.ToArray();
    }

    private static int PaethRef(int a, int b, int c)
    {
        int p = a + b - c, pa = Math.Abs(p - a), pb = Math.Abs(p - b), pc = Math.Abs(p - c);
        return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
    }

    [Theory]
    [InlineData(2)]
    [InlineData(6)]
    public void Png_AllFiveFilters_AndAlphaDropped_DecodeExactly(int ctype)
    {
        const int w = 7, h = 10;
        var rgb = new byte[w * h * 3];
        new Random(5).NextBytes(rgb);
        var png = MakePng(w, h, rgb, ctype, y => y % 5);
        var img = ImageDecoder.Decode(png);
        Assert.Equal((w, h), (img.Width, img.Height));
        Assert.Equal(rgb, img.Rgb);
    }

    [Fact]
    public void Ppm_And_DataUri_Decode_AndJpegIsRefusedByName()
    {
        var ppm = System.Text.Encoding.ASCII.GetBytes("P6\n# comment\n2 1\n255\n").Concat(new byte[] { 1, 2, 3, 4, 5, 6 }).ToArray();
        var img = ImageDecoder.Decode(ppm);
        Assert.Equal(new byte[] { 1, 2, 3, 4, 5, 6 }, img.Rgb);
        var viaUri = ImageDecoder.DecodeDataUri("data:image/x-portable-pixmap;base64," + Convert.ToBase64String(ppm));
        Assert.Equal(img.Rgb, viaUri.Rgb);
        Assert.Equal(img.ContentHash, viaUri.ContentHash);
        var ex = Assert.Throws<NotSupportedException>(() => ImageDecoder.Decode([0xFF, 0xD8, 0xFF, 0xE0, 0, 0, 0, 0, 0, 0]));
        Assert.Contains("JPEG", ex.Message);
        Assert.Throws<NotSupportedException>(() => ImageDecoder.DecodeDataUri("data:image/png,rawbytes"));
    }

    [Fact]
    public void ContentHash_DistinguishesImagesOfEqualShapeAndShapesOfEqualBytes()
    {
        var a = new DecodedImage(2, 1, [1, 2, 3, 4, 5, 6]);
        var b = new DecodedImage(2, 1, [1, 2, 3, 4, 5, 7]);
        var c = new DecodedImage(1, 2, [1, 2, 3, 4, 5, 6]);
        Assert.NotEqual(a.ContentHash, b.ContentHash);
        Assert.NotEqual(a.ContentHash, c.ContentHash);
    }

    // ───────────── placeholders ─────────────

    [Fact]
    public void Expand_WidensEachPlaceholder_AndReportsStarts()
    {
        var (ids, starts) = ImagePlaceholders.Expand([1, 9, 2, 9, 3], 9, [3, 2]);
        Assert.Equal(new[] { 1, 9, 9, 9, 2, 9, 9, 3 }, ids);
        Assert.Equal(new[] { 1, 5 }, starts);
    }

    [Fact]
    public void Expand_RefusesAMismatchedPlaceholderCount()
    {
        Assert.Throws<ArgumentException>(() => ImagePlaceholders.Expand([1, 9, 2], 9, [1, 1]));   // fewer placeholders than images
        Assert.Throws<ArgumentException>(() => ImagePlaceholders.Expand([1, 9, 9], 9, [1]));      // an unmatched placeholder would be fed as a token
    }

    // ───────────── chat content parts ─────────────

    [Fact]
    public void ChatTemplate_RendersImageParts_AsTheReferenceTemplateDoes()
    {
        var tpl = new JinjaChatTemplate(DotLLM.Tests.Unit.Tokenizers.ChatTemplates.ReferenceRenderCases.Fixture("inkling2-chat-template.jinja"), "", "");
        var msg = new ChatMessage
        {
            Role = "user",
            Content = "Describe this image in one sentence.",
            ContentParts =
            [
                new ChatContentPart { Type = "image_url", ImageUrl = "data:image/png;base64,AAAA" },
                new ChatContentPart { Type = "text", Text = "Describe this image in one sentence." },
            ],
        };
        string r = tpl.Apply([msg], new ChatTemplateOptions { AddGenerationPrompt = true });
        // expected: transformers' own render of the same messages (generate_inkling2_render_cases.py / Fixtures)
        Assert.Equal("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_image|><|unused_200054|><|end_message|>"
                     + "<|message_user|><|content_text|>Describe this image in one sentence.<|end_message|>", r);
        // the text-only message keeps rendering as a plain string
        string plain = tpl.Apply([new ChatMessage { Role = "user", Content = "Hi" }], new ChatTemplateOptions { AddGenerationPrompt = true });
        Assert.DoesNotContain("<|content_image|>", plain);
    }

    [Fact]
    public void MessageContent_ReadsStringOrParts_AndWritesBackTheSameShape()
    {
        var plain = JsonSerializer.Deserialize<ChatMessageDto>("""{"role":"user","content":"hi"}""")!;
        Assert.Equal("hi", plain.Content!.Text);
        Assert.Null(plain.Content.Parts);
        Assert.Contains("\"content\":\"hi\"", JsonSerializer.Serialize(plain));

        var parts = JsonSerializer.Deserialize<ChatMessageDto>(
            """{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"b"}]}""")!;
        Assert.Equal("ab", parts.Content!.Text);
        Assert.Equal(["data:image/png;base64,AA=="], parts.Content.ImageUrls.ToArray());
        string round = JsonSerializer.Serialize(parts);
        Assert.Contains("\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}", round);

        Assert.Throws<JsonException>(() => JsonSerializer.Deserialize<ChatMessageDto>("""{"role":"user","content":[{"type":"input_audio"}]}"""));
        var nul = JsonSerializer.Deserialize<ChatMessageDto>("""{"role":"assistant","content":null}""")!;
        Assert.Null(nul.Content);
    }

    [Fact]
    public void RequestConverter_KeepsTextOnlyArraysAsStrings_AndCarriesImageParts()
    {
        var textOnly = JsonSerializer.Deserialize<ChatMessageDto>("""{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}""")!;
        var withImage = JsonSerializer.Deserialize<ChatMessageDto>(
            """{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"q"}]}""")!;
        var msgs = DotLLM.Server.RequestConverter.ToMessages([textOnly, withImage]);
        Assert.Equal("ab", msgs[0].Content); Assert.Null(msgs[0].ContentParts);
        Assert.Equal("q", msgs[1].Content);
        Assert.Equal(["image_url", "text"], msgs[1].ContentParts!.Select(p => p.Type).ToArray());
        Assert.Equal(["data:image/png;base64,AA=="], DotLLM.Server.RequestConverter.ImageUrls([textOnly, withImage]).ToArray());
    }

    // ───────────── engine hand-off ─────────────

    private sealed class ImageStubModel : IModel, IImageInputModel
    {
        public const int Vocab = 32, HeadDim = 4;
        public readonly List<(int[] Tokens, int[] Positions, ImageSpan[] Spans)> ImageCalls = [];
        public readonly List<IKvCache?> ImageCallKvCaches = [];
        public int PlainForwards;
        public ModelConfig Config { get; } = new()
        {
            VocabSize = Vocab, NumLayers = 1, NumAttentionHeads = 1, NumKvHeads = 1, HiddenSize = 2304, IntermediateSize = 32,
            HeadDim = HeadDim, MaxSequenceLength = 256, Architecture = Architecture.Llama,
        };
        public long ComputeMemoryBytes => 0;
        public void Dispose() { }
        private unsafe ITensor Logits(int rows)
        {
            var t = UnmanagedTensor.Allocate(new TensorShape(rows, Vocab), DType.Float32, -1);
            float* p = (float*)t.DataPointer;
            for (int i = 0; i < rows * Vocab; i++) p[i] = -10f;
            for (int r = 0; r < rows; r++) p[r * Vocab + 5] = 10f;
            return t;
        }
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) { PlainForwards++; Touch(kv, t, p); return Logits(t.Length); }
        public ITensor ForwardWithImages(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IReadOnlyList<ImageSpan> images, IKvCache? kv, bool last)
        {
            ImageCalls.Add((t.ToArray(), p.ToArray(), images.ToArray()));
            ImageCallKvCaches.Add(kv);
            Touch(kv, t, p);   // an external-KV model (the Vulkan Inkling 2 model's Inkling2KvHandle) stores the image rows' K/V through the handle
            return Logits(t.Length);
        }
        private static unsafe void Touch(IKvCache? kv, ReadOnlySpan<int> t, ReadOnlySpan<int> p)
        {
            nuint bytes = (nuint)(t.Length * HeadDim * sizeof(float));
            nint k = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(bytes, 64);
            System.Runtime.InteropServices.NativeMemory.Clear((void*)k, bytes);
            kv!.Update(new TensorRef(t.Length, HeadDim, DType.Float32, -1, k), new TensorRef(t.Length, HeadDim, DType.Float32, -1, k), p, 0);
            System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)k);
        }
    }

    private sealed class WordTokenizer : ITokenizer
    {
        public int[] Encode(string text) => text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
        public string Decode(ReadOnlySpan<int> ids) => string.Join(' ', ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool strip) => Decode(ids);
        public string DecodeToken(int id) => id.ToString();
        public int BosTokenId => 1;
        public int EosTokenId => 2;
        public int VocabSize => ImageStubModel.Vocab;
        public int CountTokens(string text) => Encode(text).Length;
    }

    [Fact]
    public void Generator_WidensPlaceholders_PassesSpansToTheModel_AndRetainsNoPrefix()
    {
        var model = new ImageStubModel();
        using var emb1 = new ImageEmbeddings(2, 1, 8, "h1");    // 2 tokens
        using var emb2 = new ImageEmbeddings(3, 1, 8, "h2");    // 3 tokens
        var prefixCache = new PrefixCache(4);
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size),
            prefixCache: prefixCache);
        var options = new InferenceOptions { MaxTokens = 2, Temperature = 0, Images = [emb1, emb2], ImagePlaceholderTokenId = 9 };
        var r = gen.Generate("3 9 4 9 6", options);
        Assert.Single(model.ImageCalls);
        var call = model.ImageCalls[0];
        Assert.Equal(new[] { 3, 9, 9, 4, 9, 9, 9, 6 }, call.Tokens);
        Assert.Equal(Enumerable.Range(0, 8).ToArray(), call.Positions);
        Assert.Equal([1, 4], call.Spans.Select(s => s.Start).ToArray());
        Assert.Equal([2, 3], call.Spans.Select(s => s.Embeddings.Tokens).ToArray());
        Assert.Equal(8, r.PromptTokenCount);
        // the engine hands the image prefill the KV cache it allocated (review of #2037: ForwardWithImages had no KV parameter, so an external-KV
        // model such as the Vulkan Inkling 2 model could not implement IImageInputModel); the stub stores the rows' K/V through it
        var kv = Assert.Single(model.ImageCallKvCaches);
        Assert.NotNull(kv);
        Assert.IsType<SimpleKvCache>(kv);
        // a second request with the SAME token ids but other images must not reuse anything: both prefill the full prompt through the image path
        using var other = new ImageEmbeddings(2, 1, 8, "other");
        gen.Generate("3 9 4 9 6", new InferenceOptions { MaxTokens = 2, Temperature = 0, Images = [other, emb2], ImagePlaceholderTokenId = 9 });
        Assert.Equal(2, model.ImageCalls.Count);
        Assert.Equal(8, model.ImageCalls[1].Tokens.Length);
        Assert.Equal(0, prefixCache.EntryCount);   // nothing retained: a token-keyed hit would serve another image's KV
    }

    [Fact]
    public void Generator_RefusesImagesWhenTheModelCannotTakeThem_AndOnAPlaceholderCountMismatch()
    {
        var gen = new TextGenerator(new ImageStubModel(), new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size));
        using var emb = new ImageEmbeddings(1, 1, 8, "h");
        Assert.Throws<ArgumentException>(() => gen.Generate("3 4", new InferenceOptions { MaxTokens = 1, Images = [emb], ImagePlaceholderTokenId = 9 }));
        Assert.Throws<ArgumentException>(() => gen.Generate("3 9", new InferenceOptions { MaxTokens = 1, Images = [emb] }));
    }

    /// <summary>
    /// Review finding: the surviving mutant removed the image early return in <c>ResolveKvCache</c>. Nothing could expose it because an image request stores no
    /// prefix, so there was never anything to hit. Here a TEXT request with exactly the widened token ids (the placeholder repeated as plain tokens) is cached
    /// first; an image request with the same ids must still prefill the whole prompt from position 0 (without the early return the prefix cache would serve
    /// the text request's KV, i.e. another input's, and the model would see only the tail), and must leave the cache as it found it.
    /// </summary>
    [Fact]
    public void ImageRequest_NeverHitsAPrefixCachedByATextRequestWithTheSameIds()
    {
        var model = new ImageStubModel();
        var prefixCache = new PrefixCache(4);
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size),
            prefixCache: prefixCache);
        // the text request: the exact ids the image request widens to (2 + 3 image tokens at the placeholder 9)
        gen.Generate("3 9 9 4 9 9 9 6", new InferenceOptions { MaxTokens = 1, Temperature = 0 });
        int entries = prefixCache.EntryCount;
        Assert.True(entries > 0, "the control request must have populated the prefix cache (otherwise the test cannot see a hit)");
        Assert.Empty(model.ImageCalls);

        using var emb1 = new ImageEmbeddings(2, 1, 8, "a");
        using var emb2 = new ImageEmbeddings(3, 1, 8, "b");
        gen.Generate("3 9 4 9 6", new InferenceOptions { MaxTokens = 1, Temperature = 0, Images = [emb1, emb2], ImagePlaceholderTokenId = 9 });
        var call = Assert.Single(model.ImageCalls);
        Assert.Equal(new[] { 3, 9, 9, 4, 9, 9, 9, 6 }, call.Tokens);          // the whole prompt, not a suffix after a cache hit
        Assert.Equal(Enumerable.Range(0, 8).ToArray(), call.Positions);        // from position 0
        Assert.Equal(entries, prefixCache.EntryCount);                          // nothing stored either
    }

    /// <summary>
    /// A second chunked-prefill image test (review: the chunk-relative-index mutant of <c>TryImageRow</c> was killed only by rainbow640). With a chunk size
    /// of 3 the two images straddle several chunk boundaries at different offsets; every chunk must carry contiguous absolute positions and the SAME absolute
    /// spans, so a model indexing image rows by <c>position - span.Start</c> never sees a chunk-relative index. The real CPU model is gated by
    /// <c>ChunkedPrefill_ImageRows_AreChunkSizeInvariant</c> (end-to-end test class).
    /// </summary>
    [Fact]
    public void ChunkedPrefill_PassesContiguousAbsolutePositionsAndTheSameSpansToEveryChunk()
    {
        var model = new ImageStubModel();
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size),
            prefillChunkSize: 3);
        using var emb1 = new ImageEmbeddings(2, 1, 8, "a");     // 2 tokens
        using var emb2 = new ImageEmbeddings(4, 1, 8, "b");     // 4 tokens
        gen.Generate("3 9 4 5 9 6 7", new InferenceOptions { MaxTokens = 1, Temperature = 0, Images = [emb1, emb2], ImagePlaceholderTokenId = 9 });
        // expanded: 3 9 9 4 5 9 9 9 9 6 7 (11 tokens); images at 1..2 and 5..8
        Assert.True(model.ImageCalls.Count >= 4, $"expected the 11-token prompt in chunks of 3, got {model.ImageCalls.Count} call(s)");
        int expectedStart = 0;
        foreach (var call in model.ImageCalls)
        {
            Assert.InRange(call.Tokens.Length, 1, 3);
            Assert.Equal(Enumerable.Range(expectedStart, call.Tokens.Length).ToArray(), call.Positions);
            expectedStart += call.Tokens.Length;
            Assert.Equal([1, 5], call.Spans.Select(s => s.Start).ToArray());     // absolute, identical in every chunk
            Assert.Equal([2, 4], call.Spans.Select(s => s.Embeddings.Tokens).ToArray());
        }
        Assert.Equal(11, expectedStart);
        Assert.Equal(model.ImageCalls.Count, model.ImageCallKvCaches.Count);
        Assert.Single(model.ImageCallKvCaches.Distinct());                        // one KV cache for the whole chunked prefill
    }

    /// <summary>The engine refuses a LoRA adapter together with images (review: the image prefill silently dropped it).</summary>
    [Fact]
    public void Generator_RefusesAnAdapterTogetherWithImages()
    {
        var gen = new TextGenerator(new ImageStubModel(), new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size));
        using var emb = new ImageEmbeddings(1, 1, 8, "h");
        var adapter = new StubAdapter();
        var ex = Assert.ThrowsAny<NotSupportedException>(() => gen.Generate("3 9", new InferenceOptions { MaxTokens = 1, Images = [emb], ImagePlaceholderTokenId = 9 }, adapter: adapter));
        Assert.Contains("LoRA", ex.Message, StringComparison.Ordinal);
        // control: the same request without the adapter runs
        Assert.NotNull(gen.Generate("3 9", new InferenceOptions { MaxTokens = 1, Images = [emb], ImagePlaceholderTokenId = 9 }));
    }

    /// <summary>An image model that applies adapters (<see cref="IImageInputModel.SupportsImageLora"/>): records the adapter every forward received (issue #2097).</summary>
    private sealed class LoraImageStubModel : IModel, IImageInputModel
    {
        private readonly ImageStubModel _inner = new();
        public readonly List<DotLLM.Core.Lora.ILoraAdapter?> ImagePrefillAdapters = [];
        public readonly List<DotLLM.Core.Lora.ILoraAdapter?> DecodeAdapters = [];
        public bool SupportsImageLora => true;
        public bool SupportsRuntimeLora => true;
        public ModelConfig Config => _inner.Config;
        public long ComputeMemoryBytes => 0;
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) { DecodeAdapters.Add(null); return _inner.Forward(t, p, d, kv); }
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, DotLLM.Core.Lora.ILoraAdapter? adapter) { DecodeAdapters.Add(adapter); return _inner.Forward(t, p, d, kv); }
        public ITensor ForwardWithImages(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IReadOnlyList<ImageSpan> images, IKvCache? kv, bool last)
            => throw new InvalidOperationException("the adapter overload must be used for an image prefill that carries an adapter");
        public ITensor ForwardWithImages(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IReadOnlyList<ImageSpan> images, IKvCache? kv, bool last, DotLLM.Core.Lora.ILoraAdapter? adapter)
        {
            ImagePrefillAdapters.Add(adapter);
            return _inner.ForwardWithImages(t, p, d, images, kv, last);
        }
        public void Dispose() { }
    }

    /// <summary>Issue #2097: a model that applies adapters on image prompts receives the request's adapter on the image prefill AND on every decode step after it.</summary>
    [Fact]
    public void Generator_PassesTheAdapterToTheImagePrefillAndTheDecodeAfterIt_WhenTheModelAppliesIt()
    {
        var model = new LoraImageStubModel();
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size));
        using var emb = new ImageEmbeddings(2, 1, 8, "h");
        var adapter = new StubAdapter();
        gen.Generate("3 9 4", new InferenceOptions { MaxTokens = 3, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = 9 }, adapter: adapter);
        Assert.Same(adapter, Assert.Single(model.ImagePrefillAdapters));
        Assert.NotEmpty(model.DecodeAdapters);
        Assert.All(model.DecodeAdapters, a => Assert.Same(adapter, a));
        // control: without an adapter nothing carries one (the assertions above can fail)
        model.ImagePrefillAdapters.Clear(); model.DecodeAdapters.Clear();
        gen.Generate("3 9 4", new InferenceOptions { MaxTokens = 3, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = 9 });
        Assert.Null(Assert.Single(model.ImagePrefillAdapters));
        Assert.All(model.DecodeAdapters, a => Assert.Null(a));
    }

    /// <summary>An image-capable model that also offers MTP (the CPU Inkling 2 model with a DSpark drafter attached, #2039); counts the MTP states the engine opens.</summary>
    private sealed class MtpImageStubModel : IModel, IImageInputModel
    {
        private readonly ImageStubModel _inner = new();
        public int MtpStatesCreated;
        public int ImageCalls => _inner.ImageCalls.Count;
        public ModelConfig Config => _inner.Config;
        public long ComputeMemoryBytes => 0;
        public bool SupportsMtp => true;
        public IMtpState? CreateMtpState() { MtpStatesCreated++; return new StubMtpState(); }
        public IMtpState? CreateMtpState(int maxSequenceLength) => CreateMtpState();
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) => _inner.Forward(t, p, d, kv);
        public ITensor ForwardWithImages(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IReadOnlyList<ImageSpan> images, IKvCache? kv, bool last)
            => _inner.ForwardWithImages(t, p, d, images, kv, last);
        public void Dispose() { }
    }

    private sealed class StubMtpState : IMtpState
    {
        public int CurrentLength => 0;
        public void Rollback(int length) { }
        public ReadOnlySpan<float> CapturedHiddenRows => ReadOnlySpan<float>.Empty;
        public int CapturedRowCount => 0;
        public int HiddenSize => 8;
        public void SeedFromCapturedRow(int rowIndex) { }
        public void Dispose() { }
    }

    /// <summary>
    /// Review of #2057: an image request never speculates (<c>TextGenerator.ShouldUseMtp</c> requires <c>_requestImages is null</c>). The image prefill
    /// goes through <see cref="IImageInputModel.ForwardWithImages"/>, which carries no MTP state, so a DSpark/MTP head opened for it would draft from a
    /// context it never saw. The control arm (the same model, a text request) must open a state, so the image arm's zero can disagree.
    /// Kills: dropping the <c>_requestImages is null</c> condition (the image request then opens a state).
    /// </summary>
    [Fact]
    public void ImageRequest_NeverOpensAnMtpState_WhileATextRequestDoes()
    {
        var model = new MtpImageStubModel();
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size),
            mtpEnabled: true);
        using var emb = new ImageEmbeddings(2, 1, 8, "img");
        gen.Generate("3 9 4", new InferenceOptions { MaxTokens = 1, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = 9 });
        Assert.Equal(1, model.ImageCalls);
        Assert.Equal(0, model.MtpStatesCreated);

        // control: a text-only request on the same generator does open one
        gen.Generate("3 4", new InferenceOptions { MaxTokens = 1, Temperature = 0 });
        Assert.Equal(1, model.MtpStatesCreated);
    }

    /// <summary>
    /// #2447: an image request never runs a draft model, which would prefill the placeholder ids instead of the image. The control arm (a text request on the same generator)
    /// speculates, so the image arm can disagree. Kills: dropping the image condition from <c>TextGenerator.UseDraftSpec</c>.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ImageRequest_NeverUsesADraftModel_WhileATextRequestDoes(bool streaming)
    {
        var model = new RowCountingImageModel();
        var draft = new RowCountingImageModel();
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size), draftModel: draft);
        using var emb = new ImageEmbeddings(2, 1, 8, "img");
        await RunRequest(gen, "3 5 5 9 5 5", new InferenceOptions { MaxTokens = 12, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = 9 }, streaming);
        Assert.Equal(1, model.ImageCalls);
        Assert.Equal(0, model.MultiRowDecodes);
        Assert.Equal(0, draft.PlainCalls);

        await RunRequest(gen, "3 5 5 5 5", new InferenceOptions { MaxTokens = 12, Temperature = 0 }, streaming);
        Assert.True(model.MultiRowDecodes > 0, "the text request never speculated: the image arm above proves nothing");
        Assert.True(draft.PlainCalls > 0);
    }

    /// <summary>Which token-text draft source an image request runs with (#2447).</summary>
    public enum TextDraftSource { PromptLookup, Suffix, PromptLookupBesideADraftModel }

    /// <summary>
    /// #2447: prompt lookup and suffix drafting DO run for an image request, and change nothing but the speed: the tokens equal plain decode's, drafts are accepted, no forward after the
    /// prefill holds a placeholder id, and every such forward starts after the last image row. The generated text repeats the prompt text on both sides of an image (OCR of a table); the
    /// first repeated pair is followed by the image in the prompt, so an index over the raw ids drafts the placeholder. Kills: switching these sources off for images (nothing drafted)
    /// and indexing the placeholder as an ordinary token (a verify forward holds id 9).
    /// </summary>
    [Theory]
    [InlineData(TextDraftSource.PromptLookup, false)]
    [InlineData(TextDraftSource.PromptLookup, true)]
    [InlineData(TextDraftSource.Suffix, false)]
    [InlineData(TextDraftSource.Suffix, true)]
    [InlineData(TextDraftSource.PromptLookupBesideADraftModel, false)]
    public async Task ImageRequest_DraftsFromTokenText_WithPlainDecodesTokens_AndNeverAPlaceholder(TextDraftSource source, bool streaming)
    {
        const int placeholder = 9;
        int[] script = [10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 13, 14, 15, 16, 18, 10, 11, 12, 13, 14];   // 18 where the earlier text had 17: one draft must be rejected
        using var a = new ImageEmbeddings(2, 2, 8, "a");
        using var b = new ImageEmbeddings(3, 1, 8, "b");
        var options = new InferenceOptions { MaxTokens = script.Length, Temperature = 0, Images = [a, b], ImagePlaceholderTokenId = placeholder };
        const string prompt = "3 10 11 9 12 13 14 15 16 9 4";

        var plainModel = new ScriptedImageModel(script);
        var plain = await RunRequest(new TextGenerator(plainModel, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size)), prompt, options, streaming);
        Assert.Equal(0, plain.Timings.SpeculativeDraftTokens);
        Assert.Equal(string.Concat(script), plain.Text.Replace(" ", ""));

        var model = new ScriptedImageModel(script);
        var draft = new RowCountingImageModel();
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size),
            draftModel: source == TextDraftSource.PromptLookupBesideADraftModel ? draft : null,
            promptLookup: source == TextDraftSource.Suffix ? null : new PromptLookupOptions(),
            hybridDrafts: source == TextDraftSource.Suffix ? new HybridDraftOptions(Forced: false, Suffix: true, MinSuffixMatch: 2, WindowTokens: 6) : null);
        var drafted = await RunRequest(gen, prompt, options, streaming);

        Assert.Equal(plain.Text, drafted.Text);
        Assert.True(drafted.Timings.SpeculativeAcceptedTokens > 0, "no draft was accepted: the source is off or useless");
        Assert.True(drafted.Timings.SpeculativeAcceptedTokens < drafted.Timings.SpeculativeDraftTokens, "no draft was rejected: rollback after an image went untested");
        Assert.True(model.Decodes.Count < plainModel.Decodes.Count);
        Assert.Equal(0, draft.PlainCalls);
        Assert.All(model.Decodes, d =>
        {
            Assert.DoesNotContain(placeholder, d.Tokens);
            Assert.True(d.Start >= model.PromptEnd, $"a forward at {d.Start} reaches into the prompt (ends at {model.PromptEnd}), where the image rows are");
        });
    }

    private static async Task<(string Text, InferenceTimings Timings)> RunRequest(TextGenerator gen, string prompt, InferenceOptions o, bool streaming)
    {
        if (!streaming)
        {
            var r = gen.Generate(prompt, o);
            return (r.Text, r.Timings);
        }
        string text = "";
        InferenceTimings timings = default;
        await foreach (var t in gen.GenerateStreamingTokensAsync(prompt, o)) { text += t.Text; timings = t.Timings ?? timings; }
        return (text, timings);
    }

    /// <summary>Continues the prompt with a fixed script. A row predicts the next script token only when its own input token is the script's at that position, so a wrong draft derails its successors.</summary>
    private sealed class ScriptedImageModel(int[] script) : IModel, IImageInputModel
    {
        private readonly ImageStubModel _inner = new();
        public readonly List<(int Start, int[] Tokens)> Decodes = [];
        public int PromptEnd;
        public ModelConfig Config => _inner.Config;
        public long ComputeMemoryBytes => 0;
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv)
        {
            Decodes.Add((p[0], t.ToArray()));
            return Predict(_inner.Forward(t, p, d, kv), t, p);
        }
        public ITensor ForwardWithImages(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IReadOnlyList<ImageSpan> images, IKvCache? kv, bool last)
        {
            PromptEnd = p[^1] + 1;
            return Predict(_inner.ForwardWithImages(t, p, d, images, kv, last), t, p);
        }
        private unsafe ITensor Predict(ITensor logits, ReadOnlySpan<int> t, ReadOnlySpan<int> p)
        {
            float* l = (float*)logits.DataPointer;
            for (int r = 0; r < t.Length; r++)
            {
                int i = p[r] - PromptEnd;   // script index of this row's input; -1 = the last prompt row
                int next = i + 1 < script.Length && (i == -1 || i >= 0 && t[r] == script[i]) ? script[i + 1] : 31;
                for (int v = 0; v < ImageStubModel.Vocab; v++) l[r * ImageStubModel.Vocab + v] = v == next ? 10f : -10f;
            }
            return logits;
        }
        public void Dispose() { }
    }

    private sealed class RowCountingImageModel : IModel, IImageInputModel
    {
        private readonly ImageStubModel _inner = new();
        public int MultiRowDecodes, PlainCalls;
        public int ImageCalls => _inner.ImageCalls.Count;
        public ModelConfig Config => _inner.Config;
        public long ComputeMemoryBytes => 0;
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv)
        {
            PlainCalls++;
            if (t.Length > 1 && p[0] > 0) MultiRowDecodes++;   // a verify forward: several rows after the prefill
            return _inner.Forward(t, p, d, kv);
        }
        public ITensor ForwardWithImages(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IReadOnlyList<ImageSpan> images, IKvCache? kv, bool last)
            => _inner.ForwardWithImages(t, p, d, images, kv, last);
        public void Dispose() { }
    }

    /// <summary>#2447: the CPU-prefill / device-decode strategy takes token ids only, so an image request must not go through it (it would answer from the placeholder rows).</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ImageRequest_SkipsTheHybridPrefillStrategy_WhileATextRequestUsesIt(bool streaming)
    {
        var model = new RowCountingImageModel();
        var prefill = new RowCountingImageModel();
        int handoffs = 0;
        var strategy = new DotLLM.Engine.Strategies.HybridPrefillDecodeStrategy(prefill, model, (src, dst) => { handoffs++; throw new InvalidOperationException("handoff reached"); }, crossoverTokens: 256);
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size), hybridStrategy: strategy);
        using var emb = new ImageEmbeddings(2, 1, 8, "img");
        async Task Run(string prompt, InferenceOptions o)
        {
            if (streaming) await foreach (var _ in gen.GenerateStreamingTokensAsync(prompt, o)) { }
            else gen.Generate(prompt, o);
        }
        await Run("3 9 4", new InferenceOptions { MaxTokens = 2, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = 9 });
        Assert.Equal(1, model.ImageCalls);
        Assert.Equal(0, prefill.PlainCalls);
        Assert.Equal(0, handoffs);

        var ex = await Record.ExceptionAsync(() => Run("3 4", new InferenceOptions { MaxTokens = 2, Temperature = 0 }));   // control: the strategy is live for text
        Assert.Equal("handoff reached", ex?.Message);
        Assert.Equal(1, prefill.PlainCalls);
    }

    /// <summary>An MTP model whose drafter is context-gated (<see cref="IContextGatedMtp"/>, the Vulkan Inkling 2 DSpark host, #2046): records every context it is asked about.</summary>
    private sealed class GatedMtpStubModel(int threshold) : IModel, IImageInputModel, IContextGatedMtp
    {
        private readonly ImageStubModel _inner = new();
        public readonly List<int> Asked = [];
        public int MtpStatesCreated;
        public ModelConfig Config => _inner.Config;
        public long ComputeMemoryBytes => 0;
        public bool SupportsMtp => true;   // true on purpose: an engine that bypasses PrepareMtpFor and reads SupportsMtp speculates below the threshold
        public bool PrepareMtpFor(int contextTokens) { Asked.Add(contextTokens); return contextTokens >= threshold; }
        public IMtpState? CreateMtpState() { MtpStatesCreated++; return new StubMtpState(); }
        public IMtpState? CreateMtpState(int maxSequenceLength) => CreateMtpState();
        public unsafe ITensor ForwardMtp(IMtpState state, int tokenId, int position)
        {
            var t = UnmanagedTensor.Allocate(new TensorShape(1, ImageStubModel.Vocab), DType.Float32, -1);
            float* p = (float*)t.DataPointer;
            for (int i = 0; i < ImageStubModel.Vocab; i++) p[i] = i == 5 ? 10f : -10f;   // drafts the token the trunk predicts
            return t;
        }
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => throw new NotSupportedException();
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) => _inner.Forward(t, p, d, kv);
        public ITensor ForwardWithImages(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IReadOnlyList<ImageSpan> images, IKvCache? kv, bool last)
            => _inner.ForwardWithImages(t, p, d, images, kv, last);
        public void Dispose() { }
    }

    /// <summary>
    /// Review of #2067 (context-threshold attach, #2046): <c>TextGenerator</c> asks a context-gated model per request with prompt tokens + max tokens, speculates only when
    /// it says yes, and never asks for an image request (which cannot speculate, so it must not attach a drafter). The threshold sits strictly between the prompt and
    /// prompt + max tokens, so passing the prompt length alone fails the at-threshold arm.
    /// Kills: reading <c>SupportsMtp</c> instead of <c>PrepareMtpFor</c> (the below arm opens a state); passing the prompt length only (the at arm opens none);
    /// asking before the image check (the image arm records a call).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ContextGatedMtp_IsAskedWithPromptPlusMaxTokens_AndOnlyForTextRequests(bool atThreshold)
    {
        const int maxTokens = 4;
        int promptLen = new TextGenerator(new ImageStubModel(), new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size))
            .Generate("3 4 6", new InferenceOptions { MaxTokens = 1, Temperature = 0 }).PromptTokenCount;
        int threshold = promptLen + maxTokens + (atThreshold ? 0 : 1);
        Assert.True(threshold > promptLen);
        var model = new GatedMtpStubModel(threshold);
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size),
            mtpEnabled: true);

        using var emb = new ImageEmbeddings(2, 1, 8, "img");
        gen.Generate("3 9 4", new InferenceOptions { MaxTokens = maxTokens, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = 9 });
        Assert.Empty(model.Asked);
        Assert.Equal(0, model.MtpStatesCreated);

        gen.Generate("3 4 6", new InferenceOptions { MaxTokens = maxTokens, Temperature = 0 });
        Assert.Equal([promptLen + maxTokens], model.Asked);
        Assert.Equal(atThreshold ? 1 : 0, model.MtpStatesCreated);
    }

    private sealed class StubAdapter : DotLLM.Core.Lora.ILoraAdapter
    {
        public string Name => "stub";
        public int Rank => 1;
        public float Alpha => 1;
        public IReadOnlyList<string> TargetModules => [];
        public DotLLM.Core.Lora.LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, DotLLM.Core.Lora.LoraRegion region = DotLLM.Core.Lora.LoraRegion.Any) => null;
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public void Dispose() { }
    }

    /// <summary>
    /// Review finding: <c>max_tokens</c> clamped to the context left after the images widen the prompt, with a thinking budget. The clamp runs after the
    /// budget raised <c>max_tokens</c> to budget + reserve, bounds that raised value, never goes below 1, and carries the budget through unchanged (as the
    /// text path's context check does). Kills: clamping the raw request value instead of the raised one (then 9,192 would survive), dropping the budget, and
    /// a clamp that can exceed what is left.
    /// </summary>
    [Fact]
    public void ImageClamp_BoundsTheBudgetRaisedMaxTokens_AndKeepsTheBudget()
    {
        using var emb = new ImageEmbeddings(10, 10, 8, "big");                   // 100 tokens: adds 99 positions
        const int ctx = 2000, prompt = 1000;
        int raised = DotLLM.Server.ReasoningSupport.WithAnswerReserve(64, 1000, 8192);   // thinking budget 1000 + reserve 8192
        Assert.Equal(9192, raised);
        var budget = new ThinkingBudget(1000, "<think>", "</think>", true, null);
        var options = new InferenceOptions { MaxTokens = raised, ThinkingBudget = budget };

        var clamped = DotLLM.Server.ImageInput.WithImages(options, [emb], 9, ctx, prompt);
        Assert.Equal(ctx - prompt - 99, clamped.MaxTokens);                         // 901 positions left
        Assert.Same(budget, clamped.ThinkingBudget);
        Assert.Equal(9, clamped.ImagePlaceholderTokenId);
        Assert.Same(emb, Assert.Single(clamped.Images!));

        // plenty of room: the requested (raised) value stays
        Assert.Equal(9192, DotLLM.Server.ImageInput.WithImages(options, [emb], 9, 100_000, prompt).MaxTokens);
        // a smaller request than the room is never raised
        Assert.Equal(50, DotLLM.Server.ImageInput.WithImages(options with { MaxTokens = 50 }, [emb], 9, ctx, prompt).MaxTokens);
        // no room at all: one token, never zero or negative
        Assert.Equal(1, DotLLM.Server.ImageInput.WithImages(options, [emb], 9, prompt + 99, prompt).MaxTokens);
        Assert.Equal(1, DotLLM.Server.ImageInput.WithImages(options, [emb], 9, 10, prompt).MaxTokens);
    }
    /// <summary>
    /// The server's <c>--image-over-limit</c> reaches the encoder it loads (review of #2037). <c>ImageInput</c> builds the encoder from
    /// <see cref="ServerOptions.ImageLimits"/>, caches it, and must rebuild it when the policy changes. A 2600x2600 image (4,225 tokens) is refused under
    /// <c>refuse</c> and planned under <c>downscale</c>; a 10-token budget makes the planned image a context-length refusal, so nothing is encoded.
    /// Kills: <c>ImageInput.Encode</c> not passing the policy to <c>LoadEncoder</c>, and the cached encoder not keyed by the policy.
    /// </summary>
    [SkippableFact]
    public async Task ServerEncode_FollowsTheConfiguredOverLimitPolicy()
    {
        string? mm = Inkling2VisionFixtures.FindMmproj();
        Skip.If(mm is null, "mmproj-Inkling-2-Mini-Q8_0.gguf not in the HF cache");
        string? envMmproj = Environment.GetEnvironmentVariable("DOTLLM_MMPROJ");
        Skip.If(!string.IsNullOrEmpty(envMmproj) && !File.Exists(envMmproj), "DOTLLM_MMPROJ names a missing file");
        string uri = "data:image/png;base64," + Convert.ToBase64String(MakePng(2600, 2600, new byte[2600 * 2600 * 3]));
        using var state = new DotLLM.Server.ServerState
        {
            Options = new DotLLM.Server.ServerOptions { Model = "", ImageLimits = new ImageLimits { OverLimit = ImageOverLimit.Downscale } },
            Model = new ImageStubModel(),
            LoadedModelPath = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(mm!))!, "model-next-to-the-mmproj.gguf"),
        };
        var down = await Assert.ThrowsAsync<DotLLM.Server.ImageInputException>(() => DotLLM.Server.ImageInput.EncodeAsync(state, [uri], 10, default));
        Assert.Equal("context_length_exceeded", down.Code);   // planned within 4,096 tokens: only the budget refuses it

        state.Options = state.Options with { ImageLimits = ImageLimits.Default };   // refuse: the cached downscale encoder must not be reused
        var refused = await Assert.ThrowsAsync<DotLLM.Server.ImageInputException>(() => DotLLM.Server.ImageInput.EncodeAsync(state, [uri], 10, default));
        Assert.NotEqual("context_length_exceeded", refused.Code);
        Assert.Contains("downscale", refused.Message, StringComparison.Ordinal);
    }
}
