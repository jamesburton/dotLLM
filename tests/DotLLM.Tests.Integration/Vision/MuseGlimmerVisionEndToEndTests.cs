using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.Vision;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>Loads the Muse Glimmer 1.5 text model once for the end-to-end image tests (CPU, mmap'd, never copied).</summary>
public sealed class GlimmerTextFixture : IDisposable
{
    private GgufFile? _file;
    private TransformerModel? _model;
    private readonly object _gate = new();

    internal TransformerModel Model(string path)
    {
        lock (_gate)
        {
            if (_model is null)
            {
                _file = GgufFile.Open(path);
                var cfg = GgufModelConfigExtractor.Extract(_file.Metadata);
                _model = TransformerModel.LoadFromGguf(_file, cfg, ThreadingConfig.Auto);
            }
            return _model;
        }
    }

    public void Dispose() { _model?.Dispose(); _file?.Dispose(); }
}

/// <summary>
/// Image prompt end to end on the CPU text host (issue #2439): dotLLM against llama.cpp 79513e8 CPU running the SAME GGUF + mmproj. The oracle records the exact token ids mtmd feeds
/// (chat template rendered once with a pinned date, so tokenizer differences cannot contaminate it), the first generated position's full-vocabulary F32 logits and its greedy
/// continuation. The dotLLM prompt is built from the same ids with the image widened by <see cref="ImagePlaceholders.Expand"/> (start / end tokens included).
/// </summary>
[Trait("Category", "Heavy")]
public sealed class MuseGlimmerVisionEndToEndTests : IClassFixture<GlimmerTextFixture>
{
    private const int Patch = 200092, ImageStart = 200080, ImageEnd = 200081;   // <|patch|>, <|image_start|>, <|image_end|>
    private readonly GlimmerTextFixture _fx;
    private readonly ITestOutputHelper _out;

    public MuseGlimmerVisionEndToEndTests(GlimmerTextFixture fx, ITestOutputHelper output) { _fx = fx; _out = output; }

    internal static string ResolveText()
    {
        var f = TestFixtureResolver.ResolveFile("DOTLLM_GLIMMER_Q4K_GGUF", GlimmerVisionFixtures.Org, GlimmerVisionFixtures.Repo, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        Skip.If(!f.Found, f.SkipMessage("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"));
        return f.Path!;
    }

    internal sealed record E2eOracle(string Name, DecodedImage Image, int[] Before, int[] After, int ImageTokens, int[] Gen, float[] Logits0, int NVocab, float[] Embd);

    /// <summary>The e2e oracle directory: <c>&lt;oracle&gt;/&lt;case&gt;</c> holding meta.txt, logits0.f32, embd.f32 and the image (case = image name, or <c>long</c> for the SWA-ring case).</summary>
    internal static E2eOracle Load(string caseName, string imageName)
    {
        string dir = Path.Combine(GlimmerVisionFixtures.OracleDir, "e2e", caseName);
        Skip.If(!File.Exists(Path.Combine(dir, "meta.txt")) || !File.Exists(Path.Combine(dir, "logits0.f32")),
            $"Muse Glimmer e2e oracle '{caseName}' missing under {dir} (generate it with tools/glimmer-vision-oracle).");
        int[]? before = null, after = null, gen = null; int imageTokens = 0, nVocab = 0;
        foreach (string line in File.ReadAllLines(Path.Combine(dir, "meta.txt")))
        {
            var t = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (t.Length == 0) continue;
            if (t[0] == "text" && t.Length > 2 && !line.StartsWith("text_bytes_hex", StringComparison.Ordinal)) { var ids = t.Skip(2).Select(int.Parse).ToArray(); if (before is null) before = ids; else after = ids; }
            else if (t[0] == "image") imageTokens = int.Parse(t[1]);
            else if (t[0] == "n_vocab") nVocab = int.Parse(t[1]);
            else if (t[0] == "gen") gen = t.Skip(1).Select(int.Parse).ToArray();
        }
        static float[] F32(string p) { var b = File.ReadAllBytes(p); var r = new float[b.Length / 4]; Buffer.BlockCopy(b, 0, r, 0, b.Length); return r; }
        var image = ImageDecoder.Load(Path.Combine(GlimmerVisionFixtures.OracleDir, imageName, "image.png"));
        return new E2eOracle(caseName, image, before!, after!, imageTokens, gen!, F32(Path.Combine(dir, "logits0.f32")), nVocab, F32(Path.Combine(dir, "embd.f32")));
    }

    private static unsafe float[] Row(ITensor t, int row, int vocab)
    {
        var a = new float[vocab];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)row * t.Shape[1], vocab).CopyTo(a);
        return a;
    }

    private static int Argmax(float[] x) { int a = 0; for (int i = 1; i < x.Length; i++) if (x[i] > x[a]) a = i; return a; }

    internal sealed record Result(double Kl, bool SameTop, int[] Generated, int Mismatch, int FirstMismatch);

    /// <summary>
    /// Prefills the image prompt (start/end markers added by the engine's <see cref="ImagePlaceholders.Expand"/>) and decodes greedily for the oracle's length.
    /// <paramref name="chunk"/> splits the prefill so image rows straddle chunk boundaries.
    /// </summary>
    internal Result Run(E2eOracle o, ImageEmbeddings emb, bool boundaries = true, bool bypassNorm = false, int chunk = int.MaxValue)
    {
        var model = _fx.Model(ResolveText());
        model.ImageRowsBypassEmbeddingNormMutant = bypassNorm;
        try
        {
            return RunOn(model, len => new SimpleKvCache(Core.Attention.KvGeometry.FromConfig(model.Config, model.SupportsCompactSlidingKv), len), o, emb, boundaries, chunk);
        }
        finally { model.ImageRowsBypassEmbeddingNormMutant = false; }
    }

    /// <summary>The host-independent body of <see cref="Run"/>, shared with the Vulkan host's tests (#2447). Reads the LAST returned logits row, whatever row count the host returns.</summary>
    internal static Result RunOn<TModel>(TModel model, Func<int, Core.Attention.IKvCache> kvFactory, E2eOracle o, ImageEmbeddings emb, bool boundaries = true, int chunk = int.MaxValue)
        where TModel : Core.Models.IModel, IImageInputModel
    {
        // the oracle's ids are [.. start][image][end ..]; hand the engine ONE placeholder and let it write start / end
        var ids = new List<int>();
        ids.AddRange(o.Before.Take(o.Before.Length - 1));
        Assert.Equal(ImageStart, o.Before[^1]); Assert.Equal(ImageEnd, o.After[0]);
        ids.Add(Patch);
        ids.AddRange(o.After.Skip(1));
        var (prompt, starts) = ImagePlaceholders.Expand(ids.ToArray(), Patch, [emb.Tokens], boundaries ? ImageStart : null, boundaries ? ImageEnd : null);
        if (boundaries) Assert.Equal(o.Before.Concat(Enumerable.Repeat(Patch, emb.Tokens)).Concat(o.After).ToArray(), prompt);
        var spans = new[] { new ImageSpan(starts[0], emb) };
        var cfg = model.Config;
        using var kv = kvFactory(prompt.Length + o.Gen.Length + 8);
        float[] ours = [];
        for (int at = 0; at < prompt.Length; at += chunk)
        {
            int len = Math.Min(chunk, prompt.Length - at);
            using var t = model.ForwardWithImages(prompt.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1, spans, kv, lastTokenLogitsOnly: true);
            if (at + len == prompt.Length) ours = Row(t, t.Shape[0] - 1, cfg.VocabSize);
        }
        var (kl, same) = BonsaiVisionEndToEndTests.FullKl(o.Logits0.AsSpan(0, o.NVocab), ours);
        var gen = new List<int>();
        int mism = 0, first = -1;
        for (int r = 0; r < o.Gen.Length; r++)
        {
            int arg = Argmax(ours);
            gen.Add(arg);
            if (arg != o.Gen[r]) { mism++; if (first < 0) first = r; }
            // teacher-forced over the oracle's continuation, so one early mismatch does not hide the later steps
            using var step = model.Forward([o.Gen[r]], [prompt.Length + r], -1, kv, lastTokenLogitsOnly: true);
            ours = Row(step, step.Shape[0] - 1, cfg.VocabSize);
        }
        return new Result(kl, same, gen.ToArray(), mism, first);
    }

    internal static ImageEmbeddings Encode(DecodedImage image, bool zeroPadding = false)   // oracle comparisons use llama.cpp's clamp unless asked
    {
        using var enc = MuseGlimmerVisionEncoder.Load(GlimmerVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto);
        enc.PosembZeroPadding = zeroPadding;
        return enc.Encode(image);
    }

    internal static ImageEmbeddings OracleEmbeddings(E2eOracle o, ImageEmbeddings shape)
    {
        var e = new ImageEmbeddings(shape.GridWidth, shape.GridHeight, 6656, "oracle:" + o.Name);
        for (int i = 0; i < e.Rows.Length; i++) e.Rows[i] = (Half)o.Embd[i];
        return e;
    }

    /// <summary>
    /// The shipping configuration (default encoder, CPU text model, image start/end written by the engine) against llama.cpp. The oracle's greedy continuation must be reproduced
    /// token for token, teacher-forced; the first-position KL is reported with it.
    /// </summary>
    [SkippableTheory]
    [InlineData("text896x504", "text896x504")]
    [InlineData("shapes640x480", "shapes640x480")]
    [InlineData("bands350x700", "bands350x700")]
    public void ImagePrompt_GreedyText_MatchesLlamaCpp(string caseName, string imageName)
    {
        var o = Load(caseName, imageName);
        using var emb = Encode(o.Image);
        Assert.Equal(o.ImageTokens, emb.Tokens);
        var r = Run(o, emb);
        _out.WriteLine($"{caseName}: first-position KL {r.Kl:E2} top1 {r.SameTop}; greedy mismatches {r.Mismatch}/{o.Gen.Length} (first at {r.FirstMismatch})");
        _out.WriteLine("ours:   " + string.Join(' ', r.Generated));
        _out.WriteLine("oracle: " + string.Join(' ', o.Gen));
        // The tower amplifies one-LSB input noise to 4e-2..1.7e-1 at the projector output (MuseGlimmerVisionParityTests.Report_OneLsbSensitivity), so a teacher-forced step can flip
        // on a near-tie: measured 0 / 1 / 2 of 40 mismatches (first-position KL 3e-7 / 2e-7 / 8e-7). The sharp text-side gate is the oracle-embeddings arm below (0 mismatches).
        // Gate of the shipping arm: KL < 5e-6 (measured max 1.0e-6) kills the bypass-norm mutant (2.2e-5) but NOT the missing-boundary one (3.5e-6): that one, and a bypass, are killed by the
        // required oracle-embeddings gate (OracleEmbeddings_TextSide_Matches: KL < 1e-6 and 0 mismatches), which has no encoder noise in it.
        Assert.True(r.SameTop, "first generated token differs");
        Assert.True(r.Kl < 5e-6, $"first-position KL {r.Kl:E2}");
        Assert.True(r.Mismatch <= 3, $"{r.Mismatch} greedy mismatches (first at {r.FirstMismatch})");
    }

    /// <summary>Text effect of the border convention: the same image encoded with HF zero padding instead of llama.cpp's clamp, against the (clamping) llama.cpp oracle.</summary>
    [SkippableTheory]
    [InlineData("text896x504", "text896x504")]
    [InlineData("shapes640x480", "shapes640x480")]
    [InlineData("bands350x700", "bands350x700")]
    public void Report_PosembZeroPadding_TextEffect(string caseName, string imageName)
    {
        var o = Load(caseName, imageName);
        using var clamp = Encode(o.Image); using var zero = Encode(o.Image, true);
        var a = Run(o, clamp); var b = Run(o, zero);
        _out.WriteLine($"{caseName}: first-position KL vs llama.cpp: clamp {a.Kl:E2} / hf {b.Kl:E2}; greedy mismatches clamp {a.Mismatch} / hf {b.Mismatch} of {o.Gen.Length}");
    }

    /// <summary>The text side in isolation: llama.cpp's F32 image embeddings (as F16 rows) into the dotLLM text model.</summary>
    [SkippableTheory]
    [InlineData("text896x504", "text896x504")]
    [InlineData("shapes640x480", "shapes640x480")]
    
public void OracleEmbeddings_TextSide_Matches(string caseName, string imageName)
    {
        var o = Load(caseName, imageName);
        using var shape = Encode(o.Image);
        using var emb = OracleEmbeddings(o, shape);
        var r = Run(o, emb);
        _out.WriteLine($"{caseName} [oracle embeddings]: first-position KL {r.Kl:E2} top1 {r.SameTop}; greedy mismatches {r.Mismatch}/{o.Gen.Length}");
        Assert.True(OracleGate(r), $"KL {r.Kl:E2}, top1 {r.SameTop}, mismatches {r.Mismatch}");
    }

    /// <summary>The required text-side gate: llama.cpp's own embeddings must reproduce its first-position distribution (KL &lt; 1e-6; measured 6e-8..1.1e-7) and its greedy text exactly.</summary>
    internal static bool OracleGate(Result r) => r.SameTop && r.Kl < 1e-6 && r.Mismatch == 0;

    /// <summary>A prompt past the 2048-position SWA window (image rows then fall out of the local layers' ring but stay visible to the global NoPE layers) and prefilled in uneven chunks.</summary>
    [SkippableTheory]
    [InlineData(int.MaxValue)]
    [InlineData(500)]
    public void LongPrompt_BeyondSwaWindow_MatchesLlamaCpp(int chunk)
    {
        var o = Load("long", "text896x504");
        using var emb = Encode(o.Image);
        var r = Run(o, emb, chunk: chunk);
        int total = o.Before.Length + emb.Tokens + o.After.Length;
        _out.WriteLine($"long ({total} positions, chunk {chunk}): first-position KL {r.Kl:E2} top1 {r.SameTop}; greedy mismatches {r.Mismatch}/{o.Gen.Length}");
        Assert.True(total > 2048, $"prompt of {total} positions does not exceed the SWA window");
        Assert.True(r.SameTop);
        Assert.Equal(0, r.Mismatch);
    }

    /// <summary>Wrong implementations of the injection must trip the end-to-end gate: image rows skipping the embedding RMS norm, and an image run without its start / end tokens.</summary>
    [SkippableTheory]
    [InlineData("bypassNorm")]
    [InlineData("noBoundaries")]
    public void TextSide_Mutants_AreKilled(string mutant)
    {
        var o = Load("text896x504", "text896x504");
        using var shape = Encode(o.Image);
        using var emb = OracleEmbeddings(o, shape);
        var good = Run(o, emb);
        var bad = Run(o, emb, boundaries: mutant != "noBoundaries", bypassNorm: mutant == "bypassNorm");
        _out.WriteLine($"{mutant}: KL {bad.Kl:E2} (correct {good.Kl:E2}), top1 {bad.SameTop}, greedy mismatches {bad.Mismatch}/{o.Gen.Length}");
        Assert.True(OracleGate(good), "the correct implementation fails the oracle-embeddings gate");
        Assert.False(OracleGate(bad), $"mutant {mutant} passed the oracle-embeddings gate");
    }
}
