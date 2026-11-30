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

/// <summary>Loads the 27B text model once for the end-to-end image tests (CPU, mmap'd, never copied).</summary>
public sealed class BonsaiTextFixture : IDisposable
{
    private readonly Dictionary<string, (GgufFile File, Qwen3HybridDenseTransformerModel Model)> _models = new();
    private readonly object _gate = new();

    internal Qwen3HybridDenseTransformerModel Model(string path)
    {
        lock (_gate)
        {
            if (!_models.TryGetValue(path, out var m))
            {
                var gguf = GgufFile.Open(path);
                var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
                m = (gguf, Qwen3HybridDenseTransformerModel.LoadFromGguf(gguf, cfg, ThreadingConfig.Auto));
                _models[path] = m;
            }
            return m.Model;
        }
    }

    public void Dispose() { foreach (var m in _models.Values) { m.Model.Dispose(); m.File.Dispose(); } }
}

/// <summary>
/// Image prompt end to end (issue #2073): dotLLM CPU text logits after an image prompt against llama.cpp b12780 CPU (<c>-fa off</c>), teacher-forced over the
/// oracle's own greedy continuation, on the upstream Q2_0 file both engines load. The oracle records the exact token ids mtmd feeds (so tokenizer differences
/// cannot contaminate it) and the full-vocabulary F32 logits of the prompt's last position and of every continuation step.
/// </summary>
[Trait("Category", "Heavy")]
public sealed class BonsaiVisionEndToEndTests : IClassFixture<BonsaiTextFixture>
{
    private const int ImagePad = 248056;   // <|image_pad|>: only the count matters, the embeddings replace it
    private readonly BonsaiTextFixture _fx;
    private readonly ITestOutputHelper _out;

    public BonsaiVisionEndToEndTests(BonsaiTextFixture fx, ITestOutputHelper output) { _fx = fx; _out = output; }

    private static unsafe float[] Row(ITensor t, int row, int vocab)
    {
        var a = new float[vocab];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)row * t.Shape[1], vocab).CopyTo(a);
        return a;
    }

    /// <summary>KL(oracle || ours) over the oracle's vocabulary, in double precision.</summary>
    internal static (double Kl, bool SameTop) FullKl(ReadOnlySpan<float> oracle, ReadOnlySpan<float> ours)
    {
        static double Lse(ReadOnlySpan<float> x, out int arg)
        {
            float max = float.NegativeInfinity; arg = 0;
            for (int i = 0; i < x.Length; i++) if (x[i] > max) { max = x[i]; arg = i; }
            double s = 0;
            for (int i = 0; i < x.Length; i++) s += Math.Exp(x[i] - max);
            return max + Math.Log(s);
        }
        int n = oracle.Length;
        double lo = Lse(oracle, out int ao), lu = Lse(ours[..n], out int au);
        double kl = 0;
        for (int i = 0; i < n; i++)
        {
            double lp = oracle[i] - lo;
            kl += Math.Exp(lp) * (lp - (ours[i] - lu));
        }
        return (kl, ao == au);
    }

    internal sealed record Score(double MeanKl, double MaxKl, int Top1, int Rows, int GreedyMismatch);

    /// <summary>Runs the image prompt (chunked as asked) then teacher-forces the oracle's continuation; returns the logits rows and the greedy mismatches.</summary>
    internal static (float[][] Rows, int Mismatch) RunRows(BonsaiVisionFixtures.Oracle o, Qwen3HybridDenseTransformerModel model, ImageEmbeddings emb, int chunk = int.MaxValue)
    {
        var prompt = o.Before.Concat(Enumerable.Repeat(ImagePad, emb.Tokens)).Concat(o.After).ToArray();
        var spans = new[] { new ImageSpan(o.Before.Length, emb) };
        var cfg = model.Config;
        model.ResetSequenceState();   // the model owns its GDN / conv state: a new sequence must clear the previous run's (the engine does the same)
        using var kv = new SimpleKvCache(model.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, prompt.Length + o.Gen.Length + 8);
        int V = o.NVocab, mism = 0;
        float[] ours = [];
        for (int at = 0; at < prompt.Length; at += chunk)
        {
            int len = Math.Min(chunk, prompt.Length - at);
            using var t = model.ForwardWithImages(prompt.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1, spans, kv, lastTokenLogitsOnly: true);
            if (at + len == prompt.Length) ours = Row(t, 0, cfg.VocabSize);
        }
        var rows = new List<float[]>();
        for (int r = 0; r < o.Gen.Length + 1; r++)
        {
            rows.Add(ours);
            if (r < o.Gen.Length)
            {
                int arg = 0; for (int i = 1; i < V; i++) if (ours[i] > ours[arg]) arg = i;
                if (arg != o.Gen[r]) mism++;
                using var step = model.Forward([o.Gen[r]], [prompt.Length + r], -1, kv, lastTokenLogitsOnly: true);
                ours = Row(step, 0, cfg.VocabSize);
            }
        }
        return ([.. rows], mism);
    }

    internal static Score ScoreRows(BonsaiVisionFixtures.Oracle o, float[][] rows, int mism)
    {
        int V = o.NVocab;
        double sum = 0, max = 0; int top = 0;
        for (int r = 0; r < rows.Length; r++)
        {
            var (kl, same) = FullKl(o.Logits.AsSpan(r * V, V), rows[r]);
            sum += kl; max = Math.Max(max, kl); if (same) top++;
        }
        return new Score(sum / rows.Length, max, top, rows.Length, mism);
    }

    private Qwen3HybridDenseTransformerModel Model() => _fx.Model(BonsaiVisionFixtures.ResolveTextQ2_0());

    /// <summary>
    /// Mean-KL bound of the text side on llama.cpp's own embeddings, per image: about 5x each image's measured floor (1.3e-4 / 7.2e-5 / 1.9e-5). One bound for the shipping
    /// gate AND the mutant test, so a mutant that passes the mutant test's bound passes the shipping gate too and vice versa.
    /// </summary>
    internal static double TextSideBound(string name) => name switch { "news640x488" => 1e-4, "news488x640" => 2e-4, "news1280x960" => 1e-4, "news224x168" => 4e-4, _ => 6e-4 };

    private static ImageEmbeddings OracleEmbeddings(BonsaiVisionFixtures.Oracle o)
    {
        var (w, h) = QwenVlImagePreprocessor.PlanSize(o.Image.Width, o.Image.Height);
        var e = new ImageEmbeddings(w / 32, h / 32, 5120, "oracle:" + o.Name);
        for (int i = 0; i < e.Rows.Length; i++) e.Rows[i] = (Half)o.Embd[i];
        return e;
    }

    /// <summary>
    /// The shipping configuration (default encoder, CPU text model) against llama.cpp, teacher-forced over the oracle continuation. Zero greedy mismatches over the
    /// 24 teacher-forced steps is the same statement as the free-running greedy caption being token-identical to the oracle one. Measured (2026-11-28): mean KL
    /// 4.2e-4 / 9.7e-4 / 2.4e-3, max KL 2.5e-3 / 8.5e-3 / 3.9e-2, top-1 25/25 on all three.
    /// </summary>
    [SkippableTheory]
    [InlineData("rainbow80")]
    [InlineData("news224x168")]
    [InlineData("news640x488")]
    [InlineData("news488x640")]
    [InlineData("news1280x960")]
    public void ImagePrompt_Logits_MatchLlamaCpp(string name)
    {
        var o = BonsaiVisionFixtures.LoadOracle(name);
        var model = Model();
        using var enc = QwenVlVisionEncoder.Load(BonsaiVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto);
        using var emb = enc.Encode(o.Image);
        Assert.Equal(o.ImageTokens, emb.Tokens);
        var (rows, mism) = RunRows(o, model, emb);
        var s = ScoreRows(o, rows, mism);
        _out.WriteLine($"{name} [default encoder, embd={enc.EmbedPrecision}]: mean KL {s.MeanKl:E2} max {s.MaxKl:E2} top1 {s.Top1}/{s.Rows} greedy mismatches {s.GreedyMismatch}/{o.Gen.Length}");
        Assert.True(s.MeanKl < 5e-3, $"mean KL {s.MeanKl:E2}");
        Assert.Equal(s.Rows, s.Top1);
        Assert.Equal(0, s.GreedyMismatch);
    }

    /// <summary>
    /// The text side in isolation: llama.cpp F32 image embeddings (as F16 rows) into the dotLLM text model. Measured: mean KL 1.9e-5 / 1.3e-4 / 7e-5 on a 20x15,
    /// 3x3 and 7x5 grid; the text-only floor of this model pair is 1.2e-3 (docs/SUPPORTED_MODELS.md), so this is below it. A wrong M-RoPE position, a wrong rope
    /// delta or a missing injection moves it by orders of magnitude (see Text_Mutants_AreKilled).
    /// </summary>
    [SkippableTheory]
    [InlineData("rainbow80")]
    [InlineData("news224x168")]
    [InlineData("news640x488")]
    [InlineData("news488x640")]
    [InlineData("news1280x960")]
    public void OracleEmbeddings_TextSide_IsAtTheFloor(string name)
    {
        var o = BonsaiVisionFixtures.LoadOracle(name);
        using var emb = OracleEmbeddings(o);
        var (rows, mism) = RunRows(o, Model(), emb);
        var s = ScoreRows(o, rows, mism);
        _out.WriteLine($"{name} [oracle embeddings]: mean KL {s.MeanKl:E2} max {s.MaxKl:E2} top1 {s.Top1}/{s.Rows} greedy mismatches {s.GreedyMismatch}/{o.Gen.Length}");
        Assert.True(s.MeanKl < TextSideBound(name), $"mean KL {s.MeanKl:E2} (bound {TextSideBound(name):E1})");
        Assert.True(s.Top1 >= s.Rows - 1, $"top-1 {s.Top1}/{s.Rows}");
    }

    /// <summary>Prefill in chunks (image rows straddling the chunk boundaries) gives the same final logits as one pass: the M-RoPE positions come from the absolute spans, not the chunk.</summary>
    [SkippableTheory]
    [InlineData(7)]
    [InlineData(20)]
    public void ChunkedPrefill_ImageLogits_AreChunkSizeInvariant(int chunk)
    {
        var o = BonsaiVisionFixtures.LoadOracle("news224x168");
        using var emb = OracleEmbeddings(o);
        var model = Model();
        var (single, _) = RunRows(o, model, emb);
        var (chunked, _) = RunRows(o, model, emb, chunk);
        var (kl, same) = FullKl(single[0], chunked[0]);
        _out.WriteLine($"chunk {chunk}: KL(single || chunked) at the prompt last row {kl:E2}, same top-1 {same}");
        Assert.True(same);
        Assert.True(kl < 1e-4, $"KL {kl:E2}");
    }

    /// <summary>
    /// A text-only prompt on the cache an image prompt used (positions restart at 0) must not inherit the image prompt rope delta. Kills: the delta not cleared at slot 0.
    /// </summary>
    [SkippableFact]
    public void TextOnlyAfterAnImage_DoesNotInheritTheRopeDelta()
    {
        var o = BonsaiVisionFixtures.LoadOracle("news224x168");
        using var emb = OracleEmbeddings(o);
        var model = Model();
        var cfg = model.Config;
        int[] text = o.Before.Concat(o.After).ToArray();
        int[] pos = Enumerable.Range(0, text.Length).ToArray();
        float[] Run(SimpleKvCache kv)
        {
            model.ResetSequenceState();
            using var t = model.Forward(text, pos, -1, kv, lastTokenLogitsOnly: true);
            return Row(t, 0, cfg.VocabSize);
        }
        using var fresh = new SimpleKvCache(model.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, 256);
        var expected = Run(fresh);
        using var reused = new SimpleKvCache(model.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, 256);
        RunImageOn(o, model, emb, reused);
        Assert.Equal(28, model.RopeDeltaFor(reused));   // 35 tokens on a 7x5 grid: 35 - 7
        reused.Rollback(0);
        var got = Run(reused);
        Assert.Equal(0, model.RopeDeltaFor(reused));   // THE assertion that kills "delta not cleared at slot 0"
        var (kl, same) = FullKl(expected, got);
        Assert.True(same);
        // This KL check cannot fail for that mutant: a uniform shift of every position preserves RoPE scores, so a stale delta on a text-only prompt gives the same logits.
        Assert.True(kl < 1e-6, $"KL {kl:E2}");
    }

    /// <summary>
    /// Slot-scoped delta: after the cache is rolled back below the image, text fed at the slot where the image used to start must rotate at its slot (no delta), and a slot
    /// after the image end still gets the image's delta. A sequence-wide delta (the first implementation) applies 28 to the rolled-back slot. Kills: a delta that is not
    /// scoped to the slots after the image.
    /// </summary>
    [SkippableFact]
    public void Rollback_BelowTheImage_DropsItsDelta_AndSlotsAfterItKeepIt()
    {
        var o = BonsaiVisionFixtures.LoadOracle("news224x168");
        using var emb = OracleEmbeddings(o);
        var model = Model();
        var cfg = model.Config;
        using var kv = new SimpleKvCache(model.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, 256);
        RunImageOn(o, model, emb, kv);
        int start = o.Before.Length, end = start + emb.Tokens;     // image slots [4, 39), delta 35 - 7 = 28
        Assert.Equal(28, model.RopeDeltaFor(kv));
        Assert.Equal(end + 3 - 28, model.LogicalPositionFor(kv, end + 3));   // after the image: shifted back
        Assert.Equal(start - 1, model.LogicalPositionFor(kv, start - 1));    // before it: its own slot
        kv.Rollback(start - 1);
        // a forward at the rolled-back slot drops the image: nothing shifts that slot, and the delta is gone
        using (model.Forward([o.Before[^1]], [start - 1], -1, kv, lastTokenLogitsOnly: true)) { }
        Assert.Equal(start - 1, model.LogicalPositionFor(kv, start - 1));
        Assert.Equal(0, model.RopeDeltaFor(kv));
        Assert.Equal(end + 3, model.LogicalPositionFor(kv, end + 3));
    }

    /// <summary>
    /// A projector of another model (the Inkling 2 mmproj is 2304 wide, this model's hidden size is 5120) is refused with a clear message when the encoder is loaded for the model,
    /// not later inside the forward pass; the right projector passes the same check.
    /// </summary>
    [SkippableFact]
    public void ProjectorOfAnotherModel_IsRefusedAtAdmission()
    {
        var model = Model();
        var other = TestFixtureResolver.ResolveFile("DOTLLM_INKLING2_MMPROJ_GGUF", "ggml-org", "Inkling-2-Mini-GGUF", "mmproj-Inkling-2-Mini-Q8_0.gguf");
        Skip.If(!other.Found, other.SkipMessage("mmproj-Inkling-2-Mini-Q8_0.gguf"));
        var ex = Assert.Throws<NotSupportedException>(() => VisionSupport.LoadEncoderForChecked(model, other.Path!, ThreadingConfig.Auto));
        Assert.Contains("2304", ex.Message, StringComparison.Ordinal);
        Assert.Contains("5120", ex.Message, StringComparison.Ordinal);
        using var right = VisionSupport.LoadEncoderForChecked(model, BonsaiVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto);
        Assert.Equal(5120, right.EmbeddingDimension);
    }

    private static void RunImageOn(BonsaiVisionFixtures.Oracle o, Qwen3HybridDenseTransformerModel model, ImageEmbeddings emb, SimpleKvCache kv)
    {
        var prompt = o.Before.Concat(Enumerable.Repeat(ImagePad, emb.Tokens)).Concat(o.After).ToArray();
        model.ResetSequenceState();
        using var t = model.ForwardWithImages(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, [new ImageSpan(o.Before.Length, emb)], kv, lastTokenLogitsOnly: true);
    }

    /// <summary>
    /// Prove-the-test-can-fail for the text side (news640x488, a non-square 20x15 grid, oracle embeddings; the unmutated run is at KL 1.9e-5): every wrong M-RoPE
    /// variant must move the KL at least 5x above the floor (the weakest, NoDelta, does so by 12x). A square grid could not tell y from x.
    /// </summary>
    [SkippableTheory]
    [InlineData("NoInject")]
    [InlineData("PlainRope")]
    [InlineData("NoDelta")]
    [InlineData("SwapYx")]
    [InlineData("SectionedRope")]
    public void Text_Mutants_AreKilled(string mutantName)
    {
        var o = BonsaiVisionFixtures.LoadOracle("news640x488");
        using var emb = OracleEmbeddings(o);
        var model = Model();
        model.Mutant = Enum.Parse<Qwen3HybridDenseTransformerModel.VisionMutant>(mutantName);
        try
        {
            var (rows, mism) = RunRows(o, model, emb);
            var s = ScoreRows(o, rows, mism);
            _out.WriteLine($"{mutantName}: mean KL {s.MeanKl:E2} max {s.MaxKl:E2} top1 {s.Top1}/{s.Rows} greedy mismatches {s.GreedyMismatch}/{o.Gen.Length}");
            // Measured: NoInject 1.1 (13 greedy mismatches), SectionedRope 3.3e-3, SwapYx 2.3e-3, PlainRope 1.9e-3, NoDelta 2.3e-4 (all four with 0 greedy mismatches of 24: only the
            // missing injection trips the zero-mismatch check; the other four are visible in KL alone). The same bound as the shipping text-side gate.
            Assert.True(s.MeanKl > TextSideBound("news640x488"), $"mutant {mutantName} stayed at mean KL {s.MeanKl:E2}");
        }
        finally { model.Mutant = Qwen3HybridDenseTransformerModel.VisionMutant.None; }
    }

    /// <summary>
    /// The shipped PQ2_0 file (PrismML's Hadamard-folded ternary format, the file the issue names) fed the oracle's image embeddings, scored against the
    /// llama.cpp oracle that ran on the upstream Q2_0 file of the same model: both carry <c>prism.hadamard.*</c>, the image rows are primal-basis embeddings and
    /// bypass the rotation on both. The text-only gap between the two files is KL 1.3e-3 (docs/SUPPORTED_MODELS.md, #2072/#2074).
    /// </summary>
    [SkippableTheory]
    [InlineData("news640x488")]
    [InlineData("news224x168")]
    public void Pq2_0_File_WithOracleEmbeddings_MatchesTheQ2_0Oracle(string name)
    {
        var o = BonsaiVisionFixtures.LoadOracle(name);
        var model = _fx.Model(BonsaiVisionFixtures.ResolveTextPq2_0());
        using var oracleEmb = new ImageEmbeddings(Grid(o).Gw, Grid(o).Gh, 5120, "oracle");
        for (int i = 0; i < oracleEmb.Rows.Length; i++) oracleEmb.Rows[i] = (Half)o.Embd[i];
        var (rows, mism) = RunRows(o, model, oracleEmb);
        var s = ScoreRows(o, rows, mism);
        _out.WriteLine($"{name} [PQ2_0 file, oracle embeddings]: mean KL {s.MeanKl:E2} max {s.MaxKl:E2} top1 {s.Top1}/{s.Rows} greedy mismatches {s.GreedyMismatch}/{o.Gen.Length}");
        Assert.True(s.MeanKl < 1e-2, $"mean KL {s.MeanKl:E2}");
    }

    private static (int Gw, int Gh) Grid(BonsaiVisionFixtures.Oracle o)
    {
        var (w, h) = QwenVlImagePreprocessor.PlanSize(o.Image.Width, o.Image.Height);
        return (w / 32, h / 32);
    }
}
