using DotLLM.Core.Configuration;
using DotLLM.Core.Vision;
using DotLLM.Models.Vision;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>Locations and oracle loading shared by the Muse Glimmer 1.5 vision tests (issue #2439, <c>tools/glimmer-vision-oracle</c>).</summary>
internal static class GlimmerVisionFixtures
{
    internal const string Org = "meta-models", Repo = "Muse-Glimmer-1.5-30B-GGUF", Mmproj = "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";

    /// <summary>The synthetic images of the oracle (no photos): non-square with a partial window row, non-square off-grid, small single-window, tall off-grid.</summary>
    internal static readonly string[] Images = ["gradient336", "shapes640x480", "text896x504", "bands350x700"];

    internal static string OracleDir => Environment.GetEnvironmentVariable("DOTLLM_GLIMMER_VISION_ORACLE_DIR") is { Length: > 0 } d
        ? d
        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "token-oracles", "glimmer-vision");

    internal static string ResolveMmproj()
    {
        var f = TestFixtureResolver.ResolveFile("DOTLLM_GLIMMER_MMPROJ_GGUF", Org, Repo, Mmproj);
        Skip.If(!f.Found, f.SkipMessage(Mmproj));
        return f.Path!;
    }

    internal sealed class Oracle
    {
        public required string Name { get; init; }
        public required DecodedImage Image { get; init; }
        public required string Dir { get; init; }
        public required Dictionary<string, int[]> Index { get; init; }
        public required int ImageTokens { get; init; }

        public float[] Tensor(string name)
        {
            var bytes = File.ReadAllBytes(Path.Combine(Dir, "trace", name + ".f32"));
            var r = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, r, 0, bytes.Length);
            return r;
        }

        public float[] Embd()
        {
            var bytes = File.ReadAllBytes(Path.Combine(Dir, "embd.f32"));
            var r = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, r, 0, bytes.Length);
            return r;
        }
    }

    internal static Oracle LoadOracle(string name)
    {
        string dir = Path.Combine(OracleDir, name);
        Skip.If(!File.Exists(Path.Combine(dir, "meta.txt")) || !File.Exists(Path.Combine(dir, "trace", "index.txt")),
            $"Muse Glimmer vision oracle '{name}' missing under {OracleDir} (generate it with tools/glimmer-vision-oracle).");
        var index = new Dictionary<string, int[]>();
        foreach (string line in File.ReadAllLines(Path.Combine(dir, "trace", "index.txt")))
        {
            var t = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (t.Length != 5) continue;
            index[t[0]] = t.Skip(1).Select(int.Parse).ToArray();
        }
        int tokens = 0;
        foreach (string line in File.ReadAllLines(Path.Combine(dir, "meta.txt")))
            if (line.StartsWith("image ")) tokens = int.Parse(line.Split(' ')[1]);
        return new Oracle { Name = name, Image = ImageDecoder.Load(Path.Combine(dir, "image.png")), Dir = dir, Index = index, ImageTokens = tokens };
    }

    /// <summary>||a - b|| / ||b||.</summary>
    internal static double RelL2(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < b.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-300));
    }
}

/// <summary>
/// CPU vision tower of Muse Glimmer 1.5 against llama.cpp 79513e8 CPU (<c>tools/glimmer-vision-oracle/oracle.c</c>: full tensors of the normalised pixels, the window-permuted
/// per-block hidden states and the projected embeddings), issue #2439.
/// </summary>
[Trait("Category", "Heavy")]
public sealed class MuseGlimmerVisionParityTests
{
    private readonly ITestOutputHelper _out;
    public MuseGlimmerVisionParityTests(ITestOutputHelper output) => _out = output;

    private static readonly string[] Checkpoints = new[] { "patch_embd", "after_posemb", "after_sp_perm", "pre_ln" }
        .Concat(Enumerable.Range(0, 50).Select(i => $"layer_out-{i}")).Concat(new[] { "after_inv_perm", "encoder_out", "projected" }).ToArray();

    /// <summary>Runs the encoder with a trace sink keeping the named checkpoints and returns them, plus the encoder's embeddings.</summary>
    internal static (Dictionary<string, float[]> Trace, ImageEmbeddings Emb, float MaxAbs) Run(string mmproj, GlimmerVisionFixtures.Oracle o, MuseGlimmerVisionMutant mutant = MuseGlimmerVisionMutant.None,
        bool bicubic = false, bool im2colF16 = false)
    {
        im2colF16 |= Environment.GetEnvironmentVariable("GLIMMER_IM2COL_F16") == "1";
        return RunCore(mmproj, o, mutant, bicubic, im2colF16);
    }

    private static (Dictionary<string, float[]> Trace, ImageEmbeddings Emb, float MaxAbs) RunCore(string mmproj, GlimmerVisionFixtures.Oracle o, MuseGlimmerVisionMutant mutant, bool bicubic, bool im2colF16)
    {
        using var enc = MuseGlimmerVisionEncoder.Load(mmproj, ThreadingConfig.Auto);
        enc.Mutant = mutant; enc.BicubicResizeMutant = bicubic; enc.Im2colF16Rounding = im2colF16;
        var keep = new HashSet<string>(Checkpoints);
        var trace = new Dictionary<string, float[]>();
        enc.Trace = (name, data, rows, cols) => { if (keep.Contains(name)) trace[name] = data.ToArray(); };
        var emb = enc.Encode(o.Image);
        return (trace, emb, enc.LastMaxAbsProjected);
    }

    [SkippableTheory]
    [InlineData("gradient336")]
    [InlineData("shapes640x480")]
    [InlineData("text896x504")]
    [InlineData("bands350x700")]
    public void Preprocessing_MatchesLlamaCppInpRaw(string name)
    {
        var o = GlimmerVisionFixtures.LoadOracle(name);
        var raw = o.Tensor("inp_raw");
        int w = o.Index["inp_raw"][0], h = o.Index["inp_raw"][1];
        var (gw, gh) = MuseGlimmerImagePreprocessor.GridSize(o.Image.Width, o.Image.Height, MuseGlimmerImagePreprocessor.DefaultMaxTokens);
        Assert.Equal((w, h), (gw, gh));
        var hwc = new float[w * h * 3];
        MuseGlimmerImagePreprocessor.Normalize(o.Image, MuseGlimmerImagePreprocessor.DefaultMaxTokens, hwc);
        double maxDiff = 0;
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < w * h; i++) maxDiff = Math.Max(maxDiff, Math.Abs(hwc[i * 3 + c] - raw[c * w * h + i]));
        _out.WriteLine($"{name}: {o.Image.Width}x{o.Image.Height} -> {w}x{h}, max |pixel diff| {maxDiff:E3}");
        Assert.True(maxDiff == 0, $"normalised pixels differ from llama.cpp's input tensor by up to {maxDiff} (Lanczos resize / normalisation must be bit-identical)");
    }

    [SkippableTheory]
    [InlineData("gradient336")]
    [InlineData("shapes640x480")]
    [InlineData("text896x504")]
    [InlineData("bands350x700")]
    public void Encoder_MatchesLlamaCpp(string name)
    {
        var mmproj = GlimmerVisionFixtures.ResolveMmproj();
        var o = GlimmerVisionFixtures.LoadOracle(name);
        var (trace, emb, maxAbs) = Run(mmproj, o);
        using var _ = emb;
        Assert.Equal(o.ImageTokens, emb.Tokens);
        Assert.Equal(6656, emb.Dimension);
        var sb = new System.Text.StringBuilder();
        double worst = 0;
        var failures = new List<string>();
        foreach (string cp in Checkpoints)
        {
            if (!trace.TryGetValue(cp, out var mine) || !o.Index.ContainsKey(cp)) { sb.Append($"{cp}: missing; "); continue; }
            double rel = GlimmerVisionFixtures.RelL2(mine, o.Tensor(cp));
            _out.WriteLine($"{name} {cp}: relL2 {rel:E3}");
            if (cp != "patch_embd") worst = Math.Max(worst, rel);
            if (rel >= Gate(cp)) failures.Add($"{cp}: {rel:E3} (gate {Gate(cp)})");
        }
        var proj = o.Embd();
        var mineProj = trace["projected"];
        _out.WriteLine($"{name}: projected relL2 {GlimmerVisionFixtures.RelL2(mineProj, proj):E3}, max|projected| {maxAbs}, F16 round trip relL2 {RoundTripRel(emb, mineProj):E3}");
        Assert.True(failures.Count == 0, $"{name}: " + string.Join("; ", failures));
        Assert.True(maxAbs < 20000f, $"projected max {maxAbs} leaves little F16 head-room");
    }

    private static double RoundTripRel(ImageEmbeddings e, float[] f32)
    {
        var h = new float[f32.Length];
        for (int i = 0; i < h.Length; i++) h[i] = (float)e.Rows[i];
        return GlimmerVisionFixtures.RelL2(h, f32);
    }

    /// <summary>Relative-L2 gate per checkpoint (set from the measured noise floor of the two quantised-activation paths, see the PR table).</summary>
    internal static double Gate(string checkpoint) => checkpoint switch
    {
        "patch_embd" or "after_posemb" or "after_sp_perm" or "pre_ln" => 2e-5,
        "projected" or "encoder_out" or "after_inv_perm" => 0.05,
        _ => 0.03,
    };
}
