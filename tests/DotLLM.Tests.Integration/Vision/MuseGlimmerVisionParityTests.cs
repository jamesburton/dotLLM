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
        bool bicubic = false, bool im2colF16 = true)
    {
        return RunCore(mmproj, o, mutant, bicubic, im2colF16);
    }

    private static (Dictionary<string, float[]> Trace, ImageEmbeddings Emb, float MaxAbs) RunCore(string mmproj, GlimmerVisionFixtures.Oracle o, MuseGlimmerVisionMutant mutant, bool bicubic, bool im2colF16)
    {
        using var enc = MuseGlimmerVisionEncoder.Load(mmproj, ThreadingConfig.Auto);
        enc.Mutant = mutant; enc.BicubicResizeMutant = bicubic; enc.Im2colF16Rounding = im2colF16;
        enc.PosembZeroPadding = false;   // the oracle (llama.cpp) clamps; the default (HF zero padding) is compared separately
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

    /// <summary>
    /// The noise floor of the comparison: the same encoder on the image with ONE source byte changed by 1 LSB. The tower amplifies tiny input differences (massive-activation
    /// tokens from block ~31), so the oracle gap of <see cref="Encoder_MatchesLlamaCpp"/> is only meaningful against this number.
    /// </summary>
    [SkippableTheory]
    [InlineData("gradient336")]
    [InlineData("shapes640x480")]
    [InlineData("text896x504")]
    [InlineData("bands350x700")]
    public void Report_OneLsbSensitivity(string name)
    {
        var mmproj = GlimmerVisionFixtures.ResolveMmproj();
        var o = GlimmerVisionFixtures.LoadOracle(name);
        var (t0, e0, _) = Run(mmproj, o); e0.Dispose();
        var rgb = (byte[])o.Image.Rgb.Clone();
        int at = (o.Image.Width * (o.Image.Height / 2) + o.Image.Width / 2) * 3 + 1;
        rgb[at] = (byte)(rgb[at] == 255 ? 254 : rgb[at] + 1);
        var o2 = new GlimmerVisionFixtures.Oracle { Name = o.Name, Image = new DecodedImage(o.Image.Width, o.Image.Height, rgb), Dir = o.Dir, Index = o.Index, ImageTokens = o.ImageTokens };
        var (t1, e1, _) = Run(mmproj, o2); e1.Dispose();
        foreach (string cp in new[] { "pre_ln", "layer_out-0", "layer_out-24", "layer_out-33", "layer_out-49", "encoder_out", "projected" })
            _out.WriteLine($"{name} 1-LSB {cp}: relL2 {GlimmerVisionFixtures.RelL2(t1[cp], t0[cp]):E3}");
    }

    /// <summary>Checkpoints of <paramref name="trace"/> that exceed their <see cref="Gate"/> against the oracle.</summary>
    private static List<string> Violations(Dictionary<string, float[]> trace, GlimmerVisionFixtures.Oracle o)
    {
        var bad = new List<string>();
        foreach (string cp in Checkpoints)
        {
            if (!trace.TryGetValue(cp, out var mine) || !o.Index.ContainsKey(cp)) continue;
            double rel = GlimmerVisionFixtures.RelL2(mine, o.Tensor(cp));
            if (rel >= Gate(cp)) bad.Add($"{cp}={rel:E2}");
        }
        return bad;
    }

    /// <summary>
    /// Prove the gate can fail: every wrong implementation (one deliberate mutation of the encoder or the preprocessing) must trip at least one checkpoint gate. The first tripped
    /// checkpoint is reported, which shows the gate localises the fault. <c>GeluTanh</c> is NOT here: it survives (its effect is below the tower's activation noise); it is killed
    /// at op level by <c>MuseGlimmerGeluTests</c>. <c>NoPostLn</c> is caught by the encoder's own F16-range guard.
    /// </summary>
    [SkippableTheory]
    [InlineData(MuseGlimmerVisionMutant.NoWindows)]
    [InlineData(MuseGlimmerVisionMutant.GlobalPatternOffByOne)]
    [InlineData(MuseGlimmerVisionMutant.RopeAxesSwapped)]
    [InlineData(MuseGlimmerVisionMutant.PosembTransposed)]
    [InlineData(MuseGlimmerVisionMutant.ShuffleConcat)]
    [InlineData(MuseGlimmerVisionMutant.PatchW0Only)]
    [InlineData(MuseGlimmerVisionMutant.MissingSecondGelu)]
    [InlineData(MuseGlimmerVisionMutant.NoPostLn)]
    [InlineData(MuseGlimmerVisionMutant.RopeNeox)]
    public void Mutant_IsDetected(MuseGlimmerVisionMutant mutant)
    {
        var mmproj = GlimmerVisionFixtures.ResolveMmproj();
        var o = GlimmerVisionFixtures.LoadOracle("shapes640x480");
        Dictionary<string, float[]> trace;
        try { var (t, emb, _) = Run(mmproj, o, mutant); emb.Dispose(); trace = t; }
        catch (InvalidOperationException ex) when (ex.Message.Contains("F16 range"))
        {
            _out.WriteLine($"{mutant}: refused by the encoder's F16 overflow guard ({ex.Message})");   // detected: the encoder itself rejects the output
            return;
        }
        var bad = Violations(trace, o);
        _out.WriteLine($"{mutant}: {bad.Count} checkpoint(s) over gate; first: {(bad.Count > 0 ? bad[0] : "none")}");
        Assert.True(bad.Count > 0, $"mutant {mutant} passed every parity gate");
    }

    [SkippableFact]
    public void Mutant_BicubicResize_IsDetected()
    {
        var mmproj = GlimmerVisionFixtures.ResolveMmproj();
        var o = GlimmerVisionFixtures.LoadOracle("shapes640x480");   // resized 640x480 -> 644x476, so the filter matters
        var (trace, emb, _) = Run(mmproj, o, bicubic: true); emb.Dispose();
        var bad = Violations(trace, o);
        _out.WriteLine($"bicubic: {bad.Count} over gate; first: {(bad.Count > 0 ? bad[0] : "none")}");
        Assert.True(bad.Count > 0, "a bicubic resize passed every parity gate");
    }

    /// <summary>
    /// Per-block error attribution (#2439): every block N runs on llama.cpp's OWN input (its <c>layer_out-(N-1)</c>; <c>pre_ln</c> for block 0) and its output is compared with
    /// llama.cpp's <c>layer_out-N</c>. The printed number is the error that block alone adds. Rounding-level noise shows as a flat series; a bug in one block type (window vs global)
    /// shows as that type standing out.
    /// </summary>
    [SkippableTheory]
    [InlineData("gradient336")]
    [InlineData("shapes640x480")]
    [InlineData("text896x504")]
    [InlineData("bands350x700")]
    public void PerBlock_ErrorOnOracleInput_IsFlat(string name)
    {
        var mmproj = GlimmerVisionFixtures.ResolveMmproj();
        var o = GlimmerVisionFixtures.LoadOracle(name);
        var inputs = new float[50][];
        inputs[0] = o.Tensor("pre_ln");
        for (int i = 1; i < 50; i++) inputs[i] = o.Tensor($"layer_out-{i - 1}");
        using var enc = MuseGlimmerVisionEncoder.Load(mmproj, ThreadingConfig.Auto);
        enc.BlockInputOverride = il => inputs[il];
        enc.PosembZeroPadding = false;
        var mine = new Dictionary<string, float[]>();
        enc.Trace = (n, d, r, c) => { if (n.StartsWith("layer_out-", StringComparison.Ordinal)) mine[n] = d.ToArray(); };
        using var emb = enc.Encode(o.Image);
        double worstWindow = 0, worstGlobal = 0; var sb = new System.Text.StringBuilder();
        for (int il = 0; il < 50; il++)
        {
            double rel = GlimmerVisionFixtures.RelL2(mine[$"layer_out-{il}"], o.Tensor($"layer_out-{il}"));
            bool global = il == 49 || (il + 1) % 4 == 0;
            if (global) worstGlobal = Math.Max(worstGlobal, rel); else worstWindow = Math.Max(worstWindow, rel);
            sb.Append($"{il}{(global ? "g" : "w")}:{rel:E1} ");
        }
        _out.WriteLine($"{name} per-block added error (g = global, w = window): {sb}");
        _out.WriteLine($"{name}: worst window block {worstWindow:E2}, worst global block {worstGlobal:E2}");
        Assert.True(worstWindow < 1e-3 && worstGlobal < 1e-3, $"a block adds more than rounding noise: window {worstWindow:E2}, global {worstGlobal:E2}");
    }

    /// <summary>
    /// Position-table resampling against numpy reproductions of both conventions (<c>tools/glimmer-vision-oracle/hf_posemb.py</c>, written from transformers' <c>vision_utils</c>):
    /// the default (clamp) path equals the clamp golden, and the zero-padding path equals the HF golden, so the switch is a faithful HF reproduction. They differ only on border patches.
    /// </summary>
    [SkippableTheory]
    [InlineData("shapes640x480")]
    [InlineData("text896x504")]
    [InlineData("bands350x700")]
    public void Posemb_BothConventions_MatchNumpyGoldens(string name)
    {
        var mmproj = GlimmerVisionFixtures.ResolveMmproj();
        var o = GlimmerVisionFixtures.LoadOracle(name);
        string hfPath = Path.Combine(o.Dir, "..", $"hf_posemb_{name}.f32"), clPath = Path.Combine(o.Dir, "..", $"clamp_posemb_{name}.f32");
        Skip.If(!File.Exists(hfPath) || !File.Exists(clPath), "numpy position-embedding goldens missing (tools/glimmer-vision-oracle/hf_posemb.py)");
        static float[] F32(string p) { var b = File.ReadAllBytes(p); var r = new float[b.Length / 4]; Buffer.BlockCopy(b, 0, r, 0, b.Length); return r; }
        var hf = F32(hfPath); var cl = F32(clPath);
        foreach (bool zero in new[] { false, true })
        {
            using var enc = MuseGlimmerVisionEncoder.Load(mmproj, ThreadingConfig.Auto);
            enc.PosembZeroPadding = zero;
            float[]? pe = null, ap = null;
            enc.Trace = (n, d, r, c) => { if (n == "patch_embd") pe = d.ToArray(); else if (n == "after_posemb") ap = d.ToArray(); };
            using var emb = enc.Encode(o.Image);
            var diff = new float[pe!.Length];
            for (int i = 0; i < diff.Length; i++) diff[i] = ap![i] - pe[i];
            double toOwn = GlimmerVisionFixtures.RelL2(diff, zero ? hf : cl), toOther = GlimmerVisionFixtures.RelL2(diff, zero ? cl : hf);
            _out.WriteLine($"{name} zeroPadding={zero}: relL2 to its own golden {toOwn:E2}, to the other convention {toOther:E2}");
            Assert.True(toOwn < 1e-5, $"{name} zero={zero}: {toOwn}");
            Assert.True(toOther > 10 * toOwn, "the two conventions are not distinguishable on this image");
        }
    }

    /// <summary>Effect of the border convention on the tower output: projected relL2 between our two modes, and each mode against llama.cpp (which clamps).</summary>
    [SkippableTheory]
    [InlineData("shapes640x480")]
    [InlineData("text896x504")]
    [InlineData("bands350x700")]
    public void Report_PosembZeroPadding_ProjectedEffect(string name)
    {
        var mmproj = GlimmerVisionFixtures.ResolveMmproj();
        var o = GlimmerVisionFixtures.LoadOracle(name);
        var res = new Dictionary<bool, float[]>();
        foreach (bool zero in new[] { false, true })
        {
            using var enc = MuseGlimmerVisionEncoder.Load(mmproj, ThreadingConfig.Auto);
            enc.PosembZeroPadding = zero;
            enc.Trace = (n, d, r, c) => { if (n == "projected") res[zero] = d.ToArray(); };
            using var emb = enc.Encode(o.Image);
        }
        var ora = o.Embd();
        _out.WriteLine($"{name}: projected relL2 hf-vs-clamp (ours) {GlimmerVisionFixtures.RelL2(res[true], res[false]):E2}; vs llama.cpp: clamp {GlimmerVisionFixtures.RelL2(res[false], ora):E2}, hf {GlimmerVisionFixtures.RelL2(res[true], ora):E2}");
    }

    private static double RoundTripRel(ImageEmbeddings e, float[] f32)
    {
        var h = new float[f32.Length];
        for (int i = 0; i < h.Length; i++) h[i] = (float)e.Rows[i];
        return GlimmerVisionFixtures.RelL2(h, f32);
    }

    /// <summary>
    /// Relative-L2 gate per checkpoint. Blocks 0..24 track llama.cpp at 2e-4..3e-3 (the two engines quantise activations to Q8_1 at different reduction orders); from block ~31 the
    /// tower amplifies any perturbation (massive-activation tokens), so the later checkpoints are gated at the measured one-LSB-of-input noise floor
    /// (<see cref="Report_OneLsbSensitivity"/>: encoder_out 5e-2..1.5e-1, projected 4e-2..1.7e-1) with margin. The sharp end-to-end gate is greedy text.
    /// </summary>
    internal static double Gate(string checkpoint)
    {
        if (checkpoint is "patch_embd" or "after_posemb" or "after_sp_perm" or "pre_ln") return 2e-5;
        if (checkpoint.StartsWith("layer_out-", StringComparison.Ordinal))
        {
            int i = int.Parse(checkpoint.AsSpan(10));
            return i <= 24 ? 1e-2 : i <= 30 ? 3e-2 : 0.3;
        }
        return 0.5;   // after_inv_perm, encoder_out, projected
    }
}
