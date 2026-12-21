using System.Text;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Vision;
using DotLLM.Models.Architectures;
using DotLLM.Models.Vision;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>
/// Vision-tower / projector LoRA of Muse Glimmer 1.5 (issue #2439). A synthetic PEFT adapter in the HF module names of <c>modeling_muse_glimmer.py</c> (one site at a time) is loaded through
/// <see cref="PeftAdapterLoader"/> and applied by the encoder's factored path; the result must equal the base tower with the dense delta <c>scale * B * A</c> merged into that linear (the
/// base weights are Q4_1 / Q8_0 / BF16, so the merge is applied as a dense delta GEMM in double; <see cref="MuseGlimmerVisionEncoder.MergedDelta"/>). The expected delta is built here from the raw
/// PEFT tensors, independently of the loader.
/// </summary>
[Trait("Category", "Heavy")]
public sealed class MuseGlimmerVisionLoraTests
{
    private const int Rank = 2, Hidden = 1536, Ff = 8960, ProjIn = 6144, ProjHidden = 4096, TextHidden = 6656, PatchIn = 588;
    private const float Alpha = 4f;   // scale = alpha / rank = 2
    private readonly ITestOutputHelper _out;
    public MuseGlimmerVisionLoraTests(ITestOutputHelper output) => _out = output;

    // ─── a minimal safetensors writer (8-byte header length, JSON header, raw F32 data) ───

    internal sealed record T(string Name, int[] Shape, float[] Data);

    internal static string WriteAdapter(IReadOnlyList<T> tensors, bool dora = false)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"dotllm-glimmer-lora-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new
        {
            peft_type = "LORA", r = Rank, lora_alpha = (int)Alpha, target_modules = new[] { "q_proj" }, lora_dropout = 0.0, bias = "none", task_type = "CAUSAL_LM",
            use_rslora = false, use_dora = dora,
        }));
        var header = new Dictionary<string, object>();
        long off = 0;
        foreach (var t in tensors)
        {
            long bytes = (long)t.Data.Length * 4;
            header[t.Name] = new { dtype = "F32", shape = t.Shape, data_offsets = new[] { off, off + bytes } };
            off += bytes;
        }
        string json = JsonSerializer.Serialize(header);
        json = json.PadRight(json.Length + (8 - json.Length % 8) % 8);
        using var fs = File.Create(Path.Combine(dir, "adapter_model.safetensors"));
        fs.Write(BitConverter.GetBytes((long)Encoding.UTF8.GetByteCount(json)));
        fs.Write(Encoding.UTF8.GetBytes(json));
        foreach (var t in tensors) { var b = new byte[t.Data.Length * 4]; Buffer.BlockCopy(t.Data, 0, b, 0, b.Length); fs.Write(b); }
        return dir;
    }

    private static float[] Rand(int n, int seed, float amp)
    {
        var r = new Random(seed); var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)((r.NextDouble() * 2 - 1) * amp);
        return a;
    }

    /// <summary>One site: its HF module path, the PEFT A [r, in], B [out, r], and the encoder's (index, site, in, out).</summary>
    internal sealed record Site(string Module, int Index, string Name, int In, int Out, int PeftIn);

    internal static IEnumerable<Site> Sites()
    {
        yield return new("model.vision_tower.patch_embedder.patch_embedding", 0, VisionLoraSites.PatchEmbd, PatchIn, Hidden, 2 * PatchIn);
        foreach (int b in new[] { 0, 3, 17, 49 })
        {
            string p = $"model.vision_tower.layers.{b}.";
            yield return new(p + "attn.q_proj", b, VisionLoraSites.AttnQ, Hidden, Hidden, Hidden);
            yield return new(p + "attn.k_proj", b, VisionLoraSites.AttnK, Hidden, Hidden, Hidden);
            yield return new(p + "attn.v_proj", b, VisionLoraSites.AttnV, Hidden, Hidden, Hidden);
            yield return new(p + "attn.proj", b, VisionLoraSites.AttnOut, Hidden, Hidden, Hidden);
            yield return new(p + "mlp.fc1", b, VisionLoraSites.FfnUp, Hidden, Ff, Hidden);
            yield return new(p + "mlp.fc2", b, VisionLoraSites.FfnDown, Ff, Hidden, Ff);
        }
        yield return new("model.vision_adapter.fc1", 0, VisionLoraSites.Mm0, ProjIn, ProjHidden, ProjIn);
        yield return new("model.vision_adapter.fc2", 0, VisionLoraSites.Mm1, ProjHidden, ProjHidden, ProjHidden);
        yield return new("model.vision_projection", 0, VisionLoraSites.Mm2, ProjHidden, TextHidden, ProjHidden);
    }

    internal static (T A, T B, float[] Delta) Build(Site s, int seed, float bAmp = 0.05f)
    {
        var a = Rand(Rank * s.PeftIn, seed, 1f / MathF.Sqrt(s.PeftIn) * 3);
        var b = Rand(s.Out * Rank, seed + 1, bAmp);
        float scale = Alpha / Rank;
        var delta = new float[(long)s.Out * s.In];
        for (int o = 0; o < s.Out; o++)
            for (int i = 0; i < s.In; i++)
            {
                double acc = 0;
                for (int r = 0; r < Rank; r++)
                {
                    double ai = a[r * s.PeftIn + i];
                    if (s.PeftIn != s.In) ai += a[r * s.PeftIn + PatchIn + i];   // HF patch Linear over [t][c][ky][kx]: a still image feeds both temporal taps the same frame
                    acc += b[o * Rank + r] * ai;
                }
                delta[(long)o * s.In + i] = (float)(scale * acc);
            }
        return (new T(s.Module + ".lora_A.weight", [Rank, s.PeftIn], a), new T(s.Module + ".lora_B.weight", [s.Out, Rank], b), delta);
    }

    internal static DecodedImage TestImage()
    {
        const int W = 112, H = 84;
        var rgb = new byte[W * H * 3];
        var r = new Random(7);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
            {
                int i = (y * W + x) * 3;
                rgb[i] = (byte)(x * 2 + r.Next(16)); rgb[i + 1] = (byte)(y * 3 + r.Next(16)); rgb[i + 2] = (byte)(((x / 14 + y / 14) & 1) * 180 + r.Next(40));
            }
        return new DecodedImage(W, H, rgb);
    }

    /// <summary>All traces of the last <see cref="Project"/> run (patch_embd, layer_out-N, projected).</summary>
    private static Dictionary<string, float[]> _last = new();

    private static float[] Project(MuseGlimmerVisionEncoder enc, DecodedImage img, ILoraAdapter? adapter)
    {
        var t = new Dictionary<string, float[]>();
        enc.Trace = (n, d, r, c) => { if (n is "projected" or "patch_embd" || n.StartsWith("layer_out-", StringComparison.Ordinal)) t[n] = d.ToArray(); };
        using var e = enc.Encode(img, adapter);
        _last = t;
        return t["projected"];
    }

    /// <summary>
    /// The checkpoint a site's delta is judged at: the tower amplifies rounding-level differences by up to ~5000x from block 0 to the projector (a 2e-5 gap after block 0 becomes 0.1 at the
    /// output, see Report_OneLsbSensitivity), so comparing factored with merged at the end would measure amplification. The first checkpoint at or after the site is the exact comparison.
    /// </summary>
    internal static string Checkpoint(Site s) => s.Name == VisionLoraSites.PatchEmbd ? "patch_embd"
        : VisionLoraSites.IsBlockSite(s.Name) ? $"layer_out-{s.Index}" : "projected";

    [SkippableFact]
    public void EverySite_FactoredPeftLora_EqualsMergedDelta()
    {
        var mmproj = GlimmerVisionFixtures.ResolveMmproj();
        var img = TestImage();
        using var enc = MuseGlimmerVisionEncoder.Load(mmproj, ThreadingConfig.Auto);
        Project(enc, img, null);
        var baseTrace = _last;
        int seed = 100, n = 0;
        foreach (var s in Sites())
        {
            var (a, b, delta) = Build(s, seed += 10);
            string dir = WriteAdapter([a, b]);
            try
            {
                using var adapter = PeftAdapterLoader.LoadFromDirectory("glimmer-test", dir);
                var visionSites = adapter.EnumerateVisionWeights().Select(e => (e.Index, e.Site)).ToArray();
                Assert.Equal([(s.Index, s.Name)], visionSites);   // exactly the expected site, nothing else, nothing dropped
                Project(enc, img, adapter);
                var factoredTrace = _last;
                enc.MergedDelta = (i, site) => i == s.Index && site == s.Name ? delta : null;
                Project(enc, img, null);
                var mergedTrace = _last;
                enc.MergedDelta = null;
                string cp = Checkpoint(s);
                double gap = GlimmerVisionFixtures.RelL2(factoredTrace[cp], mergedTrace[cp]), effect = GlimmerVisionFixtures.RelL2(factoredTrace[cp], baseTrace[cp]);
                _out.WriteLine($"{s.Module} @ {cp}: factored vs merged relL2 {gap:E2}; adapter effect vs base {effect:E2}");
                Assert.True(effect > 1e-4, $"{s.Module}: the adapter had no visible effect ({effect:E2})");
                Assert.True(gap < Math.Max(1e-5, effect * 1e-3), $"{s.Module}: factored LoRA differs from merged weights by {gap:E2} (effect {effect:E2})");
                n++;
            }
            finally { Directory.Delete(dir, true); }
        }
        Assert.Equal(Sites().Count(), n);
    }

    /// <summary>Wrong implementations must trip the gate above: a layer-shifted application, and skipped tower / projector / patch sites.</summary>
    [SkippableTheory]
    [InlineData(VisionLoraMutant.WrongLayer, "layers.3.attn.q_proj")]
    [InlineData(VisionLoraMutant.SkipTowerBlocks, "layers.3.attn.q_proj")]
    [InlineData(VisionLoraMutant.SkipProjector, "vision_projection")]
    [InlineData(VisionLoraMutant.SkipPatchEmbedding, "patch_embedding")]
    public void LoraMutants_AreDetected(VisionLoraMutant mutant, string module)
    {
        var mmproj = GlimmerVisionFixtures.ResolveMmproj();
        var img = TestImage();
        var s = Sites().First(x => x.Module.Contains(module, StringComparison.Ordinal));
        var (a, b, delta) = Build(s, 500);
        string dir = WriteAdapter([a, b]);
        try
        {
            using var adapter = PeftAdapterLoader.LoadFromDirectory("glimmer-test", dir);
            using var enc = MuseGlimmerVisionEncoder.Load(mmproj, ThreadingConfig.Auto);
            enc.LoraMutant = mutant;
            Project(enc, img, adapter);
            var _lastBad = _last["projected"];
            enc.LoraMutant = VisionLoraMutant.None;
            enc.MergedDelta = (i, site) => i == s.Index && site == s.Name ? delta : null;
            var merged = Project(enc, img, null);
            double gap = GlimmerVisionFixtures.RelL2(_lastBad, merged);
            _out.WriteLine($"{mutant}: relL2 to merged {gap:E2}");
            Assert.True(gap > 1e-3, $"mutant {mutant} matched the merged weights (gap {gap:E2})");
        }
        finally { Directory.Delete(dir, true); }
    }

    /// <summary>An adapter tensor with no LoRA site is an error that names it, never silently ignored.</summary>
    [Theory]
    [InlineData("model.vision_tower.layers.2.norm1.lora_A.weight")]
    [InlineData("model.vision_tower.patch_embedder.position_embedding_table.lora_A.weight")]
    [InlineData("model.vision_adapter.fc3.lora_A.weight")]
    [InlineData("model.vision_projection.extra.lora_B.weight")]
    [InlineData("model.vision_tower.ln_post.lora_B.weight")]
    public void UnmappedVisionTensor_IsRefused_NamingIt(string tensor)
    {
        var s = Sites().First(x => x.Name == VisionLoraSites.Mm2);
        var (a, b, _) = Build(s, 900);
        string dir = WriteAdapter([a, b, new T(tensor, [Rank, 4], new float[Rank * 4])]);
        try
        {
            var ex = Assert.ThrowsAny<Exception>(() => PeftAdapterLoader.LoadFromDirectory("t", dir).Dispose());
            Assert.Contains(tensor, ex.Message, StringComparison.Ordinal);
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void DoraMagnitudeOnVisionTower_IsRefused_NamingIt()
    {
        var s = Sites().First(x => x.Name == VisionLoraSites.Mm2);
        var (a, b, _) = Build(s, 901);
        const string mag = "model.vision_projection.lora_magnitude_vector";
        string dir = WriteAdapter([a, b, new T(mag, [TextHidden], new float[TextHidden])], dora: true);
        try
        {
            var ex = Assert.ThrowsAny<Exception>(() => PeftAdapterLoader.LoadFromDirectory("t", dir).Dispose());
            Assert.Contains("vision", ex.Message, StringComparison.OrdinalIgnoreCase);
        }
        finally { Directory.Delete(dir, true); }
    }

    /// <summary>A block index the tower does not have, and a wrong input width, are refused at encode with the site named.</summary>
    [SkippableFact]
    public void WrongShapeOrBlock_IsRefusedAtEncode_NamingTheSite()
    {
        var mmproj = GlimmerVisionFixtures.ResolveMmproj();
        using var enc = MuseGlimmerVisionEncoder.Load(mmproj, ThreadingConfig.Auto);
        var img = TestImage();
        // block 50 does not exist (the tower has 50 blocks, 0..49)
        var bad = new Site("model.vision_tower.layers.50.attn.q_proj", 50, VisionLoraSites.AttnQ, Hidden, Hidden, Hidden);
        var (a, b, _) = Build(bad, 950);
        string dir = WriteAdapter([a, b]);
        try
        {
            using var adapter = PeftAdapterLoader.LoadFromDirectory("t", dir);
            var ex = Assert.ThrowsAny<Exception>(() => enc.Encode(img, adapter));
            Assert.Contains("attn_q", ex.Message, StringComparison.Ordinal);
        }
        finally { Directory.Delete(dir, true); }
        // mm.2 with the wrong input width
        var narrow = new Site("model.vision_projection", 0, VisionLoraSites.Mm2, ProjHidden, TextHidden, ProjHidden - 8);
        var a2 = Rand(Rank * narrow.PeftIn, 1, 0.1f); var b2 = Rand(TextHidden * Rank, 2, 0.1f);
        dir = WriteAdapter([new T(narrow.Module + ".lora_A.weight", [Rank, narrow.PeftIn], a2), new T(narrow.Module + ".lora_B.weight", [TextHidden, Rank], b2)]);
        try
        {
            using var adapter = PeftAdapterLoader.LoadFromDirectory("t", dir);
            var ex = Assert.ThrowsAny<Exception>(() => enc.Encode(img, adapter));
            Assert.Contains("mm.2", ex.Message, StringComparison.Ordinal);
        }
        finally { Directory.Delete(dir, true); }
    }
}
