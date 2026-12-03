using System.Text.Json;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Per-module rank / alpha / rsLoRA resolution against the REAL <c>peft</c> (0.18.1): <c>scripts/lora/peft_rank_scale_oracle.py</c> builds tiny adapters (rsLoRA, <c>rank_pattern</c>,
/// <c>alpha_pattern</c>, both, in two key orders) with <c>peft</c>, reloads them with <c>PeftModel.from_pretrained</c>, and dumps every module's factors and
/// <c>get_delta_weight</c> (the matrix a merge would add). This test rebuilds each adapter directory from the dump, loads it with <see cref="PeftAdapterLoader"/>, and compares
/// the delta the runtime would add (<c>ScaleFor(site) * A_up * B_down</c>) with peft's, site by site (#2172).
/// </summary>
public sealed class PeftRankScaleOracleTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-peft-oracle-{Guid.NewGuid():N}");

    public PeftRankScaleOracleTests() => Directory.CreateDirectory(_scratch);

    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best effort */ } }

    private static string RepoRoot()
    {
        string? d = AppContext.BaseDirectory;
        while (d is not null && !File.Exists(Path.Combine(d, "dotLLM.sln")) && !File.Exists(Path.Combine(d, "dotLLM.slnx")) && !Directory.Exists(Path.Combine(d, "scripts", "lora")))
            d = Path.GetDirectoryName(d);
        return d ?? throw new InvalidOperationException("repo root not found");
    }

    private static JsonDocument LoadOracle()
        => JsonDocument.Parse(File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "lora", "fixtures", "peft_rank_scale_oracle.json")));

    public static IEnumerable<object[]> CaseNames()
    {
        using var doc = LoadOracle();
        foreach (var c in doc.RootElement.GetProperty("cases").EnumerateObject()) yield return [c.Name];
    }

    /// <summary>Writes the case's adapter_config.json (peft's key order kept verbatim) and adapter_model.safetensors from the dump.</summary>
    private string WriteAdapter(JsonElement c)
    {
        string dir = Path.Combine(_scratch, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), c.GetProperty("config").GetRawText());
        var b = new SafetensorsFixtureBuilder();
        foreach (var t in c.GetProperty("tensors").EnumerateObject())
        {
            int[] shape = t.Value.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            float[] data = t.Value.GetProperty("data").EnumerateArray().Select(e => (float)e.GetDouble()).ToArray();
            b.AddFloat32(t.Name, shape, data);
        }
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static (int Layer, string Proj) ParseModule(string key)
    {
        // model.layers.{L}.{self_attn|mlp}.{proj}
        var parts = key.Split('.');
        return (int.Parse(parts[2]), parts[4]);
    }

    /// <summary>The dense delta [out, in] the runtime adds at one site: <c>ScaleFor(w) * A_up[out, r] * B_down[r, in]</c>, with this site's own rank.</summary>
    private static unsafe double[] RuntimeDelta(ILoraAdapter adapter, LoraLayerWeights w)
    {
        int r = adapter.RankFor(in w);
        float scale = adapter.ScaleFor(in w);
        var delta = new double[(long)w.OutputDim * w.InputDim];
        float* a = (float*)w.AHandle, b = (float*)w.BHandle;
        for (int o = 0; o < w.OutputDim; o++)
            for (int i = 0; i < w.InputDim; i++)
            {
                double acc = 0;
                for (int k = 0; k < r; k++) acc += (double)a[(long)o * r + k] * b[(long)k * w.InputDim + i];
                delta[(long)o * w.InputDim + i] = acc * scale;
            }
        return delta;
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void LoadedSites_MatchPeftDeltaWeight_PerSiteRankAndScale(string caseName)
    {
        using var doc = LoadOracle();
        var c = doc.RootElement.GetProperty("cases").GetProperty(caseName);
        string dir = WriteAdapter(c);
        using var adapter = PeftAdapterLoader.LoadFromDirectory(caseName, dir);

        int maxRank = 0, sites = 0;
        var seenRanks = new HashSet<int>();
        foreach (var m in c.GetProperty("modules").EnumerateObject())
        {
            var (layer, proj) = ParseModule(m.Name);
            var w = adapter.GetLayerWeights(layer, proj) ?? throw new Xunit.Sdk.XunitException($"{caseName}: site {m.Name} was not loaded");
            int peftRank = m.Value.GetProperty("rank").GetInt32();
            Assert.Equal(peftRank, ((ILoraAdapter)adapter).RankFor(in w));
            maxRank = Math.Max(maxRank, peftRank);
            seenRanks.Add(peftRank);

            double[] expected = m.Value.GetProperty("delta").EnumerateArray().Select(e => e.GetDouble()).ToArray();
            double[] actual = RuntimeDelta(adapter, w);
            Assert.Equal(expected.Length, actual.Length);
            double peak = expected.Max(Math.Abs);
            double worst = 0;
            for (int i = 0; i < expected.Length; i++) worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
            // F32 factors, F32 scale: ~1e-7 relative to the delta's magnitude. 2e-6 leaves headroom for the float scale and double accumulation order but is far below any scale-formula error
            // (alpha/r vs alpha/sqrt(r) differ by a factor of sqrt(r) >= 1.4; a wrong pattern changes rank or alpha by >= 25%).
            Assert.True(worst <= 2e-6 * peak, $"{caseName} {m.Name}: max |peft - dotLLM| = {worst:E3} against peak {peak:E3}");
            sites++;
        }
        Assert.Equal(c.GetProperty("modules").EnumerateObject().Count(), sites);
        Assert.Equal(maxRank, adapter.Rank);   // the adapter-level rank is the maximum site rank (peft model.py:524)
        if (caseName != "rslora_uniform") Assert.True(seenRanks.Count >= 2, "fixture must contain at least two different site ranks");
    }

    [Fact]
    public void PatternKey_ProjDoesNotMatchQProj_AndOrderIsFileOrder()
    {
        // Resolution rules in isolation (the oracle above covers them end to end): "proj" is not a suffix match of q_proj; the first key in file order wins.
        var rules = new PeftSiteRules(2, 4, false);
        rules.AddRankPattern("proj", 7);
        rules.AddRankPattern("self_attn.q_proj", 5);
        rules.AddRankPattern("q_proj", 3);
        Assert.Equal(5, rules.Resolve("model.layers.0.self_attn.q_proj").Rank);   // "proj" skipped, then the first that matches
        Assert.Equal(2, rules.Resolve("model.layers.0.self_attn.k_proj").Rank);   // nothing matches: global r
        var reordered = new PeftSiteRules(2, 4, false);
        reordered.AddRankPattern("q_proj", 3);
        reordered.AddRankPattern("self_attn.q_proj", 5);
        Assert.Equal(3, reordered.Resolve("model.layers.0.self_attn.q_proj").Rank);
    }

    [Fact]
    public void AdapterDefaults_AreTheMaxRank_AndNeverAZeroAlphaWhileASiteHasAScale()
    {
        // lora_alpha 0 with an alpha_pattern that revives only v_proj: hosts read Alpha == 0 as "this adapter does nothing", so the adapter-level alpha must not be taken from a zero-scale site.
        var rules = new PeftSiteRules(2, 0, false);
        rules.AddAlphaPattern("v_proj", 6);
        rules.AddRankPattern("q_proj", 4);
        string[] names =
        [
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",   // rank 4, alpha 0 -> scale 0
            "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight",   // rank 2, alpha 6 -> scale 3
        ];
        var (rank, alpha) = rules.AdapterDefaults(names);
        Assert.Equal(4, rank);
        Assert.NotEqual(0f, alpha);
        // Uniform adapters get r and lora_alpha back exactly (and lora_alpha * sqrt(r) under rsLoRA).
        Assert.Equal((8, 16f), new PeftSiteRules(8, 16, false).AdapterDefaults(["x.q_proj.lora_A.weight"]));
        var (_, rsAlpha) = new PeftSiteRules(4, 16, true).AdapterDefaults(["x.q_proj.lora_A.weight"]);
        Assert.Equal(32f, rsAlpha, 4);
    }

    [Fact]
    public void BlendWeight_MultipliesTheSiteScale_NotTheAdapterScale()
    {
        // A weighted view must scale a per-site (patterned) scale too: ScaleFor goes through the view, never straight off the weights.
        using var doc = LoadOracle();
        var c = doc.RootElement.GetProperty("cases").GetProperty("patterns_plain");
        using var adapter = PeftAdapterLoader.LoadFromDirectory("p", WriteAdapter(c));
        var scaled = new ScaledLoraAdapter(adapter, 0.5f);
        foreach (var m in c.GetProperty("modules").EnumerateObject())
        {
            var (layer, proj) = ParseModule(m.Name);
            var w = scaled.GetLayerWeights(layer, proj)!.Value;
            Assert.Equal(m.Value.GetProperty("scaling").GetDouble() * 0.5, scaled.ScaleFor(in w), 6);
            Assert.Equal(m.Value.GetProperty("rank").GetInt32(), scaled.RankFor(in w));
        }
    }

    [Fact]
    public void RankPatternDisagreeingWithTensors_IsRefused()
    {
        // A config whose rank_pattern says 5 for q_proj over tensors of rank 2 must not load (a loader that ignored the pattern would read the tensors' own ranks and accept it).
        using var doc = LoadOracle();
        var c = doc.RootElement.GetProperty("cases").GetProperty("rslora_uniform");
        string dir = WriteAdapter(c);
        var cfg = JsonSerializer.Deserialize<Dictionary<string, JsonElement>>(c.GetProperty("config").GetRawText())!;
        var lines = cfg.ToDictionary(kv => kv.Key, kv => (object)kv.Value);
        lines["rank_pattern"] = new Dictionary<string, int> { ["q_proj"] = 5 };
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(lines));
        var ex = Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("bad", dir));
        Assert.Contains("rank mismatch", ex.Message, StringComparison.Ordinal);
    }
}
