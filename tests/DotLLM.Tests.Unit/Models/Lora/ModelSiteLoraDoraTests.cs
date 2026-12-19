using System.Runtime.InteropServices;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// <see cref="ModelSiteDora"/> against the REAL peft 0.18.1 (<c>scripts/lora/peft_embedding_lmhead_oracle.py</c>, the <c>dora_*</c> cases): the per-feature scale g of the embedding
/// (norm over the vocabulary axis, one value per hidden column) and of the LM head (norm over the hidden axis, one value per vocab row), and the adapted outputs peft's own forward produces.
/// Each test names how it can fail.
/// </summary>
public sealed unsafe class ModelSiteLoraDoraTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-lora-sitedora-{Guid.NewGuid():N}");
    public ModelSiteLoraDoraTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { ModelSiteLora.Mutant = ModelSiteLora.SiteMutant.None; try { Directory.Delete(_scratch, recursive: true); } catch { } }

    private static string RepoRoot()
    {
        string? d = AppContext.BaseDirectory;
        while (d is not null && !Directory.Exists(Path.Combine(d, "scripts", "lora"))) d = Path.GetDirectoryName(d);
        return d ?? throw new InvalidOperationException("repo root not found");
    }

    private static JsonDocument Oracle() => JsonDocument.Parse(File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "lora", "fixtures", "peft_embedding_lmhead_oracle.json")));
    public static IEnumerable<object[]> DoraCases() { using var d = Oracle(); foreach (var c in d.RootElement.GetProperty("cases").EnumerateObject()) if (c.Name.StartsWith("dora_", StringComparison.Ordinal)) yield return [c.Name]; }
    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(x => x.GetDouble()).ToArray();
    private static nint Native(double[] d) { var p = (float*)NativeMemory.AlignedAlloc((nuint)(d.Length * 4), 64); for (int i = 0; i < d.Length; i++) p[i] = (float)d[i]; return (nint)p; }
    private static nint NativeHalf(float[] g) { var p = (Half*)NativeMemory.AlignedAlloc((nuint)(g.Length * 2), 64); for (int i = 0; i < g.Length; i++) p[i] = (Half)g[i]; return (nint)p; }

    private string Write(JsonElement c)
    {
        string dir = Path.Combine(_scratch, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), c.GetProperty("config").GetRawText());
        var b = new SafetensorsFixtureBuilder();
        foreach (var t in c.GetProperty("tensors").EnumerateObject())
            b.AddFloat32(t.Name, t.Value.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray(), t.Value.GetProperty("data").EnumerateArray().Select(e => (float)e.GetDouble()).ToArray());
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static void Close(double[] expected, float[] got, double relTol, string what)
    {
        double peak = expected.Max(Math.Abs), worst = 0;
        for (int i = 0; i < expected.Length; i++) worst = Math.Max(worst, Math.Abs(expected[i] - got[i]));
        Assert.True(worst <= relTol * Math.Max(1.0, peak), $"{what}: worst abs error {worst:E3} > {relTol * Math.Max(1.0, peak):E3} (peak {peak:E3})");
    }

    [Theory]
    [MemberData(nameof(DoraCases))]
    public void LoadedMagnitudes_AndG_MatchPeft(string caseName)
    {
        using var doc = Oracle();
        var root = doc.RootElement; var c = root.GetProperty("cases").GetProperty(caseName);
        int vocab = root.GetProperty("vocab").GetInt32(), hidden = root.GetProperty("hidden").GetInt32();
        using var adapter = PeftAdapterLoader.LoadFromDirectory(caseName, Write(c));
        Assert.True(adapter.HasDora);
        nint embT = Native(Doubles(c.GetProperty("embed_table"))), headT = Native(Doubles(c.GetProperty("head_weight")));
        try
        {
            if (c.TryGetProperty("embed_g", out var eg) && eg.ValueKind == JsonValueKind.Array)
            {
                Assert.True(adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite) is { HasMagnitude: true });
                var g = ModelSiteDora.ComputeG(adapter, LoraAdapter.EmbedTokensSite, embT, QuantizationType.F32, vocab, hidden);
                Assert.Equal(hidden, g.Length);   // one per HIDDEN column (the vocab-axis norm)
                Close(Doubles(eg), g, 1e-5, "embedding g");
            }
            if (c.TryGetProperty("head_g", out var hg) && hg.ValueKind == JsonValueKind.Array)
            {
                Assert.True(adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite) is { HasMagnitude: true });
                var g = ModelSiteDora.ComputeG(adapter, LoraAdapter.LmHeadSite, headT, QuantizationType.F32, vocab, hidden);
                Assert.Equal(vocab, g.Length);
                Close(Doubles(hg), g, 1e-5, "head g");
            }
        }
        finally { NativeMemory.AlignedFree((void*)embT); NativeMemory.AlignedFree((void*)headT); }
    }

    [Theory]
    [MemberData(nameof(DoraCases))]
    public void AppliedRowsAndLogits_MatchPeftForward_AndEveryMutantDies(string caseName)
    {
        using var doc = Oracle();
        var root = doc.RootElement; var c = root.GetProperty("cases").GetProperty(caseName);
        int vocab = root.GetProperty("vocab").GetInt32(), hidden = root.GetProperty("hidden").GetInt32();
        using var adapter = PeftAdapterLoader.LoadFromDirectory(caseName, Write(c));
        float embedScale = (float)c.GetProperty("embed_scale").GetDouble();
        int[] tokens = c.GetProperty("tokens").EnumerateArray().Select(x => x.GetInt32()).ToArray();
        double[] hid = Doubles(c.GetProperty("head_in"));
        nint embT = Native(Doubles(c.GetProperty("embed_table"))), headT = Native(Doubles(c.GetProperty("head_weight")));
        nint gE = 0, gH = 0;
        try
        {
            if (c.GetProperty("embed_adapted_rows").ValueKind == JsonValueKind.Array)
            {
                gE = NativeHalf(ModelSiteDora.ComputeG(adapter, LoraAdapter.EmbedTokensSite, embT, QuantizationType.F32, vocab, hidden));
                var w = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite)!.Value;
                double[] expected = Doubles(c.GetProperty("embed_adapted_rows"));
                float[] Run()
                {
                    var rows = new float[tokens.Length * hidden];
                    for (int t = 0; t < tokens.Length; t++)
                    {
                        var row = new float[hidden];
                        for (int o = 0; o < hidden; o++) row[o] = ((float*)embT)[tokens[t] * hidden + o];
                        ModelSiteLora.AddEmbeddingRow(adapter, in w, tokens[t], row, gE);
                        for (int o = 0; o < hidden; o++) rows[t * hidden + o] = row[o] * embedScale;   // the host's embedding scale comes AFTER the DoRA norm (peft)
                    }
                    return rows;
                }
                Close(expected, Run(), 4e-3, "embedding rows vs peft forward");   // g is stored F16 (rel 5e-4 per element)
                // mutant: g dropped -> the site runs as plain LoRA; must be far from peft's answer
                ModelSiteLora.Mutant = ModelSiteLora.SiteMutant.DropDoraScale;
                try { Assert.Throws<Xunit.Sdk.TrueException>(() => Close(expected, Run(), 4e-3, "mutant")); }
                finally { ModelSiteLora.Mutant = ModelSiteLora.SiteMutant.None; }
                // substitution: a g of the wrong AXIS (row norms of the table, vocab-length semantics squeezed to hidden) must also differ
                var wrong = ModelSiteDora.ComputeG(adapter, LoraAdapter.EmbedTokensSite, embT, QuantizationType.F32, vocab, hidden);
                for (int i = 0; i < wrong.Length; i++) wrong[i] = wrong[(i + 1) % wrong.Length];
                nint gWrong = NativeHalf(wrong); var keep = gE; gE = gWrong;
                try { Assert.Throws<Xunit.Sdk.TrueException>(() => Close(expected, Run(), 4e-3, "shifted g")); }
                finally { gE = keep; NativeMemory.AlignedFree((void*)gWrong); }
            }
            if (c.GetProperty("head_adapted_out").ValueKind == JsonValueKind.Array)
            {
                gH = NativeHalf(ModelSiteDora.ComputeG(adapter, LoraAdapter.LmHeadSite, headT, QuantizationType.F32, vocab, hidden));
                double[] expected = Doubles(c.GetProperty("head_adapted_out"));
                double[] baseOut = Doubles(c.GetProperty("head_base_out"));
                int rows = hid.Length / hidden;
                float[] Run()
                {
                    var h = new float[hid.Length]; for (int i = 0; i < h.Length; i++) h[i] = (float)hid[i];
                    var logits = new float[rows * vocab]; for (int i = 0; i < logits.Length; i++) logits[i] = (float)baseOut[i];
                    fixed (float* hp = h) fixed (float* lp = logits) ModelSiteLora.ApplyHead(adapter, hp, lp, rows, hidden, vocab, null, gH);
                    return logits;
                }
                Close(expected, Run(), 4e-3, "head logits vs peft forward");
                ModelSiteLora.Mutant = ModelSiteLora.SiteMutant.DropDoraScale;
                try { Assert.Throws<Xunit.Sdk.TrueException>(() => Close(expected, Run(), 4e-3, "mutant")); }
                finally { ModelSiteLora.Mutant = ModelSiteLora.SiteMutant.None; }
            }
        }
        finally
        {
            NativeMemory.AlignedFree((void*)embT); NativeMemory.AlignedFree((void*)headT);
            if (gE != 0) NativeMemory.AlignedFree((void*)gE);
            if (gH != 0) NativeMemory.AlignedFree((void*)gH);
        }
    }

    [Fact]
    public void ADoraSiteWithoutG_IsRefused_NeverRunAsPlainLora()
    {
        using var doc = Oracle();
        var root = doc.RootElement; var c = root.GetProperty("cases").GetProperty("dora_both_plain");
        using var adapter = PeftAdapterLoader.LoadFromDirectory("d", Write(c));
        var w = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite)!.Value;
        int hidden = root.GetProperty("hidden").GetInt32();
        Assert.Throws<LoraNotSupportedException>(() => ModelSiteLora.AddEmbeddingRow(adapter, in w, 1, new float[hidden]));
        int vocab = root.GetProperty("vocab").GetInt32();
        var h = new float[hidden]; var l = new float[vocab];
        fixed (float* hp = h) fixed (float* lp = l)
        {
            bool threw = false;
            try { ModelSiteLora.ApplyHead(adapter, hp, lp, 1, hidden, vocab, null); } catch (LoraNotSupportedException) { threw = true; }   // no g
            Assert.True(threw);
        }
    }

    [Fact]
    public void ANonRowDecodableTable_IsRefusedByName()
    {
        using var doc = Oracle();
        var c = doc.RootElement.GetProperty("cases").GetProperty("dora_both_plain");
        using var adapter = PeftAdapterLoader.LoadFromDirectory("d", Write(c));
        var ex = Assert.Throws<LoraNotSupportedException>(() => ModelSiteDora.ComputeG(adapter, LoraAdapter.LmHeadSite, 1, QuantizationType.IQ2_XXS, 1, 1));
        Assert.Contains("IQ2_XXS", ex.Message);
    }
}
