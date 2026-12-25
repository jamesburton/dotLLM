using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using DotLLM.Core.Configuration;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.NemoChonk;

/// <summary>
/// Caches the CPU host's own greedy ids for the real model (#2493): the Vulkan host's acceptance is "greedy ids match the CPU host", and <c>greedy.json</c>
/// holds llama.cpp's ids (the CPU host itself flips <c>story</c> at step 17 against them). Writes <c>greedy-cpuhost.json</c> next to the llama.cpp oracle,
/// in the same layout (<c>prompt</c>, <c>prompt_ids</c> = llama.cpp's prompt ids, <c>ids</c> = the CPU host's continuation), plus the commit that produced it.
/// A no-op when the file exists. HEAVY: loads the 55 GB model on the CPU; run alone, under the cpu lock, with this exact class filter.
/// </summary>
public sealed class NemoChonkCpuHostGreedyOracle
{
    private readonly ITestOutputHelper _output;
    public NemoChonkCpuHostGreedyOracle(ITestOutputHelper output) => _output = output;

    internal static string OracleDir => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ORACLE_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "token-oracles", "mistral5-nano");

    internal static string CpuHostGreedyPath => Path.Combine(OracleDir, "greedy-cpuhost.json");

    internal static FixtureLocation Model => TestFixtureResolver.ResolveFile(
        "DOTLLM_NEMOCHONK_GGUF", "grokked-it", "Mistral-5-Nano-95B-A7B-Preview-GGUF", "Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf");

    [SkippableFact]
    public void Generate_CpuHostGreedyIds()
    {
        Skip.If(File.Exists(CpuHostGreedyPath), $"{CpuHostGreedyPath} already cached");
        var fx = Model;
        Skip.IfNot(fx.Found, fx.SkipMessage("Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf (55 GB)"));
        string llama = Path.Combine(OracleDir, "greedy.json");
        Assert.True(File.Exists(llama), $"{llama} missing");

        using var file = GgufFile.Open(fx.Path!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        using var model = NemoChonkTransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.Auto);
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        using var doc = JsonDocument.Parse(File.ReadAllText(llama));
        var root = new JsonObject
        {
            ["_source"] = $"dotLLM CPU host (NemoChonkTransformerModel), commit {GitHead()}, greedy from llama.cpp's prompt ids (#2493)",
        };
        foreach (var p in doc.RootElement.EnumerateObject())
        {
            var sw = Stopwatch.StartNew();
            var (want, got, common) = NemoChonkTinyOracleTests.Greedy(model, p.Value);
            var (prompt, _) = NemoChonkTinyOracleTests.OracleIds(p.Value);
            _output.WriteLine($"{p.Name}: {common}/{want.Length} identical to llama.cpp ({sw.Elapsed.TotalSeconds:F0} s)");
            root[p.Name] = new JsonObject
            {
                ["prompt"] = p.Value.GetProperty("prompt").GetString(),
                ["n_predict"] = got.Length,
                ["prompt_ids"] = new JsonArray(prompt.Select(i => (JsonNode)i).ToArray()),
                ["ids"] = new JsonArray(got.Select(i => (JsonNode)i).ToArray()),
                ["text"] = tok.Decode(got),
            };
        }
        File.WriteAllText(CpuHostGreedyPath, root.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        _output.WriteLine($"wrote {CpuHostGreedyPath}");
    }

    private static string GitHead()
    {
        try
        {
            var psi = new ProcessStartInfo("git", "rev-parse --short HEAD") { RedirectStandardOutput = true, UseShellExecute = false, WorkingDirectory = AppContext.BaseDirectory };
            using var pr = Process.Start(psi)!;
            string s = pr.StandardOutput.ReadToEnd().Trim();
            pr.WaitForExit();
            return s.Length > 0 ? s : "unknown";
        }
        catch { return "unknown"; }
    }
}
