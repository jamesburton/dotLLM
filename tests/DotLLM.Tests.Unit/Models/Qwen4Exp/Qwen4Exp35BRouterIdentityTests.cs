using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// #2239: expert-selection identity of the Q8_0 router against the F32 router on the real Qwen4-35B-A3B (256 experts, top-8, 40 MoE layers) over real text (the first
/// 256-token chunk of the wiki oracle). Reports the fraction of (layer, token) top-k SETS that are identical and the mean overlap. CPU: whole-forward A/B in one
/// process (<see cref="MoeRouterNarrowing.FormatOverride"/>), so it includes the drift the narrowed router propagates. Vulkan: the SAME router input is run through
/// both routers at every layer (the shadow capture), so it isolates the router and excludes propagated drift.
/// </summary>
[Collection(QwenMoeVulkanSwitchCollection.Name)]
public sealed class Qwen4Exp35BRouterIdentityTests
{
    private readonly ITestOutputHelper _out;
    public Qwen4Exp35BRouterIdentityTests(ITestOutputHelper output) => _out = output;

    private static int[] TopK(ReadOnlySpan<float> row, int k)
    {
        var idx = Enumerable.Range(0, row.Length).ToArray();
        var copy = row.ToArray();
        Array.Sort(idx, (a, b) => copy[b] != copy[a] ? copy[b].CompareTo(copy[a]) : a.CompareTo(b));
        return idx.AsSpan(0, k).ToArray();
    }

    private static (long same, long total, double overlap) Compare(List<int[]> a, List<int[]> b)
    {
        long same = 0; double ov = 0;
        for (int i = 0; i < a.Count; i++)
        {
            var sa = new HashSet<int>(a[i]); int inter = b[i].Count(sa.Contains);
            if (inter == a[i].Length) same++;
            ov += (double)inter / a[i].Length;
        }
        return (same, a.Count, ov / a.Count);
    }

    private static int[] OracleTokens(int count)
    {
        var r = Inkling2RealModelTests.LoadKlRef(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c256.kld"))!;
        return r.Tokens.AsSpan(0, count).ToArray();
    }

    [SkippableFact]
    public void Cpu_Q8Router_ExpertSelectionIdentity_VsF32Router()
    {
        string? gguf = Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B not in the HF cache");
        Skip.IfNot(File.Exists(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c256.kld")), "oracle missing");
        using var f = GgufFile.Open(gguf!);
        var cfg = GgufModelConfigExtractor.Extract(f.Metadata);
        int k = cfg.Moe!.NumExpertsPerTok;
        using var model = Qwen4ExpTransformerModel.LoadFromGguf(f, cfg, ThreadingConfig.Auto);
        var ids = OracleTokens(256);
        List<int[]> Run(QuantizationType qt)
        {
            var sets = new List<int[]>();
            MoeRouterNarrowing.FormatOverride = qt;
            Qwen4ExpTransformerModel.RoutingTrace = (layer, rows, topK, assign) =>
            {
                for (int t = 0; t < rows; t++) sets.Add(assign.Slice(t * topK, topK).ToArray().OrderBy(x => x).ToArray());
            };
            try
            {
                model.ResetSequenceState();
                for (int at = 0; at < ids.Length; at += 64)
                {
                    var chunk = ids.AsSpan(at, 64).ToArray();
                    using var t = model.Forward(chunk, Enumerable.Range(at, 64).ToArray(), -1);
                }
            }
            finally { Qwen4ExpTransformerModel.RoutingTrace = null; MoeRouterNarrowing.FormatOverride = null; }
            return sets;
        }
        var f32 = Run(QuantizationType.F32);
        var q8 = Run(QuantizationType.Q8_0);
        Assert.Equal(f32.Count, q8.Count);
        var (same, total, overlap) = Compare(f32.Select(s => s.OrderBy(x => x).ToArray()).ToList(), q8);
        _out.WriteLine($"CPU Qwen4-35B-A3B, 256 real tokens x {cfg.NumLayers} layers: {same}/{total} (layer,token) top-{k} sets identical = {100.0 * same / total:F2}%, mean overlap {overlap:P2} (whole forward, drift included)");
        Assert.True(overlap > 0.95, $"mean overlap {overlap:P2}");
    }

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Vulkan_Q8Router_ExpertSelectionIdentity_OnIdenticalInputs()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1 and the GPU lock");
        string? gguf = Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B not in the HF cache");
        Skip.IfNot(VulkanDevice.IsAvailable(), "no Vulkan device");
        string spvDir = Path.Combine(AppContext.BaseDirectory, "spv");
        Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", "1");
        try
        {
            using var f = GgufFile.Open(gguf!);
            var cfg = GgufModelConfigExtractor.Extract(f.Metadata);
            int k = cfg.Moe!.NumExpertsPerTok;
            using var device = VulkanDevice.Create();
            using var vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, f, cfg, spvDir);
            var ids = OracleTokens(256);
            VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = 1;   // main flow = F32 router
            VulkanQwen3MoeHybridTransformerModel.RouterShadow = 5;  // candidate = the Q8_0 router, read as the default path reads it for the row count
            foreach (var (rows, label) in new[] { (1, "decode 1 row (fused chain, F32 activations)"), (8, "8-row verify (F32 activations)"), (64, "64-row prefill") })
            {
                var a = new List<int[]>(); var b = new List<int[]>();
                vk.ResetSequenceState();
                int steps = rows == 1 ? 64 : 256 / rows;
                for (int s = 0; s < steps; s++)
                {
                    int at = s * rows;
                    vk.RouterShadowReset();
                    using var t = vk.Forward(ids.AsSpan(at, rows).ToArray(), Enumerable.Range(at, rows).ToArray(), -1);
                    var (main, shadow, slots, r, e) = vk.RouterShadowTake();
                    for (int sl = 0; sl < slots; sl++)
                        for (int row = 0; row < r; row++)
                        {
                            a.Add(TopK(main.AsSpan((sl * r + row) * e, e), k)); b.Add(TopK(shadow.AsSpan((sl * r + row) * e, e), k));
                        }
                }
                var (same, total, overlap) = Compare(a.Select(x => x.OrderBy(v => v).ToArray()).ToList(), b.Select(x => x.OrderBy(v => v).ToArray()).ToList());
                _out.WriteLine($"Vulkan {label}: {same}/{total} top-{k} sets identical = {100.0 * same / total:F2}%, mean overlap {overlap:P2} (same router input, no propagated drift)");
                Assert.True(overlap > 0.95, $"{label}: mean overlap {overlap:P2}");
            }
        }
        finally
        {
            VulkanQwen3MoeHybridTransformerModel.RouterShadow = 0;
            VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = 0;
            Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", null);
        }
    }
}
