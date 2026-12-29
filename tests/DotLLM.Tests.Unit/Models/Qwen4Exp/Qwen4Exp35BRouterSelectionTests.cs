using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// #2239 / #1107: expert-selection identity of each narrower router format against the F32 router on the REAL Qwen4-35B tokens (wiki-c256 ids). The candidate router
/// runs beside the F32 one on the SAME input at every MoE layer (<c>DOTLLM_VK_MOE_ROUTER_ALL=1</c> shadow capture), so a selection change is caused by the router
/// format alone, not by drift propagated through the layers. Reports the top-k set change rate and the k-th / (k+1)-th logit gap of the F32 router at each change:
/// a narrower format is only acceptable if selection changes sit at near-ties. A diagnostic, not a gate: it prints a table and asserts only that the capture ran.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class Qwen4Exp35BRouterSelectionTests
{
    private readonly ITestOutputHelper _out;
    public Qwen4Exp35BRouterSelectionTests(ITestOutputHelper output) => _out = output;

    private static readonly double[] GapEdges = [1e-4, 1e-3, 1e-2, 5e-2, 0.1, 0.25, 1.0];

    [SkippableFact]
    public void Selection_Identity_PerFormat_OnWikiC256()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "needs DOTLLM_GPU_TESTS=1 under the GPU lock");
        string? gguf = Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B GGUF missing");
        var kl = Inkling2RealModelTests.LoadKlRef(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c256.kld"));
        Skip.If(kl is null, "wiki-c256.kld missing");
        int prefillChunks = int.Parse(Environment.GetEnvironmentVariable("DOTLLM_SEL_PREFILL_CHUNKS") ?? "8");
        int decodeChunks = int.Parse(Environment.GetEnvironmentVariable("DOTLLM_SEL_DECODE_CHUNKS") ?? "4");

        Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", "1");
        try
        {
            string spvDir = Path.Combine(AppContext.BaseDirectory, "spv");
            using var ggufFile = GgufFile.Open(gguf!);
            var cfg = GgufModelConfigExtractor.Extract(ggufFile.Metadata);
            int k = cfg.Moe!.NumExpertsPerTok;
            using var device = VulkanDevice.Create();
            using var vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, ggufFile, cfg, spvDir);
            Assert.True(vk.TrySetAllRowLogitsLimit(64));
            VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = 1;   // main flow = F32 router
            try
            {
                foreach (var (code, name) in new[] { (2, "q8_0 (Q8_1 act)"), (3, "f16"), (4, "bf16"), (5, "q8_0 (F32 act, 1-row only)") })
                {
                    VulkanQwen3MoeHybridTransformerModel.RouterShadow = code;
                    foreach (var (mode, rows, nChunks) in new[] { ("prefill 64-row", 64, prefillChunks), ("decode 1-row", 1, decodeChunks) })
                    {
                        if (code == 5 && rows != 1) continue;   // identical to code 2 at > 1 row
                        long sites = 0, changed = 0, nearTieSites = 0;
                        var hist = new long[GapEdges.Length + 1];
                        var allHist = new long[GapEdges.Length + 1];
                        double maxGapChanged = 0;
                        for (int c = 0; c < Math.Min(kl!.NChunk, nChunks); c++)
                        {
                            var ids = kl.Tokens.AsSpan(c * kl.NCtx, kl.NCtx).ToArray();
                            vk.ResetSequenceState();
                            for (int at = 0; at < kl.NCtx; at += rows)
                            {
                                int len = Math.Min(rows, kl.NCtx - at);
                                vk.RouterShadowReset();
                                using var t = vk.Forward(ids.AsSpan(at, len).ToArray(), Enumerable.Range(at, len).ToArray(), -1);
                                var (main, shadow, slots, r, e) = vk.RouterShadowTake();
                                Assert.True(slots >= cfg.NumLayers, $"captured {slots} slots");
                                for (int s = 0; s < slots; s++)
                                    for (int row = 0; row < r; row++)
                                    {
                                        var m = main.AsSpan((int)((long)(s * r + row) * e), e);
                                        var sh = shadow.AsSpan((int)((long)(s * r + row) * e), e);
                                        var (setM, gap) = TopK(m, k);
                                        var (setS, _) = TopK(sh, k);
                                        sites++;
                                        int gb = Bin(gap); allHist[gb]++;
                                        if (gap < 1e-2) nearTieSites++;
                                        if (setM != setS) { changed++; hist[gb]++; maxGapChanged = Math.Max(maxGapChanged, gap); }
                                    }
                            }
                        }
                        _out.WriteLine($"SELECTION {name} {mode}: sites {sites}, top-{k} set changed {changed} ({100.0 * changed / sites:F4}%), max k/k+1 gap at a change {maxGapChanged:E2}; " +
                                       $"sites with gap<0.01 {nearTieSites} ({100.0 * nearTieSites / sites:F3}%)");
                        _out.WriteLine("   gap bin (F32 k-th minus (k+1)-th logit): " + string.Join(" | ", Enumerable.Range(0, hist.Length).Select(i =>
                            $"{(i == 0 ? "<" + GapEdges[0].ToString("E0") : i < GapEdges.Length ? "<" + GapEdges[i].ToString("G") : ">=" + GapEdges[^1].ToString("G"))}: changed {hist[i]} / sites {allHist[i]}")));
                    }
                }
            }
            finally
            {
                VulkanQwen3MoeHybridTransformerModel.RouterShadow = 0;
                VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = 0;
            }
        }
        finally { Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", null); }
    }

    private static int Bin(double gap)
    {
        for (int i = 0; i < GapEdges.Length; i++) if (gap < GapEdges[i]) return i;
        return GapEdges.Length;
    }

    /// <summary>Top-k expert set as a 256-bit key (string of sorted indices) and the k-th minus (k+1)-th logit gap.</summary>
    private static (string Set, double Gap) TopK(ReadOnlySpan<float> logits, int k)
    {
        var idx = new int[logits.Length];
        for (int i = 0; i < idx.Length; i++) idx[i] = i;
        var copy = logits.ToArray();
        Array.Sort(idx, (a, b) => { int c = copy[b].CompareTo(copy[a]); return c != 0 ? c : a.CompareTo(b); });
        double gap = copy[idx[k - 1]] - copy[idx[k]];
        var top = idx.AsSpan(0, k).ToArray(); Array.Sort(top);
        return (string.Join(',', top), gap);
    }
}
