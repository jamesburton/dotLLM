using System.Diagnostics;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// #2239 / #1107: in-process interleaved A/B of the router format on the REAL Qwen4-35B (Vulkan). Every format's router lives beside the others
/// (<c>DOTLLM_VK_MOE_ROUTER_ALL=1</c>) and <c>RouterSelect</c> flips between them between forwards, so the model, the GPU clocks and the UMA contention are the
/// same for every arm (no process-launch confound). A diagnostic, not a gate: prints min / median ms per arm for a 512-row prefill and a 1-row decode forward.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class Qwen4Exp35BRouterSpeedAbTests
{
    private readonly ITestOutputHelper _out;
    public Qwen4Exp35BRouterSpeedAbTests(ITestOutputHelper output) => _out = output;

    [SkippableFact]
    public void Router_Format_InProcess_Interleaved_Speed()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "needs DOTLLM_GPU_TESTS=1 under the GPU lock");
        string? gguf = Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B GGUF missing");
        var kl = Inkling2RealModelTests.LoadKlRef(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c8192.kld"));
        Skip.If(kl is null, "wiki-c8192.kld missing");
        int reps = int.Parse(Environment.GetEnvironmentVariable("DOTLLM_AB_REPS") ?? "15");
        Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", "1");
        try
        {
            string spvDir = Path.Combine(AppContext.BaseDirectory, "spv");
            using var ggufFile = GgufFile.Open(gguf!);
            var cfg = GgufModelConfigExtractor.Extract(ggufFile.Metadata);
            using var device = VulkanDevice.Create();
            using var vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, ggufFile, cfg, spvDir);
            var ids = kl!.Tokens.AsSpan(0, 512).ToArray();
            var pos = Enumerable.Range(0, 512).ToArray();
            var arms = new (int Code, string Name)[] { (1, "F32"), (4, "BF16"), (2, "Q8_0(Q8_1 act)"), (3, "F16") };
            try
            {
                foreach (var (rows, label) in new[] { (512, "prefill 512"), (1, "decode 1") })
                {
                    var times = arms.ToDictionary(a => a.Code, _ => new List<double>());
                    for (int rep = -1; rep < reps; rep++)   // rep -1 = warm-up for every arm
                        for (int ai = 0; ai < arms.Length; ai++)
                        {
                            var (code, _) = rep % 2 == 0 ? arms[ai] : arms[arms.Length - 1 - ai];   // reverse the order every other pass
                            VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = code;
                            vk.ResetSequenceState();
                            if (rows == 1) { using var warm = vk.Forward(ids.AsSpan(0, 64).ToArray(), pos.AsSpan(0, 64).ToArray(), -1); }
                            var sw = Stopwatch.StartNew();
                            using var t = vk.Forward(rows == 512 ? ids : new[] { ids[64] },
                                                     rows == 512 ? pos : new[] { 64 }, -1);
                            sw.Stop();
                            if (rep >= 0) times[code].Add(sw.Elapsed.TotalMilliseconds);
                        }
                    foreach (var (code, name) in arms)
                    {
                        var v = times[code].OrderBy(x => x).ToList();
                        _out.WriteLine($"ROUTER_AB {label} {name,-16}: min {v[0]:F1} ms, median {v[v.Count / 2]:F1} ms, max {v[^1]:F1} ms (n={v.Count})");
                    }
                }
            }
            finally { VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = 0; }
        }
        finally { Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", null); }
    }
}
