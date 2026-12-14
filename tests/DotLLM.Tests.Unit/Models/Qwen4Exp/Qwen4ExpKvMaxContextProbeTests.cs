using DotLLM.Core.Attention;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// #2299: the longest context the Vulkan qwen4exp host's load plan admits per K/V format on THIS device, measured from the in-process resident capacity
/// (<see cref="VulkanDevice.ResidentCapacityBytes"/>, not vulkaninfo) and the real checkpoint's tensor table, with no weights uploaded: a device create, a tensor-table read
/// and the same <c>Qwen4ExpResidencyPlan</c> arithmetic the loader gates on. The checkpoint's own window usually binds first, so the table reports both the memory bound and
/// <c>min(native, memory bound)</c>. Set <c>DOTLLM_Q4E_PROBE_OUT</c> to also write the table to a file.
/// </summary>
[Collection(QwenMoeVulkanSwitchCollection.Name)]
public sealed class Qwen4ExpKvMaxContextProbeTests
{
    private readonly ITestOutputHelper _output;
    public Qwen4ExpKvMaxContextProbeTests(ITestOutputHelper output) => _output = output;

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Plan_MaxContextPerKvFormat_OnThisDevice()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1 (hold the GPU lock)");
        string? gguf = Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B UD-Q4_K_M not in the HF cache");
        Skip.IfNot(VulkanDevice.IsAvailable(), "no Vulkan device");

        using var ggufFile = GgufFile.Open(gguf!);
        var cfg = GgufModelConfigExtractor.Extract(ggufFile.Metadata);
        using var device = VulkanDevice.Create();
        long capacity = device.ResidentCapacityBytes();
        long ram = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        var lines = new List<string>
        {
            $"device {device.DeviceName}; resident capacity {capacity / (double)(1L << 30):F1} GiB; physical RAM {ram / (double)(1L << 30):F1} GiB; native window {cfg.MaxSequenceLength} tokens",
            "format | K+V+indexer B/token | K+V only B/token | memory-bound max ctx (tokens) | min(native, bound) | KV+indexer GiB at that ctx",
        };
        var formats = new List<(string Name, VulkanKvStorage S, TurboQuantLayout? Tq)>
        {
            ("f32", VulkanKvStorage.F32, null), ("f16", VulkanKvStorage.F16, null), ("q8_0", VulkanKvStorage.Q8_0, null),
        };
        foreach (int b in new[] { 8, 4, 3, 2 })
            formats.Add(($"tq{b}", VulkanKvStorage.Tq, new TurboQuantLayout(cfg.HeadDim, cfg.NumKvHeads, b, TurboQuantLayout.DefaultNorm)));

        foreach (var (name, s, tq) in formats)
        {
            double elem = VulkanQwen4ExpTransformerModel.KvElementBytes(s, tq);
            long perToken = VulkanQwen4ExpTransformerModel.KvBytesPerToken(cfg, s, tq);
            Qwen4ExpResidencyPlan Plan(long ctx) => Qwen4ExpResidencyPlan.Create(ggufFile.TensorsByName, cfg, capacity, (int)Math.Min(ctx, int.MaxValue / 2), ram,
                integerDot: device.HasIntegerDotProduct, kvElementBytes: elem);
            long lo = 1024, hi = 1L << 30;   // largest ctx whose plan fits (monotone in ctx)
            if (!Plan(lo).Fits) { lines.Add($"{name} | {perToken} | - | weights do not fit | - | -"); continue; }
            while (hi - lo > 256)
            {
                long mid = (lo + hi) / 2;
                if (Plan(mid).Fits) lo = mid; else hi = mid;
            }
            long served = Math.Min(lo, cfg.MaxSequenceLength);
            long kvOnly = Qwen4ExpResidencyPlan.KvBytes(cfg, 4096, elem) / 4096;
            lines.Add($"{name} | {perToken} | {kvOnly} | {lo} | {served} | {perToken * (double)served / (1L << 30):F2}");
        }
        foreach (var l in lines) _output.WriteLine(l);
        if (Environment.GetEnvironmentVariable("DOTLLM_Q4E_PROBE_OUT") is { Length: > 0 } path) File.WriteAllLines(path, lines);
    }
}
