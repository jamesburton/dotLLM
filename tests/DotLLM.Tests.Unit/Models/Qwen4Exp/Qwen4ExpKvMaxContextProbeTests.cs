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

    /// <summary>
    /// The measured half: for each format in <c>DOTLLM_Q4E_PROBE_FORMATS</c> (default f16,q8_0,tq8,tq4) load the model sized for <c>DOTLLM_Q4E_PROBE_CTX</c> tokens (default
    /// the checkpoint's own window), switch the lazy K/V growth OFF so the whole K/V + indexer window is allocated up front, run one decode step, and report the in-process
    /// heap snapshot (<see cref="VulkanDevice.MemorySnapshot"/>: live bytes against the driver budget), so "fits" is a measurement and not the plan's arithmetic.
    /// Each model is disposed before the next load.
    /// </summary>
    [SkippableFact]
    [Trait("Category", "GPU")]
    public void EagerFullWindow_LoadsAndDecodesOneStep_PerKvFormat()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1 (hold the GPU lock)");
        string? gguf = Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B UD-Q4_K_M not in the HF cache");
        Skip.IfNot(VulkanDevice.IsAvailable(), "no Vulkan device");
        var formats = (Environment.GetEnvironmentVariable("DOTLLM_Q4E_PROBE_FORMATS") ?? "f16,q8_0,tq8,tq4").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        string spvDir = Path.Combine(AppContext.BaseDirectory, "spv");
        using var ggufFile = GgufFile.Open(gguf!);
        var cfg = GgufModelConfigExtractor.Extract(ggufFile.Metadata);
        int ctx = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_Q4E_PROBE_CTX"), out int c) && c > 0 ? c : cfg.MaxSequenceLength;
        using var device = VulkanDevice.Create();
        bool oldLazy = VulkanQwen4ExpTransformerModel.LazyKv;
        int? oldReq = VulkanQwen4ExpTransformerModel.RequestedContextTokens;
        var lines = new List<string> { $"requested window {ctx} tokens, lazy K/V growth OFF", "format | window | K+V+indexer B/token | decode step | KV+indexer GiB | heap snapshot after step | note" };
        try
        {
            VulkanQwen4ExpTransformerModel.LazyKv = false;
            VulkanQwen4ExpTransformerModel.RequestedContextTokens = ctx;
            foreach (string f in formats)
            {
                VulkanQwen4ExpTransformerModel vk;
                if (f.StartsWith("tq", StringComparison.Ordinal))
                {
                    int bits = f[2] - '0';
                    vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, ggufFile, cfg, spvDir, bits);
                    var k = new DotLLM.Engine.KvCache.Codecs.TurboQuantCodec(cfg.HeadDim, bits, 0x5DEECE66DUL);
                    var v = new DotLLM.Engine.KvCache.Codecs.TurboQuantCodec(cfg.HeadDim, bits, 0x5DEECE66DUL ^ DotLLM.Engine.KvCache.Codecs.TurboQuantCodec.VSeedMask);
                    Assert.True(vk.TryUseInPlaceTurboQuantKv(k.MseBits, k.Centroids.ToArray(), k.RotationSigns, v.RotationSigns, k.InvSqrtD, seed: 0x5DEECE66DUL), "TurboQuant in place");
                }
                else
                {
                    var s = f == "q8_0" ? VulkanKvStorage.Q8_0 : f == "f32" ? VulkanKvStorage.F32 : VulkanKvStorage.F16;
                    vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, ggufFile, cfg, spvDir, s);
                }
                using (vk)
                {
                    vk.RebuildDefaultStateForTest();   // eager: allocates the whole window now
                    string note = "", step;
                    try { using var t = vk.Forward([1], [0], -1); step = "ok"; }
                    catch (Exception e) { step = "FAILED"; note = e.GetType().Name + ": " + e.Message; }
                    double gib = vk.InstanceKvBytesPerToken * (double)vk.ContextCapacity / (1L << 30);
                    lines.Add($"{f} | {vk.ContextCapacity} | {vk.InstanceKvBytesPerToken} | {step} | {gib:F2} | {device.MemorySnapshot()} | {note}");
                    _output.WriteLine(lines[^1]);
                }
            }
        }
        finally
        {
            VulkanQwen4ExpTransformerModel.LazyKv = oldLazy;
            VulkanQwen4ExpTransformerModel.RequestedContextTokens = oldReq;
        }
        if (Environment.GetEnvironmentVariable("DOTLLM_Q4E_PROBE_OUT2") is { Length: > 0 } path) File.WriteAllLines(path, lines);
        Assert.DoesNotContain(lines, l => l.Contains("| FAILED |"));
    }
}
