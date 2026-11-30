using DotLLM.Core.Configuration;
using DotLLM.Models.Vision;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>Layer-by-layer CPU vs Vulkan comparison (debug aid; opt-in via DOTLLM_VK_TRACE_DEBUG=1; needs gpu + cpu-bench).</summary>
[Collection(GpuCollection.Name)]
public sealed class BonsaiVulkanLayerTraceDebug : IDisposable
{
    private readonly ITestOutputHelper _out;
    private VulkanDevice? _dev;
    public BonsaiVulkanLayerTraceDebug(ITestOutputHelper o) => _out = o;
    public void Dispose() => _dev?.Dispose();

    [SkippableFact]
    public void LayerTrace()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_VK_TRACE_DEBUG") == "1", "debug aid");
        string name = Environment.GetEnvironmentVariable("DOTLLM_VK_TRACE_IMAGE") ?? "news224x168";
        var o = BonsaiVisionFixtures.LoadOracle(name);
        var cpuTrace = new Dictionary<string, float[]>();
        using (var cpu = QwenVlVisionEncoder.Load(Environment.GetEnvironmentVariable("DOTLLM_VK_CPU_MMPROJ") is { Length: > 0 } cm ? cm : BonsaiVisionFixtures.ResolveMmproj(), ThreadingConfig.Auto))
        {
            cpu.Trace = (n, d, r, c) => cpuTrace[n] = d.ToArray();
            using var e = cpu.Encode(o.Image);
        }
        _dev = VulkanDevice.Create();
        using var g = VulkanQwenVlVisionEncoder.Load(_dev, BonsaiVisionFixtures.ResolveMmproj(), BonsaiVulkanVisionKernelTests.ResolveSpvDir());
        g.Trace = (n, d, r, c) =>
        {
            if (!cpuTrace.TryGetValue(n, out var w)) return;
            double num = 0, den = 0;
            for (int i = 0; i < w.Length; i++) { double x = d[i] - w[i]; num += x * x; den += (double)w[i] * w[i]; }
            _out.WriteLine($"{n}: relRMS {Math.Sqrt(num / den):E3}");
        };
        using var ge = g.Encode(o.Image);
    }
}
