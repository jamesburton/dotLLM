using DotLLM.Models.Vision;
using Xunit;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>The CPU-tower substitution for a device encoder without adapter hooks is loud (issue #2170): a warning per request naming both sides and the cost, and a counter.</summary>
public sealed class VisionLoraFallbackTests
{
    [Fact]
    public void Warn_WritesOneLineNamingTheDeviceEncoderTheAdapterAndTheCost_AndCountsIt()
    {
        long before = VisionLoraFallback.Count;
        using var sink = new StringWriter();
        VisionLoraFallback.Warn("SomeDeviceEncoder", "my-adapter", sink);
        string text = sink.ToString();
        Assert.Equal(before + 1, VisionLoraFallback.Count);
        Assert.StartsWith("warning: ", text, StringComparison.Ordinal);
        Assert.Contains("SomeDeviceEncoder", text, StringComparison.Ordinal);
        Assert.Contains("my-adapter", text, StringComparison.Ordinal);
        Assert.Contains("CPU vision tower", text, StringComparison.Ordinal);
        Assert.Contains("slower", text, StringComparison.Ordinal);
        Assert.Single(text.TrimEnd().Split('\n'));
    }
}
