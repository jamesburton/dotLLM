using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Precision rule 2 (CLAUDE.md, #2083): the official Bonsai 2.5 Q4_0 MTP head (<c>blk.64.*</c>) must sit on the Vulkan device in
/// its packed on-disk format, not widened to F32. Gated on the real checkpoint; skips cleanly without it.
/// </summary>
[Trait("Category", "GPU")]
[Trait("Category", "RealModel")]
[Collection("VulkanKernels")]
public sealed class VulkanBonsai25MtpHeadResidencyTests
{
    private readonly ITestOutputHelper _out;

    public VulkanBonsai25MtpHeadResidencyTests(ITestOutputHelper output) => _out = output;

    private static long HeadSourceBytes(GgufFile gguf, int headBlock)
    {
        string prefix = $"blk.{headBlock}.";
        long bytes = 0;
        foreach (var t in gguf.Tensors)
            if (t.Name.StartsWith(prefix, StringComparison.Ordinal))
                bytes += Dequantize.RowByteSize(t.Shape.ElementCount, t.QuantizationType);
        return bytes;
    }

    private static long LoadHeadBytes(string path, string spvDir, out int headBlock)
    {
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        headBlock = config.NumLayers;   // the trunk count excludes the nextn block, which is appended after it
        using var device = VulkanDevice.Create();
        using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
        Assert.True(model.SupportsMtp, "Checkpoint must carry an MTP head.");
        return model.MtpHeadWeightBytes;
    }

    [SkippableFact]
    public void Q4_0MtpHead_StaysPackedOnDevice()
    {
        string? path = TestFixtureResolver.ResolveFile(["DOTLLM_BONSAI2_MTP_GGUF", "DOTLLM_BONSAI25_PQ2_0_GGUF"], "prism-ml", "Ternary-Bonsai-2.5-27B-GGUF",
            ["Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf"], extraDirectories: null).Path;
        Skip.If(path is null, "Bonsai 2.5 PQ2_0-mtp checkpoint not found.");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);

        long packed = LoadHeadBytes(path!, spvDir, out int headBlock);
        long source;
        using (var gguf = GgufFile.Open(path!)) source = HeadSourceBytes(gguf, headBlock);
        _out.WriteLine($"head block blk.{headBlock}: device AllocatedBytes = {packed:N0} ({packed / 1048576.0:F1} MiB), packed GGUF bytes = {source:N0} ({source / 1048576.0:F1} MiB), ratio {(double)packed / source:F3}");

        Assert.True(source > 0, "no blk.<head> tensors found");
        // Packed residency, exact: the head tensors (norm vectors are F32 in the file) upload byte for byte.
        Assert.Equal(source, packed);

        // Negative control (substitution): the F32 widening arm must be far larger, so the bound above can fail.
        bool old = VulkanQwen3MoeHybridWeights.LegacyPackedEnabled;
        try
        {
            VulkanQwen3MoeHybridWeights.LegacyPackedEnabled = false;
            long widened = LoadHeadBytes(path!, spvDir, out _);
            _out.WriteLine($"negative control (legacy packed off): {widened:N0} bytes, ratio {(double)widened / source:F2}");
            Assert.True(widened > 3L * source, "control arm did not expand; the residency bound is not discriminating");
        }
        finally { VulkanQwen3MoeHybridWeights.LegacyPackedEnabled = old; }
    }
}
