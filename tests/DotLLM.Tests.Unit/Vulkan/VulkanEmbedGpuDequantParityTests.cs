using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Discriminating end-to-end parity test for the issue-#147 GPU-side token-embed
/// dequant: uploads a real GGUF's Q4_K/Q6_K token-embed table twice — once via
/// the device dequant shader, once via the legacy CPU dequant
/// (<c>DOTLLM_VULKAN_DISABLE_EMBED_GPU_DEQUANT=1</c>) — and requires the
/// device-resident F32 tables to be BIT-IDENTICAL over a window that spans the
/// kernel's 32768-workgroup dispatch-chunk boundary. Bit parity is what keeps
/// first-forward logits identical to the pre-#147 load path.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanEmbedGpuDequantParityTests
{
    private const string DisableEnv = "DOTLLM_VULKAN_DISABLE_EMBED_GPU_DEQUANT";
    private const string ResidentEnv = "DOTLLM_VULKAN_DISABLE_EMBED_RESIDENT";

    /// <summary>
    /// A quantized token table is NOT widened to F32 (#2410: Muse Glimmer's Q4_K table was a 4.96 GiB F32 copy; rule 2 of CLAUDE.md).
    /// Every format with a gather shader keeps its packed bytes; a format without one (or the A/B env switch) still widens.
    /// Pure predicate: only file existence in the SPIR-V directory is consulted.
    /// </summary>
    [Theory]
    [InlineData(DotLLM.Core.Configuration.QuantizationType.Q4_K, 6656, true)]
    [InlineData(DotLLM.Core.Configuration.QuantizationType.Q6_K, 4096, true)]
    [InlineData(DotLLM.Core.Configuration.QuantizationType.Q8_0, 4096, true)]
    [InlineData(DotLLM.Core.Configuration.QuantizationType.Q4_K, 6600, false)]   // rows must be whole super-blocks
    [InlineData(DotLLM.Core.Configuration.QuantizationType.F16, 4096, false)]
    [InlineData(DotLLM.Core.Configuration.QuantizationType.Q5_K, 4096, false)]   // no Q5_K gather shader
    public void KeepEmbedPackedOnDevice_FollowsGatherShaderAvailability(DotLLM.Core.Configuration.QuantizationType qt, int hidden, bool expected)
    {
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-embedspv-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string? prev = Environment.GetEnvironmentVariable(ResidentEnv);
        try
        {
            foreach (string f in new[] { "q4_k_embed_gather_f32.spv", "q6_k_embed_gather_f32.spv", "q8_0_embed_gather_f32.spv" })
                File.WriteAllBytes(Path.Combine(dir, f), [0]);
            Environment.SetEnvironmentVariable(ResidentEnv, null);
            Assert.Equal(expected, VulkanWeights.KeepEmbedPackedOnDevice(qt, hidden, dir));
            Assert.False(VulkanWeights.KeepEmbedPackedOnDevice(qt, hidden, null));
            Environment.SetEnvironmentVariable(ResidentEnv, "1");
            Assert.False(VulkanWeights.KeepEmbedPackedOnDevice(qt, hidden, dir));
        }
        finally
        {
            Environment.SetEnvironmentVariable(ResidentEnv, prev);
            Directory.Delete(dir, true);
        }
    }

    [SkippableFact]
    public void EmbedTable_GpuDequant_BitIdenticalToCpuPath()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);

        string modelPath = TestModelSizeCap.EnvPath("DOTLLM_VULKAN_EMBED_PARITY_MODEL")
            ?? TestModelSizeCap.Gate("C:/Development/gguf-cache/Llama-3.2-3B-Instruct-IQ4_XS.gguf") ?? ""; // Q6_K token_embd; default gated too (#2450)
        Skip.If(!File.Exists(modelPath), $"Parity model not found at {modelPath}");

        using var gguf = GgufFile.Open(modelPath);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var weights = TransformerWeights.LoadFromGguf(gguf, config);

        using var device = VulkanDevice.Create();

        // Compare a window that covers > MaxBlocksPerDispatch super-blocks so a
        // broken chunk offset cannot pass: 40960 blocks × 256 elements.
        long tableElems = (long)weights.VocabSize * weights.HiddenSize;
        int compareElems = (int)Math.Min(tableElems, 40960L * 256);

        string? prev = Environment.GetEnvironmentVariable(DisableEnv);
        string? prevResident = Environment.GetEnvironmentVariable(ResidentEnv);
        try
        {
            // This test compares the two WIDENING paths, so the packed-resident table (the default since #2410) is switched off.
            Environment.SetEnvironmentVariable(ResidentEnv, "1");
            Environment.SetEnvironmentVariable(DisableEnv, null);
            using var gpuWeights = VulkanWeights.Upload(device, weights, numLayers: 1, spvDir: spvDir);
            Assert.StartsWith("gpu-", VulkanWeights.LastTokenEmbedDequantPath, StringComparison.Ordinal);
            float[] gpuTable = new float[compareElems];
            device.Download(gpuWeights.TokenEmbedding, gpuTable);

            Environment.SetEnvironmentVariable(DisableEnv, "1");
            using var cpuWeights = VulkanWeights.Upload(device, weights, numLayers: 1, spvDir: spvDir);
            Assert.Equal("cpu", VulkanWeights.LastTokenEmbedDequantPath);
            float[] cpuTable = new float[compareElems];
            device.Download(cpuWeights.TokenEmbedding, cpuTable);

            for (int i = 0; i < compareElems; i++)
            {
                if (BitConverter.SingleToInt32Bits(cpuTable[i]) != BitConverter.SingleToInt32Bits(gpuTable[i]))
                    Assert.Fail($"Embed table mismatch at element {i} (row {i / weights.HiddenSize}): " +
                                $"cpu={cpuTable[i]:G9} gpu={gpuTable[i]:G9}");
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable(DisableEnv, prev);
            Environment.SetEnvironmentVariable(ResidentEnv, prevResident);
        }
    }
}
