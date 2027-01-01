using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Cuda;

/// <summary>
/// Which architectures take the split host's two #2411 paths by default (#2538): the host-side embedding gather (no device copy of the
/// token-embedding table) and the dp4a MMQ decode GEMV on the GPU half. Both were measured on Muse Glimmer only, so pending the owner's
/// decision they are the default there and every other architecture keeps the earlier paths (device table + gather kernel, floating-point
/// decode GEMV) unless a switch opts in. One place, so the load, the load admission and <see cref="CudaAutoSplit"/> agree.
/// </summary>
/// <remarks>
/// Switches (each: <c>1</c>, <c>0</c>, or unset for the architecture default):
/// <list type="bullet">
/// <item><description><c>DOTLLM_CUDA_HYBRID_DEVICE_EMBED</c>: <c>1</c> uploads the table on the split host, <c>0</c> gathers rows on the host for any architecture.</description></item>
/// <item><description><c>DOTLLM_CUDA_HYBRID_LEGACY_GEMV</c>: <c>1</c> keeps the floating-point decode GEMV, <c>0</c> takes the MMQ GEMV for any architecture.</description></item>
/// </list>
/// </remarks>
internal static class HybridSplitPolicy
{
    /// <summary>Reads a three-state switch: <c>1</c> = true, <c>0</c> = false, anything else = unset.</summary>
    internal static bool? ParseSwitch(string? value) => value switch { "1" => true, "0" => false, _ => null };

    /// <summary>Architectures on which the #2411 paths are the default.</summary>
    internal static bool NewPathsAreDefault(ModelConfig config) => config.MuseGlimmer is not null;

    /// <summary>
    /// Whether the split host uploads the token-embedding table. Always true for a table the host gather cannot decode one row at a time
    /// (<see cref="EmbeddingRowDecoder.Supports"/>: I2_S and the other types without self-contained blocks), whatever the switch says.
    /// </summary>
    /// <param name="config">Model configuration.</param>
    /// <param name="embeddingType">Storage type of <c>token_embd.weight</c>.</param>
    /// <param name="deviceEmbedSwitch"><c>DOTLLM_CUDA_HYBRID_DEVICE_EMBED</c>, parsed.</param>
    internal static bool UseDeviceEmbeddingTable(ModelConfig config, QuantizationType embeddingType, bool? deviceEmbedSwitch)
        => !EmbeddingRowDecoder.Supports(embeddingType) || (deviceEmbedSwitch ?? !NewPathsAreDefault(config));

    /// <summary>Whether decode projections on the GPU half keep the floating-point GEMV.</summary>
    /// <param name="config">Model configuration.</param>
    /// <param name="legacyGemvSwitch"><c>DOTLLM_CUDA_HYBRID_LEGACY_GEMV</c>, parsed.</param>
    internal static bool UseLegacyDecodeGemv(ModelConfig config, bool? legacyGemvSwitch) => legacyGemvSwitch ?? !NewPathsAreDefault(config);
}
