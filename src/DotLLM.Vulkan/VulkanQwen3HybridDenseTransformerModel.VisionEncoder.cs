using DotLLM.Core.Configuration;
using DotLLM.Core.Vision;

namespace DotLLM.Vulkan;

/// <summary>Vision-encoder provider of the Qwen3.5 hybrid dense Vulkan model (Bonsai 2.5 27B; issue #2073).</summary>
public sealed partial class VulkanQwen3HybridDenseTransformerModel : IImageEncoderProvider
{
    /// <summary>
    /// Builds the Vulkan Qwen3-VL ViT (<see cref="VulkanQwenVlVisionEncoder"/>) on this model's device. An mmproj whose projector is not <c>qwen3vl_merger</c>, or a device the encoder's kernels
    /// do not fit, throws <see cref="NotSupportedException"/> so <c>VisionSupport.LoadEncoderFor</c> falls back to the CPU encoder; <c>DOTLLM_VISION_DEVICE=cpu</c> is handled by the callers.
    /// </summary>
    public IImageEncoder CreateImageEncoder(string mmprojPath, ImageOverLimit overLimit)
    {
        if (_spvDir.Length == 0) throw new NotSupportedException("the Vulkan vision encoder needs the model's SPIR-V directory, which this model instance was not given");
        return VulkanQwenVlVisionEncoder.Load(_device, mmprojPath, _spvDir, overLimit);
    }
}
