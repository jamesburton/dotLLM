using DotLLM.Core.Configuration;
using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// Row order of an adapter's <c>q_proj</c> / <c>k_proj</c> up-projection (#2200). llama.cpp's converter permutes the q/k rows of Llama-family checkpoints
/// (HF <c>rotate_half</c> pairing -> interleaved NORM-RoPE pairing), so an adapter is only correct on a base whose rows are in the same order.
/// </summary>
public enum LoraQkRowOrder : byte
{
    /// <summary>No q/k site, or an adapter built programmatically whose creator stated no order: not checked.</summary>
    Unspecified = 0,

    /// <summary>Hugging Face order (PEFT directories; GGUFs of architectures the converter does not permute; safetensors bases).</summary>
    HuggingFace = 1,

    /// <summary>llama.cpp's permuted order (<c>LlamaModel.permute</c>): GGUF row <c>h*hd + 2i + c</c> is HF row <c>h*hd + c*hd/2 + i</c>.</summary>
    LlamaCppPermuted = 2,
}

/// <summary>Which bases are permuted, and the admission check that an adapter's q/k order matches its base (#2200).</summary>
public static class LoraQkRowOrders
{
    /// <summary>
    /// True when <paramref name="config"/> describes a base whose q/k rows are in llama.cpp's permuted order: a GGUF of an architecture whose converter
    /// permutes (<c>llama</c> incl. HF Mistral / Mixtral, <c>mistral3</c>, <c>granite</c>, <c>granitemoe</c>, <c>smollm3</c>, <c>llada</c>). The safetensors
    /// loader keeps HF order and sets NeoX RoPE for the same architectures, so the effective RoPE type tells the two apart; MLA bases (DeepSeek, NORM but
    /// never permuted) are excluded. The classification of every NORM architecture is pinned by <c>NormRopeArchitectureClassificationTests</c>.
    /// </summary>
    /// <param name="config">The base model's configuration.</param>
    public static bool BaseRowsArePermuted(ModelConfig config)
        => IsPermutingArchitecture(config.Architecture)
           && config.MlaConfig is null
           && config.PositionEncodingType == PositionEncodingType.RoPE
           && config.RoPEConfig is { Type: RoPEType.Norm };

    /// <summary>Architectures whose llama.cpp converter permutes q/k (when the base came from a GGUF).</summary>
    /// <param name="architecture">The architecture.</param>
    public static bool IsPermutingArchitecture(Architecture architecture)
        => architecture is Architecture.Llama or Architecture.Mistral or Architecture.Mixtral
            or Architecture.Granite or Architecture.GraniteMoe or Architecture.SmolLM3 or Architecture.MuseGlimmer;

    /// <summary>The q/k row order of the base described by <paramref name="config"/>.</summary>
    /// <param name="config">The base model's configuration.</param>
    public static LoraQkRowOrder For(ModelConfig config) => BaseRowsArePermuted(config) ? LoraQkRowOrder.LlamaCppPermuted : LoraQkRowOrder.HuggingFace;

    /// <summary>
    /// Throws <see cref="LoraNotSupportedException"/> when <paramref name="adapter"/> has q/k sites in a stated row order that differs from the order of
    /// <paramref name="config"/>'s base (an adapter loaded for one model and offered to another after a swap, or loaded while no model config was current).
    /// Applying it would add the delta to the wrong rows.
    /// </summary>
    /// <param name="config">The configuration of the model that would run the adapter.</param>
    /// <param name="adapter">The adapter.</param>
    public static void RequireMatches(ModelConfig config, ILoraAdapter adapter)
    {
        var concrete = LoraAdapter.AsConcrete(adapter);
        if (concrete is null || concrete.QkRowOrder == LoraQkRowOrder.Unspecified) return;
        var expected = For(config);
        if (concrete.QkRowOrder == expected) return;
        throw new LoraNotSupportedException(
            $"LoRA adapter '{adapter.Name}' has its q_proj / k_proj rows in {Describe(concrete.QkRowOrder)}, but this {config.Architecture} model "
            + $"({(expected == LoraQkRowOrder.LlamaCppPermuted ? "a llama.cpp GGUF" : "Hugging Face row order")}) needs {Describe(expected)}; applying it would add the "
            + "delta to the wrong rows (#2200). The adapter was loaded for a different base (or while no model was active): unload it and load it again "
            + "with this model active.");
    }

    private static string Describe(LoraQkRowOrder order) => order switch
    {
        LoraQkRowOrder.LlamaCppPermuted => "llama.cpp's permuted order",
        LoraQkRowOrder.HuggingFace => "Hugging Face order",
        _ => "an unstated order",
    };
}
