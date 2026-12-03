using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;

namespace DotLLM.Models.Architectures;

/// <summary>
/// The q/k row permutation llama.cpp's converter applies to Llama-family checkpoints, applied to a Hugging Face PEFT adapter so that it lines up with a
/// GGUF base (#2200).
/// </summary>
/// <remarks>
/// <para>
/// <c>convert_hf_to_gguf.py</c> <c>LlamaModel.modify_tensors</c> (<c>undo_permute = True</c>) rewrites <c>q_proj</c> with <c>permute(w, n_head, n_head)</c> and
/// <c>k_proj</c> with <c>permute(w, n_head, n_kv_head)</c>, where <c>permute</c> reshapes the rows to <c>[heads, 2, head_dim / 2]</c> and swaps the last two
/// axes: GGUF row <c>h*hd + 2i + c</c> is HF row <c>h*hd + c*hd/2 + i</c>. That turns HF's <c>rotate_half</c> pairing into the interleaved pairing of NORM
/// RoPE, which is what dotLLM runs these GGUFs with (<see cref="RoPEType.Norm"/>). <c>convert_lora_to_gguf.py</c> pushes adapter tensors through the same
/// <c>modify_tensors</c>, so an adapter GGUF's <c>lora_b</c> is already permuted; a PEFT directory is not, and its q/k <c>lora_B</c> (dotLLM's A, <c>[out, r]</c>)
/// must get the same row permutation or the delta lands on the wrong rows.
/// </para>
/// <para>
/// Which bases: the architectures whose llama.cpp converter permutes (<c>LlamaModel</c> and subclasses with <c>undo_permute</c> left true: <c>llama</c> (HF
/// Llama, Mistral, Mixtral), <c>mistral3</c> (<c>Ministral3Model</c>), <c>granite</c> / <c>granitemoe</c>, <c>smollm3</c>; <c>llada</c> uses the identical
/// <c>LLaDAModel.permute</c>), and only when the config came from a GGUF: the safetensors loader keeps HF order and sets <see cref="RoPEType.NeoX"/> for the
/// same architectures, so the effective RoPE type is the discriminator. Mistral's consolidated format (<c>undo_permute = False</c>) is stored interleaved
/// already, so its GGUF has the same layout. Not affected: DeepSeek-V2/V3 (NORM, but HF already stores the rope dims interleaved and the converter does
/// not permute), and every NEOX architecture (Qwen, Phi, Gemma, OLMo 2, ...).
/// </para>
/// </remarks>
internal static unsafe class LlamaCppQkRowPermutation
{
    /// <summary>
    /// True when <paramref name="config"/> describes a GGUF base whose q/k rows are in llama.cpp's permuted order rather than Hugging Face order.
    /// </summary>
    internal static bool BaseRowsArePermuted(ModelConfig config)
        => config.Architecture is Architecture.Llama or Architecture.Mistral or Architecture.Mixtral
               or Architecture.Granite or Architecture.GraniteMoe or Architecture.SmolLM3
           && config.MlaConfig is null
           && config.PositionEncodingType == PositionEncodingType.RoPE
           && config.RoPEConfig is { Type: RoPEType.Norm };

    /// <summary>
    /// Permutes the up-projection rows (<c>lora_B</c>, dotLLM's A buffer) of every <c>q_proj</c> / <c>k_proj</c> entry of a PEFT-loaded
    /// <paramref name="adapter"/> into llama.cpp's order when <see cref="BaseRowsArePermuted"/> holds. A no-op otherwise. Must run exactly once, on adapters
    /// read from a Hugging Face PEFT directory (never on an adapter GGUF, which <c>convert_lora_to_gguf.py</c> already permuted).
    /// </summary>
    internal static void ApplyToPeftAdapter(LoraAdapter adapter, ModelConfig config)
    {
        if (!BaseRowsArePermuted(config)) return;
        var entries = adapter.EnumerateWeights();
        if (entries is null) return;
        foreach (var (layer, proj, _, w) in entries)
        {
            int heads = proj switch
            {
                "q_proj" => config.NumAttentionHeads,
                "k_proj" => config.NumKvHeads,
                _ => 0,
            };
            if (heads == 0) continue;
            if (w.ATransposedHandle != 0)
                throw new InvalidOperationException($"LoRA layer {layer} '{proj}': the q/k row permutation must run before a transposed A copy is built.");
            int elemBytes = w.ResolvedAWeightDType switch
            {
                LoraWeightDType.F32 => 4,
                LoraWeightDType.F16 or LoraWeightDType.BF16 => 2,
                var d => throw new NotSupportedException($"LoRA layer {layer} '{proj}': cannot permute an up-projection stored as {d}."),
            };
            int rows = w.OutputDim;
            if (rows != heads * config.HeadDim || rows % (2 * heads) != 0)
                throw new InvalidDataException(
                    $"PEFT adapter layer {layer} '{proj}' has {rows} output rows, which does not split into {heads} heads of an even head_dim {config.HeadDim}; "
                    + "cannot apply llama.cpp's q/k row permutation for this GGUF base.");
            PermuteRows((byte*)w.AHandle, heads, rows / heads, (long)adapter.Rank * elemBytes);
        }
    }

    /// <summary>
    /// In place: <c>dst[h*hd + 2i + c] = src[h*hd + c*hd/2 + i]</c> for each head <c>h</c>, <c>i &lt; hd/2</c>, <c>c ∈ {0, 1}</c>; rows of
    /// <paramref name="rowBytes"/> bytes. Exactly llama.cpp's <c>permute(w, n_head, n_head_kv)</c> with <paramref name="heads"/> already resolved.
    /// </summary>
    internal static void PermuteRows(byte* data, int heads, int headDim, long rowBytes)
    {
        int half = headDim / 2;
        long headBytes = headDim * rowBytes;
        byte[] scratch = new byte[headBytes];
        fixed (byte* tmp = scratch)
        {
            for (int h = 0; h < heads; h++)
            {
                byte* head = data + h * headBytes;
                Buffer.MemoryCopy(head, tmp, headBytes, headBytes);
                for (int i = 0; i < half; i++)
                    for (int c = 0; c < 2; c++)
                        Buffer.MemoryCopy(tmp + (long)(c * half + i) * rowBytes, head + (long)(2 * i + c) * rowBytes, rowBytes, rowBytes);
            }
        }
    }
}
