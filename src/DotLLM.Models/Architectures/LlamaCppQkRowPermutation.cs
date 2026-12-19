using System.Buffers;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;

namespace DotLLM.Models.Architectures;

/// <summary>
/// The q/k row permutation llama.cpp's converter applies to Llama-family checkpoints, applied to a LoRA adapter so that its rows line up with the base
/// (#2200).
/// </summary>
/// <remarks>
/// <para>
/// <c>convert_hf_to_gguf.py</c> <c>LlamaModel.modify_tensors</c> (<c>undo_permute = True</c>) rewrites <c>q_proj</c> with <c>permute(w, n_head, n_head)</c> and
/// <c>k_proj</c> with <c>permute(w, n_head, n_kv_head)</c>, where <c>permute</c> reshapes the rows to <c>[heads, 2, head_dim / 2]</c> and swaps the last two
/// axes: GGUF row <c>h*hd + 2i + c</c> is HF row <c>h*hd + c*hd/2 + i</c>. That turns HF's <c>rotate_half</c> pairing into the interleaved pairing of NORM
/// RoPE, which is what dotLLM runs these GGUFs with (<see cref="RoPEType.Norm"/>). <c>convert_lora_to_gguf.py</c> pushes adapter tensors through the same
/// <c>modify_tensors</c>, so an adapter GGUF of such an architecture has its <c>lora_b</c> permuted; a PEFT directory is in HF order.
/// </para>
/// <para>
/// The loaders convert the stored up-projection (<c>lora_B</c> / <c>lora_b</c>, dotLLM's A, <c>[out, rank]</c>) and the DoRA magnitude vector of every
/// <c>q_proj</c> / <c>k_proj</c> site from the order their source is in to the order of the base, and record the result in
/// <see cref="LoraAdapter.QkRowOrder"/>; admission refuses the adapter on a base of the other order. Which bases are permuted:
/// <see cref="LoraQkRowOrders.BaseRowsArePermuted"/>. The DoRA row norm <c>||W0 + s*B*A||</c> is formed later against the base, so it pairs base row
/// <c>o</c> with the converted adapter row <c>o</c> automatically.
/// </para>
/// </remarks>
internal static unsafe class LlamaCppQkRowPermutation
{
    /// <summary>
    /// Element count of one site's stored up-projection, as the LOADER knows it from the source tensor's shape (independent of the adapter's rank
    /// bookkeeping), or null when the site is unknown to the source.
    /// </summary>
    internal delegate long? UpProjectionElements(int layer, string proj, LoraRegion region);

    /// <summary>
    /// Converts the q/k sites of <paramref name="adapter"/> from <paramref name="source"/> to the order of <paramref name="config"/>'s base and records it.
    /// Without a config the factors stay in <paramref name="source"/> order (recorded as such, so admission can still refuse a mismatch).
    /// </summary>
    internal static void ConvertToBaseOrder(LoraAdapter adapter, LoraQkRowOrder source, ModelConfig? config, UpProjectionElements elements)
    {
        bool hasQk = false;
        foreach (var (_, proj, _, _) in adapter.EnumerateWeights() ?? [])
            hasQk |= proj is "q_proj" or "k_proj";
        if (!hasQk) { adapter.QkRowOrder = LoraQkRowOrder.Unspecified; return; }
        var target = config is null ? source : LoraQkRowOrders.For(config);
        if (target != source)
            Permute(adapter, config!, inverse: source == LoraQkRowOrder.LlamaCppPermuted, elements);
        adapter.QkRowOrder = target;
    }

    private static void Permute(LoraAdapter adapter, ModelConfig config, bool inverse, UpProjectionElements elements)
    {
        foreach (var (layer, proj, region, w) in adapter.EnumerateWeights()!)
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
                    $"LoRA adapter layer {layer} '{proj}' has {rows} output rows, which does not split into {heads} heads of an even head_dim {config.HeadDim}; "
                    + "cannot apply llama.cpp's q/k row permutation for this base.");

            // The row width comes from the source tensor's own shape, never from adapter-wide rank bookkeeping: with per-site ranks (rank_pattern) the
            // adapter's Rank is a maximum, and a row size taken from it would read and write past this site's buffer. The two must agree, or we stop.
            long count = elements(layer, proj, region)
                ?? throw new InvalidOperationException($"LoRA layer {layer} '{proj}' ({region}): the loader has no source shape for this site.");
            if (count % rows != 0)
                throw new InvalidDataException($"LoRA layer {layer} '{proj}': up-projection has {count} elements, not a multiple of {rows} rows.");
            long siteRank = count / rows;
            int bookkept = LoraAdapterMath.SiteRank(adapter, w);
            if (siteRank != bookkept)
                throw new InvalidOperationException(
                    $"LoRA layer {layer} '{proj}': the stored up-projection has rank {siteRank} but the adapter reports rank {bookkept} for this site; "
                    + "refusing to permute rows of an unknown width (#2200).");

            PermuteRows((byte*)w.AHandle, heads, rows / heads, siteRank * elemBytes, inverse);
            if (w.HasMagnitude)
                PermuteRows((byte*)w.MagnitudeHandle, heads, rows / heads, sizeof(float), inverse);   // DoRA m is [out] F32: one value per row
        }
    }

    /// <summary>
    /// In place, per head of <paramref name="headDim"/> rows of <paramref name="rowBytes"/> bytes: forward is llama.cpp's
    /// <c>permute(w, n_head, n_head_kv)</c> (<c>dst[2i + c] = src[c*hd/2 + i]</c>), inverse undoes it (<c>dst[c*hd/2 + i] = src[2i + c]</c>).
    /// </summary>
    internal static void PermuteRows(byte* data, int heads, int headDim, long rowBytes, bool inverse = false)
    {
        int half = headDim / 2;
        long headBytes = headDim * rowBytes;
        byte[] rented = ArrayPool<byte>.Shared.Rent(checked((int)headBytes));
        try
        {
            fixed (byte* tmp = rented)
            {
                for (int h = 0; h < heads; h++)
                {
                    byte* head = data + h * headBytes;
                    Buffer.MemoryCopy(head, tmp, headBytes, headBytes);
                    for (int i = 0; i < half; i++)
                        for (int c = 0; c < 2; c++)
                        {
                            long hfRow = c * half + i, ggufRow = 2 * i + c;
                            long from = inverse ? ggufRow : hfRow, to = inverse ? hfRow : ggufRow;
                            Buffer.MemoryCopy(tmp + from * rowBytes, head + to * rowBytes, rowBytes, rowBytes);
                        }
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// GGUF <c>general.architecture</c> values whose llama.cpp converter permutes q/k, so an adapter GGUF made by <c>convert_lora_to_gguf.py</c> for that
    /// architecture is in <see cref="LoraQkRowOrder.LlamaCppPermuted"/> order. Mirrors <see cref="LoraQkRowOrders.IsPermutingArchitecture"/>.
    /// </summary>
    internal static bool IsPermutingGgufArchitecture(string arch) => arch.ToLowerInvariant() is
        "llama" or "llada" or "mistral" or "mistral3" or "mixtral" or "granite" or "granitemoe" or "smollm3" or "muse-glimmer";
}
