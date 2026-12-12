using DotLLM.Core.Models;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Maps a Hugging Face PEFT Gated-DeltaNet LoRA factor pair to the GGUF layout the dotLLM hybrids consume (#2143).
/// </summary>
/// <remarks>
/// <para>
/// HF stores the value heads of <c>linear_attn.*</c> grouped by key head (<c>v = k_head * r + j</c>, <c>r = NVHead / NKHead</c>); llama.cpp's converter
/// (<c>conversion/qwen.py</c>, <c>_LinearAttentionVReorderBase</c>) rewrites them TILED (<c>v = j * NKHead + k_head</c>) so ggml can broadcast, and dotLLM
/// consumes that layout (<c>GatedDeltaNetScan</c>: <c>kh = vh % NKHead</c>). The base weights are converted by reshaping <c>[nk, r, hd]</c> and swapping
/// the first two axes. For a LoRA factor pair (<c>W = B_hf A_hf</c>) the converter has a dedicated branch: the same permutation as a GATHER INDEX,
/// <c>idx = arange(n).reshape(nk, r, hd).permute(1, 0, 2).reshape(n)</c>, applied to the OUTPUT side rows of <c>lora_B</c> (<c>lora_B[idx]</c>) for a projection
/// whose output is value-headed, or to the INPUT side columns of <c>lora_A</c> (<c>lora_A[:, idx]</c>) for <c>out_proj</c>, whose input is value-headed.
/// </para>
/// <list type="table">
/// <item><term><c>in_proj_qkv</c></term><description>PEFT <c>lora_B</c> rows <c>[2*nk*dk, 2*nk*dk + nv*dv)</c> only (the V part of <c>[q | k | v]</c>), head dim <c>dv</c></description></item>
/// <item><term><c>in_proj_z</c></term><description><c>lora_B</c> rows, all, head dim <c>dv</c></description></item>
/// <item><term><c>in_proj_a</c>, <c>in_proj_b</c></term><description><c>lora_B</c> rows, all, head dim 1</description></item>
/// <item><term><c>out_proj</c></term><description><c>lora_A</c> COLUMNS, all, head dim <c>dv</c> (input side; the output is the hidden state)</description></item>
/// </list>
/// <para>
/// In dotLLM storage terms PEFT <c>lora_B</c> is the factor <c>A</c> (<c>[out, rank]</c>) and PEFT <c>lora_A</c> is the factor <c>B</c> (<c>[rank, in]</c>). The runtime
/// delta of <c>out_proj</c> always sees the TILED scan output on CPU, CUDA and Vulkan (the Hadamard rotation permutes only the base GEMM's input), so the permutation
/// does not depend on a fold. q / k, <c>q_proj</c> (fused <c>[q | gate]</c>), the shared expert, the router and the shared gate are not touched by the converter and load verbatim.
/// </para>
/// </remarks>
internal static unsafe class GdnValueHeadLayout
{
    /// <summary>True for the Gated-DeltaNet adapter site names.</summary>
    internal static bool IsGdnSite(string proj) => proj is "in_proj_qkv" or "in_proj_z" or "in_proj_a" or "in_proj_b" or "out_proj";

    /// <summary>The gather index of llama.cpp's LoRA branch: <c>idx[p]</c> = the grouped position that tiled position <c>p</c> reads.</summary>
    internal static int[] TiledGatherIndex(int numKHeads, int vPerK, int headDim)
    {
        var idx = new int[numKHeads * vPerK * headDim];
        // arange(n).reshape(nk, r, hd).permute(1, 0, 2): out[j, k, d] = in[k, j, d].
        int p = 0;
        for (int j = 0; j < vPerK; j++)
            for (int k = 0; k < numKHeads; k++)
                for (int d = 0; d < headDim; d++)
                    idx[p++] = (k * vPerK + j) * headDim + d;
        return idx;
    }

    /// <summary>
    /// Permutes the freshly copied factors of <paramref name="proj"/> in place (HF grouped to GGUF tiled).
    /// </summary>
    /// <param name="proj">Site name.</param>
    /// <param name="layer">Layer index (for messages and the layer-kind check).</param>
    /// <param name="config">The base model config; required (the head counts are not in the adapter).</param>
    /// <param name="aHandle">dotLLM factor A (PEFT lora_B), <c>[outputDim, rank]</c> row-major.</param>
    /// <param name="bHandle">dotLLM factor B (PEFT lora_A), <c>[rank, inputDim]</c> row-major.</param>
    /// <param name="inputDim">Input width.</param>
    /// <param name="outputDim">Output width.</param>
    /// <param name="rank">LoRA rank.</param>
    /// <param name="elemSize">Bytes per factor element (4 or 2).</param>
    internal static void ToGgufLayout(string proj, int layer, ModelConfig? config, nint aHandle, nint bHandle, int inputDim, int outputDim, int rank, int elemSize)
    {
        if (config?.GdnConfig is not { } g)
            throw new InvalidDataException(
                $"PEFT adapter targets Gated-DeltaNet site '{proj}' (layer {layer}), whose factors must be permuted from the Hugging Face grouped value-head order to the GGUF tiled order, "
                + "and the head counts are not in the adapter: pass the base ModelConfig of a Gated-DeltaNet model. The adapter is refused rather than loaded unpermuted.");
        if (config.HybridLayout is { } layout && (uint)layer < (uint)layout.LayerKind.Length && layout.LayerKind[layer] != HybridLayerKind.GatedDeltaNet)
            throw new InvalidDataException($"PEFT adapter targets Gated-DeltaNet site '{proj}' on layer {layer}, which is not a Gated-DeltaNet layer of the base model.");
        int nk = g.NKHead, nv = g.NVHead, dk = g.DState;
        if (nk <= 0 || nv <= 0 || nv % nk != 0 || g.DInner % nv != 0)
            throw new InvalidDataException($"Gated-DeltaNet config of the base model is inconsistent (NKHead={nk}, NVHead={nv}, DInner={g.DInner}).");
        int dv = g.DInner / nv;
        if (dv != dk)
            throw new NotSupportedException($"PEFT Gated-DeltaNet adapters need key and value head dims to match (key {dk}, value {dv}).");
        if (config.GdnValueHeadsHfGrouped && nk != nv)
            throw new NotSupportedException(
                $"PEFT adapter targets Gated-DeltaNet site '{proj}' (layer {layer}), but this model's GDN weights come from the safetensors / Mach1 loader, which keeps the Hugging Face grouped value-head order "
                + $"while the recurrence consumes the tiled order (NKHead {nk} != NVHead {nv}): the base weights themselves are inconsistent on that path, so an adapter cannot be applied correctly. "
                + "Use the GGUF of the model (converted by llama.cpp, which tiles the value heads); tracked in #2196.");
        int r = nv / nk;
        int hidden = config.HiddenSize;
        int vDim = nv * dv;

        switch (proj)
        {
            case "in_proj_qkv":
                Require(proj, layer, inputDim == hidden && outputDim == (2 * nk + nv) * dk, $"{inputDim}x{outputDim} vs {hidden}x{(2 * nk + nv) * dk}");
                PermuteRows((byte*)aHandle, outputDim, rank, elemSize, 2 * nk * dk, TiledGatherIndex(nk, r, dv));
                break;
            case "in_proj_z":
                Require(proj, layer, inputDim == hidden && outputDim == vDim, $"{inputDim}x{outputDim} vs {hidden}x{vDim}");
                PermuteRows((byte*)aHandle, outputDim, rank, elemSize, 0, TiledGatherIndex(nk, r, dv));
                break;
            case "in_proj_a":
            case "in_proj_b":
                Require(proj, layer, inputDim == hidden && outputDim == nv, $"{inputDim}x{outputDim} vs {hidden}x{nv}");
                PermuteRows((byte*)aHandle, outputDim, rank, elemSize, 0, TiledGatherIndex(nk, r, 1));
                break;
            case "out_proj":
                Require(proj, layer, inputDim == vDim && outputDim == hidden, $"{inputDim}x{outputDim} vs {vDim}x{hidden}");
                PermuteColumns((byte*)bHandle, rank, inputDim, elemSize, TiledGatherIndex(nk, r, dv));
                break;
            default:
                throw new ArgumentException($"'{proj}' is not a Gated-DeltaNet site.", nameof(proj));
        }
    }

    private static void Require(string proj, int layer, bool ok, string detail)
    {
        if (!ok) throw new InvalidDataException($"PEFT adapter site '{proj}' on layer {layer} does not fit the base model's Gated-DeltaNet projection (input x output {detail}).");
    }

    /// <summary>Row gather on a <c>[rows, rowElems]</c> matrix: rows <c>[first, first + idx.Length)</c> become <c>new[p] = old[idx[p]]</c>.</summary>
    private static void PermuteRows(byte* data, int rows, int rowElems, int elemSize, int first, int[] idx)
    {
        if (first < 0 || first + idx.Length > rows)
            throw new InvalidDataException($"Gated-DeltaNet row permutation of {idx.Length} rows at {first} exceeds the {rows} rows of the factor.");
        long rowBytes = (long)rowElems * elemSize;
        byte[] copy = new byte[idx.Length * rowBytes];
        fixed (byte* c = copy)
        {
            Buffer.MemoryCopy(data + first * rowBytes, c, copy.Length, copy.Length);
            for (int p = 0; p < idx.Length; p++)
                Buffer.MemoryCopy(c + idx[p] * rowBytes, data + (first + p) * rowBytes, rowBytes, rowBytes);
        }
    }

    /// <summary>Column gather on a <c>[rows, cols]</c> matrix: every row becomes <c>new[p] = old[idx[p]]</c> (idx covers all <paramref name="cols"/>).</summary>
    private static void PermuteColumns(byte* data, int rows, int cols, int elemSize, int[] idx)
    {
        if (idx.Length != cols)
            throw new InvalidDataException($"Gated-DeltaNet column permutation of {idx.Length} columns does not match the {cols} columns of the factor.");
        byte[] row = new byte[(long)cols * elemSize];
        fixed (byte* c = row)
            for (int i = 0; i < rows; i++)
            {
                byte* r0 = data + (long)i * cols * elemSize;
                Buffer.MemoryCopy(r0, c, row.Length, row.Length);
                for (int p = 0; p < cols; p++)
                    Buffer.MemoryCopy(c + (long)idx[p] * elemSize, r0 + (long)p * elemSize, elemSize, elemSize);
            }
    }
}
