using DotLLM.Core.Configuration;

namespace DotLLM.Cpu.Kernels;

/// <summary>
/// Decodes one row of a token-embedding table straight from its stored blocks (#2538). A quantized tensor is a stream of fixed-size
/// blocks over its elements in row-major order, so row <c>r</c> starts at element <c>r * hidden</c>: on a block boundary only when
/// <c>hidden</c> is a whole number of blocks. <see cref="Dequantize.RowByteSize"/> integer-divides, so addressing a row as
/// <c>r * RowByteSize(hidden)</c> reads the wrong bytes for any other width (a K-quant table with <c>hidden % 256 != 0</c>; llama.cpp's
/// quantizer does not write those, other writers can). This decoder addresses by element and walks the blocks a row straddles.
/// </summary>
public static unsafe class EmbeddingRowDecoder
{
    /// <summary>
    /// Elements per self-contained block of <paramref name="quantType"/>, or 0 when a row of that type cannot be decoded on its own:
    /// I2_S keeps one scale for the whole tensor after the packed codes (a per-row decode would read the next row's codes as the scale),
    /// and NVFP4 / TERN_B64_F16 / handle-backed types are not verified here.
    /// </summary>
    /// <param name="quantType">Storage type of the table.</param>
    /// <returns>Block size in elements (1 for the float types), or 0 for unsupported.</returns>
    public static int BlockElements(QuantizationType quantType) => quantType switch
    {
        QuantizationType.F32 or QuantizationType.F16 or QuantizationType.BF16 => 1,
        QuantizationType.Q4_0 or QuantizationType.Q4_1 or QuantizationType.Q5_0 or QuantizationType.Q5_1 or QuantizationType.Q8_0
            or QuantizationType.IQ4_NL or QuantizationType.MXFP4 => QuantFormat.LegacyGroupSize,
        QuantizationType.Q2_K or QuantizationType.Q3_K or QuantizationType.Q4_K or QuantizationType.Q5_K or QuantizationType.Q6_K
            or QuantizationType.IQ4_XS or QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS or QuantizationType.IQ2_S
            or QuantizationType.IQ1_S or QuantizationType.IQ1_M or QuantizationType.IQ3_XXS or QuantizationType.IQ3_S => QuantFormat.KQuantGroupSize,
        QuantizationType.PQ2_0 or QuantizationType.PTQ1_0 => QuantFormat.TernaryGroupSize,
        QuantizationType.Q2_0 => QuantFormat.Q2_0GroupSize,
        _ => 0,
    };

    /// <summary>Whether <see cref="DecodeRow"/> can decode a row of this type.</summary>
    /// <param name="quantType">Storage type of the table.</param>
    /// <returns>True when rows are decodable one at a time.</returns>
    public static bool Supports(QuantizationType quantType) => BlockElements(quantType) > 0;

    /// <summary>Decodes row <paramref name="row"/> of a <c>[vocab, hidden]</c> table to float32.</summary>
    /// <param name="table">Start of the tensor data.</param>
    /// <param name="quantType">Storage type.</param>
    /// <param name="hiddenSize">Elements per row.</param>
    /// <param name="row">Row (token id). The caller bounds-checks it against the vocabulary.</param>
    /// <param name="dest">Receives <paramref name="hiddenSize"/> values.</param>
    /// <exception cref="NotSupportedException">The type cannot be decoded a row at a time (see <see cref="BlockElements"/>).</exception>
    public static void DecodeRow(nint table, QuantizationType quantType, int hiddenSize, long row, Span<float> dest)
    {
        int g = BlockElements(quantType);
        if (g == 0)
            throw new NotSupportedException($"A {quantType} token-embedding table cannot be decoded one row at a time (its rows are not self-contained blocks).");
        long blockBytes = Dequantize.RowByteSize(g, quantType);
        long first = row * hiddenSize;   // element offset of the row in the tensor
        if (hiddenSize % g == 0)
        {
            Dequantize.ToFloat32(table + (nint)(first / g * blockBytes), hiddenSize, quantType, dest);
            return;
        }

        // The row starts and ends inside blocks: decode each block it touches and keep the row's part.
        Span<float> block = stackalloc float[QuantFormat.KQuantGroupSize];
        block = block[..g];
        long b = first / g;
        int skip = (int)(first % g), done = 0;
        while (done < hiddenSize)
        {
            Dequantize.ToFloat32(table + (nint)(b * blockBytes), g, quantType, block);
            int take = Math.Min(g - skip, hiddenSize - done);
            block.Slice(skip, take).CopyTo(dest[done..]);
            done += take;
            skip = 0;
            b++;
        }
    }
}
