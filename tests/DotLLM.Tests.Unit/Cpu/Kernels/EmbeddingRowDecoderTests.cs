using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Cpu.Kernels;

/// <summary>
/// #2538 (review 1.2): a token-embedding row is addressed by ELEMENT in the tensor's block stream. When <c>hidden</c> is not a whole number of
/// blocks a row starts inside a block, and <c>id * RowByteSize(hidden)</c> (integer division) reads the wrong bytes without any error. The oracle
/// is the whole table decoded in one call, which is what the device path does for such a table (<c>CudaWeights.UploadAndDequant</c>).
/// </summary>
public sealed unsafe class EmbeddingRowDecoderTests
{
    // Random payload with every block's F16 scale(s) forced finite, so values compare exactly and differ from block to block.
    private static byte[] Table(QuantizationType qt, long elements, int seed)
    {
        int g = EmbeddingRowDecoder.BlockElements(qt);
        Assert.Equal(0, elements % g);
        int blockBytes = checked((int)Dequantize.RowByteSize(g, qt));
        var bytes = new byte[elements / g * blockBytes];
        new Random(seed).NextBytes(bytes);
        int[] scaleOffsets = qt switch
        {
            QuantizationType.Q8_0 => [0],                 // d, then 32 int8
            QuantizationType.Q4_K => [0, 2],              // d, dmin, scales[12], qs[128]
            QuantizationType.Q6_K => [208],               // ql[128], qh[64], scales[16], d
            _ => throw new ArgumentOutOfRangeException(nameof(qt)),
        };
        for (int b = 0; b < bytes.Length / blockBytes; b++)
            foreach (int o in scaleOffsets)
                BitConverter.TryWriteBytes(bytes.AsSpan(b * blockBytes + o), (Half)(0.01f * (b + 1)));
        return bytes;
    }

    [Theory]
    [InlineData(QuantizationType.Q8_0, 48, 10)]    // 1.5 blocks per row: odd rows start mid-block
    [InlineData(QuantizationType.Q4_K, 384, 4)]    // K-quant, hidden % 256 == 128 (the case CudaWeights.cs keeps off the row kernel)
    [InlineData(QuantizationType.Q6_K, 320, 4)]    // hidden % 256 == 64: rows start at four different offsets within a block
    [InlineData(QuantizationType.Q4_K, 100, 64)]   // a row shorter than a block: up to three rows inside one block
    [InlineData(QuantizationType.Q4_K, 512, 3)]    // aligned control: the block walk is not taken
    [InlineData(QuantizationType.Q8_0, 64, 5)]     // aligned control
    public void Row_IsTheElementRangeOfTheWholeTableDecode(QuantizationType qt, int hidden, int vocab)
    {
        long elements = (long)hidden * vocab;
        byte[] table = Table(qt, elements, seed: hidden * 31 + vocab);
        var whole = new float[elements];
        var row = new float[hidden];
        fixed (byte* p = table)
        {
            Dequantize.ToFloat32((nint)p, elements, qt, whole);
            Assert.All(whole, v => Assert.True(float.IsFinite(v)));
            for (int id = 0; id < vocab; id++)
            {
                Array.Fill(row, float.NaN);
                EmbeddingRowDecoder.DecodeRow((nint)p, qt, hidden, id, row);
                Assert.True(whole.AsSpan(id * hidden, hidden).SequenceEqual(row), $"{qt} hidden {hidden}: row {id} differs from the whole-table decode");
            }
        }
        // The fixture can tell rows apart: no two rows of the table are equal, so a wrong row cannot pass.
        for (int a = 0; a < vocab; a++)
            for (int b = a + 1; b < vocab; b++)
                Assert.False(whole.AsSpan(a * hidden, hidden).SequenceEqual(whole.AsSpan(b * hidden, hidden)), $"rows {a} and {b} are identical");
    }

    [Fact]
    public void UnalignedFixture_IsNotReadableByRowByteSizeAddressing()
    {
        // Substitution control: the pre-fix addressing (id * RowByteSize(hidden)) really lands on other bytes for these shapes. For Q4_K hidden 384,
        // RowByteSize is one block (144 bytes), so "row 1" would start at element 256, not 384.
        Assert.Equal(144, Dequantize.RowByteSize(384, QuantizationType.Q4_K));
        Assert.NotEqual(384L * 144 / 256, Dequantize.RowByteSize(384, QuantizationType.Q4_K));
        byte[] table = Table(QuantizationType.Q4_K, 384 * 4, seed: 7);
        var whole = new float[384 * 4];
        var wrong = new float[256];
        fixed (byte* p = table)
        {
            Dequantize.ToFloat32((nint)p, whole.Length, QuantizationType.Q4_K, whole);
            Dequantize.ToFloat32((nint)p + 144, 256, QuantizationType.Q4_K, wrong);   // where the old code read row 1 from
        }
        Assert.False(whole.AsSpan(384, 256).SequenceEqual(wrong));
        Assert.True(whole.AsSpan(256, 256).SequenceEqual(wrong));
    }

    [Fact]
    public void I2_S_IsRefusedByName_BecauseARowHasNoScaleOfItsOwn()
    {
        Assert.False(EmbeddingRowDecoder.Supports(QuantizationType.I2_S));
        Assert.Equal(0, EmbeddingRowDecoder.BlockElements(QuantizationType.NVFP4));
        var ex = Assert.Throws<NotSupportedException>(() => EmbeddingRowDecoder.DecodeRow(0, QuantizationType.I2_S, 128, 0, new float[128]));
        Assert.Contains("I2_S", ex.Message);

        // Why: two rows of 128 ternary codes (32 bytes each) and the tensor's one float scale after them. Decoding row 0 alone takes its
        // "scale" from the first four bytes of row 1 (codes), not from the tail.
        var table = new byte[32 + 32 + 4];
        Array.Fill(table, (byte)0xAA, 0, 32);   // every code 2 => +scale
        Array.Fill(table, (byte)0x55, 32, 32);  // every code 1 => 0
        BitConverter.TryWriteBytes(table.AsSpan(64), 0.5f);
        var whole = new float[256];
        var alone = new float[128];
        fixed (byte* p = table)
        {
            Dequantize.ToFloat32((nint)p, 256, QuantizationType.I2_S, whole);
            Dequantize.ToFloat32((nint)p, 128, QuantizationType.I2_S, alone);
        }
        Assert.All(whole.Take(128), v => Assert.Equal(0.5f, v));
        Assert.NotEqual(0.5f, alone[0]);   // 0x55555555 read as a float, not the scale
    }
}
