using System.Buffers.Binary;

namespace DotLLM.Models.Neutrino2;

/// <summary>
/// The Neutrino-2 trellis state→code map <c>h</c>: 16-bit state → 16-bit code (lut row, signs, rotation; see
/// <see cref="Neutrino2Codecs.TrellisCodeword"/>) (#2498). Fermion does not publish <c>h</c>. This table was <b>measured</b> by
/// running data-only-edited local copies of the server weights in Fermion's runtime as a black box (crafted embed tail rows with
/// attention and experts zeroed, so the logits expose the codeword of every crafted state; allowed by James, 2026-12-26). It is a
/// bijection onto all 65,536 codes; see <c>docs/NEUTRINO2_FORMAT.md</c>, "The trellis hash".
/// </summary>
public static class Neutrino2TrellisHash
{
    /// <summary>Number of trellis states (16-bit).</summary>
    public const int StateCount = 65536;


    private static readonly ushort[] Table = Load();

    /// <summary>The measured map as a read-only span (128 KB, loaded once).</summary>
    public static ReadOnlySpan<ushort> Map => Table;

    private static ushort[] Load()
    {
        // Diagnostic (#2498 sweep): DOTLLM_N2_HASH_BIN replaces the committed table with another 65,536 x u16 code table.
        string? alt = Environment.GetEnvironmentVariable("DOTLLM_N2_HASH_BIN");
        using Stream s = !string.IsNullOrEmpty(alt) ? File.OpenRead(alt)
            : typeof(Neutrino2TrellisHash).Assembly.GetManifestResourceStream("DotLLM.Models.Neutrino2.trellis-code.bin")
            ?? throw new InvalidOperationException("Embedded Neutrino-2 trellis hash table is missing.");
        var bytes = new byte[StateCount * 2];
        s.ReadExactly(bytes);
        var t = new ushort[StateCount];
        for (int i = 0; i < StateCount; i++)
        {
            t[i] = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(i * 2));
        }
        return t;
    }
}
