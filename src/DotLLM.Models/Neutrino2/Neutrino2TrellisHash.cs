using System.Buffers.Binary;

namespace DotLLM.Models.Neutrino2;

/// <summary>
/// The Neutrino-2 trellis state→codeword map <c>h</c>: 16-bit state → 14-bit index into the 16384-entry <c>cb128k</c> codebook
/// (#2498). Fermion does not publish <c>h</c>; this table is a <b>black-box fit</b> against the rotated Inkling-2-Mini reference
/// weights (per-rate least squares over 520 training experts on 20 layers; see <c>docs/NEUTRINO2_FORMAT.md</c>, "The trellis
/// hash"). It is an estimate, not a decoded constant: states whose reference statistics cannot separate two codewords may map
/// to the wrong one.
/// </summary>
public static class Neutrino2TrellisHash
{
    /// <summary>Number of trellis states (16-bit).</summary>
    public const int StateCount = 65536;

    /// <summary>Number of codebook entries (14-bit).</summary>
    public const int CodebookSize = 16384;

    private static readonly ushort[] Table = Load();

    /// <summary>The fitted map as a read-only span (128 KB, loaded once).</summary>
    public static ReadOnlySpan<ushort> Map => Table;

    private static ushort[] Load()
    {
        // Diagnostic (#2498 sweep): DOTLLM_N2_HASH_BIN replaces the committed table with another 65,536 x u16 fit.
        string? alt = Environment.GetEnvironmentVariable("DOTLLM_N2_HASH_BIN");
        using Stream s = !string.IsNullOrEmpty(alt) ? File.OpenRead(alt)
            : typeof(Neutrino2TrellisHash).Assembly.GetManifestResourceStream("DotLLM.Models.Neutrino2.trellis-hash.bin")
            ?? throw new InvalidOperationException("Embedded Neutrino-2 trellis hash table is missing.");
        var bytes = new byte[StateCount * 2];
        s.ReadExactly(bytes);
        var t = new ushort[StateCount];
        for (int i = 0; i < StateCount; i++)
        {
            t[i] = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(i * 2));
            if (t[i] >= CodebookSize) throw new InvalidDataException($"Trellis hash entry {i} = {t[i]} is out of range.");
        }
        return t;
    }
}
