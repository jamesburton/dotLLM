using System.Buffers.Binary;
using System.IO.Compression;
using System.IO.MemoryMappedFiles;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace DotLLM.Models.Neutrino2;

/// <summary>Which of Fermion Research's two Neutrino-2 containers a file is.</summary>
public enum Neutrino2Flavor
{
    /// <summary><c>neutrino-2-mac.weights</c>: magic <c>FV51MAC1</c>, u64 header length, plain JSON header with explicit offsets.</summary>
    Mac = 0,

    /// <summary><c>neutrino-2-server.weights</c>: magic <c>FERMV510</c>, zlib JSON header at offset 44, sequential payload with SHA-256.</summary>
    Server = 1,
}

/// <summary>One tensor (or constant) in a Neutrino-2 container.</summary>
/// <param name="Group">Server: the entry's group (<c>L00</c>, <c>L0.self_attn.q_proj.linear</c>, <c>side</c>, ...). Mac: empty.</param>
/// <param name="Name">Entry name within its group (Mac: the full name, e.g. <c>L00.attn.q.pay</c>).</param>
/// <param name="Kind">Server: <c>array</c>, <c>const</c>, <c>vocab</c> or <c>side_v51</c>. Mac: always <c>array</c>.</param>
/// <param name="DType">NumPy dtype string (<c>&lt;f2</c>, <c>|u1</c>, ...); empty for <c>vocab</c>/<c>side_v51</c> blobs.</param>
/// <param name="Shape">Array shape (empty for constants and blobs).</param>
/// <param name="Offset">Absolute byte offset of the payload in the file.</param>
/// <param name="Bytes">Payload length in bytes (0 for constants).</param>
/// <param name="Sha256">Lower-case hex SHA-256 of the payload (server only; <c>null</c> otherwise).</param>
/// <param name="Value">For constants and blobs: the JSON value (a string, number array or descriptor object), detached from the document.</param>
public sealed record Neutrino2Entry(
    string Group, string Name, string Kind, string DType, long[] Shape, long Offset, long Bytes, string? Sha256, JsonElement? Value)
{
    /// <summary>Lookup key: <c>Group/Name</c> for server entries, <c>Name</c> for Mac entries.</summary>
    public string Key => Group.Length == 0 ? Name : Group + "/" + Name;
}

/// <summary>
/// Read-only, memory-mapped reader for Fermion Research's Neutrino-2 <c>.weights</c> containers (epic #2494, phase 1 #2498).
/// Parses the header of either flavour into an entry table and hands out spans over the mapped payload; nothing is copied
/// or widened. The byte layouts and codecs are documented in <c>docs/NEUTRINO2_FORMAT.md</c>.
/// </summary>
public sealed unsafe class Neutrino2Weights : IDisposable
{
    /// <summary>Mac container magic.</summary>
    public static ReadOnlySpan<byte> MacMagic => "FV51MAC1"u8;

    /// <summary>Server container magic.</summary>
    public static ReadOnlySpan<byte> ServerMagic => "FERMV510"u8;

    /// <summary>Offset of the zlib-compressed JSON header in a server container.</summary>
    public const int ServerHeaderOffset = 44;

    /// <summary>
    /// Cap on the decompressed server header JSON (64 MiB). The real header inflates to well under 1 MiB; the cap stops a crafted
    /// zlib stream from inflating without bound.
    /// </summary>
    public const int MaxServerHeaderJsonBytes = 64 << 20;

    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _view;
    private readonly byte* _base;
    private readonly Dictionary<string, Neutrino2Entry> _byKey;
    private bool _disposed;
    private readonly string _path = "";

    /// <summary>Container flavour.</summary>
    public Neutrino2Flavor Flavor { get; }

    /// <summary>The header's <c>format</c> string (<c>fermion_v51_mac_v1</c> or <c>fermion_v51_wire_v1</c>).</summary>
    public string Format { get; }

    /// <summary>File length in bytes.</summary>
    public long FileLength { get; }

    /// <summary>Entries in header order.</summary>
    public IReadOnlyList<Neutrino2Entry> Entries { get; }

    /// <summary>The parsed header (top-level fields other than <c>entries</c> stay available here, e.g. <c>config</c>, <c>attn_bits</c>).</summary>
    public JsonDocument Header { get; }

    private Neutrino2Weights(string path)
    {
        // An HF snapshot entry is a symlink (sometimes two deep). Map the final target explicitly, as ModelResolver does, and take
        // the length from the opened handle: FileInfo.Length of a link is the link's own size.
        path = FinalTarget(path);
        _path = path;
        var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        FileLength = fs.Length;
        _mmf = MemoryMappedFile.CreateFromFile(fs, null, 0, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: false);
        try
        {
            _view = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* p = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
            _base = p + _view.PointerOffset;
            DotLLM.Models.Gguf.GgufFile.RegisterExternalMapping((nint)_base, FileLength, _path);   // direct disk-to-device loads (#2509, rule 3)

            var magic = new ReadOnlySpan<byte>(_base, (int)Math.Min(8, FileLength));
            List<Neutrino2Entry> entries;
            if (magic.SequenceEqual(MacMagic))
            {
                Flavor = Neutrino2Flavor.Mac;
                (Header, entries) = ParseMac(_base, FileLength);
            }
            else if (magic.SequenceEqual(ServerMagic))
            {
                Flavor = Neutrino2Flavor.Server;
                (Header, entries) = ParseServer(_base, FileLength);
            }
            else
            {
                throw new InvalidDataException("Not a Neutrino-2 .weights container: unknown magic.");
            }

            Format = Header.RootElement.TryGetProperty("format", out var f) ? f.GetString() ?? "" : "";
            Entries = entries;
            _byKey = new Dictionary<string, Neutrino2Entry>(entries.Count, StringComparer.Ordinal);
            foreach (var e in entries)
            {
                // Untrusted header: compare without the add, which can overflow for a crafted nbytes near long.MaxValue.
                if (e.Offset < 0 || e.Bytes < 0 || e.Offset > FileLength || e.Bytes > FileLength - e.Offset)
                    throw new InvalidDataException($"Neutrino-2 entry '{e.Key}' lies outside the file ({e.Offset}+{e.Bytes} > {FileLength}).");
                if (!_byKey.TryAdd(e.Key, e))
                    throw new InvalidDataException($"Neutrino-2 entry '{e.Key}' appears twice.");
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private static string FinalTarget(string path)
    {
        try { return new FileInfo(path).ResolveLinkTarget(returnFinalTarget: true)?.FullName ?? path; }
        catch (IOException) { return path; }
        catch (UnauthorizedAccessException) { return path; }
    }

    /// <summary>Opens and parses a container of either flavour.</summary>
    public static Neutrino2Weights Open(string path) => new(path);

    /// <summary>Looks up an entry by <see cref="Neutrino2Entry.Key"/>.</summary>
    public bool TryGet(string key, out Neutrino2Entry entry) => _byKey.TryGetValue(key, out entry!);

    /// <summary>
    /// Locates one expert's trellis payload in a <b>server</b> container (#2498): experts of rate <c>r</c> are stored in index
    /// order in <c>{layer}/{kind}::p_r{r}</c>, each as <paramref name="rows"/> × (<paramref name="cols"/>/576) blocks, row-major.
    /// <paramref name="kind"/> is <c>gu</c> (gate/up) or <c>dn</c> (down).
    /// </summary>
    public Neutrino2ExpertTrellis ExpertTrellis(int layer, string kind, int expert, int rows, int cols)
    {
        if (Flavor != Neutrino2Flavor.Server) throw new InvalidOperationException("Expert trellis payloads are read from the server container.");
        string g = $"L{layer:00}/{kind}::";
        var rates = Bytes(this[g + "rates"]);
        if ((uint)expert >= (uint)rates.Length) throw new ArgumentOutOfRangeException(nameof(expert));
        int rate = (sbyte)rates[expert], rank = 0;
        for (int e = 0; e < expert; e++) if ((sbyte)rates[e] == rate) rank++;
        int blocksPerRow = cols / Neutrino2Codecs.TrellisBlockWeights;
        long expertBytes = (long)rows * blocksPerRow * Neutrino2Codecs.TrellisBlockBytes(rate);
        var pay = Bytes(this[g + $"p_r{rate}"]);
        var alpha = Bytes(this[g + "alpha"]);
        return new Neutrino2ExpertTrellis(pay.Slice(checked((int)(rank * expertBytes)), checked((int)expertBytes)),
            alpha.Slice(expert * rows * 2, rows * 2), rate, blocksPerRow);
    }

    /// <summary>Looks up an entry by key or throws <see cref="KeyNotFoundException"/>.</summary>
    public Neutrino2Entry this[string key] =>
        _byKey.TryGetValue(key, out var e) ? e : throw new KeyNotFoundException($"Neutrino-2 entry '{key}' not found.");

    /// <summary>The entry's payload, in place in the mapped file.</summary>
    public ReadOnlySpan<byte> Bytes(Neutrino2Entry e)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (e.Bytes > int.MaxValue) throw new NotSupportedException($"Entry '{e.Key}' is larger than 2 GiB; use Pointer().");
        return new ReadOnlySpan<byte>(_base + e.Offset, (int)e.Bytes);
    }

    /// <summary>The entry's payload pointer, in place in the mapped file (valid until dispose).</summary>
    public byte* Pointer(Neutrino2Entry e)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _base + e.Offset;
    }

    /// <summary>Recomputes the entry's SHA-256 and compares it to the header's. Returns <c>null</c> when the header carries none (Mac).</summary>
    public bool? VerifySha256(Neutrino2Entry e)
    {
        if (e.Sha256 is null) return null;
        Span<byte> hash = stackalloc byte[32];
        SHA256.HashData(Bytes(e), hash);
        return Convert.ToHexStringLower(hash) == e.Sha256;
    }

    // ------------------------------------------------------------------ parsing

    internal static (JsonDocument Header, List<Neutrino2Entry> Entries) ParseMac(byte* p, long length)
    {
        if (length < 16) throw new InvalidDataException("Truncated Neutrino-2 Mac header.");
        ulong n = BinaryPrimitives.ReadUInt64LittleEndian(new ReadOnlySpan<byte>(p + 8, 8));
        if (n == 0 || n > (ulong)(length - 16) || n > int.MaxValue) throw new InvalidDataException("Bad Neutrino-2 Mac header length.");
        var doc = JsonDocument.Parse(new ReadOnlyMemory<byte>(new ReadOnlySpan<byte>(p + 16, (int)n).ToArray()));
        var list = new List<Neutrino2Entry>();
        foreach (var je in doc.RootElement.GetProperty("entries").EnumerateArray())
        {
            list.Add(new Neutrino2Entry(
                Group: "",
                Name: je.GetProperty("name").GetString()!,
                Kind: "array",
                DType: je.GetProperty("dtype").GetString()!,
                Shape: je.GetProperty("shape").EnumerateArray().Select(x => x.GetInt64()).ToArray(),
                Offset: je.GetProperty("offset").GetInt64(),
                Bytes: je.GetProperty("nbytes").GetInt64(),
                Sha256: null,
                Value: null));
        }
        return (doc, list);
    }

    internal static (JsonDocument Header, List<Neutrino2Entry> Entries) ParseServer(byte* p, long length)
    {
        // Prefix: magic[8], u32 LE compressed-header length, SHA-256[32] of the compressed header, zlib stream at 44.
        if (length < ServerHeaderOffset + 2) throw new InvalidDataException("Truncated Neutrino-2 server header.");
        uint zlen = BinaryPrimitives.ReadUInt32LittleEndian(new ReadOnlySpan<byte>(p + 8, 4));
        if (zlen == 0 || zlen > length - ServerHeaderOffset) throw new InvalidDataException("Bad Neutrino-2 server header length.");
        var zbytes = new ReadOnlySpan<byte>(p + ServerHeaderOffset, (int)zlen);
        Span<byte> hh = stackalloc byte[32];
        SHA256.HashData(zbytes, hh);
        if (!hh.SequenceEqual(new ReadOnlySpan<byte>(p + 12, 32)))
            throw new InvalidDataException("Neutrino-2 server header SHA-256 mismatch.");
        byte[] json;
        using (var src = new UnmanagedMemoryStream(p + ServerHeaderOffset, zlen))
        using (var z = new ZLibStream(src, CompressionMode.Decompress))
        using (var dst = new MemoryStream())
        {
            var buf = new byte[81920];
            int r;
            while ((r = z.Read(buf, 0, buf.Length)) > 0)
            {
                if (dst.Length + r > MaxServerHeaderJsonBytes)
                    throw new InvalidDataException($"Neutrino-2 server header inflates past {MaxServerHeaderJsonBytes} bytes.");
                dst.Write(buf, 0, r);
            }
            json = dst.ToArray();
        }
        var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        long off = root.GetProperty("header_bytes").GetInt64();
        if (off < ServerHeaderOffset + zlen || off > length) throw new InvalidDataException("Bad Neutrino-2 server header_bytes.");
        if (root.TryGetProperty("total_bytes", out var tb) && tb.GetInt64() != length)
            throw new InvalidDataException($"Neutrino-2 server file is {length} bytes; header says {tb.GetInt64()}.");

        var list = new List<Neutrino2Entry>();
        foreach (var je in root.GetProperty("entries").EnumerateArray())
        {
            // [[group, name, kind, dtype, value-or-shape], nbytes, sha256]
            var d = je[0];
            string group = d[0].GetString()!, name = d[1].GetString()!, kind = d[2].GetString()!;
            long nb = je[1].GetInt64();
            if (nb < 0) throw new InvalidDataException($"Neutrino-2 server entry '{group}/{name}' has negative nbytes {nb}.");
            string? sha = je[2].ValueKind == JsonValueKind.String ? je[2].GetString() : null;
            string dtype = "";
            long[] shape = [];
            JsonElement? value = null;
            if (kind == "array")
            {
                dtype = d[3].GetString()!;
                shape = d[4].EnumerateArray().Select(x => x.GetInt64()).ToArray();
            }
            else if (kind == "const")
            {
                dtype = d[3].GetString()!;
                value = d[4].Clone();
            }
            else
            {
                // vocab / side_v51: d[3] is the descriptor object
                value = d[3].Clone();
            }
            list.Add(new Neutrino2Entry(group, name, kind, dtype, shape, off, nb, sha, value));
            off = checked(off + nb);
        }
        if (off != length)
            throw new InvalidDataException($"Neutrino-2 server payload ends at {off}, file is {length} bytes.");
        return (doc, list);
    }

    /// <summary>Releases the mapping.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_view is not null)
        {
            if (_base != null) DotLLM.Models.Gguf.GgufFile.UnregisterExternalMapping((nint)_base);
            if (_base != null) _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _view.Dispose();
        }
        _mmf?.Dispose();
        Header?.Dispose();
    }

    /// <summary>Encodes a Mac container header (test/synthetic helper): magic, u64 length, JSON bytes.</summary>
    internal static byte[] EncodeMacPrefix(string json)
    {
        byte[] j = Encoding.UTF8.GetBytes(json);
        var b = new byte[16 + j.Length];
        MacMagic.CopyTo(b);
        BinaryPrimitives.WriteUInt64LittleEndian(b.AsSpan(8), (ulong)j.Length);
        j.CopyTo(b, 16);
        return b;
    }
}

/// <summary>One expert's trellis payload (row-major blocks), its per-row f16 <c>alpha</c>, rate and blocks per row.</summary>
public readonly ref struct Neutrino2ExpertTrellis(ReadOnlySpan<byte> payload, ReadOnlySpan<byte> alphaF16, int rate, int blocksPerRow)
{
    /// <summary>Row-major trellis blocks of this expert.</summary>
    public ReadOnlySpan<byte> Payload { get; } = payload;
    /// <summary>Per-output-row f16 scale.</summary>
    public ReadOnlySpan<byte> AlphaF16 { get; } = alphaF16;
    /// <summary>Bits per 4-weight step (4..8).</summary>
    public int Rate { get; } = rate;
    /// <summary>Trellis blocks per row.</summary>
    public int BlocksPerRow { get; } = blocksPerRow;
    /// <summary>Block <paramref name="b"/> of row <paramref name="row"/>.</summary>
    public ReadOnlySpan<byte> Block(int row, int b)
    {
        int bb = Neutrino2Codecs.TrellisBlockBytes(Rate);
        return Payload.Slice((row * BlocksPerRow + b) * bb, bb);
    }
    /// <summary>Row <paramref name="row"/>'s alpha.</summary>
    public float Alpha(int row) => Neutrino2Codecs.F16(AlphaF16, row);
}
