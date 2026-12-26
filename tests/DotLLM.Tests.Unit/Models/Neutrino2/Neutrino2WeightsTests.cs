using System.Buffers.Binary;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using DotLLM.Models.Neutrino2;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Neutrino2;

/// <summary>Neutrino-2 container header parsing (#2498) on small synthetic files of both flavours.</summary>
public sealed class Neutrino2WeightsTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-n2-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string Write(string name, byte[] bytes)
    {
        string p = Path.Combine(_dir, name);
        File.WriteAllBytes(p, bytes);
        return p;
    }

    /// <summary>Builds a Mac container: magic, u64 header length, JSON, then payloads at the stated offsets.</summary>
    internal static byte[] BuildMac(params (string Name, string DType, long[] Shape, byte[] Data)[] tensors)
    {
        // Offsets are computed after the header; pad the header to 256 bytes so it does not depend on its own length.
        const int dataStart = 4096;
        long off = dataStart;
        var parts = new List<string>();
        foreach (var t in tensors)
        {
            parts.Add($"{{\"name\":\"{t.Name}\",\"offset\":{off},\"nbytes\":{t.Data.Length},\"dtype\":\"{t.DType}\",\"shape\":[{string.Join(",", t.Shape)}]}}");
            off += t.Data.Length;
        }
        string json = $"{{\"format\":\"fermion_v51_mac_v1\",\"config\":{{\"model_type\":\"inkling2_loop\"}},\"entries\":[{string.Join(",", parts)}]}}";
        byte[] prefix = Neutrino2Weights.EncodeMacPrefix(json);
        Assert.True(prefix.Length <= dataStart);
        var file = new byte[off];
        prefix.CopyTo(file, 0);
        off = dataStart;
        foreach (var t in tensors) { t.Data.CopyTo(file, off); off += t.Data.Length; }
        return file;
    }

    /// <summary>Builds a server container: magic, u32 zlib length, SHA-256(zlib), zlib JSON at 44, zero pad, sequential payload.</summary>
    internal static byte[] BuildServer(bool corruptHeaderHash = false, long? totalBytesOverride = null, int jsonPad = 0,
        long? qBytesOverride = null)
    {
        byte[] alpha = Enumerable.Range(0, 8).Select(i => (byte)(i * 3)).ToArray();
        byte[] q = Enumerable.Range(0, 6).Select(i => (byte)(0xA0 + i)).ToArray();
        string Sha(byte[] b) => Convert.ToHexStringLower(SHA256.HashData(b));
        int headerBytes = jsonPad > 0 ? 1 << 20 : 1024; // 64 MiB of spaces deflates to about 64 KiB
        long total = totalBytesOverride ?? headerBytes + alpha.Length + q.Length;
        string json =
            "{\"format\":\"fermion_v51_wire_v1\",\"total_bytes\":" + total + ",\"header_bytes\":" + headerBytes + "," +
            "\"mg_mode\":\"q8_g64\",\"entries\":[" +
            $"[[\"L00\",\"dn::alpha\",\"array\",\"<f2\",[2,2]],{alpha.Length},\"{Sha(alpha)}\"]," +
            "[[\"L00\",\"dn::kind\",\"const\",\"<U14\",\"v51_hyb_l16_tb\"],0,null]," +
            $"[[\"side\",\"norm.weight\",\"side_v51\",{{\"mode\":\"native\",\"shape\":[3]}}],{qBytesOverride ?? q.Length},\"{Sha(q)}\"]]}}" +
            new string(' ', jsonPad);
        byte[] z;
        using (var ms = new MemoryStream())
        {
            using (var zs = new ZLibStream(ms, CompressionLevel.Optimal, leaveOpen: true)) zs.Write(Encoding.UTF8.GetBytes(json));
            z = ms.ToArray();
        }
        var file = new byte[headerBytes + alpha.Length + q.Length];
        Neutrino2Weights.ServerMagic.CopyTo(file);
        BinaryPrimitives.WriteUInt32LittleEndian(file.AsSpan(8), (uint)z.Length);
        SHA256.HashData(z).CopyTo(file, 12);
        if (corruptHeaderHash) file[12] ^= 1;
        z.CopyTo(file, Neutrino2Weights.ServerHeaderOffset);
        alpha.CopyTo(file, headerBytes);
        q.CopyTo(file, headerBytes + alpha.Length);
        return file;
    }

    [Fact]
    public void Mac_ParsesEntries_AndMapsPayloadInPlace()
    {
        byte[] a = [1, 2, 3, 4, 5, 6, 7, 8];
        byte[] b = Enumerable.Range(0, 324).Select(i => (byte)i).ToArray();
        string p = Write("m.weights", BuildMac(("L00.sg.gu", "<f4", [2], a), ("L00.Q.gu", "<f4", [9, 9], b)));
        using var w = Neutrino2Weights.Open(p);
        Assert.Equal(Neutrino2Flavor.Mac, w.Flavor);
        Assert.Equal("fermion_v51_mac_v1", w.Format);
        Assert.Equal(2, w.Entries.Count);
        var q = w["L00.Q.gu"];
        Assert.Equal("<f4", q.DType);
        Assert.Equal([9L, 9L], q.Shape);
        Assert.Equal(4096 + 8, q.Offset);
        Assert.True(w.Bytes(q).SequenceEqual(b));
        Assert.True(w.Bytes(w["L00.sg.gu"]).SequenceEqual(a));
        Assert.Null(w.VerifySha256(q));
        Assert.Equal("inkling2_loop", w.Header.RootElement.GetProperty("config").GetProperty("model_type").GetString());
    }

    [Fact]
    public void Server_ParsesSequentialOffsets_KindsAndSha()
    {
        string p = Write("s.weights", BuildServer());
        using var w = Neutrino2Weights.Open(p);
        Assert.Equal(Neutrino2Flavor.Server, w.Flavor);
        Assert.Equal("fermion_v51_wire_v1", w.Format);
        Assert.Equal(3, w.Entries.Count);

        var alpha = w["L00/dn::alpha"];
        Assert.Equal(1024, alpha.Offset);
        Assert.Equal(8, alpha.Bytes);
        Assert.Equal([2L, 2L], alpha.Shape);
        Assert.True(w.VerifySha256(alpha));

        var kind = w["L00/dn::kind"];
        Assert.Equal("const", kind.Kind);
        Assert.Equal(0, kind.Bytes);
        Assert.Equal("v51_hyb_l16_tb", kind.Value!.Value.GetString());

        var side = w["side/norm.weight"];
        Assert.Equal("side_v51", side.Kind);
        Assert.Equal(1024 + 8, side.Offset); // the zero-byte const does not advance the cursor
        Assert.Equal("native", side.Value!.Value.GetProperty("mode").GetString());
        Assert.True(w.VerifySha256(side));
    }

    [Fact]
    public void Server_VerifySha256_DetectsPayloadCorruption()
    {
        byte[] f = BuildServer();
        f[1024 + 3] ^= 0x40;
        using var w = Neutrino2Weights.Open(Write("c.weights", f));
        Assert.False(w.VerifySha256(w["L00/dn::alpha"]));
        Assert.True(w.VerifySha256(w["side/norm.weight"]));
    }

    [Fact]
    public void Server_RejectsCorruptHeaderHash()
    {
        string p = Write("h.weights", BuildServer(corruptHeaderHash: true));
        Assert.Throws<InvalidDataException>(() => Neutrino2Weights.Open(p));
    }

    [Fact]
    public void Server_RejectsTotalBytesMismatch()
    {
        string p = Write("t.weights", BuildServer(totalBytesOverride: 999_999));
        Assert.Throws<InvalidDataException>(() => Neutrino2Weights.Open(p));
    }

    [Fact]
    public void RejectsUnknownMagic()
    {
        string p = Write("x.weights", Encoding.ASCII.GetBytes("GGUF0000000000000000"));
        Assert.Throws<InvalidDataException>(() => Neutrino2Weights.Open(p));
    }

    [Fact]
    public void Mac_RejectsEntryWhoseSizeOverflowsTheBoundsAdd()
    {
        // offset + nbytes wraps negative, so the old "Offset + Bytes > FileLength" check accepted it (mutant-verified).
        byte[] file = BuildMac(("a", "<f2", [2], new byte[4]));
        string json = Encoding.UTF8.GetString(file, 16, (int)BinaryPrimitives.ReadUInt64LittleEndian(file.AsSpan(8)));
        string bad = json.Replace("\"nbytes\":4", $"\"nbytes\":{long.MaxValue - 100}");
        Assert.NotEqual(json, bad);
        byte[] prefix = Neutrino2Weights.EncodeMacPrefix(bad);
        var f2 = (byte[])file.Clone();
        Array.Clear(f2, 0, 4096);
        prefix.CopyTo(f2, 0);
        var ex = Assert.Throws<InvalidDataException>(() => Neutrino2Weights.Open(Write("ovf.weights", f2)));
        Assert.Contains("outside the file", ex.Message);
    }

    [Fact]
    public void Mac_RejectsNegativeEntrySize()
    {
        byte[] file = BuildMac(("a", "<f2", [2], new byte[4]));
        string json = Encoding.UTF8.GetString(file, 16, (int)BinaryPrimitives.ReadUInt64LittleEndian(file.AsSpan(8)));
        byte[] prefix = Neutrino2Weights.EncodeMacPrefix(json.Replace("\"nbytes\":4", "\"nbytes\":-4"));
        Array.Clear(file, 0, 4096);
        prefix.CopyTo(file, 0);
        Assert.Throws<InvalidDataException>(() => Neutrino2Weights.Open(Write("neg.weights", file)));
    }

    [Fact]
    public void Server_RejectsNegativeEntrySize()
    {
        string p = Write("sneg.weights", BuildServer(qBytesOverride: -6));
        var ex = Assert.Throws<InvalidDataException>(() => Neutrino2Weights.Open(p));
        Assert.Contains("negative nbytes", ex.Message);
    }

    [Fact]
    public void Server_RejectsHeaderThatInflatesPastTheCap()
    {
        // Otherwise-valid header padded with JSON whitespace past 64 MiB: it opens without the cap (mutant-verified), so the
        // assertion below is the cap's, not a parse failure's.
        string ok = Write("pad-ok.weights", BuildServer(jsonPad: 1 << 20));
        using (Neutrino2Weights.Open(ok)) { }
        string p = Write("bomb.weights", BuildServer(jsonPad: Neutrino2Weights.MaxServerHeaderJsonBytes + 1));
        var ex = Assert.Throws<InvalidDataException>(() => Neutrino2Weights.Open(p));
        Assert.Contains("inflates past", ex.Message);
    }
}
