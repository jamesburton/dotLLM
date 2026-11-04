using DotLLM.ChunkReuse;
using DotLLM.ChunkReuse.Backends;
using DotLLM.ChunkReuse.Store;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Models;
using DotLLM.Engine.KvCache;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>
/// The F16 mode of the Vulkan chunk backend, CPU half: storage-mode selection, refusal messages, the backend tag in the entry and the
/// fingerprint, and the assembler over an F16-rounding backend (RNE write, saturation at +-65504, no infinities, idempotent round
/// trip). The device half is <see cref="F16ChunkBackendTestsGpu"/>.
/// </summary>
public sealed class F16ChunkBackendTests : IDisposable
{
    private const string Fingerprint = "f16-test-fingerprint";
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-chunkf16-" + Guid.NewGuid().ToString("N"));

    public F16ChunkBackendTests() => Directory.CreateDirectory(_scratch);

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    // ------------------------------------------------------------------------------------------------ tags and fingerprints

    [Fact]
    public void Tags_F16IsItsOwnWellFormedStoreTag_AndIsVulkan()
    {
        Assert.Equal("vulkan-f16", ChunkBackendTags.VulkanF16);
        Assert.True(FileChunkStore.IsWellFormedBackendTag(ChunkBackendTags.VulkanF16));
        Assert.True(ChunkBackendTags.IsVulkan(ChunkBackendTags.Vulkan));
        Assert.True(ChunkBackendTags.IsVulkan(ChunkBackendTags.VulkanF16));
        Assert.False(ChunkBackendTags.IsVulkan(ChunkBackendTags.Cpu));
        Assert.False(ChunkBackendTags.IsVulkan(null));
        Assert.Equal(ChunkBackendTags.Vulkan, VulkanChunkBackend.TagFor(VulkanKvStorage.F32));
        Assert.Equal(ChunkBackendTags.VulkanF16, VulkanChunkBackend.TagFor(VulkanKvStorage.F16));
    }

    [Fact]
    public void Fingerprint_F16Backend_DiffersFromCpuAndVulkanF32()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        string cpu = ChunkFingerprint.Compute(tiny.Config, "m", "F32", "tok", ChunkBackendTags.Cpu);
        string f32 = ChunkFingerprint.Compute(tiny.Config, "m", "F32", "tok", ChunkBackendTags.Vulkan);
        string f16 = ChunkFingerprint.Compute(tiny.Config, "m", "F32", "tok", ChunkBackendTags.VulkanF16);
        Assert.Equal(3, new[] { cpu, f32, f16 }.Distinct().Count());
        Assert.Equal(f16, ChunkFingerprint.Compute(tiny.Config, "m", "F32", "tok", ChunkBackendTags.VulkanF16)); // deterministic
    }

    [Fact]
    public void StoreKey_F16Entry_IsNotAnF32Hit()
    {
        // Keys carry the backend tag (and the store header too): an F16-encoded entry never answers an F32-Vulkan or CPU lookup.
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        var store = new FileChunkStore(Path.Combine(_scratch, "store"));
        int[] ids = [3, 17, 5];
        string fp = ChunkFingerprint.Compute(tiny.Config, "m", "F32", "tok", ChunkBackendTags.VulkanF16);
        ChunkKvEntry entry = ChunkKvEntryFor(tiny, ids, fp, ChunkBackendTags.VulkanF16, seed: 1);
        ChunkKey f16Key = Key(tiny, fp, ids, ChunkBackendTags.VulkanF16);
        store.Put(f16Key, entry);
        Assert.True(store.Contains(f16Key));
        Assert.False(store.Contains(Key(tiny, fp, ids, ChunkBackendTags.Vulkan)));
        Assert.False(store.Contains(Key(tiny, fp, ids, ChunkBackendTags.Cpu)));
        Assert.True(store.TryGet(f16Key, out ChunkKvEntry? back));
        Assert.Equal(ChunkBackendTags.VulkanF16, back!.Backend);
    }

    // ------------------------------------------------------------------------------------------------ mode selection and refusals

    [Fact]
    public void CheckStorage_Matching_Accepted()
    {
        VulkanChunkBackend.CheckStorage(VulkanKvStorage.F32, VulkanKvStorage.F32, hasCompactWindows: false);
        VulkanChunkBackend.CheckStorage(VulkanKvStorage.F16, VulkanKvStorage.F16, hasCompactWindows: false);
    }

    [Theory]
    [InlineData(VulkanKvStorage.F16, VulkanKvStorage.F32)]
    [InlineData(VulkanKvStorage.F32, VulkanKvStorage.F16)]
    public void CheckStorage_Mismatch_NamesBothModes(VulkanKvStorage actual, VulkanKvStorage configured)
    {
        string msg = Assert.Throws<NotSupportedException>(() => VulkanChunkBackend.CheckStorage(actual, configured, false)).Message;
        Assert.Contains(actual.ToString(), msg, StringComparison.Ordinal);
        Assert.Contains(configured.ToString(), msg, StringComparison.Ordinal);
        Assert.Contains("mismatch", msg, StringComparison.OrdinalIgnoreCase);
    }

    [Theory]
    [InlineData(VulkanKvStorage.F32)]
    [InlineData(VulkanKvStorage.F16)]
    public void CheckStorage_CompactWindows_Refused(VulkanKvStorage storage)
    {
        string msg = Assert.Throws<NotSupportedException>(() => VulkanChunkBackend.CheckStorage(storage, storage, hasCompactWindows: true)).Message;
        Assert.Contains("compact", msg, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void CheckStorage_UnsupportedStorage_Refused()
    {
        foreach (VulkanKvStorage s in Enum.GetValues<VulkanKvStorage>().Where(s => s is not (VulkanKvStorage.F32 or VulkanKvStorage.F16)))
        {
            string msg = Assert.Throws<NotSupportedException>(() => VulkanChunkBackend.CheckStorage(s, s, false)).Message;
            Assert.Contains(s.ToString(), msg, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void CheckCacheSupported_HostCache_StillRefusedForBothModes()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        using IKvCache host = new CpuChunkBackend(tiny.Config).CreateCache(16);
        foreach (VulkanKvStorage mode in new[] { VulkanKvStorage.F32, VulkanKvStorage.F16 })
            Assert.Contains(nameof(IPositionedHostKvCache),
                Assert.Throws<NotSupportedException>(() => VulkanChunkBackend.CheckCacheSupported(host, mode)).Message, StringComparison.Ordinal);
    }

    // ------------------------------------------------------------------------------------------------ F16 rounding semantics

    [Fact]
    public void Round_Rne_Saturates_NoInfinity_Idempotent()
    {
        float[] xs = [0f, -0f, 1f, 0.1f, -0.1f, 1e-9f, 6.1e-5f, 3.14159265f, 65504f, 65519f, 65520f, 70000f, -70000f, 1e30f, -1e30f,
            1234.5678f, 2049f, 2051f];
        foreach (float x in xs)
        {
            float r = F16RoundingBackend.Round(x);
            Assert.True(float.IsFinite(r), $"{x} -> {r}");
            Assert.InRange(r, -65504f, 65504f);
            Assert.Equal(r, F16RoundingBackend.Round(r)); // idempotent
        }
        Assert.Equal(65504f, F16RoundingBackend.Round(70000f));
        Assert.Equal(-65504f, F16RoundingBackend.Round(-1e30f));
        Assert.Equal(65504f, F16RoundingBackend.Round(65520f)); // would overflow to infinity under plain RNE
        Assert.Equal(2048f, F16RoundingBackend.Round(2049f));   // tie: to even
        Assert.Equal(2052f, F16RoundingBackend.Round(2051f));   // tie: to even
        Assert.Equal((float)(Half)0.1f, F16RoundingBackend.Round(0.1f));
    }

    [Fact]
    public void Backend_WriteRead_Idempotent_AndRowsAreExactWidenings()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        var be = new F16RoundingBackend(tiny.Config);
        int stride = tiny.KvStride, n = 4, layer = 1;
        float[] k = Wide(n * stride, 11), v = Wide(n * stride, 12);
        using IKvCache cache = be.CreateCache(16);
        be.WriteRows(cache, layer, 0, k, v);
        float[] k1 = new float[k.Length], v1 = new float[v.Length];
        be.ReadRows(cache, layer, 0, n, k1, v1);
        Assert.All(k1.Concat(v1), x => Assert.True(float.IsFinite(x)));
        Assert.Equal(k.Select(F16RoundingBackend.Round), k1);
        Assert.All(k1.Concat(v1), x => Assert.Equal(x, (float)(Half)x)); // representable in binary16

        // Write the widened rows back: unchanged.
        using IKvCache cache2 = be.CreateCache(16);
        be.WriteRows(cache2, layer, 0, k1, v1);
        float[] k2 = new float[k.Length], v2 = new float[v.Length];
        be.ReadRows(cache2, layer, 0, n, k2, v2);
        Assert.Equal(k1, k2);
        Assert.Equal(v1, v2);
    }

    // ------------------------------------------------------------------------------------------------ assembler over an F16 backend

    [Fact]
    public void Assembler_F16Backend_RoundsOnce_ValuesExact_KeysShifted_Finite()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        var be = new F16RoundingBackend(tiny.Config);
        ChunkKvEntry a = ChunkKvEntryFor(tiny, [3, 17, 5, 29], Fingerprint, ChunkBackendTags.VulkanF16, seed: 3, wide: true);
        ChunkKvEntry b = ChunkKvEntryFor(tiny, [8, 22, 1], Fingerprint, ChunkBackendTags.VulkanF16, seed: 4, wide: true);
        var assembler = new ChunkAssembler(tiny.Config, be);
        using IKvCache cache = be.CreateCache(32);
        assembler.Assemble(cache, [a, b], Fingerprint);
        Assert.Equal(7, cache.CurrentLength);

        int stride = tiny.KvStride;
        for (int l = 0; l < tiny.Config.NumLayers; l++)
        {
            float[] k = new float[7 * stride], v = new float[7 * stride];
            be.ReadRows(cache, l, 0, 7, k, v);
            Assert.All(k.Concat(v), x => Assert.True(float.IsFinite(x) && Math.Abs(x) <= 65504f));
            // V is copied unchanged, then rounded once.
            Assert.Equal(a.ValuesPerLayer[l].Select(F16RoundingBackend.Round), v.Take(4 * stride));
            Assert.Equal(b.ValuesPerLayer[l].Select(F16RoundingBackend.Round), v.Skip(4 * stride));
        }

        // Entries are not modified (still the original wide values).
        Assert.Contains(a.ValuesPerLayer[0], x => x != F16RoundingBackend.Round(x));
    }

    [Fact]
    public void Assembler_F16Backend_ReassemblingItsOwnRows_IsIdempotent()
    {
        // Encode-side rows are already F16 widenings (ReadRows of an F16 cache); assembling them at their own position (delta 0) must
        // not change a single bit, however often it is repeated.
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        var be = new F16RoundingBackend(tiny.Config);
        ChunkKvEntry wide = ChunkKvEntryFor(tiny, [3, 17, 5, 29], Fingerprint, ChunkBackendTags.VulkanF16, seed: 5, wide: true);
        ChunkKvEntry rounded = wide with
        {
            KeysPerLayer = [.. wide.KeysPerLayer.Select(r => r.Select(F16RoundingBackend.Round).ToArray())],
            ValuesPerLayer = [.. wide.ValuesPerLayer.Select(r => r.Select(F16RoundingBackend.Round).ToArray())],
        };
        var assembler = new ChunkAssembler(tiny.Config, be);
        using IKvCache c1 = be.CreateCache(16);
        assembler.Assemble(c1, [rounded], Fingerprint);
        for (int l = 0; l < tiny.Config.NumLayers; l++)
        {
            float[] k = new float[4 * tiny.KvStride], v = new float[4 * tiny.KvStride];
            be.ReadRows(c1, l, 0, 4, k, v);
            Assert.Equal(rounded.KeysPerLayer[l], k);
            Assert.Equal(rounded.ValuesPerLayer[l], v);
        }
    }

    [Fact]
    public void Assembler_F16Backend_SaturatesOutOfRangeRows_NoInfinity()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        var be = new F16RoundingBackend(tiny.Config);
        ChunkKvEntry e = ChunkKvEntryFor(tiny, [3, 17], Fingerprint, ChunkBackendTags.VulkanF16, seed: 6, wide: true);
        e.ValuesPerLayer[0][0] = 1e6f;
        e.ValuesPerLayer[0][1] = -1e6f;
        e.ValuesPerLayer[0][2] = 65520f;
        var assembler = new ChunkAssembler(tiny.Config, be);
        using IKvCache cache = be.CreateCache(16);
        assembler.Assemble(cache, [e], Fingerprint);
        float[] k = new float[2 * tiny.KvStride], v = new float[2 * tiny.KvStride];
        be.ReadRows(cache, 0, 0, 2, k, v);
        Assert.Equal(65504f, v[0]);
        Assert.Equal(-65504f, v[1]);
        Assert.Equal(65504f, v[2]);
        Assert.All(v, x => Assert.True(float.IsFinite(x)));
    }

    [Fact]
    public void Assembler_F16Backend_RefusesEntriesOfOtherBackends_AndOtherwiseRound()
    {
        using var tiny = BackendSeamTests.TinyModel.Load(_scratch, "qwen3");
        var f16 = new F16RoundingBackend(tiny.Config);
        var cpu = new CpuChunkBackend(tiny.Config);
        ChunkKvEntry f16Entry = ChunkKvEntryFor(tiny, [3, 17], Fingerprint, ChunkBackendTags.VulkanF16, seed: 7);
        ChunkKvEntry cpuEntry = f16Entry with { Backend = ChunkBackendTags.Cpu };
        ChunkKvEntry f32Entry = f16Entry with { Backend = ChunkBackendTags.Vulkan };

        using IKvCache f16Cache = f16.CreateCache(16);
        var f16Asm = new ChunkAssembler(tiny.Config, f16);
        foreach (ChunkKvEntry foreign in new[] { cpuEntry, f32Entry })
        {
            string msg = Assert.Throws<ArgumentException>(() => f16Asm.Assemble(f16Cache, [foreign], Fingerprint)).Message;
            Assert.Contains(foreign.Backend, msg, StringComparison.Ordinal);
            Assert.Contains(ChunkBackendTags.VulkanF16, msg, StringComparison.Ordinal);
            Assert.Equal(0, f16Cache.CurrentLength);
        }

        // And the reverse: an F16-encoded entry is not silently placed as F32-exact by the CPU or the F32 backend.
        using IKvCache cpuCache = cpu.CreateCache(16);
        Assert.Throws<ArgumentException>(() => new ChunkAssembler(tiny.Config, cpu).Assemble(cpuCache, [f16Entry], Fingerprint));
        Assert.Equal(0, cpuCache.CurrentLength);
        f16Asm.Assemble(f16Cache, [f16Entry], Fingerprint); // its own tag is accepted
        Assert.Equal(2, f16Cache.CurrentLength);
    }

    // ------------------------------------------------------------------------------------------------ helpers

    private static ChunkKey Key(BackendSeamTests.TinyModel tiny, string fp, int[] ids, string backend)
        => ChunkKey.Create(fp, "tok", RopeParameters.FromConfig(tiny.Config), backend, KvDtype.F32, ids);

    internal static float[] Wide(int count, int seed)
    {
        var rng = new Random(seed);
        var x = new float[count];
        for (int i = 0; i < x.Length; i++)
        {
            double mag = Math.Pow(10, rng.NextDouble() * 6 - 3); // 1e-3 .. 1e3
            x[i] = (float)(mag * (rng.Next(2) == 0 ? 1 : -1));
        }
        return x;
    }

    private static ChunkKvEntry ChunkKvEntryFor(BackendSeamTests.TinyModel tiny, int[] ids, string fingerprint, string backend, int seed, bool wide = false)
    {
        int layers = tiny.Config.NumLayers, elems = ids.Length * tiny.KvStride;
        var keys = new float[layers][];
        var values = new float[layers][];
        for (int l = 0; l < layers; l++)
        {
            keys[l] = wide ? Wide(elems, seed * 100 + l) : Narrow(elems, seed * 100 + l);
            values[l] = wide ? Wide(elems, seed * 100 + 50 + l) : Narrow(elems, seed * 100 + 50 + l);
        }
        return new ChunkKvEntry(fingerprint, ids, keys, values, backend);
    }

    private static float[] Narrow(int count, int seed)
    {
        var rng = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => (float)(rng.NextDouble() * 2 - 1))];
    }
}

/// <summary>
/// A CPU-hosted stand-in for the F16 Vulkan chunk backend: the same row semantics as an F16 <c>VulkanKvCache</c> (RNE rounding to
/// binary16 on write, saturating at +-65504, exact widening on read) over an exact host cache, tagged
/// <see cref="ChunkBackendTags.VulkanF16"/>. Lets the assembler's F16 behaviour be tested without a device.
/// </summary>
internal sealed class F16RoundingBackend : IChunkBackend
{
    private readonly ModelConfig _config;
    private readonly CpuChunkBackend _cpu;

    public F16RoundingBackend(ModelConfig config)
    {
        _config = config;
        _cpu = new CpuChunkBackend(config);
    }

    /// <summary>Binary16 round-to-nearest-even, saturating at +-65504 (never an infinity; NaN stays NaN), widened back to F32.</summary>
    public static float Round(float x)
    {
        if (float.IsNaN(x)) return x;
        if (x >= 65504f) return 65504f;
        if (x <= -65504f) return -65504f;
        float r = (float)(Half)x;
        return float.IsInfinity(r) ? MathF.CopySign(65504f, x) : r;
    }

    public string Tag => ChunkBackendTags.VulkanF16;
    public int ForwardDeviceId => -1;
    public RopeParameters? Rope => null;
    public IKvCache CreateCache(int maxSeqLen) => _cpu.CreateCache(maxSeqLen);
    public void RequireCache(IKvCache cache) => _cpu.RequireCache(cache);

    public void WriteRows(IKvCache cache, int layer, int startPos, ReadOnlySpan<float> k, ReadOnlySpan<float> v)
    {
        float[] rk = new float[k.Length], rv = new float[v.Length];
        for (int i = 0; i < k.Length; i++) rk[i] = Round(k[i]);
        for (int i = 0; i < v.Length; i++) rv[i] = Round(v[i]);
        _cpu.WriteRows(cache, layer, startPos, rk, rv);
    }

    public void ReadRows(IKvCache cache, int layer, int startPos, int count, Span<float> k, Span<float> v)
        => _cpu.ReadRows(cache, layer, startPos, count, k, v);

    public void CopyRows(IKvCache source, int layer, int srcStart, IKvCache destination, int dstStart, int count)
        => _cpu.CopyRows(source, layer, srcStart, destination, dstStart, count);

    public void ShiftKeys(IKvCache cache, int startPos, int count, int delta, RopeParameters rope)
    {
        if (delta == 0) return;
        var c = (SimpleKvCache)cache;
        for (int l = 0; l < c.NumLayers; l++)
        {
            if (_config.IsNoRopeLayer(l)) continue;
            int elems = count * c.KvStrideOf(l);
            float[] k = new float[elems], v = new float[elems];
            ReadRows(c, l, startPos, count, k, v);
            RopeShift.Apply(k, _config.HeadDim, delta, in rope);
            WriteRows(c, l, startPos, k, v); // the device shift rounds once at its store, RNE + saturate at +-65504 (rope_shift_kv_f16.comp toHalfRne); proven exact on the device by F16Shift_* in F16ChunkBackendTestsGpu
        }
    }
}
