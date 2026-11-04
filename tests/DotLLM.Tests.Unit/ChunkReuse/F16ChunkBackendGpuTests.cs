using DotLLM.ChunkReuse;
using DotLLM.ChunkReuse.Backends;
using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Tests.Unit.Vulkan;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>
/// GPU half of <see cref="F16ChunkBackendTests"/>: the F16 mode of <see cref="VulkanChunkBackend"/> on a device. Written as the device
/// twin of the CPU stand-in, so the same semantics hold on the real <see cref="VulkanKvCache"/>. The tolerances below are this task's
/// own choices (binary16 has 11 significant bits: one rounding is at most 4.9e-4 relative, the encode-then-shift path rounds twice and
/// a plain prefill once), confirmed on the first device run (2026-11-03, see the calibration comments).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class F16ChunkBackendTestsGpu : IDisposable
{
    private const string Fingerprint = BackendSeamTests.Fingerprint;
    private static readonly int[] ChunkA = BackendSeamTests.ChunkA;
    private static readonly int[] ChunkB = BackendSeamTests.ChunkB;
    private static readonly int[] Context = VulkanRecomputeTests.Context;
    private static readonly int[] Suffix = VulkanRecomputeTests.Suffix;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-chunkf16-gpu-" + Guid.NewGuid().ToString("N"));
    private readonly ITestOutputHelper _output;

    public F16ChunkBackendTestsGpu(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_scratch);
    }

    public void Dispose()
    {
        try { Directory.Delete(_scratch, recursive: true); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    private sealed class Rig : IDisposable
    {
        public Rig(string scratch, string spvDir, VulkanKvStorage storage = VulkanKvStorage.F16)
        {
            Tiny = BackendSeamTests.TinyModel.Load(scratch, "qwen3");
            Device = VulkanDevice.Create();
            Model = VulkanTransformerModel.LoadFromGguf(Device, Tiny.Gguf, Tiny.Config, spvDir);
            Backend = new VulkanChunkBackend(Device, spvDir, Tiny.Config, ChunkModelFeatures.FromGguf(Tiny.Gguf), storage);
        }

        public BackendSeamTests.TinyModel Tiny { get; }
        public VulkanDevice Device { get; }
        public VulkanTransformerModel Model { get; }
        public VulkanChunkBackend Backend { get; }
        public int Layers => Tiny.Config.NumLayers;
        public int Stride => Tiny.KvStride;

        public unsafe IKvCache Prefill(int[] ids, out float[] lastLogits)
        {
            IKvCache cache = Backend.CreateCache(SyntheticDenseGguf.Context);
            using ITensor t = ((IModel)Model).Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), 0, cache, lastTokenLogitsOnly: true);
            int vocab = t.Shape[1];
            lastLogits = new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab).ToArray();
            return cache;
        }

        public (float[] K, float[] V) Read(IKvCache cache, int layer, int start, int count)
        {
            float[] k = new float[count * Stride], v = new float[count * Stride];
            Backend.ReadRows(cache, layer, start, count, k, v);
            return (k, v);
        }

        public void Dispose()
        {
            Backend.Dispose();
            Model.Dispose();
            Device.Dispose();
            Tiny.Dispose();
        }
    }

    /// <summary>True when every element is within binary16 rounding of the reference (relative 2.5e-3 plus an absolute 1e-3 floor).</summary>
    private static float MaxExcess(ReadOnlySpan<float> actual, ReadOnlySpan<float> reference)
    {
        Assert.Equal(reference.Length, actual.Length);
        float worst = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"element {i} is {actual[i]}");
            float allowed = 2.5e-3f * MathF.Abs(reference[i]) + 1e-3f;
            worst = MathF.Max(worst, MathF.Abs(actual[i] - reference[i]) / allowed);
        }
        return worst; // <= 1 is inside the tolerance
    }

    [SkippableFact]
    public void F16Backend_CreatesF16Cache_AndRefusesF32Cache()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Rig(_scratch, spvDir);
        Assert.Equal(ChunkBackendTags.VulkanF16, rig.Backend.Tag);
        Assert.Equal(VulkanKvStorage.F16, rig.Backend.Storage);
        using IKvCache own = rig.Backend.CreateCache(16);
        Assert.Equal(VulkanKvStorage.F16, ((VulkanKvCache)own).Storage);
        rig.Backend.RequireCache(own);

        using var f32 = new VulkanKvCache(rig.Device, KvGeometry.FromConfig(rig.Tiny.Config, compactSlidingWindows: false), 16, VulkanKvStorage.F32);
        string msg = Assert.Throws<NotSupportedException>(() => rig.Backend.RequireCache(f32)).Message;
        Assert.Contains("mismatch", msg, StringComparison.OrdinalIgnoreCase);

        // Own scratch subdirectory: the first rig still maps qwen3-r0.gguf in _scratch (Windows refuses to rewrite a mapped file).
        string f32Scratch = Path.Combine(_scratch, "f32");
        Directory.CreateDirectory(f32Scratch);
        using var f32Rig = new Rig(f32Scratch, spvDir, VulkanKvStorage.F32);
        Assert.Equal(ChunkBackendTags.Vulkan, f32Rig.Backend.Tag);
        using IKvCache f16Cache = new VulkanKvCache(f32Rig.Device, KvGeometry.FromConfig(f32Rig.Tiny.Config, compactSlidingWindows: false), 16, VulkanKvStorage.F16);
        Assert.Contains("mismatch", Assert.Throws<NotSupportedException>(() => f32Rig.Backend.RequireCache(f16Cache)).Message, StringComparison.OrdinalIgnoreCase);
    }

    [SkippableFact]
    public void F16RowIo_RoundsRne_Saturates_AndRoundTripIsIdempotent()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Rig(_scratch, spvDir);
        int n = 4, layer = 1, stride = rig.Stride;
        float[] k = F16ChunkBackendTests.Wide(n * stride, 21), v = F16ChunkBackendTests.Wide(n * stride, 22);
        k[0] = 1e6f; k[1] = -1e6f; k[2] = 65520f; v[0] = 70000f; // beyond the F16 range: saturate, never an infinity

        using IKvCache c1 = rig.Backend.CreateCache(16);
        rig.Backend.WriteRows(c1, layer, 0, k, v);
        (float[] k1, float[] v1) = rig.Read(c1, layer, 0, n);
        Assert.All(k1.Concat(v1), x => Assert.True(float.IsFinite(x)));
        // Device conversion equals the host RNE + saturate reference exactly.
        Assert.Equal(k.Select(F16RoundingBackend.Round), k1);
        Assert.Equal(v.Select(F16RoundingBackend.Round), v1);
        Assert.Equal(65504f, k1[0]);
        Assert.Equal(-65504f, k1[1]);

        using IKvCache c2 = rig.Backend.CreateCache(16);
        rig.Backend.WriteRows(c2, layer, 0, k1, v1);
        (float[] k2, float[] v2) = rig.Read(c2, layer, 0, n);
        Assert.Equal(k1, k2);
        Assert.Equal(v1, v2);

        // Device-to-device copy is verbatim.
        using IKvCache c3 = rig.Backend.CreateCache(16);
        rig.Backend.CopyRows(c2, layer, 0, c3, 0, n);
        (float[] k3, float[] v3) = rig.Read(c3, layer, 0, n);
        Assert.Equal(k1, k3);
        Assert.Equal(v1, v3);
    }

    [SkippableFact]
    public void F16_SingleChunkAtZero_EqualsF16PlainPrefill_AndTwoChunksAreCloseAtLayerZero()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Rig(_scratch, spvDir);
        var encoder = new ChunkEncoder(Fingerprint);
        ChunkKvEntry a = encoder.Encode(rig.Model, rig.Backend, ChunkA);
        ChunkKvEntry b = encoder.Encode(rig.Model, rig.Backend, ChunkB);
        Assert.Equal(ChunkBackendTags.VulkanF16, a.Backend);
        Assert.All(a.KeysPerLayer.Concat(a.ValuesPerLayer).SelectMany(r => r), x => Assert.Equal(x, (float)(Half)x)); // exact F16 widenings
        var assembler = new ChunkAssembler(rig.Tiny.Config, rig.Backend);

        // One chunk at position 0: same tokens, positions and forward shape as a plain F16 prefill; the shift is delta 0 (no dispatch) and
        // writing F16 widenings back is idempotent, so the rows are bit-identical and so are the next-token logits.
        using IKvCache single = rig.Backend.CreateCache(SyntheticDenseGguf.Context);
        assembler.Assemble(single, [a], Fingerprint);
        using IKvCache plainA = rig.Prefill(ChunkA, out _);
        for (int l = 0; l < rig.Layers; l++)
        {
            Assert.Equal(rig.Read(plainA, l, 0, ChunkA.Length).K, rig.Read(single, l, 0, ChunkA.Length).K);
            Assert.Equal(rig.Read(plainA, l, 0, ChunkA.Length).V, rig.Read(single, l, 0, ChunkA.Length).V);
        }

        // Two chunks: chunk B's rows moved to position |A|. Layer 0 has no attention upstream, so its K/V match a plain F16 prefill of
        // A+B up to binary16 rounding (encode rounds once, the device shift once more, the plain prefill once).
        using IKvCache two = rig.Backend.CreateCache(SyntheticDenseGguf.Context);
        assembler.Assemble(two, [a, b], Fingerprint);
        int[] ab = [.. ChunkA, .. ChunkB];
        using IKvCache plain = rig.Prefill(ab, out _);
        (float[] tk, float[] tv) = rig.Read(two, 0, 0, ab.Length);
        (float[] pk, float[] pv) = rig.Read(plain, 0, 0, ab.Length);
        float ek = MaxExcess(tk, pk), ev = MaxExcess(tv, pv);
        _output.WriteLine($"layer 0, two chunks vs F16 plain prefill: K {ek:F2}, V {ev:F2} (<= 1 inside tolerance)");
        // Calibrated 2026-11-03 (gfx1151, driver 26.10.1): measured K 0.28, V 0.00 of the tolerance; kept (2.5e-3 rel is ~2.5x two binary16 roundings, 2 x 4.9e-4).
        Assert.True(ek <= 1f && ev <= 1f, $"K {ek} V {ev}");

        // Next-token logits over the assembled cache are finite.
        using ITensor t = ((IModel)rig.Model).Forward([7], [ab.Length], 0, two, lastTokenLogitsOnly: true);
        Assert.True(IsFinite(t));
    }

    /// <summary>
    /// The device key shift stores through the same rule as every other F16 K write: round to nearest even, saturate at +-65504. The
    /// reference is the CPU shift of the stored (exactly widened) rows, rounded with <see cref="F16RoundingBackend.Round"/>. The device
    /// sin/cos may differ from the CPU's by an F32 ulp, so a result one binary16 step off is accepted ONLY when the CPU value sits
    /// within 4e-6 relative of the midpoint between the two halves (a genuine tie-flip); a truncating store is off by a step on about
    /// half of all elements, far from midpoints, and fails.
    /// </summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(-7)]
    [InlineData(37)]
    [InlineData(512)]
    public void F16Shift_EqualsRneOfCpuShift_Exactly(int delta)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Rig(_scratch, spvDir);
        int n = 8, layer = 1, stride = rig.Stride;
        float[] k = F16ChunkBackendTests.Wide(n * stride, 31), v = F16ChunkBackendTests.Wide(n * stride, 32);
        using IKvCache cache = rig.Backend.CreateCache(16);
        rig.Backend.WriteRows(cache, layer, 0, k, v);
        (float[] stored, _) = rig.Read(cache, layer, 0, n);

        RopeParameters rope = RopeParameters.FromConfig(rig.Tiny.Config);
        float[] cpu = (float[])stored.Clone();
        RopeShift.Apply(cpu, rig.Tiny.Config.HeadDim, delta, in rope);
        rig.Backend.ShiftKeys(cache, 0, n, delta, rope);
        (float[] dev, _) = rig.Read(cache, layer, 0, n);

        int off = 0, flips = 0;
        for (int i = 0; i < dev.Length; i++)
        {
            Assert.True(float.IsFinite(dev[i]), $"element {i} is {dev[i]}");
            float want = F16RoundingBackend.Round(cpu[i]);
            if (dev[i] == want) continue;
            bool tie = MathF.Abs(cpu[i] - (dev[i] + want) / 2f) <= 4e-6f * MathF.Abs(cpu[i]) + 1e-9f
                       && MathF.Abs((float)(Half)dev[i] - (float)(Half)want) <= MathF.Abs(want) * 1.2e-3f + 1e-7f;
            if (tie) flips++; else off++;
        }
        _output.WriteLine($"delta {delta}: {dev.Length} elements, {off} off, {flips} tie flips");
        Assert.Equal(0, off);
    }

    /// <summary>
    /// Rotation keeps the pair norm, so a component can reach sqrt(2) * 65504: at 60000 per component a 1 rad turn gives ~82800. Under a
    /// plain conversion that is +Inf (poisons a whole softmax row); the F16 store rule saturates it.
    /// </summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(-1)]
    [InlineData(3)]
    public void F16Shift_NearSaturation_IsFiniteAndSaturated_NeverInfinity(int delta)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Rig(_scratch, spvDir);
        int layer = 1, stride = rig.Stride;
        float[] k = Enumerable.Repeat(60000f, stride).ToArray(), v = new float[stride];
        using IKvCache cache = rig.Backend.CreateCache(16);
        rig.Backend.WriteRows(cache, layer, 0, k, v);
        (float[] stored, _) = rig.Read(cache, layer, 0, 1);

        RopeParameters rope = RopeParameters.FromConfig(rig.Tiny.Config);
        float[] cpu = (float[])stored.Clone();
        RopeShift.Apply(cpu, rig.Tiny.Config.HeadDim, delta, in rope);
        Assert.Contains(cpu, x => MathF.Abs(x) > 65504f); // the fixture must really overflow
        rig.Backend.ShiftKeys(cache, 0, 1, delta, rope);
        (float[] dev, _) = rig.Read(cache, layer, 0, 1);

        Assert.All(dev, x => Assert.True(float.IsFinite(x), $"non-finite {x}"));
        Assert.Contains(dev, x => MathF.Abs(x) == 65504f);
        for (int i = 0; i < dev.Length; i++)
            if (MathF.Abs(cpu[i]) > 65520f) Assert.Equal(MathF.CopySign(65504f, cpu[i]), dev[i]);
    }

    [SkippableFact]
    public void F16_EntryOfF32Backend_IsRefused()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Rig(_scratch, spvDir);
        ChunkKvEntry a = new ChunkEncoder(Fingerprint).Encode(rig.Model, rig.Backend, ChunkA);
        ChunkKvEntry f32Tagged = a with { Backend = ChunkBackendTags.Vulkan };
        using IKvCache cache = rig.Backend.CreateCache(SyntheticDenseGguf.Context);
        var assembler = new ChunkAssembler(rig.Tiny.Config, rig.Backend);
        Assert.Throws<ArgumentException>(() => assembler.Assemble(cache, [f32Tagged], Fingerprint));
        Assert.Equal(0, cache.CurrentLength);
    }

    /// <summary>
    /// B4 (a): a new Vulkan cache is not zeroed and rows past the query positions may hold anything. Fill the rows after the context with
    /// NaN, then recompute every context position through the per-query-position kernel: NaN rows beyond a query's position carry zero
    /// weight and must not poison the output. (c): the result is compared with an F16 PLAIN prefill within the F16 tolerance, not
    /// assumed bit-identical (the per-query-position kernel and the ordinary prefill attention round differently).
    /// </summary>
    [SkippableFact]
    public void F16_Recompute_WithNaNRowsPastTheContext_IsFinite_AndMatchesF16PlainPrefillWithinTolerance()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Rig(_scratch, spvDir);
        int l = Context.Length;
        int[] all = Enumerable.Range(0, l).ToArray();
        using IKvCache full = rig.Prefill(Context, out float[] fullLast);

        using IKvCache cache = rig.Backend.CreateCache(SyntheticDenseGguf.Context);
        // Rows [0, L) hold deliberately wrong content (a different prompt); rows [L, L+S) are NaN.
        using (ITensor _ = ((IModel)rig.Model).Forward(Context.Select(t => (t + 5) % 40).ToArray(), all, 0, cache, lastTokenLogitsOnly: true)) { }
        for (int layer = 0; layer < rig.Layers; layer++)
        {
            float[] nan = Enumerable.Repeat(float.NaN, Suffix.Length * rig.Stride).ToArray();
            rig.Backend.WriteRows(cache, layer, l, nan, nan);
        }
        Assert.Equal(l + Suffix.Length, cache.CurrentLength);
        Assert.True(float.IsNaN(rig.Read(cache, 0, l, 1).K[0]), "the fixture must really hold NaN rows");

        long before = rig.Model.AttentionQueryPositionsCount;
        SelectiveRecomputeResult r = SelectiveRecomputer.Recompute(rig.Model, rig.Backend, cache, Context, all);
        Assert.Equal(rig.Layers, rig.Model.AttentionQueryPositionsCount - before); // the per-query-position kernel ran on every layer
        Assert.NotNull(r.LastPositionLogits);
        Assert.All(r.LastPositionLogits!, x => Assert.True(float.IsFinite(x)));

        for (int layer = 0; layer < rig.Layers; layer++)
        {
            (float[] ck, float[] cv) = rig.Read(cache, layer, 0, l);
            (float[] fk, float[] fv) = rig.Read(full, layer, 0, l);
            float ek = MaxExcess(ck, fk), ev = MaxExcess(cv, fv);
            _output.WriteLine($"layer {layer}: recompute vs F16 plain prefill K {ek:F2}, V {ev:F2} (<= 1 inside tolerance)");
            Assert.True(ek <= 1f && ev <= 1f, $"layer {layer}: K {ek} V {ev}");
        }
        float worstLogit = 0;
        for (int i = 0; i < fullLast.Length; i++) worstLogit = MathF.Max(worstLogit, MathF.Abs(fullLast[i] - r.LastPositionLogits![i]));
        _output.WriteLine($"last-row logits vs F16 plain prefill: max abs diff {worstLogit:E3}");
        // Calibrated 2026-11-03 (gfx1151, driver 26.10.1, tiny synthetic qwen3): measured 0 (bit-identical); 1e-3 leaves headroom for other devices.
        Assert.True(worstLogit <= 1e-3f, $"logits differ by {worstLogit}");
    }

    private static unsafe bool IsFinite(ITensor t)
    {
        long n = (long)t.Shape[0] * t.Shape[1];
        var span = new ReadOnlySpan<float>((float*)t.DataPointer, (int)n);
        foreach (float x in span) if (!float.IsFinite(x)) return false;
        return true;
    }
}
