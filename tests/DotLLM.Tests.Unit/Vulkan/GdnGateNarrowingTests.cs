using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2082: lossless F32 -> BF16 narrowing of the GDN alpha/beta gates. The CPU tests pin the exactness rule and the conversion; the Vulkan test pins the
/// upload (device type, bytes, bit-exact contents, <c>NoteStaged</c> accounting, opt-out).
/// </summary>
[Collection("VulkanKernels")]
public sealed unsafe class GdnGateNarrowingTests
{
    private static float[] ExactBf16Values(int n, int seed)
    {
        var rng = new Random(seed);
        var v = new float[n];
        for (int i = 0; i < n; i++)
        {
            // Any random F32 with its low half cleared is exactly a BF16 widened by a shift.
            uint bits = (uint)rng.NextInt64(0, uint.MaxValue) & 0xFFFF0000u;
            float f = BitConverter.UInt32BitsToSingle(bits);
            v[i] = float.IsFinite(f) ? f : 0.25f;
        }
        return v;
    }

    [Fact]
    public void IsExactlyBf16_AcceptsBf16Values_AndRejectsAnyNonZeroLowHalf()
    {
        float[] ok = ExactBf16Values(257, 1);
        fixed (float* p = ok) Assert.True(GdnGateNarrowing.IsExactlyBf16((nint)p, ok.Length));

        // A single value whose ONLY set low bit is bit 0 (and another whose only low bit is bit 15) must each be rejected, at the first, a middle and the last position.
        foreach (int pos in new[] { 0, 128, 256 })
        foreach (uint lowBit in new[] { 0x0001u, 0x8000u, 0x00FFu })
        {
            float[] bad = (float[])ok.Clone();
            bad[pos] = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(bad[pos]) | lowBit);
            fixed (float* p = bad) Assert.False(GdnGateNarrowing.IsExactlyBf16((nint)p, bad.Length), $"pos {pos} lowBit 0x{lowBit:X}");
        }
    }

    [Fact]
    public void NarrowToBf16_RoundTripsBitExactly()
    {
        float[] src = ExactBf16Values(513, 2);
        var dst = new ushort[src.Length];
        fixed (float* ps = src)
        fixed (ushort* pd = dst)
            GdnGateNarrowing.NarrowToBf16((nint)ps, pd, src.Length);
        for (int i = 0; i < src.Length; i++)
            Assert.Equal(BitConverter.SingleToUInt32Bits(src[i]), (uint)dst[i] << 16);
    }

    [Theory]
    [InlineData(true, null, true)]
    [InlineData(true, "1", true)]
    [InlineData(true, "0", false)]
    [InlineData(false, null, false)]
    [InlineData(false, "0", false)]
    [InlineData(false, "1", true)]
    public void EnvEnabled_DefaultAndOptOut(bool defaultOn, string? value, bool expected)
    {
        const string Var = "DOTLLM_TEST_GDN_NARROW_ENV";
        string? saved = Environment.GetEnvironmentVariable(Var);
        try
        {
            Environment.SetEnvironmentVariable(Var, value);
            Assert.Equal(expected, GdnGateNarrowing.EnvEnabled(Var, defaultOn));
        }
        finally { Environment.SetEnvironmentVariable(Var, saved); }
    }

    /// <summary>Uploads an alpha-shaped gate and reports what the device holds. Native source memory, as a real mmap'd tensor would be.</summary>
    private static (QuantizationType Qt, long Bytes, long StagedBytes, int StagedCount, uint[] Words) UploadGate(float[] values, int outDim, int inDim, bool narrow, bool allowNarrow = true)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        nint src = (nint)NativeMemory.AlignedAlloc((nuint)(values.Length * sizeof(float)), 64);
        var saved = VulkanQwen3MoeHybridWeights.GdnGateNarrowMode;
        try
        {
            new ReadOnlySpan<float>(values).CopyTo(new Span<float>((void*)src, values.Length));
            VulkanQwen3MoeHybridWeights.GdnGateNarrowMode = narrow ? GdnGateNarrowing.Mode.Force : GdnGateNarrowing.Mode.Off;
            using var device = VulkanDevice.Create();
            using var staging = VulkanStagingBuffer.Create(device, (long)values.Length * sizeof(float));
            VulkanWeightImportPolicy.Reset();
            using var buf = VulkanQwen3MoeHybridWeights.UploadGdnGateProjection(device, staging, src, QuantizationType.F32, outDim, inDim, allowNarrow, out var qt, out long bytes);
            // Read back as raw 32-bit words (two BF16 per word when narrowed, one F32 otherwise).
            var words = new float[bytes / sizeof(float)];
            device.Download(buf, words);
            var raw = new uint[words.Length];
            for (int i = 0; i < raw.Length; i++) raw[i] = BitConverter.SingleToUInt32Bits(words[i]);
            return (qt, bytes, VulkanWeightImportPolicy.StagedBytes, VulkanWeightImportPolicy.StagedTensorCount, raw);
        }
        finally
        {
            VulkanQwen3MoeHybridWeights.GdnGateNarrowMode = saved;
            NativeMemory.AlignedFree((void*)src);
        }
    }

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Upload_ExactBf16F32Gate_IsNarrowed_BitExact_AndNotedStaged()
    {
        const int outDim = 48, inDim = 256;
        float[] v = ExactBf16Values(outDim * inDim, 3);
        var r = UploadGate(v, outDim, inDim, narrow: true);
        Assert.Equal(QuantizationType.BF16, r.Qt);
        Assert.Equal((long)outDim * inDim * 2, r.Bytes);
        // The F32 source is dead after the staged copy: the ledger must carry its F32 size so the source-page release sees it.
        Assert.Equal(1, r.StagedCount);
        Assert.Equal((long)outDim * inDim * sizeof(float), r.StagedBytes);
        for (int i = 0; i < v.Length; i += 2)
        {
            uint expect = (BitConverter.SingleToUInt32Bits(v[i]) >> 16) | (BitConverter.SingleToUInt32Bits(v[i + 1]) & 0xFFFF0000u);
            Assert.Equal(expect, r.Words[i / 2]);
        }
    }

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Upload_OptOut_NonExactAndNotAllowed_StayF32()
    {
        const int outDim = 48, inDim = 256;
        float[] exact = ExactBf16Values(outDim * inDim, 4);
        var optOut = UploadGate(exact, outDim, inDim, narrow: false);
        Assert.Equal(QuantizationType.F32, optOut.Qt);
        Assert.Equal((long)outDim * inDim * sizeof(float), optOut.Bytes);

        var notAllowed = UploadGate(exact, outDim, inDim, narrow: true, allowNarrow: false);
        Assert.Equal(QuantizationType.F32, notAllowed.Qt);

        float[] inexact = (float[])exact.Clone();
        inexact[outDim * inDim - 1] = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(inexact[outDim * inDim - 1]) | 1u);   // last element only
        var rejected = UploadGate(inexact, outDim, inDim, narrow: true);
        Assert.Equal(QuantizationType.F32, rejected.Qt);
    }

    [Fact]
    public void NarrowingDefaultIsAuto()
    {
        // The static initializer reads the environment once at type load; with the variable unset (the CI default) the policy is Auto.
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_GDN_GATE_BF16_NARROW") is not null) return;
        Assert.Equal(GdnGateNarrowing.Mode.Auto, VulkanQwen3MoeHybridWeights.GdnGateNarrowMode);
    }

    [Theory]
    [InlineData(null, GdnGateNarrowing.Mode.Auto)]
    [InlineData("", GdnGateNarrowing.Mode.Auto)]
    [InlineData("1", GdnGateNarrowing.Mode.Force)]
    [InlineData("0", GdnGateNarrowing.Mode.Off)]
    [InlineData("true", GdnGateNarrowing.Mode.Auto)]
    public void ParseMode_IsTriState(string? value, GdnGateNarrowing.Mode expected)
        => Assert.Equal(expected, GdnGateNarrowing.ParseMode(value));

    // (mode, isF32, even, exact, importAccepted) -> narrow. Written out as a table, not re-derived from the implementation's expression.
    [Theory]
    // Auto: narrow only where the import declined the F32 original
    [InlineData(GdnGateNarrowing.Mode.Auto, true, true, true, false, true)]
    [InlineData(GdnGateNarrowing.Mode.Auto, true, true, true, true, false)]
    // Force: narrow even an aliased original
    [InlineData(GdnGateNarrowing.Mode.Force, true, true, true, false, true)]
    [InlineData(GdnGateNarrowing.Mode.Force, true, true, true, true, true)]
    // Off: never
    [InlineData(GdnGateNarrowing.Mode.Off, true, true, true, false, false)]
    [InlineData(GdnGateNarrowing.Mode.Off, true, true, true, true, false)]
    // Preconditions hold in every mode
    [InlineData(GdnGateNarrowing.Mode.Force, false, true, true, false, false)]
    [InlineData(GdnGateNarrowing.Mode.Force, true, false, true, false, false)]
    [InlineData(GdnGateNarrowing.Mode.Force, true, true, false, false, false)]
    [InlineData(GdnGateNarrowing.Mode.Auto, false, true, true, false, false)]
    [InlineData(GdnGateNarrowing.Mode.Auto, true, false, true, false, false)]
    [InlineData(GdnGateNarrowing.Mode.Auto, true, true, false, false, false)]
    public void ShouldNarrow_PolicyTable(GdnGateNarrowing.Mode mode, bool isF32, bool even, bool exact, bool imported, bool expected)
        => Assert.Equal(expected, GdnGateNarrowing.ShouldNarrow(mode, isF32, even, exact, imported));
}
