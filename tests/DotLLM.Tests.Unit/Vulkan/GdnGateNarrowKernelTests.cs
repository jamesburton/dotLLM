using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2082: the device kernel behind the DirectStorage narrowing tier (<c>gdn_gate_narrow_f32_bf16</c>), run directly on small synthetic tensors. The real gates are all
/// exactly BF16, so only a synthetic one can show that the flag word is honoured: a kernel (or caller) that ignored it would silently truncate an inexact gate.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class GdnGateNarrowKernelTests
{
    private static float Bf16(Random rng)
    {
        uint bits = (uint)rng.NextInt64(0, uint.MaxValue) & 0xFFFF0000u;
        float f = BitConverter.UInt32BitsToSingle(bits);
        return float.IsFinite(f) ? f : 0.5f;
    }

    private static float[] Exact(int n, int seed)
    {
        var rng = new Random(seed);
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = Bf16(rng);
        return v;
    }

    private static VulkanDevice.Buffer Upload(VulkanDevice device, float[] v)
    {
        var buf = device.Allocate((long)v.Length * sizeof(float));
        device.Upload(v, buf);
        return buf;
    }

    [SkippableFact]
    public void AllExact_FlagClear_AndResultIsBitExact()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        float[] v = Exact(2 * 777, 1);            // 777 output words: not a multiple of the 256 workgroup, so the tail guard is exercised
        using var device = VulkanDevice.Create();
        var kernel = GdnGateNarrowF32Kernel.For(device);
        Skip.If(kernel is null, "gdn_gate_narrow_f32_bf16.spv not found (rebuild).");
        using var src = Upload(device, v);
        using var dst = kernel!.TryNarrow(src, v.Length);
        Assert.NotNull(dst);
        var words = new float[v.Length / 2];
        device.Download(dst!, words);
        for (int i = 0; i < v.Length; i += 2)
        {
            uint expect = (BitConverter.SingleToUInt32Bits(v[i]) >> 16) | (BitConverter.SingleToUInt32Bits(v[i + 1]) & 0xFFFF0000u);
            Assert.Equal(expect, BitConverter.SingleToUInt32Bits(words[i / 2]));
        }
    }

    // One inexact value at the first, a middle and the very last position, in the low and the high half of its word. The values differ in WHICH low bit they
    // set, so a shader that masks the dropped half narrowly (0xFF, 0x7FFF, ...) cannot pass: 1 + 2^-20 (bit 3), 1 + 2^-23 (only bit 0), 1 + 2^-8 (only bit 15).
    [SkippableTheory]
    [InlineData(0, 20)]
    [InlineData(1, 20)]
    [InlineData(1000, 20)]
    [InlineData(1001, 20)]
    [InlineData(1553, 20)]
    [InlineData(0, 23)]
    [InlineData(1, 23)]
    [InlineData(1000, 23)]
    [InlineData(1001, 23)]
    [InlineData(1553, 23)]
    [InlineData(0, 8)]
    [InlineData(1, 8)]
    [InlineData(1000, 8)]
    [InlineData(1001, 8)]
    [InlineData(1553, 8)]
    public void OneInexactValue_FlagSet_NothingKept(int position, int mantissaBit)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        float[] v = Exact(2 * 777, 2);
        v[position] = 1.0f + MathF.Pow(2, -mantissaBit);
        Assert.NotEqual(0u, BitConverter.SingleToUInt32Bits(v[position]) & 0xFFFFu);   // the fixture really is inexact
        using var device = VulkanDevice.Create();
        var kernel = GdnGateNarrowF32Kernel.For(device);
        Skip.If(kernel is null, "gdn_gate_narrow_f32_bf16.spv not found (rebuild).");
        using var src = Upload(device, v);
        // TryNarrow reads the flag word the kernel ORs the dropped low halves into: null means "flag set, F32 original must be kept".
        Assert.Null(kernel!.TryNarrow(src, v.Length));
    }

    // The batch entry point (the one the model load uses): one command buffer, one flag word per gate. Gates 0 and 2 are exact, 1 / 3 / 4 are not (bit 0 only,
    // bit 15 only, bit 3), so a verdict taken from the wrong flag word (or one shared word) is caught.
    [SkippableFact]
    public void Batch_PerGateFlagWords_AndBitExactResults()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        float[][] gates = [Exact(2 * 100, 11), Exact(2 * 100, 12), Exact(2 * 300, 13), Exact(2 * 100, 14), Exact(2 * 100, 15)];
        gates[1][199] = 1.0f + MathF.Pow(2, -23);
        gates[3][0] = 1.0f + MathF.Pow(2, -8);
        gates[4][77] = 1.0f + MathF.Pow(2, -20);
        using var device = VulkanDevice.Create();
        var kernel = GdnGateNarrowF32Kernel.For(device);
        Skip.If(kernel is null, "gdn_gate_narrow_f32_bf16.spv not found (rebuild).");
        var srcs = gates.Select(g => Upload(device, g)).ToList();
        try
        {
            var results = new GdnGateNarrowF32Kernel.NarrowResult[gates.Length];
            var narrowed = new VulkanDevice.Buffer?[gates.Length];
            kernel!.TryNarrowBatch(srcs, gates.Select(g => (long)g.Length).ToList(), null, results, narrowed);
            Assert.Equal([GdnGateNarrowF32Kernel.NarrowResult.Narrowed, GdnGateNarrowF32Kernel.NarrowResult.Inexact, GdnGateNarrowF32Kernel.NarrowResult.Narrowed,
                GdnGateNarrowF32Kernel.NarrowResult.Inexact, GdnGateNarrowF32Kernel.NarrowResult.Inexact], results);
            foreach (int g in new[] { 0, 2 })
            {
                Assert.NotNull(narrowed[g]);
                var words = new float[gates[g].Length / 2];
                device.Download(narrowed[g]!, words);
                for (int i = 0; i < gates[g].Length; i += 2)
                {
                    uint expect = (BitConverter.SingleToUInt32Bits(gates[g][i]) >> 16) | (BitConverter.SingleToUInt32Bits(gates[g][i + 1]) & 0xFFFF0000u);
                    Assert.Equal(expect, BitConverter.SingleToUInt32Bits(words[i / 2]));
                }
                narrowed[g]!.Dispose();
            }
            foreach (int g in new[] { 1, 3, 4 }) Assert.Null(narrowed[g]);
        }
        finally { foreach (var b in srcs) b.Dispose(); }
    }

    // Nothing may be allocated for a gate that is not kept (the old design carved every destination up front and could only rewind the last one, leaving
    // ~47 MB of dead slab for a model whose gates are not BF16-exact). The allocate callback is the seam where a DirectStorage slab carve happens.
    [SkippableTheory]
    [InlineData(new[] { true, true, true, true })]            // all exact: every destination is allocated
    [InlineData(new[] { true, false, true, false, false })]   // partly exact: only the exact ones
    [InlineData(new[] { false, false, false })]                // all inexact: NOTHING is allocated
    public void Batch_AllocatesDestinationsOnlyForExactGates(bool[] exact)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        float[][] gates = [.. exact.Select((e, k) =>
        {
            float[] g = Exact(2 * (50 + 10 * k), 100 + k);
            if (!e) g[g.Length - 1] = 1.0f + MathF.Pow(2, -23);
            return g;
        })];
        using var device = VulkanDevice.Create();
        var kernel = GdnGateNarrowF32Kernel.For(device);
        Skip.If(kernel is null, "gdn_gate_narrow_f32_bf16.spv not found (rebuild).");
        var srcs = gates.Select(g => Upload(device, g)).ToList();
        var allocated = new List<long>();
        try
        {
            var results = new GdnGateNarrowF32Kernel.NarrowResult[gates.Length];
            var narrowed = new VulkanDevice.Buffer?[gates.Length];
            kernel!.TryNarrowBatch(srcs, gates.Select(g => (long)g.Length).ToList(), bytes => { allocated.Add(bytes); return device.AllocateDeviceLocal(bytes); }, results, narrowed);
            long expectedBytes = 0;
            for (int k = 0; k < gates.Length; k++)
            {
                Assert.Equal(exact[k] ? GdnGateNarrowF32Kernel.NarrowResult.Narrowed : GdnGateNarrowF32Kernel.NarrowResult.Inexact, results[k]);
                Assert.Equal(exact[k], narrowed[k] is not null);
                if (exact[k]) expectedBytes += gates[k].Length / 2 * sizeof(uint);
            }
            Assert.Equal(exact.Count(e => e), allocated.Count);
            Assert.Equal(expectedBytes, allocated.Sum());
            foreach (var b in narrowed) b?.Dispose();
        }
        finally { foreach (var b in srcs) b.Dispose(); }
    }

    [SkippableFact]
    public void Inexact_MakesTheUploadPolicyKeepF32()
    {
        // The kernel's verdict (null) maps to DirectResult.Inexact in GateUploader, and the orchestrator keeps F32 on it (see GdnGateNarrowingTests
        // Auto_DirectInexact_KeepsF32_WithoutAliasProbe); this pins the mapping end to end on a synthetic tensor with the real kernel verdict.
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        float[] v = Exact(2 * 64, 3);
        v[5] = 1.0f + MathF.Pow(2, -20);
        using var device = VulkanDevice.Create();
        var kernel = GdnGateNarrowF32Kernel.For(device);
        Skip.If(kernel is null, "gdn_gate_narrow_f32_bf16.spv not found (rebuild).");
        using var src = Upload(device, v);
        using var narrowed = kernel!.TryNarrow(src, v.Length);
        var result = DotLLM.Models.Architectures.GdnGateNarrowing.FromKernelVerdict(narrowed is not null);
        var u = new Scripted(result);
        string buf = DotLLM.Models.Architectures.GdnGateNarrowing.Upload(DotLLM.Models.Architectures.GdnGateNarrowing.Mode.Auto, true, true, u, out var kind);
        Assert.Equal(DotLLM.Models.Architectures.GdnGateNarrowing.UploadKind.KeptF32, kind);
        Assert.Equal("f32", buf);
    }

    private sealed class Scripted(DotLLM.Models.Architectures.GdnGateNarrowing.DirectResult direct) : DotLLM.Models.Architectures.GdnGateNarrowing.IGateUploader<string>
    {
        public DotLLM.Models.Architectures.GdnGateNarrowing.DirectResult TryDirectNarrow(out string? narrowed) { narrowed = "bf16"; return direct; }

        public bool TryDirectF32(out string? kept) { kept = null; return false; }

        public bool TryHostAlias(out string? alias) { alias = null; return false; }

        public bool IsExactlyBf16() => true;

        public string HostNarrow() => "host";

        public string KeepF32(bool importTried) => "f32";
    }
}
