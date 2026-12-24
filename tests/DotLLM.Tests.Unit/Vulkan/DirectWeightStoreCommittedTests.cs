using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Gguf;
using DotLLM.Vulkan;
using DotLLM.Vulkan.DirectStorage;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2490 (Arc T5): DirectStorage into D3D12 <b>committed resources</b>, for drivers that cannot import a D3D12 heap. The Intel Arc driver
/// (Meteor Lake, 101.x) reports D3D12_HEAP handles as not importable (empty memory-type mask) and D3D12_RESOURCE handles as importable,
/// dedicated-only, into its DEVICE_LOCAL type. Without this route every Arc load staged the whole model through host memory (rule 3).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class DirectWeightStoreCommittedTests(ITestOutputHelper output)
{
    private const uint IntelVendorId = 0x8086;

    /// <summary>The switch rule: only an empty-mask heap refusal on a device that can import resources moves the store; the env pins it off.</summary>
    [Theory]
    [InlineData(null, "no_importable_device_local_type(buffer=0x7, d3d12_heap_handle=0x0)", true, true)]
    [InlineData(null, "no_importable_device_local_type(buffer=0x7, d3d12_heap_handle=0x0)", false, false)] // resource not importable either
    [InlineData("0", "no_importable_device_local_type(buffer=0x7, d3d12_heap_handle=0x0)", true, false)]  // escape hatch
    [InlineData(null, "d3d12_budget(usage 1 MiB + 2 x 1 MiB exceeds 75% of 2 MiB)", true, false)]          // budget: keep the heap route
    [InlineData(null, "device_local_limit", true, false)]
    [InlineData(null, "vkAllocateMemory(-2)", true, false)]
    public void ShouldSwitchToCommitted_OnlyOnAnEmptyMaskRefusal(string? env, string reason, bool importable, bool expected)
        => Assert.Equal(expected, DirectWeightStore.ShouldSwitchToCommitted(env, reason, importable));

    /// <summary>
    /// On an Intel integrated device the store must reach committed resources on its own (no env), with the heap refusal as the recorded
    /// reason, and count the tensor as committed. Elsewhere (Strix: the heap import works) it must stay on heaps. Mutant: making
    /// <see cref="DirectWeightStore.ShouldSwitchToCommitted"/> return false makes TryLoad decline on the Arc.
    /// </summary>
    [SkippableFact]
    public void HeapRefusingDriver_SwitchesToCommittedWithoutEnv()
    {
        using var device = CreateDeviceOrSkip();
        Skip.If(Environment.GetEnvironmentVariable(DirectWeightStore.CommittedEnvVar) is not null, "the env var is set for this process");
        var store = DirectWeightStore.For(device);
        Skip.If(store is null, "DirectStorage unavailable: " + DirectWeightStore.UnavailableReason(device));
        byte[] data = RandomBytes((1 << 20) + 4096, seed: 31);
        string path = WriteGguf(("w", data));
        try
        {
            using var gguf = GgufFile.Open(path);
            Assert.True(store!.TryLoad(gguf.TensorDataPointer(gguf.TensorsByName["w"]), data.Length, out var buf), store.LastFallbackReason);
            store.WaitAll();
            Assert.True(ReadBack(device, buf!).AsSpan().SequenceEqual(data), "bytes read back differ from the file");
            output.WriteLine($"{device.DeviceName}: committed={store.CommittedMode} reason='{store.CommittedSwitchReason}' committedTensors={store.CommittedTensorCount}");
            if (device.VendorId == IntelVendorId && device.PhysicalDeviceTypeValue == global::DotLLM.Vulkan.Interop.VkPhysicalDeviceType.IntegratedGpu)
            {
                Assert.True(store.CommittedMode, "an Intel iGPU must take the committed-resource route");
                Assert.StartsWith("no_importable_device_local_type", store.CommittedSwitchReason);
                Assert.Equal(1, store.CommittedTensorCount);
            }
            else if (!store.CommittedMode)
            {
                Assert.Equal(0, store.CommittedTensorCount);   // heap route, as before (Strix)
            }
            store.Seal();
            buf!.Dispose();
        }
        finally
        {
            store?.Seal();
            File.Delete(path);
        }
    }

    /// <summary>
    /// Every placement path in committed mode (persistent: slab-sized and dedicated-sized; transient; transient batch) reads back
    /// byte-identical to the file, before and after <see cref="DirectWeightStore.Seal"/> drops the D3D12 side. Committed mode is forced with
    /// the env where the heap import works, so this also runs on Strix. Substitution: a read shifted by one sector fails it.
    /// </summary>
    [SkippableFact]
    public void CommittedRoute_AllPlacementPaths_ReadBackByteIdentical()
    {
        string? prior = Environment.GetEnvironmentVariable(DirectWeightStore.CommittedEnvVar);
        Environment.SetEnvironmentVariable(DirectWeightStore.CommittedEnvVar, "1");
        try
        {
            using var device = CreateDeviceOrSkip();
            Skip.IfNot(device.CanImportD3D12Resource, "the driver cannot import D3D12 committed resources");
            var store = DirectWeightStore.For(device);
            Skip.If(store is null, "DirectStorage unavailable: " + DirectWeightStore.UnavailableReason(device));
            Assert.True(store!.CommittedMode);

            byte[] a = RandomBytes(1 << 20, seed: 41);            // slab-sized on the heap route
            byte[] b = RandomBytes((2 << 20) + 4100, seed: 42);   // odd length (padded to a uint)
            byte[] c = RandomBytes(20 << 20, seed: 43);           // dedicated-sized
            byte[] t = RandomBytes(256 << 10, seed: 44);          // transient
            byte[] u = RandomBytes(320 << 10, seed: 45);          // batch
            byte[] v = RandomBytes((96 << 10) + 12, seed: 46);    // batch
            string path = WriteGguf(("a", a), ("b", b), ("c", c), ("t", t), ("u", u), ("v", v));
            try
            {
                using var gguf = GgufFile.Open(path);
                nint P(string n) => gguf.TensorDataPointer(gguf.TensorsByName[n]);
                int live0 = DirectWeightStore.LiveD3d12Heaps;

                var loaded = new List<(byte[] Data, VulkanDevice.Buffer Buf)>();
                foreach (var (name, data) in new[] { ("a", a), ("b", b), ("c", c) })
                {
                    Assert.True(store.TryLoad(P(name), data.Length, out var buf), $"{name}: {store.LastFallbackReason}");
                    Assert.False(buf!.IsSubAllocated, "a committed tensor owns its dedicated allocation");
                    loaded.Add((data, buf));
                }
                Assert.Equal(3, store.CommittedTensorCount);
                Assert.Equal(3, DirectWeightStore.LiveD3d12Heaps - live0);

                Assert.True(store.TryLoadTransient(P("t"), t.Length, out var tb), store.LastFallbackReason);
                Assert.True(ReadBack(device, tb!).AsSpan().SequenceEqual(t), "transient tensor differs from the file");
                store.ReleaseTransient(tb!);

                Assert.True(store.TryLoadTransientBatch([(P("u"), u.Length), (P("v"), v.Length)], out var batch), store.LastFallbackReason);
                Assert.True(ReadBack(device, batch[0]).AsSpan().SequenceEqual(u), "batch tensor u differs from the file");
                Assert.True(ReadBack(device, batch[1]).AsSpan().SequenceEqual(v), "batch tensor v differs from the file");
                store.ReleaseTransientBatch(batch);
                Assert.Equal(3, store.CommittedTensorCount);   // transients are not persistent loads

                store.WaitAll();
                foreach (var (data, buf) in loaded)
                    Assert.True(ReadBack(device, buf).AsSpan().SequenceEqual(data), "bytes read back differ from the file");

                store.Seal();   // drops every D3D12 resource; Vulkan's imports keep the memory
                Assert.True(DirectWeightStore.LiveD3d12Heaps <= live0, "Seal did not release the D3D12 side of the committed resources");
                long liveBefore = device.LiveBytesTotal();
                foreach (var (data, buf) in loaded)
                {
                    Assert.True(ReadBack(device, buf).AsSpan().SequenceEqual(data), "weights changed after the D3D12 side was released");
                    buf.Dispose();
                }
                Assert.True(device.LiveBytesTotal() < liveBefore, "committed imports were not freed on dispose");
            }
            finally
            {
                store.Seal();
                File.Delete(path);
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable(DirectWeightStore.CommittedEnvVar, prior);
        }
    }

    private static VulkanDevice CreateDeviceOrSkip()
    {
        Skip.IfNot(OperatingSystem.IsWindows(), "DirectStorage is Windows-only.");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        var device = VulkanDevice.Create();
        if (device.HasExternalMemoryWin32) return device;
        device.Dispose();
        throw new SkipException("VK_KHR_external_memory_win32 absent.");
    }

    private static byte[] ReadBack(VulkanDevice device, VulkanDevice.Buffer buf)
    {
        var floats = new float[buf.Size / 4];
        device.Download(buf, floats);
        byte[] back = new byte[floats.Length * 4];
        Buffer.BlockCopy(floats, 0, back, 0, back.Length);
        return back;
    }

    private static byte[] RandomBytes(int n, int seed)
    {
        var bytes = new byte[n];
        new Random(seed).NextBytes(bytes);
        return bytes;
    }

    // F32 tensors (quant type 0) with raw random payloads: the loader treats them as opaque bytes. Lengths are padded to whole floats.
    private static string WriteGguf(params (string Name, byte[] Data)[] tensors)
    {
        using var g = new GgufTestData(version: 3);
        g.AddString("general.architecture", "llama");
        foreach (var (name, data) in tensors)
            g.AddTensor(name, [(data.Length + 3) / 4], 0, PadTo4(data));
        return g.WriteToTempFile();
    }

    private static byte[] PadTo4(byte[] data)
    {
        if ((data.Length & 3) == 0) return data;
        var padded = new byte[(data.Length + 3) & ~3];
        data.CopyTo(padded, 0);
        return padded;
    }
}
