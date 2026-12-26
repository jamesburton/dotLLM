using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.DirectStorage;
using DotLLM.Vulkan.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2490 (Arc T5, M0): which zero-copy import routes does this device's driver accept? Prints the memory types, the weight
/// buffer's memory requirements per external handle type, <c>vkGetPhysicalDeviceExternalBufferProperties</c>, and the
/// result of importing a shared D3D12 heap (the DirectStorage form) and a shared D3D12 committed resource. A diagnostic,
/// not a gate: opt-in with <c>DOTLLM_T5_PROBE=1</c>.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class ArcDirectLoadProbeTests(ITestOutputHelper output)
{
    private const uint HandleOpaqueWin32 = 0x2, HandleD3D12Heap = 0x20, HandleD3D12Resource = 0x40, HandleHostAlloc = 0x80, HandleHostForeign = 0x100;
    private const long ProbeBytes = 64L << 20;

    [StructLayout(LayoutKind.Sequential)]
    private struct ExternalBufferInfo { public int sType; public nint pNext; public uint flags; public uint usage; public uint handleType; }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExternalBufferProperties { public int sType; public nint pNext; public uint features; public uint exportFromImported; public uint compatible; }

    [StructLayout(LayoutKind.Sequential)]
    private struct Win32HandleProperties { public int sType; public nint pNext; public uint memoryTypeBits; }

    [StructLayout(LayoutKind.Sequential)]
    private struct ImportWin32HandleInfo { public int sType; public nint pNext; public uint handleType; public nint handle; public nint name; }

    [StructLayout(LayoutKind.Sequential)]
    private struct DedicatedAllocateInfo { public int sType; public nint pNext; public nint image; public nint buffer; }

    [SkippableFact]
    public void Probe_ImportRoutes()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_T5_PROBE") == "1", "diagnostic; set DOTLLM_T5_PROBE=1");
        Skip.IfNot(OperatingSystem.IsWindows(), "Windows-only probe.");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _);
        using var device = VulkanDevice.Create();
        output.WriteLine($"device: {device.DeviceName} type={device.PhysicalDeviceTypeValue} ext_mem_win32={device.HasExternalMemoryWin32} ext_mem_host={device.HasExternalMemoryHost} minImportAlign={device.MinImportedHostPointerAlignment}");

        VulkanApi.vkGetPhysicalDeviceMemoryProperties(device.PhysicalDevice, out var mem);
        for (int i = 0; i < mem.memoryTypeCount; i++)
        {
            uint flags = *(uint*)(mem.memoryTypes + i * 8);
            uint heap = *(uint*)(mem.memoryTypes + i * 8 + 4);
            output.WriteLine($"  type[{i}] flags=0x{flags:X} heap={heap}");
        }

        foreach (uint ht in new uint[] { 0, HandleD3D12Heap, HandleD3D12Resource, HandleHostAlloc, HandleHostForeign })
        {
            nint buf = CreateBuffer(device, ProbeBytes, ht, out int cr);
            if (buf == 0) { output.WriteLine($"  reqs(handle=0x{ht:X}): vkCreateBuffer={cr}"); continue; }
            VulkanApi.vkGetBufferMemoryRequirements(device.Handle, buf, out var req);
            output.WriteLine($"  reqs(handle=0x{ht:X}): size={req.size} alignment={req.alignment} typeBits=0x{req.memoryTypeBits:X}");
            VulkanApi.vkDestroyBuffer(device.Handle, buf, 0);
        }

        nint fnExt = VulkanApi.vkGetInstanceProcAddr(device.Instance, "vkGetPhysicalDeviceExternalBufferProperties");
        if (fnExt == 0) fnExt = VulkanApi.vkGetInstanceProcAddr(device.Instance, "vkGetPhysicalDeviceExternalBufferPropertiesKHR");
        if (fnExt != 0)
        {
            var getExt = (delegate* unmanaged<nint, ExternalBufferInfo*, ExternalBufferProperties*, void>)fnExt;
            foreach (uint ht in new uint[] { HandleOpaqueWin32, HandleD3D12Heap, HandleD3D12Resource, HandleHostAlloc, HandleHostForeign })
            {
                var info = new ExternalBufferInfo { sType = 1000071002, usage = (uint)VulkanDevice.BufferUsage, handleType = ht };
                var props = new ExternalBufferProperties { sType = 1000071003 };
                getExt(device.PhysicalDevice, &info, &props);
                output.WriteLine($"  extbuf(handle=0x{ht:X}): features=0x{props.features:X} (1=dedicated_only 2=exportable 4=importable) compatible=0x{props.compatible:X}");
            }
        }
        else output.WriteLine("  vkGetPhysicalDeviceExternalBufferProperties: not resolvable");

        if (!device.HasExternalMemoryWin32) return;
        ulong? luid = device.DeviceLuid();
        Skip.If(luid is null, "no LUID");
        Assert.True(D3dNative.CreateDXGIFactory1(D3dNative.IidDxgiFactory4, out nint factory) >= 0);
        nint d3d = 0;
        try
        {
            Assert.True(D3dNative.EnumAdapterByLuid(factory, luid!.Value, out nint adapter) >= 0);
            int hr = D3dNative.D3D12CreateDevice(adapter, D3dNative.D3D_FEATURE_LEVEL_11_0, D3dNative.IidD3D12Device, out d3d);
            ComVtbl.Release(adapter);
            Assert.True(hr >= 0, $"D3D12CreateDevice 0x{hr:X8}");

            nint fnProps = VulkanApi.vkGetDeviceProcAddr(device.Handle, "vkGetMemoryWin32HandlePropertiesKHR");
            Assert.NotEqual(0, fnProps);
            var getProps = (delegate* unmanaged<nint, uint, nint, Win32HandleProperties*, int>)fnProps;

            // Arm H1: the DirectStorage heap (DEFAULT, SHARED | ALLOW_ONLY_BUFFERS) -> D3D12_HEAP import. Arm H2: SHARED only.
            foreach (var (label, flags) in new[] { ("H1 heap shared|buffers", D3dNative.HeapFlagShared | D3dNative.HeapFlagAllowOnlyBuffers), ("H2 heap shared", D3dNative.HeapFlagShared) })
            {
                var desc = new D3dNative.HeapDesc { SizeInBytes = (ulong)ProbeBytes, Type = D3dNative.HeapTypeDefault, Alignment = 64 << 10, Flags = flags };
                hr = D3dNative.CreateHeap(d3d, desc, out nint heap);
                if (hr < 0) { output.WriteLine($"  {label}: CreateHeap 0x{hr:X8}"); continue; }
                hr = D3dNative.CreateSharedHandle(d3d, heap, out nint handle);
                if (hr < 0) { output.WriteLine($"  {label}: CreateSharedHandle 0x{hr:X8}"); ComVtbl.Release(heap); continue; }
                TryImport(device, getProps, label, HandleD3D12Heap, handle, dedicated: false);
                D3dNative.CloseHandle(handle);
                ComVtbl.Release(heap);
            }

            // Arm R1: a committed buffer resource in a SHARED DEFAULT heap -> D3D12_RESOURCE import (dedicated and not).
            hr = D3dNative.CreateCommittedBufferResource(d3d, (ulong)ProbeBytes, D3dNative.HeapFlagShared, out nint res);
            if (hr < 0) output.WriteLine($"  R1 committed: CreateCommittedResource 0x{hr:X8}");
            else
            {
                hr = D3dNative.CreateSharedHandle(d3d, res, out nint handle);
                if (hr < 0) output.WriteLine($"  R1 committed: CreateSharedHandle 0x{hr:X8}");
                else
                {
                    TryImport(device, getProps, "R1 committed dedicated", HandleD3D12Resource, handle, dedicated: true);
                    TryImport(device, getProps, "R1 committed plain", HandleD3D12Resource, handle, dedicated: false);
                    D3dNative.CloseHandle(handle);
                }
                ComVtbl.Release(res);
            }
        }
        finally
        {
            ComVtbl.Release(d3d);
            ComVtbl.Release(factory);
        }
    }

    private void TryImport(VulkanDevice device, delegate* unmanaged<nint, uint, nint, Win32HandleProperties*, int> getProps,
        string label, uint handleType, nint handle, bool dedicated)
    {
        var props = new Win32HandleProperties { sType = 1000073002 };
        int pr = getProps(device.Handle, handleType, handle, &props);
        nint buf = CreateBuffer(device, ProbeBytes, handleType, out int cr);
        if (buf == 0) { output.WriteLine($"  {label}: handleProps={pr} bits=0x{props.memoryTypeBits:X}; vkCreateBuffer={cr}"); return; }
        VulkanApi.vkGetBufferMemoryRequirements(device.Handle, buf, out var req);
        output.WriteLine($"  {label}: handleProps={pr} handleBits=0x{props.memoryTypeBits:X} reqBits=0x{req.memoryTypeBits:X} req.size={req.size} align={req.alignment}");

        // Try every type the BUFFER accepts, whatever the handle reported: separates "driver reports no bits" from "driver refuses".
        for (uint t = 0; t < 32; t++)
        {
            if ((req.memoryTypeBits & (1u << (int)t)) == 0) continue;
            var dai = new DedicatedAllocateInfo { sType = 1000127001, buffer = buf };
            var imp = new ImportWin32HandleInfo { sType = 1000073000, handleType = handleType, handle = handle, pNext = dedicated ? (nint)(&dai) : 0 };
            var mai = new VkMemoryAllocateInfo { sType = VkStructureType.MemoryAllocateInfo, pNext = (nint)(&imp), allocationSize = (ulong)ProbeBytes, memoryTypeIndex = t };
            int ar = VulkanApi.vkAllocateMemory(device.Handle, mai, 0, out nint memory);
            int br = int.MinValue;
            if (ar >= 0)
            {
                br = VulkanApi.vkBindBufferMemory(device.Handle, buf, memory, 0);
                VulkanApi.vkFreeMemory(device.Handle, memory, 0);
            }
            output.WriteLine($"    type {t}: vkAllocateMemory={ar} bind={(br == int.MinValue ? "-" : br.ToString())}");
            if (ar >= 0 && br >= 0) break; // a buffer can only be bound once
        }
        VulkanApi.vkDestroyBuffer(device.Handle, buf, 0);
    }

    private static nint CreateBuffer(VulkanDevice device, long bytes, uint handleTypes, out int result)
    {
        var ext = new VkExternalMemoryBufferCreateInfo { sType = 1000072000, handleTypes = handleTypes };
        var bci = new VkBufferCreateInfo
        {
            sType = VkStructureType.BufferCreateInfo,
            pNext = handleTypes == 0 ? 0 : (nint)(&ext),
            size = (ulong)bytes,
            usage = VulkanDevice.BufferUsage,
            sharingMode = VkSharingMode.Exclusive,
        };
        result = VulkanApi.vkCreateBuffer(device.Handle, bci, 0, out nint buffer);
        return result < 0 ? 0 : buffer;
    }
}
