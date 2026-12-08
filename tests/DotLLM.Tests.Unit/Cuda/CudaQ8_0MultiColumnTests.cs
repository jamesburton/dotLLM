using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Issue #2091: column c of the multi-column Q8_0 GEMV (<c>quantized_gemv_q8_0_mmvq_large_preq_c{2..8}</c>, fed by the batched
/// Q8_1 quantiser) must be BIT-IDENTICAL to what one-token decode computes for row c (single quantiser plus
/// <c>quantized_gemv_q8_0_mmvq_large_preq</c>). Closeness is not enough: greedy speculation flips on FP16 ties.
/// Every column has its own activations, so a wrong column stride cannot pass.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQ8_0MultiColumnTests(ITestOutputHelper output)
{
    private const int BlockBytes = 34;

    [SkippableTheory]
    [InlineData(3, 1056)]       // 33 blocks per row: a tail inside the 32-block step
    [InlineData(37, 2080)]      // 65 blocks per row
    [InlineData(2049, 2048)]    // odd n
    [InlineData(896, 4864)]     // Qwen2.5-0.5B down
    [InlineData(2048, 8192)]    // Llama-3.2-1B down
    public void EveryColumn_IsBitIdenticalToTheDecodeKernel(int n, int k)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        string ptx = FindPtxDir() ?? throw new InvalidOperationException("ptx dir not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptx);
        Assert.True(kernels.HasMmq(QuantizationType.Q8_0), "the Q8_0 decode kernel is not loaded (stale PTX?)");

        const int MaxColumns = CudaKernels.KQuantRows4MaxColumns;
        var rng = new Random(2091 ^ n ^ k);
        byte[] w = new byte[(long)n * (k / 32) * BlockBytes];
        for (int off = 0; off < w.Length; off += BlockBytes)
        {
            Half d = (Half)(0.002 + rng.NextDouble() * 0.03);
            MemoryMarshal.Write(w.AsSpan(off, 2), in d);
            for (int j = 0; j < 32; j++) w[off + 2 + j] = (byte)rng.Next(-128, 128);
        }
        Half[] x = new Half[MaxColumns * k];
        for (int i = 0; i < x.Length; i++)
            x[i] = (Half)((rng.NextDouble() - 0.5) * ((i / 32) % 5 == 2 ? 6.0 : 0.8) * (1 + i / k * 0.37));

        var allocations = new List<nint>();
        nint Alloc(long bytes)
        {
            CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)bytes).ThrowOnError();
            allocations.Add(p);
            return p;
        }
        try
        {
            nint dW = Alloc(w.Length), dX = Alloc((long)x.Length * 2), dY = Alloc((long)MaxColumns * n * 2);
            nint single = Alloc(CudaForwardState.PreQ8_1ScratchBytes(k)),
                 batched = Alloc((long)MaxColumns * CudaForwardState.PreQ8_1ScratchBytes(k));
            fixed (byte* p = w) CudaDriverApi.cuMemcpyHtoD_v2(dW, (nint)p, (nuint)w.Length).ThrowOnError();
            fixed (Half* p = x) CudaDriverApi.cuMemcpyHtoD_v2(dX, (nint)p, (nuint)((long)x.Length * 2)).ThrowOnError();

            ushort[] Read(int count)
            {
                var result = new ushort[count];
                fixed (ushort* p = result) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dY, (nuint)((long)count * 2)).ThrowOnError();
                return result;
            }
            // Poison first, so an unwritten element cannot pass.
            void Poison() => CudaDriverApi.cuMemsetD8_v2(dY, 0xFF, (nuint)((long)MaxColumns * n * 2)).ThrowOnError();

            var expected = new ushort[MaxColumns][];
            for (int c = 0; c < MaxColumns; c++)
            {
                Poison();
                nint row = dX + (nint)((long)c * k * 2);
                kernels.LaunchQuantizeXToQ8_1(row, single, k, stream.Handle);
                kernels.LaunchQuantizedGemvMmq(dW, QuantizationType.Q8_0, row, dY, n, k, single, stream.Handle);
                stream.Synchronize();
                expected[c] = Read(n);
                if (c > 0)
                    Assert.False(expected[c].AsSpan().SequenceEqual(expected[c - 1]), "columns must differ or the test is blind");
            }

            var failures = new List<string>();
            for (int columns = 2; columns <= MaxColumns; columns++)
            {
                Assert.True(kernels.HasQ8_0Multi(columns), $"_c{columns} is not loaded (stale PTX?)");
                Poison();
                kernels.LaunchQuantizeXToQ8_1Batched(dX, batched, k, columns, stream.Handle);
                kernels.LaunchQuantizedGemvQ8_0Multi(dW, batched, dY, n, k, columns, stream.Handle);
                stream.Synchronize();
                ushort[] actual = Read(columns * n);
                for (int c = 0; c < columns; c++)
                {
                    int differing = 0;
                    for (int i = 0; i < n; i++)
                        if (actual[c * n + i] != expected[c][i])
                            differing++;
                    if (differing > 0) failures.Add($"_c{columns} column {c}: {differing}/{n}");
                }
            }
            output.WriteLine($"n={n} k={k}: " + (failures.Count == 0 ? "_c2.._c8 bit-identical" : string.Join("; ", failures)));
            Assert.True(failures.Count == 0, string.Join("; ", failures));
        }
        finally
        {
            foreach (nint p in allocations) CudaDriverApi.cuMemFree_v2(p);
        }
    }

    private static string? FindPtxDir()
    {
        foreach (var dir in new[]
                 {
                     Path.Combine(AppContext.BaseDirectory, "ptx"),
                     Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx"),
                 })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }
}
