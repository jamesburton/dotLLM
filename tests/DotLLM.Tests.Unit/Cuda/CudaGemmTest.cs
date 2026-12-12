using System.Runtime.InteropServices;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Tests cuBLAS GEMM correctness against CPU reference for various matrix sizes.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaGemmTest : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly CudaContext? _ctx;
    private readonly CudaStream? _stream;
    private readonly CudaCublasHandle? _cublas;

    public CudaGemmTest(ITestOutputHelper output)
    {
        _out = output;
        if (!CudaDevice.IsAvailable()) return;
        _ctx = CudaContext.Create(0);
        _stream = CudaStream.Create();
        _cublas = CudaCublasHandle.Create();
        _cublas.SetStream(_stream);
    }

    [SkippableFact]
    public unsafe void LinearF16_GEMV_MatchesCpuReference()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        TestLinear(m: 1, k: 64, n: 32, "GEMV m=1");
    }

    [SkippableFact]
    public unsafe void LinearF16_GEMM_MatchesCpuReference()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        TestLinear(m: 5, k: 64, n: 32, "GEMM m=5");
    }

    [SkippableFact]
    public unsafe void LinearF16_LargeGEMM_MatchesCpuReference()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        TestLinear(m: 5, k: 576, n: 576, "GEMM 576x576");
    }

    // #2295: the accumulate type belongs to a model's cuBLAS handle. Another model's load (here: configuring a second
    // handle as eligible) must not change the bits this one produces. The second handle is the control that FP16
    // accumulation is observable at this shape at all.
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    public unsafe void AnotherModelsAccumulateType_DoesNotChangeThisModels(int m)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        Skip.If(CudaGemm.Override16F is not null, "DOTLLM_CUDA_GEMM_16F forces every handle.");
        const int k = 2048, n = 64;
        var rng = new Random(7);
        Half[] xHost = new Half[m * k], wHost = new Half[n * k];
        for (int i = 0; i < xHost.Length; i++) xHost[i] = (Half)(rng.NextSingle() * 2 - 1);
        for (int i = 0; i < wHost.Length; i++) wHost[i] = (Half)(rng.NextSingle() * 2 - 1);

        CudaDriverApi.cuMemAlloc_v2(out nint devX, (nuint)(xHost.Length * 2)).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out nint devW, (nuint)(wHost.Length * 2)).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out nint devY, (nuint)((long)m * n * 2)).ThrowOnError();
        try
        {
            fixed (Half* px = xHost) CudaDriverApi.cuMemcpyHtoD_v2(devX, (nint)px, (nuint)(xHost.Length * 2)).ThrowOnError();
            fixed (Half* pw = wHost) CudaDriverApi.cuMemcpyHtoD_v2(devW, (nint)pw, (nuint)(wHost.Length * 2)).ThrowOnError();

            ushort[] Run(CudaCublasHandle handle)
            {
                CudaGemm.LinearF16(handle.Handle, devX, devW, devY, m, k, n, _stream!.Handle);
                _stream!.Synchronize();
                var y = new ushort[m * n];
                fixed (ushort* py = y) CudaDriverApi.cuMemcpyDtoH_v2((nint)py, devY, (nuint)((long)m * n * 2)).ThrowOnError();
                return y;
            }

            ushort[] before = Run(_cublas!);
            using var other = CudaCublasHandle.Create();
            CudaGemm.ConfigureDefault(other.Handle, deviceEligible: true);
            ushort[] after = Run(_cublas!);
            ushort[] otherRow = Run(other);

            Assert.Equal(before, after);   // the behaviour first: this model's output bits are unmoved
            Assert.True(CudaGemm.Uses16F(other.Handle));
            Assert.False(CudaGemm.Uses16F(_cublas!.Handle));
            int differing = before.Zip(otherRow, (a, b) => a == b ? 0 : 1).Sum();
            _out.WriteLine($"m={m}: FP16 accumulation differs from FP32 in {differing} of {before.Length} outputs");
            Assert.True(differing > 0, "FP16 accumulation produced the same bits: the test could not see a flipped flag");
        }
        finally
        {
            CudaDriverApi.cuMemFree_v2(devX);
            CudaDriverApi.cuMemFree_v2(devW);
            CudaDriverApi.cuMemFree_v2(devY);
        }
    }

    private unsafe void TestLinear(int m, int k, int n, string label)
    {
        var rng = new Random(42);

        // Generate random FP16 data
        Half[] xHost = new Half[m * k];
        Half[] wHost = new Half[n * k];
        for (int i = 0; i < xHost.Length; i++)
            xHost[i] = (Half)(rng.NextSingle() * 2 - 1);
        for (int i = 0; i < wHost.Length; i++)
            wHost[i] = (Half)(rng.NextSingle() * 2 - 1);

        // CPU reference: Y[m,n] = X[m,k] @ W^T (W is [n,k])
        float[] yCpu = new float[m * n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                float sum = 0;
                for (int p = 0; p < k; p++)
                    sum += (float)xHost[i * k + p] * (float)wHost[j * k + p];
                yCpu[i * n + j] = sum;
            }

        // GPU: allocate, upload, compute
        long xBytes = (long)m * k * sizeof(ushort);
        long wBytes = (long)n * k * sizeof(ushort);
        long yBytes = (long)m * n * sizeof(ushort);

        CudaDriverApi.cuMemAlloc_v2(out nint devX, (nuint)xBytes).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out nint devW, (nuint)wBytes).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out nint devY, (nuint)yBytes).ThrowOnError();

        try
        {
            fixed (Half* px = xHost) CudaDriverApi.cuMemcpyHtoD_v2(devX, (nint)px, (nuint)xBytes).ThrowOnError();
            fixed (Half* pw = wHost) CudaDriverApi.cuMemcpyHtoD_v2(devW, (nint)pw, (nuint)wBytes).ThrowOnError();

            CudaGemm.LinearF16(_cublas!.Handle, devX, devW, devY, m, k, n, _stream!.Handle);
            _stream!.Synchronize();

            // Download result
            Half[] yGpu = new Half[m * n];
            fixed (Half* py = yGpu) CudaDriverApi.cuMemcpyDtoH_v2((nint)py, devY, (nuint)yBytes).ThrowOnError();

            // Compare
            float maxDiff = 0;
            for (int i = 0; i < m * n; i++)
            {
                float diff = MathF.Abs(yCpu[i] - (float)yGpu[i]);
                if (diff > maxDiff) maxDiff = diff;
            }

            _out.WriteLine($"{label}: max diff = {maxDiff:F4} (m={m}, k={k}, n={n})");

            // FP16 output should be close to FP32 reference
            // For k=576, max diff should be < 1.0 (FP16 accumulation noise)
            Assert.True(maxDiff < 2.0f, $"{label}: max diff {maxDiff} too large");
        }
        finally
        {
            CudaDriverApi.cuMemFree_v2(devX);
            CudaDriverApi.cuMemFree_v2(devW);
            CudaDriverApi.cuMemFree_v2(devY);
        }
    }

    public void Dispose()
    {
        _cublas?.Dispose();
        _stream?.Dispose();
        _ctx?.Dispose();
    }
}
