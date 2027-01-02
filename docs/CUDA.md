# CUDA Backend Architecture — dotLLM

## GPU Acceleration from .NET: Alternatives Research

Before committing to the native C/CUDA shared library approach (CMake → `libdotllm_native.so` → P/Invoke), we evaluated every viable path to GPU compute from C#/.NET. The goal: determine whether dotLLM can avoid creating a C/C++ library project while maintaining competitive inference performance.

### Evaluated Approaches

**ILGPU** (v1.5.3, ilgpu.net) is the strongest pure-C# option. It JIT-compiles C# kernel methods through .NET IL → SSA IR → CUDA PTX at runtime, entirely in managed code. Sponsored by G-Research, actively maintained, ~1,700 GitHub stars. Key strength: built-in cuBLAS wrapper in `ILGPU.Algorithms` providing FP16 GEMM with automatic Tensor Core usage. Key gaps: no Tensor Core access from custom kernels (no `wmma`/`mma.sync` API), no bfloat16 support, no published LLM workload benchmarks (one third-party benchmark showed ~3.7× slower than native for a physics workload). Flash Attention would be technically possible but impractical without direct Tensor Core access.

**ManagedCuda** (v13.0.64 by Michael Kunz) wraps the CUDA Driver API 1:1 in C# — loads PTX modules, calls cuBLAS, manages device memory. No kernel compilation, just orchestration. Critical issue: **switched to GPLv3/Commercial dual license from CUDA 12 onward**, making it incompatible with dotLLM's GPL v3 license without careful verification, and problematic for any future relicensing. Single-maintainer continuity risk. However, the architectural pattern it uses — P/Invoke against NVIDIA's own driver libraries + PTX loading — is freely replicable.

**ComputeSharp** (v3.2.0 by Sergio Pedri / Microsoft) transpiles C# to HLSL via Roslyn source generators, runs on DirectX 12. Production-proven (Microsoft Store, Paint.NET 5.0) but **fundamentally unsuitable**: Windows-only (DX12 hard dependency, cross-platform explicitly rejected), no CUDA/cuBLAS, no FP16, no tensor cores.

**Silk.NET** (v2.23.0, .NET Foundation) provides low-level Vulkan/OpenCL/DirectX bindings. **No CUDA bindings** (GitHub issue #558 never implemented). Vulkan compute path is viable — `VK_NV_cooperative_matrix2` (Oct 2024) adds dequantization callbacks specifically for quantized LLM inference, and recent benchmarks show Vulkan approaching CUDA parity on RTX 4090. But you'd write GLSL shaders, not C#, and build an entire compute framework — similar effort to CUDA with less ecosystem support.

**NVIDIA provides no official .NET SDK.** Confirmed by NVIDIA staff (March 2025): "None of them are directly provided by or supported by NVIDIA." Historical projects Alea GPU and Hybridizer are both defunct.

**OpenCL** lacks Tensor Core access entirely. **WebGPU** has buffer size limits (256MB–1GB, insufficient for model weights). **No Roslyn source generator compiles C# to PTX.** **.NET 9/10 add zero GPU compute** — `System.Numerics.Tensors` is CPU-only SIMD.

### Conclusion

No pure-C# approach matches native CUDA for LLM inference. However, the ManagedCuda pattern — P/Invoke directly against NVIDIA's system libraries + load PTX text files — achieves full native CUDA performance **without creating any C/C++ shared library**. We adopt this approach with our own minimal P/Invoke declarations (~30 functions), avoiding the ManagedCuda dependency and its GPLv3 license.

### Capability Comparison

| Capability | ILGPU (pure C#) | ManagedCuda + PTX | Own P/Invoke + PTX | Vulkan via Silk.NET |
|---|---|---|---|---|
| **cuBLAS GEMM** | ✅ Built-in wrapper | ✅ Full wrapper | ✅ Direct calls | ❌ No (use coopmat) |
| **Custom GPU kernels** | ✅ C# kernels | ✅ CUDA C → PTX | ✅ CUDA C → PTX | ✅ GLSL → SPIR-V |
| **Tensor Cores (custom)** | ❌ Only via cuBLAS | ✅ Full access | ✅ Full access | ✅ Via cooperative matrix |
| **FP16 / BF16** | FP16 only, no BF16 | ✅ Full | ✅ Full | ✅ FP16 (BF16 varies) |
| **Flash Attention** | ⚠️ Very difficult | ✅ Native quality | ✅ Native quality | ✅ Proven in research |
| **Memory management** | ✅ Full control | ✅ Full control | ✅ Full control | ✅ Full control |
| **Linux support** | ✅ | ✅ | ✅ | ✅ |
| **No C/C++ build system** | ✅ | ✅ (nvcc only) | ✅ (nvcc only) | ✅ (glslc only) |
| **License risk** | NCSA (permissive) | GPLv3/Commercial | None (own code) | MIT (Silk.NET) |
| **Multi-vendor GPU** | ❌ | ❌ NVIDIA only | ❌ NVIDIA only | ✅ Cross-vendor |
| **Perf vs native CUDA** | ~60–80% estimated | ~98–100% | ~98–100% | ~70–95% (improving) |

---

## Chosen Architecture: PTX Loading via CUDA Driver API

dotLLM uses NVIDIA's **CUDA Driver API** (`libcuda.so` / `nvcuda.dll`) and **cuBLAS** (`libcublas.so` / `cublas64_*.dll`) directly via P/Invoke. CUDA kernels are written in `.cu` files, compiled to PTX with a single `nvcc -ptx` command (no CMake, no shared library project), and loaded at runtime. The application is entirely C# — PTX files ship alongside the .NET assemblies as content files.

### How It Works

```
┌─────────────────┐     nvcc -ptx      ┌──────────────┐
│  rmsnorm.cu     │ ──────────────────► │ rmsnorm.ptx  │  (text file, ships with app)
│  rope.cu        │   (one command,     │ rope.ptx     │
│  attention.cu   │    no build system) │ attention.ptx│
│  dequant.cu     │                     │ dequant.ptx  │
└─────────────────┘                     └──────┬───────┘
                                               │ loaded at runtime
┌──────────────────────────────────────────────▼───────────────────┐
│  C# application                                                  │
│                                                                  │
│  [LibraryImport("cuda")]     ← NVIDIA's driver (on system)      │
│  cuModuleLoadData(ptxBytes)  ← loads PTX text into module        │
│  cuModuleGetFunction(module) ← gets kernel handle                │
│  cuLaunchKernel(func, ...)   ← launches on GPU                  │
│                                                                  │
│  [LibraryImport("cublas")]   ← NVIDIA's cuBLAS (on system)      │
│  cublasHgemm(...)            ← Tensor Core FP16 GEMM            │
└──────────────────────────────────────────────────────────────────┘
```

### What Libraries Are Involved

**`libcuda.so` / `nvcuda.dll`** — the CUDA Driver API. Installed with every NVIDIA GPU driver. Provides: device enumeration, context management, memory allocation, PTX module loading, kernel launching, stream management. This is what ManagedCuda wraps, and what we P/Invoke directly.

**`libcublas.so` / `cublas64_*.dll`** — cuBLAS. Installed with the CUDA Toolkit. Provides FP16 GEMM (`cublasHgemm`) with automatic Tensor Core usage when matrix dimensions are multiples of 8 — the single most important operation in LLM inference.

No dotLLM-authored `.so` or `.dll` is ever created.

### PTX: Text-Based GPU Intermediate Representation

PTX (Parallel Thread Execution) is NVIDIA's virtual instruction set — a text-based intermediate representation that the GPU driver JIT-compiles to native SASS instructions for the specific GPU at load time. It is architecturally analogous to SPIR-V for Vulkan or DXIL for DirectX — a shader file, not a compiled binary.

Key properties:
- **Architecture-independent**: the same PTX file runs on any GPU from sm_50 (Maxwell) through sm_90 (Hopper). The driver handles ISA translation.
- **Text-based**: human-readable, diffable, embeddable as string constants or .NET embedded resources.
- **JIT-compiled**: first load incurs ~100–500ms JIT compilation per module. The driver caches compiled kernels across runs (`~/.nv/ComputeCache`).
- **Fatbin option**: `nvcc` can produce fatbin files bundling PTX with pre-compiled SASS for specific architectures, eliminating JIT overhead entirely.

### Comparison with Original Plan (Shared Library Approach)

The original Step 31 plan creates `native/CMakeLists.txt` → builds `libdotllm_native.so`/`.dll` → wraps all CUDA operations behind a flat C API header (`dotllm_native.h`) → P/Invokes through `NativeMethods.cs`.

| Aspect | Shared Library (original) | PTX Loading (chosen) |
|---|---|---|
| **Build system** | CMake project, multi-target | `nvcc -ptx` (one command) |
| **Output artifact** | `libdotllm_native.so/.dll` | `*.ptx` text files |
| **C wrapper layer** | ~30 C functions in header | None — P/Invoke NVIDIA's API directly |
| **Memory/stream mgmt** | Custom C wrappers around cudaMalloc | Direct cuMemAlloc_v2 P/Invoke |
| **cuBLAS access** | Through custom C wrapper | Direct cublasHgemm P/Invoke |
| **Kernel code** | Same `.cu` kernels | Same `.cu` kernels (with `extern "C"`) |
| **Error handling** | Custom error codes | CUDA Driver API error codes (CUresult) |
| **Cross-compilation** | CMake cross-compile + RID packaging | PTX is arch-independent, no cross-compile |
| **CI complexity** | CUDA Toolkit + CMake + native build | CUDA Toolkit + single nvcc command |
| **Runtime dependency** | libdotllm_native + libcuda + libcublas | libcuda + libcublas (system-installed) |

The CUDA kernel code is **identical** in both approaches — the same RMSNorm, RoPE, attention, dequantization kernels. The difference is purely in how they're compiled (shared library vs PTX) and how C# calls them (through a custom C wrapper vs directly through NVIDIA's Driver API).

---

## P/Invoke Layer

### CUDA Driver API Declarations

~25 function declarations against `libcuda.so` / `nvcuda.dll`, covering initialization, device queries, context management, PTX module loading, kernel launching, memory operations, streams, and error handling. Following existing `CpuAffinity.cs` conventions with `[LibraryImport]` source generator.

```csharp
// src/DotLLM.Cuda/Interop/CudaDriverApi.cs
using System.Runtime.InteropServices;

namespace DotLLM.Cuda.Interop;

/// <summary>
/// Minimal P/Invoke declarations against NVIDIA's CUDA Driver API.
/// libcuda.so (Linux) / nvcuda.dll (Windows) — installed with GPU driver.
/// All functions return CUresult (int): 0 = CUDA_SUCCESS, non-zero = error.
/// </summary>
internal static partial class CudaDriverApi
{
    // .NET resolves "cuda" to libcuda.so (Linux) / nvcuda.dll (Windows)
    private const string LibName = "cuda";

    // ── Initialization ──────────────────────────────────────────────

    [LibraryImport(LibName)]
    internal static partial int cuInit(uint flags);

    // ── Device ──────────────────────────────────────────────────────

    [LibraryImport(LibName)]
    internal static partial int cuDeviceGet(out int device, int ordinal);

    [LibraryImport(LibName)]
    internal static partial int cuDeviceGetCount(out int count);

    [LibraryImport(LibName)]
    internal static partial int cuDeviceGetName(
        [MarshalAs(UnmanagedType.LPArray)] byte[] name, int len, int device);

    [LibraryImport(LibName)]
    internal static partial int cuDeviceTotalMem_v2(out nuint bytes, int device);

    [LibraryImport(LibName)]
    internal static partial int cuDeviceGetAttribute(
        out int value, int attribute, int device);

    // ── Context ─────────────────────────────────────────────────────

    [LibraryImport(LibName)]
    internal static partial int cuCtxCreate_v2(out nint ctx, uint flags, int device);

    [LibraryImport(LibName)]
    internal static partial int cuCtxDestroy_v2(nint ctx);

    [LibraryImport(LibName)]
    internal static partial int cuCtxSetCurrent(nint ctx);

    [LibraryImport(LibName)]
    internal static partial int cuCtxGetCurrent(out nint ctx);

    // ── Module (PTX loading) ────────────────────────────────────────

    [LibraryImport(LibName)]
    internal static partial int cuModuleLoadData(out nint module, nint ptxImage);

    [LibraryImport(LibName)]
    internal static partial int cuModuleLoadDataEx(
        out nint module, nint ptxImage, uint numOptions,
        nint options, nint optionValues);

    [LibraryImport(LibName)]
    internal static partial int cuModuleGetFunction(
        out nint function, nint module,
        [MarshalAs(UnmanagedType.LPStr)] string name);

    [LibraryImport(LibName)]
    internal static partial int cuModuleUnload(nint module);

    // ── Kernel launch ───────────────────────────────────────────────

    [LibraryImport(LibName)]
    internal static partial int cuLaunchKernel(
        nint function,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes, nint stream,
        nint kernelParams, nint extra);

    // ── Memory ──────────────────────────────────────────────────────

    [LibraryImport(LibName)]
    internal static partial int cuMemAlloc_v2(out nint devicePtr, nuint bytesize);

    [LibraryImport(LibName)]
    [SuppressGCTransition] // trivially short — just cudaFree
    internal static partial int cuMemFree_v2(nint devicePtr);

    [LibraryImport(LibName)]
    internal static partial int cuMemcpyHtoD_v2(
        nint dstDevice, nint srcHost, nuint byteCount);

    [LibraryImport(LibName)]
    internal static partial int cuMemcpyDtoH_v2(
        nint dstHost, nint srcDevice, nuint byteCount);

    [LibraryImport(LibName)]
    internal static partial int cuMemcpyDtoD_v2(
        nint dstDevice, nint srcDevice, nuint byteCount);

    [LibraryImport(LibName)]
    internal static partial int cuMemcpyHtoDAsync_v2(
        nint dstDevice, nint srcHost, nuint byteCount, nint stream);

    [LibraryImport(LibName)]
    internal static partial int cuMemcpyDtoHAsync_v2(
        nint dstHost, nint srcDevice, nuint byteCount, nint stream);

    [LibraryImport(LibName)]
    internal static partial int cuMemsetD8_v2(nint dstDevice, byte value, nuint n);

    // ── Streams ─────────────────────────────────────────────────────

    [LibraryImport(LibName)]
    internal static partial int cuStreamCreate(out nint stream, uint flags);

    [LibraryImport(LibName)]
    internal static partial int cuStreamDestroy_v2(nint stream);

    [LibraryImport(LibName)]
    internal static partial int cuStreamSynchronize(nint stream);

    // ── Error ───────────────────────────────────────────────────────

    [LibraryImport(LibName)]
    internal static partial int cuGetErrorName(int error, out nint str);

    [LibraryImport(LibName)]
    internal static partial int cuGetErrorString(int error, out nint str);
}
```

### cuBLAS Declarations

~6 function declarations for GEMM operations:

```csharp
// src/DotLLM.Cuda/Interop/CublasApi.cs
using System.Runtime.InteropServices;

namespace DotLLM.Cuda.Interop;

/// <summary>
/// Minimal cuBLAS P/Invoke. libcublas.so / cublas64_*.dll — from CUDA Toolkit.
/// </summary>
internal static partial class CublasApi
{
    private const string LibName = "cublas";

    [LibraryImport(LibName)]
    internal static partial int cublasCreate_v2(out nint handle);

    [LibraryImport(LibName)]
    internal static partial int cublasDestroy_v2(nint handle);

    [LibraryImport(LibName)]
    internal static partial int cublasSetStream_v2(nint handle, nint stream);

    [LibraryImport(LibName)]
    internal static partial int cublasSetMathMode(nint handle, int mode);
    // CUBLAS_TENSOR_OP_MATH = 1 — enable Tensor Core usage

    // FP16 GEMM — C = alpha * op(A) * op(B) + beta * C, all FP16
    // Tensor Cores used automatically when dims are multiples of 8
    // Row-major trick: compute C^T = B^T @ A^T via swapped args
    [LibraryImport(LibName)]
    internal static partial int cublasHgemm(
        nint handle,
        int transa, int transb,     // cublasOperation_t: 0=N, 1=T, 2=C
        int m, int n, int k,
        in ushort alpha,            // __half passed as ushort
        nint A, int lda,
        nint B, int ldb,
        in ushort beta,
        nint C, int ldc);

    // GemmEx — mixed precision (FP16 input, FP32 accumulate)
    [LibraryImport(LibName)]
    internal static partial int cublasGemmEx(
        nint handle,
        int transa, int transb,
        int m, int n, int k,
        nint alpha,
        nint A, int Atype, int lda,
        nint B, int Btype, int ldb,
        nint beta,
        nint C, int Ctype, int ldc,
        int computeType, int algo);
    // cudaDataType: CUDA_R_16F=2, CUDA_R_32F=0
    // cublasComputeType: CUBLAS_COMPUTE_16F=64, CUBLAS_COMPUTE_32F=68
}
```

### Error Handling

```csharp
// src/DotLLM.Cuda/Interop/CudaException.cs
namespace DotLLM.Cuda.Interop;

public sealed class CudaException : Exception
{
    public int ErrorCode { get; }

    public CudaException(int errorCode, string message)
        : base($"CUDA error {errorCode}: {message}")
    {
        ErrorCode = errorCode;
    }
}

// src/DotLLM.Cuda/Interop/CudaErrorHelper.cs
using System.Runtime.InteropServices;

namespace DotLLM.Cuda.Interop;

internal static class CudaErrorHelper
{
    internal static void ThrowOnError(this int result)
    {
        if (result == 0) return; // CUDA_SUCCESS

        string message = "Unknown CUDA error";
        CudaDriverApi.cuGetErrorString(result, out nint strPtr);
        if (strPtr != 0)
            message = Marshal.PtrToStringAnsi(strPtr) ?? message;

        throw new CudaException(result, message);
    }
}
```

---

## PTX Kernel Conventions

All CUDA kernels use `extern "C"` linkage to prevent C++ name mangling, enabling `cuModuleGetFunction` lookup by simple string name:

```cuda
// native/kernels/rmsnorm.cu
#include <cuda_fp16.h>

extern "C" __global__ void rmsnorm_f16(
    const half* __restrict__ input,
    const half* __restrict__ weight,
    half* __restrict__ output,
    const int n,
    const float eps)
{
    // Standard warp-reduction RMS normalization
    // FP16 in/out, FP32 accumulation for numerical stability
    // One block per row, warp shuffle for reduction
}
```

Compiled to PTX:

```bash
nvcc -ptx -arch=compute_80 -o rmsnorm.ptx rmsnorm.cu
```

Or for multi-architecture support (Ampere + Ada + Hopper):

```bash
nvcc -ptx \
    --generate-code arch=compute_80,code=compute_80 \
    --generate-code arch=compute_89,code=compute_89 \
    --generate-code arch=compute_90,code=compute_90 \
    -o rmsnorm.ptx rmsnorm.cu
```

### Kernel Launch from C#

The CUDA Driver API passes kernel arguments as an array of pointers to the actual values:

```csharp
public void LaunchRmsNorm(
    nint input, nint weight, nint output,
    int hiddenSize, float eps,
    uint rows, nint stream)
{
    unsafe
    {
        nint inputArg = input;
        nint weightArg = weight;
        nint outputArg = output;
        int nArg = hiddenSize;
        float epsArg = eps;

        void*[] args = [&inputArg, &weightArg, &outputArg, &nArg, &epsArg];

        fixed (void** argsPtr = args)
        {
            CudaDriverApi.cuLaunchKernel(
                _rmsnormFunc,
                gridDimX: rows, gridDimY: 1, gridDimZ: 1,
                blockDimX: 256, blockDimY: 1, blockDimZ: 1,
                sharedMemBytes: 0,
                stream: stream,
                kernelParams: (nint)argsPtr,
                extra: 0).ThrowOnError();
        }
    }
}
```

### Module Loading

PTX files are loaded once at startup and cached for the lifetime of the process. The CUDA driver caches JIT-compiled SASS in `~/.nv/ComputeCache` across process restarts.

```csharp
// src/DotLLM.Cuda/CudaModule.cs
public sealed class CudaModule : IDisposable
{
    private nint _module;
    private readonly Dictionary<string, nint> _functions = new();

    public static CudaModule LoadFromFile(string ptxPath)
    {
        byte[] ptxBytes = File.ReadAllBytes(ptxPath);
        var module = new CudaModule();

        unsafe
        {
            fixed (byte* ptxPtr = ptxBytes)
            {
                // Null-terminated — PTX is text, File.ReadAllBytes is fine
                // if the file ends without null, append one
                CudaDriverApi.cuModuleLoadData(out module._module, (nint)ptxPtr)
                    .ThrowOnError();
            }
        }
        return module;
    }

    public nint GetFunction(string name)
    {
        if (!_functions.TryGetValue(name, out nint func))
        {
            CudaDriverApi.cuModuleGetFunction(out func, _module, name)
                .ThrowOnError();
            _functions[name] = func;
        }
        return func;
    }

    public void Dispose()
    {
        if (_module != 0)
        {
            CudaDriverApi.cuModuleUnload(_module);
            _module = 0;
        }
    }
}
```

---

## Build System

### Kernel Compilation

A simple shell script replaces the entire CMake build system:

```bash
#!/bin/bash
# native/build.sh — Compile all .cu kernels to PTX

CUDA_ARCHS="compute_61"  # Pascal and newer; PTX is forward-compatible
OUT_DIR="$(dirname "$0")/ptx"
mkdir -p "$OUT_DIR"

for cu_file in "$(dirname "$0")"/kernels/*.cu; do
    base=$(basename "$cu_file" .cu)

    GENCODE_FLAGS=""
    for arch in $CUDA_ARCHS; do
        GENCODE_FLAGS="$GENCODE_FLAGS --generate-code arch=$arch,code=$arch"
    done

    nvcc -ptx $GENCODE_FLAGS \
         --use_fast_math \
         -o "$OUT_DIR/$base.ptx" \
         "$cu_file"

    echo "  $base.cu → $base.ptx"
done
```

### Building on newer CUDA SDKs (#1635)

**The baseline is CUDA 12.8, which emits PTX ISA `.version 8.7`.** Every committed `native/ptx/*.ptx`
declares 8.7. A driver rejects PTX whose `.version` is newer than it supports
(`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`) and JIT-compiles older PTX forward, so the ISA version, not the
`-arch`, sets the minimum driver. CUDA 13.0 emits 9.0, 13.1 emits 9.1 and 13.3 emits 9.3.

**A machine with a newer SDK or Visual Studio must still build.** `CompileCudaPtx`
(`native/msbuild/CudaPtx.targets` + `CudaPtxTask.cs`, imported by `DotLLM.Cuda.csproj`) does this in
the default mode:

1. **Committed PTX first.** A kernel is compiled only when its `.ptx` is missing, or its `.cu` is newer
   *and* git reports it as modified or untracked. A checkout that only bumps a `.cu`'s mtime no longer
   regenerates committed PTX with whatever toolkit is installed. That mtime-only rule is how
   #124 and #318 happened, and it is now gone.
2. **Toolkit order:** `DotLLMCudaToolkitPath` (if set, the only candidate), then the baseline
   (`CUDA_PATH_V12_8` / `...\CUDA\v12.8` / `/usr/local/cuda-12.8`), then `CUDA_PATH`, `CUDA_HOME`,
   `nvcc` on `PATH`, then every other installed toolkit, newest first.
3. **Host compiler (Windows):** `DotLLMMsvcBinDir` if set. Otherwise the newest MSVC toolset **below
   14.50**, then the newest 14.5x. (vswhere covers all instances; `-latest` was the old bug.) CUDA
   12.x, 13.0 and 13.1 reject VS 2026's MSVC 14.5x.
4. **Escalation, only on a host-compiler failure:** retry with `-allow-unsupported-compiler
   -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`. That gets past the "unsupported Microsoft Visual Studio
   version" check and the STL1002 "expected CUDA 13.2 or newer" assertion, and it logs a warning.
   A failure that is not a toolchain-version problem (a real kernel error) stops the ladder and is reported.
5. **ISA version contract** (`DotLLMPtxVersionPolicy`):
   - `pin` (default): PTX above 8.7 has its `.version` rewritten to 8.7, with a `// dotLLM: .version pinned
     from X` comment. It is accepted only if that toolkit's `ptxas` assembles it at 8.7. `ptxas` rejects
     any feature the declared version lacks, so a passing file is valid 8.7 PTX. If that fails, the next
     toolkit is tried.
   - `native`: keep the toolkit's version. The PTX loads only on a driver that supports it.
   - `strict`: reject anything above 8.7 and try the next toolkit.
6. **Never fail in `auto`.** Every failure becomes a warning. The existing PTX is kept, or the kernel is
   left unavailable (loaders treat optional kernels as absent). As a last resort, a missing PTX is
   written at its native version with a "do not commit" warning. A PTX file that did not exist at
   project load is added to `Content`, so it reaches `bin/ptx` in the same build. Deleting a `.ptx` to
   force a rebuild is safe now.

| knob (MSBuild property / env var) | values |
|---|---|
| `DotLLMCudaBuildMode` / `DOTLLM_CUDA_BUILD_MODE` | `auto` (default) · `committed` (never run nvcc) · `compile` (every failure is an error; use when regenerating PTX) · `skip` |
| `DotLLMCudaToolkitPath` / `DOTLLM_CUDA_TOOLKIT_PATH` | toolkit root; disables discovery |
| `DotLLMMsvcBinDir` / `DOTLLM_MSVC_BIN_DIR` | `...\VC\Tools\MSVC\<ver>\bin\Hostx64\x64` |
| `DotLLMPtxVersionPolicy` / `DOTLLM_PTX_VERSION_POLICY` | `pin` (default) · `native` · `strict` |
| `DotLLMCudaForceAll` | `true` treats every kernel as stale |
| `DotLLMPtxBaselineVersion`, `DotLLMCudaBaselineVersion` | `8.7`, `12.8` (also honours `DOTLLM_PTX_EXPECT_VERSION`) |
| `DOTLLM_NVCC_ALLOW_UNSUPPORTED_COMPILER=1` | legacy: always pass the override flags |

**To build exactly like the baseline**, install CUDA 12.8 side by side with
`scripts/setup-cuda-baseline.ps1`. It runs dry by default and prints the plan and the exact elevated
command; `-Apply` does the install. It installs only `nvcc_12.8` and `cudart_12.8` (cudart pulls in
`thrust_12.8`, which carries the CCCL/libcu++ headers that `cooperative_groups` needs). It installs no
driver, no Nsight and no VS integration, and it restores the machine `CUDA_PATH` that the NVIDIA
installer repoints. With `-InstallMsvcToolset` it also adds MSVC v14.44 to the newest VS instance.
The build then picks the baseline up through `CUDA_PATH_V12_8` with no further configuration.
`build_ptx.bat` also prefers `CUDA_PATH_V12_8` (or `DOTLLM_CUDA_TOOLKIT_PATH`) over `CUDA_PATH`, and it
still asserts 8.7 per file. A toolkit unpacked somewhere non-standard, like T5500's `E:\CUDA_v12.8.1`, is
not discovered. Point `CUDA_PATH_V12_8` or `DOTLLM_CUDA_TOOLKIT_PATH` at it.

To commit a new kernel's PTX:

```bat
dotnet build src/DotLLM.Cuda -p:DotLLMCudaBuildMode=compile -p:DotLLMPtxVersionPolicy=strict
grep -m1 "^.version" native/ptx/*.ptx | sort -u -k2   &:: every file must say 8.7
```

`strict` accepts only a toolkit that natively emits 8.7 or lower, i.e. ≤ 12.8. Pinned PTX from a newer
toolkit is valid and loads, but strict keeps the committed tree byte-reproducible with the baseline.

**Measured on framework (RTX 3060, driver 621.01 / CUDA 13.5 UMD; CUDA 12.1, 12.2, 12.4, 13.0, 13.1
and 13.3; MSVC 14.29, 14.44 and 14.51)** — `ternary_adapter_residual_f32.cu`:

| nvcc | MSVC | flags | result |
|---|---|---|---|
| 13.1 | 14.51 (VS 2026) | — | ✗ unsupported Visual Studio version |
| 13.1 | 14.51 | `-allow-unsupported-compiler` | ✗ STL1002 "expected CUDA 13.2 or newer" |
| 13.1 | 14.51 | + `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` | ✓ `.version 9.1` |
| 13.1 / 13.0 | 14.44 | — | ✓ `.version 9.1` / `9.0` |
| 13.3 | 14.51 or 14.44 | — | ✓ `.version 9.3` |
| 12.4 | 14.44 | — | ✓ `.version 8.4` |
| 12.4 | 14.51 | both overrides | ✗ MSVC `type_traits` static assertions (overrides cannot rescue 12.x on VS 2026) |
| 12.1 | 14.44 | — | ✗ unsupported Visual Studio version |

CUDA 13.x on MSVC also needs `-Xcompiler /Zc:preprocessor` for every `-std=c++17` /
`cooperative_groups` kernel (`attention_f32`, `gated_delta_net_scan`, the split/hd256 flash kernels).
Without it, CCCL stops with "MSVC/cl.exe with traditional preprocessor is used". The task adds the flag for
CUDA ≥ 13 automatically.

**Pinning, tested on all 81 kernels** (2026-11-04): each kernel was compiled with CUDA 13.3 + MSVC 14.44
(`.version 9.3`) and its header rewritten to `.version 8.4`.
- ptxas from CUDA **12.4**, a genuinely older toolchain and the same check an older driver's JIT makes,
  assembled **81/81**. 13.3's ptxas agreed on all 81.
- The RTX 3060 (driver 621.01) loaded **81/81** with `cuModuleLoadData`, and all 309 entry points resolved.
- Both controls are sensitive:
  - The unpinned 9.3 files are rejected by 12.4's ptxas (81/81).
  - Rewriting to `.version 6.0`, below sm_75's minimum ISA, is rejected by ptxas (81/81) and by the driver
    (81/81, `CUDA_ERROR_INVALID_PTX` 218).
  - A `.version 9.9` header fails to load with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` (222).

  So both tools enforce the declared version.

**MSBuild modes, tested end to end on framework** (new untracked `ternary_adapter_residual_f32.cu`, no PTX;
session `CUDA_PATH` = 13.1):

| run | resolved to | PTX |
|---|---|---|
| default | CUDA 13.1 (`CUDA_PATH`) + MSVC 14.44 | 9.1 → pinned 8.7, ptxas-validated |
| `compile` + `strict` | walked past 13.1/13.3/13.0 (all above 8.7) to CUDA 12.4 | native 8.4 |
| toolkit 13.1 + `DotLLMMsvcBinDir`=14.51 (the original failure) | escalated to the override flags, warned | 9.1 → pinned 8.7 |
| toolkit 13.3 + `native` | 13.3 | 9.3 kept, warned |
| toolkit 13.3 + `strict`, `auto` | nothing ≤ 8.7 | last resort: 9.3 written with "DO NOT COMMIT" warning |
| `committed` | no nvcc | warning: kernel unavailable |
| unmodified `rmsnorm.cu` touched newer than its PTX | skipped (git: unmodified) | committed PTX untouched, `git status` clean |
| modified `gated_delta_net_scan.cu` (C++17), default | CUDA 13.1 + 14.44 + `/Zc:preprocessor` | 9.1 → pinned 8.7 |

Every run exited 0. Each new PTX reached `bin/ptx` in the same build, and all of them loaded on the
RTX 3060.

Related: the target's per-kernel `Arch` metadata mirrors `build_ptx.bat`'s `ARCH_86` list for the
same reason. A kernel using `mma.sync`/`cp.async` compiled at the `compute_75` default produces
PTX that parses at build time and fails to JIT at module load, which `CudaKernels` catches and
turns into a silently disabled kernel — no build error, no crash.

### .NET Integration

PTX files are included as content files in the project, copied to output directory:

```xml
<!-- src/DotLLM.Cuda/DotLLM.Cuda.csproj -->
<ItemGroup>
    <Content Include="..\..\native\ptx\*.ptx" Link="ptx\%(Filename)%(Extension)">
        <CopyToOutputDirectory>PreserveNewest</CopyToOutputDirectory>
    </Content>
</ItemGroup>
```

Or embedded as resources for single-file deployment:

```xml
<ItemGroup>
    <EmbeddedResource Include="..\..\native\ptx\*.ptx" Link="ptx\%(Filename)%(Extension)" />
</ItemGroup>
```

### NativeLibrary Resolution

.NET's `NativeLibrary` resolution handles platform differences automatically. For cases where library names differ across platforms, use a resolver:

```csharp
// src/DotLLM.Cuda/Interop/CudaLibraryResolver.cs
using System.Reflection;
using System.Runtime.InteropServices;

namespace DotLLM.Cuda.Interop;

internal static class CudaLibraryResolver
{
    internal static void Register()
    {
        NativeLibrary.SetDllImportResolver(
            typeof(CudaLibraryResolver).Assembly,
            ResolveCudaLibrary);
    }

    private static nint ResolveCudaLibrary(
        string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName == "cuda")
        {
            // Linux: libcuda.so.1 (symlink from driver install)
            // Windows: nvcuda.dll (in System32)
            string osLib = RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
                ? "nvcuda.dll"
                : "libcuda.so.1";

            if (NativeLibrary.TryLoad(osLib, out nint handle))
                return handle;
        }

        if (libraryName == "cublas")
        {
            // Linux: libcublas.so.XX (versioned, from CUDA Toolkit)
            // Windows: cublas64_XX.dll
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            {
                // Try common versions: CUDA 12.x, 13.x
                foreach (var ver in new[] { "12", "11" })
                {
                    if (NativeLibrary.TryLoad($"cublas64_{ver}.dll", out nint h))
                        return h;
                }
            }
            else
            {
                if (NativeLibrary.TryLoad("libcublas.so", out nint h))
                    return h;
            }
        }

        return 0; // fall through to default resolution
    }
}
```

---

## PTX JIT Compilation Overhead

First-time PTX loading incurs ~100–500ms per module as the driver compiles PTX → SASS for the specific GPU. Mitigations:

1. **Driver kernel cache** (`~/.nv/ComputeCache`): enabled by default, persists compiled SASS across process restarts. Second launch is near-instant.
2. **Fatbin compilation**: pre-compile to SASS for target architectures alongside PTX fallback. Zero JIT overhead on matching GPUs:
   ```bash
   nvcc -fatbin \
       --generate-code arch=compute_80,code=sm_80 \
       --generate-code arch=compute_89,code=sm_89 \
       --generate-code arch=compute_90,code=sm_90 \
       --generate-code arch=compute_80,code=compute_80 \
       -o rmsnorm.fatbin rmsnorm.cu
   ```
   Load with `cuModuleLoadData` — same API, auto-selects SASS if available, falls back to PTX.
3. **Startup amortization**: all modules loaded during model initialization (which already takes 1–10s for GGUF mmap + weight upload). PTX JIT adds negligible overhead relative to weight transfer.

---

## PTX Pre-flight: `CudaKernels.ResolveAndValidatePtxDirectory` (issue #484)

**Every CUDA model factory must call `CudaKernels.ResolveAndValidatePtxDirectory(ptxDir)` before
`CudaContext.Create`, and pass its return value to `new CudaKernels(...)`.** Never write
`ptxDir ??= Path.Combine(AppContext.BaseDirectory, "ptx")` in a factory — that is what the helper
does, plus the check.

The factories set up in the order `CudaContext.Create` → `CudaStream.Create` → `cublasCreate` →
`new CudaKernels(ptxDir)`. A missing or incomplete PTX deployment is the most common way a load
fails, and without the pre-flight it is detected only *after* three device-backed handles already
exist — a failure path whose unwind must then be re-proven correct at every call site. Validating
up front is pure file-system I/O and makes the whole class of leak structurally impossible.

- Throws `DirectoryNotFoundException` if the directory is absent, `FileNotFoundException` naming the
  first missing module otherwise.
- `CudaKernels.RequiredPtxFiles` lists every module the constructor loads unconditionally, and
  `CudaKernelsPtxValidationTests.RequiredPtxFiles_MatchesUnconditionalConstructorLoads` parses the
  constructor to keep the two in sync. **Adding an unconditional `CudaModule.LoadFromFile` to the
  constructor requires adding the file to that list** (the test fails otherwise). Optional modules,
  loaded behind `File.Exists`, must stay out of it.

---

## Kernel Catalog

All kernels compiled to PTX, loaded via `cuModuleLoadData`, launched via `cuLaunchKernel`:

**FP16 pipeline (primary):**

| Kernel | File | Function Name | Block Size | Grid Size | Shared Mem |
|---|---|---|---|---|---|
| RMS Norm | `rmsnorm.cu` | `rmsnorm_f16` | 256 | rows | Warp reduction |
| Fused Add+RmsNorm | `fused_add_rmsnorm.cu` | `fused_add_rmsnorm_f16` | 256 | rows | Warp reduction |
| Per-Head RmsNorm | `per_head_rmsnorm.cu` | `per_head_rmsnorm_f16` | 256 | heads × seqLen | Warp reduction |
| RoPE | `rope.cu` | `rope_f16` | 256 | seqLen × numHeads | None |
| Attention | `attention.cu` | `attention_f16` | 256 | numHeads × seqQ | Per-head scores |
| SwiGLU | `swiglu.cu` | `swiglu_f16` | 256 | ceil(n/256) | None |
| Add | `add.cu` | `add_f16` | 256 | ceil(n/256) | None |
| Bias Add | `bias_add.cu` | `bias_add_f16` | 256 | ceil(n/256) | None |
| Softmax | `softmax.cu` | `softmax_f16` | 256 | rows | Warp reduction |
| Embedding (F32) | `embedding.cu` | `embedding_lookup_f32` | 256 | seqLen | None |
| Embedding (F16) | `embedding.cu` | `embedding_lookup_f16` | 256 | seqLen | None |
| Embedding (Q8_0) | `embedding.cu` | `embedding_lookup_q8_0` | 256 | seqLen | None |

**LoRA delta (#2110, F32-activation hybrid; F16 factors read directly, F32 accumulate, BF16 `tmp` by default since 2026-12-03, F32 opt-out via `DOTLLM_LORA_TMP=f32`):**

| Kernel | File | Function Name | Block Size | Grid Size | Shared Mem |
|---|---|---|---|---|---|
| LoRA B-reduce `tmp = x.B^T` | `lora_delta_f16.cu` | `lora_delta_b_reduce_f16` | 128 | rank × ceil(rows/4) | 4 warps × 4 rows of partials |
| LoRA A-apply `y += scale * tmp.A^T` | `lora_delta_f16.cu` | `lora_delta_a_apply_f16` | 128 | ceil(out/128) × ceil(rows/4) | None |

**LoRA delta over F16 activations (#2143, the CUDA MLA attention; x and y are F16 and are read / updated in place, so there is no F32 copy of either; F16 or BF16 factor bits, F32 accumulate, BF16 `tmp` by default with `DOTLLM_LORA_TMP=f32` as the opt-out; built with `-fmad=false` and a fixed reduction order, so the result is bit-identical to the scalar model in `LoraDeltaF16ActReferenceTests`):**

| Kernel | File | Function Name | Block Size | Grid Size | Shared Mem |
|---|---|---|---|---|---|
| LoRA B-reduce `tmp = x.B^T`, F16 x | `lora_delta_f16act.cu` | `lora_delta_b_reduce_f16act` | 128 | rank × ceil(rows/4) | 4 warps × 4 rows of partials |
| LoRA A-apply `y = rn_f16(y + scale * tmp.A^T)`, F16 y in place | `lora_delta_f16act.cu` | `lora_delta_a_apply_f16act` | 128 | ceil(out/128) × ceil(rows/4) | None |

**Dequantization (quantized weights → FP16 scratch):**

| Kernel | File | Function Name |
|---|---|---|
| Dequant Q8_0 | `dequant.cu` | `dequant_q8_0_f16` |
| Dequant Q4_0 | `dequant.cu` | `dequant_q4_0_f16` |
| Dequant Q5_0 | `dequant.cu` | `dequant_q5_0_f16` |
| Dequant Q4_K | `dequant.cu` | `dequant_q4_k_f16` |
| Dequant Q5_K | `dequant.cu` | `dequant_q5_k_f16` |
| Dequant Q6_K | `dequant.cu` | `dequant_q6_k_f16` |
| Dequant IQ4_NL / IQ4_XS | `dequant_iquants.cu` | `dequant_iq4_{nl,xs}_{f16,f32}` |
| Dequant IQ2_XXS / IQ2_XS / IQ2_S | `iq2.cu` | `dequant_iq2_{xxs,xs,s}_{f16,f32}` (IQ2_S also stores `MOSTLY_IQ2_M` file-type tensors) |

**Quantized GEMV (decode path — operate directly on quantized weights):**

| Kernel | File | Function Name | Notes |
|---|---|---|---|
| Q8_0 GEMV (legacy) | `quantized_gemv.cu` | `quantized_gemv_q8_0` | FP fmuladd, one 256-thread block per row, lanes 34 B apart (~85 GB/s on the RTX 3060); now only the k<1024 / no-scratch fallback and `DOTLLM_DISABLE_MMQ_Q8_0=1` |
| Q8_0 MMVQ-large `_preq` | `quantized_gemv_mmq.cu` | `quantized_gemv_q8_0_mmvq_large_preq` | dp4a on the shared Q8_1 pre-quant scratch, 1 row/block x 128 threads, 4 lanes per block (8 adjacent blocks = 272 B per warp step) like llama.cpp `mul_mat_vec_q<Q8_0>`; weights read in place (a 34 B block is only 2-byte aligned, so each 32-bit weight word is two 16-bit loads); F32 register accumulate, FP16 store only (#1297). Llama-3.2-1B Q8_0 on the 3060: 318-338 GB/s on gate+up / LM head, tg128 62 -> 195 tok/s |
| Q4_K / Q6_K MMVQ rows4 `_preq` | `quantized_gemv_mmq.cu` | `quantized_gemv_{q4_k,q6_k}_mmvq_rows4_preq` | dp4a on the shared Q8_1 pre-quant scratch, **one warp per row, 4 rows per 128-thread block**, 16 lanes per superblock (the MMVQ-large kernels fed a 128-thread block one row, leaving 24 of 128 threads busy at k=1536); quantized blocks read in place (Q6_K's 210 B blocks via aligned loads + funnel shift), F32 register accumulate, FP16 store only; no shared memory / barriers (#1298). Selected for k >= 1024 && k % 256 == 0; `DOTLLM_KQUANT_GEMV=large` restores the old kernels, `=rows4` forces. RTX 3060 (T5500), graph-replayed `CudaKQuantRows4Tests.Bench_KQuant_Decode_Shapes` (`DOTLLM_KQUANT_BENCH=1`), weight GB/s large -> rows4: Q4_K 17920x1536 gate+up 125 -> 268, 1536x1536 111 -> 184, 2048x1536 114 -> 211, 1536x8960 down 168 -> 213; Q6_K 1536x8960 down 239 -> 259, 32000x1536 LM head 211 -> 332, 1536x1536 182 -> 231. Bielik-1.5B Q4_K_M `dotllm bench -p 32 -n 128`, 3 interleaved rounds: 120.7 -> 177.4 tok/s median (+47%). Not yet fused: bias add / quantize-x launches. |
| Q2_K / Q5_K / IQ4_XS / IQ4_NL MMVQ rows4 `_preq` (#1316) | `quantized_gemv_mmq.cu` | `quantized_gemv_{q2_k,q5_k,iq4_xs,iq4_nl}_mmvq_rows4_preq` | Same warp-per-row structure as the Q4_K/Q6_K rows4 kernels, one `NCOLS` template body per type; llama.cpp `mmvq` block decode (Q5_K: 5th bit from `qh` word per lane; Q2_K: one 16-element sub-block per lane, half-chunk `sx2` for the min term; IQ4_XS/IQ4_NL: 16-entry codebook held in 4 registers and applied with `prmt` byte permutes instead of a divergent constant-memory gather; IQ4_NL's 18 B blocks read as 16-bit words, 8 blocks = one 256-element step). Same shape rule and `DOTLLM_KQUANT_GEMV` switch as above; replaces the one-row-per-block `mmvq_large_preq` kernels for these types at k >= 1024. Parity on the RTX 3060 (Framework): 24 decode shapes at peak-rel 3.5e-5..4.6e-4 vs the dequant oracle (FP16 output rounding). Perf: UNMEASURED on a quiet box (Framework is not a benchmark host); `CudaKQuantRows4Tests.Bench_KQuant_Decode_Shapes` is the replay. |
| K-quant / IQ4 rows4 multi-column `_c2`..`_c8` (#1316/#1375) | `quantized_gemv_mmq.cu` | `quantized_gemv_{q2_k,q4_k,q5_k,q6_k,iq4_xs,iq4_nl}_mmvq_rows4_preq_c{2..8}` | The same bodies instantiated for 2..8 activation columns: each lane's decoded weight words feed one dp4a chain per column, so a 2..8-row verify / draft / short-prefill projection reads the quantized matrix once for all rows and never widens it. Activations come from `quantize_x_to_q8_1_batched` (section layout `xq[m,k] | dx[m,k/32] | sx2[m,k/16]`, fixed 8-row `CudaForwardState.KQuantMultiScratch`, lazily allocated); output `[S, n]` FP16. Dispatched from `CudaTransformerModel.Project` for `2 <= seqLen <= DOTLLM_CUDA_KQUANT_SMALL_S_MAX` (default 8; `0` restores the F16-dequant + HGEMM path, PRECISION.md GX1) when `inputDim % 256 == 0`; `seqLen > 8` keeps dequant + HGEMM. Column c is bit-identical to the single-column kernel on that column (tested). Perf: UNMEASURED; `CudaKQuantRows4MultiTests.Bench_SmallS_RowsMulti_vs_DequantHgemm` (`DOTLLM_KQUANT_BENCH=1`) is the replay. |
| Q4_K GEMV | `quantized_gemv.cu` | `quantized_gemv_q4_k` | FP fmuladd, legacy |
| Q5_K GEMV | `quantized_gemv.cu` | `quantized_gemv_q5_k` | FP fmuladd, legacy |
| Q6_K GEMV | `quantized_gemv.cu` | `quantized_gemv_q6_k` | FP fmuladd, legacy |
| Q4_K MMQ | `quantized_gemv_mmq.cu` | `quantized_gemv_q4_k_mmq` | dp4a, 4 rows/block; default for k<1024 |
| Q5_K MMQ | `quantized_gemv_mmq.cu` | `quantized_gemv_q5_k_mmq` | dp4a, 4 rows/block |
| Q6_K MMQ | `quantized_gemv_mmq.cu` | `quantized_gemv_q6_k_mmq` | dp4a, 4 rows/block; lifts LmHead in Q4_K_M GGUFs |
| Q{2,4,5,6}_K / IQ4_{NL,XS} MMVQ-large | `quantized_gemv_mmq.cu` | `quantized_gemv_*_mmvq_large` | dp4a, 1 row/block × 128 threads; the k≥1024 default only under `DOTLLM_KQUANT_GEMV=large` now that every type has a rows4 kernel (paired with `_preq` variants) |
| Q{4,5,6}_K MMQ/MMVQ `_preq` | `quantized_gemv_mmq.cu` | `*_preq` suffix | Read pre-quantized x from scratch; skips Stage 1 input quant |
| Q4_K batched-MMQ (prefill, DISABLED by default) | `quantized_gemv_mmq.cu` | `quantized_gemv_q4_k_mmq_batched` | dp4a, MMQ_ROWS_PER_BLOCK(4) × MMQ_BATCH_M_TILE(2) warps/block; numerically correct (issue #349) but measured 2x-51x slower than dequant→cuBLAS at every tested prefill length — narrow M-tile means weight reads aren't amortized across the batch. Disabled via `MmqBatchedMinSeqLen=int.MaxValue`; see #367 for the redesign needed before re-enabling |
| Pre-Q8_1 input quant | `quantize_x.cu` | `quantize_x_to_q8_1` | Quantizes activation x[k] once per fused-GEMV-input — feeds the `_preq` variants. Auto-engages for k≥1024 |
| Pre-Q8_1 input quant (batched) | `quantize_x.cu` | `quantize_x_to_q8_1_batched` | Companion kernel for the above — quantizes all seqLen activation rows in one 2D-grid launch; feeds the rows4 `_c2`..`_c8` small-S GEMVs (#1316/#1375) |
| IQ4_NL / IQ4_XS GEMV | `quantized_gemv.cu` | `quantized_gemv_iq4_{nl,xs}` | FP fmuladd, legacy |
| IQ2_XXS / IQ2_XS / IQ2_S GEMV | `iq2.cu` | `quantized_gemv_iq2_{xxs,xs,s}` | 2-bit codebook-lookup decode; one block per output row; warp-reduction accumulator. IQ2_S handles `MOSTLY_IQ2_M` GGUFs (Qwen3.6-A3B-IQ2_M ~11.5 GB). MMQ-preq / MMVQ-large / MoE-grouped variants deferred — prefill falls back to dequant→cuBLAS via `dequant_iq2_*_f32`. |

**Embedding lookup (per-row dequant, no full-table FP16):**

| Kernel | File | Function Name | Notes |
|---|---|---|---|
| F32 / F16 / Q8_0 | `embedding.cu` | `embedding_lookup_*` | Existing fast paths |
| Q4_K / Q5_K / Q6_K | `embedding.cu` | `embedding_lookup_q{4,5,6}_k_f16` | Per-row dequant, llama.cpp `get_rows_q*_K` pattern. Saves ~1.16 GiB on Qwen3-8B vocab×hidden |

**Conversion:**

| Kernel | File | Function Name |
|---|---|---|
| FP16→FP32 | `convert.cu` | `convert_f16_to_f32` |
| FP32→FP16 | `convert.cu` | `convert_f32_to_f16` |

FP32 diagnostic variants also exist (`*_f32.cu` files) for debugging precision issues.

GEMM/GEMV for prefill use cuBLAS (`cublasHgemm` / `cublasGemmEx`) directly for every quant type today.
A dp4a-batched-MMQ PTX kernel exists for Q4_K (`quantized_gemv_q4_k_mmq_batched`, issue #349) but is
disabled by default (`CudaKernels.MmqBatchedMinSeqLen=int.MaxValue`) — it is numerically correct but was
measured 2x-51x slower than cuBLAS at every tested prefill length due to a too-narrow per-block M-tile
(see issue #367 for the root-cause analysis and the wider-tile redesign needed before it can be enabled).

---

## cuBLAS Row-Major Convention

cuBLAS uses column-major layout (Fortran convention). Since dotLLM tensors are row-major, we use the standard transposition trick:

To compute `C = A × B` (all row-major), we call `cublasHgemm` with swapped operands:
- Pass `B` as first matrix, `A` as second matrix
- Set `transa = CUBLAS_OP_N`, `transb = CUBLAS_OP_N`
- cuBLAS computes `C_colmajor = B_colmajor × A_colmajor`
- Because `X_colmajor` is equivalent to `X^T_rowmajor`, this yields the correct row-major result

This is well-proven — llama.cpp, vLLM, and every CUDA inference engine uses the same trick.

---

## Prerequisites

### Runtime Requirements

- **NVIDIA GPU**: Compute capability 6.1+ (Pascal and newer). Recommended: 7.0+ (Volta) for Tensor Core acceleration.
- **NVIDIA GPU driver**: 525.60+ (for CUDA 12.x compatibility).
- **CUDA Runtime**: not required — the Driver API (`libcuda.so`) is sufficient and ships with the driver.
- **cuBLAS**: required for GEMM. Installed with CUDA Toolkit or available as a standalone redistributable.

### Build Requirements (kernel compilation only)

- **CUDA Toolkit 12.x+** (baseline 12.8; newer works, see "Building on newer CUDA SDKs"): provides `nvcc`. Only needed to recompile `.cu` → `.ptx` files. Pre-compiled PTX files can be distributed without requiring the toolkit on end-user machines.
- **No CMake, no C/C++ compiler, no build system** beyond `nvcc`.

---

## Future Work

- **CUDA MoE FFN — DONE for standard SwiGLU MoE, stale note corrected 2026-07-31.** `CudaMoeFfn.cs` implements the full forward (device-side softmax+top-k routing, Phase A direct-quantized-GEMV, Phase B grouped-GEMV batching K_active experts' gate/up into 2 launches, shared-expert path) and is wired into `CudaTransformerModel`'s per-layer loop alongside `CudaMlaAttention` — the DeepSeek-V2/V3 MLA+MoE pair this bullet used to call a blocker is already assembled and tested at 4 tiers (synthetic parity, quantized parity, real-GGUF layer parity, real-checkpoint smoke test — see `docs/perf/DEEPSEEK_QUANTIZED_GPU_PATH.md`). Quant coverage: Q2_K/Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL/IQ4_XS have direct GPU GEMV kernels; other types fall back to dequant+cuBLAS (correct, slower). Known limit: ~8 MoE layers fit in 12GB VRAM (a real model has 26-27) — a memory-capacity/expert-offloading problem, not a missing-kernel one.
  **BitNet-ternary (I2_S) MoE experts — DONE (issue #246, 2026-07-31).** `CudaMoeFfn.ForwardBitNetI2S` ports `MoeSwiGluMlp.BitNet.cs`'s CPU forward shape (relu² gate, per-expert FFN Sub-LN before down_proj, ternary I2_S experts) to GPU. Confirmed lower-risk than a from-scratch port: composes the already-optimized `LaunchI2_SGemvF32In` GEMV kernel (one launch per assigned row — no batched I2_S GEMM yet, fine since decode is batch=1 per expert regardless) with the existing MoE routing/bucketing dispatch, plus one new `relu2glu_f32` kernel and reuse of the existing `rmsnorm_f32` kernel (unmodified) for the per-expert Sub-LN. The per-expert-scale mismatch this was expected to need a `pq2_0_repack.cu`-style device kernel for turned out not to: a load-time two-copy upload (payload + that expert's own trailing F32 scale into one pre-sized buffer) suffices, since it's attaching a scalar to an already-contiguous slice, not reordering interleaved bytes. CPU-reference parity verified at 1e-3 tolerance across decode/prefill/router-bias/skip-expert cases; full CUDA suite 398-400 passed, 0 failed. **Remaining**: no real BitNet-MoE checkpoint exists locally to validate end-to-end (identity-MoTE, see issue #117, is this project's own experimental architecture, not a public checkpoint family) — synthetic parity is the ceiling until one surfaces. No batched/grouped I2_S GEMM for prefill — a real perf concern only if BitNet-MoE prefill becomes a hot path.
- **MLA Phase B + C** (CUDA decode efficiency): latent KV cache + W_UK absorption (`MlaAttention.ExecuteLatent`/`ExecuteLatentHybrid` CPU equivalents). Phase A naive expanded forward is already in tree (`CudaMlaAttention.Forward`).
- **MLA FP16/quantized weight paths**: current Phase A is F32 throughout. FP16 follow-up; quantized extends `Project` patterns from the GQA path.
- **Flash Attention**: replace naive attention kernel with tiled flash attention (shared memory, online softmax). Full Tensor Core access via `wmma` intrinsics in PTX. **Elevated `ncu --set full` data (2026-07-27, RTX 3060, `attention_f32` decode launches, Bonsai-27B, grid=(24,1,1)/block=(256,1,1))**: Compute (SM) Throughput ~4.2-4.3%, Memory Throughput ~8.6-8.7%, Achieved Occupancy 16.5-16.8% vs. 100% Theoretical (ncu's own analysis flags ~83% Est. Speedup from occupancy alone), Waves Per SM only 0.14 (grid=24=`numHeads` badly underfills the 3060's 28 SMs), Warp Cycles Per Issued Instruction ~42.3-42.8 — i.e. the kernel is genuinely **latency-bound**, not compute- or memory-bandwidth-bound; both throughput metrics sit near-idle simultaneously. This is the same root cause #180/#182's "grid too small" fixes addressed elsewhere in the decode path (see the `prismml-bonsai-model` project memory), now confirmed quantitatively for attention specifically rather than inferred from category-level `DOTLLM_HYBRID_PROFILE` percentages. **This also explains, not just motivates, issue #183's inconclusive real-world result**: #183 shipped an opt-in split-KV ("Flash-Decoding") kernel that splits the KV-tile loop across more cooperating blocks specifically to raise occupancy — the real A/B (depth 256-1024) came back within noise (+0.5% to +2% best-of, not a clean win). Given this ncu data, that outcome makes sense: splitting into more blocks helps an occupancy-bound kernel, but a kernel this deep into the latency-bound regime (42 cycles stalled per issued instruction, both compute AND memory sitting under 9%) needs fewer, larger, better-pipelined memory transactions — i.e. an actual flash-attention rewrite (tiled shared-memory staging, online softmax, deeper software pipelining to hide the per-access latency) — not just more parallel blocks replaying the same latency-bound access pattern. Treat #183's split-KV kernel as a proven-safe but low-value stepping stone, not a substitute for this item.

  **2026-07-30 re-profile, post-#197/#198 (PR #201), at realistic depth — corrects the picture above.**
  The 2026-07-27 numbers were measured at shallow depth (`-p 8 -n 12`, no `--depth`, so `seq_kv` was
  effectively ~8-20) with no launch-skip verification of which kernel/phase was actually captured —
  worth flagging since a first re-profile attempt this session initially mis-captured **prefill**
  `attention_f32` launches (`seq_q=8`, grid=192) while believing it had captured decode (a live
  instance of exactly the "verify a flag/kernel is actually wired into the code path you're testing"
  lesson from the BitNet session's GQA-split false-correlation — see `[[bitnet-support]]`). Corrected
  methodology: `--kernel-name` filtering (not `--launch-skip` guessing) plus `--depth 512` (clears
  `AttentionGqaSplitMinSeqKv=256`, the opt-in gate `DOTLLM_ATTN_GQA_SPLIT=1` needs to even dispatch
  `attention_f32_gqa_split_kv` instead of falling through to the plain kernel) confirmed by grid-shape
  before trusting any number.

  | Metric | Baseline `attention_f32` (grid=24) | `attention_f32_gqa_split_kv` (grid=4×8, `DOTLLM_ATTN_GQA_SPLIT=1`) |
  |---|---:|---:|
  | Duration | 191.97 us | 180.48 us (**-6.0%**) |
  | Compute (SM) Throughput | 9.74% | 20.61% (**+112%**) |
  | Memory Throughput | 48.93% | 25.15% (**-48.6%**, i.e. real reduction in redundant KV traffic) |
  | Achieved Occupancy | 16.65% | 19.00% |
  | Theoretical Occupancy | 100% | 83.33% (grouped-warp kernel needs more registers/shared mem per block) |
  | Waves Per SM | 0.14 | 0.23 |
  | Warp Cycles Per Issued Instruction | 24.60 | 15.24 (**-38%**) |
  | Dominant stall reason | 75.7% L1TEX/global-memory scoreboard wait | 44.2% CTA-barrier wait (6.7 of 15.24 cycles) |

  Reading: #197/#198 (the GQA-group + tuned split-KV kernel) is real and working as designed — it
  substantially cuts redundant KV reads (compute throughput +112%, memory traffic -49%, per-instruction
  stall -38%) — but the wall-clock win per launch is modest (~6%) because occupancy barely moves
  (16.65%→19.00%) and the theoretical ceiling actually drops (100%→83.33%) from the grouped kernel's
  higher per-block resource cost. Critically, **the dominant stall reason changed category**: the
  plain kernel is bottlenecked on raw memory-load latency (waiting for K/V reads to land), the
  GQA-split kernel is now bottlenecked on **CTA-barrier synchronization** (warps waiting for siblings
  in the same block, "commonly caused by diverging code paths before a barrier" per `ncu`'s own
  analysis) — a different, more specific, more actionable diagnosis than the original "generically
  latency-bound" read. This means #199's own stated precondition ("implement after #198 lands and
  the kernel is out of the latency-bound regime") is only **partially** satisfied: #198 helped, but
  the kernel is still deep in an underutilized regime, just via a different mechanism. Worth
  considering a smaller, lower-risk fix first — reducing warp divergence/barrier count in
  `attention_f32_gqa_split_kv`'s grouped-warp code specifically — before committing to #199's full
  FP16 tensor-core rewrite (HIGH risk, precision-sensitive, per that issue's own scoping). Not yet
  investigated at the SASS/source level; the barrier-stall *hypothesis* itself should get the same
  "verify before trusting" treatment #218 gave a superficially similar `ncu` hypothesis (which turned
  out wrong) before either path is chosen. Raw `.ncu-rep` reports and this session's methodology notes
  are in `.perf-runs/ncu-2026-07-30-post197198/` (not committed — binary, ~250 MB combined).

  **Follow-up (issues #197+#198, same session): GQA-group register-blocking + tuned split-KV,
  composed into one kernel.** `attention_f32_gqa_split_kv` grids `(numKvHeads, kv_split)` instead
  of `(numHeads, ATTN_KV_SPLIT=4)` -- each block owns one KV head and register-blocks the QK/PV
  loops across the `group=numHeads/numKvHeads` query heads sharing it (Bonsai-27B: group=6), so
  each K/V element is read from global memory once per tile and reused `group` times, instead of
  `group` independent blocks each re-reading the same rows. `kv_split` is now a runtime parameter
  (an occupancy-target heuristic, `CudaKernels.ComputeAttentionKvSplit`, form ported from Vulkan's
  `ComputeSplits`/#347 but re-derived for CUDA's cooperative-launch co-residency ceiling), not
  #183's hardcoded 4. Correctness: bit-exact (0 ULP) per query head vs `attention_f32` at
  `kv_split==1` across 5 shapes including the real Bonsai-27B shape, validated directly (not
  assumed) -- see `CudaAttentionF32GqaSplitTests.cs`. Real occupancy query on this RTX 3060 for
  Bonsai-27B's shape: `MaxSafeAttentionGqaSplit(numKvHeads=4, headDim=256, group=6) = 35` (up to
  140 co-resident blocks vs today's grid=24). **Real A/B (dotnet bench, same host, 2 rounds/depth,
  MEDIAN not best-of): depth 256 -2.1%, depth 512 +0.9%, depth 768 +2.1% (consistent both rounds),
  depth 1024 +0.8%, depth 2048 +0.9%** -- directionally flat-to-positive at every depth except the
  shallowest (256, where per-split KV rows are too few to amortize the grid.sync+combine overhead,
  same shape as #183's own depth-256 result), but no depth clears this project's documented 2-8%
  run-to-run noise floor as a decisive win. An honest inconclusive result, matching #183's own
  precedent exactly -- shipped opt-in (`DOTLLM_ATTN_GQA_SPLIT=1`, default OFF), not because it's
  unsafe (correctness-validated, zero-risk to any default path) but because the real-world gain
  is not yet demonstrated beyond noise. `ncu` re-profiling to confirm the occupancy/waves-per-SM
  metrics actually moved could not be completed this session (`ERR_NVGPUCTRPERM` -- this host
  requires elevated/UAC PowerShell for `ncu`, unavailable to this non-interactive session); the
  register-level evidence available instead (`ptxas -v`: 40 registers, 0 spill loads/stores, same
  register count as the baseline `attention_f32` kernel) is consistent with the kernel being a
  clean regrid rather than something register-pressure-bound, but does not substitute for a real
  `ncu` capture. A future session with UAC access should re-run `ncu --set full` on this kernel
  before considering the occupancy claim independently confirmed.
  **Follow-up investigation (issues #199/#200/#219/#220/#222/#226/#227, 2026-07-27→28): tensor
  cores parked, a real kv_split bug found + fixed, and #183's precision disqualified it from
  default-on despite being the strongest performer found.**
  - **#199 (tensor-core decode kernel): not attempted, correctly blocked at the design stage.** A
    literal port of Vulkan's coopmat decode kernel would have regressed #197/#198's KV-head-grid
    design (Vulkan grids per query-head with padding; #197/#198 deliberately grids per KV-head to
    amortize reads across Bonsai's group=6 sibling heads — porting Vulkan's scheme would throw that
    away). Bonsai's `headDim=256` also doesn't fit the existing prefill mma kernel's `headDim=64`
    hardcoding, so this would be from-scratch design work, not a port. Correctly deferred pending
    confirmation that the kernel is still latency-bound after #197/#198 (see #219 below — it
    isn't, in the way assumed).
  - **#200 (native paged-KV decode kernel): not attempted, no producer exists.** CUDA has no paged
    KV-cache implementation at all — `PagedKvCache` is CPU-only; every CUDA path (`run`/`chat`/
    `serve`) that requests paging silently falls back to the native non-paged cache. Nothing for
    a "read paged blocks directly" kernel to attach to. Real prerequisite: a CUDA paged KV-cache
    implementation, worth building once continuous batching (already tracked) makes multi-sequence
    paged decode the common case.
    **Update (issue #252, landed):** the prerequisite named above now exists —
    `CudaKvBlockPool`/`CudaKvBlockTable`/`CudaPagedKvCache` (see `docs/KV_CACHE.md`'s "CUDA Paged
    KV-Cache" section), wired into `CudaTransformerModel` and `--paged` on `run`/`chat`/`serve`.
    #200 itself (the direct block-table-read kernel eliminating the gather-into-scratch step) is
    still not attempted — the block pool this note called "the real prerequisite" is done, but the
    other prerequisite named in `docs/perf/CUDA_PAGED_ATTENTION_DESIGN.md` (a CUDA multi-sequence
    batched-decode call shape, i.e. `CudaTransformerModel.ForwardBatch`) is not, so #200 stays
    blocked on that one alone now.
    **Update (issue #251, landed):** that remaining prerequisite now exists too —
    `CudaTransformerModel.ForwardBatch` is a per-sequence-loop dispatch (not a fused multi-sequence
    kernel launch; see `docs/SCHEDULING.md`'s `ForwardBatch` status table for the full design
    reasoning), reusing the same eager per-layer body that already handles `CudaPagedKvCache`. #200
    is now unblocked at the call-shape level: a future direct block-table-read kernel targets the
    single-sequence-per-launch grid (`docs/perf/CUDA_PAGED_ATTENTION_DESIGN.md` §6's proposed
    signature already assumed this), not the fused batch-dimensioned variant.
  - **#219: found and fixed a real kv_split grid-sizing bug in #197/#198's own heuristic.**
    `ComputeAttentionKvSplit`'s `AttnSplitMinKvPerSplit` term (default 128) was the binding clamp
    at Bonsai's actual decode depth (seqKv~258-270), forcing `kv_split=3` (grid=12 — *half* the
    unsplit baseline's grid=24) instead of the intended `byOccupancy=8`. Fixed via #220 (merged):
    lowered to 32. `ncu`-confirmed: grid 12→32, duration 174-176us→144-146us (~17% faster),
    occupancy 16.5%→18.8%. Still ~37% slower than the unsplit baseline at this depth even fixed —
    stays opt-in/default-OFF. The "32" target is depth-specific, not universal (item 4 of #219: at
    depth 768, target=96 helps further, but even matched-grid the GQA-split design still trails
    #183's simpler kernel by ~20% — its register-blocking approach carries overhead grid size alone
    doesn't close).
  - **#219 also re-tested #183 (`DOTLLM_ATTN_SPLIT_KV`) at the depth range its original A/B never
    reached** (the depth>=768 hang above is gone on current `dev`). Result: the cleanest win in
    this whole investigation family — 194us vs 274-276us (~29% faster), occupancy 16.6%→57%
    (3.4x), Waves/SM 0.14→0.69. Structurally simpler (fixed `SPLIT=4`, no GQA register-blocking)
    than #197/#198/#220's design, and beats it even after that design is grid-size-tuned.
  - **#222: that win is precision-unsafe — #183 changes generated output for any context beyond
    256 tokens, not a rare edge case.** Real end-to-end generation-parity test (Bonsai-27B,
    deterministic sampling) found the first divergence at generated-step 225 (decode depth 257 —
    the earliest point the kernel can engage): a genuine argmax flip (baseline margin 0.076 vs
    split-KV margin 0.011) that fully compounds via the sampled-token feedback loop — 774/775
    subsequent tokens differ. Perplexity confirms independently: flat pre-gate (-0.02%, as expected
    since the kernel can't engage there), +0.30% post-gate. **Recommendation: #183 stays opt-in/
    default-OFF** — the fastest kernel found here is not a safe default despite the win being real.
    *(Audit #527: the +0.30% here and the −0.173% below are measured on real Bonsai-27B weights —
    PQ2_0 is the form that model ships in, not a quant-ladder degradation — so both are valid
    quality claims. Neither reports a **paired standard error** over its ~780 scored steps, and
    neither transfers to another model: see the annotation in `docs/GPU.md` on why a delta measured
    on one weight set cannot be divided by one measured on another.)*
  - **#226/#227: tried fp64 accumulation in the cross-split combine step to reduce the
    reassociation error — no improvement, clean negative result.** Root cause is *not* the softmax
    exponential (at the time that was the Schraudolph `fast_exp_neg`, used identically by both the
    baseline and split-KV kernels; #501 replaced it with precise `expf` in all of them at once, so
    the "identical in both" premise is unchanged) and *not* the
    final 4-way merge arithmetic: the double-precision combine variant (`attention_f32_split_kv_hp`,
    opt-in `DOTLLM_ATTN_SPLIT_KV_HP=1`, PR #227 open/not merged) diverges at the *identical* step
    225 with an essentially identical margin and perplexity delta. The reassociation error is
    already baked into each split's own independent partial accumulation (computed in float, over a
    different KV sub-range/order than the baseline's single pass) *before* the combine runs — fixing
    that would need higher precision in the per-split accumulation itself, a materially bigger
    change than scoped, and an open question rather than a next task.
  - **Net for this line of work**: three kernel variants now exist for decode attention
    (`attention_f32` baseline, `attention_f32_split_kv` #183, `attention_f32_gqa_split_kv` #197/
    #198/#220), all correctness-validated and zero-default-risk, but only the baseline is safe as
    default — #183 is faster but changes output; the GQA-split design is neither faster nor safer.
    A tensor-core rewrite (#199) remains the only lever not yet tried that could plausibly beat
    #183's raw speed *and* stay numerically closer to baseline (different algorithm shape, not a
    reassociated split of the same one) — worth reconsidering once continuous batching or another
    driver makes the investment timing right.

  **#230: checked whether the GQA-split kernel's CTA-barrier stall (44.2% of 15.24 cycles, per the
  2026-07-30 re-profile above) has a cheaper fix than #199's rewrite — SASS-verified per-barrier
  diagnosis, one genuine barrier removed, honest negative result on wall-clock impact.**
  Per this project's #218 precedent (an `ncu` barrier-stall hypothesis that direct SASS inspection
  proved wrong), the stall label was not trusted at face value. Compiled with
  `nvcc -lineinfo` + `ptxas -lineinfo -arch=sm_86` + `nvdisasm -g` (no elevation needed) to get an
  exact PC→source-line map for every `BAR.SYNC` in `attention_f32_gqa_split_kv`: 16 static sites
  across 13 source-level `__syncthreads()` call sites, of which 6 belong to the per-head max/sum
  reduction loop (attention_f32.cu lines 827-878) that the kernel's own header already flags as
  "the one place this design does not parallelize across the group" — run sequentially `group`=6
  times per KV tile for Bonsai-27B, i.e. this one loop accounts for the large majority of the
  kernel's *dynamic* barrier count. Dependency analysis of what each of those 6 barriers actually
  protects found one (the loop-tail sync, guarding `warp_scratch` reuse across the next head's
  max-phase write) to be fully redundant: the WAR hazard it exists for is already closed
  transitively by the loop's own real cross-warp barriers (the ones a few lines into the next
  iteration, which every thread must reach — and reaching them requires every thread to have
  already finished the current iteration, scratch-buffer read included). Removed it with a
  same-file comment documenting the argument. SASS confirms a clean, minimal, single-barrier
  removal (`BAR.SYNC` count 16→15; PTX diff is exactly one deleted `bar.sync` instruction) at
  **zero register/shared-memory cost** (`ptxas`: `REG:40` unchanged, so the 83.33% theoretical
  occupancy ceiling is untouched) — the lowest-risk category of change this investigation could
  make. The other 4 of the 6 per-head barriers are real cross-warp producer/consumer dependencies
  (broadcasting a warp-0-computed cross-warp max/sum to the rest of the block) inherent to the
  shuffle-tree reduction algorithm shared verbatim with `attention_f32`/`attention_f32_split_kv`,
  and removing them would mean changing that reduction's structure — which would break the
  kv_split==1 bit-exactness contract this kernel is tested against, a materially bigger and riskier
  change than scoped here.
  **Correctness**: all 21 `CudaAttentionF32GqaSplitTests` pass post-fix, including bit-exact
  (0 ULP) at every tested group size (1, 4, 6, 8, including the MAX_GQA_GROUP boundary) and the
  300-consecutive-decode-step drift characterization; both `CudaAttentionSplitKvGenerationParityTests`
  (real Bonsai-27B generation + perplexity, exercising the same compiled PTX module) pass unchanged.
  Ran the GQA-split unit-test suite 3x (once concurrently with itself) with no flakiness, the kind
  of check a subtle removed-barrier race would likely surface.
  **Wall-clock**: real `dotnet bench` A/B on this RTX 3060, interleaved pre-fix/post-fix rounds (not
  blocked sequentially, after an initial blocked run showed a same-direction decline in BOTH
  configurations — a session-level thermal/clock effect, not a kernel difference; interleaving and
  shortening `-n` from 48→24 per rep controls for it), `DOTLLM_ATTN_GQA_SPLIT=1`, real Bonsai-27B:
  at **depth 512** (matching the re-profile's own depth), 3 interleaved rounds, median decode tok/s
  pre-fix {17.48, 17.30, 17.36} vs post-fix {17.47, 17.37, 17.30} — mean 17.38 vs 17.38, a dead
  tie. At **depth 1024**, 2 interleaved rounds, pre-fix {16.80, 16.37} vs post-fix {15.73, 16.05} —
  post-fix trends ~2-4% lower by median (though best-of-rep is within ~1%), still inside this
  project's documented 2-8% run-to-run noise floor and with isolated outlier reps (a single rep
  dropping to ~14-15 tok/s with no GPU contention visible in `nvidia-smi`) present at both configs.
  **Reading**: the fix is real (verified at the SASS/instruction level, not just asserted) and free
  (no register/occupancy cost, no precision cost), but its wall-clock effect is not distinguishable
  from noise at either depth tested. This is consistent, not surprising, given `attention_f32*`'s
  own scoping note elsewhere in this file that attention is only ~3-10% of total decode-step time
  even at depth 256-1024 — removing 1 of 6 barriers in one loop of one kernel that is itself a
  small slice of the token budget was never likely to clear this host's noise floor, and the other
  5 barriers are not cheaply removable without a materially bigger, riskier change. **Recommendation
  for #199**: this specific "cheap fix" avenue is exhausted — kept as a real, zero-risk,
  correctness-preserving cleanup (worth keeping in the opt-in kernel regardless), but it does not
  answer #199's precondition question in the affirmative. #199's tensor-core rewrite (or accepting
  the GQA-split kernel's current form as a non-default, marginal-value opt-in alongside #183)
  remain the only levers left that could plausibly move the needle further on this kernel.

  **#199 v2 (branch `issue/199-tensor-core-decode-attention-v2`, not merged): the tensor-core
  rewrite, composed with #197/#198's grid — a real, reproducible WIN.** v1 (branch
  `issue/199-tensor-core-decode-attention`, not merged) built a decode-only tensor-core kernel
  with genuine HMMA/LDSM SASS but scoped to one warp/block, grid=numHeads=24 — deliberately not
  composed with #197/#198's grid per the original issue's own design comment, to keep the new
  FP16/tensor-core precision axis separable while bringing the kernel up. Real A/B found it
  **4-5x SLOWER** than `attention_f32` at every realistic depth (~4% theoretical occupancy,
  worse than the baseline's own ~16.5% achieved). v2 (clean-room, based on `dev`, not a port of
  v1's branch) composes the tensor-core math with the GQA-group + split-KV grid design, the
  follow-up v1's own writeup named and declined to attempt: grid = `(numKvHeads, kvSplit)`,
  identical shape to `attention_f32_gqa_split_kv`, with the `group` query heads sharing a KV
  head packed into the mma.sync instruction's M=16 dimension itself (free — same instruction
  count as v1's single-head version, up to `MAX_GQA_GROUP`=8x more useful throughput) and PV
  work split 8-way across warps within each block (real intra-block parallelism v1's single
  warp and the sibling kernel's sequential per-head reduction loop both lack). `ptxas -v`: 55
  registers/thread, 0 spill, 42696B static shared (group-independent, unlike a naive
  per-warp-per-head duplication). `cuobjdump --dump-sass`: 20 static HMMA + 37 static LDSM,
  matching the hand-computed expectation exactly. Correctness: 5e-3 abs-OR-rel vs both the CPU
  oracle and the F32 GPU baseline at seqKv in {1,256,512,1024,2048} using the real occupancy-
  tuned `kvSplit` (not just the trivial split=1 case), plus a new three-way agreement check vs
  `attention_f32_gqa_split_kv` itself and a 300-step non-compounding-drift check — all pass (see
  `tests/DotLLM.Tests.Unit/Cuda/CudaAttentionMmaDecodeGqaSplitTests.cs`,
  `.perf-runs/issue199-v2-mma-decode-gqa-split/README.md`). **Real interleaved wall-clock, 5
  independent runs, real Bonsai-27B shape**: at depth >= 512 this kernel is a clean **2-2.6x win
  over `attention_f32`** and a **2-2.5x win over `attention_f32_gqa_split_kv`**, reproduced
  every run with no overlap between win/loss ranges; depth 256 is noisier (4/5 runs win
  1.2-2.1x, 1/5 runs showed a 0.80x loss at that shallowest depth specifically while 512-2048
  stayed positive in the same run) — consistent with #219/#230's own prior finding that the
  shallowest depth is where fixed per-launch/grid.sync overhead is least amortized. Kept
  opt-in/default-OFF (`DOTLLM_ATTN_MMA_DECODE_GQA_SPLIT=1`) per the standing #180/#183
  precedent — this session validated synthetic-fixture parity and wall-clock, not real
  end-to-end generation parity (the #222-style test that caught #183's real-world precision
  problem despite it passing synthetic parity), so a default-on flip should wait on that.
  **Superseded: the kernel is default-ON as of 2026-07-30** once that generation-parity pass
  landed — see the 2026-07-30 entry below, and opt out with
  `DOTLLM_ATTN_MMA_DECODE_GQA_SPLIT=0`. Not
  wired into any model's forward pass this session (kernel-level validation was the scope,
  matching the precedent that `attention_f32_gqa_split_kv` itself also isn't wired into
  `CudaQwen3MoeHybridTransformerModel`). **This is the first positive wall-clock result in the
  #197/#198/#199 investigation family** — worth prioritizing model integration + a real
  generation-parity pass as the next step, ahead of any of the other still-opt-in kernels this
  investigation produced.

  **Model integration + real generation-parity (2026-07-30, same day, branch
  `issue/199-tensor-core-decode-attention-v2`): wired into `CudaQwen3HybridDenseTransformerModel`
  and validated at real generation scale — PASSES, with two real debugging-methodology lessons
  worth recording.** Wired as a new top-priority dispatch tier (above `attention_f32_gqa_split_kv`,
  below the #226 fp64-combine research toggle) — requires `numKvHeads < numHeads` in addition to
  `CudaAttentionMmaDecodeGqaSplit.CanUse`'s own shape checks (at group=1 there's no query-head
  group to pack into the mma tile's M dimension, degenerating to v1's exact failure mode), converts
  Q to FP16 into a new dedicated scratch buffer, and reads K/V straight from the FP16 KV cache
  (skips the F32 staging conversion this call doesn't need, though that conversion still runs
  unconditionally for the fallback tiers below it).

  A dedicated generation-parity test
  (`tests/DotLLM.Tests.Integration/Cuda/CudaAttentionMmaDecodeGqaSplitGenerationParityTests.cs`,
  same harness shape as #222's `CudaAttentionSplitKvGenerationParityTests`) found real bugs twice
  before landing a trustworthy result:
  1. **First wiring attempt dispatched the kernel via `_kernels.LaunchAttentionMmaDecodeGqaSplit`
     directly** (matching this file's existing style for the other opt-in tiers, which don't use
     `CudaAttentionMmaDecodeGqaSplit`'s wrapper class at all) — but the test's own correctness
     check (`DispatchCount` increasing, added specifically to prove the branch fires rather than
     silently falling through — this project's standing lesson from the BitNet-session GQA-split
     false-correlation, see `[[bitnet-support]]`) failed: `DispatchCount` only increments inside the
     wrapper class's own `Run()` method, which the direct-call wiring never touched. Root cause was
     in the *test's* assumption, not the dispatch logic itself (confirmed by a real CLI diagnostic:
     the gating math was correct and dispatching real kernel launches all along) — fixed by routing
     the model's dispatch through `CudaAttentionMmaDecodeGqaSplit.Run()` instead of calling
     `CudaKernels` directly, which both fixes the counter and removes a small amount of duplicated
     eligibility logic.
  2. **The pre-gate bit-exactness assertion then failed for real**: `Assert.Equal(0.0,
     maxPreGateStepDiff)` — a stricter check than #222's own test has (that one only prints the
     value, never asserts on it) — found a nonzero diff at the exact gate boundary. Isolated via a
     throwaway diagnostic test (two fresh model loads compared pairwise: false-vs-false,
     true-vs-true, and false-vs-true, at a token count safely below vs. exactly spanning the gate)
     that the underlying dispatch was bit-identical in all cases through step index `gate-2`,
     first differing at step index `gate-1`. Root cause: the test's `depth = t` step-index proxy
     (copied verbatim from #222's test, which carries the same approximation in a comment: "seqKv
     at the step scoring token t+1 is t+1; use t as a depth proxy") undercounts by exactly one —
     the KV write for position `t` lands before that step's attention read, so the real `seqKv` at
     step `t` is `t+1`, not `t`. Fixed to `depth = t + 1`; pre-gate diff is now exactly `0.0`.
     #222's own test likely carries the identical off-by-one at its own gate boundary, silently
     tolerated because it was never asserted on — not fixed here (out of scope), flagged for
     whoever next touches that file.

  **Result, corrected methodology, real Bonsai-27B, 1040-token corpus, fresh model loads per
  pass**: pre-gate (depth<256, 255 steps) bit-identical (`0.0` exactly) — confirms the gate is
  airtight, no accidental engagement below threshold. Post-gate (depth>=256, 784 steps) perplexity
  **improves** slightly (ratio 0.998270, -0.173%) rather than regressing. Overall -0.1305%. Greedy
  generation first diverges at generated-step 225 (decode depth 257) — the SAME step/depth #222's
  original split-KV investigation documented for `attention_f32_gqa_split_kv`'s own sibling kernel,
  and a small, borderline-margin flip (baseline margin 7.59e-2 vs variant 7.94e-2, both far from a
  confident decision) consistent with that already-characterized, already-accepted reassociation
  sensitivity rather than a new correctness problem this kernel introduces. Full CUDA unit suite
  (423 tests, 380 real + 43 env-gated skips) passes with zero regressions from the model-file
  changes. The precondition the opt-in gate existed for (#222-style real generation validation) is
  satisfied by this pass, and the kernel was **flipped default-ON on 2026-07-30** on the strength of
  it: `CudaAttentionMmaDecodeGqaSplit.Enabled` is `env != "0"`, so opting *out* now needs
  `DOTLLM_ATTN_MMA_DECODE_GQA_SPLIT=0`. (The sentence here previously read "still
  opt-in/default-OFF … pending a maintainer decision", which the flip made wrong.)
- **BitNet decode CUDA-graph capture, and the generic `attention_f16_dyn` slowdown behind it** (issues #212/#213/#218/#221, PRs #214/#217/#223/#224, 2026-07-28): BitNet was the only supported architecture excluded from the project's default-on decode CUDA-graph capture (the generic captured body omitted BitNet's FP32-residual/Sub-LN/ReLU² ops). #214 ported those ops in and removed the exclusion — bit-exact vs eager, +9-11% decode at shallow depth on both real BitNet models (2B-4T, `bitnet_b1_58-xl`). **Caveat (#338): treat the "bit-exact vs eager" claim as unverified until it is re-measured.** The equivalence suite that backed it (`CudaGraphCaptureEquivalenceTest`) could pass eager-vs-eager — nothing checked that capture actually engaged — and its logit bound had been widened from `1e-3f` to `5.0f`, i.e. ~20-25x the observed drift, leaving argmax equality as the effective gate. Both are fixed in the test (graph-engagement assertions from `GraphReplayCount`, and every step's logits compared rather than step 0's), but the numbers behind this paragraph were produced before that and need one CUDA-box run to reconcile. This surfaced a real depth-dependent regression, fixed for BitNet specifically via #217's depth ceiling (`BitNetGraphCaptureMaxDepth`, default 384).

  **#218 then found and fixed the underlying kernel-level cause, and generalized the mitigation to every architecture.** An elevated `ncu --set full` capture (`.perf-runs/ncu-2026-07-28/README.md`) first suggested a CTA-barrier-stall hypothesis (the `seq_kv`/`position_offset` device-pointer reads landing too close to a sync point) — **this was refuted** by direct SASS inspection (`ptxas -arch=sm_86` + `cuobjdump --dump-sass`, no elevation needed): `ptxas` already schedules both loads as the first two real instructions, with 50-90 independent instructions before first use. The actual cause: all 256 threads in `attention_f16_dyn` each independently re-read the same block-uniform pointer values — 8x the redundant memory-latency exposure `attention_f16` doesn't pay (it reads from the near-free constant/parameter bank instead). Fixed by templating the shared kernel body on a `DeviceIndirect` compile-time bool; the `_dyn` instantiation has only thread 0 dereference the pointers once, broadcasting via the dead tail of the existing `warp_scratch[32]` shared buffer — no new shared memory, no new barrier, and `attention_f16`'s SASS is byte-for-byte unaffected (verified via SASS diff). This closed roughly a third of the regression on its own; the rest was closed by generalizing #217's pattern into a new `GraphCaptureMaxDepth` (default 512, `DOTLLM_GRAPH_MAX_DEPTH` override) covering every graph-capable architecture, with BitNet keeping its own tighter, separately-validated ceiling. Falcon-E-3B/Falcon3-3B regression fully closed at every depth ≥512 tested; shallow-depth graph win preserved (+2.8% to +7.9%).

  **#221 separately confirmed** (via a real regression test plus `nsys --cuda-graph-trace=node` kernel-launch traces, not just code reading) that the I2_S QKV/GateUp fused-GEMV decode dispatch (`CanFuseI2SDecode`) already engages identically for Llama-arch I2_S models (Falcon-E-3B, Falcon3-3B) and BitNet-arch — confirmed working as designed, no fix needed there. (A separate, orthogonal, non-performance-relevant finding from the same investigation: the load-time QKV VRAM buffer-packing, `TryUploadPackedThree`, never engages for any I2_S model since I2_S has its own dedicated kernel family rather than the generic quantized-GEMV path that buffer feeds — documented so it isn't mistaken for a regression later.)
- **Fused quantized GEMM for prefill**: Marlin-style dequant-in-register. Decode is now MMQ + MMVQ-large + pre-Q8_1 (Qwen3-8B Q4_K_M decode hits 33 tok/s eager on RTX 3060 — inside llama.cpp's reported range); prefill still uses dequant→cuBLAS HGEMM. **Attempted for Q4_K (issue #349, 2026-08-13): built and correctness-verified a dp4a-batched-MMQ prefill kernel (`quantized_gemv_q4_k_mmq_batched`), but it measured 2x-51x SLOWER than the cuBLAS baseline at every tested prefill length (RTX 3060, `-p` 4-512) — the per-block M-tile (2 tokens) is too narrow to amortize weight reads the way cuBLAS's GEMM tiling does, so it ships disabled by default. See issue #367 for the root-cause analysis and the wider-tile (shared-memory weight staging) redesign needed to actually win.**
- **Continuous batching scheduler** (engine-layer prerequisite for tensor-core mma kernel value — see `docs/perf/MMA_BATCHED_MMQ.md` for the design analysis).
- **Tensor-core (mma) batched MMQ**: only valuable once batched decode is the call shape. See `docs/perf/MMA_BATCHED_MMQ.md` for thresholds.
- **Multi-stream pipelining** (Step 32): overlap H2D transfer with compute across layers.
- **NCCL integration** (Step 51): multi-GPU tensor parallelism. NCCL is another system library — same P/Invoke pattern, no shared library needed.
- **Fatbin distribution**: ship pre-compiled SASS for common architectures to eliminate JIT overhead.
- **NVRTC runtime compilation**: compile `.cu` source to PTX at application startup using NVIDIA's Runtime Compilation library, eliminating the nvcc build step entirely. NVRTC is available as `libnvrtc.so` / `nvrtc64_*.dll`.

## Gemma-4 dense variant (E2B/E4B) on CUDA (issue #734)

The dense Gemma-4 variants (per-layer embeddings, 18 trailing shared-KV layers, proportional `rope_freqs`, dual head dim 256/512, no MoE block; `ModelConfig.IsGemma4DensePle`) run on the F32 `ForwardGemma4` path:

- **PLE inputs** are built on the host by the exact CPU-oracle code (`Gemma4PerLayerInputs.ComputeLayerMajor`) and uploaded layer-major; only the per-layer gated injection (gate matmul, GeGLU with the layer slice, proj matmul, post-norm, add) runs on the device. The 1.9 GB `per_layer_token_embd` table never goes to VRAM.
- **Shared KV**: shared layers skip K/V and read the donor layer (same attention kind). Cacheless uses a 2-slot donor stash; cached uses the donor's lines in the `CudaKvCache`.
- **rope_freqs** is mapped onto partial rotary (leading-1.0 factors rotate, the 1e30 tail is identity); other factor tables are rejected at load with `NotSupportedException` rather than silently mis-rotated.
- **KV cache**: the FP16 per-layer-strided `CudaKvCache` (new rows converted F32->F16 on write, cache rows expanded to F32 for the F32 attention kernel). The MoE (26B) forward remains cacheless.
- **LM head**: chunked F32 device GEMV over the Q4_K tied table (the host LM head would cost about 1 s/token).
- Layer-split (pipeline / hybrid) loading of this variant is rejected: PLE inputs and cross-window shared-KV donors cannot be split.

Performance caveat: this path dequantises each projection to F32 per forward (the validated 26B design), so decode throughput is far below the quantised-GEMV paths; a quantised-GEMV Gemma-4 path is the perf follow-up.

## v2 tensor-core decode attention: warp-independent, register-resident (issue #988)

`attention_flash_mma_decode_gqa_split_f16` (v1, head_dim 256, GQA group <= 8, seqQ == 1) was latency/sync bound: ~12 us
per 16-key tile per block (KV_TILE=16, five `__syncthreads`, a 16-deep serial mma chain on two warps, a serial 6-lane
softmax, a shared-memory O read-modify-write, scalar 2-byte K/V loads and transposed V stores). At 16k keys that is
~0.9-1.3 ms per attention layer, so Bonsai-2 27B decode fell 18.8 -> 14.5 tok/s between ctx 512 and 16384.

v2 (`attention_flash_mma_decode_gqa_split_f16_v2`, body in `native/kernels/attention_mma_decode_v2.cuh`) keeps the
interface, the `(numKvHeads, kvSplit)` cooperative grid, the `partial_max/sum/out` scratch layout and the combine
algebra byte-for-byte, and changes only the per-block inner loop:

- **Every warp is an independent online-softmax stream** over interleaved 16-key tiles; there is no block-level barrier
  in the key loop. The block merges its 8 warps once at the end (deterministic warp-ordered sum through 8 KiB of smem).
- **K and V go straight from global into mma fragment registers** with 16-byte loads (no smem staging, no transposes).
  This relies on the mma k-dimension being a free permutation: a thread loads 8 consecutive `d` of one key and feeds two
  consecutive k16 steps; Q's A fragments (kept in a 4 KiB smem table) use the identical permutation.
- **PV is computed transposed** (`O^T[d x q8] += V^T[d x key16] . P^T[key16 x q8]`) so M = d fills all 16 rows, and the
  QK C fragment is exactly the PV B fragment (FA2-style register reuse, no shuffles for P).
- **Online softmax is warp-parallel**: quad max via two `shfl_xor`, per-thread partial row sum, reduced once at the end.
- 230 registers, 0 spills, 12.8 KB static smem, `__launch_bounds__(256, 1)`: one block per SM. kvSplit heuristic is now
  `clamp(ceil(seqKv / 128), 1, maxCoResident/numKvHeads)` (`CudaKernels.ComputeAttentionMmaV2KvSplit`,
  `DOTLLM_ATTN_MMA_V2_MIN_KV` override); on a 28-SM 3060 that is 7 splits x 4 KV heads.

The fused quantized-KV kernels (`..._split_kvq_v2_{q8q8,q4q4,q8q4,q4q8}`) instantiate the **same body** with loader
policies (`V2LoadQ8`/`V2LoadQ4`: one scale + four `u16` data loads per 8 elements, exact `half(d * q)` dequant), so fused
output is bit-identical to dequant-scratch + the F16 v2 kernel (tested, kernel level and real model).

**Selection / opt-outs.** v2 is the default; `DOTLLM_ATTN_MMA_DECODE_V2=0` (or `CudaKernels.MmaDecodeV2Enabled = false`
in-process) selects v1 for A/B. Fused quantized decode (`DOTLLM_HYBRID_KV_FUSED`) is now **default ON when the v2 fused
kernels are loaded** and OFF otherwise (v1 fused is still slower than scratch); `=1` / `=0` force it.

### Measurements (RTX 3060, Bonsai-2 shape 24/4/256, synthetic data, ms per launch; GPU shared with other jobs)

Kernel microbench (`CudaAttentionMmaDecodeV2Tests.Microbench_*`, `DOTLLM_ATTN_MICROBENCH=1`):

| seqKv | v1 F16 | v2 F16 | v2 eff. GB/s | scratch(dequant)+v2 Q8_0 / Q4_0 | fused v2 Q8_0 | fused v2 Q4_0 |
|---:|---:|---:|---:|---:|---:|---:|
| 512   | 0.060 | 0.026 | 79  | - | - | - |
| 4096  | 0.359 | 0.075 | 223 | 0.195 / 0.195 | 0.056 | 0.050 |
| 16384 | 1.340 | 0.222 | 302 | 0.670 / 0.668 | 0.139 | 0.114 |
| 65536 | 5.389 | 0.819 | 328 | 2.697 / 2.656 | 0.477 | 0.383 |

v2 F16 is at the DRAM roofline (~330 GB/s of ~360); the fused quantized kernels beat F16 because they read 2-4x fewer
bytes. (v1 fused was 2.1 ms at 16k, v1 scratch 1.8 ms.)

End-to-end (`bench -p 512 -n 64 --depth-list 0,3584,15872`, MTP off), decode tok/s at ctx 512 / 4096 / 16384:

| KV | before (#956 measurements) | after |
|---|---|---|
| F16 | 18.8 / - / 14.5 | 19.2 / 19.6 / 19.4 |
| Q4_0 fused (new default) | 18.2 / - / 12.4 (fused v1), 18.7 / - / 13.3 (scratch) | 18.5 / 18.6 / 18.7 |
| Q4_0 scratch + v2 (`DOTLLM_HYBRID_KV_FUSED=0`) | 18.7 / - / 13.3 | 18.9 / 18.7 / 17.8 |

Parity: v2 vs F64 reference max abs error ~1e-5 at seqKv in {1,15,16,17,255,256,4096,16385} (v1 vs v2 <= 2.6e-5);
`CudaAttentionMmaDecodeGqaSplitGenerationParityTests` PPL delta -0.04% (pre-gate bit-identical).

## Dense split-KV decode and the step decode graph (issue #1922)

The plain `CudaTransformerModel` used to decode with the scalar one-block-per-query-head kernels (`attention_f16`,
`attention_kvq`, `attention_kvtq`) at every depth, eagerly past depth 512. Two changes, both **default on**
(James 2026-11-21, bench 2026-11-22):

- **Dense v2 decode** (`attention_mma_decode_v2_dense.cu/.cuh`, `CudaKernels.DenseDecodeV2.cs`, gate `CudaDenseDecodeV2`):
  the #988 body above generalised to head dim 64 / 128 (and 256 for TurboQuant), loader objects (F16, Q8_0, Q4_0, in-place
  TurboQuant codes + norms with a per-block shared centroid table), F16 output. `attention_mma_decode_v2.cuh` is untouched, so
  the hybrid model's hd256 PTX cannot move. Split partials are stored **normalised** (o/l) in **F16**, with the running max m
  and sum l in F32: the unnormalised #988 form overflows F16 on long splits (guarded by a flat-score |V|~20 32K test). An
  F32-partial control arm and a 2-blocks-per-SM variant were measured and removed (see `docs/PRECISION.md`).
  Engages for a decode row that is the newest cache row, seqKv >= 512 (`DOTLLM_CUDA_DENSE_DECODE_V2_MIN_KV`; 128 measured
  faster in the kernel microbench but inconclusive end to end, so 512 stays), no sliding window, no sinks, no FP16 window ring,
  GQA group <= 8. **Kill switch: `DOTLLM_CUDA_DENSE_DECODE_V2=0`.** Scratch: one F16 partial buffer plus F32 m / l for all
  layers, allocated at model construction (Qwen3-4B on an RTX 3060: kvSplit 3, about 25 KiB).
- **Step decode graph** (`CudaTransformerModel.StepGraph.cs`): the eager `ForwardInternal` body captured for one step,
  pushed with `cuGraphExecUpdate` and launched once (the hybrid's capture-don't-patch). Engages where the older graphs do
  not: F16 past `GraphCaptureMaxDepth`, pure-quantized q8_0 / q4_0 and in-place TurboQuant at any depth. Bit-identical to
  eager by construction (tested for f16, q8_0, q4_0, tq4, tq3, across kernel switches and after a rollback).
  **Kill switch: `DOTLLM_CUDA_STEP_GRAPH=0`.** `DOTLLM_CUDA_STEP_GRAPH_STATS=1` prints the capture + update host time per step.
  The windowed quantized cache is not captured (its update advances eviction bookkeeping during capture). A failed capture,
  instantiate or launch runs that step eagerly and disables the graph only until the cache, its buffers or the attention tier
  change.
- **Interplay.** For f16 below `GraphCaptureMaxDepth` the older device-scalar graph (`attention_f16_dyn`) owns decode, so raising
  `DOTLLM_GRAPH_MAX_DEPTH`, or lowering `DOTLLM_CUDA_DENSE_DECODE_V2_MIN_KV` below it, leaves f16 on the scalar kernel in that band.

Kernel microbench (RTX 3060 on framework, hd128 32/8, kvSplit 3, `CudaAttentionMmaDecodeDenseTests.Microbench_Scalar_vs_DenseV2`):
at 32,768 keys f16 0.41 ms (scalar 7.2-8.1 ms, ~325 GB/s effective, the DRAM roofline), q8_0 0.27-0.30 ms (scalar 7.8-8.3),
q4_0 0.22-0.42 ms (scalar 11.4-11.7). End to end (framework, Qwen3-4B Q4_K_M, bench 2026-11-22, ratios only): dense v2 vs the
scalar kernel at 32K f16 9.5x; the step graph over v2 at 7K 1.9x; base -> v2 + step graph at 32K f16 3.6 -> 37.7 tok/s,
q4_0 2.3 -> 48.7, tq4 2.2 -> 29.2, i.e. 0.94-1.70x of llama.cpp b12590 at 32K.

## Dense prefill attention, head_dim 64 / 128 (issues #1850, #1923)

`native/kernels/attention_flash_mma_prefill_kvq.cu`: one mma.sync flash body (16-row q-tiles x one KV head per block, one warp per
query head of the GQA group, 16-key K/V tiles double-buffered, F32 online softmax and O in registers, F16 output) with per-KV-type
tile loaders. Used for every dense prefill of 16+ rows on head_dim 64 / 128 with a GQA group up to 8, cold or at an offset (later
prefill chunks, prefix-reuse suffixes); no sinks, no sliding window.

| KV | entry | loader |
|---|---|---|
| f16 (`CudaKvCache`, the paged gather, the uncached forward) | `_hd{64,128}_f16f16` | 16-byte `cp.async`, one tile ahead. Serves the F16 cache since #1923 (`DOTLLM_CUDA_F16_FLASH_PREFILL=0` restores G-flash / G3 / `attention_f16`) |
| q8_0 / q4_0 (`CudaQuantizedKvCache`, in place) | `_hd{64,128}_{q8q8,q4q4,q8q4,q4q8}` | raw head rows staged with 8-byte (hd128) / 4-byte (hd64) `cp.async.ca` into the tail of each row's padded F16 slot, decoded in place with packed-half2 math before the tile's barrier (#1923). Bit-identical to dequant + the f16 entry (`DOTLLM_CUDA_KVQ_FLASH_PREFILL=0`: scalar `attention_kvq`) |
| TurboQuant | `_hd{64,128}_tqtq` | see the TurboQuant section |

- G-flash (`attention_flash_mma_f16`) keeps the hd64 square prefills it already took (group <= 4). G3's square / offset paths
  remain for shapes outside hd64 / hd128 or groups above 8, and for prefills under 16 rows; on models the f16 entry covers the
  context fit charges no G3 plane.
- **Measured (framework RTX 3060 x4, Qwen3-4B Q4_K_M, chunk 1024, relative to 2b08a9c2):** f16 prefill **2.09x at 7K, 4.92x at
  32K** (G3 offset path replaced; unchunked f16 at 7K 78 -> 3,023 tok/s). q8_0 / q4_0 kernel-level 1.13x / 1.15x at 31K keys, end to
  end 1.064x / 1.092x at 32K: below the plan's 1.10x bar. **James 2026-11-22: keep E2** (bit-identical, faster at every depth).
  Raw data: the #1923 bench results.
- Accuracy gate (James 2026-11-21): per-row KL against `attention_f16` over the last 256 prompt rows, median <= 1e-5 and max <=
  max(1e-3, 1.25 x G3's max) (`CudaF16FlashPrefillTests`; measured median 2.3e-9, max 5.2e-3 vs G3 5.7e-3).
- Remaining gap to llama.cpp (0.77-0.89x): every entry is shared-memory limited to 2 blocks/SM and the f16 entry is math-pipe-throttle
  bound on 16-key tiles; the restructure (Q in registers, single K/V buffers, 32-64-key tiles) is #1923's E4, not done.

## Flash-style tensor-core prefill attention, head_dim 256 (issue #962)

`native/kernels/attention_flash_mma_prefill_hd256.cu` replaces the naive `attention_f32` prefill
(one block per query row x head, scalar F32, F32 K/V staged from the F16 cache) for
`qwen35`-style dense hybrids (Bonsai-2 27B: 24 Q / 4 KV heads, head_dim 256, causal, no window).

- **Layout**: grid = (ceil(seqQ/16) q-tiles, numKvHeads); block = `group` warps, one per query head
  of the GQA group, all sharing the same 16 query rows (K/V tile fetched once, reused `group`x;
  identical causal range per warp). Heaviest q-tiles are scheduled first.
- **Per warp**: 16x256 F32 O accumulator in registers (222 regs, no spill), `mma.sync.m16n8k16`
  F16 operands / F32 accumulate for QK^T and PV, S->P fragment re-pack in registers, online
  softmax in the exp2 domain, O rescaled only when a row max changes. Q in padded shared memory,
  K/V tiles (16 keys) double-buffered with `cp.async`; dynamic smem 84.5 KB at group 6
  (opt-in via `cuFuncSetAttribute`; eligibility: group <= 8 and smem <= 99 KB, i.e. group <= 6).
- **Reads the F16 KV cache directly** (or the F16 dequant scratch for quantized KV); F32 staging is
  skipped. Q is converted F32->F16 into a per-model scratch. Output F32 `[seqQ, numHeads*256]`.
- **Dispatch**: `ForwardFullAttnBody`, `seqLen > 1`, head_dim 256, numKvHeads < numHeads, group <= 6.
  Opt out with `DOTLLM_ATTN_FLASH_PREFILL_HD256=0`; `attention_f32` remains the fallback (also when
  the PTX is not loaded, e.g. pre-Ampere).
- **Accuracy** vs `attention_f32` on the same F16-rounded data: relRms 0.9e-4..2.0e-4, max abs
  <= 2e-4 of max |ref| (`CudaAttentionFlashPrefillHd256Tests`). Real Bonsai-2 weights: last-token
  prefill logits cosine >= 0.999999, same top-1.
- **Performance (RTX 3060, seqQ=256, 24/4/256)**:

  | seqKv | flash ms | attention_f32 ms | speedup |
  |---|---|---|---|
  | 1024 | 0.81 | 31.5 | 39x |
  | 4096 | 2.04 | 207 | 102x |
  | 16384 | 8.54 | 1044 | 122x |
  | 65536 | 36.5 | 4790 | 131x |

  Sustained ~11-12 TFLOP/s, about the GA106 FP16-with-F32-accumulate tensor peak.
  End-to-end `dotllm bench -p N`: 2048: 100 -> 150 tok/s; 8192: 49 -> 140 tok/s (now flat in
  length: prefill is bound by the weight GEMMs, not attention).
- **Not done**: fused quantized-KV load (quantized KV still dequantizes to the F16 scratch first);
  group 7/8 would need a smaller Q tile or KV_TILE (smem); no sliding-window / sinks / soft-cap variants.

## LFM2 / LFM2.5 MoE CUDA host (#1032)

`CudaModelLoader.CreateFromGguf` routes `lfm2moe` to
`CudaLfm2MoeTransformerModel`. The dedicated host implements fused B/C/X short
convolution with persistent causal history, QK-normalized NeoX GQA attention,
leading dense SwiGLU FFNs, and sigmoid MoE routing. Expert correction bias affects
selection only; selected weights use the unbiased sigmoid scores and normalize to
one. Other CUDA models retain their existing softmax router.

Weights stay in their original quantization on device. Q4_0 embedding lookup reads
packed weights directly. Dense and routed-expert Q4_0 projections prequantize F32
activations to Q8_1 once per projection and run packed integer dot products with the
separately rounded Half scale/sum correction used by CPU execution. This avoids
expanding expert banks or the tied embedding/head to F16/F32. Other quantization
types reuse the existing CUDA projection and expert paths. No whole-model speed
claim has been established for the initial Q4_0 kernel.

The official QAD checkpoint uses Q6_K embedding/head weights. These currently use
the existing F16 embedding mirror and projection fallback; native Q6_K decode
optimization and full-checkpoint validation remain follow-up work.

Attention KV storage is sparse by layer and F32. The initial host supports one
model-owned recurrent sequence and one active KV handle; resuming an overwritten
handle, batched recurrent sequences and LoRA are rejected. CUDA recurrent snapshots,
partial offload and CUDA LoRA remain follow-up work.

The official QAD-Q4_0 checkpoint has about 13.6 GB of raw weights and cannot fit the
local 12 GiB RTX 3060 before scratch/KV allocations. Validation uses small synthetic
hybrid checkpoints and representative kernel shapes; no full-checkpoint CUDA speed
or quality result is implied. The committed PTX uses ISA 8.7 / `compute_75`, compiled with CUDA 12.8.93
and `-fmad=false`, preserving the existing driver compatibility baseline. Local
validation uses NVIDIA driver 610.88.

## Recursive Flint on CUDA and in-place Q4_1 kernels (#1172, Flint F6)

`flint` loads through the default `CudaTransformerModel` arm (generic FP16 eager loop; MoE decode is captured whole since
#1210, see below). What it needed, and where it lives:

- **Per-layer NoPE** in the FP16 loop: `Config.IsNoRopeLayer(layer)` passes `rope_dim 0` to the fused RoPE + KV write
  (the kernel then copies all of K as its "tail") and skips `LaunchRoPE` on the eager path. The dense captured bodies
  (`CaptureDecodeGraph*`) still refuse `NoRopeLayers` (they always rotate); the MoE decode graph (#1210) captures the eager
  body itself, so NoPE is honoured there. Composite hosts still refuse NoPE models.
- **Sinks on every layer**: already wired through `AttnSinksDevice` (#365); nothing Flint-specific.
- **Sigmoid routing** (`moe_sigmoid_topk_f32`): top-k on `sigmoid(logits)`, renormalised with the CPU's 6.1035e-5 sum
  clamp, lower index on ties. A selection bias or expert weight scale (DeepSeek-V3 / GLM-4.7-Flash, #742) is still
  refused at load.
- **Ungated shared expert, leading dense layers**: the existing `CudaMoeFfn` shared path and dense FFN path.

`native/kernels/q4_1_gemv.cu` reads `block_q4_1` in place (no dequant scratch, no wider weight copy; rule 2). One warp
per output row, four lanes per 20-byte block (lane & 3 picks the 4-byte nibble chunk: elements 4c..4c+3 and
16+4c..16+4c+3), so one warp pass reads 160 contiguous bytes. `sum (d q + m) x = d sum(q x) + m sum(x)`, F32 accumulate.

| entry | use |
|---|---|
| `quantized_gemv_q4_1` | decode GEMV, F16 in/out (`LaunchQuantizedGemv`) |
| `quantized_gemm_q4_1_f16` | dense prefill, 8 tokens share each weight load (`Project` prefill branch) |
| `quantized_gemv_q4_1_f32` / `quantized_gemm_q4_1_f32` | MoE expert projections on F32 activations |
| `moe_grouped_gemv_q4_1_f16` | grouped gate / up (shared input row) |
| `moe_grouped_gemv_q4_1_f32_xe` + `moe_weighted_rows_sum_f32` | grouped down (one input row per expert) + combine |

Because Q4_1 now counts as a loaded quantized-GEMV type, `CudaWeights` no longer keeps a persistent F16 copy of Q4_1
projections or the Q4_1 LM head.

**F16-safe MoE down input.** The Q4_1 expert path never quantizes activations (F32 in), so Flint's ~1.3e4 routed
SwiGLU output cannot overflow there. dotLLM's own Q8_1 MMQ layout stores integer block sums and an F16 `amax/127`, which
cannot overflow either. The one CUDA path that stores `d * sum(q)` in F16 is the LFM2 packed Q4_0 x Q8_1 projection; its
routed down projection now runs `moe_pow2_rescale_rows_f32` / `moe_scale_rows_f32`, the CUDA mirror of the CPU
`MoeSwiGluMlp.RescaleDownInputForF16Sums` (#1158).

**Microbench** (RTX 3060 12 GB eGPU over Thunderbolt, WDDM, `CudaQ4_1KernelBench`, weight GB/s; back-to-back launches
so the ~20 us WDDM launch floor dominates the small shapes):

| shape | Q4_1 (new) | Q4_0 `lfm2_gemv_q4_0_f32` | Q8_0 | Q4_K mmq |
|---|---|---|---|---|
| 2048x2048 | 85 | 63 | 69 | 27 |
| 6144x2048 | 239 | 115 | 76 | 29 |
| 150144x2048 (LM head) | 268 (F16 in) / 335 (F32 in) | 151 | 88 | 33 |
| grouped 6 x 512x2048 | 142 | - | 79 | 17 |

Prefill (2048x2048, 512 tokens): the in-place Q4_1 GEMM reaches 1.7 TFLOP/s with zero scratch; dequant + cuBLAS HGEMM
reaches 17 TFLOP/s but needs an F16 copy of the projection (8 MiB here, 25 MiB for the 6144-wide dense FFN), which rule
2 forbids. A tensor-core MMQ-style Q4_1 prefill is the follow-up (#1181).

**Validation.** `CudaFlintParitySyntheticTests` (synthetic GGUF, all-Q4_1 and routed Q4_1 + shared Q8_0, prefill and
10 + 6 KV-cache decode) against the CPU on the same weights dequantised to F32: worst max |dlogit| 2.7e-2 (bound 5e-2);
every Flint feature moves the CPU logits by 3.0-9.1. `CudaFlintRealWeightsProbe` runs the first 8 layers of the official
Q4_1 file (2 dense, 6 MoE incl. NoPE full layer 5): CPU vs CUDA cosine >= 0.99998, KL <= 1.4e-3 (the CPU runs Q8_1
activations on its experts), top-1 identical on all 9 compared rows. VRAM 4.80 GiB for those 8 layers (of which the F32
`token_embd` table is 1.15 GiB, uploaded as-is), +64 MiB KV at 4096 tokens, +16 MiB run scratch. On WDDM, device
allocations count 1:1 in process private bytes (measured), so private bytes minus VRAM is ~0.5 GiB of host state.

The full file (26 GB) does not fit a 12 GB GPU: F7 (#1187) keeps the routed experts of the first layers on the CPU, read
from the mmap'd file (`--cpu-moe` / `--n-cpu-moe`, or automatically; see `docs/MOE_OFFLOAD.md`).

**Known gaps** (follow-ups on #1157): the CUDA KV cache is full-length on every layer (no sliding-window ring, #1184); the F32
`token_embd` is gathered on the host from the mmap for MoE models (#1183, 1.15 GiB of VRAM on Flint); resident MoE layers route on the device at decode
(#1182) and the MoE decode body is graph-captured (#1210); the CPU-expert layers' prefill runs partly on the GPU
since #1202 (see `docs/MOE_OFFLOAD.md`); the FP16 residual stream is verified on 8 real layers only;
NVFP4 grouped experts with the per-expert `_exps.scale` are not implemented (#1179).

### Device memory: itemisation and runtime scratch (#1211)

`DOTLLM_CUDA_MEM_TRACE=1` attributes every `cuMemAlloc_v2` / `cuMemCreate` to its first caller outside the interop layer
(`CudaMemTrace`), logs allocations of 1 MiB or more as they happen, prints the driver's used VRAM at the load phases
(context, cuBLAS, kernels, weights, forward state, first multi-token / decode forward) and dumps the live bytes per site
when the model is disposed. Driver-used minus tracked is the context, modules and cuBLAS (on WDDM `cuMemGetInfo` also
counts ~1 GiB the OS reserves, which `nvidia-smi` does not).

What it found on Flint (`--n-cpu-moe 34`, pp512), and what changed:

| item | before | after |
|---|---|---|
| allocation rounding: one `cuMemAlloc` per routed expert (0.625 MiB Q4_1, three per 2 MiB page) | ~480 MiB | one allocation per `[E, ...]` bank |
| allocation rounding: one 2 MiB-rounded `cuMemAlloc` per dense tensor (6.25 MiB QKV takes 8) | ~150 MiB | `CudaWeightArena`: bump allocator in one VMM range (`DOTLLM_CUDA_WEIGHT_ARENA=0` off) |
| F32 shadow of every activation (`HiddenStateF32` ... `SiluOutputF32`), read only by Gemma / high-precision I-quant | 66 MiB | allocated only for those forwards (rule 1, #1107) |
| `DequantScratch` + `DequantScratchF32` for the largest projection, never read by in-place Q4_1 | 72 MiB | allocated on first use |

Remaining runtime scratch at pp512 (~330 MiB): the prefill GPU leg's expert ring 120 MiB (#1202), MoE scratch 89 MiB
(F32 `[seqLen*topK, hidden]` gather / down rows, #1107 inventory), FP16 activations 39 MiB, staging 10 MiB, cuBLAS 12 MiB.

### MoE decode graph (#1210)

On WDDM a Flint decode token was ~1,000 `cuLaunchKernel` calls at 15-31 us each, with the GPU idle between them. Since
#1182 resident MoE layers route on the device, so the only host interaction left in a decode step is the CPU leg of the
CPU-expert layers. `CudaTransformerModel.ForwardMoeDecodeGraph` therefore captures the **eager decode body itself** (not a
separate captured copy like the dense `CaptureDecodeGraph`), with three switches while `_moeGraphCapturing` is set:

- token id, position and KV length are uploaded before each replay (one pinned buffer, four async copies); the body skips
  its own uploads and the host-embedding gather (#1183) fills the pinned staging before the launch, leaving only its copy
  in the graph;
- RoPE + KV write and attention use the `_dyn` kernels (`fused_rope_kv_write_f16_dyn`, `attention_f16_dyn`: the same
  bodies, position and length read from device scalars), with the layer's own `rope_dim` (0 on NoPE layers), window and
  sinks;
- a CPU-expert layer queues its input / top-k copies into pinned memory, the shared expert, then the CPU leg as a
  **host-function node** (`cuLaunchHostFunc`, `CudaMoeHostExperts.EnqueueRun`) and the upload of its result, so nothing
  waits for the host. A host job's exception is kept and rethrown after the replay's sync.

The first decode step on a KV cache runs eagerly (it allocates the lazy scratch: expert pointer tables, pinned buffers);
the second captures; later steps replay. The graph is recaptured when the cache, the layer count or any buffer it bakes in
moves (generation counters on `CudaForwardState`, `CudaMoeScratch`, `CudaMoeHostExperts` and the model's staging). A
capture failure is logged once and leaves decode eager. Eligible: every MoE layer device-routable (#1182) or a CPU-expert
layer, a `CudaKvCache`, no adapter / profiling, decode appending at the cache's length. `DOTLLM_CUDA_MOE_GRAPH=0` keeps
the eager body. No depth ceiling: unlike the dense path (#218), the launches saved dwarf the `_dyn` attention's cost.

Flint Q4_1, RTX 3060, `--n-cpu-moe 34`, tg64 at depth 512: 20-22 -> 26-27 tok/s interleaved with llama.cpp (20.7-22.2),
same peak VRAM; logits bit-identical to eager (`CudaFlintCpuMoeTests.MoeDecodeGraph_BitIdenticalToEager`: resident,
mixed and all-CPU placements on the synthetic Flint with a NoPE layer, sinks and a 4-token window); real-file parity
(`CudaFlintCpuMoeRealProbe`) 158/160 top-1, KL mean 2.1e-3, unchanged.

## TurboQuant KV read in place (#1892)

`CudaTransformerModel` (dense, non-paged) serves `--cache-type-k/-v tq1..tq8` from `CudaTurboQuantInPlaceKvCache`: per layer and side,
packed codes (`[position, kvHead, CodeUintsPerVec]` 32-bit words and one trailing guard word) and F16 norms. Nothing is decoded into a
history. Layout, rotations, refusals: [KV_CACHE.md](KV_CACHE.md). `CudaTurboQuantInPlaceAttention.Run()` is the one entry the forward
pass and the tests call; it throws when a kernel is missing instead of falling back to a dequant path.

| Kernel | File | Role |
|---|---|---|
| `turboquant_encode_f32`, `turboquant_encode_f16` | `turboquant.cu` | quantize one head vector per block into codes + norm; byte-exact with the CPU codec (fixed pairwise reduction over 256 lanes) |
| `tq_rotate_q_f16`, `tq_rotate_q_f32` (F32 Q for the Qwen4Exp host, #2299), `tq_rotate_o_f16`, `tq_rotate_o_f32` (+ `_dyn` row-count variants of the q-f16 and o-f32 forms) | `turboquant_rotate.cu` | in-place FWHT with the sign diagonal: Q after RoPE (K signs), O after attention (V signs). The dense forward keeps the attention output F16 (`tq_rotate_o_f16`, no FP32 widening) |
| `attention_kvtq` | `attention_kvtq.cu` | scalar code-space attention: decode and prefill, sinks, sliding window, any GQA ratio, power-of-two head dim up to 256 |
| `attention_flash_mma_prefill_kvq_hd{64,128}_tqtq` | `attention_flash_mma_prefill_kvq.cu` | tensor-core flash prefill reading codes, same body as the q8_0 / q4_0 / f16 entries (their loaders differ; #1923 staged the q8_0 / q4_0 ones). hd256 takes the scalar kernel |

- Accumulation is F32 in registers; the stored history is codes and F16 norms only.
- Decode is **eager**: a non-windowed quantized cache never enters CUDA graph capture, and a test pins that (gap ticket #1918). The `_dyn`
  rotation variants read the row count from a device pointer, but the attention twins have no `_dyn` form, so nothing captures it.
- **Build flags.** `turboquant.cu` and `turboquant_rotate.cu` are built `-fmad=false` (no fast-math): encode must match the CPU bit for bit.
  `attention_kvtq.cu` is built **default fmad, no fast-math**, as in `build_ptx.bat` (in neither its FAST_MATH nor its NO_FMA list); the
  committed PTX follows the bat. `native/build.ps1` lists it in `$noFastMath` to match. One pre-existing difference remains: `build.ps1`
  builds `attention_flash_mma_prefill_kvq.cu` (which holds the `_tqtq` entries) with `--use_fast_math` and the bat does not.
- A model-level gate at 3 bits would be dominated by the codec (SmolLM-135M at tq3: oracle vs F16 logit cosine 0.79), so tq3 is gated at kernel level;
  tq4 and tq8 are gated through the real forward against the scratch oracle.

## Running CUDA tests under ZLUDA on AMD (opt-in functional smoke, #1663)

Measured 2026-11-09 on a Strix Halo iGPU (gfx1151, Windows, Adrenalin `amdhip64_7.dll`), ZLUDA v7-preview.20. **Functional smoke only, not a parity gate.**

- Unzip the ZLUDA release into a scratch folder (never System32 or the repo) and put that folder on `PATH` for the test process only: `export PATH="<zluda dir>:$PATH" ZLUDA_CC=8.6`. `ZLUDA_CC=8.6` matches our sm_86 modules (default is 8.5). The device name ends ` [ZLUDA]`.
- Confirm tests did not skip: a skipped run exits 0. Without ZLUDA on `PATH` the narrow filter `CudaI2SGemv|CudaArgMaxF32|CudaDeviceTests` skips all 34; with it, all 34 pass.
- Run `DotLLM.Tests.Unit.Cuda` in batches (about 20 min total; use `--blame-hang-timeout`). Result: 908 passed, 309 failed, 140 skipped. About 262 failures are `cublasCreate` -> `CUBLAS_STATUS_NOT_SUPPORTED` (no rocBLAS on `HIP_PATH`), 40 are the hd256 flash-prefill kernels (`invalid value`, probably the >64 KB dynamic shared-memory opt-in; RDNA LDS is 64 KB), the rest are a register-count assertion, one K-quant tolerance miss and a temp-file collision.
- What it proves: our PTX compiles and launches, integer/dequant/dp4a/MMQ/ternary/I2S/SSM/MoE kernels pass (some bit-exact by test design). What it cannot prove: NVIDIA bit-parity (f16 `mma.sync` is a software fallback, approximate intrinsics differ), >64 KB shared-memory kernels, cuBLAS paths, occupancy/register claims, or any performance. A failure on ZLUDA is not proof of a dotLLM bug.
- Update 2026-11-28 (#2030): the `cublasCreate` -> `NOT_SUPPORTED` failures above came from the call that follows it,
  `cublasSetMathMode(1)`, which ZLUDA refuses. `CudaCublasHandle` now keeps the default mode on that status, so dense
  model forwards run. rocBLAS must be loadable: also put `%HIP_PATH%\bin` (ROCm 7.1) on the test process `PATH`. The
  pass/fail counts above were not re-measured.
- Update 2026-12-09 (#2311): ZLUDA's cuBLAS also refuses `CUBLAS_COMPUTE_32F_PEDANTIC` (status 15) in `cublasGemmEx`, which the F32
  GEMMs (`CudaGemm.LinearF32` / `LinearF32Accum`, e.g. the qwen4exp GDN projections) request. The first refusal (NOT_SUPPORTED or
  INVALID_VALUE) switches the process to `CUBLAS_COMPUTE_32F`, logged once (`cuBLAS refused CUBLAS_COMPUTE_32F_PEDANTIC`); NVIDIA accepts
  PEDANTIC and never logs it. The qwen4exp CPU-expert-leg streaming arm (`stream: True`) moves no experts under ZLUDA; it is covered on the 3060.
- Flash-attention prefill fails with `CUDA error 801` (`cuOccupancyMaxActiveBlocksPerMultiprocessor`). For a model run
  set `DOTLLM_CUDA_KVQ_FLASH_PREFILL=0 DOTLLM_CUDA_F16_FLASH_PREFILL=0 DOTLLM_CUDA_FLASH_ATTN=0`. A process that used
  ZLUDA may not exit after its work is done in a Python harness; `dotllm run` and `dotnet test` exited normally.
- The real RTX 3060 (`framework`) and Kaggle T4 remain the parity gate. ZLUDA is a single-maintainer project.

## GDN gate BF16 narrowing on the hybrid hosts (#2082, #2089)

Bonsai 2.5 declares the GDN `ssm_alpha` / `ssm_beta` gates F32 although every value is exactly BF16. With `DOTLLM_CUDA_GDN_GATE_BF16_NARROW=1` both CUDA hybrid hosts
(`CudaQwen3HybridDenseTransformerModel`, `CudaQwen3MoeHybridTransformerModel`) store the pair as BF16 on the device (half the bytes) when BOTH gates are F32, have an even
row length and pass the exactness scan (`GdnGateNarrowing.CanNarrowPair`, shared with the Vulkan hosts' `IsExactlyBf16` / `NarrowToBf16`); otherwise both stay F32. Each call widens the one
gate being run into a bounded, grow-only F32 scratch (admitted against free VRAM, byte cost logged once to stderr) and runs the same cuBLAS `LinearF32` as an F32 gate, so the result is bit-identical to
the F32 route. Opt-in (default off) until it has run on a CUDA GPU: the MoE host is covered by `CudaForward_GdnGateBf16Narrowing_IsBitIdenticalToF32Route` (synthetic fixture), the real-model run is still owed.

## Upstream-ggml Q2_0 in-place prefill GEMM (#2079)

Upstream `Q2_0` (GGUF type 42, 64 elements / 18 bytes: fp16 `d` + 16 code bytes, value `d * (code - 1)`, codes -1/0/+1/+2) prefill used to dequantize each projection to an F16 scratch (up to `m*k*2` bytes, 170 MiB for the 17408x5120 FFN) and call cuBLAS, a CLAUDE.md rule-2 expansion (#2074). `Gemm` now sends every width above the 8-column GEMV (`CudaKernels.Q2_0GemvMaxCols`) through an MMQ that reads the raw GGUF blocks in place and decodes them in registers:

- `native/kernels/q2_0_mmq_dp4a.cu` (`q2_0_mmq_dp4a_f32y_bn32`, BM=128/BN=32, and `_bn16`, BM=256/BN=16 for <= 16 tokens) and `native/kernels/q2_0_mmq_mma.cu` (`q2_0_mmq_mma_f32y`, BM=128/BN=64, `mma.m16n8k32` s8, sm_86+: compute_86 PTX, gated on the module loading, logged once to stderr and replaced by the dp4a tile when it does not load). Tails in rows and columns are masked, `k % 64 == 0` is required.
- Activations are quantized by the PQ2_0 dp4a quantizer (`pq2_0_dp4a_quantize_x`: Q8_0-style int8 per 32, half-rounded scale, per-block sum) so the numerics are the CPU W2A8 tier's (Q2_0 x Q8_0). A Q2_0 code word of qs bytes covers 16 elements with element `4j+i` at bit `8j+2i`, which is exactly the pairing of that quantizer's permuted layout, so `(w >> 2i) & 0x03030303` feeds dp4a / mma directly and `sum (code-1)*q = sum code*q - sum q` is seeded into the dp4a chain (the mma path applies `-1` per byte with `__vsub4`).
- The weights are NOT repacked (the PQ2_0 MMQ needs a split layout). An 18-byte block is only 2-byte aligned, so staging assembles the code words from 16-bit loads; one block (two activation blocks, one `d`) is staged per step. All three tiles run the same per-output `fmaf` chain and are bit-identical to each other.
- Dispatch: `CudaSmallSGemvDispatch.CoversQ2_0Mmq`. On by default; `DOTLLM_CUDA_Q2_0_MMQ=0` restores the dequant + cuBLAS expansion (logged once). `DOTLLM_CUDA_PQ2_0_MMQ_BN` also pins this tile (16/32/64). If either PTX is missing or stale it warns once and keeps the expansion fallback. The LM head at perplexity widths takes the same kernel (no row-tiled dequant). The activation quantization is not shared between sibling projections yet (Q2_0 is not in `BothDp4a`).
- Tests: `CudaQ2_0Tests.Mmq_MatchesReferences` (random blocks with all four codes; ragged n/S, odd and even block counts; exact-integer reference over the GPU's own int8 activations, the CPU Q8_0 quantizer + `VecDotQ2_0Q8_0Scalar`, bit-identity between tiles). Mutants shown to die on an RTX 3060 (8 of 8): dropped `- sum q`, wrong half-block, code 3 clamped to +1, column-tail store mask, dropped last block (dp4a); dropped `-1` bias, wrong activation word, wrong row scale (mma).
- Measured on framework's RTX 3060 (Bonsai 2.5 27B Q2_0-mtp, same session, ABBA, `bench -n 4 -r 2`, two repeats each; framework is a contended laptop eGPU box, so read ratios, not absolutes): prefill 514 / 517-527 / 516-519 tok/s at 512 / 1K / 3K tokens against 293 / 342-344 / 342 for the dequant + cuBLAS arm (`DOTLLM_CUDA_Q2_0_MMQ=0`), 1.75x / 1.5x / 1.5x; decode unchanged (6.8-6.9). nvidia-smi sampled peak VRAM is 198-220 MiB lower (the F16 weight scratch is gone; the sampler misses short peaks, so this is a lower bound). Perplexity, first 1024 tokens, ctx 512: CUDA MMQ 11.3120, CUDA dequant arm 11.3134, CPU 11.3144. Greedy text (275-token code prompt, 128 tokens, `--no-mtp`) is identical between the MMQ and dequant arms.

## Inkling 2 CUDA host (#2165)

`CudaInkling2TransformerModel` runs `inkling2_loop` (Inkling-2-Mini) text prefill + decode with runtime LoRA on CUDA; kernels in `native/kernels/inkling2.cu`, typed launchers in `CudaInkling2Kernels`, routed by `CudaModelLoader.CreateFromGguf` (the only CUDA
host besides Nemotron-H that accepts NVFP4: the expert banks are read in place with their per-expert scale). It owns one sequence state (KV, conv state), uses F16 activations with F32 accumulation, and admits the whole load against free VRAM once before the first upload
(the 17.6 GB NVFP4 file does not fit a 12 GB card; expert offload is #2178). Image input (#2176) and the DSpark drafter (#2177) are refused by name. Status: implemented, unverified on hardware; design, precision decisions, the per-component VRAM table and the test list are in
[INKLING2.md](INKLING2.md#17-cuda-forward-issue-2165-epic-2025-lora-epic-2143); LoRA contract in [LORA.md](LORA.md). Env: `DOTLLM_INKLING2_CUDA_CHUNK`, `DOTLLM_INKLING2_CONV_STATE=f16|bf16`, `DOTLLM_LORA_TMP=bf16|f32`.
## Qwen3.5 / 3.6 MoE hybrid: routed experts on the CPU leg (#2261)

The Qwen3.5 / 3.6 MoE hybrid (`qwen35moe`, Clover causal path; `CudaQwen3MoeHybridTransformerModel`) shares the Qwen4-Exp host's CPU expert leg (#2184, #1187): `--cpu-moe` / `--n-cpu-moe N` / `--moe-offload auto` keep the routed
expert banks of the leading layers in the mmap'd GGUF (no device copy, no pinned or host second copy) and run them with the CPU model's expert kernels; the router, the shared expert, attention / GDN and the
LM head stay on the device. Multi-token calls stream part of the experts of each CPU layer to the device (`CudaMoeExpertStream`, one ring per bank layout, one shared page-locked span) and run the rest on the CPU leg.
`LoadFromGguf(..., MoeOffloadOptions)` takes the options; `CudaModelLoader` passes them (and `ptxDir`, which the Qwen3MoeHybrid case dropped); `DeviceResolution.ExpertOffloadPossible` lets a checkpoint
larger than free VRAM reach the loader instead of the weights-vs-free preflight.

- **Planned before any upload, fit check in every mode.** `PlanHybridCpuMoe` measures free memory, estimates the device weights (`EstimateDeviceWeightBytes`; this host widens the shared expert to F32, which the estimate counts at
  4 bytes, the qwen4exp host keeps it quantized) and admits what stays on the device against it plus the reserve (512 MiB default), an F16 KV cache for `--ctx-size` and the streaming rings. `off` and "no options" are admitted too:
  a model that does not fit is refused with a `DeviceMemoryAdmissionException` naming the host, never spilled by WDDM.
- **No F32 copy of the token table.** A block-quantized (Q4_K / Q6_K ...) token embedding dequantizes only the looked-up rows (`Q4EmbedRows`, as Qwen4-Exp). The old whole-table expansion cost 2 GiB at a 248k vocabulary and was
  refused by default (`EnsureQuantExpansionAllowed`), so a Q4_K-embedding checkpoint did not load on CUDA at all.
- **Runtime LoRA** with experts on the CPU leg: the leg adds the expert deltas from the adapter (`CudaMoeHostExperts`, mutants `DropDown` / `HalfScale` / `WrongExpert`); the other sites stay on the device.
- **Banks must be quantized** (F32 banks, synthetic checkpoints only, are refused by name). Streaming adds the F16 narrowing of the CPU part of a split layer (`AddCpuPart`, the design of #1202).
- **Tests** (`[Trait("Category", "GPU")]`): `CudaQwen35MoeOffloadTests` (quantized `qwen35moe` fixture, `Qwen35MoeOffloadGguf`: Q8_0 layer 0, Q4_K / Q5_K elsewhere, so two bank layouts; offload vs resident vs the CPU oracle, stream on / off,
  streamed counters, the all-GPU split is bit-identical to resident, LoRA on the CPU leg + 3 mutants), `Qwen35MoeOffloadPlanningTests` and `MoePartialAssignmentTests` (no GPU), `CudaQwen35MoeRealModelTests` (Hcompany Holo4-35B-A3B Q4_K_M, `DOTLLM_HOLO4_35B_GGUF`, oracle in `DOTLLM_QWEN4_35B_ORACLE_DIR`).

## Qwen4-Exp (Qwen3.8-Flash-Next) CUDA host (#2168)

**Status: verified on an RTX 3060 (framework, 2026-12-05).** `CudaQwen4ExpParityTests` (34/34, incl. both precision arms of every fixture, the released UD-Q4_K_M weight mix and the 35B-shaped fixture), `CudaQwen4ExpLoraTests`, `CudaQwen4ExpSelectKernelTests`, the host mutants and the GPU-only kernel mutants below. Measured bounds are in the test sources; the PR (#2180) carries the tables.

**Design.** Qwen4-Exp is a Qwen3.5-style Gated-DeltaNet / attention + MoE hybrid whose differences are the 4-stream gated residual (it replaces every pre-norm and residual add), a sigmoid GDN output gate, the QSA indexer and the n-gram (PLE) branch. The host is `CudaQwen3MoeHybridTransformerModel` in "Q4 mode" (`CudaQwen3MoeHybridTransformerModel.Qwen4Exp.cs`), the same composition the Vulkan host uses; `CudaModelLoader.CreateFromGguf` returns it for `Architecture.Qwen4Exp`. Reused unchanged: the GDN conv / scan kernels, the quantized GEMM paths, the grouped MoE GEMV, the F16 K/V storage and KV handle, the recurrent checkpoint and the LoRA hook. New: `native/kernels/qwen4exp.cu`.

| Stage | Kernel / path | CPU reference |
|---|---|---|
| Residual broadcast | `q4e_broadcast_{bf16,f32}` | `Qwen4ExpGatedResidual.Broadcast` |
| Gated-residual read | `q4e_group_rmsnorm`, down GEMM, `q4e_activate_low_rank`, up GEMM, `q4e_mix_and_mean`, inject GEMM, `q4e_inject_gains` | `GroupRmsNorm`, `ActivateLowRank`, `MixAndMean`, `InjectGains` |
| Gated-residual write | `q4e_write_{bf16,f32}` | `Write` |
| Indexer append | `q4e_idx_pool_{f16,f32}` (blocks completed in the chunk), `q4e_idx_tail_{f16,f32}` (new partial block) | `Qwen4ExpIndexerCache.Append` |
| Block selection | `q4e_idx_score_*` then `q4e_qsa_select_*` (32-step bitwise k-th-largest search, ties to the lowest index, ascending output) | `Qwen4ExpQsa.SelectBlocks` |
| Attention | `q4e_qsa_attention` (`q4e_qsa_attention_q8` on the opt-in Q8_0 cache, #2254): dense while the visible block count fits the budget, else selected blocks plus the partial tail; K/V read straight from the F16 (or Q8_0) cache; on the F16 cache, 1-15 rows on head_dim 256 use the GQA-grouped `q4e_qsa_attention_gqa` + `q4e_qsa_merge` (#2239, `DOTLLM_CUDA_QSA_GQA=0` opts out; a Q8_0 cache always keeps the per-head Q8_0 gather); on a TurboQuant cache (#2299) tq4 / tq8 at head_dim 64 / 256 use `q4e_qsa_attention_gqa_tq{4,8}_d{64,256}` (one block per (row, KV head, channel slice), each K / V vector decoded once per KV head for all its query heads, online softmax, F32 output, 1 slice for prefill chunks / 4 for 2-15 rows / 8 for one row; RTX 3060 kernel time at the real geometry 3.8-8x under the scalar `q4e_qsa_attention_tq`, which stays the reference and fallback) | `Qwen4ExpQsa.BuildKeyList` + `AttendKeys` |
| n-gram (PLE) layer | host: the residual round-trips through `Qwen4ExpPleBranch.Apply` (bit-identical to the CPU host); the table stays in the host mapping and never enters device memory | `Qwen4ExpPleBranch` |
| Q/gate split | `q4e_split_qgate` | the per-head copies of `Qwen4ExpQsaLayer.Forward` |

**Precision (CLAUDE.md rules 1 and 2).** This host's own persistent tensors are narrow by default (`DOTLLM_Q4E_CUDA_PRECISION=compact`): the 4-stream residual is BF16 (F32 accumulation in registers, one rounding per write), the indexer's pooled keys, partial-block tail and scores are F16. `reference` stores both as F32 and exists as the parity arm and for diagnosis (reference comparisons are the rule's standing exception). **This host adds no F32 store in the compact arm.** The per-chunk projection scratch (gated-residual group-norm output and mix `2 x rows x streams x hidden`, the low-rank buffer, the write gains, the indexer q / k rows) is F16: `Q4Gemm` reads and writes F16 directly (the hybrid's quantized GEMMs stage to F16 internally anyway, so this only drops the edge conversions), the indexer query is normed and roped in place in F16 (`q4e_idx_qprep_f16`), and the n-gram layer round-trips the BF16 residual through the host with the device's own conversions (no F32 device staging). At 512 rows, 4 streams, hidden 2048, low rank 256 and an indexer of 4 x 128 that is about 17 MiB instead of 34 MiB. Measured on the RTX 3060: KL against the CPU oracle unchanged within noise (compact e512-f32 prefill 4.99e-5 vs 4.91e-5 before; tiny-f32 3.69e-4 vs 3.73e-4). **8-bit was evaluated first** (`Q4FakeQ8Scratch`, a q8_0 round-trip of every scratch buffer after it is written): KL moved by less than the run-to-run spread (e.g. ud-q4km-mix prefill 1.33e-3 vs 1.40e-3 F16, kq256-kquant 2.79e-4 vs 2.36e-4), so 8-bit storage would be accurate enough, but no kernel consumes q8 activations on the prefill path (dequant + HGEMM takes F16; MMQ already quantizes its F16 input to Q8_1 at decode) and the saving would be about 8 MiB of transient per-chunk scratch; F16 stays. The reference arm keeps F32 everywhere (parity / diagnosis only). Still F32: the n-gram layer's host round trip widens the BF16 residual rows into a host `float[]` (`tc x streams x hidden x 4 B`, 16 MiB at 512 rows) because the CPU op `Qwen4ExpPleBranch.Apply` works on F32 spans (pending sign-off under rule 1; a BF16 entry into that op would remove it). The per-attention-layer uncached K/V scratch of an uncached forward is F16. Inherited from the composed hybrid host, listed because they are F32 or expanded: its own activation scratch (#1138), the router (F32), the per-projection F16 weight-dequant scratch on prefill GEMMs (bounded, admitted against free VRAM, #495), GDN state (F32, the recurrent-state exemption). The shared expert is **not** widened at load (#2184): it stays in its file quantization and is read in place at T=1; shared-expert prefill (T>1) still goes through the #495 F16 weight-dequant scratch, so it is read in place only at decode. The CPU expert leg (`CudaMoeHostExperts`) also keeps one pinned F32 host staging buffer (`2 x rows x hidden + rows x topK` floats, about 8 MiB at 512 rows, grown by doubling) and uploads the routed rows as F32 (`rows x hidden x 4 B`); both are tracked under #1107. The embedding table is **not** widened (the hybrid host's F32 copy of a K-quant table is skipped: only the looked-up rows are dequantized). K/V stay F16 by default; Q8_0 K/V was evaluated in #2254 and is an opt-in (see below).

**Chunk size (#2292).** A forward runs chunk by chunk. `DOTLLM_Q4E_CUDA_CHUNK` pins the rows per chunk (refused if it does not fit: never shrunk, and above 128 rows the streaming rings are not given up for it either). Unset, the first forward longer than 512 rows picks the largest of 2048 / 1024 / 512 / 256 / 128 **by allocating it** (`PrefillScratchPlanner`), not from an estimate. Before any K/V, recurrent, indexer or MTP state moves, the host allocates everything a forward of that shape can touch (`CudaQwen3MoeHybridTransformerModel.Qwen4ExpScratch.cs`): first the buffers that do not depend on the chunk (the expert streaming rings, MTP cells), then every row-dependent one (chunk and sequence buffers, MoE routed scratch, activation staging, n-gram, pooled keys / scores / grouped-QSA partials, projection dequant, CPU-leg staging, MTP rows, adapter temporaries, a one-row LM head). A refusal frees the whole attempt and halves the chunk; below 128 rows the rings are given up (the CPU leg then computes those experts), and only after that is the forward refused, with its sequence unchanged. Every allocation of an attempt goes through `CudaAdmission` at `cuMemAlloc`, so the only margin is the 256 MiB device reserve (`DOTLLM_CUDA_VRAM_RESERVE_MB`). The chunk is logged (`prefill chunk: ...`; a warning under 512). It shrinks afterwards when a later forward needs more (an adapter, an MTP head, a larger context), which is logged too, and it can grow back (#2343, below).

**Growing the chunk back (#2343).** A chunk that steps down because another process held memory for a moment would otherwise stay small until the model is reloaded. It may grow back, one doubling at a time, under these rules, all in `PrefillScratchPlanner.Prepare`: (1) only at the start of a new sequence (the forward starts at position 0); the chunk never changes inside a sequence because of growth, since a different chunk changes the GEMM shapes and with them the last bits of the logits between otherwise identical requests. (2) Only after `GrowAfterForwards` (8) forwards ran without a step-down or a failed attempt. (3) Only when the forward has at least the doubled chunk's rows, so the allocation proves exactly the chunk it will run. (4) The attempt allocates the doubled chunk for real, never at the price of the optional consumers (the streaming rings); a refusal frees the attempt and the forward runs at the current chunk. (5) Each failed attempt doubles the wait, up to 32 times `GrowAfterForwards`, so a card that stays tight pays for a handful of attempts per hundred sequences and the chunk never oscillates. An explicit `DOTLLM_Q4E_CUDA_CHUNK` is never grown. Growth is logged (`prefill chunk grew back to N rows`). `PrefillScratchPlannerTests` covers recovery after a squeeze and a permanently tight card on a simulated card.

**Load-time proof of the floor chunk (#2357).** Placement decides which experts stay resident before any forward runs, so the automatic placement reserves the context's K/V bytes plus `Q4FloorScratchBytes` next to the 512 MiB reserve: 128 rows x at most 175 KiB per row (scaled by hidden size; the bound `CudaQwen4ExpScratchBytesTests` pins from live allocations after the stage arena of #2349), plus the F16 dequant scratch of the file's widest non-routed projection, plus a 25 % margin and 32 MiB (119 MiB on the 35B Q4_K_M; `CudaQwen4ExpLoadProofTests` checks it stays at least 1.5x above the live allocations at 128 rows). After the weights, K/V and every other load-time allocation are placed (not for an Edge0 pack), the host runs `ProveMinimumForward`: it allocates the floor-chunk forward scratch, 128 rows with the K/V for the load's context held, and frees it. A card that cannot hold it refuses the load with a message naming `--n-cpu-moe N` / `--cpu-moe` / `--ctx-size`, instead of throwing `DeviceMemoryAdmissionException` from the first long prompt. Tests: `CudaQwen4ExpLoadProofTests`.

Between forwards the scratch is the lowest-priority consumer: K/V growth, a checkpoint, an MTP head or an adapter that is refused makes it yield, and the next forward re-allocates what fits. An all-rows head (perplexity) never shrinks the chunk: its tile steps down on its own, 128 / 64 / 32 / 16 rows and then one row at a time through the in-place GEMV. The multi-row tiles still dequantise the head to F16 (bounded, admitted, counted by `LmHeadDequantTiles`; rule 2 gap #1099 / #495); a prompt's last-row head is the one-row in-place path and expands nothing.

**Adding a buffer to this host:** a row-sized buffer that lives only inside one stage of a layer (gated-residual mixer, n-gram branch, GDN, QSA, routed experts, shared expert, MTP front) goes in the stage arena (`Q4StageArena.Build`): declare its stage and the first and last step it is live in, and it is placed over buffers it is never live with. Anything that outlives its stage (residual streams, `HiddenState` / `NormOutput`, K/V and activation staging, the CPU leg's pinned memory) stays a buffer of its own, allocated in `EnsureQ4Fixed` or `EnsureQ4Rows`. One that is missing shows up in `Q4LateAllocations` (allocations after the preparation, logged once), which `CudaQwen4ExpScratchTests` requires to be zero across K/V formats, MTP, the CPU leg and adapters. `PrefillScratchPlannerTests` covers the step-down logic on a simulated card without a GPU. `CudaQwen4ExpArenaTests` runs every sharing level against separate memory with the arena filled with NaN at each stage boundary and requires bit-identical logits (K/V f16 / q8_0 / tq4, MTP drafts, the CPU leg, an adapter, a restored checkpoint, the reference precision); its mutants (a value kept across a stage, a fused buffer declared dead before its split, the down output one row off its input) must change the logits. The arena's buffers are still F32 (tracked under #1107); 4096 rows is not offered.

**Stage arena (#2349).** Row scratch per chunk at the Qwen4-35B-A3B widths, measured from the device allocations (`CudaQwen4ExpScratchBytesTests`, 2048 vs 1024 rows), KiB per row:

| sharing | KiB/row | 2048 rows |
|---|---:|---:|
| none (before #2349) | 565.2 | 1169 MiB |
| routed experts over the token mixers | 389.0 | 817 MiB |
| + GDN over QSA | 351.7 | 742 MiB |
| + every stage | 237.2 | 513 MiB |
| + within a stage, by step (default) | 157.2 | 353 MiB |

The real model adds about 1 KiB per row of router logits and 4 KiB per streamed expert layout. The chunk-decision log line reports free MiB before and after the expert rings, with the chunk's scratch, and the arena's KiB per row.

**Routed-expert int8 MMQ (#2292).** Prefill GEMMs over the routed experts of a MoE layer (Q4_K / Q5_K / Q6_K / IQ4_XS banks, 2 or more rows per expert) read the packed blocks in place: `moe_mmq_kquant.cu` quantizes the activations to q8_1 once and runs a grouped int8 tile (mma.sync on sm_80+, a dp4a fallback elsewhere; the two are bit-identical, `CudaMoeMmqKernelTests`). Before this, every projection widened its whole expert bank to an F16 scratch first, which violated the no-expansion rule (CLAUDE.md, #495). The widen path remains as the bounded fallback when an expert has more rows than the MMQ scratch holds (checked up front in `CanMmq`, before any launch) and for one-row experts at the edge of a group. `DOTLLM_CUDA_MOE_MMQ=0` forces the fallback (A/B). RTX 3060, Qwen4-35B-A3B UD-Q4_K_M, 27 CPU-expert layers: pp2048 +10-13 %, KL vs llama.cpp CPU 0.0251 (gate 0.0389).

**GPU/CPU expert split (#2270).** In a CPU-expert layer each prefill chunk streams part of its experts to the GPU and computes the rest on the CPU. The two legs do not round alike, so an expert that changes sides changes the last bits of the logits. `DOTLLM_CUDA_MOE_SPLIT` selects where the split's costs come from:

| value | costs | repeatability | pp2048 on the RTX 3060 (Qwen4-35B-A3B, 27 CPU-expert layers, 4 repeats) |
|---|---|---|---|
| `frozen` (default, user decision 2026-12-13) | measured over the first 8 prefill-sized CPU legs, then held | same prompt, same logits within a process once calibrated | 173 tok/s |
| `adaptive` | measured for the life of the process | logits can differ run to run | 176 tok/s |
| `fixed` | constants | the split does not depend on timing, in any process | 137 tok/s |

With `frozen`, the prompt that calibrates can differ from its repeat, and another process calibrates again and can settle on another split. Measured on the real 35B (RTX 3060, 2026-12-13): 0 of 248,320 last-row logits differ between repeats within a process; across processes, six `frozen` runs gave six different results and two `fixed` runs gave identical ones. Use `fixed` when output must repeat across restarts.

**Which experts go to the GPU (`DOTLLM_CUDA_MOE_SPLIT_ORDER`, #2292).** The split above decides how many experts a CPU-expert layer streams per prefill chunk; the order decides which. `rows` (default): the experts already prefetched stay on the GPU, then the experts with the most routed rows are added while `max(link time, CPU time)` strictly improves (a streamed expert costs one link time whatever its load, and saves CPU time in proportion to its rows; ties go to the lower id). `id`: the old id prefix `[0, split)`, which sends cold experts over the link while hot ones stay on the CPU. The order is a pure function of the routing and the cost constants, so with `fixed` it repeats across processes (the last-row logits hash was identical in 2 of 2 processes for each order); alone it does not make `frozen` deterministic. Measured on the RTX 3060 (Qwen4-35B-A3B, 27 CPU-expert layers, `fixed`, ABAB, steady-state prefill of 2048 rows): `rows` 401-406 tok/s, `id` 229-253 tok/s; KL against the llama.cpp CPU oracle 0.0252 (`rows`) and 0.0236 (`id`), gate 0.0389. An unknown value of the variable warns on stderr and uses `rows`. `DOTLLM_CUDA_MOE_STREAM_PAGEABLE=1` streams from pageable memory when page-locking fails (ZLUDA and correctness tests only: synchronous copies).

**Scratch per forward chunk** (rows per chunk as above): residual `rows x streams x hidden x 2 B`, the stage arena (above), plus the indexer scores `rows x visible blocks x 2 B` capped at 64 MiB per attention step.

**Q8_0 K/V (opt-in, `DOTLLM_CUDA_QWEN4EXP_KV=q8_0`, #2254; F16 stays the default).** Precision rule 1 evaluation of a format below F16 for the QSA layers' K/V, mirroring the Vulkan host (`DOTLLM_VK_QWEN4EXP_KV=q8_0`, #2271). Rows are ggml Q8_0 blocks (34 bytes per 32 elements: an F16 scale = amax / 127, then 32 int8, round half away from zero; the Vulkan blocks carry an F32 scale, 36 bytes). `q4e_quant_q8_kv` quantises the F32 projections straight into the cache (no F16 intermediate; one warp per block); `q4e_qsa_attention_q8` is the gather kernel with the K/V loads dequantising in registers, so no widened copy exists anywhere (rule 2): dense and sparse (indexer-selected) rows share it, and the uncached-window scratch slabs are Q8_0 too. Like Vulkan, a chunk attends its own rows after quantisation (the CPU engine cache attends the current chunk at full precision and quantises only older rows). Per token over the 10 QSA layers of Qwen4-35B-A3B (2 KV heads x 256 x K,V): **20,480 B at F16, 10,880 B at Q8_0 (46.9 % fewer)**. The shipped value is read once at load (`Q4eKvQ8FromEnvironment`; anything but `f16` / `q8_0` is refused by name); `--n-cpu-moe auto` plans its KV reserve with the selected format. The CLI `--cache-type-k/-v` flags are not wired to this host (it owns its KV; only the env var selects the format). Tests: `CudaQwen4ExpQ8KvTests` (quantiser vs a managed ggml reference, bit exact; attention vs a double-precision reference over the dequantised rows, dense and sparse; whole-model tracking of the CPU Q8_0 cache) and `CudaQwen4Exp35BKvFormatTests` (real-model KL and speed, both formats in one process). Kernel mutants, all test seams (`Q4Mutant`): truncate instead of round (`Q8Truncate`, killed by the byte comparison), the neighbour block's scale (`Q8WrongScaleIndex`) and V dequantised with K's scale (`Q8VReadsKScale`), both killed by the attention comparison.
**Decision (user, 2026-12-06): F16 stays the default; q8_0 is opt-in** via `DOTLLM_CUDA_QWEN4EXP_KV=q8_0`, meant for long context on a 12 GB card, where the 9.6 KB/token saved is what buys context (about 80 MB at 8K, 600 MB at 64K). Measured on the RTX 3060 (real Qwen4-35B-A3B UD-Q4_K_M, 27 CPU-expert layers, F16 and Q8_0 in one process, KL against the llama.cpp CPU oracle, gate 0.0389):

| arm | wiki-c256 KL (max, top-1) | 8K chunk KL (max, top-1) | decode@512 tok/s | decode@8K tok/s | pp512 tok/s | K/V B/token |
|---|---:|---:|---:|---:|---:|---:|
| f16 | 0.02290 (0.741, 93.3 %) | 0.01866 (1.169, 94.2 %) | 2.43 | 3.66 | 71.2 | 20,480 |
| q8_0 | 0.02565 (1.557, 92.4 %) | 0.01854 (1.562, 94.4 %) | 3.45 | 3.81 | 58.0 | 10,880 |

q8_0's mean KL is within the ~0.02 noise floor of F16 (max KL is higher: a few worse tokens, not a mean shift). Speed is 2 repetitions on a CPU-expert-bound host: decode is neutral, prefill pp512 about 0.8x with q8_0.

**Paged K/V (CUDA qwen4exp, #2299 S2).** The QSA K/V (and a TurboQuant cache's per-vector norms) live in pages of 1,024 positions, allocated when a forward first reaches them and admitted against free device memory one page at a time (`DeviceMemoryAdmissionException` from the forward, naming the page and its bytes, with the sequence untouched; never a spill). There is no whole-window allocation, so growing a handle (`TryGrowTo`) costs a page table (8 B per page per kind per layer) and there is no old+new double peak. The gather kernels index through the table (`pages[key >> shift] + (key & mask) * rowElems`, `native/kernels/qwen4exp_pages.cuh`), one addressing path for F16, Q8_0 and TurboQuant, grouped and scalar. Bytes per 1,024-position page over the 10 QSA layers (K+V, 2 KV heads, head dim 256): F16 20.0 MiB, Q8_0 10.6 MiB, tq8 10.1 MiB, tq4 5.1 MiB (each TurboQuant code page carries 4 guard bytes). `DOTLLM_Q4E_CUDA_KV_PAGE=0` selects the contiguous layout (one page covering the window: the reference arm and the fallback); another value sets the page size in positions. The MTP head's cells are a separate store (`CudaQwen4ExpMtpState`, own dense-window kernels) and are not paged here. Tests: `CudaQwen4ExpPagedKvTests` (16-position pages against the contiguous layout: bit-identical logits for f16 / q8_0 / tq4 / tq8 through chunked prefill, decode, a rollback across a page edge and lazy growth; the kernels over separate page allocations; mutants: page index one position late, norms not carried to a new page, admission charging F16 bytes for a TurboQuant page).

**VRAM (12 GB RTX 3060).** Resident per component: raw quantized weights (attention / GDN / gated-residual projections, token embedding and tied head, the shared expert in its file quantization, and the routed-expert banks of every layer not on the CPU leg), the F32 router (F32 in the file), F16 K/V (`2 x attention layers x context x kv_heads x head_dim x 2 B`), indexer pooled keys (`context / block x indexer_dim x 2 B` per QSA layer, grown on demand) and tails, GDN state, and the scratch above. `CudaQwen4ExpParityTests.VramBreakdown_IsReported` prints the measured bytes.

**Routed experts on the CPU leg (#2184).** `--cpu-moe` / `--n-cpu-moe N` / `auto` (`MoeOffloadOptions`, as for the dense MoE host and Nemotron-H). The plan is made before any upload from the measured free memory: explicit counts win; `auto` keeps the fewest leading layers' experts on the CPU that make the device weights + the reserve (512 MiB default) + an F16 KV cache for the served context (attention layers only; `--ctx-size`, default 4096) + one streaming ring per bank layout fit, and refuses (`DeviceMemoryAdmissionException`) rather than spills when even that does not fit; the admission check runs in every mode, `--moe-offload off` included, before any allocation. A CPU-expert layer keeps its banks in the mmap'd GGUF (no device, pinned or host copy) and runs on `CudaMoeHostExperts` (#1187); multi-token calls stream part of its experts through `CudaMoeExpertStream` (#1202), one ring per bank layout over one shared page-locked registration made of merged per-bank address runs, not one envelope from the lowest to the highest bank (the released UD-Q4_K_M mixes IQ4_XS / Q4_K / Q5_K gate+up and Q5_K / Q6_K down across layers). F32 routed banks (synthetic checkpoints only) are refused on the CPU leg by name. LoRA expert deltas run on the CPU leg. On the RTX 3060 the released Qwen4-35B-A3B UD-Q4_K_M (33.5 GB) loads with 27 of 40 layers' experts on the CPU (~12.1 GiB read from the mapping, ~9.4 GiB device weights). `Q4StageProfile` (a split-submit stage timer, null in production) and `CudaQwen4Exp35BRealModelTests.Cuda_DecodeStageProfile_IsReported` show where a decode token goes; tests: `CudaQwen4ExpMoeOffloadTests`, `CudaQwen4ExpLoraTests.AllSites_WithCpuExpertLayers_MatchResidentCuda`, `CudaQwen4Exp35BRealModelTests`.

**Refusals (by name, no silent fallback).** Edge0 skeleton / strata pack is supported since #2183 (see below; its MTP head is refused, #2274), hidden-state taps, MTP speculation under a LoRA adapter (the MTP head itself attaches since #2185: see [SPECULATIVE.md](SPECULATIVE.md#qwen4exp-mtp-head-on-cuda-issue-2185); a stale PTX without the head kernels refuses by name through `IMtpHeadUnavailable`), an uncached forward that does not start at position 0, and a forward whose start position disagrees with the indexer after a KV rollback without `RestoreRecurrentState`. A forward at position 0 resets the model-owned GDN, conv, indexer and n-gram state whether or not a KV handle is passed (the CPU Qwen4Exp host does the same, #1789). `ForwardBatch` is the per-request loop against the one model-owned state.

**Speculation.** `CheckpointRecurrentState` / `RestoreRecurrentState` cover the GDN state, every indexer's partial-block tail and count, and every n-gram state (pooled rows need no copy: a completed block is rewritten from the restored tail), so a rejected draft rolls back completely.

**Tests (for the RTX 3060 runner, all `[Trait("Category", "GPU")]`, skipped without a device or without `qwen4exp.ptx`).** Filters: `FullyQualifiedName~CudaQwen4ExpParityTests`, `FullyQualifiedName~CudaQwen4ExpLoraTests`. Fixtures are generated into the temp directory (`Qwen4ExpRandomGguf`, `Qwen4ExpTinyGguf` + `tiny_model.json`); no downloads. Environment: `DOTLLM_Q4E_CUDA_PRECISION` (`compact` | `reference`; the parity tests construct both arms explicitly), `DOTLLM_Q4E_CUDA_CHUNK`, `DOTLLM_LORA_TMP`. Bounds are measured (RTX 3060; quantized fixtures carry their own, looser bounds: the CUDA paths quantize activations differently from the CPU oracle). Kernel mutants (edit, rebuild PTX, expect the named tests to fail; all run on the RTX 3060): in `q4e_idx_pool_impl` drop the `* gamma[c]` -> `SparseQsa_MatchesCpuSparse_AndNotDense` (killed); in `q4e_mix_and_mean` replace the `1/S` by `1` -> `PrefillThenDecode_MatchesCpuOracle` (killed); in `q4e_qsa_attention` index the tail at `nb * bs + i` -> the sparse test (killed); in `q4e_qsa_select_impl` break the tie rule (`>= cand` to `> cand`) -> **survives every model test** (random scores never tie), so `CudaQwen4ExpSelectKernelTests` feeds crafted tied rows to the kernel directly; in `q4e_idx_qprep_f16` drop the gamma -> the compact arm of the sparse test. `CompactScratch_IsF16_HalfTheReferenceBytes_AndTimingIsReported` guards the F16 scratch (mutant: `ScratchBytesPerElement => sizeof(float)`).

### Edge0 (strata pack, latent MoE) on this host (#2183)

`CudaModelLoader` no longer refuses an Edge0 skeleton: it opens the pack and the FP8 n-gram file beside it (`Edge0Model.OpenSiblings`) and the model owns both. Code: `CudaQwen3MoeHybridTransformerModel.Edge0.cs`; the host-side math is `Edge0LatentMoe.RouteTokens` / `RunRoutedExperts` (the CPU model's own kernels).

**Placement (routed experts are never on the GPU: 40 GB of records for 48 layers).** Per layer: the BF16 router and the Q3_K gate/up + IQ4_NL down records are read in place from the mappings on the host; **D and U (Q8_0, 78 MB per layer) are device-resident** and read by the host's quantized GEMMs (single-row decode in place; prefill through the existing bounded F16 weight-dequant scratch, #495). Between D and U the host applies the column scale `1/s` and sums the weighted expert outputs per group. Only latent rows cross the link (`tokens x used groups x 1792 x 2 B` down and the same up per layer, about 28 KB each way at one token), instead of streaming 10 x 1.63 MB of records per layer per token. Layers whose D / U do not fit run the whole latent MoE on the host (`--n-cpu-moe N`, `--cpu-moe`, or auto, planned by `PlanEdge0` from the measured free memory: trunk without the router + D/U + reserve + KV); what still does not fit is refused before the first allocation, never spilled. The shared expert and everything else is the stock Qwen4-Exp path.

**Precision.** No F32 store on the link: the block input is narrowed to F16 on the device and crosses as `2 T H` bytes, the host-tier result returns as F16 (`2 T H` bytes) and is widened in registers by `moe_add_f16_f32` (before: `8 T H` bytes per layer as F32 both ways; now `4 T H`, i.e. 20,480 B to 10,240 B per token per layer at H = 2560). The host widens one 64-token chunk at a time into a bounded F32 scratch for the CPU kernels. F16 rather than BF16 because the existing device convert kernels are F16 and it keeps 3 more mantissa bits (BF16 measured no better on the synthetic fixture); a value past the F16 range is refused by name with the layer. No F32 router (read BF16 in place); the D output, the group sums and the U output are F16 device scratch; the group sum is range-checked (an F16 overflow is an error naming layer and group, not infinity). Expansion (rule 2 fallback): device-tier prefill D/U GEMMs (rows > 1) dequantize the Q8_0 matrix to the inherited #495 F16 scratch, one matrix at a time, grow-only: 1792 x 2560 x 2 B = 9,175,040 B (8.75 MiB) of device memory in total, re-dequantized per GEMM (up to G D plus G U per layer per prefill chunk); single-row decode reads the blocks in place. A Q4_0 latent file is refused.

**Not implemented (follow-ups).** A CUDA Q3_K / IQ4_NL GEMV reading the records on the device with a streaming ring (CUDA has no packed Q3_K matmul); runtime LoRA on routed experts and the router (refused by name, #2260; attention / GDN / shared-expert sites still apply); the Edge0 MTP draft head (#2274: `CanAttachMtpHead` is false and `MtpHeadUnavailableReason` / `AttachMtpHead` refuse Edge0 by name, because the head's routed MoE has no pack layer on this host). Any D/U group count works (Vulkan needs 8).

**Verification (RTX 3060, framework, synthetic Edge0 folder `Edge0ModelRig`: hidden 64, 4 layers, 16 experts, top-4, latent 256, 3 groups, column scale in [0.4, 2.5]).** Mutants (wrong D group, wrong U group, dropped column scale, interchanged group sums) move the logits by relL2 0.89 .. 1.18 against a healthy 0.05 .. 0.06; the wrong-tier mutant is caught by the per-layer tier counters. Tables are in the PR.

## Liquid LFM3 CUDA host (#2169)

**Status: verified on an RTX 3060 on synthetic fixtures (PR #2191 head 92f7e1788): `CudaLfm3ParityTests` 24/24, `CudaLfm3LoraTests` 40/40.** Written on the Strix Halo dev host (nvcc 12.8.93 and MSVC 14.44 compile `lfm3.cu` to PTX there). No real-weight run and no throughput numbers yet (#2189); tests added after that head await a 3060 run.

`CudaLfm3TransformerModel` (`CudaModelLoader.CreateFromGguf` routes `Architecture.Lfm3` to it). Per layer two residual sub-layers with sandwich norms: `x += post_operator_norm(mixer(operator_norm(x)))`, `x += post_ffn_norm(SwiGLU(ffn_norm(x)))`. The mixer is the gated short convolution (the existing `lfm2_shortconv_f32` kernel: `L_cache` 7, B | C | X projection), a sliding-window GQA layer (window 256, theta 1e4, every pair rotates) or a global GQA layer (theta 1e6, `rope_freqs.weight` leaves only the first pairs rotating); both attention flavours apply per-head QK RMS norm, NeoX RoPE (`LaunchRoPEF32` with the CPU model's inverse-frequency tables, the zero tail being the identity) and the per-head sigmoid gate. The CPU model supplies the weight views and RoPE tables (as the Vulkan host does) and is the oracle.

| Stage | Kernel / path |
|---|---|
| Short conv | `lfm2_shortconv_f32` (lfm2.ptx), conv state `[(L_cache - 1), hidden]` F32 per conv layer (recurrent-state exemption; precision tracked in #1571) |
| Attention | `lfm3_attention_f16kv` (lfm3.ptx): one (row, head) per block, one warp per key, online softmax in registers (no score array, so a global layer's context is bounded by the cache), K/V read in place from the F16 cache, sliding window as the key range, per-head sigmoid gate as the epilogue |
| Projections | F32: cuBLAS; F16 decode: cuBLAS GEMV; Q4_0: packed Q8_1 kernels (lfm2.ptx); Q8_0 / K-quants / IQ4 at decode: the packed GEMV kernels; prefill of a type with no packed multi-row kernel, and **every BF16 projection at prefill and at decode** (BF16 has no packed GEMV on CUDA): bounded F16 weight-tile dequant + HGEMM, per call. That tile is the only expansion: admitted against free VRAM, grown only, **logged once per growth with its byte cost**; the largest is the tied head (vocab x hidden x 2 B, about 256 MiB on the 1.7B model, i.e. 65536 x 2048 x 2 B). BF16 is a real LFM3 format, so a BF16 model pays this dequant for every token until a BF16 GEMV exists (follow-up #2189) |
| Embedding | F32 / F16 / Q8_0 / Q4_0 lookup kernels; any other type: only the looked-up rows are dequantized (no widened copy of the table) |

**Precision.** K/V are F16 (full history for sliding layers as on CPU, so a position rollback is valid); q8_0 K/V was not evaluated here (follow-up). Activations are F32 scratch (#1138), chunked at 512 rows (`DOTLLM_LFM3_CUDA_CHUNK`); the F16 weight-tile scratch above is the only expansion.

**#2032 (rejected drafts corrupt recurrent state).** The host reports `SupportsRecurrentStateCheckpoint`: `CheckpointRecurrentState` copies every conv layer's state (13 layers x 6 rows x 2048 x 4 B = 624 KiB on the 1.7B model; the synthetic fixture: 7 x 3 x 64 x 4 B) and `RestoreRecurrentState` puts it back; the attention history rolls back by position (`CudaHybridKvCacheHandle.Rollback`). `SpeculationSupport.TargetBlocker` is therefore null for this host. CPU and Vulkan LFM3 still have the defect (#2032 stays open for them). `CudaLfm3ParityTests.CheckpointRestore_RollsBackTheConvState_AndTheControlWithoutItDoesNot` shows both halves: bit-identical replay with the restore, a different replay without it.

**VRAM (12 GB RTX 3060), LFM3-1.7B (24 layers: 13 conv, 5 sliding, 6 global; hidden 2048, FFN 7680, 16/4 heads, head_dim 128, vocab 65536).** Weights are resident raw blocks, about the GGUF file size (a few GB; check the file; the tied embedding is counted once). F16 K/V: `11 attention layers x 4 x 128 x 2 x 2 B = 22 KiB per token` (2.7 GiB at 128k tokens; sliding layers keep full history, bounded KV is #1571). Conv state: 13 x 6 x 2048 x 4 B = 624 KiB (also the size of one checkpoint). F32 activation scratch at 512 rows: hidden / residual / norm 3 x 4 MiB, conv projection 12 MiB, FFN gate + up 2 x 15 MiB, q / attention / mix about 14 MiB: about 70 MiB, plus 256 KiB of logits per requested row (vocab 65536). A Q8_0 or BF16 1.7B model therefore fits 12 GB with room for the long contexts above; the exact figures are what the runner prints. `CudaLfm3ParityTests.VramBreakdown_IsReported` prints the measured bytes of the synthetic model on the runner.

**LoRA (#2169, epic #2143): verified on an RTX 3060 at 92f7e1788 (`CudaLfm3LoraTests` 40/40).** `SupportsRuntimeLora` is true; the host applies all ten sites of the shared contract `Lfm3LoraSites` (conv `in_proj` / `out_proj`; attention `q_proj` / `k_proj` / `v_proj` before QK-norm and RoPE, `attn_gate`, `o_proj`; dense `gate_proj` / `up_proj` before SwiGLU and `down_proj`) in `CudaLfm3TransformerModel.Lora.cs`. Admission is `Lfm3LoraSites.Validate` (whole adapter, by name, before any device work) in `RequireAdapterAcceptable` and every adapter-carrying `Forward`/`ForwardBatch`. The delta is the fused `lora_delta_f16.cu` pair (F16 factors read directly, F32 accumulate; this host's activations are F32 scratch so no F16-activation entry point is needed and the kernel file is untouched, no PTX changed), any rank, stage-1 `tmp` BF16 by default and F32 with `DOTLLM_LORA_TMP=f32` (docs/PRECISION.md E22, #2126; on the RTX 3060 the BF16 default puts CUDA-vs-CPU-runtime at relL2 3e-3 to 7e-3, so the tight parity tests pin F32). The gate delta is added to the gate logits and the attention kernel applies the sigmoid. A null adapter, or a site whose own scale is 0, launches no delta, so the base kernels run exactly. The conv state (model-owned) and the K/V handle are bound to their adapter with `LoraOwnership` (a checkpoint carries its owner); `ForwardBatch` carries each request's adapter. Factors are staged as F16 admitted against free VRAM (`2 * rank * (in + out)` bytes per site); a factor outside the F16 range is refused at staging and the previous adapter stays live. Not expanded: the packed base weights.

**Other refusals.** More than one sequence in a `ForwardBatch` (one model-owned recurrent state, as the LFM2 host), an uncached forward not starting at position 0, MTP and drafters (LFM3 has none), hidden-state taps. A forward at position 0 resets the conv state with or without a KV handle.

**Tests (for the RTX 3060 runner, `[Trait("Category", "GPU")]`).** `DotLLM.Tests.Unit.Cuda.CudaLfm3ParityTests`: `PrefillThenDecode_MatchesCpuOracle` (F32, F16, BF16, Q8_0, Q4_0 weights), `ChunkedForward_EqualsSingleChunk`, `SplitPrefill_EqualsSingleShot`, `UncachedWindow_EqualsCached`, `PositionZero_ResetsTheConvState`, `CheckpointRestore_RollsBackTheConvState_AndTheControlWithoutItDoesNot`, `Mutants_BreakParity` (sliding window ignored, global layers on the local RoPE table, no sandwich post-norms), `ForwardBatch_OneSequenceWorks_SeveralAreRefusedByName`, `VramBreakdown_IsReported`. CPU-only (run anywhere): `DotLLM.Tests.Unit.Models.Lfm3.Lfm3CudaContractTests` (fixture sensitivity by substitution on the CPU oracle, speculation and LoRA contracts). Fixtures are generated (`SyntheticLfm3Gguf`: 12 layers, conv at 0 1 3 5 7 9 11, global attention at 2 6 10, sliding at 4 8, window 8, half of the global pairs rotating); no downloads. Env vars: `DOTLLM_LFM3_CUDA_CHUNK`. Bounds are provisional until measured. GPU-only kernel mutants (edit, rebuild PTX, expect failures): drop `first = pos - window + 1` in `lfm3_attention_f16kv` -> the sliding-layer rows of `PrefillThenDecode_MatchesCpuOracle`; swap `expf(m - mn)` and `expf(s - mn)` -> every attention row; drop the gate multiply -> every attention row. **LoRA tests (runner, GPU-traited, Cuda collection):** `DotLLM.Tests.Unit.Cuda.CudaLfm3LoraTests`: `PerSite_MatchesCpuRuntimeAndMergedWeights` (10 sites x ranks 3 and 17), `AllSites_MatchCpuRuntimeAndMergedWeights` (ranks 1, 5, 48), `Bf16Tmp_StaysCloseToTheF32Default`, `NullAndZeroScaleAdapters_RunTheBaseKernelsExactly`, `AdapterSwitch_AndBaseAfterAdapter_DoNotLeak`, `FailedStaging_LeavesThePreviousAdapterLive`, `OwnershipGuard_RefusesCrossAdapterContinuation`, `ForwardBatch_CarriesTheAdapter_AndRefusesSeveralSequencesByName`, `Mutants_AreCaughtByTheParityCheck` (skip conv / attention / gate / dense, wrong layer, gate delta after the sigmoid, dropped scale; each prints its deviation and passes only when caught). CPU-only, run anywhere: `Lfm3CudaLoraContractTests` (hook-coverage source scan, per-case effect on the CPU oracle, merged-oracle self-check). Bounds are provisional (relL2 3e-3, KL 3e-4 against both the CPU runtime LoRA and the merged weights); the BF16 default is checked only by the loose 2e-2 `Bf16Tmp_StaysCloseToTheF32Default` until the tight check against the CPU BF16 prediction is measured on a 3060, and `RestoreFromDisposedCheckpoint_Throws` guards the conv checkpoint.
