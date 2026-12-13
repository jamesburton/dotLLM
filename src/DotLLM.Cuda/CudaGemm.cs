using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// cuBLAS GEMM/GEMV wrappers for linear projections.
/// Weight matrices are FP16, stored as [outputDim, inputDim] (row-major).
/// Input/output are FP16. FP32 accumulation via cublasGemmEx.
/// Caller converts FP32→FP16 before and FP16→FP32 after as needed.
/// </summary>
public static class CudaGemm
{
    private static readonly float FloatOne = 1.0f;
    private static readonly float FloatZero = 0.0f;

    // G1 toggle: switches the prefill GEMM compute type from CUBLAS_COMPUTE_32F (FP16 inputs, FP32
    // accumulate — throttled to ~half rate on GeForce Ampere) to CUBLAS_COMPUTE_16F (FP16 accumulate —
    // full tensor-core rate). Compute-16F requires half-typed alpha/beta, so the scalar constants differ.
    //
    // DOTLLM_CUDA_GEMM_16F overrides the device-gated default: "1" forces on (any device), "0" forces
    // off. When unset, ConfigureDefault (called at model load) enables it for that model on eligible devices.
    private static readonly string? Gemm16FEnv =
        Environment.GetEnvironmentVariable("DOTLLM_CUDA_GEMM_16F");

    // Forces every handle one way when set: the environment override, or a benchmark / test interleaving
    // 32F and 16F reps in one warmed process (consumer GPUs drift clocks across runs).
    internal static bool? Override16F = Gemm16FEnv switch { "1" => true, "0" => false, _ => null };

    // The cuBLAS handles that accumulate in FP16. Keyed by handle because every model owns one: a process-wide
    // flag let one model's load change the numerics of the models already loaded (#2295). A handle that was
    // never configured accumulates in FP32.
    private static readonly ConcurrentDictionary<nint, bool> Fp16AccumulateHandles = new();

    /// <summary>
    /// Sets the COMPUTE_16F default for the model that owns <paramref name="handle"/>, from device eligibility.
    /// G1 validated FP16 accumulate as quality-safe (decode-mode perplexity ±0.000%, prefill −0.079% on
    /// Llama-3.2-1B Q8_0) and ~1.06–1.22× faster whole-prefill on GeForce Ampere; left off elsewhere
    /// (datacenter Ampere doesn't throttle FP32 accumulate, so there is no win to capture).
    /// </summary>
    /// <param name="handle">The model's cuBLAS handle.</param>
    /// <param name="deviceEligible">True when the model benefits: GeForce Ampere with quantized weights.</param>
    internal static void ConfigureDefault(nint handle, bool deviceEligible)
    {
        if (deviceEligible) Fp16AccumulateHandles[handle] = true;
        else Fp16AccumulateHandles.TryRemove(handle, out _);
    }

    /// <summary>Drops a destroyed handle's setting: cuBLAS can hand the same value out again.</summary>
    /// <param name="handle">The handle being destroyed.</param>
    internal static void Forget(nint handle) => Fp16AccumulateHandles.TryRemove(handle, out _);

    /// <summary>Whether GEMMs on <paramref name="handle"/> accumulate in FP16.</summary>
    /// <param name="handle">A cuBLAS handle.</param>
    /// <returns>True for FP16 accumulation.</returns>
    internal static bool Uses16F(nint handle) => Override16F ?? Fp16AccumulateHandles.ContainsKey(handle);

    /// <summary>
    /// Linear projection: Y_f16[m, n] = X_f16[m, k] × W_f16^T.
    /// FP32 accumulation, or FP16 where <see cref="Uses16F"/> says so for this handle.
    /// </summary>
    /// <param name="handle">cuBLAS handle.</param>
    /// <param name="xF16">FP16 activations, row-major [m, k].</param>
    /// <param name="wF16">FP16 weights, row-major [n, k].</param>
    /// <param name="yF16">FP16 output, row-major [m, n] with row stride <paramref name="ldy"/>.</param>
    /// <param name="m">Rows of X (tokens).</param>
    /// <param name="k">Contraction length.</param>
    /// <param name="n">Rows of W (output features).</param>
    /// <param name="stream">CUDA stream.</param>
    /// <param name="ldy">
    /// Output row stride in elements; <c>0</c> means <paramref name="n"/> (dense). A larger stride
    /// writes a column block of a wider output (issue #1099's row-tiled LM head).
    /// </param>
    public static unsafe void LinearF16(nint handle, nint xF16, nint wF16, nint yF16,
                                          int m, int k, int n, nint stream, int ldy = 0)
    {
        CublasApi.cublasSetStream_v2(handle, stream).ThrowOnCublasError();
        if (ldy == 0) ldy = n;

        if (Uses16F(handle))
        {
            ushort halfOne = 0x3C00, halfZero = 0x0000; // FP16 1.0, 0.0
            CublasApi.cublasGemmEx(
                handle,
                CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N,
                n, m, k,
                (nint)(&halfOne),
                wF16, CublasApi.CUDA_R_16F, k,
                xF16, CublasApi.CUDA_R_16F, k,
                (nint)(&halfZero),
                yF16, CublasApi.CUDA_R_16F, ldy,
                CublasApi.CUBLAS_COMPUTE_16F,
                CublasApi.CUBLAS_GEMM_DEFAULT
            ).ThrowOnCublasError();
            return;
        }

        float alpha = FloatOne;
        float beta = FloatZero;

        CublasApi.cublasGemmEx(
            handle,
            CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N,
            n, m, k,
            (nint)(&alpha),
            wF16, CublasApi.CUDA_R_16F, k,
            xF16, CublasApi.CUDA_R_16F, k,
            (nint)(&beta),
            yF16, CublasApi.CUDA_R_16F, ldy,
            CublasApi.CUBLAS_COMPUTE_32F,
            CublasApi.CUBLAS_GEMM_DEFAULT
        ).ThrowOnCublasError();
    }

    /// <summary>
    /// Linear projection with an FP32 output: Y_f32[m, n] = X_f16[m, k] × W_f16^T, FP32 accumulation
    /// always (never the COMPUTE_16F toggle). For weights whose product only fits in FP32 before a later
    /// rescale: NVFP4's output before its per-tensor <c>X.scale</c> (~1e-4) is ~10^4 times the real value
    /// and overflows FP16 (#1038; llama.cpp's CUDA backend likewise keeps NVFP4 off its FP16 cuBLAS path).
    /// </summary>
    /// <param name="handle">cuBLAS handle.</param>
    /// <param name="xF16">FP16 activations, row-major [m, k].</param>
    /// <param name="wF16">FP16 weights, row-major [n, k].</param>
    /// <param name="yF32">FP32 output, row-major [m, n].</param>
    /// <param name="m">Rows of X (tokens).</param>
    /// <param name="k">Contraction length.</param>
    /// <param name="n">Rows of W (output features).</param>
    /// <param name="stream">CUDA stream.</param>
    /// <param name="ldy">Output row stride in elements; <c>0</c> means <paramref name="n"/> (dense).</param>
    public static unsafe void LinearF16InF32Out(nint handle, nint xF16, nint wF16, nint yF32,
                                                 int m, int k, int n, nint stream, int ldy = 0)
    {
        CublasApi.cublasSetStream_v2(handle, stream).ThrowOnCublasError();
        if (ldy == 0) ldy = n;

        float alpha = FloatOne;
        float beta = FloatZero;

        CublasApi.cublasGemmEx(
            handle,
            CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N,
            n, m, k,
            (nint)(&alpha),
            wF16, CublasApi.CUDA_R_16F, k,
            xF16, CublasApi.CUDA_R_16F, k,
            (nint)(&beta),
            yF32, CublasApi.CUDA_R_32F, ldy,
            CublasApi.CUBLAS_COMPUTE_32F,
            CublasApi.CUBLAS_GEMM_DEFAULT
        ).ThrowOnCublasError();
    }

    /// <summary>
    /// GEMV for single token: y_f16[n] = W_f16[n,k] × x_f16[k].
    /// </summary>
    public static void GemvF16(nint handle, nint wF16, nint xF16, nint yF16,
                                 int n, int k, nint stream)
    {
        LinearF16(handle, xF16, wF16, yF16, 1, k, n, stream);
    }

    /// <summary>
    /// FP32 linear projection: <c>Y_f32[m, n] = X_f32[m, k] × W_f32^T</c> where
    /// <c>W</c> is row-major <c>[n, k]</c>. Uses <c>cublasGemmEx</c> with
    /// <c>CUDA_R_32F</c> + <c>CUBLAS_COMPUTE_32F</c>. Used by the MLA Phase 1
    /// path which keeps the entire attention block in F32 for byte-near-equivalence
    /// with the CPU oracle.
    /// </summary>
    /// <remarks>
    /// Mirrors the layout convention of <see cref="LinearF16"/>: caller-side
    /// math is row-major <c>[m, k] × [n, k]^T = [m, n]</c>; cuBLAS sees the
    /// transposed column-major view (<c>op(W)=T, op(X)=N, lda=k, ldb=k, ldc=n</c>),
    /// so the leading dims and ldc match the underlying row contiguity.
    /// </remarks>
    public static unsafe void LinearF32(nint handle, nint xF32, nint wF32, nint yF32,
                                          int m, int k, int n, nint stream)
    {
        CublasApi.cublasSetStream_v2(handle, stream).ThrowOnCublasError();

        float alpha = FloatOne;
        float beta = FloatZero;

        int computeType = s_f32ComputeType;
        int status = CublasApi.cublasGemmEx(
            handle,
            CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N,
            n, m, k,
            (nint)(&alpha),
            wF32, CublasApi.CUDA_R_32F, k,
            xF32, CublasApi.CUDA_R_32F, k,
            (nint)(&beta),
            yF32, CublasApi.CUDA_R_32F, n,
            computeType,
            CublasApi.CUBLAS_GEMM_DEFAULT);
        if (TryFallBackFromPedantic(status, computeType)) { LinearF32(handle, xF32, wF32, yF32, m, k, n, stream); return; }
        status.ThrowOnCublasError();
    }

    /// <summary>
    /// FP32 GEMV for single token: <c>y_f32[n] = W_f32[n,k] × x_f32[k]</c>.
    /// Convenience wrapper over <see cref="LinearF32"/>.
    /// </summary>
    public static void GemvF32(nint handle, nint wF32, nint xF32, nint yF32,
                                 int n, int k, nint stream)
    {
        LinearF32(handle, xF32, wF32, yF32, 1, k, n, stream);
    }

    /// <summary>
    /// Accumulating scaled GEMV for single token: y_f16[n] += alpha × W_f16[n,k] × x_f16[k].
    /// Uses FP32 accumulation via cublasGemmEx with beta=1 so it adds into the existing y.
    /// </summary>
    public static void GemvF16Accum(nint handle, nint wF16, nint xF16, nint yF16,
                                     int n, int k, float alpha, nint stream)
    {
        LinearF16Accum(handle, xF16, wF16, yF16, 1, k, n, alpha, stream);
    }

    /// <summary>
    /// Accumulating scaled batched projection: y_f16[m, n] += alpha × X_f16[m, k] × W_f16^T.
    /// Uses FP32 accumulation via cublasGemmEx with beta=1 so it adds into the existing y.
    /// </summary>
    public static unsafe void LinearF16Accum(nint handle, nint xF16, nint wF16, nint yF16,
                                              int m, int k, int n, float alpha, nint stream)
    {
        CublasApi.cublasSetStream_v2(handle, stream).ThrowOnCublasError();

        float a = alpha;
        float b = 1.0f; // beta=1: accumulate into y

        CublasApi.cublasGemmEx(
            handle,
            CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N,
            n, m, k,
            (nint)(&a),
            wF16, CublasApi.CUDA_R_16F, k,
            xF16, CublasApi.CUDA_R_16F, k,
            (nint)(&b),
            yF16, CublasApi.CUDA_R_16F, n,
            CublasApi.CUBLAS_COMPUTE_32F,
            CublasApi.CUBLAS_GEMM_DEFAULT
        ).ThrowOnCublasError();
    }

    /// <summary>
    /// Accumulating scaled F32 projection: <c>y_f32[m, n] += alpha * X_f32[m, k] * W_f32[n, k]^T</c> (cuBLAS <c>beta = 1</c>), the F32 twin of
    /// <see cref="LinearF16Accum"/>. Used by the F32-activation LoRA delta (#2097); <c>alpha = 0</c> leaves <paramref name="yF32"/> untouched.
    /// </summary>
    public static unsafe void LinearF32Accum(nint handle, nint xF32, nint wF32, nint yF32,
                                              int m, int k, int n, float alpha, nint stream)
    {
        CublasApi.cublasSetStream_v2(handle, stream).ThrowOnCublasError();

        float a = alpha;
        float b = 1.0f;

        int computeType = s_f32ComputeType;
        int status = CublasApi.cublasGemmEx(
            handle,
            CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N,
            n, m, k,
            (nint)(&a),
            wF32, CublasApi.CUDA_R_32F, k,
            xF32, CublasApi.CUDA_R_32F, k,
            (nint)(&b),
            yF32, CublasApi.CUDA_R_32F, n,
            computeType,
            CublasApi.CUBLAS_GEMM_DEFAULT);
        if (TryFallBackFromPedantic(status, computeType)) { LinearF32Accum(handle, xF32, wF32, yF32, m, k, n, alpha, stream); return; }
        status.ThrowOnCublasError();
    }

    // ── F32 compute type (#2311) ──
    // The F32 GEMMs ask for CUBLAS_COMPUTE_32F_PEDANTIC (no TF32 shortcuts). ZLUDA's cuBLAS refuses that compute type, while it runs
    // CUBLAS_COMPUTE_32F; NVIDIA accepts PEDANTIC and keeps it. The first refusal switches this process to COMPUTE_32F (logged once) and the call is
    // retried; any other status, or a refusal of COMPUTE_32F itself, still throws.
    private static volatile int s_f32ComputeType = CublasApi.CUBLAS_COMPUTE_32F_PEDANTIC;
    private static int s_f32FallbackLogged;

    /// <summary>The F32 compute type the F32 GEMMs currently request (test seam: PEDANTIC until a refusal, then COMPUTE_32F).</summary>
    internal static int F32ComputeType => s_f32ComputeType;

    /// <summary>Test seam: restores the initial PEDANTIC request.</summary>
    internal static void ResetF32ComputeTypeForTests() { s_f32ComputeType = CublasApi.CUBLAS_COMPUTE_32F_PEDANTIC; s_f32FallbackLogged = 0; }

    /// <summary>
    /// Pure decision: whether a cuBLAS status returned for <paramref name="requestedCompute"/> means "PEDANTIC is not supported here, retry with
    /// COMPUTE_32F". Only PEDANTIC falls back, and only on NOT_SUPPORTED (15) or INVALID_VALUE (7).
    /// </summary>
    internal static bool IsPedanticRefusal(int status, int requestedCompute) =>
        requestedCompute == CublasApi.CUBLAS_COMPUTE_32F_PEDANTIC
        && (status == CublasApi.CUBLAS_STATUS_NOT_SUPPORTED || status == CublasApi.CUBLAS_STATUS_INVALID_VALUE);

    private static bool TryFallBackFromPedantic(int status, int requestedCompute)
    {
        if (!IsPedanticRefusal(status, requestedCompute)) return false;
        s_f32ComputeType = CublasApi.CUBLAS_COMPUTE_32F;
        if (Interlocked.Exchange(ref s_f32FallbackLogged, 1) == 0)
            Console.Error.WriteLine($"[dotLLM] cuBLAS refused CUBLAS_COMPUTE_32F_PEDANTIC (status {status}); F32 GEMMs use CUBLAS_COMPUTE_32F for this process (ZLUDA).");
        return true;
    }
}
