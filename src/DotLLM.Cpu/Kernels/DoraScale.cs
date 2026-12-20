using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Threading;

namespace DotLLM.Cpu.Kernels;

/// <summary>
/// DoRA row-norm pass (#2171, part of #2143): the per-output-row L2 norm of <c>W0 + s*B*A</c> that turns a PEFT
/// <c>lora_magnitude_vector</c> <c>m</c> into the runtime scale <c>g = m / ||W0 + s*B*A||</c>.
/// </summary>
/// <remarks>
/// <para>
/// PEFT reference (peft 0.22.0, <c>peft/tuners/lora/dora.py</c>): <c>get_weight_norm</c> (lines 85-91) is
/// <c>torch.linalg.norm(weight + scaling * lora_weight, dim=1)</c> with <c>weight</c> in <c>[out, in]</c> layout (so the norm runs over the INPUT
/// features of each output row, one value per output feature); <c>forward</c> (lines 132-166) detaches both the lora weight (144) and the norm
/// (153), so the norm is a constant of the adapter (inference computes it from the frozen weights, exactly as here).
/// </para>
/// <para>
/// The base weight is never expanded: each worker dequantizes ONE row of <c>W0</c> into a K-float scratch (the same per-row decode the generic
/// dequantize-and-dot GEMM uses, i.e. the kernels' own dequantizers, so the norm is of the weights the model really multiplies by), adds
/// <c>s * sum_r A[o,r] * B[r,:]</c> into it, and reduces the sum of squares. Accumulation is F32 (precision rule 1: accumulation, not storage). The only other
/// transient is the adapter factor <c>B</c> widened to F32 once per site (<c>rank * K * 4</c> bytes, freed on return), never stored.
/// </para>
/// <para>
/// Cost: one pass over the quantized weight plus <c>rank</c> fused multiply-adds per element, i.e. <c>O(M*K*(1+rank))</c> flops per site, run once when an
/// adapter first meets a model. The expansion <c>||W0||^2 + 2s&lt;W0, BA&gt; + ||sBA||^2</c> needs <c>&lt;W0_o, B_r&gt;</c> per row, which streams the same weights,
/// so caching <c>||W0||^2</c> per model would save only the sum of squares, not the pass; the direct form is used.
/// </para>
/// </remarks>
public static unsafe class DoraScale
{
    private struct Ctx
    {
        public byte* W0;
        public QuantizationType Qt;
        public long RowBytes;
        public int M, K, Rank;
        public void* A;
        public LoraWeightDType ADType;
        public float* BF32;     // [rank, K] widened
        public float Scale;
        public float* Norms;    // [M] out
        public float BaseScale; // per-tensor multiplier on W0 (NVFP4-style "X.scale"); 1 for every ordinary weight
    }

    /// <summary>
    /// Computes <c>norms[o] = || W0[o,:] + scale * sum_r A[o,r] * B[r,:] ||_2</c> for every output row <c>o</c>.
    /// </summary>
    /// <param name="w0">Base weight, row-major <paramref name="outputDim"/> rows of <paramref name="inputDim"/> elements in <paramref name="qt"/>.</param>
    /// <param name="qt">Base weight storage type (any type <see cref="Dequantize.ToFloat32"/> decodes row-wise).</param>
    /// <param name="outputDim">Rows of W0 (output features).</param>
    /// <param name="inputDim">Columns of W0 (input features).</param>
    /// <param name="a">Adapter up-projection, <c>[outputDim, rank]</c> (PEFT <c>lora_B</c>) in <paramref name="aDType"/>.</param>
    /// <param name="aDType">Dtype of <paramref name="a"/> (F32 / F16 / BF16; Q8_0-B adapters pair with F16 A).</param>
    /// <param name="b">Adapter down-projection, <c>[rank, inputDim]</c> (PEFT <c>lora_A</c>) in <paramref name="bDType"/>.</param>
    /// <param name="bDType">Dtype of <paramref name="b"/> (F32 / F16 / BF16 / Q8_0).</param>
    /// <param name="rank">LoRA rank.</param>
    /// <param name="scale">The LoRA scale <c>alpha / rank</c>.</param>
    /// <param name="norms">Output, <paramref name="outputDim"/> floats.</param>
    /// <param name="pool">Row-parallel pool, or null for serial.</param>
    /// <param name="baseScale">Per-tensor multiplier the model applies to the base projection (the effective base weight is <c>baseScale * W0</c>), 1 for an ordinary weight.</param>
    public static void ComputeRowNorms(byte* w0, QuantizationType qt, int outputDim, int inputDim,
                                       void* a, LoraWeightDType aDType, void* b, LoraWeightDType bDType,
                                       int rank, float scale, float* norms, ComputeThreadPool? pool, float baseScale = 1f)
    {
        if (outputDim <= 0 || inputDim <= 0 || rank <= 0) throw new ArgumentOutOfRangeException(nameof(outputDim), "Dimensions and rank must be positive.");

        long bElems = (long)rank * inputDim;
        float* bF32 = (float*)NativeMemory.AlignedAlloc((nuint)(bElems * sizeof(float)), 64);
        try
        {
            for (int r = 0; r < rank; r++)
                WidenRow(b, bDType, r, inputDim, bF32 + (long)r * inputDim);

            var ctx = new Ctx
            {
                W0 = w0, Qt = qt, RowBytes = Dequantize.RowByteSize(inputDim, qt), M = outputDim, K = inputDim, Rank = rank,
                A = a, ADType = aDType, BF32 = bF32, Scale = scale, Norms = norms, BaseScale = baseScale,
            };
            if (pool != null && pool.ThreadCount > 1 && outputDim >= 8)
                pool.Dispatch((nint)(&ctx), &Worker);
            else
                Range(ref ctx, 0, outputDim);
        }
        finally
        {
            NativeMemory.AlignedFree(bF32);
        }
    }

    /// <summary>Widens row <paramref name="row"/> (of <paramref name="cols"/> elements) of a LoRA factor to F32.</summary>
    private static void WidenRow(void* src, LoraWeightDType dt, int row, int cols, float* dst)
    {
        switch (dt)
        {
            case LoraWeightDType.F32:
                new ReadOnlySpan<float>((float*)src + (long)row * cols, cols).CopyTo(new Span<float>(dst, cols));
                break;
            case LoraWeightDType.F16:
                TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>((Half*)src + (long)row * cols, cols), new Span<float>(dst, cols));
                break;
            case LoraWeightDType.BF16:
                {
                    ushort* p = (ushort*)src + (long)row * cols;
                    for (int i = 0; i < cols; i++) dst[i] = BitConverter.UInt32BitsToSingle((uint)p[i] << 16);
                    break;
                }
            case LoraWeightDType.Q8_0:
                LoraDelta.DequantizeRowToF32((byte*)src + row * LoraAdapter.Q8_0ByteSize(cols), dst, cols);
                break;
            default:
                throw new NotSupportedException($"DoRA norm pass: unsupported LoRA factor dtype {dt}.");
        }
    }

    private static void Worker(nint ctxPtr, int threadIdx, int threadCount)
    {
        ref var ctx = ref System.Runtime.CompilerServices.Unsafe.AsRef<Ctx>((void*)ctxPtr);
        int chunk = ((ctx.M + threadCount - 1) / threadCount + 3) & ~3;
        int start = threadIdx * chunk;
        if (start >= ctx.M) return;
        Range(ref ctx, start, Math.Min(chunk, ctx.M - start));
    }

    private static void Range(ref Ctx ctx, int start, int count)
    {
        int k = ctx.K, rank = ctx.Rank;
        float[] rowBuf = ArrayPool<float>.Shared.Rent(k);
        float[] aBuf = ArrayPool<float>.Shared.Rent(rank);
        try
        {
            var row = rowBuf.AsSpan(0, k);
            fixed (float* aRow = aBuf)
            {
                for (int o = start; o < start + count; o++)
                {
                    Dequantize.ToFloat32((nint)ctx.W0 + (nint)(o * ctx.RowBytes), k, ctx.Qt, row);
                    if (ctx.BaseScale != 1f) TensorPrimitives.Multiply(row, ctx.BaseScale, row);   // the effective base weight is BaseScale * W0 (e.g. Nemotron-H ssm_in.scale)
                    WidenRow(ctx.A, ctx.ADType, o, rank, aRow);
                    for (int r = 0; r < rank; r++)
                    {
                        float coef = ctx.Scale * aRow[r];
                        if (coef != 0f)
                            TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>(ctx.BF32 + (long)r * k, k), coef, row, row);
                    }
                    ctx.Norms[o] = MathF.Sqrt(TensorPrimitives.SumOfSquares(row));
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rowBuf);
            ArrayPool<float>.Shared.Return(aBuf);
        }
    }
}
