// Muse Glimmer 1.5 (GGUF arch `muse-glimmer`) CUDA helper kernels (#2411, epic #2404).
//
//   * sigmoid_gate_mul_f16 -- the gated-attention output gate: a[i] = a[i] * sigmoid(g[i]).
//     `a` is the attention output (pre attn_output projection), `g` is attn_gate . attn_norm_out,
//     both F16, same [seq, numHeads * headDim] layout. The sigmoid and the product run in F32 and
//     are rounded once to F16 (one rounding, as llama.cpp's ggml_sigmoid + ggml_mul on F32 would
//     round once at the F16 store).

#include <cuda_fp16.h>
#include <math.h>

extern "C" __global__ void __launch_bounds__(256) sigmoid_gate_mul_f16(
    half* __restrict__ a,            // in/out, [n]
    const half* __restrict__ g,      // [n]
    const int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float gi = __half2float(g[idx]);
    float s = 1.0f / (1.0f + expf(-gi));
    a[idx] = __float2half(__half2float(a[idx]) * s);
}
