// Embedding-LoRA stage 1 (issues #2332 / #2344): the column gather of the down factor.
//
//   tmp[t, r] = B[r, token_t]        B [rank, vocab] F16 (PEFT lora_embedding_A verbatim), tmp [rows, rank] F32
//
// The delta of token t is scale * A * B[:, token_t]: this kernel is the gather, then the existing stage-2 apply kernels of the LoRA delta family
// (lora_delta_a_apply_f16 for an F32 hidden stream, lora_delta_a_apply_f16act for an F16 one) do hidden[t] += scale * A tmp[t]. The F16 factor is
// copied EXACTLY into an F32 tmp (an F16 -> F32 widen is lossless; a BF16 tmp here would round an exact value). No vocab-wide buffer is ever
// formed: only the rows * rank gathered elements are touched. A token id outside [0, vocab) writes zeros (the base lookup owns the id check),
// so the apply adds nothing for it. Any rank: the block strides over r. Indexing is size_t (CUDA `long` is 32-bit on Windows).
//
// mutant: 1 = gather token+1 (wrong column), 2 = row-major read B[token, r] (wrong layout). 0 in production.

#include <cuda_fp16.h>
#include <stddef.h>

extern "C" __global__ void __launch_bounds__(128) lora_embed_gather_f16(
    const int* __restrict__ tokenIds,   // [rows]
    const half* __restrict__ B,         // [rank, vocab] F16
    float* __restrict__ tmp,            // [rows, rank] F32
    const int vocab,
    const int rank,
    const int rows,
    const int mutant)
{
    const int t = blockIdx.y;
    if (t >= rows) return;
    int tok = tokenIds[t];
    if (mutant == 1) tok += 1;
    const bool ok = tok >= 0 && tok < vocab;
    for (int r = blockIdx.x * 128 + threadIdx.x; r < rank; r += gridDim.x * 128)
    {
        float v = 0.0f;
        if (ok)
            v = __half2float(mutant == 2 ? B[(size_t)tok * (size_t)rank + (size_t)r] : B[(size_t)r * (size_t)vocab + (size_t)tok]);
        tmp[(size_t)t * (size_t)rank + (size_t)r] = v;
    }
}

// DoRA at the model-level sites (issue #2333 phase 2): the per-feature magnitude scale g, applied after the LoRA delta.
//
//   x[row, c] *= g[c]        g [cols] F16 (ModelSiteDora, computed once per adapter at admission)
//
// Embedding rows: c = hidden column (g is per hidden column; the norm ran over the vocabulary axis). Head logits: c = vocab row (g is per vocab entry).
// The scale is applied even when the LoRA scale is 0 (DoRA at scale 0 still rescales by m / ||W||). Indexing is size_t.
// mutant: 1 = shifted g (g[c + 1], wrapping), 2 = reversed g (g[cols - 1 - c]: a wrong axis order). 0 in production.
extern "C" __global__ void __launch_bounds__(256) lora_scale_cols_f32(
    float* __restrict__ x, const half* __restrict__ g, const int rows, const int cols, const int mutant)
{
    const size_t n = (size_t)rows * (size_t)cols;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256)
    {
        int c = (int)(i % (size_t)cols);
        if (mutant == 1) c = (c + 1) % cols; else if (mutant == 2) c = cols - 1 - c;
        x[i] = x[i] * __half2float(g[c]);
    }
}

extern "C" __global__ void __launch_bounds__(256) lora_scale_cols_f16(
    half* __restrict__ x, const half* __restrict__ g, const int rows, const int cols, const int mutant)
{
    const size_t n = (size_t)rows * (size_t)cols;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256)
    {
        int c = (int)(i % (size_t)cols);
        if (mutant == 1) c = (c + 1) % cols; else if (mutant == 2) c = cols - 1 - c;
        x[i] = __float2half(__half2float(x[i]) * __half2float(g[c]));
    }
}
