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
