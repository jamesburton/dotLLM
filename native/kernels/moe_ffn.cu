// MoE (Mixture-of-Experts) helper kernels for the SwiGLU FFN forward path.
// All F32 to mirror the CPU oracle (DotLLM.Cpu.Kernels.MoeSwiGluMlp.Execute /
// ExecuteWithSharedExpert). Phase 1: a tiny set of orchestration kernels —
// the bulk of the math (gate / up / down GEMVs, swiglu, RMSNorm) reuses
// existing F32 launchers.
//
// Kernels in this file:
//   moe_softmax_topk_f32          — per-token softmax over [num_experts]
//                                    logits + lower-index-stable top-k pick
//                                    (matches MoeSwiGluMlp.SelectTopK).
//   moe_renorm_topk_f32           — per-token renormalise topk weights to sum
//                                    to 1.0 (Mixtral / Qwen3-MoE convention).
//   moe_zero_f32                  — zero a flat F32 buffer (used to clear the
//                                    output before per-expert accumulation).
//   moe_axpy_f32                  — y[i] += alpha * x[i] across a row, where
//                                    alpha is read from a host-supplied scalar.
//   moe_axpy_scaled_row_f32       — same but alpha is a fp32 read from a
//                                    device pointer at index `slot`. Used to
//                                    accumulate weight[slot] * down[hidden].
//   moe_sigmoid_logit_f32         — y = 1 / (1 + exp(-Σ x[k] * g[k])) for one
//                                    token (Qwen1.5-MoE shared_expert_gate).
//   moe_gate_bias_add_f32         — logits[t, e] += bias[e] (issue #246: identity-MoTE /
//                                    Qwen3 aux-loss-free additive router bias, applied BEFORE
//                                    moe_softmax_topk_f32 so it shifts both the top-k argmax
//                                    AND the softmax probabilities — matches MoeSwiGluMlp.Route's
//                                    CPU ordering exactly).
//   swiglu_oai_f32                — gpt-oss clamped SwiGLU activation (issue #348):
//                                    x=min(gate,limit); y=clamp(up,-limit,limit);
//                                    out = x/(1+exp(-alpha*x)) * (y+1).

#include <math.h>
#include <cuda_fp16.h>

// ── Helpers ──────────────────────────────────────────────────────────────

// Block-wide reduction (sum / max) using shared memory + warp shuffles.
// Block size assumed to be 128 threads (4 warps).
__device__ __forceinline__ float block_reduce_sum_128(float v, float* shared)
{
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xFFFFFFFF, v, off);
    if (lane == 0) shared[warp] = v;
    __syncthreads();

    if (warp == 0)
    {
        v = (lane < 4) ? shared[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1)
            v += __shfl_down_sync(0xFFFFFFFF, v, off);
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ float block_reduce_max_128(float v, float* shared)
{
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    for (int off = 16; off > 0; off >>= 1)
    {
        float other = __shfl_down_sync(0xFFFFFFFF, v, off);
        if (other > v) v = other;
    }
    if (lane == 0) shared[warp] = v;
    __syncthreads();

    if (warp == 0)
    {
        v = (lane < 4) ? shared[lane] : -INFINITY;
        for (int off = 2; off > 0; off >>= 1)
        {
            float other = __shfl_down_sync(0xFFFFFFFF, v, off);
            if (other > v) v = other;
        }
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    return shared[0];
}

// Block-wide (128 threads) top-k over s_vals[0..n) in shared memory: k rounds of a parallel arg-max. Equal to the old
// single-thread scan exactly: the larger value wins and, on ties, the lower index (the scan's strict `>`); NaN and -inf
// never win a round; when nothing beats -inf the lowest unclaimed index is taken with its own non-finite score (#2543). Chosen entries are overwritten with -inf in s_vals.
// Was a serial scan on thread 0 with a "claimed" inner loop: ~210 us per token for 256 experts / top-6 on an RTX 3060,
// about 10 ms per decoded token on Flint (#1202 profile); this is a few microseconds.
__device__ __forceinline__ void block_topk_128(float* s_vals, const int n, const int k, int* sel_idx, float* sel_val)
{
    __shared__ float s_wv[4];
    __shared__ int s_wi[4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int slot = 0; slot < k; slot++)
    {
        float bv = -INFINITY;
        int bi = -1;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
        {
            float v = s_vals[i];
            if (v > bv) { bv = v; bi = i; }
        }
        for (int off = 16; off > 0; off >>= 1)
        {
            float ov = __shfl_down_sync(0xFFFFFFFF, bv, off);
            int oi = __shfl_down_sync(0xFFFFFFFF, bi, off);
            if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            for (int w = 1; w < 4; w++)
            {
                float ov = s_wv[w];
                int oi = s_wi[w];
                if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
            }
            if (bi < 0)
            {
                // Total selection (#2543): nothing beat -inf (every unclaimed score is NaN or -inf). Take the lowest unclaimed expert and hand back its own score, so the index
                // is in range and distinct and the non-finite score still reaches the weights (the CPU SelectTopK rule). Never taken for finite scores.
                for (int q = 0; q < n; q++)
                {
                    bool used = false;
                    for (int c = 0; c < slot; c++) if (sel_idx[c] == q) used = true;
                    if (!used) { bi = q; bv = s_vals[q]; break; }
                }
            }
            sel_idx[slot] = bi;
            sel_val[slot] = bv;
            if (bi >= 0) s_vals[bi] = -INFINITY;
        }
        __syncthreads();
    }
}

// ── moe_gate_bias_add_f32 ────────────────────────────────────────────────
//
// logits[t * num_experts + e] += bias[e], for every (t, e). Must run BEFORE
// moe_softmax_topk_f32 — see MoeSwiGluMlp.Route's CPU ordering (bias added to the raw
// logits, then softmax, then top-k, then optional renorm). One thread per (t, e) element;
// num_experts is small (≤ a few hundred) so a flat grid-stride loop is simplest and the
// kernel is call-count-negligible next to the router GEMV / per-expert GEMVs either side of it.
extern "C" __global__ void __launch_bounds__(256) moe_gate_bias_add_f32(
    float* __restrict__ logits,            // [seq_len, num_experts], in-place
    const float* __restrict__ bias,        // [num_experts]
    const int seq_len, const int num_experts)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_experts;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < total; i += stride)
        logits[i] += bias[i % num_experts];
}

// ── swiglu_oai_f32 ───────────────────────────────────────────────────────
//
// gpt-oss clamped SwiGLU activation (issue #348, llama.cpp ggml_swiglu_oai):
//   x = min(gate, limit)
//   y = clamp(up, -limit, limit)
//   out = x / (1 + exp(-alpha * x)) * (y + 1)
// Matches DotLLM.Cpu.Kernels.MoeQuantSwiGluMlp.SwiGluOai exactly (alpha=1.702f,
// limit=7.0f). This file is not in build_ptx.bat's FAST_MATH list, so expf()
// here is precise — matching the CPU oracle's MathF.Exp, unlike swiglu_f32.cu's
// fast-math sigmoid (see that file's header comment).
extern "C" __global__ void __launch_bounds__(256) swiglu_oai_f32(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ output, const int n, const int seq_len,
    const float alpha, const float limit)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * seq_len)
    {
        float g = gate[idx], u = up[idx];
        float x = fminf(g, limit);
        float y = fmaxf(fminf(u, limit), -limit);
        float glu = x / (1.0f + expf(-alpha * x));
        output[idx] = glu * (y + 1.0f);
    }
}

// ── moe_softmax_topk_f32 ─────────────────────────────────────────────────
//
// Per-token: softmax over `num_experts` logits, then select the top-k largest
// entries (with ties broken in favour of the lower index — matches
// torch.topk's CPU forward-order behaviour and the CPU oracle's
// MoeSwiGluMlp.SelectTopK).
//
// Output (per token):
//   topk_idx[t * top_k + slot] : int32 — chosen expert index
//   topk_weight[t * top_k + slot] : float — softmax probability
//
// This kernel does NOT renormalise the top-k weights — the renormalise step
// runs as a separate kernel so the caller can disable it for
// `norm_topk_prob=false` configs (Qwen1.5-MoE).
//
// Layout: one block per token, 128 threads. We fan out over the experts in a
// strided loop. The top-k selection is a serialised single-thread max-scan
// (k iterations × num_experts comparisons). For the configurations we care
// about (E ≤ 256, k ≤ 8) this is ~2k cycles — negligible compared to the
// router GEMV / per-expert SwiGLU compute and easy to keep bit-near-identical
// to the CPU oracle.
extern "C" __global__ void __launch_bounds__(128) moe_softmax_topk_f32(
    const float* __restrict__ logits,      // [seq_len, num_experts]
    int*   __restrict__ topk_idx,          // [seq_len, top_k]
    float* __restrict__ topk_weight,       // [seq_len, top_k]
    const int seq_len, const int num_experts, const int top_k)
{
    int t = blockIdx.x;
    if (t >= seq_len) return;

    extern __shared__ float s_softmax[];
    // Layout:
    //   s_softmax[0 .. num_experts)        : softmax probabilities
    //   s_softmax[num_experts .. n+4)      : warp-reduce scratch (4 floats)
    float* s_probs = s_softmax;
    float* s_scratch = s_softmax + num_experts;

    const float* row = logits + (size_t)t * num_experts;

    // Pass 1: row max.
    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < num_experts; i += blockDim.x)
    {
        float v = row[i];
        if (v > local_max) local_max = v;
    }
    float row_max = block_reduce_max_128(local_max, s_scratch);

    // Pass 2: exp(x - max), accumulate sum.
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < num_experts; i += blockDim.x)
    {
        float e = expf(row[i] - row_max);
        s_probs[i] = e;
        local_sum += e;
    }
    float row_sum = block_reduce_sum_128(local_sum, s_scratch);
    float inv_sum = 1.0f / row_sum;

    // Pass 3: divide.
    for (int i = threadIdx.x; i < num_experts; i += blockDim.x)
        s_probs[i] = s_probs[i] * inv_sum;
    __syncthreads();

    // Pass 4: top-k selection, index-stable ties (matches MoeSwiGluMlp.SelectTopK exactly: the lower index wins).
    // top_k is small (typically 2..8); capped at 64 — DeepSeek-V2 / V3 use 6.
    __shared__ int   sel_idx[64];
    __shared__ float sel_prob[64];
    block_topk_128(s_probs, num_experts, top_k, sel_idx, sel_prob);
    if (threadIdx.x == 0)
    {
        for (int slot = 0; slot < top_k; slot++)
        {
            topk_idx[(size_t)t * top_k + slot] = sel_idx[slot];
            topk_weight[(size_t)t * top_k + slot] = sel_prob[slot];
        }
    }
}

// ── moe_sigmoid_topk_f32 ─────────────────────────────────────────────────
//
// Sigmoid routing (Flint, #1172; llama.cpp build_moe_ffn LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID): probs =
// sigmoid(logits), top-k on probs (no selection bias here), gating weights = the chosen probs, optionally
// renormalised with the sum clamped at 6.103515625e-5 exactly as MoeSwiGluMlp.Route does. Same launch shape and
// index-stable tie rule as moe_softmax_topk_f32 (one block per token, 128 threads, dynamic shared num_experts floats).
extern "C" __global__ void __launch_bounds__(128) moe_sigmoid_topk_f32(
    const float* __restrict__ logits,      // [seq_len, num_experts]
    int*   __restrict__ topk_idx,          // [seq_len, top_k]
    float* __restrict__ topk_weight,       // [seq_len, top_k]
    const int seq_len, const int num_experts, const int top_k, const int normalize)
{
    int t = blockIdx.x;
    if (t >= seq_len) return;

    extern __shared__ float s_sig[];
    const float* row = logits + (size_t)t * num_experts;
    for (int i = threadIdx.x; i < num_experts; i += blockDim.x)
        s_sig[i] = 1.0f / (1.0f + expf(-row[i]));
    __syncthreads();

    __shared__ int   sel_idx[64];
    __shared__ float sel_prob[64];
    block_topk_128(s_sig, num_experts, top_k, sel_idx, sel_prob);
    if (threadIdx.x == 0)
    {
        float sum = 0.0f;
        for (int slot = 0; slot < top_k; slot++)
            sum += sel_prob[slot];
        float inv = 1.0f;
        if (normalize)
        {
            sum = fmaxf(sum, 6.103515625e-5f);
            inv = 1.0f / sum;
        }
        for (int slot = 0; slot < top_k; slot++)
        {
            topk_idx[(size_t)t * top_k + slot] = sel_idx[slot];
            topk_weight[(size_t)t * top_k + slot] = sel_prob[slot] * inv;
        }
    }
}

// ── moe_pow2_rescale_rows_f32 / moe_scale_rows_f32 ──────────────────────────
//
// F16-safe MoE down input for Q8_1 paths that store the block sum d * sum(q) in F16 (#1172, mirrors the CPU
// MoeSwiGluMlp.RescaleDownInputForF16Sums from #1158 and llama.cpp build_amax_src1_f16): a row whose max|x| exceeds
// 1024 is divided by 2^k, k = clamp(ceil(log2(amax / 1024)), 0, 127), and factors[row] = 2^k is multiplied back into
// the projected row by moe_scale_rows_f32. Power-of-two scaling is exact, so untouched rows (factor 1) are bit-identical.
// One block (256 threads) per row.
extern "C" __global__ void __launch_bounds__(256) moe_pow2_rescale_rows_f32(
    float* __restrict__ x, float* __restrict__ factors, const int n)
{
    __shared__ float s_max[8];
    float* row = x + (size_t)blockIdx.x * n;
    float a = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) a = fmaxf(a, fabsf(row[i]));
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, off));
    if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = a;
    __syncthreads();
    a = s_max[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); w++) a = fmaxf(a, s_max[w]);
    if (!(a > 1024.0f))
    {
        if (threadIdx.x == 0) factors[blockIdx.x] = 1.0f;
        return;
    }
    int k = (int)ceilf(log2f(a / 1024.0f));
    k = k < 0 ? 0 : (k > 127 ? 127 : k);
    for (int i = threadIdx.x; i < n; i += blockDim.x) row[i] = ldexpf(row[i], -k);
    if (threadIdx.x == 0) factors[blockIdx.x] = ldexpf(1.0f, k);
}

extern "C" __global__ void __launch_bounds__(256) moe_scale_rows_f32(
    float* __restrict__ y, const float* __restrict__ factors, const int n)
{
    float f = factors[blockIdx.x];
    if (f == 1.0f) return;
    float* row = y + (size_t)blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) row[i] *= f;
}

// ── moe_weighted_rows_sum_f32 ───────────────────────────────────────────────
//
// Grouped-decode combine (#1172): out[h] += sum_e topk_weight[slot[e]] * rows[e * hidden + h] for the K_active expert
// rows of the single decode token, in e order (= increasing expert id, the per-expert loop's order). slot holds int64.
extern "C" __global__ void __launch_bounds__(256) moe_weighted_rows_sum_f32(
    float* __restrict__ out, const float* __restrict__ rows, const float* __restrict__ topk_weight,
    const long long* __restrict__ slot, const int k_active, const int hidden)
{
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= hidden) return;
    float acc = out[h];
    for (int e = 0; e < k_active; e++)
        acc += topk_weight[slot[e]] * rows[(size_t)e * hidden + h];
    out[h] = acc;
}

// ── moe_combine_bucketed_f32 ────────────────────────────────────────────────
//
// Multi-token combine of the bucketed expert body (#1202): every (token, slot) assignment owns one row of `rows`, laid
// out expert by expert (ascending id). out[t, h] += sum topk_weight[t, slot] * rows[pos[t, slot], h], summed in
// ascending row position = ascending expert id, the order of the per-expert axpy loop it replaces, so the result is
// identical to it. pos < 0 marks an assignment with no row (an out-of-range expert id). One block per token.
#define MOE_COMBINE_MAX_K 32
extern "C" __global__ void __launch_bounds__(256) moe_combine_bucketed_f32(
    float* __restrict__ out, const float* __restrict__ rows, const float* __restrict__ topk_weight,
    const int* __restrict__ pos, const int seq_len, const int hidden, const int top_k)
{
    const int t = blockIdx.x;
    if (t >= seq_len) return;
    __shared__ int s_pos[MOE_COMBINE_MAX_K];
    __shared__ float s_w[MOE_COMBINE_MAX_K];
    __shared__ int s_n;
    if (threadIdx.x == 0)
    {
        int n = 0;
        for (int j = 0; j < top_k; j++)
        {
            const int p = pos[(size_t)t * top_k + j];
            const float w = topk_weight[(size_t)t * top_k + j];
            if (p < 0 || w == 0.0f) continue;   // the axpy loop skipped zero weights too
            int i = n++;
            while (i > 0 && s_pos[i - 1] > p) { s_pos[i] = s_pos[i - 1]; s_w[i] = s_w[i - 1]; i--; }
            s_pos[i] = p;
            s_w[i] = w;
        }
        s_n = n;
    }
    __syncthreads();
    float* out_row = out + (size_t)t * hidden;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x)
    {
        float acc = out_row[h];
        for (int j = 0; j < s_n; j++)
        {
            const float v = rows[(size_t)s_pos[j] * hidden + h] * s_w[j];
            acc = acc + v;
        }
        out_row[h] = acc;
    }
}

// ── moe_add_f16_f32 ─────────────────────────────────────────────────────────
//
// out[i] += (float)in[i] * factor: adds the CPU part of a split expert layer (#1202) to the F32 MoE output. The host
// uploads it as F16 divided by factor, a power of two that keeps it inside the F16 range (Flint's MoE output reaches 3.3e4,
// #1191), so the scaling is exact.
extern "C" __global__ void __launch_bounds__(256) moe_add_f16_f32(
    float* __restrict__ out, const half* __restrict__ in, const int n, const float factor)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = out[i] + __half2float(in[i]) * factor;
}

// ── moe_build_grouped_ptrs ──────────────────────────────────────────────────
//
// Device-side routing for the grouped decode body (#1182): writes the pointer arrays the host used to build from the
// read-back top-k ids, straight from the device ids, so a resident MoE layer needs no host round trip. One thread:
//   out[0*k + j] = gate weights of the j-th selected expert in ascending id order (the host loop's order)
//   out[1*k + j] = gate_out + j * out_row_bytes        out[2*k + j] = up weights
//   out[3*k + j] = up_out + j * out_row_bytes          out[4*k + j] = down weights
//   out[5*k + j] = routing slot of that expert
// table holds the layer's expert pointers as int64: [gate E | up E | down E]. Decode only: one token, k distinct ids.
extern "C" __global__ void __launch_bounds__(32) moe_build_grouped_ptrs(
    const int* __restrict__ topk_idx, const long long* __restrict__ table, long long* __restrict__ out,
    const int num_experts, const int top_k, const long long gate_out, const long long up_out, const long long out_row_bytes)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int ids[MOE_COMBINE_MAX_K], slots[MOE_COMBINE_MAX_K];
    int n = 0;
    for (int j = 0; j < top_k; j++)
    {
        const int e = topk_idx[j];
        int i = n++;
        while (i > 0 && ids[i - 1] > e) { ids[i] = ids[i - 1]; slots[i] = slots[i - 1]; i--; }
        ids[i] = e;
        slots[i] = j;
    }
    for (int j = 0; j < n; j++)
    {
        const int e = ids[j];
        out[0 * top_k + j] = table[e];
        out[1 * top_k + j] = gate_out + j * out_row_bytes;
        out[2 * top_k + j] = table[num_experts + e];
        out[3 * top_k + j] = up_out + j * out_row_bytes;
        out[4 * top_k + j] = table[2 * num_experts + e];
        out[5 * top_k + j] = slots[j];
    }
}

// ── moe_renorm_topk_f32 ──────────────────────────────────────────────────
//
// In-place per-token renormalisation of the top-k weights so they sum to 1.0
// (Mixtral / Qwen3-MoE convention; the CPU oracle does this iff
// `normTopKProb` is true). Single-threaded per token — top_k is tiny.
extern "C" __global__ void __launch_bounds__(32) moe_renorm_topk_f32(
    float* __restrict__ topk_weight,       // [seq_len, top_k]
    const int seq_len, const int top_k)
{
    int t = blockIdx.x;
    if (t >= seq_len) return;
    if (threadIdx.x != 0) return;

    float* row = topk_weight + (size_t)t * top_k;
    float sum = 0.0f;
    for (int i = 0; i < top_k; i++) sum += row[i];
    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int i = 0; i < top_k; i++) row[i] *= inv;
}

// ── moe_zero_f32 ─────────────────────────────────────────────────────────
//
// Zero a flat F32 buffer. The CPU oracle clears the per-token accumulator at
// the start of FinalAccumulate; the GPU equivalent is to clear `output`
// before the per-expert weighted-add loop begins.
extern "C" __global__ void __launch_bounds__(256) moe_zero_f32(
    float* __restrict__ buf, const int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < n; i += stride)
        buf[i] = 0.0f;
}

// ── moe_axpy_scaled_row_f32 ──────────────────────────────────────────────
//
// Per-token weighted accumulator:
//   out[t * hidden + i] += weight[t * top_k + slot] * down[t * hidden + i]
//
// Used after each expert's down projection lands its rows into
// `down_per_token` (one row per output-side selected token). Reading the
// scalar weight from device memory keeps the GPU pipeline pure — no extra
// HtoD per-expert.
//
// Grid: one block per token. Block size 256 with strided loop over `hidden`.
// `weight_offset_in_row` is the slot index inside each token's top_k stripe.
extern "C" __global__ void __launch_bounds__(256) moe_axpy_scaled_row_f32(
    float* __restrict__ output,            // [seq_len, hidden]
    const float* __restrict__ down,        // [seq_len, hidden] (one row per token in this token-set)
    const float* __restrict__ topk_weight, // [seq_len, top_k]
    const int* __restrict__ token_indices, // [batch] absolute token ids ⇒ which output row each batch row updates
    const int batch_size,
    const int hidden,
    const int top_k,
    const int slot_index)
{
    int b = blockIdx.x;
    if (b >= batch_size) return;

    int t = token_indices[b];
    float w = topk_weight[(size_t)t * top_k + slot_index];

    if (w == 0.0f) return;

    const float* down_row = down + (size_t)b * hidden;
    float* out_row = output + (size_t)t * hidden;

    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
    {
        float v = down_row[i] * w;
        // Atomic-free: each token row is written by exactly one block here
        // (batch is a permutation of distinct token ids per expert, and
        // different experts run in serialised launches on the same stream).
        out_row[i] = out_row[i] + v;
    }
}

// ── moe_axpy_unweighted_row_f32 ──────────────────────────────────────────
//
// Plain accumulator: `out[t * hidden + i] += down[t * hidden + i]`. Used by
// the shared-expert path (output is summed unconditionally; DeepSeek has no
// shared_expert_gate). Per-token over all `seq_len` tokens — no batch
// indirection.
extern "C" __global__ void __launch_bounds__(256) moe_axpy_unweighted_f32(
    float* __restrict__ output,            // [seq_len, hidden]
    const float* __restrict__ down,        // [seq_len, hidden]
    const int seq_len, const int hidden)
{
    int t = blockIdx.x;
    if (t >= seq_len) return;

    const float* down_row = down + (size_t)t * hidden;
    float* out_row = output + (size_t)t * hidden;

    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out_row[i] = out_row[i] + down_row[i];
}

// ── moe_axpy_scaled_per_token_f32 ────────────────────────────────────────
//
// Per-token sigmoid-gated accumulator for Qwen1.5-MoE shared_expert_gate:
//   out[t, i] += scale[t] * down[t, i]
//
// Used when the shared-expert branch carries an explicit per-token sigmoid
// scale. DeepSeek-V2/V3 do NOT use this — they pass an empty gate and call
// the unweighted variant instead.
extern "C" __global__ void __launch_bounds__(256) moe_axpy_scaled_per_token_f32(
    float* __restrict__ output,            // [seq_len, hidden]
    const float* __restrict__ down,        // [seq_len, hidden]
    const float* __restrict__ scale,       // [seq_len]
    const int seq_len, const int hidden)
{
    int t = blockIdx.x;
    if (t >= seq_len) return;

    float s = scale[t];
    if (s == 0.0f) return;

    const float* down_row = down + (size_t)t * hidden;
    float* out_row = output + (size_t)t * hidden;

    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out_row[i] = out_row[i] + s * down_row[i];
}

// ── moe_sigmoid_logit_f32 ────────────────────────────────────────────────
//
// Per-token sigmoid-gated dot product:
//   scale[t] = 1 / (1 + exp(-Σ x[t, k] * g[k]))
//
// Used by Qwen1.5-MoE shared_expert_gate (a [hidden] weight vector). One
// block per token, 128 threads. Trivial cost (single dot product per
// token); kept as a dedicated kernel rather than going through cuBLAS
// because the output is a scalar per token and we want to fold the
// sigmoid in the same launch.
extern "C" __global__ void __launch_bounds__(128) moe_sigmoid_logit_f32(
    const float* __restrict__ hidden,      // [seq_len, hidden_size]
    const float* __restrict__ g,           // [hidden_size]
    float* __restrict__ scale_out,         // [seq_len]
    const int seq_len, const int hidden_size)
{
    int t = blockIdx.x;
    if (t >= seq_len) return;

    extern __shared__ float s_scratch[];

    const float* x_row = hidden + (size_t)t * hidden_size;
    float local = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x)
        local += x_row[i] * g[i];

    float total = block_reduce_sum_128(local, s_scratch);

    if (threadIdx.x == 0)
        scale_out[t] = 1.0f / (1.0f + expf(-total));
}

// ── moe_gather_token_rows_f32 ────────────────────────────────────────────
//
// Gathers `batch_size` rows from a [seq_len, hidden] source into a contiguous
// [batch_size, hidden] destination, indexed by `token_indices[b]` for b ∈
// [0, batch_size). Used by the per-expert grouped path: when expert e has
// been routed to by tokens {t0, t1, ...}, we copy those tokens' hidden rows
// into a contiguous batch buffer for the SwiGLU GEMMs.
extern "C" __global__ void __launch_bounds__(256) moe_gather_token_rows_f32(
    const float* __restrict__ src,         // [seq_len, hidden]
    float* __restrict__ dst,               // [batch_size, hidden]
    const int* __restrict__ token_indices, // [batch_size]
    const int batch_size, const int hidden)
{
    int b = blockIdx.x;
    if (b >= batch_size) return;
    int t = token_indices[b];

    const float* src_row = src + (size_t)t * hidden;
    float* dst_row = dst + (size_t)b * hidden;

    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        dst_row[i] = src_row[i];
}
