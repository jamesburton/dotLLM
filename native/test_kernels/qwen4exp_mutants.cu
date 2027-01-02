// Test-only mutant entries of the grouped TurboQuant QSA gather (#2299). Built to native/ptx_test/qwen4exp_mutants.ptx by build_ptx.bat, copied to the
// test output only (never to the shipped ptx/ directory) and loaded by the tests through CudaKernels.LoadQwen4ExpTestMutants. The host never launches these.
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>

// The impl reads the dynamic shared window through q4e_smem() (same definition as qwen4exp.cu).
__device__ __forceinline__ float* q4e_smem() { extern __shared__ float q4e_dyn_smem[]; return q4e_dyn_smem; }

#include "../kernels/qwen4exp_gtq.cuh"

// tq4 at hd 64 and tq8 at hd 256 cover both bit widths and both lane mappings.
#define Q4E_GTQ_MUTANTS(BITS, D) \
    Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut1, BITS, D, 1) Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut2, BITS, D, 2) \
    Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut3, BITS, D, 3) Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut4, BITS, D, 4) \
    Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut5, BITS, D, 5) \
    Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut6, BITS, D, 6)
Q4E_GTQ_MUTANTS(4, 64)
Q4E_GTQ_MUTANTS(8, 256)
