# Vulkan Q4_0 Int8 MMQ Implementation Plan

> **For agentic workers:** Execute inline with `superpowers:executing-plans`; no subagents.

**Goal:** Add a direct Q4_0 × Q8_1 Vulkan prefill MMQ path and select it only where Strix measurements show a net prefill win with acceptable accuracy.

**Architecture:** Read Q4_0 blocks in place, stage their signed 4-bit values as int8, and multiply against row-wise Q8_1 activations. Provide a dp4a path for Vulkan integer-dot devices and an int8 cooperative-matrix path through the existing `MatMulMmqCm1Kernel` framework on supported AMD devices. Keep the current F16 cooperative-matrix and F32 GEMM paths as fallbacks.

**Tech Stack:** C#/.NET 10, Vulkan P/Invoke, GLSL 450/SPIR-V 1.2, Q8_1 row quantizer, dp4a and `VK_KHR_cooperative_matrix` int8.

**Spec:** GitHub issue #1447; parent candidate #1254 item 2.

## Global Constraints

- No quantized-weight expansion; consume Q4_0 blocks in place.
- Keep F32 accumulation where required by current Q4_0 GEMM precision policy.
- Preserve existing dispatch fallback on unsupported features and shapes.
- Measure on Strix Radeon 8060S under `scripts/gpu-lock.sh`; include activation quantization in end-to-end comparisons.
- Never default to MMQ without same-device speed and parity evidence.

## Review Focus

- Q4_0's 18-byte blocks and rows with odd block counts are not uint-aligned: test odd/even K-block counts and row boundaries.
- Partial M/N tiles must not read or write beyond the tensor: test ragged dimensions.
- Q8_1 scales and sums are rounded to fp16 by MMQ consumers: test the same staged values against the CPU packed oracle.
- Devices without integer-dot or AMD wave64 cooperative-matrix support must retain the existing fallback: test kernel unavailability and dispatch gates.
- Activation quantization changes results relative to F16 inputs: compare both same-Q8_1 CPU oracle and existing Q4_0 F16-coopmat output.

---

### Task 1: Add a Q4_0 MMQ correctness oracle and Strix baseline

**Files:**
- Create: `tests/DotLLM.Tests.Unit/Vulkan/VulkanMatMulQ4_0MmqKernelTests.cs`
- Read: `tests/DotLLM.Tests.Unit/Vulkan/VulkanNativeQ4_0DenseKernelTests.cs`
- Read: `tests/DotLLM.Tests.Unit/Vulkan/VulkanMatMulQ4_1MmqKernelTests.cs`

**Interfaces:**
- Consumes: `QuantizeQ8_1RowsKernel`, `MatMulQ4_0GemmCoopmatKernel`, `MatMulQ4_0GemmF32Kernel`.
- Produces: deterministic Q4_0 synthetic blocks, CPU double-precision Q8_1 oracle, representative same-device baseline timings.

- [ ] Write a test that exercises representative dense Q4_0 M/K/N shapes and validates current F16-coopmat output against a double-precision dequantized-weight reference.
- [x] Run the existing-kernel baseline on Strix with the shared GPU lock. N=256, median of 7 trials × 12 launches: F16 coopmat/F32 GEMM/Q8_1 quantize = 0.142/5.543/0.010 ms (M=2048,K=2048), 0.634/30.708/0.019 ms (M=11776,K=2048), 0.820/31.876/0.029 ms (M=2048,K=11776).
- [x] Add and run an opt-in timing probe for F16-coopmat, F32 GEMM, and Q8_1 quantization separately (`DOTLLM_VK_Q4_0_MMQ_BENCH=1`).
- [x] Record the baseline and release the GPU lock. Focused probe passed on AMD Radeon(TM) 8060S Graphics.
- [ ] Add the double-precision dequantized-weight oracle and validate the existing F16-coopmat baseline before candidate implementation.

### Task 2: Add the dp4a Q4_0 MMQ kernel

**Files:**
- Create: `src/DotLLM.Vulkan/Kernels/MatMulQ4_0MmqKernel.cs`
- Create: `native/vulkan/shaders/matmul_q4_0_mmq.comp`
- Create through build: `native/vulkan/spv/matmul_q4_0_mmq.spv`
- Modify: `tests/DotLLM.Tests.Unit/Vulkan/VulkanMatMulQ4_0MmqKernelTests.cs`

**Interfaces:**
- Consumes: Q4_0 rows `[M,K]`, Q8_1 `xq` and `xds` from `QuantizeQ8_1RowsKernel`.
- Produces: C# `TryCreate`, `Record`, and `Launch`; output F32 `[N,M]`; dp4a kernel gated on integer-dot support.

- [x] Implement the dp4a wrapper and GLSL tile kernel using in-place packed weights and Q8_1 activations. Correction: CPU independently rounds Q8_1 `(d_x,s_x)`; use raw nibbles and `d*d_x*dot(q,x)-8*d*s_x`, not centered nibbles with only `d_x`.
- [x] Build with pinned glslc and generate this shader's SPIR-V.
- [x] Run focused Strix parity for odd 18-byte row strides, ragged M/N and three K blocks; corrected oracle uses exact device Q8_1 codes plus independently fp16-rounded `(d_x,s_x)` and passes.
- [ ] Broaden parity to even row strides, one-block K, multiple accumulation windows, and existing Q4_0 MMVQ / coopmat tests before any PR.

### Task 3: Add the int8 cooperative-matrix Q4_0 MMQ specialization

**Files:**
- Modify: `src/DotLLM.Vulkan/Kernels/MatMulMmqCm1Kernel.cs`
- Create: `native/vulkan/shaders/matmul_q4_0_mmq_cm1.comp`
- Create through build: `native/vulkan/spv/matmul_q4_0_mmq_cm1.spv`
- Modify: `tests/DotLLM.Tests.Unit/Vulkan/VulkanMatMulQ4_0MmqKernelTests.cs`

**Interfaces:**
- Consumes/produces the same activation, weight, and output layouts as Task 2.
- Uses the existing AMD cooperative-matrix feature, wave64, and accumulator-layout gates.

- [ ] Deferred: no CM1 specialization, because dp4a end-to-end measurements show no consistent improvement over existing F16 coopmat.

### Task 4: Benchmark, gate dispatch, and integrate only if ROI is positive

**Files:**
- Modify: `tests/DotLLM.Tests.Unit/Vulkan/VulkanMatMulQ4_0MmqKernelTests.cs`
- Modify: `src/DotLLM.Vulkan/VulkanTransformerModel.cs` only if the benchmark supports dispatch.
- Modify: `docs/QUANTIZATION.md` and `docs/PRECISION.md` only with measured outcomes.

**Interfaces:**
- Existing public model APIs remain unchanged; dispatch selects MMQ only for supported Q4_0 prefill shapes.

- [x] Measure corrected dp4a MMQ end-to-end including Q8_1 quantization against F16 coopmat/F32 GEMM. Median N=256, 7 trials × 12 launches: F16/MMQ = 0.141/0.156 ms (M=2048,K=2048), 0.545/0.675 ms (M=11776,K=2048), 0.787/0.777 ms (M=2048,K=11776).
- [x] Do not add dispatch: two shapes regress 11% and 24%; the third improves by only ~1%. CM1 work deferred. Earlier numbers used an invalid oracle and were superseded.
- [ ] Before any PR, broaden parity and run existing Q4_0 Vulkan tests; full unit suite and Debug/Release CI were not run for this isolated prototype.
- [x] Update local ledger and handoff; prototype remains unmerged in the issue worktree.
