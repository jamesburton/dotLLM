# F16 shift-shader fix report

## Problem
`F16Shift_NearSaturation_IsFiniteAndSaturated_NeverInfinity` failed (delta 1, -1, 3): `rope_shift_kv_f16.comp` stored the rotated K with a plain
`float16_t(...)` conversion. Rotation preserves the pair norm, so a component can reach sqrt(2) * 65504 and the plain conversion gives +-Inf.

## Fix
`native/vulkan/shaders/rope_shift_kv_f16.comp`: new `toHalfRne(float)` = clamp to +-65504 then convert (NaN passes through); both stores use it.
Round-to-nearest-even for in-range values, saturation (never infinity) above. `native/vulkan/spv/rope_shift_kv_f16.spv` regenerated with
`glslc --target-env=vulkan1.2 -O`. Also committed: the F16 shift tests and CHUNK_REUSE.md backend-tag notes already in the tree.

## Verification
- CPU-only `F16ChunkBackendTests` (Gpu class excluded): 16 passed, 0 failed.
- GPU: ran only after `gpu-lock.sh acquire` succeeded, chained with `&&`; lock released afterwards. `F16ChunkBackendTestsGpu`: 12 passed, 0 failed.

## Incident (earlier red run)
The earlier red run used `acquire ...; dotnet test` (semicolon), so after the acquire timed out the GPU tests ran WITHOUT the lock while `flint-q8kv`
held it (6 s run; 4 pass, 3 fail). Possible, unlikely, interference with their KL probe. Fixed by `&&` chaining.
