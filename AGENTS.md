# Agent Instructions

Codex and other repository agents should read `CLAUDE.md` first for the project architecture, coding standards, and workflow rules.

If `.docs/HANDOFF.md` exists, read it at session start before planning or editing. `.docs/` is a private, git-ignored local handoff folder for concise progress and next tasks. Maintain `.docs/HANDOFF.md` when durable progress, benchmark results, or task context changes. Use sibling files such as `.docs/FUTURE_TASKS.md` for longer load-on-demand notes and link them from the handoff.

## Keep `docs/SUPPORTED_MODELS.md` current

When a change adds a model architecture, or adds, optimises, removes or breaks support for one on any device, update the [Device support](docs/SUPPORTED_MODELS.md#device-support) table in the same PR:

- Every `Architecture` enum variant has a row. A new variant needs a new row.
- Re-rate the affected CPU, CUDA and Vulkan cells using the tier rubric above the table. Highly-Optimised requires recorded performance numbers; record them in the docs in the same PR.
- Update the Notes column when a feature lands or is found missing (MTP, DFlash, speculative decoding, attention variant, KV-cache modes, vision, per-device limits).
- Write `?` for anything you have not verified. Remove a suspected-issue footnote once it is fixed or disproved.
- Correct the technical matrix and per-architecture notes if the change makes them wrong, and update the "Last reviewed" line when you re-check the whole table.

## GPU tests need the GPU lock (`DOTLLM_GPU_TESTS`)

The dev box's GPU (and CPU benchmarking) is shared: any run that creates a Vulkan or CUDA device must hold the
machine-wide ResourceLock locks (`gpu`, `cpu-bench`). The test suite enforces this itself (#2190):

- Every native entry point that probes or creates a device (`VulkanDevice.IsAvailable/Create`,
  `CudaDevice.IsAvailable/GetDeviceCount/GetDevice/TryGetDriverVersion`, `CudaContext.Create`, `CudaBackend`)
  calls a test gate first. Unless **`DOTLLM_GPU_TESTS=1`** is set, the gate refuses before any native call and the
  test is reported as **skipped**: "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)".
  CI (`CI` true/1 or `GITHUB_ACTIONS` true) is unaffected.
- **Set `DOTLLM_GPU_TESTS=1` only in a process that currently holds the lock**, for the duration of that run, never
  in a profile, shell rc or persistent environment. Scripts that take the lock (`scripts/*` using `gpu-lock.sh`,
  `parity_model_sweep.py`) set it themselves after acquiring.
- A class whose constructor or fixture probes the GPU is skipped as a whole when the variable is unset, including its
  CPU-only tests; run those through a CPU-only filter or with the lock held.
- **Filter by exact namespace-qualified class**: `--filter "FullyQualifiedName~DotLLM.Tests.Unit.Vulkan.VulkanNvfp4Tests."`
  (trailing dot so a prefix of a longer class name cannot match). `FullyQualifiedName=<class>` matches nothing, and a
  loose substring such as `~NemotronH` or `~Lora` also matches Vulkan/CUDA classes.
- **A run only counts if its executed count is non-zero.** `dotnet test` exits 0 on "no test matches", and an unset
  variable turns GPU tests into skips. Read `Passed:` / `Skipped:` / `Total:` in the summary before trusting a green result.
