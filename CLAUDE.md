# CLAUDE.md — dotLLM Project Guide

## Project Identity

**dotLLM** is an open-source, high-performance LLM inference engine written natively in C#/.NET. It targets transformer-based models (Llama, Mistral, Phi, Qwen, DeepSeek) with CPU (SIMD-optimized) and CUDA GPU backends. Not a wrapper — a ground-up implementation.

- **Repository**: https://github.com/kkokosa/dotLLM
- **Website**: https://dotllm.dev/ (published from private repo `kkokosa/dotllm-page` — do not edit site content from this repo)
- **License**: GPLv3
- **Target framework**: .NET 10
- **Languages**: C# + thin C/CUDA native library for GPU kernels

## Design Philosophy

1. **Native .NET first** — All orchestration, model loading, tokenization, sampling, scheduling, CPU compute in pure C#.
2. **Unmanaged memory for tensors** — `NativeMemory.AlignedAlloc` (64-byte). Zero GC allocations on inference hot path.
3. **Hybrid GPU architecture** — Thin native C/CUDA lib via `[LibraryImport]`. GPU memory as opaque `IntPtr` — tensor data never crosses P/Invoke boundary.
4. **Backend-pluggable** — `IBackend` interface, separate NuGet packages per backend (CPU, CUDA, ROCm).
5. **Parameterized architectures** — Single `TransformerBlock` handles Llama/Mistral/Phi/Qwen/DeepSeek via `ModelConfig`.
6. **Interpretability first-class** — Zero-cost hook points for activation capture, logit lens, SAE integration.
7. **Multi-GPU aware from day one** — Explicit device placement in all tensor operations, even before multi-GPU is implemented.

## Solution Structure

```
dotLLM/
├── CLAUDE.md                          # This file — always read
├── docs/                              # Detailed specs — read on demand per task
├── src/
│   ├── DotLLM.Core/                   # Interfaces, abstractions, tensor types, config
│   │   ├── Tensors/                   # ITensor, TensorShape, DType
│   │   ├── Backends/                  # IBackend, DevicePlacement
│   │   ├── Models/                    # IModel, IModelArchitecture, ModelConfig
│   │   ├── Attention/                 # IAttentionStrategy
│   │   ├── PositionEncoding/          # IPositionEncoding
│   │   ├── Sampling/                  # ISamplerStep, ILogitProcessor, IStopCondition
│   │   ├── Constraints/              # IDecodingConstraint, TokenMask
│   │   ├── Diagnostics/              # IInferenceHook, HookPoint
│   │   ├── Telemetry/                # IInferenceMetrics, IRequestTracer
│   │   └── Configuration/             # InferenceOptions, QuantizationType
│   ├── DotLLM.Models/                 # GGUF/SafeTensors loaders, model architectures, LoRA adapters
│   ├── DotLLM.Tokenizers/             # BPE, SentencePiece, HF parsers, chat templates
│   ├── DotLLM.Cpu/                    # CPU backend, SIMD kernels
│   ├── DotLLM.Cuda/                   # CUDA backend, P/Invoke interop
│   ├── DotLLM.Engine/                 # KV-cache, scheduler, samplers, constraints, speculative decoding, prefix cache
│   ├── DotLLM.Diagnostics/           # Hooks, activation capture, logit lens, SAE
│   ├── DotLLM.Telemetry/             # Metrics, tracing
│   └── DotLLM.Server/                 # ASP.NET OpenAI-compatible API, tool calling, rate limiting
├── native/                            # C/CUDA shared library (CMake)
│   ├── include/                       # dotllm_native.h
│   ├── src/cuda/                      # CUDA kernels
│   ├── src/cublas/                    # cuBLAS wrappers
│   ├── src/nccl/                      # Multi-GPU communication
│   └── hip/                           # ROCm compat (future)
├── tests/
│   ├── DotLLM.Tests.Unit/
│   └── DotLLM.Tests.Integration/
├── benchmarks/
│   └── DotLLM.Benchmarks/
└── samples/
    ├── DotLLM.Sample.Console/
    ├── DotLLM.Sample.Server/
    ├── DotLLM.Sample.ToolCalling/
    └── DotLLM.Sample.Interpretability/
```

## Code Style & Conventions (applies to ALL code)

- File-scoped namespaces.
- `readonly record struct` for small value types (TensorShape, DType, TokenId).
- `Span<T>` / `ReadOnlySpan<T>` over arrays in method signatures.
- `[MethodImpl(MethodImplOptions.AggressiveInlining)]` on small hot-path methods.
- `[SkipLocalsInit]` on performance-critical methods.
- XML doc comments on all public APIs.
- `<Nullable>enable</Nullable>` project-wide.
- GPU handles: `devicePtr`/`dPtr`. CPU: `hostPtr`/`hPtr`.
- `IAsyncEnumerable<T>` for streaming token generation.
- Composability over inheritance. Interfaces and records, not deep class hierarchies.

## JSON DTO Rules (System.Text.Json source generation)

- **Never express a default with a property initializer on an `init`-only property of a DTO that is
  deserialized through a source-generated context.** The initializer is silently dropped:

  ```csharp
  public sealed record Req {
      public bool Stream { get; init; } = true;   // arrives as FALSE
      public string Name { get; init; } = "";     // arrives as NULL
  }
  ```

  No warning, no error. Direct construction (`new Req { ... }`) still honours it, so a test that
  does not round-trip through JSON cannot see the bug.

- **The trigger is the `init` accessor, not `required` and not `record`** — measured, not assumed
  (`TrayJsonContextDefaultsTests`, .NET 10):

  | shape | source-generated | reflection-based |
  |---|---|---|
  | `{ get; init; } = x` on a `record` | **dropped** | honoured |
  | `{ get; init; } = x` on a `class` | **dropped** | honoured |
  | `{ get; set; } = x` | honoured | honoured |
  | `+ a required member` | **dropped** (no different) | honoured |

  The first three hits (`ModelPullRequest.Stream`, `TraySettings`, `ChatCompletionRequest.N`) all
  happened to sit on types that *also* had `required` members, which made `required` look causal.
  It is a correlate. Any `init` property with an initializer is affected, which is a far larger
  surface than the original rule described — and it is the house style, so it recurs.

- **The fix**: make the property nullable and resolve the default in code
  (`public int? N { get; init; }` + `public int ChoiceCount => N ?? 1;`). Switching to `set` also
  restores the initializer, but trades away immutability for a behaviour that depends on a
  serializer implementation detail — prefer nullable.
- `JsonContextDefaultsTests` guards `ServerJsonContext` and `TrayJsonContextDefaultsTests` guards
  the tray's two contexts. **If you add a JSON context, add the equivalent guard**: construct the
  type directly, deserialize `{}`, and compare — initializers are invisible to reflection, so
  direct construction is the only available oracle.

## Memory Management Rules

- **NEVER** allocate managed arrays for tensor data. Use `NativeMemory.AlignedAlloc` (64-byte for AVX-512, 32-byte for AVX2).
- `ArrayPool<T>.Shared` for temporary scratch buffers — return promptly.
- Model weights: memory-mapped via `MemoryMappedFile`. No managed heap copies. OS page cache provides cross-process weight sharing.
- All unmanaged memory wrapped in `IDisposable` with deterministic cleanup.
- Tensor metadata (shape, stride, pointer): structs, not classes.
- GC: Server GC, `SustainedLowLatency` mode during inference.

## Precision & Expansion Rules (user decisions, 2026-10-22, #1107)

These are hard rules. Breaking either one needs **strong measured evidence and the user's explicit sign-off**, recorded in
the issue/PR. Reference/baseline comparisons (tests, oracles, A/B measurements) are the only standing exception.

### 1. No FP32 tensor storage on hot paths

- FP32 gives no meaningful accuracy gain over FP16/BF16 almost anywhere in LLM inference. It doubles memory and bandwidth,
  and is slower on everything except legacy FP32-only hardware.
- **FP16/BF16 is the widest default** for anything stored or streamed: KV caches, activations, staging and scratch buffers,
  embedding/LM-head tables, recurrent/MTP state buffers, and inter-kernel tensors.
- **Always evaluate formats below FP16 too** (q8_0, q4_0, FP8/MXFP4 where the hardware supports them). Pick on measured
  memory *and* speed, and state per-token or per-tensor byte costs in the PR.
- *Accumulation* (in registers; no storage, no extra pass):
  - **Default F32** for norms (sum of squares), softmax and attention sums, long-KV attention, recurrent-state updates, and
    the combine step of split reductions. FP16's 65,504 ceiling and swamping make overflow or bias structural there.
  - **In compute-bound kernels** (tensor-core or packed-half GEMM), prefer F16 accumulation wherever it measures faster and
    passes KL/PPL parity against an F32-accumulate reference. For long K, accumulate in F16 over chunks and promote to F32
    every 64–256 terms.
  - Integer dot products (dp4a, VNNI, int8 MMA) accumulate in int32 by construction.
  - Stored F32 partials (split-K, split-KV) are storage and need this rule's sign-off.
  - Evidence and per-device choices live in `docs/PRECISION.md`.
- Model-declared FP32 state (e.g. an HF `mamba_ssm_dtype: float32`) is evidence to cite in the PR, not an automatic
  exemption.
- Existing FP32 stores on hot paths are tracked for removal in #1107 (e.g. Vulkan hybrid KV, CUDA MTP head KV, F32 staging,
  F32-widened embedding tables, CPU `SimpleKvCache`). Don't add new ones.

### 2. Quantized weights (and KV) run quantized — no expansion

- A quantized model's kernels must **read the quantized blocks directly** (dequantize in registers or shared memory inside
  the tile load), never expand weights or KV history into a wider stored copy: F16/F32 scratch, staged copies, or upload-time
  transcodes to a wider type.
- Expansion blows up VRAM/RAM and blocks models or contexts that should fit. Treat it as a **defect to remove, not a cost to
  budget around**.
- Where no in-place kernel exists yet for a quant type or shape, that is a gap to fill. Until it is filled, any expansion
  fallback must be bounded, admitted against free device memory (never spill), logged, and listed with its byte cost in the
  PR.
- Known expansions being removed: the full-history KV dequant scratch (fixed for Bonsai-2 prefill in #1094), the LM head
  over more than 8 rows (#1099), and the per-projection F16 weight dequant on prefill GEMMs (#495, audit in #1107; **fixed for CUDA MoE experts** by the in-place int8 MMQ of #2292, `DOTLLM_CUDA_MOE_MMQ=0` restores the widen fallback; dense weights still open).

### 3. Disk ↔ device transfers go direct

- Moving data between disk and a GPU must go **direct**, never via a system-RAM copy. That covers model weight loading,
  prefix-snapshot disk spill and restore, and any other large disk ↔ device transfer.
- The direct routes:
  - **Discrete GPUs:**
    - Windows: DirectStorage into a D3D12 resource imported into CUDA or Vulkan via external memory.
    - Linux: cuFile/GPUDirect Storage.
  - **UMA devices (Strix, Arc):** import the mmap'd or host pages zero-copy.
- A host bounce buffer (a pinned staging ring, or read-then-copy) is a **double allocation and an extra copy**. It
  needs measured justification and the user's sign-off, recorded in the issue or PR. Where a direct route doesn't exist
  yet for a platform or device, treat it as a gap to fill, and state the bounce path's cost (bytes, time) in the PR.

## Model & Fixture Storage Rules

**Model weights NEVER live in the repository, and are never committed.** There is **one model
store** (#1279) — every model, whether pulled by the CLI or by a test, has one physical copy:

| location | holds |
|---|---|
| `~/.dotllm/models/{org}/{repo}/` | **the** dotLLM model store: `dotllm model pull` *and* test downloads (`TestModelDownloader`; `$DOTLLM_TEST_CACHE_DIR` is only an override, e.g. for CI) |
| HF hub cache (`$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub`) | models fetched by `hf` / `huggingface_hub`; read in place, never re-downloaded |
| `~/.dotllm/quant-ladder/` | generated per-quantization coverage fixtures |
| `~/.dotllm/test-cache/` | **generated, non-model** test artefacts only: `corpora/`, `token-oracles/`, `mimo2-tiny*/`, `nanoquant-oracle/`, `littlebit-*/`. Model files here are legacy — still read, never written |

- **Tests resolve models through `TestFixtureResolver`** (env override → `~/.dotllm/models` →
  legacy `test-cache` → HF cache), never by a hardcoded store path. A hit outside
  `~/.dotllm/models` is hardlinked in when on the same volume, else used in place — never copied.
  Tests must not depend on following HF snapshot symlinks (Windows refuses some with
  `ERROR_UNTRUSTED_MOUNT_POINT`).
- `scripts/dedupe-models.ps1` (dry run by default, `-Apply` to act) finds duplicates across the
  stores by SHA-256, replaces them with hardlinks, and moves legacy `test-cache` models into
  `~/.dotllm/models`.
- **If a path inside the tree needs a model, symlink to the cache — never copy it in.**
- Reference fixtures from tests via the existing `DOTLLM_*_GGUF` environment overrides
  (see `docs/QUANT_FIXTURES.md`), not by relative path into the working tree.
- **Why this matters, beyond tidiness:** a single GGUF is 0.1–50 GB; git keeps a committed
  blob forever *even after deletion*, so one mistake permanently bloats every clone. The
  cache also lets the OS page cache share **one** on-disk copy across every process and
  worktree — the same property the mmap loading strategy above depends on.
- `.gitignore` carries an extension-level backstop (`*.gguf`, `*.safetensors`, `*.ckpt`,
  `*.pt`, `*.pth`, `*.onnx`, …) because the directory rules only cover the paths people
  remembered to use. **Do not add broad binary globs**: `*.spv` and `*.ptx` are tracked on
  purpose (216 compiled Vulkan/CUDA shaders are legitimate build artifacts).
- Activation/tensor dumps are scratch — write them under the session scratch dir or
  `.docs/`, never the repo root and never a drive root (a debug run once left four
  `C:\dotllm_qwen35_*` dump folders behind).
- Large *generated* corpora and results also stay out: `.docs/` is git-ignored and is where
  the wikitext corpus, sweep drivers and results tables live.

## SIMD & Vectorization Rules

- Foundation: `System.Numerics.Tensors.TensorPrimitives` for standard ops.
- Hot inner loops (quantized matmul, RoPE): `System.Runtime.Intrinsics` — prefer cross-platform `Vector128<T>`/`Vector256<T>`, use platform-specific (`Fma.MultiplyAdd`, `Avx2.MultiplyAddAdjacent`) only when measurably faster.
- Always provide scalar fallback.
- Align data: 64 bytes for AVX-512, 32 bytes for AVX2.

## GPU Interop Rules

- Native library: flat C API only (no C++ classes across boundary).
- `[LibraryImport]` (source-generated, .NET 7+), not `[DllImport]`.
- `[SuppressGCTransition]` for trivially short native calls.
- GPU memory: `nint` handles in C#. Native side owns pointer semantics.
- Coarse-grained API: `LoadTensors`, `Forward`, `Attention` — each call takes ms.
- Ship native binaries under `runtimes/{rid}/native/` per .NET RID conventions.

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| License | GPLv3 | Strong copyleft. |
| GPU interop | P/Invoke to custom C/CUDA lib | ManagedCUDA=GPLv3+unmaintained, ILGPU can't cuBLAS, Silk.NET no CUDA. |
| Tensor memory | `NativeMemory.AlignedAlloc` | Zero GC pressure. Enables mmap loading. |
| Model loading | Memory-mapped GGUF | OS demand-paging. 7GB loads in ms. |
| SIMD | TensorPrimitives + Intrinsics | Standard ops via TP; hand-tuned for quantized loops. |
| Runtime | JIT + Dynamic PGO default | Better steady-state than NativeAOT. AOT opt-in for edge/container deployment. |
| Model format | GGUF primary | Self-contained, quantization, HF ecosystem. |
| Attention | `IAttentionStrategy` | Kernel strategy (naive/flash/paged) separate from forward pass. Attention called directly in each backend. |
| Position encoding | `IPositionEncoding`, optional | RoPE, ALiBi, absolute, none. |
| Sampler | Composable `ISamplerStep` chain | Independent, reorderable, extensible. |
| Structured output | FSM/PDA logit masking | Guaranteed valid JSON/schema/regex. |
| Chat templates | Jinja2-subset interpreter | All formats, no per-model hardcoding. |
| Multi-GPU | TP via NCCL | Abstractions ready before implementation. |
| LoRA | Runtime, no merge | Instant switching, concurrent adapters. |
| Diagnostics | Hooks, zero-cost when off | HF-level interpretability in .NET. |
| Observability | `System.Diagnostics.Metrics` + `Activity` | Native OpenTelemetry, zero-cost. |

## Documentation Index

**Read the relevant doc(s) before starting work on a module.**

**Local handoff:** If `.docs/HANDOFF.md` exists, read it at session start before planning or editing. It is a private, git-ignored progress/task summary for the current local workspace. Maintain it when you discover durable progress, next tasks, benchmark results, or decision context. Use sibling files in `.docs/` such as `.docs/FUTURE_TASKS.md` for load-on-demand detail and link them from the handoff instead of bloating the summary.

| Topic | Document | Read when working on... |
|-------|----------|------------------------|
| System architecture & data flow | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Any major feature, onboarding |
| GGUF binary format & parsing | [docs/GGUF_FORMAT.md](docs/GGUF_FORMAT.md) | Model loading, GGUF parser |
| Quantization formats & kernels | [docs/QUANTIZATION.md](docs/QUANTIZATION.md) | Dequant, quantized matmul, model loading |
| Attention mechanisms | [docs/ATTENTION.md](docs/ATTENTION.md) | GQA, MHA, MQA, MLA, flash attention |
| Position encoding | [docs/POSITION_ENCODING.md](docs/POSITION_ENCODING.md) | RoPE, ALiBi, context extension |
| Model config & arch pattern | [docs/MODEL_CONFIG.md](docs/MODEL_CONFIG.md) | Adding model architectures |
| Tokenizers & chat templates | [docs/TOKENIZERS.md](docs/TOKENIZERS.md) | BPE, SentencePiece, templates, tool calling |
| Sampling pipeline | [docs/SAMPLING.md](docs/SAMPLING.md) | Sampler steps, beam search, stop conditions |
| Constrained decoding | [docs/CONSTRAINED_DECODING.md](docs/CONSTRAINED_DECODING.md) | JSON, schema, regex, grammar |
| Tool calling | [docs/TOOL_CALLING.md](docs/TOOL_CALLING.md) | Parsers, schema constraints, tool choice, CLI |
| KV-cache management | [docs/KV_CACHE.md](docs/KV_CACHE.md) | Paged attention, KV quant, prefix sharing |
| Batch scheduling | [docs/SCHEDULING.md](docs/SCHEDULING.md) | Continuous batching, preemption, priority |
| Speculative decoding | [docs/SPECULATIVE.md](docs/SPECULATIVE.md) | Draft-verify-accept, rollback |
| LoRA adapters | [docs/LORA.md](docs/LORA.md) | Adapter loading, multi-adapter serving |
| Diagnostics & interpretability | [docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md) | Hooks, logit lens, SAE |
| Telemetry & observability | [docs/TELEMETRY.md](docs/TELEMETRY.md) | Metrics, request tracing |
| CLI reference | [docs/CLI.md](docs/CLI.md) | Any `dotllm` command/option, `--help` text, device spec, KV sizing flags, env vars (tables are generated; `CliHelpTests` guards them) |
| Server & API | [docs/SERVER.md](docs/SERVER.md) | Endpoints, rate limiting, warm-up |
| Anthropic Messages API | [docs/ANTHROPIC_API.md](docs/ANTHROPIC_API.md) | `/v1/messages`, content blocks, streaming events, mapping |
| Windows system tray | [docs/TRAY.md](docs/TRAY.md) | Tray app, server lifecycle/ownership, autostart, packaging, updates |
| Releases, dev channel, NuGet/dnx | [docs/PACKAGING.md](docs/PACKAGING.md) | Release workflow, versioning, checksums/attestation, package ids |
| Warm-up | [docs/WARMUP.md](docs/WARMUP.md) | Startup warm-up, JIT compilation, CUDA warm-up |
| GPU inference | [docs/GPU.md](docs/GPU.md) | GPU forward pass, weight loading, KV-cache, CLI |
| CUDA backend | [docs/CUDA.md](docs/CUDA.md) | PTX architecture, P/Invoke, kernel conventions, build |
| Multi-GPU | [docs/MULTI_GPU.md](docs/MULTI_GPU.md) | Tensor/pipeline parallelism, NCCL |
| Native AOT deployment | [docs/AOT.md](docs/AOT.md) | AOT publishing, trimming, deployment |
| dotLLM vs llama.cpp comparisons | [docs/COMPARISONS.md](docs/COMPARISONS.md) | Quoting or updating any cross-engine number: every figure sourced, with hardware, build hashes, ranges, caveats, needs-re-measure list |
| Perplexity & llama.cpp comparison | [docs/PERPLEXITY.md](docs/PERPLEXITY.md) | Quality measurement, corpus fixtures, CRLF trap (#506) |
| Precision | [docs/PRECISION.md](docs/PRECISION.md) | Storage/accumulator formats per op and device, KV formats, Keep-FP32 list, #1107 evidence and violation inventory |
| OVHcloud Olala | [docs/OLALA.md](docs/OLALA.md) | Mamba-3 MIMO + differential TPA + latent MoE hybrid, safe2 quant, F32-state exception, oracle |
| Edge0 pack format / latent MoE | [docs/EDGE0_PACK_FORMAT.md](docs/EDGE0_PACK_FORMAT.md) | Edge0-145B support: strata pack v3 files, expert record layout, D/U groups, Q3_K column scale (epic #1966) |
| Neutrino-2 `.weights` format | [docs/NEUTRINO2_FORMAT.md](docs/NEUTRINO2_FORMAT.md) | Neutrino-2 (Fermion re-encoded Inkling-2-Mini): Mac/server containers, r51 rotation, nf/q8_g64/trellis codecs, provenance rules (epic #2494) |
| Embeddings (RAG) survey | [docs/EMBEDDINGS.md](docs/EMBEDDINGS.md) | Embedding models, `dotllm embed`, `/v1/embeddings`, encoder perf, quality gate |
| Implementation roadmap | [docs/ROADMAP.md](docs/ROADMAP.md) | Planning, task sequencing |

## Development Workflow

All development follows an issue-driven workflow.

1. **Every task starts with a GitHub issue.** Before writing code, a GitHub issue must exist describing the work with acceptance criteria and relevant roadmap/doc references.
2. **Dedicated branch per issue.** Branch from `main` using: `issue/{number}-{short-kebab-description}` (e.g., `issue/7-gguf-loader`).
3. **Commits reference the issue.** Include `(#{number})` in commit messages.
4. **PRs close the issue.** Use `Closes #{N}` in the PR description. PR targets `main`.
5. **One issue, one branch, one PR.** If scope grows, split into a new issue.
6. **Read the relevant docs first.** Before starting, read docs listed in the Documentation Index for the module being implemented.
7. **Keep README in sync.** When a PR completes a roadmap step, update `docs/ROADMAP.md` (add `:white_check_mark:` to the step) and `README.md` (bump the step count in the Roadmap table, e.g., "4/9" → "5/9"; when a phase completes change status to "Done"; add a News entry for significant milestones).
8. **Keep the support matrix current.** When a PR adds a model architecture, or changes (adds, optimises, removes, breaks) its support on any device, update the Device support table in `docs/SUPPORTED_MODELS.md` in the same PR. The rules are in [AGENTS.md](AGENTS.md#keep-docssupported_modelsmd-current).

### Working through large pre-existing feature branches

When a long-lived experimental branch (e.g. `feature/mamba-3`, `feature/qwen3.6`) needs to be decomposed into small, reviewable PRs:

1. **Maintain a `dev` branch** off `main`. `dev` is the integration mirror that tracks the latest in-progress code while keeping individual PRs to upstream small and focused.
2. **As each focused PR is opened against upstream `main`, merge the same commits into `dev`** — **only when `dev` does not already contain equivalent content via prior WIP commits.** If `dev` already has the content (e.g. the PR was extracted from a WIP commit that is itself on `dev`), the merge produces add/add conflicts and gives no incremental tracking value. In that case skip the merge and let `dev` re-sync naturally once the PR lands upstream and `forked-from/main` advances. The merge step exists for PRs that introduce content `dev` lacks (e.g. new tests authored during extraction, scope adjustments, or workflow-only commits like the CLAUDE.md updates).
3. **Use `git diff dev...feature/<name>` to see what is still uncovered** in the source branch. Each remaining diff hunk is a candidate for the next issue / PR pair.
4. **Work one source branch to completion before moving to the next.** When `feature/<name>` is fully covered by extracted PRs, move on to the branch that built on top of it (e.g. `feature/qwen3.6` after `feature/mamba-3`).
5. **Do not push direct commits to `dev`.** Only merge from extracted PR branches — that keeps `dev`'s history reflecting the actual upstream-ready chunks, and the diff against `feature/<name>` continues to mean "what's left to extract".

### Preview / unmerged-runtime optimizations (the `dev-dotnet11` track)

Some optimizations depend on **.NET runtime intrinsics that we have PR'd but that are not yet in a
shipping (RC/final) mainstream .NET release** — currently the AVX-512 work in `C:\dotnet-runtime`:
`feature/avxvnni.v512` (**`AvxVnni.V512`** / VPDPBUSD-512) and `feature/avx512bf16`
(**`Avx512Bf16`** / VDPBF16PS). These can be the key to topping the performance stakes, but **we
cannot assume they are available to everyone until they reach RC/final**. So we keep two parallel
tracks:

- **`main` / `dev` (the default):** optimize for **currently-shipping intrinsics only** — APIs
  present in the pinned mainstream SDK (`global.json` = .NET 10). Anything that builds and runs for
  every user. This is where normal development happens; **this is the priority track.** (E.g. the
  mainstream `Avx512Vnni` / VPDPBUSD path lives here.)
- **`dev-dotnet11` (preview track):** the integration base for optimizations that **require the
  preview-runtime APIs**. Built/tested against the dogfood SDK in `C:\dotnet-runtime` (use
  `C:\dotnet-runtime\dotnet.cmd`, or point `DOTNET_ROOT` at its built
  `artifacts\bin\testhost\net11.0-windows-Release-x64`). Existing preview work to integrate here:
  `issue/322-q8-avx512-vnni-net11`, `issue/321-q8-vnni-outer-product`, `issue/q8-bf16-prefill-e2e`,
  and the Vulkan f16/bf16 issues (#233/#235/#238). A dedicated agent can "fill operator gaps" on
  this track using the PR'd intrinsics.

**Merge direction is ONE-WAY:**
- Mainstream → preview: regularly merge `dev` **into** `dev-dotnet11` to keep it current.
- Preview → mainstream: **do NOT merge `dev-dotnet11`'s preview-dependent changes back into
  `dev`/`main` until the runtime APIs they use ship in a mainstream RC/final release.** When an API
  ships, retarget that optimization to the mainstream API (or `#if`/`IsSupported`-gate it with a
  mainstream fallback) and only then extract it as a normal PR onto `dev`/`main`.
- Prefer writing preview-track kernels so they **degrade gracefully**: gate on `*.IsSupported` with a
  mainstream-supported fallback, so the same code path can move to `dev` unchanged once the API lands.

Do not block a mainstream optimization on a preview one: if both a current-support and a
preview-only implementation exist, ship the current-support version on `dev` and keep the faster
preview variant parallel on `dev-dotnet11`.

### Pinging idle upstream PRs

If a PR to upstream sits without maintainer activity for **two weeks**, post a polite re-ping summarising current status (CI state, threads resolved, anything still pending). Fortnightly cadence — not weekly.

## Cross-Backend Critical Bugs

**If a critical correctness bug is identified in one backend (CPU/CUDA/Vulkan/HIP) and the same logic is duplicated in other backends, ALL affected backends MUST be fixed in the same change before the diagnostic information is lost — even if the active task only targets one backend.** This takes priority over narrowing of focus or "out of scope" demarcations:

- Critical-bug fixes propagate across backends. Inconsistent backends silently degrade quality and burn debugging time on the next backend the bug surfaces in.
- When fixing, search for the routine across `src/DotLLM.Cpu/`, `src/DotLLM.Cuda/`, `src/DotLLM.Vulkan/`, `src/DotLLM.Hip/`, `native/kernels/`, and `native/vulkan/shaders/` before declaring done.
- Add a regression test that **discriminates** between the broken and fixed forms — tests using degenerate shapes (e.g. NKHead=1 where `vh/N` and `vh%N` coincide) cannot catch broadcast-style bugs and have already let one bug ship.
- If a parallel agent is working on a backend listed in a task's "do not touch" surface, document the cross-backend fix you applied so they can pick it up; do NOT defer the fix.
- Reference llama.cpp's CPU implementation (`ggml/src/ggml-cpu/ops.cpp`) as the authoritative source for any GGUF-format model op semantics — including head-broadcast conventions, sign conventions, and accumulator placement.

## Prove the Test Can Fail

**For any test guarding a correctness invariant, DEMONSTRATE that it fails against a wrong implementation, and record how in the PR body.** Claiming a test discriminates is not evidence that it does — three times this rule was asserted and wrong, twice caught only by an explicit check, once not caught for months.

Two accepted methods:

- **Mutation** — apply a deliberate wrong implementation, re-run, confirm the test fails. Best for logic. List which mutants were applied and which died.
- **Substitution** — swap the component for a plausible wrong alternative *on real data* and confirm the output actually differs. Best for data-dependent paths.

**Substitution is not optional for data-dependent tests: a strong assertion over weak fixture data still cannot fail.** A real-GGUF pre-tokenizer parity test passed CI, its author's testing and a review — then was shown to produce byte-identical token ids when the pipeline was forcibly swapped, because neither vocabulary contained a single multi-digit token, so the very construct under test was unobservable. The assertion was fine; the *fixture* could not distinguish right from wrong.

A surviving mutant is a finding, not a failure — it usually converts into a one-line test guarding real behaviour.

**Scope:** correctness gates only — tests whose name or issue claims a guarantee. A smoke test is allowed to be a smoke test. This generalizes the per-type negative-control standard already mandated for quantization (issue #344, "the test must be shown to fail against a deliberately broken implementation"); keep the two consistent.

**Weak assertions to distrust on sight:** `IsFinite`, non-empty, non-constant, `> 0`, and fixed tolerances where the bound should scale with the reduction length (√K). A months-old attention bug survived behind "logits are finite and non-constant".

## What Claude Should Know

- **Author**: Konrad — expert .NET dev, "Pro .NET Memory Management" (2nd ed.), MVP, 20+ yrs perf. AI/agents at Nethermind. Do NOT over-explain .NET basics.
- **Priority**: Correctness then Performance then Extensibility. Every allocation matters. Benchmark before/after kernel changes.
- **SIMD kernels**: Verify numerical accuracy against scalar reference first, then optimize.
- **GGUF**: Spec is source of truth. Check llama.cpp when in doubt.
- **CUDA**: Reference llama.cpp `ggml-cuda/` for proven kernels.
- **New architectures**: Verify against HuggingFace transformers for correctness.
- **Native API**: Keep minimal and stable. Changes require cross-platform rebuild.
- **Diagnostics/hooks**: Zero overhead when disabled. Null check, not event pattern.
- **Telemetry**: Zero overhead when no listener.
- **Device placement**: Always explicit. Never implicit "current device."
- **Before implementing**: Read the relevant doc from the index above.
