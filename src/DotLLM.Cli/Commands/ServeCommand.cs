using System.ComponentModel;
using System.Diagnostics;
using DotLLM.Engine;
using DotLLM.HuggingFace;
using DotLLM.Server;
using Spectre.Console;
using Spectre.Console.Cli;

namespace DotLLM.Cli.Commands;

/// <summary>
/// Launch the OpenAI-compatible API server with a built-in web chat UI.
/// </summary>
internal sealed class ServeCommand : AsyncCommand<ServeCommand.Settings>
{
    public sealed class Settings : DotLLM.Cli.Helpers.KvQuantSettings
    {
        /// <summary>Path to a GGUF file or HuggingFace repo ID.</summary>
        [CommandArgument(0, "[model]")]
        [Description("Path to a GGUF file or HuggingFace repo ID. Omit to start without a model (load from UI).")]
        public string? Model { get; set; }

        /// <summary>Port to listen on.</summary>
        [CommandOption("--port|-p")]
        [Description("TCP port to listen on (default 8080). 'dotllm ps' / 'stop' use the same default.")]
        [DefaultValue(8080)]
        public int Port { get; set; } = 8080;

        /// <summary>Host to bind to.</summary>
        [CommandOption("--host")]
        [Description("Address to bind (default localhost = loopback only). Use 0.0.0.0 to serve the network - the inference endpoints are unauthenticated, so pair that with a firewall or reverse proxy. /metrics is on by default for loopback binds only.")]
        [DefaultValue("localhost")]
        public string Host { get; set; } = "localhost";

        /// <summary>Compute device.</summary>
        [CommandOption("--device|-d")]
        [Description(DotLLM.Cli.Helpers.DeviceCli.OptionHelp + " A model profile's device overrides it for that model.")]
        [DefaultValue("auto")]
        public string Device { get; set; } = "auto";

        /// <summary>Number of GPU layers for hybrid offloading.</summary>
        [CommandOption("--gpu-layers")]
        [Description(DotLLM.Cli.Helpers.GpuLayersConverter.OptionHelp)]
        [System.ComponentModel.TypeConverter(typeof(DotLLM.Cli.Helpers.GpuLayersConverter))]
        public int? GpuLayers { get; set; }

        /// <summary>Routed-expert placement on CUDA (issue #1070).</summary>
        [CommandOption(DotLLM.Cli.Helpers.MoeOffloadCli.ModeOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.ModeHelp)]
        public string? MoeOffload { get; set; }

        /// <summary>VRAM expert-cache size in MiB (issue #1070).</summary>
        [CommandOption(DotLLM.Cli.Helpers.MoeOffloadCli.CacheMibOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.CacheMibHelp)]
        public string? MoeCacheMib { get; set; }

        /// <summary>Expert-cache replacement policy (issue #1070).</summary>
        [CommandOption(DotLLM.Cli.Helpers.MoeOffloadCli.PolicyOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.PolicyHelp)]
        public string? MoeCachePolicy { get; set; }

        /// <summary>Where uncached offloaded experts run (issue #1071).</summary>
        [CommandOption(DotLLM.Cli.Helpers.MoeOffloadCli.ColdOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.ColdHelp)]
        public string? MoeCold { get; set; }

        /// <summary>CPU cold-expert worker threads (issue #1071).</summary>
        [CommandOption(DotLLM.Cli.Helpers.MoeOffloadCli.CpuThreadsOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.CpuThreadsHelp)]
        public int? MoeCpuThreads { get; set; }

        /// <summary>llama.cpp <c>--cpu-moe</c>: every MoE layer's experts on the CPU (issue #1071).</summary>
        [CommandOption(DotLLM.Cli.Helpers.MoeOffloadCli.CpuMoeOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.CpuMoeHelp)]
        [DefaultValue(false)]
        public bool CpuMoe { get; set; }

        /// <summary>llama.cpp <c>--n-cpu-moe N</c>: the first N layers' experts on the CPU (issue #1071).</summary>
        [CommandOption(DotLLM.Cli.Helpers.MoeOffloadCli.NCpuMoeOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.NCpuMoeHelp)]
        public int? NCpuMoe { get; set; }

        /// <summary>Re-run the MoE offload cost calibration (issue #1071).</summary>
        [CommandOption(DotLLM.Cli.Helpers.MoeOffloadCli.CalibrateOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.CalibrateHelp)]
        [DefaultValue(false)]
        public bool MoeCalibrate { get; set; }

        /// <summary>
        /// The raw MoE offload option values (issues #1070, #1071). The served context (<see cref="CtxSize"/>, <c>--ctx-size</c>,
        /// #1068) is also the context the offload budget reserves KV cache for; 0 or unset keeps the default.
        /// </summary>
        public DotLLM.Core.Moe.MoeCliValues MoeValues => new(MoeOffload, MoeCacheMib, MoeCachePolicy, MoeCold, MoeCpuThreads,
            CpuMoe, NCpuMoe, MoeCalibrate, CtxSize is > 0 ? CtxSize : null);

        /// <summary>CPU thread count.</summary>
        [CommandOption("--threads")]
        [Description("CPU threads for inference. 0 = auto (all cores); 1 = single-threaded.")]
        [DefaultValue(0)]
        public int Threads { get; set; }

        /// <summary>Decode thread count.</summary>
        [CommandOption("--decode-threads")]
        [Description("CPU threads for the decode phase. 0 = auto (capped at the memory-channel count, since decode is bandwidth-bound).")]
        [DefaultValue(0)]
        public int DecodeThreads { get; set; }

        /// <summary>Quantization filter.</summary>
        [CommandOption("--quant|-q")]
        [Description("Quantization filter when multiple GGUF files exist (e.g., Q4_K_M, Q8_0).")]
        public string? Quant { get; set; }

        /// <summary>Model variant tag (#2105).</summary>
        [CommandOption("--variant")]
        [Description("Serve a variant of the base model from the variants index (e.g. 'abliterated'; 'abliterated:kelsey' picks a producer) instead of stock. The model argument is then the BASE repo, optionally 'owner/repo:quant'. The pinned file is downloaded if missing and its sha256 is verified. A variant the index lacks is an error, never a fallback to stock. A model profile's 'variant' does the same per model. See 'dotllm model variants'.")]
        public string? Variant { get; set; }

        /// <summary>KV-cache key quantization type.</summary>
        [CommandOption("--cache-type-k")]
        [Description(DotLLM.Cli.Helpers.KvStorageCli.CacheTypeKHelp)]
        public string? CacheTypeK { get; set; }

        /// <summary>KV-cache value quantization type.</summary>
        [CommandOption("--cache-type-v")]
        [Description(DotLLM.Cli.Helpers.KvStorageCli.CacheTypeVHelp)]
        public string? CacheTypeV { get; set; }

        /// <summary>Disable prompt caching (enabled by default).</summary>
        [CommandOption("--no-prompt-cache")]
        [Description("Disable prompt caching (KV state reuse across turns/requests). On by default.")]
        [DefaultValue(false)]
        public bool NoPromptCache { get; set; }

        /// <summary>Maximum number of cached sessions for prompt caching.</summary>
        [CommandOption("--prompt-cache-size")]
        [Description("Maximum number of cached sessions (prompt prefixes) kept for reuse. Default 4.")]
        [DefaultValue(4)]
        public int PromptCacheSize { get; set; } = 4;

        /// <summary>Prefix-cache retention policy (issue #1654).</summary>
        [CommandOption("--prompt-cache-policy")]
        [Description("Prefix-cache retention policy: agent (default; a conversation survives about its own length of other prompt tokens, " +
                     "side requests run without truncating it, recurrent models checkpoint at the last user message and after the reply) or lru (least recently used; any hit may truncate an entry). Env DOTLLM_PREFIX_POLICY.")]
        public string? PromptCachePolicy { get; set; }

        /// <summary>Disable warm-up (enabled by default).</summary>
        [CommandOption("--no-warmup")]
        [Description("Disable warm-up passes at startup. When enabled (default), dummy inference runs trigger JIT compilation.")]
        [DefaultValue(false)]
        public bool NoWarmup { get; set; }

        /// <summary>Number of warm-up iterations.</summary>
        [CommandOption("--warmup-iterations")]
        [Description("Number of warm-up iterations (default: 3). More iterations improve JIT optimization via Dynamic PGO.")]
        [DefaultValue(3)]
        public int WarmupIterations { get; set; } = 3;

        /// <summary>Suppress automatic browser opening.</summary>
        [CommandOption("--no-browser")]
        [Description("Don't auto-open the browser.")]
        [DefaultValue(false)]
        public bool NoBrowser { get; set; }

        /// <summary>Disable the built-in web chat UI. Serve API endpoints only.</summary>
        [CommandOption("--no-ui")]
        [Description("Disable the built-in web chat UI. Only serve API endpoints.")]
        [DefaultValue(false)]
        public bool NoUi { get; set; }

        /// <summary>Disable paged KV-cache (enabled by default for serve).</summary>
        [CommandOption("--no-paged")]
        [Description("Disable the paged KV cache and use contiguous per-request caches instead. Default (paged): fixed-size blocks allocated on demand with prefix sharing, so memory tracks live tokens. Models without a uniform per-layer KV width always use the contiguous cache.")]
        [DefaultValue(false)]
        public bool NoPaged { get; set; }

        /// <summary>Draft model for speculative decoding.</summary>
        [CommandOption("--speculative-model|--draft-model")]
        [Description("Path or HuggingFace repo ID for a draft model. Enables speculative decoding for faster generation. Must share vocabulary with the main model.")]
        public string? SpeculativeModel { get; set; }

        /// <summary>Number of draft candidates per speculative step.</summary>
        [CommandOption("--speculative-k|--draft-tokens")]
        [Description("Number of draft tokens per speculative step (K). Default 3. Also used as K for MTP.")]
        public int? SpeculativeK { get; set; }

        /// <summary>Prompt-lookup (n-gram) speculative decoding (issue #1293).</summary>
        [CommandOption("--prompt-lookup|--lookup")]
        [Description("Prompt-lookup speculative decoding: drafts are copied from earlier prompt/output text where the last tokens recur, and verified by the model " +
                     "(greedy; on Vulkan, and on CPU past 2,048 keys, text can differ from plain decode where tokens nearly tie, see docs/SPECULATIVE.md). Needs no draft model; pays off on code edits and other self-repeating output. " +
                     "Greedy requests only; a draft model or an MTP head takes priority.")]
        [DefaultValue(false)]
        public bool PromptLookup { get; set; }

        /// <summary>Maximum prompt-lookup drafts per round.</summary>
        [CommandOption("--lookup-draft")]
        [Description("Maximum drafts per prompt-lookup round. Default 8.")]
        [DefaultValue(DotLLM.Engine.PromptLookupOptions.DefaultDraftTokens)]
        public int LookupDraft { get; set; } = DotLLM.Engine.PromptLookupOptions.DefaultDraftTokens;

        /// <summary>Longest suffix matched by prompt lookup.</summary>
        [CommandOption("--lookup-ngram")]
        [Description("Longest context suffix (tokens) prompt lookup matches; shorter matches down to 2 tokens are used when it does not recur. Default 6.")]
        [DefaultValue(DotLLM.Engine.PromptLookupOptions.DefaultMaxNgram)]
        public int LookupNgram { get; set; } = DotLLM.Engine.PromptLookupOptions.DefaultMaxNgram;

        /// <summary>The prompt-lookup settings, or null when <see cref="PromptLookup"/> is off.</summary>
        public DotLLM.Engine.PromptLookupOptions? PromptLookupOptions
            => PromptLookup ? DotLLM.Engine.PromptLookupOptions.Create(LookupDraft, LookupNgram) : null;

        /// <summary>Accepted for back-compat: MTP is already on by default for models with an embedded head.</summary>
        [CommandOption("--mtp")]
        [Description("Multi-Token Prediction (MTP) self-speculative decoding is ON by default for serve when the loaded GGUF carries an " +
                     "embedded MTP head (nextn.* tensors) and no --speculative-model is given and --expected-concurrency is below 5 " +
                     "(adaptive: it backs off when drafts stop paying). --mtp is accepted for back-compat and only changes the startup log; " +
                     "it does not override those rules. Use --no-mtp to opt out. Tradeoff: while MTP is active the continuous-batch " +
                     "scheduler is off for this model.")]
        [DefaultValue(false)]
        public bool Mtp { get; set; }

        /// <summary>Opt out of the default-on MTP self-speculative decoding.</summary>
        [CommandOption("--no-mtp")]
        [Description("Disable the default-on MTP self-speculative decoding for models with an embedded MTP head (keeps the continuous-batch " +
                     "scheduler available for concurrent clients).")]
        [DefaultValue(false)]
        public bool NoMtp { get; set; }

        /// <summary>Explicit MTP head GGUF for architectures that ship it as a separate file (qwen4exp).</summary>
        [CommandOption("--mtp-head")]
        [Description("Path of a separate MTP head GGUF (qwen4exp ships it as mtp-*.gguf beside the quantisation folders). Default: auto-detected in the model's " +
                     "directory and the one above it (a head that does not fit the device is declined with a startup message and serving continues without it).")]
        public string? MtpHead { get; set; }

        /// <summary>Inkling 2 DSpark drafter GGUF (issue #2039).</summary>
        [CommandOption("--dspark")]
        [Description("Path of the Inkling 2 DSpark drafter GGUF (dspark-Inkling-2-Mini-Q8_0.gguf). It takes the MTP slot behind the adaptive gate. Default: a dspark-*.gguf beside the model is auto-attached " +
                     "(an environment switch opts it out, see the environment table); an explicit path that cannot be attached refuses to start, an auto-detected one is logged and ignored.")]
        public string? DSpark { get; set; }

        /// <summary>DFlash / DFlash2 drafter GGUF (issue #1175).</summary>
        [CommandOption("--dflash")]
        [Description("Path of a DFlash / DFlash2 drafter GGUF (arch 'dflash'). It takes the MTP slot; qwen35 targets on CPU, CUDA or Vulkan (drafter on the CPU).")]
        public string? DFlash { get; set; }

        /// <summary>How reasoning output is split from the answer (#767).</summary>
        [CommandOption("--reasoning-format")]
        [Description("How thinking output is separated from the answer: auto (default; split into reasoning_content + content when the chat " +
                     "template opens a <think> block or the model emits one), deepseek (as auto, and <think> blocks are recognised anywhere in the " +
                     "output), none (raw output in content, </think> included). Requests may override with reasoning_format.")]
        [DefaultValue("auto")]
        public string ReasoningFormat { get; set; } = "auto";

        /// <summary>Default thinking budget (#1292).</summary>
        [CommandOption("--reasoning-budget|--thinking-budget")]
        [Description("Thinking token budget (llama.cpp semantics): -1 unlimited (default), 0 end thinking immediately, N at most N thinking " +
                     "tokens, then --reasoning-budget-message and the close tag are forced and the answer continues. Requests override with " +
                     "thinking_budget_tokens (Anthropic: thinking.budget_tokens).")]
        [DefaultValue(-1)]
        public int ReasoningBudget { get; set; } = -1;

        /// <summary>Text forced before the close tag when the thinking budget runs out (#1292).</summary>
        [CommandOption("--reasoning-budget-message")]
        [Description("Text forced before the end-of-thinking tag when the thinking budget runs out (default none).")]
        public string? ReasoningBudgetMessage { get; set; }

        /// <summary>Answer reserve added to max_tokens with a thinking budget (#1292).</summary>
        [CommandOption("--reasoning-answer-reserve")]
        [Description("With a thinking budget, max_tokens is raised to at least budget + this so the answer is not truncated " +
                     "(default 8192; 0 = llama.cpp: the budget counts inside max_tokens). The context window still caps it.")]
        [DefaultValue(8192)]
        public int ReasoningAnswerReserve { get; set; } = 8192;

        /// <summary>Output cap for requests that send none.</summary>
        [CommandOption("--max-tokens")]
        [Description("Output tokens for a request that sends no max_tokens (default 16384, 1 to 1048576). " +
                     "A request value, a model profile and POST /v1/config override it; the context window always caps it.")]
        [DefaultValue(DotLLM.Server.SamplingDefaults.DefaultMaxTokens)]
        public int MaxTokens { get; set; } = DotLLM.Server.SamplingDefaults.DefaultMaxTokens;

        /// <summary>Expected number of concurrent decode streams; 5 or more enables the Vulkan continuous-batch scheduler.</summary>
        [CommandOption("--expected-concurrency")]
        [Description("Expected number of concurrently decoding requests. At 5 or more, Vulkan hybrid models serve through the continuous-batch " +
                     "scheduler (measured +73% aggregate decode throughput at 8 concurrent on Tev1-4B; parity at 4 or fewer). At 5 or more, default-on MTP is dropped for the model. " +
                     "0 (default) keeps the serial per-request path. DOTLLM_VK_SCHEDULER=0|1 overrides.")]
        [DefaultValue(0)]
        public int ExpectedConcurrency { get; set; }

        /// <summary>Per-request message-count cap (#835).</summary>
        [CommandOption("--max-messages")]
        [Description("Maximum messages accepted per chat request on /v1/chat/completions and /v1/messages. Default 8192; 0 = unlimited. " +
                     "Falls back to the DOTLLM_MAX_MESSAGES environment variable; the flag wins. The prompt-length-vs-context check still applies.")]
        public int? MaxMessages { get; set; }

        /// <summary>Image input: most images per request (#2035).</summary>
        [CommandOption("--max-images")]
        [Description("Image input (vision models): most images one chat request may carry. Default 16. Falls back to DOTLLM_IMAGE_MAX_IMAGES; the flag wins.")]
        public int? MaxImages { get; set; }

        /// <summary>Image input: decoded pixels per request (#2035).</summary>
        [CommandOption("--max-request-image-pixels")]
        [Description("Image input: most decoded pixels all images of one request may hold. Default 67108864 (2^26). Falls back to DOTLLM_IMAGE_MAX_REQUEST_PIXELS.")]
        public long? MaxRequestImagePixels { get; set; }

        /// <summary>Image input: decoded pixels per image (#2035).</summary>
        [CommandOption("--max-image-pixels")]
        [Description("Image input: most decoded pixels in one image. Default 33554432 (2^25, 8K UHD fits). Falls back to DOTLLM_IMAGE_MAX_PIXELS.")]
        public long? MaxImagePixels { get; set; }

        /// <summary>Image input: longest side (#2035).</summary>
        [CommandOption("--max-image-side")]
        [Description("Image input: longest accepted image side in pixels. Default 65536. Falls back to DOTLLM_IMAGE_MAX_SIDE.")]
        public int? MaxImageSide { get; set; }

        /// <summary>Image input: policy for an image over the model's image-token limit (#2035).</summary>
        [CommandOption("--image-over-limit")]
        [Description("Image input: what to do with an image that needs more image tokens than the model allows (4096 for Inkling 2 and Bonsai 2.5). " +
                     "'refuse' (default) answers 400; 'downscale' resizes it to fit with a bicubic filter, as llama.cpp does. Falls back to DOTLLM_IMAGE_OVER_LIMIT.")]
        public string? ImageOverLimit { get; set; }

        /// <summary>Download a missing Hugging Face model when a request or load names one.</summary>
        [CommandOption("--auto-pull")]
        [Description("Download a missing Hugging Face model when a request names one (e.g. model \"owner/repo:Q4_K_M\"), like 'ollama run' does. " +
                     "Off by default: remote clients should not be able to start multi-gigabyte downloads.")]
        [DefaultValue(false)]
        public bool AutoPull { get; set; }

        /// <summary>Logit temperature for POST /v1/systemone probabilities.</summary>
        [CommandOption("--decision-temperature")]
        [Description("Logit temperature for POST /v1/systemone probabilities (softmax(logits / T)). 0 or 1 (default) = the model's raw restricted softmax. " +
                     "Tev1-4B is slightly under-confident: T=0.58 cut held-out NLL 0.0546 -> 0.0428 on a 480-item labelled set (scripts/decision-calibration.py); " +
                     "fit your own on your task before relying on it.")]
        [DefaultValue(0.0)]
        public double DecisionTemperature { get; set; }

        /// <summary>Option orderings averaged per noul/choice question on POST /v1/systemone.</summary>
        [CommandOption("--decision-orderings")]
        [Description("Option orderings averaged per noul/choice question on POST /v1/systemone: 1 (default) or 2 (forward + reversed, logits averaged; " +
                     "reversal flipped 2.2% of Tev1-4B choice answers and averaging lifted choice accuracy 98.2 -> 98.9%, at twice the forward passes).")]
        [DefaultValue(1)]
        public int DecisionOrderings { get; set; }

        /// <summary>Served context window in tokens (llama.cpp -c); null fits it to free VRAM where the model supports that (issue #1068).</summary>
        [CommandOption("--ctx-size|-c")]
        [Description("Served context window in tokens (llama.cpp -c). Default: the CUDA hybrid model (Bonsai, Qwen3.5/3.6 dense) fits it to free VRAM " +
                     "at load and reports it in /props as max_sequence_length; other models keep the checkpoint's window. A value overrides the fit " +
                     "(capped at the checkpoint's window); past the fit, requests are refused with an out-of-memory error instead of spilling into system RAM.")]
        public int? CtxSize { get; set; }

        /// <summary>Maximum prompt tokens per prefill forward pass (llama.cpp -ub analog); null = the backend default (#1862).</summary>
        [CommandOption("--prefill-chunk-size|--ubatch-size")]
        [Description("Maximum prompt tokens per prefill forward pass (llama.cpp -ub analog). 0 = whole prompt in one pass. Default: " +
                     "1024 on dense CUDA with --no-paged and f16 KV, 2048 with q8_0 or q4_0 KV (bounds the forward scratch so the VRAM-fitted window is larger, and lets " +
                     "a client disconnect stop a long prefill); one pass elsewhere. With the continuous-batch scheduler this caps prefill " +
                     "tokens admitted per step instead.")]
        public int? PrefillChunkSize { get; set; }

        /// <summary>Repeat guard: identical tokens in a row that end a request as finish_reason=length (#1291).</summary>
        [CommandOption("--repeat-guard")]
        [Description("End a request (finish_reason=length) after this many identical tokens in a row; catches a sampler pinned on one " +
                     "token under memory pressure, which otherwise looks like a hang. Default 256; 0 disables.")]
        [DefaultValue(256)]
        public int RepeatGuard { get; set; } = 256;

        /// <summary>Maximum recurrent prefix snapshots.</summary>
        [CommandOption("--prefix-snapshots")]
        [Description("Maximum recurrent prefix snapshots (default 1). Use with --prefix-snapshot-host-budget for alternating sessions.")]
        public int? PrefixSnapshots { get; set; }

        /// <summary>Page-locked host byte budget for recurrent prefix snapshots.</summary>
        [CommandOption("--prefix-snapshot-host-budget")]
        [Description("Page-locked host snapshot budget, such as 8GiB. Default 0 disables host retention.")]
        public string? PrefixSnapshotHostBudget { get; set; }

        /// <summary>Directory for ephemeral recurrent prefix spill files.</summary>
        [CommandOption("--prefix-snapshot-disk-dir")]
        [Description("Directory for recurrent prefix spill files; requires a positive disk budget.")]
        public string? PrefixSnapshotDiskDirectory { get; set; }

        /// <summary>Maximum disk snapshot bytes.</summary>
        [CommandOption("--prefix-snapshot-disk-budget")]
        [Description("Snapshot spill budget, such as 32GiB; requires a disk directory. Default 0 disables disk retention.")]
        public string? PrefixSnapshotDiskBudget { get; set; }

        /// <summary>Mid-history resume step (issue #1286).</summary>
        [CommandOption("--prompt-cache-step")]
        [Description("Recurrent-state checkpoint every N prefill tokens, so a prompt that diverges mid-history (a trimmed tool result) resumes from the nearest one. Default 0 (off).")]
        public int PromptCacheStep { get; set; }

        /// <summary>Most mid-history step checkpoints kept.</summary>
        [CommandOption("--prompt-cache-step-keep")]
        [Description("Most --prompt-cache-step checkpoints kept, deepest first (default 8).")]
        public int? PromptCacheStepKeep { get; set; }

        /// <summary>Turns on the <c>chunk_cache</c> wire convention (off by default; docs/CHUNK_CACHE.md).</summary>
        [CommandOption("--chunk-cache")]
        [Description("Honour chunk_cache annotations on /v1/chat/completions and /v1/messages (chunk-level K/V reuse convention, docs/CHUNK_CACHE.md): " +
                     "policies exact (default) and shadow, whose output is identical to the unannotated request; responses gain a chunk_cache report. " +
                     "Off by default: annotations are ignored like any unknown field and responses are unchanged.")]
        public bool ChunkCache { get; set; }

        /// <summary>Most chunk annotations accepted per request.</summary>
        [CommandOption("--chunk-cache-max-chunks")]
        [Description("Most chunk annotations read per request (default 4096, at least 1); the rest are dropped with chunk_too_many without being read.")]
        public int? ChunkCacheMaxChunks { get; set; }

        /// <summary>The chunk store the server looks chunks up in (read-only for now).</summary>
        [CommandOption("--chunk-store")]
        [Description("With --chunk-cache: the chunk store (e.g. built by chunkcache build) the server looks annotated chunks up in, to count hits " +
                     "and plan shadow reuse. Without --chunk-store-write it is read-only: the server never writes or creates it, and a missing directory " +
                     "is reported as chunk_store_unavailable. With --chunk-store-write the server owns and writes it.")]
        public string? ChunkStore { get; set; }

        /// <summary>Make the server the store's sole writer (background encode of admitted misses).</summary>
        [CommandOption("--chunk-store-write")]
        [Description("With --chunk-store: the server becomes the store's only writer. It owns the directory (a second server on it refuses to start), " +
                     "keeps the server ledger, and encodes annotated misses in the background while idle (seen in 2+ requests, not volatile / no_store, " +
                     "not on the secrets deny-list, under --chunk-store-budget). Needs --chunk-store-budget. Off by default: the store is read-only.")]
        public bool ChunkStoreWrite { get; set; }

        /// <summary>The store's byte budget (required with --chunk-store-write).</summary>
        [CommandOption("--chunk-store-budget")]
        [Description("With --chunk-store-write (required there): the store's byte budget, e.g. 20GiB. Over it the server evicts its own least-recently-used " +
                     "entries (never an entry a chunkcache index references); when nothing can be freed, encoding stops and responses warn chunk_store_unavailable.")]
        public string? ChunkStoreBudget { get; set; }

        /// <summary>Store only chunks an index references.</summary>
        [CommandOption("--chunk-store-index-only")]
        [Description("With --chunk-store-write: store only chunks that a chunkcache index in the store references (built from a scanned, deny-listed tree), " +
                     "so text from ad-hoc reads is never persisted.")]
        public bool ChunkStoreIndexOnly { get; set; }

        /// <summary>Per-namespace byte budget (optional; off by default).</summary>
        [CommandOption("--chunk-store-namespace-budget")]
        [Description("With --chunk-store-write: the most bytes of entries one namespace (API key) may hold, e.g. 2GiB. When set, budget eviction " +
                     "takes only the writing namespace's own entries, so one tenant's prewarm never evicts another's. Off by default: one shared LRU.")]
        public string? ChunkStoreNamespaceBudget { get; set; }

        /// <summary>The API keys of the chunk-cache surface (off by default: loopback callers only).</summary>
        [CommandOption("--chunk-cache-api-keys")]
        [Description("With --chunk-cache: a file of API keys (one per line: '<key>' optionally followed by 'admin' and/or 'ns=<namespace>', keys of 32+ characters, e.g. 32 random bytes base64url; '#' comments; read once at startup) that may use /v1/chunk-cache/* " +
                     "(X-API-Key or Authorization: Bearer); each key gets its own store namespace. Without it only loopback callers may. " +
                     "Security-sensitive: see docs/CHUNK_CACHE.md. Inference endpoints stay unauthenticated either way.")]
        public string? ChunkCacheApiKeys { get; set; }

        /// <summary>Accept keys shorter than 32 characters (with a warning).</summary>
        [CommandOption("--chunk-cache-allow-short-keys")]
        [Description("With --chunk-cache-api-keys: accept keys shorter than 32 characters (each logged as a warning). Off by default: such a key " +
                     "refuses startup, because namespaces derived from keys appear in the store's file names and can be checked offline.")]
        public bool ChunkCacheAllowShortKeys { get; set; }

        /// <inheritdoc/>
        public override ValidationResult Validate()
        {
            // Bounded: not every path clamps to the context window before the engine sizes buffers from this.
            if (MaxTokens is < 1 or > 1_048_576)
                return ValidationResult.Error("--max-tokens must be between 1 and 1048576.");
            try { ServerOptions.BuildPrefixSnapshotOptions(PrefixSnapshots, PrefixSnapshotHostBudget, PrefixSnapshotDiskDirectory, PrefixSnapshotDiskBudget, PromptCacheStep, PromptCacheStepKeep); }
            catch (ArgumentException ex) { return ValidationResult.Error(ex.Message); }
            try { DotLLM.Server.ChunkCache.ChunkCacheOptions.Create(ChunkCache, ChunkCacheMaxChunks, ChunkStore, ChunkCacheApiKeys, ChunkCacheAllowShortKeys,
                ChunkStoreWrite, ChunkStoreBudget, ChunkStoreIndexOnly, ChunkStoreNamespaceBudget); }
            catch (ArgumentException ex) { return ValidationResult.Error(ex.Message); }
            return base.Validate();
        }

        [CommandOption("--rope-scaling")]
        [Description("RoPE scaling override: 'none', 'linear', 'yarn', 'ntk', 'dynamic'. Overrides the GGUF-derived value.")]
        public string? RopeScaling { get; set; }

        /// <summary>Apply the saved tuning result (#1902).</summary>
        [CommandOption("--auto")]
        [Description(DotLLM.Cli.Helpers.AutoCli.Help)]
        public bool Auto { get; set; }

        /// <summary>Profile looked up by <c>--auto</c>.</summary>
        [CommandOption("--auto-profile <NAME>")]
        [Description(DotLLM.Cli.Helpers.AutoCli.ProfileHelp)]
        public string? AutoProfile { get; set; }

        [CommandOption("--rope-freq-base")]
        [Description("RoPE base frequency (theta) override. Overrides the GGUF-derived value.")]
        public float? RopeFreqBase { get; set; }

        [CommandOption("--rope-scale")]
        [Description("RoPE scaling factor override (linear/YaRN/NTK). Overrides the GGUF-derived value.")]
        public float? RopeScale { get; set; }

        [CommandOption("--yarn-orig-ctx")]
        [Description("YaRN original context length override.")]
        public int? YarnOrigCtx { get; set; }

        [CommandOption("--yarn-attn-factor")]
        [Description("YaRN attention factor override.")]
        public float? YarnAttnFactor { get; set; }

        [CommandOption("--yarn-beta-fast")]
        [Description("YaRN beta-fast parameter override.")]
        public float? YarnBetaFast { get; set; }

        [CommandOption("--yarn-beta-slow")]
        [Description("YaRN beta-slow parameter override.")]
        public float? YarnBetaSlow { get; set; }

        /// <summary>Idle-unload duration in seconds (#369, ollama parity).</summary>
        [CommandOption("--keep-alive")]
        [Description("Idle-unload timeout in seconds (ollama parity). Default 300 (5 min); 0 = unload after every request; negative = never unload. A model profile's keep_alive overrides it for that model.")]
        [DefaultValue(300.0)]
        public double KeepAlive { get; set; } = 300;

        /// <summary>Maximum number of models resident at once (#369).</summary>
        [CommandOption("--max-resident-models")]
        [Description("Maximum number of models kept loaded at once, counting the active one. Default 1 = classic single-model hot-swap (loading another model unloads the current one). Above 1, earlier models stay resident (instant switching) and, when a load would exceed the count or --resident-memory-budget, the least recently used ones are evicted first.")]
        [DefaultValue(1)]
        public int MaxResidentModels { get; set; } = 1;

        /// <summary>Total byte budget across all resident models (#369).</summary>
        [CommandOption("--resident-memory-budget")]
        [Description("Total byte budget (an integer number of BYTES, e.g. 17179869184 for 16 GiB) across all resident models. Default 0 = unlimited, so only --max-resident-models bounds residency.")]
        [DefaultValue(0L)]
        public long ResidentMemoryBudgetBytes { get; set; }

        /// <summary>Forces <c>GET /metrics</c> on (#1344).</summary>
        [CommandOption("--metrics")]
        [Description("Serve Prometheus metrics at GET /metrics on any bind. Default: on for loopback binds only.")]
        public bool Metrics { get; set; }

        /// <summary>Forces <c>GET /metrics</c> off (#1344).</summary>
        [CommandOption("--no-metrics")]
        [Description("Do not serve GET /metrics.")]
        public bool NoMetrics { get; set; }

        /// <summary>Enables the #454 model-administration write endpoints (off by default).</summary>
        [CommandOption("--allow-model-admin")]
        [Description("Enable the model-administration API (#454): POST /v1/models/unload, /pull, /enable, /disable and PUT /v1/settings. Off by default.")]
        public bool AllowModelAdmin { get; set; }

        /// <summary>Enables the LoRA admin write endpoints (off by default).</summary>
        [CommandOption("--ternary-adapter")]
        [Description("Ternary residual adapter (.nsadapter or adapter GGUF, docs/TERNARY_ADAPTER.md) applied to every request; CPU and Vulkan models with a residual hook (see docs/TERNARY_ADAPTER.md), any other model fails the load; repeatable to compose.")]
        public string[] TernaryAdapterPaths { get; set; } = Array.Empty<string>();

        /// <summary>Tensor overlay GGUF (issue #1706).</summary>
        [CommandOption(DotLLM.Cli.Helpers.TensorOverlayCli.Option)]
        [Description(DotLLM.Cli.Helpers.TensorOverlayCli.Help)]
        public string? TensorOverlay { get; set; }

        /// <summary>Skip the overlay base-hash check (issue #1706).</summary>
        [CommandOption(DotLLM.Cli.Helpers.TensorOverlayCli.SkipHashOption)]
        [Description(DotLLM.Cli.Helpers.TensorOverlayCli.SkipHashHelp)]
        public bool OverlaySkipBaseHash { get; set; }


        [CommandOption("--allow-lora-admin")]
        [Description("Enable the LoRA admin API: POST /v1/lora/load and DELETE /v1/lora/{name}. Off by default.")]
        public bool AllowLoraAdmin { get; set; }

        /// <summary>
        /// Per-API-key request cap (#457). 0 = no per-request cap. Any of the three rate-limit
        /// options being set turns the limiter on; it is off by default.
        /// </summary>
        [CommandOption("--rate-limit-rpm")]
        [Description("Rate limit: max requests per minute per API key. 0 = unlimited. Setting any --rate-limit-* option enables rate limiting (off by default).")]
        public int RateLimitRequestsPerMinute { get; set; }

        /// <summary>Per-API-key token cap (#457). 0 = no per-token cap.</summary>
        [CommandOption("--rate-limit-tpm")]
        [Description("Rate limit: max tokens per minute per API key (prompt + completion). 0 = unlimited.")]
        public int RateLimitTokensPerMinute { get; set; }

        /// <summary>Per-API-key concurrency cap (#457). 0 = no concurrency cap.</summary>
        [CommandOption("--rate-limit-concurrency")]
        [Description("Rate limit: max concurrent in-flight requests per API key. 0 = unlimited.")]
        public int RateLimitConcurrency { get; set; }
    }

    /// <summary>The image limits of a <c>serve</c> invocation: the flags, else <c>DOTLLM_IMAGE_*</c>, else the defaults. Throws <see cref="ArgumentException"/> on a malformed value.</summary>
    internal static DotLLM.Core.Vision.ImageLimits ResolveImageLimits(Settings settings, Func<string, string?>? env = null)
        => DotLLM.Core.Vision.ImageLimits.Resolve(settings.MaxImages, settings.MaxRequestImagePixels, settings.MaxImagePixels, settings.MaxImageSide,
            settings.ImageOverLimit, env);

    /// <summary>
    /// The <see cref="ServerOptions"/> a <c>serve</c> invocation runs with, from its parsed settings (pure, so a test can check what
    /// reaches the server, e.g. that an omitted <c>--prefill-chunk-size</c> stays null so the backend default applies, #1862).
    /// </summary>
    /// <param name="settings">The parsed settings.</param>
    /// <param name="maxMessages">The resolved <c>--max-messages</c> cap.</param>
    /// <returns>The options; <see cref="ServerOptions.ModelId"/> is "none" until a model resolves.</returns>
    internal static ServerOptions BuildServerOptions(Settings settings, int? maxMessages)
        => new ServerOptions
        {
            MaxMessages = maxMessages,
            ImageLimits = ResolveImageLimits(settings),
            Model = settings.Model ?? "",
            ExpectedConcurrency = settings.ExpectedConcurrency,
            AutoPull = settings.AutoPull,
            DecisionTemperature = settings.DecisionTemperature,
            DecisionOrderings = Math.Clamp(settings.DecisionOrderings, 1, 2),
            Quant = settings.Quant,
            Device = settings.Device,
            GpuLayers = settings.GpuLayers,
            MoeOffload = DotLLM.Cli.Helpers.MoeOffloadCli.Build(settings.MoeValues),
            Threads = settings.Threads,
            DecodeThreads = settings.DecodeThreads,
            Host = settings.Host,
            Port = settings.Port,
            CacheTypeK = settings.KvQuantK ?? settings.CacheTypeK,
            CacheTypeV = settings.KvQuantV ?? settings.CacheTypeV,
            PromptCacheEnabled = !settings.NoPromptCache,
            PromptCacheSize = settings.PromptCacheSize,
            PromptCachePolicy = ServerOptions.ParsePromptCachePolicy(settings.PromptCachePolicy),
            Warmup = new WarmupOptions
            {
                Enabled = !settings.NoWarmup,
                Iterations = settings.WarmupIterations,
            },
            UsePaged = !settings.NoPaged,
            SpeculativeModel = settings.SpeculativeModel,
            SpeculativeCandidates = settings.SpeculativeK,
            PromptLookup = settings.PromptLookupOptions,
            MtpEnabled = !settings.NoMtp,
            MtpExplicit = settings.Mtp && !settings.NoMtp,
            MtpHeadPath = settings.MtpHead,
            DFlashPath = settings.DFlash,
            DSparkPath = settings.DSpark,
            ReasoningFormat = DotLLM.Tokenizers.Reasoning.ReasoningFormats.Parse(settings.ReasoningFormat),
            ReasoningBudget = Math.Max(-1, settings.ReasoningBudget),
            ReasoningBudgetMessage = settings.ReasoningBudgetMessage,
            ReasoningAnswerReserve = Math.Max(0, settings.ReasoningAnswerReserve),
            DefaultMaxTokens = settings.MaxTokens,
            PrefillChunkSize = settings.PrefillChunkSize,
            PrefixSnapshots = settings.PrefixSnapshots,
            PrefixSnapshotHostBudgetBytes = ServerOptions.ParsePrefixSnapshotHostBudget(settings.PrefixSnapshotHostBudget),
            PrefixSnapshotDiskDirectory = settings.PrefixSnapshotDiskDirectory,
            PrefixSnapshotDiskBudgetBytes = ServerOptions.ParsePrefixSnapshotDiskBudget(settings.PrefixSnapshotDiskBudget),
            PromptCacheStep = settings.PromptCacheStep,
            PromptCacheStepKeep = settings.PromptCacheStepKeep,
            ContextSize = settings.CtxSize is > 0 ? settings.CtxSize : null,
            KeepAliveSeconds = settings.KeepAlive,
            MaxResidentModels = settings.MaxResidentModels,
            ResidentMemoryBudgetBytes = settings.ResidentMemoryBudgetBytes,
            AllowModelAdminApi = settings.AllowModelAdmin,
            Metrics = settings.NoMetrics ? false : settings.Metrics ? true : null,
            AllowLoraAdminApi = settings.AllowLoraAdmin,
            ChunkCache = DotLLM.Server.ChunkCache.ChunkCacheOptions.Create(settings.ChunkCache, settings.ChunkCacheMaxChunks, settings.ChunkStore, settings.ChunkCacheApiKeys, settings.ChunkCacheAllowShortKeys,
                settings.ChunkStoreWrite, settings.ChunkStoreBudget, settings.ChunkStoreIndexOnly, settings.ChunkStoreNamespaceBudget),
            TernaryAdapterPaths = settings.TernaryAdapterPaths is { Length: > 0 } ? settings.TernaryAdapterPaths : null,
            TensorOverlayPath = settings.TensorOverlay,
            OverlaySkipBaseHash = settings.OverlaySkipBaseHash,
            // #457: nothing in src/ ever assigned RateLimit, so the entire RateLimiting
            // subsystem was unreachable — no invocation of `dotllm serve` could produce a 429,
            // and the limiter was exercised only by unit tests constructing the config directly.
            // Off unless a cap is given, so the default behaviour is unchanged.
            RateLimit = BuildRateLimit(settings),
            ModelId = "none",
            RopeOverride = ServerOptions.BuildRopeOverride(settings.RopeScaling, settings.RopeFreqBase,
                settings.RopeScale, settings.YarnOrigCtx, settings.YarnAttnFactor,
                settings.YarnBetaFast, settings.YarnBetaSlow),
        };

    /// <summary>
    /// Builds the rate-limit config from the CLI options (#457), or <see langword="null"/> when
    /// no cap was requested.
    /// </summary>
    /// <remarks>
    /// Returning null (rather than a disabled config) keeps <c>RateLimitMiddleware</c> on its
    /// pass-through path, so an unconfigured server pays nothing.
    /// </remarks>
    private static DotLLM.Server.RateLimiting.RateLimitConfig? BuildRateLimit(Settings settings)
    {
        if (settings.RateLimitRequestsPerMinute <= 0
            && settings.RateLimitTokensPerMinute <= 0
            && settings.RateLimitConcurrency <= 0)
        {
            return null;
        }

        return new DotLLM.Server.RateLimiting.RateLimitConfig
        {
            Enabled = true,
            DefaultPolicy = new DotLLM.Server.RateLimiting.RateLimitPolicy
            {
                RequestsPerMinute = settings.RateLimitRequestsPerMinute,
                TokensPerMinute = settings.RateLimitTokensPerMinute,
                MaxConcurrent = settings.RateLimitConcurrency,
            },
        };
    }

    /// <summary>
    /// <see cref="BuildServerOptions"/> after applying the saved tuning result when <c>--auto</c> was given (#1902). With no <c>--auto</c>, or no
    /// resolved model path, it is exactly <see cref="BuildServerOptions"/>. The one place <c>serve</c> consults the store.
    /// </summary>
    /// <param name="settings">The parsed settings; mutated with what the saved result chose.</param>
    /// <param name="maxMessages">The resolved <c>--max-messages</c> cap.</param>
    /// <param name="resolvedPath">The resolved model file, or null when none was given at startup.</param>
    /// <returns>The options, with <see cref="ServerOptions.SettingSources"/> filled under <c>--auto</c>.</returns>
    internal static ServerOptions BuildServerOptionsAuto(Settings settings, int? maxMessages, string? resolvedPath)
    {
        DotLLM.Server.Tuning.AutoApplied? applied = null;
        if (settings.Auto && resolvedPath is not null)
        {
            applied = DotLLM.Cli.Helpers.AutoCli.Resolve(DotLLM.Server.Tuning.AutoCommand.Serve, settings.Model ?? "", resolvedPath,
                settings.Device, settings.AutoProfile, settings.CtxSize is > 0 ? settings.CtxSize.Value : 0, DotLLM.Cli.Helpers.AutoCli.ServeSupported,
                json: false, settings.TensorOverlay, settings.TernaryAdapterPaths, settings.MtpHead, settings.DFlash);
            if (applied is not null) ApplyAuto(settings, applied.Applied);
        }
        var options = BuildServerOptions(settings, maxMessages);
        return applied is null
            ? options
            : options with
            {
                AutoProfile = string.IsNullOrWhiteSpace(settings.AutoProfile) ? DotLLM.Server.Tuning.AutoEntry.DefaultProfile : settings.AutoProfile,
                SettingSources = DotLLM.Cli.Helpers.AutoCli.SourceMap(applied),
            };
    }

    /// <summary>Copies the settings a saved tuning result chose onto <paramref name="s"/>. A null member keeps the flag or default.</summary>
    internal static void ApplyAuto(Settings s, DotLLM.Server.Tuning.TunedSettings t)
    {
        if (t.Device is not null) s.Device = t.Device;
        if (t.GpuLayers is not null) s.GpuLayers = t.GpuLayers;
        if (t.MoeOffload is not null) s.MoeOffload = t.MoeOffload;
        if (t.MoeCacheMib is not null) s.MoeCacheMib = t.MoeCacheMib.Value.ToString(System.Globalization.CultureInfo.InvariantCulture);
        if (t.NCpuMoe is not null) s.NCpuMoe = t.NCpuMoe;
        if (t.CacheTypeK is not null) s.CacheTypeK = t.CacheTypeK;
        if (t.CacheTypeV is not null) s.CacheTypeV = t.CacheTypeV;
        if (t.Paged is not null) s.NoPaged = !t.Paged.Value;
        if (t.PrefillChunkSize is not null) s.PrefillChunkSize = t.PrefillChunkSize;
        if (t.MtpEnabled is not null) s.NoMtp = !t.MtpEnabled.Value;
        if (t.SpeculativeK is not null) s.SpeculativeK = t.SpeculativeK.Value;
        if (t.Threads is not null) s.Threads = t.Threads.Value;
        if (t.DecodeThreads is not null) s.DecodeThreads = t.DecodeThreads.Value;
        if (t.ExpectedConcurrency is not null) s.ExpectedConcurrency = t.ExpectedConcurrency.Value;
        if (t.ContextSize is not null) s.CtxSize = t.ContextSize;
    }

    /// <inheritdoc/>
    /// <summary>
    /// For <c>serve --variant</c> (#2105) the model is served under its own file id: <see cref="ServerOptions.Model"/> (the name a request may
    /// use to mean "the model this server was started with") becomes that id instead of the BASE reference, so a request for the base
    /// (stock) is not answered by the variant. Without a variant the options are returned unchanged.
    /// </summary>
    /// <param name="options">The options with <see cref="ServerOptions.ModelId"/> already set.</param>
    /// <param name="variant">The <c>--variant</c> value.</param>
    internal static ServerOptions WithVariantIdentity(ServerOptions options, string? variant) =>
        string.IsNullOrWhiteSpace(variant) ? options : options with { Model = options.ModelId, Quant = null };

    /// <summary>
    /// The options of a model served as a "base + LoRA adapter" variant (#2111): its own id (never the stock base's), the adapter file, its default
    /// scale, and the variant spec for listings.
    /// </summary>
    /// <param name="options">The options with the stock identity already set.</param>
    /// <param name="variant">The resolved adapter variant.</param>
    internal static ServerOptions WithAdapterVariant(ServerOptions options, ResolvedVariant variant)
    {
        string id = variant.ModelId;
        return options with
        {
            ModelId = id, Model = id, Quant = null,
            VariantAdapterPath = variant.AdapterPath, VariantAdapterScale = variant.AdapterScale, VariantSpec = variant.Entry.Spec,
        };
    }

    /// <summary>Resolves the model file to serve (the variant's verified file(s) with <c>--variant</c>); null after printing the failure.</summary>
    private static string? ResolveServeModel(Settings settings, ref ResolvedVariant? variant)
    {
        if (string.IsNullOrWhiteSpace(settings.Variant))
            return GgufFileResolver.Resolve(settings.Model!, settings.Quant, allowPull: true);
        variant = GgufFileResolver.ResolveVariantFull(settings.Model!, settings.Quant, settings.Variant, allowPull: true);
        return variant?.ModelPath;
    }

    public override async Task<int> ExecuteAsync(CommandContext context, Settings settings)
    {
        // Timestamp every "[dotllm] ..." line from here on, startup load included (#1021).
        DotLLM.Server.ServerLog.InstallTimestamps();

        // Per-request timing line + live prefill progress (#1288); DOTLLM_LOG_TIMINGS=0 turns both off.
        DotLLM.Server.ServerLog.InstallTimingLog(Environment.GetEnvironmentVariable(DotLLM.Engine.RequestTimingLog.EnvVar));

        // Repeat guard default for every request (#1291).
        DotLLM.Engine.Samplers.StopConditions.RepeatGuardStopCondition.DefaultLimit = Math.Max(0, settings.RepeatGuard);

        // Reject an unrecognised --device up front instead of serving on the CPU (#468/#790).
        if (DeviceSpec.TryParse(settings.Device, out _, out string? deviceError) is false)
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(deviceError!)}[/]");
            return 1;
        }
        if (DotLLM.Cli.Helpers.MoeOffloadCli.Validate(settings.MoeValues) is { } moeError)
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(moeError)}[/]");
            return 1;
        }

        // #967: --kv-quant-k/-v are synonyms of --cache-type-k/-v; reject conflicts and bad values up front.
        if (!DotLLM.Cli.Helpers.KvStorageCli.TryBuild(settings.CacheTypeK, settings.CacheTypeV,
                settings.KvQuantK, settings.KvQuantV, 0, out _, out string? kvFlagError))
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(kvFlagError!)}[/]");
            return 1;
        }

        int? maxMessages;
        try
        {
            maxMessages = ServerOptions.ResolveMaxMessages(
                settings.MaxMessages, Environment.GetEnvironmentVariable(ServerOptions.MaxMessagesEnvVar));
            _ = ResolveImageLimits(settings);   // a malformed --max-images / DOTLLM_IMAGE_* value fails here, not at the first image request
        }
        catch (ArgumentException ex)
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
            return 1;
        }

        if (!string.IsNullOrWhiteSpace(settings.Variant) && string.IsNullOrEmpty(settings.Model))
        {
            AnsiConsole.MarkupLine("[red]--variant needs the base model to serve: dotllm serve owner/repo --variant TAG (optionally owner/repo:QUANT).[/]");
            return 1;
        }

        // --auto (#1902): resolve the model first so its saved tuning result can be looked up before anything loads. Without --auto this is
        // skipped entirely, so nothing below changes.
        string? autoResolvedPath = null;
        ResolvedVariant? resolvedVariant = null;   // set when --variant resolved (whole file or base + adapter)
        if (settings.Auto && !string.IsNullOrEmpty(settings.Model))
        {
            autoResolvedPath = ResolveServeModel(settings, ref resolvedVariant);
            if (autoResolvedPath is null)
                return 1;
        }
        else if (settings.Auto)
            AnsiConsole.MarkupLine("[yellow]auto: no model given at startup, so there is nothing to look up; running the defaults[/]");

        var serverOptions = BuildServerOptionsAuto(settings, maxMessages, autoResolvedPath);

        // --chunk-store-write: own the store BEFORE the model loads, so a second writer on the same directory fails in
        // seconds rather than after loading (and holding) a whole model; the writer started later uses this claim.
        try
        {
            serverOptions.ChunkCache.ClaimStoreOwnership();
        }
        catch (InvalidServerOptionException ex)
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
            return 1;
        }

        ServerState? state = null;

        if (!string.IsNullOrEmpty(settings.Model))
        {
            // Resolve and load model
            var resolvedPath = autoResolvedPath ?? ResolveServeModel(settings, ref resolvedVariant);
            if (resolvedPath is null)
                return 1;

            // The stable id of this file (#1021): owner/repo/rel for a store file, the full path for a file outside the stores - the same
            // key a later load/request of it produces, and never a bare stem a client could persist and later see resolve elsewhere.
            serverOptions = serverOptions with { ModelId = ServerStartup.ModelIdFor(settings.Model, resolvedPath) };
            // A variant is served under its own file id, never under the base name: a request for the base model (stock) must not be
            // answered by the variant just because the server was started with the base reference (#2105).
            serverOptions = WithVariantIdentity(serverOptions, settings.Variant);
            // A "base + LoRA adapter" variant (#2111) is served under its OWN id (the stock base's id plus the variant suffix) with the adapter bound to
            // the loaded model; the plain base id still means the stock file.
            if (resolvedVariant is { AdapterPath: not null } av)
                serverOptions = WithAdapterVariant(serverOptions, av);

            try
            {
                AnsiConsole.Status()
                    .Spinner(Spinner.Known.Dots)
                    .Start("Loading and warming up model...", _ =>
                    {
                        state = ServerStartup.LoadModel(resolvedPath, serverOptions);
                    });
            }
            catch (Exception ex) when (ex is DeviceUnavailableException or InvalidServerOptionException)
            {
                // An explicit GPU that cannot be honoured: clean what/why/opt-in message, failing exit code, never a CPU server (#790).
                AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
                return 1;
            }
        }
        else
        {
            // Start without a model — load from UI
            state = ServerStartup.CreateBareState(serverOptions);
        }

        // Build app (UI enabled unless --no-ui)
        Microsoft.AspNetCore.Builder.WebApplication app;
        try
        {
            app = ServerStartup.BuildApp(state!, [], serveUi: !settings.NoUi);
        }
        catch (InvalidServerOptionException ex)
        {
            // E.g. --chunk-store-write on a store another server already owns: a clean message, a failing exit code.
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
            state?.Dispose();
            return 1;
        }

        var url = $"http://{settings.Host}:{settings.Port}";

        // Repeat-guard trips are logged with the free memory of the device in use at the time (#1291).
        DotLLM.Server.ServerLog.InstallRepeatGuardLog(() => state?.Options.ResolvedDevice);

        // Print banner
        AnsiConsole.Write(new Rule($"[grey]dotllm serve[/]").LeftJustified());
        if (state!.IsReady)
        {
            AnsiConsole.MarkupLine(
                $"  [bold]{state.Config!.Architecture}[/] {state.Config.NumLayers}L/{state.Config.HiddenSize}H | " +
                $"{Markup.Escape(Path.GetFileName(state.LoadedModelPath))}");
            // Same device report as run/chat and /props (#790).
            string reqDev = state.Options.Device, resDev = state.Options.ResolvedDevice ?? state.Options.Device;
            AnsiConsole.MarkupLine($"  device: {Markup.Escape(string.Equals(reqDev, resDev, StringComparison.OrdinalIgnoreCase) ? resDev : reqDev + " -> " + resDev)}");
            if (state.DeviceFallbackWarning is { } devWarn)
                AnsiConsole.MarkupLine($"  [bold yellow]WARNING: {Markup.Escape(devWarn)}[/]");
        }
        else
        {
            AnsiConsole.MarkupLine("  [yellow]No model loaded[/] — select one from the UI");
        }
        AnsiConsole.MarkupLine($"  Listening on [link={url}]{url}[/]");
        if (!settings.NoUi)
            AnsiConsole.MarkupLine($"  Chat UI: [dim]{url}[/]");
        AnsiConsole.MarkupLine(state.Scheduler is not null
            ? "  [dim]Continuous batching — concurrent requests (streaming or not) share each forward pass[/]"
            : "  [dim]Single-request mode — requests processed sequentially[/]");
        AnsiConsole.MarkupLine("[dim]  Press Ctrl+C to stop.[/]");
        AnsiConsole.WriteLine();

        // Auto-open browser (skip when UI is disabled)
        if (!settings.NoUi && !settings.NoBrowser)
        {
            try
            {
                Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
            }
            catch
            {
                // Ignore on headless systems
            }
        }

        // Run server (blocks until shutdown)
        await app.RunAsync(url);

        // Cleanup
        state.Dispose();
        return 0;
    }
}
