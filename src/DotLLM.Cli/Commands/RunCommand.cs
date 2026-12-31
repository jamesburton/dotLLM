using System.ComponentModel;
using System.Diagnostics;
using System.Text.Json;
using System.Text.RegularExpressions;
using DotLLM.Cli.Helpers;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Engine;
using DotLLM.Engine.Constraints;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.ChatTemplates;
using DotLLM.Tokenizers.ToolCallParsers;
using Spectre.Console;
using Spectre.Console.Cli;
using Spectre.Console.Rendering;

namespace DotLLM.Cli.Commands;

/// <summary>
/// Runs text generation on a GGUF model: load → encode prompt → stream tokens via TextGenerator.
/// Supports greedy (default) and sampled decoding via composable sampling pipeline.
/// </summary>
internal sealed class RunCommand : AsyncCommand<RunCommand.Settings>
{
    public sealed class Settings : DotLLM.Cli.Helpers.KvQuantSettings
    {
        [CommandArgument(0, "<model>")]
        [Description("Path to a GGUF file or HuggingFace repo ID (e.g., QuantFactory/SmolLM-135M-GGUF).")]
        public string Model { get; set; } = string.Empty;

        [CommandOption("--prompt|-p")]
        [Description("Input prompt for generation. Required unless --prompt-file is given.")]
        public string? Prompt { get; set; }

        [CommandOption("--image")]
        [Description("Image file (PNG or binary PPM) to include in the prompt; repeatable. Needs a vision model (Inkling 2, Bonsai 2.5 or Muse Glimmer 1.5) and its mmproj GGUF " +
                     "(--mmproj, or an *mmproj*.gguf next to the model). The prompt is wrapped as one user turn: the images first, then the text.")]
        public string[] Images { get; set; } = Array.Empty<string>();

        [CommandOption("--image-over-limit")]
        [Description("What to do with an --image that needs more image tokens than the model allows (4096 for Inkling 2 and Bonsai 2.5): 'refuse' (default) stops with an error; " +
                     "'downscale' resizes it to fit with a bicubic filter, as llama.cpp does. Default: refuse. Falls back to DOTLLM_IMAGE_OVER_LIMIT. " +
                     "The other image bounds are the DOTLLM_IMAGE_* variables (docs/CLI.md).")]
        public string? ImageOverLimit { get; set; }

        /// <summary>Vision projector GGUF for <c>--image</c>.</summary>
        [CommandOption("--mmproj")]
        [Description("Vision projector GGUF (mmproj) for --image. Default: the first *mmproj*.gguf in the model's directory.")]
        public string? Mmproj { get; set; }

        [CommandOption("--prompt-file")]
        [Description("Read the prompt from a file instead of --prompt. " +
                     "A single trailing newline is stripped. Mutually exclusive with --prompt.")]
        public string? PromptFile { get; set; }

        [CommandOption("--max-tokens|-n")]
        [Description("Maximum number of tokens to generate (default 128). Also sizes the KV cache for this run: prompt tokens + this value, capped at the model's context length.")]
        [DefaultValue(128)]
        public int MaxTokens { get; set; } = 128;

        [CommandOption("--temp|-t")]
        [Description("Sampling temperature. 0 = greedy (default).")]
        [DefaultValue(0f)]
        public float Temperature { get; set; }

        [CommandOption("--top-k")]
        [Description("Top-K sampling. 0 = disabled.")]
        [DefaultValue(0)]
        public int TopK { get; set; }

        [CommandOption("--top-p")]
        [Description("Top-P (nucleus) sampling threshold. Default: 1.")]
        [DefaultValue(1.0f)]
        public float TopP { get; set; } = 1.0f;

        [CommandOption("--min-p")]
        [Description("Min-P sampling threshold. 0 = disabled.")]
        [DefaultValue(0f)]
        public float MinP { get; set; }

        [CommandOption("--repeat-penalty")]
        [Description("Repetition penalty factor. 1.0 = disabled.")]
        [DefaultValue(1.0f)]
        public float RepeatPenalty { get; set; } = 1.0f;

        [CommandOption("--repeat-last-n")]
        [Description("Number of recent tokens for repetition penalty lookback. 0 = full history.")]
        [DefaultValue(0)]
        public int RepeatLastN { get; set; }

        [CommandOption("--frequency-penalty")]
        [Description("OpenAI-style frequency penalty: subtracted proportionally to occurrence count. 0 = disabled.")]
        [DefaultValue(0f)]
        public float FrequencyPenalty { get; set; }

        [CommandOption("--presence-penalty")]
        [Description("OpenAI-style presence penalty: subtracted once for any token already seen. 0 = disabled.")]
        [DefaultValue(0f)]
        public float PresencePenalty { get; set; }

        [CommandOption("--logit-bias|-l")]
        [Description("Per-token additive logit bias 'token_id=bias', repeatable (e.g. '-l 15043=-100').")]
        public string[] LogitBias { get; set; } = Array.Empty<string>();

        [CommandOption("--top-nsigma|--top-n-sigma")]
        [Description("Top-nσ sampling threshold. Negative = disabled (default).")]
        [DefaultValue(-1f)]
        public float TopNSigma { get; set; } = -1f;

        [CommandOption("--dry-multiplier")]
        [Description("DRY (Don't Repeat Yourself) repetition penalty multiplier. 0 = disabled (default).")]
        [DefaultValue(0f)]
        public float DryMultiplier { get; set; }

        [CommandOption("--dry-base")]
        [Description("DRY exponential base for the match-length penalty curve. Default: 1.75.")]
        [DefaultValue(1.75f)]
        public float DryBase { get; set; } = 1.75f;

        [CommandOption("--dry-allowed-length")]
        [Description("Minimum matched n-gram length before DRY starts penalizing. Default: 2.")]
        [DefaultValue(2)]
        public int DryAllowedLength { get; set; } = 2;

        [CommandOption("--dry-penalty-last-n")]
        [Description("Number of recent tokens considered for DRY matching. 0 = full history.")]
        [DefaultValue(0)]
        public int DryPenaltyLastN { get; set; }

        [CommandOption("--dry-sequence-breaker")]
        [Description("Token string that resets DRY n-gram matching, repeatable. Default: newline, ':', '\"', '*'.")]
        public string[]? DrySequenceBreakers { get; set; }

        [CommandOption("--rope-scaling")]
        [Description("RoPE scaling override: 'none', 'linear', 'yarn', 'ntk', 'dynamic'. Overrides the GGUF-derived value.")]
        public string? RopeScaling { get; set; }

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

        [CommandOption("--seed|-s")]
        [Description("Random seed for reproducible sampling. Omit for non-deterministic.")]
        public int? Seed { get; set; }

        [CommandOption("--threads")]
        [Description("Number of CPU threads for inference. 0 = auto/all cores (default), 1 = single-threaded.")]
        [DefaultValue(0)]
        public int Threads { get; set; }

        [CommandOption("--decode-threads")]
        [Description("Number of threads for decode. 0 = auto (caps at memory channel count).")]
        [DefaultValue(0)]
        public int DecodeThreads { get; set; }

        [CommandOption("--numa-pin")]
        [Description("Pin workers to NUMA-local cores on multi-socket systems.")]
        [DefaultValue(false)]
        public bool NumaPin { get; set; }

        [CommandOption("--pcore-only")]
        [Description("Pin workers to P-cores only (Intel hybrid architectures).")]
        [DefaultValue(false)]
        public bool PCoreOnly { get; set; }

        [CommandOption("--device|-d")]
        [Description(DeviceCli.OptionHelp)]
        [DefaultValue(DeviceCli.DefaultDevice)]
        public string Device { get; set; } = DeviceCli.DefaultDevice;

        [CommandOption("--gpu-layers")]
        [Description(DotLLM.Cli.Helpers.GpuLayersConverter.OptionHelp)]
        [System.ComponentModel.TypeConverter(typeof(DotLLM.Cli.Helpers.GpuLayersConverter))]
        public int? GpuLayers { get; set; }

        /// <summary>Routed-expert placement on CUDA (issue #1070).</summary>
        [CommandOption(MoeOffloadCli.ModeOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.ModeHelp)]
        public string? MoeOffload { get; set; }

        /// <summary>VRAM expert-cache size in MiB (issue #1070).</summary>
        [CommandOption(MoeOffloadCli.CacheMibOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.CacheMibHelp)]
        public string? MoeCacheMib { get; set; }

        /// <summary>Expert-cache replacement policy (issue #1070).</summary>
        [CommandOption(MoeOffloadCli.PolicyOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.PolicyHelp)]
        public string? MoeCachePolicy { get; set; }

        /// <summary>Where uncached offloaded experts run (issue #1071).</summary>
        [CommandOption(MoeOffloadCli.ColdOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.ColdHelp)]
        public string? MoeCold { get; set; }

        /// <summary>CPU cold-expert worker threads (issue #1071).</summary>
        [CommandOption(MoeOffloadCli.CpuThreadsOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.CpuThreadsHelp)]
        public int? MoeCpuThreads { get; set; }

        /// <summary>llama.cpp <c>--cpu-moe</c>: every MoE layer's experts on the CPU (issue #1071).</summary>
        [CommandOption(MoeOffloadCli.CpuMoeOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.CpuMoeHelp)]
        [DefaultValue(false)]
        public bool CpuMoe { get; set; }

        /// <summary>llama.cpp <c>--n-cpu-moe N</c>: the first N layers' experts on the CPU (issue #1071).</summary>
        [CommandOption(MoeOffloadCli.NCpuMoeOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.NCpuMoeHelp)]
        public int? NCpuMoe { get; set; }

        /// <summary>Re-run the MoE offload cost calibration (issue #1071).</summary>
        [CommandOption(MoeOffloadCli.CalibrateOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.CalibrateHelp)]
        [DefaultValue(false)]
        public bool MoeCalibrate { get; set; }

        /// <summary>Context the MoE offload VRAM budget reserves KV cache for (issue #1071).</summary>
        [CommandOption(MoeOffloadCli.ContextOption)]
        [Description(DotLLM.Core.Moe.MoeOffloadOptions.ContextHelp)]
        public int? CtxSize { get; set; }

        /// <summary>The raw MoE offload option values (issues #1070, #1071).</summary>
        public DotLLM.Core.Moe.MoeCliValues MoeValues => new(MoeOffload, MoeCacheMib, MoeCachePolicy, MoeCold, MoeCpuThreads,
            CpuMoe, NCpuMoe, MoeCalibrate, CtxSize);

        /// <summary>Print extra diagnostics after the run.</summary>
        [CommandOption("--verbose")]
        [Description("Print extra diagnostics after the run (e.g. the MoE expert-offload summary: cache size, hit rate, H2D MB/token, copy wait).")]
        [DefaultValue(false)]
        public bool Verbose { get; set; }

        [CommandOption("--quant|-q")]
        [Description("Quantization filter when multiple GGUF files exist (e.g., Q4_K_M, Q8_0).")]
        public string? Quant { get; set; }

        [CommandOption("--variant")]
        [Description("Run a variant of the base model from the variants index (e.g. 'abliterated'; 'abliterated:kelsey' picks a producer) instead of stock. <model> is then the BASE repo, optionally 'owner/repo:quant'. The pinned file is downloaded if missing and its sha256 is verified. A variant the index lacks is an error, never a fallback to stock. See 'dotllm model variants'.")]
        public string? Variant { get; set; }

        [CommandOption("--json")]
        [Description("Output result as a single JSON object (suppresses all formatted output).")]
        [DefaultValue(false)]
        public bool Json { get; set; }

        [CommandOption("--response-format")]
        [Description("Constrain model output format: 'text' (default), 'json_object', 'json_schema', 'regex', or 'grammar'.")]
        [DefaultValue("text")]
        public string ResponseFormat { get; set; } = "text";

        [CommandOption("--schema")]
        [Description("JSON Schema string or file path (prefixed with @) for json_schema response format.")]
        public string? Schema { get; set; }

        [CommandOption("--pattern")]
        [Description("Regex pattern for regex response format. Entire output must match.")]
        public string? Pattern { get; set; }

        [CommandOption("--grammar")]
        [Description("GBNF grammar string or file path (prefixed with @) for grammar response format.")]
        public string? Grammar { get; set; }

        /// <summary>Use paged KV-cache (block-based allocation).</summary>
        [CommandOption("--paged")]
        [Description(DotLLM.Cli.Helpers.KvStorageCli.PagedHelp)]
        [DefaultValue(false)]
        public bool Paged { get; set; }

        /// <summary>KV-cache key quantization type.</summary>
        [CommandOption("--cache-type-k")]
        [Description(DotLLM.Cli.Helpers.KvStorageCli.CacheTypeKHelp)]
        public string? CacheTypeK { get; set; }

        /// <summary>KV-cache value quantization type.</summary>
        [CommandOption("--cache-type-v")]
        [Description(DotLLM.Cli.Helpers.KvStorageCli.CacheTypeVHelp)]
        public string? CacheTypeV { get; set; }

        /// <summary>Mixed-precision window size for KV-cache quantization.</summary>
        [CommandOption("--cache-window")]
        [Description(DotLLM.Cli.Helpers.KvStorageCli.CacheWindowHelp)]
        [DefaultValue(0)]
        public int CacheWindow { get; set; }

        /// <summary>Tool definitions.</summary>
        [CommandOption("--tools")]
        [Description("Tool definitions: JSON array string or file path (prefixed with @). " +
                     "When provided, the prompt is formatted via the model's chat template with tool definitions.")]
        public string? Tools { get; set; }

        /// <summary>Tool selection mode.</summary>
        [CommandOption("--tool-choice")]
        [Description("Tool selection: 'auto' (default), 'none', 'required' (constrain output to a valid tool call), or a function name.")]
        public string ToolChoiceStr { get; set; } = "auto";

        /// <summary>Draft model for speculative decoding.</summary>
        [CommandOption("--speculative-model|--draft-model")]
        [Description("Path or HuggingFace repo ID for a draft model. Enables speculative decoding for faster generation. Must share vocabulary with the main model.")]
        public string? SpeculativeModel { get; set; }

        /// <summary>Number of draft candidates per speculative step.</summary>
        [CommandOption("--speculative-k|--draft-tokens")]
        [Description("Number of draft tokens per speculative step (K). Default 3. Also used as K for --no-mtp/MTP self-speculative decoding.")]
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

        /// <summary>Clover (clover_moe) decode mode (#1828).</summary>
        [CommandOption("--clover-decode <MODE>")]
        [Description("Clover (clover_moe) only: 'causal' (default, autoregressive) or 'block' (LowConfidence block diffusion: 32-token blocks " +
                     "resolved by bidirectional previews with the block expert coreset, then committed causally; needs the official DiffuSpace GGUF " +
                     "on the CPU or Vulkan host). Block mode supports greedy and temperature/top-k/top-p sampling; no logprobs, constraints, LoRA " +
                     "or draft model, and the official penalties (stage 6) are not applied. Env fallback: DOTLLM_CLOVER_DECODE.")]
        public string? CloverDecode { get; set; }

        /// <summary>Opt-out of MTP self-speculative decoding when the loaded GGUF carries an MTP head.</summary>
        [CommandOption("--no-mtp")]
        [Description("Disable Multi-Token Prediction (MTP) self-speculative decoding. When enabled (default), " +
                     "MTP auto-engages whenever the loaded GGUF carries an MTP head (nextn.* tensors); an adaptive gate measures it against plain decode and " +
                     "falls back when it loses. Greedy output is identical to plain decode; sampled output is distributed identically (exact speculative sampling). No effect on GGUFs without an MTP head. " +
                     "Mutually exclusive with --speculative-model (an explicit draft model takes priority).")]
        [DefaultValue(false)]
        public bool NoMtp { get; set; }

        /// <summary>Explicit MTP head GGUF for architectures that ship it as a separate file (qwen4exp).</summary>
        [CommandOption("--mtp-head")]
        [Description("Path of a separate MTP head GGUF (qwen4exp ships it as mtp-*.gguf beside the quantisation folders). " +
                     "Default: auto-detected in the model's directory and the one above it (a head that does not fit the device is declined with a warning). " +
                     "Ignored for models whose GGUF embeds the head.")]
        public string? MtpHead { get; set; }

        /// <summary>Inkling 2 DSpark drafter GGUF (issue #2039).</summary>
        [CommandOption("--dspark")]
        [Description("Path of the Inkling 2 DSpark drafter GGUF (dspark-Inkling-2-Mini-Q8_0.gguf, unsloth/Inkling-2-Mini-GGUF). It takes the MTP slot: drafts are verified by the " +
                     "MTP speculative decoder behind the adaptive gate, greedy output is identical to plain decode. Default: a dspark-*.gguf beside the model is auto-attached " +
                     "(an environment switch opts it out, see the environment table); an explicit path that cannot be attached stops the run, an auto-detected one is logged and ignored. inkling2 models on the CPU and on Vulkan (on Vulkan an auto-detected drafter attaches lazily above `DOTLLM_DSPARK_MIN_CONTEXT` tokens; an explicit path is always on).")]
        public string? DSpark { get; set; }

        /// <summary>DFlash / DFlash2 block-diffusion drafter GGUF (issue #1175).</summary>
        [CommandOption("--dflash")]
        [Description("Path of a DFlash / DFlash2 drafter GGUF (arch 'dflash', e.g. z-lab/Qwen3.8-27B-DFlash2-GGUF). It takes the MTP slot: drafts are verified by the " +
                     "MTP speculative decoder, greedy output is identical to plain decode. qwen35 targets on CPU, CUDA or Vulkan (drafter on the CPU). Overrides an embedded MTP head.")]
        public string? DFlash { get; set; }

        /// <summary>Maximum prompt tokens per prefill forward pass (llama.cpp -ub analog).</summary>
        [CommandOption("--prefill-chunk-size|--ubatch-size")]
        [Description("Maximum prompt tokens per prefill forward pass (llama.cpp -ub analog). 0 = whole prompt in one pass (default).")]
        [DefaultValue(0)]
        public int PrefillChunkSize { get; set; }

        /// <summary>
        /// Paths to HuggingFace PEFT LoRA adapter directories. Repeatable — each occurrence adds one
        /// adapter. Optionally suffix with <c>=weight</c> (e.g. <c>path/to/lora=0.7</c>) to blend.
        /// Two or more adapters are rank-concatenated into a single composite via <see cref="LoraComposer"/>.
        /// </summary>
        [CommandOption("--lora")]
        [Description("Path to a PEFT LoRA adapter dir; repeatable to stack adapters, optional weight 'path=0.7'. Omit for base.")]
        public string[] LoraPaths { get; set; } = Array.Empty<string>();

        /// <summary>
        /// Ternary steering adapter package(s) (<c>.nsadapter</c>, docs/TERNARY_ADAPTER.md); models without a residual hook are refused.
        /// Repeatable — two or more are rank-concatenated into one pass.
        /// </summary>
        [CommandOption("--ternary-adapter")]
        [Description("Path to a ternary residual adapter (.nsadapter or adapter GGUF); repeatable to compose. CPU and Vulkan models with a residual hook only; others are refused. Omit for base.")]
        public string[] TernaryAdapterPaths { get; set; } = Array.Empty<string>();

        /// <summary>Tensor overlay GGUF (issue #1706).</summary>
        [CommandOption(DotLLM.Cli.Helpers.TensorOverlayCli.Option)]
        [Description(DotLLM.Cli.Helpers.TensorOverlayCli.Help)]
        public string? TensorOverlay { get; set; }

        /// <summary>Skip the overlay base-hash check (issue #1706).</summary>
        [CommandOption(DotLLM.Cli.Helpers.TensorOverlayCli.SkipHashOption)]
        [Description(DotLLM.Cli.Helpers.TensorOverlayCli.SkipHashHelp)]
        public bool OverlaySkipBaseHash { get; set; }

        /// <summary>Apply the saved tuning result (#1902).</summary>
        [CommandOption("--auto")]
        [Description(DotLLM.Cli.Helpers.AutoCli.Help)]
        public bool Auto { get; set; }

        /// <summary>Profile looked up by <c>--auto</c>.</summary>
        [CommandOption("--auto-profile <NAME>")]
        [Description(DotLLM.Cli.Helpers.AutoCli.ProfileHelp)]
        public string? AutoProfile { get; set; }
    }

    /// <summary>Copies the settings a saved tuning result chose onto <paramref name="s"/>. A null member keeps the flag or default.</summary>
    /// <summary>
    /// Upper bound on the context a run fills, for <c>--auto</c> admission (#1902): the prompt's UTF-8 byte count (byte-level BPE and
    /// byte-fallback SentencePiece never emit more tokens than bytes) plus <c>--max-tokens</c> plus 256 for BOS and a chat template.
    /// 0 (unknown, so not admitted) when the prompt cannot be sized.
    /// </summary>
    internal static int RunContextBound(Settings s)
    {
        long promptBytes;
        try
        {
            if (s.Prompt is not null) promptBytes = System.Text.Encoding.UTF8.GetByteCount(s.Prompt);
            else if (s.PromptFile is not null && File.Exists(s.PromptFile)) promptBytes = new FileInfo(s.PromptFile).Length;
            else return 0;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return 0; }
        long bound = promptBytes + Math.Max(0, s.MaxTokens) + 256;
        return bound > int.MaxValue ? 0 : (int)bound;
    }

    internal static void ApplyAuto(Settings s, DotLLM.Server.Tuning.TunedSettings t)
    {
        if (t.Device is not null) s.Device = t.Device;
        if (t.GpuLayers is not null) s.GpuLayers = t.GpuLayers;
        if (t.MoeOffload is not null) s.MoeOffload = t.MoeOffload;
        if (t.MoeCacheMib is not null) s.MoeCacheMib = t.MoeCacheMib.Value.ToString(System.Globalization.CultureInfo.InvariantCulture);
        if (t.NCpuMoe is not null) s.NCpuMoe = t.NCpuMoe;
        if (t.CacheTypeK is not null) s.CacheTypeK = t.CacheTypeK;
        if (t.CacheTypeV is not null) s.CacheTypeV = t.CacheTypeV;
        if (t.Paged is not null) s.Paged = t.Paged.Value;
        if (t.PrefillChunkSize is not null) s.PrefillChunkSize = t.PrefillChunkSize.Value;
        if (t.MtpEnabled is not null) s.NoMtp = !t.MtpEnabled.Value;
        if (t.SpeculativeK is not null) s.SpeculativeK = t.SpeculativeK.Value;
        if (t.Threads is not null) s.Threads = t.Threads.Value;
        if (t.DecodeThreads is not null) s.DecodeThreads = t.DecodeThreads.Value;
    }

    public override async Task<int> ExecuteAsync(CommandContext context, Settings settings)
    {
        if (!TextArgument.TryResolve(settings.Prompt, settings.PromptFile,
                "--prompt|-p", "--prompt-file", required: true,
                out string? resolvedPrompt, out string? promptError))
        {
            if (settings.Json)
                Console.Error.WriteLine($"Error: {promptError}");
            else
                AnsiConsole.MarkupLine($"[red]{Markup.Escape(promptError!)}[/]");
            return 1;
        }

        string prompt = resolvedPrompt!;

        // Reject an unrecognised --device before doing any work: it used to fall through to the CPU silently (#468/#790).
        if (DeviceCli.Validate(settings.Device) is { } deviceError)
        {
            DeviceCli.PrintError(deviceError, settings.Json);
            return 1;
        }

        // --auto (#1902): resolve the model first so its saved tuning result can be looked up, then apply it BEFORE the flag checks below,
        // so what --auto chose is validated like any flag. Without --auto this is skipped and the order is unchanged.
        string? hfDir = null;
        string? resolvedPath = null;
        string? variantAdapterSpec = null;   // "path=scale" of a base + LoRA adapter variant (#2111); runs through the --lora machinery
        if (settings.Auto)
        {
            hfDir = string.IsNullOrWhiteSpace(settings.Variant) ? TryResolveHfDirectory(settings.Model) : null;
            resolvedPath = hfDir ?? ResolveModelFile(settings, out variantAdapterSpec);
            if (resolvedPath is null)
                return 1;
            var applied = DotLLM.Cli.Helpers.AutoCli.Resolve(DotLLM.Server.Tuning.AutoCommand.Run, settings.Model, resolvedPath, settings.Device,
                settings.AutoProfile, settings.CtxSize ?? RunContextBound(settings), DotLLM.Cli.Helpers.AutoCli.RunChatSupported, settings.Json, settings.TensorOverlay,
                settings.TernaryAdapterPaths, settings.MtpHead, settings.DFlash);
            if (applied is not null) ApplyAuto(settings, applied.Applied);
        }
        if (MoeOffloadCli.Validate(settings.MoeValues) is { } moeError)
        {
            DeviceCli.PrintError(moeError, settings.Json);
            return 1;
        }

        // #967: --kv-quant-k/-v and --cache-type-k/-v are synonyms; bad values fail before anything loads.
        if (!DotLLM.Cli.Helpers.KvStorageCli.TryBuild(settings.CacheTypeK, settings.CacheTypeV,
                settings.KvQuantK, settings.KvQuantV, settings.CacheWindow, out var kvStorageRequest, out var kvFlagError))
        {
            DeviceCli.PrintError(kvFlagError!, settings.Json);
            return 1;
        }
        // #1888, #1892: a TurboQuant request runs in place or is refused here (before anything loads) or after the load; never another cache.
        if (DotLLM.Cli.Helpers.KvStorageCli.TurboQuantRefusal(DotLLM.Server.KvCommand.Run,
                settings.KvQuantK ?? settings.CacheTypeK, settings.KvQuantV ?? settings.CacheTypeV,
                settings.CacheWindow, settings.Paged, settings.Device, hasDraftModel: !string.IsNullOrEmpty(settings.SpeculativeModel)) is { } tqRefusal)
        {
            DeviceCli.PrintError(tqRefusal, settings.Json);
            return 1;
        }

        // HuggingFace safetensors directory? (config.json + *.safetensors /
        // model.safetensors.index.json). Auto-detected; loads via the
        // safetensors path instead of GGUF. The GGUF path is unchanged.
        if (resolvedPath is null)
        {
            hfDir = string.IsNullOrWhiteSpace(settings.Variant) ? TryResolveHfDirectory(settings.Model) : null;
            if (hfDir is not null)
            {
                resolvedPath = hfDir;
            }
            else
            {
                var ggufPath = ResolveModelFile(settings, out variantAdapterSpec);
                if (ggufPath is null)
                    return 1;
                resolvedPath = ggufPath;
            }
        }

        string? mtpHeadPath = null;
        GgufFile? gguf = null;
        IDisposable? safetensorsSource = null;
        ModelConfig config = null!;
        ITokenizer tokenizer = null!;
        IModel model = null!;
        Func<int, DotLLM.Core.Attention.IKvCache>? vulkanKv = null;
        DeviceCli.Outcome deviceOutcome = null!;

        // Neutrino-2 (#2511): the resolved path is a directory of two .weights containers + companions. No GGUF; CPU and Vulkan, read in place.
        DotLLM.Models.Neutrino2.Neutrino2Distribution? neutrino2 = null;
        if (hfDir is null && DotLLM.Models.Neutrino2.Neutrino2Resolver.TryResolve(resolvedPath, out neutrino2, out string? neutrino2Error))
        {
            if (neutrino2 is null) { DeviceCli.PrintError(neutrino2Error!, settings.Json); return 1; }
            if (settings.TensorOverlay is { Length: > 0 } || settings.MtpHead is not null || settings.DFlash is not null || settings.DSpark is not null)
            {
                DeviceCli.PrintError("--tensor-overlay, --mtp-head, --dflash and --dspark take a GGUF model; Neutrino-2 loads from its .weights containers (use --lora for adapters).", settings.Json);
                return 1;
            }
        }

        void LoadModel()
        {
            if (neutrino2 is not null)
            {
                (config, tokenizer) = neutrino2.LoadSkeleton();
                DotLLM.Server.DeviceLoadResult n2Loaded;
                (n2Loaded, deviceOutcome) = DeviceCli.LoadNeutrino2(neutrino2, config, settings.Device,
                    new ThreadingConfig(settings.Threads, settings.DecodeThreads, settings.NumaPin, settings.PCoreOnly));
                model = n2Loaded.Model;
                vulkanKv = n2Loaded.IsVulkan ? n2Loaded.KvCacheFactory : null;
                return;
            }
            if (hfDir is not null)
            {
                // HuggingFace safetensors checkpoint (e.g. BitNet b1.58 bf16).
                // CPU load via the shared safetensors loader; GPU offload for
                // this path is not wired through the CLI yet.
                // Explicit GPU -> error before loading anything; auto -> CPU with a warning (#790).
                deviceOutcome = DeviceCli.ResolveCpuOnly(settings.Device, "HuggingFace safetensors checkpoints", Path.GetFileName(hfDir));
                var threadingCfg = new ThreadingConfig(
                    settings.Threads, settings.DecodeThreads, settings.NumaPin, settings.PCoreOnly);
                var (m, src, cfg) = ModelLoader.LoadFromSafetensors(hfDir, threadingCfg);
                model = m;
                safetensorsSource = src;
                config = cfg;
                tokenizer = ModelLoader.LoadTokenizerFromHfDirectory(hfDir)
                    ?? throw new InvalidOperationException(
                        $"No tokenizer.json (or legacy vocab.json/merges.txt) found in '{hfDir}'.");
                return;
            }

            gguf = GgufFile.Open(resolvedPath);
            if (DotLLM.Cli.Helpers.TensorOverlayCli.TryAttach(gguf, resolvedPath, settings.TensorOverlay, settings.OverlaySkipBaseHash) is { } overlayError)
                throw new DotLLM.Server.DeviceUnavailableException(overlayError);
            config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            config = GgufModelConfigExtractor.ApplyRoPEOverride(config, BuildRoPEOverride(settings));
            tokenizer = GgufBpeTokenizerFactory.Load(gguf.Metadata);

            // THE shared dispatch (#790) behind serve/run/chat: resolves --device (auto = CUDA, then Vulkan, then CPU with a
            // warning), loads per architecture (Vulkan #259, CUDA full/partial #729/#291, CPU hybrids), and refuses to turn an
            // explicit GPU request into a CPU run.
            // #2299: qwen4exp on an explicit Vulkan device stores tq8 K/V unless a flag or DOTLLM_VK_QWEN4EXP_KV chose a format.
            if (DotLLM.Server.Qwen4ExpKv.DefaultFormat(config, DotLLM.Server.Qwen4ExpKv.BackendOfDevice(settings.Device), kvStorageRequest.KeyText, kvStorageRequest.ValueText,
                    settings.CacheWindow, !string.IsNullOrEmpty(settings.SpeculativeModel), DotLLM.Models.Edge0.Edge0Model.IsSkeleton(gguf)) is { } q4eDefaultKv)
            {
                settings.CacheTypeK = q4eDefaultKv;
                settings.CacheTypeV = q4eDefaultKv;
                DotLLM.Cli.Helpers.KvStorageCli.TryBuild(settings.CacheTypeK, settings.CacheTypeV, settings.KvQuantK, settings.KvQuantV, settings.CacheWindow, out kvStorageRequest, out _);
                if (!settings.Json) AnsiConsole.MarkupLine($"[dim]{Markup.Escape(DotLLM.Server.Qwen4ExpKv.DefaultNotice)}[/]");
                else Console.Error.WriteLine(DotLLM.Server.Qwen4ExpKv.DefaultNotice);
            }
            // #2309: a qwen4exp K/V request that cannot run is refused before the weights load (the post-load Apply repeats the backend-specific rules for an auto device).
            if (DotLLM.Cli.Helpers.KvStorageCli.Qwen4ExpRefusal(config, kvStorageRequest.KeyText, kvStorageRequest.ValueText, settings.CacheWindow, settings.Device,
                    isEdge0: DotLLM.Models.Edge0.Edge0Model.IsSkeleton(gguf)) is { } q4eRefusal)
                throw new DotLLM.Server.DeviceUnavailableException(q4eRefusal);
            DotLLM.Server.DeviceLoadResult loaded;
            // #2299: under `auto` the backend is known only after resolution; the loader plans tq8 when a candidate is Vulkan and the same skips hold.
            bool q4eAutoDefault = DotLLM.Server.Qwen4ExpKv.IsAutoDevice(settings.Device)
                && DotLLM.Server.Qwen4ExpKv.DefaultFormat(config, DotLLM.Server.KvBackendKind.Vulkan, kvStorageRequest.KeyText, kvStorageRequest.ValueText,
                    settings.CacheWindow, !string.IsNullOrEmpty(settings.SpeculativeModel), DotLLM.Models.Edge0.Edge0Model.IsSkeleton(gguf)) is not null;
            (loaded, deviceOutcome) = DeviceCli.Load(gguf, config, settings.Device, settings.GpuLayers,
                new ThreadingConfig(settings.Threads, settings.DecodeThreads, settings.NumaPin, settings.PCoreOnly),
                resolvedPath, MoeOffloadCli.Build(settings.MoeValues), settings.PrefillChunkSize,
                DotLLM.Server.DeviceModelLoader.PlanKv(config, kvStorageRequest.KeyText, kvStorageRequest.ValueText, settings.CacheWindow),   // TurboQuant, and #2309 a qwen4exp q8_0 / f16 flag
                q4eAutoDefault);
            if (loaded.DefaultedKvFormat is { } q4eAutoKv)
            {
                settings.CacheTypeK = q4eAutoKv;
                settings.CacheTypeV = q4eAutoKv;
                DotLLM.Cli.Helpers.KvStorageCli.TryBuild(settings.CacheTypeK, settings.CacheTypeV, settings.KvQuantK, settings.KvQuantV, settings.CacheWindow, out kvStorageRequest, out _);
                if (!settings.Json) AnsiConsole.MarkupLine($"[dim]{Markup.Escape(DotLLM.Server.Qwen4ExpKv.DefaultNoticeFor(auto: true))}[/]");
                else Console.Error.WriteLine(DotLLM.Server.Qwen4ExpKv.DefaultNoticeFor(auto: true));
            }
            model = loaded.Model;
            if (DotLLM.Cli.Helpers.TensorOverlayCli.TryVerifyApplied(gguf) is { } notApplied)
            {
                model.Dispose();
                throw new DotLLM.Server.DeviceUnavailableException(notApplied);
            }
            vulkanKv = loaded.IsVulkan ? loaded.KvCacheFactory : null;   // CUDA/hybrid models build their caches from the model type below
            if (settings.DFlash is not null)
            {
                if (model is not DotLLM.Core.Models.IDFlashDraftAttachable dflashTarget)
                    throw new NotSupportedException($"--dflash: {model.GetType().Name} cannot drive a DFlash drafter (qwen35, nemotron_h and muse-glimmer targets only for now).");
                dflashTarget.AttachDFlashDrafter(settings.DFlash);
            }
            else if (!settings.NoMtp && (settings.DSpark is not null || model is DotLLM.Models.Architectures.DSpark.IInkling2DSparkHost or DotLLM.Models.Architectures.DSpark.IInkling2DrafterRefusal))
            {
                // Inkling 2 DSpark drafter (#2039): explicit --dspark is fatal on failure, an auto-detected sibling is logged and ignored.
                try
                {
                    mtpHeadPath = DotLLM.Models.Architectures.DSpark.Inkling2DSparkResolver.TryAttach(model, resolvedPath, settings.DSpark);
                    if (mtpHeadPath is not null && model is DotLLM.Models.Architectures.DSpark.IInkling2DSparkHost { DeferredDrafter: { } deferred })
                        Console.Error.WriteLine($"[dspark] drafter {Path.GetFileName(mtpHeadPath)} found; it attaches only when prompt + max tokens reach {(deferred.MinContext == int.MaxValue ? "never (opt-in with --dspark)" : deferred.MinContext + " tokens")} (DOTLLM_DSPARK_MIN_CONTEXT).");
                }
                catch (Exception ex) when (settings.DSpark is null)
                {
                    Console.Error.WriteLine($"WARNING: DSpark drafter not attached ({ex.GetType().Name}: {ex.Message}); decoding without speculation.");
                }
            }
            else if (!settings.NoMtp)
            {
                // qwen4exp ships its MTP draft head as a separate GGUF (#820): attach the explicit or auto-detected sibling.
                try
                {
                    mtpHeadPath = DotLLM.Models.Architectures.Qwen4ExpMtpHeadResolver.TryAttach(model, resolvedPath, settings.MtpHead,
                        trunkBytes: model is DotLLM.Core.Models.IMtpHeadAttachable ? DotLLM.HuggingFace.ModelResolver.FileLength(resolvedPath) : -1);
                }
                catch (Exception ex) when (settings.MtpHead is null || ex is NotSupportedException)   // auto-detected: never fatal; explicit: only 'this model cannot take one' is
                {
                    // An auto-detected head that cannot be attached (device memory, a mismatched file) must not take the run down: plain decode works.
                    Console.Error.WriteLine($"WARNING: MTP head not attached ({ex.GetType().Name}: {ex.Message}); decoding without speculation.");
                }
            }
        }

        var loadSw = Stopwatch.StartNew();
        try
        {
            if (settings.Json)
            {
                LoadModel();
            }
            else
            {
                AnsiConsole.Status()
                    .Spinner(Spinner.Known.Dots)
                    .Start("Loading model...", _ => LoadModel());
            }
        }
        catch (DotLLM.Server.DeviceUnavailableException ex)
        {
            // An explicit device that cannot be honoured: a clean what/why/opt-in message and a failing exit code, never a CPU run.
            DeviceCli.PrintError(ex.Message, settings.Json);
            gguf?.Dispose();
            safetensorsSource?.Dispose();
            return 1;
        }
        loadSw.Stop();

        // Resolved device line + (for auto on the CPU) the prominent warning, printed after the spinner so it stays visible.
        DeviceCli.Report(deviceOutcome, settings.Json);
        var moeStart = DotLLM.Core.Moe.MoeTelemetry.Snapshot();   // --verbose: expert-offload summary of this run (#1070)

        // #967: apply the KV storage request to models that own their KV (CUDA hybrid-dense) and warn - never silently
        // ignore - when the selected model/backend cannot honour a flag.
        if (kvStorageRequest.IsSpecified)
        {
            var kvTarget = DotLLM.Cli.Helpers.KvStorageCli.Classify(model, vulkanKv is not null);
            string kvBackend = vulkanKv is not null ? "vulkan" : model.GetType().Namespace?.StartsWith("DotLLM.Cuda", StringComparison.Ordinal) == true ? "cuda" : "cpu";
            foreach (var w in DotLLM.Cli.Helpers.KvStorageCli.Warnings(kvStorageRequest, kvTarget, config.Architecture.ToString(), kvBackend, engineCacheHonoured: true))
            {
                if (settings.Json) Console.Error.WriteLine($"WARNING: {w}");
                else AnsiConsole.MarkupLine($"[yellow]WARNING: {Markup.Escape(w)}[/]");
            }
            try
            {
                DotLLM.Cli.Helpers.KvStorageCli.Apply(model, kvStorageRequest, n =>
                {
                    if (settings.Json) Console.Error.WriteLine($"NOTICE: {n}");
                    else AnsiConsole.MarkupLine($"[yellow]NOTICE: {Markup.Escape(n)}[/]");
                });
            }
            catch (NotSupportedException ex)
            {
                DeviceCli.PrintError(ex.Message, settings.Json);
                model.Dispose();
                gguf?.Dispose();
                safetensorsSource?.Dispose();
                return 1;
            }
        }

        // Display VRAM warning after spinner completes (so it stays visible).
        // In JSON mode, write to stderr so it doesn't corrupt the JSON output.
        string? vramWarning = (model as DotLLM.Cuda.CudaTransformerModel)?.VramWarning
                           ?? (model as DotLLM.Cuda.HybridTransformerModel)?.VramWarning
                           ?? (model as DotLLM.Cuda.Architectures.HybridQwen3HybridDenseTransformerModel)?.VramWarning;
        if (vramWarning is not null)
        {
            if (settings.Json)
                Console.Error.WriteLine($"WARNING: {vramWarning}");
            else
                AnsiConsole.MarkupLine($"[yellow]WARNING: {Markup.Escape(vramWarning)}[/]");
        }

        // Load LoRA adapter(s) if requested.
        // innerAdapters: every per-spec adapter (must be disposed in finally).
        // compositeAdapter: rank-concat result when >1 adapter (also dispose in finally).
        // loraAdapter: the single adapter passed to the generator (either one inner or the composite).
        var innerAdapters = new List<ILoraAdapter>();
        ILoraAdapter? compositeAdapter = null;
        ILoraAdapter? loraAdapter = null;

        // A "base + adapter" variant (#2111) is applied through the same path as --lora (runtime, never merged), first in the stack.
        string[] loraSpecs = variantAdapterSpec is null ? settings.LoraPaths : [variantAdapterSpec, .. settings.LoraPaths];

        // #2108: a model that does not apply adapters (e.g. a hybrid --gpu-layers N split, Mamba/NemotronH, the pipeline models) is refused
        // up front with a one-line error, before any adapter file is read. It used to fail inside the first forward with a stack trace.
        // Based on loraSpecs (not settings.LoraPaths) so an adapter VARIANT is covered too.
        if (loraSpecs.Length > 0 && !model.SupportsRuntimeLora)
        {
            Console.Error.WriteLine($"--lora: {new LoraNotSupportedException(model.GetType()).Message}");
            model.Dispose(); gguf?.Dispose(); safetensorsSource?.Dispose();
            return 1;
        }

        if (loraSpecs.Length > 0)
        {
            var stack = new List<(ILoraAdapter adapter, float weight)>(loraSpecs.Length);
            for (int i = 0; i < loraSpecs.Length; i++)
            {
                var (path, weight) = LoraSpec.Parse(loraSpecs[i]);
                string adapterName = $"cli[{i}]";
                var inner = GgufLoraAdapterLoader.LoadAny(adapterName, path, config);
                innerAdapters.Add(inner);
                if (!inner.IsCompatible(config))
                    throw new InvalidOperationException(
                        $"LoRA adapter at '{path}' is incompatible with this base model.");
                stack.Add((inner, weight));
            }

            if (stack.Count == 1)
            {
                // Single adapter: pass directly (avoids the F32-only composer constraint); a path=weight spec scales it at the application point.
                loraAdapter = stack[0].weight == 1f ? stack[0].adapter : new ScaledLoraAdapter(stack[0].adapter, stack[0].weight);
            }
            else
            {
                // Multiple adapters: compose into a single rank-concatenated adapter.
                compositeAdapter = LoraComposer.Compose(stack, config);
                loraAdapter = compositeAdapter;
            }
        }
        // #2108: adapter-level admission (sites / shapes the model cannot apply whole): one line before any prefill, no stack trace.
        try { LoraAdmission.EnsureSupported(model, loraAdapter); }
        catch (LoraNotSupportedException ex)
        {
            Console.Error.WriteLine($"--lora: {ex.Message}");
            foreach (var inner in innerAdapters) inner.Dispose();
            compositeAdapter?.Dispose();
            model.Dispose(); gguf?.Dispose(); safetensorsSource?.Dispose();
            return 1;
        }

        // Ternary residual adapter(s) (#1616, #1711): attached through the shared TernaryAdapterAttach (CPU hook or Vulkan device modifier);
        // a model without a hook is a hard error, never a silent base-model run.
        DotLLM.Server.TernaryAdapterAttach.Handle? ternaryHandle = null;
        if (settings.TernaryAdapterPaths.Length > 0)
        {
            try
            {
                ternaryHandle = DotLLM.Server.TernaryAdapterAttach.Attach(model, config, settings.TernaryAdapterPaths);
            }
            catch (Exception ex) when (ex is InvalidDataException or InvalidOperationException or NotSupportedException or IOException or ArgumentException)
            {
                Console.Error.WriteLine(ex.Message.StartsWith("--ternary-adapter", StringComparison.Ordinal) ? ex.Message : $"--ternary-adapter: {ex.Message}");
                foreach (var inner in innerAdapters) inner.Dispose();
                model.Dispose(); gguf?.Dispose(); safetensorsSource?.Dispose();
                return 1;
            }
        }

        var threadingInfo = new ThreadingConfig(settings.Threads, settings.DecodeThreads, settings.NumaPin, settings.PCoreOnly);

        // Parse tool definitions and format prompt via chat template when tools are provided
        ToolDefinition[]? tools = ChatCommand.ParseToolDefinitions(settings.Tools);
        IToolCallParser? toolCallParser = null;
        string effectivePrompt = prompt;
        if (tools is { Length: > 0 } && gguf is null && neutrino2 is null)
        {
            // Tool calling relies on the GGUF-embedded chat template; the HF
            // safetensors path doesn't surface one here. Fall back to the raw
            // prompt so generation still runs.
            if (settings.Json)
                Console.Error.WriteLine("WARNING: --tools is not supported for HuggingFace safetensors models; ignoring.");
            else
                AnsiConsole.MarkupLine("[yellow]WARNING: --tools is not supported for HuggingFace safetensors models; ignoring.[/]");
            tools = null;
        }
        if (tools is { Length: > 0 })
        {
            string bosToken = tokenizer.DecodeToken(tokenizer.BosTokenId);
            string eosToken = tokenizer.DecodeToken(tokenizer.EosTokenId);
            var chatTemplate = (neutrino2 is not null
                    ? GgufChatTemplateFactory.TryCreate(config, bosToken, eosToken, tokenizer)
                    : GgufChatTemplateFactory.TryCreate(gguf!.Metadata, tokenizer, config.Architecture))
                ?? GgufChatTemplateFactory.CreatePlainFallback(tokenizer);

            var messages = new List<ChatMessage>
            {
                new() { Role = "user", Content = prompt }
            };
            effectivePrompt = chatTemplate.Apply(messages, new ChatTemplateOptions
            {
                AddGenerationPrompt = true,
                Tools = tools
            });
            toolCallParser = neutrino2 is not null
                ? GgufChatTemplateFactory.CreateToolCallParser(config)
                : GgufChatTemplateFactory.CreateToolCallParser(gguf!.Metadata, config.Architecture);
        }
        var toolChoice = ChatCommand.ParseToolChoice(settings.ToolChoiceStr, tools);

        // Image input (#2035): encode the images, wrap the prompt as one chat turn of content parts (images first, then the text) through
        // the model's own template; the engine widens each rendered placeholder to the image's token count.
        List<DotLLM.Core.Vision.ImageEmbeddings>? imageEmbeddings = null;
        if (settings.Images.Length > 0)
        {
            try
            {
                if (model is DotLLM.Core.Vision.IImageInputModel imageCapable) imageCapable.EnsureImagesSupported();   // before the encode
                if (model is not DotLLM.Core.Vision.IImageInputModel)
                    throw new NotSupportedException($"--image: the {config.Architecture} model does not accept image input (supported: Inkling 2, Bonsai 2.5 / Qwen3.5+ hybrid with a Qwen3-VL mmproj, and Muse Glimmer 1.5 with its mmproj).");
                if (neutrino2 is not null) throw new NotSupportedException("--image: Neutrino-2 is text only here (its release ships no vision tower or projector).");
                if (gguf is null) throw new NotSupportedException("--image needs a GGUF model with an embedded chat template.");
                // A LoRA adapter rides the image prefill (#2097) on a model that applies it there; any other model would silently run the base model: refuse, as the server does.
                if (loraAdapter is not null && !DotLLM.Core.Lora.VisionLoraSites.IsVisionOnly(loraAdapter) && model is not DotLLM.Core.Vision.IImageInputModel { SupportsImageLora: true })
                    throw new NotSupportedException($"--image cannot be combined with --lora on the {config.Architecture} model: its image prefill does not apply the adapter.");
                var imageLimits = DotLLM.Core.Vision.ImageLimits.Resolve(overLimit: settings.ImageOverLimit);
                if (settings.Images.Length > imageLimits.MaxImagesPerRequest)
                    throw new NotSupportedException($"--image: {settings.Images.Length} images given, at most {imageLimits.MaxImagesPerRequest} are accepted (DOTLLM_IMAGE_MAX_IMAGES).");
                string? mmproj = settings.Mmproj ?? DotLLM.Models.Vision.VisionSupport.FindMmproj(resolvedPath!);
                if (mmproj is null || !File.Exists(mmproj))
                    throw new FileNotFoundException("--image: no vision projector found; pass --mmproj <mmproj-*.gguf> (or place it next to the model).");
                var parts = new List<ChatContentPart>();
                imageEmbeddings = new List<DotLLM.Core.Vision.ImageEmbeddings>();
                var towerEncoder = DotLLM.Models.Vision.VisionSupport.LoadEncoderForChecked(model, mmproj, threadingInfo, imageLimits.OverLimit);
                // Vision-tower / projector LoRA (#2170): a device encoder without adapter hooks hands the encode to the CPU tower (host F16 embeddings either way).
                if (DotLLM.Core.Lora.VisionLoraSites.HasVision(loraAdapter) && !towerEncoder.SupportsVisionLora)
                {
                    DotLLM.Models.Vision.VisionLoraFallback.Warn(towerEncoder.GetType().Name, loraAdapter!.Name);
                    towerEncoder.Dispose();
                    towerEncoder = DotLLM.Models.Vision.VisionSupport.LoadEncoder(mmproj, threadingInfo, imageLimits.OverLimit);
                }
                using (var encoder = towerEncoder)
                {
                    foreach (string path in settings.Images)
                    {
                        var img = DotLLM.Models.Vision.ImageDecoder.Load(path, imageLimits);
                        imageEmbeddings.Add(encoder.Encode(img, loraAdapter));
                        parts.Add(new ChatContentPart { Type = "image_url", ImageUrl = "file:" + Path.GetFileName(path) });
                    }
                }
                parts.Add(new ChatContentPart { Type = "text", Text = prompt });
                var imageTemplate = GgufChatTemplateFactory.TryCreate(gguf.Metadata, tokenizer, config.Architecture)
                    ?? throw new NotSupportedException("--image: the model has no chat template that can place images.");
                effectivePrompt = imageTemplate.Apply(
                    new List<ChatMessage> { new() { Role = "user", Content = prompt, ContentParts = parts } },
                    new ChatTemplateOptions { AddGenerationPrompt = true });
            }
            catch (Exception ex) when (ex is NotSupportedException or FileNotFoundException or InvalidDataException or IOException or ArgumentException)
            {
                if (settings.Json) Console.Error.WriteLine($"Error: {ex.Message}");
                else AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
                if (imageEmbeddings is not null) foreach (var e in imageEmbeddings) e.Dispose();
                model.Dispose(); gguf?.Dispose(); safetensorsSource?.Dispose();
                return 1;
            }
        }

        // Build inference options from CLI flags
        var responseFormat = settings.ResponseFormat.ToLowerInvariant() switch
        {
            "json_object" => (Core.Configuration.ResponseFormat)new Core.Configuration.ResponseFormat.JsonObject(),
            "json_schema" => BuildJsonSchemaFormat(settings.Schema),
            "regex" => BuildRegexFormat(settings.Pattern),
            "grammar" => BuildGrammarFormat(settings.Grammar),
            _ => null
        };

        // When required/function, constrain output to valid tool-call JSON (bare JSON object).
        if (responseFormat is null && tools is { Length: > 0 } && (toolChoice is ToolChoice.Required or ToolChoice.Function))
        {
            string argumentsKey = toolCallParser is LlamaToolCallParser ? "parameters" : "arguments";
            responseFormat = toolChoice switch
            {
                ToolChoice.Required => new Core.Configuration.ResponseFormat.JsonSchema
                    { Schema = ToolCallSchemaBuilder.BuildForRequired(tools, argumentsKey), Name = "tool_call" },
                ToolChoice.Function fn => new Core.Configuration.ResponseFormat.JsonSchema
                    { Schema = ToolCallSchemaBuilder.BuildForFunction(tools.First(t => t.Name == fn.Name), argumentsKey), Name = "tool_call" },
                _ => responseFormat
            };
            // Constrained output is bare JSON → parse with the generic (markerless) parser (#325).
            toolCallParser = ToolCallParserFactory.ForToolChoice(
                toolChoice, toolCallParser ?? new GenericToolCallParser());
        }
        var inferenceOptions = new InferenceOptions
        {
            Temperature = settings.Temperature,
            TopK = settings.TopK,
            TopP = settings.TopP,
            MinP = settings.MinP,
            RepetitionPenalty = settings.RepeatPenalty,
            RepetitionPenaltyWindow = settings.RepeatLastN,
            FrequencyPenalty = settings.FrequencyPenalty,
            PresencePenalty = settings.PresencePenalty,
            LogitBias = ParseLogitBias(settings.LogitBias),
            TopNSigma = settings.TopNSigma,
            DryMultiplier = settings.DryMultiplier,
            DryBase = settings.DryBase,
            DryAllowedLength = settings.DryAllowedLength,
            DryPenaltyLastN = settings.DryPenaltyLastN,
            DrySequenceBreakers = settings.DrySequenceBreakers is { Length: > 0 }
                ? settings.DrySequenceBreakers
                : new InferenceOptions().DrySequenceBreakers,
            MaxTokens = settings.MaxTokens,
            Seed = settings.Seed,
            ResponseFormat = responseFormat,
            Threading = threadingInfo,
            Images = imageEmbeddings,
            ImagePlaceholderTokenId = imageEmbeddings is null ? null : tokenizer.Encode(DotLLM.Models.Vision.VisionSupport.ImagePlaceholderText(config.Architecture)) is { Length: 1 } ph ? ph[0]
                : throw new InvalidOperationException("the tokenizer does not map the image placeholder to a single token"),
            ImageStartTokenId = imageEmbeddings is null || DotLLM.Models.Vision.VisionSupport.ImageBoundaryTexts(config.Architecture) is not { } bs ? null
                : tokenizer.Encode(bs.Start) is { Length: 1 } sId ? sId[0] : throw new InvalidOperationException("the tokenizer does not map the image start marker to a single token"),
            ImageEndTokenId = imageEmbeddings is null || DotLLM.Models.Vision.VisionSupport.ImageBoundaryTexts(config.Architecture) is not { } be ? null
                : tokenizer.Encode(be.End) is { Length: 1 } eId ? eId[0] : throw new InvalidOperationException("the tokenizer does not map the image end marker to a single token")
        };

        if (!settings.Json)
        {
            // Build compact pre-gen header rule
            var quantLabel = InferQuantLabel(resolvedPath, settings.Quant);
            var samplingLabel = BuildSamplingLabel(settings);
            var deviceLabel = model switch
            {
                DotLLM.Cuda.CudaTransformerModel => DotLLM.Cuda.CudaDevice.GetDevice(DeviceCli.CudaOrdinal(deviceOutcome.Resolved)).ToString(),
                DotLLM.Cuda.HybridTransformerModel h => $"hybrid {h.NumGpuLayers}gpu/{config.NumLayers - h.NumGpuLayers}cpu",
                DotLLM.Cuda.Architectures.HybridQwen3HybridDenseTransformerModel h => $"hybrid {h.NumGpuLayers}gpu/{config.NumLayers - h.NumGpuLayers}cpu",
                _ when vulkanKv is not null => $"vulkan {DeviceCli.DeviceLabel(deviceOutcome.Resolved)}",
                _ => $"{threadingInfo.EffectiveThreadCount} threads"
            };
            var segments = $"{config.Architecture} {config.NumLayers}L/{config.HiddenSize}H | {quantLabel} | {deviceLabel} | {samplingLabel}";
            AnsiConsole.Write(new Rule($"[grey]dotllm | {Markup.Escape(segments)}[/]").LeftJustified());
            AnsiConsole.WriteLine();
        }

        DotLLM.Engine.KvCache.PagedKvCacheFactory? pagedFactory = null;
        DotLLM.Cuda.CudaPagedKvCacheFactory? cudaPagedFactory = null;
        try
        {
            // Add stop sequences for tool calling end-of-turn tokens
            if (tools is { Length: > 0 })
            {
                string eosTokenStr = tokenizer.DecodeToken(tokenizer.EosTokenId);
                var toolStopSeqs = new List<string>();
                foreach (var marker in new[] { "<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end|>", "</s>", "</tool_call>" })
                {
                    if (marker != eosTokenStr)
                        toolStopSeqs.Add(marker);
                }
                inferenceOptions = inferenceOptions with { StopSequences = toolStopSeqs };
            }

            if (!settings.Json)
                Console.Write(tools is { Length: > 0 } ? "" : prompt);

            var kvConfig = DotLLM.Cli.Helpers.KvStorageCli.BuildKvConfig(kvStorageRequest, settings.CacheWindow, out string? tqMismatch);

            Func<ModelConfig, int, DotLLM.Core.Attention.IKvCache>? kvFactory = null;
            if (kvConfig.IsTurboQuantAny)
            {
                // #1892: first, so no branch below can take it (IsQuantized excludes TurboQuant): the same in-place cache serve builds.
                string? tqPostRefusal = DotLLM.Server.TurboQuantKv.PostLoadRefusal(kvConfig, tqMismatch, DotLLM.Server.KvCommand.Run, settings.Paged,
                    config, model, hasDraftModel: !string.IsNullOrEmpty(settings.SpeculativeModel),
                    mtpWillAttach: string.IsNullOrEmpty(settings.SpeculativeModel) && !settings.NoMtp && model.SupportsMtp);
                if (tqPostRefusal is not null)
                {
                    DeviceCli.PrintError(tqPostRefusal, settings.Json);
                    return 1;   // the finally below disposes the model: a second Dispose here tore GPU models down twice
                }
                if (!settings.Json)
                    AnsiConsole.MarkupLine($"[dim]KV cache: TurboQuant {kvConfig.TurboQuantBits}-bit" +
                        (kvConfig.TurboQuantUseQjl ? " with QJL (dequant-scratch CPU path)" : ", read in place in code space") + "[/]");
                if (DotLLM.Server.TurboQuantKv.QualityWarning(kvConfig, config) is { } tqWarn)
                    Console.Error.WriteLine(tqWarn);
                kvFactory = DotLLM.Server.TurboQuantKv.CreateFactory(model, kvConfig);
            }
            else if (vulkanKv is not null)
            {
                if (kvConfig.IsQuantized && model is DotLLM.Vulkan.VulkanTransformerModel vkModel
                    && !vkModel.TryUseInPlaceQuantizedKv(kvConfig.KeyDType, kvConfig.ValueDType, DotLLM.Vulkan.VulkanModelLoader.ResolveSpvDir()))
                {
                    string spvDir = DotLLM.Vulkan.VulkanModelLoader.ResolveSpvDir();
                    kvFactory = (cfg, size) => vkModel.CreateQuantizedKvCache(
                        spvDir, size, kvConfig.KeyDType, kvConfig.ValueDType);
                }
                else
                {
                    var vkFactory = vulkanKv;
                    kvFactory = (cfg, size) => vkFactory(size);
                }
            }
            else if (model is DotLLM.Cuda.CudaTransformerModel cudaModel)
            {
                if (settings.Paged && kvConfig.IsQuantized)
                {
                    Console.Error.WriteLine("WARNING: Paged KV-cache does not support quantization yet, using quantized GPU cache.");
                    kvFactory = (cfg, size) => cudaModel.CreateKvCache(size, kvConfig);
                }
                else if (settings.Paged)
                {
                    // Issue #252: block-scattered device storage + gather-into-scratch attention
                    // dispatch. Mirrors the CPU `--paged` branch below.
                    // #1833: sized to free VRAM (a fixed 65536-token pool spills into shared memory on 12 GB cards).
                    cudaPagedFactory = cudaModel.CreateFittedPagedKvCacheFactory(
                        Math.Min(config.MaxSequenceLength, DotLLM.Cuda.CudaPagedKvCacheFactory.DefaultMaxTotalTokens), out string poolSummary);
                    Console.Error.WriteLine($"[dotllm] {poolSummary}");
                    var factory = cudaPagedFactory;
                    kvFactory = (cfg, size) => cudaModel.CreatePagedKvCache(factory.Pool, size);
                }
                else
                {
                    kvFactory = kvConfig.IsQuantized
                        ? (cfg, size) => cudaModel.CreateKvCache(size, kvConfig)
                        : (cfg, size) => cudaModel.CreateKvCache(size);
                }
            }
            else if (model is DotLLM.Cuda.HybridTransformerModel hybridModel)
            {
                if (settings.Paged)
                    Console.Error.WriteLine("WARNING: Paged KV-cache not supported with hybrid GPU, using hybrid cache.");
                kvFactory = (cfg, size) => hybridModel.CreateKvCache(size);
            }
            else if (model is DotLLM.Cuda.Architectures.HybridQwen3HybridDenseTransformerModel qwen35HybridModel)
            {
                if (settings.Paged)
                    Console.Error.WriteLine("WARNING: Paged KV-cache not supported with hybrid GPU, using hybrid cache.");
                kvFactory = (cfg, size) => qwen35HybridModel.CreateKvCache(size);
            }
            else if (model is DotLLM.Cuda.Architectures.CudaQwen3HybridDenseTransformerModel qwen35DenseGpu)
            {
                // #967: owns its KV (per-attention-slot device buffers behind a length-only handle); storage format
                // was applied right after load via ConfigureKvStorage. Never the host SimpleKvCache/QuantizedKvCache.
                if (settings.Paged)
                    Console.Error.WriteLine("WARNING: Paged KV-cache not supported for the CUDA hybrid-dense model, using its own KV cache.");
                kvFactory = (cfg, size) => qwen35DenseGpu.CreateKvCache(size);
            }
            else if (model is DotLLM.Cuda.Architectures.CudaLfm2MoeTransformerModel lfmGpu)
            {
                DotLLM.Cuda.Architectures.CudaLfm2MoeTransformerModel.ValidateKvStorage(kvConfig.KeyDType, kvConfig.ValueDType, settings.CacheWindow);
                if (settings.Paged)
                    Console.Error.WriteLine("WARNING: Paged KV-cache not supported for CUDA LFM2; using the model's own sparse cache.");
                kvFactory = (cfg, size) => lfmGpu.CreateKvCache(size);
            }
            else if (model is DotLLM.Cuda.Architectures.CudaLfm3TransformerModel lfm3Gpu)
            {
                DotLLM.Cuda.Architectures.CudaLfm3TransformerModel.ValidateKvStorage(kvConfig.KeyDType, kvConfig.ValueDType, settings.CacheWindow);
                if (settings.Paged)
                    Console.Error.WriteLine("WARNING: Paged KV-cache not supported for CUDA LFM3; using the model's own F16 cache.");
                kvFactory = (cfg, size) => lfm3Gpu.CreateKvCache(size);
            }
            else if (model is DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel qwen3MoeHybridGpu)
            {
                qwen3MoeHybridGpu.ValidateKvRequest(kvConfig.KeyDType, kvConfig.ValueDType, settings.CacheWindow);   // #2309: Qwen4Exp stores f16 / q8_0; the Qwen3.5-MoE hybrid still refuses quantized KV
                // #2185: the Qwen3.5 MoE / Qwen4Exp CUDA host owns its K/V (F16 slots behind a length-only handle), as the server path already does (#274); the generic caches are refused by the model.
                if (settings.Paged)
                    Console.Error.WriteLine("WARNING: Paged KV-cache not supported for the CUDA Qwen3.5-MoE-hybrid model, using its own KV cache.");
                kvFactory = (cfg, size) => qwen3MoeHybridGpu.CreateKvCache(size);
            }
            else if (model is DotLLM.Cuda.Architectures.CudaNemotronHTransformerModel nemotronHGpu)
            {
                // #729: all-GPU fallback for a partial request on Nemotron-H (sparse attention-only KV).
                kvFactory = (cfg, size) => nemotronHGpu.CreateKvCache(size);
            }
            else if (settings.Paged && (!kvConfig.IsQuantized || DotLLM.Server.ServerStartup.IsPagedQ8Eligible(kvConfig, config, model)))
            {
                // Blocks are F16 when a type is given, Q8_0 when none is (#1284) or q8_0 K+V is requested.
                var blockType = DotLLM.Server.ServerStartup.ResolvePagedBlockType(
                    kvStorageRequest.Key is not null || kvStorageRequest.Value is not null, kvConfig, config, model, out string? kvInfo);
                if (kvInfo is not null && !settings.Json)
                    Console.Error.WriteLine($"INFO: {kvInfo}");
                pagedFactory = new DotLLM.Engine.KvCache.PagedKvCacheFactory(
                    config.NumLayers, config.NumKvHeads, config.HeadDim, elementType: blockType);
                kvFactory = (cfg, size) => pagedFactory.Create(size);
            }
            else if (settings.Paged && kvConfig.IsQuantized)
            {
                Console.Error.WriteLine("WARNING: Paged KV-cache supports q8_0 K+V only (uniform, non-hybrid models); using quantized simple cache.");
                try { DotLLM.Engine.KvCache.QuantizedKvCache.ValidateHeadDim(kvConfig.KeyDType, kvConfig.ValueDType, config.HeadDim); }
                catch (ArgumentException ex)
                {
                    if (!settings.Json) AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
                    else Console.Error.WriteLine($"Error: {ex.Message}");
                    return 1;
                }
                kvFactory = (cfg, size) => new DotLLM.Engine.KvCache.QuantizedKvCache(
                    DotLLM.Core.Attention.KvGeometry.FromConfig(cfg, model?.SupportsCompactSlidingKv == true), size,
                    kvConfig.KeyDType, kvConfig.ValueDType, kvConfig.MixedPrecisionWindowSize);
            }
            else if (kvConfig.IsQuantized)
            {
                try { DotLLM.Engine.KvCache.QuantizedKvCache.ValidateHeadDim(kvConfig.KeyDType, kvConfig.ValueDType, config.HeadDim); }
                catch (ArgumentException ex)
                {
                    if (!settings.Json) AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
                    else Console.Error.WriteLine($"Error: {ex.Message}");
                    return 1;
                }
                kvFactory = (cfg, size) => new DotLLM.Engine.KvCache.QuantizedKvCache(
                    DotLLM.Core.Attention.KvGeometry.FromConfig(cfg, model?.SupportsCompactSlidingKv == true), size,
                    kvConfig.KeyDType, kvConfig.ValueDType, kvConfig.MixedPrecisionWindowSize);
            }

            // Load speculative draft model if requested
            IModel? draftModel = null;
            Func<ModelConfig, int, DotLLM.Core.Attention.IKvCache>? draftKvFactory = null;
            GgufFile? draftGguf = null;
            if (!string.IsNullOrEmpty(settings.SpeculativeModel))
            {
                var draftPath = GgufFileResolver.Resolve(settings.SpeculativeModel, null);
                if (draftPath is null)
                {
                    if (!settings.Json)
                        AnsiConsole.MarkupLine("[red]Speculative draft model not found.[/]");
                    else
                        Console.Error.WriteLine("Error: Speculative draft model not found.");
                    return 1;
                }

                draftGguf = GgufFile.Open(draftPath);
                var draftConfig = GgufModelConfigExtractor.Extract(draftGguf.Metadata);
                if (!DotLLM.Engine.SpeculativeConstants.AreVocabsCompatible(config.VocabSize, draftConfig.VocabSize))
                {
                    var msg = $"Draft model vocab size ({draftConfig.VocabSize}) differs from target ({config.VocabSize}) by more than {DotLLM.Engine.SpeculativeConstants.MaxVocabSizeDifference} tokens.";
                    if (!settings.Json)
                        AnsiConsole.MarkupLine($"[red]{Markup.Escape(msg)}[/]");
                    else
                        Console.Error.WriteLine($"Error: {msg}");
                    return 1;
                }

                // #2064: the draft goes on the target's device; a target that cannot verify drafts loads none.
                var draft = DotLLM.Server.DraftModelLoader.Load(model, deviceOutcome.Resolved, draftGguf, draftConfig, settings.SpeculativeK ?? DotLLM.Engine.TextGenerator.DefaultSpeculativeCandidates,
                    new ThreadingConfig(settings.Threads, settings.DecodeThreads),
                    message =>
                    {
                        if (settings.Json) Console.Error.WriteLine($"WARNING: {message}");
                        else AnsiConsole.MarkupLine($"[yellow]WARNING: {Markup.Escape(message)}[/]");
                    });
                draftModel = draft?.Model;
                draftKvFactory = draft?.KvCacheFactory;

                if (draft is not null && !settings.Json)
                    AnsiConsole.MarkupLine($"[dim]Speculative decoding: K={settings.SpeculativeK ?? DotLLM.Engine.TextGenerator.DefaultSpeculativeCandidates}, draft={System.IO.Path.GetFileName(draftPath)} on {draft.Device}[/]");

                // #2143: the verify forwards carry the adapter on a model that claims it; elsewhere the draft is ignored for an adapter request.
                if (loraSpecs.Length > 0 && draft is not null && DotLLM.Engine.SpeculationSupport.AdapterBlocker(model) is { } specLoraBlocker)
                {
                    string specLoraWarning = $"WARNING: --lora turns draft-model speculation off on this model: {specLoraBlocker}.";
                    if (settings.Json) Console.Error.WriteLine(specLoraWarning);
                    else AnsiConsole.MarkupLine($"[yellow]{Markup.Escape(specLoraWarning)}[/]");
                }
            }

            // Disposed before the target (inner scope): a GPU draft shares the target's device.
            using GgufFile? ownedDraftGguf = draftGguf;
            using IModel? ownedDraft = draftModel;

            if (!settings.Json && draftModel is null && !settings.NoMtp && model.SupportsMtp)
                AnsiConsole.MarkupLine($"[dim]MTP self-speculative decoding: K={(settings.SpeculativeK is null && model.MtpPreferredDraftTokens > 0 ? model.MtpPreferredDraftTokens : settings.SpeculativeK ?? DotLLM.Engine.TextGenerator.DefaultSpeculativeCandidates)} ({(mtpHeadPath is null ? "model carries an MTP head" : (System.IO.Directory.Exists(mtpHeadPath) ? "Edge0 head: " + Markup.Escape(mtpHeadPath) + "; adaptive gate on; DOTLLM_EDGE0_MTP=0 opts out" : "head: " + Markup.Escape(System.IO.Path.GetFileName(mtpHeadPath))))}; disable with --no-mtp)[/]");

            var generator = new TextGenerator(model, tokenizer, kvFactory,
                draftModel: draftModel, draftKvCacheFactory: draftKvFactory, speculativeCandidates: settings.SpeculativeK,
                mtpEnabled: !settings.NoMtp, mtpAdaptive: true,
                // #1851: a GPU/CPU split prefills in chunks (1024 unless --prefill-chunk-size), the scratch it was planned for.
                prefillChunkSize: model is DotLLM.Cuda.HybridTransformerModel
                    ? DotLLM.Cuda.CudaAutoSplit.SplitPrefillChunk(settings.PrefillChunkSize) : settings.PrefillChunkSize,
                promptLookup: settings.PromptLookupOptions);
            if (settings.CloverDecode is not null)
                generator.CloverDecode = DotLLM.Engine.TextGenerator.ParseCloverDecodeOption(settings.CloverDecode);
            var totalSw = Stopwatch.StartNew();
            int generated = 0;
            InferenceTimings timings = default;
            FinishReason finishReason = FinishReason.Length;
            var generatedText = new System.Text.StringBuilder();

            try
            {
                await foreach (var token in generator.GenerateStreamingTokensAsync(effectivePrompt, inferenceOptions, adapter: loraAdapter))
                {
                    generatedText.Append(token.Text);
                    if (!settings.Json)
                        Console.Write(token.Text);

                    if (token.FinishReason is null || token.Text.Length > 0)
                        generated++;
                    if (token.FinishReason.HasValue)
                    {
                        finishReason = token.FinishReason.Value;
                        timings = token.Timings ?? default;
                    }
                }
            }
            catch (LoraNotSupportedException ex)
            {
                // #2108: the generator refused an adapter the model cannot apply; a one-line error, not a stack trace.
                if (settings.Json)
                    Console.Error.WriteLine($"Error: {ex.Message}");
                else
                {
                    Console.WriteLine();
                    AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
                }
                return 1;
            }
            catch (DotLLM.Core.Configuration.DeviceMemoryAdmissionException ex)
            {
                // #1848: a device allocation the request needs does not fit in free GPU memory and was refused rather than spilled.
                // The message names the buffer, the sizes and the remedies; a stack trace adds nothing.
                if (settings.Json)
                    Console.Error.WriteLine($"Error: {ex.Message}");
                else
                {
                    Console.WriteLine();
                    AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
                }
                return 1;
            }

            totalSw.Stop();

            // Read timings from streaming result
            double loadMs = loadSw.Elapsed.TotalMilliseconds;
            double promptEvalMs = timings.PrefillTimeMs;
            double evalMs = timings.DecodeTimeMs;
            double samplerMs = timings.SamplingTimeMs;
            double totalMs = totalSw.Elapsed.TotalMilliseconds;
            int promptLen = timings.PrefillTokenCount;
            int evalSteps = timings.DecodeTokenCount;

            // Compute metrics
            int totalTokens = promptLen + generated;
            double decodeTokPerSec = evalSteps > 0 ? evalSteps / (evalMs / 1000.0) : 0;
            double prefillTokPerSec = promptLen > 0 ? promptLen / (promptEvalMs / 1000.0) : 0;
            double totalTokPerSec = totalTokens > 0 ? totalTokens / (totalMs / 1000.0) : 0;

            // Memory metrics
            long modelWeightsBytes;
            if (gguf is not null)
            {
                modelWeightsBytes = gguf.IsSplit
                    ? gguf.DataSectionLength
                    : ResolvedFileLength(resolvedPath) - gguf.DataSectionOffset;
            }
            else
            {
                // HF safetensors: sum the on-disk shard sizes in the directory.
                modelWeightsBytes = Directory
                    .EnumerateFiles(resolvedPath, "*.safetensors", SearchOption.TopDirectoryOnly)
                    .Sum(f => ResolvedFileLength(f));
            }
            long computeBytes = model.ComputeMemoryBytes;
            int cacheSize = Math.Min(promptLen + settings.MaxTokens, config.MaxSequenceLength);
            // Use actual KV-cache bytes from engine timings (reflects quantization compression).
            // Fall back to computed estimate for GPU caches (based on config).
            long kvCacheBytes;
            var hybridKv = DotLLM.Cli.Helpers.KvStorageCli.Describe(model, cacheSize);
            if (hybridKv is not null)
                kvCacheBytes = hybridKv.Value.Bytes;
            else if (timings.KvCacheBytes > 0)
                kvCacheBytes = timings.KvCacheBytes;
            else if (kvConfig.IsTurboQuantAny)
            {
                // Codes + norms, not F16 (#1892); rings, guard words and scratch through the shared estimate when the cache keeps compact windows (#2440).
                var tqGeom = DotLLM.Core.Attention.KvGeometry.FromConfig(config, model.SupportsCompactSlidingKv);
                var tqLayout = new DotLLM.Core.Attention.TurboQuantLayout(config.HeadDim, config.NumKvHeads, kvConfig.TurboQuantBits,
                    DotLLM.Core.Attention.TurboQuantLayout.DefaultNorm);
                kvCacheBytes = tqGeom.HasSlidingWindows && tqGeom.IsUniform
                    ? DotLLM.Core.Attention.KvMemoryEstimate.Estimate(tqGeom, cacheSize, DotLLM.Core.Attention.KvLayouts.TurboQuant(tqLayout),
                        DotLLM.Core.Attention.KvMoveScratch.Persistent, 256, growOnly: true).ResidentBytes
                    : DotLLM.Core.Attention.TurboQuantInPlaceSupport.KvBytesPerToken(config, kvConfig) * cacheSize;
            }
            else if (kvConfig.IsQuantized)
                kvCacheBytes = ComputeQuantizedKvBytes(config, cacheSize, kvConfig);
            else
            {
                // Fallback when the cache reported no bytes: the shared estimate, rings included (#2440), not slots x context x row.
                var geom = DotLLM.Core.Attention.KvGeometry.FromConfig(config, model.SupportsCompactSlidingKv);
                int elem = model is DotLLM.Cuda.CudaTransformerModel ? sizeof(ushort) : sizeof(float);
                // An unchunked prompt regrows every ring to the prompt length (CPU: preferred chunk 0), which the peak includes.
                int append = settings.PrefillChunkSize > 0 ? Math.Min(settings.PrefillChunkSize, promptLen)
                    : model.PreferredPrefillChunkTokens > 0 ? Math.Min(model.PreferredPrefillChunkTokens, promptLen) : promptLen;
                kvCacheBytes = DotLLM.Core.Attention.KvMemoryEstimate.Estimate(geom, cacheSize,
                    DotLLM.Core.Attention.KvLayouts.Dense(geom, elem), DotLLM.Core.Attention.KvMoveScratch.None, appendRows: append).PeakBytes;
            }
            // R4-interleaved buffers are a second, committed copy of the weights held alongside
            // the mapped file — counting only the mapping understates the footprint by ~2x.
            long repackedBytes = model.RepackedWeightBytes;
            long totalMemory = modelWeightsBytes + repackedBytes + computeBytes + kvCacheBytes;

            // Backend/decode-path diagnostics
            string samplerPath = BuildSamplerPath(settings);
            string? decodeGraph = (model as DotLLM.Cuda.CudaTransformerModel)?.DecodeGraphState
                .ToString().ToLowerInvariant();

            // Detect tool calls in generated output
            string outputText = generatedText.ToString();
            ToolCall[]? detectedToolCalls = null;
            if (toolCallParser is not null && outputText.Length > 0)
            {
                // Strip stop sequence suffixes before parsing
                foreach (var seq in inferenceOptions.StopSequences)
                {
                    if (outputText.EndsWith(seq, StringComparison.Ordinal))
                    {
                        outputText = outputText[..^seq.Length];
                        break;
                    }
                }
                detectedToolCalls = toolCallParser.TryParse(outputText, tools);
                if (detectedToolCalls is { Length: > 0 })
                    finishReason = FinishReason.ToolCalls;
            }

            // For constrained tool-choice paths, display the resolved tool call in non-JSON mode.
            if (!settings.Json && detectedToolCalls is { Length: > 0 }
                && (toolChoice is ToolChoice.Required or ToolChoice.Function))
            {
                foreach (var tc in detectedToolCalls)
                    AnsiConsole.MarkupLine($"[dim]tool call:[/] [green]{Markup.Escape(tc.FunctionName)}[/]({Markup.Escape(tc.Arguments)})");
            }

            if (settings.Json)
            {
                var result = new RunJsonResult
                {
                    Text = outputText,
                    Prompt = prompt,
                    Model = Path.GetFileName(resolvedPath),
                    Architecture = config.Architecture.ToString(),
                    FinishReason = finishReason.ToString().ToLowerInvariant(),
                    ToolCalls = detectedToolCalls?.Select(tc => new RunToolCallDto
                    {
                        Id = tc.Id,
                        FunctionName = tc.FunctionName,
                        Arguments = tc.Arguments,
                    }).ToArray(),
                    Usage = new RunUsageDto
                    {
                        PromptTokens = promptLen,
                        GeneratedTokens = generated,
                    },
                    Timings = new RunTimingsDto
                    {
                        LoadMs = Math.Round(loadMs, 1),
                        PrefillMs = Math.Round(promptEvalMs, 1),
                        DecodeMs = Math.Round(evalMs, 1),
                        SamplingMs = Math.Round(samplerMs, 1),
                        TotalMs = Math.Round(totalMs, 1),
                        PrefillTokS = Math.Round(prefillTokPerSec, 2),
                        DecodeTokS = Math.Round(decodeTokPerSec, 2),
                        GeneratedTokens = generated,
                        SpeculativeDraftTokens = timings.SpeculativeDraftTokens,
                        SpeculativeAcceptedTokens = timings.SpeculativeAcceptedTokens,
                        SpeculativeAcceptanceRate = timings.SpeculativeAcceptanceRate,
                        SpeculativeSources = generator.LastDraftPlanner is { } sp
                            ? new RunDraftSourcesDto
                            {
                                ForcedRounds = sp.ForcedRounds, ForcedDrafted = sp.ForcedDrafted, ForcedAccepted = sp.ForcedAccepted,
                                SuffixRounds = sp.SuffixRounds, SuffixDrafted = sp.SuffixDrafted, SuffixAccepted = sp.SuffixAccepted,
                            }
                            : null,
                    },
                    Memory = new RunMemoryDto
                    {
                        WeightsBytes = modelWeightsBytes,
                        RepackedBytes = repackedBytes,
                        ComputeBytes = computeBytes,
                        KvCacheBytes = kvCacheBytes,
                        TotalBytes = totalMemory,
                    },
                    Backend = new RunBackendDto
                    {
                        SamplerPath = samplerPath,
                        DecodeGraph = decodeGraph,
                        RequestedDevice = settings.Device,
                        ResolvedDevice = deviceOutcome.Resolved,
                        DeviceWarning = deviceOutcome.Warning,
                    },
                };
                Console.WriteLine(JsonSerializer.Serialize(result, CliJsonContext.Default.RunJsonResult));
            }
            else
            {
                Console.WriteLine();
                AnsiConsole.WriteLine();

                // Header grid: title left, hero metric right
                var headerGrid = new Grid();
                headerGrid.AddColumn(new GridColumn().NoWrap());
                headerGrid.AddColumn(new GridColumn().NoWrap().RightAligned());
                headerGrid.AddRow(
                    new Markup("[bold]Generation Complete[/]"),
                    new Markup($"[bold green]{decodeTokPerSec:F2} tok/s[/]"));

                // Build body lines
                var bodyLines = new List<IRenderable>();
                bodyLines.Add(new Markup("  [bold]Performance[/]"));
                bodyLines.Add(new Markup(PerfLine("Prefill", promptEvalMs, promptLen, prefillTokPerSec)));
                bodyLines.Add(new Markup(PerfLine("Decode", evalMs, evalSteps, decodeTokPerSec)));
                bodyLines.Add(new Markup(PerfLine("Sampling", samplerMs, generated, null)));
                bodyLines.Add(new Markup("  [dim]──────────────────────────────────────────────────────[/]"));
                bodyLines.Add(new Markup(PerfLine("Total", totalMs, totalTokens, totalTokPerSec)));
                bodyLines.Add(new Markup(PerfLine("Load", loadMs, null, null)));
                bodyLines.Add(new Text(""));
                bodyLines.Add(new Markup("  [bold]Memory[/]"));
                bodyLines.Add(new Markup(MemLine("Weights", modelWeightsBytes,
                    repackedBytes > 0 ? "(memory-mapped, +repacked below)" : "(memory-mapped)")));
                if (repackedBytes > 0)
                    bodyLines.Add(new Markup(MemLine("Repacked (R4)", repackedBytes, "(committed)")));
                // A GPU model reports its device-side weight image here too (ComputeMemoryBytes = scratch + uploaded weights), so on UMA
                // (zero-copy import) or a resident copy it overlaps the "Weights" line; say so rather than leave a silent double count (#2410).
                bodyLines.Add(new Markup(MemLine("Compute", computeBytes,
                    computeBytes >= modelWeightsBytes && modelWeightsBytes > 0 ? "(incl. device weight image)" : null)));
                string kvLabel = hybridKv is not null
                    ? $"({cacheSize} slots, {hybridKv.Value.Text})"
                    : kvConfig.IsTurboQuantAny
                        ? $"({cacheSize} slots, tq{kvConfig.TurboQuantBits})"
                    : kvConfig.IsQuantized
                        ? $"({cacheSize} slots, K:{kvConfig.KeyDType} V:{kvConfig.ValueDType})"
                        : $"({cacheSize} slots)";
                bodyLines.Add(new Markup(MemLine("KV Cache", kvCacheBytes, kvLabel)));
                bodyLines.Add(new Markup("  [dim]──────────────────────────────────────────────────────[/]"));
                bodyLines.Add(new Markup(MemLine("Total", totalMemory, null)));
                bodyLines.Add(new Text(""));

                var finishReasonStr = finishReason.ToString().ToLowerInvariant();
                bodyLines.Add(new Markup($"  [dim]{Markup.Escape(finishReasonStr)} | {promptLen} prompt, {generated} generated[/]"));
                if (generated == 0 && finishReason == FinishReason.Stop)
                    bodyLines.Add(new Markup("  [yellow]hint:[/] [dim]the model emitted its end-of-turn token immediately. `run` is raw completion with no chat template; " +
                        "instruction-tuned models (Gemma, Llama-Instruct, Qwen-Instruct...) do this on a bare question (llama.cpp does too). " +
                        "Use `dotllm chat`, `dotllm serve`, or `--tools` (which applies the chat template).[/]"));

                if (generator.LastDraftPlanner is { } srcPlanner)   // #2290: which draft source proposed what (the rest of the speculative totals is the MTP head)
                    bodyLines.Add(new Markup($"  [dim]{Markup.Escape(srcPlanner.Describe())}[/]"));

                var backendBits = $"sampler: {samplerPath}";
                if (decodeGraph is not null)
                    backendBits += $" | cuda graph: {decodeGraph}";
                bodyLines.Add(new Markup($"  [dim]{Markup.Escape(backendBits)}[/]"));

                // Assemble panel
                var panelContent = new Rows(
                    new Text(""),
                    headerGrid,
                    new Text(""),
                    new Rows(bodyLines),
                    new Text(""));

                var panel = new Panel(panelContent)
                    .Border(BoxBorder.Rounded)
                    .Padding(2, 0);

                AnsiConsole.Write(panel);
            }
            if (settings.Verbose)
                MoeOffloadCli.PrintSummary(moeStart, settings.Json);
        }
        finally
        {
            ternaryHandle?.Dispose();
            // Dispose in reverse dependency order: composite first, then each inner adapter.
            compositeAdapter?.Dispose();
            foreach (var inner in innerAdapters)
                inner.Dispose();
            pagedFactory?.Dispose();
            cudaPagedFactory?.Dispose();
            model.Dispose();
            gguf?.Dispose();
            safetensorsSource?.Dispose();
        }

        return 0;
    }

    /// <summary>File length following a symlink (HF snapshot entries are links to blobs; the link's own length is a few bytes) (#1991).</summary>
    private static long ResolvedFileLength(string path)
    {
        var fi = new FileInfo(path);
        return (fi.ResolveLinkTarget(returnFinalTarget: true) as FileInfo)?.Length ?? fi.Length;
    }

    private static string PerfLine(string label, double ms, int? tokens, double? tokPerSec)
    {
        var labelPart = $"[dim]{label,-14}[/]";
        var msPart = $"{ms,10:N1} ms";
        var tokensPart = tokens.HasValue ? $"{tokens.Value,6:N0} tokens" : "              ";
        var toksPart = tokPerSec.HasValue ? $"{tokPerSec.Value,10:F2} tok/s" : "";
        return $"  {labelPart} {msPart}   {tokensPart}   {toksPart}";
    }

    private static string MemLine(string label, long bytes, string? annotation)
    {
        var labelPart = $"[dim]{label,-14}[/]";
        var sizePart = $"{FormatHelpers.FormatMiB(bytes),12}";
        var annPart = annotation != null ? $"   [dim]{Markup.Escape(annotation)}[/]" : "";
        return $"  {labelPart} {sizePart}{annPart}";
    }

    private static Core.Configuration.ResponseFormat BuildJsonSchemaFormat(string? schema)
    {
        if (string.IsNullOrEmpty(schema))
            throw new InvalidOperationException("--schema is required when --response-format is json_schema");

        string schemaJson = schema.StartsWith('@')
            ? File.ReadAllText(schema[1..])
            : schema;

        return new Core.Configuration.ResponseFormat.JsonSchema { Schema = schemaJson };
    }

    private static Core.Configuration.ResponseFormat BuildRegexFormat(string? pattern)
    {
        if (string.IsNullOrEmpty(pattern))
            throw new InvalidOperationException("--pattern is required when --response-format is regex");

        return new Core.Configuration.ResponseFormat.Regex { Pattern = pattern };
    }

    private static Core.Configuration.ResponseFormat BuildGrammarFormat(string? grammar)
    {
        if (string.IsNullOrEmpty(grammar))
            throw new InvalidOperationException("--grammar is required when --response-format is grammar");

        string grammarText = grammar.StartsWith('@')
            ? File.ReadAllText(grammar[1..])
            : grammar;

        return new Core.Configuration.ResponseFormat.Grammar { GbnfGrammar = grammarText };
    }

    private static string InferQuantLabel(string resolvedPath, string? quantFlag)
    {
        if (!string.IsNullOrEmpty(quantFlag))
            return quantFlag;

        var match = Regex.Match(Path.GetFileName(resolvedPath), @"\.(Q[\w]+)\.gguf$", RegexOptions.IgnoreCase);
        return match.Success ? match.Groups[1].Value : "unknown";
    }

    /// <summary>
    /// Resolves the GGUF to load. With <c>--variant</c> (#2105, #2111) it is the verified variant file, or for a "base + adapter" variant the verified
    /// stock base, and <paramref name="variantAdapterSpec"/> receives the <c>path=scale</c> spec of its LoRA adapter (null otherwise).
    /// </summary>
    private static string? ResolveModelFile(Settings settings, out string? variantAdapterSpec)
    {
        variantAdapterSpec = null;
        if (string.IsNullOrWhiteSpace(settings.Variant))
            return GgufFileResolver.Resolve(settings.Model, settings.Quant, allowPull: true);
        var r = GgufFileResolver.ResolveVariantFull(settings.Model, settings.Quant, settings.Variant, allowPull: true);
        if (r is null) return null;
        if (r.AdapterPath is not null)
            variantAdapterSpec = r.AdapterPath + "=" + r.AdapterScale.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        return r.ModelPath;
    }

    /// <summary>
    /// Detects whether <paramref name="modelArg"/> points at a HuggingFace
    /// safetensors checkpoint directory: an existing directory containing a
    /// <c>config.json</c> alongside either a <c>*.safetensors</c> file or a
    /// <c>model.safetensors.index.json</c> shard index. Returns the resolved
    /// directory path, or <see langword="null"/> when it is not such a
    /// directory (leaving the GGUF resolution path unchanged).
    /// </summary>
    internal static string? TryResolveHfDirectory(string modelArg)
    {
        if (string.IsNullOrEmpty(modelArg) || !Directory.Exists(modelArg))
            return null;

        if (!File.Exists(Path.Combine(modelArg, "config.json")))
            return null;

        bool hasWeights =
            File.Exists(Path.Combine(modelArg, "model.safetensors.index.json"))
            || Directory.EnumerateFiles(modelArg, "*.safetensors", SearchOption.TopDirectoryOnly).Any();

        return hasWeights ? Path.GetFullPath(modelArg) : null;
    }

    /// <summary>
    /// Builds a <see cref="RoPEOverrideOptions"/> from CLI flags. Returns null (no-op) when none
    /// of the RoPE override flags were set.
    /// </summary>
    private static RoPEOverrideOptions? BuildRoPEOverride(Settings settings)
    {
        RoPEScalingType? scalingType = settings.RopeScaling is null ? null : ParseRopeScalingType(settings.RopeScaling);

        var overrides = new RoPEOverrideOptions
        {
            ScalingType = scalingType,
            FreqBase = settings.RopeFreqBase,
            ScalingFactor = settings.RopeScale,
            OrigMaxSeqLen = settings.YarnOrigCtx,
            AttnFactor = settings.YarnAttnFactor,
            BetaFast = settings.YarnBetaFast,
            BetaSlow = settings.YarnBetaSlow,
        };
        return overrides.HasAnyOverride ? overrides : null;
    }

    private static RoPEScalingType ParseRopeScalingType(string value) => value.ToLowerInvariant() switch
    {
        "none" => RoPEScalingType.None,
        "linear" => RoPEScalingType.Linear,
        "yarn" => RoPEScalingType.YaRN,
        "ntk" => RoPEScalingType.NTK,
        "dynamic" or "dynamic_ntk" or "dynamic-ntk" => RoPEScalingType.DynamicNTK,
        "su" or "longrope" => RoPEScalingType.Su,
        _ => throw new InvalidOperationException(
            $"Unknown --rope-scaling value '{value}'. Expected: none, linear, yarn, ntk, dynamic."),
    };

    /// <summary>
    /// Parses <c>--logit-bias</c> entries of the form <c>token_id=bias</c> (e.g. <c>15043=-100</c>)
    /// into a token-id-keyed dictionary. Returns null when no entries are given.
    /// </summary>
    private static IReadOnlyDictionary<int, float>? ParseLogitBias(string[] entries)
    {
        if (entries.Length == 0)
            return null;

        var result = new Dictionary<int, float>(entries.Length);
        foreach (var entry in entries)
        {
            int eq = entry.IndexOf('=');
            if (eq <= 0 || eq == entry.Length - 1)
                throw new InvalidOperationException(
                    $"Invalid --logit-bias entry '{entry}'. Expected 'token_id=bias' (e.g. '15043=-100').");

            if (!int.TryParse(entry.AsSpan(0, eq), out int tokenId))
                throw new InvalidOperationException($"Invalid token id in --logit-bias entry '{entry}'.");
            if (!float.TryParse(entry.AsSpan(eq + 1), System.Globalization.CultureInfo.InvariantCulture, out float bias))
                throw new InvalidOperationException($"Invalid bias value in --logit-bias entry '{entry}'.");

            result[tokenId] = bias;
        }
        return result;
    }

    /// <summary>
    /// Human-readable label for the sampler path that will run, mirroring the auto-build logic in
    /// <c>SamplerPipeline</c> (greedy when temp ≤ 0; bounded "fast top-k" when top-k is set and
    /// top-p/min-p are disabled; otherwise the full step pipeline).
    /// </summary>
    private static string BuildSamplerPath(Settings settings)
    {
        if (settings.Temperature <= 0f)
            return "greedy (argmax)";
        if (settings.TopK > 0 && settings.TopP >= 1.0f && settings.MinP <= 0f)
            return "fast top-k";
        return "full pipeline";
    }

    private static string BuildSamplingLabel(Settings settings)
    {
        if (settings.Temperature <= 0)
            return "greedy";

        var parts = new List<string> { $"temp={settings.Temperature:F1}" };
        if (settings.TopK > 0) parts.Add($"top-k={settings.TopK}");
        if (settings.TopP < 1.0f) parts.Add($"top-p={settings.TopP:F2}");
        if (settings.MinP > 0f) parts.Add($"min-p={settings.MinP:F2}");
        if (settings.RepeatPenalty != 1.0f) parts.Add($"rep={settings.RepeatPenalty:F2}");
        if (settings.Seed.HasValue) parts.Add($"seed={settings.Seed.Value}");
        return string.Join(", ", parts);
    }

    private static long ComputeQuantizedKvBytes(ModelConfig config, int cacheSize, KvCacheConfig kvConfig)
    {
        int kvStride = config.NumKvHeads * config.HeadDim;
        int window = Math.Min(kvConfig.MixedPrecisionWindowSize, cacheSize);
        int quantSlots = Math.Max(0, cacheSize - window);
        int fpBytesPerRow = kvStride * sizeof(float); // FP32 on CPU, FP16 on GPU (close enough for estimate)

        int kQuantRowBytes = kvConfig.KeyDType switch
        {
            KvCacheDType.Q8_0 => kvStride / 32 * 34,
            KvCacheDType.Q4_0 => kvStride / 32 * 18,
            _ => fpBytesPerRow
        };
        int vQuantRowBytes = kvConfig.ValueDType switch
        {
            KvCacheDType.Q8_0 => kvStride / 32 * 34,
            KvCacheDType.Q4_0 => kvStride / 32 * 18,
            _ => fpBytesPerRow
        };

        // Quantized region + full-precision window
        long quantBytes = (long)DotLLM.Core.Attention.KvGeometry.SlotCount(config) * quantSlots * (kQuantRowBytes + vQuantRowBytes);
        long windowBytes = (long)DotLLM.Core.Attention.KvGeometry.SlotCount(config) * window * fpBytesPerRow * 2; // K + V
        return quantBytes + windowBytes;
    }

}
