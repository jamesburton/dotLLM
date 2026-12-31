using System.ComponentModel;
using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using DotLLM.Cli.Helpers;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Engine;
using DotLLM.Engine.Constraints;
using DotLLM.Engine.PromptCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.ChatTemplates;
using DotLLM.Tokenizers.Reasoning;
using DotLLM.Tokenizers.ToolCallParsers;
using Spectre.Console;
using Spectre.Console.Cli;

namespace DotLLM.Cli.Commands;

/// <summary>
/// Interactive multi-turn chat REPL: load model → apply chat template → stream tokens.
/// Maintains conversation history across turns with Jinja2 template formatting.
/// </summary>
internal sealed class ChatCommand : AsyncCommand<ChatCommand.Settings>
{
    public sealed class Settings : CommandSettings
    {
        /// <summary>Path to a GGUF file or HuggingFace repo ID.</summary>
        [CommandArgument(0, "<model>")]
        [Description("Path to a GGUF file or HuggingFace repo ID (e.g., QuantFactory/SmolLM-135M-GGUF).")]
        public string Model { get; set; } = string.Empty;

        /// <summary>System prompt for the conversation.</summary>
        [CommandOption("--system|-s")]
        [Description("System prompt for the conversation.")]
        public string? SystemPrompt { get; set; }

        /// <summary>Path to a file containing the system prompt.</summary>
        [CommandOption("--system-file")]
        [Description("Read the system prompt from a file instead of --system. " +
                     "A single trailing newline is stripped. Mutually exclusive with --system.")]
        public string? SystemPromptFile { get; set; }

        /// <summary>Ternary residual adapter package(s) (#1711).</summary>
        [CommandOption("--ternary-adapter")]
        [Description("Path to a ternary residual adapter (.nsadapter or adapter GGUF); repeatable to compose. CPU and Vulkan models with a residual hook only; others are refused. Omit for base.")]
        public string[] TernaryAdapterPaths { get; set; } = Array.Empty<string>();

        /// <summary>Maximum tokens per response.</summary>
        [CommandOption("--max-tokens|-n")]
        [Description("Maximum number of tokens to generate per response. Default: 512.")]
        [DefaultValue(512)]
        public int MaxTokens { get; set; } = 512;

        /// <summary>Sampling temperature.</summary>
        [CommandOption("--temp|-t")]
        [Description("Sampling temperature. 0 = greedy (default).")]
        [DefaultValue(0f)]
        public float Temperature { get; set; }

        /// <summary>Top-K sampling.</summary>
        [CommandOption("--top-k")]
        [Description("Top-K sampling. 0 = disabled.")]
        [DefaultValue(0)]
        public int TopK { get; set; }

        /// <summary>Top-P sampling.</summary>
        [CommandOption("--top-p")]
        [Description("Top-P (nucleus) sampling threshold. Default: 1.")]
        [DefaultValue(1.0f)]
        public float TopP { get; set; } = 1.0f;

        /// <summary>Min-P sampling.</summary>
        [CommandOption("--min-p")]
        [Description("Min-P sampling threshold. 0 = disabled.")]
        [DefaultValue(0f)]
        public float MinP { get; set; }

        /// <summary>Repetition penalty.</summary>
        [CommandOption("--repeat-penalty")]
        [Description("Repetition penalty factor. 1.0 = disabled.")]
        [DefaultValue(1.0f)]
        public float RepeatPenalty { get; set; } = 1.0f;

        /// <summary>Repetition penalty lookback window.</summary>
        [CommandOption("--repeat-last-n")]
        [Description("Number of recent tokens for repetition penalty lookback. 0 = full history.")]
        [DefaultValue(0)]
        public int RepeatLastN { get; set; }

        /// <summary>Random seed for reproducibility.</summary>
        [CommandOption("--seed")]
        [Description("Random seed for reproducible sampling. Omit for non-deterministic.")]
        public int? Seed { get; set; }

        /// <summary>CPU thread count.</summary>
        [CommandOption("--threads")]
        [Description("Number of CPU threads for inference. 0 = auto/all cores (default).")]
        [DefaultValue(0)]
        public int Threads { get; set; }

        /// <summary>Decode thread count.</summary>
        [CommandOption("--decode-threads")]
        [Description("Number of threads for decode. 0 = auto (caps at memory channel count).")]
        [DefaultValue(0)]
        public int DecodeThreads { get; set; }

        /// <summary>NUMA pinning.</summary>
        [CommandOption("--numa-pin")]
        [Description("Pin workers to NUMA-local cores on multi-socket systems.")]
        [DefaultValue(false)]
        public bool NumaPin { get; set; }

        /// <summary>P-core pinning.</summary>
        [CommandOption("--pcore-only")]
        [Description("Pin workers to P-cores only (Intel hybrid architectures).")]
        [DefaultValue(false)]
        public bool PCoreOnly { get; set; }

        /// <summary>Compute device.</summary>
        [CommandOption("--device|-d")]
        [Description(DeviceCli.OptionHelp)]
        [DefaultValue(DeviceCli.DefaultDevice)]
        public string Device { get; set; } = DeviceCli.DefaultDevice;

        /// <summary>Number of GPU layers for hybrid offloading.</summary>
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

        /// <summary>Quantization filter.</summary>
        [CommandOption("--quant|-q")]
        [Description("Quantization filter when multiple GGUF files exist (e.g., Q4_K_M, Q8_0).")]
        public string? Quant { get; set; }

        /// <summary>Constrain model output format.</summary>
        [CommandOption("--response-format")]
        [Description("Constrain model output format: 'text' (default), 'json_object', 'json_schema', 'regex', or 'grammar'.")]
        [DefaultValue("text")]
        public string ResponseFormat { get; set; } = "text";

        /// <summary>JSON Schema for json_schema response format.</summary>
        [CommandOption("--schema")]
        [Description("JSON Schema string or file path (prefixed with @) for json_schema response format.")]
        public string? Schema { get; set; }

        /// <summary>Regex pattern for regex response format.</summary>
        [CommandOption("--pattern")]
        [Description("Regex pattern for regex response format. Entire output must match.")]
        public string? Pattern { get; set; }

        /// <summary>GBNF grammar for grammar response format.</summary>
        [CommandOption("--grammar")]
        [Description("GBNF grammar string or file path (prefixed with @) for grammar response format.")]
        public string? Grammar { get; set; }

        /// <summary>Tool definitions.</summary>
        [CommandOption("--tools")]
        [Description("Tool definitions: JSON array string or file path (prefixed with @). " +
                     "Each tool: {\"name\": \"...\", \"description\": \"...\", \"parameters\": {...}}.")]
        public string? Tools { get; set; }

        /// <summary>Tool choice strategy.</summary>
        [CommandOption("--tool-choice")]
        [Description("Tool choice: 'auto' (default), 'none', 'required', or a function name.")]
        [DefaultValue("auto")]
        public string ToolChoiceStr { get; set; } = "auto";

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

        /// <summary>Use paged KV-cache (block-based allocation).</summary>
        [CommandOption("--paged")]
        [Description(DotLLM.Cli.Helpers.KvStorageCli.PagedHelp)]
        [DefaultValue(false)]
        public bool Paged { get; set; }

        /// <summary>Disable prompt caching (enabled by default).</summary>
        [CommandOption("--no-prompt-cache")]
        [Description("Disable prompt caching (KV state reuse across turns). On by default; cleared by /clear.")]
        [DefaultValue(false)]
        public bool NoPromptCache { get; set; }

        /// <summary>Maximum number of cached sessions for prompt caching.</summary>
        [CommandOption("--prompt-cache-size")]
        [Description("Maximum number of cached sessions kept for prompt caching. Default 1 (one conversation).")]
        [DefaultValue(1)]
        public int PromptCacheSize { get; set; } = 1;

        /// <summary>Prefix-cache retention policy (issue #1654).</summary>
        [CommandOption("--prompt-cache-policy")]
        [Description("Prefix-cache retention policy: agent (default; a conversation survives about its own length of other prompt tokens; side requests run without truncating it; recurrent models checkpoint at the last user message and after the reply) or lru (least recently used; any hit may truncate an entry). Env DOTLLM_PREFIX_POLICY.")]
        public string? PromptCachePolicy { get; set; }

        /// <summary>Draft model for speculative decoding.</summary>
        [CommandOption("--speculative-model|--draft-model")]
        [Description("Path or HuggingFace repo ID for a draft model. Enables speculative decoding for faster generation. Must share vocabulary with the main model.")]
        public string? SpeculativeModel { get; set; }

        /// <summary>Number of draft candidates per speculative step.</summary>
        [CommandOption("--speculative-k|--draft-tokens")]
        [Description("Number of draft tokens per speculative step (K). Default 3.")]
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

        /// <summary>Opt-out of MTP self-speculative decoding when the model carries (or is given) an MTP head.</summary>
        [CommandOption("--no-mtp")]
        [Description("Disable Multi-Token Prediction (MTP) self-speculative decoding (on by default when the model carries an MTP head; an adaptive gate falls back to plain decode when it loses).")]
        [DefaultValue(false)]
        public bool NoMtp { get; set; }

        /// <summary>Explicit MTP head GGUF for architectures that ship it as a separate file (qwen4exp).</summary>
        [CommandOption("--mtp-head")]
        [Description("Path of a separate MTP head GGUF (qwen4exp ships it as mtp-*.gguf beside the quantisation folders). Default: auto-detected next to the model; a head that does not fit the device is declined with a warning.")]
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

        /// <summary>Apply the saved tuning result (#1902).</summary>
        [CommandOption("--auto")]
        [Description(DotLLM.Cli.Helpers.AutoCli.Help)]
        public bool Auto { get; set; }

        /// <summary>Profile looked up by <c>--auto</c>.</summary>
        [CommandOption("--auto-profile <NAME>")]
        [Description(DotLLM.Cli.Helpers.AutoCli.ProfileHelp)]
        public string? AutoProfile { get; set; }

        /// <summary>Maximum recurrent prefix snapshots.</summary>
        [CommandOption("--prefix-snapshots")]
        [Description("Maximum recurrent prefix snapshots (default 1).")]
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

        /// <inheritdoc/>
        public override ValidationResult Validate()
        {
            try { DotLLM.Server.ServerOptions.BuildPrefixSnapshotOptions(PrefixSnapshots, PrefixSnapshotHostBudget, PrefixSnapshotDiskDirectory, PrefixSnapshotDiskBudget, PromptCacheStep, PromptCacheStepKeep); }
            catch (ArgumentException ex) { return ValidationResult.Error(ex.Message); }
            return base.Validate();
        }

        /// <summary>Verbose debug output.</summary>
        [CommandOption("--verbose|-v")]
        [Description("Show debug info: finish reason, raw text before stop-sequence stripping, tool call detection details.")]
        [DefaultValue(false)]
        public bool Verbose { get; set; }
    }

    /// <inheritdoc/>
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
        if (t.Paged is not null) s.Paged = t.Paged.Value;
        if (t.PrefillChunkSize is not null) s.PrefillChunkSize = t.PrefillChunkSize.Value;
        if (t.MtpEnabled is not null) s.NoMtp = !t.MtpEnabled.Value;
        if (t.SpeculativeK is not null) s.SpeculativeK = t.SpeculativeK.Value;
        if (t.Threads is not null) s.Threads = t.Threads.Value;
        if (t.DecodeThreads is not null) s.DecodeThreads = t.DecodeThreads.Value;
    }

    public override async Task<int> ExecuteAsync(CommandContext context, Settings settings)
    {
        // Reject an unrecognised --device up front: it used to fall through to the CPU silently (#468/#790).
        if (DeviceCli.Validate(settings.Device) is { } deviceError)
        {
            DeviceCli.PrintError(deviceError, json: false);
            return 1;
        }

        // --auto (#1902): resolve the model first so its saved tuning result can be looked up, then apply it BEFORE the flag checks below.
        // Without --auto this is skipped and the order is unchanged.
        string? hfDir = null;
        string? resolvedPath = null;
        if (settings.Auto)
        {
            hfDir = RunCommand.TryResolveHfDirectory(settings.Model);
            resolvedPath = hfDir ?? GgufFileResolver.Resolve(settings.Model, settings.Quant, allowPull: true);
            if (resolvedPath is null)
                return 1;
            var applied = DotLLM.Cli.Helpers.AutoCli.Resolve(DotLLM.Server.Tuning.AutoCommand.Chat, settings.Model, resolvedPath, settings.Device,
                settings.AutoProfile, settings.CtxSize ?? 0, DotLLM.Cli.Helpers.AutoCli.RunChatSupported, json: false, mtpHead: settings.MtpHead, dflash: settings.DFlash);
            if (applied is not null) ApplyAuto(settings, applied.Applied);
        }
        if (MoeOffloadCli.Validate(settings.MoeValues) is { } moeError)
        {
            DeviceCli.PrintError(moeError, json: false);
            return 1;
        }
        // #1888, #1892: a TurboQuant request runs in place or is refused here (before anything loads) or after the load; never another cache.
        if (DotLLM.Cli.Helpers.KvStorageCli.TurboQuantRefusal(DotLLM.Server.KvCommand.Chat, settings.CacheTypeK, settings.CacheTypeV,
                settings.CacheWindow, settings.Paged, settings.Device, hasDraftModel: !string.IsNullOrEmpty(settings.SpeculativeModel)) is { } tqRefusal)
        {
            DeviceCli.PrintError(tqRefusal, json: false);
            return 1;
        }

        // Resolve before loading the model so a bad path fails fast.
        if (!TextArgument.TryResolve(settings.SystemPrompt, settings.SystemPromptFile,
                "--system|-s", "--system-file", required: false,
                out string? systemPrompt, out string? systemError))
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(systemError!)}[/]");
            return 1;
        }

        // HuggingFace safetensors directory (config.json + *.safetensors /
        // index.json)? Auto-detected; loads via the safetensors path. The GGUF
        // path is unchanged.
        if (resolvedPath is null)
        {
            hfDir = RunCommand.TryResolveHfDirectory(settings.Model);
            if (hfDir is not null)
            {
                resolvedPath = hfDir;
            }
            else
            {
                var ggufPath = GgufFileResolver.Resolve(settings.Model, settings.Quant, allowPull: true);
                if (ggufPath is null)
                    return 1;
                resolvedPath = ggufPath;
            }
        }

        // Neutrino-2 (#2511): a directory of two .weights containers + companions; no GGUF. CPU and Vulkan, read in place.
        DotLLM.Models.Neutrino2.Neutrino2Distribution? neutrino2 = null;
        if (hfDir is null && DotLLM.Models.Neutrino2.Neutrino2Resolver.TryResolve(resolvedPath, out neutrino2, out string? neutrino2Error))
        {
            if (neutrino2 is null) { DeviceCli.PrintError(neutrino2Error!, json: false); return 1; }
            if (settings.MtpHead is not null || settings.DFlash is not null || settings.DSpark is not null)
            {
                DeviceCli.PrintError("--mtp-head, --dflash and --dspark take a GGUF model; Neutrino-2 loads from its .weights containers (use --lora for adapters).", json: false);
                return 1;
            }
        }

        GgufFile? gguf = null;
        IDisposable? safetensorsSource = null;
        ModelConfig? config = null;
        ITokenizer? tokenizer = null;
        IModel? model = null;
        Func<int, DotLLM.Core.Attention.IKvCache>? vulkanKv = null;
        DeviceCli.Outcome deviceOutcome = null!;

        try
        {
        AnsiConsole.Status()
            .Spinner(Spinner.Known.Dots)
            .Start("Loading model...", ctx =>
            {
                if (neutrino2 is not null)
                {
                    ctx.Status("Reading Neutrino-2 config and tokenizer...");
                    (config, tokenizer) = neutrino2.LoadSkeleton();
                    ctx.Status($"Loading Neutrino-2 on {settings.Device}...");
                    DotLLM.Server.DeviceLoadResult n2Loaded;
                    (n2Loaded, deviceOutcome) = DeviceCli.LoadNeutrino2(neutrino2, config, settings.Device,
                        new ThreadingConfig(settings.Threads, settings.DecodeThreads, settings.NumaPin, settings.PCoreOnly));
                    model = n2Loaded.Model;
                    vulkanKv = n2Loaded.IsVulkan ? n2Loaded.KvCacheFactory : null;
                    return;
                }
                if (hfDir is not null)
                {
                    // Explicit GPU -> error before loading anything; auto -> CPU with a warning (#790).
                    deviceOutcome = DeviceCli.ResolveCpuOnly(settings.Device, "HuggingFace safetensors checkpoints", Path.GetFileName(hfDir));
                    ctx.Status("Opening HuggingFace safetensors checkpoint...");
                    var threadingCfg = new ThreadingConfig(
                        settings.Threads, settings.DecodeThreads, settings.NumaPin, settings.PCoreOnly);
                    var (m, src, cfg) = ModelLoader.LoadFromSafetensors(hfDir, threadingCfg);
                    model = m;
                    safetensorsSource = src;
                    config = cfg;
                    ctx.Status("Loading tokenizer...");
                    tokenizer = ModelLoader.LoadTokenizerFromHfDirectory(hfDir)
                        ?? throw new InvalidOperationException(
                            $"No tokenizer.json (or legacy vocab.json/merges.txt) found in '{hfDir}'.");
                    return;
                }

                ctx.Status("Opening GGUF file...");
                gguf = GgufFile.Open(resolvedPath);

                ctx.Status("Extracting model config...");
                config = GgufModelConfigExtractor.Extract(gguf.Metadata);

                ctx.Status("Loading tokenizer...");
                tokenizer = GgufBpeTokenizerFactory.Load(gguf.Metadata);

                ctx.Status($"Loading {config.Architecture} model on {settings.Device} ({config.NumLayers} layers)...");
                // THE shared dispatch (#790) behind serve/run/chat: resolves --device (auto = CUDA, then Vulkan, then CPU with a
                // warning), loads per architecture (Vulkan #259, CUDA full/partial #729/#291, CPU hybrids), and refuses to turn an
                // explicit GPU request into a CPU run.
                // #2299: qwen4exp on an explicit Vulkan device stores tq8 K/V unless a flag or DOTLLM_VK_QWEN4EXP_KV chose a format.
                if (DotLLM.Server.Qwen4ExpKv.DefaultFormat(config, DotLLM.Server.Qwen4ExpKv.BackendOfDevice(settings.Device), settings.CacheTypeK, settings.CacheTypeV,
                        settings.CacheWindow, !string.IsNullOrEmpty(settings.SpeculativeModel), DotLLM.Models.Edge0.Edge0Model.IsSkeleton(gguf)) is { } q4eDefaultKv)
                {
                    settings.CacheTypeK = q4eDefaultKv;
                    settings.CacheTypeV = q4eDefaultKv;
                    AnsiConsole.MarkupLine($"[dim]{Markup.Escape(DotLLM.Server.Qwen4ExpKv.DefaultNotice)}[/]");
                }
                // #2309: a qwen4exp K/V request that cannot run is refused before the weights load.
                if (DotLLM.Cli.Helpers.KvStorageCli.Qwen4ExpRefusal(config, settings.CacheTypeK, settings.CacheTypeV, settings.CacheWindow, settings.Device,
                        isEdge0: DotLLM.Models.Edge0.Edge0Model.IsSkeleton(gguf)) is { } q4eRefusal)
                    throw new DotLLM.Server.DeviceUnavailableException(q4eRefusal);
                DotLLM.Server.DeviceLoadResult loaded;
                // #2299: under `auto` the backend is known only after resolution; the loader plans tq8 when a candidate is Vulkan and the same skips hold.
                bool q4eAutoDefault = DotLLM.Server.Qwen4ExpKv.IsAutoDevice(settings.Device)
                    && DotLLM.Server.Qwen4ExpKv.DefaultFormat(config, DotLLM.Server.KvBackendKind.Vulkan, settings.CacheTypeK, settings.CacheTypeV,
                        settings.CacheWindow, !string.IsNullOrEmpty(settings.SpeculativeModel), DotLLM.Models.Edge0.Edge0Model.IsSkeleton(gguf)) is not null;
                (loaded, deviceOutcome) = DeviceCli.Load(gguf, config, settings.Device, settings.GpuLayers,
                    new ThreadingConfig(settings.Threads, settings.DecodeThreads, settings.NumaPin, settings.PCoreOnly),
                    resolvedPath, MoeOffloadCli.Build(settings.MoeValues), settings.PrefillChunkSize,
                    DotLLM.Server.DeviceModelLoader.PlanKv(config, settings.CacheTypeK, settings.CacheTypeV, settings.CacheWindow),   // TurboQuant, and #2309 a qwen4exp q8_0 / f16 flag
                    q4eAutoDefault);
                if (loaded.DefaultedKvFormat is { } q4eAutoKv)
                {
                    settings.CacheTypeK = q4eAutoKv;
                    settings.CacheTypeV = q4eAutoKv;
                    AnsiConsole.MarkupLine($"[dim]{Markup.Escape(DotLLM.Server.Qwen4ExpKv.DefaultNoticeFor(auto: true))}[/]");
                }
                model = loaded.Model;
                vulkanKv = loaded.IsVulkan ? loaded.KvCacheFactory : null;   // CUDA/hybrid models build their caches from the model type below
                if (settings.DFlash is not null)
                {
                    if (model is not DotLLM.Core.Models.IDFlashDraftAttachable dflashTarget)
                        throw new NotSupportedException($"--dflash: {model.GetType().Name} cannot drive a DFlash drafter (qwen35 targets on CPU, CUDA or Vulkan only for now).");
                    dflashTarget.AttachDFlashDrafter(settings.DFlash);
                }
                else if (!settings.NoMtp && (settings.DSpark is not null || model is DotLLM.Models.Architectures.DSpark.IInkling2DSparkHost or DotLLM.Models.Architectures.DSpark.IInkling2DrafterRefusal))
                {
                    // Inkling 2 DSpark drafter (#2039): explicit --dspark is fatal on failure, an auto-detected sibling is logged and ignored.
                    try { DotLLM.Models.Architectures.DSpark.Inkling2DSparkResolver.TryAttach(model, resolvedPath, settings.DSpark); }
                    catch (Exception ex) when (settings.DSpark is null)
                    {
                        Console.Error.WriteLine($"WARNING: DSpark drafter not attached ({ex.GetType().Name}: {ex.Message}); decoding without speculation.");
                    }
                }
                else if (!settings.NoMtp)
                {
                    // qwen4exp ships its MTP draft head as a separate GGUF (#820): attach the explicit or auto-detected sibling; plain decode if it cannot be attached.
                    try
                    {
                        string? attachedHead = DotLLM.Models.Architectures.Qwen4ExpMtpHeadResolver.TryAttach(model, resolvedPath, settings.MtpHead,
                            trunkBytes: model is DotLLM.Core.Models.IMtpHeadAttachable ? DotLLM.HuggingFace.ModelResolver.FileLength(resolvedPath) : -1);
                        if (attachedHead is not null && System.IO.Directory.Exists(attachedHead))
                            Console.Error.WriteLine($"MTP: attached Edge0 head ({attachedHead}); the adaptive gate drafts only while acceptance pays ({DotLLM.Models.Architectures.Qwen4ExpMtpHeadResolver.Edge0EnvVar}=0 opts out).");
                    }
                    catch (Exception ex) when (settings.MtpHead is null || ex is NotSupportedException)   // auto-detected: never fatal; explicit: only 'this model cannot take one' is
                    {
                        Console.Error.WriteLine($"WARNING: MTP head not attached ({ex.GetType().Name}: {ex.Message}); decoding without speculation.");
                    }
                }
            });
        }
        catch (DotLLM.Server.DeviceUnavailableException ex)
        {
            // An explicit device that cannot be honoured: a clean what/why/opt-in message and a failing exit code, never a CPU run.
            DeviceCli.PrintError(ex.Message, json: false);
            gguf?.Dispose();
            safetensorsSource?.Dispose();
            return 1;
        }

        // Resolved device line + (for auto on the CPU) the prominent warning, printed after the spinner so it stays visible.
        DeviceCli.Report(deviceOutcome, json: false);

        // Ternary residual adapter(s) (#1711): the shared attach path; a model without a hook is a hard error, never a silent base run.
        DotLLM.Server.TernaryAdapterAttach.Handle? ternaryHandle = null;
        if (settings.TernaryAdapterPaths.Length > 0)
        {
            try
            {
                ternaryHandle = DotLLM.Server.TernaryAdapterAttach.Attach(model!, config!, settings.TernaryAdapterPaths);
                AnsiConsole.MarkupLine($"[grey]Ternary adapters attached ({ternaryHandle.Where}): {ternaryHandle.CircuitCount} circuit(s).[/]");
            }
            catch (Exception ex) when (ex is InvalidDataException or InvalidOperationException or NotSupportedException or IOException or ArgumentException)
            {
                Console.Error.WriteLine(ex.Message.StartsWith("--ternary-adapter", StringComparison.Ordinal) ? ex.Message : $"--ternary-adapter: {ex.Message}");
                model?.Dispose(); gguf?.Dispose(); safetensorsSource?.Dispose();
                return 1;
            }
        }

        // Display VRAM warning after spinner completes (so it stays visible)
        string? vramWarning = (model as DotLLM.Cuda.CudaTransformerModel)?.VramWarning
                           ?? (model as DotLLM.Cuda.HybridTransformerModel)?.VramWarning;
        if (vramWarning is not null)
            AnsiConsole.MarkupLine($"[yellow]WARNING: {Markup.Escape(vramWarning)}[/]");

        // GGUF checkpoints carry an embedded Jinja chat template; the HF
        // safetensors path doesn't surface one here, so it falls back to the
        // plain completion-style transcript.
        var jinjaTemplate = neutrino2 is not null
            ? GgufChatTemplateFactory.TryCreate(config!, tokenizer!.DecodeToken(tokenizer.BosTokenId), tokenizer.DecodeToken(tokenizer.EosTokenId), tokenizer)
            : gguf is not null
            ? GgufChatTemplateFactory.TryCreate(gguf.Metadata, tokenizer!, config!.Architecture)
            : null;
        IChatTemplate chatTemplate = jinjaTemplate ?? GgufChatTemplateFactory.CreatePlainFallback(tokenizer!);
        if (jinjaTemplate is null)
        {
            AnsiConsole.MarkupLine(
                "[yellow]WARNING: model has no GGUF chat template; using a plain completion-style transcript. " +
                "This usually means the model is not instruction/chat tuned.[/]");
        }

        // Parse tool definitions. Tool calling relies on the GGUF-embedded chat
        // template, so it is unavailable on the HF safetensors path.
        ToolDefinition[]? tools = ParseToolDefinitions(settings.Tools);
        if (tools is { Length: > 0 } && gguf is null && neutrino2 is null)
        {
            AnsiConsole.MarkupLine("[yellow]WARNING: --tools is not supported for HuggingFace safetensors models; ignoring.[/]");
            tools = null;
        }
        IToolCallParser? toolCallParser = tools is { Length: > 0 } && neutrino2 is not null
            ? GgufChatTemplateFactory.CreateToolCallParser(config!)
            : tools is { Length: > 0 } && gguf is not null
            ? GgufChatTemplateFactory.CreateToolCallParser(gguf.Metadata, config!.Architecture)
            : null;
        ToolChoice toolChoice = ParseToolChoice(settings.ToolChoiceStr, tools);

        // Common end-of-turn markers used by chat templates.
        // The EOS stop condition handles eos_token_id, but the end-of-turn marker
        // may be a different token (e.g., <|im_end|> in ChatML, <|eot_id|> in Llama 3).
        var stopSequences = new List<string>();
        foreach (var marker in new[] { "<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end|>", "</s>", "</tool_call>" })
        {
            if (marker != tokenizer!.DecodeToken(tokenizer.EosTokenId)) // avoid duplicate with EOS stop condition
                stopSequences.Add(marker);
        }

        var responseFormat = settings.ResponseFormat.ToLowerInvariant() switch
        {
            "json_object" => (Core.Configuration.ResponseFormat)new Core.Configuration.ResponseFormat.JsonObject(),
            "json_schema" => BuildJsonSchemaFormat(settings.Schema),
            "regex" => BuildRegexFormat(settings.Pattern),
            "grammar" => BuildGrammarFormat(settings.Grammar),
            _ => null
        };

        // When tool_choice is required or specific function, constrain output to valid tool call JSON
        if (responseFormat is null && tools is { Length: > 0 })
        {
            string? argumentsKey = toolCallParser is LlamaToolCallParser ? "parameters" : "arguments";
            responseFormat = toolChoice switch
            {
                ToolChoice.Required => new Core.Configuration.ResponseFormat.JsonSchema
                {
                    Schema = ToolCallSchemaBuilder.BuildForRequired(tools, argumentsKey),
                    Name = "tool_call"
                },
                ToolChoice.Function fn => new Core.Configuration.ResponseFormat.JsonSchema
                {
                    Schema = ToolCallSchemaBuilder.BuildForFunction(
                        tools.First(t => t.Name == fn.Name), argumentsKey),
                    Name = "tool_call"
                },
                _ => null // auto/none — no constraint
            };

            // The constraint emits a BARE JSON object — it cannot produce the model's envelope
            // (<tool_call>, <|python_tag|>, [TOOL_CALLS]). Parse constrained output with the
            // markerless parser, or the tool call is silently lost (#325). argumentsKey above is
            // deliberately computed from the model parser first.
            if (responseFormat is not null && toolCallParser is not null)
                toolCallParser = ToolCallParserFactory.ForToolChoice(toolChoice, toolCallParser);
        }

        var inferenceOptions = new InferenceOptions
        {
            Temperature = settings.Temperature,
            TopK = settings.TopK,
            TopP = settings.TopP,
            MinP = settings.MinP,
            RepetitionPenalty = settings.RepeatPenalty,
            RepetitionPenaltyWindow = settings.RepeatLastN,
            MaxTokens = settings.MaxTokens,
            Seed = settings.Seed,
            StopSequences = stopSequences,
            ResponseFormat = responseFormat,
            Threading = new ThreadingConfig(settings.Threads, settings.DecodeThreads, settings.NumaPin, settings.PCoreOnly)
        };

        // Print header
        var threadingInfo = new ThreadingConfig(settings.Threads, settings.DecodeThreads, settings.NumaPin, settings.PCoreOnly);
        var quantLabel = InferQuantLabel(resolvedPath, settings.Quant);
        var samplingLabel = BuildSamplingLabel(settings);
        var deviceLabel = model is DotLLM.Cuda.CudaTransformerModel
            ? DotLLM.Cuda.CudaDevice.GetDevice(DeviceCli.CudaOrdinal(deviceOutcome.Resolved)).ToString()
            : vulkanKv is not null
                ? $"vulkan {DeviceCli.DeviceLabel(deviceOutcome.Resolved)}"
                : $"{threadingInfo.EffectiveThreadCount} threads";
        var toolsLabel = tools is { Length: > 0 } ? $" | {tools.Length} tool(s)" : "";
        var segments = $"{config!.Architecture} {config.NumLayers}L/{config.HiddenSize}H | {quantLabel} | {deviceLabel} | {samplingLabel}{toolsLabel}";
        AnsiConsole.Write(new Rule($"[grey]dotllm chat | {Markup.Escape(segments)}[/]").LeftJustified());
        AnsiConsole.MarkupLine("[dim]Type /exit to quit, /clear to reset history, /system <text> to set system prompt.[/]");
        AnsiConsole.WriteLine();

        // Initialize conversation
        var history = new List<ChatMessage>();
        if (!string.IsNullOrEmpty(systemPrompt))
            history.Add(new ChatMessage { Role = "system", Content = systemPrompt });

        // #2309: Qwen4-35B-A3B honours --cache-type-k/-v q8_0 per instance (CUDA, Vulkan) or through the engine's quantized cache (CPU); what it cannot store is refused here.
        if (model!.Config is { Architecture: Architecture.Qwen4Exp }
            && DotLLM.Cli.Helpers.KvStorageCli.TryBuild(settings.CacheTypeK, settings.CacheTypeV, null, null, settings.CacheWindow, out var q4eKvRequest, out _)
            && q4eKvRequest.IsSpecified)
        {
            try
            {
                DotLLM.Cli.Helpers.KvStorageCli.Apply(model, q4eKvRequest, n => AnsiConsole.MarkupLine($"[yellow]NOTICE: {Markup.Escape(n)}[/]"));
            }
            catch (NotSupportedException ex)
            {
                DeviceCli.PrintError(ex.Message, json: false);
                model.Dispose();
                return 1;
            }
        }

        var kvConfig = DotLLM.Server.TurboQuantKv.Parse(settings.CacheTypeK, settings.CacheTypeV, settings.CacheWindow, out string? tqMismatch);

        Func<ModelConfig, int, DotLLM.Core.Attention.IKvCache>? kvFactory = null;
        DotLLM.Engine.KvCache.PagedKvCacheFactory? pagedFactory = null;
        DotLLM.Cuda.CudaPagedKvCacheFactory? cudaPagedFactory = null;
        if (kvConfig.IsTurboQuantAny)
        {
            // #1892: first, so no branch below can take it (IsQuantized excludes TurboQuant): the same in-place cache serve builds.
            string? tqPostRefusal = DotLLM.Server.TurboQuantKv.PostLoadRefusal(kvConfig, tqMismatch, DotLLM.Server.KvCommand.Chat, settings.Paged,
                config!, model!, hasDraftModel: !string.IsNullOrEmpty(settings.SpeculativeModel),
                mtpWillAttach: string.IsNullOrEmpty(settings.SpeculativeModel) && !settings.NoMtp && model!.SupportsMtp);
            if (tqPostRefusal is not null)
            {
                DeviceCli.PrintError(tqPostRefusal, json: false);
                model!.Dispose();
                return 1;
            }
            AnsiConsole.MarkupLine($"[dim]KV cache: TurboQuant {kvConfig.TurboQuantBits}-bit" +
                (kvConfig.TurboQuantUseQjl ? " with QJL (dequant-scratch CPU path)" : ", read in place in code space") + "[/]");
            if (DotLLM.Server.TurboQuantKv.QualityWarning(kvConfig, config!) is { } tqWarn)
                Console.Error.WriteLine(tqWarn);
            kvFactory = DotLLM.Server.TurboQuantKv.CreateFactory(model!, kvConfig);
        }
        else if (vulkanKv is not null)
        {
            if (settings.Paged)
                AnsiConsole.MarkupLine("[yellow]WARNING: Paged KV-cache is not supported on Vulkan; using the model's own device KV-cache.[/]");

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
                AnsiConsole.MarkupLine("[yellow]WARNING: Paged KV-cache does not support quantization yet, using quantized GPU cache.[/]");
                kvFactory = (cfg, size) => cudaModel.CreateKvCache(size, kvConfig);
            }
            else if (settings.Paged)
            {
                // Issue #252: block-scattered device storage + gather-into-scratch attention
                // dispatch. Mirrors the CPU `--paged` branch below.
                // #1833: sized to free VRAM (a fixed 65536-token pool spills into shared memory on 12 GB cards).
                cudaPagedFactory = cudaModel.CreateFittedPagedKvCacheFactory(
                    Math.Min(config!.MaxSequenceLength, DotLLM.Cuda.CudaPagedKvCacheFactory.DefaultMaxTotalTokens), out string poolSummary);
                AnsiConsole.MarkupLine($"[grey]{Markup.Escape(poolSummary)}[/]");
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
                AnsiConsole.MarkupLine("[yellow]WARNING: Paged KV-cache not supported with hybrid GPU, using hybrid cache.[/]");
            kvFactory = (cfg, size) => hybridModel.CreateKvCache(size);
        }
        else if (model is DotLLM.Cuda.Architectures.HybridQwen3HybridDenseTransformerModel qwen3Split)
        {
            kvFactory = (cfg, size) => qwen3Split.CreateKvCache(size);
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
            qwen3MoeHybridGpu.ValidateKvRequest(kvConfig.KeyDType, kvConfig.ValueDType, settings.CacheWindow);   // #2309: Qwen4Exp stores f16 / q8_0
            // #2185: owns its K/V (F16 slots behind a length-only handle), as the server path does (#274).
            if (settings.Paged)
                Console.Error.WriteLine("WARNING: Paged KV-cache not supported for the CUDA Qwen3.5-MoE-hybrid model, using its own KV cache.");
            kvFactory = (cfg, size) => qwen3MoeHybridGpu.CreateKvCache(size);
        }
        else if (model is DotLLM.Cuda.Architectures.CudaNemotronHTransformerModel nemotronHGpu)
        {
            // #729: all-GPU fallback for a partial request on Nemotron-H (sparse attention-only KV).
            kvFactory = (cfg, size) => nemotronHGpu.CreateKvCache(size);
        }
        else if (settings.Paged && (!kvConfig.IsQuantized || DotLLM.Server.ServerStartup.IsPagedQ8Eligible(kvConfig, config!, model)))
        {
            // Blocks are F16 when a type is given, Q8_0 when none is (#1284) or q8_0 K+V is requested.
            var blockType = DotLLM.Server.ServerStartup.ResolvePagedBlockType(
                settings.CacheTypeK is not null || settings.CacheTypeV is not null, kvConfig, config!, model, out string? kvInfo);
            if (kvInfo is not null)
                AnsiConsole.MarkupLine($"[dim]INFO: {Markup.Escape(kvInfo)}[/]");
            pagedFactory = new DotLLM.Engine.KvCache.PagedKvCacheFactory(
                config!.NumLayers, config.NumKvHeads, config.HeadDim, elementType: blockType);
            kvFactory = (cfg, size) => pagedFactory.Create(size);
        }
        else if (settings.Paged && kvConfig.IsQuantized)
        {
            AnsiConsole.MarkupLine("[yellow]WARNING: Paged KV-cache supports q8_0 K+V only (uniform, non-hybrid models); using quantized simple cache.[/]");
            try { DotLLM.Engine.KvCache.QuantizedKvCache.ValidateHeadDim(kvConfig.KeyDType, kvConfig.ValueDType, config!.HeadDim); }
            catch (ArgumentException ex)
            {
                AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
                model?.Dispose();
                gguf?.Dispose();
                safetensorsSource?.Dispose();
                return 1;
            }
            kvFactory = (cfg, size) => new DotLLM.Engine.KvCache.QuantizedKvCache(
                DotLLM.Core.Attention.KvGeometry.FromConfig(cfg, model?.SupportsCompactSlidingKv == true), size,
                kvConfig.KeyDType, kvConfig.ValueDType, kvConfig.MixedPrecisionWindowSize);
        }
        else if (kvConfig.IsQuantized)
        {
            try { DotLLM.Engine.KvCache.QuantizedKvCache.ValidateHeadDim(kvConfig.KeyDType, kvConfig.ValueDType, config!.HeadDim); }
            catch (ArgumentException ex)
            {
                AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
                model?.Dispose();
                gguf?.Dispose();
                safetensorsSource?.Dispose();
                return 1;
            }
            kvFactory = (cfg, size) => new DotLLM.Engine.KvCache.QuantizedKvCache(
                DotLLM.Core.Attention.KvGeometry.FromConfig(cfg, model?.SupportsCompactSlidingKv == true), size,
                kvConfig.KeyDType, kvConfig.ValueDType, kvConfig.MixedPrecisionWindowSize);
        }

        // Prefix reuse is CPU-KV only: serve does no cross-request prefix reuse on Vulkan, and chat must not either (#790).
        var promptCachePolicy = DotLLM.Server.ServerOptions.ParsePromptCachePolicy(settings.PromptCachePolicy);
        PrefixCache? prefixCache = !settings.NoPromptCache && vulkanKv is null
            ? new PrefixCache(settings.PromptCacheSize, promptCachePolicy)
            : null;

        // Load speculative draft model if requested (mirrors `dotllm run` wiring).
        IModel? draftModel = null;
        Func<ModelConfig, int, DotLLM.Core.Attention.IKvCache>? draftKvFactory = null;
        GgufFile? draftGguf = null;
        if (!string.IsNullOrEmpty(settings.SpeculativeModel))
        {
            var draftPath = GgufFileResolver.Resolve(settings.SpeculativeModel, null);
            if (draftPath is null)
            {
                AnsiConsole.MarkupLine("[red]Speculative draft model not found.[/]");
                model?.Dispose();
                gguf?.Dispose();
                safetensorsSource?.Dispose();
                return 1;
            }

            draftGguf = GgufFile.Open(draftPath);
            var draftConfig = GgufModelConfigExtractor.Extract(draftGguf.Metadata);
            if (!DotLLM.Engine.SpeculativeConstants.AreVocabsCompatible(config!.VocabSize, draftConfig.VocabSize))
            {
                AnsiConsole.MarkupLine(
                    $"[red]Draft model vocab size ({draftConfig.VocabSize}) differs from target ({config.VocabSize}) " +
                    $"by more than {DotLLM.Engine.SpeculativeConstants.MaxVocabSizeDifference} tokens. " +
                    "Models must share the same base tokenizer.[/]");
                draftGguf.Dispose();
                model?.Dispose();
                gguf?.Dispose();
                safetensorsSource?.Dispose();
                return 1;
            }

            // #2064: the draft goes on the target's device; a target that cannot verify drafts loads none.
            var draft = DotLLM.Server.DraftModelLoader.Load(model!, deviceOutcome.Resolved, draftGguf, draftConfig, settings.SpeculativeK ?? DotLLM.Engine.TextGenerator.DefaultSpeculativeCandidates,
                new ThreadingConfig(settings.Threads, settings.DecodeThreads),
                message => AnsiConsole.MarkupLine($"[yellow]WARNING: {Markup.Escape(message)}[/]"));
            draftModel = draft?.Model;
            draftKvFactory = draft?.KvCacheFactory;
            if (draft is not null)
                AnsiConsole.MarkupLine($"[dim]Speculative decoding: K={settings.SpeculativeK ?? DotLLM.Engine.TextGenerator.DefaultSpeculativeCandidates}, draft={Path.GetFileName(draftPath)} on {draft.Device}[/]");
        }

        var generator = new TextGenerator(model!, tokenizer!, kvFactory, prefixCache,
            draftModel: draftModel, draftKvCacheFactory: draftKvFactory, speculativeCandidates: settings.SpeculativeK,
            mtpEnabled: !settings.NoMtp, mtpAdaptive: true, recurrentPrefixCache: !settings.NoPromptCache,
            // #1851: a GPU/CPU split prefills in chunks (1024 unless --prefill-chunk-size), the scratch it was planned for.
            prefillChunkSize: model is DotLLM.Cuda.HybridTransformerModel
                ? DotLLM.Cuda.CudaAutoSplit.SplitPrefillChunk(settings.PrefillChunkSize) : settings.PrefillChunkSize,
            recurrentPrefixCacheOptions: DotLLM.Server.ServerOptions.BuildPrefixSnapshotOptions(settings.PrefixSnapshots, settings.PrefixSnapshotHostBudget, settings.PrefixSnapshotDiskDirectory, settings.PrefixSnapshotDiskBudget, settings.PromptCacheStep, settings.PromptCacheStepKeep, promptCachePolicy),
            promptLookup: settings.PromptLookupOptions);
        if (settings.CloverDecode is not null)
            generator.CloverDecode = TextGenerator.ParseCloverDecodeOption(settings.CloverDecode);

        if (generator.RecurrentStepCheckpointBytes > 0)
            Console.WriteLine($"[dotllm] Prompt-cache steps: a {generator.RecurrentStepCheckpointBytes / 1048576.0:F1} MiB recurrent checkpoint every {settings.PromptCacheStep} prefill tokens, keeping {settings.PromptCacheStepKeep ?? 8}");
        if (settings.PrefixSnapshotDiskDirectory is not null)
            Console.WriteLine($"[dotllm] Prefix snapshot disk transport: {generator.RecurrentPrefixStatistics.DiskTransport ?? "unavailable (provider or directory)"} (restart persistence disabled)");

        try
        {
            await RunRepl(generator, chatTemplate, inferenceOptions, history, settings, tools, toolCallParser, toolChoice, settings.Verbose, prefixCache);
        }
        finally
        {
            generator.ClearRecurrentPrefixCache();
            pagedFactory?.Dispose();
            cudaPagedFactory?.Dispose();
            draftModel?.Dispose();
            draftGguf?.Dispose();
            ternaryHandle?.Dispose();
            model?.Dispose();
            gguf?.Dispose();
            safetensorsSource?.Dispose();
        }

        return 0;
    }

    private static async Task RunRepl(
        TextGenerator generator,
        IChatTemplate chatTemplate,
        InferenceOptions options,
        List<ChatMessage> history,
        Settings settings,
        ToolDefinition[]? tools,
        IToolCallParser? toolCallParser,
        ToolChoice toolChoice,
        bool verbose,
        PrefixCache? prefixCache)
    {
        while (true)
        {
            string input;
            try
            {
                input = AnsiConsole.Prompt(new TextPrompt<string>(">>>").AllowEmpty());
            }
            catch (InvalidOperationException) when (!AnsiConsole.Profile.Capabilities.Interactive && Console.IsInputRedirected)
            {
                // Spectre's TextPrompt refuses a non-interactive console, which used to end a piped session silently with no
                // output at all (#2410). Real piped stdin is read line by line instead; EOF ends the session. The Spectre
                // prompt (which has already printed its ">>>") is always tried first, so an injected console / scripted input (the tests) is never bypassed.
                string? line = Console.In.ReadLine();
                AnsiConsole.WriteLine();
                if (line is null) break;
                input = line;
            }
            catch (InvalidOperationException)
            {
                break; // stdin closed
            }

            input = input.Trim();
            if (string.IsNullOrEmpty(input))
                continue;

            // Handle special commands
            if (input.Equals("/exit", StringComparison.OrdinalIgnoreCase) ||
                input.Equals("/quit", StringComparison.OrdinalIgnoreCase))
            {
                break;
            }

            if (input.Equals("/clear", StringComparison.OrdinalIgnoreCase))
            {
                // Keep system prompt if present
                var systemMsg = history.Find(m => m.Role == "system");
                history.Clear();
                if (systemMsg != null)
                    history.Add(systemMsg);
                prefixCache?.Clear();
                AnsiConsole.MarkupLine("[dim]History cleared.[/]");
                continue;
            }

            if (input.StartsWith("/system ", StringComparison.OrdinalIgnoreCase))
            {
                string systemText = input[8..].Trim();
                // Remove existing system message and add new one
                history.RemoveAll(m => m.Role == "system");
                history.Insert(0, new ChatMessage { Role = "system", Content = systemText });
                AnsiConsole.MarkupLine($"[dim]System prompt set.[/]");
                continue;
            }

            if (input.Equals("/tools", StringComparison.OrdinalIgnoreCase))
            {
                if (tools is not { Length: > 0 })
                    AnsiConsole.MarkupLine("[dim]No tools configured. Use --tools to provide tool definitions.[/]");
                else
                {
                    foreach (var tool in tools)
                        AnsiConsole.MarkupLine($"[blue]{Markup.Escape(tool.Name)}[/]: {Markup.Escape(tool.Description)}");
                }
                continue;
            }

            // Add user message
            history.Add(new ChatMessage { Role = "user", Content = input });

            // Generate (with tool call detection loop)
            await GenerateAndHandleToolCalls(generator, chatTemplate, options, history, tools, toolCallParser, toolChoice, verbose);
        }
    }

    private const int MaxToolCallRounds = 5;

    private static Task GenerateAndHandleToolCalls(
        TextGenerator generator,
        IChatTemplate chatTemplate,
        InferenceOptions options,
        List<ChatMessage> history,
        ToolDefinition[]? tools,
        IToolCallParser? toolCallParser,
        ToolChoice toolChoice,
        bool verbose)
        => GenerateAndHandleToolCallsInner(generator, chatTemplate, options, history, tools, toolCallParser, toolChoice, verbose, 0);

    /// <summary>Writes the reasoning part of a split chunk dimmed, on its own lines, before the answer.</summary>
    private static void WriteReasoningChunk(ReasoningChunk chunk, ref bool started)
    {
        if (chunk.Reasoning.Length == 0)
            return;
        if (!started)
        {
            AnsiConsole.Markup("[dim]thinking: [/]");
            started = true;
        }
        AnsiConsole.Markup($"[dim]{Markup.Escape(chunk.Reasoning)}[/]");
    }

    private static async Task GenerateAndHandleToolCallsInner(
        TextGenerator generator,
        IChatTemplate chatTemplate,
        InferenceOptions options,
        List<ChatMessage> history,
        ToolDefinition[]? tools,
        IToolCallParser? toolCallParser,
        ToolChoice toolChoice,
        bool verbose,
        int round)
    {
        var templateOptions = new ChatTemplateOptions
        {
            AddGenerationPrompt = true,
            Tools = tools
        };
        string prompt = chatTemplate.Apply(history, templateOptions);

        // Inkling 2 / Neutrino-2 (#2526): thinking and answer arrive as separate messages; <|end_message|> ends the turn only after the answer.
        // The thinking is shown dimmed and kept out of the answer text (and so out of the history).
        IReasoningSplitter? splitter = null;
        if (chatTemplate is JinjaChatTemplate { ReasoningMarkup: ReasoningMarkup.Inkling2Message })
        {
            splitter = new Inkling2Splitter();
            options = options with { TokenStopGate = new TokenStopGate(ReasoningMarkups.Inkling2EndMessage, ReasoningMarkups.Inkling2ThinkingOpen) };
        }

        if (verbose)
            AnsiConsole.MarkupLine($"[dim grey][[verbose]] prompt ({prompt.Length} chars):\n{Markup.Escape(prompt)}[/]");

        // Generate response via streaming
        var sw = Stopwatch.StartNew();
        int tokenCount = 0;
        long firstTokenTicks = 0;
        var sb = new StringBuilder();
        // Only suppress streaming output for required/function — model MUST produce a tool call.
        // For auto, let text flow to the user and detect tool calls post-hoc.
        bool suppressToolCallText = toolChoice is ToolChoice.Required or ToolChoice.Function;
        var accumulator = toolCallParser is not null && suppressToolCallText
            ? new StreamingToolCallAccumulator(toolCallParser) : null;
        FinishReason finishReason = FinishReason.Length;
        InferenceTimings timings = default;
        int promptTokenCount = 0;

        bool reasoningStarted = false, answerStarted = false;
        await foreach (var token in generator.GenerateStreamingTokensAsync(prompt, options))
        {
            if (tokenCount == 0 && token.Text.Length > 0)
                firstTokenTicks = sw.ElapsedTicks;

            string shown = token.Text;
            if (splitter is not null)
            {
                var chunk = splitter.Feed(token.Text);
                WriteReasoningChunk(chunk, ref reasoningStarted);
                shown = chunk.Content;
            }

            if (reasoningStarted && !answerStarted && shown.Length > 0)
            {
                Console.WriteLine();
                answerStarted = true;
            }

            bool suppress = accumulator?.Append(shown) ?? false;
            if (!suppress)
                Console.Write(shown);

            sb.Append(shown);
            if (token.FinishReason is null || token.Text.Length > 0)
                tokenCount++;
            if (token.FinishReason.HasValue)
            {
                finishReason = token.FinishReason.Value;
                timings = token.Timings ?? default;
                promptTokenCount = timings.PrefillTokenCount;
            }
        }

        if (splitter is not null)
        {
            var tail = splitter.Finish();
            WriteReasoningChunk(tail, ref reasoningStarted);
            if (reasoningStarted && !answerStarted && tail.Content.Length > 0)
                Console.WriteLine();
            Console.Write(tail.Content);
            sb.Append(tail.Content);
        }

        sw.Stop();
        Console.WriteLine();

        // Strip any remaining stop sequence suffixes from the response text
        string rawText = sb.ToString();
        string assistantText = rawText;
        string? matchedStopSequence = null;
        foreach (var seq in options.StopSequences)
        {
            if (assistantText.EndsWith(seq, StringComparison.Ordinal))
            {
                matchedStopSequence = seq;
                assistantText = assistantText[..^seq.Length];
                break;
            }
        }

        if (verbose)
        {
            AnsiConsole.MarkupLine($"[dim grey][[verbose]] finish_reason={finishReason}, tokens={tokenCount}[/]");
            if (matchedStopSequence is not null)
                AnsiConsole.MarkupLine($"[dim grey][[verbose]] stopped by: {Markup.Escape(matchedStopSequence)}[/]");
            if (rawText != assistantText)
                AnsiConsole.MarkupLine($"[dim grey][[verbose]] raw text: {Markup.Escape(rawText)}[/]");
        }

        // Check for tool calls
        ToolCall[]? detectedCalls = toolCallParser?.TryParse(assistantText, tools);

        if (detectedCalls is { Length: > 0 })
        {
            finishReason = FinishReason.ToolCalls;

            // Add assistant message with tool calls to history
            history.Add(new ChatMessage
            {
                Role = "assistant",
                Content = assistantText.TrimEnd(),
                ToolCalls = detectedCalls
            });

            // Display detected tool calls
            AnsiConsole.MarkupLine("[dim]Tool calls detected:[/]");
            foreach (var tc in detectedCalls)
            {
                AnsiConsole.MarkupLine(
                    $"  [blue][[{Markup.Escape(tc.Id)}]][/] [green]{Markup.Escape(tc.FunctionName)}[/]({Markup.Escape(tc.Arguments)})");
            }

            // Print timing info for tool call generation
            PrintTimingInfo(firstTokenTicks, promptTokenCount, tokenCount, timings);

            // Prompt user for tool results
            bool anyResultProvided = false;
            foreach (var tc in detectedCalls)
            {
                string result;
                try
                {
                    result = AnsiConsole.Prompt(
                        new TextPrompt<string>($"  [dim]result for[/] [green]{Markup.Escape(tc.FunctionName)}[/] [dim]>>>[/]")
                            .AllowEmpty());
                }
                catch (InvalidOperationException)
                {
                    result = "";
                }

                if (!string.IsNullOrWhiteSpace(result))
                    anyResultProvided = true;

                history.Add(new ChatMessage
                {
                    Role = "tool",
                    Content = string.IsNullOrWhiteSpace(result) ? "{}" : result,
                    ToolCallId = tc.Id
                });
            }

            // Re-generate with tool results — but guard against infinite loops
            if (round >= MaxToolCallRounds)
            {
                AnsiConsole.MarkupLine($"[yellow]Max tool call rounds ({MaxToolCallRounds}) reached.[/]");
            }
            else if (!anyResultProvided)
            {
                // User skipped all tool results — don't re-generate, just add placeholder
                AnsiConsole.MarkupLine("[dim]No tool results provided, skipping re-generation.[/]");
            }
            else
            {
                AnsiConsole.MarkupLine("[dim]Generating response with tool results...[/]");
                await GenerateAndHandleToolCallsInner(generator, chatTemplate, options, history, tools, toolCallParser, toolChoice, verbose, round + 1);
            }
        }
        else
        {
            if (verbose && toolCallParser is not null)
                AnsiConsole.MarkupLine("[dim grey][[verbose]] no tool calls detected by parser[/]");

            // Normal text response — add to history
            history.Add(new ChatMessage { Role = "assistant", Content = assistantText.TrimEnd() });
            PrintTimingInfo(firstTokenTicks, promptTokenCount, tokenCount, timings);
        }
    }

    private static void PrintTimingInfo(long firstTokenTicks, int promptTokenCount, int tokenCount, InferenceTimings timings)
    {
        double ttftMs = firstTokenTicks > 0 ? firstTokenTicks * 1000.0 / Stopwatch.Frequency : 0;
        double prefillTokSec = timings.PrefillTokensPerSec;
        double decodeTokSec = timings.DecodeTokensPerSec;
        string cacheInfo = timings.CachedTokenCount > 0
            ? $", {timings.CachedTokenCount} cached"
            : "";
        AnsiConsole.MarkupLine(
            $"[dim][[{promptTokenCount} prompt tokens{cacheInfo}, {tokenCount} generated tokens, " +
            $"{ttftMs:F0} ms TTFT, {prefillTokSec:F1} prefill tok/s, {decodeTokSec:F1} decode tok/s]][/]");
        Console.WriteLine();
    }

    private static string InferQuantLabel(string resolvedPath, string? quantFlag)
    {
        if (!string.IsNullOrEmpty(quantFlag))
            return quantFlag;

        var match = Regex.Match(Path.GetFileName(resolvedPath), @"\.(Q[\w]+)\.gguf$", RegexOptions.IgnoreCase);
        return match.Success ? match.Groups[1].Value : "unknown";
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

    internal static ToolDefinition[]? ParseToolDefinitions(string? toolsInput)
    {
        if (string.IsNullOrEmpty(toolsInput))
            return null;

        string json = toolsInput.StartsWith('@')
            ? File.ReadAllText(toolsInput[1..])
            : toolsInput;

        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Array)
                throw new InvalidOperationException("--tools must be a JSON array of tool definitions.");

            var tools = new List<ToolDefinition>();
            foreach (var element in root.EnumerateArray())
            {
                // Support both flat format and OpenAI-style {"type":"function","function":{...}}
                JsonElement funcElement = element;
                if (element.TryGetProperty("type", out var typeProp) &&
                    typeProp.GetString() == "function" &&
                    element.TryGetProperty("function", out var funcProp))
                {
                    funcElement = funcProp;
                }

                string name = funcElement.GetProperty("name").GetString()!;
                string description = funcElement.TryGetProperty("description", out var descProp)
                    ? descProp.GetString() ?? ""
                    : "";
                string parameters = funcElement.TryGetProperty("parameters", out var paramsProp)
                    ? paramsProp.GetRawText()
                    : "{}";

                tools.Add(new ToolDefinition(name, description, parameters));
            }
            return tools.ToArray();
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException($"Invalid --tools JSON: {ex.Message}");
        }
    }

    internal static ToolChoice ParseToolChoice(string choice, ToolDefinition[]? tools)
    {
        return choice.ToLowerInvariant() switch
        {
            "auto" => new ToolChoice.Auto(),
            "none" => new ToolChoice.None(),
            "required" => new ToolChoice.Required(),
            _ => tools?.Any(t => t.Name == choice) == true
                ? new ToolChoice.Function(choice)
                : throw new InvalidOperationException(
                    $"Unknown --tool-choice '{choice}'. Use 'auto', 'none', 'required', or a function name.")
        };
    }

    internal const string DefaultChatMlTemplateText = GgufChatTemplateFactory.PlainCompletionTemplateText;
}
