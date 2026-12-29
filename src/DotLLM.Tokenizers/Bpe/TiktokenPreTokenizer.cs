using System.IO;
using System.Text.RegularExpressions;

namespace DotLLM.Tokenizers.Bpe;

/// <summary>
/// Maps GGUF <c>tokenizer.ggml.pre</c> type names to compiled regex pipelines
/// used for pre-tokenization in tiktoken-style BPE encodings.
/// Pre-tokenization splits input text at word/punctuation boundaries before BPE
/// merges are applied, ensuring merges do not cross segment boundaries.
/// </summary>
/// <remarks>
/// <para>Patterns are sourced from llama.cpp's <c>llama_vocab</c> (authoritative reference).
/// Each pattern is compiled once and reused across all tokenizer instances.</para>
/// <para><b>A pre-type maps to an ordered pipeline, not a single expression.</b> llama.cpp's
/// <c>regex_exprs</c> is a list applied in sequence: each expression further splits the segments
/// produced by the previous one. Several pre-types genuinely need more than one stage — the
/// StarCoder/SmolLM family isolates every digit with <c>\p{N}</c> before applying its main
/// pattern — so collapsing a pipeline to its last expression silently mis-tokenizes.</para>
/// </remarks>
internal static class TiktokenPreTokenizer
{
    // ── GPT-2 / default ─────────────────────────────────────────────
    // Contractions, letter runs, digit runs, punctuation, trailing whitespace.
    private static readonly Regex[] Gpt2Pipeline =
    [
        new(@"(?:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
            RegexOptions.Compiled),
    ];

    // ── Llama 3 / llama-bpe ─────────────────────────────────────────
    // Case-insensitive contractions, optional-punct + letters, 1-3 digit groups,
    // punctuation with trailing newlines, standalone newlines, trailing whitespace.
    private static readonly Regex[] Llama3Pipeline =
    [
        new(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            RegexOptions.Compiled),
    ];

    // ── Qwen3.5 / qwen35 (PrismML Bonsai, Qwen3.6+/3.8 hybrids) ─────
    // llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35 (llama-vocab.cpp). Differs from the Llama-3 pattern in
    // two ways that matter: the letter classes include combining marks (\p{M}), and digits are NOT
    // grouped in runs of up to three — \p{N} matches one digit at a time. Case-insensitive
    // contractions are spelled out per-character rather than via (?i:), matching llama.cpp exactly.
    // clean_spaces = false for this type, which is the default for this pipeline.
    private static readonly Regex[] Qwen35Pipeline =
    [
        new(@"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            RegexOptions.Compiled),
    ];

    // ── StarCoder / SmolLM family ───────────────────────────────────
    // Two stages, in order: isolate every digit, then the GPT-2 pattern WITHOUT its
    // trailing `|\s+` alternative. Shared by StarCoder, Refact, Command-R, SmolLM,
    // CodeShell, EXAONE, Minerva and Mellum2 — llama.cpp falls all eight through one
    // case block.
    private static readonly Regex[] StarCoderPipeline =
    [
        new(@"\p{N}", RegexOptions.Compiled),
        new(@"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
            RegexOptions.Compiled),
    ];

    // ── DeepSeek LLM ────────────────────────────────────────────────
    private static readonly Regex[] DeepSeekLlmPipeline =
    [
        new(@"(?:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
            RegexOptions.Compiled),
    ];

    // ── DeepSeek Coder ──────────────────────────────────────────────
    // Identifiers, multi-digit numbers, non-whitespace runs, whitespace groups.
    private static readonly Regex[] DeepSeekCoderPipeline =
    [
        new(@"[a-zA-Z_][a-zA-Z0-9_]*|\p{N}+| ?[^\s\w]+|\s+(?!\S)|\s+", RegexOptions.Compiled),
    ];

    // GPT-4o / Llama 4
    private static readonly Regex[] Gpt4oPipeline =
    [
        new(
        @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        RegexOptions.Compiled),
    ];

    // ── Recursive Flint (llama.cpp LLAMA_VOCAB_PRE_TYPE_FLINT) ──────
    // Three stages, copied from llama-vocab.cpp (ggml-org/llama.cpp#30928): split digit runs into
    // groups of up to three, then isolate CJK ideograph / kana runs, then a GPT-4o-style main
    // expression (case-split letter runs with per-character contractions; the punctuation
    // alternative is ` ?[\p{P}\p{S}]+[\r\n]*`, not GPT-4o's `[^\s\p{L}\p{N}]`).
    // clean_spaces = false for this type, which is this pipeline's default.
    // .NET regex matches UTF-16 code units, so an emoji (So) arrives as two surrogates (Cs) and fails \p{S};
    // the symbol class therefore also takes \p{Cs}. shortcut: astral LETTERS (CJK Ext-B etc.) also land in the
    // symbol run instead of a letter run; match per code point if a parity sweep shows one.
    private static readonly Regex[] FlintPipeline =
    [
        new(@"\p{N}{1,3}", RegexOptions.Compiled),
        new(@"[一-龥぀-ゟ゠-ヿ]+", RegexOptions.Compiled),
        new(
        @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\p{P}\p{S}\p{Cs}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        RegexOptions.Compiled),
    ];

    // ── Qwen 2 / Qwen 3 (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN2) ──────
    // Byte-identical to the expression llama.cpp EXECUTES for the
    // STABLELM2 / QWEN2 / HUNYUAN / SOLAR_OPEN case block (llama-vocab.cpp,
    // b11166-7-g84e76d8a). Differs from the Llama-3 expression in exactly one
    // place: the digit alternative is a bare `\p{N}` (one digit per segment)
    // instead of `\p{N}{1,3}`, so BPE never merges across digits.
    // The contractions are spelled out per character rather than via `(?i:…)`,
    // matching llama.cpp character for character (see Qwen35Pipeline above,
    // which uses the same spelling).
    // clean_spaces = false for this type, which is this pipeline's default.
    private static readonly Regex[] Qwen2Pipeline =
    [
        new(@"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            RegexOptions.Compiled),
    ];

    // ── GLM-4 / GLM-4.5+ / GLM-4.7 / GLM-5 (llama.cpp LLAMA_VOCAB_PRE_TYPE_CHATGLM4) ──
    // Verbatim from llama-vocab.cpp: the Llama-3 expression with the contractions spelled out per
    // character. Digits group in runs of up to three (NOT one at a time like Qwen). llama.cpp
    // additionally drops the BOS token (special_bos_id = NULL) and, for glm4/glm5, sets
    // ignore_merges; the add_bos half is handled by GgufAddBosResolver (no key => false).
    private static readonly Regex[] ChatGlm4Pipeline =
    [
        new(@"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            RegexOptions.Compiled),
    ];

    // ── Tekken (Mistral NeMo / Pixtral-12B tokenizer family; also NVIDIA
    // Nemotron-Nano-9B-v2). llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN. This is the
    // ORIGINAL tokenizer.json pattern (quoted verbatim in llama-vocab.cpp:408);
    // llama.cpp itself ships a lookahead-based rewrite only because std::regex
    // lacks \p{Lu}-style classes — .NET supports them natively, so the faithful
    // original is used here.
    private static readonly Regex[] TekkenPipeline =
    [
        new(@"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            RegexOptions.Compiled),
    ];

    // ── Tekken with right-aligned digit triples (Mistral 5 Nano / NemoChonk, llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3, #2466).
    // The tekken pattern with \p{N} replaced by \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}: a digit run splits into groups of three
    // counted from its END ("1234567" -> "1" "234" "567"), not from its start as \p{N}{1,3} would. Verbatim alternative order of llama-vocab.cpp (bbc3aab).
    private static readonly Regex[] TekkenNum3Pipeline =
    [
        new(@"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            RegexOptions.Compiled),
    ];

    /// <summary>
    /// True when llama.cpp sets <c>ignore_merges</c> for this pre-tokenizer type: a pre-token that is itself a
    /// whole vocabulary entry is emitted as that single token instead of being run through the merge table
    /// (the merge table need not reproduce every whole-word vocab entry). Currently wired for <c>qwen4</c> only
    /// (llama.cpp 74e7f446); llama.cpp also sets it for glm4/glm5/inkling2/llama3-family types, which dotLLM
    /// has not yet moved onto this mechanism.
    /// </summary>
    internal static bool IgnoresMerges(string? preType) => preType is "qwen4" or "tekken-num3";

    /// <summary>
    /// Returns the ordered pre-tokenization regex pipeline for the given GGUF
    /// <c>tokenizer.ggml.pre</c> type. Mirrors llama.cpp's <c>llama_vocab</c> policy
    /// (issue #373): an <b>absent</b> type falls back to the GPT-2 default pipeline
    /// (llama.cpp logs "missing pre-tokenizer type, using: 'default'"), and an
    /// <b>unknown</b> type throws — llama.cpp's exact behavior
    /// (<c>throw std::runtime_error("unknown pre-tokenizer type: ...")</c>).
    /// </summary>
    /// <remarks>
    /// <para>Before #373 an unknown type returned <c>null</c>, which the caller treated as
    /// "no pre-tokenization at all": BPE merges then cross boundaries the model was trained
    /// to respect, producing a token stream that mostly matches the reference and silently
    /// diverges at a small number of sites — the failure mode that motivated this table
    /// (see issue #237). Loud failure is deliberate; do not soften it back to a fallback.</para>
    /// <para>Escape hatch: set <c>DOTLLM_ALLOW_UNKNOWN_PRETOKENIZER=1</c> to accept an
    /// unknown type and use the GPT-2 default pipeline (NOT the old "none") — output quality
    /// is then explicitly at the user's own risk.</para>
    /// </remarks>
    /// <exception cref="InvalidDataException">
    /// The type is non-empty and not in the table, and the escape hatch is unset.
    /// </exception>
    internal static Regex[] GetRegexes(string? preType) => preType switch
    {
        // llama.cpp: GPT2 / MPT / OLMO / JAIS / TRILLION / GRANITE_DOCLING share one block (OLMoE ships "olmo").
        null or "" or "default" or "gpt2" or "olmo" or "granite-docling" => Gpt2Pipeline,
        // llama.cpp routes all of these through LLAMA_VOCAB_PRE_TYPE_LLAMA3
        // (llama-vocab.cpp, the "llama3" case block).
        "llama3" or "llama-v3" or "llama-bpe" or "falcon3" or "falcon-h1"
            or "pixtral" or "midm-2.0" or "lfm2" or "jina-v5-nano"
            // DBRX / SMAUG blocks are "same as llama3" (OLMo 2 1B ships "dbrx", SmolLM3 ships "smaug-bpe").
            or "dbrx" or "smaug-bpe" => Llama3Pipeline,
        // "minerva-7b" is llama.cpp's actual spelling; "minerva" is kept because
        // earlier dotLLM releases accepted it and no GGUF is known to carry it.
        "starcoder" or "refact" or "command-r" or "smollm"
            or "codeshell" or "exaone" or "minerva" or "minerva-7b"
            or "mellum2" => StarCoderPipeline,
        "deepseek-llm" => DeepSeekLlmPipeline,
        "deepseek-coder" => DeepSeekCoderPipeline,
        // llama.cpp routes all of these to LLAMA_VOCAB_PRE_TYPE_QWEN2, and gives
        // STABLELM2 / HUNYUAN / SOLAR_OPEN the same regex block by case fall-through.
        "qwen2" or "deepseek-r1-qwen" or "kormo" or "f2llmv2" or "megrez"
            or "stablelm2" or "hunyuan" or "solar-open" => Qwen2Pipeline,
        // "qwen4" (Qwen4-35B-A3B, llama.cpp 74e7f446) is the same QWEN35 regex but with ignore_merges (see IgnoresMerges).
        "qwen35" or "qwen4" => Qwen35Pipeline,
        // Inkling 2 (llama.cpp routes "inkling2" to GPT4O with ignore_merges = true and no BOS; #2026).
        "gpt-4o" or "llama4" or "inkling2" => Gpt4oPipeline,
        "tekken" => TekkenPipeline,
        "tekken-num3" => TekkenNum3Pipeline,
        "glm4" or "glm5" or "chatglm-bpe" => ChatGlm4Pipeline,
        "flint" => FlintPipeline,
        _ => Environment.GetEnvironmentVariable("DOTLLM_ALLOW_UNKNOWN_PRETOKENIZER") == "1"
            ? Gpt2Pipeline
            : throw new InvalidDataException(
                $"Unknown tokenizer.ggml.pre type: '{preType}'. dotLLM has no pre-tokenization " +
                "regex pipeline for it, and running without one silently mis-tokenizes (issue #373; " +
                "llama.cpp throws on this too). Either add the pipeline to TiktokenPreTokenizer " +
                "(source it from llama.cpp llama-vocab.cpp), or set " +
                "DOTLLM_ALLOW_UNKNOWN_PRETOKENIZER=1 to proceed with the GPT-2 default pipeline " +
                "at your own risk."),
    };
}
