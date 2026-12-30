# Tokenizers & Chat Templates — dotLLM

## Tokenizer Types

### tiktoken-style BPE (Llama 3, GPT-4)

1. **Regex pre-tokenization**: Split input using a compiled regex pattern that separates words, numbers, whitespace, punctuation. Pattern is model-specific (e.g., Llama 3 uses a complex pattern handling Unicode categories).
2. **Byte-level BPE**: Each pre-token is converted to bytes, then BPE merges are applied using a **priority queue** (merge with lowest rank first). This is 3-6× faster than the iterative pair-counting approach.
3. **Vocabulary**: Direct byte-pair → token ID mapping.

Implementation: Trie for prefix matching, compiled regex. Vocabulary loaded from GGUF `tokenizer.ggml.tokens` + `tokenizer.ggml.merges`.

**`tokenizer.ggml.pre` policy (issue #373, mirrors llama.cpp `llama_vocab`):** the model-specific
pipeline is selected in `TiktokenPreTokenizer.GetRegexes`.

- **Absent/empty** → GPT-2 default pipeline (llama.cpp's "missing pre-tokenizer type, using:
  'default'").
- **Unknown value** → `InvalidDataException` at load (llama.cpp throws here too). Escape hatch:
  `DOTLLM_ALLOW_UNKNOWN_PRETOKENIZER=1` proceeds with the GPT-2 default pipeline — never with
  "no pre-tokenization", which silently mis-tokenizes.
- Supported `pre` values (one row per pipeline; aliases share a pipeline exactly as they share
  a `case` block in llama.cpp):

  | Pipeline | `tokenizer.ggml.pre` values |
  |---|---|
  | GPT-2 default | `default`, `gpt2` (also the absent/empty and opt-out fallback) |
  | Llama 3 | `llama3`, `llama-v3`, `llama-bpe`, `falcon3`, `falcon-h1`, `pixtral`, `midm-2.0`, `lfm2`, `jina-v5-nano` |
  | StarCoder/SmolLM | `starcoder`, `refact`, `command-r`, `smollm`, `codeshell`, `exaone`, `minerva`, `minerva-7b`, `mellum2` |
  | DeepSeek LLM | `deepseek-llm` |
  | DeepSeek Coder | `deepseek-coder` |
  | Qwen 2 | `qwen2`, `deepseek-r1-qwen`, `kormo`, `f2llmv2`, `megrez`, `stablelm2`, `hunyuan`, `solar-open` |
  | Qwen 3.5 | `qwen35` |
  | GPT-4o | `gpt-4o`, `llama4` |
  | Tekken | `tekken` |

  New values are sourced from llama.cpp `llama-vocab.cpp` (authoritative), never invented.
  The Qwen pipelines differ from Llama 3 only in the digit alternative — a bare `\p{N}`
  splits every digit — and Qwen 3.5 additionally folds combining marks into the letter run
  (`[\p{L}\p{M}]+`). Any `pre` value not in this table throws; see the policy above.

**Nemotron-Labs Cascade-3 (`nemotron_h_moe`, `pre = tekken`, `add_bos_token = true`; #2432).** The ChatML template renders no `<s>`, so the
tokenizer supplies the single BOS: `GgufBpeTokenizerFactory` applies `GgufAddBosResolver` for `nemotron_h`/`nemotron_h_moe` (Lightning declares false; a template that already starts
with `<s>` is deduplicated by `Encode`). Ids match llama.cpp `llama-tokenize` and HF `tokenizer.json` on `Fixtures/cascade3-tokenizer-cases.json`. The tekken vocabulary has only
single-digit number tokens, so tekken and pixtral ids coincide on digits; they differ only on combining marks / non-Latin scripts, which is what the parity test pins. The template
tool format is Qwen3-Coder XML (`QwenXmlToolCallParser`). `ToolDefinition.Strict` (nullable, from the request's function-level `strict`) reaches the template only when set, so HF's `<strict>True</strict>` is reproduced and other requests render unchanged.

**Changed behaviour for the other `nemotron_h` models (#2432).** `Encode` now follows `add_bos_token` for `nemotron_h`/`nemotron_h_moe`. Nemotron-Nano-9B-v2 (tekken) and Nemotron-3-Nano-4B (pixtral) declare `true`, so prompts sent through `serve`, `run` and the scheduler now start with one `<s>` (as llama.cpp does; none of their templates render a BOS, and a prompt that already starts with `<s>` is not doubled). Lightning and Bolt declare `false` and are unchanged. `perplexity` already resolved BOS from the same key and encodes the corpus with `EncodeRaw`, so its numbers are unaffected; `bench` now tiles the seed without BOS and puts a single BOS first (it used to repeat the BOS every seed-length for any BOS-adding tokenizer). Earlier greedy-text and bench figures for those two models were taken without a leading BOS and are not re-run: `docs/PERPLEXITY.md` (Nano-9B/4B bench and speed tables, lines ~553-652), `docs/COMPARISONS.md` (~133), `docs/ATTENTION.md` (~496), `docs/SPECULATIVE.md` (Nano-4B verify-row timings, ~1748-1773). Throughput is not expected to move (one token); text-identity claims for these models could.


### SentencePiece BPE (Llama 2)

- Unicode code-point level (not byte-level).
- Space represented as `▁` (U+2581) prepended to words.
- Token scores (float) determine merge priority.
- Protobuf `.model` files (but GGUF embeds the vocabulary directly).

Vocabulary from GGUF: `tokenizer.ggml.tokens` + `tokenizer.ggml.scores`.

### Gemma-4 SPM-style merge-ranked BPE (`tokenizer.ggml.model = "gemma4"`)

Gemma-4 GGUFs (26B-A4B, E4B, DiffusionGemma) look SentencePiece-like (▁ space
markers, `<0xNN>` byte tokens, flat −1000 `tokenizer.ggml.scores`) but tokenize
with **merge-ranked BPE** over the `tokenizer.ggml.merges` table (~515k entries).
Matches llama.cpp `LLAMA_VOCAB_PRE_TYPE_GEMMA4`:

- **Normalize**: escape every space to `▁` (U+2581); NO `▁` prepend
  (`tokenizer.ggml.add_space_prefix = false`).
- **Pre-tokenize**: `[^\n]+|[\n]+` only — split newline runs off, no word-level
  splitting; raw UTF-8 code points, no GPT-2 byte encoding.
- **Newline-run shortcut** (llama.cpp PR #21343): a whole `\n`-run that exists in
  the vocab is emitted directly, bypassing BPE.
- **Merges**: rank-ordered (lowest first, leftmost tie-break); split each merge
  entry at the first space at index ≥ 1. Byte fallback to `<0xNN>` for code
  points outside the vocab.
- llama.cpp also forces `add_bos = true` for this pre-type (the GGUFs already
  carry `add_bos_token = true`).

Implemented in `Gemma4SpmBpeEncoding` (`BpeTokenizer.CreateGemma4`); routed by
`GgufBpeTokenizerFactory` when `tokenizer.ggml.model == "gemma4"` **and** merges
are present (files without merges keep the SentencePiece longest-match fallback).
Oracle-pinned parity tests: `Gemma4TokenizerParityTests` (integration, vs
`llama-tokenize --ids`) and `Gemma4BpeTokenizerTests` (unit, synthetic vocab).

### WordPiece (BERT, `tokenizer.ggml.model = "bert"`)

`DotLLM.Tokenizers.WordPiece.WordPieceTokenizer` (issue #738) implements HF `BertTokenizer`
semantics for embedding encoders: NFC, clean (drop NUL/U+FFFD/control, whitespace to space), CJK
ideographs padded with spaces, optional lower-casing + accent stripping (NFD, drop `Mn`),
punctuation split (all ASCII non-alphanumerics + Unicode `P*`), greedy longest-match with `##`
continuation, whole word to `[UNK]` when unsegmentable or longer than 100 code points. `Encode`
returns `[CLS] ... [SEP]`; literal `[CLS]`/`[SEP]`/`[MASK]`/... in the text map to their ids.

- **GGUF**: llama.cpp stores the vocabulary in "WPM" form: word-initial pieces prefixed `▁`,
  continuations bare (`##` stripped), bracketed specials untouched. `FromGgufTokens` converts to the
  canonical form. CLS/SEP ids come from `cls_token_id`/`seperator_token_id` (sic) or, in older files,
  `bos_token_id`/`eos_token_id`; anything missing is resolved by string. `GgufTokenizerFactory.Load`
  dispatches `bert` to this tokenizer and everything else to the BPE factory.
- **tokenizer.json**: `HfWordPieceLoader.Parse` (`model.type == "WordPiece"`; honours
  `BertNormalizer` / `Lowercase` / `StripAccents`).
- Validated: exact id parity with HF `tokenizers` on 18 sentences (accents, CJK, Korean, symbols,
  control characters, over-long word, literal specials) through both paths
  (`BertWordPieceParityTests`). llama.cpp b9016's `/tokenize` on the same GGUF was also measured on 9
  sentences (incl. accents and CJK) and is id-identical to HF, so there is no known deviation from
  llama.cpp either.

### SentencePiece Unigram (XLM-R, T5; `tokenizer.ggml.model = "t5"`)

`DotLLM.Tokenizers.Unigram.UnigramTokenizer` (issue #1401) is a port of llama.cpp's `llm_tokenizer_ugm`, which follows
SentencePiece's optimized Viterbi. It exists for BERT-family GGUFs with an XLM-R vocabulary (multilingual-e5, bge-m3):
`BertEncoderModel` is unchanged, only the vocabulary differs from WordPiece.

- **Pipeline**: literal control tokens in the text (`<s>`, `</s>`, `<pad>`, `<unk>`) become their ids; each segment goes through the
  `precompiled_charsmap` (`PrecompiledCharsMap`: a darts-clone double array walked exactly like llama.cpp's XCDA reader, longest rule
  wins, unmatched characters pass through; **not** `string.Normalize(FormKC)`, the table is frozen at SentencePiece training time),
  whitespace collapse/trim (`remove_extra_whitespaces`), every space run becomes one `▁` before the next word (`add_space_prefix`),
  then Viterbi over the UTF-8 bytes maximising the summed piece scores.
- **Unknown characters** cost `min(NORMAL scores) - 10`; consecutive unknown characters fuse into one `<unk>`. Only NORMAL and
  USER_DEFINED pieces are matchable (UNUSED `[PADn]` fillers and control pieces are not) and only NORMAL scores set the unknown cost.
- **GGUF keys**: `tokens`, `scores` (required), `token_type`, `precompiled_charsmap` (uint8/int8/int32 array), `add_space_prefix`,
  `remove_extra_whitespaces`, `unknown/bos/eos/seperator/padding_token_id`, `add_bos_token`/`add_eos_token`. `Encode` returns
  `<s> ... </s>` (the encoder's CLS/SEP). `GgufTokenizerFactory.Load` dispatches `t5` here; `GgufBpeTokenizerFactory` throws for it.
- **Validated** against HF `AutoTokenizer` (`intfloat/multilingual-e5-small`) and llama.cpp b9016 `/tokenize`: 63 curated multilingual
  texts (Latin/diacritics, Cyrillic, Arabic, Devanagari, Thai, CJK, Japanese, Korean, emoji, full-width/ligature/circled NFKC cases,
  whitespace edge cases) identical to both; 3000 random vocab/odd-codepoint texts identical to llama.cpp, and identical to HF except 23.
  Those 23 are an HF quirk, not a dotLLM bug: HF's Rust charsmap normalizer maps per grapheme cluster and, when the cluster's first
  character has a rule, drops the rest of the cluster (`ﬁ` + U+0301 gives `fi` in HF, `fi` + U+0301 in SentencePiece and llama.cpp).
  `XlmRUnigramParityTests` pins both sides (fixture `hf-xlmr-multilingual-e5-small.json`).
- Not covered: `<mask>` lstrip (HF eats the space before `<mask>`; the community GGUF has no `<mask>` piece anyway), Unigram byte
  fallback (XLM-R has none), `treat_whitespace_as_suffix`.

### HuggingFace tokenizer.json

JSON format containing: model type, vocabulary, merges, pre-tokenizer config, normalizer, post-processor, added tokens. Full specification of the tokenization pipeline.

Used when loading models from SafeTensors (which don't embed tokenizer in the weight file).

#### Adapter: `HfTokenizerJsonParser` + `HfBpeTokenizerFactory`

The `DotLLM.Tokenizers.Hf` namespace parses `tokenizer.json` and routes the
pipeline to the matching BPE encoder. The parser strips down to the fields
actually used for encode/decode (model vocab/merges, pre-tokenizer,
normalizer, decoder, added tokens); post-processor / template logic is
handled elsewhere.

Three pipeline shapes are supported today:

| Pipeline | Pre-tokenizer (JSON) | Decoder (JSON) | Norm | BPE encoder | Checkpoints |
|---|---|---|---|---|---|
| **SentencePiece / Metaspace** | `Metaspace` or `null` | `Sequence[Replace, ByteFallback, Fuse, Strip]` | — | `BpeTokenizer.CreateSentencePiece` | Llama 1/2, Mistral, TinyLlama, Phi-3.5-mini, ib-ssm Mamba-3 |
| **GPT-2 / ByteLevel** | `ByteLevel` **or** `Sequence[Split, ByteLevel]` | `ByteLevel` | NFC (Qwen) | `BpeTokenizer.CreateTiktoken{,WithRegex}` | Qwen2 / Qwen2.5, Granite-3 dense, GPT-2 proper |
| **SmolLM / individual digits** | Exact `Sequence[Digits(individual_digits:true), ByteLevel(add_prefix_space:false, trim_offsets:true, use_regex:true)]` | `ByteLevel` | As declared | `BpeTokenizer.CreateTiktoken(..., "smollm")` | SmolLM2 |

##### ByteLevel contract

`ByteLevelPreTokenizer` owns the GPT-2 `bytes_to_unicode` mapping that
defines the alphabet the BPE merges operate over:

- Printable ASCII 33–126 and Latin-1 supplement 161–255 (minus 173) map to
  their own code points.
- All remaining bytes (0–32, 127–160, 173) — the control and whitespace
  bytes — are pushed into `U+0100 + n` where `n` counts unassigned bytes in
  ascending order. The effect is that BPE never has to merge across
  boundaries caused by control bytes, because those bytes now live in a
  private-range of valid Latin-extended characters.
- UTF-8 continuation bytes are naturally handled: `é` = `0xC3 0xA9` →
  `"Ã©"` in the byte-level alphabet, which the merge table resolves to a
  single token if the vocabulary contains that byte pair.

`ByteLevelDecoder` is the inverse: reverse each token's chars to bytes,
concatenate across the full sequence, UTF-8 decode.

##### Regex ordering (correctness-critical)

HF `ByteLevel` applies its pre-tokenization regex to the **raw text**
before byte-mapping. The dotLLM encoder mirrors that order — applying the
regex to byte-mapped text would misclassify multi-byte chars (`é` splits
to `Ã` + `©` across segment boundaries, losing the merge).

Regex source priority inside the factory:

For the qualified SmolLM shape, isolate each Unicode number before applying the
default GPT-2 ByteLevel regex to each remaining segment. Stage order preserves
whitespace boundaries; supplementary-plane numbers are handled as Unicode scalar
values. Other Digits options or sequence arrangements are rejected.

For the remaining ByteLevel shapes:

1. If `Sequence[Split(regex=X), ByteLevel(use_regex=false)]` (Qwen2 shape),
   use `X` compiled from the JSON. The Qwen2 pattern is
   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
   — close to but distinct from the built-in GGUF `llama3` pattern.
2. Else if standalone `ByteLevel(use_regex=true)` (Granite-3, GPT-2), use
   the cached default GPT-2 pattern in `ByteLevelPreTokenizer.DefaultGpt2Regex`.
3. Else (`use_regex=false` with no upstream Split), feed the whole byte-
   mapped string to BPE as one segment.

##### Normalizer

When the JSON declares a `normalizer` of kind NFC/NFD/NFKC/NFKD, the
factory wraps the inner tokenizer in a `NormalizingTokenizer` decorator
that `text.Normalize(form)`s input before encode. Decode is untouched.
Qwen2/Qwen2.5 declare NFC — necessary to keep composed vs decomposed
forms of accented chars on the same code path the merge table was
trained against.

##### Architecture → pipeline map

| Arch | Tokenizer | Pipeline |
|---|---|---|
| Llama 1 / 2 | SPM BPE | Metaspace |
| Mistral | SPM BPE | Metaspace |
| TinyLlama | SPM BPE | Metaspace |
| Phi-3.5-mini | SPM BPE | Metaspace (not ByteLevel as some other Phi variants) |
| Mamba-3 (ib-ssm) | SPM BPE | Metaspace |
| Qwen2 / Qwen2.5 | GPT-2 BPE | `Sequence[Split, ByteLevel]` + NFC |
| Llama 3 | GPT-2 BPE | ByteLevel (standalone, use_regex=true) |
| Granite-3 dense | GPT-2 BPE | ByteLevel (standalone, use_regex=true) |
| SmolLM2 | GPT-2 BPE | Exact `Sequence[Digits, ByteLevel]` described above |
| Granite-3 MoE | GPT-2 BPE (vocab.json, no tokenizer.json) | — out of adapter scope; uses slow-tokenizer path |
| GPT-2 / GPT-4 | GPT-2 BPE | ByteLevel |

##### Known gaps

- **Multi-step Sequence pre-tokenizers.** DeepSeek-V2/V2-Lite uses
  `Sequence[Split, Split, Split, Split, Split, Digits, ByteLevel]`. The
  adapter recognizes `[Split, ByteLevel]` and the exact two-stage SmolLM
  `[Digits, ByteLevel]` shape described above; other
  compositions surface as `HfPreTokenizerKind.Sequence` and the factory
  throws. Tracked as a P0.1 follow-up.
- **Slow-tokenizer checkpoints.** Granite-3 MoE (and older Llama-family
  models) ship `vocab.json` + `merges.txt` rather than `tokenizer.json`.
  A separate parser path is required — not in scope for the
  `tokenizer.json` adapter.
- **Chat templates and post-processors** (BOS/EOS insertion, token type
  IDs) are handled by callers, not the adapter.

##### Entry points

- `HfTokenizerJsonParser.Parse(jsonContent)` → `HfTokenizerSpec`.
- `HfBpeTokenizerFactory.Create(spec, bosId=-1, eosId=-1)` → `ITokenizer`.
- `HfBpeTokenizerFactory.TryLoadFromDirectory(dir)` → `ITokenizer?`
  (one-liner for HF checkpoint dirs).
- `ModelLoader.LoadTokenizerFromHfDirectory(path)` → same, from the model
  loader's public API.

## ITokenizer Interface

```
ITokenizer:
  Encode(text) → int[]
  Decode(tokenIds) → string
  DecodeToken(tokenId) → string
  VocabSize → int
  BosTokenId → int
  EosTokenId → int
  CountTokens(text) → int   // Fast count without full encode
```

## Chat Template Engine

### Purpose

Models require specific prompt formatting. The OpenAI API sends `messages[]` — the engine must format them correctly.

### Template Format

Templates use **Jinja2 syntax** (HuggingFace standard), stored in:
- GGUF: `tokenizer.chat_template` metadata key
- HuggingFace: `tokenizer_config.json` → `chat_template` field

For local HuggingFace SafeTensors checkpoints, `run --tools` and `chat` use
`HfChatTemplateFactory` with the existing HF tokenizer. It accepts an embedded
string, a name-to-template object, or a list of `{ "name", "template" } entries.
Standalone `chat_template.jinja` overrides the embedded `default` entry;
`additional_chat_templates/<name>.jinja` overrides the corresponding named entry.
With tools, `tool_use` is selected when present; otherwise `default` is required.
The loader never picks an arbitrary named entry. Invalid JSON, malformed template
declarations and unsupported Jinja fail instead of silently changing the prompt.

Templates receive the loaded tokenizer's BOS/EOS spellings and retain its
control-token guard. `run` keeps the raw prompt by default for both HF and GGUF,
and does not parse unused template declarations. With tools, it formats the prompt
as one user turn and appends the generation prompt. With no template, `chat` warns
and uses its plain transcript fallback. HF tool prompting requires the selected template to reference the
wired `tools` or `xml_tools` variable; comments and quoted text do not qualify.
Otherwise the CLI warns and ignores `--tools`. The existing parser is selected
from the chosen template source and model architecture. A `python_tools`-only
template needs explicit template kwargs, which these CLI entry points do not
currently provide. `SupportsTools` is a lexical heuristic, not proof that a template
uses the tools correctly. Template wiring does not establish a model's tool-calling quality.

### Required Jinja2 Subset

Full Jinja2 is not needed. Required features:
- Variable interpolation: `{{ message.content }}`
- For loops: `{% for message in messages %}`
- Conditionals: `{% if message.role == "system" %}`
- String filters: `{{ text | trim }}`, `{{ text | strip }}`
- `raise_exception("error message")`
- Basic expressions and comparisons

### IChatTemplate Interface

```
IChatTemplate:
  Apply(messages: IReadOnlyList<ChatMessage>, options: ChatTemplateOptions) → string
```

```
ChatMessage:
  Role: string ("system" | "user" | "assistant" | "tool")
  Content: string
  ToolCalls: ToolCall[]?     (for assistant messages with tool calls)
  ToolCallId: string?        (for tool result messages)
  ReasoningContent: string?  (assistant reasoning; exposed as message.reasoning_content, #767)

ChatTemplateOptions:
  AddGenerationPrompt: bool  (append assistant turn prefix)
  Tools: ToolDefinition[]?   (for tool-calling models)
  EnableThinking: bool?      (-> enable_thinking; null = left undefined, the template default applies)
  ReasoningEffort: string?   (-> reasoning_effort)
  PreserveThinking: bool?    (-> preserve_thinking)
  TemplateKwargs: IReadOnlyDictionary<string, JsonElement>?  (chat_template_kwargs; merged first, so the
                             typed members above and the structural variables messages / tools /
                             add_generation_prompt / bos_token / eos_token always win)
```

The reasoning members are **only inserted into the Jinja context when set**: Qwen3.x tests
`enable_thinking is undefined`, and a null-valued key is *defined*, so inserting nulls would silently turn thinking off.
`JinjaQwen3_8_27BReasoningOptionsTests` renders the real Qwen3.x template through `JinjaChatTemplate.Apply` with these
options (typed and as kwargs) and compares against the Python Jinja2 goldens in `Fixtures/qwen3.8-27b-render-cases.json`.

### Reasoning split (`DotLLM.Tokenizers.Reasoning`, #767)

Models that think emit `<think>…</think>` before the answer; many templates open the block in the generation prompt.
`ReasoningFormats.PromptOpensThinking(prompt)` decides from the **rendered prompt** (last `<think>` after the last `</think>`, only
whitespace after it) whether generation starts inside a block, and `ReasoningSplitter` is the incremental splitter the server drives
(`Feed(text)` per token, `Finish()` at the end; non-streaming is the same machine fed once). It never emits part of a tag, drops the
whitespace around the tags, treats an unclosed block as all reasoning, and recognises a model-emitted `<think>` only at the start of the output
(`ReasoningFormat.Auto`) or anywhere (`Deepseek`). See [SERVER.md](SERVER.md#reasoning--thinking-models-767) for the wire behaviour.

**Markups (#798).** The tag pair is per model: `ReasoningMarkups.Detect(templateSource)` returns `Think` (default), `Gemma4Channel`
(`<|channel>thought` … `<channel|>`; `PromptOpensThinking(prompt, open, close)` handles the case where a tool-response generation prompt ends in an
open channel) or `Harmony` (gpt-oss). `ReasoningSplitter` takes the tag pair as constructor arguments; `HarmonySplitter` is a separate state machine
(Idle / Header / Body over channel messages) and both implement `IReasoningSplitter` (`Feed`, `Finish`, `InReasoning`, `SawReasoning`,
`ReasoningRawLength`). The server asks `ReasoningPlan` for a splitter and never branches on the family itself.

### Known Template Formats

**Llama 3**:
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_message}<|eot_id|>
<|start_header_id|>user<|end_header_id|>
{user_message}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
```

**ChatML** (Qwen, many others):
```
<|im_start|>system
{system_message}<|im_end|>
<|im_start|>user
{user_message}<|im_end|>
<|im_start|>assistant
```

**Mistral**:
```
[INST] {user_message} [/INST]
```

### Fallback

If no template found in model metadata, use configurable default (ChatML). Log a warning.

### Trust model: chat content never tokenizes into control tokens (#1339)

The template renders template literals and caller text (message `content`, tool results, tool-call names/arguments,
tool definitions, `chat_template_kwargs`, reasoning content) into one string, and `BpeTokenizer` recognises special-token
spellings anywhere in a string. Without a guard, a user message or tool result (web page, file, another agent's output)
containing `<|im_end|>`, `</think>`, `<tool_response>`, ... becomes a real control token and can close a turn, open a new
one or forge a tool frame.

`JinjaChatTemplate` (built through `GgufChatTemplateFactory` with the model tokenizer) passes every caller string through
`ITokenizer.MarkUntrustedSpecials`, which inserts the noncharacter `U+FDD0` (`ControlTokenGuard.Marker`) after the first
character of each special spelling. The marker is carried in-band through rendering (so every `Encode(prompt)` call site is
covered with no plumbing), and `BpeTokenizer.Encode/EncodeRaw` strip it and encode the surrounding text as plain text.
Spellings written by the template itself are never marked, so turn markers, BOS and tool markers still tokenize to control
ids and ordinary conversations tokenize byte-identically to before.

- Raw entry points keep scan-everything semantics: `/v1/completions`, `/tokenize`, `/api/generate` with `raw: true`, CLI `run`
  without tools. The caller writes those prompts. (A literal `U+FDD0` is dropped from every prompt.)
- Replayed **assistant** content keeps the model's reasoning tags live (`<think>` / `</think>`, Gemma-4 channel tags) because
  templates parse them out of history (Qwen3: `content.split('</think>')`); every other spelling in assistant content is guarded.
- Encoder-only tokenizers (WordPiece, Unigram) are not on a chat path and are unchanged.
- Known limit: a spelling assembled across a content/template boundary (content ends `<|im_`, template literal starts `end|>`)
  is not detected; shipped templates emit whole spellings.

## Tool Calling Protocol

### Flow

1. Request includes `tools` definitions (name, description, parameter JSON schema).
2. Chat template formats tool definitions into prompt.
3. Model generates tool call JSON: `{"name": "func", "arguments": {...}}`.
4. **Constrained decoding** ensures valid JSON matching the tool schema.
5. Server detects tool call, returns `finish_reason: "tool_calls"`.
6. Client executes tool, sends result as `tool` role message.
7. Template formats result; model generates final response.

### IToolCallParser

```
IToolCallParser:
  TryParse(generatedText) → ToolCall[]?
  IsToolCallStart(text) → bool
```

Models signal tool calls differently:
- Special tokens (`<|tool_call|>`, `<|python_tag|>`)
- JSON patterns in output
- Model-specific formats

The parser is associated with the chat template — each template knows its model's tool calling convention.
