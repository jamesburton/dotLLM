using DotLLM.Tokenizers.Bpe;

namespace DotLLM.Models.Gguf;

/// <summary>
/// Creates a <see cref="BpeTokenizer"/> from the tokenizer metadata embedded in a GGUF file.
/// Reads the <c>tokenizer.ggml.*</c> metadata keys and dispatches to the appropriate
/// tokenizer variant (SentencePiece for <c>"llama"</c>/<c>"mistral"</c>,
/// tiktoken for <c>"gpt2"</c>/<c>"llama3"</c>, SPM-style merge-ranked BPE for
/// <c>"gemma4"</c>).
/// </summary>
public static class GgufBpeTokenizerFactory
{
    /// <summary>
    /// Loads a <see cref="BpeTokenizer"/> from the given GGUF metadata.
    /// </summary>
    /// <param name="metadata">Metadata parsed from a GGUF file.</param>
    /// <returns>A fully configured <see cref="BpeTokenizer"/>.</returns>
    /// <exception cref="KeyNotFoundException">Required metadata key is absent.</exception>
    public static BpeTokenizer Load(GgufMetadata metadata)
    {
        string model = metadata.GetStringOrDefault("tokenizer.ggml.model", "llama");
        if (model is "bert" or "t5")
            throw new NotSupportedException(
                $"This GGUF carries a {(model == "bert" ? "BERT WordPiece" : "SentencePiece Unigram")} vocabulary (tokenizer.ggml.model = \"{model}\"), which is "
                + "not a BpeTokenizer. Load it with GgufTokenizerFactory.Load (returns an ITokenizer).");
        string[] tokens = metadata.GetStringArray("tokenizer.ggml.tokens");

        int[]? tokenTypes = metadata.ContainsKey("tokenizer.ggml.token_type")
            ? metadata.GetInt32Array("tokenizer.ggml.token_type")
            : null;

        int bosId = (int)metadata.GetUInt32OrDefault("tokenizer.ggml.bos_token_id", 1u);
        int eosId = (int)metadata.GetUInt32OrDefault("tokenizer.ggml.eos_token_id", 2u);

        var tokenizer = LoadByModel(metadata, model, tokens, tokenTypes, bosId, eosId);

        // llama.cpp stops on eot / eom as well as eos (#797): GLM-4.x ends a turn with <|user|> (eot) and a
        // tool call with <|observation|> (eom), neither of which is the declared eos (<|endoftext|>).
        var extra = new List<int>(4);
        void AddEog(int id)
        {
            if (id >= 0 && id < tokens.Length && id != eosId && !extra.Contains(id))
                extra.Add(id);
        }

        foreach (string key in new[] { "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id" })
        {
            if (metadata.ContainsKey(key))
                AddEog((int)metadata.GetUInt32OrDefault(key, uint.MaxValue));
        }

        // Explicit EOG list (Flint ships four: <|endoftext|>, <|user|>, <|observation|>, ...).
        foreach (int id in GgufModelConfigExtractor.GetIntArrayOrEmpty(metadata, "tokenizer.ggml.eog_token_ids"))
            AddEog(id);

        // llama.cpp (llama-vocab.cpp) also forces <|user|> / <|observation|> as EOG for pre-type "flint".
        if (metadata.GetStringOrDefault("tokenizer.ggml.pre", "") == "flint")
        {
            for (int i = 0; i < tokens.Length; i++)
            {
                if (tokens[i] is "<|user|>" or "<|observation|>")
                    AddEog(i);
            }
        }

        // Ripple (ricursive, #1643): HF eos_token_id = [<|im_end|> 100265, <|endoftext|> 100257]. The GGUFs declare eos = <|im_end|> (and
        // AtomicChat eot = the same id), so <|endoftext|> would never stop generation; llama.cpp's vocab loader marks both texts EOG.
        // (EndOfGenerationTokens.Resolve now adds <|endoftext|> for every vocabulary too, #2229; this explicit list stays so the file-declared ids are
        // complete without a vocabulary scan.)
        string archName = metadata.GetStringOrDefault("general.architecture", "");
        if (archName == "ricursive")
        {
            for (int i = 0; i < tokens.Length; i++)
            {
                if (tokens[i] is "<|im_end|>" or "<|endoftext|>")
                    AddEog(i);
            }
        }

        // Inkling 2 (#2511): <|end_message|> closes a plain answer but the GGUF declares only <|content_model_end_sampling|> as eos/eot.
        if (archName is "inkling2" or "inkling2_loop")
        {
            int em = Array.IndexOf(tokens, DotLLM.Models.Neutrino2.Inkling2StopTokens.EndMessage);
            AddEog(em);
        }

        tokenizer.ExtraEndOfGenerationTokenIds = extra.ToArray();

        // Gemma 1 / CodeGemma / Gemma 2 are untrained-without-BOS: every consumer that calls
        // Encode() on a plain prompt (run, bench, server completions) would otherwise feed a
        // BOS-less stream and get garbage (Gemma 4 included: #784). Scoped to those architectures on purpose — the other
        // SPM/BPE models keep the historical BOS-agnostic Encode (their chat templates carry BOS).
        string arch = archName;
        // Ripple (#1643): resolved explicitly so a plain Encode() can never prepend BOS (the resolver forces false without a key).
        // Nemotron-H / Nemotron-H-MoE (#2432): Cascade-3's template carries no BOS but its GGUF says add_bos_token = true (tekken), so llama.cpp
        // prepends <s> to every rendered prompt; Lightning declares false, and a template that already starts with <s> is deduplicated by Encode.
        if (arch is "gemma" or "gemma2" or "gemma3" or "gemma4" or "gemma-embedding" or "ricursive" or "nemotron_h" or "nemotron_h_moe" or "nemochonk")
            tokenizer.AddBosToken = GgufAddBosResolver.Resolve(metadata);
        // EmbeddingGemma frames every text as <bos> ... <eos> (sentence-transformers tokenizer template; llama.cpp add_eos_token).
        if (arch == "gemma-embedding")
            tokenizer.AddEosToken = metadata.GetBoolOrDefault("tokenizer.ggml.add_eos_token", true);

        return tokenizer;
    }

    private static BpeTokenizer LoadByModel(
        GgufMetadata metadata, string model, string[] tokens, int[]? tokenTypes, int bosId, int eosId)
    {
        return model switch
        {
            "gpt2" or "llama3" => LoadTiktoken(metadata, tokens, tokenTypes, bosId, eosId),
            // gemma-4 GGUFs carry merge-ranked BPE (llama.cpp LLAMA_VOCAB_PRE_TYPE_GEMMA4:
            // spaces escaped to ▁, newline-only pre-split, raw UTF-8). Files without a
            // merge table keep the historical SentencePiece longest-match fallback.
            "gemma4" when metadata.ContainsKey("tokenizer.ggml.merges") =>
                LoadGemma4(metadata, tokens, tokenTypes, bosId, eosId),
            _ => LoadSentencePiece(metadata, tokens, tokenTypes, bosId, eosId),
        };
    }

    private static BpeTokenizer LoadGemma4(
        GgufMetadata metadata, string[] tokens, int[]? tokenTypes, int bosId, int eosId)
    {
        string[] merges = metadata.GetStringArray("tokenizer.ggml.merges");
        return BpeTokenizer.CreateGemma4(tokens, merges, tokenTypes, bosId, eosId);
    }

    private static BpeTokenizer LoadSentencePiece(
        GgufMetadata metadata, string[] tokens, int[]? tokenTypes, int bosId, int eosId)
    {
        float[] scores = metadata.ContainsKey("tokenizer.ggml.scores")
            ? metadata.GetFloat32Array("tokenizer.ggml.scores")
            : new float[tokens.Length];

        // tokenizer.ggml.add_space_prefix: SentencePiece defaults to prepending ▁
        // to text that doesn't start with a space; gemma4 (and some Llama
        // derivatives) explicitly disable it — "The" must encode to the bare 'The'
        // token, not '▁The'. Absent key keeps the historical default (true).
        bool addSpacePrefix = metadata.GetBoolOrDefault("tokenizer.ggml.add_space_prefix", true);

        return BpeTokenizer.CreateSentencePiece(tokens, scores, tokenTypes, bosId, eosId, addSpacePrefix);
    }

    private static BpeTokenizer LoadTiktoken(
        GgufMetadata metadata, string[] tokens, int[]? tokenTypes, int bosId, int eosId)
    {
        string[] merges = metadata.ContainsKey("tokenizer.ggml.merges")
            ? metadata.GetStringArray("tokenizer.ggml.merges")
            : [];

        string preType = metadata.GetStringOrDefault("tokenizer.ggml.pre");
        string? pre = preType.Length > 0 ? preType : null;

        return BpeTokenizer.CreateTiktoken(tokens, merges, tokenTypes, bosId, eosId, pre);
    }
}
