using System.Text.Json;
using System.Text.RegularExpressions;
using DotLLM.Core.Lora;
using DotLLM.Models.SafeTensors;

namespace DotLLM.Models.Architectures;

/// <summary>
/// The MODEL-level PEFT sites (#2173): <c>embed_tokens</c> (<c>lora_embedding_A/B</c>) and <c>lm_head</c> (an ordinary <c>lora_A/B</c> Linear), plus the explicit refusal of
/// <c>modules_to_save</c> / trainable-token weights (full replacement tensors, not LoRA).
/// </summary>
public static unsafe partial class PeftAdapterLoader
{
    /// <summary>
    /// The embedding module of every architecture dotLLM hosts, as peft names it (<c>base_model.model.</c> + the HF module path; peft stores an Embedding LoRA as two bare Parameters
    /// <c>lora_embedding_A/B</c>, so there is no <c>.weight</c> suffix; the converter's <c>replace(".lora_embedding_A", ".weight")</c> relies on that), optionally <c>.default</c>. Module paths, each
    /// taken from a real checkpoint header or HF modeling source (#2334, #2344):
    /// <list type="bullet">
    /// <item><c>model.embed_tokens</c> Llama / Qwen / Gemma / LFM2 / LFM3 (LFM3-1.7B <c>modeling_lfm3.py</c>), <c>model.language_model.embed_tokens</c> Qwen3.5 / Gemma 4 multimodal wrappers (unsloth gemma-4-E2B-it header),
    /// bare <c>embed_tokens</c> a Gemma 3 / Qwen3 tower saved on its own (embeddinggemma-300m, Qwen3-Embedding-0.6B headers);</item>
    /// <item><c>backbone.embeddings</c> Mamba / Mamba-3 / Nemotron-H (HF <c>MambaModel.embeddings</c>; the Mamba-3 reference spells it <c>backbone.embedding</c>);</item>
    /// <item><c>model.embedding</c> OVHcloud Olala (Olala-v1.0-mini-7A1B header: <c>model.embedding.weight</c>);</item>
    /// <item><c>model.llm.embed</c> Inkling 2 (Inkling-2-Mini safetensors index: <c>model.llm.embed.weight</c>);</item>
    /// <item><c>embeddings.word_embeddings</c> BERT-class encoders (bge / e5 / gte headers and nomic-embed-text-v2-moe), optionally behind <c>bert.</c> / <c>roberta.</c> / <c>0.auto_model.</c>.</item>
    /// </list>
    /// </summary>
    private const string EmbedModulePath = @"(?:(?:model\.)?(?:language_model\.)?embed_tokens|model\.embedding|backbone\.embeddings?|model\.llm\.embed|(?:(?:bert|roberta|xlm_roberta|0\.auto_model|auto_model|model)\.)?embeddings\.word_embeddings)";

    /// <summary>The model site a <c>lora_magnitude_vector</c> tensor belongs to (its module path is the prefix before the suffix at <paramref name="suffixIndex"/>), or null.</summary>
    private static string? TryModelSiteOfMagnitude(string name, int suffixIndex)
    {
        string module = name[..suffixIndex];
        if (EmbedModuleOnlyRegex.IsMatch(module)) return LoraAdapter.EmbedTokensSite;
        if (HeadModuleOnlyRegex.IsMatch(module)) return LoraAdapter.LmHeadSite;
        return null;
    }

    private static readonly Regex EmbedModuleOnlyRegex = new(@"^(?:base_model\.(?:model\.)?)?" + EmbedModulePath + "$", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex EmbedTokensPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?" + EmbedModulePath + @"\.lora_embedding_(?<which>A|B)(?:\.default)?$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>
    /// The LM head: <c>base_model.model.lm_head.lora_A.weight</c> (the head sits next to <c>model</c>, not under it; also in Olala, Mamba / Nemotron-H and LFM2/3), optionally behind a
    /// <c>language_model.</c> wrapper, and Inkling 2's <c>model.llm.unembed</c> (Inkling-2-Mini index: <c>model.llm.unembed.weight</c>).
    /// </summary>
    private const string HeadModulePath = @"(?:(?:model\.)?(?:language_model\.)?lm_head|model\.llm\.unembed)";

    private static readonly Regex HeadModuleOnlyRegex = new(@"^(?:base_model\.(?:model\.)?)?" + HeadModulePath + "$", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex LmHeadPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?" + HeadModulePath + @"\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>
    /// An Embedding-LoRA factor on ANY module (<c>lora_embedding_</c> exists only on <c>nn.Embedding</c>) that <see cref="EmbedTokensPathRegex"/> did not claim: Gemma 4's per-layer
    /// <c>embed_tokens_per_layer</c>, Olala's <c>value_embedding.N</c>, token-type / position embeddings. No dotLLM host has a hook for them, so they are refused by name.
    /// </summary>
    private static readonly Regex UnclaimedEmbeddingFactorRegex = new(@"\.lora_embedding_[AB]\b", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>A head-looking Linear factor (<c>lm_head</c> / <c>unembed</c> / <c>output_layer</c>) that <see cref="LmHeadPathRegex"/> did not claim.</summary>
    private static readonly Regex UnclaimedHeadFactorRegex = new(@"(?:^|\.)(?:lm_head|unembed|output_layer|embed_out)\.[A-Za-z_.]*lora_[AB]\b", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>
    /// The frozen BASE table peft writes next to an embedding / head LoRA of a transformers model (<c>save_embedding_layers="auto"</c> turns on when <c>embed_tokens</c> / <c>lm_head</c> is a
    /// target; measured with peft 0.18.1 on real Mamba / LFM2 / Qwen3 modules, scripts/lora/peft_model_site_names.py): <c>...embed_tokens.base_layer.weight</c> / <c>...lm_head.base_layer.weight</c>.
    /// It is the wrapped module's own (frozen) weight, not a trained replacement, so it is tolerated when its shape is the site's table shape (a resized vocabulary changes it and is refused).
    /// </summary>
    private static readonly Regex BaseTableCopyRegex = new(
        @"^(?:base_model\.(?:model\.)?)?(?<mod>" + EmbedModulePath + "|" + HeadModulePath + @")\.base_layer\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>A tensor that is a full replacement weight (saved by <c>modules_to_save</c>, or an unwrapped embedding / head), not a LoRA factor.</summary>
    private static readonly Regex FullReplacementPathRegex = new(
        @"(?:\.modules_to_save\.|(?:^|\.)(?:embed_tokens|lm_head|unembed|embedding|embeddings|embed|word_embeddings)(?:\.original_module|\.base_layer)?\.(?:weight|bias)$|\.trainable_tokens_(?:delta|original)\b)",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>
    /// Claims <paramref name="tensor"/> when it is an embedding / LM-head LoRA factor (routing it into <paramref name="pending"/> under
    /// <see cref="LoraAdapter.ModelLayerIndex"/>) and refuses a full replacement weight by name. Returns false for any other tensor.
    /// </summary>
    private static bool TryClaimModelSiteTensor(string adapterName, SafetensorsTensorDescriptor tensor,
                                                Dictionary<(int Layer, string Proj, LoraRegion Region), PendingPair> pending,
                                                List<SafetensorsTensorDescriptor> baseTableCopies)
    {
        string site, which;
        if (EmbedTokensPathRegex.Match(tensor.Name) is { Success: true } em)
        {
            site = LoraAdapter.EmbedTokensSite; which = em.Groups["which"].Value;
        }
        else if (LmHeadPathRegex.Match(tensor.Name) is { Success: true } lm)
        {
            site = LoraAdapter.LmHeadSite; which = lm.Groups["which"].Value;
        }
        else if (BaseTableCopyRegex.IsMatch(tensor.Name))
        {
            baseTableCopies.Add(tensor);   // checked against the site's table shape once the factors are known (RequireBaseTableCopiesMatch)
            return true;
        }
        else if (FullReplacementPathRegex.IsMatch(tensor.Name))
        {
            throw FullReplacementRefusal(adapterName, tensor.Name);
        }
        else if (UnclaimedEmbeddingFactorRegex.IsMatch(tensor.Name) || UnclaimedHeadFactorRegex.IsMatch(tensor.Name))
        {
            throw new NotSupportedException(
                $"PEFT adapter '{adapterName}' carries '{tensor.Name}', an embedding / head LoRA factor on a module dotLLM has no hook for (only the token embedding and the LM head are adaptable: "
                + "per-layer embeddings, value embeddings, position / token-type embeddings and any other output head are not). The adapter is refused rather than loaded without it.");
        }
        else
        {
            return false;
        }

        var key = (LoraAdapter.ModelLayerIndex, site, LoraRegion.Any);
        if (!pending.TryGetValue(key, out var pair)) pending[key] = pair = new PendingPair();
        if (which == "A")
        {
            if (pair.AAssigned) throw new InvalidDataException($"PEFT adapter has duplicate lora A entry for '{site}'.");
            pair.AAssigned = true; pair.ATensor = tensor;
        }
        else
        {
            if (pair.BAssigned) throw new InvalidDataException($"PEFT adapter has duplicate lora B entry for '{site}'.");
            pair.BAssigned = true; pair.BTensor = tensor;
        }
        return true;
    }

    /// <summary>
    /// Refuses a <c>base_layer.weight</c> copy whose shape is not its site's table shape, or that has no site at all (a replacement table, e.g. after a vocabulary resize, that the LoRA
    /// factors do not describe). The copy of a matching site is the frozen base table and is dropped on purpose (the host already holds it).
    /// </summary>
    private static void RequireBaseTableCopiesMatch(string adapterName, List<SafetensorsTensorDescriptor> copies,
                                                    Dictionary<(int Layer, string Proj, LoraRegion Region), PendingPair> pending)
    {
        foreach (var t in copies)
        {
            bool isHead = HeadBaseCopyRegex.IsMatch(t.Name);
            var key = (LoraAdapter.ModelLayerIndex, isHead ? LoraAdapter.LmHeadSite : LoraAdapter.EmbedTokensSite, LoraRegion.Any);
            bool ok = false;
            if (pending.TryGetValue(key, out var pair) && pair.AAssigned && pair.BAssigned && t.Shape.Length == 2)
            {
                // peft lora_A [r, in], lora_B [out, r]. Embedding: table [vocab, hidden] = [A.in, B.out]; head weight [vocab, hidden] = [B.out, A.in].
                int aIn = pair.ATensor.Shape[1], bOut = pair.BTensor.Shape[0];
                ok = isHead ? t.Shape[0] == bOut && t.Shape[1] == aIn : t.Shape[0] == aIn && t.Shape[1] == bOut;
            }
            if (!ok) throw FullReplacementRefusal(adapterName, t.Name);
        }
    }

    private static readonly Regex HeadBaseCopyRegex = new(@"(?:^|\.)(?:lm_head|unembed)\.base_layer\.weight$", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static NotSupportedException FullReplacementRefusal(string adapterName, string what)
        => new($"PEFT adapter '{adapterName}' carries full replacement weights ('{what}': modules_to_save / trainable tokens). These are not LoRA factors: dotLLM's runtime LoRA adds low-rank "
               + "deltas and never swaps a table. Supporting them would take an adapter-owned replacement of the embedding / LM-head table (a vocab x hidden tensor per adapter, selected per "
               + "request and resident next to the shared base table on every device); that is not implemented, so the adapter is refused rather than loaded without them.");

    /// <summary>Refuses an adapter_config.json that declares <c>modules_to_save</c> or <c>trainable_token_indices</c> (see <see cref="FullReplacementRefusal"/>).</summary>
    private static void RequireNoFullReplacementModules(string adapterName, string configPath)
    {
        using var stream = File.OpenRead(configPath);
        using var doc = JsonDocument.Parse(stream);
        foreach (string key in new[] { "modules_to_save", "trainable_token_indices" })
        {
            if (!doc.RootElement.TryGetProperty(key, out var v)) continue;
            bool declared = v.ValueKind switch
            {
                JsonValueKind.Array => v.GetArrayLength() > 0,
                JsonValueKind.Object => v.EnumerateObject().Any(),
                JsonValueKind.String => v.GetString()!.Length > 0,
                _ => false,
            };
            if (declared) throw FullReplacementRefusal(adapterName, $"adapter_config.json {key} = {v.GetRawText()}");
        }
    }
}
