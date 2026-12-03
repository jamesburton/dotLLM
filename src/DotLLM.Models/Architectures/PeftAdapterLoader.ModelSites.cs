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
    /// <c>base_model.model.model.embed_tokens.lora_embedding_A</c> (peft stores an Embedding LoRA as two bare Parameters, so there is no <c>.weight</c> suffix; the converter's
    /// <c>replace(".lora_embedding_A", ".weight")</c> relies on that), optionally <c>.default</c> and <c>language_model.</c> (Qwen3.5 / Gemma multimodal wrappers).
    /// </summary>
    private static readonly Regex EmbedTokensPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?model\.(?:language_model\.)?embed_tokens\.lora_embedding_(?<which>A|B)(?:\.default)?$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary><c>base_model.model.lm_head.lora_A.weight</c> (the head sits next to <c>model</c>, not under it), optionally behind a <c>language_model.</c> wrapper.</summary>
    private static readonly Regex LmHeadPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?(?:model\.)?(?:language_model\.)?lm_head\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>A tensor that is a full replacement weight (saved by <c>modules_to_save</c>, or an unwrapped embedding / head), not a LoRA factor.</summary>
    private static readonly Regex FullReplacementPathRegex = new(
        @"(?:\.modules_to_save\.|(?:embed_tokens|lm_head)(?:\.original_module|\.base_layer)?\.(?:weight|bias)$|\.trainable_tokens_(?:delta|original)\b)",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>
    /// Claims <paramref name="tensor"/> when it is an embedding / LM-head LoRA factor (routing it into <paramref name="pending"/> under
    /// <see cref="LoraAdapter.ModelLayerIndex"/>) and refuses a full replacement weight by name. Returns false for any other tensor.
    /// </summary>
    private static bool TryClaimModelSiteTensor(string adapterName, SafetensorsTensorDescriptor tensor,
                                                Dictionary<(int Layer, string Proj, LoraRegion Region), PendingPair> pending)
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
        else if (FullReplacementPathRegex.IsMatch(tensor.Name))
        {
            throw FullReplacementRefusal(adapterName, tensor.Name);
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
