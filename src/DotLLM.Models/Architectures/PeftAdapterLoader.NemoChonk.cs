using System.Text.RegularExpressions;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;

namespace DotLLM.Models.Architectures;

/// <summary>
/// PEFT adapters for Mistral 5 Nano (<c>nemochonk</c>, #2477). The checkpoint is in Mistral's consolidated format (llama.cpp <c>conversion/nemochonk.py</c>,
/// <c>is_mistral_format</c>), so a PEFT adapter trained on it names the checkpoint modules: <c>layers.K.attention.{wq,wk,wv,wo,wo_gate,w_decay,w_beta}</c>,
/// <c>layers.K.attention.indexer.{wq_b,wk,weights_proj}</c>, <c>layers.K.ffn.ffn.{w1,w2}</c>, <c>layers.K.{gate,routed_expert_down_proj,routed_expert_up_proj}</c>,
/// <c>layers.K.shared_experts.{w1,w2}</c> and <c>layers.K.experts.J.{w1,w2}</c> (the names gguf-py's tensor map and the converter accept). Two converter transforms
/// must be undone for the factors to line up with the GGUF base:
/// <list type="bullet">
/// <item>the checkpoint numbers the mixer and the FFN of a block as separate layers (the converter's <c>block_ids</c>: one entry per character of a block such as
/// <c>M-</c> or <c>*E</c>), so checkpoint layer K maps to GGUF block <c>block_ids[K]</c>; derived here from the base config (every block has a mixer, then an FFN
/// when it has a dense or expert FFN);</item>
/// <item>on SSM blocks the converter reorders <c>wk</c>, <c>wv</c> and <c>w_beta</c> rows update-major (<c>_reorder_updates</c>: <c>[heads, 3, X]</c> to
/// <c>[3, heads, X]</c>), so the same permutation is applied to the up factor's rows (and a DoRA magnitude) after loading.</item>
/// </list>
/// Derived from the converter and gguf-py's map (llama.cpp bbc3aab); no published nemochonk PEFT adapter existed to check against. Without a base config the
/// checkpoint layer numbering cannot be resolved, so these tensors are reported as unrecognised rather than guessed.
/// </summary>
public static unsafe partial class PeftAdapterLoader
{
    private static readonly Regex NemoChonkPathRegex = new(
        @"^(?:base_model\.(?:model\.)?)?(?:model\.)?layers\.(?<layer>\d+)\.(?<mod>attention\.(?:wq|wk|wv|wo|wo_gate|w_decay|w_beta|indexer\.(?:wq_b|wk|weights_proj))|ffn\.ffn\.w[12]|gate|routed_expert_down_proj|routed_expert_up_proj|shared_experts\.w[12]|experts\.(?<expert>\d+)\.w[12])\.lora_(?<which>A|B)(?:\.default)?\.weight$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>Checkpoint layer K of a nemochonk base: (GGUF block, true for the block's FFN / false for its mixer).</summary>
    internal static (int Block, bool Ffn)[] NemoChonkCheckpointLayers(ModelConfig config)
    {
        var n = config.NemoChonk ?? throw new ArgumentException("A nemochonk configuration is required.", nameof(config));
        var list = new List<(int, bool)>();
        for (int b = 0; b < n.TrunkLayers; b++)
        {
            list.Add((b, false));
            if (n.FfnLength[b] > 0 || n.ExpertFfLength[b] > 0) list.Add((b, true));
        }
        return [.. list];
    }

    /// <summary>The site of a checkpoint module (the <c>mod</c> group of <see cref="NemoChonkPathRegex"/>) and whether it belongs to the FFN half of a block.</summary>
    internal static (string Site, bool Ffn) NemoChonkSiteName(string mod)
    {
        if (mod.StartsWith("experts.", StringComparison.Ordinal))
        {
            int dot = mod.IndexOf('.', 8);
            string e = mod[8..dot];
            return (mod.EndsWith(".w1", StringComparison.Ordinal) ? NemoChonkLoraSites.ExpertUpPrefix + e : NemoChonkLoraSites.ExpertDownPrefix + e, true);
        }
        return mod switch
        {
            "attention.wq" => (NemoChonkLoraSites.AttnQ, false),
            "attention.wk" => (NemoChonkLoraSites.AttnK, false),
            "attention.wv" => (NemoChonkLoraSites.AttnV, false),
            "attention.wo" => (NemoChonkLoraSites.AttnOutput, false),
            "attention.wo_gate" => (NemoChonkLoraSites.AttnGate, false),
            "attention.w_decay" => (NemoChonkLoraSites.SsmAlpha, false),
            "attention.w_beta" => (NemoChonkLoraSites.SsmBeta, false),
            "attention.indexer.wq_b" => (NemoChonkLoraSites.IndexerQ, false),
            "attention.indexer.wk" => (NemoChonkLoraSites.IndexerK, false),
            "attention.indexer.weights_proj" => (NemoChonkLoraSites.IndexerProj, false),
            "ffn.ffn.w1" => (NemoChonkLoraSites.FfnUp, true),
            "ffn.ffn.w2" => (NemoChonkLoraSites.FfnDown, true),
            "gate" => (NemoChonkLoraSites.Router, true),
            "routed_expert_down_proj" => (NemoChonkLoraSites.LatentDown, true),
            "routed_expert_up_proj" => (NemoChonkLoraSites.LatentUp, true),
            "shared_experts.w1" => (NemoChonkLoraSites.SharedUp, true),
            "shared_experts.w2" => (NemoChonkLoraSites.SharedDown, true),
            _ => throw new ArgumentException($"Not a nemochonk module: {mod}", nameof(mod)),
        };
    }

    /// <summary>
    /// Maps a PEFT tensor of a nemochonk checkpoint to (GGUF block, site, A/B). Throws <see cref="InvalidDataException"/> when the checkpoint layer is past the trunk or
    /// is the wrong half of its block (a mixer module on an FFN layer or the reverse): the adapter was trained on a different layer pattern.
    /// </summary>
    internal static bool TryMapNemoChonk(string name, (int Block, bool Ffn)[] layers, out int block, out string site, out string which)
    {
        block = -1; site = ""; which = "";
        var m = NemoChonkPathRegex.Match(name);
        if (!m.Success) return false;
        int k = int.Parse(m.Groups["layer"].Value, System.Globalization.CultureInfo.InvariantCulture);
        var (s, ffn) = NemoChonkSiteName(m.Groups["mod"].Value);
        if ((uint)k >= (uint)layers.Length)
            throw new InvalidDataException($"PEFT tensor '{name}': checkpoint layer {k} is past the base model's {layers.Length} mixer / FFN layers (the nextn / MTP block is not loaded).");
        if (layers[k].Ffn != ffn)
            throw new InvalidDataException($"PEFT tensor '{name}': checkpoint layer {k} is block {layers[k].Block}'s {(layers[k].Ffn ? "FFN" : "mixer")}, not a {(ffn ? "FFN" : "mixer")} layer; the adapter was trained on a different layer pattern.");
        block = layers[k].Block; site = s; which = m.Groups["which"].Value;
        return true;
    }

    /// <summary>
    /// Applies the converter's <c>_reorder_updates</c> to the up factor (and DoRA magnitude) of every SSM-block <c>attn_k</c> / <c>attn_v</c> / <c>ssm_beta</c> site, so the
    /// factors use the GGUF row order: row <c>(h, u, x)</c> of the checkpoint (heads x 3 updates x X) moves to <c>(u, h, x)</c>.
    /// </summary>
    internal static void NemoChonkToGgufRowOrder(LoraAdapter adapter, ModelConfig config)
    {
        var n = config.NemoChonk ?? throw new ArgumentException("A nemochonk configuration is required.", nameof(config));
        int heads = n.SsmHeads, updates = NemoChonkConfig.HouseholderCount;
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights() ?? [])
        {
            if ((uint)layer >= (uint)n.TrunkLayers || !n.IsSsm(layer) || proj is not (NemoChonkLoraSites.AttnK or NemoChonkLoraSites.AttnV or NemoChonkLoraSites.SsmBeta)) continue;
            if (w.ATransposedHandle != 0)
                throw new InvalidOperationException($"LoRA layer {layer} '{proj}': the update reorder must run before a transposed A copy is built.");
            int elemBytes = w.ResolvedAWeightDType switch
            {
                LoraWeightDType.F32 => 4,
                LoraWeightDType.F16 or LoraWeightDType.BF16 => 2,
                var d => throw new NotSupportedException($"LoRA layer {layer} '{proj}': cannot reorder an up-projection stored as {d}."),
            };
            if (w.OutputDim % (heads * updates) != 0)
                throw new InvalidDataException($"LoRA layer {layer} '{proj}': {w.OutputDim} output rows do not split into {heads} heads x {updates} updates.");
            int x = w.OutputDim / (heads * updates);
            int rank = LoraAdapterMath.SiteRank(adapter, in w);
            ReorderUpdates((byte*)w.AHandle, heads, updates, x, (long)rank * elemBytes);
            if (w.HasMagnitude) ReorderUpdates((byte*)w.MagnitudeHandle, heads, updates, x, sizeof(float));
        }
    }

    /// <summary>In place: rows grouped <c>[heads][updates][x]</c> become <c>[updates][heads][x]</c> (torch <c>reshape(h, u, x, -1).transpose(0, 1)</c>).</summary>
    internal static void ReorderUpdates(byte* data, int heads, int updates, int x, long rowBytes)
    {
        long total = (long)heads * updates * x * rowBytes;
        var copy = new byte[total];
        new ReadOnlySpan<byte>(data, checked((int)total)).CopyTo(copy);
        fixed (byte* src = copy)
            for (int h = 0; h < heads; h++)
                for (int u = 0; u < updates; u++)
                {
                    long from = ((long)(h * updates + u) * x) * rowBytes, to = ((long)(u * heads + h) * x) * rowBytes;
                    Buffer.MemoryCopy(src + from, data + to, x * rowBytes, x * rowBytes);
                }
    }
}
