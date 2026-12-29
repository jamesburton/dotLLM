namespace DotLLM.Core.Lora;

/// <summary>What a host does with the two MODEL-level LoRA sites (<see cref="LoraAdapter.EmbedTokensSite"/> / <see cref="LoraAdapter.LmHeadSite"/>).</summary>
/// <param name="Embedding">The host applies the embedding gather delta.</param>
/// <param name="Head">The host applies the LM-head delta.</param>
/// <param name="Dora">The host applies the DoRA per-output scale at the two sites (see <see cref="LoraModelSites.Require"/>).</param>
public readonly record struct ModelSiteSupport(bool Embedding, bool Head, bool Dora = false)
{
    /// <summary>A host with a token embedding and an LM head, no DoRA.</summary>
    public static readonly ModelSiteSupport Both = new(true, true);

    /// <summary>A host with a token embedding and an LM head that also applies the DoRA per-feature scale at both sites (#2333).</summary>
    public static readonly ModelSiteSupport BothWithDora = new(true, true, Dora: true);

    /// <summary>A host with a token embedding but no LM head (the embedding encoders, #2163).</summary>
    public static readonly ModelSiteSupport EmbeddingOnly = new(true, false);
}

/// <summary>
/// The one admission and lookup point of the MODEL-level LoRA sites (embedding and LM head, #2173 / #2332 / #2333 / #2334 / #2344), shared by every host on every device so the
/// refusal messages, the shape checks and the "no silent drop" rule are identical. A site is keyed <see cref="LoraAdapter.ModelLayerIndex"/> + its name; it belongs to no
/// transformer layer, so a host's per-layer validator must skip these entries (<see cref="IsModelSiteEntry"/>) and call <see cref="Require"/> once instead.
/// </summary>
public static class LoraModelSites
{
    /// <summary>True for an adapter entry that is one of the two model-level sites.</summary>
    /// <param name="layer">Entry layer index.</param>
    public static bool IsModelSiteEntry(int layer) => layer == LoraAdapter.ModelLayerIndex;

    /// <summary>The embedding site of <paramref name="adapter"/>, or null.</summary>
    /// <param name="adapter">The adapter (null yields null).</param>
    public static LoraLayerWeights? Embedding(ILoraAdapter? adapter)
        => adapter?.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite);

    /// <summary>The LM-head site of <paramref name="adapter"/>, or null.</summary>
    /// <param name="adapter">The adapter (null yields null).</param>
    public static LoraLayerWeights? Head(ILoraAdapter? adapter)
        => adapter?.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite);

    /// <summary>True when <paramref name="adapter"/> has ANY model-level entry (known or not). A host may guard <see cref="Require"/> with it to skip the base-config lookups for the common adapter without model sites.</summary>
    /// <param name="adapter">The adapter.</param>
    public static bool HasModelEntries(ILoraAdapter adapter)
    {
        if (adapter.EnumerateWeights() is not { } entries) return true;   // cannot tell: assume it does, so the host runs Require, which refuses an adapter it cannot enumerate (#2401)
        foreach (var e in entries) if (e.Layer == LoraAdapter.ModelLayerIndex) return true;
        return false;
    }

    /// <summary>True when <paramref name="adapter"/> carries either model-level site.</summary>
    /// <param name="adapter">The adapter (null yields false).</param>
    public static bool HasAny(ILoraAdapter? adapter) => Embedding(adapter) is not null || Head(adapter) is not null;

    /// <summary>
    /// Refuses, naming every offending site, a model-level entry this host cannot apply exactly: an unknown model-level name, a site the host has no hook for
    /// (<paramref name="support"/>), a factor shape that differs from <c>[vocab, hidden]</c> / <c>[hidden, vocab]</c>, a rank that is not positive, and a DoRA magnitude when the
    /// host does not apply it. Entries of other layers are ignored (the host's own validator owns them). A no-op for an adapter without model-level sites.
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="host">Host name for the message.</param>
    /// <param name="vocab">Vocabulary size of the base model.</param>
    /// <param name="hidden">Hidden size of the base model.</param>
    /// <param name="support">What the host applies.</param>
    /// <exception cref="LoraNotSupportedException">An entry cannot be applied.</exception>
    public static void Require(ILoraAdapter adapter, string host, int vocab, int hidden, ModelSiteSupport support)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}': {host} needs an enumerable adapter so its embedding / LM-head sites can be validated (#2401).");
        List<string>? bad = null;
        foreach (var (layer, proj, region, w) in entries)
        {
            if (layer != LoraAdapter.ModelLayerIndex) continue;
            string? why = null;
            if (region != LoraRegion.Any) why = "region-scoped";
            else if (proj == LoraAdapter.EmbedTokensSite)
            {
                if (!support.Embedding) why = "this model has no token-embedding hook";
                else if (w.InputDim != vocab || w.OutputDim != hidden) why = $"factor shape {w.InputDim}x{w.OutputDim} differs from the embedding table {vocab}x{hidden} (vocab x hidden)";
            }
            else if (proj == LoraAdapter.LmHeadSite)
            {
                if (!support.Head) why = "this model has no LM head";
                else if (w.InputDim != hidden || w.OutputDim != vocab) why = $"factor shape {w.InputDim}x{w.OutputDim} differs from the LM head {hidden}x{vocab} (hidden x vocab)";
            }
            else why = "unknown model-level site";
            if (why is null && adapter.RankFor(in w) <= 0) why = "rank must be positive";
            if (why is null && w.HasMagnitude && !support.Dora) why = "a DoRA magnitude vector (this host does not apply the DoRA scale at the model-level sites, it would run as plain LoRA)";
            if (why is not null) (bad ??= []).Add($"'{proj}' ({why})");
        }
        if (bad is not null)
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}': {host} cannot apply these model-level sites: {string.Join("; ", bad)}. The adapter is refused rather than loaded without them.");
    }
}
