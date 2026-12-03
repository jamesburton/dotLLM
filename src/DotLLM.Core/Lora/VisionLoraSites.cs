namespace DotLLM.Core.Lora;

/// <summary>
/// Site contract of vision-tower / projector LoRA (issue #2170, epic #2143). A vision factor pair is keyed by <c>(index, site)</c> where <c>site</c> is
/// the llama.cpp mmproj tensor name without the <c>v.blk.N.</c> prefix and <c>.weight</c> suffix: tower-block sites carry the block index, the patch
/// embedding and projector sites carry index 0. Vision entries live beside, never inside, the text entries of a <see cref="ILoraAdapter"/>
/// (<see cref="ILoraAdapter.EnumerateWeights"/> never returns them), so no text model can mis-validate them.
/// </summary>
public static class VisionLoraSites
{
    /// <summary>Patch embedding, first (or only) kernel, as a linear over the im2col row <c>[c][ky][kx]</c>.</summary>
    public const string PatchEmbd = "patch_embd";
    /// <summary>Patch embedding, second temporal kernel of Qwen3-VL (<c>v.patch_embd.weight.1</c>); a still image feeds both kernels the same frame.</summary>
    public const string PatchEmbd1 = "patch_embd.1";
    /// <summary>Fused QKV projection (Qwen3-VL).</summary>
    public const string AttnQkv = "attn_qkv";
    /// <summary>Separate Q projection (Inkling 2).</summary>
    public const string AttnQ = "attn_q";
    /// <summary>Separate K projection (Inkling 2).</summary>
    public const string AttnK = "attn_k";
    /// <summary>Separate V projection (Inkling 2).</summary>
    public const string AttnV = "attn_v";
    /// <summary>Attention output projection.</summary>
    public const string AttnOut = "attn_out";
    /// <summary>MLP up projection (fc1).</summary>
    public const string FfnUp = "ffn_up";
    /// <summary>MLP down projection (fc2).</summary>
    public const string FfnDown = "ffn_down";
    /// <summary>Projector layer <c>mm.0</c> (Qwen3-VL merger fc1).</summary>
    public const string Mm0 = "mm.0";
    /// <summary>Projector layer <c>mm.1</c> (Inkling 2 first layer).</summary>
    public const string Mm1 = "mm.1";
    /// <summary>Projector layer <c>mm.2</c> (last projector layer).</summary>
    public const string Mm2 = "mm.2";

    /// <summary>Sites keyed by tower block index.</summary>
    public static bool IsBlockSite(string site) => site is AttnQkv or AttnQ or AttnK or AttnV or AttnOut or FfnUp or FfnDown;

    /// <summary>Sites that exist once per tower (index 0): the patch embedding and the projector.</summary>
    public static bool IsSingletonSite(string site) => site is PatchEmbd or PatchEmbd1 or Mm0 or Mm1 or Mm2;

    /// <summary>True for every site name this contract defines.</summary>
    public static bool IsKnownSite(string site) => IsBlockSite(site) || IsSingletonSite(site);

    /// <summary>The mmproj tensor name (without <c>.weight</c>) of a site, for messages.</summary>
    public static string TensorName(int index, string site)
        => IsBlockSite(site) ? $"v.blk.{index}.{site}" : site == PatchEmbd1 ? "v.patch_embd.weight.1" : site == PatchEmbd ? "v.patch_embd" : site;

    /// <summary>True when <paramref name="adapter"/> carries at least one vision-tower / projector factor pair.</summary>
    public static bool HasVision(ILoraAdapter? adapter) => adapter is not null && adapter.EnumerateVisionWeights().Count > 0;

    /// <summary>
    /// True for an adapter with vision-tower / projector sites and no text site: it acts entirely through the image embeddings its encode produces, so the text
    /// graph runs without it (any image-input model accepts it, whether or not it applies text adapters).
    /// </summary>
    public static bool IsVisionOnly(ILoraAdapter? adapter) => HasVision(adapter) && adapter!.EnumerateWeights() is { Count: 0 };

    /// <summary>
    /// Identity of the vision computation under <paramref name="adapter"/>: null for the base tower (no adapter, or a text-only adapter, which does not
    /// change the image embeddings), else the adapter content digest plus its scale, so two adapters (or one adapter under two blend weights) never share
    /// an identity. Embeddings carry it and the engine compares it against the request's.
    /// </summary>
    public static string? IdentityOf(ILoraAdapter? adapter)
    {
        if (!HasVision(adapter)) return null;
        return DotLLM.Core.Identity.ModifierSetDigest.OfLora(adapter!) + "@"
            + (adapter!.Alpha / adapter.Rank).ToString("R", System.Globalization.CultureInfo.InvariantCulture);
    }

    /// <summary>
    /// Refuses, naming the site, every factor pair the tower has no linear for (wrong site name for this projector type, block index out of range) or whose
    /// shape differs from the base linear. <paramref name="dims"/> returns (in, out) of a site, or null when the tower has no such linear.
    /// </summary>
    public static void Validate(ILoraAdapter adapter, string tower, int blocks, Func<int, string, (int In, int Out)?> dims)
    {
        foreach (var (index, site, w) in adapter.EnumerateVisionWeights())
        {
            string name = VisionLoraSites.TensorName(index, site);
            if (VisionLoraSites.IsBlockSite(site) && index >= blocks)
                throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' targets {name}; the {tower} vision tower has {blocks} blocks.");
            var d = dims(index, site)
                ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' targets {name}, which is not a linear of the {tower} vision tower / projector.");
            if (w.InputDim != d.In || w.OutputDim != d.Out)
                throw new ArgumentException($"LoRA adapter '{adapter.Name}' {name} is {w.InputDim}x{w.OutputDim}; the base linear is {d.In}x{d.Out}.");
        }
    }

}
