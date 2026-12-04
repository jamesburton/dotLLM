using DotLLM.Core.Models;

namespace DotLLM.Core.Lora;

/// <summary>
/// The ONE place a LoRA site's rank and scale are derived (#2171). The delta kernels and the DoRA norm pass (<c>g = m / ||W0 + s*B*A||</c>) must use the same
/// <c>s</c> and the same rank stride, or <c>g</c> normalises a different weight than the delta adds. Today both are adapter-wide (<c>rank</c>, <c>alpha / rank</c>);
/// rsLoRA (<c>alpha / sqrt(rank)</c>) and per-site ranks change THIS file only, and every caller already passes the site.
/// </summary>
public static class LoraAdapterMath
{
    /// <summary>Rank (the stride of the site's A and B factors).</summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="site">The site's factor pair.</param>
    public static int SiteRank(ILoraAdapter adapter, in LoraLayerWeights site) => adapter.RankFor(in site);

    /// <summary>The scale <c>s</c> applied to the site's delta <c>B*A</c> (and inside the DoRA norm).</summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="site">The site's factor pair.</param>
    public static float SiteScale(ILoraAdapter adapter, in LoraLayerWeights site) => adapter.ScaleFor(in site);

    /// <summary>Cache key for per-adapter DoRA state: changes whenever any site's <see cref="SiteScale"/> can (a <see cref="ScaledLoraAdapter"/> weight).</summary>
    /// <param name="adapter">The adapter.</param>
    public static int ScaleKey(ILoraAdapter adapter) => BitConverter.SingleToInt32Bits(adapter.Alpha / adapter.Rank);
}
