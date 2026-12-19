using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// CPU-only guard (#2333, #2344): the shared per-layer validators skip the embedding / LM-head entries ONLY when the host passed a <see cref="ModelSiteSupport"/>, i.e. only when that host applies
/// the sites. A host that passes null (it does not apply them) must still refuse an adapter carrying only <c>embed_tokens</c> or only <c>lm_head</c>, by site name, never silently drop it.
/// </summary>
public sealed class ModelSiteValidatorsRefuseWhenNotAppliedTests
{
    private const int V = 40, H = 16;
    private static readonly Site Emb = MakeEmbedding(V, H, rank: 2, scale: 1f, seed: 1, amp: 0.1f);
    private static readonly Site Head = MakeHead(V, H, rank: 2, scale: 1f, seed: 2, amp: 0.1f);

    public static IEnumerable<object[]> Cases() =>
        new[] { "embed_tokens", "lm_head" }.SelectMany(site => new[] { "mamba3", "nemotron-h", "encoder" }.Select(v => new object[] { v, site }));

    private static void Run(string validator, ILoraAdapter ad, ModelSiteSupport? support)
    {
        switch (validator)
        {
            case "mamba3": Mamba3Lora.Validate(ad, "Mamba3", 2, _ => (H, H), support, V, H); break;
            case "nemotron-h": NemotronHLora.Validate(ad, "NemotronH", 2, (_, _) => (H, H), support, V, H); break;
            default: EncoderLoraAdmission.RequireAcceptable(ad, "Encoder", 2, (_, _) => (H, H), support, V, H); break;
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void AHostThatDoesNotApplyTheSites_RefusesThemByName(string validator, string site)
    {
        using var ad = ToAdapter("sites", 2, 2f, site == "embed_tokens" ? Emb : Head);
        var ex = Assert.Throws<LoraNotSupportedException>(() => Run(validator, ad, null));
        Assert.Contains(site, ex.Message, StringComparison.Ordinal);
    }

    /// <summary>Control (it must be able to disagree): the same adapter passes once the host declares it applies that site.</summary>
    [Theory]
    [InlineData("mamba3", "embed_tokens")]
    [InlineData("nemotron-h", "lm_head")]
    [InlineData("encoder", "embed_tokens")]
    public void AHostThatAppliesTheSite_Accepts(string validator, string site)
    {
        using var ad = ToAdapter("sites", 2, 2f, site == "embed_tokens" ? Emb : Head);
        var support = validator == "encoder" ? ModelSiteSupport.EmbeddingOnly : ModelSiteSupport.Both;
        Run(validator, ad, support);
    }
}
