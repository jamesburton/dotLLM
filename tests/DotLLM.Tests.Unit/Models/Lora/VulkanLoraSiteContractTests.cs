using System.Reflection;
using DotLLM.Core.Lora;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Device-free guard of the Vulkan LoRA uploader contract (#2215): the uploader never silently skips a site. Every adapter entry is staged, packed (routed experts, when the
/// host asks) or declared by the host as handled elsewhere; a region-scoped entry is refused naming the site and the host. Before #2215 the uploader filtered on a private
/// name allow-list and dropped everything else without a word (the Mamba-3 <c>in_proj</c> delta on #2182; <c>mlp.gate</c> before #2141).
/// <para>
/// Per host: every site name its admission accepts (<c>VulkanLoraSiteNames</c>, which admission asserts against) has a staged-or-declared disposition under the host's own
/// <c>LoraSiteContract</c>. <c>LoraNeverSilentlyDroppedTests.EveryVulkanLoraHost_DeclaresItsSiteContract</c> makes a new Vulkan host without these members fail.
/// </para>
/// </summary>
public sealed class VulkanLoraSiteContractTests
{
    private readonly ITestOutputHelper _out;
    public VulkanLoraSiteContractTests(ITestOutputHelper output) => _out = output;

    /// <summary>The Vulkan LoRA hosts on dev (the applier set of <c>LoraNeverSilentlyDroppedTests</c> restricted to DotLLM.Vulkan).</summary>
    public static IEnumerable<object[]> Hosts() =>
    [
        [typeof(VulkanTransformerModel)],
        [typeof(VulkanQwen3HybridDenseTransformerModel)],
        [typeof(VulkanQwen3MoeHybridTransformerModel)],
        [typeof(VulkanPipelineTransformerModel)],   // #2143: its stages are VulkanTransformerModels; it declares their set and contract
        [typeof(VulkanInkling2TransformerModel)],   // its own uploader (VulkanInkling2LoraAdapter); see Inkling2VulkanLoraTests.Uploader_StagesEveryAdmittedSite_NoNameFilter
    ];

    /// <summary>Reads a host's declared site names, name predicate and uploader contract (internal statics).</summary>
    internal static (string[] Names, Func<string, bool> IsName, VulkanLoraAdapter.SiteContract Contract) Declared(Type host)
    {
        const BindingFlags F = BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly;
        var names = host.GetField("VulkanLoraSiteNames", F)?.GetValue(null) as string[];
        var isName = host.GetMethod("IsVulkanLoraSiteName", F, [typeof(string)]);
        var contract = host.GetField("LoraSiteContract", F)?.GetValue(null) as VulkanLoraAdapter.SiteContract;
        Assert.True(names is { Length: > 0 } && isName is not null && contract is not null,
            $"{host.Name} must declare static VulkanLoraSiteNames, IsVulkanLoraSiteName(string) and LoraSiteContract (#2215)");
        return (names!, p => (bool)isName!.Invoke(null, [p])!, contract!);
    }

    /// <summary>The disposition check shared with <c>LoraNeverSilentlyDroppedTests</c>: every admitted name is staged, packed (only when the host packs) or declared.</summary>
    internal static List<string> Violations(Type host, Action<string>? log = null)
    {
        var (names, isName, contract) = Declared(host);
        var bad = new List<string>();
        foreach (string n in names)
        {
            if (!isName(n)) { bad.Add($"'{n}' is listed but IsVulkanLoraSiteName rejects it"); continue; }
            var d = VulkanLoraAdapter.DispositionOf(n, LoraRegion.Any, contract);
            log?.Invoke($"{host.Name}: '{n}' -> {d}");
            bool ok = d switch
            {
                VulkanLoraAdapter.SiteDisposition.Upload => true,
                VulkanLoraAdapter.SiteDisposition.PackedExperts => contract.PackExperts && n.StartsWith("mlp.experts.", StringComparison.Ordinal),
                VulkanLoraAdapter.SiteDisposition.HandledElsewhere => contract.HandledElsewhere is not null,
                _ => false,
            };
            if (!ok) bad.Add($"'{n}' -> {d}");
        }
        return bad;
    }

    [Theory]
    [MemberData(nameof(Hosts))]
    public void EveryAdmittedSite_IsStagedOrDeclared_NeverSkipped(Type host)
    {
        var bad = Violations(host, _out.WriteLine);
        Assert.True(bad.Count == 0, $"{host.Name}: admitted sites the uploader would not stage or declare: {string.Join(", ", bad)}");
    }

    /// <summary>
    /// The default contract stages any name, including names no host knew before. This is the red arm against the old allow-list: on dev before #2215
    /// <c>in_proj</c> (Mamba-3), <c>x_proj</c>, <c>w1</c> were silently skipped.
    /// </summary>
    [Theory]
    [InlineData("in_proj")]
    [InlineData("x_proj")]
    [InlineData("w1")]
    [InlineData("mlp.gate")]
    [InlineData("mlp.experts.3.down_proj")]
    public void DefaultContract_StagesEveryName_NoAllowList(string proj)
    {
        var contract = new VulkanLoraAdapter.SiteContract("test-host");
        Assert.Equal(VulkanLoraAdapter.SiteDisposition.Upload, VulkanLoraAdapter.DispositionOf(proj, LoraRegion.Any, contract));
    }

    [Fact]
    public void PackedAndDeclaredSites_AreOnlyWhatTheHostSaid()
    {
        var packed = new VulkanLoraAdapter.SiteContract("h", PackExperts: true);
        Assert.Equal(VulkanLoraAdapter.SiteDisposition.PackedExperts, VulkanLoraAdapter.DispositionOf("mlp.experts.7.up_proj", LoraRegion.Any, packed));
        Assert.Equal(VulkanLoraAdapter.SiteDisposition.Upload, VulkanLoraAdapter.DispositionOf("mlp.shared_expert.up_proj", LoraRegion.Any, packed));
        var elsewhere = new VulkanLoraAdapter.SiteContract("h", HandledElsewhere: p => p == "q_proj");
        Assert.Equal(VulkanLoraAdapter.SiteDisposition.HandledElsewhere, VulkanLoraAdapter.DispositionOf("q_proj", LoraRegion.Any, elsewhere));
        Assert.Equal(VulkanLoraAdapter.SiteDisposition.Upload, VulkanLoraAdapter.DispositionOf("k_proj", LoraRegion.Any, elsewhere));
    }

    /// <summary>
    /// A host whose forward reads routed experts only through the packed lookup (<c>VulkanLoraAdapter.GetExperts</c>) must ask for packing, or the uploader stages one pair per
    /// expert where nothing reads it and every expert delta is dropped. <see cref="VulkanTransformerModel"/> moved to the packed expert kernel in #2131 while #2215 declared its
    /// contract unpacked; the merge of the two is pinned here (the generic disposition check above accepts either value).
    /// </summary>
    [Theory]
    [InlineData(typeof(VulkanTransformerModel))]
    [InlineData(typeof(VulkanQwen3MoeHybridTransformerModel))]
    public void HostsThatReadPackedExperts_AskTheUploaderToPackThem(Type host)
    {
        var (_, isName, contract) = Declared(host);
        Assert.True(isName("mlp.experts.5.down_proj"));
        Assert.Equal(VulkanLoraAdapter.SiteDisposition.PackedExperts, VulkanLoraAdapter.DispositionOf("mlp.experts.5.down_proj", LoraRegion.Any, contract));
    }

    [Fact]
    public void RegionScopedEntry_IsRefused_NamingTheSiteAndTheHost()
    {
        var region = Enum.GetValues<LoraRegion>().First(r => r != LoraRegion.Any);
        var ex = Assert.Throws<LoraNotSupportedException>(() => VulkanLoraAdapter.DispositionOf("q_proj", region, new VulkanLoraAdapter.SiteContract("SomeVulkanHost")));
        Assert.Contains("q_proj", ex.Message);
        Assert.Contains("SomeVulkanHost", ex.Message);
    }
}
