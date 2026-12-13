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
        [typeof(VulkanMamba3TransformerModel)],
        [typeof(VulkanPipelineTransformerModel)],   // #2143: its stages are VulkanTransformerModels; it declares their set and contract
        [typeof(VulkanQwen4ExpTransformerModel)],   // #2252: drives the Qwen3.5 core's delta kernels; admits the CPU model's contract plus the shared expert, router, gate and gated-residual sites
        [typeof(VulkanOlalaTransformerModel)],      // #2166: dense sites staged by name, routed experts ffn_{up,down}_exps.{j} packed (ExpertSiteNaming.Olala)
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
                VulkanLoraAdapter.SiteDisposition.PackedExperts => contract.PackExperts && VulkanLoraAdapter.IsExpertSite(n, contract.ExpertNaming),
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
        Assert.Equal(VulkanLoraAdapter.SiteDisposition.Upload, VulkanLoraAdapter.DispositionOf("mlp.experts.7.up_proj", LoraRegion.Any, new VulkanLoraAdapter.SiteContract("h")));
    }

    /// <summary>
    /// #2219: the contract holds plain values only, so contracts built per call compare equal and the upload cache (keyed on adapter, format and PackExperts) can never miss
    /// and re-upload. A delegate member (the removed <c>HandledElsewhere</c>) would compare by reference: a capturing lambda per forward re-uploads the factors until OOM.
    /// </summary>
    [Fact]
    public void SiteContract_HoldsPlainValuesOnly_SoPerCallContractsAreEqual()
    {
        var members = typeof(VulkanLoraAdapter.SiteContract).GetProperties(BindingFlags.Public | BindingFlags.Instance);
        var delegates = members.Where(p => typeof(Delegate).IsAssignableFrom(p.PropertyType)).Select(p => p.Name).ToArray();
        Assert.True(delegates.Length == 0, $"SiteContract has delegate members ({string.Join(", ", delegates)}): they break cache-key equality");
        Assert.Equal(new VulkanLoraAdapter.SiteContract("h", true), new VulkanLoraAdapter.SiteContract("h", true));
        Assert.Equal(new VulkanLoraAdapter.SiteContract("h", true).GetHashCode(), new VulkanLoraAdapter.SiteContract("h", true).GetHashCode());
        // The cache key ignores only the host label: two hosts' contracts with the same staging fields share one upload; PackExperts separates them.
        Assert.Equal(VulkanLoraAdapterCache.KeyOf(new("HostA", true)), VulkanLoraAdapterCache.KeyOf(new("HostB", true)));
        Assert.NotEqual(VulkanLoraAdapterCache.KeyOf(new("HostA", true)), VulkanLoraAdapterCache.KeyOf(new("HostA", false)));
    }

    /// <summary>
    /// #2219: the read-tracking seam itself, without a device. Reads are counted per key (own pairs by name, packed experts as <c>mlp.experts.*.{kind}</c>), an unread staged key
    /// is reported, the staged set survives <c>Dispose</c> (hosts dispose their cache with the model before the test looks: the first GPU run saw "staged nothing"), and a
    /// restart of the counters reports every key unread.
    /// </summary>
    [Fact]
    public void ReadTracking_CountsLookups_ReportsUnreadKeys_AndSurvivesDispose()
    {
        using var src = new LoraAdapter("t", rank: 2, alpha: 2f, targetModules: ["q_proj"]);
        var a = VulkanLoraAdapter.ForReadTrackingTest(src, [(0, "q_proj"), (1, "o_proj")], [(1, "up_proj")]);
        a.TrackReads();
        Assert.True(a.Has(1, "o_proj"));   // a path-selection probe (M1): never counts as a read
        Assert.False(a.Has(1, "q_proj"));
        Assert.Equal(3, a.UnreadKeys().Count);
        _ = a.Get(0, "q_proj");
        _ = a.GetExperts(1, "up_proj");
        Assert.Equal([(1, "o_proj")], a.UnreadKeys());
        _ = a.Get(1, "o_proj");
        Assert.Empty(a.UnreadKeys());
        Assert.Equal(1, a.Reads[(1, VulkanLoraAdapter.PackedKeyPrefix + "up_proj")]);

        a.Dispose();
        Assert.Equal(3, a.StagedKeys.Count());
        Assert.Empty(a.UnreadKeys());
        a.TrackReads();
        Assert.Equal(3, a.UnreadKeys().Count);

        // Without tracking, Dispose keeps no snapshot (production pays nothing).
        var b2 = VulkanLoraAdapter.ForReadTrackingTest(src, [(0, "q_proj")], []);
        b2.Dispose();
        Assert.Empty(b2.StagedKeys);
    }

    /// <summary>
    /// #2219 (L4): the Qwen3.5 dense hybrid's per-site admission refuses with a typed <see cref="LoraNotSupportedException"/> naming the site, device-free. Before #2219 the
    /// same refusals were <c>NotSupportedException</c> / <c>ArgumentException</c>, which the server did not map to a 400 with the LoRA code. Two layers: 0 Gated DeltaNet, 1 full
    /// attention, hidden 8.
    /// </summary>
    [Theory]
    [InlineData(5, "q_proj", 8, 16, "layer 5")]                 // layer outside the model
    [InlineData(0, "q_proj", 8, 16, "'q_proj'")]                // attention site on a Gated DeltaNet layer
    [InlineData(1, "in_proj_qkv", 8, 24, "'in_proj_qkv'")]      // GDN site on an attention layer
    [InlineData(0, "not_a_site", 8, 8, "'not_a_site'")]         // unknown site
    [InlineData(1, "o_proj", 8, 9, "o_proj")]                   // wrong factor shape
    public void HybridDense_SiteRefusals_AreTypedAndNameTheSite(int layer, string proj, int inDim, int outDim, string named)
    {
        using var ad = new LoraAdapter("bad", rank: 2, alpha: 2f, targetModules: [proj]);
        ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)outDim * 2), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
        DotLLM.Core.Models.HybridLayerKind[] kinds = [DotLLM.Core.Models.HybridLayerKind.GatedDeltaNet, DotLLM.Core.Models.HybridLayerKind.Attention];
        (int, int)? Shape(int l, string p, bool gdn) => p switch
        {
            "in_proj_qkv" when gdn => (8, 24),
            "q_proj" when !gdn => (8, 16),
            "o_proj" when !gdn => (16, 8),
            _ => null,
        };
        var ex = Assert.Throws<LoraNotSupportedException>(() => VulkanQwen3HybridDenseTransformerModel.ValidateLoraSites(ad, kinds, Shape));
        _out.WriteLine(ex.Message);
        Assert.Contains(named, ex.Message);

        // And a valid site of each kind is admitted (the refusals are not blanket).
        using var ok = new LoraAdapter("ok", rank: 2, alpha: 2f, targetModules: ["in_proj_qkv", "q_proj"]);
        ok.AddLayerWeights(0, "in_proj_qkv", new LoraLayerWeights(LoraAdapter.AllocAligned(24L * 2), LoraAdapter.AllocAligned(2L * 8), 8, 24));
        ok.AddLayerWeights(1, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(16L * 2), LoraAdapter.AllocAligned(2L * 8), 8, 16));
        VulkanQwen3HybridDenseTransformerModel.ValidateLoraSites(ok, kinds, Shape);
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
