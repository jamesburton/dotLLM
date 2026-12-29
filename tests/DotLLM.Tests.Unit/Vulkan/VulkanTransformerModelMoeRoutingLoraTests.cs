using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Vulkan;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.DenseMoeLoraFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Router (<c>mlp.gate</c>), shared-expert gate vector (<c>mlp.shared_expert_gate</c>), single shared expert and routed-expert LoRA on the dense Vulkan MoE host
/// (<see cref="VulkanTransformerModel"/>: Mixtral / Qwen-MoE / OLMoE / gpt-oss, <c>RecordMoeLayer</c>, #2143): the Vulkan mirror of <c>TransformerModelMoeRoutingLoraTests</c>.
/// The router delta joins the raw logits before the router bias / softmax / top-k (it can change the selected experts), the gate-vector delta joins the gate logit before the sigmoid,
/// the shared projection deltas join their projections (down before the sigmoid gate scales it).
/// <para>
/// Oracle: the adapter MERGED into the F32 tensors of an identical model (a second safetensors file). A router adapter can move the routing, so every comparison first asserts the hook model
/// and the merged model selected the SAME experts at every (MoE layer, call) through <see cref="VulkanTransformerModel.RoutingTap"/>, and a separate test asserts the router adapter really
/// flips selections against the base. The dense host uploads F32 factors, so no F16 narrowing is needed. Second oracle: the CPU hook on the same adapter.
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanTransformerModelMoeRoutingLoraTests : IDisposable
{
    private const float MergeTol = 1e-3f, EffectFrac = 0.01f, MutantFrac = 0.05f, EffectMin = 2e-3f, CpuAbs = 5e-3f, CpuRel = 1e-3f;
    private const float GateAmp = 0.6f;
    internal static float RouterAmp => 0.6f * RouterScale;   // router logits scale with RouterScale, so the router adapter does too (the flip precondition keeps its meaning)
    private static readonly int[] Tok = [3, 1, 4, 2, 6, 9], Pos = [0, 1, 2, 3, 4, 5];

    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-vkdensemoe-lora-{Guid.NewGuid():N}");

    public VulkanTransformerModelMoeRoutingLoraTests() => Directory.CreateDirectory(_scratch);

    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    private sealed record Run(float[] Logits, List<int[]> Sel, Dictionary<string, int> Hits);

    private static float[] Copy(ITensor t)
    {
        int n = checked(t.Shape[0] * t.Shape[1]);
        var a = new float[n];
        new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(a);
        return a;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    private static int SelectionDiffs(List<int[]> a, List<int[]> b)
    {
        Assert.Equal(a.Count, b.Count);
        int diffs = 0;
        for (int c = 0; c < a.Count; c++)
        {
            Assert.Equal(a[c].Length, b[c].Length);
            for (int t = 0; t < a[c].Length; t += Fx.TopK)
                if (!a[c].AsSpan(t, Fx.TopK).ToArray().Order().SequenceEqual(b[c].AsSpan(t, Fx.TopK).ToArray().Order())) diffs++;
        }
        return diffs;
    }

    private Run Gpu(Fx fx, string spv, ILoraAdapter? adapter, bool withKv = false, bool decode = false, Action<VulkanTransformerModel>? configure = null)
    {
        string path = Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.safetensors");
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, fx.Config, spv);
        configure?.Invoke(m);
        var sel = new List<int[]>();
        var hits = new Dictionary<string, int>();
        m.RoutingTap = (layer, picked) => sel.Add(picked);
        m.LoraSiteHits = hits;
        using var kv = withKv ? m.CreateKvCache(Fx.MaxSeqLen) : null;
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = Copy(p);
        if (decode)
        {
            using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);   // the single-token routes of every MoE layer
            r = r.Concat(Copy(d)).ToArray();
        }
        return new Run(r, sel, hits);
    }

    private float[] Cpu(Fx fx, ILoraAdapter? adapter)
    {
        string path = Path.Combine(_scratch, $"c-{Guid.NewGuid():N}.safetensors");
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var m = TransformerModel.LoadFromSafetensors(sf, fx.Config);
        using ITensor p = m.Forward(Tok, Pos, -1, null, adapter);
        var all = Copy(p);
        Assert.Equal(Tok.Length * Fx.Vocab, all.Length);   // CPU hosts return ALL prompt rows ([tokens, vocab]); GPU hosts the last row only
        return all[^Fx.Vocab..];
    }

    private Run Base(string spv, bool shared = true, bool norm = true, bool withKv = false, bool decode = false) => Gpu(Mk(shared, norm), spv, null, withKv, decode);
    private Run Merged(ILoraAdapter ad, string spv, bool shared = true, bool norm = true, bool withKv = false, bool decode = false) { var fx = Mk(shared, norm); fx.Merge(ad); return Gpu(fx, spv, null, withKv, decode); }
    private Run Adapted(ILoraAdapter ad, string spv, bool shared = true, bool norm = true, bool withKv = false, bool decode = false, Action<VulkanTransformerModel>? configure = null)
        => Gpu(Mk(shared, norm), spv, ad, withKv, decode, configure);

    /// <summary>Fixture seed and router scale, picked by the CPU scan in <c>VulkanDenseMoeFixtureMarginTests</c> (smallest router top-k gap over every scenario, base / adapter / merged, at least 0.1).</summary>
    internal const int Seed = 5;
    internal const float RouterScale = 2f;

    /// <summary>The fixture every test of this class (and the CPU guard) uses.</summary>
    internal static Fx Mk(bool shared = true, bool norm = true, int sharedExperts = 1) => Fx.Build(Seed, shared, norm, RouterScale, sharedExperts);

    internal static float AmpOf(string site) => site == Fx.RouterSite ? RouterAmp : site == Fx.SharedGateVectorSite ? GateAmp : 0.3f;

    /// <summary>The mutant cases: (mutant, site-or-prefix). A prefix ending in '.' adapts every site under it.</summary>
    public static IEnumerable<object[]> MutantRows() =>
    [
        ["SkipRouting", "mlp.gate"], ["SkipRouting", "mlp.shared_expert_gate"], ["RouterAfterTopk", "mlp.gate"], ["SharedGateAfterSigmoid", "mlp.shared_expert_gate"],
        ["WrongLayer", "mlp.gate"], ["WrongLayer", "mlp.shared_expert_gate"], ["WrongLayer", "mlp.shared_expert.up_proj"], ["SkipShared", "mlp.shared_expert.gate_proj"],
        ["SharedDownAfterGate", "mlp.shared_expert.down_proj"], ["SwapSharedGateUp", "mlp.shared_expert.gate_proj"],
        ["SkipExperts", "mlp.experts."], ["WrongExpert", "mlp.experts."], ["WrongLayer", "mlp.experts."],
    ];

    /// <summary>The adapter of a mutant case (rank 3, alpha 6, every layer).</summary>
    internal static LoraAdapter MutantAdapter(string site)
        => Fx.BuildAdapter("mut", Fx.AllSites(filter: p => p == site || (site.EndsWith('.') && p.StartsWith(site, StringComparison.Ordinal))), rank: 3, alpha: 6f, amplitude: site.EndsWith('.') ? 0.4f : AmpOf(site));

    /// <summary>Every merged-oracle scenario of the router / shared / expert suites that the CPU guard measures: (name, adapter, shared, normTopK, decode, sharedExperts).</summary>
    internal static IEnumerable<(string Name, Func<LoraAdapter> Make, bool Shared, bool Norm, bool Decode, int SharedExperts, bool CrossHost)> Scenarios()
    {
        foreach (var row in RoutingCases())
        {
            int l = (int)row[0]; string site = (string)row[1];
            yield return ($"single {l} {site}", () => Fx.BuildAdapter($"r-{l}-{site}", [(l, site)], rank: 3, alpha: 6f, amplitude: AmpOf(site)), true, true, false, 1, false);
        }
        foreach (var (shared, norm) in new[] { (true, false), (false, true), (false, false) })
            yield return ($"router shared={shared} norm={norm}", () => Fx.BuildAdapter("router", Fx.RouterSites(), rank: 2, alpha: 4f, amplitude: RouterAmp), shared, norm, false, 1, false);
        yield return ("router flips", () => Fx.BuildAdapter("routers", Fx.RouterSites(), rank: 3, alpha: 6f, amplitude: RouterAmp), true, true, false, 1, false);
        yield return ("sparse experts", () => Fx.BuildAdapter("experts", SparseExpertSites, rank: 3, alpha: 6f, amplitude: 0.4f), true, true, false, 1, false);
        yield return ("all sites (also run CPU vs Vulkan)", () => Fx.BuildAdapter("all", Fx.AllSites(), rank: 2, alpha: 4f, amplitude: 0.12f), true, true, false, 1, true);
        yield return ("all sites + kv decode", () => Fx.BuildAdapter("all", Fx.AllSites(), rank: 2, alpha: 4f, amplitude: 0.12f), true, true, true, 1, false);
        foreach (string site in new[] { "mlp.gate", "mlp.shared_expert_gate", "mlp.shared_expert.down_proj" })
            yield return ($"two layers {site}", () => Fx.BuildAdapter("a", [(0, site), (1, site)], 3, 6f, amplitude: 0.5f), true, true, false, 1, false);
        foreach (bool indexed in new[] { false, true })
            foreach (string site in new[] { Fx.FusedGate, Fx.FusedUp, Fx.FusedDown, "all" })
            {
                int n = indexed ? 2 : 1;
                var sites = (site == "all" ? new[] { Fx.FusedGate, Fx.FusedUp, Fx.FusedDown } : [site]).SelectMany(p => Enumerable.Range(0, Fx.NumLayers).Where(l => site == "all" || l == 1).Select(l => (l, p))).ToList();
                yield return ($"plural indexed={indexed} {site}", () => Fx.BuildAdapter("plural", sites, rank: 3, alpha: 6f, amplitude: 0.3f, sharedExperts: n), true, true, false, n, false);
            }
    }

    /// <summary>Sparse, out-of-order expert sites; each named expert is routed to for >= 2 tokens of its layer at (<see cref="Seed"/>, <see cref="RouterScale"/>) (asserted by the CPU guard).</summary>
    internal static readonly (int, string)[] SparseExpertSites =
    [
        (2, "mlp.experts.5.gate_proj"), (2, "mlp.experts.1.up_proj"), (2, "mlp.experts.4.down_proj"),
        (0, "mlp.experts.5.down_proj"), (0, "mlp.experts.4.gate_proj"),
        (3, "mlp.experts.0.up_proj"), (3, "mlp.experts.4.up_proj"), (3, "mlp.experts.4.down_proj"),
        (1, "mlp.experts.1.gate_proj"),
    ];

    public static IEnumerable<object[]> RoutingCases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            yield return [l, Fx.RouterSite];
            yield return [l, Fx.SharedGateVectorSite];
            yield return [l, "mlp.shared_expert.gate_proj"];
            yield return [l, "mlp.shared_expert.up_proj"];
            yield return [l, "mlp.shared_expert.down_proj"];
        }
    }

    /// <summary>One routing / shared site on one layer, alone: hook == merged weights with IDENTICAL selections, the hook reached the site, and the adapter visibly moves the logits.</summary>
    [SkippableTheory]
    [MemberData(nameof(RoutingCases))]
    public void SingleSite_MatchesMergedWeights_WithTheSameRouting(int layer, string site)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var b = Base(spv);
        using var adapter = Fx.BuildAdapter($"r-{layer}-{site}", [(layer, site)], rank: 3, alpha: 6f, amplitude: AmpOf(site));
        var merged = Merged(adapter, spv);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"layer {layer} '{site}': the adapter barely moves the merged logits ({effect:E2}); parity would be vacuous.");
        var hooked = Adapted(adapter, spv);
        Assert.True(hooked.Hits.GetValueOrDefault(site) >= 1, $"the Vulkan hook never reached '{site}'");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        float diff = MaxDiff(merged.Logits, hooked.Logits);
        Assert.True(diff < MergeTol + EffectFrac * effect, $"layer {layer} '{site}': hook differs from merged weights by {diff:E2} (effect {effect:E2}).");
    }

    /// <summary>The router also works with the raw-softmax gating (no top-k renormalisation) and with no shared expert at all (Mixtral / OLMoE shape).</summary>
    [SkippableTheory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void Router_MatchesMergedWeights_AcrossGatingVariants(bool shared, bool norm)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var b = Base(spv, shared, norm);
        using var adapter = Fx.BuildAdapter("router", Fx.RouterSites(), rank: 2, alpha: 4f, amplitude: RouterAmp);
        var merged = Merged(adapter, spv, shared, norm);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"the adapter barely moves the merged logits (effect {effect:E2} <= {EffectMin:E0}): the case is not live");
        var hooked = Adapted(adapter, spv, shared, norm);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(MaxDiff(merged.Logits, hooked.Logits) < MergeTol + EffectFrac * effect, $"shared={shared} norm={norm}: {MaxDiff(merged.Logits, hooked.Logits):E2}");
    }

    /// <summary>Sparse, out-of-order routed-expert subsets (slot != index) on several layers: only the targeted experts change, each by ITS OWN factors.</summary>
    [SkippableFact]
    public void SparseOutOfOrderExpertSubsets_MatchMergedWeights()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var sites = SparseExpertSites;
        using var adapter = Fx.BuildAdapter("experts", sites, rank: 3, alpha: 6f, amplitude: 0.4f);
        var b = Base(spv); var merged = Merged(adapter, spv); var hooked = Adapted(adapter, spv);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, "expert adapter barely visible");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(MaxDiff(merged.Logits, hooked.Logits) < MergeTol + EffectFrac * effect, $"sparse expert subset: {MaxDiff(merged.Logits, hooked.Logits):E2}");
    }

    /// <summary>Precondition that makes the router tests discriminating: the router adapter really changes which experts are selected (an application after top-k would not).</summary>
    [SkippableFact]
    public void RouterAdapter_ChangesTheSelectedExperts()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var adapter = Fx.BuildAdapter("routers", Fx.RouterSites(), rank: 3, alpha: 6f, amplitude: RouterAmp);
        int flips = SelectionDiffs(Base(spv).Sel, Adapted(adapter, spv).Sel);
        Assert.True(flips >= 3, $"only {flips} selections flipped: the router tests could not tell 'applied before top-k' from 'applied after'");
    }

    /// <summary>The shared gate vector does not touch ITS layer's routing: on the last layer nothing downstream consumes it, so every selection is unchanged.</summary>
    [SkippableFact]
    public void SharedGateAdapter_OnTheLastLayer_DoesNotChangeAnySelection()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var adapter = Fx.BuildAdapter("gate", [(Fx.NumLayers - 1, Fx.SharedGateVectorSite)], rank: 3, alpha: 6f, amplitude: GateAmp);
        var hooked = Adapted(adapter, spv);
        Assert.Equal(0, SelectionDiffs(Base(spv).Sel, hooked.Sel));
        Assert.True(hooked.Hits.GetValueOrDefault(Fx.SharedGateVectorSite) >= 1);
    }

    /// <summary>Every site of every kind in one adapter: prefill, and prefill + a KV decode step (the single-token route of every MoE layer).</summary>
    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void AllSites_MatchMergedWeights(bool withKv, bool decode)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(), rank: 2, alpha: 4f, amplitude: 0.12f);
        var b = Base(spv, withKv: withKv, decode: decode); var merged = Merged(adapter, spv, withKv: withKv, decode: decode); var hooked = Adapted(adapter, spv, withKv: withKv, decode: decode);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"the adapter barely moves the merged logits (effect {effect:E2} <= {EffectMin:E0}): the case is not live");
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(MaxDiff(merged.Logits, hooked.Logits) < 3 * MergeTol + EffectFrac * effect, $"all-sites parity {MaxDiff(merged.Logits, hooked.Logits):E2} (effect {effect:E2})");
        foreach (string s in new[] { Fx.RouterSite, Fx.SharedGateVectorSite, "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj" })
            Assert.True(hooked.Hits.GetValueOrDefault(s) >= Fx.NumLayers * (decode ? 2 : 1), $"site '{s}' reached {hooked.Hits.GetValueOrDefault(s)} times");
    }

    /// <summary>CPU-reference parity: the Vulkan hook against the CPU hook on the same adapter (last-token logits).</summary>
    [SkippableFact]
    public void AllSites_MatchTheCpuHook()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(), rank: 2, alpha: 4f, amplitude: 0.12f);
        float[] cpu = Cpu(Mk(), adapter);
        float[] cpuBase = Cpu(Mk(), null);
        Assert.True(MaxDiff(cpu, cpuBase) > EffectMin, "the adapter must visibly move the CPU result");
        float[] vk = Adapted(adapter, spv).Logits;
        float[] vkBase = Base(spv).Logits;
        Assert.Equal(Fx.Vocab, vk.Length);   // GPU hosts return the LAST row ([1, vocab])
        Assert.Equal(cpu.Length, vk.Length);
        // Compare the adapter's EFFECT (hook minus base, per backend): the backends' own F32 noise cancels.
        float effect = MaxDiff(cpu, cpuBase);
        for (int c = 0; c < vk.Length; c++)
        {
            float cpuDelta = cpu[c] - cpuBase[c], vkDelta = vk[c] - vkBase[c];
            Assert.True(MathF.Abs(cpuDelta - vkDelta) <= CpuAbs + CpuRel * effect, $"col {c}: cpu effect {cpuDelta:F6} vs vulkan effect {vkDelta:F6}");
        }
    }

    /// <summary>The same site on two layers gives different answers: a wrong-layer hook cannot hide as 'skip'.</summary>
    [SkippableTheory]
    [InlineData("mlp.gate")]
    [InlineData("mlp.shared_expert_gate")]
    [InlineData("mlp.shared_expert.down_proj")]
    public void TheSameSiteOnTwoLayers_IsNotInterchangeable(string site)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var a = Fx.BuildAdapter("a", [(0, site)], 3, 6f, amplitude: 0.5f);
        using var b = Fx.BuildAdapter("b", [(1, site)], 3, 6f, amplitude: 0.5f);
        var ma = Merged(a, spv); var mb = Merged(b, spv);
        float apart = MaxDiff(ma.Logits, mb.Logits);
        Assert.True(apart > EffectMin);
        var hooked = Adapted(a, spv);
        Assert.True(MaxDiff(hooked.Logits, ma.Logits) < MergeTol + EffectFrac * apart);
        Assert.True(MaxDiff(hooked.Logits, mb.Logits) > EffectMin);
    }

    /// <summary>Zero scale is bit-identical to the base on every MoE site too (nothing added, not even a -0).</summary>
    [SkippableFact]
    public void ZeroScaleAdapter_IsBitIdenticalToTheBase()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var zero = Fx.BuildAdapter("zero", Fx.AllSites(), rank: 2, alpha: 0f);
        Assert.Equal(Base(spv).Logits.Select(BitConverter.SingleToInt32Bits), Adapted(zero, spv).Logits.Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>A router adapter works through the batched entry point too (a request with an adapter takes the per-sequence route, never the fused batch).</summary>
    [SkippableFact]
    public void ForwardBatch_CarriesTheRouterAdapter()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var adapter = Fx.BuildAdapter("router", Fx.RouterSites(), rank: 3, alpha: 6f, amplitude: RouterAmp);
        var merged = Merged(adapter, spv);
        float effect = MaxDiff(merged.Logits, Base(spv).Logits);
        Assert.True(effect > EffectMin, $"the adapter barely moves the merged logits (effect {effect:E2} <= {EffectMin:E0}): the case is not live");
        var fx = Mk();
        string path = Path.Combine(_scratch, "batch.safetensors");
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, fx.Config, spv);
        using var kv1 = m.CreateKvCache(Fx.MaxSeqLen);
        using var kv2 = m.CreateKvCache(Fx.MaxSeqLen);
        var res = m.ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv1, Adapter = adapter },
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv2, Adapter = adapter },
        ], -1);
        Assert.Equal(0, m.ForwardBatchFusedCount);
        foreach (var r in res)
            using (r) Assert.True(MaxDiff(Copy(r), merged.Logits) < MergeTol + EffectFrac * effect);
    }

    /// <summary>Each mutant must fail the merged oracle (so the tests above can fail), and the unmutated hook passes it first.</summary>
    [SkippableTheory]
    [MemberData(nameof(MutantRows))]
    public void Mutants_AreCaughtByTheMergedOracle(string mutantName, string site)
    {
        var mutant = Enum.Parse<VulkanTransformerModel.LoraMutantVk>(mutantName);
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var adapter = MutantAdapter(site);
        var b = Base(spv);
        var merged = Merged(adapter, spv);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"the adapter barely moves the merged logits (effect {effect:E2} <= {EffectMin:E0}): the case is not live");
        var good = Adapted(adapter, spv);
        Assert.True(MaxDiff(merged.Logits, good.Logits) < MergeTol + EffectFrac * effect, "the unmutated hook must pass first");
        var bad = Adapted(adapter, spv, configure: m => m.LoraMut = mutant);
        Assert.True(MaxDiff(merged.Logits, bad.Logits) > MutantFrac * effect, $"mutant {mutant} on '{site}' survived the merged-weights oracle (diff {MaxDiff(merged.Logits, bad.Logits):E2}, effect {effect:E2})");
    }

    /// <summary>
    /// DeepSeek's plural names (#2143). FusedPlural: a shipped checkpoint, ONE fused MLP (<c>mlp.shared_experts.*</c>, NumSharedExperts = 1, no gate vector): the plural site is as wide as that one expert.
    /// IndexedPlural: two shared experts (<c>mlp.shared_experts.{k}.*</c>): the site is the two concatenated (2 * width), expert k owning slice k; the factors are split per expert at upload.
    /// Merged oracle with the same selections; every projection alone on one layer, then all three on all layers.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, "mlp.shared_experts.gate_proj")]
    [InlineData(false, "mlp.shared_experts.up_proj")]
    [InlineData(false, "mlp.shared_experts.down_proj")]
    [InlineData(true, "mlp.shared_experts.gate_proj")]
    [InlineData(true, "mlp.shared_experts.up_proj")]
    [InlineData(true, "mlp.shared_experts.down_proj")]
    [InlineData(true, "all")]
    public void PluralSharedExperts_MatchMergedWeights(bool indexed, string site)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        int n = indexed ? 2 : 1;
        string naming = indexed ? "indexed" : "fused";
        var sites = (site == "all" ? new[] { Fx.FusedGate, Fx.FusedUp, Fx.FusedDown } : [site]).SelectMany(p => Enumerable.Range(0, Fx.NumLayers).Where(l => site == "all" || l == 1).Select(l => (l, p))).ToList();
        using var adapter = Fx.BuildAdapter("plural", sites, rank: 3, alpha: 6f, amplitude: 0.3f, sharedExperts: n);
        var b = Gpu(Mk(sharedExperts: n), spv, null);
        var fxm = Mk(sharedExperts: n);
        fxm.Merge(adapter);
        var merged = Gpu(fxm, spv, null);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"{naming} '{site}': the adapter barely moves the merged logits ({effect:E2})");
        var hooked = Gpu(Mk(sharedExperts: n), spv, adapter);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(hooked.Hits.Keys.Any(k => k.StartsWith("mlp.shared_experts.", StringComparison.Ordinal)), "the plural hook never reached its site");
        float diff = MaxDiff(merged.Logits, hooked.Logits);
        Assert.True(diff < MergeTol + EffectFrac * effect, $"{naming} '{site}': hook differs from merged weights by {diff:E2} (effect {effect:E2})");
    }

    /// <summary>Plural sites are accepted at the fused width and refused at a wrong width or on a layer without shared experts.</summary>
    [SkippableFact]
    public void PluralAdmission_AcceptsTheFusedSites_AndRefusesWrongWidthOrNoSharedExpert()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var fx = Mk(sharedExperts: 2);
        string path = Path.Combine(_scratch, "pl.safetensors");
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var model = VulkanTransformerModel.LoadFromSafetensors(sf, fx.Config, spv);
        using var ok = Fx.BuildAdapter("ok", new[] { Fx.FusedGate, Fx.FusedUp, Fx.FusedDown }.Select(p => (1, p)), 2, 4f, sharedExperts: 2);
        LoraAdmission.EnsureSupported(model, ok);
        model.RequireAdapterAcceptable(ok);
        using var narrow = Fx.BuildAdapter("narrow", [(1, "mlp.shared_experts.gate_proj")], 2, 4f, sharedExperts: 1);   // one expert wide on a two-expert layer
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(narrow));
        Assert.Contains("mlp.shared_experts.gate_proj", ex.Message, StringComparison.Ordinal);

        var noShared = Mk(shared: false);
        string path2 = Path.Combine(_scratch, "pl2.safetensors");
        noShared.WriteTo(path2);
        using var sf2 = SafetensorsFile.Open(path2);
        using var model2 = VulkanTransformerModel.LoadFromSafetensors(sf2, noShared.Config, spv);
        using var none = Fx.BuildAdapter("none", [(1, "mlp.shared_experts.up_proj")], 2, 4f);
        Assert.Throws<LoraNotSupportedException>(() => model2.RequireAdapterAcceptable(none));
    }

    /// <summary>
    /// Admission: both spellings (<c>mlp.shared_expert.*</c> and the plural <c>mlp.shared_experts.*</c>) of the SAME shared projection of one layer would stack two deltas on one
    /// weight (the single-expert recorder applies both names), so the adapter is refused naming both, as on CPU and CUDA; the two spellings on DIFFERENT layers, or for different
    /// projections, are accepted (control).
    /// </summary>
    [SkippableFact]
    public void Admission_RefusesBothSpellingsOfOneSharedProjection()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var fx = Mk();
        string path = Path.Combine(_scratch, "spell.safetensors");
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var model = VulkanTransformerModel.LoadFromSafetensors(sf, fx.Config, spv);
        using var ok = Fx.BuildAdapter("ok", [(0, "mlp.shared_expert.gate_proj"), (1, "mlp.shared_experts.gate_proj"), (1, "mlp.shared_expert.up_proj")], 2, 4f);
        model.RequireAdapterAcceptable(ok);
        using var both = Fx.BuildAdapter("both", [(1, "mlp.shared_expert.down_proj"), (1, "mlp.shared_experts.down_proj")], 2, 4f);
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(both));
        Assert.Contains("'mlp.shared_expert.down_proj' and 'mlp.shared_experts.down_proj'", ex.Message, StringComparison.Ordinal);
    }

    /// <summary>Admission: every site is accepted on a model that has it; a shared site on a model without a shared expert is refused BY NAME; a wrong width is refused whole before any compute.</summary>
    [SkippableFact]
    public void Admission_AcceptsTheSites_AndRefusesSitesTheModelDoesNotHave()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var fx = Mk();
        string path = Path.Combine(_scratch, "adm.safetensors");
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var model = VulkanTransformerModel.LoadFromSafetensors(sf, fx.Config, spv);
        using var ok = Fx.BuildAdapter("ok", Fx.AllSites(), 2, 4f);
        LoraAdmission.EnsureSupported(model, ok);
        model.RequireAdapterAcceptable(ok);

        var noShared = Mk(shared: false);
        string path2 = Path.Combine(_scratch, "adm2.safetensors");
        noShared.WriteTo(path2);
        using var sf2 = SafetensorsFile.Open(path2);
        using var model2 = VulkanTransformerModel.LoadFromSafetensors(sf2, noShared.Config, spv);
        foreach (string site in new[] { Fx.SharedGateVectorSite, "mlp.shared_expert.up_proj" })
        {
            using var bad = Fx.BuildAdapter("bad", [(1, site)], 2, 4f);
            var ex = Assert.Throws<LoraNotSupportedException>(() => model2.RequireAdapterAcceptable(bad));
            Assert.Contains(site, ex.Message, StringComparison.Ordinal);
        }
        using var routerOnly = Fx.BuildAdapter("router", Fx.RouterSites(), 2, 4f);
        model2.RequireAdapterAcceptable(routerOnly);   // the router exists without a shared expert

        foreach (string site in new[] { Fx.RouterSite, Fx.SharedGateVectorSite, "mlp.shared_expert.gate_proj", "mlp.shared_expert.down_proj" })
        {
            using var wrong = new LoraAdapter("wrong", 2, 4f, ["fixture"]);
            var (inDim, outDim) = Fx.DimsOf(site);
            wrong.AddLayerWeights(1, site, new LoraLayerWeights(LoraAdapter.AllocAligned(2L * outDim), LoraAdapter.AllocAligned(2L * (inDim + 1)), inDim + 1, outDim));
            var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(wrong));
            Assert.Contains(site, ex.Message, StringComparison.Ordinal);
            Assert.Throws<LoraNotSupportedException>(() => model.Forward(Tok, Pos, -1, null, wrong));
        }
    }

    // ── Per-site rank and scale (#2172, #2207) ───────────────────────────────────────────────────────────────────────────────────────────────────────────────

    /// <summary>A site's own rank (1..4, the adapter's rank being the maximum 4) and scale (0.5..2; the adapter-wide default would be alpha / rank = 2), varying across layers, kinds and experts.</summary>
    internal static (int Rank, float Scale) PerSite(int layer, string site) => (1 + (layer * 3 + site.Length) % 4, 0.5f + 0.5f * ((layer + site.Length) % 4));

    private static LoraAdapter PerSiteAdapter(string name, IEnumerable<(int Layer, string Proj)> sites, int sharedExperts = 1, Func<int, string, (int Rank, float Scale)>? perSite = null)
        => Fx.BuildAdapter(name, sites, rank: 4, alpha: 8f, amplitude: 0.12f, sharedExperts: sharedExperts, perSite: perSite ?? PerSite);

    /// <summary>
    /// Every site with its OWN rank and scale (router, gate vector, shared projections, and routed experts of different ranks inside ONE packed group, which takes the group's maximum rank
    /// and zero-pads the smaller ones): hook == the adapter merged with each site's own scale and rank, same selections, prefill and decode. The fixture discriminates: the same factors at the
    /// adapter-wide scale give different merged logits, and an uploader that drops the scale (mutant) fails the oracle.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void PerSiteRankAndScale_MatchMergedWeights_AndTheScaleIsLive(bool decode)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var adapter = PerSiteAdapter("persite", Fx.AllSites());
        using var uniformScale = PerSiteAdapter("persite-uniform", Fx.AllSites(), perSite: (l, s) => (PerSite(l, s).Rank, 2f));   // identical factors, adapter-wide scale
        var ranks = adapter.EnumerateWeights()!.Select(e => e.Item4.SiteRank > 0 ? e.Item4.SiteRank : adapter.Rank).Distinct().Order().ToArray();
        Assert.Equal([1, 2, 3, 4], ranks);   // every rank is present, so a group of experts really mixes ranks
        var b = Base(spv, decode: decode);
        var merged = Merged(adapter, spv, decode: decode);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"the adapter barely moves the merged logits (effect {effect:E2})");
        Assert.True(MaxDiff(merged.Logits, Merged(uniformScale, spv, decode: decode).Logits) > MutantFrac * effect, "per-site scales are not visible in the merged oracle: the case cannot tell a per-site scale from the adapter-wide one");
        var hooked = Adapted(adapter, spv, decode: decode);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        float diff = MaxDiff(merged.Logits, hooked.Logits);
        Assert.True(diff < 3 * MergeTol + EffectFrac * effect, $"per-site hook differs from the merged weights by {diff:E2} (effect {effect:E2})");
        foreach (string s in new[] { Fx.RouterSite, Fx.SharedGateVectorSite, "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj" })
            Assert.True(hooked.Hits.GetValueOrDefault(s) >= Fx.NumLayers, $"site '{s}' reached {hooked.Hits.GetValueOrDefault(s)} times");
        Assert.True(hooked.Hits.Keys.Any(k => k.StartsWith("experts.", StringComparison.Ordinal)), "the packed expert delta never ran");

        // Mutant: an uploader that ignores the per-site scale (uses 1) must fail the same oracle.
        try
        {
            VulkanLoraAdapter.TestDropScale = true;
            var dropped = Adapted(adapter, spv, decode: decode);
            Assert.True(MaxDiff(merged.Logits, dropped.Logits) > MutantFrac * effect, $"the drop-scale mutant survived the per-site oracle ({MaxDiff(merged.Logits, dropped.Logits):E2}, effect {effect:E2})");
        }
        finally { VulkanLoraAdapter.TestDropScale = false; }
    }

    /// <summary>The fused plural shared-expert site (HF's one MLP of n * width) with per-site rank and scale: the uploader splits it per expert through the staging buffer, slicing A rows (gate / up) or B columns (down).</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void PluralSharedExperts_PerSiteRankAndScale_MatchMergedWeights(bool indexed)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        int n = indexed ? 2 : 1;
        var sites = new[] { Fx.FusedGate, Fx.FusedUp, Fx.FusedDown }.SelectMany(p => Enumerable.Range(0, Fx.NumLayers).Select(l => (l, p))).ToList();
        using var adapter = PerSiteAdapter("plural-persite", sites, sharedExperts: n);
        var b = Gpu(Mk(sharedExperts: n), spv, null);
        var fxm = Mk(sharedExperts: n);
        fxm.Merge(adapter);
        var merged = Gpu(fxm, spv, null);
        float effect = MaxDiff(b.Logits, merged.Logits);
        Assert.True(effect > EffectMin, $"the adapter barely moves the merged logits ({effect:E2})");
        var hooked = Gpu(Mk(sharedExperts: n), spv, adapter);
        Assert.Equal(0, SelectionDiffs(merged.Sel, hooked.Sel));
        Assert.True(hooked.Hits.Keys.Any(k => k.StartsWith("mlp.shared_experts.", StringComparison.Ordinal)), "the plural hook never reached its site");
        Assert.True(MaxDiff(merged.Logits, hooked.Logits) < MergeTol + EffectFrac * effect, $"plural per-site hook differs from merged weights by {MaxDiff(merged.Logits, hooked.Logits):E2} (effect {effect:E2})");
    }

    /// <summary>
    /// A site whose own scale is 0 keeps the base kernel (#2207): not staged, never applied, and the run is bit-identical to the same adapter WITHOUT that site (the fused router layer and the
    /// grouped expert arms stay on). The control arm (the pre-fix uploader, <see cref="VulkanLoraAdapter.TestStageZeroScale"/>) stages the zero site and applies it, so the hit assertion fails there.
    /// </summary>
    [SkippableTheory]
    [InlineData("router", Fx.RouterSite)]
    [InlineData("shared", "mlp.shared_expert.down_proj")]
    [InlineData("experts", "mlp.experts.")]
    public void ASiteAtScaleZero_KeepsTheBaseKernel(string label, string zeroed)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        bool IsZeroed(string p) => p == zeroed || (zeroed.EndsWith('.') && p.StartsWith(zeroed, StringComparison.Ordinal));
        using var withZero = PerSiteAdapter("zero-" + label, Fx.AllSites(), perSite: (l, s) => IsZeroed(s) ? (2, 0f) : (PerSite(l, s).Rank, 2f));
        using var without = PerSiteAdapter("without-" + label, Fx.AllSites(filter: p => !IsZeroed(p)), perSite: (l, s) => (PerSite(l, s).Rank, 2f));
        var b = Base(spv, decode: true);
        var reference = Adapted(without, spv, decode: true);
        Assert.True(MaxDiff(b.Logits, reference.Logits) > EffectMin, "the remaining sites must move the logits (a vacuous control)");
        var run = Adapted(withZero, spv, decode: true);
        Assert.Equal(reference.Logits.Select(BitConverter.SingleToInt32Bits), run.Logits.Select(BitConverter.SingleToInt32Bits));
        Assert.DoesNotContain(run.Hits.Keys, k => IsZeroed(k) || (zeroed.EndsWith('.') && k.StartsWith("experts.", StringComparison.Ordinal)));
        Assert.Equal(reference.Hits.OrderBy(k => k.Key), run.Hits.OrderBy(k => k.Key));

        try
        {
            VulkanLoraAdapter.TestStageZeroScale = true;
            var mutant = Adapted(withZero, spv, decode: true);
            Assert.True(mutant.Hits.Keys.Any(k => IsZeroed(k) || (zeroed.EndsWith('.') && k.StartsWith("experts.", StringComparison.Ordinal))),
                "the pre-fix uploader should stage the zero-scale site and apply it (the control that proves the hit assertion can fail)");
        }
        finally { VulkanLoraAdapter.TestStageZeroScale = false; }
    }
}
