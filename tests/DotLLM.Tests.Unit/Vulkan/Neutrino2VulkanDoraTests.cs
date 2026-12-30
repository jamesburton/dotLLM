using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Models.Neutrino2;
using DotLLM.Tests.Unit.Models.Neutrino2;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Layer-site DoRA on the REAL Inkling-2-Mini weights on Vulkan, GGUF (NVFP4 experts, Q8_0 attention) and Neutrino-2 (nf attention with r51 + EoRA, trellis experts, q8_g64 router) (#2516). The oracle is
/// the CPU reference on the same weights and the same adapter. Magnitudes are <c>||K W0 + s dW|| * U(lo, hi)</c> per row (measured from the CPU model's own g, so g is clearly not 1). The routed experts are
/// compared with the CPU's routing PINNED (<c>ForcedRoute</c>: a near-tie top-8 flip between hosts is not a kernel fault, see <c>Neutrino2VulkanTests.ExpertLoraCombinations_DivergeOnlyThroughRoutingFlips</c>);
/// the router's own g is compared unpinned through the selections it produces. Mutants (g dropped, g read one row late) are run on the same pinned routes and must leave the CPU by more than the bound.
/// HEAVY: hold the GPU lock, DOTLLM_GPU_TESTS=1, exact class filter.
/// </summary>
public sealed unsafe class Neutrino2VulkanDoraTests
{
    private readonly ITestOutputHelper _out;
    public Neutrino2VulkanDoraTests(ITestOutputHelper output) => _out = output;

    private const int Rank = 4, Experts = 24;
    private const float Alpha = 16f;

    private static IEnumerable<(int Layer, string Site, int In, int Out, float Amp)> Sites(string kinds, int hidden = 2304, int ff = 1152, int experts = 128)
    {
        bool All(string k) => kinds == "combined" || kinds.Split('+').Contains(k);
        float f = kinds == "combined" ? 0.3f : 1f;
        foreach (int l in new[] { 6, 11 })
        {
            if (All("attn")) { yield return (l, "q_proj", hidden, 3072, 0.05f * f); yield return (l, "o_proj", 3072, hidden, 0.05f * f); }
            if (All("router")) yield return (l, "mlp.gate", hidden, experts, 0.05f * f);
        }
        if (All("experts"))
            for (int e = 0; e < Experts; e++)
            {
                yield return (6, $"mlp.experts.{e}.gate_proj", hidden, ff, 0.02f * f);
                yield return (6, $"mlp.experts.{e}.up_proj", hidden, ff, 0.005f * f);
                yield return (6, $"mlp.experts.{e}.down_proj", ff, hidden, 0.1f * f);
            }
    }

    private static LoraAdapter Build(string name, string kinds, Dictionary<(int, string), float[]>? magnitudes)
    {
        var ad = new LoraAdapter(name, Rank, Alpha, ["fixture"]);
        var rng = new Random(2516);
        foreach (var (layer, site, inD, outD, amp) in Sites(kinds))
        {
            nint b = LoraAdapter.AllocAligned((long)Rank * inD), a = LoraAdapter.AllocAligned((long)outD * Rank);
            for (long i = 0; i < (long)Rank * inD; i++) ((float*)b)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long i = 0; i < (long)outD * Rank; i++) ((float*)a)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            nint m = 0;
            if (magnitudes is not null)
            {
                m = LoraAdapter.AllocAligned(outD * 4L);
                new ReadOnlySpan<float>(magnitudes[(layer, site)]).CopyTo(new Span<float>((void*)m, outD));
            }
            ad.AddLayerWeights(layer, site, new LoraLayerWeights(a, b, inD, outD, MagnitudeHandle: m));
        }
        return ad;
    }

    /// <summary>The DoRA adapter: magnitudes <c>norm * U(lo, hi)</c>, the norm read off the CPU model's own g of a probe adapter (magnitude 1 gives g = 1 / norm).</summary>
    private static LoraAdapter BuildDora(Inkling2TransformerModel cpu, string kinds, double lo, double hi)
    {
        var ones = new Dictionary<(int, string), float[]>();
        foreach (var (layer, site, _, outD, _) in Sites(kinds)) ones[(layer, site)] = Enumerable.Repeat(1f, outD).ToArray();
        using var probe = Build("probe", kinds, ones);
        cpu.EnsureLayerDora(probe);
        var mags = new Dictionary<(int, string), float[]>();
        var rng = new Random(77);
        foreach (var (layer, site, _, outD, _) in Sites(kinds))
        {
            var g = cpu.DoraStore.Snapshot(probe, layer, site, outD) ?? throw new InvalidOperationException($"no g for {layer} {site}");
            var m = new float[outD];
            for (int o = 0; o < outD; o++) m[o] = (float)(1.0 / (float)g[o] * (lo + (hi - lo) * rng.NextDouble()));
            mags[(layer, site)] = m;
        }
        return Build("dora", kinds, mags);
    }

    private static int[] Ids()
    {
        string passage = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(passage), "oracle ids missing");
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(passage));
        var first = doc.RootElement.EnumerateObject().First().Value;
        return first.GetProperty("prompt_ids").EnumerateArray().Concat(first.GetProperty("gen_ids").EnumerateArray()).Select(e => e.GetInt32()).Take(24).ToArray();
    }

    [SkippableTheory]
    [InlineData("gguf", "attn")]
    [InlineData("gguf", "experts")]
    [InlineData("n2", "attn")]
    [InlineData("n2", "experts")]
    [InlineData("gguf", "combined")]
    [InlineData("n2", "combined")]
    public void RealWeights_PinnedRouting_MatchTheCpu_AndMutantsAreCaught(string arm, string kinds)
    {
        Neutrino2VulkanTests.RequireRunnable();
        var groups = arm == "n2" ? Neutrino2Groups.All : Neutrino2Groups.None;
        int[] ids = Ids(), pos = Enumerable.Range(0, ids.Length).ToArray();
        float[] cpuBase, cpuDora; int V;
        var cpuSel = new List<int[]>(); var cpuW = new List<float[]>();
        using var cpuLoaded = Neutrino2Oracle.Load(groups);
        V = cpuLoaded.Vocab;
        using var dora = BuildDora(cpuLoaded.Model, kinds, 0.85, 1.15);
        using var plain = Build("plain", kinds, null);
        using (var st = cpuLoaded.Model.CreateState()) { using var r = cpuLoaded.Model.ForwardWithState(ids, pos, -1, st, false, null); cpuBase = Neutrino2VulkanTests.Rows(r, ids.Length, V); }
        cpuLoaded.Model.RouteWeightTrace = (slot, s, w) => { cpuSel.Add(s); cpuW.Add(w); };
        using (var st = cpuLoaded.Model.CreateState()) { using var r = cpuLoaded.Model.ForwardWithState(ids, pos, -1, st, false, dora); cpuDora = Neutrino2VulkanTests.Rows(r, ids.Length, V); }
        cpuLoaded.Model.RouteWeightTrace = null;

        using var vk = Neutrino2VulkanTests.LoadVk(groups, f32Act: true);
        float[] Run(DotLLM.Core.Lora.ILoraAdapter? a, bool pin)
        {
            vk.Model.ResetSequenceState();
            int call = 0;
            if (pin) vk.Model.ForcedRoute = (slot, T) => { var r = (cpuSel[call], cpuW[call]); call++; return r; };
            try
            {
                using var r = ((DotLLM.Core.Models.IModel)vk.Model).Forward(ids, pos, -1, null, a);
                if (pin) Assert.Equal(cpuSel.Count, call);
                return Neutrino2VulkanTests.Rows(r, ids.Length, V);
            }
            finally { vk.Model.ForcedRoute = null; }
        }
        var vkBase = Run(null, false);
        var vkDora = Run(dora, true);
        var vkPlain = Run(plain, true);
        double effect = 0, floor = 0, err = 0, notPlain = 0;
        for (int i = 0; i < cpuDora.Length; i++)
        {
            effect = Math.Max(effect, Math.Abs(cpuDora[i] - cpuBase[i]));
            floor = Math.Max(floor, Math.Abs(vkBase[i] - cpuBase[i]));
            err = Math.Max(err, Math.Abs(cpuDora[i] - vkDora[i]));
            notPlain = Math.Max(notPlain, Math.Abs(vkDora[i] - vkPlain[i]));
        }
        double bound = 3 * floor + 0.02 * effect;
        _out.WriteLine($"{arm}/{kinds}: CPU effect {effect:G4}, base floor {floor:G4}, Vulkan DoRA vs CPU (routing pinned) {err:G4} (bound {bound:G4}), Vulkan DoRA vs plain LoRA {notPlain:G4}; " +
                       $"epilogues {vk.Model.DoraEpilogueDispatches}, expert expansions {vk.Model.DoraExpertExpansions}");
        Assert.True(effect > 10 * floor && effect > 0.05, "the adapter barely moves the logits: the comparison would be vacuous");
        Assert.True(notPlain > 3 * bound, $"DoRA must differ from plain LoRA on Vulkan (by {notPlain}, bound {bound})");
        Assert.True(vk.Model.DoraEpilogueDispatches + vk.Model.DoraExpertExpansions > 0, "no DoRA dispatch ran");
        Assert.True(err <= bound, $"Vulkan DoRA differs from the CPU reference by {err} (bound {bound}) with the routing pinned: a kernel fault");

        foreach (var mut in new[] { VulkanInkling2TransformerModel.DoraMutantVk.DropG, VulkanInkling2TransformerModel.DoraMutantVk.ShiftedG })
        {
            vk.Model.DoraMut = mut;
            var v = Run(dora, true);
            vk.Model.DoraMut = VulkanInkling2TransformerModel.DoraMutantVk.None;
            double e = 0; for (int i = 0; i < v.Length; i++) e = Math.Max(e, Math.Abs(cpuDora[i] - v[i]));
            _out.WriteLine($"  mutant {mut}: {e:G4} from the CPU (bound {bound:G4})");
            Assert.True(e > 3 * bound, $"mutant {mut} stayed within {e} of the CPU reference (bound {bound}): the comparison cannot detect it");
        }
    }

    /// <summary>
    /// The router's own g (logit = g (W x + delta)) on real weights: unpinned, so the selections are what it produces. The two hosts must agree on the top-8 sets (except where a near-tie flips them), the
    /// g must change the selections relative to plain LoRA on the same factors (a g of 1 cannot pass), and dropping g on Vulkan must lower the agreement.
    /// </summary>
    [SkippableTheory]
    [InlineData("gguf")]
    [InlineData("n2")]
    public void RealWeights_RouterG_ChangesAndMatchesTheCpuSelections(string arm)
    {
        Neutrino2VulkanTests.RequireRunnable();
        var groups = arm == "n2" ? Neutrino2Groups.All : Neutrino2Groups.None;
        int[] ids = Ids(), pos = Enumerable.Range(0, ids.Length).ToArray();
        using var cpuLoaded = Neutrino2Oracle.Load(groups);
        using var dora = BuildDora(cpuLoaded.Model, "router", 0.7, 1.3);
        using var plain = Build("plain", "router", null);
        List<int[]> Cpu(DotLLM.Core.Lora.ILoraAdapter a)
        {
            var sel = new List<int[]>();
            cpuLoaded.Model.RouteWeightTrace = (slot, s, w) => sel.Add(s);
            using var st = cpuLoaded.Model.CreateState();
            using var r = cpuLoaded.Model.ForwardWithState(ids, pos, -1, st, false, a);
            cpuLoaded.Model.RouteWeightTrace = null;
            return sel;
        }
        var cDora = Cpu(dora); var cPlain = Cpu(plain);
        using var vk = Neutrino2VulkanTests.LoadVk(groups, f32Act: true);
        List<int[]> Vk(DotLLM.Core.Lora.ILoraAdapter a)
        {
            var sel = new List<int[]>();
            vk.Model.RouteTrace = (slot, s) => sel.Add(s);
            vk.Model.ResetSequenceState();
            using var r = ((DotLLM.Core.Models.IModel)vk.Model).Forward(ids, pos, -1, null, a);
            vk.Model.RouteTrace = null;
            return sel;
        }
        const int topk = 8;
        double Agree(List<int[]> a, List<int[]> b)
        {
            Assert.Equal(a.Count, b.Count);
            int same = 0, total = 0;
            for (int v = 0; v < a.Count; v++)
                for (int t = 0; t < ids.Length; t++)
                {
                    total++;
                    if (a[v].AsSpan(t * topk, topk).ToArray().OrderBy(x => x).SequenceEqual(b[v].AsSpan(t * topk, topk).ToArray().OrderBy(x => x))) same++;
                }
            return (double)same / total;
        }
        var vDora = Vk(dora);
        double real = Agree(cDora, vDora), cpuChange = 1 - Agree(cDora, cPlain);
        vk.Model.DoraMut = VulkanInkling2TransformerModel.DoraMutantVk.DropG;
        double dropped = Agree(cDora, Vk(dora));
        vk.Model.DoraMut = VulkanInkling2TransformerModel.DoraMutantVk.None;
        _out.WriteLine($"{arm} router: Vulkan DoRA selections agree with the CPU's on {real:P2} of (visit, token) pairs; DoRA changes {cpuChange:P1} of the CPU's selections vs plain LoRA; with g dropped the agreement is {dropped:P2}; router scalings {vk.Model.DoraRouterScalings}");
        Assert.True(vk.Model.DoraRouterScalings > 0, "the router g path never ran");
        Assert.True(cpuChange > 0.05, $"the router magnitude changes only {cpuChange:P1} of the selections: the test cannot see g");
        Assert.True(real > 0.97, $"the hosts agree on only {real:P2} of the selections");
        Assert.True(dropped < real - 0.03, $"dropping g left the agreement at {dropped:P2} (real {real:P2}): the comparison cannot detect a missing router g");
    }
}
