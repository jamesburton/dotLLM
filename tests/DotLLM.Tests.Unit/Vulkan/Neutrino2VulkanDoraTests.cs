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
[Trait("Category", "GPU")]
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
    [InlineData("n2", "attn")]
    [InlineData("n2", "experts")]
    [InlineData("gguf", "combined")]
    [InlineData("n2", "combined")]
    [InlineData("n2-nogguf", "combined")]   // #2511: the CLI / server load (containers only, no GGUF skeleton) applies layer-site DoRA to the same effect as the CPU reference
    public void RealWeights_PinnedRouting_MatchTheCpu_AndMutantsAreCaught(string arm, string kinds)
    {
        Neutrino2VulkanTests.RequireRunnable();
        var groups = arm.StartsWith("n2", StringComparison.Ordinal) ? Neutrino2Groups.All : Neutrino2Groups.None;
        int[] ids = Ids(), pos = Enumerable.Range(0, ids.Length).ToArray();
        float[] cpuBase, cpuDora; int V;
        using var cpuLoaded = Neutrino2Oracle.Load(groups);
        V = cpuLoaded.Vocab;
        using var dora = BuildDora(cpuLoaded.Model, kinds, 0.4, 1.6);
        using var plain = Build("plain", kinds, null);
        // One routing for every run: the CPU's own base routing. A near-tie top-8 flip between hosts is not a kernel fault, and the DoRA / plain runs may not move the routes they are compared on.
        var sel = new List<int[]>(); var wts = new List<float[]>();
        cpuLoaded.Model.RouteWeightTrace = (slot, s, w) => { sel.Add(s); wts.Add(w); };
        using (var st = cpuLoaded.Model.CreateState()) { using var r = cpuLoaded.Model.ForwardWithState(ids, pos, -1, st, false, null); cpuBase = Neutrino2VulkanTests.Rows(r, ids.Length, V); }
        cpuLoaded.Model.RouteWeightTrace = null;
        int cpuCall = 0;
        cpuLoaded.Model.ForcedRoute = (slot, T) => { var r = (sel[cpuCall], wts[cpuCall]); cpuCall++; return r; };
        using (var st = cpuLoaded.Model.CreateState()) { using var r = cpuLoaded.Model.ForwardWithState(ids, pos, -1, st, false, dora); cpuDora = Neutrino2VulkanTests.Rows(r, ids.Length, V); }
        cpuLoaded.Model.ForcedRoute = null;
        Assert.Equal(sel.Count, cpuCall);

        using var vk = Neutrino2VulkanTests.LoadVk(groups, f32Act: true, noGguf: arm == "n2-nogguf");
        float[] Run(DotLLM.Core.Lora.ILoraAdapter? a)
        {
            vk.Model.ResetSequenceState();
            int call = 0;
            vk.Model.ForcedRoute = (slot, T) => { var r = (sel[call], wts[call]); call++; return r; };
            try
            {
                using var r = ((DotLLM.Core.Models.IModel)vk.Model).Forward(ids, pos, -1, null, a);
                Assert.Equal(sel.Count, call);
                return Neutrino2VulkanTests.Rows(r, ids.Length, V);
            }
            finally { vk.Model.ForcedRoute = null; }
        }
        var vkBase = Run(null);
        var vkDora = Run(dora);
        var vkPlain = Run(plain);
        // The two hosts differ on the BASE model by their own activation / accumulation noise (the CPU GEMM quantizes its activations on the GGUF path); the adapter's effect is the difference to each host's own base.
        double effect = 0, floor = 0, err = 0, notPlain = 0;
        for (int i = 0; i < cpuDora.Length; i++)
        {
            effect = Math.Max(effect, Math.Abs(cpuDora[i] - cpuBase[i]));
            floor = Math.Max(floor, Math.Abs(vkBase[i] - cpuBase[i]));
            err = Math.Max(err, Math.Abs((vkDora[i] - vkBase[i]) - (cpuDora[i] - cpuBase[i])));
            notPlain = Math.Max(notPlain, Math.Abs(vkDora[i] - vkPlain[i]));
        }
        // The CPU's GGUF GEMM quantizes its activations to Q8_0 (the Vulkan GEMV does not): the two hosts' BASE models differ by `floor` (0.2 on this prompt) and that gap moves with the activations the adapter changes, so
        // the GGUF arm is judged at twice it. The Neutrino-2 arm has no such quantization (floor 0.003): there the bound is tight and the exactness is carried by it.
        double bound = 2 * floor + 0.01 + 0.05 * effect;
        _out.WriteLine($"{arm}/{kinds}: CPU effect {effect:G4}, base host gap {floor:G4}, Vulkan DoRA effect vs CPU's (same routes) {err:G4} (bound {bound:G4}), Vulkan DoRA vs plain LoRA {notPlain:G4}; " +
                       $"epilogues {vk.Model.DoraEpilogueDispatches}, expert expansions {vk.Model.DoraExpertExpansions}");
        Assert.True(effect > 0.1, "the adapter barely moves the logits: the comparison would be vacuous");
        Assert.True(notPlain > bound, $"DoRA must differ from plain LoRA on Vulkan (by {notPlain}, bound {bound})");
        Assert.True(vk.Model.DoraEpilogueDispatches + vk.Model.DoraExpertExpansions > 0, "no DoRA dispatch ran");
        Assert.True(err <= bound, $"Vulkan DoRA effect differs from the CPU reference's by {err} (bound {bound}) with the same routes: a kernel fault");

        foreach (var mut in new[] { VulkanInkling2TransformerModel.DoraMutantVk.DropG, VulkanInkling2TransformerModel.DoraMutantVk.ShiftedG })
        {
            vk.Model.DoraMut = mut;
            var v = Run(dora);
            vk.Model.DoraMut = VulkanInkling2TransformerModel.DoraMutantVk.None;
            double e = 0; for (int i = 0; i < v.Length; i++) e = Math.Max(e, Math.Abs((v[i] - vkBase[i]) - (cpuDora[i] - cpuBase[i])));
            _out.WriteLine($"  mutant {mut}: {e:G4} from the CPU (bound {bound:G4})");
            Assert.True(e > bound, $"mutant {mut} stayed within {e} of the CPU reference (bound {bound}): the comparison cannot detect it");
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
        // Only the FIRST visit whose routing the router magnitude changes is cascade-free: everything upstream of it ran with identical activations on every run, so a disagreement there is the router kernel and
        // nothing else (later visits inherit the earlier flips through the activations).
        bool Same(int[] a, int[] b, int t) => a.AsSpan(t * topk, topk).ToArray().OrderBy(x => x).SequenceEqual(b.AsSpan(t * topk, topk).ToArray().OrderBy(x => x));
        int first = -1;
        for (int v = 0; v < cDora.Count && first < 0; v++)
            for (int t = 0; t < ids.Length; t++) if (!Same(cDora[v], cPlain[v], t)) { first = v; break; }
        Assert.True(first >= 0, "the router magnitude changes no selection on any visit: the test cannot see g");
        double Agree(List<int[]> a, List<int[]> b) { Assert.Equal(a.Count, b.Count); int same = 0; for (int t = 0; t < ids.Length; t++) if (Same(a[first], b[first], t)) same++; return (double)same / ids.Length; }
        var vDora = Vk(dora);
        double real = Agree(cDora, vDora), cpuChange = 1 - Agree(cDora, cPlain);
        vk.Model.DoraMut = VulkanInkling2TransformerModel.DoraMutantVk.DropG;
        double dropped = Agree(cDora, Vk(dora));
        vk.Model.DoraMut = VulkanInkling2TransformerModel.DoraMutantVk.None;
        _out.WriteLine($"{arm} router, first changed visit {first}: Vulkan DoRA selections agree with the CPU's on {real:P1} of the {ids.Length} tokens; DoRA changes {cpuChange:P1} of the CPU's selections vs plain LoRA there; with g dropped the agreement is {dropped:P1}; router scalings {vk.Model.DoraRouterScalings}");
        Assert.True(vk.Model.DoraRouterScalings > 0, "the router g path never ran");
        Assert.True(cpuChange > 0.1, $"the router magnitude changes only {cpuChange:P1} of the selections there: the test cannot see g");
        Assert.True(real >= 0.95, $"the hosts agree on only {real:P1} of the first changed visit's selections");
        Assert.True(dropped < real - 0.1, $"dropping g left the agreement at {dropped:P1} (real {real:P1}): the comparison cannot detect a missing router g");
    }
}
