using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Inkling 2 model (#2143). The oracle is the adapter MERGED into the weights of an otherwise identical model on the SAME backend (Vulkan hook vs Vulkan merged), on
/// the grid fixture (<see cref="Inkling2LoraFixture.Grid"/>): base and merged weights are exactly representable in the Q8_0 / BF16 storage the Vulkan model reads (proved per run by
/// <see cref="Inkling2LoraFixture.AssertMergedIsExact"/>), so hook and merged differ only in accumulation order and activation rounding. The expert selections of the two runs are asserted
/// identical before any logit is compared. Covers each site on each layer alone, all sites at ranks 5 / 40 / 70 and on ranks &gt;= 32 only, the three activation arms, both stage-1 tmp modes
/// (BF16 default, <c>DOTLLM_LORA_TMP=f32</c>), chunked prefill and image + LoRA, and the mutants (each must fail the bound by a wide margin).
/// <para>
/// The CPU is a cross-check only where it is meaningful: on the q8-exact fixture (the CPU reads the Vulkan model's exact weights as F32, so its Q8_0 GEMM does not quantize the activations,
/// which is what separated the backends before: see <see cref="Base_MatchesTheCpu_OnTheQ8ExactFixture_WithIdenticalSelections"/>), with the selections of both backends asserted equal first.
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class Inkling2VulkanLoraTests : IDisposable
{
    private const float Alpha = 7f;
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    private VulkanDevice? _dev;

    public Inkling2VulkanLoraTests(ITestOutputHelper output) => _output = output;

    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); _dev?.Dispose(); }

    private static void SkipUnlessGpu()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
    }

    // ───────────────────────────── tolerances (measured, see the PR body) ─────────────────────────────

    // hook vs merged, max |logit| difference <= Floor + Frac * effect: F32 activations differ only in accumulation order; F16 / BF16 activations round the stored site output once on both sides,
    // but the hook rounds (base + delta) where the merged run rounds (merged matmul), and the BF16 stage-1 tmp rounds B x (8 mantissa bits).
    private const float Floor = 1e-2f, F32Frac = 0.01f, F16Frac = 0.02f, Bf16Frac = 0.05f, MinEffect = 0.05f;

    private static float FracOf(Inkling2ActFormat act) => act switch { Inkling2ActFormat.F32 => F32Frac, Inkling2ActFormat.F16 => F16Frac, _ => Bf16Frac };

    private static Inkling2VulkanOptions Opt(Inkling2ActFormat act, int chunk = 128) => act switch
    {
        Inkling2ActFormat.F32 => new(ActivationF32: true, MaxChunk: chunk),
        Inkling2ActFormat.F16 => new(MaxChunk: chunk),
        _ => new(ActivationF16: false, MaxChunk: chunk),
    };

    // ───────────────────────────── rig ─────────────────────────────

    private VulkanInkling2TransformerModel Vk(Inkling2LoraFixture fx, Inkling2VulkanOptions opt)
    {
        SkipUnlessGpu();
        var file = GgufFile.Open(fx.WriteGguf(q8: true));
        _owned.Add(file);
        _dev ??= VulkanDevice.Create();
        var vk = VulkanInkling2TransformerModel.BuildFromGguf(_dev, file, GgufModelConfigExtractor.Extract(file.Metadata), Inkling2VulkanTests.SpvDir(), opt);
        _owned.Add(vk);
        return vk;
    }

    private Inkling2LoraFixture Fx(bool grid = true, bool q8Exact = false, bool nvfp4 = false)
    {
        var fx = new Inkling2LoraFixture(q8Exact: q8Exact, grid: grid, nvfp4Experts: nvfp4);
        _owned.Add(fx);
        return fx;
    }

    private sealed record Out(float[] Logits, Dictionary<int, List<int>> Sel);

    private static Out VkRun(VulkanInkling2TransformerModel m, ILoraAdapter? adapter, IReadOnlyList<ImageSpan>? images = null)
    {
        var sel = new Dictionary<int, List<int>>();
        m.RouteTrace = (slot, s) => { if (!sel.TryGetValue(slot, out var l)) sel[slot] = l = []; l.AddRange(s); };   // chunks append: one list per slot over the whole prompt
        try
        {
            m.ResetSequenceState();
            int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
            using var r = images is null ? ((IModel)m).Forward(Prompt, pos, -1, null, adapter) : m.ForwardWithImages(Prompt, pos, -1, images, null, false, adapter);
            return new Out(new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray(), sel);
        }
        finally { m.RouteTrace = null; }
    }

    private static Out CpuRun(Inkling2TransformerModel m, ILoraAdapter? adapter)
    {
        var sel = new Dictionary<int, List<int>>();
        var scores = new Dictionary<int, float[]>();
        m.RouteTrace = (slot, s, sc) => { sel[slot] = [.. s]; scores[slot] = sc; };
        try
        {
            using var st = m.CreateState();
            using var r = m.ForwardWithState(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, st, false, adapter);
            var o = new Out(new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray(), sel);
            LastCpuScores = scores;
            return o;
        }
        finally { m.RouteTrace = null; }
    }

    private static Dictionary<int, float[]> LastCpuScores = new();

    private static float MaxAbs(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = Math.Abs(a[i] - b[i]); Assert.True(float.IsFinite(d), $"non-finite at {i}"); m = Math.Max(m, d); }
        return m;
    }

    /// <summary>Asserts every MoE slot routed every token to the same expert SET (order-free) in both runs: a flipped selection makes logit parity meaningless.</summary>
    private static void AssertSameSelections(Out a, Out b, string what)
    {
        Assert.Equal(a.Sel.Keys.OrderBy(k => k), b.Sel.Keys.OrderBy(k => k));
        int K = Inkling2LoraFixture.TopK;
        foreach (var (slot, la) in a.Sel)
        {
            var lb = b.Sel[slot];
            Assert.Equal(la.Count, lb.Count);
            for (int t = 0; t < la.Count / K; t++)
                Assert.True(la.GetRange(t * K, K).Order().SequenceEqual(lb.GetRange(t * K, K).Order()),
                    $"{what}: slot {slot} token {t} routes to [{string.Join(',', la.GetRange(t * K, K))}] vs [{string.Join(',', lb.GetRange(t * K, K))}]: parity cannot be judged");
        }
    }

    /// <summary>The merged-weights oracle: a fresh grid fixture with the adapter merged (proved exact in the Vulkan storage), run without an adapter.</summary>
    /// <summary>A fresh fixture with the same options as <paramref name="like"/> (the merged oracle's own weights).</summary>
    private Inkling2LoraFixture FxLike(Inkling2LoraFixture like) => Fx(like.Grid, like.Q8Exact, like.Nvfp4Experts);

    private Out Merged(Inkling2LoraFixture like, ILoraAdapter adapter, Inkling2VulkanOptions opt, IReadOnlyList<ImageSpan>? images = null)
    {
        var mfx = FxLike(like);
        mfx.Merge(adapter);
        mfx.AssertMergedIsExact();
        return VkRun(Vk(mfx, opt), null, images);
    }

    /// <summary>hook vs merged on the same backend; returns (effect, error, bound).</summary>
    private (float Effect, float Err, float Bound) HookVsMerged(Inkling2LoraFixture fx, ILoraAdapter adapter, Inkling2ActFormat act, string what, int chunk = 128, bool? tmpBf16 = null,
        IReadOnlyList<ImageSpan>? images = null, VulkanInkling2TransformerModel? model = null)
    {
        var opt = Opt(act, chunk);
        var m = model ?? Vk(fx, opt);
        m.LoraTmpBf16Override = tmpBf16;
        Out b = VkRun(m, null, images), h = VkRun(m, adapter, images), o = Merged(fx, adapter, opt, images);
        AssertSameSelections(o, h, what);
        float effect = MaxAbs(o.Logits, b.Logits), err = MaxAbs(o.Logits, h.Logits), bound = Floor + FracOf(act) * effect;
        _output.WriteLine($"{what}: effect {effect:G4}, hook vs merged {err:G3} ({err / effect:P2} of the effect), bound {bound:G3}");
        Assert.True(effect > MinEffect, $"{what}: the merged adapter barely moves the logits ({effect}); parity would be vacuous");
        Assert.True(err <= bound, $"{what}: the Vulkan hook differs from the merged weights by {err} ({err / effect:P2} of {effect}); bound {bound}");
        return (effect, err, bound);
    }

    // ───────────────────────────── per site, per layer ─────────────────────────────

    private static readonly string[] DenseSites = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_attn", "attn_sink_proj", "rel_proj", "k_conv_proj", "v_conv_proj", "mlp.gate"];

    public static IEnumerable<object[]> SiteLayerCases()
    {
        for (int l = 0; l < Inkling2LoraFixture.NumLayers; l++)
        {
            foreach (string s in DenseSites)
                if (Inkling2LoraFixture.SitesOf(l).Any(x => x.Proj == s)) yield return [l, s];
            foreach (string k in new[] { "experts:gate_proj", "experts:up_proj", "experts:down_proj" }) yield return [l, k];
            if (l >= Inkling2LoraFixture.LoopStart && l < Inkling2LoraFixture.LoopEnd)
                foreach (string c in Inkling2Lora.ControllerKinds) yield return [l, "controllers:" + c];
        }
    }

    private static IEnumerable<(int, string)> SitesOf(int layer, string g) => Inkling2LoraFixture.SitesOf(layer).Select(s => s.Proj).Where(p =>
        g.StartsWith("experts:", StringComparison.Ordinal) ? p.StartsWith("mlp.experts.", StringComparison.Ordinal) && p.EndsWith(g["experts:".Length..], StringComparison.Ordinal)
        : g == "controllers:*" ? p.StartsWith("controllers.", StringComparison.Ordinal)
        : g.StartsWith("controllers:", StringComparison.Ordinal) ? p.StartsWith("controllers." + g["controllers:".Length..] + ".", StringComparison.Ordinal)
        : p == g).Select(p => (layer, p));

    /// <summary>The 16-bit activation arms run the per-site oracle on a prelude local layer and a looped global layer (every site kind, both passes).</summary>
    public static IEnumerable<object[]> SiteLayerActCases()
    {
        foreach (var c in SiteLayerCases()) yield return [c[0], c[1], Inkling2ActFormat.F32];
        // 16-bit arms: every site of prelude layer 0 (local: q / k / v all read one normed input); the attention sites of prelude layer 1 (global: q, k and v read three
        // different normed inputs, and the k / v conv projections exist); on looped layer 3 the expert kinds, the router and the four controllers together. Each must clear 3x
        // the floor (asserted); the looped layer's single attention sites do not (measured), and run together in SixteenBitArms_OneLayerAllSites_BothTmpModes_MatchTheMergedWeights.
        foreach (var act in new[] { Inkling2ActFormat.F16, Inkling2ActFormat.Bf16 })
        {
            // BF16 (floor 1e-2): the layer-0 sink and router and the layer-1 q / k / k_conv deltas move their layer by under 3x the floor (measured 0.009-0.024), and the layer-1 v
            // delta sits on a top-k near tie that BF16 rounding flips (selections differ): those run on F16 only.
            // #2412: so does the layer-1 v_conv_proj delta (measured with the flip diagnostic on this fixture: BF16 keeps token 5 of slot 1 and token 8 of slot 2 on the BASE selection while the merged model's
            // exact weights cross the tie; F16 and F32 show 0 hook-vs-merged flips), so BF16 has no layer-1 case here and F16 / F32 carry it.
            bool bf = act == Inkling2ActFormat.Bf16;
            foreach (var c in SiteLayerCases())
                if ((int)c[0] == 0 && !(bf && (string)c[1] is "attn_sink_proj" or "mlp.gate")) yield return [c[0], c[1], act];
            foreach (string s in bf ? Array.Empty<string>() : new[] { "q_proj", "k_proj", "v_proj", "k_conv_proj", "v_conv_proj" }) yield return [1, s, act];
            foreach (string s in new[] { "experts:gate_proj", "experts:up_proj", "experts:down_proj", "mlp.gate", "controllers:*" }) yield return [3, s, act];
        }
    }

    // Per-trace oracle (relative L2 at the first layer output the adapter touches): nothing chaotic happens upstream, so the floor is about one activation rounding.
    // Measured floors (PR body): F32 max 4.2e-4 (k_proj / v_proj: the F16 KV and the BF16 conv inputs digitize accumulation-order drift), F16 max 1.2e-3, BF16 max 6.6e-3; none scales with the effect.
    private static float TraceFloor(Inkling2ActFormat act) => act switch { Inkling2ActFormat.F32 => 6e-4f, Inkling2ActFormat.F16 => 1.6e-3f, _ => 1e-2f };
    private const float TraceFrac = 0.02f, TraceMinEffectFactor = 3f;

    private sealed record Traced(List<(string Name, float[] Data)> Traces, Dictionary<int, List<int>> Sel);

    private static Traced VkTraced(VulkanInkling2TransformerModel m, ILoraAdapter? adapter, IReadOnlyList<ImageSpan>? images = null)
    {
        var traces = new List<(string, float[])>();
        m.Trace = (n, d, _, _) => traces.Add((n, d));
        try { return new Traced(traces, VkRun(m, adapter, images).Sel); }
        finally { m.Trace = null; }
    }

    /// <summary>The trace that layer <paramref name="layer"/>'s output lands in on its first visit (controllers act from the second pass only).</summary>
    private static string FirstTraceOf(int layer, bool controllers) =>
        controllers ? $"pass1.l{layer}"
        : layer < Inkling2LoraFixture.LoopStart ? $"pre.l{layer}"
        : layer < Inkling2LoraFixture.LoopEnd ? $"pass0.l{layer}" : $"post.l{layer}";

    private static int SlotOf(string trace)
    {
        int l = int.Parse(trace[(trace.LastIndexOf('l') + 1)..]);
        return trace.StartsWith("pass1.", StringComparison.Ordinal) ? Inkling2LoraFixture.NumLayers + (l - Inkling2LoraFixture.LoopStart) : l;
    }

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
        return Math.Sqrt(num / den);
    }

    /// <summary>
    /// Per-trace hook vs merged with the adapter on ONE layer: every trace before the first one the merged weights change must be bitwise equal across base, hook and merged (a wrong-layer
    /// or early application shows there); at that trace the layer's expert selections must agree, and the hook output must match the merged output to about one activation rounding.
    /// </summary>
    private sealed record TraceVerdict(string FirstName, string ExpectedName, string? EarlyChange, bool SameSelections, int Slot, double Effect, double Err, double Bound,
        string LastName, double LastEffect, double LastErr, double LastBound)
    {
        /// <summary>Why the hook fails the oracle (null = it passes).</summary>
        public string? Failure(double margin = 1) =>
            FirstName != ExpectedName ? $"the merged weights first change trace '{FirstName}', expected '{ExpectedName}'"
            : EarlyChange is not null ? $"the hook changed '{EarlyChange}', before the adapted layer"
            : !SameSelections ? $"slot {Slot} selections differ between hook and merged"
            : Err > margin * Bound ? $"the hook differs from the merged weights at '{FirstName}' by relL2 {Err:E2} (effect {Effect:E2}); bound {Bound:E2} x {margin}"
            : LastErr > margin * LastBound ? $"the hook differs from the merged weights at the layer's last visit '{LastName}' by relL2 {LastErr:E2} (effect {LastEffect:E2}); bound {LastBound:E2} x {margin}"
            : null;
    }

    /// <summary>
    /// The last visit of a looped layer (pass 1) is downstream of the first: the hook-vs-merged drift of the first visit and the layers in between is carried into it, so its floor is
    /// a multiple of the first-visit floor (measured, see the PR body). Checking it catches a delta dropped on a later pass, which the first visit cannot see.
    /// </summary>
    private const float LastVisitFloorFactor = 4f, LastVisitFrac = 0.005f;

    /// <summary>The trace of layer <paramref name="layer"/>'s last visit (pass 1 for the looped layers).</summary>
    private static string LastTraceOf(int layer) =>
        layer >= Inkling2LoraFixture.LoopStart && layer < Inkling2LoraFixture.LoopEnd ? $"pass1.l{layer}" : FirstTraceOf(layer, false);

    /// <summary>Measures the per-trace oracle (see <see cref="PerTrace"/>); <paramref name="configure"/> runs on the hook model (mutants, tmp mode).</summary>
    private TraceVerdict MeasureTrace(Inkling2LoraFixture fx, ILoraAdapter adapter, int layer, bool controllers, Inkling2ActFormat act,
        IReadOnlyList<ImageSpan>? images = null, int chunk = 128, Action<VulkanInkling2TransformerModel>? configure = null)
    {
        var opt = Opt(act, chunk);
        var m = Vk(fx, opt);
        Traced b = VkTraced(m, null, images);
        configure?.Invoke(m);
        Traced h = VkTraced(m, adapter, images);
        var mfx = FxLike(fx);
        mfx.Merge(adapter);
        mfx.AssertMergedIsExact();
        Traced o = VkTraced(Vk(mfx, opt), null, images);
        Assert.Equal(b.Traces.Select(t => t.Name), o.Traces.Select(t => t.Name));
        Assert.Equal(b.Traces.Select(t => t.Name), h.Traces.Select(t => t.Name));
        int first = Enumerable.Range(0, b.Traces.Count).First(i => !b.Traces[i].Data.AsSpan().SequenceEqual(o.Traces[i].Data));
        string name = b.Traces[first].Name;
        string? early = Enumerable.Range(0, first).Where(i => !h.Traces[i].Data.AsSpan().SequenceEqual(b.Traces[i].Data)).Select(i => h.Traces[i].Name).FirstOrDefault();
        int slot = SlotOf(name), K = Inkling2LoraFixture.TopK;
        bool same = h.Sel[slot].Count == o.Sel[slot].Count
                    && Enumerable.Range(0, h.Sel[slot].Count / K).All(t => h.Sel[slot].GetRange(t * K, K).Order().SequenceEqual(o.Sel[slot].GetRange(t * K, K).Order()));
        double effect = RelL2(o.Traces[first].Data, b.Traces[first].Data), err = RelL2(h.Traces[first].Data, o.Traces[first].Data);
        string lastName = LastTraceOf(layer);
        int last = Enumerable.Range(0, b.Traces.Count).Last(i => b.Traces[i].Name == lastName);
        double lastEffect = 0, lastErr = 0, lastBound = double.PositiveInfinity;
        if (last > first && act == Inkling2ActFormat.F32)   // the 16-bit arms flip top-k near ties by pass 1 (measured); the pass wiring is the same C# on every arm
        {
            lastEffect = RelL2(o.Traces[last].Data, b.Traces[last].Data);
            lastErr = RelL2(h.Traces[last].Data, o.Traces[last].Data);
            lastBound = LastVisitFloorFactor * TraceFloor(act) + LastVisitFrac * lastEffect;   // measured F32 last-visit errors: 1.8e-4 .. 2.4e-3, none proportional to the effect
        }
        return new TraceVerdict(name, FirstTraceOf(layer, controllers), early, same, slot, effect, err, TraceFloor(act) + TraceFrac * effect, lastName, lastEffect, lastErr, lastBound);
    }

    private TraceVerdict PerTrace(Inkling2LoraFixture fx, ILoraAdapter adapter, int layer, bool controllers, Inkling2ActFormat act, string what,
        bool? tmpBf16 = null, IReadOnlyList<ImageSpan>? images = null, int chunk = 128)
    {
        var v = MeasureTrace(fx, adapter, layer, controllers, act, images, chunk, m => m.LoraTmpBf16Override = tmpBf16);
        _output.WriteLine($"{what}: at '{v.FirstName}' effect relL2 {v.Effect:E2}, hook vs merged relL2 {v.Err:E2} ({v.Err / v.Effect:P2} of the effect), bound {v.Bound:E2}"
            + (double.IsFinite(v.LastBound) ? $"; last visit '{v.LastName}' effect {v.LastEffect:E2}, hook vs merged {v.LastErr:E2}, bound {v.LastBound:E2}" : ""));
        Assert.True(v.Failure() is null, $"{what}: {v.Failure()}");
        Assert.True(v.Effect > TraceMinEffectFactor * TraceFloor(act), $"{what}: the merged adapter moves '{v.FirstName}' by relL2 {v.Effect:E2}, under {TraceMinEffectFactor}x the floor: the oracle could not fail");
        return v;
    }

    /// <summary>
    /// The single-site adapter, as strong as the exact-merge headroom allows (a weak site would sit under the floor): the dense sites rank 16, 7 entries per A row, gain 10 (at most 70
    /// grid steps of the 77 the Q8_0 anchors leave); the controllers rank 5, gain 10 (50 of their 56); the expert banks rank 5, gain 3 (a 0.5 expert scale doubles the merged delta).
    /// </summary>
    internal static LoraAdapter SiteAdapter(Inkling2LoraFixture fx, int layer, string site)
        => site.StartsWith("experts:", StringComparison.Ordinal) ? fx.BuildGridAdapter($"{layer}-{site}", SitesOf(layer, site), 5, gain: 3)
        : site.StartsWith("controllers:", StringComparison.Ordinal) ? fx.BuildGridAdapter($"{layer}-{site}", SitesOf(layer, site), 5, gain: 10)
        : fx.BuildGridAdapter($"{layer}-{site}", SitesOf(layer, site), 16, nnzPerRow: 7, gain: 10);

    /// <summary>One site (an expert kind = every expert of the layer; a controller kind = its down / gain / forget) on one layer, alone: hook == merged at that layer's output.</summary>
    [SkippableTheory]
    [MemberData(nameof(SiteLayerActCases))]
    public void SingleSite_OnOneLayer_MatchesTheMergedWeights(int layer, string site, Inkling2ActFormat act)
    {
        var fx = Fx();
        using var adapter = SiteAdapter(fx, layer, site);
        PerTrace(fx, adapter, layer, site.StartsWith("controllers:", StringComparison.Ordinal), act, $"{act} layer {layer} {site}");
    }

    /// <summary>
    /// Each mutant against the per-site oracle it targets (single-site adapter on looped global layer 3, which has every site kind and both passes): the oracle must reject it by at least 4x.
    /// </summary>
    public static IEnumerable<object[]> TraceMutants() =>
    [
        ["SkipSite", "q_proj", "q_proj"], ["SkipSite", "k_proj", "k_proj"], ["SkipSite", "v_proj", "v_proj"], ["SkipSite", "o_proj", "o_proj"], ["SkipSite", "gate_attn", "gate_attn"],
        ["SkipSite", "attn_sink_proj", "attn_sink_proj"], ["SkipSite", "rel_proj", "rel_proj"], ["SkipSite", "k_conv_proj", "k_conv_proj"], ["SkipSite", "v_conv_proj", "v_conv_proj"],
        ["SkipSite", "mlp.gate", "mlp.gate"], ["SkipSite", "mlp.experts.*.gate_proj", "experts:gate_proj"], ["SkipSite", "mlp.experts.*.up_proj", "experts:up_proj"],
        ["SkipSite", "mlp.experts.*.down_proj", "experts:down_proj"], ["SkipSite", "controllers.*", "controllers:attn"],
        ["WrongLayer", null!, "q_proj"], ["Pass0Only", null!, "controllers:mlp"], ["Pass0Only", null!, "q_proj@2"], ["Pass0Only", null!, "v_proj"], ["Pass0Only", null!, "o_proj"],
        ["Pass0Only", null!, "experts:down_proj"], ["Pass0Only", null!, "experts:gate_proj"],
        ["SwapGateUp", null!, "experts:gate_proj"],
        // shader placement (spec-constant mutants of the expert LoRA kernels): every expert scale is 0.5 or 1, so a delta on the wrong side of it, or outside the routing weight, moves
        ["DeltaBeforeExpertScale", null!, "experts:gate_proj"], ["DeltaBeforeExpertScale", null!, "experts:up_proj"], ["DeltaBeforeExpertScale", null!, "experts:down_proj"],
        ["DownDeltaAfterRoutingWeight", null!, "experts:down_proj"],
    ];

    [SkippableTheory]
    [MemberData(nameof(TraceMutants))]
    public void Mutant_FailsThePerSiteOracle(string mutantName, string? mutSite, string site)
    {
        // "site@layer" picks another layer (default looped layer 3). Pass0Only on q_proj runs on layer 2: on layer 3 the pass-1 q delta moves its output by only 1.9x the
        // last-visit bound (measured 6.7e-3 vs 3.5e-3; the parity test still fails it, but not by the 4x margin).
        int layer = 3;
        if (site.Split('@') is [var sn, var ln]) { site = sn; layer = int.Parse(ln); }
        var fx = Fx();
        using var adapter = SiteAdapter(fx, layer, site);
        var v = MeasureTrace(fx, adapter, layer, site.StartsWith("controllers:", StringComparison.Ordinal), Inkling2ActFormat.F32,
            configure: m => { m.LoraMut = Enum.Parse<VulkanInkling2TransformerModel.LoraMutantVk>(mutantName); m.LoraMutSite = mutSite; });
        string? why = v.Failure(margin: 4);
        _output.WriteLine($"{mutantName} {mutSite} on layer {layer} {site}: {why ?? "SURVIVED"} (first visit err {v.Err:E2}, bound {v.Bound:E2}, {v.Err / v.Bound:F1}x; last visit err {v.LastErr:E2}, bound {v.LastBound:E2}, {v.LastErr / v.LastBound:F1}x)");
        Assert.True(why is not null, $"{mutantName} {mutSite} survived the per-site oracle: err {v.Err:E2} under 4x the bound {v.Bound:E2}");
    }

    /// <summary>Every site of a looped global layer at rank 70 through both tmp modes on each 16-bit arm (the end-to-end tmp check is the F32 arm's).</summary>
    [SkippableTheory]
    [InlineData(Inkling2ActFormat.F16, true)]
    [InlineData(Inkling2ActFormat.F16, false)]
    [InlineData(Inkling2ActFormat.Bf16, true)]
    [InlineData(Inkling2ActFormat.Bf16, false)]
    public void SixteenBitArms_OneLayerAllSites_BothTmpModes_MatchTheMergedWeights(Inkling2ActFormat act, bool bf16Tmp)
    {
        var fx = Fx();
        var sites = Inkling2LoraFixture.SitesOf(3).Select(s => (3, s.Proj)).Where(s => !s.Proj.StartsWith("controllers.", StringComparison.Ordinal));
        using var adapter = fx.BuildGridAdapter("l3", sites, 70);
        PerTrace(fx, adapter, 3, false, act, $"{act} act, layer 3 all sites, rank 70, {(bf16Tmp ? "BF16" : "F32")} tmp", tmpBf16: bf16Tmp);
    }

    /// <summary>Continuing the sequence state under another adapter, the base model or a zero-scale adapter is refused (#2143); position 0 restarts it; the mutant lets it through.</summary>
    [SkippableFact]
    public void CrossAdapterContinuation_IsRefused_AndPositionZeroRestarts()
    {
        var vk = Vk(Fx(), Opt(Inkling2ActFormat.F32));
        using var a = Inkling2LoraFixture.BuildAdapter("a", Inkling2LoraFixture.AllSites(), 5, 7f, seed: 11);
        using var c = Inkling2LoraFixture.BuildAdapter("c", Inkling2LoraFixture.AllSites(), 5, 7f, seed: 29);
        using var zero = Inkling2LoraFixture.BuildAdapter("zero", Inkling2LoraFixture.AllSites(), 5, alpha: 0f);
        var m = (IModel)vk;
        int n = Prompt.Length;
        using (var _ = m.Forward(Prompt, Enumerable.Range(0, n).ToArray(), -1, null, a, null, true)) { }
        using (var _ = m.Forward([4], [n], -1, null, a, null, true)) { }
        foreach (var other in new ILoraAdapter?[] { c, null, zero })
            Assert.Throws<LoraStateConflictException>(() => { using var _ = m.Forward([4], [n + 1], -1, null, other, null, true); });
        using (var _ = m.Forward([4], [n + 1], -1, null, a, null, true)) { }
        using (var _ = m.Forward(Prompt, Enumerable.Range(0, n).ToArray(), -1, null, c, null, true)) { }
        vk.LoraNoOwnershipGuard = true;
        try { using var _ = m.Forward([4], [n], -1, null, null, null, true); } finally { vk.LoraNoOwnershipGuard = false; }
    }

    /// <summary>Image + LoRA on the 16-bit default arm, per trace: the adapter on layer 0 sees the injected image rows (chunk 5: the image straddles the boundary).</summary>
    [SkippableFact]
    public void ImagePlusLora_F16_FirstLayer_MatchesTheMergedWeights()
    {
        var fx = Fx();
        var spans = new[] { new ImageSpan(3, MakeImage(4)) };
        using var adapter = fx.BuildGridAdapter("img0", Inkling2LoraFixture.SitesOf(0).Select(s => (0, s.Proj)), 5);
        PerTrace(fx, adapter, 0, false, Inkling2ActFormat.F16, "F16 act, image + LoRA on layer 0", images: spans, chunk: 5);
        var drop = MeasureTrace(fx, adapter, 0, false, Inkling2ActFormat.F16, spans, 5, m => m.LoraMut = VulkanInkling2TransformerModel.LoraMutantVk.DropOnImages);
        _output.WriteLine($"DropOnImages (F16, per trace): {drop.Failure(margin: 4) ?? "SURVIVED"}");
        Assert.True(drop.Failure(margin: 4) is not null, "the image-path-drops-the-adapter mutant survived the per-trace oracle");
    }

    // ───────────────────────────── all sites: ranks, activation arms, tmp modes ─────────────────────────────

    [SkippableTheory]
    [InlineData(Inkling2ActFormat.F32, 5, 0)]
    [InlineData(Inkling2ActFormat.F32, 40, 0)]   // above the 32-rank cap of the other Vulkan LoRA kernels
    [InlineData(Inkling2ActFormat.F32, 70, 0)]
    [InlineData(Inkling2ActFormat.F32, 70, 32)]  // every nonzero factor at rank >= 32: a rank cap at 32 drops the whole adapter
    public void AllSites_AnyRank_EachActivationArm_MatchTheMergedWeights(Inkling2ActFormat act, int rank, int minRank)
    {
        var fx = Fx();
        using var adapter = SeparatedGrid("all", Inkling2LoraFixture.AllSites(), rank, minRank);
        var m = Vk(fx, Opt(act));
        HookVsMerged(fx, adapter, act, $"{act} act, rank {rank}{(minRank > 0 ? $" (ranks >= {minRank} only)" : "")}", model: m);
        Assert.True(m.LoraDenseDispatches > 0 && m.LoraExpertDispatches > 0, "the dense and the expert-indexed delta kernels must both have run");
    }

    /// <summary>The stage-1 tmp end to end: BF16 (the default) and the F32 opt-out (<c>DOTLLM_LORA_TMP=f32</c>), all sites, rank 40, F32 activations (the 16-bit arms run the tmp modes per trace).</summary>
    [SkippableTheory]
    [InlineData(Inkling2ActFormat.F32, true)]
    [InlineData(Inkling2ActFormat.F32, false)]
    public void Stage1Tmp_Bf16Default_AndF32OptOut_MatchTheMergedWeights(Inkling2ActFormat act, bool bf16)
    {
        var fx = Fx();
        using var adapter = SeparatedGrid("all", Inkling2LoraFixture.AllSites(), 40);
        HookVsMerged(fx, adapter, act, $"{act} act, {(bf16 ? "BF16" : "F32")} tmp", tmpBf16: bf16);
    }

    [SkippableFact]
    public void Chunked_Prefill_MatchesTheMergedWeights_AndTheSingleChunk()
    {
        // MaxChunk 5 splits the 12-token prompt into 5 + 5 + 2: a chunk-0-only bug, or a stale per-chunk delta buffer, shows against the merged model and the single-chunk run.
        var fx = Fx();
        using var adapter = SeparatedGrid("all", Inkling2LoraFixture.AllSites(), 5);
        var (effect, _, _) = HookVsMerged(fx, adapter, Inkling2ActFormat.F32, "chunked (5)", chunk: 5);
        float[] chunked = VkRun(Vk(fx, Opt(Inkling2ActFormat.F32, 5)), adapter).Logits, whole = VkRun(Vk(fx, Opt(Inkling2ActFormat.F32)), adapter).Logits;
        float err = MaxAbs(chunked, whole);
        _output.WriteLine($"chunked vs whole: err {err:G3}, effect {effect:G4}");
        Assert.True(err < Floor + F32Frac * effect, $"chunked adapted prefill differs from the single-chunk one by {err}");
    }

    /// <summary>
    /// The production path: every other test runs with the route / trace hooks, which submit and wait mid-command-buffer (between the route kernel writing <c>_sel</c> and the expert
    /// delta kernels reading it). Here the default factors and the default (BF16) tmp run through a plain forward with no hook on each activation arm, and must equal the hooked run
    /// bitwise: a missing barrier that the flushes would hide shows as a difference.
    /// </summary>
    [SkippableTheory]
    [InlineData(Inkling2ActFormat.F32)]
    [InlineData(Inkling2ActFormat.F16)]
    [InlineData(Inkling2ActFormat.Bf16)]
    public void UnhookedDefaultPath_IsBitwiseEqualToTheHookedRun(Inkling2ActFormat act)
    {
        var fx = Fx();
        using var adapter = SeparatedGrid("all", Inkling2LoraFixture.AllSites(), 40);
        var m = Vk(fx, Opt(act));
        float[] hooked = VkRun(m, adapter).Logits;   // RouteTrace: a submit-and-wait after every route kernel
        m.ResetSequenceState();
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        float[] plain;
        using (var r = ((IModel)m).Forward(Prompt, pos, -1, null, adapter))
            plain = new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray();
        float[] baseLogits = VkRun(m, null).Logits;
        _output.WriteLine($"{act}: unhooked vs hooked max diff {MaxAbs(plain, hooked):G3}, effect {MaxAbs(plain, baseLogits):G4}");
        Assert.True(MaxAbs(plain, baseLogits) > MinEffect, "the plain forward dropped the adapter");
        Assert.True(plain.AsSpan().SequenceEqual(hooked), $"{act}: the unhooked forward differs from the hooked one by {MaxAbs(plain, hooked)}: a barrier the mid-buffer flushes hide");
    }

    /// <summary>
    /// #2215, device-free: the declared site names are exactly what <see cref="Inkling2Lora"/> admits (every declared name classifies, every admitted name of the fixture is
    /// declared-by-pattern), and Inkling 2's own uploader stages every admitted site of every layer (dense units and expert-indexed units) with no name filter: an adapter on
    /// all of them passes the uploader's disposition pass, and a region-scoped entry is refused by name rather than skipped.
    /// </summary>
    [Fact]
    public void Uploader_StagesEveryAdmittedSite_NoNameFilter()
    {
        foreach (string n in VulkanInkling2TransformerModel.VulkanLoraSiteNames)
            Assert.NotEqual(Inkling2Lora.SiteKind.None, Inkling2Lora.Classify(n));
        foreach (var (_, proj) in Inkling2LoraFixture.AllSites())
            Assert.True(VulkanInkling2TransformerModel.IsVulkanLoraSiteName(proj), proj);
        Assert.False(VulkanInkling2TransformerModel.IsVulkanLoraSiteName("attn_q_clip"));
        using var all = Inkling2LoraFixture.BuildAdapter("all", Inkling2LoraFixture.AllSites(), 3, Alpha);
        VulkanInkling2LoraAdapter.Admit(all, VulkanLoraAdapter.FactorFormat.F16, Inkling2LoraFixture.NumLayers, uint.MaxValue);   // runs the uploader's per-entry disposition pass
        foreach (var (_, proj, _, _) in all.EnumerateWeights()!)
            Assert.Equal(VulkanLoraAdapter.SiteDisposition.Upload, VulkanLoraAdapter.DispositionOf(proj, LoraRegion.Any, VulkanInkling2TransformerModel.LoraSiteContract));
        var scoped = new LoraAdapter("scoped", 2, 2f, ["x"]);
        scoped.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(Inkling2LoraFixture.QW * 2L), LoraAdapter.AllocAligned(2L * Inkling2LoraFixture.Hidden),
            Inkling2LoraFixture.Hidden, Inkling2LoraFixture.QW), Enum.GetValues<LoraRegion>().First(r => r != LoraRegion.Any));
        var ex = Assert.Throws<LoraNotSupportedException>(() => VulkanInkling2LoraAdapter.Admit(scoped, VulkanLoraAdapter.FactorFormat.F16, Inkling2LoraFixture.NumLayers, uint.MaxValue));
        Assert.Contains("q_proj", ex.Message);
        scoped.Dispose();
    }
    /// <summary>
    /// A layer-site DoRA adapter is admitted by the uploader (#2516; it used to be refused by name): its magnitudes become device g tables. Without a g provider the upload refuses rather than running the
    /// magnitude as plain LoRA (the model always supplies one), so a magnitude can never be dropped silently.
    /// </summary>
    [Fact]
    public void Uploader_AdmitsDora_AndNeverDropsAMagnitudeSilently()
    {
        using var fx = new Inkling2LoraFixture();
        using var dora = fx.BuildDoraAdapter("dora-admit", [(0, "q_proj"), (2, "mlp.experts.1.down_proj")], 2, 2f, out _);
        VulkanInkling2LoraAdapter.Admit(dora, VulkanLoraAdapter.FactorFormat.F16, Inkling2LoraFixture.NumLayers, uint.MaxValue);   // no refusal
        Assert.True(dora.HasDora);
    }

    /// <summary>Upload-time failures are admission-time refusals (no device needed): a factor outside F16 after the alpha / rank fold, and a layer slab over the storage-buffer range.</summary>
    [Fact]
    public void Admit_RefusesF16OverflowAndOversizedSlabs_ByName_BeforeAnyDeviceWork()
    {
        using var big = Inkling2LoraFixture.BuildAdapter("big", [(2, "q_proj")], 5, alpha: 5e6f);   // scale 1e6: B * 1e6 leaves the F16 range
        var ex = Assert.Throws<LoraNotSupportedException>(() => VulkanInkling2LoraAdapter.Admit(big, VulkanLoraAdapter.FactorFormat.F16, Inkling2LoraFixture.NumLayers, uint.MaxValue));
        Assert.Contains("layer 2 'q_proj'", ex.Message);
        Assert.Contains("F16", ex.Message);
        VulkanInkling2LoraAdapter.Admit(big, VulkanLoraAdapter.FactorFormat.BF16, Inkling2LoraFixture.NumLayers, uint.MaxValue);   // BF16 holds it

        using var all = Inkling2LoraFixture.BuildAdapter("all", Inkling2LoraFixture.AllSites(), 5, Alpha);
        VulkanInkling2LoraAdapter.Admit(all, VulkanLoraAdapter.FactorFormat.F16, Inkling2LoraFixture.NumLayers, uint.MaxValue);
        var over = Assert.Throws<LoraNotSupportedException>(() => VulkanInkling2LoraAdapter.Admit(all, VulkanLoraAdapter.FactorFormat.F16, Inkling2LoraFixture.NumLayers, 4096));
        Assert.Contains("layer 0", over.Message);
        Assert.Contains("storage-buffer range", over.Message);
    }

    /// <summary>A bad <c>DOTLLM_VK_LORA_FACTORS</c> is an admission refusal (<see cref="LoraNotSupportedException"/>) before the sequence moves; the adapter's device bytes are counted.</summary>
    [SkippableFact]
    public void BadFactorEnvironment_IsRefusedAtAdmission_AndAdapterBytesAreCounted()
    {
        var m = Vk(Fx(grid: false), Opt(Inkling2ActFormat.F16));
        using var adapter = Inkling2LoraFixture.BuildAdapter("e", Inkling2LoraFixture.AllSites(), 5, Alpha);
        string? old = Environment.GetEnvironmentVariable("DOTLLM_VK_LORA_FACTORS");
        Environment.SetEnvironmentVariable("DOTLLM_VK_LORA_FACTORS", "f8");
        try
        {
            var ex = Assert.Throws<LoraNotSupportedException>(() => ((IModel)m).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, adapter));
            Assert.Contains("DOTLLM_VK_LORA_FACTORS", ex.Message);
            Assert.Equal(0, m.Length);
        }
        finally { Environment.SetEnvironmentVariable("DOTLLM_VK_LORA_FACTORS", old); }
        long before = m.ComputeMemoryBytes;
        VkRun(m, adapter);
        long added = m.ComputeMemoryBytes - before;
        _output.WriteLine($"adapter device bytes {m.LastLoraDeviceBytes}, compute bytes grew by {added}");
        Assert.True(m.LastLoraDeviceBytes > 0 && added >= m.LastLoraDeviceBytes, $"the adapter's {m.LastLoraDeviceBytes} device bytes are not counted (grew by {added})");
    }

    internal static LoraAdapter DoraAdapter()
    {
        var a = new LoraAdapter("dora", 2, 2f, ["q_proj"]);
        nint m = LoraAdapter.AllocAligned(Inkling2LoraFixture.QW);
        new Span<float>((void*)m, Inkling2LoraFixture.QW).Fill(1f);
        a.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(Inkling2LoraFixture.QW * 2L), LoraAdapter.AllocAligned(2L * Inkling2LoraFixture.Hidden),
            Inkling2LoraFixture.Hidden, Inkling2LoraFixture.QW, MagnitudeHandle: m));
        Assert.True(a.HasDora);
        return a;
    }

    /// <summary>
    /// Token-by-token decode (T = 1 every step: the single-row kernels and the KV / conv-state carry): all sites, hook vs merged on F32 activations, after a 4-token prefill.
    /// Expert selections are compared over the whole run.
    /// </summary>
    [SkippableFact]
    public void TokenByTokenDecode_MatchesTheMergedWeights()
    {
        var fx = Fx();
        using var adapter = SeparatedGrid("all", Inkling2LoraFixture.AllSites(), 5);
        var opt = Opt(Inkling2ActFormat.F32);
        Out Decode(VulkanInkling2TransformerModel m, ILoraAdapter? a)
        {
            var sel = new Dictionary<int, List<int>>();
            m.RouteTrace = (slot, s) => { if (!sel.TryGetValue(slot, out var l)) sel[slot] = l = []; l.AddRange(s); };
            try
            {
                m.ResetSequenceState();
                var logits = new List<float>();
                using (var r = ((IModel)m).Forward(Prompt.AsSpan(0, 4), [0, 1, 2, 3], -1, null, a))
                    logits.AddRange(new ReadOnlySpan<float>((void*)r.DataPointer, 4 * r.Shape[1]).ToArray());
                for (int t = 4; t < Prompt.Length; t++)
                    using (var r = ((IModel)m).Forward(Prompt.AsSpan(t, 1), [t], -1, null, a))
                        logits.AddRange(new ReadOnlySpan<float>((void*)r.DataPointer, r.Shape[1]).ToArray());
                return new Out(logits.ToArray(), sel);
            }
            finally { m.RouteTrace = null; }
        }
        var m = Vk(fx, opt);
        Out b = Decode(m, null), h = Decode(m, adapter);
        var mfx = FxLike(fx);
        mfx.Merge(adapter);
        mfx.AssertMergedIsExact();
        Out o = Decode(Vk(mfx, opt), null);
        AssertSameSelections(o, h, "decode");
        float effect = MaxAbs(o.Logits, b.Logits), err = MaxAbs(o.Logits, h.Logits), bound = Floor + F32Frac * effect;
        _output.WriteLine($"token-by-token decode: effect {effect:G4}, hook vs merged {err:G3} ({err / effect:P2}), bound {bound:G3}");
        Assert.True(effect > MinEffect);
        Assert.True(err <= bound, $"decode: the hook differs from the merged weights by {err} (effect {effect}); bound {bound}");
    }

    // ───────────────────────────── NVFP4 expert banks (the production format of Inkling-2-Mini) ─────────────────────────────

    public static IEnumerable<object[]> Nvfp4SiteCases()
    {
        foreach (var act in new[] { Inkling2ActFormat.F32, Inkling2ActFormat.F16, Inkling2ActFormat.Bf16 })
            foreach (int layer in new[] { 0, 3 })
                foreach (string s in new[] { "experts:gate_proj", "experts:up_proj", "experts:down_proj" })
                    yield return [layer, s, act];
    }

    /// <summary>The NVFP4 LoRA shader variants (gate / up and down), per expert kind and layer, hook vs merged per trace: the merged NVFP4 bank is exact (see <see cref="Inkling2LoraFixture.Nvfp4Experts"/>).</summary>
    [SkippableTheory]
    [MemberData(nameof(Nvfp4SiteCases))]
    public void Nvfp4Experts_SingleSite_MatchTheMergedWeights(int layer, string site, Inkling2ActFormat act)
    {
        var fx = Fx(nvfp4: true);
        using var adapter = SiteAdapter(fx, layer, site);
        PerTrace(fx, adapter, layer, false, act, $"NVFP4 {act} layer {layer} {site}");
    }

    [SkippableFact]
    public void Nvfp4Experts_AllSites_MatchTheMergedWeights_ThroughTheNvfp4Kernels()
    {
        var fx = Fx(nvfp4: true);
        using var adapter = SeparatedGrid("all", Inkling2LoraFixture.AllSites(), 5, nvfp4: true);
        var m = Vk(fx, Opt(Inkling2ActFormat.F32));
        HookVsMerged(fx, adapter, Inkling2ActFormat.F32, "NVFP4 experts, all sites", model: m);
        Assert.Contains(m.KernelKeysForTests, k => k.StartsWith("moeuplora|nvfp4|1", StringComparison.Ordinal));
        Assert.Contains(m.KernelKeysForTests, k => k.StartsWith("moedownlora|nvfp4|1", StringComparison.Ordinal));
    }

    public static IEnumerable<object[]> Nvfp4Mutants() =>
    [
        ["SwapGateUp", "experts:gate_proj"], ["DeltaBeforeExpertScale", "experts:gate_proj"], ["DeltaBeforeExpertScale", "experts:down_proj"],
        ["DownDeltaAfterRoutingWeight", "experts:down_proj"], ["SkipSite", "experts:up_proj"],
    ];

    [SkippableTheory]
    [MemberData(nameof(Nvfp4Mutants))]
    public void Nvfp4Mutant_FailsThePerSiteOracle(string mutantName, string site)
    {
        const int layer = 3;
        var fx = Fx(nvfp4: true);
        using var adapter = SiteAdapter(fx, layer, site);
        string? mutSite = mutantName == "SkipSite" ? "mlp.experts.*." + site["experts:".Length..] : null;
        var v = MeasureTrace(fx, adapter, layer, false, Inkling2ActFormat.F32,
            configure: m => { m.LoraMut = Enum.Parse<VulkanInkling2TransformerModel.LoraMutantVk>(mutantName); m.LoraMutSite = mutSite; });
        string? why = v.Failure(margin: 4);
        _output.WriteLine($"NVFP4 {mutantName} on layer {layer} {site}: {why ?? "SURVIVED"} (err {v.Err:E2}, bound {v.Bound:E2}, {v.Err / v.Bound:F1}x)");
        Assert.True(why is not null, $"NVFP4 {mutantName} survived the per-site oracle");
    }

    [Fact]
    public void LoraTmpEnvironment_ParsesF32Bf16AndDefault_AndRejectsTheRest()
    {
        Assert.True(VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(null));
        Assert.True(VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(""));
        Assert.True(VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv("BF16"));
        Assert.False(VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv("f32"));
        Assert.Throws<ArgumentException>(() => VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv("f16"));
    }

    // ───────────────────────────── identity, factor formats ─────────────────────────────

    [SkippableFact]
    public void NullAdapter_AndZeroScale_AreIdenticalToTheBase()
    {
        var m = Vk(Fx(grid: false), Opt(Inkling2ActFormat.F16));
        float[] b = VkRun(m, null).Logits;
        using var zero = Inkling2LoraFixture.BuildAdapter("zero", Inkling2LoraFixture.AllSites(), 5, alpha: 0f);
        float[] z = VkRun(m, zero).Logits;
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], z[i]);
        using var live = Inkling2LoraFixture.BuildAdapter("live", Inkling2LoraFixture.AllSites(), 5, Alpha);
        Assert.True(MaxAbs(VkRun(m, live).Logits, b) > MinEffect);
        float[] again = VkRun(m, null).Logits;   // after an adapted forward the base is untouched
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], again[i]);
    }

    /// <summary>
    /// Factor narrowing (invisible to the grid adapter, whose factors are powers of two): random factors through F32 (the control) and BF16 / F16 storage, same model, same routing.
    /// </summary>
    [SkippableTheory]
    [InlineData(1, 0.05f)]   // BF16
    [InlineData(0, 0.01f)]   // F16
    public void NarrowFactors_StayAFractionOfTheEffect_AgainstF32Factors(int formatId, float frac)
    {
        var format = (VulkanLoraAdapter.FactorFormat)formatId;
        var fx = Fx(grid: false, q8Exact: true);
        var m = Vk(fx, Opt(Inkling2ActFormat.F32));
        using var adapter = SeparatedRandom(fx, 5, 0.15f);
        m.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32;
        Out f32 = VkRun(m, adapter);
        m.FactorFormatOverride = format;
        Out narrow = VkRun(m, adapter);
        Out b = VkRun(m, null);
        AssertSameSelections(f32, narrow, $"{format} factors");
        float effect = MaxAbs(f32.Logits, b.Logits), err = MaxAbs(f32.Logits, narrow.Logits);
        _output.WriteLine($"{format} factors vs F32 factors: {err:G3} ({err / effect:P2} of {effect:G4})");
        Assert.True(effect > MinEffect);
        Assert.True(err < Floor + frac * effect, $"{format} factors differ from F32 factors by {err} (effect {effect})");
    }

    // ───────────────────────────── images ─────────────────────────────

    private ImageEmbeddings MakeImage(int tokens)
    {
        var emb = new ImageEmbeddings(tokens, 1, Inkling2LoraFixture.Hidden, "fixture");
        _owned.Add(emb);
        var rng = new Random(5);
        var rows = emb.Rows;
        for (int i = 0; i < rows.Length; i++) rows[i] = (Half)(((float)rng.NextDouble() * 2f - 1f) * 1.5f);
        return emb;
    }

    [SkippableTheory]
    [InlineData(Inkling2ActFormat.F32)]
    public void ImagePlusLora_MatchesTheMergedWeights_AndTheDropMutantDies(Inkling2ActFormat act)
    {
        var fx = Fx();
        var spans = new[] { new ImageSpan(3, MakeImage(4)) };   // positions 3..6 straddle the chunk-5 boundary
        using var adapter = SeparatedGrid("img", Inkling2LoraFixture.AllSites(), 5);
        var m = Vk(fx, Opt(act, 5));
        var (effect, _, bound) = HookVsMerged(fx, adapter, act, $"{act} act, image + LoRA", chunk: 5, images: spans, model: m);
        Out o = Merged(fx, adapter, Opt(act, 5), spans);
        m.LoraMut = VulkanInkling2TransformerModel.LoraMutantVk.DropOnImages;
        Out dropped = VkRun(m, adapter, spans);
        m.LoraMut = VulkanInkling2TransformerModel.LoraMutantVk.None;
        float err = MaxAbs(dropped.Logits, o.Logits);
        _output.WriteLine($"DropOnImages: misses the merged oracle by {err:G4} ({err / bound:F1}x the bound; effect {effect:G4})");
        Assert.True(err > 4 * bound, "the image-path-drops-the-adapter mutant must fail the merged oracle");
    }

    // ───────────────────────────── CPU cross-check ─────────────────────────────

    // CPU vs Vulkan on the q8-exact fixture, F32 activations, identical selections: only accumulation order (and the F16 KV both store) separates them. Measured, see the PR body.
    private const float CpuTol = 1.5e-2f, CpuFrac = 0.01f;

    private Inkling2TransformerModel Cpu(Inkling2LoraFixture fx)
    {
        var file = GgufFile.Open(fx.WriteGguf(q8: false));   // q8-exact: the Vulkan model's exact weights as F32, no activation quantization in the CPU GEMM
        _owned.Add(file);
        var cpu = Inkling2TransformerModel.LoadFromGguf(file, GgufModelConfigExtractor.Extract(file.Metadata), ThreadingConfig.SingleThreaded, new Inkling2Options(ConvState: Inkling2ConvStateStorage.BF16));
        _owned.Add(cpu);
        return cpu;
    }

    /// <summary>
    /// The base Vulkan model matches the CPU reference on the q8-exact fixture with identical expert selections. (On the Q8_0 GGUF the CPU Q8_0 GEMM quantizes its input activations to Q8_0
    /// and the Vulkan GEMV does not: that, plus top-k flips it triggers, is the 0.38 base gap the first version of this suite measured. It is a property of the CPU kernel, not a Vulkan bug.)
    /// </summary>
    [SkippableFact]
    public void Base_MatchesTheCpu_OnTheQ8ExactFixture_WithIdenticalSelections()
    {
        var fx = Fx(grid: false, q8Exact: true);
        Out c = CpuRun(Cpu(fx), null), v = VkRun(Vk(fx, Opt(Inkling2ActFormat.F32)), null);
        AssertSameSelections(c, v, "base CPU vs Vulkan");
        float err = MaxAbs(c.Logits, v.Logits);
        _output.WriteLine($"base CPU vs Vulkan (q8-exact, F32 act): {err:G3}, min top-k margin {MinMargin(LastCpuScores):E2}");
        Assert.True(err < CpuTol, $"base Vulkan differs from the CPU by {err} on the q8-exact fixture");
    }

    // A near-tie top-k decision flips on any perturbation (the floors above), and a flip makes logit parity meaningless: the end-to-end tests draw their adapter seed so that the CPU
    // reference on the exact same weights (the merged grid fixture, or the q8-exact fixture with the adapter) keeps every top-k margin above this.
    private const float SeparatedMargin = 5e-3f;

    private float CpuMinMargin(Inkling2LoraFixture exactFx, ILoraAdapter? adapter)
    {
        CpuRun(Cpu(exactFx), adapter);
        return MinMargin(LastCpuScores);
    }

    /// <summary>The first grid adapter (seed 13 up) whose merged model routes every token with a top-k margin above <see cref="SeparatedMargin"/>.</summary>
    private LoraAdapter SeparatedGrid(string name, IEnumerable<(int, string)> sites, int rank, int minRank = 0, bool nvfp4 = false)
    {
        var list = sites.ToList();
        var gen = Fx(nvfp4: nvfp4);
        for (int seed = 13; seed < 64; seed++)
        {
            float margin;
            using (var probe = gen.BuildGridAdapter(name, list, rank, seed, minRank: minRank))
            {
                var mfx = FxLike(gen);
                mfx.Merge(probe);
                margin = CpuMinMargin(mfx, null);
            }
            if (margin <= SeparatedMargin) continue;
            _output.WriteLine($"{name} rank {rank}: grid seed {seed}, min top-k margin {margin:E2}");
            return gen.BuildGridAdapter(name, list, rank, seed, minRank: minRank);
        }
        throw new InvalidOperationException($"no grid adapter seed keeps the routing separated for {name} rank {rank}");
    }

    /// <summary>The first random-factor all-sites adapter (seed 11 up) whose CPU run on <paramref name="exactFx"/> keeps every top-k margin above <see cref="SeparatedMargin"/>.</summary>
    private LoraAdapter SeparatedRandom(Inkling2LoraFixture exactFx, int rank, float amplitude)
    {
        for (int seed = 11; seed < 64; seed++)
        {
            float margin;
            using (var probe = Inkling2LoraFixture.BuildAdapter("all", Inkling2LoraFixture.AllSites(), rank, Alpha, seed, amplitude))
                margin = CpuMinMargin(exactFx, probe);
            if (margin <= SeparatedMargin) continue;
            _output.WriteLine($"random rank {rank}: seed {seed}, min top-k margin {margin:E2}");
            return Inkling2LoraFixture.BuildAdapter("all", Inkling2LoraFixture.AllSites(), rank, Alpha, seed, amplitude);
        }
        throw new InvalidOperationException($"no random adapter seed keeps the routing separated at rank {rank}");
    }

    private static float MinMargin(Dictionary<int, float[]> scores)
    {
        float min = float.MaxValue;
        int E = Inkling2LoraFixture.Experts, K = Inkling2LoraFixture.TopK;
        foreach (var s in scores.Values)
            for (int t = 0; t < s.Length / E; t++)
            {
                var row = s.AsSpan(t * E, E).ToArray().OrderDescending().ToArray();
                min = Math.Min(min, row[K - 1] - row[K]);
            }
        return min;
    }

    /// <summary>The same random-factor adapter on the CPU and on Vulkan (q8-exact fixture, F32 activations, F32 factors): identical selections, then the adapted logits agree.</summary>
    [SkippableFact]
    public void AllSites_RandomFactors_MatchTheCpu_OnTheQ8ExactFixture()
    {
        var fx = Fx(grid: false, q8Exact: true);
        var vk = Vk(fx, Opt(Inkling2ActFormat.F32));
        vk.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32;
        using var adapter = SeparatedRandom(fx, 40, 0.1f);
        var cpu = Cpu(fx);
        Out cb = CpuRun(cpu, null), ca = CpuRun(cpu, adapter), va = VkRun(vk, adapter);
        AssertSameSelections(ca, va, "adapted CPU vs Vulkan");
        float effect = MaxAbs(ca.Logits, cb.Logits), err = MaxAbs(ca.Logits, va.Logits);
        _output.WriteLine($"adapted CPU vs Vulkan (q8-exact, F32 act, F32 factors): {err:G3} ({err / effect:P2} of {effect:G4}), min top-k margin {MinMargin(LastCpuScores):E2}");
        Assert.True(effect > MinEffect);
        Assert.True(err < CpuTol + CpuFrac * effect, $"adapted Vulkan differs from the CPU by {err} (effect {effect})");
    }

    // ───────────────────────────── interface, admission ─────────────────────────────

    [SkippableFact]
    public void InterfaceSurface_CarriesTheAdapter_ForwardBatchAndMtpOverloads()
    {
        var m = Vk(Fx(grid: false), Opt(Inkling2ActFormat.F32));
        using var adapter = Inkling2LoraFixture.BuildAdapter("i", Inkling2LoraFixture.AllSites(), 5, Alpha);
        Assert.True(((IModel)m).SupportsRuntimeLora);
        Assert.True(((IImageInputModel)m).SupportsImageLora);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        float[] viaForward = VkRun(m, adapter).Logits;
        float[] baseline = VkRun(m, null).Logits;
        int vocab = viaForward.Length / Prompt.Length;

        m.ResetSequenceState();
        using (var r = ((IModel)m).Forward(Prompt, pos, -1, null, adapter, (IMtpState?)null))
            Assert.True(MaxAbs(new ReadOnlySpan<float>((void*)r.DataPointer, viaForward.Length).ToArray(), viaForward) < 1e-6f);
        m.ResetSequenceState();
        using (var r = ((IModel)m).Forward(Prompt, pos, -1, null, adapter, (IMtpState?)null, true))
        {
            float[] last = new ReadOnlySpan<float>((void*)r.DataPointer, vocab).ToArray();
            Assert.True(MaxAbs(last, viaForward[^vocab..]) < 1e-6f);
        }
        m.ResetSequenceState();
        var req = new SequenceForwardRequest { TokenIds = Prompt, Positions = pos, KvCache = null!, Adapter = adapter, LastTokenLogitsOnly = true };
        var outs = ((IModel)m).ForwardBatch([req], -1);
        try
        {
            float[] last = new ReadOnlySpan<float>((void*)outs[0].DataPointer, vocab).ToArray();
            Assert.True(MaxAbs(last, baseline[^vocab..]) > MinEffect, "ForwardBatch silently dropped the adapter");
            Assert.True(MaxAbs(last, viaForward[^vocab..]) < 1e-6f);
        }
        finally { foreach (var t in outs) t.Dispose(); }
    }

    [SkippableFact]
    public void Admission_RefusesWhatCannotBeAppliedWhole_BeforeAnyState()
    {
        var m = Vk(Fx(grid: false), Opt(Inkling2ActFormat.F16));
        using var ok = Inkling2LoraFixture.BuildAdapter("ok", Inkling2LoraFixture.AllSites(), 5, Alpha);
        m.RequireAdapterAcceptable(ok);
        var bad = new LoraAdapter("bad", 5, Alpha, ["x"]);
        bad.AddLayerWeights(1, "attn_q_clip", new LoraLayerWeights(LoraAdapter.AllocAligned(Inkling2LoraFixture.HeadDim * 5), LoraAdapter.AllocAligned(5 * 4), 4, Inkling2LoraFixture.HeadDim));
        var ex = Assert.Throws<LoraNotSupportedException>(() => m.RequireAdapterAcceptable(bad));
        Assert.Contains("attn_q_clip", ex.Message);
        bad.Dispose();
        var wrong = new LoraAdapter("wrong", 5, Alpha, ["x"]);
        wrong.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned((long)Inkling2LoraFixture.QW * 5), LoraAdapter.AllocAligned(5L * Inkling2LoraFixture.Hidden), Inkling2LoraFixture.Hidden, Inkling2LoraFixture.QW - 1));
        Assert.Throws<LoraNotSupportedException>(() => ((IModel)m).Forward(Prompt, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], -1, null, wrong));
        Assert.Equal(0, m.Length);   // refused before the sequence advanced
        wrong.Dispose();
    }
}
