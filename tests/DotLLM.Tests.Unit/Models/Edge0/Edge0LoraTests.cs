using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Edge0;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Edge0;

/// <summary>
/// #2162: runtime LoRA on the routed experts of Edge0 latent-MoE layers on the CPU. Before this change <c>Edge0LatentMoe</c> passed <c>loraAdapter: null</c> to the
/// expert kernel, so an adapter that targeted an Edge0 model's experts was validated against the hidden-width shapes and then SILENTLY dropped. The experts of an Edge0
/// layer run at the latent width (gate / up: latent -> ff, down: ff -> latent); the site contract is the stock one, with those shapes.
/// <para>
/// Oracle: <see cref="Edge0LatentMoeReference"/> (float64, shares no code with production) with the adapter MERGED into the dequantized expert matrices
/// (<c>W' = W + (alpha / rank) A B</c>). Mutants are substitutions on that oracle (wrong layer, skipped, wrong expert), which must move the result far outside the
/// measured agreement.
/// </para>
/// </summary>
public sealed class Edge0LoraTests(ITestOutputHelper output)
{
    private const int H = SyntheticEdge0Pack.Hidden, K = SyntheticEdge0Pack.TopK, L = SyntheticEdge0Pack.Latent, F = SyntheticEdge0Pack.Ff;

    private static float[] Random(int n, int seed, float scale)
    {
        var r = new Random(seed);
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(r.NextDouble() * 2 - 1) * scale;
        return a;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]   // pooled
    public void LayerForward_MatchesTheMergedWeightsOracle_AndTheMutantsAreFarAway(int threads)
    {
        using var pool = threads > 1 ? new DotLLM.Cpu.Threading.ComputeThreadPool(threads) : null;
        using var syn = new SyntheticEdge0Pack();
        using var pack = syn.Open();
        const int T = 5;
        var router = Random(SyntheticEdge0Pack.Experts * H, 11, 0.6f);
        var x = Random(T * H, 12, 1f);
        var sites = ExpertLoraFixture.ExpertSites(pack.Layers, pack.Experts, L, F, seed: 5, gain: 2f);
        using var adapter = ExpertLoraFixture.Build("e0", sites);
        var delta = ExpertLoraFixture.Delta(sites);
        double worstAgree = 0, bestMutant = double.MaxValue, worstEffect = double.MaxValue, worstBase = 0;
        for (int layer = 0; layer < pack.Layers; layer++)
        {
            var labels = syn.Labels[(layer * pack.Experts)..((layer + 1) * pack.Experts)];
            var y0 = new float[T * H]; var y = new float[T * H];
            Edge0LatentMoe.Forward(pack, layer, router, K, true, null, x, y0, T, pool);
            Edge0LatentMoe.Forward(pack, layer, router, K, true, null, x, y, T, pool, adapter);
            for (int t = 0; t < T; t++)
            {
                var xt = x[(t * H)..((t + 1) * H)];
                float[] Ref(Edge0LatentMoeReference.ExpertDelta? d)
                    => Edge0LatentMoeReference.Routed(pack, layer, router, K, xt, labels, syn.Scales[layer], out _, out _, d);
                var merged = Ref(delta);
                var baseRef = Ref(null);
                var yt = y[(t * H)..((t + 1) * H)];
                worstAgree = Math.Max(worstAgree, ExpertLoraFixture.RelL2(yt, merged));
                worstBase = Math.Max(worstBase, ExpertLoraFixture.RelL2(y0[(t * H)..((t + 1) * H)], baseRef));
                worstEffect = Math.Min(worstEffect, ExpertLoraFixture.RelL2(merged, baseRef));
                // mutants as oracle substitutions: skipped (the old silent drop) and the other layer's factors
                bestMutant = Math.Min(bestMutant, ExpertLoraFixture.RelL2(yt, baseRef));
                var wrongLayer = Ref(ExpertLoraFixture.Delta(sites.Select(s => s with { Layer = s.Layer ^ 1 })));
                bestMutant = Math.Min(bestMutant, ExpertLoraFixture.RelL2(yt, wrongLayer));
            }
        }
        output.WriteLine($"threads {threads}: adapter vs merged oracle worst rel L2 {worstAgree:E2}; base vs base oracle worst {worstBase:E2}; smallest adapter effect {worstEffect:E2}; nearest mutant {bestMutant:E2}");
        Assert.True(worstAgree < 0.03, $"adapter vs merged-weights oracle: rel L2 {worstAgree:E3}");
        Assert.True(worstEffect > 0.2, $"the adapter must move the output (smallest effect {worstEffect:E2}); a degenerate fixture cannot show a dropped adapter");
        Assert.True(bestMutant > 4 * worstAgree && bestMutant > 0.1, $"a skipped or wrong-layer adapter must be far from the oracle (nearest {bestMutant:E2}, agreement {worstAgree:E2})");
    }

    [Fact]
    public void LayerForward_ZeroScaleAdapter_IsBitIdenticalToNoAdapter()
    {
        using var syn = new SyntheticEdge0Pack();
        using var pack = syn.Open();
        const int T = 3;
        var router = Random(SyntheticEdge0Pack.Experts * H, 11, 0.6f);
        var x = Random(T * H, 12, 1f);
        using var zero = ExpertLoraFixture.Build("zero", ExpertLoraFixture.ExpertSites(pack.Layers, pack.Experts, L, F, seed: 5), alpha: 0f);
        var a = new float[T * H]; var b = new float[T * H];
        Edge0LatentMoe.Forward(pack, 0, router, K, true, null, x, a, T);
        Edge0LatentMoe.Forward(pack, 0, router, K, true, null, x, b, T, null, zero);
        Assert.Equal(a.Select(BitConverter.SingleToInt32Bits), b.Select(BitConverter.SingleToInt32Bits));
    }

    // ── whole model ──

    private sealed class Model : IDisposable
    {
        public readonly SyntheticEdge0Model Files = new();
        public readonly Qwen4ExpTransformerModel Cpu;
        public readonly ModelConfig Config;
        private readonly IDisposable _gguf;
        public Model()
        {
            var (m, g, c) = ModelLoader.LoadFromGguf(Files.SkeletonPath);
            Cpu = (Qwen4ExpTransformerModel)m; _gguf = g; Config = c;
        }
        public void Dispose() { Cpu.Dispose(); _gguf.Dispose(); Files.Dispose(); }
    }

    private static unsafe float[] Logits(Qwen4ExpTransformerModel m, int[] ids, ILoraAdapter? adapter)
    {
        m.ResetSequenceState();
        var pos = Enumerable.Range(0, ids.Length).ToArray();
        using var t = adapter is null ? m.Forward(ids, pos, -1) : m.Forward(ids, pos, -1, null, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1])).ToArray();
    }

    [Fact]
    public void Model_AppliesTheEdge0ExpertAdapter_AtLatentWidth_NeverDropsIt()
    {
        using var mdl = new Model();
        int layers = mdl.Config.NumLayers;
        int[] ids = [3, 17, 42, 8, 61, 5];
        var sites = ExpertLoraFixture.ExpertSites(layers, SyntheticEdge0Pack.Experts, L, F, seed: 9);
        using var ad = ExpertLoraFixture.Build("e0-model", sites);
        var baseLogits = Logits(mdl.Cpu, ids, null);
        var adLogits = Logits(mdl.Cpu, ids, ad);
        double effect = ExpertLoraFixture.RelL2(adLogits, baseLogits);
        output.WriteLine($"adapter effect on the logits: rel L2 {effect:E3}");
        Assert.True(effect > 1e-2, $"the adapter must change the logits of an Edge0 model (rel L2 {effect:E3}); the pre-#2162 code dropped it silently");

        // the same adapter again, and then without one: no state leaks from the call
        Assert.Equal(adLogits.Select(BitConverter.SingleToInt32Bits), Logits(mdl.Cpu, ids, ad).Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(baseLogits.Select(BitConverter.SingleToInt32Bits), Logits(mdl.Cpu, ids, null).Select(BitConverter.SingleToInt32Bits));

        // a null-effect adapter (scale 0) is bit-identical to none
        using var zero = ExpertLoraFixture.Build("e0-zero", sites, alpha: 0f);
        Assert.Equal(baseLogits.Select(BitConverter.SingleToInt32Bits), Logits(mdl.Cpu, ids, zero).Select(BitConverter.SingleToInt32Bits));

        // a single adapted expert on a single layer still shows (no site class may be inert)
        foreach (string kind in new[] { "gate_proj", "up_proj", "down_proj" })
        {
            var one = ExpertLoraFixture.ExpertSites(layers, SyntheticEdge0Pack.Experts, L, F, seed: 9, gain: 2f)
                .Where(s => s.Proj.EndsWith(kind, StringComparison.Ordinal)).ToList();
            using var ka = ExpertLoraFixture.Build("e0-" + kind, one);
            double e = ExpertLoraFixture.RelL2(Logits(mdl.Cpu, ids, ka), baseLogits);
            output.WriteLine($"{kind} alone: rel L2 {e:E3}");
            Assert.True(e > 1e-3, $"{kind} alone must reach the logits (rel L2 {e:E3})");
        }
    }

    [Fact]
    public void Model_RefusesHiddenWidthExpertFactors_OnEdge0Layers()
    {
        using var mdl = new Model();
        // factors in the STOCK shape (hidden-wide) are not the shape of an Edge0 expert; they used to be accepted and dropped
        var wrong = ExpertLoraFixture.ExpertSites(mdl.Config.NumLayers, SyntheticEdge0Pack.Experts, H, F, seed: 4, pick: (l, e) => l == 0 && e == 1);
        using var ad = ExpertLoraFixture.Build("wrong-width", wrong);
        var ex = Assert.Throws<LoraNotSupportedException>(() => Logits(mdl.Cpu, [1, 2, 3], ad));
        Assert.Contains("does not match the base projection", ex.Message);
    }

    [Fact]
    public void Model_AppliesTheEdge0RouterSharedExpertAndSharedGate_EachFamilyAlone_ZeroScaleIsBitIdentical()
    {
        using var mdl = new Model();
        int layers = mdl.Config.NumLayers, E = SyntheticEdge0Pack.Experts, sI = mdl.Config.Moe!.SharedExpertIntermediateSize ?? mdl.Config.Moe.MoeIntermediateSize;
        int[] ids = [3, 17, 42, 8, 61, 5];
        var baseLogits = Logits(mdl.Cpu, ids, null);
        (string Name, Func<int, NonExpertLoraFixture.S[]> Sites)[] families =
        [
            ("router", l => [NonExpertLoraFixture.Make(l, "mlp.gate", H, E, 40 + l, 6f)]),
            ("shared expert", l => [NonExpertLoraFixture.Make(l, "mlp.shared_expert.gate_proj", H, sI, 50 + l, 3f), NonExpertLoraFixture.Make(l, "mlp.shared_expert.up_proj", H, sI, 60 + l, 3f),
                                    NonExpertLoraFixture.Make(l, "mlp.shared_expert.down_proj", sI, H, 70 + l, 3f)]),
            ("shared gate", l => [NonExpertLoraFixture.Make(l, "mlp.shared_expert_gate", H, 1, 80 + l, 6f)]),
        ];
        foreach (var (name, sites) in families)
        {
            var all = Enumerable.Range(0, layers).SelectMany(sites).ToList();
            using var ad = NonExpertLoraFixture.Build(name, all);
            double e = ExpertLoraFixture.RelL2(Logits(mdl.Cpu, ids, ad), baseLogits);
            output.WriteLine($"{name} alone: rel L2 {e:E3}");
            Assert.True(e > 1e-3, $"{name} alone must reach the logits of an Edge0 model (rel L2 {e:E3}); before #2260 it was refused");
            using var zero = NonExpertLoraFixture.Build(name + "-zero", all, alpha: 0f);
            Assert.Equal(baseLogits.Select(BitConverter.SingleToInt32Bits), Logits(mdl.Cpu, ids, zero).Select(BitConverter.SingleToInt32Bits));
        }
    }
}
