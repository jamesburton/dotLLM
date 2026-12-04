using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Cpu;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Routing margin of the all-sites any-rank adapter that <c>CudaLoraAnyRankTests.Qwen35MoeHost_AllSites_AnyRank_MatchTheCpuModel</c> compares across backends (#2143). That adapter targets the router
/// (<c>mlp.gate</c>) too, so it moves the top-k selection; when a selection sits on a near-tie, the base drift between CPU F32 and CUDA (F16 factors, different reduction order) resolves it differently,
/// one expert flips and the logits move by far more than any LoRA error. The first RTX 3060 run measured exactly that at rank 128 (CUDA vs CPU 3.5e-1 on an effect of 1.72) with adapter seed 11: on the CPU,
/// scaling that adapter by 1 +- 0.001 already changes the selected experts at rank 128 (measured here: stable at no tested epsilon), while ranks 1 / 33 stayed stable to +-3%.
/// <para>
/// This class pins the adapter the CUDA test uses (<see cref="AdapterSeed"/>) to one whose selections are unchanged under +-<see cref="ScaleMargin"/> of the adapter scale at every rank the CUDA test runs, so a
/// cross-backend difference above the tolerance is a LoRA error, not a flip; and it asserts the old seed really was a near-tie (the check can fail).
/// </para>
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe is process-global
public sealed class Qwen3MoeHybridLoraAnyRankRoutingMarginTests
{
    /// <summary>Adapter seed of the cross-backend any-rank qwen35moe tests (sweep of seeds 11-22 x amplitudes 0.18 / 0.12: 17 at 0.18 is stable to +-3% at ranks 1 / 33 / 64 / 128).</summary>
    internal const int AdapterSeed = 17;

    /// <summary>Base amplitude (divided by rank^0.25) of that adapter.</summary>
    internal const float Amplitude = 0.18f;

    /// <summary>Relative adapter-scale perturbation the selections must survive.</summary>
    internal const float ScaleMargin = 0.03f;

    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    /// <summary>The adapter the cross-backend test builds.</summary>
    internal static LoraAdapter Adapter(int rank, int seed = AdapterSeed)
        => Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank, 2f * rank, seed: seed, amplitude: Amplitude / MathF.Pow(rank, 0.25f), narrowToF16: true);

    /// <summary>
    /// The adapter the Vulkan same-backend test builds (<c>VulkanLoraAnyRankHostTests.Qwen35MoeHost_AllSites_AnyRank_MatchTheMergedWeights</c>), which also runs ranks 32 and 97.
    /// The pinned seed has a router gap of 3.3e-3 at rank 32, so that rank keeps seed 11 (2.4e-2 there; seed 11 is the near-tie only at rank 128, 8.3e-6). The gaps are asserted on
    /// the CPU by <c>LoraAnyRankRouterMarginTests.VulkanQwen35MoeFixture_HasNoRouterNearTie</c>.
    /// </summary>
    internal static LoraAdapter VulkanAdapter(int rank) => Adapter(rank, rank == 32 ? 11 : AdapterSeed);

    private sealed class Capture : MoeRoutingProbe.ISink
    {
        public readonly List<int[]> Calls = [];
        public void Record(int layer, int seqLen, int topK, ReadOnlySpan<int> experts, ReadOnlySpan<float> weights) => Calls.Add(experts.ToArray());
    }

    private static List<int[]> Selections(Fx fx, ILoraAdapter? adapter)
    {
        var cap = new Capture();
        MoeRoutingProbe.Sink = cap;
        try
        {
            using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
                fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
            using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
            using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
            return cap.Calls;
        }
        finally { MoeRoutingProbe.Sink = null; }
    }

    private static bool Same(List<int[]> a, List<int[]> b) => a.Count == b.Count && a.Zip(b).All(p => p.First.AsSpan().SequenceEqual(p.Second));

    /// <summary>Whether the selections of <paramref name="adapter"/> survive scaling it by 1 +- <paramref name="eps"/>.</summary>
    private static bool Stable(Fx fx, ILoraAdapter adapter, float eps)
    {
        var s = Selections(fx, adapter);
        Assert.NotEmpty(s);
        return Same(s, Selections(fx, new ScaledLoraAdapter(adapter, 1f - eps))) && Same(s, Selections(fx, new ScaledLoraAdapter(adapter, 1f + eps)));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(128)]
    public void CrossBackendAdapter_SelectionsSurviveTheScaleMargin(int rank)
    {
        using var fx = Fx.Build(5);
        using var adapter = Adapter(rank);
        Assert.True(Stable(fx, adapter, ScaleMargin), $"rank {rank}: the selected experts change within +-{ScaleMargin} of the adapter scale (a near-tie a backend drift can flip)");
    }

    /// <summary>The check can fail: the seed of the first RTX 3060 run is a near-tie at rank 128 (its selections change at +-0.1% of the scale).</summary>
    [Fact]
    public void FormerSeed_IsANearTieAtRank128()
    {
        using var fx = Fx.Build(5);
        using var adapter = Adapter(128, seed: 11);
        Assert.False(Stable(fx, adapter, 1e-3f));
    }
}
